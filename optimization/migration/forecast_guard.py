"""Causal Forecast & Anomaly Context Guard (Phase 2 Task 9).

Retrieves Task 7 multi-horizon forecasts (h=1, 3, 6), calibrated conformal prediction
intervals, and Task 6 causal anomaly signals at decision time t, enforcing:
- Exact timestamp/step alignment (stale forecast detection).
- Finite numeric checks and valid interval ordering (0 <= lower <= upper <= 100).
- Explicit logged fallbacks that prevent aggressive consolidation on missing/stale/invalid data.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

from ml.forecasting.integration import UnifiedForecastProvider, UnifiedPredictionRecord
from optimization.migration.models import ForecastAuditEvent

logger = logging.getLogger(__name__)


@dataclass
class ValidatedForecastContext:
    """Validated causal prediction context passed into the optimizer & migration manager."""

    workload_context: dict[str, Any]
    fallback_triggered: bool
    fallback_reasons: list[str]
    valid_vm_ids: set[str]
    invalid_vm_ids: set[str]
    stale_vm_ids: set[str]
    missing_vm_ids: set[str]
    anomaly_flagged_vms: int


class ForecastContextBuilder:
    """Validates and packages Task 7 unified forecasts & Task 6 anomaly signals for Task 9."""

    def __init__(
        self,
        provider: UnifiedForecastProvider | None = None,
        nominal_coverage: float = 0.90,
        primary_calibration_method: str = "split_conformal",
        enforce_freshness: bool = True,
        max_staleness_steps: int = 0,
        preindexed_predictions: dict[tuple[int, int, str], dict[str, UnifiedPredictionRecord]]
        | None = None,
    ) -> None:
        self.provider = provider
        self.nominal_coverage = nominal_coverage
        self.primary_calibration_method = primary_calibration_method
        self.enforce_freshness = enforce_freshness
        self.max_staleness_steps = max_staleness_steps
        self._preindexed = preindexed_predictions
        self.audit_events: list[ForecastAuditEvent] = []

    @staticmethod
    def _is_record_numerically_valid(rec: UnifiedPredictionRecord) -> bool:
        nums = (
            rec.predicted_cpu,
            rec.lower_bound,
            rec.upper_bound,
            rec.combined_anomaly_severity,
        )
        if not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in nums):
            return False
        if rec.lower_bound > rec.upper_bound + 1e-6:
            return False
        if rec.predicted_cpu < -1e-6 or rec.predicted_cpu > 100.0 + 1e-6:
            return False
        if rec.lower_bound < -1e-6 or rec.upper_bound > 100.0 + 1e-6:
            return False
        return True

    def _fetch_horizon(
        self,
        step_index: int,
        horizon_steps: int,
        cal_method: str,
    ) -> dict[str, UnifiedPredictionRecord]:
        if self._preindexed is not None:
            return dict(self._preindexed.get((int(step_index), int(horizon_steps), cal_method), {}))
        if self.provider is None:
            return {}
        return self.provider.get_step_predictions(
            step_index=step_index,
            horizon_steps=horizon_steps,
            nominal_coverage=self.nominal_coverage,
            calibration_method=cal_method,
        )

    def build_step_context(
        self,
        step_index: int,
        active_vm_ids: set[str],
        override_multi_horizon: dict[int, dict[str, UnifiedPredictionRecord]] | None = None,
    ) -> ValidatedForecastContext:
        """Assemble and validate strictly causal multi-horizon forecasts for decision step t."""
        fallback_reasons: list[str] = []
        valid_vm_ids: set[str] = set()
        invalid_vm_ids: set[str] = set()
        stale_vm_ids: set[str] = set()
        missing_vm_ids: set[str] = set()

        if (
            override_multi_horizon is None
            and self.provider is None
            and self._preindexed is None
        ):
            reason = "missing_forecast_provider"
            fallback_reasons.append(reason)
            missing_vm_ids = set(active_vm_ids)
            evt = ForecastAuditEvent(
                step_index=step_index,
                reason=reason,
                affected_vm_count=len(active_vm_ids),
                details="No UnifiedForecastProvider attached; using causal current-telemetry fallback.",
            )
            self.audit_events.append(evt)
            logger.debug("Step %d forecast fallback: %s", step_index, evt.details)
            return ValidatedForecastContext(
                workload_context={},
                fallback_triggered=True,
                fallback_reasons=fallback_reasons,
                valid_vm_ids=valid_vm_ids,
                invalid_vm_ids=invalid_vm_ids,
                stale_vm_ids=stale_vm_ids,
                missing_vm_ids=missing_vm_ids,
                anomaly_flagged_vms=0,
            )

        mh_primary: dict[int, dict[str, UnifiedPredictionRecord]] = {1: {}, 3: {}, 6: {}}
        mh_cqr: dict[int, dict[str, UnifiedPredictionRecord]] = {1: {}, 3: {}, 6: {}}

        for h_step in (1, 3, 6):
            raw_p = (
                override_multi_horizon.get(h_step, {})
                if override_multi_horizon is not None
                else self._fetch_horizon(step_index, h_step, self.primary_calibration_method)
            )
            raw_cqr = (
                {}
                if override_multi_horizon is not None
                else self._fetch_horizon(step_index, h_step, "cqr")
            )

            for vm_id in active_vm_ids:
                rec = raw_p.get(vm_id)
                if rec is None:
                    if h_step == 1:
                        missing_vm_ids.add(vm_id)
                    continue

                if self.enforce_freshness:
                    age = abs(int(rec.step_index) - int(step_index))
                    if age > self.max_staleness_steps:
                        stale_vm_ids.add(vm_id)
                        continue

                if not self._is_record_numerically_valid(rec):
                    invalid_vm_ids.add(vm_id)
                    continue

                mh_primary[h_step][vm_id] = rec
                if h_step == 1:
                    valid_vm_ids.add(vm_id)

                cqr_rec = raw_cqr.get(vm_id)
                if (
                    cqr_rec is not None
                    and self._is_record_numerically_valid(cqr_rec)
                    and (
                        not self.enforce_freshness
                        or abs(int(cqr_rec.step_index) - int(step_index)) <= self.max_staleness_steps
                    )
                ):
                    mh_cqr[h_step][vm_id] = cqr_rec

        if stale_vm_ids:
            fallback_reasons.append("stale_forecast_records")
            self.audit_events.append(
                ForecastAuditEvent(
                    step_index=step_index,
                    reason="stale_forecast_records",
                    affected_vm_count=len(stale_vm_ids),
                    details=(
                        f"{len(stale_vm_ids)} VMs had forecasts misaligned with step {step_index} "
                        f"(max staleness={self.max_staleness_steps})."
                    ),
                )
            )
        if invalid_vm_ids:
            fallback_reasons.append("invalid_forecast_values")
            self.audit_events.append(
                ForecastAuditEvent(
                    step_index=step_index,
                    reason="invalid_forecast_values",
                    affected_vm_count=len(invalid_vm_ids),
                    details=(
                        f"{len(invalid_vm_ids)} VMs had non-finite or inverted forecast bounds; "
                        "excluded from aggressive consolidation."
                    ),
                )
            )
        if missing_vm_ids and len(valid_vm_ids) == 0:
            fallback_reasons.append("all_forecasts_missing_for_step")
            self.audit_events.append(
                ForecastAuditEvent(
                    step_index=step_index,
                    reason="all_forecasts_missing_for_step",
                    affected_vm_count=len(missing_vm_ids),
                    details=f"No valid h=1 forecasts available at step {step_index}; using safe fallback.",
                )
            )
        elif missing_vm_ids:
            # Record partial missing-forecast count for observability without triggering cluster-wide block
            self.audit_events.append(
                ForecastAuditEvent(
                    step_index=step_index,
                    reason="partial_missing_forecasts",
                    affected_vm_count=len(missing_vm_ids),
                    details=(
                        f"{len(missing_vm_ids)} VMs lacked h=1 forecasts at step {step_index}; "
                        "using per-VM causal telemetry fallback without blocking cluster consolidation."
                    ),
                )
            )

        anom_count = sum(1 for r in mh_primary[1].values() if bool(r.anomaly_flag))
        # Trigger defensive fallback if any record is stale/invalid or ALL h=1 records are missing
        fallback_triggered = bool(stale_vm_ids or invalid_vm_ids or (missing_vm_ids and not valid_vm_ids))

        return ValidatedForecastContext(
            workload_context={
                "multi_horizon_predictions": mh_primary,
                "multi_horizon_cqr_predictions": mh_cqr,
            },
            fallback_triggered=fallback_triggered,
            fallback_reasons=fallback_reasons,
            valid_vm_ids=valid_vm_ids,
            invalid_vm_ids=invalid_vm_ids,
            stale_vm_ids=stale_vm_ids,
            missing_vm_ids=missing_vm_ids,
            anomaly_flagged_vms=anom_count,
        )
