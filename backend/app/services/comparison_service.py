"""Simulation-only coordinator for comparable Phase 1 and Phase 2 runs."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any
from uuid import uuid4

from backend.app.core.exceptions import ConfigurationError
from backend.app.schemas.comparison import (
    ComparisonMethodMetrics,
    ComparisonMethodResult,
    ComparisonRunRequest,
    ComparisonRunResponse,
    ComparisonScenarioSummary,
)
from backend.app.schemas.consolidation import ConsolidationRunRequest
from backend.app.services.consolidation_service import ConsolidationService
from backend.app.services.phase2_operations import resolve_hardware_profile
from backend.app.services.phase2_service import Phase2Service, get_phase2_service
from ml.data.specpower_loader import ServerPowerProfile
from optimization.consolidation_engine import ConsolidationConfig, VMWorkloadSpec
from optimization.phase2_task10_validation import (
    get_dell_r760_profile,
    get_supermicro_1029u_tr4_profile,
)

logger = logging.getLogger(__name__)

_PHASE2_PROFILES = ("dell_r640", "supermicro_tr4", "dell_r760")
_PROFILE_NUMERIC_TOLERANCE = 1e-6


@dataclass(frozen=True)
class ImmutableComparisonScenario:
    """Canonical serialized snapshot; executions only receive newly decoded copies."""

    canonical_json: str
    fingerprint: str

    def decode(self) -> dict[str, Any]:
        return json.loads(self.canonical_json)


class ComparisonService:
    """Materialize one scenario, then run isolated Phase 1 and Phase 2 simulations."""

    def __init__(
        self,
        consolidation_service: ConsolidationService | None = None,
        phase2_service_provider: Callable[[], Phase2Service] = get_phase2_service,
    ) -> None:
        self.consolidation_service = consolidation_service or ConsolidationService()
        self.phase2_service_provider = phase2_service_provider

    @staticmethod
    def _serialize_workload(bundle: dict[str, Any]) -> dict[str, Any]:
        return {
            "vm_specs": [asdict(spec) for spec in bundle["vm_specs"]],
            "per_vm_steps": bundle["per_vm_steps"],
            "effective_steps": int(bundle["effective_steps"]),
            "phase2_features": bundle.get("phase2_features", {}),
            "ai_model_used": bool(bundle["ai_model_used"]),
            "prediction_mode": str(bundle["prediction_mode"]),
            "model_names": list(bundle["model_names"]),
            "missing_features": list(bundle["missing_features"]),
            "diagnostic_message": str(bundle["diagnostic_message"]),
        }

    @staticmethod
    def _deserialize_workload(bundle: dict[str, Any]) -> dict[str, Any]:
        return {
            **bundle,
            "vm_specs": [VMWorkloadSpec(**spec) for spec in bundle["vm_specs"]],
        }

    @staticmethod
    def _profiles_match(left: ServerPowerProfile, right: ServerPowerProfile) -> bool:
        if left.vendor.casefold() != right.vendor.casefold():
            return False
        if left.system_name.casefold() != right.system_name.casefold():
            return False
        if left.total_cores != right.total_cores or left.processor_name.casefold() != right.processor_name.casefold():
            return False
        if abs(left.active_idle_watts - right.active_idle_watts) > _PROFILE_NUMERIC_TOLERANCE:
            return False
        if set(left.load_watts) != set(right.load_watts):
            return False
        return all(
            abs(left.load_watts[load] - right.load_watts[load]) <= _PROFILE_NUMERIC_TOLERANCE
            for load in left.load_watts
        )

    @staticmethod
    def _phase2_profile_for(profile: ServerPowerProfile) -> str | None:
        candidates = {
            "dell_r640": resolve_hardware_profile("dell_r640"),
            "supermicro_tr4": get_supermicro_1029u_tr4_profile(),
            "dell_r760": get_dell_r760_profile(),
        }
        for key in _PHASE2_PROFILES:
            if ComparisonService._profiles_match(profile, candidates[key]):
                return key
        return None

    @staticmethod
    def _workload_provenance(config: ConsolidationConfig, bundle: dict[str, Any]) -> str:
        if config.workload_mode == "azure_2019":
            return (
                "Historical Azure 2019 CPU evaluation rows from the selected partition. "
                "VM CPU/RAM shapes are sampled Azure 2020 reference shapes, not joined to "
                "the Azure 2019 VM identities."
            )
        if bundle["prediction_mode"] == "ai_ml_manual_history":
            return (
                "Future evaluation load is a modeled autoregressive QuantileXGBoost "
                "P50 rollout from user-provided CPU history; it is not measured future telemetry."
            )
        return (
            "Future evaluation load repeats the supplied current CPU snapshot under the "
            "deterministic fallback; it is a modeled scenario, not measured future telemetry."
        )

    @staticmethod
    def _assumptions(
        config: ConsolidationConfig,
        profile: ServerPowerProfile,
        phase2_profile: str | None,
        bundle: dict[str, Any],
    ) -> list[str]:
        assumptions = [
            "Both implementations start from the same optimized-path placement and VM/host capacities.",
            "Both implementations replay the same per-VM CPU evaluation rows at the configured interval.",
            "Energy is modeled from SPECpower measurements at discrete loads; intermediate active-load power is linearly interpolated.",
            "Migration energy is the simulator assumption of 0.0005 kWh per successful migration; it is not a measured site value.",
            "Host standby/low-power, startup, and shutdown behavior use simulator assumptions; startup and other transition energy are reported together.",
            "Common SLA counts use simulator CPU or RAM physical-capacity overloads once per host per evaluation interval.",
            "Migration limits and planner/safety policies are method-specific and are not identical policy constraints.",
        ]
        if config.workload_mode == "azure_2019":
            assumptions.append(
                "Azure 2020 reference VM shapes are sampled independently of Azure 2019 trace VM IDs; the trace-to-shape pairing is assumption-based."
            )
        if not bundle.get("phase2_features"):
            assumptions.append(
                "The workload history is insufficient for the 17-feature model; Proposed AI Implementation uses its explicit observed-utilization fallback."
            )
        phase2_overcommit_ratio = max(
            1.0,
            sum(float(spec["vcpu"]) for spec in bundle["vm_specs"])
            / config.cpu_cores_per_server
            + 1.0,
        )
        if phase2_profile is None:
            assumptions.append(
                "The selected power profile or custom override has no exact supported profile match; Proposed AI Implementation will not be run."
            )
        if phase2_overcommit_ratio > 8.0:
            assumptions.append(
                "The workload requires a CPU overcommit ratio above the supported maximum of 8; Proposed AI Implementation will not run with a different capacity assumption."
            )
        return assumptions

    @staticmethod
    def _phase1_metrics(
        result: dict[str, Any],
        time_step_seconds: int,
    ) -> ComparisonMethodMetrics:
        summary = result["summary"]
        rows = result["timeseries"]
        servers = result["servers"]
        return ComparisonMethodMetrics(
            energy_kwh=float(summary["optimized_total_energy_kwh"]),
            running_energy_kwh=sum(float(row["optimized_running_energy_kwh"]) for row in rows),
            migration_energy_kwh=float(summary["migration_energy_kwh"]),
            transition_energy_kwh=float(summary["transition_energy_kwh"]),
            initial_host_count=int(summary["total_servers"]),
            final_active_host_count=int(summary["required_active_servers"]),
            peak_active_host_count=int(summary["peak_active_servers"]),
            mean_cpu_utilization_pct=sum(
                float(row["mean_cpu_utilization_pct"]) for row in rows
            )
            / max(1, len(rows)),
            mean_ram_utilization_pct=sum(
                float(row["mean_ram_utilization_pct"]) for row in rows
            )
            / max(1, len(rows)),
            migration_count=int(summary["total_migrations"]),
            cpu_overload_host_steps=sum(
                int(row["cpu_overload_host_count"]) for row in rows
            ),
            ram_overload_host_steps=sum(
                int(row["ram_overload_host_count"]) for row in rows
            ),
            cpu_overload_duration_seconds=sum(
                int(row["cpu_overload_host_count"]) * time_step_seconds for row in rows
            ),
            ram_overload_duration_seconds=sum(
                int(row["ram_overload_host_count"]) * time_step_seconds for row in rows
            ),
            empty_hosts_final=sum(1 for host in servers if int(host["vm_count"]) == 0),
            powered_down_hosts_final=sum(1 for host in servers if host["state"] == "OFF"),
            execution_time_ms=float(summary["execution_time_ms"]),
        )

    @staticmethod
    def _phase2_metrics(
        result: dict[str, Any],
        execution_time_ms: float,
    ) -> ComparisonMethodMetrics:
        metrics = result["metrics"]
        common = metrics["comparison_metrics"]
        return ComparisonMethodMetrics(
            energy_kwh=float(metrics["cumulative_energy_kwh"]),
            running_energy_kwh=float(metrics["running_energy_kwh"]),
            migration_energy_kwh=float(metrics["migration_energy_kwh"]),
            transition_energy_kwh=float(metrics["transition_energy_kwh"]),
            initial_host_count=int(common["initial_host_count"]),
            final_active_host_count=int(common["final_active_host_count"]),
            peak_active_host_count=int(common["peak_active_host_count"]),
            mean_cpu_utilization_pct=float(common["mean_cpu_utilization_pct"]),
            mean_ram_utilization_pct=float(common["mean_ram_utilization_pct"]),
            migration_count=int(metrics["successful_migrations"]),
            cpu_overload_host_steps=int(common["cpu_overload_host_steps"]),
            ram_overload_host_steps=int(common["ram_overload_host_steps"]),
            cpu_overload_duration_seconds=int(common["cpu_overload_duration_seconds"]),
            ram_overload_duration_seconds=int(common["ram_overload_duration_seconds"]),
            empty_hosts_final=int(common["empty_hosts_final"]),
            powered_down_hosts_final=int(common["powered_down_hosts_final"]),
            execution_time_ms=execution_time_ms,
        )

    @staticmethod
    def _failed_method(error: str) -> ComparisonMethodResult:
        return ComparisonMethodResult(
            status="failed",
            result=None,
            error=error,
            execution_time_ms=None,
            common_metrics=None,
        )

    def _failed_materialization(
        self,
        request: ComparisonRunRequest,
        error: str,
    ) -> ComparisonRunResponse:
        request_json = request.scenario.model_dump_json()
        fingerprint = hashlib.sha256(request_json.encode("utf-8")).hexdigest()
        expected_vm_count = (
            len(request.scenario.vms)
            if request.scenario.workload_mode == "manual"
            else request.scenario.azure_vm_count
        )
        return ComparisonRunResponse(
            comparison_id=uuid4().hex,
            status="failed",
            scenario=ComparisonScenarioSummary(
                fingerprint=fingerprint,
                workload_mode=request.scenario.workload_mode,
                vm_count=expected_vm_count,
                host_count=request.scenario.num_servers,
                evaluation_steps=0,
                time_step_seconds=request.scenario.time_step_seconds,
                duration_seconds=0,
                workload_provenance="Scenario preparation failed; no workload was evaluated.",
                assumptions=[],
                phase2_ai_signals_used=False,
                phase2_signal_note="Neither method ran because no common scenario could be materialized.",
            ),
            phase1=self._failed_method(error),
            phase2=self._failed_method(error),
            comparison={
                "phase1_energy_kwh": None,
                "phase2_energy_kwh": None,
                "energy_difference_kwh": None,
                "energy_reduction_pct": None,
                "energy_reduction_defined": False,
                "interpretation": "Comparison failed before either method could run.",
            },
        )

    def run(self, request: ComparisonRunRequest) -> ComparisonRunResponse:
        phase1_config = self.consolidation_service.to_config(request.scenario)
        engine = self.consolidation_service.engine
        try:
            prepared = engine.prepare_comparison_workload(phase1_config)
            initial_placement = engine.comparison_initial_placement(phase1_config, prepared)
            profile, is_custom_power = engine.resolve_profile(
                phase1_config.specpower_profile_id,
                phase1_config.p_idle_watts,
                phase1_config.p_max_watts,
            )
            phase2_profile = self._phase2_profile_for(profile)
        except Exception as exc:
            logger.exception("Comparison scenario materialization failed")
            return self._failed_materialization(request, str(exc))

        prepared_payload = self._serialize_workload(prepared)
        prepared_specs = [
            VMWorkloadSpec(**raw) for raw in prepared_payload["vm_specs"]
        ]
        prepared_steps = int(prepared_payload["effective_steps"])
        phase2_overcommit_ratio = max(
            1.0,
            sum(spec.vcpu for spec in prepared_specs)
            / phase1_config.cpu_cores_per_server
            + 1.0,
        )
        feature_by_vm = prepared_payload.get("phase2_features", {})
        phase2_payload: dict[str, Any] = {
            "_simulation_mode": True,
            "_include_comparison_signal_details": True,
            "method": request.phase2_method,
            "step_index": 0,
            "time_step_seconds": phase1_config.time_step_seconds,
            "hosts": [
                {
                    "host_id": f"host_{index:03d}",
                    "cpu_capacity_cores": phase1_config.cpu_cores_per_server,
                    "ram_capacity_gb": phase1_config.ram_gb_per_server,
                    "state": "ACTIVE",
                    "cpu_overcommit_ratio": phase2_overcommit_ratio,
                    "hardware_profile": phase2_profile,
                    "assumed_standby_watts": 9.5,
                    "assumed_low_power_watts": 12.0,
                }
                for index in range(phase1_config.num_servers)
            ],
            "vms": [
                {
                    "vm_id": spec.vm_id,
                    "requested_cpu": spec.vcpu,
                    "requested_memory": spec.ram_gb,
                    "current_cpu_utilization": (
                        prepared_payload["per_vm_steps"][spec.vm_id][0]["actual_pct"] / 100.0
                    ),
                    "current_memory_utilization": spec.current_mem_pct / 100.0,
                    "assigned_host_id": initial_placement[spec.vm_id],
                    "features": feature_by_vm.get(spec.vm_id),
                }
                for spec in prepared_specs
            ],
            "workload_steps": [
                {
                    spec.vm_id: float(
                        prepared_payload["per_vm_steps"][spec.vm_id][step]["actual_pct"]
                        / 100.0
                    )
                    for spec in prepared_specs
                }
                for step in range(prepared_steps)
            ],
            "use_live_phase2_signals": True,
            "cpu_safety_margin": phase1_config.max_cpu_utilization,
            "upper_threshold": 0.80,
            "lower_threshold": 0.20,
            "safety_parameter": None,
            "interval_strategy": "hybrid_anomaly_cqr",
            "predictive_upper_bound_mode": "calibrated_upper",
            "idle_target_state": (
                "OFF" if phase1_config.shutdown_empty_servers else "STANDBY"
            ),
        }
        scenario_data = {
            "request": request.scenario.model_dump(mode="json"),
            "phase2_method": request.phase2_method,
            "phase2_request": phase2_payload,
            "prepared_workload": prepared_payload,
            "initial_placement": dict(sorted(initial_placement.items())),
            "phase2_hardware_profile": phase2_profile,
            "power_profile": engine._serialize_profile(profile, is_default=False),
            "is_custom_power": is_custom_power,
        }
        canonical_json = json.dumps(
            scenario_data,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        fingerprint = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
        scenario = ImmutableComparisonScenario(canonical_json, fingerprint)
        snapshot = scenario.decode()
        frozen_bundle = snapshot["prepared_workload"]
        vm_specs = [VMWorkloadSpec(**raw) for raw in frozen_bundle["vm_specs"]]
        steps = int(frozen_bundle["effective_steps"])
        vm_count = len(vm_specs)
        workload_provenance = self._workload_provenance(phase1_config, frozen_bundle)
        assumptions = self._assumptions(
            phase1_config,
            profile,
            phase2_profile,
            frozen_bundle,
        )
        phase1_result: dict[str, Any] | None = None
        phase2_result: dict[str, Any] | None = None
        phase1_error: str | None = None
        phase2_error: str | None = None
        phase1_elapsed: float | None = None
        phase2_elapsed: float | None = None
        phase1_metrics: ComparisonMethodMetrics | None = None
        phase2_metrics: ComparisonMethodMetrics | None = None

        phase1_started = time.perf_counter()
        try:
            phase1_result = engine.run_consolidation(
                self.consolidation_service.to_config(
                    ConsolidationRunRequest.model_validate(
                        scenario.decode()["request"]
                    )
                ),
                prepared_workload=self._deserialize_workload(
                    scenario.decode()["prepared_workload"]
                ),
            )
            phase1_elapsed = (time.perf_counter() - phase1_started) * 1000.0
            actual_initial = {
                item["vm_id"]: item["host_id"]
                for item in phase1_result["initial_vm_placements"]
            }
            if actual_initial != snapshot["initial_placement"]:
                raise ConfigurationError(
                    "Phase 1 optimized initial placement differed from the immutable comparison scenario."
                )
            phase1_metrics = self._phase1_metrics(
                phase1_result,
                phase1_config.time_step_seconds,
            )
        except Exception as exc:
            logger.exception("Phase 1 comparison run failed")
            phase1_elapsed = (time.perf_counter() - phase1_started) * 1000.0
            phase1_error = str(exc)
            phase1_result = None

        if phase2_profile is None:
            phase2_error = (
                "No exact supported hardware/power-curve match exists for the selected profile. "
                "Choose a supported SPECpower profile without custom power overrides."
            )
        elif phase1_config.time_step_seconds != 300:
            phase2_error = (
                "Forecast artifacts use 5-minute steps; comparative execution requires "
                "time_step_seconds=300 so the model horizon and workload cadence align."
            )
        elif vm_count > 500:
            phase2_error = "The proposed optimizer supports at most 500 VMs per request."
        elif phase2_overcommit_ratio > 8.0:
            phase2_error = (
                "The scenario requires a CPU overcommit ratio above the proposed optimizer's supported maximum of 8; "
                "it was not run with a different capacity assumption."
            )
        else:
            phase2_started = time.perf_counter()
            try:
                phase2_service = self.phase2_service_provider()
                phase2_result = phase2_service.run_optimization(
                    scenario.decode()["phase2_request"]
                )
                if (
                    phase2_result.get("simulation_only") is not True
                    or phase2_result.get("physical_servers_modified") is not False
                ):
                    raise ConfigurationError(
                        "The proposed method did not confirm a simulation-only result; refusing to present a comparison."
                    )
                phase2_elapsed = (time.perf_counter() - phase2_started) * 1000.0
                phase2_metrics = self._phase2_metrics(phase2_result, phase2_elapsed)
            except Exception as exc:
                logger.exception("Phase 2 comparison run failed")
                phase2_elapsed = (time.perf_counter() - phase2_started) * 1000.0
                phase2_error = str(exc)
                phase2_result = None

        phase2_context = (
            phase2_result.get("forecast_and_anomaly_context", {})
            if phase2_result is not None
            else {}
        )
        live_forecasts = int(phase2_context.get("vms_with_live_phase2_forecasts", 0))
        if live_forecasts == vm_count and vm_count > 0:
            signal_note = (
                f"Calibrated forecasts were used for all {vm_count} VMs; "
                f"{phase2_context.get('vms_with_live_iforest_anomaly', 0)} VMs also received detector results."
            )
        elif live_forecasts:
            signal_note = (
                f"Calibrated forecasts were used for {live_forecasts} of {vm_count} VMs; "
                f"{phase2_context.get('vms_using_observed_fallback', 0)} used observed-utilization fallback."
            )
        elif phase2_result is not None:
            signal_note = (
                "No valid feature vectors were available; Proposed AI Implementation ran with the explicitly "
                "reported observed-utilization fallback."
            )
        else:
            signal_note = phase2_error or "Proposed AI Implementation did not run."
        anomaly_note = phase2_context.get("anomaly_detector_note")
        if anomaly_note:
            signal_note = f"{signal_note} {anomaly_note}"

        status = (
            "completed"
            if phase1_result is not None and phase2_result is not None
            else "partial_failure"
            if phase1_result is not None or phase2_result is not None
            else "failed"
        )
        phase1_energy = phase1_metrics.energy_kwh if phase1_metrics else None
        phase2_energy = phase2_metrics.energy_kwh if phase2_metrics else None
        can_compare_energy = phase1_energy is not None and phase2_energy is not None
        energy_difference = (
            phase2_energy - phase1_energy if can_compare_energy else None
        )
        energy_reduction_defined = bool(can_compare_energy and phase1_energy > 0.0)
        energy_reduction_pct = (
            -energy_difference / phase1_energy * 100.0
            if energy_reduction_defined and energy_difference is not None
            else None
        )
        if not can_compare_energy:
            interpretation = "Comparison incomplete; both modeled energy results are required."
        elif energy_difference is not None and energy_difference < 0.0:
            interpretation = (
                f"Proposed AI Implementation used {abs(energy_difference):.6f} kWh less modeled energy in this scenario."
            )
        elif energy_difference is not None and energy_difference > 0.0:
            interpretation = (
                f"Proposed AI Implementation used {energy_difference:.6f} kWh more modeled energy in this scenario."
            )
        else:
            interpretation = "Both implementations used the same modeled energy in this scenario."
        if not energy_reduction_defined and can_compare_energy:
            interpretation += " Percentage reduction is undefined because Existing Implementation energy is zero."

        return ComparisonRunResponse(
            comparison_id=uuid4().hex,
            status=status,
            scenario=ComparisonScenarioSummary(
                fingerprint=scenario.fingerprint,
                workload_mode=phase1_config.workload_mode,
                vm_count=vm_count,
                host_count=phase1_config.num_servers,
                evaluation_steps=steps,
                time_step_seconds=phase1_config.time_step_seconds,
                duration_seconds=steps * phase1_config.time_step_seconds,
                workload_provenance=workload_provenance,
                assumptions=assumptions,
                phase2_ai_signals_used=live_forecasts > 0,
                phase2_signal_note=signal_note,
            ),
            phase1=ComparisonMethodResult(
                status="completed" if phase1_result is not None else "failed",
                result=phase1_result,
                error=phase1_error,
                execution_time_ms=phase1_elapsed,
                common_metrics=phase1_metrics,
            ),
            phase2=ComparisonMethodResult(
                status="completed" if phase2_result is not None else "failed",
                result=phase2_result,
                error=phase2_error,
                execution_time_ms=phase2_elapsed,
                common_metrics=phase2_metrics,
            ),
            comparison={
                "phase1_energy_kwh": phase1_energy,
                "phase2_energy_kwh": phase2_energy,
                "energy_difference_kwh": energy_difference,
                "energy_reduction_pct": energy_reduction_pct,
                "energy_reduction_defined": energy_reduction_defined,
                "interpretation": interpretation,
            },
        )
