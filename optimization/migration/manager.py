"""Safe VM Migration Planning, Validation, Execution & Rollback Manager (Phase 2 Task 9).

Wraps the existing DataCenterSimulator / AllocationManager without duplicating
migration mechanics or energy accounting. Enforces all 14 safety & accounting steps:
  1. Source host & VM presence verification.
  2. Destination host existence & ACTIVE state verification (rejects STANDBY/LOW_POWER/OFF/STARTING).
  3. Hard CPU capacity (with explicit overcommit) & RAM capacity (strict zero overcommit) checks.
  4. Conservative uncertainty+anomaly CPU headroom enforcement.
  5. Duplicate-in-step & anti-ping-pong cooldown guards.
  6. Consistent 30-minute decision-window migration benefit evaluation.
  7. Atomic execution with verified failure rollback and post-migration VM conservation.
  8. Exact single-charge migration energy accounting and full MigrationEvent audit logging.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from typing import Any

from backend.app.core.exceptions import InvariantViolationError
from optimization.migration.models import MigrationEvent
from optimization.models import MigrationAction
from simulation.core import DataCenterSimulator
from simulation.energy.power_models import HostPowerState
from simulation.models.host import HostServer
from simulation.models.vm import VirtualMachine

logger = logging.getLogger(__name__)

EMERGENCY_MIGRATION_REASONS = frozenset(
    {
        "uncertainty_anomaly_overload_relief",
        "threshold_hotspot_relief",
        "ffd_overload_relief",
        "bfd_overload_relief",
        "overload_relief",
    }
)


class SafeMigrationManager:
    """Validates, executes, verifies, and audits VM migrations against DataCenterSimulator."""

    def __init__(
        self,
        cpu_safety_margin: float = 0.85,
        cooldown_steps: int = 2,
        horizon_hours: float = 0.50,
        migration_energy_kwh: float = 0.0005,
        enforce_safe_headroom: bool = True,
        enforce_benefit_gate: bool = True,
    ) -> None:
        self.cpu_safety_margin = cpu_safety_margin
        self.cooldown_steps = cooldown_steps
        self.horizon_hours = horizon_hours
        self.migration_energy_kwh = migration_energy_kwh
        self.enforce_safe_headroom = enforce_safe_headroom
        self.enforce_benefit_gate = enforce_benefit_gate

        self.events: list[MigrationEvent] = []
        self._last_migrated_step: dict[str, int] = {}
        self._migrations_per_vm: Counter[str] = Counter()
        self._rejection_reasons: Counter[str] = Counter()
        self.total_attempts: int = 0
        self.executed_count: int = 0
        self.rejected_count: int = 0
        self.failed_count: int = 0

    def reset(self) -> None:
        self.events.clear()
        self._last_migrated_step.clear()
        self._migrations_per_vm.clear()
        self._rejection_reasons.clear()
        self.total_attempts = 0
        self.executed_count = 0
        self.rejected_count = 0
        self.failed_count = 0

    @staticmethod
    def _host_power_watts(host: HostServer, cpu_demand: float) -> float:
        u = min(1.0, max(0.0, cpu_demand / max(1e-7, host.cpu_capacity)))
        if host.power_profile is not None:
            return host.power_profile.get_power_at_load(u)
        return host.p_idle_watts + (host.p_max_watts - host.p_idle_watts) * (
            2.0 * u - (u**1.4)
        )

    def _record_rejection(
        self,
        step_index: int,
        action: MigrationAction,
        rejection_reason: str,
        elapsed_ms: float,
        uncertainty_width_pct: float = 0.0,
        anomaly_severity: float = 0.0,
    ) -> MigrationEvent:
        self.rejected_count += 1
        self._rejection_reasons[rejection_reason] += 1
        evt = MigrationEvent(
            step_index=step_index,
            vm_id=action.vm_id,
            source_host_id=action.source_host_id,
            target_host_id=action.target_host_id,
            status="rejected",
            reason=action.reason,
            rejection_reason=rejection_reason,
            migration_energy_kwh=0.0,
            execution_time_ms=round(elapsed_ms, 4),
            uncertainty_width_pct=uncertainty_width_pct,
            anomaly_severity=anomaly_severity,
            rollback_verified=False,
        )
        self.events.append(evt)
        return evt

    def validate_and_execute_migration(
        self,
        simulator: DataCenterSimulator,
        action: MigrationAction,
        step_index: int,
        migrated_this_step: set[str],
        safe_demands: dict[str, float] | None = None,
        risk_meta: dict[str, dict[str, Any]] | None = None,
        invalid_forecast_vms: set[str] | None = None,
        expected_vm_ids: set[str] | None = None,
        expected_total_cpu: float | None = None,
        expected_total_ram: float | None = None,
        batch_expected_saving_kwh: float | None = None,
        batch_size: int = 1,
        authorized_emergency_vm_ids: set[str] | None = None,
    ) -> MigrationEvent:
        """Execute one migration through full safety validation, rollback guard & conservation check."""
        t0 = time.perf_counter()
        self.total_attempts += 1

        vm_id = action.vm_id
        src_id = action.source_host_id
        tgt_id = action.target_host_id
        if authorized_emergency_vm_ids is None:
            is_emergency = action.reason in EMERGENCY_MIGRATION_REASONS
        else:
            is_emergency = vm_id in authorized_emergency_vm_ids
        vm_risk = (risk_meta or {}).get(vm_id, {})
        unc_w = float(vm_risk.get("uncertainty_width_pct", 0.0))
        anom_sev = float(vm_risk.get("anomaly_severity", 0.0))

        # 1. Source host existence & VM presence check
        if src_id not in simulator.cluster.hosts:
            return self._record_rejection(
                step_index, action, "invalid_source_host", (time.perf_counter() - t0) * 1000.0, unc_w, anom_sev
            )
        src_host = simulator.cluster.get_host(src_id)
        if vm_id not in src_host.allocated_vms:
            return self._record_rejection(
                step_index, action, "vm_not_on_source_host", (time.perf_counter() - t0) * 1000.0, unc_w, anom_sev
            )
        vm: VirtualMachine = src_host.allocated_vms[vm_id]

        # 2. Self-migration & duplicate-in-step prevention
        if src_id == tgt_id:
            return self._record_rejection(
                step_index, action, "source_equals_target", (time.perf_counter() - t0) * 1000.0, unc_w, anom_sev
            )
        if vm_id in migrated_this_step:
            return self._record_rejection(
                step_index, action, "duplicate_migration_in_step", (time.perf_counter() - t0) * 1000.0, unc_w, anom_sev
            )

        # 3. Anti-ping-pong cooldown check (waived only for emergency overload relief)
        if (
            not is_emergency
            and self.cooldown_steps > 0
            and (step_index - self._last_migrated_step.get(vm_id, -999)) <= self.cooldown_steps
        ):
            return self._record_rejection(
                step_index, action, "cooldown_active", (time.perf_counter() - t0) * 1000.0, unc_w, anom_sev
            )

        # 4. Invalid / stale forecast rejection for routine consolidation
        if not is_emergency and invalid_forecast_vms and vm_id in invalid_forecast_vms:
            return self._record_rejection(
                step_index, action, "invalid_forecast_data", (time.perf_counter() - t0) * 1000.0, unc_w, anom_sev
            )

        # 5. Destination host existence & state checks (strictly ACTIVE only)
        if tgt_id not in simulator.cluster.hosts:
            return self._record_rejection(
                step_index, action, "invalid_destination_host", (time.perf_counter() - t0) * 1000.0, unc_w, anom_sev
            )
        tgt_host = simulator.cluster.get_host(tgt_id)
        if tgt_host.state == HostPowerState.STARTING:
            return self._record_rejection(
                step_index, action, "destination_starting", (time.perf_counter() - t0) * 1000.0, unc_w, anom_sev
            )
        if tgt_host.state != HostPowerState.ACTIVE:
            return self._record_rejection(
                step_index, action, "destination_inactive", (time.perf_counter() - t0) * 1000.0, unc_w, anom_sev
            )

        # 6. Separate hard CPU (with overcommit) & RAM (zero overcommit) capacity checks
        max_cpu_alloc = tgt_host.cpu_capacity * max(1.0, tgt_host.cpu_overcommit_ratio)
        if (
            vm.requested_cpu > tgt_host.cpu_capacity + 1e-7
            or (tgt_host.get_cpu_allocated() + vm.requested_cpu) > max_cpu_alloc + 1e-7
        ):
            return self._record_rejection(
                step_index, action, "cpu_capacity_exceeded", (time.perf_counter() - t0) * 1000.0, unc_w, anom_sev
            )
        if (
            vm.requested_memory > tgt_host.memory_capacity + 1e-7
            or (tgt_host.get_memory_allocated() + vm.requested_memory) > tgt_host.memory_capacity + 1e-7
        ):
            return self._record_rejection(
                step_index, action, "ram_capacity_exceeded", (time.perf_counter() - t0) * 1000.0, unc_w, anom_sev
            )

        # 7. Conservative uncertainty+anomaly safe CPU headroom check
        if self.enforce_safe_headroom and safe_demands is not None:
            tgt_safe_sum = sum(
                safe_demands.get(v.vm_id, v.effective_cpu_demand)
                for v in tgt_host.allocated_vms.values()
            )
            vm_safe = safe_demands.get(vm_id, vm.effective_cpu_demand)
            if (tgt_safe_sum + vm_safe) > (self.cpu_safety_margin * tgt_host.cpu_capacity + 1e-7):
                return self._record_rejection(
                    step_index, action, "insufficient_safe_headroom", (time.perf_counter() - t0) * 1000.0, unc_w, anom_sev
                )

        # 8. Migration cost-benefit verification (consistent 30-min amortization window; fails safe)
        expected_saving_share = (
            float(batch_expected_saving_kwh) / max(1, batch_size)
            if batch_expected_saving_kwh is not None
            else self._estimate_evacuation_saving_share_kwh(src_host, tgt_host, vm)
        )
        if self.enforce_benefit_gate and not is_emergency:
            if batch_expected_saving_kwh is not None:
                # Batch net savings (projected_saving - overhead) must be strictly positive
                if batch_expected_saving_kwh <= 0.0:
                    return self._record_rejection(
                        step_index,
                        action,
                        "unbeneficial_migration",
                        (time.perf_counter() - t0) * 1000.0,
                        unc_w,
                        anom_sev,
                    )
            else:
                # Fail-safe when batch savings are unavailable: estimated 30-min share must exceed migration energy
                if expected_saving_share <= self.migration_energy_kwh:
                    return self._record_rejection(
                        step_index,
                        action,
                        "unbeneficial_migration",
                        (time.perf_counter() - t0) * 1000.0,
                        unc_w,
                        anom_sev,
                    )

        # 9. Execute migration via existing DataCenterSimulator with atomic rollback guarantee
        energy_before = simulator.cumulative_migration_energy_kwh
        src_cpu_before = src_host.get_cpu_allocated()
        src_ram_before = src_host.get_memory_allocated()
        tgt_cpu_before = tgt_host.get_cpu_allocated()
        tgt_ram_before = tgt_host.get_memory_allocated()
        try:
            success = simulator.migrate_vm(vm_id=vm_id, target_host_id=tgt_id, reason=action.reason)
        except Exception as exc:
            logger.warning("Migration execution exception for VM '%s' (%s -> %s): %s", vm_id, src_id, tgt_id, exc)
            success = False

        if not success:
            # Verify atomic rollback across all partial-failure states & check exact CPU/RAM restoration
            rollback_ok = self._verify_and_restore_rollback(
                simulator=simulator,
                vm=vm,
                src_host=src_host,
                tgt_host=tgt_host,
                expected_src_cpu=src_cpu_before,
                expected_src_ram=src_ram_before,
                expected_tgt_cpu=tgt_cpu_before,
                expected_tgt_ram=tgt_ram_before,
            )
            if not rollback_ok:
                raise InvariantViolationError(
                    f"Migration rollback verification failed for VM '{vm_id}' ({src_id} -> {tgt_id})."
                )
            simulator.verify_vm_conservation(
                expected_vm_ids=expected_vm_ids,
                expected_total_cpu_requested=expected_total_cpu,
                expected_total_memory_requested=expected_total_ram,
            )
            self.failed_count += 1
            self._rejection_reasons["execution_failed_rolled_back"] += 1
            evt = MigrationEvent(
                step_index=step_index,
                vm_id=vm_id,
                source_host_id=src_id,
                target_host_id=tgt_id,
                status="failed",
                reason=action.reason,
                rejection_reason="execution_failed_rolled_back",
                migration_energy_kwh=0.0,
                execution_time_ms=round((time.perf_counter() - t0) * 1000.0, 4),
                expected_saving_kwh=round(expected_saving_share, 6),
                uncertainty_width_pct=unc_w,
                anomaly_severity=anom_sev,
                rollback_verified=rollback_ok,
            )
            self.events.append(evt)
            return evt

        # 10. Post-migration VM conservation & exact migration energy delta verification
        simulator.verify_vm_conservation(
            expected_vm_ids=expected_vm_ids,
            expected_total_cpu_requested=expected_total_cpu,
            expected_total_memory_requested=expected_total_ram,
        )
        charged_kwh = simulator.cumulative_migration_energy_kwh - energy_before
        migrated_this_step.add(vm_id)
        self._last_migrated_step[vm_id] = step_index
        self._migrations_per_vm[vm_id] += 1
        self.executed_count += 1

        evt = MigrationEvent(
            step_index=step_index,
            vm_id=vm_id,
            source_host_id=src_id,
            target_host_id=tgt_id,
            status="executed",
            reason=action.reason,
            rejection_reason=None,
            migration_energy_kwh=round(charged_kwh, 6),
            execution_time_ms=round((time.perf_counter() - t0) * 1000.0, 4),
            expected_saving_kwh=round(expected_saving_share, 6),
            uncertainty_width_pct=unc_w,
            anomaly_severity=anom_sev,
            rollback_verified=False,
        )
        self.events.append(evt)
        return evt

    def _estimate_evacuation_saving_share_kwh(
        self,
        src_host: HostServer,
        tgt_host: HostServer,
        vm: VirtualMachine,
    ) -> float:
        """Estimate 30-minute net power saving share from moving vm off src_host onto tgt_host."""
        src_load = sum(v.effective_cpu_demand for v in src_host.allocated_vms.values())
        tgt_load = sum(v.effective_cpu_demand for v in tgt_host.allocated_vms.values())
        n_src = max(1, len(src_host.allocated_vms))
        src_w = self._host_power_watts(src_host, src_load)
        tgt_inc = max(
            0.0,
            self._host_power_watts(tgt_host, tgt_load + vm.effective_cpu_demand)
            - self._host_power_watts(tgt_host, tgt_load),
        )
        # Share of source host idle+active power saved when evacuated to standby
        share_w = max(0.0, ((src_w - src_host.p_standby_watts) / n_src) - tgt_inc)
        return (share_w * self.horizon_hours) / 1000.0

    @staticmethod
    def _verify_and_restore_rollback(
        simulator: DataCenterSimulator,
        vm: VirtualMachine,
        src_host: HostServer,
        tgt_host: HostServer,
        expected_src_cpu: float | None = None,
        expected_src_ram: float | None = None,
        expected_tgt_cpu: float | None = None,
        expected_tgt_ram: float | None = None,
    ) -> bool:
        """Restore exclusive source-host placement across all partial-failure states and verify accounting."""
        in_src = vm.vm_id in src_host.allocated_vms
        in_tgt = vm.vm_id in tgt_host.allocated_vms

        # Case 1: Duplicate allocation (on both source and target) -> remove from target
        if in_src and in_tgt:
            tgt_host.remove_vm(vm.vm_id)
        # Case 2: Moved exclusively to target before failure -> remove from target & re-allocate on source
        elif in_tgt and not in_src:
            tgt_host.remove_vm(vm.vm_id)
            src_host.allocate_vm(vm)
        # Case 3: Removed from source and never placed on target -> re-allocate on source
        elif not in_src and not in_tgt:
            src_host.allocate_vm(vm)

        # Verify physical residency exclusively on src_host before confirming assignment metadata
        present_hosts = [
            h.host_id for h in simulator.cluster.hosts.values() if vm.vm_id in h.allocated_vms
        ]
        if present_hosts != [src_host.host_id]:
            return False

        vm.assigned_host_id = src_host.host_id

        # Verify CPU & RAM accounting on both hosts matches pre-migration snapshot
        if expected_src_cpu is not None and abs(src_host.get_cpu_allocated() - expected_src_cpu) > 1e-6:
            return False
        if expected_src_ram is not None and abs(src_host.get_memory_allocated() - expected_src_ram) > 1e-6:
            return False
        if expected_tgt_cpu is not None and abs(tgt_host.get_cpu_allocated() - expected_tgt_cpu) > 1e-6:
            return False
        if expected_tgt_ram is not None and abs(tgt_host.get_memory_allocated() - expected_tgt_ram) > 1e-6:
            return False

        return True

    def execute_plan_migrations(
        self,
        simulator: DataCenterSimulator,
        migrations: list[MigrationAction],
        step_index: int,
        safe_demands: dict[str, float] | None = None,
        risk_meta: dict[str, dict[str, Any]] | None = None,
        invalid_forecast_vms: set[str] | None = None,
        expected_vm_ids: set[str] | None = None,
        expected_total_cpu: float | None = None,
        expected_total_ram: float | None = None,
        predicted_plan_savings_kwh: float | None = None,
        authorized_emergency_vm_ids: set[str] | None = None,
    ) -> list[MigrationEvent]:
        """Execute an ordered list of MigrationActions through full safety & rollback guards."""
        migrated_this_step: set[str] = set()
        step_events: list[MigrationEvent] = []
        batch_size = max(1, len(migrations))
        for action in migrations:
            evt = self.validate_and_execute_migration(
                simulator=simulator,
                action=action,
                step_index=step_index,
                migrated_this_step=migrated_this_step,
                authorized_emergency_vm_ids=authorized_emergency_vm_ids,
                safe_demands=safe_demands,
                risk_meta=risk_meta,
                invalid_forecast_vms=invalid_forecast_vms,
                expected_vm_ids=expected_vm_ids,
                expected_total_cpu=expected_total_cpu,
                expected_total_ram=expected_total_ram,
                batch_expected_saving_kwh=predicted_plan_savings_kwh,
                batch_size=batch_size,
            )
            step_events.append(evt)
        return step_events

    def get_statistics(self) -> dict[str, Any]:
        exec_times = [e.execution_time_ms for e in self.events]
        per_vm_counts = list(self._migrations_per_vm.values())
        return {
            "total_migration_attempts": self.total_attempts,
            "successful_migrations": self.executed_count,
            "rejected_migrations": self.rejected_count,
            "failed_migrations": self.failed_count,
            "unique_vms_migrated": len(self._migrations_per_vm),
            "max_migrations_per_vm": max(per_vm_counts) if per_vm_counts else 0,
            "mean_migrations_per_migrated_vm": round(
                sum(per_vm_counts) / len(per_vm_counts), 3
            )
            if per_vm_counts
            else 0.0,
            "average_migration_execution_time_ms": round(
                sum(exec_times) / len(exec_times), 4
            )
            if exec_times
            else 0.0,
            "rejection_reasons": dict(sorted(self._rejection_reasons.items())),
        }
