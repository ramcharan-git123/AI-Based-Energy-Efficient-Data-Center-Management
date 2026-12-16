"""Integrated VM Consolidation & Migration Orchestrator (Phase 2 Task 9).

Coordinates the complete closed-loop virtual data center consolidation workflow
on top of existing Task 7 forecasting/anomaly contracts, Task 8 multi-objective
optimization, and the verified DataCenterSimulator:

  1. Workload observation at decision time t.
  2. Causal forecast, uncertainty & anomaly retrieval via ForecastContextBuilder.
  3. Multi-objective optimization decision via UncertaintyAnomalyOptimizer (or any BaseOptimizer).
  4. Safe host wake-up via HostLifecycleManager (respecting 60s STARTING delay).
  5. Safe VM migration planning, validation, execution & rollback via SafeMigrationManager.
  6. Safe post-evacuation host power-down via HostLifecycleManager.
  7. Post-step VM conservation, CPU/RAM capacity & inactive-host invariant checks.
  8. Realized next-step workload execution over [t, t+1) & unified Task 8 energy/power/SLA metrics.
"""

from __future__ import annotations

import logging
from typing import Any

from ml.data.specpower_loader import ServerPowerProfile, get_reference_r640_profile
from ml.forecasting.integration import UnifiedForecastProvider, UnifiedPredictionRecord
from optimization.algorithms.base import BaseOptimizer
from optimization.algorithms.uncertainty_anomaly import UncertaintyAnomalyOptimizer
from optimization.migration.forecast_guard import ForecastContextBuilder
from optimization.migration.lifecycle import HostLifecycleManager
from optimization.migration.manager import EMERGENCY_MIGRATION_REASONS, SafeMigrationManager
from optimization.migration.models import (
    ConsolidationOrchestratorConfig,
    StepOrchestrationRecord,
)
from optimization.models import MultiObjectiveWeights
from optimization.multi_objective import MultiObjectiveEvaluator, NormalizationReferences
from optimization.phase2_benchmark import _count_host_startups_and_shutdowns
from simulation.core import DataCenterSimulator
from simulation.energy.power_models import HostPowerState
from simulation.models.cluster import DataCenterCluster
from simulation.models.vm import VirtualMachine

logger = logging.getLogger(__name__)


class ConsolidationOrchestrator:
    """Modular end-to-end VM consolidation, migration, and host lifecycle orchestrator."""

    def __init__(
        self,
        simulator: DataCenterSimulator,
        vms: dict[str, VirtualMachine],
        optimizer: BaseOptimizer | None = None,
        forecast_builder: ForecastContextBuilder | None = None,
        migration_manager: SafeMigrationManager | None = None,
        lifecycle_manager: HostLifecycleManager | None = None,
        config: ConsolidationOrchestratorConfig | None = None,
        evaluator: MultiObjectiveEvaluator | None = None,
    ) -> None:
        self.simulator = simulator
        self.vms = vms
        self.config = config or ConsolidationOrchestratorConfig()

        opt_cfg = self.config.optimizer_config
        self.evaluator = evaluator or MultiObjectiveEvaluator(
            weights=MultiObjectiveWeights(),
            references=NormalizationReferences(
                e_ref_kwh=10.0,
                sla_ref_magnitude=1.0,
                migrations_ref=float(max(50, len(vms))),
                transitions_ref=float(max(20, 2 * simulator.cluster.total_hosts)),
            ),
        )
        self.optimizer: BaseOptimizer = optimizer or UncertaintyAnomalyOptimizer(
            config=opt_cfg, evaluator=self.evaluator
        )
        self.forecast_builder = forecast_builder or ForecastContextBuilder(
            provider=None,
            nominal_coverage=opt_cfg.nominal_coverage,
            primary_calibration_method="cqr" if opt_cfg.interval_strategy == "cqr" else "split_conformal",
            enforce_freshness=self.config.enforce_forecast_freshness,
            max_staleness_steps=self.config.max_forecast_staleness_steps,
        )
        self.migration_manager = migration_manager or SafeMigrationManager(
            cpu_safety_margin=opt_cfg.cpu_safety_margin,
            cooldown_steps=self.config.cooldown_steps,
            horizon_hours=opt_cfg.horizon_hours,
            migration_energy_kwh=self.config.hardware_spec.assumed_migration_energy_kwh,
            enforce_safe_headroom=self.config.enforce_safe_headroom_on_migration,
            enforce_benefit_gate=self.config.enforce_migration_benefit_gate,
        )
        self.lifecycle_manager = lifecycle_manager or HostLifecycleManager(
            idle_target_state=self.config.idle_target_state,
            horizon_hours=opt_cfg.horizon_hours,
            enforce_benefit_gate=self.config.enforce_transition_benefit_gate,
        )

        # Snapshot exact expected conservation totals at initialization
        self.expected_vm_ids: set[str] = set(vms.keys())
        self.expected_total_cpu: float = sum(v.requested_cpu for v in vms.values())
        self.expected_total_ram: float = sum(v.requested_memory for v in vms.values())

        # Audit counters
        self.step_records: list[StepOrchestrationRecord] = []
        self.vm_conservation_violations: int = 0
        self.cpu_capacity_violations: int = 0
        self.ram_capacity_violations: int = 0
        self.inactive_host_vm_violations: int = 0
        self.unplaced_vm_count: int = 0
        self.consolidation_attempts: int = 0
        self.consolidation_successes: int = 0

    @classmethod
    def from_window_data(
        cls,
        window_data: dict[str, Any],
        cluster_size: int,
        config: ConsolidationOrchestratorConfig | None = None,
        power_profile: ServerPowerProfile | None = None,
        forecast_provider: UnifiedForecastProvider | None = None,
        optimizer: BaseOptimizer | None = None,
        initial_standby_hosts: int = 0,
        preindexed_predictions: dict[tuple[int, int, str], dict[str, UnifiedPredictionRecord]]
        | None = None,
    ) -> ConsolidationOrchestrator:
        """Construct a ready-to-run orchestrator with identical deterministic round-robin placement."""
        cfg = config or ConsolidationOrchestratorConfig()
        hw = cfg.hardware_spec
        profile = power_profile or get_reference_r640_profile(None)

        cluster = DataCenterCluster.create(
            size=cluster_size,
            cpu_capacity=hw.cpu_cores_per_host,
            memory_capacity=hw.ram_gb_per_host,
            power_profile=profile,
            initial_state=HostPowerState.ACTIVE,
            cpu_overcommit_ratio=hw.cpu_overcommit_ratio,
        )
        for h in cluster.hosts.values():
            h.p_standby_watts = hw.assumed_standby_watts
            h.p_low_watts = hw.assumed_low_power_watts

        sim = DataCenterSimulator(
            cluster=cluster,
            time_step_seconds=hw.time_step_seconds,
            power_profile=profile,
            migration_energy_kwh=hw.assumed_migration_energy_kwh,
            startup_latency_sec=hw.assumed_startup_latency_sec,
            shutdown_latency_sec=hw.assumed_shutdown_latency_sec,
            enforce_startup_latency=hw.enforce_startup_latency,
            cpu_overcommit_ratio=hw.cpu_overcommit_ratio,
            random_seed=hw.random_seed,
        )

        # Put trailing reserve hosts into STANDBY if requested (e.g., tight-headroom activation scenario)
        host_ids = sorted(sim.cluster.hosts.keys())
        active_initial_ids = host_ids[: max(1, len(host_ids) - initial_standby_hosts)]
        for reserve_id in host_ids[len(active_initial_ids) :]:
            sim.transition_host(reserve_id, HostPowerState.STANDBY)
        # Reset transition accounting for initial standby setup so only operational transitions count
        sim.total_transitions_count = 0
        sim.cumulative_transition_energy_kwh = 0.0
        sim.cumulative_energy_kwh = 0.0
        for h in sim.cluster.hosts.values():
            h.step_transition_seconds = 0.0
            h.state_transition_history.clear()

        eval_steps = window_data["eval_steps"]
        first_loads = window_data["step_cpu_map"].get(eval_steps[0], {})
        vms: dict[str, VirtualMachine] = {}
        unplaced = 0

        for idx, spec in enumerate(window_data["vm_specs"]):
            vid = spec["vm_id"]
            vm = VirtualMachine(
                vm_id=vid,
                requested_cpu=spec["requested_cpu"],
                requested_memory=spec["requested_memory"],
                current_cpu_utilization=first_loads.get(vid, spec["initial_cpu_util"]),
                current_memory_utilization=1.0,
            )
            pref = active_initial_ids[idx % len(active_initial_ids)]
            placed = sim.allocate_vm(vm, target_host_id=pref, reason="initial_round_robin")
            if not placed:
                placed = sim.allocate_vm(vm, target_host_id=None, reason="initial_first_fit_fallback")
            if placed:
                vms[vid] = vm
            else:
                unplaced += 1

        opt_cfg = cfg.optimizer_config
        primary_cal = "cqr" if opt_cfg.interval_strategy == "cqr" else "split_conformal"
        f_builder = ForecastContextBuilder(
            provider=forecast_provider,
            nominal_coverage=opt_cfg.nominal_coverage,
            primary_calibration_method=primary_cal,
            enforce_freshness=cfg.enforce_forecast_freshness,
            max_staleness_steps=cfg.max_forecast_staleness_steps,
            preindexed_predictions=preindexed_predictions,
        )
        orch = cls(
            simulator=sim,
            vms=vms,
            optimizer=optimizer,
            forecast_builder=f_builder,
            config=cfg,
        )
        orch.unplaced_vm_count = unplaced
        return orch

    def verify_post_step_invariants(self) -> None:
        """Assert hard VM conservation, capacity limits, and inactive-host isolation."""
        try:
            self.simulator.verify_vm_conservation(
                expected_vm_ids=self.expected_vm_ids,
                expected_total_cpu_requested=self.expected_total_cpu,
                expected_total_memory_requested=self.expected_total_ram,
            )
        except Exception:
            self.vm_conservation_violations += 1
            raise

        for h in self.simulator.cluster.hosts.values():
            if h.state != HostPowerState.ACTIVE and h.allocated_vms:
                self.inactive_host_vm_violations += 1
            if h.get_cpu_allocated() > h.cpu_capacity * max(1.0, h.cpu_overcommit_ratio) + 1e-6:
                self.cpu_capacity_violations += 1
            if h.get_memory_allocated() > h.memory_capacity + 1e-6:
                self.ram_capacity_violations += 1

    def run_step(
        self,
        step_index: int,
        observed_cpu_t: dict[str, float],
        realized_cpu_t_plus_1: dict[str, float],
        override_multi_horizon: dict[int, dict[str, UnifiedPredictionRecord]] | None = None,
    ) -> StepOrchestrationRecord:
        """Execute one complete causal observe -> forecast -> optimize -> migrate -> lifecycle -> step cycle."""
        # 1. Workload observation strictly at decision time t
        loads_t = {vid: observed_cpu_t.get(vid, 0.0) for vid in self.vms}
        self.simulator.update_vm_loads(loads_t)

        # 2. Forecast & anomaly retrieval with freshness & validity guard
        f_ctx = self.forecast_builder.build_step_context(
            step_index=step_index,
            active_vm_ids=self.expected_vm_ids,
            override_multi_horizon=override_multi_horizon,
        )

        # 3. Optimization decision (snapshot optimizer cooldown state so rejected/failed migrations
        #    never create false cooldowns in the optimizer)
        prev_opt_cooldown: dict[str, int] | None = (
            dict(self.optimizer._last_migrated_step)
            if hasattr(self.optimizer, "_last_migrated_step")
            else None
        )
        plan = self.optimizer.optimize_step(
            cluster=self.simulator.cluster,
            step_index=step_index,
            vms=self.vms,
            workload_context=f_ctx.workload_context,
        )

        # Defensive fallback rule: if forecast guard triggered, permit emergency overload relief & wakeups
        # only — block aggressive routine consolidation migrations and shutdowns.
        migrations_to_run = list(plan.migrations)
        transitions_to_run = list(plan.transitions)
        if f_ctx.fallback_triggered and self.config.block_consolidation_on_fallback:
            migrations_to_run = [
                m for m in migrations_to_run if m.reason in EMERGENCY_MIGRATION_REASONS
            ]
            transitions_to_run = [
                t for t in transitions_to_run if t.target_state == HostPowerState.ACTIVE
            ]

        # Extract safe demands & anomaly risk metadata when UncertaintyAnomalyOptimizer is active
        safe_demands: dict[str, float] | None = None
        risk_meta: dict[str, dict[str, Any]] | None = None
        if isinstance(self.optimizer, UncertaintyAnomalyOptimizer):
            _, safe_demands, risk_meta = self.optimizer._compute_vm_demands_and_risk(
                self.vms, f_ctx.workload_context
            )

        # Snapshot non-empty hosts before migrations so we know which hosts were freshly evacuated
        previously_non_empty = {
            h.host_id
            for h in self.simulator.cluster.hosts.values()
            if h.state == HostPowerState.ACTIVE and len(h.allocated_vms) > 0
        }

        # 4. Execute host wake-ups first (respecting 60s STARTING delay)
        wake_events = self.lifecycle_manager.execute_wakeups(
            self.simulator, transitions_to_run, step_index
        )

        # 5. Execute safe validated VM migrations
        planned_consol_sources = {
            m.source_host_id
            for m in migrations_to_run
            if m.reason not in EMERGENCY_MIGRATION_REASONS
        }
        self.consolidation_attempts += len(planned_consol_sources)

        mig_events = self.migration_manager.execute_plan_migrations(
            simulator=self.simulator,
            migrations=migrations_to_run,
            step_index=step_index,
            safe_demands=safe_demands,
            risk_meta=risk_meta,
            invalid_forecast_vms=f_ctx.invalid_vm_ids | f_ctx.stale_vm_ids,
            expected_vm_ids=self.expected_vm_ids,
            expected_total_cpu=self.expected_total_cpu,
            expected_total_ram=self.expected_total_ram,
            predicted_plan_savings_kwh=(
                plan.predicted_energy_savings_kwh
                if isinstance(self.optimizer, UncertaintyAnomalyOptimizer)
                else None
            ),
        )

        # Synchronize optimizer cooldown state strictly to actually executed migrations
        if prev_opt_cooldown is not None and hasattr(self.optimizer, "_last_migrated_step"):
            synced_cooldown = dict(prev_opt_cooldown)
            for evt in mig_events:
                if evt.status == "executed":
                    synced_cooldown[evt.vm_id] = step_index
            self.optimizer._last_migrated_step = synced_cooldown

        # Identify freshly evacuated active hosts
        evacuated_this_step = {
            hid
            for hid in previously_non_empty
            if len(self.simulator.cluster.get_host(hid).allocated_vms) == 0
        }
        self.consolidation_successes += len(evacuated_this_step & planned_consol_sources)

        # 6. Execute post-evacuation host power-down transitions safely
        down_events = self.lifecycle_manager.execute_powerdowns(
            self.simulator, transitions_to_run, step_index, evacuated_host_ids=evacuated_this_step
        )

        # 7. Post-step invariant verification
        self.verify_post_step_invariants()

        # 8. Execute realized next-step workload [t, t+1) (strictly causal: optimizer never saw t+1)
        next_loads = {vid: realized_cpu_t_plus_1.get(vid, 0.0) for vid in self.vms}
        step_m = self.simulator.step(vm_load_updates=next_loads)

        all_trans_evts = wake_events + down_events
        rec = StepOrchestrationRecord(
            step_index=int(step_index),
            active_hosts=int(step_m.active_hosts),
            starting_hosts=int(step_m.starting_hosts),
            standby_hosts=int(step_m.standby_hosts),
            low_power_hosts=int(step_m.low_power_hosts),
            off_hosts=int(step_m.off_hosts),
            mean_cpu_utilization=round(float(step_m.mean_cpu_utilization), 4),
            mean_memory_utilization=round(float(step_m.mean_memory_utilization), 4),
            instantaneous_power_watts=float(step_m.instantaneous_power_watts),
            cumulative_energy_kwh=float(step_m.cumulative_energy_kwh),
            migration_attempts=len(mig_events),
            migrations_executed=sum(1 for e in mig_events if e.status == "executed"),
            migrations_rejected=sum(1 for e in mig_events if e.status == "rejected"),
            migrations_failed=sum(1 for e in mig_events if e.status == "failed"),
            hosts_evacuated=len(evacuated_this_step),
            transitions_executed=sum(1 for e in all_trans_evts if e.status == "executed"),
            transitions_rejected=sum(1 for e in all_trans_evts if e.status == "rejected"),
            cpu_oversubscribed_hosts=int(step_m.cpu_oversubscribed_hosts),
            ram_oversubscribed_hosts=int(step_m.ram_oversubscribed_hosts),
            cpu_sla_violation_magnitude=float(step_m.cpu_sla_violation_magnitude),
            forecast_fallback_triggered=f_ctx.fallback_triggered,
            anomaly_flagged_vms=f_ctx.anomaly_flagged_vms,
        )
        self.step_records.append(rec)
        return rec

    def run_trace(
        self,
        eval_steps: list[int],
        step_cpu_map: dict[int, dict[str, float]],
    ) -> list[StepOrchestrationRecord]:
        """Run the full closed-loop orchestration across sequential evaluation steps."""
        if hasattr(self.optimizer, "reset_state"):
            self.optimizer.reset_state()
        records: list[StepOrchestrationRecord] = []
        for s in eval_steps:
            obs_t = step_cpu_map.get(s, {})
            realized_next = step_cpu_map.get(s + 1, obs_t)
            records.append(self.run_step(s, obs_t, realized_next))
        return records

    def get_summary(self, static_reference_energy_kwh: float | None = None) -> dict[str, Any]:
        """Return complete Task 9 metrics aligned with Task 8's energy, power, and SLA definitions."""
        df = self.simulator.get_metrics_dataframe()
        n_steps = len(df)
        duration_hours = max(1e-9, (n_steps * self.simulator.time_step_seconds) / 3600.0)

        total_e = float(self.simulator.cumulative_energy_kwh)
        run_e = float(self.simulator.cumulative_running_energy_kwh)
        trans_e = float(self.simulator.cumulative_transition_energy_kwh)
        mig_e = float(self.simulator.cumulative_migration_energy_kwh)

        avg_run_w = (run_e * 1000.0) / duration_hours
        eff_tot_w = (total_e * 1000.0) / duration_hours

        ref_e = static_reference_energy_kwh if static_reference_energy_kwh is not None else total_e
        energy_red_pct = ((ref_e - total_e) / ref_e) * 100.0 if ref_e > 1e-9 else 0.0

        startups, shutdowns = _count_host_startups_and_shutdowns(self.simulator.cluster)
        mig_stats = self.migration_manager.get_statistics()
        life_stats = self.lifecycle_manager.get_statistics()

        consol_rate = (
            (self.consolidation_successes / self.consolidation_attempts) * 100.0
            if self.consolidation_attempts > 0
            else 100.0
        )

        return {
            "optimizer_name": self.optimizer.name,
            "steps_executed": n_steps,
            "simulated_duration_hours": round(duration_hours, 4),
            "migration": {
                **mig_stats,
                "migration_energy_kwh": round(mig_e, 6),
            },
            "consolidation": {
                "evacuated_hosts": life_stats["evacuated_hosts_count"],
                "mean_active_hosts": round(float(df["active_hosts"].mean()), 3) if n_steps else 0.0,
                "final_active_hosts": int(self.simulator.cluster.active_hosts_count),
                "final_starting_hosts": int(self.simulator.cluster.starting_hosts_count),
                "final_standby_hosts": int(self.simulator.cluster.standby_hosts_count),
                "final_low_power_hosts": int(self.simulator.cluster.low_power_hosts_count),
                "final_off_hosts": int(self.simulator.cluster.off_hosts_count),
                "average_host_cpu_utilization_pct": round(
                    float(df["mean_cpu_utilization"].mean()) * 100.0, 2
                )
                if n_steps
                else 0.0,
                "average_host_ram_allocation_pct": round(
                    float(df["mean_memory_utilization"].mean()) * 100.0, 2
                )
                if n_steps
                else 0.0,
                "host_startups": startups,
                "host_shutdowns": shutdowns,
                "executed_transitions": life_stats["executed_transitions"],
                "rejected_transitions": life_stats["rejected_transitions"],
                "deferred_transitions": life_stats["deferred_transitions"],
                "consolidation_attempts": self.consolidation_attempts,
                "consolidation_successes": self.consolidation_successes,
                "consolidation_success_rate_pct": round(consol_rate, 2),
            },
            "safety": {
                "vm_conservation_violations": self.vm_conservation_violations,
                "cpu_capacity_violations": self.cpu_capacity_violations,
                "ram_capacity_violations": self.ram_capacity_violations,
                "inactive_host_vm_violations": self.inactive_host_vm_violations,
                "failed_state_transitions": life_stats["rejected_transitions"],
                "cpu_sla_violations": int(df["cpu_oversubscribed_hosts"].sum()) if n_steps else 0,
                "cpu_sla_violation_magnitude": round(
                    float(df["cpu_sla_violation_magnitude"].sum()), 4
                )
                if n_steps
                else 0.0,
                "ram_sla_violations": int(df["ram_oversubscribed_hosts"].sum()) if n_steps else 0,
                "unplaced_vm_count": self.unplaced_vm_count,
                "forecast_fallback_events": len(self.forecast_builder.audit_events),
            },
            "energy": {
                "running_energy_kwh": round(run_e, 6),
                "migration_energy_kwh": round(mig_e, 6),
                "transition_energy_kwh": round(trans_e, 6),
                "total_energy_kwh": round(total_e, 6),
                "energy_savings_kwh": round(ref_e - total_e, 6),
                "energy_reduction_pct": round(energy_red_pct, 3),
                "average_running_power_watts": round(avg_run_w, 2),
                "effective_average_total_power_watts": round(eff_tot_w, 2),
                "mean_instantaneous_power_watts": round(
                    float(df["instantaneous_power_watts"].mean()), 2
                )
                if n_steps
                else 0.0,
            },
            "lifecycle_rejection_reasons": life_stats["rejection_reasons"],
            "step_records": [r.to_dict() for r in self.step_records],
            "migration_events_count": len(self.migration_manager.events),
            "lifecycle_events_count": len(self.lifecycle_manager.events),
            "forecast_audit_events": [e.to_dict() for e in self.forecast_builder.audit_events],
        }


def compute_summary_without_steps(summary: dict[str, Any]) -> dict[str, Any]:
    """Return compact JSON summary excluding bulky per-step records."""
    return {k: v for k, v in summary.items() if k != "step_records"}
