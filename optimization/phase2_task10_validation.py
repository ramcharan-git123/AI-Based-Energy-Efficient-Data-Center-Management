"""Phase 2 Task 10 — Comprehensive CPU-Bound, Adaptive Baseline, Sensitivity, Heterogeneous & Statistical Validation Engine.

Implements Stages 1, 2, 3, 4, 5, and 7 of Task 10 while strictly preserving all committed
Task 1–9 and Task 10A.2 functionality and scientific-integrity invariants:

- Verified SPECpower_ssj2008 hardware profiles (never fabricated):
  1. Dell PowerEdge R640 (CSV line 183 / row 181): 56c, 192 GB measured RAM, 55.0–469.0 W.
  2. Supermicro SYS-1029U-TR4 (CSV line 1122): 56c, 384 GB measured RAM, 61.8–426.0 W.
  3. Dell PowerEdge R760 (CSV line 208): 64c, 512 GB measured RAM, 251.0–748.0 W.
  4. Controlled capacity-scaling approximation: R640 56c / simulated 512 GB RAM (+ optional
     explicitly modeled DRAM power offset, clearly flagged as non-measured).
- 9-algorithm comparison: Static, FFD, BFD, Threshold, IQR-MMT, MAD-MMT, LR-MMT,
  PredictiveEnergyAware (Uncalibrated P50/1.2x), and Proposed UncertaintyAnomalyOptimizer.
- Validation-only parameter selection (zero test-set tuning).
- Initial placement fairness modes (round_robin, distributed_load_balanced, seeded_random).
- Genuine 3-tier measured heterogeneous hardware cluster simulation.
- Paired statistical analysis across independent seeds and disjoint chronological windows.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats

from ml.data.specpower_loader import ServerPowerProfile
from ml.forecasting.integration import UnifiedForecastProvider
from optimization.algorithms.adaptive_threshold import (
    IQRMMTOptimizer,
    LRMMTOptimizer,
    MADMMTOptimizer,
)
from optimization.algorithms.base import BaseOptimizer
from optimization.algorithms.bfd import BFDOptimizer
from optimization.algorithms.ffd import FFDOptimizer
from optimization.algorithms.predictive import PredictiveEnergyAwareOptimizer
from optimization.algorithms.static import StaticAllocationOptimizer
from optimization.algorithms.threshold import ThresholdConsolidationOptimizer
from optimization.algorithms.uncertainty_anomaly import (
    UncertaintyAnomalyConfig,
    UncertaintyAnomalyOptimizer,
)
from optimization.metrics.sla_metrics import PDMAssumptions, SLAMetricsTracker
from optimization.models import MultiObjectiveWeights
from optimization.multi_objective import MultiObjectiveEvaluator, NormalizationReferences
from optimization.phase2_benchmark import (
    Phase2HardwareSpec,
    _count_host_startups_and_shutdowns,
    build_predictive_baseline_context,
    load_canonical_r640_profile,
    preindex_forecast_provider,
)
from simulation.core import DataCenterSimulator
from simulation.energy.power_models import HostPowerState
from simulation.models.cluster import DataCenterCluster
from simulation.models.host import HostServer
from simulation.models.vm import VirtualMachine

# ---------------------------------------------------------------------------
# 1. Verified SPECpower Hardware Profiles (Explicit Measured vs Simulated Provenance)
# ---------------------------------------------------------------------------


def get_supermicro_1029u_tr4_profile() -> ServerPowerProfile:
    """Verified SPECpower_ssj2008 CSV line 1122: Supermicro SYS-1029U-TR4 (56c, 384 GB RAM)."""
    return ServerPowerProfile(
        vendor="Supermicro Inc.",
        system_name="SYS-1029U-TR4",
        benchmark_result="11564",
        processor_name="Intel Xeon Platinum 8280L 2.70GHz",
        processor_mhz=2700.0,
        total_cores=56,
        total_chips=2,
        threads_per_core=2,
        active_idle_watts=61.8,
        load_watts={
            10: 128.0,
            20: 151.0,
            30: 172.0,
            40: 192.0,
            50: 214.0,
            60: 243.0,
            70: 277.0,
            80: 318.0,
            90: 359.0,
            100: 426.0,
        },
        ssj_ops={},
    )


def get_dell_r760_profile() -> ServerPowerProfile:
    """Verified SPECpower_ssj2008 CSV line 208: Dell PowerEdge R760 (64c, 512 GB RAM)."""
    return ServerPowerProfile(
        vendor="Dell Inc.",
        system_name="PowerEdge R760 (Intel Xeon Gold 6430, 2.1 GHz)",
        benchmark_result="18622",
        processor_name="Intel Xeon Gold 6430 2.1 GHz",
        processor_mhz=2100.0,
        total_cores=64,
        total_chips=2,
        threads_per_core=2,
        active_idle_watts=251.0,
        load_watts={
            10: 345.0,
            20: 374.0,
            30: 400.0,
            40: 428.0,
            50: 461.0,
            60: 497.0,
            70: 581.0,
            80: 729.0,
            90: 749.0,
            100: 748.0,
        },
        ssj_ops={},
    )


def apply_modeled_dram_power_offset(
    base_profile: ServerPowerProfile,
    dram_offset_watts: float,
) -> ServerPowerProfile:
    """Return a controlled capacity-scaling approximation with an explicit modeled DRAM offset.

    NOTE: This is NOT a measured SPECpower profile; dram_offset_watts is an explicit
    sensitivity assumption applied uniformly across active idle and 10..100% load points.
    """
    offset = float(dram_offset_watts)
    if abs(offset) < 1e-12:
        return base_profile
    return ServerPowerProfile(
        vendor=base_profile.vendor,
        system_name=f"{base_profile.system_name} (+{offset:.0f}W modeled DRAM)",
        benchmark_result=f"{base_profile.benchmark_result}_modeled_offset",
        processor_name=base_profile.processor_name,
        processor_mhz=base_profile.processor_mhz,
        total_cores=base_profile.total_cores,
        total_chips=base_profile.total_chips,
        threads_per_core=base_profile.threads_per_core,
        active_idle_watts=base_profile.active_idle_watts + offset,
        load_watts={k: v + offset for k, v in base_profile.load_watts.items()},
        ssj_ops=dict(base_profile.ssj_ops),
    )


@dataclass(frozen=True)
class HostTierSpec:
    """Specification for one hardware tier inside a homogeneous or heterogeneous cluster."""

    tier_name: str
    count: int
    cpu_cores: float
    ram_gb: float
    power_profile: ServerPowerProfile
    cpu_overcommit_ratio: float
    is_measured_hardware_config: bool
    provenance_note: str


def build_cluster_from_tiers(
    tiers: list[HostTierSpec],
    assumed_standby_watts: float = 9.5,
    assumed_low_power_watts: float = 12.0,
) -> DataCenterCluster:
    """Construct a deterministic homogeneous or heterogeneous DataCenterCluster."""
    hosts: dict[str, HostServer] = {}
    idx = 0
    for tier in tiers:
        for _ in range(tier.count):
            hid = f"host_{idx:03d}"
            hosts[hid] = HostServer(
                host_id=hid,
                cpu_capacity=float(tier.cpu_cores),
                memory_capacity=float(tier.ram_gb),
                power_profile=tier.power_profile,
                state=HostPowerState.ACTIVE,
                p_standby_watts=float(assumed_standby_watts),
                p_low_watts=float(assumed_low_power_watts),
                cpu_overcommit_ratio=float(tier.cpu_overcommit_ratio),
            )
            idx += 1
    return DataCenterCluster(hosts=hosts)


def analyze_workload_feasibility(
    window_data: dict[str, Any],
    tiers: list[HostTierSpec],
) -> dict[str, Any]:
    """Verify resource feasibility and classify the true binding constraint regime.

    Classification Rules (strictly separating provisioned vCPU allocation from realized
    dynamic CPU core demand):
      Let H_ram  = ceil(total_provisioned_ram_gb / mean_host_ram_gb)
      Let H_vcpu = ceil(total_requested_vcpus / mean_host_effective_vcpus)
      Let H_peak = ceil(peak_realized_cpu_cores / mean_host_physical_cores)
      Let H_avg  = ceil(avg_realized_cpu_cores / mean_host_physical_cores)
      Let H_cpu_max = max(H_vcpu, H_peak)

      - ram_bound: H_ram > H_cpu_max (provisioned RAM strictly requires the most hosts).
      - co_bound:  H_ram == H_cpu_max (RAM and CPU/vCPU constraints bind at the same host count).
      - dynamic_cpu_bound: H_peak > H_ram and H_peak > H_vcpu (peak realized physical CPU
        strictly exceeds both RAM and vCPU-overcommit host floors).
      - vcpu_overcommit_and_peak_cpu_bound: H_cpu_max > H_ram and H_vcpu >= H_peak (vCPU
        overcommit binds strictly above RAM, with peak physical CPU at or below vCPU floor).
    """
    if not tiers:
        raise ValueError("tiers must contain at least one HostTierSpec.")
    for t in tiers:
        if t.count <= 0 or t.cpu_cores <= 0.0 or t.ram_gb <= 0.0 or t.cpu_overcommit_ratio < 1.0:
            raise ValueError(
                f"Invalid HostTierSpec '{t.tier_name}': count={t.count}, cores={t.cpu_cores}, "
                f"ram_gb={t.ram_gb}, cpu_overcommit_ratio={t.cpu_overcommit_ratio}."
            )

    vm_specs = window_data["vm_specs"]
    step_cpu_map = window_data["step_cpu_map"]
    eval_steps = window_data["eval_steps"]

    total_vcpus = sum(float(v["requested_cpu"]) for v in vm_specs)
    total_ram_gb = sum(float(v["requested_memory"]) for v in vm_specs)

    cluster_phys_cores = sum(t.count * t.cpu_cores for t in tiers)
    cluster_eff_vcpus = sum(t.count * t.cpu_cores * t.cpu_overcommit_ratio for t in tiers)
    cluster_ram_gb = sum(t.count * t.ram_gb for t in tiers)

    step_cpu_demands: list[float] = []
    for s in eval_steps:
        loads = step_cpu_map.get(s, {})
        demand = sum(float(v["requested_cpu"]) * float(loads.get(v["vm_id"], 0.0)) for v in vm_specs)
        step_cpu_demands.append(demand)

    avg_cpu_demand = float(np.mean(step_cpu_demands)) if step_cpu_demands else 0.0
    peak_cpu_demand = float(np.max(step_cpu_demands)) if step_cpu_demands else 0.0

    # Per-host average specs for binding-resource comparison
    n_hosts = sum(t.count for t in tiers)
    mean_cores = cluster_phys_cores / n_hosts
    mean_eff_vcpus = cluster_eff_vcpus / n_hosts
    mean_ram = cluster_ram_gb / n_hosts

    min_hosts_by_ram = math.ceil(total_ram_gb / mean_ram) if total_ram_gb > 0 else 0
    min_hosts_by_vcpu_overcommit = math.ceil(total_vcpus / mean_eff_vcpus) if total_vcpus > 0 else 0
    min_hosts_by_peak_cpu = math.ceil(peak_cpu_demand / mean_cores) if peak_cpu_demand > 0 else 0
    min_hosts_by_avg_cpu = math.ceil(avg_cpu_demand / mean_cores) if avg_cpu_demand > 0 else 0

    cpu_binding_hosts = max(min_hosts_by_vcpu_overcommit, min_hosts_by_peak_cpu)
    if min_hosts_by_ram > cpu_binding_hosts:
        binding_regime = "ram_bound"
    elif min_hosts_by_ram == cpu_binding_hosts:
        binding_regime = "co_bound"
    elif min_hosts_by_peak_cpu > min_hosts_by_vcpu_overcommit:
        binding_regime = "dynamic_cpu_bound"
    else:
        binding_regime = "vcpu_overcommit_and_peak_cpu_bound"

    return {
        "vm_count": len(vm_specs),
        "total_requested_vcpus": round(total_vcpus, 2),
        "total_provisioned_ram_gb": round(total_ram_gb, 2),
        "cluster_hosts": n_hosts,
        "cluster_physical_cores": round(cluster_phys_cores, 2),
        "cluster_effective_vcpu_capacity": round(cluster_eff_vcpus, 2),
        "cluster_total_ram_gb": round(cluster_ram_gb, 2),
        "avg_realized_cpu_demand_cores": round(avg_cpu_demand, 2),
        "peak_realized_cpu_demand_cores": round(peak_cpu_demand, 2),
        "cluster_ram_allocation_pct": round((total_ram_gb / cluster_ram_gb) * 100.0, 2),
        "cluster_vcpu_allocation_pct": round((total_vcpus / cluster_eff_vcpus) * 100.0, 2),
        "cluster_avg_physical_cpu_pct": round((avg_cpu_demand / cluster_phys_cores) * 100.0, 2),
        "cluster_peak_physical_cpu_pct": round((peak_cpu_demand / cluster_phys_cores) * 100.0, 2),
        "min_hosts_by_ram": int(min_hosts_by_ram),
        "min_hosts_by_vcpu_overcommit": int(min_hosts_by_vcpu_overcommit),
        "min_hosts_by_peak_physical_cpu": int(min_hosts_by_peak_cpu),
        "min_hosts_by_avg_physical_cpu": int(min_hosts_by_avg_cpu),
        "binding_regime": binding_regime,
        "is_feasible": (total_ram_gb <= cluster_ram_gb + 1e-6) and (total_vcpus <= cluster_eff_vcpus + 1e-6),
    }


# ---------------------------------------------------------------------------
# 2. Unified Simulation Runner (Supports Homogeneous, Heterogeneous, & Placement Modes)
# ---------------------------------------------------------------------------


def run_task10_simulation(
    optimizer: BaseOptimizer,
    window_data: dict[str, Any],
    tiers: list[HostTierSpec],
    hardware_spec: Phase2HardwareSpec,
    forecast_provider: UnifiedForecastProvider | None = None,
    nominal_coverage: float = 0.90,
    static_reference_energy_kwh: float | None = None,
    evaluator: MultiObjectiveEvaluator | None = None,
    preindexed_predictions: dict[tuple[int, int, str], dict[str, Any]] | None = None,
    pdm_assumptions: PDMAssumptions | None = None,
    predictive_upper_bound_mode: str = "uncalibrated_heuristic",
    initial_placement_mode: str = "round_robin",
    placement_seed: int = 42,
    use_persistence_forecasts_for_ablation: bool = False,
) -> dict[str, Any]:
    """Execute one strictly causal simulation run supporting heterogeneous tiers & placement modes."""
    if hasattr(optimizer, "reset_state"):
        optimizer.reset_state()

    cluster = build_cluster_from_tiers(
        tiers=tiers,
        assumed_standby_watts=hardware_spec.assumed_standby_watts,
        assumed_low_power_watts=hardware_spec.assumed_low_power_watts,
    )
    cluster_size = len(cluster.hosts)
    # For heterogeneous multi-tier clusters, pass power_profile=None so simulator never implies
    # a single shared profile; each HostServer uses its own verified host.power_profile.
    sim = DataCenterSimulator(
        cluster=cluster,
        time_step_seconds=hardware_spec.time_step_seconds,
        power_profile=tiers[0].power_profile if len(tiers) == 1 else None,
        migration_energy_kwh=hardware_spec.assumed_migration_energy_kwh,
        startup_latency_sec=hardware_spec.assumed_startup_latency_sec,
        shutdown_latency_sec=hardware_spec.assumed_shutdown_latency_sec,
        enforce_startup_latency=hardware_spec.enforce_startup_latency,
        cpu_overcommit_ratio=tiers[0].cpu_overcommit_ratio,
        random_seed=placement_seed,
    )

    eval_steps: list[int] = window_data["eval_steps"]
    vm_specs: list[dict[str, Any]] = list(window_data["vm_specs"])
    step_cpu_map: dict[int, dict[str, float]] = window_data["step_cpu_map"]

    host_ids = sorted(sim.cluster.hosts.keys())
    first_step_loads = step_cpu_map.get(eval_steps[0], {})

    # Deterministic initial placement strategy
    if initial_placement_mode == "round_robin":
        ordered_specs = vm_specs
    elif initial_placement_mode == "distributed_load_balanced":
        ordered_specs = sorted(
            vm_specs,
            key=lambda s: (-float(s["requested_memory"]), -float(s["requested_cpu"]), s["vm_id"]),
        )
    elif initial_placement_mode == "seeded_random":
        rng = random.Random(placement_seed)
        ordered_specs = list(vm_specs)
        rng.shuffle(ordered_specs)
    else:
        raise ValueError(f"Unsupported initial_placement_mode '{initial_placement_mode}'.")

    vms: dict[str, VirtualMachine] = {}
    unplaced_vms = 0
    for idx, spec in enumerate(ordered_specs):
        vm_id = spec["vm_id"]
        init_cpu = first_step_loads.get(vm_id, spec["initial_cpu_util"])
        vm = VirtualMachine(
            vm_id=vm_id,
            requested_cpu=spec["requested_cpu"],
            requested_memory=spec["requested_memory"],
            current_cpu_utilization=init_cpu,
            current_memory_utilization=1.0,
        )
        if initial_placement_mode == "distributed_load_balanced":
            # Pick ACTIVE host with lowest current RAM allocation ratio that can fit the VM
            candidates = sorted(
                [h for h in sim.cluster.hosts.values() if h.can_allocate(vm)],
                key=lambda h: (h.get_memory_allocated() / max(1e-7, h.memory_capacity), h.host_id),
            )
            placed = (
                sim.allocate_vm(vm, target_host_id=candidates[0].host_id, reason="initial_balanced")
                if candidates
                else False
            )
        else:
            preferred = host_ids[idx % len(host_ids)]
            placed = sim.allocate_vm(vm, target_host_id=preferred, reason=f"initial_{initial_placement_mode}")
            if not placed:
                placed = sim.allocate_vm(vm, target_host_id=None, reason="initial_first_fit_fallback")
        if placed:
            vms[vm_id] = vm
        else:
            unplaced_vms += 1

    expected_vm_ids = set(vms.keys())
    expected_total_cpu_req = sum(v.requested_cpu for v in vms.values())
    expected_total_ram_req = sum(v.requested_memory for v in vms.values())
    sim.verify_vm_conservation(
        expected_vm_ids=expected_vm_ids,
        expected_total_cpu_requested=expected_total_cpu_req,
        expected_total_memory_requested=expected_total_ram_req,
    )

    primary_cal_method = "split_conformal"
    if isinstance(optimizer, UncertaintyAnomalyOptimizer) and optimizer.config.interval_strategy == "cqr":
        primary_cal_method = "cqr"

    sla_tracker = SLAMetricsTracker(
        assumptions=pdm_assumptions
        or PDMAssumptions(time_step_seconds=float(hardware_spec.time_step_seconds))
    )

    exec_times_ms: list[float] = []
    constraint_violations = 0
    total_host_steps = 0
    cpu_violated_host_steps = 0
    ram_violated_host_steps = 0
    upper_threshold_trigger_host_steps = 0

    for step_idx in eval_steps:
        current_loads_t = step_cpu_map.get(step_idx, {})
        observed_t = {vm_id: current_loads_t.get(vm_id, 0.0) for vm_id in vms}
        sim.update_vm_loads(observed_t)

        workload_context: dict[str, Any] = {}
        anom_flags_t: dict[str, bool] = {}

        if not use_persistence_forecasts_for_ablation and (
            preindexed_predictions is not None or forecast_provider is not None
        ):
            mh_primary: dict[int, dict[str, Any]] = {}
            mh_cqr: dict[int, dict[str, Any]] = {}
            for h_step in (1, 3, 6):
                if preindexed_predictions is not None:
                    recs_p = preindexed_predictions.get(
                        (int(step_idx), int(h_step), primary_cal_method), {}
                    )
                    recs_cqr = preindexed_predictions.get((int(step_idx), int(h_step), "cqr"), {})
                else:
                    assert forecast_provider is not None
                    recs_p = forecast_provider.get_step_predictions(
                        step_index=step_idx,
                        horizon_steps=h_step,
                        nominal_coverage=nominal_coverage,
                        calibration_method=primary_cal_method,
                    )
                    recs_cqr = forecast_provider.get_step_predictions(
                        step_index=step_idx,
                        horizon_steps=h_step,
                        nominal_coverage=nominal_coverage,
                        calibration_method="cqr",
                    )
                mh_primary[h_step] = recs_p
                mh_cqr[h_step] = recs_cqr
            workload_context["multi_horizon_predictions"] = mh_primary
            workload_context["multi_horizon_cqr_predictions"] = mh_cqr
            for vm_id, rec in mh_primary.get(1, {}).items():
                anom_flags_t[vm_id] = bool(rec.anomaly_flag)
        elif preindexed_predictions is not None:
            # Still extract causal anomaly flags for stratified SLA reporting in no-forecast ablation
            for vm_id, rec in preindexed_predictions.get((int(step_idx), 1, "split_conformal"), {}).items():
                anom_flags_t[vm_id] = bool(rec.anomaly_flag)

        if isinstance(optimizer, PredictiveEnergyAwareOptimizer):
            h1_recs = workload_context.get("multi_horizon_predictions", {}).get(1, {})
            workload_context.update(
                build_predictive_baseline_context(
                    h1_records=h1_recs,
                    vms=vms,
                    upper_bound_mode=predictive_upper_bound_mode,
                    expected_step_index=step_idx,
                )
            )

        plan = optimizer.optimize_step(
            cluster=sim.cluster,
            step_index=step_idx,
            vms=vms,
            workload_context=workload_context,
        )
        exec_times_ms.append(float(plan.execution_time_ms))
        upper_threshold_trigger_host_steps += int(
            plan.metadata.get("predicted_overloaded_hosts", 0)
        )

        alloc_hist_before = len(sim.allocation_manager.allocation_history)
        optimizer.apply_plan(sim, plan)
        succeeded_migrated_vm_ids = [
            rec.vm_id
            for rec in sim.allocation_manager.allocation_history[alloc_hist_before:]
            if rec.action == "MIGRATE" and rec.success
        ]

        sim.verify_vm_conservation(
            expected_vm_ids=expected_vm_ids,
            expected_total_cpu_requested=expected_total_cpu_req,
            expected_total_memory_requested=expected_total_ram_req,
        )
        for h in sim.cluster.hosts.values():
            if h.state != HostPowerState.ACTIVE and h.allocated_vms:
                constraint_violations += 1
            if h.get_memory_allocated() > h.memory_capacity + 1e-6:
                constraint_violations += 1
            if h.get_cpu_allocated() > h.cpu_capacity * max(1.0, h.cpu_overcommit_ratio) + 1e-6:
                constraint_violations += 1

        host_has_anom_t: dict[str, bool] = {
            h.host_id: any(anom_flags_t.get(vid, False) for vid in h.allocated_vms)
            for h in sim.cluster.hosts.values()
            if h.state == HostPowerState.ACTIVE
        }

        next_loads = step_cpu_map.get(step_idx + 1, current_loads_t)
        realized_next = {vm_id: next_loads.get(vm_id, 0.0) for vm_id in vms}
        sim.step(vm_load_updates=realized_next)

        sla_tracker.record_step(
            cluster=sim.cluster,
            vms=vms,
            migrated_vm_ids=succeeded_migrated_vm_ids,
            host_anomaly_flags=host_has_anom_t,
            active_host_ids_for_step=set(host_has_anom_t.keys()),
        )

        for h in sim.cluster.hosts.values():
            if h.host_id not in host_has_anom_t:
                continue
            total_host_steps += 1
            if h.get_current_cpu_utilization() > 1.0 + 1e-9:
                cpu_violated_host_steps += 1
            if h.get_current_memory_utilization() > 1.0 + 1e-9:
                ram_violated_host_steps += 1

    df_hist = sim.get_metrics_dataframe()
    startups, shutdowns = _count_host_startups_and_shutdowns(sim.cluster)

    total_energy = float(sim.cumulative_energy_kwh)
    running_energy = float(sim.cumulative_running_energy_kwh)
    transition_energy = float(sim.cumulative_transition_energy_kwh)
    migration_energy = float(sim.cumulative_migration_energy_kwh)
    duration_hours = max(1e-9, (len(eval_steps) * hardware_spec.time_step_seconds) / 3600.0)
    avg_running_power_w = (running_energy * 1000.0) / duration_hours
    effective_total_power_w = (total_energy * 1000.0) / duration_hours

    ref_energy = static_reference_energy_kwh if static_reference_energy_kwh is not None else total_energy
    energy_reduction_pct = ((ref_energy - total_energy) / ref_energy) * 100.0 if ref_energy > 1e-9 else 0.0

    mean_active_hosts = float(df_hist["active_hosts"].mean())
    cpu_sla_mag_total = float(df_hist["cpu_sla_violation_magnitude"].sum())
    ram_sla_mag_total = float(df_hist["ram_sla_violation_magnitude"].sum())
    migrations_total = int(sim.allocation_manager.successful_migrations)
    transitions_total = int(sim.total_transitions_count)

    eval_obj = evaluator or MultiObjectiveEvaluator(
        weights=MultiObjectiveWeights(),
        references=NormalizationReferences(
            e_ref_kwh=max(1e-4, ref_energy),
            sla_ref_magnitude=1.0,
            migrations_ref=float(max(50, len(vms))),
            transitions_ref=float(max(20, 2 * cluster_size)),
        ),
    )
    fitness = eval_obj.calculate_scalarized_fitness(
        total_energy_kwh=total_energy,
        sla_violation_magnitude=cpu_sla_mag_total + ram_sla_mag_total,
        migration_count=migrations_total,
        transition_count=transitions_total,
        active_hosts=mean_active_hosts,
        total_hosts=cluster_size,
    )

    sla_metrics = sla_tracker.compute(total_energy_kwh=total_energy)
    return {
        "algorithm_name": optimizer.name,
        "simulated_duration_hours": round(duration_hours, 4),
        "total_energy_kwh": round(total_energy, 6),
        "running_energy_kwh": round(running_energy, 6),
        "transition_energy_kwh": round(transition_energy, 6),
        "migration_energy_kwh": round(migration_energy, 6),
        "average_running_power_watts": round(avg_running_power_w, 2),
        "effective_average_total_power_watts": round(effective_total_power_w, 2),
        "energy_reduction_pct": round(energy_reduction_pct, 3),
        "cpu_sla_violation_count": int(cpu_violated_host_steps),
        "cpu_overload_magnitude": round(cpu_sla_mag_total, 4),
        "ram_capacity_violations": int(ram_violated_host_steps),
        "average_active_hosts": round(mean_active_hosts, 3),
        "vm_migration_count": int(migrations_total),
        "host_startup_count": int(startups),
        "host_shutdown_count": int(shutdowns),
        "host_state_transitions": int(transitions_total),
        "mean_execution_time_ms": round(float(np.mean(exec_times_ms)), 4) if exec_times_ms else 0.0,
        "unplaced_vm_count": int(unplaced_vms),
        "constraint_violations": int(constraint_violations),
        "upper_threshold_trigger_host_steps": int(upper_threshold_trigger_host_steps),
        "scalarized_fitness": round(float(fitness), 6),
        "sla_metrics": sla_metrics,
    }


# ---------------------------------------------------------------------------
# 3. Validation-Only Parameter Selection for All Tunable Algorithms
# ---------------------------------------------------------------------------


def tune_task10_algorithms_on_validation(
    val_window_data: dict[str, Any],
    val_forecast_provider: UnifiedForecastProvider,
    tiers: list[HostTierSpec],
    hardware_spec: Phase2HardwareSpec,
    initial_placement_mode: str = "round_robin",
) -> dict[str, Any]:
    """Tune Threshold, IQR-MMT, MAD-MMT, LR-MMT, and Proposed strictly on Validation data."""
    val_preidx = preindex_forecast_provider(
        val_forecast_provider,
        eval_steps=val_window_data["eval_steps"],
        nominal_coverage=0.90,
    )
    static_val = run_task10_simulation(
        optimizer=StaticAllocationOptimizer(),
        window_data=val_window_data,
        tiers=tiers,
        hardware_spec=hardware_spec,
        preindexed_predictions=val_preidx,
        initial_placement_mode=initial_placement_mode,
    )
    cluster_size = sum(t.count for t in tiers)
    val_eval = MultiObjectiveEvaluator(
        weights=MultiObjectiveWeights(),
        references=NormalizationReferences(
            e_ref_kwh=max(1e-4, static_val["total_energy_kwh"]),
            sla_ref_magnitude=1.0,
            migrations_ref=float(max(50, val_window_data["vm_count"])),
            transitions_ref=float(max(20, 2 * cluster_size)),
        ),
    )

    def _eval(opt: BaseOptimizer) -> dict[str, Any]:
        return run_task10_simulation(
            optimizer=opt,
            window_data=val_window_data,
            tiers=tiers,
            hardware_spec=hardware_spec,
            static_reference_energy_kwh=static_val["total_energy_kwh"],
            evaluator=val_eval,
            preindexed_predictions=val_preidx,
            initial_placement_mode=initial_placement_mode,
        )

    # 1. Threshold
    best_thr_params = {"upper_threshold": 0.80, "lower_threshold": 0.25}
    best_thr_fit = float("inf")
    for up in (0.75, 0.80, 0.85, 0.90):
        for lo in (0.15, 0.25, 0.35):
            r = _eval(ThresholdConsolidationOptimizer(upper_threshold=up, lower_threshold=lo))
            if r["scalarized_fitness"] < best_thr_fit:
                best_thr_fit = r["scalarized_fitness"]
                best_thr_params = {"upper_threshold": up, "lower_threshold": lo}

    # 2. IQR-MMT (symmetric validation-only search over lower_threshold in {0.15, 0.25, 0.35})
    best_iqr_s, best_iqr_lo, best_iqr_fit = 1.5, 0.25, float("inf")
    for s in (0.5, 1.0, 1.5, 2.0, 2.5):
        for lo in (0.15, 0.25, 0.35):
            r = _eval(IQRMMTOptimizer(safety_parameter=s, lower_threshold=lo))
            if r["scalarized_fitness"] < best_iqr_fit:
                best_iqr_fit, best_iqr_s, best_iqr_lo = r["scalarized_fitness"], s, lo

    # 3. MAD-MMT (symmetric validation-only search over lower_threshold in {0.15, 0.25, 0.35})
    best_mad_s, best_mad_lo, best_mad_fit = 2.5, 0.25, float("inf")
    for s in (1.0, 1.5, 2.0, 2.5, 3.0):
        for lo in (0.15, 0.25, 0.35):
            r = _eval(MADMMTOptimizer(safety_parameter=s, lower_threshold=lo))
            if r["scalarized_fitness"] < best_mad_fit:
                best_mad_fit, best_mad_s, best_mad_lo = r["scalarized_fitness"], s, lo

    # 4. LR-MMT (symmetric validation-only search over lower_threshold in {0.15, 0.25, 0.35})
    best_lr_s, best_lr_lo, best_lr_fit = 1.2, 0.25, float("inf")
    for s in (1.0, 1.1, 1.2, 1.3, 1.5):
        for lo in (0.15, 0.25, 0.35):
            r = _eval(LRMMTOptimizer(safety_parameter=s, lower_threshold=lo))
            if r["scalarized_fitness"] < best_lr_fit:
                best_lr_fit, best_lr_s, best_lr_lo = r["scalarized_fitness"], s, lo

    # 5. Proposed UncertaintyAnomalyOptimizer
    best_prop_cfg = UncertaintyAnomalyConfig()
    best_prop_fit = float("inf")
    for margin in (0.75, 0.80, 0.85):
        for anom_thr in (0.35, 0.50):
            for cons_thr in (0.25, 0.35, 0.45):
                cfg = UncertaintyAnomalyConfig(
                    cpu_safety_margin=margin,
                    anomaly_risk_threshold=anom_thr,
                    consolidation_threshold=cons_thr,
                    migration_energy_kwh=hardware_spec.assumed_migration_energy_kwh,
                )
                r = _eval(UncertaintyAnomalyOptimizer(config=cfg, evaluator=val_eval))
                if r["scalarized_fitness"] < best_prop_fit:
                    best_prop_fit = r["scalarized_fitness"]
                    best_prop_cfg = cfg

    return {
        "validation_steps": [int(min(val_window_data["eval_steps"])), int(max(val_window_data["eval_steps"]))],
        "static_validation_energy_kwh": static_val["total_energy_kwh"],
        "threshold": {**best_thr_params, "validation_fitness": best_thr_fit},
        "iqr_mmt": {"safety_parameter": best_iqr_s, "lower_threshold": best_iqr_lo, "validation_fitness": best_iqr_fit},
        "mad_mmt": {"safety_parameter": best_mad_s, "lower_threshold": best_mad_lo, "validation_fitness": best_mad_fit},
        "lr_mmt": {"safety_parameter": best_lr_s, "lower_threshold": best_lr_lo, "validation_fitness": best_lr_fit},
        "proposed": {**best_prop_cfg.to_dict(), "validation_fitness": best_prop_fit},
    }


def run_nine_algorithm_comparison(
    test_window_data: dict[str, Any],
    test_forecast_provider: UnifiedForecastProvider,
    tuned_params: dict[str, Any],
    tiers: list[HostTierSpec],
    hardware_spec: Phase2HardwareSpec,
    pdm_assumptions: PDMAssumptions | None = None,
    initial_placement_mode: str = "round_robin",
    placement_seed: int = 42,
) -> dict[str, Any]:
    """Run all 9 algorithms under identical conditions on untouched test data."""
    prop_dict = {k: v for k, v in tuned_params["proposed"].items() if k != "validation_fitness"}
    prop_cfg = UncertaintyAnomalyConfig(**prop_dict)

    test_preidx = preindex_forecast_provider(
        test_forecast_provider,
        eval_steps=test_window_data["eval_steps"],
        nominal_coverage=prop_cfg.nominal_coverage,
    )

    static_res = run_task10_simulation(
        optimizer=StaticAllocationOptimizer(),
        window_data=test_window_data,
        tiers=tiers,
        hardware_spec=hardware_spec,
        preindexed_predictions=test_preidx,
        pdm_assumptions=pdm_assumptions,
        initial_placement_mode=initial_placement_mode,
        placement_seed=placement_seed,
    )
    ref_e = static_res["total_energy_kwh"]
    cluster_size = sum(t.count for t in tiers)
    evaluator = MultiObjectiveEvaluator(
        weights=MultiObjectiveWeights(),
        references=NormalizationReferences(
            e_ref_kwh=max(1e-4, ref_e),
            sla_ref_magnitude=1.0,
            migrations_ref=float(max(50, test_window_data["vm_count"])),
            transitions_ref=float(max(20, 2 * cluster_size)),
        ),
    )

    pred_opt = PredictiveEnergyAwareOptimizer(
        evaluator=evaluator,
        sla_target_headroom=prop_cfg.cpu_safety_margin,
        migration_penalty_factor=prop_cfg.migration_penalty_factor,
        horizon_hours=prop_cfg.horizon_hours,
        migration_energy_kwh=hardware_spec.assumed_migration_energy_kwh,
    )
    pred_opt.name = "Predictive Energy-Aware (Uncalibrated P50/1.2x)"

    competitors: list[tuple[str, BaseOptimizer]] = [
        ("ffd", FFDOptimizer()),
        ("bfd", BFDOptimizer()),
        (
            "threshold",
            ThresholdConsolidationOptimizer(
                upper_threshold=tuned_params["threshold"]["upper_threshold"],
                lower_threshold=tuned_params["threshold"]["lower_threshold"],
            ),
        ),
        (
            "iqr_mmt",
            IQRMMTOptimizer(
                safety_parameter=tuned_params["iqr_mmt"]["safety_parameter"],
                lower_threshold=tuned_params["iqr_mmt"]["lower_threshold"],
                evaluator=evaluator,
            ),
        ),
        (
            "mad_mmt",
            MADMMTOptimizer(
                safety_parameter=tuned_params["mad_mmt"]["safety_parameter"],
                lower_threshold=tuned_params["mad_mmt"]["lower_threshold"],
                evaluator=evaluator,
            ),
        ),
        (
            "lr_mmt",
            LRMMTOptimizer(
                safety_parameter=tuned_params["lr_mmt"]["safety_parameter"],
                lower_threshold=tuned_params["lr_mmt"]["lower_threshold"],
                evaluator=evaluator,
            ),
        ),
        ("predictive_uncalibrated", pred_opt),
        (
            "proposed",
            UncertaintyAnomalyOptimizer(
                config=prop_cfg,
                evaluator=evaluator,
                name="Proposed (Uncertainty + Anomaly MO)",
            ),
        ),
    ]

    results: dict[str, dict[str, Any]] = {"static": static_res}
    for key, opt in competitors:
        results[key] = run_task10_simulation(
            optimizer=opt,
            window_data=test_window_data,
            tiers=tiers,
            hardware_spec=hardware_spec,
            static_reference_energy_kwh=ref_e,
            evaluator=evaluator,
            preindexed_predictions=test_preidx,
            pdm_assumptions=pdm_assumptions,
            initial_placement_mode=initial_placement_mode,
            placement_seed=placement_seed,
        )

    return {
        "feasibility": analyze_workload_feasibility(test_window_data, tiers),
        "initial_placement_mode": initial_placement_mode,
        "placement_seed": placement_seed,
        "algorithms": results,
    }


# ---------------------------------------------------------------------------
# 4. Stage 7 — Paired Statistical Analysis (Independent Seeds & Disjoint Windows)
# ---------------------------------------------------------------------------


def summarize_paired_samples(
    proposed_vals: list[float],
    baseline_vals: list[float],
    metric_name: str,
) -> dict[str, Any]:
    """Compute descriptive stats, 95% t-CI, Wilcoxon signed-rank test, and Cohen's d."""
    p = np.asarray(proposed_vals, dtype=np.float64)
    b = np.asarray(baseline_vals, dtype=np.float64)
    n = len(p)
    diffs = p - b  # negative = Proposed lower than baseline (better for energy/SLATAH/migrations)

    def _desc(arr: np.ndarray) -> dict[str, float]:
        q25, q50, q75 = np.percentile(arr, [25.0, 50.0, 75.0]) if len(arr) else (0.0, 0.0, 0.0)
        return {
            "mean": round(float(np.mean(arr)), 6) if len(arr) else 0.0,
            "std": round(float(np.std(arr, ddof=1)), 6) if len(arr) > 1 else 0.0,
            "median": round(float(q50), 6),
            "iqr": round(float(q75 - q25), 6),
        }

    mean_diff = float(np.mean(diffs)) if n else 0.0
    std_diff = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
    if n > 1 and std_diff > 1e-12:
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        half_w = t_crit * (std_diff / math.sqrt(n))
        ci_low, ci_high = mean_diff - half_w, mean_diff + half_w
        cohens_d = mean_diff / std_diff
    else:
        ci_low, ci_high = mean_diff, mean_diff
        cohens_d = 0.0

    non_zero = diffs[np.abs(diffs) > 1e-12]
    if len(non_zero) >= 5:
        w_stat, p_val = stats.wilcoxon(non_zero, zero_method="wilcox", alternative="two-sided")
        wilcoxon_note = "exact_or_asymptotic_two_sided"
        w_stat_out: float | None = round(float(w_stat), 6)
        p_val_out: float | None = round(float(p_val), 6)
    else:
        w_stat_out = None
        p_val_out = None
        wilcoxon_note = f"insufficient_nonzero_pairs (n_nonzero={len(non_zero)} < 5)"

    return {
        "metric": metric_name,
        "n_pairs": int(n),
        "proposed": _desc(p),
        "baseline": _desc(b),
        "mean_diff_proposed_minus_baseline": round(mean_diff, 6),
        "ci95_diff": [round(ci_low, 6), round(ci_high, 6)],
        "cohens_d_paired": round(float(cohens_d), 4),
        "wilcoxon_stat": w_stat_out,
        "wilcoxon_p_value": p_val_out,
        "wilcoxon_note": wilcoxon_note,
    }


def make_default_tier_configs() -> dict[str, list[HostTierSpec]]:
    """Build the four standard Task 10 hardware configurations (3 homogeneous + 1 heterogeneous)."""
    r640 = load_canonical_r640_profile()
    sm = get_supermicro_1029u_tr4_profile()
    r760 = get_dell_r760_profile()

    return {
        "r640_192gb_ram_bound_ref": [
            HostTierSpec(
                tier_name="Dell PowerEdge R640 (192 GB Measured)",
                count=20,
                cpu_cores=56.0,
                ram_gb=192.0,
                power_profile=r640,
                cpu_overcommit_ratio=1.5,
                is_measured_hardware_config=True,
                provenance_note="Measured SPECpower CSV line 183 (row 181): 56c, 192 GB RAM, 55–469 W.",
            )
        ],
        "supermicro_384gb_cpu_bound_primary": [
            HostTierSpec(
                tier_name="Supermicro SYS-1029U-TR4 (384 GB Measured)",
                count=10,
                cpu_cores=56.0,
                ram_gb=384.0,
                power_profile=sm,
                cpu_overcommit_ratio=2.5,
                is_measured_hardware_config=True,
                provenance_note="Measured SPECpower CSV line 1122: 56c, 384 GB RAM, 61.8–426 W.",
            )
        ],
        "r640_512gb_controlled_scaling": [
            HostTierSpec(
                tier_name="Dell PowerEdge R640 (Simulated 512 GB Capacity)",
                count=10,
                cpu_cores=56.0,
                ram_gb=512.0,
                power_profile=r640,
                cpu_overcommit_ratio=2.5,
                is_measured_hardware_config=False,
                provenance_note="Controlled capacity-scaling approximation: measured R640 power curve with simulated 512 GB RAM.",
            )
        ],
        "heterogeneous_measured_pool": [
            HostTierSpec(
                tier_name="Supermicro SYS-1029U-TR4 (56c/384GB)",
                count=4,
                cpu_cores=56.0,
                ram_gb=384.0,
                power_profile=sm,
                cpu_overcommit_ratio=2.5,
                is_measured_hardware_config=True,
                provenance_note="Measured SPECpower CSV line 1122: 56c, 384 GB, 61.8–426 W.",
            ),
            HostTierSpec(
                tier_name="Dell PowerEdge R640 (56c/192GB)",
                count=3,
                cpu_cores=56.0,
                ram_gb=192.0,
                power_profile=r640,
                cpu_overcommit_ratio=2.5,
                is_measured_hardware_config=True,
                provenance_note="Measured SPECpower CSV line 183: 56c, 192 GB, 55–469 W.",
            ),
            HostTierSpec(
                tier_name="Dell PowerEdge R760 (64c/512GB)",
                count=3,
                cpu_cores=64.0,
                ram_gb=512.0,
                power_profile=r760,
                cpu_overcommit_ratio=2.5,
                is_measured_hardware_config=True,
                provenance_note="Measured SPECpower CSV line 208: 64c, 512 GB, 251–748 W.",
            ),
        ],
    }
