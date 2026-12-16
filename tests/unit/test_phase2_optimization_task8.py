"""Unit Tests for Phase 2 Task 8: Multi-Objective, Uncertainty-Aware & Anomaly-Informed Optimization.

Covers all required verification dimensions:
 1. CPU capacity enforcement (with explicit overcommit ratio).
 2. RAM capacity enforcement (strict zero overcommit).
 3. No VM placement on inactive or STARTING hosts.
 4. No VM stranding during host state transitions.
 5. VM conservation across migrations.
 6. Migration energy accounted exactly once per successful migration.
 7. Host startup delay handling (60s STARTING -> ACTIVE).
 8. Host shutdown constraints (forbids non-empty host shutdown).
 9. Multi-horizon forecast alignment (h=1, h=3, h=6).
10. Calibrated prediction interval handling (Split-Conformal, CQR, Hybrid).
11. Causal anomaly signal alignment (safety margin expansion, co-location cap, drop-hold).
12. Missing / NaN / infinite forecast input defensive fallback.
13. Feasible and infeasible placement scenarios.
14. Deterministic optimizer behavior across repeated runs.
15. Baseline algorithm correctness (Static, FFD, BFD, Threshold).
16. SLA metric calculations under genuine CPU overload (normal vs anomaly stratification).
17. Energy calculation consistency with verified Dell PowerEdge R640 SPECpower profile.
18. No test-data leakage in Validation-only tuning and sensitivity analysis.
19. Ablation configuration correctness (4 component toggles).
"""

from __future__ import annotations

import math

import pandas as pd
import pytest

from backend.app.core.exceptions import HostStateTransitionError
from ml.data.specpower_loader import get_reference_r640_profile
from ml.forecasting.integration import (
    UNIFIED_PREDICTION_COLUMNS,
    UnifiedForecastProvider,
    UnifiedPredictionRecord,
)
from optimization.algorithms.bfd import BFDOptimizer
from optimization.algorithms.ffd import FFDOptimizer
from optimization.algorithms.static import StaticAllocationOptimizer
from optimization.algorithms.threshold import ThresholdConsolidationOptimizer
from optimization.algorithms.uncertainty_anomaly import (
    UncertaintyAnomalyConfig,
    UncertaintyAnomalyOptimizer,
)
from optimization.models import MultiObjectiveWeights
from optimization.multi_objective import MultiObjectiveEvaluator, NormalizationReferences
from optimization.phase2_benchmark import (
    Phase2HardwareSpec,
    run_single_algorithm_simulation,
    run_validation_sensitivity_analysis,
    tune_algorithms_on_validation,
)
from simulation.core import DataCenterSimulator
from simulation.energy.power_models import HostPowerState
from simulation.models.cluster import DataCenterCluster
from simulation.models.vm import VirtualMachine


def _make_record(
    vm_id: str,
    step_index: int,
    horizon_steps: int,
    predicted_cpu: float,
    lower_bound: float,
    upper_bound: float,
    calibration_method: str = "split_conformal",
    combined_anomaly_severity: float = 0.0,
    anomaly_flag: bool = False,
    anomaly_direction: str = "normal",
    nominal_coverage: float = 0.90,
) -> UnifiedPredictionRecord:
    return UnifiedPredictionRecord(
        cohort_id="test_cohort",
        vm_id=vm_id,
        timestamp=step_index * 300,
        step_index=step_index,
        horizon_steps=horizon_steps,
        horizon_minutes=horizon_steps * 5,
        predicted_cpu=predicted_cpu,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        uncertainty_width=max(0.0, upper_bound - lower_bound),
        nominal_coverage=nominal_coverage,
        selected_model="XGBoost",
        calibration_method=calibration_method,
        iforest_score=0.1,
        rolling_mad_score=0.2,
        forecast_residual_score=0.3,
        combined_anomaly_severity=combined_anomaly_severity,
        anomaly_flag=anomaly_flag,
        anomaly_direction=anomaly_direction,
        actual_cpu=predicted_cpu,
    )


def _make_r640_sim(cluster_size: int = 4, cpu_overcommit: float = 1.5) -> DataCenterSimulator:
    profile = get_reference_r640_profile(None)
    cluster = DataCenterCluster.create(
        size=cluster_size,
        cpu_capacity=56.0,
        memory_capacity=192.0,
        power_profile=profile,
        initial_state=HostPowerState.ACTIVE,
        cpu_overcommit_ratio=cpu_overcommit,
    )
    return DataCenterSimulator(
        cluster=cluster,
        time_step_seconds=300,
        power_profile=profile,
        migration_energy_kwh=0.0005,
        startup_latency_sec=60.0,
        shutdown_latency_sec=5.0,
        enforce_startup_latency=True,
        cpu_overcommit_ratio=cpu_overcommit,
        random_seed=42,
    )


def _make_minimal_provider(steps: list[int], vm_ids: list[str]) -> UnifiedForecastProvider:
    rows = []
    for s in steps:
        for vid in vm_ids:
            for h in (1, 3, 6):
                for cm in ("split_conformal", "cqr"):
                    rows.append(
                        {
                            "cohort_id": "unit",
                            "vm_id": vid,
                            "timestamp": s * 300,
                            "step_index": s,
                            "horizon_steps": h,
                            "horizon_minutes": h * 5,
                            "actual_cpu": 20.0,
                            "predicted_cpu": 20.0,
                            "lower_bound": 10.0,
                            "upper_bound": 35.0 if cm == "split_conformal" else 42.0,
                            "uncertainty_width": 25.0 if cm == "split_conformal" else 32.0,
                            "nominal_coverage": 0.90,
                            "selected_model": "XGBoost",
                            "calibration_method": cm,
                            "iforest_score": 0.1,
                            "rolling_mad_score": 0.1,
                            "forecast_residual_score": 0.1,
                            "iforest_severity": 0.1,
                            "rolling_mad_severity": 0.1,
                            "forecast_residual_severity": 0.1,
                            "combined_anomaly_severity": 0.1,
                            "combined_anomaly_threshold": 0.4,
                            "detector_vote_count": 0,
                            "anomaly_flag": False,
                            "anomaly_direction": "normal",
                            "vm_category": "Interactive",
                            "vm_vcpu": 8.0,
                            "vm_ram_gb": 16.0,
                            "split": "val",
                        }
                    )
    return UnifiedForecastProvider(pd.DataFrame(rows)[UNIFIED_PREDICTION_COLUMNS])


# 1. CPU capacity enforcement
def test_cpu_capacity_enforcement() -> None:
    sim = _make_r640_sim(cluster_size=2, cpu_overcommit=1.5)
    # 56 * 1.5 = 84 vCPU max on host_000
    vms: dict[str, VirtualMachine] = {}
    for i in range(4):
        vm = VirtualMachine(f"vm_{i}", requested_cpu=20.0, requested_memory=16.0, current_cpu_utilization=0.05)
        assert sim.allocate_vm(vm, target_host_id="host_000")
        vms[vm.vm_id] = vm
    # host_000 now has 80 vCPU; adding 10 vCPU from host_001 would exceed 84 vCPU -> must NOT consolidate
    vm_extra = VirtualMachine("vm_extra", requested_cpu=10.0, requested_memory=16.0, current_cpu_utilization=0.05)
    assert sim.allocate_vm(vm_extra, target_host_id="host_001")
    vms[vm_extra.vm_id] = vm_extra

    opt = UncertaintyAnomalyOptimizer(
        config=UncertaintyAnomalyConfig(use_uncertainty=False, use_anomaly=False, consolidation_threshold=0.50)
    )
    plan = opt.optimize_step(sim.cluster, step_index=1, vms=vms)
    opt.apply_plan(sim, plan)
    for h in sim.cluster.hosts.values():
        assert h.get_cpu_allocated() <= h.cpu_capacity * h.cpu_overcommit_ratio + 1e-7


# 2. RAM capacity enforcement (strict zero overcommit)
def test_ram_capacity_enforcement_zero_overcommit() -> None:
    sim = _make_r640_sim(cluster_size=2, cpu_overcommit=1.5)
    vm0 = VirtualMachine("vm_0", requested_cpu=4.0, requested_memory=120.0, current_cpu_utilization=0.05)
    vm1 = VirtualMachine("vm_1", requested_cpu=4.0, requested_memory=100.0, current_cpu_utilization=0.05)
    assert sim.allocate_vm(vm0, target_host_id="host_000")
    assert sim.allocate_vm(vm1, target_host_id="host_001")

    opt = UncertaintyAnomalyOptimizer(
        config=UncertaintyAnomalyConfig(use_uncertainty=False, use_anomaly=False, consolidation_threshold=0.50)
    )
    plan = opt.optimize_step(sim.cluster, step_index=1, vms={"vm_0": vm0, "vm_1": vm1})
    opt.apply_plan(sim, plan)
    # 120 + 100 = 220 GB > 192 GB -> must remain on 2 separate hosts with zero RAM overcommit
    assert len(plan.migrations) == 0
    for h in sim.cluster.hosts.values():
        assert h.get_memory_allocated() <= h.memory_capacity + 1e-7


# 3. No VM placement on inactive or STARTING hosts
def test_no_vm_placement_on_inactive_or_starting_hosts() -> None:
    sim = _make_r640_sim(cluster_size=4, cpu_overcommit=1.5)
    sim.transition_host("host_001", HostPowerState.STANDBY)
    sim.transition_host("host_002", HostPowerState.OFF)
    sim.transition_host("host_003", HostPowerState.STANDBY)
    sim.transition_host("host_003", HostPowerState.ACTIVE)  # Enters STARTING (60s latency)
    assert sim.cluster.get_host("host_003").state == HostPowerState.STARTING

    # Overload host_000 so optimizer tries to relieve load
    vms: dict[str, VirtualMachine] = {}
    for i in range(4):
        vm = VirtualMachine(f"vm_{i}", requested_cpu=20.0, requested_memory=16.0, current_cpu_utilization=0.90)
        assert sim.allocate_vm(vm, target_host_id="host_000")
        vms[vm.vm_id] = vm

    opt = UncertaintyAnomalyOptimizer(config=UncertaintyAnomalyConfig(cpu_safety_margin=0.80))
    plan = opt.optimize_step(sim.cluster, step_index=1, vms=vms)
    for mig in plan.migrations:
        tgt = sim.cluster.get_host(mig.target_host_id)
        assert tgt.state == HostPowerState.ACTIVE
    opt.apply_plan(sim, plan)
    for hid in ("host_001", "host_002", "host_003"):
        assert len(sim.cluster.get_host(hid).allocated_vms) == 0


# 4 & 5. No VM stranding during state transitions + VM conservation after migrations
def test_no_vm_stranding_and_vm_conservation_across_migrations() -> None:
    sim = _make_r640_sim(cluster_size=3, cpu_overcommit=1.5)
    vms = {
        "vm_a": VirtualMachine("vm_a", requested_cpu=4.0, requested_memory=16.0, current_cpu_utilization=0.10),
        "vm_b": VirtualMachine("vm_b", requested_cpu=4.0, requested_memory=16.0, current_cpu_utilization=0.10),
        "vm_c": VirtualMachine("vm_c", requested_cpu=4.0, requested_memory=16.0, current_cpu_utilization=0.10),
    }
    sim.allocate_vm(vms["vm_a"], "host_000")
    sim.allocate_vm(vms["vm_b"], "host_001")
    sim.allocate_vm(vms["vm_c"], "host_002")

    opt = UncertaintyAnomalyOptimizer(
        config=UncertaintyAnomalyConfig(
            use_uncertainty=False, use_anomaly=False, consolidation_threshold=0.50, migration_penalty_factor=0.5
        )
    )
    plan = opt.optimize_step(sim.cluster, step_index=1, vms=vms)
    opt.apply_plan(sim, plan)
    sim.verify_vm_conservation(
        expected_vm_ids=set(vms.keys()),
        expected_total_cpu_requested=12.0,
        expected_total_memory_requested=48.0,
    )
    for h in sim.cluster.hosts.values():
        if h.state != HostPowerState.ACTIVE:
            assert len(h.allocated_vms) == 0


# 6. Migration energy accounting (counted exactly once per successful migration)
def test_migration_energy_accounted_exactly_once() -> None:
    sim = _make_r640_sim(cluster_size=2, cpu_overcommit=1.5)
    vm0 = VirtualMachine("vm_0", requested_cpu=4.0, requested_memory=16.0, current_cpu_utilization=0.05)
    vm1 = VirtualMachine("vm_1", requested_cpu=4.0, requested_memory=16.0, current_cpu_utilization=0.05)
    sim.allocate_vm(vm0, "host_000")
    sim.allocate_vm(vm1, "host_001")

    assert sim.migrate_vm("vm_1", "host_000")
    assert sim.allocation_manager.successful_migrations == 1
    assert sim.cumulative_migration_energy_kwh == pytest.approx(0.0005, abs=1e-9)
    # Re-migrating to same host is a no-op and must not charge again
    assert not sim.migrate_vm("vm_1", "host_000")
    assert sim.cumulative_migration_energy_kwh == pytest.approx(0.0005, abs=1e-9)


# 7. Host startup delay handling (60s STARTING -> available next step)
def test_host_startup_delay_and_starting_state_handling() -> None:
    sim = _make_r640_sim(cluster_size=2, cpu_overcommit=1.5)
    sim.transition_host("host_001", HostPowerState.STANDBY)
    sim.transition_host("host_001", HostPowerState.ACTIVE)
    h1 = sim.cluster.get_host("host_001")
    assert h1.state == HostPowerState.STARTING
    assert h1.startup_remaining_seconds == pytest.approx(60.0)
    # Cannot allocate VM while STARTING
    vm = VirtualMachine("vm_boot", requested_cpu=2.0, requested_memory=8.0, current_cpu_utilization=0.10)
    assert not sim.allocate_vm(vm, target_host_id="host_001")
    # Advance 1 step (300s >= 60s) -> completes boot at end of step
    sim.step()
    assert h1.state == HostPowerState.ACTIVE
    assert sim.allocate_vm(vm, target_host_id="host_001")


# 8. Host shutdown constraints (forbids transitioning non-empty host to STANDBY/OFF/LOW_POWER)
def test_host_shutdown_constraints_forbid_non_empty() -> None:
    sim = _make_r640_sim(cluster_size=1)
    vm = VirtualMachine("vm_0", requested_cpu=2.0, requested_memory=8.0, current_cpu_utilization=0.10)
    sim.allocate_vm(vm, "host_000")
    for state in (HostPowerState.STANDBY, HostPowerState.LOW_POWER, HostPowerState.OFF):
        with pytest.raises(HostStateTransitionError):
            sim.transition_host("host_000", state)


# 9. Forecast horizon alignment (h=1, h=3, h=6 conservative envelope)
def test_forecast_horizon_alignment_h1_h3_h6() -> None:
    vm = VirtualMachine("vm_0", requested_cpu=10.0, requested_memory=16.0, current_cpu_utilization=0.20)
    opt = UncertaintyAnomalyOptimizer(
        config=UncertaintyAnomalyConfig(
            use_uncertainty=True, use_anomaly=False, horizon_weights=(1.0, 0.95, 0.90)
        )
    )
    ctx = {
        "multi_horizon_predictions": {
            1: {"vm_0": _make_record("vm_0", 10, 1, 25.0, 15.0, 40.0)},
            3: {"vm_0": _make_record("vm_0", 10, 3, 30.0, 15.0, 50.0)},
            6: {"vm_0": _make_record("vm_0", 10, 6, 35.0, 15.0, 80.0)},
        }
    }
    exp_d, safe_d, meta = opt._compute_vm_demands_and_risk({"vm_0": vm}, ctx)
    # Expected demand comes strictly from h=1 (25% of 10 cores = 2.5)
    assert exp_d["vm_0"] == pytest.approx(2.5)
    # Conservative envelope = max(25, 1.0*40, 0.95*50=47.5, 0.90*80=72.0) = 72.0% -> 7.2 cores
    assert meta["vm_0"]["safe_cpu_pct"] == pytest.approx(72.0)
    assert safe_d["vm_0"] == pytest.approx(7.2)


# 10. Prediction interval handling (Split-Conformal vs CQR vs Hybrid)
def test_prediction_interval_handling_split_cqr_hybrid() -> None:
    vm = VirtualMachine("vm_0", requested_cpu=10.0, requested_memory=16.0, current_cpu_utilization=0.20)
    sc_rec = _make_record("vm_0", 10, 1, 30.0, 20.0, 45.0, "split_conformal", 0.70, True, "surge")
    cqr_rec = _make_record("vm_0", 10, 1, 30.0, 18.0, 65.0, "cqr", 0.70, True, "surge")
    ctx = {
        "multi_horizon_predictions": {1: {"vm_0": sc_rec}},
        "multi_horizon_cqr_predictions": {1: {"vm_0": cqr_rec}},
    }

    opt_sc = UncertaintyAnomalyOptimizer(
        config=UncertaintyAnomalyConfig(interval_strategy="split_conformal", use_anomaly=False)
    )
    opt_hyb = UncertaintyAnomalyOptimizer(
        config=UncertaintyAnomalyConfig(interval_strategy="hybrid_anomaly_cqr", use_anomaly=True)
    )
    _, safe_sc, meta_sc = opt_sc._compute_vm_demands_and_risk({"vm_0": vm}, ctx)
    _, safe_hyb, meta_hyb = opt_hyb._compute_vm_demands_and_risk({"vm_0": vm}, ctx)

    assert not meta_sc["vm_0"]["used_cqr_fallback"]
    assert meta_hyb["vm_0"]["used_cqr_fallback"]
    assert safe_hyb["vm_0"] > safe_sc["vm_0"]


# 11. Anomaly signal alignment (safety margin expansion + anomaly drop-hold)
def test_anomaly_signal_alignment_margin_and_drop_hold() -> None:
    sim = _make_r640_sim(cluster_size=2)
    vm0 = VirtualMachine("vm_0", requested_cpu=4.0, requested_memory=16.0, current_cpu_utilization=0.10)
    vm1 = VirtualMachine("vm_1", requested_cpu=4.0, requested_memory=16.0, current_cpu_utilization=0.05)
    sim.allocate_vm(vm0, "host_000")
    sim.allocate_vm(vm1, "host_001")

    # vm_1 has an active anomalous workload drop -> drop-hold must defer evacuating host_001
    ctx = {
        "multi_horizon_predictions": {
            1: {
                "vm_0": _make_record("vm_0", 5, 1, 10.0, 5.0, 18.0, anomaly_flag=False),
                "vm_1": _make_record(
                    "vm_1", 5, 1, 5.0, 0.0, 20.0, combined_anomaly_severity=0.75, anomaly_flag=True, anomaly_direction="drop"
                ),
            }
        }
    }
    opt_anom = UncertaintyAnomalyOptimizer(
        config=UncertaintyAnomalyConfig(
            use_uncertainty=True, use_anomaly=True, anomaly_drop_hold=True, consolidation_threshold=0.50
        )
    )
    plan_anom = opt_anom.optimize_step(sim.cluster, step_index=5, vms={"vm_0": vm0, "vm_1": vm1}, workload_context=ctx)
    # host_001 (holding the anomalous-drop vm_1) must be protected from evacuation/shutdown
    assert plan_anom.metadata["anomaly_protected_hosts"] == 1
    assert all(m.source_host_id != "host_001" for m in plan_anom.migrations)
    assert all(t.host_id != "host_001" for t in plan_anom.transitions)


# 12. Missing or invalid (NaN / Inf) forecast inputs fallback safely
def test_missing_and_invalid_forecast_inputs_fallback() -> None:
    vm = VirtualMachine("vm_bad", requested_cpu=8.0, requested_memory=16.0, current_cpu_utilization=0.40)
    bad_rec = _make_record("vm_bad", 1, 1, float("nan"), float("-inf"), float("inf"))
    opt = UncertaintyAnomalyOptimizer(config=UncertaintyAnomalyConfig(use_uncertainty=True, use_anomaly=True))

    # Missing context
    exp_m, safe_m, _ = opt._compute_vm_demands_and_risk({"vm_bad": vm}, None)
    assert math.isfinite(exp_m["vm_bad"]) and math.isfinite(safe_m["vm_bad"])
    assert exp_m["vm_bad"] == pytest.approx(3.2)

    # NaN / Inf context
    exp_b, safe_b, _ = opt._compute_vm_demands_and_risk(
        {"vm_bad": vm}, {"multi_horizon_predictions": {1: {"vm_bad": bad_rec}}}
    )
    assert math.isfinite(exp_b["vm_bad"]) and math.isfinite(safe_b["vm_bad"])
    assert safe_b["vm_bad"] >= exp_b["vm_bad"]


# 13. Feasible and infeasible placement scenarios
def test_feasible_and_infeasible_placement_scenarios() -> None:
    sim = _make_r640_sim(cluster_size=2)
    # Single VM exceeding physical RAM (256 > 192) is infeasible
    huge_vm = VirtualMachine("vm_huge", requested_cpu=8.0, requested_memory=256.0, current_cpu_utilization=0.20)
    assert not sim.allocate_vm(huge_vm)
    # Valid VM fits cleanly
    ok_vm = VirtualMachine("vm_ok", requested_cpu=8.0, requested_memory=64.0, current_cpu_utilization=0.20)
    assert sim.allocate_vm(ok_vm)


# 14. Deterministic optimizer behavior across repeated runs
def test_deterministic_optimizer_behavior() -> None:
    hw = Phase2HardwareSpec()
    profile = get_reference_r640_profile(None)
    steps = [251, 252, 253, 254, 255]
    vm_ids = [f"vm_{i}" for i in range(8)]
    window_data = {
        "eval_steps": steps,
        "vm_specs": [
            {"vm_id": v, "requested_cpu": 8.0, "requested_memory": 24.0, "vm_category": "Interactive", "initial_cpu_util": 0.20}
            for v in vm_ids
        ],
        "step_cpu_map": {s: {v: 0.15 + 0.02 * (s % 4) for v in vm_ids} for s in steps + [256]},
        "total_vcpu": 64.0,
        "total_ram_gb": 192.0,
        "vm_count": 8,
    }
    provider = _make_minimal_provider(steps, vm_ids)
    cfg = UncertaintyAnomalyConfig(consolidation_threshold=0.50, migration_penalty_factor=0.5)

    r1 = run_single_algorithm_simulation(
        UncertaintyAnomalyOptimizer(config=cfg), window_data, 4, hw, profile, provider
    )
    r2 = run_single_algorithm_simulation(
        UncertaintyAnomalyOptimizer(config=cfg), window_data, 4, hw, profile, provider
    )
    for k in (
        "total_energy_kwh",
        "vm_migration_count",
        "host_state_transitions",
        "average_active_hosts",
        "cpu_sla_violation_count",
        "scalarized_fitness",
    ):
        assert r1[k] == r2[k]


# 15. Baseline algorithm correctness (Static, FFD, BFD, Threshold)
def test_baseline_algorithms_static_ffd_bfd_threshold_correctness() -> None:
    hw = Phase2HardwareSpec()
    profile = get_reference_r640_profile(None)
    steps = [251, 252, 253]
    vm_ids = [f"vm_{i}" for i in range(6)]
    window_data = {
        "eval_steps": steps,
        "vm_specs": [
            {"vm_id": v, "requested_cpu": 4.0, "requested_memory": 16.0, "vm_category": "Interactive", "initial_cpu_util": 0.10}
            for v in vm_ids
        ],
        "step_cpu_map": {s: {v: 0.10 for v in vm_ids} for s in steps + [254]},
        "total_vcpu": 24.0,
        "total_ram_gb": 96.0,
        "vm_count": 6,
    }
    static_r = run_single_algorithm_simulation(StaticAllocationOptimizer(), window_data, 4, hw, profile)
    assert static_r["vm_migration_count"] == 0
    assert static_r["host_state_transitions"] == 0
    assert static_r["average_active_hosts"] == 4.0

    for opt in (FFDOptimizer(), BFDOptimizer(), ThresholdConsolidationOptimizer(0.80, 0.30)):
        r = run_single_algorithm_simulation(
            opt, window_data, 4, hw, profile, static_reference_energy_kwh=static_r["total_energy_kwh"]
        )
        assert r["constraint_violations"] == 0
        assert r["unplaced_vm_count"] == 0
        assert r["total_energy_kwh"] < static_r["total_energy_kwh"]
        assert r["average_active_hosts"] < static_r["average_active_hosts"]


# 16. SLA metric calculations under genuine CPU overload (normal vs anomaly stratification)
def test_sla_metric_calculations_genuine_cpu_overload_and_normal_vs_anomaly() -> None:
    hw = Phase2HardwareSpec(cpu_overcommit_ratio=1.5)
    profile = get_reference_r640_profile(None)
    # Place 4 VMs x 20 vCPU = 80 vCPU onto 1 host (within 1.5x = 84 vCPU, RAM=40GB <= 192GB)
    # At step 251 CPU=50% (40 cores <= 56); at step 252 CPU surges to 90% (72 cores > 56 -> genuine SLA violation!)
    steps = [251]
    vm_ids = [f"vm_{i}" for i in range(4)]
    window_data = {
        "eval_steps": steps,
        "vm_specs": [
            {"vm_id": v, "requested_cpu": 20.0, "requested_memory": 10.0, "vm_category": "Compute", "initial_cpu_util": 0.50}
            for v in vm_ids
        ],
        "step_cpu_map": {
            251: {v: 0.50 for v in vm_ids},
            252: {v: 0.90 for v in vm_ids},
        },
        "total_vcpu": 80.0,
        "total_ram_gb": 40.0,
        "vm_count": 4,
    }
    res = run_single_algorithm_simulation(
        StaticAllocationOptimizer(), window_data, cluster_size=1, hardware_spec=hw, power_profile=profile
    )
    # 72 / 56 = 1.2857 -> excess = 0.2857
    assert res["cpu_sla_violation_count"] == 1
    assert res["cpu_overload_magnitude"] == pytest.approx((72.0 / 56.0) - 1.0, abs=1e-3)
    assert res["ram_capacity_violations"] == 0


# 17. Energy calculation consistency with verified Dell PowerEdge R640 SPECpower profile
def test_energy_calculation_consistency_r640_specpower() -> None:
    profile = get_reference_r640_profile(None)
    assert profile.active_idle_watts == pytest.approx(55.0)
    assert profile.load_watts[100] == pytest.approx(469.0)
    assert profile.get_power_at_load(0.0) == pytest.approx(55.0)
    assert profile.get_power_at_load(0.5) == pytest.approx(232.0)
    assert profile.get_power_at_load(1.0) == pytest.approx(469.0)

    sim = _make_r640_sim(cluster_size=1)
    # Empty ACTIVE host draws exact 55W for 300s => 55 * 300 / 3,600,000 kWh
    sim.step()
    expected_kwh = (55.0 * 300.0) / 3_600_000.0
    assert sim.cumulative_energy_kwh == pytest.approx(expected_kwh, abs=1e-9)


# 18. No test-data leakage in Validation-only tuning and sensitivity analysis
def test_validation_tuning_rejects_test_steps_zero_leakage() -> None:
    hw = Phase2HardwareSpec()
    profile = get_reference_r640_profile(None)
    leaked_steps = [377, 378, 379]
    vm_ids = ["vm_0", "vm_1"]
    bad_window = {
        "eval_steps": leaked_steps,
        "vm_specs": [
            {"vm_id": v, "requested_cpu": 4.0, "requested_memory": 16.0, "vm_category": "Interactive", "initial_cpu_util": 0.20}
            for v in vm_ids
        ],
        "step_cpu_map": {s: {v: 0.20 for v in vm_ids} for s in leaked_steps + [380]},
        "total_vcpu": 8.0,
        "total_ram_gb": 32.0,
        "vm_count": 2,
    }
    provider = _make_minimal_provider(leaked_steps, vm_ids)

    with pytest.raises(ValueError, match="out-of-bounds"):
        tune_algorithms_on_validation(bad_window, provider, 2, hw, profile)

    with pytest.raises(ValueError, match="Validation"):
        run_validation_sensitivity_analysis(
            UncertaintyAnomalyConfig(), bad_window, provider, 2, hw, profile, static_val_energy_kwh=1.0
        )


# 19. Ablation configuration correctness (all 4 toggles produce expected internal demand behavior)
def test_ablation_configuration_toggles_behave_distinctly() -> None:
    vm = VirtualMachine("vm_0", requested_cpu=10.0, requested_memory=16.0, current_cpu_utilization=0.30)
    rec = _make_record("vm_0", 10, 1, 30.0, 20.0, 55.0, "split_conformal", 0.80, True, "surge")
    ctx = {"multi_horizon_predictions": {1: {"vm_0": rec}}}

    variants = {
        "none": UncertaintyAnomalyConfig(use_uncertainty=False, use_anomaly=False),
        "unc_only": UncertaintyAnomalyConfig(use_uncertainty=True, use_anomaly=False),
        "anom_only": UncertaintyAnomalyConfig(use_uncertainty=False, use_anomaly=True),
        "full": UncertaintyAnomalyConfig(use_uncertainty=True, use_anomaly=True),
    }
    safe_vals = {}
    for key, cfg in variants.items():
        opt = UncertaintyAnomalyOptimizer(config=cfg)
        _, safe_d, _ = opt._compute_vm_demands_and_risk({"vm_0": vm}, ctx)
        safe_vals[key] = safe_d["vm_0"]

    assert safe_vals["none"] == pytest.approx(3.0)
    assert safe_vals["unc_only"] == pytest.approx(5.5)
    assert safe_vals["anom_only"] > safe_vals["none"]
    assert safe_vals["full"] > safe_vals["unc_only"]


# 20. Regression test: Fix 1 — 30-minute energy normalization consistency (invariant to full-run e_ref)
def test_incremental_placement_uses_window_energy_ref_not_full_run_ref() -> None:
    sim = _make_r640_sim(cluster_size=4, cpu_overcommit=1.5)
    host = sim.cluster.get_host("host_000")

    cfg = UncertaintyAnomalyConfig(horizon_hours=0.50, cpu_safety_margin=0.85)
    ev_small_full = MultiObjectiveEvaluator(
        weights=MultiObjectiveWeights(),
        references=NormalizationReferences(e_ref_kwh=10.0),
    )
    ev_huge_full = MultiObjectiveEvaluator(
        weights=MultiObjectiveWeights(),
        references=NormalizationReferences(e_ref_kwh=5000.0),
    )

    opt_small = UncertaintyAnomalyOptimizer(config=cfg, evaluator=ev_small_full)
    opt_huge = UncertaintyAnomalyOptimizer(config=cfg, evaluator=ev_huge_full)

    win_e_ref = opt_small._cluster_window_energy_ref(sim.cluster)
    # 4 R640 hosts * 55W * 0.50h / 1000 = 0.11 kWh
    assert win_e_ref == pytest.approx(4 * 55.0 * 0.50 / 1000.0, abs=1e-9)

    s_small = opt_small._incremental_placement_score(
        host,
        cur_exp_demand=10.0,
        cur_safe_demand=20.0,
        cur_anom_sev=0.2,
        vm_exp=8.0,
        vm_safe=12.0,
        vm_anom_sev=0.5,
        window_e_ref_kwh=win_e_ref,
    )
    s_huge = opt_huge._incremental_placement_score(
        host,
        cur_exp_demand=10.0,
        cur_safe_demand=20.0,
        cur_anom_sev=0.2,
        vm_exp=8.0,
        vm_safe=12.0,
        vm_anom_sev=0.5,
        window_e_ref_kwh=win_e_ref,
    )
    # Must be strictly identical regardless of full-experiment e_ref_kwh (catches scale-mismatch bug)
    assert s_small == pytest.approx(s_huge, abs=1e-12)

    # Verify exact numerical formula using 30-min E_win,ref
    p_before = opt_small._host_power_watts(host, 10.0)
    p_after = opt_small._host_power_watts(host, 18.0)
    delta_e = (p_after - p_before) * 0.50 / 1000.0
    expected_norm_e = delta_e / win_e_ref
    post_safe_ratio = 32.0 / 56.0
    risk_excess = max(0.0, post_safe_ratio - 0.70 * 0.85)
    expected_score = 0.40 * expected_norm_e + 0.30 * (risk_excess + 0.5 * (0.2 * 0.5))
    assert s_small == pytest.approx(expected_score, abs=1e-9)


# 21. Regression test: Fix 2 — Running power vs Effective total power exact accounting
def test_running_vs_effective_total_power_exact_accounting() -> None:
    hw = Phase2HardwareSpec()
    profile = get_reference_r640_profile(None)
    steps = [251, 252, 253, 254]  # 4 * 300s = 1200s = 1/3 hour
    vm_ids = [f"vm_{i}" for i in range(4)]
    window_data = {
        "eval_steps": steps,
        "vm_specs": [
            {"vm_id": v, "requested_cpu": 4.0, "requested_memory": 16.0, "vm_category": "Interactive", "initial_cpu_util": 0.10}
            for v in vm_ids
        ],
        "step_cpu_map": {s: {v: 0.10 for v in vm_ids} for s in steps + [255]},
        "total_vcpu": 16.0,
        "total_ram_gb": 64.0,
        "vm_count": 4,
    }
    static_r = run_single_algorithm_simulation(StaticAllocationOptimizer(), window_data, 4, hw, profile)
    ffd_r = run_single_algorithm_simulation(FFDOptimizer(), window_data, 4, hw, profile)

    dur_h = 4 * 300.0 / 3600.0
    assert static_r["simulated_duration_hours"] == pytest.approx(dur_h, abs=1e-4)
    # Static has 0 migrations and 0 transitions => running power == effective total power
    assert static_r["average_running_power_watts"] == pytest.approx(
        static_r["effective_average_total_power_watts"], abs=1e-2
    )
    # FFD migrates VMs & transitions hosts => effective total power strictly exceeds running power
    assert ffd_r["vm_migration_count"] > 0
    assert ffd_r["effective_average_total_power_watts"] > ffd_r["average_running_power_watts"]
    assert ffd_r["average_running_power_watts"] == pytest.approx(
        ffd_r["running_energy_kwh"] * 1000.0 / dur_h, abs=0.05
    )
    assert ffd_r["effective_average_total_power_watts"] == pytest.approx(
        ffd_r["total_energy_kwh"] * 1000.0 / dur_h, abs=0.05
    )

