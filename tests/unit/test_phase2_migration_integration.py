"""Unit Tests for Phase 2 Task 9: VM Consolidation, Safe Migration & Host Lifecycle Integration.

Covers all 24 unit verification items (item 25 end-to-end workflow is in integration tests):
 1. Valid VM migration.
 2. Invalid destination rejection.
 3. CPU capacity rejection.
 4. RAM capacity rejection.
 5. Inactive host rejection (STANDBY / LOW_POWER / OFF).
 6. STARTING host rejection.
 7. VM conservation.
 8. Source host evacuation.
 9. Empty host power transition (STANDBY, LOW_POWER, OFF).
10. Nonempty host transition rejection.
11. Migration energy accounting.
12. Failed migration rollback.
13. Duplicate migration prevention.
14. Cooldown protection.
15. Startup delay handling.
16. Workload increase handling.
17. Workload decrease handling.
18. Anomaly-aware migration decisions.
19. Uncertainty-aware placement (safe headroom enforcement).
20. Missing forecast fallback.
21. Stale forecast fallback.
22. Insufficient destination capacity.
23. Deterministic simulation.
24. Energy accounting consistency (running vs effective total power).
"""

from __future__ import annotations

import pytest

from ml.data.specpower_loader import get_reference_r640_profile
from ml.forecasting.integration import UnifiedPredictionRecord
from optimization.algorithms.uncertainty_anomaly import UncertaintyAnomalyConfig
from optimization.migration import (
    ConsolidationOrchestrator,
    ConsolidationOrchestratorConfig,
    ForecastContextBuilder,
    HostLifecycleManager,
    SafeMigrationManager,
)
from optimization.models import HostTransitionAction, MigrationAction
from optimization.phase2_benchmark import Phase2HardwareSpec
from simulation.core import DataCenterSimulator
from simulation.energy.power_models import HostPowerState
from simulation.models.cluster import DataCenterCluster
from simulation.models.vm import VirtualMachine


def _make_sim(cluster_size: int = 3, cpu_overcommit: float = 1.5) -> DataCenterSimulator:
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


def _rec(
    vm_id: str,
    step_index: int,
    h: int,
    pred: float,
    lo: float,
    hi: float,
    anom_flag: bool = False,
    anom_sev: float = 0.0,
    anom_dir: str = "normal",
) -> UnifiedPredictionRecord:
    return UnifiedPredictionRecord(
        cohort_id="unit",
        vm_id=vm_id,
        timestamp=step_index * 300,
        step_index=step_index,
        horizon_steps=h,
        horizon_minutes=h * 5,
        predicted_cpu=pred,
        lower_bound=lo,
        upper_bound=hi,
        uncertainty_width=max(0.0, hi - lo),
        nominal_coverage=0.90,
        selected_model="XGBoost",
        calibration_method="split_conformal",
        iforest_score=0.1,
        rolling_mad_score=0.1,
        forecast_residual_score=0.1,
        combined_anomaly_severity=anom_sev,
        anomaly_flag=anom_flag,
        anomaly_direction=anom_dir,
    )


# 1. Valid VM migration
def test_01_valid_vm_migration() -> None:
    sim = _make_sim(2)
    vm = VirtualMachine("vm_0", requested_cpu=4.0, requested_memory=16.0, current_cpu_utilization=0.20)
    assert sim.allocate_vm(vm, "host_000")
    mgr = SafeMigrationManager(enforce_benefit_gate=False)
    evt = mgr.validate_and_execute_migration(
        sim, MigrationAction("vm_0", "host_000", "host_001", "consolidation"), 1, set(),
        expected_vm_ids={"vm_0"}, expected_total_cpu=4.0, expected_total_ram=16.0,
    )
    assert evt.status == "executed"
    assert evt.rejection_reason is None
    assert "vm_0" in sim.cluster.get_host("host_001").allocated_vms
    assert "vm_0" not in sim.cluster.get_host("host_000").allocated_vms


# 2. Invalid destination rejection
def test_02_invalid_destination_rejection() -> None:
    sim = _make_sim(2)
    vm = VirtualMachine("vm_0", requested_cpu=4.0, requested_memory=16.0, current_cpu_utilization=0.20)
    sim.allocate_vm(vm, "host_000")
    mgr = SafeMigrationManager(enforce_benefit_gate=False)
    evt = mgr.validate_and_execute_migration(
        sim, MigrationAction("vm_0", "host_000", "host_missing", "consolidation"), 1, set()
    )
    assert evt.status == "rejected"
    assert evt.rejection_reason == "invalid_destination_host"
    assert "vm_0" in sim.cluster.get_host("host_000").allocated_vms


# 3. CPU capacity rejection
def test_03_cpu_capacity_rejection() -> None:
    sim = _make_sim(2, cpu_overcommit=1.5)  # 84 vCPU max
    for i in range(4):
        assert sim.allocate_vm(VirtualMachine(f"fill_{i}", requested_cpu=20.0, requested_memory=8.0), "host_001")
    vm = VirtualMachine("vm_big", requested_cpu=10.0, requested_memory=8.0, current_cpu_utilization=0.10)
    assert sim.allocate_vm(vm, "host_000")
    mgr = SafeMigrationManager(enforce_benefit_gate=False)
    evt = mgr.validate_and_execute_migration(
        sim, MigrationAction("vm_big", "host_000", "host_001", "consolidation"), 1, set()
    )
    assert evt.status == "rejected"
    assert evt.rejection_reason == "cpu_capacity_exceeded"


# 4. RAM capacity rejection (strict zero overcommit)
def test_04_ram_capacity_rejection() -> None:
    sim = _make_sim(2)
    assert sim.allocate_vm(VirtualMachine("vm_fill", requested_cpu=4.0, requested_memory=160.0), "host_001")
    assert sim.allocate_vm(VirtualMachine("vm_move", requested_cpu=4.0, requested_memory=64.0), "host_000")
    mgr = SafeMigrationManager(enforce_benefit_gate=False)
    evt = mgr.validate_and_execute_migration(
        sim, MigrationAction("vm_move", "host_000", "host_001", "consolidation"), 1, set()
    )
    assert evt.status == "rejected"
    assert evt.rejection_reason == "ram_capacity_exceeded"


# 5. Inactive host rejection (STANDBY / LOW_POWER / OFF)
def test_05_inactive_host_rejection() -> None:
    sim = _make_sim(4)
    assert sim.allocate_vm(VirtualMachine("vm_0", requested_cpu=4.0, requested_memory=16.0), "host_000")
    sim.transition_host("host_001", HostPowerState.STANDBY)
    sim.transition_host("host_002", HostPowerState.LOW_POWER)
    sim.transition_host("host_003", HostPowerState.OFF)
    mgr = SafeMigrationManager(enforce_benefit_gate=False)
    for hid in ("host_001", "host_002", "host_003"):
        evt = mgr.validate_and_execute_migration(
            sim, MigrationAction("vm_0", "host_000", hid, "consolidation"), 1, set()
        )
        assert evt.status == "rejected"
        assert evt.rejection_reason == "destination_inactive"


# 6. STARTING host rejection
def test_06_starting_host_rejection() -> None:
    sim = _make_sim(2)
    assert sim.allocate_vm(VirtualMachine("vm_0", requested_cpu=4.0, requested_memory=16.0), "host_000")
    sim.transition_host("host_001", HostPowerState.STANDBY)
    sim.transition_host("host_001", HostPowerState.ACTIVE)
    assert sim.cluster.get_host("host_001").state == HostPowerState.STARTING
    mgr = SafeMigrationManager(enforce_benefit_gate=False)
    evt = mgr.validate_and_execute_migration(
        sim, MigrationAction("vm_0", "host_000", "host_001", "consolidation"), 1, set()
    )
    assert evt.status == "rejected"
    assert evt.rejection_reason == "destination_starting"


# 7 & 8. VM conservation & source host evacuation
def test_07_08_vm_conservation_and_source_host_evacuation() -> None:
    sim = _make_sim(2)
    vm0 = VirtualMachine("vm_0", requested_cpu=4.0, requested_memory=16.0, current_cpu_utilization=0.10)
    vm1 = VirtualMachine("vm_1", requested_cpu=4.0, requested_memory=16.0, current_cpu_utilization=0.10)
    sim.allocate_vm(vm0, "host_000")
    sim.allocate_vm(vm1, "host_001")
    mgr = SafeMigrationManager(enforce_benefit_gate=False)
    life = HostLifecycleManager(idle_target_state=HostPowerState.STANDBY)
    evts = mgr.execute_plan_migrations(
        sim, [MigrationAction("vm_1", "host_001", "host_000", "consolidation")], 1,
        expected_vm_ids={"vm_0", "vm_1"}, expected_total_cpu=8.0, expected_total_ram=32.0,
    )
    assert evts[0].status == "executed"
    assert len(sim.cluster.get_host("host_001").allocated_vms) == 0
    l_evts = life.execute_powerdowns(
        sim, [HostTransitionAction("host_001", HostPowerState.STANDBY, "evac")], 1, evacuated_host_ids={"host_001"}
    )
    assert l_evts[0].status == "executed"
    assert life.evacuated_hosts_count == 1
    sim.verify_vm_conservation({"vm_0", "vm_1"}, 8.0, 32.0)


# 9. Empty host power transitions (STANDBY, LOW_POWER, OFF)
def test_09_empty_host_power_transitions() -> None:
    for target in (HostPowerState.STANDBY, HostPowerState.LOW_POWER, HostPowerState.OFF):
        sim = _make_sim(1)
        life = HostLifecycleManager(idle_target_state=target)
        evt = life.execute_transition(sim, HostTransitionAction("host_000", target, "idle"), 1, True)
        assert evt.status == "executed"
        assert sim.cluster.get_host("host_000").state == target


# 10. Nonempty host transition rejection
def test_10_nonempty_host_transition_rejection() -> None:
    sim = _make_sim(1)
    sim.allocate_vm(VirtualMachine("vm_0", requested_cpu=4.0, requested_memory=16.0), "host_000")
    life = HostLifecycleManager(idle_target_state=HostPowerState.STANDBY)
    evt = life.execute_transition(sim, HostTransitionAction("host_000", HostPowerState.STANDBY, "bad"), 1)
    assert evt.status == "rejected"
    assert evt.reason == "non_empty_host_transition_rejected"
    assert sim.cluster.get_host("host_000").state == HostPowerState.ACTIVE


# 11. Migration energy accounting (charged once per successful migration, zero on rejected)
def test_11_migration_energy_accounting() -> None:
    sim = _make_sim(2)
    sim.allocate_vm(VirtualMachine("vm_0", requested_cpu=4.0, requested_memory=16.0), "host_000")
    mgr = SafeMigrationManager(enforce_benefit_gate=False)
    e_bad = mgr.validate_and_execute_migration(
        sim, MigrationAction("vm_0", "host_000", "host_999", "bad"), 1, set()
    )
    assert e_bad.migration_energy_kwh == 0.0
    assert sim.cumulative_migration_energy_kwh == 0.0
    e_ok = mgr.validate_and_execute_migration(
        sim, MigrationAction("vm_0", "host_000", "host_001", "ok"), 1, set()
    )
    assert e_ok.migration_energy_kwh == pytest.approx(0.0005, abs=1e-9)
    assert sim.cumulative_migration_energy_kwh == pytest.approx(0.0005, abs=1e-9)


# 12. Failed migration rollback (genuine mid-flight failure after source removal + target-only partial state)
def test_12_failed_migration_rollback() -> None:
    # Subcase A: True mid-flight failure AFTER source_host.remove_vm() during target_host.allocate_vm()
    sim = _make_sim(2)
    vm = VirtualMachine("vm_rb", requested_cpu=4.0, requested_memory=16.0, current_cpu_utilization=0.20)
    sim.allocate_vm(vm, "host_000")
    tgt = sim.cluster.get_host("host_001")
    orig_tgt_alloc = tgt.allocate_vm
    removed_before_failure = {"flag": False}

    def _midflight_boom(v: VirtualMachine) -> None:
        # Confirm AllocationManager ALREADY removed vm from source host before this failure!
        removed_before_failure["flag"] = v.vm_id not in sim.cluster.get_host("host_000").allocated_vms
        raise RuntimeError("Simulated mid-flight target allocation failure after source removal")

    tgt.allocate_vm = _midflight_boom  # type: ignore[method-assign]
    mgr = SafeMigrationManager(enforce_benefit_gate=False)
    evt = mgr.validate_and_execute_migration(
        sim, MigrationAction("vm_rb", "host_000", "host_001", "consolidation"), 1, set(),
        expected_vm_ids={"vm_rb"}, expected_total_cpu=4.0, expected_total_ram=16.0,
    )
    tgt.allocate_vm = orig_tgt_alloc  # type: ignore[method-assign]

    assert removed_before_failure["flag"] is True
    assert evt.status == "failed"
    assert evt.rollback_verified is True
    assert evt.migration_energy_kwh == 0.0
    assert sim.cumulative_migration_energy_kwh == 0.0
    assert "vm_rb" in sim.cluster.get_host("host_000").allocated_vms
    assert "vm_rb" not in sim.cluster.get_host("host_001").allocated_vms
    assert sim.cluster.get_host("host_000").get_cpu_allocated() == pytest.approx(4.0)
    assert sim.cluster.get_host("host_000").get_memory_allocated() == pytest.approx(16.0)
    assert sim.cluster.get_host("host_001").get_cpu_allocated() == pytest.approx(0.0)
    assert sim.cluster.get_host("host_001").get_memory_allocated() == pytest.approx(0.0)

    # Subcase B: Partial failure leaving VM exclusively on target host before exception
    sim2 = _make_sim(2)
    vm2 = VirtualMachine("vm_tgt_only", requested_cpu=6.0, requested_memory=24.0, current_cpu_utilization=0.20)
    sim2.allocate_vm(vm2, "host_000")

    def _partial_move_then_fail(vm_id: str, target_host_id: str, reason: str = "consolidation") -> bool:
        moved = sim2.cluster.get_host("host_000").remove_vm(vm_id)
        sim2.cluster.get_host(target_host_id).allocate_vm(moved)
        raise RuntimeError("Failure after target allocation before commit")

    sim2.migrate_vm = _partial_move_then_fail  # type: ignore[method-assign]
    mgr2 = SafeMigrationManager(enforce_benefit_gate=False)
    evt2 = mgr2.validate_and_execute_migration(
        sim2, MigrationAction("vm_tgt_only", "host_000", "host_001", "consolidation"), 1, set(),
        expected_vm_ids={"vm_tgt_only"}, expected_total_cpu=6.0, expected_total_ram=24.0,
    )
    assert evt2.status == "failed"
    assert evt2.rollback_verified is True
    assert evt2.migration_energy_kwh == 0.0
    assert "vm_tgt_only" in sim2.cluster.get_host("host_000").allocated_vms
    assert "vm_tgt_only" not in sim2.cluster.get_host("host_001").allocated_vms
    assert vm2.assigned_host_id == "host_000"
    assert sim2.cluster.get_host("host_000").get_cpu_allocated() == pytest.approx(6.0)
    assert sim2.cluster.get_host("host_001").get_cpu_allocated() == pytest.approx(0.0)


# 13. Duplicate migration prevention in same step
def test_13_duplicate_migration_prevention() -> None:
    sim = _make_sim(3)
    sim.allocate_vm(VirtualMachine("vm_0", requested_cpu=4.0, requested_memory=16.0), "host_000")
    mgr = SafeMigrationManager(cooldown_steps=0, enforce_benefit_gate=False)
    evts = mgr.execute_plan_migrations(
        sim,
        [
            MigrationAction("vm_0", "host_000", "host_001", "first"),
            MigrationAction("vm_0", "host_001", "host_002", "second_same_step"),
        ],
        step_index=1,
    )
    assert evts[0].status == "executed"
    assert evts[1].status == "rejected"
    assert evts[1].rejection_reason == "duplicate_migration_in_step"


# 14. Cooldown protection across consecutive steps
def test_14_cooldown_protection() -> None:
    sim = _make_sim(2)
    sim.allocate_vm(VirtualMachine("vm_0", requested_cpu=4.0, requested_memory=16.0), "host_000")
    mgr = SafeMigrationManager(cooldown_steps=2, enforce_benefit_gate=False)
    e1 = mgr.validate_and_execute_migration(
        sim, MigrationAction("vm_0", "host_000", "host_001", "consolidation"), 1, set()
    )
    assert e1.status == "executed"
    # Step 2 is within cooldown (2 - 1 <= 2) -> rejected
    e2 = mgr.validate_and_execute_migration(
        sim, MigrationAction("vm_0", "host_001", "host_000", "consolidation"), 2, set()
    )
    assert e2.status == "rejected"
    assert e2.rejection_reason == "cooldown_active"
    # Step 4 is past cooldown (4 - 1 > 2) -> allowed
    e3 = mgr.validate_and_execute_migration(
        sim, MigrationAction("vm_0", "host_001", "host_000", "consolidation"), 4, set()
    )
    assert e3.status == "executed"


# 15 & 16. Startup delay handling & workload increase host activation
def test_15_16_startup_delay_and_workload_increase_handling() -> None:
    hw = Phase2HardwareSpec()
    steps = [10, 11, 12]
    vm_ids = [f"v{i}" for i in range(8)]
    # 8 VMs x 16 vCPU = 128 vCPU on 2 ACTIVE hosts (64 vCPU/host); 1 STANDBY reserve
    window_data = {
        "eval_steps": steps,
        "vm_specs": [
            {"vm_id": v, "requested_cpu": 16.0, "requested_memory": 16.0, "vm_category": "Compute", "initial_cpu_util": 0.40}
            for v in vm_ids
        ],
        "step_cpu_map": {
            10: {v: 0.40 for v in vm_ids},
            11: {v: 0.90 for v in vm_ids},
            12: {v: 0.90 for v in vm_ids},
            13: {v: 0.90 for v in vm_ids},
        },
        "total_vcpu": 128.0,
        "total_ram_gb": 128.0,
        "vm_count": 8,
    }
    preidx = {
        (s, h, cm): {v: _rec(v, s, h, 90.0 if s >= 11 else 45.0, 40.0, 95.0 if s >= 11 else 55.0) for v in vm_ids}
        for s in steps
        for h in (1, 3, 6)
        for cm in ("split_conformal", "cqr")
    }
    cfg = ConsolidationOrchestratorConfig(
        hardware_spec=hw,
        optimizer_config=UncertaintyAnomalyConfig(cpu_safety_margin=0.80, consolidation_threshold=0.25),
    )
    orch = ConsolidationOrchestrator.from_window_data(
        window_data, cluster_size=3, config=cfg, initial_standby_hosts=1, preindexed_predictions=preidx
    )
    recs = orch.run_trace(steps, window_data["step_cpu_map"])
    # Step 11 triggers wake-up -> host enters STARTING (60s latency, zero VMs placed during STARTING)
    assert any(r.starting_hosts == 1 for r in recs)
    summ = orch.get_summary()
    assert summ["consolidation"]["host_startups"] >= 1
    assert summ["consolidation"]["final_active_hosts"] == 3
    assert summ["safety"]["inactive_host_vm_violations"] == 0
    assert summ["safety"]["vm_conservation_violations"] == 0


# 17. Workload decrease handling -> safe consolidation & standby transition
def test_17_workload_decrease_handling() -> None:
    hw = Phase2HardwareSpec()
    steps = [10, 11, 12]
    vm_ids = [f"v{i}" for i in range(6)]
    window_data = {
        "eval_steps": steps,
        "vm_specs": [
            {"vm_id": v, "requested_cpu": 8.0, "requested_memory": 16.0, "vm_category": "Interactive", "initial_cpu_util": 0.45}
            for v in vm_ids
        ],
        "step_cpu_map": {
            10: {v: 0.45 for v in vm_ids},
            11: {v: 0.10 for v in vm_ids},
            12: {v: 0.08 for v in vm_ids},
            13: {v: 0.08 for v in vm_ids},
        },
        "total_vcpu": 48.0,
        "total_ram_gb": 96.0,
        "vm_count": 6,
    }
    preidx = {
        (s, h, cm): {v: _rec(v, s, h, 45.0 if s == 10 else 10.0, 5.0, 50.0 if s == 10 else 15.0) for v in vm_ids}
        for s in steps
        for h in (1, 3, 6)
        for cm in ("split_conformal", "cqr")
    }
    cfg = ConsolidationOrchestratorConfig(
        hardware_spec=hw,
        optimizer_config=UncertaintyAnomalyConfig(cpu_safety_margin=0.80, consolidation_threshold=0.25),
    )
    orch = ConsolidationOrchestrator.from_window_data(
        window_data, cluster_size=3, config=cfg, preindexed_predictions=preidx
    )
    orch.run_trace(steps, window_data["step_cpu_map"])
    summ = orch.get_summary()
    assert summ["consolidation"]["evacuated_hosts"] >= 1
    assert summ["consolidation"]["final_standby_hosts"] >= 1
    assert summ["safety"]["vm_conservation_violations"] == 0


# 18. Anomaly-aware migration decisions (drop-hold protects anomalous host)
def test_18_anomaly_aware_migration_decisions() -> None:
    hw = Phase2HardwareSpec()
    window_data = {
        "eval_steps": [10],
        "vm_specs": [
            {"vm_id": "v0", "requested_cpu": 40.0, "requested_memory": 16.0, "vm_category": "A", "initial_cpu_util": 0.50},
            {"vm_id": "v1", "requested_cpu": 4.0, "requested_memory": 16.0, "vm_category": "A", "initial_cpu_util": 0.05},
        ],
        "step_cpu_map": {10: {"v0": 0.50, "v1": 0.05}, 11: {"v0": 0.50, "v1": 0.45}},
        "total_vcpu": 44.0,
        "total_ram_gb": 32.0,
        "vm_count": 2,
    }
    preidx = {
        (10, h, cm): {
            "v0": _rec("v0", 10, h, 50.0, 40.0, 55.0, anom_flag=False),  # 20/56 = 35.7% > 25% so host_000 won't evacuate
            "v1": _rec("v1", 10, h, 5.0, 0.0, 20.0, anom_flag=True, anom_sev=0.80, anom_dir="drop"),
        }
        for h in (1, 3, 6)
        for cm in ("split_conformal", "cqr")
    }
    orch_on = ConsolidationOrchestrator.from_window_data(
        window_data, cluster_size=2,
        config=ConsolidationOrchestratorConfig(
            hardware_spec=hw,
            optimizer_config=UncertaintyAnomalyConfig(use_anomaly=True, consolidation_threshold=0.25),
        ),
        preindexed_predictions=preidx,
    )
    orch_on.run_trace([10], window_data["step_cpu_map"])
    assert orch_on.get_summary()["consolidation"]["evacuated_hosts"] == 0

    orch_off = ConsolidationOrchestrator.from_window_data(
        window_data, cluster_size=2,
        config=ConsolidationOrchestratorConfig(
            hardware_spec=hw,
            optimizer_config=UncertaintyAnomalyConfig(use_anomaly=False, consolidation_threshold=0.25),
        ),
        preindexed_predictions=preidx,
    )
    orch_off.run_trace([10], window_data["step_cpu_map"])
    assert orch_off.get_summary()["consolidation"]["evacuated_hosts"] == 1


# 19. Uncertainty-aware placement (safe headroom rejects risky migration)
def test_19_uncertainty_aware_placement_safe_headroom() -> None:
    sim = _make_sim(2)
    sim.allocate_vm(VirtualMachine("v_host", requested_cpu=40.0, requested_memory=32.0, current_cpu_utilization=0.50), "host_001")
    sim.allocate_vm(VirtualMachine("v_move", requested_cpu=20.0, requested_memory=16.0, current_cpu_utilization=0.30), "host_000")
    mgr = SafeMigrationManager(cpu_safety_margin=0.80, enforce_safe_headroom=True, enforce_benefit_gate=False)
    # Calibrated safe demands: 35 + 15 = 50 > 0.80 * 56 = 44.8 cores -> rejected!
    evt = mgr.validate_and_execute_migration(
        sim,
        MigrationAction("v_move", "host_000", "host_001", "consolidation"),
        step_index=1,
        migrated_this_step=set(),
        safe_demands={"v_host": 35.0, "v_move": 15.0},
    )
    assert evt.status == "rejected"
    assert evt.rejection_reason == "insufficient_safe_headroom"


# 20. Missing forecast fallback blocks aggressive consolidation & logs audit event
def test_20_missing_forecast_fallback_blocks_consolidation() -> None:
    hw = Phase2HardwareSpec()
    window_data = {
        "eval_steps": [10],
        "vm_specs": [
            {"vm_id": "v0", "requested_cpu": 4.0, "requested_memory": 16.0, "vm_category": "A", "initial_cpu_util": 0.05},
            {"vm_id": "v1", "requested_cpu": 4.0, "requested_memory": 16.0, "vm_category": "A", "initial_cpu_util": 0.05},
        ],
        "step_cpu_map": {10: {"v0": 0.05, "v1": 0.05}, 11: {"v0": 0.05, "v1": 0.05}},
        "total_vcpu": 8.0,
        "total_ram_gb": 32.0,
        "vm_count": 2,
    }
    orch = ConsolidationOrchestrator.from_window_data(
        window_data, cluster_size=2,
        config=ConsolidationOrchestratorConfig(
            hardware_spec=hw,
            optimizer_config=UncertaintyAnomalyConfig(consolidation_threshold=0.25),
            block_consolidation_on_fallback=True,
        ),
        forecast_provider=None,
    )
    rec = orch.run_step(10, {"v0": 0.05, "v1": 0.05}, {"v0": 0.05, "v1": 0.05})
    assert rec.forecast_fallback_triggered is True
    assert rec.migrations_executed == 0
    assert len(orch.forecast_builder.audit_events) == 1
    assert orch.forecast_builder.audit_events[0].reason == "missing_forecast_provider"


# 21. Stale forecast fallback rejects misaligned timestamps & blocks orchestrator consolidation end-to-end
def test_21_stale_forecast_fallback() -> None:
    builder = ForecastContextBuilder(enforce_freshness=True, max_staleness_steps=0)
    stale_override = {
        1: {"v0": _rec("v0", step_index=5, h=1, pred=10.0, lo=5.0, hi=20.0)},  # stale vs step 10!
    }
    ctx = builder.build_step_context(step_index=10, active_vm_ids={"v0"}, override_multi_horizon=stale_override)
    assert ctx.fallback_triggered is True
    assert "v0" in ctx.stale_vm_ids
    assert "stale_forecast_records" in ctx.fallback_reasons

    # End-to-end ConsolidationOrchestrator.run_step() test with stale forecasts
    hw = Phase2HardwareSpec()
    window_data = {
        "eval_steps": [10],
        "vm_specs": [
            {"vm_id": "v0", "requested_cpu": 4.0, "requested_memory": 16.0, "vm_category": "A", "initial_cpu_util": 0.05},
            {"vm_id": "v1", "requested_cpu": 4.0, "requested_memory": 16.0, "vm_category": "A", "initial_cpu_util": 0.05},
        ],
        "step_cpu_map": {10: {"v0": 0.05, "v1": 0.05}, 11: {"v0": 0.05, "v1": 0.05}},
        "total_vcpu": 8.0,
        "total_ram_gb": 32.0,
        "vm_count": 2,
    }
    orch = ConsolidationOrchestrator.from_window_data(
        window_data,
        cluster_size=2,
        config=ConsolidationOrchestratorConfig(
            hardware_spec=hw,
            optimizer_config=UncertaintyAnomalyConfig(consolidation_threshold=0.25),
            enforce_forecast_freshness=True,
            max_forecast_staleness_steps=0,
            block_consolidation_on_fallback=True,
        ),
    )
    stale_step_override = {
        1: {
            "v0": _rec("v0", step_index=7, h=1, pred=5.0, lo=0.0, hi=12.0),
            "v1": _rec("v1", step_index=7, h=1, pred=5.0, lo=0.0, hi=12.0),
        }
    }
    rec = orch.run_step(
        10,
        {"v0": 0.05, "v1": 0.05},
        {"v0": 0.05, "v1": 0.05},
        override_multi_horizon=stale_step_override,
    )
    assert rec.forecast_fallback_triggered is True
    assert rec.migrations_executed == 0
    assert rec.hosts_evacuated == 0
    assert orch.get_summary()["safety"]["vm_conservation_violations"] == 0
    assert any(e.reason == "stale_forecast_records" for e in orch.forecast_builder.audit_events)


# 22. Insufficient destination capacity keeps VMs safely allocated
def test_22_insufficient_destination_capacity() -> None:
    hw = Phase2HardwareSpec()
    window_data = {
        "eval_steps": [0, 1],
        "vm_specs": [
            {"vm_id": f"v{i}", "requested_cpu": 4.0, "requested_memory": 60.0, "vm_category": "Mem", "initial_cpu_util": 0.05}
            for i in range(6)  # 3 per host = 180 GB / 192 GB -> cannot fit any 60 GB VM elsewhere
        ],
        "step_cpu_map": {s: {f"v{i}": 0.05 for i in range(6)} for s in (0, 1, 2)},
        "total_vcpu": 24.0,
        "total_ram_gb": 360.0,
        "vm_count": 6,
    }
    orch = ConsolidationOrchestrator.from_window_data(
        window_data, cluster_size=2,
        config=ConsolidationOrchestratorConfig(
            hardware_spec=hw,
            enforce_forecast_freshness=False,
            block_consolidation_on_fallback=False,
        ),
    )
    orch.run_trace([0, 1], window_data["step_cpu_map"])
    summ = orch.get_summary()
    assert summ["migration"]["successful_migrations"] == 0
    assert summ["safety"]["unplaced_vm_count"] == 0
    assert summ["safety"]["vm_conservation_violations"] == 0


# 23 & 24. Deterministic simulation & exact energy accounting consistency
def test_23_24_deterministic_simulation_and_energy_accounting() -> None:
    hw = Phase2HardwareSpec()
    steps = [10, 11, 12]
    vm_ids = [f"v{i}" for i in range(6)]
    window_data = {
        "eval_steps": steps,
        "vm_specs": [
            {"vm_id": v, "requested_cpu": 4.0, "requested_memory": 16.0, "vm_category": "A", "initial_cpu_util": 0.10}
            for v in vm_ids
        ],
        "step_cpu_map": {s: {v: 0.10 for v in vm_ids} for s in steps + [13]},
        "total_vcpu": 24.0,
        "total_ram_gb": 96.0,
        "vm_count": 6,
    }
    preidx = {
        (s, h, cm): {v: _rec(v, s, h, 10.0, 5.0, 18.0) for v in vm_ids}
        for s in steps
        for h in (1, 3, 6)
        for cm in ("split_conformal", "cqr")
    }
    cfg = ConsolidationOrchestratorConfig(
        hardware_spec=hw,
        optimizer_config=UncertaintyAnomalyConfig(consolidation_threshold=0.25),
    )

    o1 = ConsolidationOrchestrator.from_window_data(window_data, 3, cfg, preindexed_predictions=preidx)
    o1.run_trace(steps, window_data["step_cpu_map"])
    s1 = o1.get_summary()

    o2 = ConsolidationOrchestrator.from_window_data(window_data, 3, cfg, preindexed_predictions=preidx)
    o2.run_trace(steps, window_data["step_cpu_map"])
    s2 = o2.get_summary()

    assert s1["energy"] == s2["energy"]
    assert s1["migration"]["successful_migrations"] == s2["migration"]["successful_migrations"]

    e = s1["energy"]
    dur_h = s1["simulated_duration_hours"]
    assert e["total_energy_kwh"] == pytest.approx(
        e["running_energy_kwh"] + e["migration_energy_kwh"] + e["transition_energy_kwh"], abs=2e-6
    )
    assert e["average_running_power_watts"] == pytest.approx(e["running_energy_kwh"] * 1000.0 / dur_h, abs=0.02)
    assert e["effective_average_total_power_watts"] == pytest.approx(e["total_energy_kwh"] * 1000.0 / dur_h, abs=0.02)
    assert e["effective_average_total_power_watts"] > e["average_running_power_watts"]


# 25. HIGH-2 regression test: Migration benefit gate (zero, negative, unavailable savings + emergency bypass)
def test_25_unbeneficial_migration_benefit_gate_zero_negative_and_unavailable() -> None:
    sim = _make_sim(2)
    # Place 10 busy VMs on host_000 so per-VM evacuation saving share is small; high target load makes incremental watts high
    vm_move = VirtualMachine("vm_move", requested_cpu=20.0, requested_memory=16.0, current_cpu_utilization=0.60)
    sim.allocate_vm(vm_move, "host_000")
    for i in range(6):
        sim.allocate_vm(
            VirtualMachine(f"src_bg_{i}", requested_cpu=8.0, requested_memory=8.0, current_cpu_utilization=0.30),
            "host_000",
        )
    sim.allocate_vm(
        VirtualMachine("tgt_bg", requested_cpu=20.0, requested_memory=16.0, current_cpu_utilization=0.50),
        "host_001",
    )

    mgr = SafeMigrationManager(
        enforce_benefit_gate=True, enforce_safe_headroom=False, migration_energy_kwh=0.0005
    )

    # Zero predicted savings -> rejected
    e_zero = mgr.validate_and_execute_migration(
        sim,
        MigrationAction("vm_move", "host_000", "host_001", "consolidation"),
        step_index=1,
        migrated_this_step=set(),
        batch_expected_saving_kwh=0.0,
    )
    assert e_zero.status == "rejected"
    assert e_zero.rejection_reason == "unbeneficial_migration"

    # Negative predicted savings -> rejected
    e_neg = mgr.validate_and_execute_migration(
        sim,
        MigrationAction("vm_move", "host_000", "host_001", "consolidation"),
        step_index=1,
        migrated_this_step=set(),
        batch_expected_saving_kwh=-0.01,
    )
    assert e_neg.status == "rejected"
    assert e_neg.rejection_reason == "unbeneficial_migration"

    # Unavailable (None) savings where per-VM 30-min share <= migration_energy_kwh -> fails safe & rejects
    e_none = mgr.validate_and_execute_migration(
        sim,
        MigrationAction("vm_move", "host_000", "host_001", "consolidation"),
        step_index=1,
        migrated_this_step=set(),
        batch_expected_saving_kwh=None,
    )
    assert e_none.status == "rejected"
    assert e_none.rejection_reason == "unbeneficial_migration"
    assert sim.cumulative_migration_energy_kwh == 0.0

    # Emergency overload relief bypasses routine benefit gate
    e_emerg = mgr.validate_and_execute_migration(
        sim,
        MigrationAction("vm_move", "host_000", "host_001", "uncertainty_anomaly_overload_relief"),
        step_index=1,
        migrated_this_step=set(),
        batch_expected_saving_kwh=0.0,
    )
    assert e_emerg.status == "executed"


def test_25b_forged_emergency_reason_requires_explicit_authorization() -> None:
    sim = _make_sim(2)
    sim.allocate_vm(
        VirtualMachine("vm_move", requested_cpu=4.0, requested_memory=16.0, current_cpu_utilization=0.25),
        "host_000",
    )
    mgr = SafeMigrationManager(
        enforce_benefit_gate=True,
        enforce_safe_headroom=True,
        migration_energy_kwh=0.0005,
    )
    event = mgr.validate_and_execute_migration(
        sim,
        MigrationAction("vm_move", "host_000", "host_001", "uncertainty_anomaly_overload_relief"),
        step_index=1,
        migrated_this_step=set(),
        authorized_emergency_vm_ids=set(),
        batch_expected_saving_kwh=0.0,
    )
    assert event.status == "rejected"
    assert event.rejection_reason == "unbeneficial_migration"


def test_25c_authorized_emergency_still_respects_capacity_and_headroom() -> None:
    sim = _make_sim(2)
    sim.allocate_vm(
        VirtualMachine("vm_move", requested_cpu=48.0, requested_memory=8.0, current_cpu_utilization=0.90),
        "host_000",
    )
    sim.allocate_vm(
        VirtualMachine("vm_anchor", requested_cpu=16.0, requested_memory=96.0, current_cpu_utilization=0.50),
        "host_001",
    )
    mgr = SafeMigrationManager(
        cpu_safety_margin=0.85,
        enforce_benefit_gate=False,
        enforce_safe_headroom=True,
    )
    event = mgr.validate_and_execute_migration(
        sim,
        MigrationAction("vm_move", "host_000", "host_001", "uncertainty_anomaly_overload_relief"),
        step_index=1,
        migrated_this_step=set(),
        authorized_emergency_vm_ids={"vm_move"},
        safe_demands={"vm_move": 45.0, "vm_anchor": 10.0},
    )
    assert event.status == "rejected"
    assert event.rejection_reason == "insufficient_safe_headroom"


# 26. MEDIUM-2 regression test: Optimizer cooldown updated ONLY on executed migrations (never rejected/failed)
def test_26_optimizer_cooldown_updated_only_on_executed_migrations() -> None:
    hw = Phase2HardwareSpec()
    window_data = {
        "eval_steps": [10],
        "vm_specs": [
            {"vm_id": "v0", "requested_cpu": 4.0, "requested_memory": 16.0, "vm_category": "A", "initial_cpu_util": 0.05},
            {"vm_id": "v1", "requested_cpu": 4.0, "requested_memory": 16.0, "vm_category": "A", "initial_cpu_util": 0.05},
        ],
        "step_cpu_map": {10: {"v0": 0.05, "v1": 0.05}, 11: {"v0": 0.05, "v1": 0.05}},
        "total_vcpu": 8.0,
        "total_ram_gb": 32.0,
        "vm_count": 2,
    }
    preidx = {
        (10, h, cm): {
            "v0": _rec("v0", 10, h, 5.0, 0.0, 12.0),
            "v1": _rec("v1", 10, h, 5.0, 0.0, 12.0),
        }
        for h in (1, 3, 6)
        for cm in ("split_conformal", "cqr")
    }
    cfg = ConsolidationOrchestratorConfig(
        hardware_spec=hw,
        optimizer_config=UncertaintyAnomalyConfig(consolidation_threshold=0.25, cooldown_steps=2),
    )

    # Case A: Migration rejected by SafeMigrationManager (strict cooldown already active on manager)
    orch_rej = ConsolidationOrchestrator.from_window_data(
        window_data, cluster_size=2, config=cfg, preindexed_predictions=preidx
    )
    orch_rej.migration_manager._last_migrated_step["v1"] = 9  # force manager rejection at step 10
    orch_rej.migration_manager._last_migrated_step["v0"] = 9
    orch_rej.run_step(10, {"v0": 0.05, "v1": 0.05}, {"v0": 0.05, "v1": 0.05})
    assert orch_rej.migration_manager.rejected_count >= 1
    assert orch_rej.optimizer._last_migrated_step == {}  # rejected migration must NOT set optimizer cooldown

    # Case B: Migration fails mid-flight and rolls back -> must NOT set optimizer cooldown
    orch_fail = ConsolidationOrchestrator.from_window_data(
        window_data, cluster_size=2, config=cfg, preindexed_predictions=preidx
    )
    h0 = orch_fail.simulator.cluster.get_host("host_000")
    h0.allocate_vm = lambda v: (_ for _ in ()).throw(RuntimeError("Injected target failure"))  # type: ignore[method-assign]
    orch_fail.run_step(10, {"v0": 0.05, "v1": 0.05}, {"v0": 0.05, "v1": 0.05})
    assert orch_fail.migration_manager.failed_count >= 1
    assert orch_fail.optimizer._last_migrated_step == {}

    # Case C: Successful migration DOES update optimizer cooldown
    orch_ok = ConsolidationOrchestrator.from_window_data(
        window_data, cluster_size=2, config=cfg, preindexed_predictions=preidx
    )
    orch_ok.run_step(10, {"v0": 0.05, "v1": 0.05}, {"v0": 0.05, "v1": 0.05})
    assert orch_ok.migration_manager.executed_count == 1
    assert len(orch_ok.optimizer._last_migrated_step) == 1
    assert next(iter(orch_ok.optimizer._last_migrated_step.values())) == 10


# 27. LOW-2 regression test: Partial missing forecasts logged in audit events without blocking cluster
def test_27_partial_missing_forecast_audit_logging_without_cluster_block() -> None:
    builder = ForecastContextBuilder(enforce_freshness=True, max_staleness_steps=0)
    partial_override = {
        1: {"v0": _rec("v0", step_index=10, h=1, pred=15.0, lo=5.0, hi=25.0)},  # v1 missing!
    }
    ctx = builder.build_step_context(
        step_index=10, active_vm_ids={"v0", "v1"}, override_multi_horizon=partial_override
    )
    assert ctx.fallback_triggered is False
    assert ctx.valid_vm_ids == {"v0"}
    assert ctx.missing_vm_ids == {"v1"}
    assert any(
        e.reason == "partial_missing_forecasts" and e.affected_vm_count == 1
        for e in builder.audit_events
    )
