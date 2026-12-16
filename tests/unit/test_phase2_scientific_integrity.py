"""Phase 2 Task 2: Scientific Integrity & Data Pipeline Regression Tests.

Covers all mandatory invariants:
1. No VMs on inactive hosts (STANDBY, LOW_POWER, OFF, STARTING).
2. VM count, identity, CPU, and RAM allocation conservation across steps.
3. Failed migrations leave original placement and energy accounting intact.
4. Verified Dell PowerEdge R640 (55W/469W) interpolation & invalid CSV row rejection.
5. Zero transition-energy double counting & explicit STARTING latency enforcement.
6. Exact migration energy accounting (counted once per successful migration).
7. Gap-safe lag/rolling/target construction (no crossing missing timestamp gaps).
8. Purged chronological splits & identical aligned test windows across horizons.
9. Meaningful separate CPU vs RAM SLA violations under explicit CPU overcommit.
10. Cumulative capacity tracking across FFD, BFD, Threshold, and Predictive.
11. ConsolidationEngine._incremental_watts & overload relief across edge cases.
12. Cross-run seed reproducibility.
"""

import csv
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend.app.core.exceptions import (
    HostStateTransitionError,
    InvariantViolationError,
)
from ml.data.specpower_loader import (
    VERIFIED_R640_ACTIVE_IDLE_WATTS,
    VERIFIED_R640_LOAD_WATTS,
    VERIFIED_R640_PEAK_WATTS,
    _safe_float,
    get_reference_r640_profile,
    load_all_specpower_profiles,
)
from ml.forecasting.data import PHASE2_FEATURE_COLS, _stratified_sample_vms
from ml.forecasting.split import (
    chronological_split,
    compute_aligned_split_boundaries,
    create_multi_horizon_targets,
)
from ml.forecasting.trainer import ForecastingExperimentRunner
from ml.preprocessing.azure_2019_features import extract_azure_2019_features
from optimization.algorithms.bfd import BFDOptimizer
from optimization.algorithms.ffd import FFDOptimizer
from optimization.algorithms.predictive import PredictiveEnergyAwareOptimizer
from optimization.algorithms.threshold import ThresholdConsolidationOptimizer
from optimization.benchmark import OptimizationBenchmarkHarness, _stable_vm_hash
from optimization.consolidation_engine import (
    ConsolidationConfig,
    ConsolidationEngine,
    VMWorkloadSpec,
)
from simulation.core import DataCenterSimulator
from simulation.energy.power_models import HostPowerState
from simulation.models.cluster import DataCenterCluster
from simulation.models.vm import VirtualMachine


# ---------------------------------------------------------------------------
# 1. VM Conservation & Inactive Host Guards
# ---------------------------------------------------------------------------
@pytest.mark.unit
@pytest.mark.parametrize(
    "inactive_state",
    [HostPowerState.STANDBY, HostPowerState.LOW_POWER, HostPowerState.OFF],
)
def test_no_vms_allowed_on_inactive_hosts(inactive_state: HostPowerState) -> None:
    """No host with hosted VMs may transition to STANDBY, LOW_POWER, or OFF."""
    sim = DataCenterSimulator(cluster_size=2, cpu_overcommit_ratio=1.0)
    vm = VirtualMachine(vm_id="vm_a", requested_cpu=0.4, requested_memory=0.4)
    assert sim.allocate_vm(vm, target_host_id="host_000") is True

    with pytest.raises(HostStateTransitionError):
        sim.transition_host("host_000", inactive_state)

    assert sim.cluster.get_host("host_000").state == HostPowerState.ACTIVE
    sim.verify_vm_conservation({"vm_a"}, 0.4, 0.4)


@pytest.mark.unit
def test_failed_migration_leaves_placement_and_energy_intact() -> None:
    """A failed migration must keep source placement intact and charge zero migration energy."""
    sim = DataCenterSimulator(cluster_size=2, migration_energy_kwh=0.0005)
    vm1 = VirtualMachine(vm_id="vm_1", requested_cpu=0.6, requested_memory=0.6)
    vm2 = VirtualMachine(vm_id="vm_2", requested_cpu=0.6, requested_memory=0.6)
    assert sim.allocate_vm(vm1, target_host_id="host_000") is True
    assert sim.allocate_vm(vm2, target_host_id="host_001") is True

    # Target host_001 only has 0.4 CPU/RAM free -> migration must fail cleanly
    ok = sim.migrate_vm("vm_1", "host_001")
    assert ok is False
    assert "vm_1" in sim.cluster.get_host("host_000").allocated_vms
    assert vm1.assigned_host_id == "host_000"
    assert sim.cumulative_migration_energy_kwh == 0.0
    assert sim.cumulative_energy_kwh == 0.0
    sim.verify_vm_conservation({"vm_1", "vm_2"}, 1.2, 1.2)


@pytest.mark.unit
def test_migration_energy_counted_exactly_once() -> None:
    """Successful migration charges migration_energy_kwh once; no-op migration charges zero."""
    sim = DataCenterSimulator(cluster_size=2, migration_energy_kwh=0.0005)
    vm = VirtualMachine(vm_id="vm_m", requested_cpu=0.3, requested_memory=0.3)
    assert sim.allocate_vm(vm, target_host_id="host_000") is True

    # No-op onto same host charges nothing
    assert sim.migrate_vm("vm_m", "host_000") is False
    assert sim.cumulative_migration_energy_kwh == 0.0

    # Valid migration charges exactly 0.0005 kWh once
    assert sim.migrate_vm("vm_m", "host_001") is True
    assert sim.cumulative_migration_energy_kwh == pytest.approx(0.0005)
    assert sim.cumulative_energy_kwh == pytest.approx(0.0005)
    assert sim.cluster.get_host("host_000").get_cpu_allocated() == pytest.approx(0.0)
    assert sim.cluster.get_host("host_001").get_cpu_allocated() == pytest.approx(0.3)
    sim.verify_vm_conservation({"vm_m"}, 0.3, 0.3)


@pytest.mark.unit
def test_cluster_conservation_detects_corrupted_state() -> None:
    """Explicit conservation check catches stranded VMs on inactive hosts."""
    cluster = DataCenterCluster.create(size=1)
    h0 = cluster.get_host("host_000")
    h0.allocate_vm(VirtualMachine(vm_id="vm_x", requested_cpu=0.2, requested_memory=0.2))
    h0.state = HostPowerState.STANDBY  # Simulate illicit direct state mutation

    with pytest.raises(InvariantViolationError, match="stranded VMs"):
        cluster.verify_vm_conservation({"vm_x"}, 0.2, 0.2)


# ---------------------------------------------------------------------------
# 2. SPECpower Single Source of Truth, Interpolation & Energy Accounting
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_verified_r640_power_interpolation_and_decimal_comma(tmp_path: Path) -> None:
    """Verify exact 11-point R640 interpolation, decimal-comma parsing, and invalid-row rejection."""
    r640 = get_reference_r640_profile(None)
    assert r640.active_idle_watts == VERIFIED_R640_ACTIVE_IDLE_WATTS == 55.0
    assert r640.load_watts[100] == VERIFIED_R640_PEAK_WATTS == 469.0
    assert r640.load_watts == VERIFIED_R640_LOAD_WATTS

    # Exact measured load points
    assert r640.get_power_at_load(0.0) == pytest.approx(55.0)
    assert r640.get_power_at_load(0.1) == pytest.approx(125.0)
    assert r640.get_power_at_load(0.5) == pytest.approx(232.0)
    assert r640.get_power_at_load(1.0) == pytest.approx(469.0)
    # Midpoint 15% between 10% (125 W) and 20% (151 W) -> 138.0 W
    assert r640.get_power_at_load(0.15) == pytest.approx(138.0)

    # Decimal-comma vs thousands-comma parsing
    assert _safe_float("83,2") == pytest.approx(83.2)
    assert _safe_float("1,234.5") == pytest.approx(1234.5)
    assert _safe_float("5,759,890") == pytest.approx(5759890.0)

    # Corrupted row (idle >= peak, like DEPO Race X340H) must be rejected
    bad_csv = tmp_path / "spec.csv"
    header = [
        "Hardware Vendor", "System", "Result", "Processor", "Processor MHz",
        "# Cores", "# Chips", "# Threads Per Core", "Average watts @ active idle",
        *[f"Average watts @ {p}% of target load" for p in range(10, 110, 10)],
    ]
    with open(bad_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerow(["DEPO", "Race X340H", "100", "Xeon", "2000", "4", "1", "1", "832", "882", "943", "101", "107", "112", "117", "120", "124", "128", "131"])
        w.writerow(["Dell Inc.", "PowerEdge R640", "11542", "Xeon 8180", "2500", "56", "2", "2", "55", "125", "151", "176", "202", "232", "261", "301", "357", "421", "469"])

    profiles = load_all_specpower_profiles(bad_csv)
    assert len(profiles) == 1
    assert profiles[0].system_name == "PowerEdge R640"


@pytest.mark.unit
def test_no_transition_energy_double_counting_shutdown_and_startup() -> None:
    """Verify exact 300s time conservation (zero overlap) for ACTIVE->STANDBY and STANDBY->ACTIVE."""
    r640 = get_reference_r640_profile(None)
    sim = DataCenterSimulator(
        cluster_size=1,
        time_step_seconds=300,
        power_profile=r640,
        enforce_startup_latency=True,
    )

    # 1. ACTIVE -> STANDBY: 5s at 55W + 295s at 9.5W (NOT 5s + 300s!)
    sim.transition_host("host_000", HostPowerState.STANDBY)
    sim.step()
    expected_shutdown_kwh = (5.0 * 55.0 + 295.0 * 9.5) / 3_600_000.0
    assert sim.cumulative_energy_kwh == pytest.approx(expected_shutdown_kwh, rel=1e-6)
    assert sim.cumulative_transition_energy_kwh == pytest.approx((5.0 * 55.0) / 3_600_000.0, rel=1e-6)

    # 2. STANDBY -> ACTIVE (enters STARTING): 60s boot at 469W + 240s active idle at 55W (NOT 60s + 300s!)
    prev_total = sim.cumulative_energy_kwh
    sim.transition_host("host_000", HostPowerState.ACTIVE)
    host = sim.cluster.get_host("host_000")
    assert host.state == HostPowerState.STARTING
    # Host MUST NOT accept VM while STARTING
    vm = VirtualMachine(vm_id="vm_wait", requested_cpu=0.2, requested_memory=0.2)
    assert host.can_allocate(vm) is False
    assert sim.allocate_vm(vm, target_host_id="host_000") is False

    m_boot = sim.step()
    assert m_boot.starting_hosts == 1
    # After 300s step (> 60s boot), host transitions to ACTIVE for the next step
    assert host.state == HostPowerState.ACTIVE
    assert host.can_allocate(vm) is True

    expected_boot_step_kwh = (60.0 * 469.0 + 240.0 * 55.0) / 3_600_000.0
    assert (sim.cumulative_energy_kwh - prev_total) == pytest.approx(expected_boot_step_kwh, rel=1e-6)


@pytest.mark.unit
def test_multistep_startup_latency_blocks_until_delay_finishes() -> None:
    """When step duration (30s) < startup latency (60s), host stays STARTING across 2 steps."""
    r640 = get_reference_r640_profile(None)
    sim = DataCenterSimulator(
        cluster_size=1,
        time_step_seconds=30,
        power_profile=r640,
        startup_latency_sec=60.0,
        enforce_startup_latency=True,
    )
    host = sim.cluster.get_host("host_000")
    sim.transition_host("host_000", HostPowerState.STANDBY)
    sim.transition_host("host_000", HostPowerState.ACTIVE)
    assert host.state == HostPowerState.STARTING

    # Step 1 (30s elapsed, 30s remaining): still STARTING, cannot allocate
    sim.step()
    assert host.state == HostPowerState.STARTING
    assert host.startup_remaining_seconds == pytest.approx(30.0)
    assert host.can_allocate(VirtualMachine("v1", 0.1, 0.1)) is False

    # Step 2 (60s elapsed): completes boot -> ACTIVE
    sim.step()
    assert host.state == HostPowerState.ACTIVE
    assert host.startup_remaining_seconds == pytest.approx(0.0)
    assert host.can_allocate(VirtualMachine("v1", 0.1, 0.1)) is True


# ---------------------------------------------------------------------------
# 3. Forecasting Gap-Safety, Purge Gaps & Aligned Test Windows
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_lags_rollings_and_targets_do_not_cross_timestamp_gaps() -> None:
    """Missing 5-minute steps must break lag, rolling, and forward target chains (NaN across gap)."""
    # Gap between step 3 (ts=900) and step 7 (ts=2100)
    ts_list = [0, 300, 600, 900, 2100, 2400, 2700]
    df = pd.DataFrame(
        {
            "timestamp": ts_list,
            "vm_id": ["vm_gap"] * len(ts_list),
            "min_cpu": [10.0] * len(ts_list),
            "max_cpu": [30.0] * len(ts_list),
            "avg_cpu": [20.0, 21.0, 22.0, 23.0, 80.0, 81.0, 82.0],
        }
    )
    feat = extract_azure_2019_features(df)
    feat = create_multi_horizon_targets(feat, horizons=(1, 3))

    # Row immediately after gap (step_index=7, ts=2100) must have NaN lag_1 & roll_mean_3
    post_gap = feat[feat["step_index"] == 7].iloc[0]
    assert pd.isna(post_gap["avg_cpu_lag_1"])
    assert pd.isna(post_gap["avg_cpu_roll_mean_3"])
    assert pd.isna(post_gap["avg_cpu_roll_std_3"])

    # Row immediately before gap (step_index=3, ts=900) must have NaN target_h1 (must NOT jump to 80.0)
    pre_gap = feat[feat["step_index"] == 3].iloc[0]
    assert pd.isna(pre_gap["target_h1"])
    assert pd.isna(pre_gap["target_h3"])


@pytest.mark.unit
def test_purged_chronological_split_and_identical_test_windows(tmp_path: Path) -> None:
    """Verify purge gaps prevent target leakage and all horizons share identical test timestamps."""
    rng = np.random.RandomState(42)
    rows = []
    for v in range(6):
        for s in range(60):
            cpu = float(np.clip(30.0 + 10.0 * np.sin(s / 5.0) + rng.normal(0, 2.0), 1.0, 99.0))
            rows.append(
                {
                    "timestamp": s * 300,
                    "vm_id": f"vm_{v:02d}",
                    "min_cpu": max(0.0, cpu - 2.0),
                    "max_cpu": min(100.0, cpu + 3.0),
                    "avg_cpu": cpu,
                }
            )
    df = create_multi_horizon_targets(extract_azure_2019_features(pd.DataFrame(rows)), horizons=(1, 3, 6))

    # Direct purged split check
    clean_h6 = df[PHASE2_FEATURE_COLS + ["target_h6", "step_index", "vm_id"]].dropna()
    tr, va, te = chronological_split(clean_h6, purge_gap_steps=6)
    assert int(tr["step_index"].max()) + 6 < int(va["step_index"].min())
    assert int(va["step_index"].max()) + 6 < int(te["step_index"].min())

    # Aligned multi-horizon boundaries check
    bounds = compute_aligned_split_boundaries(df, horizons=(1, 3, 6), feature_cols=PHASE2_FEATURE_COLS)
    assert bounds.purge_gap_steps == 6
    assert bounds.train_step_max + 6 < bounds.val_step_min
    assert bounds.val_step_max + 6 < bounds.test_step_min

    # Runner uses identical test window & sample count across h=1, 3, 6 and records val_metrics
    runner = ForecastingExperimentRunner(
        feature_cols=PHASE2_FEATURE_COLS,
        horizons=(1, 3, 6),
        artifacts_dir=tmp_path / "models",
        reports_dir=tmp_path / "reports",
        use_validation_selection=True,
    )
    summary = runner.run_experiments(df, save_models=False)
    test_sizes = [summary["horizons"][k]["split_sizes"]["test"] for k in ("h1_5m", "h3_15m", "h6_30m")]
    test_mins = [summary["horizons"][k]["split_boundaries"]["test_step_min"] for k in ("h1_5m", "h3_15m", "h6_30m")]
    test_maxs = [summary["horizons"][k]["split_boundaries"]["test_step_max"] for k in ("h1_5m", "h3_15m", "h6_30m")]
    assert len(set(test_sizes)) == 1
    assert len(set(test_mins)) == 1
    assert len(set(test_maxs)) == 1
    assert "val_metrics" in summary["horizons"]["h1_5m"]["models"]["XGBoost"]
    assert "predict_time_ms" in summary["horizons"]["h1_5m"]["models"]["XGBoost"]


# ---------------------------------------------------------------------------
# 4. Separate CPU vs RAM SLA Violations Under Explicit CPU Overcommit
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_meaningful_cpu_sla_violation_under_overcommit_without_ram_overcommit() -> None:
    """Explicit CPU overcommit exposes real CPU SLA violations during bursts while blocking RAM overcommit."""
    cluster = DataCenterCluster.create(
        size=1, cpu_capacity=16.0, memory_capacity=64.0, cpu_overcommit_ratio=1.5
    )
    sim = DataCenterSimulator(cluster=cluster, cpu_overcommit_ratio=1.5)

    # Place three 8-vCPU / 16-GB VMs (24 vCPU <= 24.0 overcommit cap, 48 GB <= 64 GB RAM cap)
    for i in range(3):
        vm = VirtualMachine(vm_id=f"v{i}", requested_cpu=8.0, requested_memory=16.0)
        assert sim.allocate_vm(vm, target_host_id="host_000") is True

    # Fourth 4-vCPU / 20-GB VM violates RAM (68 > 64 GB) -> strictly rejected (zero RAM overcommit)
    assert sim.allocate_vm(VirtualMachine("v_ram", 4.0, 20.0), target_host_id="host_000") is False

    # Normal load (50% of 24 vCPU = 12 cores <= 16 physical cores): zero SLA violations
    m_norm = sim.step(vm_load_updates={"v0": 0.5, "v1": 0.5, "v2": 0.5})
    assert m_norm.cpu_oversubscribed_hosts == 0
    assert m_norm.ram_oversubscribed_hosts == 0

    # Burst load (90% of 24 vCPU = 21.6 cores > 16 physical cores -> 1.35x -> 0.35 CPU SLA mag, 0 RAM SLA)
    m_burst = sim.step(vm_load_updates={"v0": 0.9, "v1": 0.9, "v2": 0.9})
    assert m_burst.cpu_oversubscribed_hosts == 1
    assert m_burst.ram_oversubscribed_hosts == 0
    assert m_burst.cpu_sla_violation_magnitude == pytest.approx(0.35, abs=1e-4)
    assert m_burst.ram_sla_violation_magnitude == 0.0


# ---------------------------------------------------------------------------
# 5. Cumulative Optimization Capacity Tracking & Conservation
# ---------------------------------------------------------------------------
@pytest.mark.unit
@pytest.mark.parametrize(
    "optimizer",
    [
        FFDOptimizer(),
        BFDOptimizer(),
        ThresholdConsolidationOptimizer(upper_threshold=0.80, lower_threshold=0.20),
        PredictiveEnergyAwareOptimizer(sla_target_headroom=0.85, migration_penalty_factor=0.5),
    ],
)
def test_all_optimizers_preserve_vms_and_cumulative_capacity(optimizer) -> None:
    """Every optimizer must maintain exact VM conservation and cumulative CPU/RAM bounds."""
    r640 = get_reference_r640_profile(None)
    cluster = DataCenterCluster.create(
        size=8, cpu_capacity=1.0, memory_capacity=1.0, power_profile=r640, cpu_overcommit_ratio=1.5
    )
    sim = DataCenterSimulator(cluster=cluster, power_profile=r640, enforce_startup_latency=True)

    vm_ids = set()
    total_cpu = 0.0
    total_ram = 0.0
    for i in range(16):
        vm = VirtualMachine(vm_id=f"vm_{i:02d}", requested_cpu=0.25, requested_memory=0.25)
        vm.set_cpu_utilization(0.20 + (i % 4) * 0.15)
        assert sim.allocate_vm(vm, target_host_id=f"host_{i % 8:03d}") is True
        vm_ids.add(vm.vm_id)
        total_cpu += vm.requested_cpu
        total_ram += vm.requested_memory

    for step_idx in range(4):
        all_vms = {vid: vm for h in sim.cluster.hosts.values() for vid, vm in h.allocated_vms.items()}
        fcasts = {
            "p50": {vid: vm.current_cpu_utilization for vid, vm in all_vms.items()},
            "p90": {vid: min(1.0, vm.current_cpu_utilization * 1.25) for vid, vm in all_vms.items()},
        }
        plan = optimizer.optimize_step(
            sim.cluster,
            step_index=step_idx,
            vms=all_vms,
            workload_context={"forecasts": fcasts, "forecast_unit": "utilization"},
        )
        optimizer.apply_plan(sim, plan)
        sim.verify_vm_conservation(vm_ids, total_cpu, total_ram)
        sim.step(vm_load_updates={vid: 0.25 + ((step_idx + idx) % 3) * 0.25 for idx, vid in enumerate(sorted(vm_ids))})
        sim.verify_vm_conservation(vm_ids, total_cpu, total_ram)


# ---------------------------------------------------------------------------
# 6. ConsolidationEngine Overload Relief & _incremental_watts Regression
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_consolidation_engine_overload_relief_all_scenarios() -> None:
    """Exercise Phase 1 overload relief (_incremental_watts), empty targets, wake-up, and no feasible dest."""
    engine = ConsolidationEngine()

    # Scenario A: Overloaded host with active & empty targets (previously crashed in _incremental_watts!)
    r640 = get_reference_r640_profile(None)
    cluster = DataCenterCluster.create(
        size=3, cpu_capacity=16.0, memory_capacity=64.0, power_profile=r640, cpu_overcommit_ratio=2.0
    )
    sim = DataCenterSimulator(cluster=cluster, power_profile=r640, enforce_startup_latency=True)
    # Place 2 heavy VMs on host_000 (overloaded: 2 * 10 * 0.9 = 18 > 16 * 0.85 = 13.6)
    # Place 1 light VM on host_001 (active non-empty candidate), leave host_002 active empty
    specs = [
        VMWorkloadSpec(vm_id="vm_h1", vcpu=10.0, ram_gb=20.0, current_cpu_pct=90.0),
        VMWorkloadSpec(vm_id="vm_h2", vcpu=10.0, ram_gb=20.0, current_cpu_pct=90.0),
        VMWorkloadSpec(vm_id="vm_l1", vcpu=2.0, ram_gb=8.0, current_cpu_pct=20.0),
    ]
    spec_map = {s.vm_id: s for s in specs}
    assert sim.allocate_vm(VirtualMachine("vm_h1", 10.0, 20.0, 0.9), "host_000")
    assert sim.allocate_vm(VirtualMachine("vm_h2", 10.0, 20.0, 0.9), "host_000")
    assert sim.allocate_vm(VirtualMachine("vm_l1", 2.0, 8.0, 0.2), "host_001")

    cfg = ConsolidationConfig(
        num_servers=3,
        cpu_cores_per_server=16.0,
        ram_gb_per_server=64.0,
        max_cpu_utilization=0.85,
        max_memory_utilization=0.90,
        allow_migration=True,
        shutdown_empty_servers=True,
    )
    step_forecasts = {
        "vm_h1": {"p90_safe_pct": 90.0, "actual_pct": 90.0},
        "vm_h2": {"p90_safe_pct": 90.0, "actual_pct": 90.0},
        "vm_l1": {"p90_safe_pct": 20.0, "actual_pct": 20.0},
    }
    # Must NOT raise TypeError in _incremental_watts and must relieve host_000 onto host_001
    engine._run_consolidation_step(sim, cfg, spec_map, step_forecasts)
    sim.verify_vm_conservation({"vm_h1", "vm_h2", "vm_l1"}, 22.0, 48.0)
    assert len(cluster.get_host("host_000").allocated_vms) == 1
    assert len(cluster.get_host("host_001").allocated_vms) == 2
    assert cluster.get_host("host_002").state == HostPowerState.OFF

    # Scenario B: Overloaded host with ONLY dormant OFF target -> triggers wake-up (STARTING), no lost VMs
    cluster_b = DataCenterCluster.create(
        size=2, cpu_capacity=16.0, memory_capacity=64.0, power_profile=r640, cpu_overcommit_ratio=2.0
    )
    sim_b = DataCenterSimulator(cluster=cluster_b, power_profile=r640, enforce_startup_latency=True)
    sim_b.transition_host("host_001", HostPowerState.OFF)
    assert sim_b.allocate_vm(VirtualMachine("vm_h1", 10.0, 20.0, 0.9), "host_000")
    assert sim_b.allocate_vm(VirtualMachine("vm_h2", 10.0, 20.0, 0.9), "host_000")
    engine._run_consolidation_step(
        sim_b,
        ConsolidationConfig(num_servers=2, cpu_cores_per_server=16.0, ram_gb_per_server=64.0),
        {"vm_h1": specs[0], "vm_h2": specs[1]},
        {"vm_h1": step_forecasts["vm_h1"], "vm_h2": step_forecasts["vm_h2"]},
    )
    assert cluster_b.get_host("host_001").state == HostPowerState.STARTING
    sim_b.verify_vm_conservation({"vm_h1", "vm_h2"}, 20.0, 40.0)
    sim_b.step({"vm_h1": 0.9, "vm_h2": 0.9})
    # Next step host_001 is ACTIVE and relieves host_000
    assert cluster_b.get_host("host_001").state == HostPowerState.ACTIVE
    engine._run_consolidation_step(
        sim_b,
        ConsolidationConfig(num_servers=2, cpu_cores_per_server=16.0, ram_gb_per_server=64.0),
        {"vm_h1": specs[0], "vm_h2": specs[1]},
        {"vm_h1": step_forecasts["vm_h1"], "vm_h2": step_forecasts["vm_h2"]},
    )
    assert len(cluster_b.get_host("host_001").allocated_vms) == 1
    sim_b.verify_vm_conservation({"vm_h1", "vm_h2"}, 20.0, 40.0)

    # Scenario C: Single host with no feasible destination -> leaves placement intact without crashing
    cluster_c = DataCenterCluster.create(
        size=1, cpu_capacity=16.0, memory_capacity=64.0, power_profile=r640, cpu_overcommit_ratio=2.0
    )
    sim_c = DataCenterSimulator(cluster=cluster_c, power_profile=r640)
    assert sim_c.allocate_vm(VirtualMachine("vm_h1", 10.0, 20.0, 0.9), "host_000")
    assert sim_c.allocate_vm(VirtualMachine("vm_h2", 10.0, 20.0, 0.9), "host_000")
    engine._run_consolidation_step(
        sim_c,
        ConsolidationConfig(num_servers=1, cpu_cores_per_server=16.0, ram_gb_per_server=64.0),
        {"vm_h1": specs[0], "vm_h2": specs[1]},
        {"vm_h1": step_forecasts["vm_h1"], "vm_h2": step_forecasts["vm_h2"]},
    )
    sim_c.verify_vm_conservation({"vm_h1", "vm_h2"}, 20.0, 40.0)


# ---------------------------------------------------------------------------
# 7. Seed Reproducibility
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_experiment_seed_reproducibility(tmp_path: Path) -> None:
    """Identical random seeds must yield bit-identical stratified samples and benchmark KPIs."""
    meta = pd.DataFrame(
        {
            "vm_id": [f"vm_{i:03d}" for i in range(40)],
            "vm_category": ["Delay-insensitive" if i % 2 == 0 else "Interactive" for i in range(40)],
            "vm_virtual_core_bucket": ["2" if i % 3 == 0 else "4" for i in range(40)],
        }
    )
    s1 = _stratified_sample_vms(meta, target_vms=12, random_seed=42)
    s2 = _stratified_sample_vms(meta, target_vms=12, random_seed=42)
    assert s1 == s2
    assert _stable_vm_hash("vm_001", 5) == _stable_vm_hash("vm_001", 5)

    # Synthetic benchmark dataset with vmtable columns -> identical across runs
    rows = []
    for v in range(10):
        for s in range(40):
            cpu = 25.0 + 15.0 * np.sin(s / 3.0 + v)
            rows.append(
                {
                    "timestamp": s * 300,
                    "vm_id": f"vm_{v:02d}",
                    "min_cpu": max(0.0, cpu - 3.0),
                    "max_cpu": min(100.0, cpu + 5.0),
                    "avg_cpu": cpu,
                    "vm_vcpu": 8.0,
                    "vm_ram_gb": 16.0,
                }
            )
    synth_df = create_multi_horizon_targets(extract_azure_2019_features(pd.DataFrame(rows)), horizons=(1, 3, 6))

    h1 = OptimizationBenchmarkHarness(
        cluster_size=4,
        vm_count=10,
        simulation_steps=5,
        random_seed=42,
        workload_regime="bursty",
        telemetry_df=synth_df,
        forecaster=None,
        save_summary=False,
        reports_dir=tmp_path / "r1",
    )
    h2 = OptimizationBenchmarkHarness(
        cluster_size=4,
        vm_count=10,
        simulation_steps=5,
        random_seed=42,
        workload_regime="bursty",
        telemetry_df=synth_df,
        forecaster=None,
        save_summary=False,
        reports_dir=tmp_path / "r2",
    )
    r1 = h1.run_benchmark()
    r2 = h2.run_benchmark()
    for algo_name in r1["algorithms"]:
        assert r1["algorithms"][algo_name]["total_energy_kwh"] == r2["algorithms"][algo_name]["total_energy_kwh"]
        assert r1["algorithms"][algo_name]["migration_count"] == r2["algorithms"][algo_name]["migration_count"]
        assert r1["algorithms"][algo_name]["cpu_sla_violation_count"] == r2["algorithms"][algo_name]["cpu_sla_violation_count"]
