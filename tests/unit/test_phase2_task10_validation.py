"""Unit & integration tests for Phase 2 Task 10 (Adaptive Baselines, Heterogeneous Pool & Stats)."""

from __future__ import annotations

import pytest

from optimization.algorithms.adaptive_threshold import (
    IQRMMTOptimizer,
    LRMMTOptimizer,
    MADMMTOptimizer,
    _tricube_local_regression_next,
)
from optimization.phase2_benchmark import Phase2HardwareSpec, load_canonical_r640_profile
from optimization.phase2_task10_validation import (
    HostTierSpec,
    analyze_workload_feasibility,
    apply_modeled_dram_power_offset,
    build_cluster_from_tiers,
    get_dell_r760_profile,
    get_supermicro_1029u_tr4_profile,
    make_default_tier_configs,
    run_task10_simulation,
    summarize_paired_samples,
)


def _synthetic_window(num_vms: int = 8, num_steps: int = 5) -> dict:
    eval_steps = list(range(377, 377 + num_steps))
    all_steps = eval_steps + [eval_steps[-1] + 1]
    vm_specs = []
    step_cpu_map = {s: {} for s in all_steps}
    for i in range(num_vms):
        vid = f"vm_{i:02d}"
        vm_specs.append(
            {
                "vm_id": vid,
                "requested_cpu": 8.0 if i % 2 == 0 else 12.0,
                "requested_memory": 16.0 if i % 2 == 0 else 24.0,
                "initial_cpu_util": 0.40,
            }
        )
        for idx, s in enumerate(all_steps):
            step_cpu_map[s][vid] = min(0.95, 0.25 + 0.12 * ((i + idx) % 6))
    return {
        "eval_steps": eval_steps,
        "vm_specs": vm_specs,
        "step_cpu_map": step_cpu_map,
        "vm_count": num_vms,
    }


def test_verified_specpower_profiles_and_dram_offset() -> None:
    sm = get_supermicro_1029u_tr4_profile()
    assert sm.total_cores == 56
    assert sm.active_idle_watts == pytest.approx(61.8)
    assert sm.load_watts[100] == pytest.approx(426.0)

    r760 = get_dell_r760_profile()
    assert r760.total_cores == 64
    assert r760.active_idle_watts == pytest.approx(251.0)
    assert r760.load_watts[100] == pytest.approx(748.0)

    r640 = load_canonical_r640_profile()
    r640_plus20 = apply_modeled_dram_power_offset(r640, 20.0)
    assert r640_plus20.active_idle_watts == pytest.approx(r640.active_idle_watts + 20.0)
    assert r640_plus20.load_watts[100] == pytest.approx(r640.load_watts[100] + 20.0)
    assert "modeled DRAM" in r640_plus20.system_name


def test_tricube_local_regression_next() -> None:
    assert _tricube_local_regression_next([]) == 0.0
    assert _tricube_local_regression_next([0.5]) == pytest.approx(0.5)
    # Exact linear ramp 0.1, 0.2, 0.3, 0.4, 0.5 -> next = 0.6
    assert _tricube_local_regression_next([0.1, 0.2, 0.3, 0.4, 0.5]) == pytest.approx(0.6, abs=1e-6)
    # Constant series -> constant prediction
    assert _tricube_local_regression_next([0.4, 0.4, 0.4, 0.4]) == pytest.approx(0.4, abs=1e-6)


def test_adaptive_threshold_baselines_end_to_end() -> None:
    win = _synthetic_window(num_vms=8, num_steps=6)
    hw = Phase2HardwareSpec()
    sm = get_supermicro_1029u_tr4_profile()
    tiers = [HostTierSpec("Supermicro", 4, 56.0, 384.0, sm, 2.5, True, "test")]

    for opt in (
        IQRMMTOptimizer(safety_parameter=1.5, lower_threshold=0.25),
        MADMMTOptimizer(safety_parameter=2.5, lower_threshold=0.25),
        LRMMTOptimizer(safety_parameter=1.2, lower_threshold=0.25),
    ):
        res1 = run_task10_simulation(opt, win, tiers, hw)
        res2 = run_task10_simulation(opt, win, tiers, hw)
        assert res1["unplaced_vm_count"] == 0
        assert res1["constraint_violations"] == 0
        assert res1["total_energy_kwh"] > 0.0
        # reset_state() must ensure exact determinism across repeated runs
        assert res1["total_energy_kwh"] == pytest.approx(res2["total_energy_kwh"])
        assert res1["vm_migration_count"] == res2["vm_migration_count"]


def test_heterogeneous_cluster_and_placement_modes() -> None:
    win = _synthetic_window(num_vms=10, num_steps=4)
    hw = Phase2HardwareSpec()
    tiers = make_default_tier_configs()["heterogeneous_measured_pool"]
    cluster = build_cluster_from_tiers(tiers)
    assert len(cluster.hosts) == 10
    assert sorted({h.cpu_capacity for h in cluster.hosts.values()}) == [56.0, 64.0]
    assert sorted({h.memory_capacity for h in cluster.hosts.values()}) == [192.0, 384.0, 512.0]

    feas = analyze_workload_feasibility(win, tiers)
    assert feas["is_feasible"] is True
    assert feas["cluster_hosts"] == 10

    for mode in ("round_robin", "distributed_load_balanced", "seeded_random"):
        r = run_task10_simulation(
            IQRMMTOptimizer(),
            win,
            tiers,
            hw,
            initial_placement_mode=mode,
            placement_seed=101,
        )
        assert r["unplaced_vm_count"] == 0
        assert r["constraint_violations"] == 0

    with pytest.raises(ValueError, match="initial_placement_mode"):
        run_task10_simulation(IQRMMTOptimizer(), win, tiers, hw, initial_placement_mode="invalid")


def test_paired_statistics_helper() -> None:
    # 5 paired samples -> Wilcoxon runs cleanly
    s5 = summarize_paired_samples([1.0, 1.1, 1.2, 1.0, 1.1], [1.5, 1.6, 1.7, 1.5, 1.6], "energy")
    assert s5["n_pairs"] == 5
    assert s5["mean_diff_proposed_minus_baseline"] == pytest.approx(-0.5, abs=1e-6)
    assert s5["wilcoxon_p_value"] is not None
    assert s5["wilcoxon_p_value"] == pytest.approx(0.0625, abs=1e-4)

    # Fewer than 5 non-zero pairs -> safe None fallback
    s3 = summarize_paired_samples([1.0, 1.0, 1.0], [1.2, 1.2, 1.2], "energy")
    assert s3["wilcoxon_p_value"] is None
    assert "insufficient_nonzero_pairs" in s3["wilcoxon_note"]


def test_resource_binding_classification_all_regimes_and_boundaries() -> None:
    """Task 10.2 Stage 1 (HIGH-1): Verify exact binding classifications & invalid inputs."""
    sm = get_supermicro_1029u_tr4_profile()
    r640 = load_canonical_r640_profile()

    # Exact Cohort B geometry: 522 vCPUs, 1360 GB RAM, peak realized CPU ~171 cores
    cohort_b_like = {
        "eval_steps": [377, 378],
        "vm_specs": [
            {"vm_id": f"v{i}", "requested_cpu": 5.22, "requested_memory": 13.60, "initial_cpu_util": 0.30}
            for i in range(100)
        ],
        "step_cpu_map": {
            377: {f"v{i}": 0.2967 for i in range(100)},  # ~154.9 cores avg
            378: {f"v{i}": 0.3276 for i in range(100)},  # ~171.0 cores peak
        },
        "vm_count": 100,
    }

    # 1. Supermicro 384 GB / 2.5x -> RAM=4, vCPU_oc=4, peak_phys=4 -> co_bound
    t_sm = [HostTierSpec("Supermicro 384GB", 10, 56.0, 384.0, sm, 2.5, True, "test")]
    f_sm = analyze_workload_feasibility(cohort_b_like, t_sm)
    assert f_sm["min_hosts_by_ram"] == 4
    assert f_sm["min_hosts_by_vcpu_overcommit"] == 4
    assert f_sm["min_hosts_by_peak_physical_cpu"] == 4
    assert f_sm["min_hosts_by_avg_physical_cpu"] == 3
    assert f_sm["binding_regime"] == "co_bound"

    # 2. Dell R640 512 GB / 2.5x -> RAM=3, vCPU_oc=4, peak_phys=4 -> vcpu_overcommit_and_peak_cpu_bound
    t_r512 = [HostTierSpec("R640 512GB", 10, 56.0, 512.0, r640, 2.5, False, "test")]
    f_r512 = analyze_workload_feasibility(cohort_b_like, t_r512)
    assert f_r512["min_hosts_by_ram"] == 3
    assert f_r512["min_hosts_by_vcpu_overcommit"] == 4
    assert f_r512["min_hosts_by_peak_physical_cpu"] == 4
    assert f_r512["binding_regime"] == "vcpu_overcommit_and_peak_cpu_bound"

    # 3. Dell R640 192 GB / 1.5x -> RAM=8, vCPU_oc=7, peak_phys=4 -> ram_bound
    t_r192 = [HostTierSpec("R640 192GB", 14, 56.0, 192.0, r640, 1.5, True, "test")]
    f_r192 = analyze_workload_feasibility(cohort_b_like, t_r192)
    assert f_r192["min_hosts_by_ram"] == 8
    assert f_r192["min_hosts_by_vcpu_overcommit"] == 7
    assert f_r192["min_hosts_by_peak_physical_cpu"] == 4
    assert f_r192["binding_regime"] == "ram_bound"

    # 4. Genuinely dynamic_cpu_bound: high overcommit (3.0x), high realized CPU -> peak_phys > vcpu_oc > ram
    dyn_win = {
        "eval_steps": [377],
        "vm_specs": [
            {"vm_id": f"d{i}", "requested_cpu": 40.0, "requested_memory": 32.0, "initial_cpu_util": 0.90}
            for i in range(10)  # 400 vCPUs, 320 GB RAM, 360 realized cores
        ],
        "step_cpu_map": {377: {f"d{i}": 0.90 for i in range(10)}},
        "vm_count": 10,
    }
    t_dyn = [HostTierSpec("Supermicro 3.0x", 10, 56.0, 384.0, sm, 3.0, True, "test")]
    f_dyn = analyze_workload_feasibility(dyn_win, t_dyn)
    assert f_dyn["min_hosts_by_ram"] == 1
    assert f_dyn["min_hosts_by_vcpu_overcommit"] == 3  # ceil(400/168)
    assert f_dyn["min_hosts_by_peak_physical_cpu"] == 7  # ceil(360/56)
    assert f_dyn["binding_regime"] == "dynamic_cpu_bound"

    # 5. Invalid tier inputs raise ValueError
    with pytest.raises(ValueError, match="tiers"):
        analyze_workload_feasibility(cohort_b_like, [])
    with pytest.raises(ValueError, match="Invalid HostTierSpec"):
        analyze_workload_feasibility(
            cohort_b_like, [HostTierSpec("Bad", 1, 56.0, 384.0, sm, 0.5, True, "bad oc")]
        )


def test_heterogeneous_per_host_power_profile_isolation() -> None:
    """Task 10.2 Stage 4 (LOW-1): Each heterogeneous host uses its own SPECpower curve."""
    from simulation.core import DataCenterSimulator

    tiers = make_default_tier_configs()["heterogeneous_measured_pool"]
    cluster = build_cluster_from_tiers(tiers)
    sim = DataCenterSimulator(cluster=cluster, time_step_seconds=300, power_profile=None)
    # Verify 3 distinct measured SPECpower curves are isolated per host
    distinct_idle_w = sorted({h.power_profile.active_idle_watts for h in sim.cluster.hosts.values() if h.power_profile})
    assert distinct_idle_w == [55.0, 61.8, 251.0]

    # Expected active idle wattage: 4*61.8 (Supermicro) + 3*55.0 (R640) + 3*251.0 (R760) = 1165.2 W
    expected_idle_w = 4 * 61.8 + 3 * 55.0 + 3 * 251.0
    assert sim.cluster.total_power_watts() == pytest.approx(expected_idle_w, abs=1e-6)
    metrics = sim.step()
    assert metrics.instantaneous_power_watts == pytest.approx(expected_idle_w, abs=0.05)


def test_adaptive_baseline_overload_trigger_tracking() -> None:
    """Task 10.2 Stage 2 (MEDIUM-2): Overload trigger host-steps are explicitly recorded."""
    win = _synthetic_window(num_vms=6, num_steps=4)
    hw = Phase2HardwareSpec()
    sm = get_supermicro_1029u_tr4_profile()
    tiers = [HostTierSpec("Supermicro", 4, 56.0, 384.0, sm, 2.5, True, "test")]

    for opt in (
        IQRMMTOptimizer(safety_parameter=1.5, lower_threshold=0.35),
        MADMMTOptimizer(safety_parameter=2.5, lower_threshold=0.35),
        LRMMTOptimizer(safety_parameter=1.2, lower_threshold=0.35),
    ):
        r = run_task10_simulation(opt, win, tiers, hw)
        assert "upper_threshold_trigger_host_steps" in r
        assert r["upper_threshold_trigger_host_steps"] == 0  # low synthetic load never crosses upper thr

