"""Unit & integration tests for Phase 2 Task 10A.2: Standard SLA Metrics & Predictive Baseline."""

from __future__ import annotations

import math

import pytest

from ml.forecasting.integration import UnifiedPredictionRecord
from optimization.algorithms.predictive import PredictiveEnergyAwareOptimizer
from optimization.algorithms.static import StaticAllocationOptimizer
from optimization.algorithms.uncertainty_anomaly import UncertaintyAnomalyConfig
from optimization.metrics.sla_metrics import (
    DEFAULT_BETA_MIG_SENSITIVITY,
    PDMAssumptions,
    SLAMetricsTracker,
)
from optimization.phase2_benchmark import (
    Phase2HardwareSpec,
    build_predictive_baseline_context,
    load_canonical_r640_profile,
    run_single_algorithm_simulation,
    run_test_comparison_and_ablation,
)
from simulation.core import DataCenterSimulator
from simulation.energy.power_models import HostPowerState
from simulation.models.cluster import DataCenterCluster
from simulation.models.host import HostServer
from simulation.models.vm import VirtualMachine


def _make_host(
    host_id: str,
    cpu_cores: float = 56.0,
    ram_gb: float = 192.0,
    state: HostPowerState = HostPowerState.ACTIVE,
) -> HostServer:
    h = HostServer(
        host_id=host_id,
        cpu_capacity=cpu_cores,
        memory_capacity=ram_gb,
        power_profile=load_canonical_r640_profile(),
        state=state,
        cpu_overcommit_ratio=2.5,
    )
    return h


def _make_vm(
    vm_id: str,
    requested_cpu: float,
    requested_ram_gb: float = 4.0,
    cpu_utilization: float = 0.5,
) -> VirtualMachine:
    vm = VirtualMachine(
        vm_id=vm_id,
        requested_cpu=requested_cpu,
        requested_memory=requested_ram_gb,
        current_cpu_utilization=cpu_utilization,
    )
    vm.set_cpu_utilization(cpu_utilization)
    return vm


def _make_record(
    vm_id: str,
    step_index: int,
    predicted_cpu: float,
    lower_bound: float,
    upper_bound: float,
    anomaly_severity: float = 0.05,
    anomaly_flag: bool = False,
    anomaly_direction: str = "none",
) -> UnifiedPredictionRecord:
    return UnifiedPredictionRecord(
        cohort_id="test_cohort",
        vm_id=vm_id,
        timestamp=step_index * 300,
        step_index=step_index,
        horizon_steps=1,
        horizon_minutes=5,
        predicted_cpu=predicted_cpu,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        uncertainty_width=max(0.0, upper_bound - lower_bound)
        if not (math.isnan(upper_bound) or math.isnan(lower_bound))
        else math.nan,
        nominal_coverage=0.90,
        selected_model="XGBoost",
        calibration_method="cqr",
        iforest_score=0.1,
        rolling_mad_score=0.2,
        forecast_residual_score=0.1,
        combined_anomaly_severity=anomaly_severity,
        anomaly_flag=anomaly_flag,
        anomaly_direction=anomaly_direction,
    )


def _make_synthetic_window_and_provider(
    start_step: int = 377,
    num_steps: int = 4,
    num_vms: int = 6,
):
    """Build a minimal deterministic benchmark window + forecast provider for tests."""
    eval_steps = list(range(start_step, start_step + num_steps))
    all_steps = eval_steps + [eval_steps[-1] + 1]
    vm_specs: list[dict[str, object]] = []
    step_cpu_map: dict[int, dict[str, float]] = {s: {} for s in all_steps}
    preds_by_step: dict[int, dict[str, UnifiedPredictionRecord]] = {}

    for i in range(num_vms):
        vid = f"vm_{i:02d}"
        init_util = (15.0 + 7.0 * (i % 5)) / 100.0
        vm_specs.append(
            {
                "vm_id": vid,
                "requested_cpu": 8.0,
                "requested_memory": 16.0,
                "initial_cpu_util": init_util,
            }
        )
        for idx, step in enumerate(all_steps):
            # Vary CPU utilization smoothly in [0.15, 0.43]
            step_cpu_map[step][vid] = (15.0 + 7.0 * ((i + idx) % 5)) / 100.0

    for step in eval_steps:
        preds_by_step[step] = {}
        for i in range(num_vms):
            vid = f"vm_{i:02d}"
            cur_pct = step_cpu_map[step][vid] * 100.0
            pred = min(95.0, cur_pct + 3.0)
            preds_by_step[step][vid] = _make_record(
                vm_id=vid,
                step_index=step,
                predicted_cpu=pred,
                lower_bound=max(0.0, pred - 5.0),
                upper_bound=min(100.0, pred + 8.0),
                anomaly_severity=0.15 if i == 0 else 0.05,
                anomaly_flag=(i == 0 and step == eval_steps[1]),
                anomaly_direction="upward" if i == 0 else "none",
            )

    class _StubProvider:
        def get_step_predictions(
            self,
            step_index: int,
            horizon_steps: int = 1,
            nominal_coverage: float = 0.90,
            calibration_method: str = "cqr",
        ) -> dict[str, UnifiedPredictionRecord]:
            return preds_by_step.get(step_index, {})

    window_data = {
        "eval_steps": eval_steps,
        "vm_specs": vm_specs,
        "step_cpu_map": step_cpu_map,
        "vm_count": num_vms,
    }
    return window_data, _StubProvider()


# ---------------------------------------------------------------------------
# 1. PDMAssumptions Validation
# ---------------------------------------------------------------------------


def test_pdm_assumptions_defaults_and_validation() -> None:
    default = PDMAssumptions()
    assert default.beta_mig == pytest.approx(0.10)
    assert default.migration_duration_sec == pytest.approx(30.0)
    assert default.time_step_seconds == pytest.approx(300.0)
    assert default.beta_mig_sensitivity_grid == DEFAULT_BETA_MIG_SENSITIVITY
    assert default.is_measured is False

    with pytest.raises(ValueError, match="beta_mig"):
        PDMAssumptions(beta_mig=-0.01)
    with pytest.raises(ValueError, match="beta_mig"):
        PDMAssumptions(beta_mig=1.2)
    with pytest.raises(ValueError, match="time_step_seconds"):
        PDMAssumptions(time_step_seconds=0.0)
    with pytest.raises(ValueError, match="migration_duration_sec"):
        PDMAssumptions(migration_duration_sec=0.0)
    with pytest.raises(ValueError, match="migration_duration_sec"):
        PDMAssumptions(migration_duration_sec=301.0, time_step_seconds=300.0)
    with pytest.raises(ValueError, match="beta_mig_sensitivity_grid"):
        PDMAssumptions(beta_mig_sensitivity_grid=(0.05, 1.5))


# ---------------------------------------------------------------------------
# 2. Exact Hand-Calculated SLA Metrics (SLATAH, PDM, SLAV, ESV, P95/P99)
# ---------------------------------------------------------------------------


def test_sla_metrics_exact_hand_calculation() -> None:
    """Verify SLATAH, PDM, SLAV, ESV, overload duration, and percentiles by hand."""
    assumptions = PDMAssumptions(
        beta_mig=0.10,
        migration_duration_sec=30.0,
        time_step_seconds=300.0,
    )
    tracker = SLAMetricsTracker(assumptions=assumptions)

    # Cluster with 2 active hosts (56 cores each) + 1 STANDBY host (excluded)
    h1 = _make_host("h1", cpu_cores=56.0, state=HostPowerState.ACTIVE)
    h2 = _make_host("h2", cpu_cores=56.0, state=HostPowerState.ACTIVE)
    h3 = _make_host("h3", cpu_cores=56.0, state=HostPowerState.STANDBY)
    cluster = DataCenterCluster(hosts={"h1": h1, "h2": h2, "h3": h3})

    # Place 2 VMs on h1 (each 40 vCPU -> can exceed 56 physical cores) and 1 VM on h2 (28 vCPU)
    vm1 = _make_vm("vm1", requested_cpu=40.0, cpu_utilization=0.80)  # 32 cores
    vm2 = _make_vm("vm2", requested_cpu=40.0, cpu_utilization=0.75)  # 30 cores -> h1 total 62/56 = 1.107142857
    vm3 = _make_vm("vm3", requested_cpu=28.0, cpu_utilization=0.50)  # 14 cores -> h2 total 14/56 = 0.25
    h1.allocate_vm(vm1)
    h1.allocate_vm(vm2)
    h2.allocate_vm(vm3)
    vms = {"vm1": vm1, "vm2": vm2, "vm3": vm3}

    # Step 1: h1 overloaded (62/56), h2 normal (14/56), vm3 migrated during step 1
    tracker.record_step(cluster=cluster, vms=vms, migrated_vm_ids=["vm3"])

    # Step 2: h1 drops to 50% (28/56), h2 stays 25% (14/56), no migrations
    vm1.set_cpu_utilization(0.35)  # 14 cores
    vm2.set_cpu_utilization(0.35)  # 14 cores
    tracker.record_step(cluster=cluster, vms=vms, migrated_vm_ids=[])

    total_energy_kwh = 10.0
    res = tracker.compute(total_energy_kwh=total_energy_kwh)

    # Hand calculations:
    # h1 active_sec = 600s, overload_sec = 300s -> ratio = 0.5
    # h2 active_sec = 600s, overload_sec = 0s   -> ratio = 0.0
    # h3 STANDBY -> excluded!
    # SLATAH = (0.5 + 0.0) / 2 = 0.25 (25.0%)
    assert res["active_hosts_evaluated"] == 2
    assert res["total_active_host_seconds"] == pytest.approx(1200.0)
    assert res["cpu_overload_duration_sec"] == pytest.approx(300.0)
    assert res["active_host_time_overloaded_pct"] == pytest.approx(25.0)
    assert res["slatah_ratio"] == pytest.approx(0.25)
    assert res["slatah_pct"] == pytest.approx(25.0)

    # Positive overload excess: single overloaded host-step = (62/56 - 1.0) = 6/56
    expected_excess_pct = (6.0 / 56.0) * 100.0
    assert res["overload_host_steps"] == 1
    assert res["p95_positive_cpu_overload_excess_pct"] == pytest.approx(expected_excess_pct, rel=1e-4)
    assert res["p99_positive_cpu_overload_excess_pct"] == pytest.approx(expected_excess_pct, rel=1e-4)

    # PDM hand calculation:
    # vm1: 0 migrations -> 0.0
    # vm2: 0 migrations -> 0.0
    # vm3: 14 cores * 300s * 2 steps = 8400 core-sec total;
    #      migrated once at step 1 -> 14 cores * 30s = 420 core-sec;
    #      with beta_mig=0.10: (0.10 * 420) / 8400 = 0.005
    # PDM = (0 + 0 + 0.005) / 3 = 0.0016666667
    expected_pdm = (0.10 * 14.0 * 30.0) / (14.0 * 600.0) / 3.0
    expected_slav = 0.25 * expected_pdm
    expected_esv = total_energy_kwh * expected_slav
    assert res["pdm_ratio"] == pytest.approx(expected_pdm, abs=1e-8)
    assert res["slav_ratio"] == pytest.approx(expected_slav, abs=1e-10)
    assert res["esv_kwh"] == pytest.approx(expected_esv, abs=1e-10)

    # Sensitivity grid check
    assert set(res["pdm_sensitivity"].keys()) == {"beta_05pct", "beta_10pct", "beta_15pct"}
    assert res["pdm_sensitivity"]["beta_05pct"]["pdm_ratio"] == pytest.approx(expected_pdm * 0.5, rel=1e-5)
    assert res["pdm_sensitivity"]["beta_15pct"]["pdm_ratio"] == pytest.approx(expected_pdm * 1.5, rel=1e-5)

    # Provenance check
    assert "slatah_ratio" in res["provenance"]["measured_simulation_outcomes"]
    assert "pdm_ratio" in res["provenance"]["assumption_dependent_metrics"]
    assert res["assumptions"]["is_measured"] is False


# ---------------------------------------------------------------------------
# 3. PDM Scaling Across Migration Durations (30s vs 60s vs 300s)
# ---------------------------------------------------------------------------


def test_pdm_scales_linearly_with_migration_duration() -> None:
    """30-second migration must yield exactly 1/10 the PDM of a 300-second migration."""
    pdm_by_duration: dict[float, float] = {}
    for dt_mig in (30.0, 60.0, 300.0):
        tracker = SLAMetricsTracker(
            assumptions=PDMAssumptions(
                beta_mig=0.10,
                migration_duration_sec=dt_mig,
                time_step_seconds=300.0,
            )
        )
        h1 = _make_host("h1", cpu_cores=56.0)
        cluster = DataCenterCluster(hosts={"h1": h1})
        vm1 = _make_vm("vm1", requested_cpu=10.0, cpu_utilization=0.50)
        h1.allocate_vm(vm1)

        # 2 steps, 1 migration at step 1
        tracker.record_step(cluster=cluster, vms={"vm1": vm1}, migrated_vm_ids=["vm1"])
        tracker.record_step(cluster=cluster, vms={"vm1": vm1}, migrated_vm_ids=[])
        pdm_by_duration[dt_mig] = tracker.compute(total_energy_kwh=1.0)["pdm_ratio"]

    # 30s / (2 * 300s) * 0.10 = 0.005; 60s -> 0.010; 300s -> 0.050
    assert pdm_by_duration[30.0] == pytest.approx(0.005, rel=1e-6)
    assert pdm_by_duration[60.0] == pytest.approx(0.010, rel=1e-6)
    assert pdm_by_duration[300.0] == pytest.approx(0.050, rel=1e-6)
    assert pdm_by_duration[30.0] == pytest.approx(pdm_by_duration[300.0] / 10.0, rel=1e-6)


# ---------------------------------------------------------------------------
# 4. Zero-Denominator & Empty-Window Safety
# ---------------------------------------------------------------------------


def test_zero_denominator_and_empty_window_safety() -> None:
    # Case A: Empty evaluation window (0 steps recorded)
    empty_tracker = SLAMetricsTracker()
    empty_res = empty_tracker.compute(total_energy_kwh=0.0)
    assert empty_res["slatah_ratio"] == 0.0
    assert empty_res["pdm_ratio"] == 0.0
    assert empty_res["slav_ratio"] == 0.0
    assert empty_res["esv_kwh"] == 0.0
    assert empty_res["active_hosts_evaluated"] == 0
    assert empty_res["p95_host_cpu_utilization_pct"] == 0.0
    assert empty_res["p99_positive_cpu_overload_excess_pct"] == 0.0

    # Case B: Only inactive/STARTING hosts and zero-demand VMs
    tracker = SLAMetricsTracker()
    h_standby = _make_host("h_standby", state=HostPowerState.STANDBY)
    h_starting = _make_host("h_starting", state=HostPowerState.STARTING)
    h_off = _make_host("h_off", state=HostPowerState.OFF)
    cluster = DataCenterCluster(
        hosts={"h_standby": h_standby, "h_starting": h_starting, "h_off": h_off}
    )
    vm_zero = _make_vm("vm_zero", requested_cpu=4.0, cpu_utilization=0.0)
    tracker.record_step(cluster=cluster, vms={"vm_zero": vm_zero}, migrated_vm_ids=["vm_zero"])
    res = tracker.compute(total_energy_kwh=5.0)
    assert res["active_hosts_evaluated"] == 0
    assert res["total_active_host_seconds"] == 0.0
    assert res["slatah_ratio"] == 0.0
    assert res["active_host_time_overloaded_pct"] == 0.0
    assert res["pdm_ratio"] == 0.0
    assert res["vms_with_positive_demand"] == 0


# ---------------------------------------------------------------------------
# 5. Exact 100.0% CPU Overload Boundary & Active-Host Exclusion
# ---------------------------------------------------------------------------


def test_exact_100pct_cpu_utilization_is_not_overload() -> None:
    """u == 1.0 (exact 100.0% physical cores) must NOT trigger an overload; u > 1.0 must."""
    tracker = SLAMetricsTracker()
    h_exact = _make_host("h_exact", cpu_cores=56.0)
    h_over = _make_host("h_over", cpu_cores=56.0)
    h_booting = _make_host("h_booting", cpu_cores=56.0, state=HostPowerState.ACTIVE)
    cluster = DataCenterCluster(
        hosts={"h_exact": h_exact, "h_over": h_over, "h_booting": h_booting}
    )

    # Exact 56.0 cores on h_exact -> u = 1.000000000
    vm_exact = _make_vm("vm_exact", requested_cpu=56.0, cpu_utilization=1.0)
    h_exact.allocate_vm(vm_exact)

    # 56.56 cores on h_over -> u = 1.01 (1.0% excess)
    vm_over1 = _make_vm("vm_over1", requested_cpu=40.0, cpu_utilization=1.0)
    vm_over2 = _make_vm("vm_over2", requested_cpu=40.0, cpu_utilization=0.414)
    h_over.allocate_vm(vm_over1)
    h_over.allocate_vm(vm_over2)

    # Exclude h_booting via active_host_ids_for_step (simulating STARTING -> ACTIVE end-of-step)
    tracker.record_step(
        cluster=cluster,
        vms={"vm_exact": vm_exact, "vm_over1": vm_over1, "vm_over2": vm_over2},
        active_host_ids_for_step={"h_exact", "h_over"},
    )
    res = tracker.compute(total_energy_kwh=2.0)

    # Only h_over is overloaded (1 of 2 active hosts -> SLATAH = 0.50)
    assert res["active_hosts_evaluated"] == 2
    assert res["overload_host_steps"] == 1
    assert res["cpu_overload_duration_sec"] == pytest.approx(300.0)
    assert res["slatah_ratio"] == pytest.approx(0.5)
    assert res["p95_positive_cpu_overload_excess_pct"] == pytest.approx(1.0, abs=1e-3)


# ---------------------------------------------------------------------------
# 6. Anomaly-Period Stratification
# ---------------------------------------------------------------------------


def test_normal_vs_anomaly_period_stratification() -> None:
    tracker = SLAMetricsTracker()
    h_norm = _make_host("h_norm", cpu_cores=56.0)
    h_anom = _make_host("h_anom", cpu_cores=56.0)
    cluster = DataCenterCluster(hosts={"h_norm": h_norm, "h_anom": h_anom})

    # Normal host: 50% CPU (no overload)
    vm_n = _make_vm("vm_n", requested_cpu=28.0, cpu_utilization=1.0)
    h_norm.allocate_vm(vm_n)

    # Anomaly host: 125% CPU (70 / 56 = 1.25 -> 25% excess)
    vm_a1 = _make_vm("vm_a1", requested_cpu=40.0, cpu_utilization=1.0)
    vm_a2 = _make_vm("vm_a2", requested_cpu=40.0, cpu_utilization=0.75)
    h_anom.allocate_vm(vm_a1)
    h_anom.allocate_vm(vm_a2)

    tracker.record_step(
        cluster=cluster,
        vms={"vm_n": vm_n, "vm_a1": vm_a1, "vm_a2": vm_a2},
        host_anomaly_flags={"h_norm": False, "h_anom": True},
    )
    res = tracker.compute(total_energy_kwh=1.0)
    norm = res["normal_vs_anomaly"]["normal"]
    anom = res["normal_vs_anomaly"]["anomaly_flagged"]

    assert norm["active_host_steps"] == 1
    assert norm["overload_host_steps"] == 0
    assert norm["cpu_overload_duration_sec"] == 0.0
    assert norm["active_host_time_overloaded_pct"] == 0.0
    assert norm["p95_host_cpu_utilization_pct"] == pytest.approx(50.0)

    assert anom["active_host_steps"] == 1
    assert anom["overload_host_steps"] == 1
    assert anom["cpu_overload_duration_sec"] == pytest.approx(300.0)
    assert anom["active_host_time_overloaded_pct"] == pytest.approx(100.0)
    assert anom["p95_host_cpu_utilization_pct"] == pytest.approx(125.0)
    assert anom["p95_positive_cpu_overload_excess_pct"] == pytest.approx(25.0)


# ---------------------------------------------------------------------------
# 7. Predictive Baseline Forecast Adapter & End-to-End Integration
# ---------------------------------------------------------------------------


def test_build_predictive_baseline_context_validation() -> None:
    vms = {
        "vm_a": _make_vm("vm_a", requested_cpu=4.0, cpu_utilization=0.30),
        "vm_b": _make_vm("vm_b", requested_cpu=4.0, cpu_utilization=0.45),
        "vm_nan": _make_vm("vm_nan", requested_cpu=4.0, cpu_utilization=0.25),
    }
    h1_records = {
        "vm_a": _make_record(
            vm_id="vm_a",
            step_index=377,
            predicted_cpu=50.0,
            lower_bound=40.0,
            upper_bound=68.0,
        ),
        "vm_nan": _make_record(
            vm_id="vm_nan",
            step_index=377,
            predicted_cpu=math.nan,
            lower_bound=0.0,
            upper_bound=math.nan,
        ),
    }

    # Uncalibrated heuristic mode (default)
    ctx_uncal = build_predictive_baseline_context(h1_records, vms, upper_bound_mode="uncalibrated_heuristic")
    assert ctx_uncal["forecast_unit"] == "utilization"
    assert ctx_uncal["predictive_baseline_calibrated"] is False
    assert ctx_uncal["forecasts"]["p50"]["vm_a"] == pytest.approx(0.50)
    assert ctx_uncal["forecasts"]["p90"]["vm_a"] == pytest.approx(0.60)  # 0.50 * 1.20
    # Missing vm_b and NaN vm_nan fall back causally to current cpu_utilization
    assert ctx_uncal["forecasts"]["p50"]["vm_b"] == pytest.approx(0.45)
    assert ctx_uncal["forecasts"]["p90"]["vm_b"] == pytest.approx(0.54)
    assert ctx_uncal["forecasts"]["p50"]["vm_nan"] == pytest.approx(0.25)
    assert ctx_uncal["forecasts"]["p90"]["vm_nan"] == pytest.approx(0.30)

    # Calibrated upper mode with missing vm_b and NaN vm_nan must NOT claim fully calibrated
    ctx_cal = build_predictive_baseline_context(h1_records, vms, upper_bound_mode="calibrated_upper")
    assert ctx_cal["predictive_baseline_calibrated"] is False
    assert ctx_cal["predictive_baseline_has_heuristic_fallback"] is True
    assert ctx_cal["calibrated_fallback_count"] == 2
    assert ctx_cal["missing_forecast_fallback_count"] == 2
    assert ctx_cal["forecasts"]["p50"]["vm_a"] == pytest.approx(0.50)
    assert ctx_cal["forecasts"]["p90"]["vm_a"] == pytest.approx(0.68)

    with pytest.raises(ValueError, match="upper_bound_mode"):
        build_predictive_baseline_context(h1_records, vms, upper_bound_mode="invalid_mode")


def test_calibrated_upper_infinity_nan_missing_and_step_guard() -> None:
    """Verify MEDIUM-1 & LOW-1: +inf -> 1.0, -inf/NaN/missing -> fallback + uncalibrated flag, step guard."""
    # 1. All finite + positive infinity conformal upper bound -> fully calibrated
    vms_ok = {
        "vm_fin": _make_vm("vm_fin", requested_cpu=4.0, cpu_utilization=0.30),
        "vm_pos_inf": _make_vm("vm_pos_inf", requested_cpu=4.0, cpu_utilization=0.40),
    }
    recs_ok = {
        "vm_fin": _make_record("vm_fin", 377, predicted_cpu=45.0, lower_bound=35.0, upper_bound=62.0),
        "vm_pos_inf": _make_record("vm_pos_inf", 377, predicted_cpu=40.0, lower_bound=0.0, upper_bound=math.inf),
    }
    ctx_ok = build_predictive_baseline_context(
        recs_ok, vms_ok, upper_bound_mode="calibrated_upper", expected_step_index=377
    )
    assert ctx_ok["predictive_baseline_calibrated"] is True
    assert ctx_ok["predictive_baseline_has_heuristic_fallback"] is False
    assert ctx_ok["calibrated_fallback_count"] == 0
    assert ctx_ok["missing_forecast_fallback_count"] == 0
    assert ctx_ok["infinite_upper_bound_count"] == 1
    assert ctx_ok["forecasts"]["p90"]["vm_fin"] == pytest.approx(0.62)
    assert ctx_ok["forecasts"]["p90"]["vm_pos_inf"] == pytest.approx(1.0)  # Conservative full vCPU bound

    # 2. Negative infinity upper_bound -> heuristic fallback, NOT fully calibrated
    vms_neg = {"vm_neg_inf": _make_vm("vm_neg_inf", requested_cpu=4.0, cpu_utilization=0.30)}
    recs_neg = {
        "vm_neg_inf": _make_record("vm_neg_inf", 377, predicted_cpu=50.0, lower_bound=0.0, upper_bound=-math.inf)
    }
    ctx_neg = build_predictive_baseline_context(recs_neg, vms_neg, upper_bound_mode="calibrated_upper")
    assert ctx_neg["predictive_baseline_calibrated"] is False
    assert ctx_neg["predictive_baseline_has_heuristic_fallback"] is True
    assert ctx_neg["calibrated_fallback_count"] == 1
    assert ctx_neg["forecasts"]["p90"]["vm_neg_inf"] == pytest.approx(0.60)

    # 3. Finite predicted_cpu with NaN upper_bound -> heuristic fallback, NOT fully calibrated
    vms_nan_ub = {"vm_nan_ub": _make_vm("vm_nan_ub", requested_cpu=4.0, cpu_utilization=0.30)}
    recs_nan_ub = {
        "vm_nan_ub": _make_record("vm_nan_ub", 377, predicted_cpu=50.0, lower_bound=30.0, upper_bound=math.nan)
    }
    ctx_nan_ub = build_predictive_baseline_context(recs_nan_ub, vms_nan_ub, upper_bound_mode="calibrated_upper")
    assert ctx_nan_ub["predictive_baseline_calibrated"] is False
    assert ctx_nan_ub["calibrated_fallback_count"] == 1
    assert ctx_nan_ub["missing_forecast_fallback_count"] == 0
    assert ctx_nan_ub["forecasts"]["p90"]["vm_nan_ub"] == pytest.approx(0.60)

    # 4. Missing record in calibrated_upper mode -> causal current CPU + fallback
    vms_miss = {"vm_miss": _make_vm("vm_miss", requested_cpu=4.0, cpu_utilization=0.35)}
    ctx_miss = build_predictive_baseline_context({}, vms_miss, upper_bound_mode="calibrated_upper")
    assert ctx_miss["predictive_baseline_calibrated"] is False
    assert ctx_miss["calibrated_fallback_count"] == 1
    assert ctx_miss["missing_forecast_fallback_count"] == 1
    assert ctx_miss["forecasts"]["p50"]["vm_miss"] == pytest.approx(0.35)
    assert ctx_miss["forecasts"]["p90"]["vm_miss"] == pytest.approx(0.42)

    # 5. Optional expected_step_index guard rejects stale/future records
    with pytest.raises(ValueError, match="Causal forecast mismatch"):
        build_predictive_baseline_context(
            recs_ok, vms_ok, upper_bound_mode="calibrated_upper", expected_step_index=378
        )


def test_pdm_four_vm_heterogeneous_demand_and_failed_migration() -> None:
    """Task 10A.2.2 Part C: Independent 4-VM heterogeneous-demand + 2-mig + 1-failed-mig PDM check.

    Hand calculation (dt_step=300s, dt_mig=30s, beta_mig=0.10):
      vm_1: 2 cores (s1), 2 cores (s2) -> total=1,200 core-s; 2 successful migrations -> 120 core-s
            PDM_1 = 0.10 * 120 / 1,200 = 0.01000000
      vm_2: 8 cores (s1), 12 cores (s2) -> total=6,000 core-s; 1 successful migration at s2 -> 360 core-s
            PDM_2 = 0.10 * 360 / 6,000 = 0.00600000
      vm_3: 20 cores (s1), 20 cores (s2) -> total=12,000 core-s; 1 FAILED migration -> 0 core-s
            PDM_3 = 0.00000000
      vm_4: 4 cores (s1), 6 cores (s2) -> total=3,000 core-s; 0 migrations -> 0 core-s
            PDM_4 = 0.00000000
      Average PDM = (0.010 + 0.006 + 0.0 + 0.0) / 4 = 0.00400000 (0.400000%)
      (Note: cluster-aggregate ratio would be 48/22,200 = 0.00216216 != 0.00400000.)
    """
    cluster = DataCenterCluster.create(
        size=2,
        cpu_capacity=32.0,
        memory_capacity=128.0,
        power_profile=load_canonical_r640_profile(),
        cpu_overcommit_ratio=1.0,
    )
    sim = DataCenterSimulator(cluster=cluster, time_step_seconds=300)

    vm_1 = _make_vm("vm_1", requested_cpu=4.0, requested_ram_gb=8.0, cpu_utilization=0.50)    # 2 cores
    vm_2 = _make_vm("vm_2", requested_cpu=12.0, requested_ram_gb=16.0, cpu_utilization=2.0 / 3.0)  # 8 cores
    vm_3 = _make_vm("vm_3", requested_cpu=20.0, requested_ram_gb=32.0, cpu_utilization=1.00)  # 20 cores
    vm_4 = _make_vm("vm_4", requested_cpu=8.0, requested_ram_gb=16.0, cpu_utilization=0.50)   # 4 cores

    # host_000: vm_1 (4) + vm_2 (12) + vm_4 (8) = 24 / 32 cores
    # host_001: vm_3 (20) = 20 / 32 cores
    assert sim.allocate_vm(vm_1, target_host_id="host_000")
    assert sim.allocate_vm(vm_2, target_host_id="host_000")
    assert sim.allocate_vm(vm_4, target_host_id="host_000")
    assert sim.allocate_vm(vm_3, target_host_id="host_001")
    vms = {"vm_1": vm_1, "vm_2": vm_2, "vm_3": vm_3, "vm_4": vm_4}

    tracker = SLAMetricsTracker(
        PDMAssumptions(beta_mig=0.10, migration_duration_sec=30.0, time_step_seconds=300.0)
    )

    # Step 1: vm_1 migrates host_000 -> host_001 (succeeds: 20+4=24<=32);
    #         vm_3 attempts host_001 -> host_000 (FAILS: 20+20=40>32).
    h_before = len(sim.allocation_manager.allocation_history)
    assert sim.migrate_vm("vm_1", "host_001") is True
    assert sim.migrate_vm("vm_3", "host_000") is False
    succ_s1 = [
        r.vm_id
        for r in sim.allocation_manager.allocation_history[h_before:]
        if r.action == "MIGRATE" and r.success
    ]
    assert succ_s1 == ["vm_1"]
    sim.step(vm_load_updates={"vm_1": 0.50, "vm_2": 2.0 / 3.0, "vm_3": 1.00, "vm_4": 0.50})
    tracker.record_step(cluster=sim.cluster, vms=vms, migrated_vm_ids=succ_s1)

    # Step 2: vm_1 migrates back host_001 -> host_000 (2nd migration for vm_1);
    #         vm_2 migrates host_000 -> host_001 (succeeds: 20+12=32<=32).
    h_before = len(sim.allocation_manager.allocation_history)
    assert sim.migrate_vm("vm_1", "host_000") is True
    assert sim.migrate_vm("vm_2", "host_001") is True
    succ_s2 = [
        r.vm_id
        for r in sim.allocation_manager.allocation_history[h_before:]
        if r.action == "MIGRATE" and r.success
    ]
    assert succ_s2 == ["vm_1", "vm_2"]
    # Step 2 realized loads: vm_1=2 cores, vm_2=12 cores, vm_3=20 cores, vm_4=6 cores
    sim.step(vm_load_updates={"vm_1": 0.50, "vm_2": 1.00, "vm_3": 1.00, "vm_4": 0.75})
    tracker.record_step(cluster=sim.cluster, vms=vms, migrated_vm_ids=succ_s2)

    res = tracker.compute(total_energy_kwh=10.0)
    assert res["migrations_recorded_for_pdm"] == 3  # 2 for vm_1 + 1 for vm_2; failed vm_3 excluded
    assert res["vms_with_positive_demand"] == 4
    assert res["pdm_ratio"] == pytest.approx(0.004, abs=1e-8)
    assert res["pdm_pct"] == pytest.approx(0.4, abs=1e-6)
    assert res["pdm_sensitivity"]["beta_05pct"]["pdm_ratio"] == pytest.approx(0.002, abs=1e-8)
    assert res["pdm_sensitivity"]["beta_15pct"]["pdm_ratio"] == pytest.approx(0.006, abs=1e-8)


def test_predictive_baseline_and_backward_compatibility_in_benchmark() -> None:
    """Verify PredictiveEnergyAwareOptimizer runs cleanly and Task 8 default keys stay intact."""
    window_data, provider = _make_synthetic_window_and_provider()
    hw = Phase2HardwareSpec()
    profile = load_canonical_r640_profile()

    # 1. Single-algorithm run with PredictiveEnergyAwareOptimizer
    pred_opt = PredictiveEnergyAwareOptimizer(
        sla_target_headroom=0.80,
        migration_penalty_factor=1.25,
        horizon_hours=0.5,
        migration_energy_kwh=hw.assumed_migration_energy_kwh,
    )
    pred_opt.name = "Predictive Energy-Aware (Uncalibrated P50/1.2x)"
    pred_res = run_single_algorithm_simulation(
        optimizer=pred_opt,
        window_data=window_data,
        cluster_size=4,
        hardware_spec=hw,
        power_profile=profile,
        forecast_provider=provider,
        nominal_coverage=0.90,
        record_timeseries=True,
    )
    assert pred_res["unplaced_vm_count"] == 0
    assert pred_res["constraint_violations"] == 0
    assert pred_res["total_energy_kwh"] > 0.0
    assert "sla_metrics" in pred_res
    assert pred_res["sla_metrics"]["steps_recorded"] == 4
    assert pred_res["sla_metrics"]["assumptions"]["migration_duration_sec"] == pytest.approx(30.0)
    assert set(pred_res["sla_metrics"]["pdm_sensitivity"].keys()) == {
        "beta_05pct",
        "beta_10pct",
        "beta_15pct",
    }

    # 2. Backward compatibility: Static run keeps all original Task 8 keys + new sla_metrics
    static_res = run_single_algorithm_simulation(
        optimizer=StaticAllocationOptimizer(),
        window_data=window_data,
        cluster_size=4,
        hardware_spec=hw,
        power_profile=profile,
        forecast_provider=provider,
        nominal_coverage=0.90,
    )
    for expected_key in (
        "algorithm_name",
        "total_energy_kwh",
        "running_energy_kwh",
        "transition_energy_kwh",
        "migration_energy_kwh",
        "average_running_power_watts",
        "effective_average_total_power_watts",
        "cpu_sla_violation_count",
        "vm_migration_count",
        "scalarized_fitness",
        "constraint_violations",
        "sla_metrics",
    ):
        assert expected_key in static_res

    # 3. run_test_comparison_and_ablation default preserves exact 5 Task 8 keys
    cfg = UncertaintyAnomalyConfig()
    default_cmp = run_test_comparison_and_ablation(
        test_window_data=window_data,
        test_forecast_provider=provider,
        selected_threshold_params={"upper_threshold": 0.80, "lower_threshold": 0.25},
        selected_proposed_config=cfg,
        cluster_size=4,
        hardware_spec=hw,
        power_profile=profile,
    )
    assert list(default_cmp["main_comparison"].keys()) == [
        "static",
        "ffd",
        "bfd",
        "threshold",
        "proposed",
    ]

    # 4. Opt-in include_predictive_baseline=True adds uncalibrated predictive baseline
    with_pred_cmp = run_test_comparison_and_ablation(
        test_window_data=window_data,
        test_forecast_provider=provider,
        selected_threshold_params={"upper_threshold": 0.80, "lower_threshold": 0.25},
        selected_proposed_config=cfg,
        cluster_size=4,
        hardware_spec=hw,
        power_profile=profile,
        include_predictive_baseline=True,
    )
    assert "predictive_uncalibrated" in with_pred_cmp["main_comparison"]
    assert (
        with_pred_cmp["main_comparison"]["predictive_uncalibrated"]["algorithm_name"]
        == "Predictive Energy-Aware (Uncalibrated P50/1.2x)"
    )
    assert with_pred_cmp["main_comparison"]["static"]["total_energy_kwh"] == pytest.approx(
        default_cmp["main_comparison"]["static"]["total_energy_kwh"]
    )
