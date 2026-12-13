"""Phase 2 Task 8 Multi-Objective Optimization Benchmark & Validation-Tuning Harness.

Provides a strictly leakage-free, reproducible evaluation engine comparing:
1. Static Allocation Baseline
2. First Fit Decreasing (FFD)
3. Best Fit Decreasing (BFD)
4. Threshold-Based Consolidation (tuned strictly on Validation steps 251..307)
5. Proposed Uncertainty-Aware, Anomaly-Informed Multi-Objective Optimizer
   (tuned strictly on Validation steps 251..307; evaluated once on Test steps 377..439)

Also implements:
- Leakage-free pre-test Validation prediction & conformal calibration builder
  (SubTrain 3..193 -> Purge 194..199 -> SubCal 200..244 -> Purge 245..250 -> Val 251..307).
- 4-variant Ablation Study (uncertainty & anomaly component isolation).
- 5-dimension Sensitivity Analysis strictly on Validation data.
- Unified Dell PowerEdge R640 SPECpower hardware accounting with explicit separation
  of measured benchmark values and configurable simulation assumptions.
"""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.data.specpower_loader import (
    VERIFIED_R640_ACTIVE_IDLE_WATTS,
    VERIFIED_R640_PEAK_WATTS,
    ServerPowerProfile,
    get_reference_r640_profile,
)
from ml.forecasting.calibration import CQRCalibrator, SplitConformalResidualCalibrator
from ml.forecasting.data import PHASE2_FEATURE_COLS
from ml.forecasting.integration import (
    UnifiedForecastProvider,
    build_unified_prediction_dataframe,
    pivot_and_align_anomaly_signals,
)
from ml.forecasting.models import QuantileXGBoostForecaster, XGBoostForecaster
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
from simulation.core import DataCenterSimulator
from simulation.energy.power_models import HostPowerState
from simulation.models.cluster import DataCenterCluster
from simulation.models.host import INACTIVE_HOST_STATES
from simulation.models.vm import VirtualMachine

logger = logging.getLogger(__name__)

# Canonical Task 7 / Task 8 chronological split boundaries (strictly enforced)
VAL_STEP_MIN = 251
VAL_STEP_MAX = 307
CAL_STEP_MIN = 314
CAL_STEP_MAX = 370
TEST_STEP_MIN = 377
TEST_STEP_MAX = 439

# Sub-split inside Train (3..244) strictly for leakage-free Validation prediction generation
SUBTRAIN_STEP_MIN = 3
SUBTRAIN_STEP_MAX = 193
SUBCAL_STEP_MIN = 200
SUBCAL_STEP_MAX = 244
PURGE_GAP_STEPS = 6


@dataclass(frozen=True)
class Phase2HardwareSpec:
    """Unified hardware and simulation specification (identical across all algorithms)."""

    # Measured SPECpower_ssj2008 row 181 (Dell PowerEdge R640)
    server_model: str = "Dell Inc. PowerEdge R640"
    cpu_cores_per_host: float = 56.0
    ram_gb_per_host: float = 192.0
    measured_idle_watts: float = VERIFIED_R640_ACTIVE_IDLE_WATTS
    measured_peak_watts: float = VERIFIED_R640_PEAK_WATTS

    # Explicit configurable simulation assumptions (NOT measured SPECpower values)
    assumed_standby_watts: float = 9.5
    assumed_low_power_watts: float = 12.0
    assumed_startup_latency_sec: float = 60.0
    assumed_shutdown_latency_sec: float = 5.0
    assumed_migration_energy_kwh: float = 0.0005

    # Resource & discrete-time simulation policy
    time_step_seconds: int = 300
    cpu_overcommit_ratio: float = 1.5
    ram_overcommit_ratio: float = 1.0  # Strict zero RAM overcommit
    enforce_startup_latency: bool = True
    random_seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_validation_unified_predictions(
    cohort_id: str,
    workload_df: pd.DataFrame,
    anomaly_long_df: pd.DataFrame,
    nominal_coverage: float = 0.90,
    horizons: tuple[int, ...] = (1, 3, 6),
    random_seed: int = 42,
) -> tuple[UnifiedForecastProvider, dict[str, Any]]:
    """Generate strictly leakage-free predictions & conformal intervals for Validation (251..307).

    Strictly prohibits any access to Calibration (314..370) or Test (377..439):
      - SubTrain: steps   3..193 (max target step 193+6 = 199 < 200)
      - Purge 1:  steps 194..199 (6 steps)
      - SubCal:   steps 200..244 (max target step 244+6 = 250 < 251)
      - Purge 2:  steps 245..250 (6 steps)
      - Val:      steps 251..307 (evaluated strictly out-of-sample for optimization tuning)
    """
    assert SUBTRAIN_STEP_MAX + max(horizons) < SUBCAL_STEP_MIN
    assert SUBCAL_STEP_MAX + max(horizons) < VAL_STEP_MIN

    # Slice strictly to <= VAL_STEP_MAX so calibration & test rows never enter this function
    pre_cal_workload = workload_df[workload_df["step_index"] <= VAL_STEP_MAX].copy()
    pre_cal_anomaly = anomaly_long_df[anomaly_long_df["step_index"] <= VAL_STEP_MAX].copy()

    # Align Task 6 anomaly signals and calibrate combined threshold strictly on SubCal (200..244)
    aligned_df, anom_audit = pivot_and_align_anomaly_signals(
        workload_df=pre_cal_workload,
        anomaly_long_df=pre_cal_anomaly,
        cal_step_min=SUBCAL_STEP_MIN,
        cal_step_max=SUBCAL_STEP_MAX,
        target_tail_rate=0.05,
    )

    feature_cols = list(PHASE2_FEATURE_COLS)
    alpha = round(1.0 - nominal_coverage, 6)
    alpha_low = round(alpha / 2.0, 6)
    alpha_high = round(1.0 - alpha / 2.0, 6)

    frames: list[pd.DataFrame] = []
    cal_summary: dict[str, Any] = {}

    for h in horizons:
        target_col = f"target_h{h}"
        valid_df = aligned_df.dropna(subset=feature_cols + [target_col]).copy()

        subtrain = valid_df[
            (valid_df["step_index"] >= SUBTRAIN_STEP_MIN)
            & (valid_df["step_index"] <= SUBTRAIN_STEP_MAX)
        ]
        subcal = valid_df[
            (valid_df["step_index"] >= SUBCAL_STEP_MIN)
            & (valid_df["step_index"] <= SUBCAL_STEP_MAX)
        ]
        val_df = valid_df[
            (valid_df["step_index"] >= VAL_STEP_MIN) & (valid_df["step_index"] <= VAL_STEP_MAX)
        ]

        X_tr = subtrain[feature_cols]
        y_tr = subtrain[target_col].to_numpy(dtype=np.float64)
        X_cal = subcal[feature_cols]
        y_cal = subcal[target_col].to_numpy(dtype=np.float64)
        X_val = val_df[feature_cols]
        y_val = val_df[target_col].to_numpy(dtype=np.float64)

        # Point model (XGBoost) + Split-Conformal calibration on SubCal (200..244)
        pt_model = XGBoostForecaster(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.05,
            random_state=random_seed,
            n_jobs=4,
        )
        pt_model.fit(X_tr, pd.Series(y_tr))

        sc = SplitConformalResidualCalibrator(point_model=pt_model, horizon_steps=h)
        sc_meta = sc.calibrate(
            X_cal=X_cal,
            y_cal=y_cal,
            alpha=alpha,
            timestamps_cal=subcal["step_index"].to_numpy(),
        )
        sc_iv = sc.predict_interval(X_val)
        val_pred = sc_iv["point"]

        frames.append(
            build_unified_prediction_dataframe(
                aligned_df=val_df,
                cohort_id=cohort_id,
                horizon_steps=h,
                predicted_cpu=val_pred,
                lower_bound=sc_iv["lower"],
                upper_bound=sc_iv["upper"],
                nominal_coverage=nominal_coverage,
                selected_model="XGBoost_ValSubTrain",
                calibration_method="split_conformal",
                split_label="val",
                actual_cpu=y_val,
            )
        )

        # Quantile XGBoost + CQR calibration on SubCal (200..244)
        q_model = QuantileXGBoostForecaster(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.05,
            reg_lambda=1.0,
            alpha_low=alpha_low,
            alpha_high=alpha_high,
            random_state=random_seed,
            n_jobs=4,
        )
        q_model.fit(X_tr, pd.Series(y_tr))

        cqr = CQRCalibrator(quantile_model=q_model, horizon_steps=h)
        cqr_meta = cqr.calibrate(
            X_cal=X_cal,
            y_cal=y_cal,
            alpha=alpha,
            timestamps_cal=subcal["step_index"].to_numpy(),
        )
        cqr_iv = cqr.predict_interval(X_val)

        frames.append(
            build_unified_prediction_dataframe(
                aligned_df=val_df,
                cohort_id=cohort_id,
                horizon_steps=h,
                predicted_cpu=val_pred,
                lower_bound=cqr_iv["lower"],
                upper_bound=cqr_iv["upper"],
                nominal_coverage=nominal_coverage,
                selected_model="QuantileXGBoost_ValSubTrain",
                calibration_method="cqr",
                split_label="val",
                actual_cpu=y_val,
            )
        )

        cal_summary[f"h{h}"] = {
            "subtrain_rows": int(len(subtrain)),
            "subcal_rows": int(len(subcal)),
            "val_rows": int(len(val_df)),
            "split_conformal_q_hat": float(sc_meta.quantile_correction),
            "cqr_q_hat": float(cqr_meta.quantile_correction),
        }

    val_unified_df = pd.concat(frames, ignore_index=True)
    provenance = {
        "cohort_id": cohort_id,
        "subtrain_steps": [SUBTRAIN_STEP_MIN, SUBTRAIN_STEP_MAX],
        "subcal_steps": [SUBCAL_STEP_MIN, SUBCAL_STEP_MAX],
        "val_steps": [VAL_STEP_MIN, VAL_STEP_MAX],
        "purge_gap_steps": PURGE_GAP_STEPS,
        "nominal_coverage": nominal_coverage,
        "combined_anomaly_threshold_subcal": float(anom_audit["combined_anomaly_threshold"]),
        "per_horizon": cal_summary,
        "test_data_accessed": False,
    }
    return UnifiedForecastProvider(val_unified_df), provenance


def prepare_cohort_window_data(
    workload_df: pd.DataFrame,
    step_min: int,
    step_max: int,
) -> dict[str, Any]:
    """Extract deterministic VM catalog and causal step-by-step CPU readings for [step_min..step_max].

    Also loads actual CPU readings at step_max + 1 (if present in workload_df) so every decision
    at step t is evaluated against the realized actual workload at t + 1 without future leakage.
    """
    window_df = workload_df[
        (workload_df["step_index"] >= step_min) & (workload_df["step_index"] <= step_max)
    ].copy()
    if window_df.empty:
        raise ValueError(f"No workload rows found for steps {step_min}..{step_max}.")

    eval_steps = sorted(int(s) for s in window_df["step_index"].unique())

    # Deterministic VM specifications from verified Azure 2019 vmtable metadata
    vm_meta = (
        window_df.sort_values(["vm_id", "step_index"])
        .groupby("vm_id", as_index=False)
        .agg(
            vm_vcpu=("vm_vcpu", "first"),
            vm_ram_gb=("vm_ram_gb", "first"),
            vm_category=("vm_category", "first"),
            first_cpu=("avg_cpu", "first"),
        )
        .sort_values("vm_id")
    )

    vm_specs: list[dict[str, Any]] = []
    for r in vm_meta.itertuples(index=False):
        vcpu = float(r.vm_vcpu) if pd.notna(r.vm_vcpu) and float(r.vm_vcpu) > 0 else 2.0
        ram_gb = float(r.vm_ram_gb) if pd.notna(r.vm_ram_gb) and float(r.vm_ram_gb) > 0 else 4.0
        init_cpu_frac = (
            min(1.0, max(0.0, float(r.first_cpu) / 100.0)) if pd.notna(r.first_cpu) else 0.0
        )
        vm_specs.append(
            {
                "vm_id": str(r.vm_id),
                "requested_cpu": vcpu,
                "requested_memory": ram_gb,
                "vm_category": str(r.vm_category),
                "initial_cpu_util": init_cpu_frac,
            }
        )

    # Build step -> {vm_id: cpu_fraction} map covering [step_min .. step_max + 1]
    realized_df = workload_df[
        (workload_df["step_index"] >= step_min) & (workload_df["step_index"] <= step_max + 1)
    ][["step_index", "vm_id", "avg_cpu"]]

    step_cpu_map: dict[int, dict[str, float]] = {}
    for step_val, grp in realized_df.groupby("step_index"):
        step_cpu_map[int(step_val)] = {
            str(vm_id): min(1.0, max(0.0, float(cpu) / 100.0)) if pd.notna(cpu) else 0.0
            for vm_id, cpu in zip(grp["vm_id"], grp["avg_cpu"], strict=False)
        }

    return {
        "eval_steps": eval_steps,
        "vm_specs": vm_specs,
        "step_cpu_map": step_cpu_map,
        "total_vcpu": float(sum(v["requested_cpu"] for v in vm_specs)),
        "total_ram_gb": float(sum(v["requested_memory"] for v in vm_specs)),
        "vm_count": len(vm_specs),
    }


def _count_host_startups_and_shutdowns(cluster: DataCenterCluster) -> tuple[int, int]:
    """Count exact host startups and shutdowns from recorded host transition histories."""
    startups = 0
    shutdowns = 0
    inactive_names = {s.value for s in INACTIVE_HOST_STATES}
    for host in cluster.hosts.values():
        for rec in host.state_transition_history:
            to_st = rec.get("to_state")
            from_st = rec.get("from_state")
            req_st = rec.get("requested_state")
            if to_st == HostPowerState.STARTING.value or (
                from_st in inactive_names and req_st == HostPowerState.ACTIVE.value
            ):
                startups += 1
            elif to_st in inactive_names:
                shutdowns += 1
    return startups, shutdowns


def preindex_forecast_provider(
    provider: UnifiedForecastProvider,
    eval_steps: list[int],
    nominal_coverage: float = 0.90,
    horizons: tuple[int, ...] = (1, 3, 6),
    methods: tuple[str, ...] = ("split_conformal", "cqr"),
) -> dict[tuple[int, int, str], dict[str, Any]]:
    """Pre-index UnifiedForecastProvider into an O(1) lookup table for fast deterministic sweeps."""
    cache: dict[tuple[int, int, str], dict[str, Any]] = {}
    for step_idx in eval_steps:
        for h_step in horizons:
            for m in methods:
                cache[(int(step_idx), int(h_step), str(m))] = provider.get_step_predictions(
                    step_index=step_idx,
                    horizon_steps=h_step,
                    nominal_coverage=nominal_coverage,
                    calibration_method=m,
                )
    return cache


def build_predictive_baseline_context(
    h1_records: dict[str, Any],
    vms: dict[str, VirtualMachine],
    upper_bound_mode: str = "uncalibrated_heuristic",
    expected_step_index: int | None = None,
) -> dict[str, Any]:
    """Adapt Task 7 h=1 forecasts into PredictiveEnergyAwareOptimizer's P50/P90 utilization format.

    Args:
        h1_records: Mapping of vm_id -> UnifiedPredictionRecord at decision time t (h=1).
        vms: Active VMs for causal fallback when a VM lacks a valid forecast record.
        upper_bound_mode:
            - 'uncalibrated_heuristic' (default): uses Task 7 point predicted_cpu/100 as P50 and
              an explicit uncalibrated +20% heuristic margin min(1.0, P50 * 1.20) as P90.
            - 'calibrated_upper': uses Task 7 calibrated upper_bound/100 as P90. Positive infinite
              conformal upper bounds map conservatively to utilization 1.0 (full vCPU bound).
              NaN, negative infinity, or missing upper bounds fall back to the heuristic margin,
              increment calibrated_fallback_count, and mark predictive_baseline_calibrated=False.
        expected_step_index: Optional causal step-index guard; if supplied, verifies every
            consumed record matches step_index == expected_step_index and horizon_steps == 1.
    """
    if upper_bound_mode not in ("uncalibrated_heuristic", "calibrated_upper"):
        raise ValueError(
            f"Unsupported upper_bound_mode '{upper_bound_mode}'. "
            "Expected 'uncalibrated_heuristic' or 'calibrated_upper'."
        )

    p50_map: dict[str, float] = {}
    p90_map: dict[str, float] = {}
    calibrated_fallback_count = 0
    missing_forecast_fallback_count = 0
    infinite_upper_bound_count = 0

    for vm_id, vm in vms.items():
        rec = h1_records.get(vm_id)
        if rec is not None and expected_step_index is not None:
            rec_step = getattr(rec, "step_index", None)
            rec_horizon = getattr(rec, "horizon_steps", None)
            if rec_step != expected_step_index or (rec_horizon is not None and rec_horizon != 1):
                raise ValueError(
                    f"Causal forecast mismatch for VM '{vm_id}': expected "
                    f"(step_index={expected_step_index}, horizon_steps=1), got "
                    f"(step_index={rec_step}, horizon_steps={rec_horizon})."
                )

        if rec is not None and math.isfinite(float(rec.predicted_cpu)):
            u50 = min(1.0, max(0.0, float(rec.predicted_cpu) / 100.0))
            if upper_bound_mode == "calibrated_upper":
                ub_raw = getattr(rec, "upper_bound", None)
                ub_val = float(ub_raw) if ub_raw is not None else math.nan
                if math.isinf(ub_val) and ub_val > 0.0:
                    # Positive infinite conformal upper bound maps conservatively to full vCPU (1.0)
                    u90 = 1.0
                    infinite_upper_bound_count += 1
                elif math.isfinite(ub_val):
                    u90 = min(1.0, max(u50, ub_val / 100.0))
                else:
                    # NaN, -inf, or missing upper_bound -> heuristic fallback; do NOT claim calibrated
                    u90 = min(1.0, u50 * 1.20)
                    calibrated_fallback_count += 1
            else:
                u90 = min(1.0, u50 * 1.20)
        else:
            u50 = min(1.0, max(0.0, float(vm.current_cpu_utilization)))
            u90 = min(1.0, u50 * 1.20)
            missing_forecast_fallback_count += 1
            if upper_bound_mode == "calibrated_upper":
                calibrated_fallback_count += 1

        p50_map[vm_id] = u50
        p90_map[vm_id] = u90

    is_fully_calibrated = upper_bound_mode == "calibrated_upper" and calibrated_fallback_count == 0
    return {
        "forecasts": {"p50": p50_map, "p90": p90_map},
        "forecast_unit": "utilization",
        "predictive_baseline_calibrated": is_fully_calibrated,
        "predictive_baseline_has_heuristic_fallback": not is_fully_calibrated,
        "predictive_upper_bound_mode": upper_bound_mode,
        "calibrated_fallback_count": calibrated_fallback_count,
        "missing_forecast_fallback_count": missing_forecast_fallback_count,
        "infinite_upper_bound_count": infinite_upper_bound_count,
    }


def run_single_algorithm_simulation(
    optimizer: BaseOptimizer,
    window_data: dict[str, Any],
    cluster_size: int,
    hardware_spec: Phase2HardwareSpec,
    power_profile: ServerPowerProfile,
    forecast_provider: UnifiedForecastProvider | None = None,
    nominal_coverage: float = 0.90,
    static_reference_energy_kwh: float | None = None,
    evaluator: MultiObjectiveEvaluator | None = None,
    record_timeseries: bool = False,
    preindexed_predictions: dict[tuple[int, int, str], dict[str, Any]] | None = None,
    pdm_assumptions: PDMAssumptions | None = None,
    predictive_upper_bound_mode: str = "uncalibrated_heuristic",
) -> dict[str, Any]:
    """Execute one deterministic, strictly causal simulation run for a single optimizer.

    Causal Step Order for each t in eval_steps:
      1. Observe actual VM CPU utilization at decision time t.
      2. Provide strictly causal predictions & anomaly flags computed at <= t.
      3. Run optimizer.optimize_step(...) and apply_plan(sim, plan).
      4. Assert hard physical invariants (VM conservation, zero VMs on inactive/starting hosts,
         RAM <= capacity, CPU <= capacity * overcommit).
      5. Advance simulator over [t, t+1) with realized actual CPU utilization at t+1.
      6. Measure actual energy, CPU/RAM SLA violations, normal vs anomaly-period performance.
    """
    if hasattr(optimizer, "reset_state"):
        optimizer.reset_state()

    cluster = DataCenterCluster.create(
        size=cluster_size,
        cpu_capacity=hardware_spec.cpu_cores_per_host,
        memory_capacity=hardware_spec.ram_gb_per_host,
        power_profile=power_profile,
        initial_state=HostPowerState.ACTIVE,
        cpu_overcommit_ratio=hardware_spec.cpu_overcommit_ratio,
    )
    # Enforce explicit configurable standby/low-power assumptions uniformly across all hosts
    for h in cluster.hosts.values():
        h.p_standby_watts = hardware_spec.assumed_standby_watts
        h.p_low_watts = hardware_spec.assumed_low_power_watts

    sim = DataCenterSimulator(
        cluster=cluster,
        time_step_seconds=hardware_spec.time_step_seconds,
        power_profile=power_profile,
        migration_energy_kwh=hardware_spec.assumed_migration_energy_kwh,
        startup_latency_sec=hardware_spec.assumed_startup_latency_sec,
        shutdown_latency_sec=hardware_spec.assumed_shutdown_latency_sec,
        enforce_startup_latency=hardware_spec.enforce_startup_latency,
        cpu_overcommit_ratio=hardware_spec.cpu_overcommit_ratio,
        random_seed=hardware_spec.random_seed,
    )

    eval_steps: list[int] = window_data["eval_steps"]
    vm_specs: list[dict[str, Any]] = window_data["vm_specs"]
    step_cpu_map: dict[int, dict[str, float]] = window_data["step_cpu_map"]

    # Deterministic identical round-robin initial VM placement across all N active hosts
    host_ids = sorted(sim.cluster.hosts.keys())
    vms: dict[str, VirtualMachine] = {}
    unplaced_vms = 0
    first_step_loads = step_cpu_map.get(eval_steps[0], {})

    for idx, spec in enumerate(vm_specs):
        vm_id = spec["vm_id"]
        init_cpu = first_step_loads.get(vm_id, spec["initial_cpu_util"])
        vm = VirtualMachine(
            vm_id=vm_id,
            requested_cpu=spec["requested_cpu"],
            requested_memory=spec["requested_memory"],
            current_cpu_utilization=init_cpu,
            current_memory_utilization=1.0,  # Provisioned RAM treated as static 100% occupancy
        )
        preferred_host = host_ids[idx % len(host_ids)]
        placed = sim.allocate_vm(vm, target_host_id=preferred_host, reason="initial_round_robin")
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

    # Pre-index forecast provider by step for fast O(1) lookup across validation grid sweeps
    primary_cal_method = "split_conformal"
    if isinstance(optimizer, UncertaintyAnomalyOptimizer):
        if optimizer.config.interval_strategy == "cqr":
            primary_cal_method = "cqr"
        else:
            primary_cal_method = "split_conformal"

    exec_times_ms: list[float] = []
    attempted_placements = 0
    feasible_placements = 0
    constraint_violations = 0

    # Predicted risk vs actual overload & Normal vs Anomaly-period tracking
    predicted_risk_steps = 0
    actual_overload_steps = 0
    predicted_and_actual_steps = 0
    total_host_steps = 0
    cpu_violated_host_steps = 0
    ram_violated_host_steps = 0

    normal_host_steps = 0
    normal_cpu_violated_host_steps = 0
    normal_cpu_overload_mag = 0.0
    anomaly_host_steps = 0
    anomaly_cpu_violated_host_steps = 0
    anomaly_cpu_overload_mag = 0.0

    sla_tracker = SLAMetricsTracker(
        assumptions=pdm_assumptions
        or PDMAssumptions(time_step_seconds=float(hardware_spec.time_step_seconds))
    )

    timeseries: list[dict[str, Any]] = []

    for step_idx in eval_steps:
        # 1. Strictly causal telemetry observed at decision time t = step_idx
        current_loads_t = step_cpu_map.get(step_idx, {})
        observed_t = {vm_id: current_loads_t.get(vm_id, 0.0) for vm_id in vms}
        sim.update_vm_loads(observed_t)

        # 2. Build causal forecast & anomaly context strictly at decision time t = step_idx
        workload_context: dict[str, Any] = {}
        anom_flags_t: dict[str, bool] = {}
        if preindexed_predictions is not None or forecast_provider is not None:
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

        # Adapt Task 7 h=1 forecasts into P50/P90 utilization format for PredictiveEnergyAwareOptimizer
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

        # 3. Compute & apply optimization plan at decision time t
        plan = optimizer.optimize_step(
            cluster=sim.cluster,
            step_index=step_idx,
            vms=vms,
            workload_context=workload_context,
        )
        exec_times_ms.append(float(plan.execution_time_ms))

        step_attempted = int(plan.metadata.get("attempted_placements", len(plan.migrations)))
        step_feasible = int(plan.metadata.get("feasible_placements", len(plan.migrations)))
        attempted_placements += step_attempted
        feasible_placements += step_feasible

        alloc_hist_before = len(sim.allocation_manager.allocation_history)
        optimizer.apply_plan(sim, plan)
        succeeded_migrated_vm_ids = [
            rec.vm_id
            for rec in sim.allocation_manager.allocation_history[alloc_hist_before:]
            if rec.action == "MIGRATE" and rec.success
        ]

        # 4. Verify hard physical & conservation invariants post-plan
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

        # Record predicted risk flag at decision time t before observing t+1
        pred_overloaded_count = int(plan.metadata.get("predicted_overloaded_hosts", 0))
        if pred_overloaded_count == 0:
            pred_overloaded_count = sum(
                1
                for h in sim.cluster.hosts.values()
                if h.state == HostPowerState.ACTIVE and h.get_current_cpu_utilization() > 0.85
            )
        step_predicted_risk = pred_overloaded_count > 0

        # Snapshot which ACTIVE hosts hold any anomaly-flagged VM at decision time t
        host_has_anom_t: dict[str, bool] = {
            h.host_id: any(anom_flags_t.get(vid, False) for vid in h.allocated_vms)
            for h in sim.cluster.hosts.values()
            if h.state == HostPowerState.ACTIVE
        }

        # 5. Execute realized next-step workload over [t, t+1) using actual Azure CPU at t+1
        next_loads = step_cpu_map.get(step_idx + 1, current_loads_t)
        realized_next = {vm_id: next_loads.get(vm_id, 0.0) for vm_id in vms}
        step_metrics = sim.step(vm_load_updates=realized_next)

        # Record realized t+1 SLA & migration degradation metrics (ACTIVE hosts during step only)
        sla_tracker.record_step(
            cluster=sim.cluster,
            vms=vms,
            migrated_vm_ids=succeeded_migrated_vm_ids,
            host_anomaly_flags=host_has_anom_t,
            active_host_ids_for_step=set(host_has_anom_t.keys()),
        )

        # 6. Stratified actual CPU & RAM SLA evaluation (normal vs anomaly-flagged hosts)
        step_actual_overload = step_metrics.cpu_oversubscribed_hosts > 0
        if step_predicted_risk:
            predicted_risk_steps += 1
        if step_actual_overload:
            actual_overload_steps += 1
        if step_predicted_risk and step_actual_overload:
            predicted_and_actual_steps += 1

        for h in sim.cluster.hosts.values():
            if h.host_id not in host_has_anom_t:
                continue
            total_host_steps += 1
            cpu_u = h.get_current_cpu_utilization()
            ram_u = h.get_current_memory_utilization()
            is_cpu_viol = cpu_u > 1.0 + 1e-9
            is_ram_viol = ram_u > 1.0 + 1e-9
            if is_cpu_viol:
                cpu_violated_host_steps += 1
            if is_ram_viol:
                ram_violated_host_steps += 1

            excess = max(0.0, cpu_u - 1.0)
            if host_has_anom_t[h.host_id]:
                anomaly_host_steps += 1
                if is_cpu_viol:
                    anomaly_cpu_violated_host_steps += 1
                    anomaly_cpu_overload_mag += excess
            else:
                normal_host_steps += 1
                if is_cpu_viol:
                    normal_cpu_violated_host_steps += 1
                    normal_cpu_overload_mag += excess

        if record_timeseries:
            timeseries.append(
                {
                    "step_index": int(step_idx),
                    "active_hosts": int(step_metrics.active_hosts),
                    "starting_hosts": int(step_metrics.starting_hosts),
                    "standby_hosts": int(step_metrics.standby_hosts),
                    "instantaneous_power_watts": float(step_metrics.instantaneous_power_watts),
                    "cumulative_energy_kwh": float(step_metrics.cumulative_energy_kwh),
                    "mean_cpu_utilization": round(float(step_metrics.mean_cpu_utilization), 4),
                    "mean_memory_utilization": round(float(step_metrics.mean_memory_utilization), 4),
                    "cpu_oversubscribed_hosts": int(step_metrics.cpu_oversubscribed_hosts),
                    "ram_oversubscribed_hosts": int(step_metrics.ram_oversubscribed_hosts),
                    "cpu_sla_violation_magnitude": float(step_metrics.cpu_sla_violation_magnitude),
                    "migrations_in_step": len(plan.migrations),
                    "transitions_in_step": len(plan.transitions),
                    "anomaly_flagged_vms": int(sum(1 for v in anom_flags_t.values() if v)),
                }
            )

    df_hist = sim.get_metrics_dataframe()
    startups, shutdowns = _count_host_startups_and_shutdowns(sim.cluster)

    total_energy = float(sim.cumulative_energy_kwh)
    running_energy = float(sim.cumulative_running_energy_kwh)
    transition_energy = float(sim.cumulative_transition_energy_kwh)
    migration_energy = float(sim.cumulative_migration_energy_kwh)
    duration_hours = max(1e-9, (len(eval_steps) * hardware_spec.time_step_seconds) / 3600.0)
    avg_running_power_w = (running_energy * 1000.0) / duration_hours
    effective_total_power_w = (total_energy * 1000.0) / duration_hours

    ref_energy = (
        static_reference_energy_kwh if static_reference_energy_kwh is not None else total_energy
    )
    energy_savings_kwh = ref_energy - total_energy
    energy_reduction_pct = (
        ((ref_energy - total_energy) / ref_energy) * 100.0 if ref_energy > 1e-9 else 0.0
    )

    mean_active_hosts = float(df_hist["active_hosts"].mean())
    peak_active_hosts = int(df_hist["active_hosts"].max())
    mean_cpu_util = float(df_hist["mean_cpu_utilization"].mean())
    mean_ram_alloc = float(df_hist["mean_memory_utilization"].mean())
    mean_inst_power_w = float(df_hist["instantaneous_power_watts"].mean())
    cpu_sla_mag_total = float(df_hist["cpu_sla_violation_magnitude"].sum())
    ram_sla_mag_total = float(df_hist["ram_sla_violation_magnitude"].sum())
    migrations_total = int(sim.allocation_manager.successful_migrations)
    transitions_total = int(sim.total_transitions_count)

    # Consistent multi-objective scalarized fitness (using Static run energy as e_ref)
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

    feasible_rate_pct = (
        (feasible_placements / attempted_placements) * 100.0 if attempted_placements > 0 else 100.0
    )
    cpu_sla_rate_pct = (
        (cpu_violated_host_steps / total_host_steps) * 100.0 if total_host_steps > 0 else 0.0
    )

    result: dict[str, Any] = {
        "algorithm_name": optimizer.name,
        # Energy & Power metrics (explicit separation of running vs effective total power)
        "simulated_duration_hours": round(duration_hours, 4),
        "total_energy_kwh": round(total_energy, 6),
        "running_energy_kwh": round(running_energy, 6),
        "transition_energy_kwh": round(transition_energy, 6),
        "migration_energy_kwh": round(migration_energy, 6),
        "average_running_power_watts": round(avg_running_power_w, 2),
        "effective_average_total_power_watts": round(effective_total_power_w, 2),
        "mean_instantaneous_power_watts": round(mean_inst_power_w, 2),
        "energy_savings_kwh": round(energy_savings_kwh, 6),
        "energy_reduction_pct": round(energy_reduction_pct, 3),
        # SLA metrics
        "cpu_sla_violation_count": int(cpu_violated_host_steps),
        "cpu_sla_violation_rate_pct": round(cpu_sla_rate_pct, 4),
        "cpu_overload_magnitude": round(cpu_sla_mag_total, 4),
        "ram_capacity_violations": int(ram_violated_host_steps),
        "ram_overload_magnitude": round(ram_sla_mag_total, 4),
        "total_active_host_steps": int(total_host_steps),
        "predicted_risk_vs_actual": {
            "predicted_risk_steps": int(predicted_risk_steps),
            "actual_overload_steps": int(actual_overload_steps),
            "both_predicted_and_actual_steps": int(predicted_and_actual_steps),
        },
        "normal_vs_anomaly_sla": {
            "normal_host_steps": int(normal_host_steps),
            "normal_cpu_violations": int(normal_cpu_violated_host_steps),
            "normal_cpu_violation_rate_pct": round(
                (normal_cpu_violated_host_steps / normal_host_steps) * 100.0
                if normal_host_steps > 0
                else 0.0,
                4,
            ),
            "normal_cpu_overload_magnitude": round(normal_cpu_overload_mag, 4),
            "anomaly_host_steps": int(anomaly_host_steps),
            "anomaly_cpu_violations": int(anomaly_cpu_violated_host_steps),
            "anomaly_cpu_violation_rate_pct": round(
                (anomaly_cpu_violated_host_steps / anomaly_host_steps) * 100.0
                if anomaly_host_steps > 0
                else 0.0,
                4,
            ),
            "anomaly_cpu_overload_magnitude": round(anomaly_cpu_overload_mag, 4),
        },
        # Consolidation metrics
        "average_active_hosts": round(mean_active_hosts, 3),
        "max_active_hosts": int(peak_active_hosts),
        "average_host_cpu_utilization_pct": round(mean_cpu_util * 100.0, 2),
        "average_host_ram_allocation_pct": round(mean_ram_alloc * 100.0, 2),
        "vm_migration_count": int(migrations_total),
        "host_startup_count": int(startups),
        "host_shutdown_count": int(shutdowns),
        "host_state_transitions": int(transitions_total),
        # Optimization metrics
        "mean_execution_time_ms": round(float(np.mean(exec_times_ms)), 4) if exec_times_ms else 0.0,
        "total_execution_time_ms": round(float(np.sum(exec_times_ms)), 4) if exec_times_ms else 0.0,
        "attempted_placements": int(attempted_placements),
        "feasible_placements": int(feasible_placements),
        "feasible_placement_rate_pct": round(feasible_rate_pct, 2),
        "unplaced_vm_count": int(unplaced_vms),
        "scalarized_fitness": float(fitness),
        "constraint_violations": int(constraint_violations),
        # Standard SLA & PDM metrics (Task 10A.2: measured outcomes vs modeling assumptions)
        "sla_metrics": sla_tracker.compute(total_energy_kwh=total_energy),
    }

    if record_timeseries:
        result["timeseries"] = timeseries

    return result


def tune_algorithms_on_validation(
    val_window_data: dict[str, Any],
    val_forecast_provider: UnifiedForecastProvider,
    cluster_size: int,
    hardware_spec: Phase2HardwareSpec,
    power_profile: ServerPowerProfile,
    nominal_coverage: float = 0.90,
) -> dict[str, Any]:
    """Tune Threshold and Proposed optimizer parameters strictly on Validation (251..307).

    Asserts that every evaluated step lies strictly inside Validation (<= VAL_STEP_MAX)
    so zero Calibration or Test observations can ever leak into parameter selection.
    """
    eval_steps = val_window_data["eval_steps"]
    if max(eval_steps) > VAL_STEP_MAX or min(eval_steps) < VAL_STEP_MIN:
        raise ValueError(
            f"Validation tuning received out-of-bounds steps {min(eval_steps)}..{max(eval_steps)} "
            f"(allowed: {VAL_STEP_MIN}..{VAL_STEP_MAX})."
        )

    val_preidx = preindex_forecast_provider(
        val_forecast_provider, eval_steps=eval_steps, nominal_coverage=nominal_coverage
    )

    static_val = run_single_algorithm_simulation(
        optimizer=StaticAllocationOptimizer(),
        window_data=val_window_data,
        cluster_size=cluster_size,
        hardware_spec=hardware_spec,
        power_profile=power_profile,
        forecast_provider=val_forecast_provider,
        nominal_coverage=nominal_coverage,
        preindexed_predictions=val_preidx,
    )
    val_ref_energy = static_val["total_energy_kwh"]
    val_evaluator = MultiObjectiveEvaluator(
        weights=MultiObjectiveWeights(),
        references=NormalizationReferences(
            e_ref_kwh=max(1e-4, val_ref_energy),
            sla_ref_magnitude=1.0,
            migrations_ref=float(max(50, val_window_data["vm_count"])),
            transitions_ref=float(max(20, 2 * cluster_size)),
        ),
    )

    # 1. Tune Threshold-Based Consolidation on Validation only
    threshold_grid = [
        (u, lo)
        for u in (0.75, 0.80, 0.85)
        for lo in (0.15, 0.25, 0.35, 0.45)
        if lo < u - 0.15
    ]
    threshold_trials: list[dict[str, Any]] = []
    best_thresh_params = {"upper_threshold": 0.80, "lower_threshold": 0.20}
    best_thresh_fitness = float("inf")

    for u_th, l_th in threshold_grid:
        opt = ThresholdConsolidationOptimizer(upper_threshold=u_th, lower_threshold=l_th)
        res = run_single_algorithm_simulation(
            optimizer=opt,
            window_data=val_window_data,
            cluster_size=cluster_size,
            hardware_spec=hardware_spec,
            power_profile=power_profile,
            forecast_provider=val_forecast_provider,
            nominal_coverage=nominal_coverage,
            static_reference_energy_kwh=val_ref_energy,
            evaluator=val_evaluator,
            preindexed_predictions=val_preidx,
        )
        trial = {
            "upper_threshold": u_th,
            "lower_threshold": l_th,
            "scalarized_fitness": res["scalarized_fitness"],
            "total_energy_kwh": res["total_energy_kwh"],
            "energy_reduction_pct": res["energy_reduction_pct"],
            "cpu_sla_violation_count": res["cpu_sla_violation_count"],
            "vm_migration_count": res["vm_migration_count"],
            "average_active_hosts": res["average_active_hosts"],
        }
        threshold_trials.append(trial)
        if res["scalarized_fitness"] < best_thresh_fitness:
            best_thresh_fitness = res["scalarized_fitness"]
            best_thresh_params = {"upper_threshold": u_th, "lower_threshold": l_th}

    # 2. Tune Proposed Optimizer on Validation only (practical, interpretable grid)
    proposed_trials: list[dict[str, Any]] = []
    best_prop_cfg = UncertaintyAnomalyConfig(nominal_coverage=nominal_coverage)
    best_prop_fitness = float("inf")

    for interval_strategy in ("split_conformal", "cqr", "hybrid_anomaly_cqr"):
        for cpu_safety in (0.80, 0.85, 0.90):
            for consol_th in (0.25, 0.40, 0.55):
                for mig_pen in (1.00, 1.50):
                    cfg = UncertaintyAnomalyConfig(
                        use_uncertainty=True,
                        use_anomaly=True,
                        interval_strategy=interval_strategy,
                        nominal_coverage=nominal_coverage,
                        cpu_safety_margin=cpu_safety,
                        consolidation_threshold=consol_th,
                        migration_penalty_factor=mig_pen,
                        migration_energy_kwh=hardware_spec.assumed_migration_energy_kwh,
                    )
                    opt = UncertaintyAnomalyOptimizer(config=cfg, evaluator=val_evaluator)
                    res = run_single_algorithm_simulation(
                        optimizer=opt,
                        window_data=val_window_data,
                        cluster_size=cluster_size,
                        hardware_spec=hardware_spec,
                        power_profile=power_profile,
                        forecast_provider=val_forecast_provider,
                        nominal_coverage=nominal_coverage,
                        static_reference_energy_kwh=val_ref_energy,
                        evaluator=val_evaluator,
                        preindexed_predictions=val_preidx,
                    )
                    proposed_trials.append(
                        {
                            "interval_strategy": interval_strategy,
                            "cpu_safety_margin": cpu_safety,
                            "consolidation_threshold": consol_th,
                            "migration_penalty_factor": mig_pen,
                            "scalarized_fitness": res["scalarized_fitness"],
                            "total_energy_kwh": res["total_energy_kwh"],
                            "energy_reduction_pct": res["energy_reduction_pct"],
                            "cpu_sla_violation_count": res["cpu_sla_violation_count"],
                            "cpu_overload_magnitude": res["cpu_overload_magnitude"],
                            "vm_migration_count": res["vm_migration_count"],
                            "host_state_transitions": res["host_state_transitions"],
                            "average_active_hosts": res["average_active_hosts"],
                        }
                    )
                    if res["scalarized_fitness"] < best_prop_fitness:
                        best_prop_fitness = res["scalarized_fitness"]
                        best_prop_cfg = cfg

    return {
        "validation_steps": [int(min(eval_steps)), int(max(eval_steps))],
        "test_data_accessed": False,
        "static_validation_energy_kwh": val_ref_energy,
        "selected_threshold_params": best_thresh_params,
        "selected_threshold_fitness": best_thresh_fitness,
        "threshold_trials": threshold_trials,
        "selected_proposed_config": best_prop_cfg.to_dict(),
        "selected_proposed_fitness": best_prop_fitness,
        "proposed_trials_count": len(proposed_trials),
        "proposed_trials_top5": sorted(
            proposed_trials, key=lambda x: x["scalarized_fitness"]
        )[:5],
        "proposed_trials": proposed_trials,
    }


def run_validation_sensitivity_analysis(
    base_config: UncertaintyAnomalyConfig,
    val_window_data: dict[str, Any],
    val_forecast_provider: UnifiedForecastProvider,
    cluster_size: int,
    hardware_spec: Phase2HardwareSpec,
    power_profile: ServerPowerProfile,
    static_val_energy_kwh: float,
) -> dict[str, Any]:
    """Perform 5-dimension one-at-a-time sensitivity sweeps strictly on Validation (251..307)."""
    eval_steps = val_window_data["eval_steps"]
    if max(eval_steps) > VAL_STEP_MAX or min(eval_steps) < VAL_STEP_MIN:
        raise ValueError("Sensitivity analysis must run strictly on Validation steps 251..307.")

    base_refs = NormalizationReferences(
        e_ref_kwh=max(1e-4, static_val_energy_kwh),
        sla_ref_magnitude=1.0,
        migrations_ref=float(max(50, val_window_data["vm_count"])),
        transitions_ref=float(max(20, 2 * cluster_size)),
    )

    val_preidx = preindex_forecast_provider(
        val_forecast_provider,
        eval_steps=eval_steps,
        nominal_coverage=base_config.nominal_coverage,
    )

    def _eval_cfg(
        cfg: UncertaintyAnomalyConfig,
        weights: MultiObjectiveWeights | None = None,
    ) -> dict[str, Any]:
        ev = MultiObjectiveEvaluator(
            weights=weights or MultiObjectiveWeights(),
            references=base_refs,
        )
        opt = UncertaintyAnomalyOptimizer(config=cfg, evaluator=ev)
        r = run_single_algorithm_simulation(
            optimizer=opt,
            window_data=val_window_data,
            cluster_size=cluster_size,
            hardware_spec=hardware_spec,
            power_profile=power_profile,
            forecast_provider=val_forecast_provider,
            nominal_coverage=cfg.nominal_coverage,
            static_reference_energy_kwh=static_val_energy_kwh,
            evaluator=ev,
            preindexed_predictions=val_preidx,
        )
        return {
            "total_energy_kwh": r["total_energy_kwh"],
            "energy_reduction_pct": r["energy_reduction_pct"],
            "cpu_sla_violation_count": r["cpu_sla_violation_count"],
            "cpu_overload_magnitude": r["cpu_overload_magnitude"],
            "average_active_hosts": r["average_active_hosts"],
            "vm_migration_count": r["vm_migration_count"],
            "host_state_transitions": r["host_state_transitions"],
            "scalarized_fitness": r["scalarized_fitness"],
        }

    base_dict = base_config.to_dict()
    sweeps: dict[str, list[dict[str, Any]]] = {
        "cpu_safety_margin": [],
        "anomaly_risk_threshold": [],
        "consolidation_threshold": [],
        "migration_penalty_factor": [],
        "energy_vs_sla_tradeoff": [],
    }

    for val in (0.70, 0.75, 0.80, 0.85, 0.90, 0.95):
        cfg = UncertaintyAnomalyConfig(**{**base_dict, "cpu_safety_margin": val})
        sweeps["cpu_safety_margin"].append({"value": val, **_eval_cfg(cfg)})

    for val in (0.20, 0.30, 0.40, 0.50, 0.65, 0.80):
        cfg = UncertaintyAnomalyConfig(**{**base_dict, "anomaly_risk_threshold": val})
        sweeps["anomaly_risk_threshold"].append({"value": val, **_eval_cfg(cfg)})

    for val in (0.15, 0.25, 0.35, 0.45, 0.55, 0.65):
        cfg = UncertaintyAnomalyConfig(**{**base_dict, "consolidation_threshold": val})
        sweeps["consolidation_threshold"].append({"value": val, **_eval_cfg(cfg)})

    for val in (0.50, 1.00, 1.25, 1.50, 2.00, 3.00):
        cfg = UncertaintyAnomalyConfig(**{**base_dict, "migration_penalty_factor": val})
        sweeps["migration_penalty_factor"].append({"value": val, **_eval_cfg(cfg)})

    for w_e, w_s in ((0.60, 0.10), (0.50, 0.20), (0.40, 0.30), (0.30, 0.40), (0.20, 0.50), (0.10, 0.60)):
        w = MultiObjectiveWeights(
            w_energy=w_e, w_sla=w_s, w_migrations=0.10, w_transitions=0.10, w_active_hosts=0.10
        )
        sweeps["energy_vs_sla_tradeoff"].append(
            {"w_energy": w_e, "w_sla": w_s, **_eval_cfg(base_config, weights=w)}
        )

    return {
        "evaluation_split": "validation_only",
        "validation_steps": [int(min(eval_steps)), int(max(eval_steps))],
        "base_config": base_dict,
        "sweeps": sweeps,
    }


def run_test_comparison_and_ablation(
    test_window_data: dict[str, Any],
    test_forecast_provider: UnifiedForecastProvider,
    selected_threshold_params: dict[str, float],
    selected_proposed_config: UncertaintyAnomalyConfig,
    cluster_size: int,
    hardware_spec: Phase2HardwareSpec,
    power_profile: ServerPowerProfile,
    include_predictive_baseline: bool = False,
    pdm_assumptions: PDMAssumptions | None = None,
) -> dict[str, Any]:
    """Execute final untouched Test comparison (5 baselines + 4 ablations + 3 interval strategies)."""
    eval_steps = test_window_data["eval_steps"]
    if min(eval_steps) < TEST_STEP_MIN or max(eval_steps) > TEST_STEP_MAX:
        raise ValueError(
            f"Final test comparison received unexpected steps {min(eval_steps)}..{max(eval_steps)} "
            f"(expected within {TEST_STEP_MIN}..{TEST_STEP_MAX})."
        )

    test_preidx = preindex_forecast_provider(
        test_forecast_provider,
        eval_steps=eval_steps,
        nominal_coverage=selected_proposed_config.nominal_coverage,
    )

    # 1. Static Allocation Baseline (establishes exact e_ref_kwh for fair multi-objective scoring)
    static_res = run_single_algorithm_simulation(
        optimizer=StaticAllocationOptimizer(),
        window_data=test_window_data,
        cluster_size=cluster_size,
        hardware_spec=hardware_spec,
        power_profile=power_profile,
        forecast_provider=test_forecast_provider,
        nominal_coverage=selected_proposed_config.nominal_coverage,
        record_timeseries=True,
        preindexed_predictions=test_preidx,
        pdm_assumptions=pdm_assumptions,
    )
    test_ref_energy = static_res["total_energy_kwh"]
    test_evaluator = MultiObjectiveEvaluator(
        weights=MultiObjectiveWeights(),
        references=NormalizationReferences(
            e_ref_kwh=max(1e-4, test_ref_energy),
            sla_ref_magnitude=1.0,
            migrations_ref=float(max(50, test_window_data["vm_count"])),
            transitions_ref=float(max(20, 2 * cluster_size)),
        ),
    )

    # 2. Remaining 4 competing algorithms under identical test conditions
    competitors: list[tuple[str, BaseOptimizer]] = [
        ("ffd", FFDOptimizer()),
        ("bfd", BFDOptimizer()),
        (
            "threshold",
            ThresholdConsolidationOptimizer(
                upper_threshold=selected_threshold_params["upper_threshold"],
                lower_threshold=selected_threshold_params["lower_threshold"],
            ),
        ),
    ]
    if include_predictive_baseline:
        # Inherits validation-selected headroom, migration penalty, and horizon from Proposed
        # for apples-to-apples comparison (no separate predictive-baseline grid search; zero test tuning).
        pred_opt = PredictiveEnergyAwareOptimizer(
            evaluator=test_evaluator,
            sla_target_headroom=selected_proposed_config.cpu_safety_margin,
            migration_penalty_factor=selected_proposed_config.migration_penalty_factor,
            horizon_hours=selected_proposed_config.horizon_hours,
            migration_energy_kwh=hardware_spec.assumed_migration_energy_kwh,
        )
        pred_opt.name = "Predictive Energy-Aware (Uncalibrated P50/1.2x)"
        competitors.append(("predictive_uncalibrated", pred_opt))
    competitors.append(
        (
            "proposed",
            UncertaintyAnomalyOptimizer(
                config=selected_proposed_config,
                evaluator=test_evaluator,
                name="Proposed (Uncertainty + Anomaly MO)",
            ),
        )
    )

    main_results: dict[str, dict[str, Any]] = {"static": static_res}
    for key, opt in competitors:
        main_results[key] = run_single_algorithm_simulation(
            optimizer=opt,
            window_data=test_window_data,
            cluster_size=cluster_size,
            hardware_spec=hardware_spec,
            power_profile=power_profile,
            forecast_provider=test_forecast_provider,
            nominal_coverage=selected_proposed_config.nominal_coverage,
            static_reference_energy_kwh=test_ref_energy,
            evaluator=test_evaluator,
            record_timeseries=True,
            preindexed_predictions=test_preidx,
            pdm_assumptions=pdm_assumptions,
        )

    # 3. 4-Variant Ablation Study (identical hyperparameters; isolating uncertainty & anomaly)
    base_d = selected_proposed_config.to_dict()
    ablation_specs: list[tuple[str, str, dict[str, Any]]] = [
        (
            "without_both",
            "Without Uncertainty & Anomaly (Point-Forecast MO)",
            {**base_d, "use_uncertainty": False, "use_anomaly": False},
        ),
        (
            "without_anomaly",
            "Without Anomaly (Uncertainty-Only MO)",
            {**base_d, "use_uncertainty": True, "use_anomaly": False},
        ),
        (
            "without_uncertainty",
            "Without Uncertainty (Anomaly-Only MO)",
            {**base_d, "use_uncertainty": False, "use_anomaly": True},
        ),
        (
            "complete_proposed",
            "Complete Proposed (Uncertainty + Anomaly MO)",
            {**base_d, "use_uncertainty": True, "use_anomaly": True},
        ),
    ]

    ablation_results: dict[str, dict[str, Any]] = {}
    for key, label, cfg_dict in ablation_specs:
        cfg = UncertaintyAnomalyConfig(**cfg_dict)
        opt = UncertaintyAnomalyOptimizer(config=cfg, evaluator=test_evaluator, name=label)
        ablation_results[key] = run_single_algorithm_simulation(
            optimizer=opt,
            window_data=test_window_data,
            cluster_size=cluster_size,
            hardware_spec=hardware_spec,
            power_profile=power_profile,
            forecast_provider=test_forecast_provider,
            nominal_coverage=cfg.nominal_coverage,
            static_reference_energy_kwh=test_ref_energy,
            evaluator=test_evaluator,
            record_timeseries=False,
            preindexed_predictions=test_preidx,
            pdm_assumptions=pdm_assumptions,
        )

    # 4. Conformal Interval Strategy Comparison (Split-Conformal vs CQR vs Hybrid)
    interval_strategy_results: dict[str, dict[str, Any]] = {}
    for strat in ("split_conformal", "cqr", "hybrid_anomaly_cqr"):
        cfg = UncertaintyAnomalyConfig(**{**base_d, "interval_strategy": strat})
        opt = UncertaintyAnomalyOptimizer(
            config=cfg,
            evaluator=test_evaluator,
            name=f"Proposed ({strat})",
        )
        interval_strategy_results[strat] = run_single_algorithm_simulation(
            optimizer=opt,
            window_data=test_window_data,
            cluster_size=cluster_size,
            hardware_spec=hardware_spec,
            power_profile=power_profile,
            forecast_provider=test_forecast_provider,
            nominal_coverage=cfg.nominal_coverage,
            static_reference_energy_kwh=test_ref_energy,
            evaluator=test_evaluator,
            record_timeseries=False,
            preindexed_predictions=test_preidx,
            pdm_assumptions=pdm_assumptions,
        )

    return {
        "test_steps": [int(min(eval_steps)), int(max(eval_steps))],
        "step_count": len(eval_steps),
        "simulated_duration_hours": round(
            len(eval_steps) * hardware_spec.time_step_seconds / 3600.0, 2
        ),
        "static_reference_energy_kwh": test_ref_energy,
        "main_comparison": main_results,
        "ablation_study": ablation_results,
        "interval_strategy_comparison": interval_strategy_results,
    }


def load_canonical_r640_profile(specpower_csv: Path | None = None) -> ServerPowerProfile:
    """Load the verified Dell PowerEdge R640 SPECpower profile (CSV row 181)."""
    return get_reference_r640_profile(specpower_csv)
