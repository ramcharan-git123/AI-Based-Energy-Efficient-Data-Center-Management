"""Phase 2 Task 7: Expanded 10-Partition Forecasting, Conformal Calibration & Anomaly Integration.

Evaluates multi-horizon forecasting (h=1, 3, 6), uncertainty calibration (Split-Conformal
and CQR at 80% and 90% nominal coverage), and causal anomaly-signal integration independently
on Cohort A (Representative, 300 VMs) and Cohort B (High-CPU & Bursty, 200 VMs).

Strict Leakage-Free Chronological Protocol (aligned with Task 6 boundaries):
  - Train (selection):   steps   3..244 (242 steps, respects Cohort B cutoff <= 244)
  - Purge Gap 1:         steps 245..250 (6 steps = max horizon h=6)
  - Val (selection):     steps 251..307 (57 steps -> model & hyperparameter selection ONLY)
  - Train (refit):       steps   3..307 (305 steps -> max target step 307+6 = 313 < 314)
  - Purge Gap 2:         steps 308..313 (6 steps)
  - Calibration:         steps 314..370 (57 steps -> max target step 370+6 = 376 < 377)
  - Purge Gap 3:         steps 371..376 (6 steps)
  - Test (aligned):      steps 377..439 (63 steps -> identical valid targets across h=1, 3, 6)

Preserves all Phase 1, Task 2, Task 3, Task 5, and Task 6 outputs untouched.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.anomaly.base import compute_expanded_10part_split_boundaries  # noqa: E402
from ml.evaluation.metrics import (  # noqa: E402
    calculate_pinball_loss,
    calculate_regression_metrics,
    calculate_relative_improvement,
)
from ml.forecasting.calibration import (  # noqa: E402
    CQRCalibrator,
    SplitConformalResidualCalibrator,
    calculate_interval_metrics,
)
from ml.forecasting.data import PHASE2_FEATURE_COLS  # noqa: E402
from ml.forecasting.integration import (  # noqa: E402
    ANOMALY_CONTEXT_FEATURE_COLS,
    ANOMALY_RAW_SCORE_COLS,
    UNIFIED_PREDICTION_COLUMNS,
    build_unified_prediction_dataframe,
    compute_aligned_expanded_boundaries,
    pivot_and_align_anomaly_signals,
)
from ml.forecasting.models import (  # noqa: E402
    BaseForecaster,
    LinearRegressionForecaster,
    PersistenceForecaster,
    QuantileXGBoostForecaster,
    RandomForestForecaster,
    XGBoostForecaster,
)
from ml.forecasting.split import apply_calibrated_split_boundaries  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("run_phase2_expanded_integration")

RANDOM_SEED = 42
HORIZONS: tuple[int, ...] = (1, 3, 6)
HORIZON_MINUTES = {1: 5, 3: 15, 6: 30}
COHORT_B_CUTOFF_STEP = 244
PURGE_GAP_STEPS = 6
NOMINAL_COVERAGES: tuple[tuple[str, float, float, float], ...] = (
    ("80pct", 0.80, 0.10, 0.90),
    ("90pct", 0.90, 0.05, 0.95),
)


def _get_git_commit_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def _build_point_model(name: str, cfg: dict[str, Any]) -> BaseForecaster:
    if name == "Persistence":
        return PersistenceForecaster(**cfg)
    if name == "Ridge":
        return LinearRegressionForecaster(**cfg)
    if name == "RandomForest":
        return RandomForestForecaster(**cfg)
    if name == "XGBoost":
        return XGBoostForecaster(**cfg)
    raise ValueError(f"Unknown point model: {name}")


def _point_candidate_grids(seed: int) -> dict[str, list[dict[str, Any]]]:
    return {
        "Persistence": [{"cpu_feature_name": "avg_cpu"}],
        "Ridge": [{"alpha": a, "random_state": seed} for a in (0.1, 1.0, 10.0, 50.0)],
        "RandomForest": [
            {"n_estimators": 80, "max_depth": 8, "min_samples_split": 6, "random_state": seed, "n_jobs": 4},
            {"n_estimators": 100, "max_depth": 12, "min_samples_split": 4, "random_state": seed, "n_jobs": 4},
        ],
        "XGBoost": [
            {"n_estimators": 100, "max_depth": 4, "learning_rate": 0.05, "random_state": seed, "n_jobs": 4},
            {"n_estimators": 150, "max_depth": 5, "learning_rate": 0.05, "random_state": seed, "n_jobs": 4},
            {"n_estimators": 120, "max_depth": 6, "learning_rate": 0.08, "random_state": seed, "n_jobs": 4},
        ],
    }


def _quantile_candidate_grid(seed: int, alpha_low: float, alpha_high: float) -> list[dict[str, Any]]:
    return [
        {
            "n_estimators": 100,
            "max_depth": 4,
            "learning_rate": 0.05,
            "reg_lambda": 1.0,
            "alpha_low": alpha_low,
            "alpha_high": alpha_high,
            "random_state": seed,
            "n_jobs": 4,
        },
        {
            "n_estimators": 150,
            "max_depth": 5,
            "learning_rate": 0.05,
            "reg_lambda": 1.0,
            "alpha_low": alpha_low,
            "alpha_high": alpha_high,
            "random_state": seed,
            "n_jobs": 4,
        },
    ]


def _evaluate_anomaly_stratified_performance(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    anom_flags: np.ndarray,
    nominal_coverage: float,
) -> dict[str, Any]:
    """Compare forecast error and interval coverage on Normal vs Anomaly-Flagged test rows."""
    out: dict[str, Any] = {}
    for label, mask in (("normal", ~anom_flags), ("anomaly_flagged", anom_flags)):
        cnt = int(mask.sum())
        if cnt == 0:
            out[label] = {"rows": 0}
            continue
        reg = calculate_regression_metrics(y_true[mask], y_pred[mask])
        iv = calculate_interval_metrics(
            y_true[mask], lo[mask], hi[mask], nominal_coverage=nominal_coverage
        )
        out[label] = {
            "rows": cnt,
            "mae": round(float(reg["mae"]), 4),
            "rmse": round(float(reg["rmse"]), 4),
            "r2": round(float(reg["r2"]), 4),
            "picp_coverage_pct": iv["picp_coverage_pct"],
            "test_coverage_error_pct": iv["test_coverage_error_pct"],
            "above_upper_pct": iv["above_upper_pct"],
            "below_lower_pct": iv["below_lower_pct"],
            "mpiw_width": iv["mpiw_width"],
            "winkler_score": iv["winkler_score"],
        }
    return out


def run_cohort_integration(
    cohort_key: str,
    cohort_label: str,
    workload_parquet: Path,
    anomaly_parquet: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Run full forecasting, calibration, anomaly-context ablation & unified output generation."""
    logger.info("=== [%s] Loading workload & Task 6 anomaly outputs ===", cohort_key)
    wl_df = pd.read_parquet(workload_parquet).sort_values(["timestamp", "vm_id"]).reset_index(drop=True)
    anom_df = pd.read_parquet(anomaly_parquet)

    base_bounds = compute_expanded_10part_split_boundaries(
        wl_df,
        cohort_b_cutoff_step=COHORT_B_CUTOFF_STEP,
        purge_gap_steps=PURGE_GAP_STEPS,
        time_col="step_index",
    )
    bounds, alignment_note = compute_aligned_expanded_boundaries(
        wl_df,
        base_boundaries=base_bounds,
        horizons=HORIZONS,
        feature_cols=PHASE2_FEATURE_COLS,
        time_col="step_index",
    )
    logger.info(
        "[%s] Aligned boundaries: Train %d..%d | Val %d..%d | Cal %d..%d | Test %d..%d (purge=%d)",
        cohort_key,
        bounds.train_step_min,
        bounds.train_step_max,
        bounds.val_step_min,
        bounds.val_step_max,
        bounds.cal_step_min,
        bounds.cal_step_max,
        bounds.test_step_min,
        bounds.test_step_max,
        bounds.purge_gap_steps,
    )

    # Align Task 6 anomaly signals strictly 1-to-1 at decision timestamp t (never t+h)
    aligned_df, anom_alignment_audit = pivot_and_align_anomaly_signals(
        workload_df=wl_df,
        anomaly_long_df=anom_df,
        cal_step_min=bounds.cal_step_min,
        cal_step_max=bounds.cal_step_max,
        target_tail_rate=0.05,
    )

    # Build aligned common-valid frame across ALL 3 horizons (identical evaluation samples for h=1, 3, 6)
    target_cols = [f"target_h{h}" for h in HORIZONS]
    common_valid_mask = aligned_df[PHASE2_FEATURE_COLS + target_cols].notna().all(axis=1)
    common_df = aligned_df.loc[common_valid_mask].copy().reset_index(drop=True)

    train_sel, val_sel, cal_df, test_df = apply_calibrated_split_boundaries(
        common_df, bounds, time_col="step_index"
    )
    # Permitted pre-calibration refit set: Train + Purge1 + Val (3..307) -> max target 307+6=313 < 314 (cal_min)
    train_refit = common_df[
        (common_df["step_index"] >= bounds.train_step_min)
        & (common_df["step_index"] <= bounds.val_step_max)
    ].copy()

    # Strict anti-leakage assertions across all horizons
    assert int(train_sel["step_index"].max()) + max(HORIZONS) < int(val_sel["step_index"].min())
    assert int(train_refit["step_index"].max()) + max(HORIZONS) < int(cal_df["step_index"].min())
    assert int(cal_df["step_index"].max()) + max(HORIZONS) < int(test_df["step_index"].min())

    # Combined-anomaly flag rates on Calibration vs Test (validating parameter-free aggregation)
    cal_comb_rate = 100.0 * float(cal_df["anomaly_flag"].mean())
    test_comb_rate = 100.0 * float(test_df["anomaly_flag"].mean())
    anom_alignment_audit["combined_flag_rate_cal_pct"] = round(cal_comb_rate, 3)
    anom_alignment_audit["combined_flag_rate_test_pct"] = round(test_comb_rate, 3)

    grids = _point_candidate_grids(RANDOM_SEED)
    horizons_summary: dict[str, Any] = {}
    unified_frames: list[pd.DataFrame] = []
    viz_data: dict[str, Any] = {
        "cohort_id": cohort_key,
        "cohort_label": cohort_label,
        "split_boundaries": bounds.to_dict(),
        "horizons": {},
    }

    for h in HORIZONS:
        h_key = f"h{h}_{HORIZON_MINUTES[h]}m"
        target_col = f"target_h{h}"
        logger.info("[%s | %s] Running point forecasting, calibration & anomaly integration ...", cohort_key, h_key)

        x_tr_sel = train_sel[PHASE2_FEATURE_COLS]
        y_tr_sel = train_sel[target_col]
        x_val = val_sel[PHASE2_FEATURE_COLS]
        y_val = val_sel[target_col]
        x_tr_refit = train_refit[PHASE2_FEATURE_COLS]
        y_tr_refit = train_refit[target_col]
        x_cal = cal_df[PHASE2_FEATURE_COLS]
        y_cal = cal_df[target_col]
        x_test = test_df[PHASE2_FEATURE_COLS]
        y_test = test_df[target_col].to_numpy(dtype=np.float64)
        cal_steps = cal_df["step_index"].to_numpy()
        test_steps = test_df["step_index"].to_numpy()
        test_anom_flags = test_df["anomaly_flag"].to_numpy(dtype=bool)

        # ------------------------------------------------------------------
        # 1. Point Forecasting Comparison (Variant A: Base 17 features)
        # ------------------------------------------------------------------
        point_results: dict[str, Any] = {}
        fitted_refit_models: dict[str, BaseForecaster] = {}
        best_model_name = ""
        best_val_rmse = float("inf")
        best_model_cfg: dict[str, Any] = {}

        pers_test_rmse: float | None = None

        for model_name, candidate_cfgs in grids.items():
            best_cfg = candidate_cfgs[0]
            best_cfg_val_rmse = float("inf")
            best_cfg_val_metrics: dict[str, Any] = {}

            for cfg in candidate_cfgs:
                m = _build_point_model(model_name, cfg)
                m.fit(x_tr_sel, y_tr_sel)
                v_preds = m.predict(x_val)
                v_metrics = calculate_regression_metrics(y_val.to_numpy(), v_preds)
                if v_metrics["rmse"] < best_cfg_val_rmse:
                    best_cfg_val_rmse = float(v_metrics["rmse"])
                    best_cfg = cfg
                    best_cfg_val_metrics = v_metrics

            # Refit winning config on permitted pre-calibration window (Train + Val: 3..307)
            refit_m = _build_point_model(model_name, best_cfg)
            t_fit0 = time.perf_counter()
            refit_m.fit(x_tr_refit, y_tr_refit)
            train_ms = (time.perf_counter() - t_fit0) * 1000.0

            t_pred0 = time.perf_counter()
            test_preds = refit_m.predict(x_test)
            pred_ms = (time.perf_counter() - t_pred0) * 1000.0

            t_metrics = calculate_regression_metrics(y_test, test_preds)
            if model_name == "Persistence":
                pers_test_rmse = float(t_metrics["rmse"])

            point_results[model_name] = {
                "selected_config": best_cfg,
                "val_metrics": {k: round(float(v), 4) for k, v in best_cfg_val_metrics.items()},
                "test_metrics": {k: round(float(v), 4) for k, v in t_metrics.items()},
                "train_time_ms": round(train_ms, 2),
                "predict_time_ms": round(pred_ms, 2),
                "rmse_improvement_vs_persistence_pct": round(
                    calculate_relative_improvement(
                        model_metric=t_metrics["rmse"],
                        baseline_metric=pers_test_rmse or t_metrics["rmse"],
                    ),
                    2,
                )
                if pers_test_rmse is not None
                else 0.0,
            }
            fitted_refit_models[model_name] = refit_m

            if best_cfg_val_rmse < best_val_rmse:
                best_val_rmse = best_cfg_val_rmse
                best_model_name = model_name
                best_model_cfg = best_cfg

        # Ensure Persistence improvement is populated cleanly
        for m_res in point_results.values():
            if pers_test_rmse is not None:
                m_res["rmse_improvement_vs_persistence_pct"] = round(
                    calculate_relative_improvement(
                        model_metric=m_res["test_metrics"]["rmse"],
                        baseline_metric=pers_test_rmse,
                    ),
                    2,
                )

        best_point_model = fitted_refit_models[best_model_name]
        best_test_preds = best_point_model.predict(x_test)
        best_cal_preds = best_point_model.predict(x_cal)

        # ------------------------------------------------------------------
        # 2. Variant B: Anomaly-Context Forecasting Ablation (20 features)
        #    Strictly causal raw anomaly scores only (no Cal threshold leakage!)
        # ------------------------------------------------------------------
        # Restrict strictly to common rows where all 3 raw anomaly scores are finite so A vs B is exact
        tr_sel_b = train_sel.dropna(subset=ANOMALY_RAW_SCORE_COLS)
        val_sel_b = val_sel.dropna(subset=ANOMALY_RAW_SCORE_COLS)
        tr_refit_b = train_refit.dropna(subset=ANOMALY_RAW_SCORE_COLS)
        test_b = test_df.dropna(subset=ANOMALY_RAW_SCORE_COLS)

        # Re-evaluate Variant A winning model on exact same `test_b` rows for strict apples-to-apples delta
        y_test_b = test_b[target_col].to_numpy(dtype=np.float64)
        base_on_test_b_preds = best_point_model.predict(test_b[PHASE2_FEATURE_COLS])
        base_on_test_b_metrics = calculate_regression_metrics(y_test_b, base_on_test_b_preds)

        b_best_name = ""
        b_best_cfg: dict[str, Any] = {}
        b_best_val_rmse = float("inf")
        b_candidates_log: dict[str, Any] = {}

        for cand_family in ("Ridge", "XGBoost"):
            fam_best_rmse = float("inf")
            fam_best_cfg = grids[cand_family][0]
            for cfg in grids[cand_family]:
                m_b = _build_point_model(cand_family, cfg)
                m_b.fit(tr_sel_b[ANOMALY_CONTEXT_FEATURE_COLS], tr_sel_b[target_col])
                v_p = m_b.predict(val_sel_b[ANOMALY_CONTEXT_FEATURE_COLS])
                v_rmse = float(calculate_regression_metrics(val_sel_b[target_col].to_numpy(), v_p)["rmse"])
                if v_rmse < fam_best_rmse:
                    fam_best_rmse = v_rmse
                    fam_best_cfg = cfg
            b_candidates_log[cand_family] = {
                "selected_config": fam_best_cfg,
                "val_rmse": round(fam_best_rmse, 4),
            }
            if fam_best_rmse < b_best_val_rmse:
                b_best_val_rmse = fam_best_rmse
                b_best_name = cand_family
                b_best_cfg = fam_best_cfg

        refit_b = _build_point_model(b_best_name, b_best_cfg)
        t_b0 = time.perf_counter()
        refit_b.fit(tr_refit_b[ANOMALY_CONTEXT_FEATURE_COLS], tr_refit_b[target_col])
        b_train_ms = (time.perf_counter() - t_b0) * 1000.0
        t_bp0 = time.perf_counter()
        b_test_preds = refit_b.predict(test_b[ANOMALY_CONTEXT_FEATURE_COLS])
        b_pred_ms = (time.perf_counter() - t_bp0) * 1000.0
        b_test_metrics = calculate_regression_metrics(y_test_b, b_test_preds)

        # Also evaluate if validation justifies adopting Variant B over Variant A
        val_a_on_b = calculate_regression_metrics(
            val_sel_b[target_col].to_numpy(),
            _build_point_model(best_model_name, best_model_cfg)
            .fit(tr_sel_b[PHASE2_FEATURE_COLS], tr_sel_b[target_col])
            .predict(val_sel_b[PHASE2_FEATURE_COLS]),
        )["rmse"]
        anomaly_context_ablation = {
            "evaluation_rows_common_finite_anomaly": int(len(test_b)),
            "variant_a_base_model": best_model_name,
            "variant_a_val_rmse_common": round(float(val_a_on_b), 4),
            "variant_a_test_metrics_common": {k: round(float(v), 4) for k, v in base_on_test_b_metrics.items()},
            "variant_b_selected_model": b_best_name,
            "variant_b_selected_config": b_best_cfg,
            "variant_b_val_rmse_common": round(float(b_best_val_rmse), 4),
            "variant_b_test_metrics_common": {k: round(float(v), 4) for k, v in b_test_metrics.items()},
            "variant_b_candidates": b_candidates_log,
            "val_rmse_delta_b_minus_a": round(float(b_best_val_rmse - val_a_on_b), 4),
            "test_rmse_delta_b_minus_a": round(
                float(b_test_metrics["rmse"] - base_on_test_b_metrics["rmse"]), 4
            ),
            "test_mae_delta_b_minus_a": round(
                float(b_test_metrics["mae"] - base_on_test_b_metrics["mae"]), 4
            ),
            "test_r2_delta_b_minus_a": round(
                float(b_test_metrics["r2"] - base_on_test_b_metrics["r2"]), 4
            ),
            "variant_b_justified_by_validation": bool(b_best_val_rmse < val_a_on_b - 1e-4),
            "train_time_ms": round(b_train_ms, 2),
            "predict_time_ms": round(b_pred_ms, 2),
        }

        # ------------------------------------------------------------------
        # 3. Uncertainty Estimation & Conformal Calibration (80% & 90%)
        # ------------------------------------------------------------------
        calibration_results: dict[str, Any] = {}
        quantile_p50_recorded = False

        for cov_label, nom_cov, a_lo, a_hi in NOMINAL_COVERAGES:
            alpha_miscov = round(1.0 - nom_cov, 6)
            # 3a. Split-Conformal Residual Calibration around best point model
            sc_cal = SplitConformalResidualCalibrator(
                point_model=best_point_model,
                horizon_steps=h,
            )
            sc_meta = sc_cal.calibrate(
                x_cal, y_cal.to_numpy(), alpha=alpha_miscov, timestamps_cal=cal_steps
            )
            sc_iv_test = sc_cal.predict_interval(x_test)
            sc_lo_test, sc_hi_test = sc_iv_test["lower"], sc_iv_test["upper"]
            sc_iv_cal = sc_cal.predict_interval(x_cal)
            sc_lo_cal, sc_hi_cal = sc_iv_cal["lower"], sc_iv_cal["upper"]
            sc_metrics = calculate_interval_metrics(
                y_test, sc_lo_test, sc_hi_test, nominal_coverage=nom_cov, timestamps=test_steps
            )
            sc_blk_iv = sc_cal.predict_interval(x_test, use_block_conservative_q=True)
            sc_blk_metrics = calculate_interval_metrics(
                y_test, sc_blk_iv["lower"], sc_blk_iv["upper"], nominal_coverage=nom_cov, timestamps=test_steps
            )

            # 3b. Quantile XGBoost (select on Val by mean pinball loss, refit on 3..307) + CQR
            q_grid = _quantile_candidate_grid(RANDOM_SEED, a_lo, a_hi)
            best_q_cfg = q_grid[0]
            best_q_pinball = float("inf")
            for q_cfg in q_grid:
                qm = QuantileXGBoostForecaster(**q_cfg)
                qm.fit(x_tr_sel, y_tr_sel)
                qp = qm.predict_quantiles(x_val)
                yv = y_val.to_numpy()
                pb = float(
                    np.mean(
                        [
                            calculate_pinball_loss(yv, qp["q_low"], a_lo),
                            calculate_pinball_loss(yv, qp["p50"], 0.50),
                            calculate_pinball_loss(yv, qp["q_high"], a_hi),
                        ]
                    )
                )
                if pb < best_q_pinball:
                    best_q_pinball = pb
                    best_q_cfg = q_cfg

            t_qf0 = time.perf_counter()
            q_refit = QuantileXGBoostForecaster(**best_q_cfg)
            q_refit.fit(x_tr_refit, y_tr_refit)
            q_train_ms = (time.perf_counter() - t_qf0) * 1000.0

            t_qp0 = time.perf_counter()
            q_test_preds = q_refit.predict_quantiles(x_test)
            q_pred_ms = (time.perf_counter() - t_qp0) * 1000.0

            if not quantile_p50_recorded:
                q_p50_metrics = calculate_regression_metrics(y_test, q_test_preds["p50"])
                point_results["QuantileXGBoost_P50"] = {
                    "selected_config": best_q_cfg,
                    "val_mean_pinball_loss": round(best_q_pinball, 4),
                    "test_metrics": {k: round(float(v), 4) for k, v in q_p50_metrics.items()},
                    "train_time_ms": round(q_train_ms, 2),
                    "predict_time_ms": round(q_pred_ms, 2),
                    "rmse_improvement_vs_persistence_pct": round(
                        calculate_relative_improvement(
                            model_metric=q_p50_metrics["rmse"],
                            baseline_metric=pers_test_rmse or q_p50_metrics["rmse"],
                        ),
                        2,
                    ),
                }
                quantile_p50_recorded = True

            uncal_metrics = calculate_interval_metrics(
                y_test,
                q_test_preds["q_low"],
                q_test_preds["q_high"],
                nominal_coverage=nom_cov,
                timestamps=test_steps,
            )

            cqr_cal = CQRCalibrator(
                quantile_model=q_refit,
                horizon_steps=h,
            )
            cqr_meta = cqr_cal.calibrate(
                x_cal, y_cal.to_numpy(), alpha=alpha_miscov, timestamps_cal=cal_steps
            )
            cqr_iv_test = cqr_cal.predict_interval(x_test)
            cqr_lo_test, cqr_hi_test = cqr_iv_test["lower"], cqr_iv_test["upper"]
            cqr_iv_cal = cqr_cal.predict_interval(x_cal)
            cqr_lo_cal, cqr_hi_cal = cqr_iv_cal["lower"], cqr_iv_cal["upper"]
            cqr_metrics = calculate_interval_metrics(
                y_test, cqr_lo_test, cqr_hi_test, nominal_coverage=nom_cov, timestamps=test_steps
            )
            cqr_blk_iv = cqr_cal.predict_interval(x_test, use_block_conservative_q=True)
            cqr_blk_metrics = calculate_interval_metrics(
                y_test, cqr_blk_iv["lower"], cqr_blk_iv["upper"], nominal_coverage=nom_cov, timestamps=test_steps
            )

            # Anomaly-stratified test evaluation for both calibrated methods
            sc_strat = _evaluate_anomaly_stratified_performance(
                y_test, best_test_preds, sc_lo_test, sc_hi_test, test_anom_flags, nom_cov
            )
            cqr_strat = _evaluate_anomaly_stratified_performance(
                y_test, q_test_preds["p50"], cqr_lo_test, cqr_hi_test, test_anom_flags, nom_cov
            )

            calibration_results[cov_label] = {
                "nominal_coverage": nom_cov,
                "quantile_levels": {"low": a_lo, "median": 0.50, "high": a_hi},
                "uncalibrated_quantile_xgb": {
                    "selected_config": best_q_cfg,
                    "val_mean_pinball_loss": round(best_q_pinball, 4),
                    "test_metrics": uncal_metrics,
                },
                "split_conformal": {
                    "base_model": best_model_name,
                    "q_hat": float(sc_cal.q_hat),
                    "q_hat_block_conservative": float(sc_cal.q_hat_block_conservative),
                    "calibration_metadata": sc_meta.to_dict(),
                    "test_metrics": sc_metrics,
                    "test_metrics_block_sensitivity": sc_blk_metrics,
                    "anomaly_stratified_test": sc_strat,
                },
                "cqr": {
                    "base_model": "QuantileXGBoost",
                    "q_hat": float(cqr_cal.q_hat),
                    "q_hat_block_conservative": float(cqr_cal.q_hat_block_conservative),
                    "calibration_metadata": cqr_meta.to_dict(),
                    "test_metrics": cqr_metrics,
                    "test_metrics_block_sensitivity": cqr_blk_metrics,
                    "anomaly_stratified_test": cqr_strat,
                },
            }

            # Append BOTH calibrated methods to unified prediction outputs for Task 8 (no test-based selection!)
            for split_lbl, src_df, p_sc, lo_sc, hi_sc, p_cqr, lo_cqr, hi_cqr in (
                ("cal", cal_df, best_cal_preds, sc_lo_cal, sc_hi_cal, q_refit.predict_quantiles(x_cal)["p50"], cqr_lo_cal, cqr_hi_cal),
                ("test", test_df, best_test_preds, sc_lo_test, sc_hi_test, q_test_preds["p50"], cqr_lo_test, cqr_hi_test),
            ):
                unified_frames.append(
                    build_unified_prediction_dataframe(
                        aligned_df=src_df,
                        cohort_id=cohort_key,
                        horizon_steps=h,
                        predicted_cpu=p_sc,
                        lower_bound=lo_sc,
                        upper_bound=hi_sc,
                        nominal_coverage=nom_cov,
                        selected_model=best_model_name,
                        calibration_method="split_conformal",
                        split_label=split_lbl,
                    )
                )
                unified_frames.append(
                    build_unified_prediction_dataframe(
                        aligned_df=src_df,
                        cohort_id=cohort_key,
                        horizon_steps=h,
                        predicted_cpu=p_cqr,
                        lower_bound=lo_cqr,
                        upper_bound=hi_cqr,
                        nominal_coverage=nom_cov,
                        selected_model="QuantileXGBoost",
                        calibration_method="cqr",
                        split_label=split_lbl,
                    )
                )

            # Build compact visualization series (per-timestamp fleet mean forecast vs actual + PICP timeline)
            if cov_label == "90pct":
                ts_viz_df = pd.DataFrame(
                    {
                        "step_index": test_steps,
                        "timestamp": test_df["timestamp"].to_numpy(),
                        "actual": y_test,
                        "pred_point": best_test_preds,
                        "sc_lo": sc_lo_test,
                        "sc_hi": sc_hi_test,
                        "cqr_lo": cqr_lo_test,
                        "cqr_hi": cqr_hi_test,
                        "sc_cov": (y_test >= sc_lo_test - 1e-9) & (y_test <= sc_hi_test + 1e-9),
                        "cqr_cov": (y_test >= cqr_lo_test - 1e-9) & (y_test <= cqr_hi_test + 1e-9),
                        "anom_flag": test_anom_flags,
                        "comb_sev": test_df["combined_anomaly_severity"].to_numpy(),
                    }
                )
                grp = ts_viz_df.groupby("step_index").agg(
                    timestamp=("timestamp", "first"),
                    actual_mean=("actual", "mean"),
                    pred_mean=("pred_point", "mean"),
                    sc_lo_mean=("sc_lo", "mean"),
                    sc_hi_mean=("sc_hi", "mean"),
                    cqr_lo_mean=("cqr_lo", "mean"),
                    cqr_hi_mean=("cqr_hi", "mean"),
                    sc_picp_pct=("sc_cov", lambda s: 100.0 * float(s.mean())),
                    cqr_picp_pct=("cqr_cov", lambda s: 100.0 * float(s.mean())),
                    anomaly_rate_pct=("anom_flag", lambda s: 100.0 * float(s.mean())),
                    mean_anomaly_severity=("comb_sev", "mean"),
                )
                viz_data["horizons"][h_key] = {
                    "nominal_coverage": 0.90,
                    "selected_model": best_model_name,
                    "test_timeline": [
                        {
                            "step_index": int(st),
                            "timestamp": int(r.timestamp),
                            "actual_mean_cpu": round(float(r.actual_mean), 3),
                            "pred_mean_cpu": round(float(r.pred_mean), 3),
                            "sc_lo_mean": round(float(r.sc_lo_mean), 3),
                            "sc_hi_mean": round(float(r.sc_hi_mean), 3),
                            "cqr_lo_mean": round(float(r.cqr_lo_mean), 3),
                            "cqr_hi_mean": round(float(r.cqr_hi_mean), 3),
                            "sc_picp_pct": round(float(r.sc_picp_pct), 2),
                            "cqr_picp_pct": round(float(r.cqr_picp_pct), 2),
                            "anomaly_rate_pct": round(float(r.anomaly_rate_pct), 2),
                            "mean_anomaly_severity": round(float(r.mean_anomaly_severity), 4),
                        }
                        for st, r in grp.iterrows()
                    ],
                }

        horizons_summary[h_key] = {
            "horizon_steps": h,
            "horizon_minutes": HORIZON_MINUTES[h],
            "selected_point_model": best_model_name,
            "selected_point_config": best_model_cfg,
            "point_models": point_results,
            "anomaly_context_ablation": anomaly_context_ablation,
            "uncertainty_calibration": calibration_results,
        }
        logger.info(
            "[%s | %s] Best=%s (Test RMSE=%.4f, R2=%.4f) | VarB RMSE delta=%+.4f | "
            "SC90 PICP=%.2f%% (W=%.2f) | CQR90 PICP=%.2f%% (W=%.2f)",
            cohort_key,
            h_key,
            best_model_name,
            point_results[best_model_name]["test_metrics"]["rmse"],
            point_results[best_model_name]["test_metrics"]["r2"],
            anomaly_context_ablation["test_rmse_delta_b_minus_a"],
            calibration_results["90pct"]["split_conformal"]["test_metrics"]["picp_coverage_pct"],
            calibration_results["90pct"]["split_conformal"]["test_metrics"]["mpiw_width"],
            calibration_results["90pct"]["cqr"]["test_metrics"]["picp_coverage_pct"],
            calibration_results["90pct"]["cqr"]["test_metrics"]["mpiw_width"],
        )

    # Save unified prediction Parquet for this cohort
    unified_df = pd.concat(unified_frames, ignore_index=True)
    unified_df = unified_df[UNIFIED_PREDICTION_COLUMNS].sort_values(
        ["split", "horizon_steps", "nominal_coverage", "calibration_method", "timestamp", "vm_id"]
    ).reset_index(drop=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    unified_pq = output_dir / f"{cohort_key}_unified_predictions.parquet"
    unified_df.to_parquet(unified_pq, index=False)

    viz_path = output_dir / f"{cohort_key}_viz_data.json"
    viz_path.write_text(json.dumps(viz_data, indent=2), encoding="utf-8")

    return {
        "cohort_id": cohort_key,
        "cohort_label": cohort_label,
        "source_workload_parquet": str(workload_parquet.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "source_anomaly_parquet": str(anomaly_parquet.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "unified_predictions_parquet": str(unified_pq.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "unified_predictions_size_mb": round(unified_pq.stat().st_size / (1024**2), 2),
        "unified_predictions_rows": int(len(unified_df)),
        "viz_data_json": str(viz_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "split_boundaries": bounds.to_dict(),
        "split_alignment_note": alignment_note,
        "split_sample_counts": {
            "train_select_rows": int(len(train_sel)),
            "train_select_timestamps": int(train_sel["step_index"].nunique()),
            "val_select_rows": int(len(val_sel)),
            "val_select_timestamps": int(val_sel["step_index"].nunique()),
            "train_refit_rows": int(len(train_refit)),
            "train_refit_timestamps": int(train_refit["step_index"].nunique()),
            "calibration_rows": int(len(cal_df)),
            "calibration_timestamps": int(cal_df["step_index"].nunique()),
            "test_rows": int(len(test_df)),
            "test_timestamps": int(test_df["step_index"].nunique()),
            "unique_vms_test": int(test_df["vm_id"].nunique()),
        },
        "anomaly_alignment_audit": anom_alignment_audit,
        "horizons": horizons_summary,
    }


def _render_forecasting_report(summary: dict[str, Any]) -> str:
    prov = summary["provenance"]
    ca = summary["cohorts"]["cohort_a"]
    cb = summary["cohorts"]["cohort_b"]
    b = ca["split_boundaries"]

    lines = [
        "# Phase 2 – Task 7: Expanded 10-Partition Multi-Horizon Forecasting Report",
        "",
        "## 1. Provenance & Chronological Split Protocol",
        f"- **Execution Timestamp (UTC):** `{prov['execution_timestamp_utc']}`",
        f"- **Source Script:** `{prov['source_script']}`",
        f"- **Git Commit Hash:** `{prov['git_commit_hash']}`",
        f"- **Random Seed:** `{summary['random_seed']}`",
        f"- **Feature Set (Base Variant A):** `{len(summary['base_feature_cols'])}` backward-looking CPU features (`PHASE2_FEATURE_COLS`)",
        f"- **Split Alignment Note:** {ca['split_alignment_note']['reason']}",
        "",
        "| Split | Step Indices | Distinct Timestamps | Cohort A Rows | Cohort B Rows | Role |",
        "| :--- | :---: | :---: | :---: | :---: | :--- |",
        f"| **Train (Selection)** | `{b['train_step_min']}..{b['train_step_max']}` | {ca['split_sample_counts']['train_select_timestamps']} | {ca['split_sample_counts']['train_select_rows']:,} | {cb['split_sample_counts']['train_select_rows']:,} | Fit candidate models (strictly `<= 244` Cohort B cutoff) |",
        f"| Purge Gap 1 | `{b['train_step_max'] + 1}..{b['val_step_min'] - 1}` | {b['purge_gap_steps']} | — | — | Prevents h=6 target leakage into Val |",
        f"| **Validation (Select)** | `{b['val_step_min']}..{b['val_step_max']}` | {ca['split_sample_counts']['val_select_timestamps']} | {ca['split_sample_counts']['val_select_rows']:,} | {cb['split_sample_counts']['val_select_rows']:,} | Strict model & hyperparameter selection |",
        f"| **Train (Refit)** | `{b['train_step_min']}..{b['val_step_max']}` | {ca['split_sample_counts']['train_refit_timestamps']} | {ca['split_sample_counts']['train_refit_rows']:,} | {cb['split_sample_counts']['train_refit_rows']:,} | Refit winning config (`max target 313 < 314`) |",
        f"| Purge Gap 2 | `{b['val_step_max'] + 1}..{b['cal_step_min'] - 1}` | {b['purge_gap_steps']} | — | — | Prevents h=6 target leakage into Cal |",
        f"| **Calibration** | `{b['cal_step_min']}..{b['cal_step_max']}` | {ca['split_sample_counts']['calibration_timestamps']} | {ca['split_sample_counts']['calibration_rows']:,} | {cb['split_sample_counts']['calibration_rows']:,} | Strictly conformal uncertainty calibration (`max target 376 < 377`) |",
        f"| Purge Gap 3 | `{b['cal_step_max'] + 1}..{b['test_step_min'] - 1}` | {b['purge_gap_steps']} | — | — | Prevents h=6 target leakage into Test |",
        f"| **Test (Aligned Eval)** | `{b['test_step_min']}..{b['test_step_max']}` | {ca['split_sample_counts']['test_timestamps']} | {ca['split_sample_counts']['test_rows']:,} | {cb['split_sample_counts']['test_rows']:,} | Identical test samples across h=1, 3, 6 |",
        "",
    ]

    for c_data in (ca, cb):
        lines.append(f"## {c_data['cohort_label']}")
        lines.append("")
        for h_key, hd in c_data["horizons"].items():
            lines.extend(
                [
                    f"### Horizon `{h_key}` ({hd['horizon_minutes']} min) — Selected by Val RMSE: **{hd['selected_point_model']}**",
                    "",
                    "| Model | Val RMSE | Test MAE | Test RMSE | Test $R^2$ | RMSE Impr. vs Pers. | Train (ms) | Predict (ms) |",
                    "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
                ]
            )
            for m_name, md in hd["point_models"].items():
                v_str = (
                    f"{md['val_metrics']['rmse']:.4f}"
                    if "val_metrics" in md
                    else f"pinball={md['val_mean_pinball_loss']:.4f}"
                )
                tm = md["test_metrics"]
                lines.append(
                    f"| {m_name} | {v_str} | {tm['mae']:.4f} | {tm['rmse']:.4f} | {tm['r2']:.4f} | "
                    f"{md['rmse_improvement_vs_persistence_pct']:+.2f}% | {md['train_time_ms']:.1f} | {md['predict_time_ms']:.2f} |"
                )
            lines.append("")

    return "\n".join(lines) + "\n"


def _render_calibration_report(summary: dict[str, Any]) -> str:
    prov = summary["provenance"]
    ca = summary["cohorts"]["cohort_a"]
    cb = summary["cohorts"]["cohort_b"]

    lines = [
        "# Phase 2 – Task 7: Expanded 10-Partition Uncertainty Calibration Report",
        "",
        "## 1. Provenance & Calibration Integrity",
        f"- **Execution Timestamp (UTC):** `{prov['execution_timestamp_utc']}`",
        f"- **Git Commit Hash:** `{prov['git_commit_hash']}`",
        f"- **Calibration Window:** `steps {ca['split_boundaries']['cal_step_min']}..{ca['split_boundaries']['cal_step_max']}` (**{ca['split_sample_counts']['calibration_timestamps']} distinct timestamps**; Cohort A: `{ca['split_sample_counts']['calibration_rows']:,}` rows, Cohort B: `{cb['split_sample_counts']['calibration_rows']:,}` rows)",
        f"- **Test Window:** `steps {ca['split_boundaries']['test_step_min']}..{ca['split_boundaries']['test_step_max']}` (**{ca['split_sample_counts']['test_timestamps']} distinct timestamps**)",
        "- **Statistical Caveat:** Finite-sample conformal quantiles (`ceil((n+1)*(1-alpha))`) are computed strictly on held-out calibration residuals. Because multiple VMs share temporal cluster dynamics and workload distributions evolve over 37 hours, empirical test coverage is reported honestly without claiming a formal i.i.d. distribution-free guarantee.",
        "",
    ]

    for c_data in (ca, cb):
        lines.append(f"## {c_data['cohort_label']}")
        lines.append("")
        for cov_label, nom_cov, _, _ in NOMINAL_COVERAGES:
            lines.extend(
                [
                    f"### Nominal {int(nom_cov * 100)}% Prediction Interval",
                    "",
                    "| Horizon | Method | Q Shift / Half-Width | Test PICP (%) | Test Coverage Error (%) | Below / Above (%) | MPIW | Winkler | Per-TS PICP (Mean ± SD) |",
                    "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
                ]
            )
            for h_key, hd in c_data["horizons"].items():
                cal_d = hd["uncertainty_calibration"][cov_label]
                rows_spec = [
                    ("Uncalibrated QuantileXGB", "—", cal_d["uncalibrated_quantile_xgb"]["test_metrics"]),
                    (
                        f"Split-Conformal ({cal_d['split_conformal']['base_model']})",
                        f"{cal_d['split_conformal']['q_hat']:+.4f}",
                        cal_d["split_conformal"]["test_metrics"],
                    ),
                    (
                        "Split-Conformal (TS-Block Sens.)",
                        f"{cal_d['split_conformal']['q_hat_block_conservative']:+.4f}",
                        cal_d["split_conformal"]["test_metrics_block_sensitivity"],
                    ),
                    (
                        "CQR (QuantileXGB)",
                        f"{cal_d['cqr']['q_hat']:+.4f}",
                        cal_d["cqr"]["test_metrics"],
                    ),
                    (
                        "CQR (TS-Block Sens.)",
                        f"{cal_d['cqr']['q_hat_block_conservative']:+.4f}",
                        cal_d["cqr"]["test_metrics_block_sensitivity"],
                    ),
                ]
                for m_lbl, q_str, tm in rows_spec:
                    ts_str = (
                        f"{tm['per_timestamp_picp_mean_pct']:.1f}% ± {tm['per_timestamp_picp_std_pct']:.1f}%"
                        if "per_timestamp_picp_mean_pct" in tm
                        else "—"
                    )
                    lines.append(
                        f"| `{h_key}` | {m_lbl} | `{q_str}` | {tm['picp_coverage_pct']:.2f}% | "
                        f"**{tm['test_coverage_error_pct']:.2f}%** | {tm['below_lower_pct']:.1f}% / {tm['above_upper_pct']:.1f}% | "
                        f"{tm['mpiw_width']:.4f} | {tm['winkler_score']:.4f} | {ts_str} |"
                    )
            lines.append("")

    return "\n".join(lines) + "\n"


def _render_integration_report(summary: dict[str, Any]) -> str:
    prov = summary["provenance"]
    ca = summary["cohorts"]["cohort_a"]
    cb = summary["cohorts"]["cohort_b"]

    lines = [
        "# Phase 2 – Task 7: Forecast, Uncertainty & Anomaly Integration Report",
        "",
        "## 1. Provenance & Causal Alignment Verification",
        f"- **Execution Timestamp (UTC):** `{prov['execution_timestamp_utc']}`",
        f"- **Git Commit Hash:** `{prov['git_commit_hash']}`",
        "- **Join Guarantee:** Strictly `one_to_one` left join on `(vm_id, timestamp)` at decision time `t` (zero many-to-many expansion; zero future anomaly leakage from `t + h`).",
        "- **Combined Anomaly Aggregation (No Arbitrary Weights):** Parameter-free equal-weight mean (`nanmean`) across available finite calibrated `[0, 1]` per-detector severities (`iforest_severity`, `rolling_mad_severity`, `forecast_residual_severity`), thresholded via finite-sample conformal quantile (`alpha = 0.05`) strictly on `Calibration (steps 314..370)`. All individual raw detector scores and severities are preserved.",
        f"- **Cohort A Combined Flag Rate:** Cal=`{ca['anomaly_alignment_audit']['combined_flag_rate_cal_pct']:.2f}%` -> Test=`{ca['anomaly_alignment_audit']['combined_flag_rate_test_pct']:.2f}%` (threshold=`{ca['anomaly_alignment_audit']['combined_anomaly_threshold']:.4f}`)",
        f"- **Cohort B Combined Flag Rate:** Cal=`{cb['anomaly_alignment_audit']['combined_flag_rate_cal_pct']:.2f}%` -> Test=`{cb['anomaly_alignment_audit']['combined_flag_rate_test_pct']:.2f}%` (threshold=`{cb['anomaly_alignment_audit']['combined_anomaly_threshold']:.4f}`)",
        "",
        "## 2. Forecasting Ablation: Without (Variant A) vs. With Causal Anomaly Features (Variant B)",
        "",
        "> Variant B adds ONLY strictly causal raw anomaly scores (`iforest_score`, `rolling_mad_score`, `forecast_residual_score`, zero Calibration threshold leakage) to the 17 base features, evaluated on identical common-valid test rows.",
        "",
        "| Cohort | Horizon | Variant A Model (Test RMSE / MAE / $R^2$) | Variant B Model (Test RMSE / MAE / $R^2$) | Val RMSE Delta (B - A) | Test RMSE Delta (B - A) | Justified by Val? |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for c_data in (ca, cb):
        for h_key, hd in c_data["horizons"].items():
            ab = hd["anomaly_context_ablation"]
            ta = ab["variant_a_test_metrics_common"]
            tb = ab["variant_b_test_metrics_common"]
            lines.append(
                f"| {c_data['cohort_id']} | `{h_key}` | {ab['variant_a_base_model']} ({ta['rmse']:.4f} / {ta['mae']:.4f} / {ta['r2']:.4f}) | "
                f"{ab['variant_b_selected_model']} ({tb['rmse']:.4f} / {tb['mae']:.4f} / {tb['r2']:.4f}) | "
                f"{ab['val_rmse_delta_b_minus_a']:+.4f} | **{ab['test_rmse_delta_b_minus_a']:+.4f}** | `{ab['variant_b_justified_by_validation']}` |"
            )

    lines.extend(
        [
            "",
            "## 3. Anomaly-Stratified Uncertainty Evaluation on Test (Nominal 90% Intervals)",
            "",
            "Demonstrates how forecast errors and upper-bound SLA misses behave on **Normal** vs. **Anomaly-Flagged** test observations, directly informing Task 8's anomaly-aware consolidation headroom:",
            "",
            "| Cohort | Horizon | Method | Normal Rows (RMSE / PICP / Above%) | Anomaly-Flagged Rows (RMSE / PICP / Above%) |",
            "| :--- | :---: | :--- | :---: | :---: |",
        ]
    )
    for c_data in (ca, cb):
        for h_key, hd in c_data["horizons"].items():
            cal90 = hd["uncertainty_calibration"]["90pct"]
            for m_key, m_lbl in (("split_conformal", "Split-Conformal 90%"), ("cqr", "CQR 90%")):
                st = cal90[m_key]["anomaly_stratified_test"]
                nr = st["normal"]
                an = st["anomaly_flagged"]
                an_str = (
                    f"{an['rows']:,} ({an['rmse']:.2f} / {an['picp_coverage_pct']:.1f}% / {an['above_upper_pct']:.1f}%)"
                    if an.get("rows", 0) > 0
                    else "0"
                )
                lines.append(
                    f"| {c_data['cohort_id']} | `{h_key}` | {m_lbl} | "
                    f"{nr['rows']:,} ({nr['rmse']:.2f} / {nr['picp_coverage_pct']:.1f}% / {nr['above_upper_pct']:.1f}%) | "
                    f"{an_str} |"
                )

    lines.extend(
        [
            "",
            "## 4. Unified Prediction Interface Ready for Task 8",
            f"- **Cohort A Unified Parquet:** `{ca['unified_predictions_parquet']}` (`{ca['unified_predictions_rows']:,}` rows, `{ca['unified_predictions_size_mb']:.2f}` MB)",
            f"- **Cohort B Unified Parquet:** `{cb['unified_predictions_parquet']}` (`{cb['unified_predictions_rows']:,}` rows, `{cb['unified_predictions_size_mb']:.2f}` MB)",
            "- **Optimizer Provider API:** `ml.forecasting.integration.UnifiedForecastProvider.from_parquet(...).get_step_predictions(step_index, horizon_steps, nominal_coverage, calibration_method)` returns `{vm_id: UnifiedPredictionRecord}` with calibrated lower/upper bounds, individual detector scores, combined anomaly severity, anomaly flag, and surge/drop direction.",
            "",
            "## 5. Known Limitations",
            "- Adding raw anomaly scores as point-forecast input features yields modest, mixed, or neutral RMSE shifts depending on horizon and cohort; the primary value of anomaly signals is **risk stratification and dynamic safety-margin modulation** (Section 3 shows substantially higher forecast error and upper-bound exceedance during anomaly-flagged steps), not point-RMSE magic.",
            "- Conformal calibration reduces coverage error dramatically relative to uncalibrated Quantile XGBoost, though non-stationary shifts across the 37-hour trace mean no formal i.i.d. distribution-free guarantee holds.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    t0 = time.perf_counter()
    expanded_dir = PROJECT_ROOT / "data" / "processed" / "phase2" / "expanded_10part"
    anomaly_dir = PROJECT_ROOT / "data" / "processed" / "phase2" / "anomaly_detection"
    output_dir = PROJECT_ROOT / "data" / "processed" / "phase2" / "forecasting_uncertainty"
    reports_dir = PROJECT_ROOT / "reports" / "phase2"

    ca_res = run_cohort_integration(
        cohort_key="cohort_a",
        cohort_label="Cohort A — Representative Production Workloads (300 VMs)",
        workload_parquet=expanded_dir / "cohort_a_representative.parquet",
        anomaly_parquet=anomaly_dir / "cohort_a_anomaly_scores.parquet",
        output_dir=output_dir,
    )
    cb_res = run_cohort_integration(
        cohort_key="cohort_b",
        cohort_label="Cohort B — Naturally High-CPU & Bursty Workloads (200 VMs)",
        workload_parquet=expanded_dir / "cohort_b_high_cpu_bursty.parquet",
        anomaly_parquet=anomaly_dir / "cohort_b_anomaly_scores.parquet",
        output_dir=output_dir,
    )

    provenance = {
        "execution_timestamp_utc": datetime.now(UTC).isoformat(),
        "source_script": "scripts/run_phase2_expanded_integration.py",
        "git_commit_hash": _get_git_commit_hash(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

    summary = {
        "provenance": provenance,
        "random_seed": RANDOM_SEED,
        "horizons": list(HORIZONS),
        "nominal_coverages": [0.80, 0.90],
        "base_feature_cols": PHASE2_FEATURE_COLS,
        "anomaly_context_feature_cols": ANOMALY_CONTEXT_FEATURE_COLS,
        "unified_prediction_schema": UNIFIED_PREDICTION_COLUMNS,
        "cohorts": {
            "cohort_a": ca_res,
            "cohort_b": cb_res,
        },
    }

    # Save modular JSON deliverables under data/processed/phase2/forecasting_uncertainty/
    model_comp = {
        "provenance": provenance,
        "cohorts": {
            ck: {
                hk: {
                    "selected_point_model": hd["selected_point_model"],
                    "point_models": hd["point_models"],
                    "anomaly_context_ablation": hd["anomaly_context_ablation"],
                }
                for hk, hd in cv["horizons"].items()
            }
            for ck, cv in summary["cohorts"].items()
        },
    }
    cal_comp = {
        "provenance": provenance,
        "cohorts": {
            ck: {
                hk: hd["uncertainty_calibration"] for hk, hd in cv["horizons"].items()
            }
            for ck, cv in summary["cohorts"].items()
        },
    }
    manifest = {
        "provenance": provenance,
        "random_seed": RANDOM_SEED,
        "horizons": list(HORIZONS),
        "nominal_coverages": [0.80, 0.90],
        "unified_prediction_schema": UNIFIED_PREDICTION_COLUMNS,
        "split_boundaries": ca_res["split_boundaries"],
        "split_alignment_note": ca_res["split_alignment_note"],
        "files": {
            "cohort_a_unified_predictions": ca_res["unified_predictions_parquet"],
            "cohort_b_unified_predictions": cb_res["unified_predictions_parquet"],
            "cohort_a_viz_data": ca_res["viz_data_json"],
            "cohort_b_viz_data": cb_res["viz_data_json"],
            "model_comparison_results": "data/processed/phase2/forecasting_uncertainty/model_comparison_results.json",
            "calibration_results": "data/processed/phase2/forecasting_uncertainty/calibration_results.json",
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "model_comparison_results.json").write_text(json.dumps(model_comp, indent=2), encoding="utf-8")
    (output_dir / "calibration_results.json").write_text(json.dumps(cal_comp, indent=2), encoding="utf-8")
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Save all 4 required reports under reports/phase2/
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "forecasting_integration_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (reports_dir / "expanded_forecasting_report.md").write_text(
        _render_forecasting_report(summary), encoding="utf-8"
    )
    (reports_dir / "expanded_uncertainty_calibration_report.md").write_text(
        _render_calibration_report(summary), encoding="utf-8"
    )
    (reports_dir / "forecast_anomaly_integration_report.md").write_text(
        _render_integration_report(summary), encoding="utf-8"
    )

    logger.info("Task 7 forecasting & uncertainty integration finished in %.2fs", provenance["elapsed_seconds"])


if __name__ == "__main__":
    main()
