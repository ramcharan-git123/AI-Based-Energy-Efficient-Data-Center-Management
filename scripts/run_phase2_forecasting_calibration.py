"""Phase 2 Task 3: Forecasting Upgrade & Leakage-Safe Conformal Uncertainty Calibration.

Evaluates point forecasting models (Persistence, Ridge, Random Forest, XGBoost) and
compares uncalibrated Quantile XGBoost against Split-Conformal Residual Intervals and
Conformalized Quantile Regression (CQR) at 80% and 90% nominal coverage levels across
horizons h=1 (5m), h=3 (15m), and h=6 (30m).

Strict Leakage-Free Chronological Protocol (on Phase 2 3-partition Azure 2019 dataset):
- Train (selection):    steps   3..65  (63 steps)
- Purge Gap 1:          steps  66..71  ( 6 steps = max horizon)
- Val (selection):      steps  72..84  (13 steps) -> hyperparameter & model selection ONLY
- Train (refit):        steps   3..84  (82 steps) -> refit winning config ONLY after selection
- Purge Gap 2:          steps  85..90  ( 6 steps = max horizon)
- Calibration:          steps  91..103 (13 steps) -> conformal calibration ONLY (unseen by selection/fit)
- Purge Gap 3:          steps 104..109 ( 6 steps = max horizon)
- Test (untouched):     steps 110..127 (18 steps, 3,213 rows — identical to Task 2)

Preserves all Phase 1 and Task 2 reports and model artifacts untouched.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.evaluation.metrics import (  # noqa: E402
    calculate_pinball_loss,
    calculate_regression_metrics,
    calculate_relative_improvement,
)
from ml.forecasting.calibration import (  # noqa: E402
    CalibratedForecasterBundle,
    CQRCalibrator,
    SplitConformalResidualCalibrator,
    calculate_interval_metrics,
)
from ml.forecasting.data import PHASE2_FEATURE_COLS  # noqa: E402
from ml.forecasting.models import (  # noqa: E402
    BaseForecaster,
    LinearRegressionForecaster,
    PersistenceForecaster,
    QuantileXGBoostForecaster,
    RandomForestForecaster,
    XGBoostForecaster,
)
from ml.forecasting.split import (  # noqa: E402
    apply_calibrated_split_boundaries,
    compute_calibrated_split_boundaries,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("run_phase2_forecasting_calibration")

RANDOM_SEED = 42
HORIZONS = (1, 3, 6)
HORIZON_MINUTES = {1: 5, 3: 15, 6: 30}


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
        "Ridge": [
            {"alpha": a, "random_state": seed} for a in (0.01, 0.1, 1.0, 10.0, 50.0, 100.0)
        ],
        "RandomForest": [
            {"n_estimators": 100, "max_depth": 8, "min_samples_split": 4, "random_state": seed},
            {"n_estimators": 100, "max_depth": 12, "min_samples_split": 4, "random_state": seed},
            {"n_estimators": 150, "max_depth": 10, "min_samples_split": 6, "random_state": seed},
            {"n_estimators": 150, "max_depth": 14, "min_samples_split": 4, "random_state": seed},
        ],
        "XGBoost": [
            {"n_estimators": 100, "max_depth": 4, "learning_rate": 0.05, "random_state": seed},
            {"n_estimators": 150, "max_depth": 4, "learning_rate": 0.05, "random_state": seed},
            {"n_estimators": 150, "max_depth": 5, "learning_rate": 0.05, "random_state": seed},
            {"n_estimators": 100, "max_depth": 6, "learning_rate": 0.08, "random_state": seed},
            {"n_estimators": 200, "max_depth": 3, "learning_rate": 0.05, "random_state": seed},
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
        },
        {
            "n_estimators": 100,
            "max_depth": 6,
            "learning_rate": 0.08,
            "reg_lambda": 1.0,
            "alpha_low": alpha_low,
            "alpha_high": alpha_high,
            "random_state": seed,
        },
        {
            "n_estimators": 150,
            "max_depth": 5,
            "learning_rate": 0.05,
            "reg_lambda": 1.0,
            "alpha_low": alpha_low,
            "alpha_high": alpha_high,
            "random_state": seed,
        },
        {
            "n_estimators": 150,
            "max_depth": 4,
            "learning_rate": 0.08,
            "reg_lambda": 0.5,
            "alpha_low": alpha_low,
            "alpha_high": alpha_high,
            "random_state": seed,
        },
    ]


def _check_optional_dependencies_and_sequence_feasibility(clean_df: pd.DataFrame) -> dict[str, Any]:
    per_vm_steps = clean_df.groupby("vm_id")["step_index"].count()
    n_clean_steps = int(clean_df["step_index"].nunique())
    return {
        "optional_packages": {
            "lightgbm_installed": importlib.util.find_spec("lightgbm") is not None,
            "torch_installed": importlib.util.find_spec("torch") is not None,
            "tensorflow_installed": importlib.util.find_spec("tensorflow") is not None,
        },
        "lightgbm_status": (
            "Evaluated"
            if importlib.util.find_spec("lightgbm") is not None
            else "Not installed in project .venv or requirements.txt; skipped to avoid unverified external dependency changes."
        ),
        "lstm_gru_feasibility": {
            "feasible": False,
            "total_clean_timestamps": n_clean_steps,
            "unique_vms_in_clean_set": int(clean_df["vm_id"].nunique()),
            "vms_with_complete_unbroken_timeline": int((per_vm_steps == n_clean_steps).sum()),
            "trace_duration_hours": 11.08,
            "rationale": (
                "PyTorch/TensorFlow are not installed, and more fundamentally the 3-of-195 locally "
                "available Azure 2019 partitions span only 11.08 hours (125 usable 5-minute steps, "
                "<1 diurnal cycle; only 27/197 VMs have unbroken timelines; 63 training steps before "
                "val/cal/test purge gaps and 18 test steps). Sequence models with a 12-24 step "
                "lookback window would have ~45-55 highly autocorrelated training timestamps and "
                "cannot support a scientifically valid deep-learning comparison."
            ),
        },
    }


def _generate_markdown_report(summary: dict[str, Any], out_path: Path) -> None:
    meta = summary["metadata"]
    prov = meta["provenance"]
    bounds = meta["split_boundaries"]
    counts = meta["split_sample_counts"]

    lines: list[str] = [
        "# Phase 2 — Task 3: Forecasting Upgrade & Uncertainty Calibration Report",
        "",
        "## 1. Provenance & Experimental Configuration",
        f"- **Execution Timestamp (UTC):** `{prov['execution_timestamp_utc']}`",
        f"- **Source Script:** `{prov['source_script']}`",
        f"- **Git Commit Hash:** `{prov['git_commit_hash']}`",
        f"- **Random Seed:** `{prov['random_seed']}`",
        f"- **Dataset:** `{meta['dataset_provenance']['dataset']}` ({meta['dataset_provenance']['partition_coverage_note']})",
        f"- **Partitions Used:** {', '.join(f'`{p}`' for p in meta['dataset_provenance']['partitions_used'])}",
        f"- **Feature Set:** `{meta['feature_count']}` leakage-safe features (`PHASE2_FEATURE_COLS`, omitting `hour_sin`/`hour_cos`)",
        f"- **LightGBM Status:** {meta['feasibility_assessment']['lightgbm_status']}",
        f"- **LSTM/GRU Feasibility:** `False` — {meta['feasibility_assessment']['lstm_gru_feasibility']['rationale']}",
        "",
        "## 2. Purged 4-Way Chronological Split Boundaries (`purge_gap_steps = 6`)",
        "",
        "| Split | Step Indices | Distinct Timestamps | VM-Level Rows | Role |",
        "| :--- | :---: | :---: | :---: | :--- |",
        f"| Train (Selection) | `{bounds['train_step_min']}..{bounds['train_step_max']}` | {counts['train_select_timestamps']} | {counts['train_select_rows']} | Candidate fitting during hyperparameter search |",
        f"| Purge Gap 1 | `{bounds['train_step_max'] + 1}..{bounds['val_step_min'] - 1}` | {bounds['purge_gap_steps']} | — | Eliminates target leakage into validation |",
        f"| Validation (Model Selection) | `{bounds['val_step_min']}..{bounds['val_step_max']}` | {counts['val_select_timestamps']} | {counts['val_select_rows']} | Strictly model & hyperparameter selection |",
        f"| Train (Refit) | `{bounds['train_refit_step_min']}..{bounds['train_refit_step_max']}` | {counts['train_refit_timestamps']} | {counts['train_refit_rows']} | Refit winning configuration after selection |",
        f"| Purge Gap 2 | `{bounds['val_step_max'] + 1}..{bounds['cal_step_min'] - 1}` | {bounds['purge_gap_steps']} | — | Eliminates target leakage into calibration |",
        f"| Calibration | `{bounds['cal_step_min']}..{bounds['cal_step_max']}` | {counts['cal_timestamps']} | {counts['cal_rows']} | Strictly conformal calibration (unseen by fit & selection) |",
        f"| Purge Gap 3 | `{bounds['cal_step_max'] + 1}..{bounds['test_step_min'] - 1}` | {bounds['purge_gap_steps']} | — | Eliminates target leakage into test |",
        f"| **Test (Untouched Final Eval)** | **`{bounds['test_step_min']}..{bounds['test_step_max']}`** | **{counts['test_timestamps']}** | **{counts['test_rows']}** | **Identical to Task 2; evaluated once** |",
        "",
        "## 3. Point Forecasting Results on Test Set (`steps 110..127`)",
        "",
    ]

    for h_key, h_data in summary["horizons"].items():
        lines.append(
            f"### Horizon `{h_key}` ({h_data['lead_time_minutes']} min) — Selected Best Point Model (by Val RMSE): **{h_data['selected_point_model']}**"
        )
        lines.append("")
        lines.append(
            "| Model | Val RMSE (Select) | Test MAE | Test RMSE | Test $R^2$ | RMSE Impr% vs Pers. | Train (ms) | Predict (ms) |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for m_name, m_res in h_data["point_models"].items():
            tmet = m_res["test_metrics"]
            lines.append(
                f"| {m_name} | {m_res['val_select_metrics']['rmse']:.4f} | "
                f"{tmet['mae']:.4f} | {tmet['rmse']:.4f} | {tmet['r2']:.4f} | "
                f"{m_res['relative_improvements']['rmse_reduction_pct']:+.2f}% | "
                f"{m_res['refit_train_time_ms']:.2f} | {m_res['test_predict_time_ms']:.2f} |"
            )
        lines.append("")

    lines.append("## 4. Uncertainty Calibration Comparison on Test Set (`steps 110..127`)")
    lines.append("")
    lines.append(
        "Calibration used **2,452 VM-level observations** spanning **13 distinct calibration timestamps** "
        "(multiple VMs per timestamp are temporally dependent, NOT 2,452 independent time points)."
    )
    lines.append("")

    for level_key, nom_pct in [("nominal_80", 80.0), ("nominal_90", 90.0)]:
        lines.append(f"### Nominal {int(nom_pct)}% Prediction Interval")
        lines.append("")
        lines.append(
            "| Horizon | Method | Q Shift / Half-Width | Test PICP (%) | Test Coverage Error (%) | Below / Above (%) | MPIW | Winkler | Per-TS PICP (Mean ± SD) |"
        )
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for h_key, h_data in summary["horizons"].items():
            u_block = h_data["uncertainty"][level_key]
            for label, key in [
                ("Uncalibrated QuantileXGBoost", "uncalibrated_quantile_xgboost"),
                (f"Split-Conformal ({h_data['selected_point_model']})", "split_conformal_residual"),
                ("Split-Conformal (TS-Block Sensitivity)", "split_conformal_timestamp_block_sensitivity"),
                ("CQR (QuantileXGBoost)", "cqr"),
                ("CQR (TS-Block Sensitivity)", "cqr_timestamp_block_sensitivity"),
            ]:
                entry = u_block[key]
                tm = entry["test_metrics"]
                q_val = entry.get("quantile_correction")
                q_str = f"{q_val:+.4f}" if q_val is not None else "—"
                lines.append(
                    f"| `{h_key}` | {label} | `{q_str}` | {tm['picp_coverage_pct']:.2f}% | "
                    f"**{tm['test_coverage_error_pct']:.2f}%** | "
                    f"{tm['below_lower_pct']:.1f}% / {tm['above_upper_pct']:.1f}% | "
                    f"{tm['mpiw_width']:.4f} | {tm['winkler_score']:.4f} | "
                    f"{tm['per_timestamp_picp_mean_pct']:.1f}% ± {tm['per_timestamp_picp_std_pct']:.1f}% |"
                )
        lines.append("")

    lines.extend(
        [
            "## 5. Known Limitations",
            "- Only 3 of 195 Azure 2019 CPU partitions are locally available (`11.08 hours`), yielding 13 calibration timestamps and 18 test timestamps.",
            "- Multiple VM observations at the same timestamp share cross-VM cluster shocks and temporal autocorrelation; split-conformal and CQR provide empirical calibration diagnostics here rather than formal i.i.d. exchangeability guarantees.",
            "- Timestamp-block sensitivity quantiles quantify cross-timestamp dispersion across `T=13` blocks and are more conservative than pooled VM-level quantiles.",
        ]
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    t_start = time.time()
    exec_ts = datetime.now(UTC).isoformat()
    git_hash = _get_git_commit_hash()

    dataset_path = PROJECT_ROOT / "data" / "processed" / "phase2" / "azure_2019_3part_dataset.parquet"
    manifest_path = PROJECT_ROOT / "data" / "processed" / "phase2" / "azure_2019_3part_manifest.json"
    if not dataset_path.exists() or not manifest_path.exists():
        raise FileNotFoundError(
            "Phase 2 3-partition dataset not found. Run scripts/run_phase2_integrity_baselines.py first."
        )

    df_raw = pd.read_parquet(dataset_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    all_targets = [f"target_h{h}" for h in HORIZONS]
    req_cols = list(PHASE2_FEATURE_COLS) + all_targets + ["step_index", "vm_id"]
    clean_df = df_raw[req_cols].dropna().sort_values(["step_index", "vm_id"]).reset_index(drop=True)

    feasibility = _check_optional_dependencies_and_sequence_feasibility(clean_df)

    # 4-way purged split keeping test (110..127) identical to Task 2
    boundaries = compute_calibrated_split_boundaries(
        clean_df,
        horizons=HORIZONS,
        feature_cols=PHASE2_FEATURE_COLS,
        val_steps=13,
        cal_steps=13,
    )
    train_sel_df, val_sel_df, cal_df, test_df = apply_calibrated_split_boundaries(
        clean_df, boundaries, time_col="step_index"
    )
    train_refit_df = clean_df[
        (clean_df["step_index"] >= boundaries.train_step_min)
        & (clean_df["step_index"] <= boundaries.val_step_max)
    ].copy()

    # Strict anti-leakage assertions
    assert int(train_sel_df["step_index"].max()) + boundaries.purge_gap_steps < int(val_sel_df["step_index"].min())
    assert int(train_refit_df["step_index"].max()) + boundaries.purge_gap_steps < int(cal_df["step_index"].min())
    assert int(cal_df["step_index"].max()) + boundaries.purge_gap_steps < int(test_df["step_index"].min())
    assert int(test_df["step_index"].min()) == 110 and int(test_df["step_index"].max()) == 127

    out_reports_dir = PROJECT_ROOT / "reports" / "phase2"
    out_models_dir = PROJECT_ROOT / "artifacts" / "models" / "phase2" / "forecasting_calibrated"
    out_reports_dir.mkdir(parents=True, exist_ok=True)
    out_models_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "metadata": {
            "provenance": {
                "execution_timestamp_utc": exec_ts,
                "source_script": "scripts/run_phase2_forecasting_calibration.py",
                "git_commit_hash": git_hash,
                "random_seed": RANDOM_SEED,
            },
            "dataset_provenance": {
                "dataset": manifest["dataset"],
                "partition_coverage_note": manifest["partition_coverage_note"],
                "partitions_used": manifest["partitions_used"],
                "vmtable_source": manifest["vmtable_source"],
                "total_raw_rows_scanned": manifest["total_raw_rows_scanned"],
                "extracted_rows": manifest["extracted_rows"],
                "unique_vms_extracted": manifest["unique_vms_extracted"],
                "duration_hours": manifest["duration_hours"],
                "sampling_method": manifest["sampling_method"],
            },
            "feature_count": len(PHASE2_FEATURE_COLS),
            "features": list(PHASE2_FEATURE_COLS),
            "horizons": list(HORIZONS),
            "split_boundaries": boundaries.to_dict(),
            "split_sample_counts": {
                "train_select_rows": int(len(train_sel_df)),
                "train_select_timestamps": int(train_sel_df["step_index"].nunique()),
                "val_select_rows": int(len(val_sel_df)),
                "val_select_timestamps": int(val_sel_df["step_index"].nunique()),
                "train_refit_rows": int(len(train_refit_df)),
                "train_refit_timestamps": int(train_refit_df["step_index"].nunique()),
                "cal_rows": int(len(cal_df)),
                "cal_timestamps": int(cal_df["step_index"].nunique()),
                "cal_unique_vms": int(cal_df["vm_id"].nunique()),
                "test_rows": int(len(test_df)),
                "test_timestamps": int(test_df["step_index"].nunique()),
                "test_unique_vms": int(test_df["vm_id"].nunique()),
            },
            "feasibility_assessment": feasibility,
            "known_limitations": [
                "3 of 195 Azure 2019 CPU partitions (~11.08h) yield 13 calibration timestamps and 18 test timestamps.",
                "Multiple VMs at identical timestamps are temporally dependent; conformal coverage is evaluated empirically alongside timestamp-block dependence sensitivity rather than claiming an i.i.d. guarantee.",
                "LightGBM, PyTorch, and TensorFlow are not installed in the project environment.",
            ],
        },
        "horizons": {},
    }

    point_grids = _point_candidate_grids(RANDOM_SEED)
    X_tr_sel = train_sel_df[PHASE2_FEATURE_COLS]
    X_val_sel = val_sel_df[PHASE2_FEATURE_COLS]
    X_tr_refit = train_refit_df[PHASE2_FEATURE_COLS]
    X_cal = cal_df[PHASE2_FEATURE_COLS]
    X_test = test_df[PHASE2_FEATURE_COLS]
    ts_cal = cal_df["step_index"].to_numpy()
    ts_test = test_df["step_index"].to_numpy()

    for h in HORIZONS:
        lead_min = HORIZON_MINUTES[h]
        h_key = f"h{h}_{lead_min}m"
        target_col = f"target_h{h}"
        logger.info("============================================================")
        logger.info("Task 3 Horizon h=%d (%d min ahead)", h, lead_min)
        logger.info("============================================================")

        y_tr_sel = train_sel_df[target_col]
        y_val_sel = val_sel_df[target_col]
        y_tr_refit = train_refit_df[target_col]
        y_cal = cal_df[target_col]
        y_test = test_df[target_col]
        y_val_np = y_val_sel.to_numpy()
        y_test_np = y_test.to_numpy()

        # ------------------------------------------------------------------
        # 1. Point Models: Select strictly on val_sel_df, refit on train_refit
        # ------------------------------------------------------------------
        point_results: dict[str, Any] = {}
        refitted_point_models: dict[str, BaseForecaster] = {}
        best_overall_name = ""
        best_overall_val_rmse = float("inf")
        baseline_mae: float | None = None
        baseline_rmse: float | None = None

        for m_name, cfgs in point_grids.items():
            best_cfg = cfgs[0]
            best_val_metrics: dict[str, float] = {}
            best_val_rmse = float("inf")

            for cfg in cfgs:
                cand = _build_point_model(m_name, cfg)
                cand.fit(X_tr_sel, y_tr_sel)
                v_met = calculate_regression_metrics(y_val_np, cand.predict(X_val_sel))
                if v_met["rmse"] < best_val_rmse:
                    best_val_rmse = v_met["rmse"]
                    best_cfg = cfg
                    best_val_metrics = v_met

            if best_val_rmse < best_overall_val_rmse:
                best_overall_val_rmse = best_val_rmse
                best_overall_name = m_name

            # Refit winning config on train_refit (steps 3..84, purged before cal & test)
            final_model = _build_point_model(m_name, best_cfg)
            t0 = time.perf_counter()
            final_model.fit(X_tr_refit, y_tr_refit)
            refit_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            refitted_point_models[m_name] = final_model

            # Single untouched evaluation on test (steps 110..127)
            tp0 = time.perf_counter()
            y_pred_test = final_model.predict(X_test)
            pred_ms = round((time.perf_counter() - tp0) * 1000.0, 3)
            test_met = calculate_regression_metrics(y_test_np, y_pred_test)

            if m_name == "Persistence":
                baseline_mae = test_met["mae"]
                baseline_rmse = test_met["rmse"]

            point_results[m_name] = {
                "selected_hyperparams": best_cfg,
                "val_select_metrics": best_val_metrics,
                "test_metrics": test_met,
                "refit_train_time_ms": refit_ms,
                "test_predict_time_ms": pred_ms,
                "relative_improvements": {
                    "mae_reduction_pct": calculate_relative_improvement(
                        test_met["mae"], baseline_mae or test_met["mae"], lower_is_better=True
                    ),
                    "rmse_reduction_pct": calculate_relative_improvement(
                        test_met["rmse"], baseline_rmse or test_met["rmse"], lower_is_better=True
                    ),
                },
            }
            logger.info(
                "  Point [%-12s] val_RMSE=%.4f -> test MAE=%.4f RMSE=%.4f R2=%.4f (train=%.1fms pred=%.2fms)",
                m_name,
                best_val_rmse,
                test_met["mae"],
                test_met["rmse"],
                test_met["r2"],
                refit_ms,
                pred_ms,
            )

        selected_point_model = refitted_point_models[best_overall_name]
        logger.info("  -> Selected best point model for h=%d (by val RMSE): %s", h, best_overall_name)

        # ------------------------------------------------------------------
        # 2. Uncertainty Calibration at Nominal 80% (alpha=0.20) & 90% (alpha=0.10)
        # ------------------------------------------------------------------
        uncertainty_results: dict[str, Any] = {}
        sc_calibrators: dict[str, SplitConformalResidualCalibrator] = {}
        cqr_calibrators: dict[str, CQRCalibrator] = {}

        for level_key, nom_cov, alpha_low, alpha_high in [
            ("nominal_80", 0.80, 0.10, 0.90),
            ("nominal_90", 0.90, 0.05, 0.95),
        ]:
            alpha = round(1.0 - nom_cov, 4)

            # 2a. Select QuantileXGBoost strictly on val_sel_df by mean pinball loss
            q_grid = _quantile_candidate_grid(RANDOM_SEED, alpha_low=alpha_low, alpha_high=alpha_high)
            best_q_cfg = q_grid[0]
            best_q_val_pinball = float("inf")
            for q_cfg in q_grid:
                q_cand = QuantileXGBoostForecaster(**q_cfg)
                q_cand.fit(X_tr_sel, y_tr_sel)
                vq = q_cand.predict_quantiles(X_val_sel)
                vp = (
                    calculate_pinball_loss(y_val_np, vq["q_low"], alpha_low)
                    + calculate_pinball_loss(y_val_np, vq["p50"], 0.50)
                    + calculate_pinball_loss(y_val_np, vq["q_high"], alpha_high)
                ) / 3.0
                if vp < best_q_val_pinball:
                    best_q_val_pinball = vp
                    best_q_cfg = q_cfg

            # Refit winning QuantileXGBoost strictly on train_refit (3..84)
            q_model = QuantileXGBoostForecaster(**best_q_cfg)
            tq0 = time.perf_counter()
            q_model.fit(X_tr_refit, y_tr_refit)
            q_train_ms = round((time.perf_counter() - tq0) * 1000.0, 3)

            # Evaluate uncalibrated QuantileXGBoost on untouched test
            tqp0 = time.perf_counter()
            raw_test_q = q_model.predict_quantiles(X_test)
            q_pred_ms = round((time.perf_counter() - tqp0) * 1000.0, 3)
            uncal_test_metrics = calculate_interval_metrics(
                y_test_np, raw_test_q["q_low"], raw_test_q["q_high"], nominal_coverage=nom_cov, timestamps=ts_test
            )
            uncal_pinball = {
                "pinball_low": round(calculate_pinball_loss(y_test_np, raw_test_q["q_low"], alpha_low), 4),
                "pinball_p50": round(calculate_pinball_loss(y_test_np, raw_test_q["p50"], 0.50), 4),
                "pinball_high": round(calculate_pinball_loss(y_test_np, raw_test_q["q_high"], alpha_high), 4),
            }

            # 2b. Split-Conformal Residual Intervals on selected best point model (cal steps 91..103)
            sc = SplitConformalResidualCalibrator(point_model=selected_point_model, horizon_steps=h)
            sc_meta = sc.calibrate(X_cal, y_cal, alpha=alpha, timestamps_cal=ts_cal)
            sc_calibrators[level_key] = sc

            sc_test_int = sc.predict_interval(X_test, use_block_conservative_q=False)
            sc_test_metrics = calculate_interval_metrics(
                y_test_np, sc_test_int["lower"], sc_test_int["upper"], nominal_coverage=nom_cov, timestamps=ts_test
            )
            sc_blk_int = sc.predict_interval(X_test, use_block_conservative_q=True)
            sc_blk_metrics = calculate_interval_metrics(
                y_test_np, sc_blk_int["lower"], sc_blk_int["upper"], nominal_coverage=nom_cov, timestamps=ts_test
            )

            # 2c. Conformalized Quantile Regression (CQR) on refitted QuantileXGBoost (cal steps 91..103)
            cqr = CQRCalibrator(quantile_model=q_model, horizon_steps=h)
            cqr_meta = cqr.calibrate(X_cal, y_cal, alpha=alpha, timestamps_cal=ts_cal)
            cqr_calibrators[level_key] = cqr

            cqr_test_int = cqr.predict_interval(X_test, use_block_conservative_q=False)
            cqr_test_metrics = calculate_interval_metrics(
                y_test_np, cqr_test_int["lower"], cqr_test_int["upper"], nominal_coverage=nom_cov, timestamps=ts_test
            )
            cqr_blk_int = cqr.predict_interval(X_test, use_block_conservative_q=True)
            cqr_blk_metrics = calculate_interval_metrics(
                y_test_np, cqr_blk_int["lower"], cqr_blk_int["upper"], nominal_coverage=nom_cov, timestamps=ts_test
            )

            q_levels = {
                "alpha_low": alpha_low,
                "alpha_median": 0.50,
                "alpha_high": alpha_high,
            }
            uncertainty_results[level_key] = {
                "nominal_coverage_pct": round(nom_cov * 100.0, 2),
                "alpha": alpha,
                "quantile_levels": q_levels,
                "uncalibrated_quantile_xgboost": {
                    "selected_hyperparams": best_q_cfg,
                    "quantile_levels": q_levels,
                    "val_select_mean_pinball": round(best_q_val_pinball, 4),
                    "refit_train_time_ms": q_train_ms,
                    "test_predict_time_ms": q_pred_ms,
                    "quantile_correction": None,
                    "pinball_losses": uncal_pinball,
                    "p50_point_metrics": calculate_regression_metrics(y_test_np, raw_test_q["p50"]),
                    "test_metrics": uncal_test_metrics,
                },
                "split_conformal_residual": {
                    "base_point_model": best_overall_name,
                    "calibration_metadata": sc_meta.to_dict(),
                    "quantile_correction": float(sc.q_hat),
                    "test_metrics": sc_test_metrics,
                },
                "split_conformal_timestamp_block_sensitivity": {
                    "base_point_model": best_overall_name,
                    "quantile_correction": float(sc.q_hat_block_conservative),
                    "test_metrics": sc_blk_metrics,
                },
                "cqr": {
                    "base_quantile_model": "QuantileXGBoost",
                    "quantile_levels": q_levels,
                    "calibration_metadata": cqr_meta.to_dict(),
                    "quantile_correction": float(cqr.q_hat),
                    "test_metrics": cqr_test_metrics,
                },
                "cqr_timestamp_block_sensitivity": {
                    "base_quantile_model": "QuantileXGBoost",
                    "quantile_levels": q_levels,
                    "quantile_correction": float(cqr.q_hat_block_conservative),
                    "test_metrics": cqr_blk_metrics,
                },
            }
            logger.info(
                "  [%s] Uncal PICP=%.2f%% (err=%.2f%%, W=%.3f) | SplitConf PICP=%.2f%% (err=%.2f%%, W=%.3f) | CQR PICP=%.2f%% (err=%.2f%%, W=%.3f, q=%+.4f)",
                level_key,
                uncal_test_metrics["picp_coverage_pct"],
                uncal_test_metrics["test_coverage_error_pct"],
                uncal_test_metrics["mpiw_width"],
                sc_test_metrics["picp_coverage_pct"],
                sc_test_metrics["test_coverage_error_pct"],
                sc_test_metrics["mpiw_width"],
                cqr_test_metrics["picp_coverage_pct"],
                cqr_test_metrics["test_coverage_error_pct"],
                cqr_test_metrics["mpiw_width"],
                float(cqr.q_hat),
            )

        # Persist modular calibrated bundle for future Phase 2 optimizer integration
        bundle = CalibratedForecasterBundle(
            horizon_steps=h,
            feature_cols=list(PHASE2_FEATURE_COLS),
            selected_point_model_name=best_overall_name,
            point_model=selected_point_model,
            split_conformal_80=sc_calibrators["nominal_80"],
            split_conformal_90=sc_calibrators["nominal_90"],
            cqr_80=cqr_calibrators["nominal_80"],
            cqr_90=cqr_calibrators["nominal_90"],
            split_boundaries=boundaries.to_dict(),
            metadata={"provenance": summary["metadata"]["provenance"]},
        )
        bundle_path = out_models_dir / f"calibrated_bundle_h{h}.joblib"
        bundle.save(bundle_path)

        summary["horizons"][h_key] = {
            "horizon_steps": h,
            "lead_time_minutes": lead_min,
            "selected_point_model": best_overall_name,
            "selected_point_model_val_rmse": round(best_overall_val_rmse, 4),
            "calibrated_bundle_artifact": str(bundle_path.relative_to(PROJECT_ROOT)),
            "point_models": point_results,
            "uncertainty": uncertainty_results,
        }

    elapsed = round(time.time() - t_start, 2)
    summary["metadata"]["total_execution_seconds"] = elapsed

    json_out = out_reports_dir / "forecasting_calibration_summary.json"
    json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md_out = out_reports_dir / "forecasting_calibration_report.md"
    _generate_markdown_report(summary, md_out)

    logger.info("Saved Task 3 summary JSON -> %s", json_out)
    logger.info("Saved Task 3 report MD    -> %s", md_out)
    logger.info("Task 3 forecasting & calibration completed in %.2fs", elapsed)


if __name__ == "__main__":
    main()
