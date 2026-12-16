"""Multi-Horizon Workload Forecasting Experiment Engine.

Orchestrates training, validation, and out-of-time test evaluation across
multiple forecast horizons (5 min, 15 min, 30 min) and candidate model architectures.
Ensures strict chronological splitting and zero temporal data leakage.
"""

import json
import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.app.core.config import settings
from ml.evaluation.metrics import (
    calculate_quantile_metrics,
    calculate_regression_metrics,
    calculate_relative_improvement,
)
from ml.forecasting.data import DEFAULT_FEATURE_COLS, prepare_horizon_data
from ml.forecasting.models import (
    BaseForecaster,
    LinearRegressionForecaster,
    PersistenceForecaster,
    QuantileXGBoostForecaster,
    RandomForestForecaster,
    XGBoostForecaster,
)
from ml.forecasting.split import (
    SplitBoundaries,
    apply_split_boundaries,
    chronological_split,
    compute_aligned_split_boundaries,
)

logger = logging.getLogger(__name__)


class ForecastingExperimentRunner:
    """Orchestrates multi-horizon workload forecasting experiments with purged splits."""

    def __init__(
        self,
        feature_cols: Sequence[str] | None = None,
        horizons: Sequence[int] = (1, 3, 6),
        artifacts_dir: Path | None = None,
        reports_dir: Path | None = None,
        random_seed: int = 42,
        align_test_windows: bool = True,
        use_purge_gap: bool = True,
        use_validation_selection: bool = True,
    ) -> None:
        self.feature_cols = list(feature_cols) if feature_cols else DEFAULT_FEATURE_COLS
        self.horizons = tuple(horizons)
        self.random_seed = random_seed
        self.align_test_windows = align_test_windows
        self.use_purge_gap = use_purge_gap
        self.use_validation_selection = use_validation_selection
        self.artifacts_dir = (
            Path(artifacts_dir) if artifacts_dir else settings.base_dir / "artifacts" / "models"
        )
        self.reports_dir = (
            Path(reports_dir) if reports_dir else settings.base_dir / "reports" / "forecasting"
        )
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def _candidate_configs(self) -> dict[str, list[dict[str, Any]]]:
        """Deterministic candidate grids for validation-based model selection."""
        seed = self.random_seed
        if not self.use_validation_selection:
            return {
                "Persistence": [{"cpu_feature_name": "avg_cpu"}],
                "LinearRegression": [{"alpha": 1.0, "random_state": seed}],
                "RandomForest": [
                    {"n_estimators": 100, "max_depth": 10, "min_samples_split": 4, "random_state": seed}
                ],
                "XGBoost": [
                    {"n_estimators": 100, "max_depth": 6, "learning_rate": 0.08, "random_state": seed}
                ],
                "QuantileXGBoost": [
                    {"n_estimators": 100, "max_depth": 6, "learning_rate": 0.08, "random_state": seed}
                ],
            }

        return {
            "Persistence": [{"cpu_feature_name": "avg_cpu"}],
            "LinearRegression": [
                {"alpha": 0.1, "random_state": seed},
                {"alpha": 1.0, "random_state": seed},
                {"alpha": 10.0, "random_state": seed},
            ],
            "RandomForest": [
                {"n_estimators": 100, "max_depth": 8, "min_samples_split": 4, "random_state": seed},
                {"n_estimators": 100, "max_depth": 12, "min_samples_split": 4, "random_state": seed},
            ],
            "XGBoost": [
                {"n_estimators": 100, "max_depth": 4, "learning_rate": 0.05, "random_state": seed},
                {"n_estimators": 100, "max_depth": 6, "learning_rate": 0.08, "random_state": seed},
                {"n_estimators": 150, "max_depth": 5, "learning_rate": 0.05, "random_state": seed},
            ],
            "QuantileXGBoost": [
                {"n_estimators": 100, "max_depth": 4, "learning_rate": 0.05, "random_state": seed},
                {"n_estimators": 100, "max_depth": 6, "learning_rate": 0.08, "random_state": seed},
                {"n_estimators": 150, "max_depth": 5, "learning_rate": 0.05, "random_state": seed},
            ],
        }

    @staticmethod
    def _build_model(model_name: str, cfg: dict[str, Any]) -> BaseForecaster:
        if model_name == "Persistence":
            return PersistenceForecaster(**cfg)
        if model_name == "LinearRegression":
            return LinearRegressionForecaster(**cfg)
        if model_name == "RandomForest":
            return RandomForestForecaster(**cfg)
        if model_name == "XGBoost":
            return XGBoostForecaster(**cfg)
        if model_name == "QuantileXGBoost":
            return QuantileXGBoostForecaster(**cfg)
        raise ValueError(f"Unsupported model name: {model_name}")

    def _select_model_on_validation(
        self,
        model_name: str,
        configs: list[dict[str, Any]],
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
    ) -> tuple[BaseForecaster, dict[str, Any], dict[str, Any], float]:
        """Train candidates strictly on train_df and select winner strictly on val_df."""
        best_model: BaseForecaster | None = None
        best_cfg: dict[str, Any] = configs[0]
        best_val_metrics: dict[str, Any] = {}
        best_score = float("inf")
        best_train_ms = 0.0

        y_val_np = y_val.to_numpy()
        for cfg in configs:
            cand = self._build_model(model_name, cfg)
            t0 = time.perf_counter()
            cand.fit(X_train, y_train)
            train_ms = (time.perf_counter() - t0) * 1000.0

            val_pred = cand.predict(X_val)
            val_reg = calculate_regression_metrics(y_val_np, val_pred)

            if isinstance(cand, QuantileXGBoostForecaster):
                val_q = cand.predict_quantiles(X_val)
                val_qm = calculate_quantile_metrics(y_val_np, val_q["p10"], val_q["p50"], val_q["p90"])
                score = val_qm["mean_pinball_loss"]
                val_summary = {**val_reg, "quantile_metrics": val_qm}
            else:
                score = val_reg["rmse"]
                val_summary = val_reg

            if score < best_score:
                best_score = score
                best_model = cand
                best_cfg = cfg
                best_val_metrics = val_summary
                best_train_ms = train_ms

        assert best_model is not None
        return best_model, best_cfg, best_val_metrics, round(best_train_ms, 3)

    def run_experiments(
        self,
        df: pd.DataFrame,
        save_models: bool = True,
        extra_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute full multi-horizon experiment matrix with purged splits and validation selection."""
        aligned_boundaries: SplitBoundaries | None = None
        if self.align_test_windows and self.use_purge_gap:
            aligned_boundaries = compute_aligned_split_boundaries(
                df,
                horizons=self.horizons,
                feature_cols=self.feature_cols,
                train_ratio=0.70,
                val_ratio=0.15,
                test_ratio=0.15,
                time_col="step_index",
            )

        experiment_summary: dict[str, Any] = {
            "horizons": {},
            "metadata": {
                "total_records": len(df),
                "unique_vms": int(df["vm_id"].nunique()),
                "total_time_steps": int(df["step_index"].nunique()),
                "feature_count": len(self.feature_cols),
                "features": self.feature_cols,
                "random_seed": self.random_seed,
                "align_test_windows": self.align_test_windows,
                "use_purge_gap": self.use_purge_gap,
                "use_validation_selection": self.use_validation_selection,
                "aligned_split_boundaries": (
                    aligned_boundaries.to_dict() if aligned_boundaries else None
                ),
                **(extra_metadata or {}),
            },
        }

        horizon_step_minutes = {1: 5, 3: 15, 6: 30}
        candidate_grid = self._candidate_configs()

        for h in self.horizons:
            minutes_ahead = horizon_step_minutes.get(h, h * 5)
            h_key = f"h{h}_{minutes_ahead}m"
            target_col = f"target_h{h}"
            logger.info("==================================================")
            logger.info("Evaluating Horizon h=%d (%d minutes ahead)...", h, minutes_ahead)
            logger.info("==================================================")

            # 1. Filter valid rows for horizon h (and all horizons if aligned)
            if aligned_boundaries is not None:
                all_target_cols = [f"target_h{hh}" for hh in self.horizons]
                req_cols = list(self.feature_cols) + all_target_cols + ["step_index", "vm_id"]
                sub_df = df[req_cols].dropna().sort_values(["step_index", "vm_id"]).reset_index(drop=True)
                train_df, val_df, test_df = apply_split_boundaries(
                    sub_df, aligned_boundaries, time_col="step_index"
                )
                purge_gap = aligned_boundaries.purge_gap_steps
            else:
                sub_df = prepare_horizon_data(df, horizon=h, feature_cols=self.feature_cols)
                purge_gap = h if self.use_purge_gap else 0
                train_df, val_df, test_df = chronological_split(
                    sub_df,
                    train_ratio=0.70,
                    val_ratio=0.15,
                    test_ratio=0.15,
                    time_col="step_index",
                    purge_gap_steps=purge_gap,
                )

            X_train, y_train = train_df[self.feature_cols], train_df[target_col]
            X_val, y_val = val_df[self.feature_cols], val_df[target_col]
            X_test, y_test = test_df[self.feature_cols], test_df[target_col]

            split_boundaries = {
                "train_step_min": int(train_df["step_index"].min()),
                "train_step_max": int(train_df["step_index"].max()),
                "val_step_min": int(val_df["step_index"].min()),
                "val_step_max": int(val_df["step_index"].max()),
                "test_step_min": int(test_df["step_index"].min()),
                "test_step_max": int(test_df["step_index"].max()),
                "purge_gap_steps": int(purge_gap),
            }

            horizon_results: dict[str, Any] = {
                "horizon_steps": h,
                "lead_time_minutes": minutes_ahead,
                "split_boundaries": split_boundaries,
                "split_sizes": {
                    "train": len(train_df),
                    "val": len(val_df),
                    "test": len(test_df),
                },
                "models": {},
            }

            baseline_mae: float | None = None
            baseline_rmse: float | None = None
            predictions_by_model: dict[str, np.ndarray] = {}
            trained_models: dict[str, BaseForecaster] = {}

            for model_name, configs in candidate_grid.items():
                logger.info("  Selecting & training %s for horizon h=%d...", model_name, h)
                model, selected_cfg, val_metrics, train_ms = self._select_model_on_validation(
                    model_name, configs, X_train, y_train, X_val, y_val
                )
                trained_models[model_name] = model

                # Single final evaluation on untouched out-of-time test set
                t_pred0 = time.perf_counter()
                y_pred = model.predict(X_test)
                pred_ms = round((time.perf_counter() - t_pred0) * 1000.0, 3)
                predictions_by_model[model_name] = y_pred

                metrics = calculate_regression_metrics(y_test.to_numpy(), y_pred)

                if model_name == "Persistence":
                    baseline_mae = metrics["mae"]
                    baseline_rmse = metrics["rmse"]

                model_res: dict[str, Any] = {
                    "metrics": metrics,
                    "val_metrics": val_metrics,
                    "selected_hyperparams": selected_cfg,
                    "train_time_ms": train_ms,
                    "predict_time_ms": pred_ms,
                    "relative_improvements": {},
                }

                if baseline_mae is not None and baseline_rmse is not None:
                    model_res["relative_improvements"] = {
                        "mae_reduction_pct": calculate_relative_improvement(
                            metrics["mae"], baseline_mae, lower_is_better=True
                        ),
                        "rmse_reduction_pct": calculate_relative_improvement(
                            metrics["rmse"], baseline_rmse, lower_is_better=True
                        ),
                    }

                if isinstance(model, QuantileXGBoostForecaster):
                    quantiles = model.predict_quantiles(X_test)
                    q_metrics = calculate_quantile_metrics(
                        y_test.to_numpy(),
                        quantiles["p10"],
                        quantiles["p50"],
                        quantiles["p90"],
                    )
                    model_res["quantile_metrics"] = q_metrics

                # Per-VM Error Distribution
                per_vm_mae: list[float] = []
                test_reset = test_df.reset_index(drop=True)
                y_test_np = y_test.to_numpy()
                for _vm_id, vm_group in test_reset.groupby("vm_id"):
                    pos_indices = vm_group.index.to_numpy()
                    vm_mae = float(np.mean(np.abs(y_test_np[pos_indices] - y_pred[pos_indices])))
                    per_vm_mae.append(vm_mae)

                model_res["per_vm_mae_stats"] = {
                    "median": round(float(np.median(per_vm_mae)), 4),
                    "mean": round(float(np.mean(per_vm_mae)), 4),
                    "p25": round(float(np.percentile(per_vm_mae, 25)), 4),
                    "p75": round(float(np.percentile(per_vm_mae, 75)), 4),
                }

                if save_models:
                    model_filename = f"{model_name.lower()}_h{h}.joblib"
                    model.save(self.artifacts_dir / model_filename)

                horizon_results["models"][model_name] = model_res
                logger.info(
                    "    Result [%s]: MAE=%.4f, RMSE=%.4f, R2=%.4f, sMAPE=%.2f%% (pred=%.2fms)",
                    model_name,
                    metrics["mae"],
                    metrics["rmse"],
                    metrics["r2"],
                    metrics["smape"],
                    pred_ms,
                )

            horizon_results["test_df_sample"] = {
                "step_index": test_df["step_index"].tolist(),
                "vm_id": test_df["vm_id"].tolist(),
                "y_true": y_test.tolist(),
                "predictions": {k: v.tolist() for k, v in predictions_by_model.items()},
            }

            quantile_model = trained_models.get("QuantileXGBoost")
            if isinstance(quantile_model, QuantileXGBoostForecaster):
                quantiles = quantile_model.predict_quantiles(X_test)
                horizon_results["test_df_sample"]["quantiles"] = {
                    "p10": quantiles["p10"].tolist(),
                    "p50": quantiles["p50"].tolist(),
                    "p90": quantiles["p90"].tolist(),
                }

            experiment_summary["horizons"][h_key] = horizon_results

        clean_summary = self._create_clean_summary_json(experiment_summary)
        summary_json_path = self.reports_dir / "forecasting_evaluation_summary.json"
        with open(summary_json_path, "w", encoding="utf-8") as f:
            json.dump(clean_summary, f, indent=2)
        logger.info("Saved forecasting evaluation summary to %s", summary_json_path)

        return experiment_summary

    def _create_clean_summary_json(self, full_summary: dict[str, Any]) -> dict[str, Any]:
        """Strip raw sample vectors to produce a clean, serializable metrics summary."""
        clean: dict[str, Any] = {
            "metadata": full_summary["metadata"],
            "horizons": {},
        }
        for h_key, h_data in full_summary["horizons"].items():
            clean["horizons"][h_key] = {
                "horizon_steps": h_data["horizon_steps"],
                "lead_time_minutes": h_data["lead_time_minutes"],
                "split_boundaries": h_data["split_boundaries"],
                "split_sizes": h_data["split_sizes"],
                "models": h_data["models"],
            }
        return clean
