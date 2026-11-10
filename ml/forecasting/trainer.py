"""Multi-Horizon Workload Forecasting Experiment Engine.

Orchestrates training, validation, and out-of-time test evaluation across
multiple forecast horizons (5 min, 15 min, 30 min) and candidate model architectures.
Ensures strict chronological splitting and zero temporal data leakage.
"""

import json
import logging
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
from ml.forecasting.split import chronological_split

logger = logging.getLogger(__name__)


class ForecastingExperimentRunner:
    """Orchestrates multi-horizon workload forecasting experiments."""

    def __init__(
        self,
        feature_cols: Sequence[str] | None = None,
        horizons: Sequence[int] = (1, 3, 6),
        artifacts_dir: Path | None = None,
        reports_dir: Path | None = None,
    ) -> None:
        self.feature_cols = list(feature_cols) if feature_cols else DEFAULT_FEATURE_COLS
        self.horizons = tuple(horizons)
        self.artifacts_dir = (
            Path(artifacts_dir) if artifacts_dir else settings.base_dir / "artifacts" / "models"
        )
        self.reports_dir = (
            Path(reports_dir) if reports_dir else settings.base_dir / "reports" / "forecasting"
        )
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def _instantiate_model_suite(self) -> dict[str, BaseForecaster]:
        """Instantiate clean instances of baseline, benchmark, and proposed models."""
        return {
            "Persistence": PersistenceForecaster(cpu_feature_name="avg_cpu"),
            "LinearRegression": LinearRegressionForecaster(alpha=1.0),
            "RandomForest": RandomForestForecaster(
                n_estimators=100, max_depth=10, min_samples_split=4, random_state=42
            ),
            "XGBoost": XGBoostForecaster(
                n_estimators=100, max_depth=6, learning_rate=0.08, random_state=42
            ),
            "QuantileXGBoost": QuantileXGBoostForecaster(
                n_estimators=100, max_depth=6, learning_rate=0.08, random_state=42
            ),
        }

    def run_experiments(
        self,
        df: pd.DataFrame,
        save_models: bool = True,
    ) -> dict[str, Any]:
        """Execute full multi-horizon experiment matrix.

        Args:
            df: Feature-engineered DataFrame with multi-horizon targets.
            save_models: If True, serializes trained models into artifacts_dir.

        Returns:
            Dictionary containing comprehensive metrics, per-VM breakdowns,
            and relative improvements against Persistence baseline.
        """
        experiment_summary: dict[str, Any] = {
            "horizons": {},
            "metadata": {
                "total_records": len(df),
                "unique_vms": int(df["vm_id"].nunique()),
                "total_time_steps": int(df["step_index"].nunique()),
                "feature_count": len(self.feature_cols),
                "features": self.feature_cols,
            },
        }

        horizon_step_minutes = {1: 5, 3: 15, 6: 30}

        for h in self.horizons:
            minutes_ahead = horizon_step_minutes.get(h, h * 5)
            h_key = f"h{h}_{minutes_ahead}m"
            target_col = f"target_h{h}"
            logger.info("==================================================")
            logger.info("Evaluating Horizon h=%d (%d minutes ahead)...", h, minutes_ahead)
            logger.info("==================================================")

            # 1. Filter valid rows for horizon h
            sub_df = prepare_horizon_data(df, horizon=h, feature_cols=self.feature_cols)

            # 2. Strict chronological split (70% train, 15% val, 15% test)
            train_df, val_df, test_df = chronological_split(
                sub_df, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, time_col="step_index"
            )

            X_train, y_train = train_df[self.feature_cols], train_df[target_col]
            X_test, y_test = test_df[self.feature_cols], test_df[target_col]

            horizon_results: dict[str, Any] = {
                "horizon_steps": h,
                "lead_time_minutes": minutes_ahead,
                "split_sizes": {
                    "train": len(train_df),
                    "val": len(val_df),
                    "test": len(test_df),
                },
                "models": {},
            }

            models = self._instantiate_model_suite()
            baseline_mae: float | None = None
            baseline_rmse: float | None = None

            # Track predictions for plotting and per-VM breakdown
            predictions_by_model: dict[str, np.ndarray] = {}

            for model_name, model in models.items():
                logger.info("  Training %s for horizon h=%d...", model_name, h)
                model.fit(X_train, y_train)

                # Point predictions on out-of-time test set
                y_pred = model.predict(X_test)
                predictions_by_model[model_name] = y_pred

                # Standard regression metrics
                metrics = calculate_regression_metrics(y_test.to_numpy(), y_pred)

                if model_name == "Persistence":
                    baseline_mae = metrics["mae"]
                    baseline_rmse = metrics["rmse"]

                model_res: dict[str, Any] = {
                    "metrics": metrics,
                    "relative_improvements": {},
                }

                # Compute relative improvement against Persistence baseline
                if baseline_mae is not None and baseline_rmse is not None:
                    model_res["relative_improvements"] = {
                        "mae_reduction_pct": calculate_relative_improvement(
                            metrics["mae"], baseline_mae, lower_is_better=True
                        ),
                        "rmse_reduction_pct": calculate_relative_improvement(
                            metrics["rmse"], baseline_rmse, lower_is_better=True
                        ),
                    }

                # Probabilistic Quantile Evaluation (Proposed Model)
                if isinstance(model, QuantileXGBoostForecaster):
                    quantiles = model.predict_quantiles(X_test)
                    q_metrics = calculate_quantile_metrics(
                        y_test.to_numpy(),
                        quantiles["p10"],
                        quantiles["p50"],
                        quantiles["p90"],
                    )
                    model_res["quantile_metrics"] = q_metrics
                    logger.info(
                        "    Quantile Metrics: PICP=%.2f%%, Mean Width=%.2f, Pinball=%.4f",
                        q_metrics["picp_coverage_pct"],
                        q_metrics["mpiw_width"],
                        q_metrics["mean_pinball_loss"],
                    )

                # Per-VM Error Distribution
                per_vm_mae: list[float] = []
                for _vm_id, vm_group in test_df.groupby("vm_id"):
                    vm_indices = vm_group.index.to_numpy()
                    # Map to integer positional indices in test_df
                    pos_indices = np.where(test_df.index.isin(vm_indices))[0]
                    vm_y_true = y_test.iloc[pos_indices].to_numpy()
                    vm_y_pred = y_pred[pos_indices]
                    vm_mae = float(np.mean(np.abs(vm_y_true - vm_y_pred)))
                    per_vm_mae.append(vm_mae)

                model_res["per_vm_mae_stats"] = {
                    "median": round(float(np.median(per_vm_mae)), 4),
                    "mean": round(float(np.mean(per_vm_mae)), 4),
                    "p25": round(float(np.percentile(per_vm_mae, 25)), 4),
                    "p75": round(float(np.percentile(per_vm_mae, 75)), 4),
                }

                # Save trained model
                if save_models:
                    model_filename = f"{model_name.lower()}_h{h}.joblib"
                    model.save(self.artifacts_dir / model_filename)

                horizon_results["models"][model_name] = model_res
                logger.info(
                    "    Result [%s]: MAE=%.4f, RMSE=%.4f, R2=%.4f, sMAPE=%.2f%%",
                    model_name,
                    metrics["mae"],
                    metrics["rmse"],
                    metrics["r2"],
                    metrics["smape"],
                )

            # Store predictions snapshot on test set for visualization
            horizon_results["test_df_sample"] = {
                "step_index": test_df["step_index"].tolist(),
                "vm_id": test_df["vm_id"].tolist(),
                "y_true": y_test.tolist(),
                "predictions": {k: v.tolist() for k, v in predictions_by_model.items()},
            }

            # If Quantile model trained, store quantiles for horizon
            quantile_model = models.get("QuantileXGBoost")
            if isinstance(quantile_model, QuantileXGBoostForecaster):
                quantiles = quantile_model.predict_quantiles(X_test)
                horizon_results["test_df_sample"]["quantiles"] = {
                    "p10": quantiles["p10"].tolist(),
                    "p50": quantiles["p50"].tolist(),
                    "p90": quantiles["p90"].tolist(),
                }

            experiment_summary["horizons"][h_key] = horizon_results

        # Export evaluation summary report to JSON (excluding raw array payloads for readability)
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
                "split_sizes": h_data["split_sizes"],
                "models": h_data["models"],
            }
        return clean
