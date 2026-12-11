"""Leakage-Safe Anomaly Detection Models for Cloud VM Workloads.

Implements three complementary anomaly detectors:
1. IsolationForestDetector: Multivariate tree-isolation detector on leakage-safe
   CPU utilization & backward-looking temporal features (fitted strictly on Train).
2. RollingMADDetector: Causal per-VM rolling median & Median Absolute Deviation
   detector operating strictly within contiguous 1-step segments (never crossing
   missing timestamp gaps).
3. ForecastResidualDetector: Causal 1-step-ahead forecast-residual detector reusing
   existing Ridge/XGBoost forecasters (fitted strictly on Train, selected on Val,
   scored causally from t-1 -> t).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.anomaly.base import BaseAnomalyDetector
from ml.evaluation.metrics import calculate_regression_metrics
from ml.forecasting.data import PHASE2_FEATURE_COLS
from ml.forecasting.models import LinearRegressionForecaster, XGBoostForecaster

logger = logging.getLogger(__name__)

# Strictly backward-looking CPU feature vector (17 features, no hour extrapolation, no future targets)
ANOMALY_FEATURE_COLS: list[str] = list(PHASE2_FEATURE_COLS)


class IsolationForestDetector(BaseAnomalyDetector):
    """Multivariate Isolation Forest anomaly detector with training-only scaling.

    Scores are negated sklearn `decision_function` values so higher = more anomalous.
    Rows with missing backward features receive NaN scores (never imputed/fabricated).
    """

    detector_name = "isolation_forest"

    def __init__(
        self,
        feature_cols: Sequence[str] | None = None,
        n_estimators: int = 200,
        max_samples: int | float | str = "auto",
        max_features: float = 1.0,
        random_seed: int = 42,
        n_jobs: int = 1,
    ) -> None:
        super().__init__(random_seed=random_seed)
        self.feature_cols = list(feature_cols) if feature_cols is not None else list(ANOMALY_FEATURE_COLS)
        self.n_estimators = int(n_estimators)
        self.max_samples = max_samples
        self.max_features = float(max_features)
        self.n_jobs = int(n_jobs)
        self.pipeline_: Pipeline | None = None
        self.selected_params_: dict[str, Any] = {}
        self.train_feature_medians_: dict[str, float] = {}

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame | None = None,
        candidate_max_samples: Sequence[int | str] = (256, 512, 1024),
    ) -> IsolationForestDetector:
        """Fit StandardScaler + IsolationForest strictly on clean training rows.

        If `val_df` is supplied, selects `max_samples` by comparing score-distribution
        stability between train and validation (KS-like quantile shift), never touching test.
        """
        missing_cols = [c for c in self.feature_cols if c not in train_df.columns]
        if missing_cols:
            raise KeyError(f"IsolationForestDetector missing feature columns: {missing_cols}")

        train_clean = train_df[self.feature_cols].dropna()
        if len(train_clean) < 10:
            raise ValueError(f"Insufficient valid training rows ({len(train_clean)}) for IsolationForest.")

        best_pipe: Pipeline | None = None
        best_max_samples = self.max_samples
        best_stability = float("inf")
        val_selection_log: list[dict[str, Any]] = []

        if val_df is not None and not val_df.empty:
            val_clean = val_df[self.feature_cols].dropna()
        else:
            val_clean = pd.DataFrame()

        candidates = list(candidate_max_samples) if not val_clean.empty else [self.max_samples]
        for ms in candidates:
            eff_ms: int | float | str = min(int(ms), len(train_clean)) if isinstance(ms, int) else ms
            pipe = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "iforest",
                        IsolationForest(
                            n_estimators=self.n_estimators,
                            max_samples=eff_ms,
                            max_features=self.max_features,
                            contamination="auto",
                            random_state=self.random_seed,
                            n_jobs=self.n_jobs,
                        ),
                    ),
                ]
            )
            pipe.fit(train_clean)

            if not val_clean.empty:
                s_tr = -pipe.score_samples(train_clean)
                s_va = -pipe.score_samples(val_clean)
                # Prefer configuration with smallest upper-tail distribution shift between train & val
                q_grid = [50, 75, 90, 95]
                shift = float(
                    np.mean(np.abs(np.percentile(s_va, q_grid) - np.percentile(s_tr, q_grid)))
                )
                val_selection_log.append(
                    {
                        "max_samples": eff_ms,
                        "train_val_quantile_shift": round(shift, 6),
                        "val_p95_score": round(float(np.percentile(s_va, 95)), 6),
                    }
                )
                if shift < best_stability:
                    best_stability = shift
                    best_pipe = pipe
                    best_max_samples = eff_ms
            else:
                best_pipe = pipe
                best_max_samples = eff_ms

        self.pipeline_ = best_pipe
        self.max_samples = best_max_samples
        self.train_feature_medians_ = {
            c: float(train_clean[c].median()) for c in ("avg_cpu", "max_cpu") if c in train_clean.columns
        }
        self.selected_params_ = {
            "n_estimators": self.n_estimators,
            "max_samples": best_max_samples,
            "max_features": self.max_features,
            "n_train_rows": int(len(train_clean)),
            "validation_selection_log": val_selection_log,
        }
        self.is_fitted_ = True
        return self

    def compute_raw_scores(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.is_fitted_ or self.pipeline_ is None:
            raise RuntimeError("IsolationForestDetector must be fitted before scoring.")

        n = len(df)
        scores = np.full(n, np.nan, dtype=np.float64)
        signed_dev = np.full(n, np.nan, dtype=np.float64)
        directions = np.full(n, "insufficient_history", dtype=object)

        feat_df = df[self.feature_cols]
        valid_mask = feat_df.notna().all(axis=1).to_numpy()
        if np.any(valid_mask):
            valid_x = feat_df.loc[valid_mask]
            # Textbook Liu et al. (2008) anomaly score in (0, 1]; strictly positive, higher = more anomalous
            raw = -self.pipeline_.score_samples(valid_x)
            scores[valid_mask] = raw

            # Context deviation relative to recent 3-step rolling mean (strictly backward-looking)
            if "avg_cpu" in df.columns and "avg_cpu_roll_mean_3" in df.columns:
                dev = (
                    df.loc[valid_mask, "avg_cpu"].to_numpy(dtype=np.float64)
                    - df.loc[valid_mask, "avg_cpu_roll_mean_3"].to_numpy(dtype=np.float64)
                )
                signed_dev[valid_mask] = dev
                dirs = np.where(dev >= 0.0, "surge", "drop")
                directions[valid_mask] = dirs
            else:
                directions[valid_mask] = "multivariate"

        return scores, signed_dev, directions


class RollingMADDetector(BaseAnomalyDetector):
    """Causal per-VM rolling median & MAD statistical anomaly detector.

    Computes rolling median and MAD strictly over past contiguous observations
    `[t - window .. t - 1]` per VM without ever crossing missing timestamp gaps.
    The minimum MAD floor is fitted strictly on the training split to prevent
    division-by-zero on constant/flat CPU segments.
    """

    detector_name = "rolling_mad"

    def __init__(
        self,
        window_steps: int = 12,
        min_periods: int = 6,
        mad_floor_quantile: float = 0.25,
        min_absolute_floor: float = 0.5,
        random_seed: int = 42,
    ) -> None:
        super().__init__(random_seed=random_seed)
        self.window_steps = int(window_steps)
        self.min_periods = int(min_periods)
        self.mad_floor_quantile = float(mad_floor_quantile)
        self.min_absolute_floor = float(min_absolute_floor)
        self.mad_floor_: float = float(min_absolute_floor)
        self.selected_params_: dict[str, Any] = {}

    @staticmethod
    def _compute_causal_rolling_stats(
        df: pd.DataFrame,
        window_steps: int,
        min_periods: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute strictly backward rolling median and scaled MAD within contiguous VM segments."""
        work = df[["vm_id", "step_index", "avg_cpu"]].copy()
        work["_orig_pos"] = np.arange(len(work))
        work = work.sort_values(["vm_id", "step_index"]).reset_index(drop=True)

        step_diff = work.groupby("vm_id")["step_index"].diff()
        work["_seg"] = (step_diff != 1).groupby(work["vm_id"]).cumsum()

        n = len(work)
        med_sorted = np.full(n, np.nan, dtype=np.float64)
        mad_sorted = np.full(n, np.nan, dtype=np.float64)

        # Group by contiguous segment so rolling windows NEVER cross missing timestamps
        for _, grp in work.groupby(["vm_id", "_seg"], sort=False):
            idxs = grp.index.to_numpy()
            vals = grp["avg_cpu"].to_numpy(dtype=np.float64)
            m = len(vals)
            if m <= min_periods:
                continue
            for i in range(min_periods, m):
                start = max(0, i - window_steps)
                past = vals[start:i]  # Strictly < i (causal past only!)
                valid_past = past[np.isfinite(past)]
                if len(valid_past) < min_periods:
                    continue
                med = float(np.median(valid_past))
                mad = float(np.median(np.abs(valid_past - med)))
                med_sorted[idxs[i]] = med
                mad_sorted[idxs[i]] = 1.4826 * mad

        # Map back to caller's original row order
        orig_pos = work["_orig_pos"].to_numpy()
        med_out = np.full(n, np.nan, dtype=np.float64)
        mad_out = np.full(n, np.nan, dtype=np.float64)
        med_out[orig_pos] = med_sorted
        mad_out[orig_pos] = mad_sorted
        return med_out, mad_out

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame | None = None,
        candidate_windows: Sequence[int] = (6, 12, 18),
    ) -> RollingMADDetector:
        """Fit MAD floor strictly on training data; optionally select window on validation."""
        best_window = self.window_steps
        best_floor = self.min_absolute_floor
        best_metric = float("inf")
        val_log: list[dict[str, Any]] = []

        candidates = list(candidate_windows) if (val_df is not None and not val_df.empty) else [self.window_steps]
        for w in candidates:
            eff_min_p = min(self.min_periods, w)
            tr_med, tr_mad = self._compute_causal_rolling_stats(train_df, w, eff_min_p)
            pos_mads = tr_mad[np.isfinite(tr_mad) & (tr_mad > 0.0)]
            if len(pos_mads) > 0:
                floor_w = max(
                    self.min_absolute_floor,
                    float(np.quantile(pos_mads, self.mad_floor_quantile)),
                )
            else:
                floor_w = self.min_absolute_floor

            if val_df is not None and not val_df.empty:
                # Compute rolling stats using train+val ONLY (strictly no future beyond val)
                # and evaluate strictly on validation rows!
                combined_tv = pd.concat([train_df, val_df], ignore_index=True)
                comb_med, comb_mad = self._compute_causal_rolling_stats(combined_tv, w, eff_min_p)
                val_slice = slice(len(train_df), len(combined_tv))
                v_med = comb_med[val_slice]
                v_mad = comb_mad[val_slice]
                v_cpu = val_df["avg_cpu"].to_numpy(dtype=np.float64)
                valid_v = np.isfinite(v_med) & np.isfinite(v_mad) & np.isfinite(v_cpu)
                if np.any(valid_v):
                    z_v = np.abs(v_cpu[valid_v] - v_med[valid_v]) / np.maximum(v_mad[valid_v], floor_w)
                    # Select window balancing coverage and well-behaved tail dispersion (IQR-normalized p95)
                    p95 = float(np.percentile(z_v, 95))
                    med_z = float(np.median(z_v))
                    # Also penalize excessive missing history
                    missing_frac = 1.0 - float(np.mean(valid_v))
                    criterion = abs(p95 - 3.5) + 10.0 * missing_frac
                    val_log.append(
                        {
                            "window_steps": w,
                            "mad_floor": round(floor_w, 6),
                            "val_coverage_pct": round(100.0 * float(np.mean(valid_v)), 2),
                            "val_median_z": round(med_z, 4),
                            "val_p95_z": round(p95, 4),
                            "selection_criterion": round(criterion, 4),
                        }
                    )
                    if criterion < best_metric:
                        best_metric = criterion
                        best_window = w
                        best_floor = floor_w
            else:
                best_window = w
                best_floor = floor_w

        self.window_steps = int(best_window)
        self.min_periods = min(self.min_periods, self.window_steps)
        self.mad_floor_ = float(best_floor)
        self.selected_params_ = {
            "window_steps": self.window_steps,
            "min_periods": self.min_periods,
            "mad_floor": self.mad_floor_,
            "validation_selection_log": val_log,
        }
        self.is_fitted_ = True
        return self

    def compute_raw_scores(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.is_fitted_:
            raise RuntimeError("RollingMADDetector must be fitted before scoring.")

        med, mad = self._compute_causal_rolling_stats(df, self.window_steps, self.min_periods)
        cpu = df["avg_cpu"].to_numpy(dtype=np.float64)
        valid = np.isfinite(med) & np.isfinite(mad) & np.isfinite(cpu)

        n = len(df)
        scores = np.full(n, np.nan, dtype=np.float64)
        signed_dev = np.full(n, np.nan, dtype=np.float64)
        directions = np.full(n, "insufficient_history", dtype=object)

        if np.any(valid):
            dev = cpu[valid] - med[valid]
            denom = np.maximum(mad[valid], self.mad_floor_)
            scores[valid] = np.abs(dev) / denom
            signed_dev[valid] = dev
            directions[valid] = np.where(dev >= 0.0, "surge", "drop")

        return scores, signed_dev, directions


class ForecastResidualDetector(BaseAnomalyDetector):
    """Causal 1-step-ahead forecast-residual anomaly detector.

    Causal alignment guarantee:
    - Fits candidate h=1 forecasters (Ridge, XGBoost) STRICTLY on training pairs
      (X_{v, s}, y_{v, s+1}) where BOTH s and s+1 lie inside `train_df`
      (i.e. input step s <= train_step_max - 1 so target step s+1 <= train_step_max).
    - Selects the best point forecaster strictly by Validation RMSE (never Test).
    - When scoring any DataFrame `df`, predicts y_hat_{v, t} strictly from row (v, t-1)
      and scores observation (v, t) by `|avg_cpu_{v, t} - y_hat_{v, t}|`.
      If row (v, t-1) is absent or has incomplete features, row (v, t) gets NaN.
    """

    detector_name = "forecast_residual"

    def __init__(
        self,
        feature_cols: Sequence[str] | None = None,
        random_seed: int = 42,
    ) -> None:
        super().__init__(random_seed=random_seed)
        self.feature_cols = list(feature_cols) if feature_cols is not None else list(ANOMALY_FEATURE_COLS)
        self.forecaster_: Any = None
        self.selected_model_name_: str = ""
        self.selected_params_: dict[str, Any] = {}

    def _prepare_supervised_h1(
        self, df: pd.DataFrame, max_target_step: int | None = None
    ) -> pd.DataFrame:
        req = self.feature_cols + ["target_h1", "step_index", "vm_id"]
        sub = df[req].dropna().copy()
        if max_target_step is not None:
            # Strict causality: input step s predicts target at s + 1 <= max_target_step
            sub = sub[sub["step_index"] <= max_target_step - 1]
        return sub

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame | None = None,
    ) -> ForecastResidualDetector:
        """Fit candidate h=1 forecasters strictly on train_df; select winner on val_df."""
        train_max_step = int(train_df["step_index"].max())
        train_sup = self._prepare_supervised_h1(train_df, max_target_step=train_max_step)
        if len(train_sup) < 10:
            raise ValueError(
                f"Insufficient valid h=1 training pairs ({len(train_sup)}) for ForecastResidualDetector."
            )

        candidates: dict[str, Any] = {
            "Ridge_a1.0": LinearRegressionForecaster(alpha=1.0, random_state=self.random_seed),
            "Ridge_a10.0": LinearRegressionForecaster(alpha=10.0, random_state=self.random_seed),
            "XGBoost_d4_lr0.05": XGBoostForecaster(
                n_estimators=120,
                max_depth=4,
                learning_rate=0.05,
                random_state=self.random_seed,
            ),
            "XGBoost_d5_lr0.05": XGBoostForecaster(
                n_estimators=150,
                max_depth=5,
                learning_rate=0.05,
                random_state=self.random_seed,
            ),
        }

        val_sup = (
            self._prepare_supervised_h1(val_df, max_target_step=int(val_df["step_index"].max()))
            if (val_df is not None and not val_df.empty)
            else pd.DataFrame()
        )

        best_name = ""
        best_model: Any = None
        best_rmse = float("inf")
        val_log: list[dict[str, Any]] = []

        x_tr = train_sup[self.feature_cols]
        y_tr = train_sup["target_h1"]

        for name, model in candidates.items():
            model.fit(x_tr, y_tr)
            if not val_sup.empty:
                preds = np.clip(model.predict(val_sup[self.feature_cols]), 0.0, 100.0)
                metrics = calculate_regression_metrics(val_sup["target_h1"].to_numpy(), preds)
                val_log.append(
                    {
                        "candidate": name,
                        "val_rmse": round(float(metrics["rmse"]), 6),
                        "val_mae": round(float(metrics["mae"]), 6),
                        "val_r2": round(float(metrics["r2"]), 6),
                    }
                )
                if metrics["rmse"] < best_rmse:
                    best_rmse = float(metrics["rmse"])
                    best_name = name
                    best_model = model
            elif best_model is None:
                best_name = name
                best_model = model

        self.forecaster_ = best_model
        self.selected_model_name_ = best_name
        self.selected_params_ = {
            "selected_forecaster": best_name,
            "train_max_input_step": int(train_sup["step_index"].max()),
            "train_max_target_step": int(train_sup["step_index"].max()) + 1,
            "n_train_pairs": int(len(train_sup)),
            "validation_rmse": round(best_rmse, 6) if np.isfinite(best_rmse) else None,
            "validation_selection_log": val_log,
        }
        self.is_fitted_ = True
        return self

    def compute_raw_scores(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Score each row (vm_id, t) using causal prediction made at contiguous step (vm_id, t - 1)."""
        if not self.is_fitted_ or self.forecaster_ is None:
            raise RuntimeError("ForecastResidualDetector must be fitted before scoring.")

        n = len(df)
        scores = np.full(n, np.nan, dtype=np.float64)
        signed_dev = np.full(n, np.nan, dtype=np.float64)
        directions = np.full(n, "insufficient_history", dtype=object)

        # Generate predictions from rows that have complete backward features at step s -> target s + 1
        valid_feat_mask = df[self.feature_cols].notna().all(axis=1).to_numpy()
        if not np.any(valid_feat_mask):
            return scores, signed_dev, directions

        pred_source = df.loc[valid_feat_mask, ["vm_id", "step_index"]].copy()
        preds = np.clip(
            self.forecaster_.predict(df.loc[valid_feat_mask, self.feature_cols]),
            0.0,
            100.0,
        )
        pred_source["target_step_index"] = pred_source["step_index"].astype("int64") + 1
        pred_source["predicted_avg_cpu"] = preds.astype("float64")
        pred_lookup = pred_source[["vm_id", "target_step_index", "predicted_avg_cpu"]].drop_duplicates(
            subset=["vm_id", "target_step_index"], keep="first"
        )

        # Align predictions strictly onto target rows (vm_id, step_index == target_step_index)
        target_frame = pd.DataFrame(
            {
                "_orig_pos": np.arange(n),
                "vm_id": df["vm_id"].to_numpy(),
                "target_step_index": df["step_index"].astype("int64").to_numpy(),
                "avg_cpu": df["avg_cpu"].astype("float64").to_numpy(),
            }
        )
        merged = target_frame.merge(
            pred_lookup,
            on=["vm_id", "target_step_index"],
            how="left",
            validate="many_to_one",
        )
        valid_res = merged["predicted_avg_cpu"].notna() & merged["avg_cpu"].notna()
        if valid_res.any():
            pos = merged.loc[valid_res, "_orig_pos"].to_numpy()
            res = (
                merged.loc[valid_res, "avg_cpu"].to_numpy(dtype=np.float64)
                - merged.loc[valid_res, "predicted_avg_cpu"].to_numpy(dtype=np.float64)
            )
            scores[pos] = np.abs(res)
            signed_dev[pos] = res
            directions[pos] = np.where(res >= 0.0, "surge", "drop")

        return scores, signed_dev, directions
