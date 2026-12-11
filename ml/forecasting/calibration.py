"""Leakage-Safe Conformal Uncertainty Calibration for Cloud Workload Forecasting.

Implements finite-sample conformal prediction methods calibrated strictly on
chronologically held-out pre-test calibration data (never test residuals):

1. SplitConformalResidualCalibrator:
   Symmetric split-conformal prediction intervals around any point forecaster:
       r_i = |y_i - y_hat(x_i)|
       q_hat = k-th order statistic of r_cal, where k = ceil((n + 1) * (1 - alpha))
       Interval = [clip(y_hat - q_hat, 0, 100), clip(y_hat + q_hat, 0, 100)]

2. CQRCalibrator (Conformalized Quantile Regression — Romano, Patterson & Candes, 2019):
   Adaptive heteroscedastic conformal intervals around any quantile forecaster:
       E_i = max(q_lo(x_i) - y_i, y_i - q_hi(x_i))
       Q_hat = k-th order statistic of E_cal, where k = ceil((n + 1) * (1 - alpha))
       Interval = [clip(q_lo - Q_hat, 0, 100), clip(q_hi + Q_hat, 0, 100)]
   Crucially, Q_hat can be negative when raw quantile predictions over-cover,
   tightening overly conservative bands toward the nominal coverage target.

3. Timestamp-Block Dependence-Aware Sensitivity Analysis:
   Because multiple VMs observed at the same timestamp share cluster/time shocks,
   every calibrator explicitly tracks BOTH n_calibration_samples (VM-level rows)
   AND n_calibration_timestamps (distinct time steps), and provides a timestamp-block
   sensitivity quantile computed across timestamp-level score summaries.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ml.forecasting.models import BaseForecaster, QuantileXGBoostForecaster


def conformal_finite_sample_quantile(scores: np.ndarray | list[float], alpha: float) -> float:
    """Compute the exact finite-sample split-conformal quantile at miscoverage level alpha.

    Uses the standard finite-sample order-statistic convention (Vovk et al., 2005;
    Romano et al., 2019):
        k = ceil((n + 1) * (1 - alpha))
    - If 1 <= k <= n: returns sorted_scores[k - 1] (one-based k to zero-based k - 1).
    - If k > n: returns float("inf") because n calibration points are insufficient to
      guarantee (1 - alpha) finite-sample coverage with any finite order statistic.

    Args:
        scores: 1D array of finite calibration non-conformity scores (may be negative for CQR).
        alpha: Target miscoverage rate strictly in (0, 1).

    Returns:
        Finite-sample conformal quantile threshold q_hat (or float("inf") when k > n).
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be strictly in (0, 1), got {alpha}.")

    arr = np.asarray(scores, dtype=float)
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError("scores must be a non-empty 1D array.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("scores must contain only finite numeric values (no NaN or +/-inf).")

    n = len(arr)
    sorted_scores = np.sort(arr)
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        return float("inf")
    idx = max(k - 1, 0)
    return float(sorted_scores[idx])


def compute_timestamp_block_sensitivity(
    scores: np.ndarray,
    timestamps: np.ndarray,
    alpha: float,
) -> dict[str, Any]:
    """Dependence-aware timestamp-block sensitivity analysis across distinct calibration timestamps.

    Within each calibration timestamp t, computes the empirical (1 - alpha) quantile of
    VM-level conformity scores s_t, then summarizes across the T distinct timestamps.
    Preserves full floating-point precision internally (rounding is deferred to display).
    This is explicitly a sensitivity diagnostic (NOT a formal i.i.d. coverage guarantee).
    """
    arr = np.asarray(scores, dtype=float)
    ts = np.asarray(timestamps)
    if len(arr) != len(ts):
        raise ValueError("scores and timestamps must have equal length.")

    unique_ts = np.unique(ts)
    per_ts_quantiles: list[float] = []
    for t in unique_ts:
        ts_scores = arr[ts == t]
        if len(ts_scores) > 0:
            per_ts_quantiles.append(conformal_finite_sample_quantile(ts_scores, alpha=alpha))

    q_arr = np.asarray(per_ts_quantiles, dtype=float)
    if not np.all(np.isfinite(q_arr)):
        block_conformal_q = float("inf")
    else:
        block_conformal_q = conformal_finite_sample_quantile(q_arr, alpha=alpha)

    finite_q = q_arr[np.isfinite(q_arr)]
    block_median_q = float(np.median(finite_q)) if len(finite_q) > 0 else float("inf")
    block_mean_q = float(np.mean(finite_q)) if len(finite_q) > 0 else float("inf")
    block_std_q = float(np.std(finite_q, ddof=1)) if len(finite_q) > 1 else 0.0
    block_min_q = float(np.min(finite_q)) if len(finite_q) > 0 else float("inf")
    block_max_q = float(np.max(finite_q)) if len(finite_q) > 0 else float("inf")

    return {
        "n_distinct_timestamps": int(len(unique_ts)),
        "per_timestamp_quantile_mean": block_mean_q,
        "per_timestamp_quantile_median": block_median_q,
        "per_timestamp_quantile_std": block_std_q,
        "per_timestamp_quantile_min": block_min_q,
        "per_timestamp_quantile_max": block_max_q,
        "timestamp_block_conformal_q": block_conformal_q,
        "note": (
            "Dependence-aware sensitivity analysis across distinct calibration timestamps; "
            "not a formal finite-sample guarantee under temporal autocorrelation."
        ),
    }


def calculate_interval_metrics(
    y_true: np.ndarray | list[float],
    lower: np.ndarray | list[float],
    upper: np.ndarray | list[float],
    nominal_coverage: float = 0.80,
    timestamps: np.ndarray | list[int] | None = None,
) -> dict[str, Any]:
    """Calculate comprehensive interval coverage, width, calibration error, and Winkler score.

    Args:
        y_true: Ground-truth target values.
        lower: Predicted interval lower bounds (must satisfy lower <= upper).
        upper: Predicted interval upper bounds.
        nominal_coverage: Target coverage probability in (0, 1) (e.g., 0.80 or 0.90).
        timestamps: Optional step_index array for per-timestamp coverage stability stats.
    """
    yt = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)

    if len(yt) == 0:
        raise ValueError("Cannot evaluate interval metrics on empty arrays.")
    if not (len(yt) == len(lo) == len(hi)):
        raise ValueError("y_true, lower, and upper must have identical lengths.")
    if not (0.0 < nominal_coverage < 1.0):
        raise ValueError(f"nominal_coverage must be in (0, 1), got {nominal_coverage}.")
    if np.any(lo > hi + 1e-7):
        raise ValueError("Invalid interval: found lower bound strictly greater than upper bound.")

    alpha = 1.0 - nominal_coverage
    covered = (yt >= lo - 1e-9) & (yt <= hi + 1e-9)
    below = yt < lo - 1e-9
    above = yt > hi + 1e-9

    picp_pct = float(np.mean(covered) * 100.0)
    nominal_pct = float(nominal_coverage * 100.0)
    test_cov_err_pct = abs(picp_pct - nominal_pct)
    signed_test_cov_err_pct = picp_pct - nominal_pct
    widths = hi - lo
    mpiw = float(np.mean(widths))

    # Proper Winkler interval score (lower is better)
    lower_penalty = (2.0 / alpha) * np.maximum(0.0, lo - yt)
    upper_penalty = (2.0 / alpha) * np.maximum(0.0, yt - hi)
    winkler = float(np.mean(widths + lower_penalty + upper_penalty))

    result: dict[str, Any] = {
        "nominal_coverage_pct": round(nominal_pct, 2),
        "picp_coverage_pct": round(picp_pct, 2),
        "test_coverage_error_pct": round(test_cov_err_pct, 2),
        "signed_test_coverage_error_pct": round(signed_test_cov_err_pct, 2),
        "below_lower_pct": round(float(np.mean(below) * 100.0), 2),
        "above_upper_pct": round(float(np.mean(above) * 100.0), 2),
        "mpiw_width": round(mpiw, 4),
        "median_width": round(float(np.median(widths)), 4),
        "winkler_score": round(winkler, 4),
        "n_eval_samples": int(len(yt)),
    }

    if timestamps is not None:
        ts = np.asarray(timestamps)
        unique_ts = np.unique(ts)
        ts_covs = [float(np.mean(covered[ts == t]) * 100.0) for t in unique_ts]
        result["n_eval_timestamps"] = int(len(unique_ts))
        result["per_timestamp_picp_mean_pct"] = round(float(np.mean(ts_covs)), 2)
        result["per_timestamp_picp_std_pct"] = round(
            float(np.std(ts_covs, ddof=1)) if len(ts_covs) > 1 else 0.0, 2
        )
        result["per_timestamp_picp_min_pct"] = round(float(np.min(ts_covs)), 2)
        result["per_timestamp_picp_max_pct"] = round(float(np.max(ts_covs)), 2)

    return result


@dataclass
class CalibrationMetadata:
    """Audit metadata recorded during conformal calibration (full internal precision)."""

    method: str
    horizon_steps: int
    nominal_coverage: float
    alpha: float
    quantile_correction: float
    n_calibration_samples: int
    n_calibration_timestamps: int
    quantile_levels: dict[str, float] = field(default_factory=dict)
    timestamp_block_sensitivity: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "method": self.method,
            "horizon_steps": int(self.horizon_steps),
            "nominal_coverage_pct": round(self.nominal_coverage * 100.0, 2),
            "alpha": float(self.alpha),
            "quantile_correction": float(self.quantile_correction),
            "n_calibration_samples": int(self.n_calibration_samples),
            "n_calibration_timestamps": int(self.n_calibration_timestamps),
            "timestamp_block_sensitivity": self.timestamp_block_sensitivity,
        }
        if self.quantile_levels:
            d["quantile_levels"] = dict(self.quantile_levels)
        return d


class SplitConformalResidualCalibrator:
    """Split-conformal symmetric residual interval calibrator for any point forecaster."""

    def __init__(
        self,
        point_model: BaseForecaster,
        horizon_steps: int,
        lower_clip: float = 0.0,
        upper_clip: float = 100.0,
    ) -> None:
        self.point_model = point_model
        self.horizon_steps = int(horizon_steps)
        self.lower_clip = lower_clip
        self.upper_clip = upper_clip
        self.q_hat: float | None = None
        self.q_hat_block_conservative: float | None = None
        self.alpha: float | None = None
        self.metadata: CalibrationMetadata | None = None

    def calibrate(
        self,
        X_cal: pd.DataFrame | np.ndarray,
        y_cal: pd.Series | np.ndarray,
        alpha: float = 0.20,
        timestamps_cal: pd.Series | np.ndarray | None = None,
    ) -> CalibrationMetadata:
        """Calibrate residual half-width strictly on held-out calibration data."""
        yt = np.asarray(y_cal, dtype=float)
        yp = self.point_model.predict(X_cal)
        residuals = np.abs(yt - yp)

        q_hat = conformal_finite_sample_quantile(residuals, alpha=alpha)
        self.q_hat = q_hat
        self.alpha = alpha

        block_sens: dict[str, Any] = {}
        n_ts = 0
        if timestamps_cal is not None:
            ts_arr = np.asarray(timestamps_cal)
            n_ts = int(len(np.unique(ts_arr)))
            block_sens = compute_timestamp_block_sensitivity(residuals, ts_arr, alpha=alpha)
            self.q_hat_block_conservative = float(block_sens["timestamp_block_conformal_q"])

        self.metadata = CalibrationMetadata(
            method="split_conformal_residual",
            horizon_steps=self.horizon_steps,
            nominal_coverage=1.0 - alpha,
            alpha=alpha,
            quantile_correction=q_hat,
            n_calibration_samples=int(len(yt)),
            n_calibration_timestamps=n_ts,
            timestamp_block_sensitivity=block_sens,
        )
        return self.metadata

    def predict_interval(
        self,
        X: pd.DataFrame | np.ndarray,
        use_block_conservative_q: bool = False,
    ) -> dict[str, np.ndarray]:
        """Generate calibrated prediction intervals guaranteed to satisfy lower <= upper."""
        if self.q_hat is None:
            raise RuntimeError("Calibrator must be fitted via calibrate() before predicting.")

        q_use = (
            self.q_hat_block_conservative
            if (use_block_conservative_q and self.q_hat_block_conservative is not None)
            else self.q_hat
        )
        point = np.clip(self.point_model.predict(X), self.lower_clip, self.upper_clip)

        # Finite-sample k > n convention: +inf yields the full valid CPU domain [0, 100]
        if math.isinf(q_use) and q_use > 0:
            lower = np.full_like(point, self.lower_clip, dtype=float)
            upper = np.full_like(point, self.upper_clip, dtype=float)
            return {
                "point": point,
                "lower": lower,
                "upper": upper,
                "width": upper - lower,
            }

        lower = np.clip(point - q_use, self.lower_clip, self.upper_clip)
        upper = np.clip(point + q_use, self.lower_clip, self.upper_clip)
        lower = np.minimum(lower, upper)
        return {
            "point": point,
            "lower": lower,
            "upper": upper,
            "width": upper - lower,
        }


class CQRCalibrator:
    """Conformalized Quantile Regression (Romano, Patterson & Candes, 2019).

    Computes CQR non-conformity scores:
        E_i = max(q_lo(x_i) - y_i, y_i - q_hi(x_i))
    and applies the finite-sample conformal shift Q_hat to [q_lo - Q_hat, q_hi + Q_hat].
    """

    def __init__(
        self,
        quantile_model: QuantileXGBoostForecaster,
        horizon_steps: int,
        lower_clip: float = 0.0,
        upper_clip: float = 100.0,
    ) -> None:
        self.quantile_model = quantile_model
        self.horizon_steps = int(horizon_steps)
        self.lower_clip = lower_clip
        self.upper_clip = upper_clip
        self.q_hat: float | None = None
        self.q_hat_block_conservative: float | None = None
        self.alpha: float | None = None
        self.metadata: CalibrationMetadata | None = None

    @staticmethod
    def compute_conformity_scores(
        y_true: np.ndarray | list[float],
        q_low: np.ndarray | list[float],
        q_high: np.ndarray | list[float],
    ) -> np.ndarray:
        """Exact CQR conformity score E_i = max(q_low_i - y_i, y_i - q_high_i)."""
        yt = np.asarray(y_true, dtype=float)
        lo = np.asarray(q_low, dtype=float)
        hi = np.asarray(q_high, dtype=float)
        return np.maximum(lo - yt, yt - hi)

    def calibrate(
        self,
        X_cal: pd.DataFrame | np.ndarray,
        y_cal: pd.Series | np.ndarray,
        alpha: float = 0.20,
        timestamps_cal: pd.Series | np.ndarray | None = None,
    ) -> CalibrationMetadata:
        """Calibrate CQR shift Q_hat strictly on held-out calibration data."""
        yt = np.asarray(y_cal, dtype=float)
        raw_q = self.quantile_model.predict_quantiles(X_cal)
        q_low = raw_q.get("q_low", raw_q["p10"])
        q_high = raw_q.get("q_high", raw_q["p90"])
        scores = self.compute_conformity_scores(yt, q_low, q_high)

        q_hat = conformal_finite_sample_quantile(scores, alpha=alpha)
        self.q_hat = q_hat
        self.alpha = alpha

        block_sens: dict[str, Any] = {}
        n_ts = 0
        if timestamps_cal is not None:
            ts_arr = np.asarray(timestamps_cal)
            n_ts = int(len(np.unique(ts_arr)))
            block_sens = compute_timestamp_block_sensitivity(scores, ts_arr, alpha=alpha)
            self.q_hat_block_conservative = float(block_sens["timestamp_block_conformal_q"])

        alpha_lo, alpha_med, alpha_hi = self.quantile_model.get_quantile_levels()
        self.metadata = CalibrationMetadata(
            method="conformalized_quantile_regression",
            horizon_steps=self.horizon_steps,
            nominal_coverage=1.0 - alpha,
            alpha=alpha,
            quantile_correction=q_hat,
            n_calibration_samples=int(len(yt)),
            n_calibration_timestamps=n_ts,
            quantile_levels={
                "alpha_low": alpha_lo,
                "alpha_median": alpha_med,
                "alpha_high": alpha_hi,
            },
            timestamp_block_sensitivity=block_sens,
        )
        return self.metadata

    def predict_interval(
        self,
        X: pd.DataFrame | np.ndarray,
        use_block_conservative_q: bool = False,
    ) -> dict[str, np.ndarray]:
        """Generate CQR-calibrated intervals strictly enforcing 0 <= lower <= upper <= 100."""
        if self.q_hat is None:
            raise RuntimeError("CQRCalibrator must be fitted via calibrate() before predicting.")

        q_use = (
            self.q_hat_block_conservative
            if (use_block_conservative_q and self.q_hat_block_conservative is not None)
            else self.q_hat
        )
        raw_q = self.quantile_model.predict_quantiles(X)
        q_low = raw_q.get("q_low", raw_q["p10"])
        q_high = raw_q.get("q_high", raw_q["p90"])

        # Handle infinite conformal quantile BEFORE any arithmetic to avoid (-inf + inf)/2 NaN
        if math.isinf(q_use) and q_use > 0:
            lower = np.full_like(q_low, self.lower_clip, dtype=float)
            upper = np.full_like(q_high, self.upper_clip, dtype=float)
            point = np.clip(raw_q["p50"], lower, upper)
            return {
                "point": point,
                "lower": lower,
                "upper": upper,
                "width": upper - lower,
                "raw_lower": q_low,
                "raw_upper": q_high,
            }

        raw_lo = np.clip(q_low - q_use, self.lower_clip, self.upper_clip)
        raw_hi = np.clip(q_high + q_use, self.lower_clip, self.upper_clip)

        # Guard against inversion when negative q_hat exceeds half raw width on narrow points
        midpoint = np.clip(0.5 * (raw_lo + raw_hi), self.lower_clip, self.upper_clip)
        lower = np.minimum(raw_lo, midpoint)
        upper = np.maximum(raw_hi, midpoint)
        point = np.clip(raw_q["p50"], lower, upper)

        return {
            "point": point,
            "lower": lower,
            "upper": upper,
            "width": upper - lower,
            "raw_lower": q_low,
            "raw_upper": q_high,
        }


@dataclass
class CalibratedForecasterBundle:
    """Serializable per-horizon bundle for downstream Phase 2 uncertainty-aware optimization."""

    horizon_steps: int
    feature_cols: list[str]
    selected_point_model_name: str
    point_model: BaseForecaster
    split_conformal_80: SplitConformalResidualCalibrator
    split_conformal_90: SplitConformalResidualCalibrator
    cqr_80: CQRCalibrator
    cqr_90: CQRCalibrator
    split_boundaries: dict[str, int]
    metadata: dict[str, Any] = field(default_factory=dict)

    def save(self, path: Path | str) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out_path)

    @classmethod
    def load(cls, path: Path | str) -> CalibratedForecasterBundle:
        obj = joblib.load(Path(path))
        if not isinstance(obj, cls):
            raise TypeError(f"Expected CalibratedForecasterBundle, got {type(obj)}")
        return obj
