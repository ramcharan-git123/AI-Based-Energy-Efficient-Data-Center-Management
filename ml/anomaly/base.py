"""Base contracts, split helpers, and optimization integration interface for anomaly detection.

Design principles:
- Strict separation of concerns: anomaly detectors produce continuous anomaly scores,
  calibrated [0, 1] severities, thresholds, and boolean flags. They NEVER make server
  shutdown or VM migration decisions (those belong exclusively to the optimization layer).
- Strict leakage prevention: chronological 4-way purged splits guarantee zero overlap
  between training, validation, threshold calibration, and test windows.
- Missing-value honesty: observations lacking required contiguous history retain NaN
  scores and `is_anomaly=False` rather than fabricated/imputed values.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from ml.forecasting.calibration import conformal_finite_sample_quantile
from ml.forecasting.split import CalibratedSplitBoundaries

# Required standardized columns for machine-readable anomaly output tables
ANOMALY_OUTPUT_COLUMNS: list[str] = [
    "vm_id",
    "timestamp",
    "step_index",
    "avg_cpu",
    "detector_name",
    "anomaly_score",
    "anomaly_severity",
    "threshold",
    "is_anomaly",
    "direction",
    "signed_deviation",
    "min_cpu",
    "max_cpu",
    "cpu_delta_1",
    "cpu_spread",
    "vm_category",
    "vm_vcpu",
    "vm_ram_gb",
    "split",
]


@dataclass(frozen=True)
class AnomalySignal:
    """Clean, minimal interface consumed by the downstream multi-objective optimizer.

    Intentionally excludes any cluster mutation or host shutdown controls.
    """

    vm_id: str
    timestamp: int
    anomaly_score: float
    anomaly_severity: float
    is_anomaly: bool
    detector_name: str = ""
    direction: str = "normal"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SeverityCalibrationParams:
    """Calibration parameters mapping raw anomaly scores monotonically into [0, 1]."""

    threshold: float
    median_cal: float
    scale_cal: float
    target_tail_rate: float
    n_cal_rows: int
    n_cal_timestamps: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_expanded_10part_split_boundaries(
    df: pd.DataFrame,
    cohort_b_cutoff_step: int = 244,
    purge_gap_steps: int = 6,
    time_col: str = "step_index",
) -> CalibratedSplitBoundaries:
    """Construct strict 4-way purged chronological split boundaries for the 10-partition dataset.

    Guarantees:
    - Train ends at or before `cohort_b_cutoff_step` so Cohort B's training-period selection
      cannot leak into validation, calibration, or test splits.
    - Purge gaps of `purge_gap_steps` (default 6 = 30 min) separate every adjacent split:
        train_step_max + purge_gap_steps < val_step_min
        val_step_max   + purge_gap_steps < cal_step_min
        cal_step_max   + purge_gap_steps < test_step_min
    """
    if purge_gap_steps < 1:
        raise ValueError(f"purge_gap_steps must be >= 1, got {purge_gap_steps}")

    unique_steps = sorted(int(s) for s in df[time_col].dropna().unique())
    if not unique_steps:
        raise ValueError("DataFrame has no valid time steps.")

    # Start supervised training at first step with full 3-step lag availability (step >= 3 if present)
    step_min = min(unique_steps)
    step_max = max(unique_steps)
    train_min = 3 if (3 in unique_steps and step_max >= 30) else step_min
    train_max = min(cohort_b_cutoff_step, step_max)

    # Check if synthetic compact dataset (fewer steps than 10-partition trace)
    remaining_after_train = [s for s in unique_steps if s > train_max + purge_gap_steps]
    min_needed_post_train = 3 + 2 * purge_gap_steps
    if len(remaining_after_train) < min_needed_post_train:
        # Fallback proportional 4-way purged split for compact unit-test fixtures
        usable = len(unique_steps) - 3 * purge_gap_steps
        if usable < 4:
            raise ValueError(
                f"Insufficient unique steps ({len(unique_steps)}) for 4-way purged split "
                f"with purge_gap_steps={purge_gap_steps}."
            )
        n_train = max(1, int(usable * 0.50))
        n_val = max(1, int(usable * 0.16))
        n_cal = max(1, int(usable * 0.16))
        train_min = unique_steps[0]
        train_max = unique_steps[n_train - 1]
        val_cands = [s for s in unique_steps if s > train_max + purge_gap_steps]
        val_min = val_cands[0]
        val_max = val_cands[min(n_val - 1, len(val_cands) - 1)]
        cal_cands = [s for s in unique_steps if s > val_max + purge_gap_steps]
        cal_min = cal_cands[0]
        cal_max = cal_cands[min(n_cal - 1, len(cal_cands) - 1)]
        test_cands = [s for s in unique_steps if s > cal_max + purge_gap_steps]
        if not test_cands:
            raise ValueError("Insufficient steps for test split after purge gaps.")
        test_min, test_max = test_cands[0], test_cands[-1]
    else:
        # Partition post-training timeline cleanly into Val (~30%), Cal (~30%), Test (~40%) with purge gaps
        post_usable = len(remaining_after_train) - 2 * purge_gap_steps
        n_val = max(1, int(post_usable * 0.315))
        n_cal = max(1, int(post_usable * 0.315))
        val_min = remaining_after_train[0]
        val_max = remaining_after_train[n_val - 1]

        cal_cands = [s for s in remaining_after_train if s > val_max + purge_gap_steps]
        cal_min = cal_cands[0]
        cal_max = cal_cands[min(n_cal - 1, len(cal_cands) - 1)]

        test_cands = [s for s in cal_cands if s > cal_max + purge_gap_steps]
        if not test_cands:
            raise ValueError("Insufficient steps for test split after calibration purge gap.")
        test_min = test_cands[0]
        test_max = test_cands[-1]

    assert train_max + purge_gap_steps < val_min, "Purge gap violated between train and val."
    assert val_max + purge_gap_steps < cal_min, "Purge gap violated between val and cal."
    assert cal_max + purge_gap_steps < test_min, "Purge gap violated between cal and test."

    return CalibratedSplitBoundaries(
        train_step_min=train_min,
        train_step_max=train_max,
        val_step_min=val_min,
        val_step_max=val_max,
        cal_step_min=cal_min,
        cal_step_max=cal_max,
        test_step_min=test_min,
        test_step_max=test_max,
        purge_gap_steps=purge_gap_steps,
    )


def label_split_column(
    df: pd.DataFrame,
    boundaries: CalibratedSplitBoundaries,
    time_col: str = "step_index",
) -> pd.Series:
    """Assign chronological split label ('train', 'val', 'cal', 'test', 'purge', 'warmup')."""
    s = df[time_col]
    labels = pd.Series("purge", index=df.index, dtype="object")
    labels[s < boundaries.train_step_min] = "warmup"
    labels[(s >= boundaries.train_step_min) & (s <= boundaries.train_step_max)] = "train"
    labels[(s >= boundaries.val_step_min) & (s <= boundaries.val_step_max)] = "val"
    labels[(s >= boundaries.cal_step_min) & (s <= boundaries.cal_step_max)] = "cal"
    labels[(s >= boundaries.test_step_min) & (s <= boundaries.test_step_max)] = "test"
    return labels


def compute_severity_from_scores(
    scores: np.ndarray,
    cal_params: SeverityCalibrationParams,
) -> np.ndarray:
    """Map raw continuous anomaly scores monotonically into [0.0, 1.0].

    Mapping properties (fitted strictly on calibration data):
    - NaN scores -> 0.0 (no fabricated alarm on missing history).
    - Scores <= median_cal -> 0.0.
    - Scores in (median_cal, threshold] -> linear ramp in (0.0, 0.5].
    - Scores > threshold -> smooth saturating ramp 0.5 + 0.5 * (1 - exp(-(s - tau) / scale)) in (0.5, 1.0].
    - If threshold is +inf (insufficient calibration sample size), severity is 0.0 everywhere.
    """
    arr = np.asarray(scores, dtype=np.float64)
    out = np.zeros_like(arr, dtype=np.float64)
    if not np.isfinite(cal_params.threshold):
        return out

    finite = np.isfinite(arr)
    if not np.any(finite):
        return out

    vals = arr[finite]
    tau = cal_params.threshold
    med = cal_params.median_cal
    scale = max(cal_params.scale_cal, 1e-6)

    sev = np.zeros_like(vals, dtype=np.float64)
    below_tau = (vals > med) & (vals <= tau)
    if tau > med:
        sev[below_tau] = 0.5 * (vals[below_tau] - med) / (tau - med)

    above_tau = vals > tau
    sev[above_tau] = 0.5 + 0.5 * (1.0 - np.exp(-(vals[above_tau] - tau) / scale))
    out[finite] = np.clip(sev, 0.0, 1.0)
    return out


class BaseAnomalyDetector(ABC):
    """Abstract interface for leakage-safe workload anomaly detectors."""

    detector_name: str = "base"

    def __init__(self, random_seed: int = 42) -> None:
        self.random_seed = int(random_seed)
        self.calibration_params_: SeverityCalibrationParams | None = None
        self.is_fitted_: bool = False

    @abstractmethod
    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame | None = None) -> BaseAnomalyDetector:
        """Fit detector parameters strictly on training (and optional validation selection) data."""

    @abstractmethod
    def compute_raw_scores(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (raw_scores, signed_deviations, directions) aligned to `df.index`.

        Missing/insufficient-history rows must return NaN in `raw_scores` and
        `'insufficient_history'` in `directions`.
        """

    def calibrate_threshold(
        self,
        cal_df: pd.DataFrame,
        target_tail_rate: float = 0.05,
        time_col: str = "step_index",
        eval_mask: np.ndarray | None = None,
    ) -> SeverityCalibrationParams:
        """Calibrate detection threshold & severity scale strictly on the calibration split.

        Uses the finite-sample conformal quantile (ceil((n+1)*(1-alpha))-th order statistic)
        from `ml.forecasting.calibration.conformal_finite_sample_quantile` so threshold
        calibration never touches test data and preserves full float64 precision.

        When `eval_mask` is provided, `cal_df` may include strictly prior historical
        context rows (e.g., steps <= cal_step_max) so causal rolling/residual detectors
        have warm lookback context at the start of the calibration window, while ONLY
        rows where `eval_mask` is True are used to estimate the calibration quantile.
        """
        if not self.is_fitted_:
            raise RuntimeError(f"Detector '{self.detector_name}' must be fitted before calibration.")
        if not (0.0 < target_tail_rate < 1.0):
            raise ValueError(f"target_tail_rate must lie in (0, 1), got {target_tail_rate}")

        raw_scores, _, _ = self.compute_raw_scores(cal_df)
        if eval_mask is not None:
            mask_arr = np.asarray(eval_mask, dtype=bool)
            if len(mask_arr) != len(cal_df):
                raise ValueError("eval_mask length must match cal_df length.")
            sel_scores = raw_scores[mask_arr]
            sel_df = cal_df.loc[mask_arr]
        else:
            sel_scores = raw_scores
            sel_df = cal_df

        finite_mask = np.isfinite(sel_scores)
        valid_scores = sel_scores[finite_mask]
        if len(valid_scores) == 0:
            raise ValueError(f"No finite calibration scores produced by '{self.detector_name}'.")

        tau = conformal_finite_sample_quantile(valid_scores, alpha=target_tail_rate)
        median_cal = float(np.median(valid_scores))
        q99_cal = float(np.percentile(valid_scores, 99))
        iqr_cal = float(np.percentile(valid_scores, 75) - np.percentile(valid_scores, 25))
        scale_cal = max(q99_cal - tau if np.isfinite(tau) else iqr_cal, iqr_cal, 1e-3)

        n_cal_ts = (
            int(sel_df.loc[sel_df.index[finite_mask], time_col].nunique())
            if time_col in sel_df.columns
            else 0
        )

        self.calibration_params_ = SeverityCalibrationParams(
            threshold=float(tau),
            median_cal=median_cal,
            scale_cal=float(scale_cal),
            target_tail_rate=float(target_tail_rate),
            n_cal_rows=int(len(valid_scores)),
            n_cal_timestamps=n_cal_ts,
        )
        return self.calibration_params_

    def score_dataframe(
        self,
        df: pd.DataFrame,
        split_labels: pd.Series | None = None,
    ) -> pd.DataFrame:
        """Score a workload DataFrame and return standardized machine-readable anomaly outputs."""
        if not self.is_fitted_ or self.calibration_params_ is None:
            raise RuntimeError(
                f"Detector '{self.detector_name}' must be fitted and calibrated before scoring."
            )

        raw_scores, signed_dev, directions = self.compute_raw_scores(df)
        tau = self.calibration_params_.threshold
        severities = compute_severity_from_scores(raw_scores, self.calibration_params_)
        is_anom = np.isfinite(raw_scores) & (raw_scores > tau)

        # Refine direction labels for normal vs anomalous rows without touching insufficient_history
        final_dirs = np.array(directions, dtype=object)
        insufficient = ~np.isfinite(raw_scores)
        final_dirs[insufficient] = "insufficient_history"
        normal_valid = (~insufficient) & (~is_anom)
        final_dirs[normal_valid] = "normal"

        out = pd.DataFrame(
            {
                "vm_id": df["vm_id"].astype(str).to_numpy(),
                "timestamp": df["timestamp"].astype("int64").to_numpy(),
                "step_index": df["step_index"].astype("int64").to_numpy(),
                "avg_cpu": df["avg_cpu"].astype("float64").to_numpy(),
                "detector_name": self.detector_name,
                "anomaly_score": raw_scores.astype("float64"),
                "anomaly_severity": severities.astype("float64"),
                "threshold": float(tau),
                "is_anomaly": is_anom.astype(bool),
                "direction": final_dirs,
                "signed_deviation": signed_dev.astype("float64"),
                "min_cpu": df["min_cpu"].astype("float64").to_numpy()
                if "min_cpu" in df.columns
                else np.nan,
                "max_cpu": df["max_cpu"].astype("float64").to_numpy()
                if "max_cpu" in df.columns
                else np.nan,
                "cpu_delta_1": df["cpu_delta_1"].astype("float64").to_numpy()
                if "cpu_delta_1" in df.columns
                else np.nan,
                "cpu_spread": df["cpu_spread"].astype("float64").to_numpy()
                if "cpu_spread" in df.columns
                else np.nan,
                "vm_category": df["vm_category"].astype(str).to_numpy()
                if "vm_category" in df.columns
                else "Unknown",
                "vm_vcpu": df["vm_vcpu"].astype("float64").to_numpy()
                if "vm_vcpu" in df.columns
                else np.nan,
                "vm_ram_gb": df["vm_ram_gb"].astype("float64").to_numpy()
                if "vm_ram_gb" in df.columns
                else np.nan,
                "split": split_labels.astype(str).to_numpy()
                if split_labels is not None
                else "unassigned",
            }
        )
        return out[ANOMALY_OUTPUT_COLUMNS]

    def predict_signals(self, df: pd.DataFrame) -> list[AnomalySignal]:
        """Return lightweight AnomalySignal records for optimization integration."""
        scored = self.score_dataframe(df)
        return [
            AnomalySignal(
                vm_id=str(row.vm_id),
                timestamp=int(row.timestamp),
                anomaly_score=float(row.anomaly_score),
                anomaly_severity=float(row.anomaly_severity),
                is_anomaly=bool(row.is_anomaly),
                detector_name=str(row.detector_name),
                direction=str(row.direction),
            )
            for row in scored.itertuples(index=False)
        ]
