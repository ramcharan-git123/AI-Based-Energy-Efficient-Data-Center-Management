"""Unified Forecasting, Conformal Uncertainty & Anomaly Integration Interface (Phase 2 Task 7).

Provides the reusable data contract and leakage-safe alignment utilities bridging:
- Multi-horizon point forecasting (ml/forecasting/models.py)
- Conformal uncertainty calibration (ml/forecasting/calibration.py)
- Multi-method anomaly detection signals (ml/anomaly/)

Designed for direct, clean consumption by Task 8's multi-objective optimizer via
`UnifiedPredictionRecord` and `UnifiedForecastProvider`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.forecasting.calibration import conformal_finite_sample_quantile
from ml.forecasting.data import PHASE2_FEATURE_COLS
from ml.forecasting.split import CalibratedSplitBoundaries

ANOMALY_RAW_SCORE_COLS: list[str] = [
    "iforest_score",
    "rolling_mad_score",
    "forecast_residual_score",
]

ANOMALY_CONTEXT_FEATURE_COLS: list[str] = list(PHASE2_FEATURE_COLS) + list(ANOMALY_RAW_SCORE_COLS)

DETECTOR_NAME_TO_PREFIX: dict[str, str] = {
    "isolation_forest": "iforest",
    "rolling_mad": "rolling_mad",
    "forecast_residual": "forecast_residual",
}

UNIFIED_PREDICTION_COLUMNS: list[str] = [
    "cohort_id",
    "vm_id",
    "timestamp",
    "step_index",
    "horizon_steps",
    "horizon_minutes",
    "actual_cpu",
    "predicted_cpu",
    "lower_bound",
    "upper_bound",
    "uncertainty_width",
    "nominal_coverage",
    "selected_model",
    "calibration_method",
    "iforest_score",
    "rolling_mad_score",
    "forecast_residual_score",
    "iforest_severity",
    "rolling_mad_severity",
    "forecast_residual_severity",
    "combined_anomaly_severity",
    "combined_anomaly_threshold",
    "detector_vote_count",
    "anomaly_flag",
    "anomaly_direction",
    "vm_category",
    "vm_vcpu",
    "vm_ram_gb",
    "split",
]


@dataclass(frozen=True)
class UnifiedPredictionRecord:
    """Single VM-timestamp-horizon anomaly-informed calibrated prediction for Task 8 optimization."""

    cohort_id: str
    vm_id: str
    timestamp: int
    step_index: int
    horizon_steps: int
    horizon_minutes: int
    predicted_cpu: float
    lower_bound: float
    upper_bound: float
    uncertainty_width: float
    nominal_coverage: float
    selected_model: str
    calibration_method: str
    iforest_score: float
    rolling_mad_score: float
    forecast_residual_score: float
    combined_anomaly_severity: float
    anomaly_flag: bool
    anomaly_direction: str
    actual_cpu: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_aligned_expanded_boundaries(
    df: pd.DataFrame,
    base_boundaries: CalibratedSplitBoundaries,
    horizons: tuple[int, ...] = (1, 3, 6),
    feature_cols: list[str] | None = None,
    time_col: str = "step_index",
) -> tuple[CalibratedSplitBoundaries, dict[str, Any]]:
    """Verify target-horizon alignment across Task 6 boundaries and align test end step.

    Guarantees:
    - Train, Validation, Calibration, and all 3 purge gaps match Task 6 boundaries exactly:
        train_max + h < val_min
        val_max   + h < cal_min
        cal_max   + h < test_min
    - Test end step is aligned to `min(base.test_step_max, max_common_target_step)` so
      h=1, h=3, and h=6 evaluate on the exact same timestamps and sample set.
    """
    max_h = max(horizons)
    if base_boundaries.purge_gap_steps < max_h:
        raise ValueError(
            f"Purge gap ({base_boundaries.purge_gap_steps}) is smaller than max horizon ({max_h})."
        )
    assert base_boundaries.train_step_max + max_h < base_boundaries.val_step_min
    assert base_boundaries.val_step_max + max_h < base_boundaries.cal_step_min
    assert base_boundaries.cal_step_max + max_h < base_boundaries.test_step_min

    req_features = list(feature_cols) if feature_cols is not None else list(PHASE2_FEATURE_COLS)
    target_cols = [f"target_h{h}" for h in horizons]
    common_valid = df[req_features + target_cols + [time_col]].dropna()
    if common_valid.empty:
        raise ValueError("No rows have complete features and all multi-horizon targets.")

    max_common_step = int(common_valid[time_col].max())
    aligned_test_max = min(base_boundaries.test_step_max, max_common_step)
    if aligned_test_max < base_boundaries.test_step_min:
        raise ValueError(
            f"Aligned test_step_max ({aligned_test_max}) < test_step_min ({base_boundaries.test_step_min})."
        )

    aligned = CalibratedSplitBoundaries(
        train_step_min=base_boundaries.train_step_min,
        train_step_max=base_boundaries.train_step_max,
        val_step_min=base_boundaries.val_step_min,
        val_step_max=base_boundaries.val_step_max,
        cal_step_min=base_boundaries.cal_step_min,
        cal_step_max=base_boundaries.cal_step_max,
        test_step_min=base_boundaries.test_step_min,
        test_step_max=aligned_test_max,
        purge_gap_steps=base_boundaries.purge_gap_steps,
    )
    adjustment_note = {
        "task6_test_step_max": int(base_boundaries.test_step_max),
        "aligned_test_step_max": int(aligned_test_max),
        "trimmed_tail_steps_for_h6_alignment": int(base_boundaries.test_step_max - aligned_test_max),
        "reason": (
            f"Steps {aligned_test_max + 1}..{base_boundaries.test_step_max} lack target_h{max_h} "
            f"(which would extend past step {base_boundaries.test_step_max}); trimming test_step_max "
            f"to {aligned_test_max} guarantees identical test timestamps across h={list(horizons)} "
            f"while preserving Task 6 Train/Val/Cal boundaries and 6-step purge gaps verbatim."
        )
        if aligned_test_max < base_boundaries.test_step_max
        else "No adjustment needed; all horizons present through test_step_max.",
    }
    return aligned, adjustment_note


def pivot_and_align_anomaly_signals(
    workload_df: pd.DataFrame,
    anomaly_long_df: pd.DataFrame,
    cal_step_min: int,
    cal_step_max: int,
    target_tail_rate: float = 0.05,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Pivot Task 6 long-format anomaly outputs and align 1-to-1 with workload rows at decision time t.

    Scientific & engineering guarantees:
    1. Strict decision-time causality: joins on exact `(vm_id, timestamp)` — never future `t + h`.
    2. Zero many-to-many join expansion: verifies unique `(vm_id, timestamp)` on both sides and
       uses `pandas.merge(..., validate="one_to_one")` with row-count conservation assertion.
    3. Principled parameter-free aggregation: `combined_anomaly_severity` is the equal-weight
       mean across available finite calibrated `[0, 1]` per-detector severities (`nanmean`),
       requiring no arbitrary hand-tuned weights, and its threshold `combined_anomaly_threshold`
       is calibrated strictly on the Calibration split (`cal_step_min..cal_step_max`) via the
       finite-sample conformal quantile (never test data).
    4. Individual detector raw scores and severities are preserved alongside the combined signal.
    """
    required_anom_cols = {
        "vm_id",
        "timestamp",
        "step_index",
        "detector_name",
        "anomaly_score",
        "anomaly_severity",
        "is_anomaly",
        "direction",
    }
    missing = required_anom_cols - set(anomaly_long_df.columns)
    if missing:
        raise KeyError(f"Anomaly DataFrame missing required columns: {sorted(missing)}")

    # Verify workload_df has unique (vm_id, timestamp) keys
    wl_dups = int(workload_df.duplicated(subset=["vm_id", "timestamp"]).sum())
    if wl_dups > 0:
        raise ValueError(f"workload_df contains {wl_dups} duplicate (vm_id, timestamp) rows.")

    # Verify anomaly_long_df has unique (vm_id, timestamp, detector_name) keys
    anom_dups = int(
        anomaly_long_df.duplicated(subset=["vm_id", "timestamp", "detector_name"]).sum()
    )
    if anom_dups > 0:
        raise ValueError(
            f"anomaly_long_df contains {anom_dups} duplicate (vm_id, timestamp, detector_name) rows."
        )

    pivoted_parts: list[pd.DataFrame] = []
    present_prefixes: list[str] = []

    for det_name, prefix in DETECTOR_NAME_TO_PREFIX.items():
        sub = anomaly_long_df[anomaly_long_df["detector_name"] == det_name]
        if sub.empty:
            continue
        present_prefixes.append(prefix)
        part = sub[
            ["vm_id", "timestamp", "anomaly_score", "anomaly_severity", "is_anomaly", "direction"]
        ].rename(
            columns={
                "anomaly_score": f"{prefix}_score",
                "anomaly_severity": f"{prefix}_severity",
                "is_anomaly": f"{prefix}_flag",
                "direction": f"{prefix}_direction",
            }
        )
        pivoted_parts.append(part)

    if not pivoted_parts:
        raise ValueError("No recognized Task 6 detectors found in anomaly_long_df.")

    wide = pivoted_parts[0]
    for nxt in pivoted_parts[1:]:
        wide = wide.merge(nxt, on=["vm_id", "timestamp"], how="outer", validate="one_to_one")

    assert not wide.duplicated(subset=["vm_id", "timestamp"]).any(), (
        "Pivoted anomaly table must have unique (vm_id, timestamp) keys."
    )

    # Ensure all 3 expected detector columns exist (fill NaN/False if a detector was omitted in tests)
    for prefix in ("iforest", "rolling_mad", "forecast_residual"):
        if f"{prefix}_score" not in wide.columns:
            wide[f"{prefix}_score"] = np.nan
            wide[f"{prefix}_severity"] = np.nan
            wide[f"{prefix}_flag"] = False
            wide[f"{prefix}_direction"] = "insufficient_history"

    # Parameter-free equal-weight mean across finite calibrated [0, 1] detector severities
    sev_cols = ["iforest_severity", "rolling_mad_severity", "forecast_residual_severity"]
    score_cols = ["iforest_score", "rolling_mad_score", "forecast_residual_score"]
    flag_cols = ["iforest_flag", "rolling_mad_flag", "forecast_residual_flag"]

    sev_mat = wide[sev_cols].to_numpy(dtype=np.float64)
    score_mat = wide[score_cols].to_numpy(dtype=np.float64)
    finite_score_mask = np.isfinite(score_mat)
    # Only average severities where the corresponding detector actually had a finite raw score
    valid_sev_mat = np.where(finite_score_mask, sev_mat, np.nan)
    has_any_valid = np.any(finite_score_mask, axis=1)

    combined_sev = np.full(len(wide), np.nan, dtype=np.float64)
    if np.any(has_any_valid):
        combined_sev[has_any_valid] = np.nanmean(valid_sev_mat[has_any_valid], axis=1)

    wide["combined_anomaly_severity"] = np.where(has_any_valid, combined_sev, 0.0)
    wide["_has_any_valid_detector"] = has_any_valid
    wide["detector_vote_count"] = (
        wide[flag_cols].fillna(False).astype(bool).sum(axis=1).astype("int64")
    )

    # Align 1-to-1 onto workload_df at exact decision timestamp (vm_id, timestamp)
    n_before = len(workload_df)
    aligned = workload_df.merge(
        wide,
        on=["vm_id", "timestamp"],
        how="left",
        validate="one_to_one",
    )
    assert len(aligned) == n_before, "Row count changed after anomaly alignment (join bug!)."

    # Calibrate combined_anomaly_threshold strictly on Calibration split (never test!)
    cal_mask = (
        (aligned["step_index"] >= cal_step_min)
        & (aligned["step_index"] <= cal_step_max)
        & aligned["_has_any_valid_detector"].fillna(False).astype(bool)
    )
    cal_sevs = aligned.loc[cal_mask, "combined_anomaly_severity"].to_numpy(dtype=np.float64)
    if len(cal_sevs) == 0:
        raise ValueError(
            f"No valid combined anomaly severities found in calibration steps {cal_step_min}..{cal_step_max}."
        )

    combined_tau = conformal_finite_sample_quantile(cal_sevs, alpha=target_tail_rate)
    aligned["combined_anomaly_threshold"] = float(combined_tau)
    valid_comb = aligned["_has_any_valid_detector"].fillna(False).astype(bool)
    aligned["anomaly_flag"] = valid_comb & (aligned["combined_anomaly_severity"] > combined_tau)

    # Determine dominant anomaly direction from highest-severity finite detector
    # Priority order on ties: forecast_residual -> rolling_mad -> isolation_forest
    dir_order = [
        ("forecast_residual_severity", "forecast_residual_score", "forecast_residual_direction"),
        ("rolling_mad_severity", "rolling_mad_score", "rolling_mad_direction"),
        ("iforest_severity", "iforest_score", "iforest_direction"),
    ]
    sev_stack = np.column_stack(
        [
            np.where(
                np.isfinite(aligned[sc].to_numpy(dtype=np.float64)),
                aligned[sv].to_numpy(dtype=np.float64),
                -1.0,
            )
            for sv, sc, _ in dir_order
        ]
    )
    dir_stack = np.column_stack([aligned[dc].fillna("normal").astype(str).to_numpy() for _, _, dc in dir_order])
    best_det_idx = np.argmax(sev_stack, axis=1)
    dominant_dir = dir_stack[np.arange(len(aligned)), best_det_idx]

    final_dir = np.where(
        ~valid_comb.to_numpy(),
        "insufficient_history",
        np.where(
            aligned["anomaly_flag"].to_numpy(),
            np.where(np.isin(dominant_dir, ["surge", "drop"]), dominant_dir, "surge"),
            "normal",
        ),
    )
    aligned["anomaly_direction"] = final_dir

    # Drop temporary internal helper columns
    aligned = aligned.drop(
        columns=[
            "_has_any_valid_detector",
            "iforest_flag",
            "rolling_mad_flag",
            "forecast_residual_flag",
            "iforest_direction",
            "rolling_mad_direction",
            "forecast_residual_direction",
        ]
    )

    alignment_audit = {
        "workload_rows": int(n_before),
        "aligned_rows": int(len(aligned)),
        "exact_row_conservation": len(aligned) == n_before,
        "join_type": "left one_to_one on (vm_id, timestamp) at decision time t",
        "detectors_merged": present_prefixes,
        "aggregation_method": (
            "Parameter-free equal-weight mean (nanmean) across available finite calibrated [0, 1] "
            "per-detector severities, thresholded via finite-sample conformal quantile strictly on Calibration."
        ),
        "combined_calibration_rows": int(len(cal_sevs)),
        "combined_calibration_target_tail_rate": float(target_tail_rate),
        "combined_anomaly_threshold": float(combined_tau),
        "rows_with_all_3_finite_scores": int(
            aligned[ANOMALY_RAW_SCORE_COLS].notna().all(axis=1).sum()
        ),
        "rows_with_any_missing_detector_score": int(
            aligned[ANOMALY_RAW_SCORE_COLS].isna().any(axis=1).sum()
        ),
    }
    return aligned, alignment_audit


def build_unified_prediction_dataframe(
    aligned_df: pd.DataFrame,
    cohort_id: str,
    horizon_steps: int,
    predicted_cpu: np.ndarray,
    lower_bound: np.ndarray,
    upper_bound: np.ndarray,
    nominal_coverage: float,
    selected_model: str,
    calibration_method: str,
    split_label: str,
    actual_cpu: np.ndarray | None = None,
) -> pd.DataFrame:
    """Assemble a validated standardized unified prediction DataFrame for Task 8 consumption."""
    n = len(aligned_df)
    pred = np.clip(np.asarray(predicted_cpu, dtype=np.float64), 0.0, 100.0)
    lo = np.clip(np.asarray(lower_bound, dtype=np.float64), 0.0, 100.0)
    hi = np.clip(np.asarray(upper_bound, dtype=np.float64), 0.0, 100.0)
    if not (len(pred) == len(lo) == len(hi) == n):
        raise ValueError("Prediction arrays must match aligned_df length.")
    if np.any(lo > hi + 1e-7):
        raise ValueError("Invalid interval bounds: found lower_bound > upper_bound.")

    actual_arr = (
        np.asarray(actual_cpu, dtype=np.float64)
        if actual_cpu is not None
        else aligned_df[f"target_h{horizon_steps}"].to_numpy(dtype=np.float64)
        if f"target_h{horizon_steps}" in aligned_df.columns
        else np.full(n, np.nan, dtype=np.float64)
    )

    out = pd.DataFrame(
        {
            "cohort_id": str(cohort_id),
            "vm_id": aligned_df["vm_id"].astype(str).to_numpy(),
            "timestamp": aligned_df["timestamp"].astype("int64").to_numpy(),
            "step_index": aligned_df["step_index"].astype("int64").to_numpy(),
            "horizon_steps": int(horizon_steps),
            "horizon_minutes": int(horizon_steps * 5),
            "actual_cpu": actual_arr,
            "predicted_cpu": pred,
            "lower_bound": lo,
            "upper_bound": hi,
            "uncertainty_width": hi - lo,
            "nominal_coverage": float(nominal_coverage),
            "selected_model": str(selected_model),
            "calibration_method": str(calibration_method),
            "iforest_score": aligned_df["iforest_score"].to_numpy(dtype=np.float64),
            "rolling_mad_score": aligned_df["rolling_mad_score"].to_numpy(dtype=np.float64),
            "forecast_residual_score": aligned_df["forecast_residual_score"].to_numpy(
                dtype=np.float64
            ),
            "iforest_severity": aligned_df["iforest_severity"].to_numpy(dtype=np.float64),
            "rolling_mad_severity": aligned_df["rolling_mad_severity"].to_numpy(dtype=np.float64),
            "forecast_residual_severity": aligned_df["forecast_residual_severity"].to_numpy(
                dtype=np.float64
            ),
            "combined_anomaly_severity": aligned_df["combined_anomaly_severity"].to_numpy(
                dtype=np.float64
            ),
            "combined_anomaly_threshold": aligned_df["combined_anomaly_threshold"].to_numpy(
                dtype=np.float64
            ),
            "detector_vote_count": aligned_df["detector_vote_count"].to_numpy(dtype=np.int64),
            "anomaly_flag": aligned_df["anomaly_flag"].astype(bool).to_numpy(),
            "anomaly_direction": aligned_df["anomaly_direction"].astype(str).to_numpy(),
            "vm_category": aligned_df["vm_category"].astype(str).to_numpy()
            if "vm_category" in aligned_df.columns
            else "Unknown",
            "vm_vcpu": aligned_df["vm_vcpu"].to_numpy(dtype=np.float64)
            if "vm_vcpu" in aligned_df.columns
            else np.nan,
            "vm_ram_gb": aligned_df["vm_ram_gb"].to_numpy(dtype=np.float64)
            if "vm_ram_gb" in aligned_df.columns
            else np.nan,
            "split": str(split_label),
        }
    )
    return out[UNIFIED_PREDICTION_COLUMNS]


class UnifiedForecastProvider:
    """Read-only prediction provider consumed by Task 8's multi-objective optimizer."""

    def __init__(self, df: pd.DataFrame) -> None:
        missing = [c for c in UNIFIED_PREDICTION_COLUMNS if c not in df.columns]
        if missing:
            raise KeyError(f"Unified predictions missing required columns: {missing}")
        self._df = df.copy()

    @classmethod
    def from_parquet(cls, path: Path | str) -> UnifiedForecastProvider:
        return cls(pd.read_parquet(path))

    @property
    def dataframe(self) -> pd.DataFrame:
        return self._df

    def get_step_predictions(
        self,
        step_index: int,
        horizon_steps: int = 1,
        nominal_coverage: float = 0.90,
        calibration_method: str | None = None,
    ) -> dict[str, UnifiedPredictionRecord]:
        """Return `{vm_id: UnifiedPredictionRecord}` for a single simulation decision step."""
        sub = self._df[
            (self._df["step_index"] == int(step_index))
            & (self._df["horizon_steps"] == int(horizon_steps))
            & (np.isclose(self._df["nominal_coverage"], float(nominal_coverage), atol=1e-6))
        ]
        if calibration_method is not None:
            sub = sub[sub["calibration_method"] == calibration_method]
        if sub.empty:
            return {}
        if sub["vm_id"].duplicated().any():
            raise ValueError(
                f"Multiple prediction records for same vm_id at step={step_index}, "
                f"h={horizon_steps}, cov={nominal_coverage}. Specify calibration_method."
            )
        return {
            str(r.vm_id): UnifiedPredictionRecord(
                cohort_id=str(r.cohort_id),
                vm_id=str(r.vm_id),
                timestamp=int(r.timestamp),
                step_index=int(r.step_index),
                horizon_steps=int(r.horizon_steps),
                horizon_minutes=int(r.horizon_minutes),
                predicted_cpu=float(r.predicted_cpu),
                lower_bound=float(r.lower_bound),
                upper_bound=float(r.upper_bound),
                uncertainty_width=float(r.uncertainty_width),
                nominal_coverage=float(r.nominal_coverage),
                selected_model=str(r.selected_model),
                calibration_method=str(r.calibration_method),
                iforest_score=float(r.iforest_score),
                rolling_mad_score=float(r.rolling_mad_score),
                forecast_residual_score=float(r.forecast_residual_score),
                combined_anomaly_severity=float(r.combined_anomaly_severity),
                anomaly_flag=bool(r.anomaly_flag),
                anomaly_direction=str(r.anomaly_direction),
                actual_cpu=None if pd.isna(r.actual_cpu) else float(r.actual_cpu),
            )
            for r in sub.itertuples(index=False)
        }
