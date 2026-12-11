"""Chronological Splitting and Multi-Horizon Target Construction.

Enforces strict temporal ordering for time-series datasets:
- Never uses random shuffling or random cross-validation.
- Guarantees max(Train_Time) < min(Val_Time) <= max(Val_Time) < min(Test_Time).
- Prepares multi-horizon targets (h=1, h=3, h=6 -> 5, 15, 30 minutes ahead) grouped per VM.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class SplitBoundaries:
    """Explicit chronological split boundaries with horizon-dependent purge gaps."""

    train_step_min: int
    train_step_max: int
    val_step_min: int
    val_step_max: int
    test_step_min: int
    test_step_max: int
    purge_gap_steps: int

    def to_dict(self) -> dict[str, int]:
        return {
            "train_step_min": int(self.train_step_min),
            "train_step_max": int(self.train_step_max),
            "val_step_min": int(self.val_step_min),
            "val_step_max": int(self.val_step_max),
            "test_step_min": int(self.test_step_min),
            "test_step_max": int(self.test_step_max),
            "purge_gap_steps": int(self.purge_gap_steps),
        }


@dataclass(frozen=True)
class CalibratedSplitBoundaries:
    """Explicit 4-way chronological split boundaries with horizon-dependent purge gaps.

    Separates model selection (val) from conformal calibration (cal) while keeping
    the final test window completely untouched and aligned across all horizons:
        train_step_max + purge_gap_steps < val_step_min
        val_step_max   + purge_gap_steps < cal_step_min
        cal_step_max   + purge_gap_steps < test_step_min
    """

    train_step_min: int
    train_step_max: int
    val_step_min: int
    val_step_max: int
    cal_step_min: int
    cal_step_max: int
    test_step_min: int
    test_step_max: int
    purge_gap_steps: int

    def to_dict(self) -> dict[str, int]:
        return {
            "train_step_min": int(self.train_step_min),
            "train_step_max": int(self.train_step_max),
            "val_step_min": int(self.val_step_min),
            "val_step_max": int(self.val_step_max),
            "train_refit_step_min": int(self.train_step_min),
            "train_refit_step_max": int(self.val_step_max),
            "cal_step_min": int(self.cal_step_min),
            "cal_step_max": int(self.cal_step_max),
            "test_step_min": int(self.test_step_min),
            "test_step_max": int(self.test_step_max),
            "purge_gap_steps": int(self.purge_gap_steps),
        }


def create_multi_horizon_targets(
    df: pd.DataFrame,
    target_col: str = "avg_cpu",
    horizons: Sequence[int] = (1, 3, 6),
    group_col: str = "vm_id",
    time_col: str = "step_index",
) -> pd.DataFrame:
    """Construct future target labels for each horizon h per VM without crossing missing gaps.

    Partitions each VM's timeline into contiguous 1-step segments so target_h{h} at step t
    strictly equals avg_cpu at step t + h (or NaN if a gap exists between t and t + h).
    """
    out = df.sort_values([group_col, time_col]).copy()
    step_diff = out.groupby(group_col)[time_col].diff()
    out["_target_seg"] = (step_diff != 1).groupby(out[group_col]).cumsum()

    grouped = out.groupby([group_col, "_target_seg"])[target_col]
    for h in horizons:
        col_name = f"target_h{h}"
        out[col_name] = grouped.shift(-h)

    out = out.drop(columns=["_target_seg"])
    return out


def chronological_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    time_col: str = "step_index",
    purge_gap_steps: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Partition dataset into chronological Train, Validation, and Test sets with optional purge gap.

    When purge_gap_steps = h > 0, enforces:
        max(train_time) + h < min(val_time)
        max(val_time)   + h < min(test_time)
    so no forward target y_{t+h} from train can overlap validation timestamps, and no
    forward target y_{t+h} from validation can overlap test timestamps.
    """
    total_ratio = train_ratio + val_ratio + test_ratio
    if not (0.99 <= total_ratio <= 1.01):
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio:.4f}")
    if purge_gap_steps < 0:
        raise ValueError(f"purge_gap_steps must be >= 0, got {purge_gap_steps}")

    unique_times = sorted(int(t) for t in df[time_col].dropna().unique())
    n_times = len(unique_times)

    min_required = 3 + 2 * purge_gap_steps
    if n_times < min_required:
        raise ValueError(
            f"Insufficient unique time steps ({n_times}) for chronological 3-way split "
            f"with purge_gap_steps={purge_gap_steps} (need >= {min_required})."
        )

    if purge_gap_steps == 0:
        idx_train_end = max(1, int(n_times * train_ratio))
        idx_val_end = max(idx_train_end + 1, int(n_times * (train_ratio + val_ratio)))
        if idx_val_end >= n_times:
            idx_val_end = n_times - 1
        if idx_train_end >= idx_val_end:
            idx_train_end = idx_val_end - 1

        split_time_train = unique_times[idx_train_end]
        split_time_val = unique_times[idx_val_end]

        train_df = df[df[time_col] < split_time_train].copy()
        val_df = df[(df[time_col] >= split_time_train) & (df[time_col] < split_time_val)].copy()
        test_df = df[df[time_col] >= split_time_val].copy()
    else:
        usable_steps = n_times - 2 * purge_gap_steps
        n_train = max(1, int(usable_steps * train_ratio))
        n_val = max(1, int(usable_steps * val_ratio))
        if n_train + n_val >= usable_steps:
            n_val = max(1, usable_steps - n_train - 1)
            if n_train + n_val >= usable_steps:
                n_train = max(1, usable_steps - 2)
                n_val = 1

        train_max_time = unique_times[n_train - 1]
        val_candidates = [t for t in unique_times if t > train_max_time + purge_gap_steps]
        if len(val_candidates) < n_val + 1:
            raise ValueError(
                f"Cannot form purged validation/test splits with purge_gap_steps={purge_gap_steps}."
            )
        val_min_time = val_candidates[0]
        val_max_time = val_candidates[min(n_val - 1, len(val_candidates) - 2)]

        test_candidates = [t for t in unique_times if t > val_max_time + purge_gap_steps]
        if not test_candidates:
            raise ValueError(
                f"Cannot form purged test split with purge_gap_steps={purge_gap_steps}: "
                f"no steps > {val_max_time + purge_gap_steps}."
            )
        test_min_time = test_candidates[0]

        train_df = df[df[time_col] <= train_max_time].copy()
        val_df = df[(df[time_col] >= val_min_time) & (df[time_col] <= val_max_time)].copy()
        test_df = df[df[time_col] >= test_min_time].copy()

    # Invariant assertions: strict separation including purge horizon
    if not train_df.empty and not val_df.empty:
        assert int(train_df[time_col].max()) + purge_gap_steps < int(val_df[time_col].min()), (
            "Purge gap violated between train and val splits."
        )
    if not val_df.empty and not test_df.empty:
        assert int(val_df[time_col].max()) + purge_gap_steps < int(test_df[time_col].min()), (
            "Purge gap violated between val and test splits."
        )

    return train_df, val_df, test_df


def compute_aligned_split_boundaries(
    df: pd.DataFrame,
    horizons: Sequence[int] = (1, 3, 6),
    feature_cols: Sequence[str] | None = None,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    time_col: str = "step_index",
    target_prefix: str = "target_h",
) -> SplitBoundaries:
    """Compute a single purged chronological boundary set aligned across all horizons.

    Drops rows with any missing feature or missing target across ALL horizons before
    determining boundaries, guaranteeing identical test timestamps and sample counts
    across h=1, h=3, and h=6 with purge_gap_steps = max(horizons).
    """
    target_cols = [f"{target_prefix}{h}" for h in horizons]
    required = list(feature_cols or []) + target_cols + [time_col]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns for aligned split: {missing}")

    common_df = df[required].dropna()
    purge_gap = max(horizons)
    train_df, val_df, test_df = chronological_split(
        common_df,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        time_col=time_col,
        purge_gap_steps=purge_gap,
    )
    return SplitBoundaries(
        train_step_min=int(train_df[time_col].min()),
        train_step_max=int(train_df[time_col].max()),
        val_step_min=int(val_df[time_col].min()),
        val_step_max=int(val_df[time_col].max()),
        test_step_min=int(test_df[time_col].min()),
        test_step_max=int(test_df[time_col].max()),
        purge_gap_steps=purge_gap,
    )


def apply_split_boundaries(
    df: pd.DataFrame,
    boundaries: SplitBoundaries,
    time_col: str = "step_index",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Slice a DataFrame using pre-computed purged SplitBoundaries."""
    train_df = df[
        (df[time_col] >= boundaries.train_step_min) & (df[time_col] <= boundaries.train_step_max)
    ].copy()
    val_df = df[
        (df[time_col] >= boundaries.val_step_min) & (df[time_col] <= boundaries.val_step_max)
    ].copy()
    test_df = df[
        (df[time_col] >= boundaries.test_step_min) & (df[time_col] <= boundaries.test_step_max)
    ].copy()
    return train_df, val_df, test_df


def compute_calibrated_split_boundaries(
    df: pd.DataFrame,
    horizons: Sequence[int] = (1, 3, 6),
    feature_cols: Sequence[str] | None = None,
    val_steps: int = 13,
    cal_steps: int = 13,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    time_col: str = "step_index",
    target_prefix: str = "target_h",
) -> CalibratedSplitBoundaries:
    """Compute a 4-way purged split (train / val-selection / calibration / test).

    Preserves the exact test window from compute_aligned_split_boundaries() so Task 3
    test evaluations remain directly comparable to Task 2 baselines, while carving the
    pre-test timeline strictly into:
        train -> [purge h] -> val (model selection) -> [purge h] -> cal -> [purge h] -> test.
    """
    base = compute_aligned_split_boundaries(
        df=df,
        horizons=horizons,
        feature_cols=feature_cols,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        time_col=time_col,
        target_prefix=target_prefix,
    )
    purge_gap = base.purge_gap_steps

    target_cols = [f"{target_prefix}{h}" for h in horizons]
    required = list(feature_cols or []) + target_cols + [time_col]
    common_df = df[required].dropna()
    unique_times = sorted(int(t) for t in common_df[time_col].unique())

    # Pre-test pool strictly separated from test_step_min by purge_gap
    pre_test_times = [t for t in unique_times if t < base.test_step_min - purge_gap]
    min_needed = 1 + purge_gap + val_steps + purge_gap + cal_steps
    if len(pre_test_times) < min_needed:
        # Scale down val/cal proportionally on compact synthetic test fixtures
        avail_for_vc = max(2, len(pre_test_times) - 2 * purge_gap - 2)
        if avail_for_vc < 2:
            raise ValueError(
                f"Insufficient pre-test timestamps ({len(pre_test_times)}) for 4-way purged split "
                f"with purge_gap={purge_gap}."
            )
        cal_steps = max(1, avail_for_vc // 4)
        val_steps = max(1, avail_for_vc // 4)

    cal_times = pre_test_times[-cal_steps:]
    cal_min, cal_max = cal_times[0], cal_times[-1]

    pre_cal_times = [t for t in pre_test_times if t < cal_min - purge_gap]
    if len(pre_cal_times) < val_steps + purge_gap + 1:
        raise ValueError(
            f"Insufficient timestamps before calibration ({len(pre_cal_times)}) for "
            f"val_steps={val_steps} and purge_gap={purge_gap}."
        )
    val_times = pre_cal_times[-val_steps:]
    val_min, val_max = val_times[0], val_times[-1]

    train_times = [t for t in pre_cal_times if t < val_min - purge_gap]
    if not train_times:
        raise ValueError("No training timestamps remain after applying 4-way purge gaps.")
    train_min, train_max = train_times[0], train_times[-1]

    assert train_max + purge_gap < val_min
    assert val_max + purge_gap < cal_min
    assert cal_max + purge_gap < base.test_step_min

    return CalibratedSplitBoundaries(
        train_step_min=train_min,
        train_step_max=train_max,
        val_step_min=val_min,
        val_step_max=val_max,
        cal_step_min=cal_min,
        cal_step_max=cal_max,
        test_step_min=base.test_step_min,
        test_step_max=base.test_step_max,
        purge_gap_steps=purge_gap,
    )


def apply_calibrated_split_boundaries(
    df: pd.DataFrame,
    boundaries: CalibratedSplitBoundaries,
    time_col: str = "step_index",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Slice a DataFrame into (train_df, val_df, cal_df, test_df) using purged boundaries."""
    train_df = df[
        (df[time_col] >= boundaries.train_step_min) & (df[time_col] <= boundaries.train_step_max)
    ].copy()
    val_df = df[
        (df[time_col] >= boundaries.val_step_min) & (df[time_col] <= boundaries.val_step_max)
    ].copy()
    cal_df = df[
        (df[time_col] >= boundaries.cal_step_min) & (df[time_col] <= boundaries.cal_step_max)
    ].copy()
    test_df = df[
        (df[time_col] >= boundaries.test_step_min) & (df[time_col] <= boundaries.test_step_max)
    ].copy()
    return train_df, val_df, cal_df, test_df
