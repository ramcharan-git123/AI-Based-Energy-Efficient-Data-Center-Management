"""Chronological Splitting and Multi-Horizon Target Construction.

Enforces strict temporal ordering for time-series datasets:
- Never uses random shuffling or random cross-validation.
- Guarantees max(Train_Time) < min(Val_Time) <= max(Val_Time) < min(Test_Time).
- Prepares multi-horizon targets (h=1, h=3, h=6 -> 5, 15, 30 minutes ahead) grouped per VM.
"""

from collections.abc import Sequence

import pandas as pd


def create_multi_horizon_targets(
    df: pd.DataFrame,
    target_col: str = "avg_cpu",
    horizons: Sequence[int] = (1, 3, 6),
    group_col: str = "vm_id",
    time_col: str = "step_index",
) -> pd.DataFrame:
    """Construct future target labels for each horizon h per VM.

    Args:
        df: Input DataFrame containing VM time-series features.
        target_col: Column to forecast (e.g. 'avg_cpu').
        horizons: Tuple of future step offsets (1 = 5m, 3 = 15m, 6 = 30m).
        group_col: Column identifying distinct VM instances.
        time_col: Chronological step ordering column.

    Returns:
        DataFrame with new columns 'target_h{h}' for each horizon.
    """
    out = df.sort_values([group_col, time_col]).copy()
    grouped = out.groupby(group_col)[target_col]

    for h in horizons:
        col_name = f"target_h{h}"
        # Shift backwards to align future observation t+h with features at time t
        out[col_name] = grouped.shift(-h)

    return out


def chronological_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    time_col: str = "step_index",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Partition dataset into chronological Train, Validation, and Test sets.

    Ensures zero temporal leakage across splits by slicing on distinct timestamps.

    Args:
        df: Input DataFrame.
        train_ratio: Fraction of timeline for training (e.g. 0.70).
        val_ratio: Fraction of timeline for validation/tuning (e.g. 0.15).
        test_ratio: Fraction of timeline for out-of-time evaluation (e.g. 0.15).
        time_col: Column representing chronological sequence (step_index or timestamp).

    Returns:
        (train_df, val_df, test_df)

    Raises:
        ValueError: If split ratios do not sum to 1.0 or if timeline has insufficient points.
    """
    total_ratio = train_ratio + val_ratio + test_ratio
    if not (0.99 <= total_ratio <= 1.01):
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio:.4f}")

    unique_times = sorted(list(df[time_col].dropna().unique()))
    n_times = len(unique_times)

    if n_times < 3:
        raise ValueError(
            f"Insufficient unique time steps ({n_times}) for chronological 3-way split."
        )

    idx_train_end = max(1, int(n_times * train_ratio))
    idx_val_end = max(idx_train_end + 1, int(n_times * (train_ratio + val_ratio)))

    # Prevent val/test from collapsing to empty on small sets
    if idx_val_end >= n_times:
        idx_val_end = n_times - 1
    if idx_train_end >= idx_val_end:
        idx_train_end = idx_val_end - 1

    split_time_train = unique_times[idx_train_end]
    split_time_val = unique_times[idx_val_end]

    train_df = df[df[time_col] < split_time_train].copy()
    val_df = df[(df[time_col] >= split_time_train) & (df[time_col] < split_time_val)].copy()
    test_df = df[df[time_col] >= split_time_val].copy()

    # Invariant assertion: Zero temporal overlap
    if not train_df.empty and not val_df.empty:
        assert train_df[time_col].max() < val_df[time_col].min()
    if not val_df.empty and not test_df.empty:
        assert val_df[time_col].max() < test_df[time_col].min()

    return train_df, val_df, test_df
