"""Feature Engineering for Azure 2019 Workload Time-Series.

Transforms raw CPU readings into rich predictive features without future data leakage:
- Cyclical time features (hour of day sine/cosine)
- Lagged CPU utilization (t-1, t-2, t-3 -> 5, 10, 15 minutes prior)
- Backward-looking rolling statistics (mean, std, min, max over 15m and 30m windows)
- Workload variability metrics (rate of change, peak-to-average ratio, spread)
"""

import numpy as np
import pandas as pd


def compute_time_features(df: pd.DataFrame, timestamp_col: str = "timestamp") -> pd.DataFrame:
    """Derive cyclical temporal features from epoch timestamp in seconds.

    Features generated:
    - step_index: Discrete 5-minute index (t = timestamp // 300)
    - hour_of_day: Continuous hour in [0.0, 24.0)
    - hour_sin: sin(2 * pi * hour / 24)
    - hour_cos: cos(2 * pi * hour / 24)
    """
    out = df.copy()
    ts = out[timestamp_col]

    # 300 seconds = 1 discrete simulation/reading step
    out["step_index"] = (ts // 300).astype(int)

    # Convert to hour of day
    hour = (ts % 86400) / 3600.0
    out["hour_of_day"] = hour.round(3)
    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0).round(4)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0).round(4)

    return out


def compute_lag_and_rolling_features(
    df: pd.DataFrame,
    vm_id_col: str = "vm_id",
    cpu_col: str = "avg_cpu",
    timestamp_col: str = "timestamp",
    lag_steps: tuple[int, ...] = (1, 2, 3),
    rolling_windows: tuple[int, ...] = (3, 6),
    step_seconds: int = 300,
) -> pd.DataFrame:
    """Generate lagged and rolling statistics strictly backwards in time without crossing gaps.

    Enforces zero future-data leakage and strict temporal continuity:
    - Deduplicates (vm_id, step_index) if needed.
    - Partitions each VM series into contiguous 5-minute segments so neither lags nor
      rolling windows ever bridge across missing timestamp gaps.
    - All lags are strictly t - k where k >= 1.
    - All rolling calculations operate on avg_cpu_lag_1 (strictly past values <= t - 1).

    Args:
        df: DataFrame containing at least [vm_id_col, cpu_col, timestamp_col].
        vm_id_col: Column identifying unique VM instances.
        cpu_col: Target CPU column (typically 'avg_cpu').
        timestamp_col: Monotonic timestamp column.
        lag_steps: Step lags in units of 5-minute intervals.
        rolling_windows: Window sizes in units of 5-minute intervals.
        step_seconds: Expected sampling interval in seconds (default 300s).

    Returns:
        DataFrame enriched with lag, rolling, and variability columns.
    """
    # Sort strictly by VM and timestamp to ensure correct chronological sequencing
    out = df.sort_values([vm_id_col, timestamp_col]).copy()
    if "step_index" not in out.columns:
        out["step_index"] = (out[timestamp_col] // step_seconds).astype(int)

    # Drop any exact duplicate (vm_id, step_index) keeping first valid observation
    out = out.drop_duplicates(subset=[vm_id_col, "step_index"], keep="first").reset_index(drop=True)

    # Identify contiguous 1-step segments per VM so lags/rollings NEVER cross missing gaps
    step_diff = out.groupby(vm_id_col)["step_index"].diff()
    seg_id = (step_diff != 1).groupby(out[vm_id_col]).cumsum()
    out["_contiguous_seg"] = seg_id

    seg_keys = [vm_id_col, "_contiguous_seg"]
    grouped = out.groupby(seg_keys)[cpu_col]

    # 1. Past Lags (strictly k >= 1 steps prior within contiguous segment)
    for k in lag_steps:
        lag_name = f"{cpu_col}_lag_{k}"
        out[lag_name] = grouped.shift(k)

    # 2. Backward-looking Rolling Statistics on shifted series (no leakage, no gap crossing)
    shifted_grouped = out.groupby(seg_keys)[f"{cpu_col}_lag_1"]

    for w in rolling_windows:
        w_min_name = f"{cpu_col}_roll_min_{w}"
        w_max_name = f"{cpu_col}_roll_max_{w}"
        w_mean_name = f"{cpu_col}_roll_mean_{w}"
        w_std_name = f"{cpu_col}_roll_std_{w}"

        roll = shifted_grouped.rolling(window=w, min_periods=1)
        out[w_min_name] = roll.min().reset_index(level=[0, 1], drop=True)
        out[w_max_name] = roll.max().reset_index(level=[0, 1], drop=True)
        out[w_mean_name] = roll.mean().reset_index(level=[0, 1], drop=True)
        raw_std = roll.std().reset_index(level=[0, 1], drop=True)
        # Only fill single-observation std with 0.0 when roll_mean itself is valid (not NaN)
        out[w_std_name] = np.where(out[w_mean_name].notna(), raw_std.fillna(0.0), np.nan)

    # 3. Workload Variability Metrics
    out["cpu_delta_1"] = out[cpu_col] - out[f"{cpu_col}_lag_1"]

    if "min_cpu" in out.columns and "max_cpu" in out.columns:
        out["cpu_spread"] = out["max_cpu"] - out["min_cpu"]
        out["peak_to_avg_ratio"] = out["max_cpu"] / (out[cpu_col] + 1e-4)

    out = out.drop(columns=["_contiguous_seg"])
    return out


def extract_azure_2019_features(df: pd.DataFrame) -> pd.DataFrame:
    """Full feature engineering pipeline for Azure 2019 workload records."""
    df_time = compute_time_features(df)
    df_features = compute_lag_and_rolling_features(df_time)
    return df_features
