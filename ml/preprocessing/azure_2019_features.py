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
) -> pd.DataFrame:
    """Generate lagged and rolling statistics strictly backwards in time.

    Enforces zero future-data leakage:
    - All lags are strictly t - k where k >= 1.
    - All rolling calculations use closed='left' or shift(1) to avoid including current/future values.

    Args:
        df: DataFrame containing at least [vm_id_col, cpu_col, timestamp_col].
        vm_id_col: Column identifying unique VM instances.
        cpu_col: Target CPU column (typically 'avg_cpu').
        timestamp_col: Monotonic timestamp column.
        lag_steps: Step lags in units of 5-minute intervals.
        rolling_windows: Window sizes in units of 5-minute intervals.

    Returns:
        DataFrame enriched with lag, rolling, and variability columns.
    """
    # Sort strictly by VM and timestamp to ensure correct chronological sequencing
    out = df.sort_values([vm_id_col, timestamp_col]).copy()

    # Group by VM instance
    grouped = out.groupby(vm_id_col)[cpu_col]

    # 1. Past Lags (strictly k >= 1 steps prior)
    for k in lag_steps:
        lag_name = f"{cpu_col}_lag_{k}"
        out[lag_name] = grouped.shift(k)

    # 2. Backward-looking Rolling Statistics on shifted series (no leakage)
    # Shifting by 1 ensures the current step value is NOT included in the summary
    shifted_grouped = out.groupby(vm_id_col)[f"{cpu_col}_lag_1"]

    for w in rolling_windows:
        w_min_name = f"{cpu_col}_roll_min_{w}"
        w_max_name = f"{cpu_col}_roll_max_{w}"
        w_mean_name = f"{cpu_col}_roll_mean_{w}"
        w_std_name = f"{cpu_col}_roll_std_{w}"

        roll = shifted_grouped.rolling(window=w, min_periods=1)
        # Drop multilevel index to align with original dataframe
        out[w_min_name] = roll.min().reset_index(level=0, drop=True)
        out[w_max_name] = roll.max().reset_index(level=0, drop=True)
        out[w_mean_name] = roll.mean().reset_index(level=0, drop=True)
        out[w_std_name] = roll.std().fillna(0.0).reset_index(level=0, drop=True)

    # 3. Workload Variability Metrics
    # Immediate rate of change between t and t-1
    out["cpu_delta_1"] = out[cpu_col] - out[f"{cpu_col}_lag_1"]

    # Spread between min and max within current reading
    if "min_cpu" in out.columns and "max_cpu" in out.columns:
        out["cpu_spread"] = out["max_cpu"] - out["min_cpu"]
        # Peak-to-average ratio (guard against div-by-zero)
        out["peak_to_avg_ratio"] = out["max_cpu"] / (out[cpu_col] + 1e-4)

    return out


def extract_azure_2019_features(df: pd.DataFrame) -> pd.DataFrame:
    """Full feature engineering pipeline for Azure 2019 workload records."""
    df_time = compute_time_features(df)
    df_features = compute_lag_and_rolling_features(df_time)
    return df_features
