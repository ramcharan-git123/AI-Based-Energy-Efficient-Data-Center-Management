"""Dataset Preparation and Feature Loading for Workload Forecasting.

Extracts multi-step time series for a cohort of VMs from the Azure 2019 dataset,
applies zero-leakage feature engineering, constructs multi-horizon future targets,
and caches the processed dataset as Parquet.
"""

import logging
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from backend.app.core.config import settings
from ml.data.azure_2019_loader import stream_cpu_readings
from ml.forecasting.split import create_multi_horizon_targets
from ml.preprocessing.azure_2019_features import extract_azure_2019_features

logger = logging.getLogger(__name__)

# Standard feature set for ML forecasting models
DEFAULT_FEATURE_COLS: list[str] = [
    "avg_cpu",
    "min_cpu",
    "max_cpu",
    "hour_sin",
    "hour_cos",
    "avg_cpu_lag_1",
    "avg_cpu_lag_2",
    "avg_cpu_lag_3",
    "avg_cpu_roll_min_3",
    "avg_cpu_roll_max_3",
    "avg_cpu_roll_mean_3",
    "avg_cpu_roll_std_3",
    "avg_cpu_roll_min_6",
    "avg_cpu_roll_max_6",
    "avg_cpu_roll_mean_6",
    "avg_cpu_roll_std_6",
    "cpu_delta_1",
    "cpu_spread",
    "peak_to_avg_ratio",
]


def load_or_create_forecasting_dataset(
    target_vms: int = 100,
    max_files: int = 2,
    chunk_size: int = 200000,
    horizons: Sequence[int] = (1, 3, 6),
    output_path: Path | None = None,
    force_recompute: bool = False,
) -> pd.DataFrame:
    """Load cached forecasting dataset or stream and build from raw Azure 2019 files.

    Args:
        target_vms: Number of distinct VM instances in the telemetry cohort.
        max_files: Number of consecutive Azure 2019 GZ CSV chunks to scan.
        chunk_size: Streaming chunk size in rows.
        horizons: Target horizons in 5-minute step units (1=5m, 3=15m, 6=30m).
        output_path: Destination parquet file path.
        force_recompute: If True, re-extracts from raw files even if cache exists.

    Returns:
        Processed DataFrame with features and multi-horizon target columns.
    """
    if output_path is None:
        output_path = settings.data_dir / "processed" / "azure_2019_forecasting_dataset.parquet"

    output_path = Path(output_path)

    if output_path.exists() and not force_recompute:
        logger.info("Loading cached forecasting dataset from %s", output_path)
        df = pd.read_parquet(output_path)
        logger.info("Loaded %d rows across %d VMs from cache.", len(df), df["vm_id"].nunique())
        return df

    logger.info("Extracting forecasting telemetry cohort (%d VMs) from raw files...", target_vms)
    matching_files = sorted(
        list(settings.dataset_dir.glob(settings.dataset_files.azure_2019_cpu_file_pattern))
    )
    if not matching_files:
        raise FileNotFoundError(
            f"No Azure 2019 CPU reading files found in {settings.dataset_dir}"
        )

    files_to_read = matching_files[:max_files]
    cohort_vms: set[str] | None = None
    cohort_records: list[pd.DataFrame] = []

    for f_path in files_to_read:
        logger.info("Scanning %s ...", f_path.name)
        for chunk in stream_cpu_readings(f_path, chunk_size=chunk_size):
            if cohort_vms is None:
                valid_chunk = chunk[chunk["is_valid_reading"]]
                unique_vms = valid_chunk["vm_id"].unique()
                cohort_vms = set(unique_vms[:target_vms])
                logger.info("Selected %d VMs for continuous telemetry tracking.", len(cohort_vms))

            matched = chunk[chunk["vm_id"].isin(cohort_vms)]
            if not matched.empty:
                cohort_records.append(matched)

    if not cohort_records:
        raise ValueError("No matching records extracted for the VM cohort.")

    raw_df = pd.concat(cohort_records, ignore_index=True)
    logger.info("Raw telemetry extracted: %d records. Engineering features...", len(raw_df))

    # Apply zero-leakage feature engineering
    featured_df = extract_azure_2019_features(raw_df)

    # Construct multi-horizon forward targets
    featured_df = create_multi_horizon_targets(
        featured_df,
        target_col="avg_cpu",
        horizons=horizons,
        group_col="vm_id",
        time_col="step_index",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    featured_df.to_parquet(output_path, index=False)
    logger.info(
        "Saved processed forecasting dataset to %s (%d rows, %d VMs, %d time steps)",
        output_path,
        len(featured_df),
        featured_df["vm_id"].nunique(),
        featured_df["step_index"].nunique(),
    )

    return featured_df


def prepare_horizon_data(
    df: pd.DataFrame,
    horizon: int,
    feature_cols: Sequence[str] | None = None,
    target_prefix: str = "target_h",
) -> pd.DataFrame:
    """Filter and sanitize dataset for a specific forecasting horizon.

    Drops initial rows where past lags are not yet available (NaN) and
    final rows where the forward target extends past the trace horizon.

    Args:
        df: Featured DataFrame.
        horizon: Target step horizon (e.g. 1, 3, or 6).
        feature_cols: List of feature column names.
        target_prefix: Prefix for target column name.

    Returns:
        Clean DataFrame with complete features and valid target.
    """
    if feature_cols is None:
        feature_cols = DEFAULT_FEATURE_COLS

    target_col = f"{target_prefix}{horizon}"
    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' not found in DataFrame.")

    required_cols = list(feature_cols) + [target_col, "step_index", "vm_id"]
    for c in required_cols:
        if c not in df.columns:
            raise KeyError(f"Required column '{c}' missing from DataFrame.")

    subset = df[required_cols].dropna().copy()
    subset = subset.sort_values(["step_index", "vm_id"]).reset_index(drop=True)
    return subset
