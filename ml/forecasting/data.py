"""Dataset Preparation and Feature Loading for Workload Forecasting.

Extracts multi-step time series for a cohort of VMs from the Azure 2019 dataset,
applies zero-leakage feature engineering, constructs multi-horizon future targets,
and caches the processed dataset as Parquet.
"""

import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.app.core.config import settings
from ml.data.azure_2019_loader import (
    discover_azure_2019_cpu_partitions,
    load_vmtable_metadata_for_vms,
    stream_cpu_readings,
)
from ml.forecasting.split import create_multi_horizon_targets
from ml.preprocessing.azure_2019_features import extract_azure_2019_features

logger = logging.getLogger(__name__)

# Legacy Phase 1 feature set (19 features, includes hour_sin/hour_cos for Phase 1 artifact compatibility)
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

# Phase 2 leakage-safe feature set (17 features): omits hour_sin/hour_cos because the
# locally available 3-of-195 partitions cover ~11 hours (< 1 full 24h diurnal cycle),
# preventing out-of-domain extrapolation on unseen hours in validation/test splits.
PHASE2_FEATURE_COLS: list[str] = [
    c for c in DEFAULT_FEATURE_COLS if c not in ("hour_sin", "hour_cos")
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


def _stratified_sample_vms(
    meta_df: pd.DataFrame,
    target_vms: int,
    random_seed: int = 42,
) -> list[str]:
    """Reproducibly sample VMs stratified by (vm_category, vm_virtual_core_bucket)."""
    if len(meta_df) <= target_vms:
        return sorted(meta_df["vm_id"].astype(str).tolist())

    rng = np.random.RandomState(random_seed)
    work = meta_df[["vm_id", "vm_category", "vm_virtual_core_bucket"]].copy()
    work["stratum"] = (
        work["vm_category"].astype(str) + "|" + work["vm_virtual_core_bucket"].astype(str)
    )
    work = work.sort_values(["stratum", "vm_id"]).reset_index(drop=True)

    counts = work["stratum"].value_counts().sort_index()
    total = len(work)
    allocations: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []

    for stratum, cnt in counts.items():
        exact = (cnt / total) * target_vms
        base = min(int(exact), int(cnt))
        allocations[stratum] = base
        remainders.append((exact - base, stratum))

    shortfall = target_vms - sum(allocations.values())
    for _, stratum in sorted(remainders, key=lambda x: (-x[0], x[1])):
        if shortfall <= 0:
            break
        if allocations[stratum] < int(counts[stratum]):
            allocations[stratum] += 1
            shortfall -= 1

    selected: list[str] = []
    for stratum, n_take in sorted(allocations.items()):
        if n_take <= 0:
            continue
        pool = work[work["stratum"] == stratum]["vm_id"].astype(str).to_numpy()
        chosen = rng.choice(pool, size=n_take, replace=False)
        selected.extend(chosen.tolist())

    return sorted(selected)


def build_phase2_azure_2019_dataset(
    target_vms: int = 200,
    candidate_pool_size: int = 5000,
    random_seed: int = 42,
    chunk_size: int = 200000,
    horizons: Sequence[int] = (1, 3, 6),
    output_path: Path | None = None,
    manifest_path: Path | None = None,
    force_recompute: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build or load the Phase 2 Azure 2019 dataset across ALL locally available CPU partitions.

    Key scientific integrity guarantees:
    1. Scans all locally available partitions (partitions 1, 2, and 3 of 195) via chunked streaming.
    2. Explicitly records exact partition names and that 3 of 195 partitions are present.
    3. Enriches sampled VMs using Azure 2019's own vmtable metadata (never Azure 2020 SQLite).
    4. Uses reproducible stratified sampling across (vm_category, vm_virtual_core_bucket).
    5. Filters invalid readings across all chunks and computes gap-safe lags/rollings/targets.
    6. Writes to data/processed/phase2/ without overwriting Phase 1 artifacts.
    """
    phase2_dir = settings.data_dir / "processed" / "phase2"
    output_path = Path(output_path) if output_path else phase2_dir / "azure_2019_3part_dataset.parquet"
    manifest_path = (
        Path(manifest_path) if manifest_path else phase2_dir / "azure_2019_3part_manifest.json"
    )

    if output_path.exists() and manifest_path.exists() and not force_recompute:
        logger.info("Loading cached Phase 2 3-partition dataset from %s", output_path)
        df = pd.read_parquet(output_path)
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)
        return df, manifest

    cpu_partitions = discover_azure_2019_cpu_partitions(
        settings.dataset_dir, settings.dataset_files.azure_2019_cpu_file_pattern
    )
    if not cpu_partitions:
        raise FileNotFoundError(f"No Azure 2019 CPU partitions found in {settings.dataset_dir}")

    vmtable_path = settings.get_dataset_file("azure_2019_vmtable")

    # Step 1: Collect candidate valid VMs from the initial timestamp of partition 1
    first_chunk = next(stream_cpu_readings(cpu_partitions[0], chunk_size=chunk_size, max_chunks=1))
    valid_first = first_chunk[first_chunk["is_valid_reading"]]
    initial_vm_pool = sorted(valid_first["vm_id"].astype(str).unique().tolist())[:candidate_pool_size]

    # Step 2: Match candidates against Azure 2019 vmtable (chunked, read-only)
    meta_df, vmtable_stats = load_vmtable_metadata_for_vms(
        vmtable_path=vmtable_path,
        vm_ids=set(initial_vm_pool),
        chunk_size=chunk_size,
    )
    if meta_df.empty:
        raise ValueError("No candidate Azure 2019 VMs matched vmtable metadata.")

    # Step 3: Reproducible stratified sampling across category x core bucket
    selected_vm_ids = _stratified_sample_vms(meta_df, target_vms=target_vms, random_seed=random_seed)
    cohort_vms = set(selected_vm_ids)
    selected_meta = meta_df[meta_df["vm_id"].isin(cohort_vms)].copy()

    # Step 4: Stream ALL available CPU partitions in chunks (never loading whole files into RAM)
    cohort_records: list[pd.DataFrame] = []
    partition_stats: list[dict[str, Any]] = []
    total_raw_rows_scanned = 0
    total_invalid_rows_skipped = 0

    for part_path in cpu_partitions:
        part_scanned = 0
        part_matched = 0
        part_invalid = 0
        part_ts_min: int | None = None
        part_ts_max: int | None = None

        logger.info("Streaming Azure 2019 partition %s ...", part_path.name)
        for chunk in stream_cpu_readings(part_path, chunk_size=chunk_size):
            part_scanned += len(chunk)
            c_min = int(chunk["timestamp"].min())
            c_max = int(chunk["timestamp"].max())
            part_ts_min = c_min if part_ts_min is None else min(part_ts_min, c_min)
            part_ts_max = c_max if part_ts_max is None else max(part_ts_max, c_max)

            matched = chunk[chunk["vm_id"].isin(cohort_vms)]
            if not matched.empty:
                invalid_cnt = int((~matched["is_valid_reading"]).sum())
                part_invalid += invalid_cnt
                valid_matched = matched[matched["is_valid_reading"]]
                if not valid_matched.empty:
                    part_matched += len(valid_matched)
                    cohort_records.append(valid_matched)

        total_raw_rows_scanned += part_scanned
        total_invalid_rows_skipped += part_invalid
        partition_stats.append(
            {
                "filename": part_path.name,
                "rows_scanned": part_scanned,
                "cohort_valid_rows_extracted": part_matched,
                "cohort_invalid_rows_skipped": part_invalid,
                "timestamp_min_sec": part_ts_min,
                "timestamp_max_sec": part_ts_max,
            }
        )

    if not cohort_records:
        raise ValueError("No valid cohort readings extracted across Azure 2019 partitions.")

    raw_df = pd.concat(cohort_records, ignore_index=True)

    # Step 5: Merge verified Azure 2019 vmtable attributes onto telemetry
    meta_cols = [
        "vm_id",
        "vm_category",
        "vm_virtual_core_bucket",
        "vm_memory_bucket",
        "vm_vcpu",
        "vm_ram_gb",
    ]
    raw_df = raw_df.merge(selected_meta[meta_cols], on="vm_id", how="left")

    # Step 6: Gap-safe feature engineering & multi-horizon target construction
    featured_df = extract_azure_2019_features(raw_df)
    featured_df = create_multi_horizon_targets(
        featured_df,
        target_col="avg_cpu",
        horizons=horizons,
        group_col="vm_id",
        time_col="step_index",
    )

    # Verify timestamp continuity across cohort
    diffs = featured_df.sort_values(["vm_id", "step_index"]).groupby("vm_id")["step_index"].diff().dropna()
    gap_count = int((diffs != 1).sum())

    manifest: dict[str, Any] = {
        "dataset": "Azure Public Dataset v2 (2019)",
        "partition_coverage_note": (
            f"Uses {len(cpu_partitions)} of 195 total Azure 2019 CPU reading partitions "
            "(all locally available partitions; does NOT represent the full 30-day 195-partition trace)."
        ),
        "partitions_used": [p.name for p in cpu_partitions],
        "partition_details": partition_stats,
        "total_raw_rows_scanned": total_raw_rows_scanned,
        "cohort_invalid_rows_skipped": total_invalid_rows_skipped,
        "vmtable_source": vmtable_path.name,
        "vmtable_lookup_stats": vmtable_stats,
        "sampling_method": "Deterministic stratified sampling by (vm_category, vm_virtual_core_bucket)",
        "candidate_pool_size": candidate_pool_size,
        "random_seed": random_seed,
        "target_vms_requested": target_vms,
        "unique_vms_extracted": int(featured_df["vm_id"].nunique()),
        "extracted_rows": int(len(featured_df)),
        "step_index_min": int(featured_df["step_index"].min()),
        "step_index_max": int(featured_df["step_index"].max()),
        "unique_time_steps": int(featured_df["step_index"].nunique()),
        "duration_hours": round(
            (int(featured_df["timestamp"].max()) - int(featured_df["timestamp"].min())) / 3600.0, 2
        ),
        "per_vm_step_gap_count": gap_count,
        "category_distribution": selected_meta["vm_category"].value_counts().to_dict(),
        "core_bucket_distribution": selected_meta["vm_virtual_core_bucket"].value_counts().to_dict(),
        "memory_bucket_distribution": selected_meta["vm_memory_bucket"].value_counts().to_dict(),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    featured_df.to_parquet(output_path, index=False)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    logger.info(
        "Saved Phase 2 3-partition Azure 2019 dataset to %s (%d rows, %d VMs, %d steps, %.2fh)",
        output_path,
        len(featured_df),
        featured_df["vm_id"].nunique(),
        featured_df["step_index"].nunique(),
        manifest["duration_hours"],
    )
    return featured_df, manifest
