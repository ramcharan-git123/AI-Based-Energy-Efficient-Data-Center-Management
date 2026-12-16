"""Azure 2019 Workload Trace Loader.

Provides memory-efficient, chunked streaming access to Azure 2019 compressed
trace files (.csv.gz) with schema validation and sampling interval verification.

Dataset Semantics:
- CPU Readings (trace_data_vm_cpu_readings_*.csv.gz):
  Columns: [timestamp, vm_id, min_cpu, max_cpu, avg_cpu]
  Sampling Interval: 300 seconds (5.0 minutes).
  Values: CPU percentages in [0.0, 100.0].
- VM Table (trace_data_vmtable_*.csv.gz):
  Columns: [vm_id, subscription_id, deployment_id, timestamp_created,
            timestamp_deleted, max_cpu, avg_cpu, p95_cpu, vm_category,
            vm_virtual_core_bucket, vm_memory_bucket]
"""

import gzip
import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from backend.app.core.exceptions import DatasetCorruptionError, DatasetNotFoundError

logger = logging.getLogger(__name__)

# Official Azure 2019 vmtable bucket-to-numeric mappings
# Buckets '>24' and '>64' map to documented lower-next-tier defaults (32 vCPU, 128 GB RAM).
AZURE_2019_CORE_BUCKET_MAP: dict[str, float] = {
    "2": 2.0,
    "4": 4.0,
    "8": 8.0,
    "12": 12.0,
    "24": 24.0,
    ">24": 32.0,
}
AZURE_2019_MEMORY_BUCKET_MAP: dict[str, float] = {
    "2": 2.0,
    "4": 4.0,
    "8": 8.0,
    "32": 32.0,
    "64": 64.0,
    ">64": 128.0,
}
_PARTITION_INDEX_RE = re.compile(r"file-(\d+)-of-(\d+)")

# Column specifications based on official schema.csv
CPU_READINGS_COLUMNS = ["timestamp", "vm_id", "min_cpu", "max_cpu", "avg_cpu"]
VMTABLE_COLUMNS = [
    "vm_id",
    "subscription_id",
    "deployment_id",
    "timestamp_created",
    "timestamp_deleted",
    "max_cpu",
    "avg_cpu",
    "p95_cpu",
    "vm_category",
    "vm_virtual_core_bucket",
    "vm_memory_bucket",
]


@dataclass(frozen=True)
class SamplingIntervalStats:
    """Summary of time deltas between successive unique timestamps."""

    unique_timestamps: int
    median_delta_seconds: float
    min_delta_seconds: float
    max_delta_seconds: float
    is_five_minute_interval: bool


def stream_cpu_readings(
    file_path: Path,
    chunk_size: int = 50000,
    max_chunks: int | None = None,
    flag_anomalies: bool = True,
) -> Iterator[pd.DataFrame]:
    """Stream compressed Azure 2019 CPU readings in memory-efficient chunks.

    Args:
        file_path: Path to trace_data_vm_cpu_readings-file-*.csv.gz.
        chunk_size: Number of records per chunk.
        max_chunks: Upper limit on yielded chunks.
        flag_anomalies: If True, adds boolean quality flag columns without dropping rows.

    Yields:
        DataFrame chunks with typed columns:
        - timestamp (int)
        - vm_id (str)
        - min_cpu, max_cpu, avg_cpu (float)
    """
    if not file_path.exists():
        raise DatasetNotFoundError(
            f"Azure 2019 CPU readings file not found at '{file_path}'",
            details={"path": str(file_path)},
        )

    chunks_yielded = 0
    try:
        # Use pandas text reader with gzip compression in chunks
        reader = pd.read_csv(
            file_path,
            compression="gzip",
            header=None,
            names=CPU_READINGS_COLUMNS,
            chunksize=chunk_size,
            dtype={
                "timestamp": "int64",
                "vm_id": "string",
                "min_cpu": "float64",
                "max_cpu": "float64",
                "avg_cpu": "float64",
            },
        )

        for chunk in reader:
            if flag_anomalies:
                # Validation checks without silent deletion
                is_out_of_range = (
                    (chunk["min_cpu"] < 0.0)
                    | (chunk["min_cpu"] > 100.0)
                    | (chunk["max_cpu"] < 0.0)
                    | (chunk["max_cpu"] > 100.0)
                    | (chunk["avg_cpu"] < 0.0)
                    | (chunk["avg_cpu"] > 100.0)
                )
                is_inverted_bounds = chunk["min_cpu"] > chunk["max_cpu"]
                is_mean_inconsistent = (chunk["avg_cpu"] < chunk["min_cpu"]) | (
                    chunk["avg_cpu"] > chunk["max_cpu"]
                )

                chunk["is_valid_reading"] = ~(
                    is_out_of_range | is_inverted_bounds | is_mean_inconsistent
                )
                chunk["anomaly_flags"] = (
                    is_out_of_range.astype(int) * 1
                    + is_inverted_bounds.astype(int) * 2
                    + is_mean_inconsistent.astype(int) * 4
                )

            yield chunk
            chunks_yielded += 1

            if max_chunks is not None and chunks_yielded >= max_chunks:
                break

    except Exception as e:
        raise DatasetCorruptionError(
            f"Error streaming compressed CPU readings from '{file_path}': {e}",
            details={"path": str(file_path), "error": str(e)},
        ) from e


def stream_vmtable(
    file_path: Path,
    chunk_size: int = 50000,
    max_chunks: int | None = None,
) -> Iterator[pd.DataFrame]:
    """Stream compressed Azure 2019 vmtable in memory-efficient chunks."""
    if not file_path.exists():
        raise DatasetNotFoundError(f"vmtable file not found at '{file_path}'")

    chunks_yielded = 0
    try:
        reader = pd.read_csv(
            file_path,
            compression="gzip",
            header=None,
            names=VMTABLE_COLUMNS,
            chunksize=chunk_size,
            dtype={
                "vm_id": "string",
                "subscription_id": "string",
                "deployment_id": "string",
                "timestamp_created": "int64",
                "timestamp_deleted": "float64",  # May have null/float representation
                "max_cpu": "float64",
                "avg_cpu": "float64",
                "p95_cpu": "float64",
                "vm_category": "string",
                "vm_virtual_core_bucket": "string",
                "vm_memory_bucket": "string",
            },
        )

        for chunk in reader:
            chunk["duration_seconds"] = chunk["timestamp_deleted"] - chunk["timestamp_created"]
            yield chunk
            chunks_yielded += 1

            if max_chunks is not None and chunks_yielded >= max_chunks:
                break

    except Exception as e:
        raise DatasetCorruptionError(f"Error streaming vmtable from '{file_path}': {e}") from e


def verify_sampling_interval(
    file_path: Path, target_distinct_timestamps: int = 5, max_rows: int = 1500000
) -> SamplingIntervalStats:
    """Inspect the beginning of a CPU readings file until N distinct timestamps are observed."""
    if not file_path.exists():
        raise DatasetNotFoundError(f"File not found at '{file_path}'")

    timestamps = set()
    with gzip.open(file_path, "rt", encoding="utf-8", errors="replace") as f:
        for idx, line in enumerate(f):
            if len(timestamps) >= target_distinct_timestamps or idx >= max_rows:
                break
            parts = line.split(",", 2)
            if parts and parts[0].isdigit():
                timestamps.add(int(parts[0]))

    if len(timestamps) < 2:
        return SamplingIntervalStats(
            unique_timestamps=len(timestamps),
            median_delta_seconds=0.0,
            min_delta_seconds=0.0,
            max_delta_seconds=0.0,
            is_five_minute_interval=False,
        )

    sorted_ts = sorted(list(timestamps))
    deltas = [sorted_ts[i + 1] - sorted_ts[i] for i in range(len(sorted_ts) - 1)]

    s_deltas = pd.Series(deltas)
    median_delta = float(s_deltas.median())
    min_delta = float(s_deltas.min())
    max_delta = float(s_deltas.max())

    return SamplingIntervalStats(
        unique_timestamps=len(timestamps),
        median_delta_seconds=median_delta,
        min_delta_seconds=min_delta,
        max_delta_seconds=max_delta,
        is_five_minute_interval=(median_delta == 300.0),
    )


def discover_azure_2019_cpu_partitions(dataset_dir: Path, pattern: str) -> list[Path]:
    """Discover Azure 2019 CPU reading partitions sorted numerically by partition index."""
    matched = list(dataset_dir.glob(pattern))

    def _sort_key(p: Path) -> tuple[int, str]:
        m = _PARTITION_INDEX_RE.search(p.name)
        return (int(m.group(1)), p.name) if m else (10**9, p.name)

    return sorted(matched, key=_sort_key)


def parse_azure_2019_core_bucket(bucket: str) -> float:
    """Parse an Azure 2019 vm_virtual_core_bucket string into numeric vCPU count."""
    key = str(bucket).strip()
    if key in AZURE_2019_CORE_BUCKET_MAP:
        return AZURE_2019_CORE_BUCKET_MAP[key]
    try:
        return float(key.lstrip(">"))
    except ValueError as exc:
        raise ValueError(f"Unrecognized Azure 2019 core bucket: '{bucket}'") from exc


def parse_azure_2019_memory_bucket(bucket: str) -> float:
    """Parse an Azure 2019 vm_memory_bucket string into numeric RAM (GB)."""
    key = str(bucket).strip()
    if key in AZURE_2019_MEMORY_BUCKET_MAP:
        return AZURE_2019_MEMORY_BUCKET_MAP[key]
    try:
        return float(key.lstrip(">"))
    except ValueError as exc:
        raise ValueError(f"Unrecognized Azure 2019 memory bucket: '{bucket}'") from exc


def load_vmtable_metadata_for_vms(
    vmtable_path: Path,
    vm_ids: set[str],
    chunk_size: int = 200000,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Stream Azure 2019 vmtable in chunks and extract verified metadata for target VM IDs.

    Never joins against Azure 2020 SQLite or invents missing mappings.
    Returns (metadata_df, stats_dict) reporting exact match counts and any unmatched IDs.
    """
    if not vm_ids:
        return pd.DataFrame(), {"requested_vms": 0, "matched_vms": 0, "unmatched_vms": 0, "rows_scanned": 0}

    matched_chunks: list[pd.DataFrame] = []
    rows_scanned = 0
    found_ids: set[str] = set()

    for chunk in stream_vmtable(vmtable_path, chunk_size=chunk_size):
        rows_scanned += len(chunk)
        sub = chunk[chunk["vm_id"].isin(vm_ids)]
        if not sub.empty:
            matched_chunks.append(sub)
            found_ids.update(sub["vm_id"].astype(str).tolist())
            if len(found_ids) >= len(vm_ids):
                break

    if matched_chunks:
        meta_df = pd.concat(matched_chunks, ignore_index=True).drop_duplicates(
            subset=["vm_id"], keep="first"
        )
        meta_df["vm_vcpu"] = meta_df["vm_virtual_core_bucket"].map(parse_azure_2019_core_bucket)
        meta_df["vm_ram_gb"] = meta_df["vm_memory_bucket"].map(parse_azure_2019_memory_bucket)
    else:
        meta_df = pd.DataFrame(columns=VMTABLE_COLUMNS + ["duration_seconds", "vm_vcpu", "vm_ram_gb"])

    unmatched = len(vm_ids) - len(found_ids)
    if unmatched > 0:
        logger.warning(
            "Azure 2019 vmtable lookup: %d of %d VM IDs were not found in %s.",
            unmatched,
            len(vm_ids),
            vmtable_path.name,
        )

    stats = {
        "requested_vms": len(vm_ids),
        "matched_vms": len(found_ids),
        "unmatched_vms": unmatched,
        "rows_scanned": rows_scanned,
    }
    return meta_df, stats
