"""Phase 2 Task 5: 10-Partition Azure 2019 Validation & Dual-Cohort Builder.

Provides memory-efficient, chunked validation across multiple sequential Azure 2019
CPU partitions and constructs two independent, strictly leakage-free workload cohorts:
- Cohort A (Representative): Stratified across (vm_category, vm_virtual_core_bucket,
  vm_memory_bucket) preserving real Azure production CPU & memory diversity.
- Cohort B (High-CPU & Bursty): Selected STRICTLY from training-period telemetry
  (never consulting validation/calibration/test timestamps and never modifying or
  scaling CPU readings).

Strictly read-only with respect to raw datasets in D:\\Main el datasets\\.
Never joins Azure 2019 with Azure 2020 SQLite.
"""

from __future__ import annotations

import concurrent.futures
import gzip
import hashlib
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.data.azure_2019_loader import (
    CPU_READINGS_COLUMNS,
    discover_azure_2019_cpu_partitions,
    load_vmtable_metadata_for_vms,
    stream_cpu_readings,
    stream_vmtable,
)
from ml.forecasting.split import create_multi_horizon_targets
from ml.preprocessing.azure_2019_features import extract_azure_2019_features

logger = logging.getLogger(__name__)


def _sha256_file(path: Path, buf_size: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(buf_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _uncompressed_size(path: Path, buf_size: int = 4 * 1024 * 1024) -> int:
    total = 0
    with gzip.open(path, "rb") as f:
        while True:
            b = f.read(buf_size)
            if not b:
                break
            total += len(b)
    return total


def validate_single_partition(
    part_path: Path,
    chunk_size: int = 1_000_000,
    compute_checksum: bool = False,
) -> dict[str, Any]:
    """Stream and validate one compressed Azure 2019 CPU reading partition."""
    t0 = time.perf_counter()
    if not part_path.exists():
        raise FileNotFoundError(f"Partition file not found: {part_path}")

    compressed_bytes = part_path.stat().st_size
    uncompressed_bytes = _uncompressed_size(part_path)
    sha256 = _sha256_file(part_path) if compute_checksum else None

    row_count = 0
    null_counts = {c: 0 for c in CPU_READINGS_COLUMNS}
    invalid_rows = 0
    out_of_order_ts = 0
    within_part_duplicates = 0
    prev_chunk_last_ts: int | None = None
    first_ts: int | None = None
    last_ts: int | None = None
    cur_min_ts: int | None = None
    cur_max_ts: int | None = None
    min_ts_vms: set[str] = set()
    max_ts_vms: set[str] = set()
    ts_counts: dict[int, int] = {}
    vm_set: set[str] = set()
    # Track per-timestamp unique VM counts to detect exact within-partition (ts, vm_id) duplicates
    ts_active_vms: dict[int, set[str]] = {}
    cpu_sum = 0.0
    cpu_ge_50 = 0
    cpu_ge_80 = 0

    reader = pd.read_csv(
        part_path,
        compression="gzip",
        header=None,
        names=CPU_READINGS_COLUMNS,
        chunksize=chunk_size,
        dtype={
            "timestamp": "float64",  # float64 allows detecting any NaN without crashing
            "vm_id": "object",
            "min_cpu": "float64",
            "max_cpu": "float64",
            "avg_cpu": "float64",
        },
    )

    for chunk in reader:
        if len(chunk.columns) != 5:
            raise ValueError(f"Schema mismatch in {part_path.name}: {len(chunk.columns)} columns")
        row_count += len(chunk)

        for col in CPU_READINGS_COLUMNS:
            null_counts[col] += int(chunk[col].isna().sum())

        valid_ts_mask = chunk["timestamp"].notna()
        ts_arr = chunk.loc[valid_ts_mask, "timestamp"].astype("int64").to_numpy()
        vm_arr = chunk.loc[valid_ts_mask, "vm_id"].astype(str).to_numpy()

        if len(ts_arr) > 0:
            if first_ts is None:
                first_ts = int(ts_arr[0])
            if prev_chunk_last_ts is not None and int(ts_arr[0]) < prev_chunk_last_ts:
                out_of_order_ts += 1
            out_of_order_ts += int((ts_arr[1:] < ts_arr[:-1]).sum())
            last_ts = int(ts_arr[-1])
            prev_chunk_last_ts = last_ts

            c_min = int(ts_arr.min())
            c_max = int(ts_arr.max())
            if cur_min_ts is None or c_min < cur_min_ts:
                cur_min_ts = c_min
                min_ts_vms = set(vm_arr[ts_arr == cur_min_ts].tolist())
            elif c_min == cur_min_ts:
                min_ts_vms.update(vm_arr[ts_arr == cur_min_ts].tolist())

            if cur_max_ts is None or c_max > cur_max_ts:
                cur_max_ts = c_max
                max_ts_vms = set(vm_arr[ts_arr == cur_max_ts].tolist())
            elif c_max == cur_max_ts:
                max_ts_vms.update(vm_arr[ts_arr == cur_max_ts].tolist())

            vm_set.update(pd.unique(vm_arr).tolist())

            # Count rows per timestamp & detect exact (timestamp, vm_id) duplicates
            # Only timestamps still active at chunk boundaries need cross-chunk set retention
            unique_ts_in_chunk = np.unique(ts_arr)
            for t_val in unique_ts_in_chunk:
                ti = int(t_val)
                t_vms = vm_arr[ts_arr == ti]
                t_cnt = len(t_vms)
                ts_counts[ti] = ts_counts.get(ti, 0) + t_cnt
                seen = ts_active_vms.get(ti)
                if seen is None:
                    seen = set(t_vms.tolist())
                    within_part_duplicates += t_cnt - len(seen)
                    ts_active_vms[ti] = seen
                else:
                    before = len(seen)
                    seen.update(t_vms.tolist())
                    added = len(seen) - before
                    within_part_duplicates += t_cnt - added

            # Free completed earlier timestamps from memory (data is timestamp-ordered)
            if out_of_order_ts == 0:
                max_ts_seen = int(unique_ts_in_chunk[-1])
                for old_t in list(ts_active_vms.keys()):
                    if old_t < max_ts_seen:
                        del ts_active_vms[old_t]

        min_a = chunk["min_cpu"].to_numpy()
        max_a = chunk["max_cpu"].to_numpy()
        avg_a = chunk["avg_cpu"].to_numpy()
        inv_mask = (
            np.isnan(min_a)
            | np.isnan(max_a)
            | np.isnan(avg_a)
            | (min_a < 0.0)
            | (min_a > 100.0)
            | (max_a < 0.0)
            | (max_a > 100.0)
            | (avg_a < 0.0)
            | (avg_a > 100.0)
            | (min_a > max_a)
            | (avg_a < min_a)
            | (avg_a > max_a)
        )
        invalid_rows += int(inv_mask.sum())
        valid_avg = avg_a[~inv_mask]
        cpu_sum += float(valid_avg.sum())
        cpu_ge_50 += int((valid_avg >= 50.0).sum())
        cpu_ge_80 += int((valid_avg >= 80.0).sum())

    sorted_ts = sorted(ts_counts.keys())
    deltas = sorted({sorted_ts[i + 1] - sorted_ts[i] for i in range(len(sorted_ts) - 1)})
    interior_counts = [v for k, v in ts_counts.items() if k not in (cur_min_ts, cur_max_ts)]
    valid_count = max(row_count - invalid_rows, 1)

    return {
        "filename": part_path.name,
        "compressed_bytes": compressed_bytes,
        "compressed_mb": round(compressed_bytes / (1024**2), 2),
        "uncompressed_bytes": uncompressed_bytes,
        "uncompressed_mb": round(uncompressed_bytes / (1024**2), 2),
        "compression_ratio": round(uncompressed_bytes / max(compressed_bytes, 1), 2),
        "sha256": sha256,
        "row_count": row_count,
        "unique_vms": len(vm_set),
        "unique_timestamps": len(sorted_ts),
        "timestamp_min_sec": cur_min_ts,
        "timestamp_max_sec": cur_max_ts,
        "first_row_ts": first_ts,
        "last_row_ts": last_ts,
        "duration_hours": round((cur_max_ts - cur_min_ts) / 3600.0, 4)
        if cur_min_ts is not None and cur_max_ts is not None
        else 0.0,
        "is_globally_monotonic_ts": out_of_order_ts == 0,
        "out_of_order_ts_transitions": out_of_order_ts,
        "unique_ts_deltas_sec": deltas,
        "within_partition_duplicate_ts_vm_count": within_part_duplicates,
        "null_counts": null_counts,
        "invalid_reading_rows": invalid_rows,
        "rows_at_min_ts": ts_counts.get(cur_min_ts, 0) if cur_min_ts is not None else 0,
        "rows_at_max_ts": ts_counts.get(cur_max_ts, 0) if cur_max_ts is not None else 0,
        "median_rows_per_interior_ts": int(np.median(interior_counts)) if interior_counts else 0,
        "mean_avg_cpu_valid": round(cpu_sum / valid_count, 4),
        "pct_rows_avg_cpu_ge_50": round(100.0 * cpu_ge_50 / valid_count, 3),
        "pct_rows_avg_cpu_ge_80": round(100.0 * cpu_ge_80 / valid_count, 3),
        "scan_seconds": round(time.perf_counter() - t0, 2),
        # Internal sets stripped before JSON serialization
        "_vm_set": vm_set,
        "_ts_set": set(sorted_ts),
        "_min_ts_vms": min_ts_vms,
        "_max_ts_vms": max_ts_vms,
    }


def _validate_worker(args: tuple[str, int, bool]) -> dict[str, Any]:
    path_str, chunk_size, compute_checksum = args
    return validate_single_partition(
        Path(path_str), chunk_size=chunk_size, compute_checksum=compute_checksum
    )


def validate_all_partitions(
    partition_paths: list[Path],
    vmtable_path: Path,
    checksums_map: dict[str, dict[str, Any]] | None = None,
    chunk_size: int = 1_000_000,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Validate all sequential partitions, boundary continuity, duplicates, and vmtable match."""
    if not partition_paths:
        raise ValueError("No partition files supplied for validation.")

    checksums_map = checksums_map or {}
    worker_args = [
        (str(p), chunk_size, p.name not in checksums_map or not checksums_map[p.name].get("sha256"))
        for p in partition_paths
    ]

    if max_workers > 1 and len(partition_paths) > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(max_workers, len(partition_paths))) as ex:
            raw_results = list(ex.map(_validate_worker, worker_args))
    else:
        raw_results = [_validate_worker(a) for a in worker_args]

    # Attach pre-verified SHA-256 if already known
    for res in raw_results:
        if not res["sha256"] and res["filename"] in checksums_map:
            res["sha256"] = checksums_map[res["filename"]].get("sha256")

    # Compute boundary continuity & cross-partition duplicates
    boundaries: list[dict[str, Any]] = []
    total_boundary_duplicates = 0
    all_boundaries_continuous = True

    for i in range(len(raw_results) - 1):
        left = raw_results[i]
        right = raw_results[i + 1]
        ts_overlap = sorted(left["_ts_set"] & right["_ts_set"])
        gap_sec = int(right["timestamp_min_sec"]) - int(left["timestamp_max_sec"])

        if len(ts_overlap) == 1 and ts_overlap[0] == left["timestamp_max_sec"] == right["timestamp_min_sec"]:
            boundary_ts = ts_overlap[0]
            lv = left["_max_ts_vms"]
            rv = right["_min_ts_vms"]
            dup_cnt = len(lv & rv)
            total_boundary_duplicates += dup_cnt
            continuity_type = "split_timestamp_seamless"
            is_continuous = dup_cnt == 0
        elif len(ts_overlap) == 0 and gap_sec == 300:
            boundary_ts = None
            lv = left["_max_ts_vms"]
            rv = right["_min_ts_vms"]
            dup_cnt = 0
            continuity_type = "exact_300s_step_boundary"
            is_continuous = True
        else:
            boundary_ts = ts_overlap[0] if ts_overlap else None
            lv = left["_max_ts_vms"]
            rv = right["_min_ts_vms"]
            dup_cnt = len(lv & rv) if boundary_ts is not None else 0
            total_boundary_duplicates += dup_cnt
            continuity_type = f"irregular_gap_{gap_sec}s_overlap_{len(ts_overlap)}"
            is_continuous = False

        if not is_continuous:
            all_boundaries_continuous = False

        vm_inter = len(left["_vm_set"] & right["_vm_set"])
        vm_union = len(left["_vm_set"] | right["_vm_set"])
        boundaries.append(
            {
                "left_file": left["filename"],
                "right_file": right["filename"],
                "left_max_ts_sec": left["timestamp_max_sec"],
                "right_min_ts_sec": right["timestamp_min_sec"],
                "timestamp_gap_sec": gap_sec,
                "overlapping_timestamps_sec": ts_overlap,
                "continuity_type": continuity_type,
                "is_continuous": is_continuous,
                "left_boundary_vm_count": len(lv),
                "right_boundary_vm_count": len(rv),
                "combined_boundary_vm_count": len(lv | rv) if boundary_ts is not None else None,
                "duplicate_ts_vm_at_boundary": dup_cnt,
                "adjacent_vm_overlap_count": vm_inter,
                "adjacent_vm_jaccard": round(vm_inter / max(vm_union, 1), 4),
            }
        )

    union_vms: set[str] = set()
    inter_all_vms: set[str] | None = None
    union_ts: set[int] = set()
    for r in raw_results:
        union_vms.update(r["_vm_set"])
        inter_all_vms = set(r["_vm_set"]) if inter_all_vms is None else (inter_all_vms & r["_vm_set"])
        union_ts.update(r["_ts_set"])

    sorted_union_ts = sorted(union_ts)
    global_deltas = sorted(
        {sorted_union_ts[i + 1] - sorted_union_ts[i] for i in range(len(sorted_union_ts) - 1)}
    )

    # Check whether final timestamp of final partition is truncated mid-snapshot
    last_part = raw_results[-1]
    last_ts = int(last_part["timestamp_max_sec"])
    median_interior = int(last_part["median_rows_per_interior_ts"])
    last_ts_rows = int(last_part["rows_at_max_ts"])
    is_final_ts_truncated = median_interior > 0 and last_ts_rows < int(0.5 * median_interior)
    complete_ts_max_sec = sorted_union_ts[-2] if (is_final_ts_truncated and len(sorted_union_ts) >= 2) else last_ts
    complete_ts_count = len(sorted_union_ts) - (1 if is_final_ts_truncated else 0)

    # Verify ALL observed VM IDs against vmtable.csv.gz via streaming
    vmtable_rows_scanned = 0
    matched_vms: set[str] = set()
    for chunk in stream_vmtable(vmtable_path, chunk_size=500_000):
        vmtable_rows_scanned += len(chunk)
        hits = chunk.loc[chunk["vm_id"].isin(union_vms), "vm_id"]
        if not hits.empty:
            matched_vms.update(hits.astype(str).tolist())

    unmatched_vm_count = len(union_vms) - len(matched_vms)

    # Strip internal sets before returning
    clean_partitions = []
    for r in raw_results:
        clean = {k: v for k, v in r.items() if not k.startswith("_")}
        clean_partitions.append(clean)

    total_rows = sum(r["row_count"] for r in clean_partitions)
    total_within_dups = sum(r["within_partition_duplicate_ts_vm_count"] for r in clean_partitions)
    total_invalid = sum(r["invalid_reading_rows"] for r in clean_partitions)
    total_nulls = {
        c: sum(r["null_counts"][c] for r in clean_partitions) for c in CPU_READINGS_COLUMNS
    }
    total_comp_bytes = sum(r["compressed_bytes"] for r in clean_partitions)
    total_uncomp_bytes = sum(r["uncompressed_bytes"] for r in clean_partitions)

    return {
        "partition_count": len(clean_partitions),
        "partitions": clean_partitions,
        "boundary_checks": boundaries,
        "summary": {
            "all_partitions_readable": True,
            "all_partitions_monotonic": all(r["is_globally_monotonic_ts"] for r in clean_partitions),
            "all_boundaries_continuous": all_boundaries_continuous,
            "all_deltas_300s": global_deltas == [300],
            "global_ts_deltas_sec": global_deltas,
            "total_rows": total_rows,
            "total_compressed_bytes": total_comp_bytes,
            "total_compressed_gb": round(total_comp_bytes / (1024**3), 4),
            "total_uncompressed_bytes": total_uncomp_bytes,
            "total_uncompressed_gb": round(total_uncomp_bytes / (1024**3), 4),
            "total_unique_vms": len(union_vms),
            "vms_present_in_all_partitions": len(inter_all_vms) if inter_all_vms else 0,
            "total_unique_timestamps_raw": len(sorted_union_ts),
            "raw_timestamp_min_sec": sorted_union_ts[0],
            "raw_timestamp_max_sec": sorted_union_ts[-1],
            "raw_duration_hours": round((sorted_union_ts[-1] - sorted_union_ts[0]) / 3600.0, 4),
            "final_timestamp_truncated": is_final_ts_truncated,
            "final_timestamp_rows": last_ts_rows,
            "final_partition_median_interior_rows": median_interior,
            "complete_unique_timestamps": complete_ts_count,
            "complete_timestamp_max_sec": complete_ts_max_sec,
            "complete_step_index_max": complete_ts_max_sec // 300,
            "complete_duration_hours": round((complete_ts_max_sec - sorted_union_ts[0]) / 3600.0, 4),
            "within_partition_duplicate_ts_vm_total": total_within_dups,
            "boundary_duplicate_ts_vm_total": total_boundary_duplicates,
            "total_duplicate_ts_vm": total_within_dups + total_boundary_duplicates,
            "total_null_counts": total_nulls,
            "total_invalid_reading_rows": total_invalid,
            "vmtable_rows_scanned": vmtable_rows_scanned,
            "vmtable_matched_vms": len(matched_vms),
            "vmtable_unmatched_vms": unmatched_vm_count,
            "vmtable_match_pct": round(100.0 * len(matched_vms) / max(len(union_vms), 1), 4),
        },
    }


def stratified_sample_vms_multi(
    meta_df: pd.DataFrame,
    target_vms: int,
    strata_cols: tuple[str, ...] = ("vm_category", "vm_virtual_core_bucket", "vm_memory_bucket"),
    random_seed: int = 42,
) -> list[str]:
    """Deterministic proportional stratified VM sampler using largest-remainder allocation."""
    if meta_df.empty:
        return []
    work = meta_df[["vm_id", *strata_cols]].drop_duplicates(subset=["vm_id"]).copy()
    if len(work) <= target_vms:
        return sorted(work["vm_id"].astype(str).tolist())

    rng = np.random.RandomState(random_seed)
    work["stratum"] = work[list(strata_cols)].astype(str).agg("|".join, axis=1)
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


def select_cohort_b_training_only(
    partition_paths: list[Path],
    candidate_vm_ids: list[str],
    train_cutoff_ts_sec: int,
    target_vms: int = 200,
    min_train_continuity: float = 0.90,
    high_cpu_avg_threshold: float = 30.0,
    bursty_p95_threshold: float = 55.0,
    bursty_span_threshold: float = 25.0,
    bursty_min_avg: float = 10.0,
    chunk_size: int = 500_000,
    random_seed: int = 42,
    vmtable_meta_df: pd.DataFrame | None = None,
) -> tuple[list[str], pd.DataFrame, dict[str, Any]]:
    """Select Cohort B (naturally high-CPU & bursty VMs) using STRICTLY training-period data.

    Scientific anti-leakage guarantee:
    - Any chunk or row with timestamp > train_cutoff_ts_sec is strictly ignored;
      streaming halts immediately once a partition starts past train_cutoff_ts_sec.
    - Never reads test-period readings or full-30-day vmtable CPU summary columns.
    - Never modifies or scales any CPU utilization values.
    """
    cand_set = set(candidate_vm_ids)
    expected_train_steps = (train_cutoff_ts_sec // 300) + 1
    min_obs_required = max(1, int(np.floor(expected_train_steps * min_train_continuity)))

    # Accumulate strictly training-period avg_cpu & max_cpu readings per candidate VM
    vm_avg_series: dict[str, list[float]] = {}
    vm_max_series: dict[str, list[float]] = {}
    max_ts_consulted: int | None = None
    partitions_consulted: list[str] = []

    for part_path in partition_paths:
        part_used = False
        stopped_early = False
        for chunk in stream_cpu_readings(part_path, chunk_size=chunk_size, flag_anomalies=True):
            c_min = int(chunk["timestamp"].min())
            if c_min > train_cutoff_ts_sec:
                stopped_early = True
                break

            train_chunk = chunk[
                (chunk["timestamp"] <= train_cutoff_ts_sec)
                & chunk["is_valid_reading"]
                & chunk["vm_id"].isin(cand_set)
            ]
            if not train_chunk.empty:
                part_used = True
                t_max = int(train_chunk["timestamp"].max())
                max_ts_consulted = t_max if max_ts_consulted is None else max(max_ts_consulted, t_max)
                for vm_id, avg_v, max_v in zip(
                    train_chunk["vm_id"].astype(str).tolist(),
                    train_chunk["avg_cpu"].to_numpy(),
                    train_chunk["max_cpu"].to_numpy(),
                    strict=True,
                ):
                    vm_avg_series.setdefault(vm_id, []).append(float(avg_v))
                    vm_max_series.setdefault(vm_id, []).append(float(max_v))

            if int(chunk["timestamp"].max()) > train_cutoff_ts_sec:
                stopped_early = True
                break

        if part_used:
            partitions_consulted.append(part_path.name)
        if stopped_early:
            break

    # Strict anti-leakage assertion
    if max_ts_consulted is not None and max_ts_consulted > train_cutoff_ts_sec:
        raise AssertionError(
            f"Leakage detected: Cohort B consulted timestamp {max_ts_consulted} > cutoff {train_cutoff_ts_sec}"
        )

    rows = []
    for vm_id in sorted(vm_avg_series.keys()):
        avgs = np.asarray(vm_avg_series[vm_id], dtype=np.float64)
        maxs = np.asarray(vm_max_series[vm_id], dtype=np.float64)
        n_obs = len(avgs)
        if n_obs < min_obs_required:
            continue
        mean_avg = float(np.mean(avgs))
        p95_avg = float(np.percentile(avgs, 95))
        p95_max = float(np.percentile(maxs, 95))
        burst_span = p95_max - mean_avg
        is_sustained = mean_avg >= high_cpu_avg_threshold
        is_bursty = (
            (not is_sustained)
            and (p95_max >= bursty_p95_threshold)
            and (burst_span >= bursty_span_threshold)
            and (mean_avg >= bursty_min_avg)
        )
        if is_sustained or is_bursty:
            rows.append(
                {
                    "vm_id": vm_id,
                    "cohort_b_subgroup": "sustained_high_cpu" if is_sustained else "bursty_volatile",
                    "train_obs_count": n_obs,
                    "train_avg_cpu": round(mean_avg, 4),
                    "train_p95_avg_cpu": round(p95_avg, 4),
                    "train_p95_max_cpu": round(p95_max, 4),
                    "train_burst_span": round(burst_span, 4),
                }
            )

    eligible_df = pd.DataFrame(rows)
    if eligible_df.empty:
        raise ValueError("No eligible high-CPU or bursty VMs found under training-period criteria.")

    if vmtable_meta_df is not None and not vmtable_meta_df.empty:
        meta_cols = ["vm_id", "vm_category", "vm_virtual_core_bucket", "vm_memory_bucket"]
        meta_unique = vmtable_meta_df[meta_cols].drop_duplicates(subset=["vm_id"])
        eligible_df = eligible_df.merge(meta_unique, on="vm_id", how="inner", validate="one_to_one")
    else:
        eligible_df["vm_category"] = "Unknown"
        eligible_df["vm_virtual_core_bucket"] = "2"
        eligible_df["vm_memory_bucket"] = "4"

    # Balanced deterministic sampling across sustained_high_cpu and bursty_volatile subgroups
    sustained_df = eligible_df[eligible_df["cohort_b_subgroup"] == "sustained_high_cpu"]
    bursty_df = eligible_df[eligible_df["cohort_b_subgroup"] == "bursty_volatile"]

    half = target_vms // 2
    n_sustained = min(len(sustained_df), half)
    n_bursty = min(len(bursty_df), target_vms - n_sustained)
    if n_sustained + n_bursty < target_vms:
        # Backfill from whichever subgroup has remaining real eligible VMs
        rem = target_vms - (n_sustained + n_bursty)
        if len(sustained_df) > n_sustained:
            add = min(len(sustained_df) - n_sustained, rem)
            n_sustained += add
            rem -= add
        if rem > 0 and len(bursty_df) > n_bursty:
            n_bursty += min(len(bursty_df) - n_bursty, rem)

    chosen_sustained = stratified_sample_vms_multi(
        sustained_df,
        target_vms=n_sustained,
        strata_cols=("vm_category", "vm_virtual_core_bucket"),
        random_seed=random_seed,
    )
    chosen_bursty = stratified_sample_vms_multi(
        bursty_df,
        target_vms=n_bursty,
        strata_cols=("vm_category", "vm_virtual_core_bucket"),
        random_seed=random_seed + 1,
    )
    selected_ids = sorted(chosen_sustained + chosen_bursty)
    selected_profile_df = eligible_df[eligible_df["vm_id"].isin(selected_ids)].copy()

    selection_info = {
        "train_cutoff_timestamp_sec": train_cutoff_ts_sec,
        "train_cutoff_step_index": train_cutoff_ts_sec // 300,
        "max_timestamp_consulted_sec": max_ts_consulted,
        "partitions_consulted_for_selection": partitions_consulted,
        "candidate_pool_evaluated": len(cand_set),
        "expected_train_steps": expected_train_steps,
        "min_train_obs_required": min_obs_required,
        "eligible_sustained_high_cpu_count": int(len(sustained_df)),
        "eligible_bursty_volatile_count": int(len(bursty_df)),
        "selected_sustained_high_cpu_count": len(chosen_sustained),
        "selected_bursty_volatile_count": len(chosen_bursty),
        "selected_total_vms": len(selected_ids),
        "criteria": {
            "min_train_continuity": min_train_continuity,
            "sustained_high_cpu_avg_ge": high_cpu_avg_threshold,
            "bursty_p95_max_ge": bursty_p95_threshold,
            "bursty_span_ge": bursty_span_threshold,
            "bursty_min_avg_ge": bursty_min_avg,
        },
        "zero_test_leakage_verified": (
            max_ts_consulted is None or max_ts_consulted <= train_cutoff_ts_sec
        ),
    }
    return selected_ids, selected_profile_df, selection_info


def _extract_cohort_from_partition(
    args: tuple[str, set[str], int, int],
) -> tuple[pd.DataFrame, int, int]:
    """Extract unmodified valid readings for target VM IDs from one partition."""
    part_str, target_vms, max_ts_sec, chunk_size = args
    part_path = Path(part_str)
    kept: list[pd.DataFrame] = []
    invalid_skipped = 0
    rows_scanned = 0

    for chunk in stream_cpu_readings(part_path, chunk_size=chunk_size, flag_anomalies=True):
        rows_scanned += len(chunk)
        sub = chunk[(chunk["timestamp"] <= max_ts_sec) & chunk["vm_id"].isin(target_vms)]
        if not sub.empty:
            inv = int((~sub["is_valid_reading"]).sum())
            invalid_skipped += inv
            valid_sub = sub[sub["is_valid_reading"]]
            if not valid_sub.empty:
                kept.append(valid_sub)

    if kept:
        return pd.concat(kept, ignore_index=True), rows_scanned, invalid_skipped
    return pd.DataFrame(columns=CPU_READINGS_COLUMNS + ["is_valid_reading", "anomaly_flags"]), rows_scanned, invalid_skipped


def _finalize_cohort_dataframe(
    raw_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    horizons: tuple[int, ...] = (1, 3, 6),
    extra_vm_cols_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Verify invariants, merge 1-to-1 metadata, compute gap-safe features & targets."""
    if raw_df.empty:
        raise ValueError("Cannot finalize an empty cohort DataFrame.")

    # Verify zero duplicate (vm_id, timestamp) records before feature engineering
    dup_count = int(raw_df.duplicated(subset=["vm_id", "timestamp"]).sum())
    if dup_count > 0:
        raise AssertionError(f"Detected {dup_count} duplicate (vm_id, timestamp) rows in cohort.")

    meta_cols = [
        "vm_id",
        "vm_category",
        "vm_virtual_core_bucket",
        "vm_memory_bucket",
        "vm_vcpu",
        "vm_ram_gb",
    ]
    meta_unique = meta_df[meta_cols].drop_duplicates(subset=["vm_id"])
    assert meta_unique["vm_id"].is_unique, "vmtable metadata must have unique vm_id (no many-to-many join)"

    n_before = len(raw_df)
    merged = raw_df.merge(meta_unique, on="vm_id", how="left", validate="many_to_one")
    assert len(merged) == n_before, "Row count changed after metadata merge (many-to-many join prevented)"

    if extra_vm_cols_df is not None and not extra_vm_cols_df.empty:
        extra_unique = extra_vm_cols_df.drop_duplicates(subset=["vm_id"])
        merged = merged.merge(extra_unique, on="vm_id", how="left", validate="many_to_one")
        assert len(merged) == n_before

    # Gap-safe feature engineering & forward targets (preserves missing timestamps without fabrication)
    featured = extract_azure_2019_features(merged)
    featured = create_multi_horizon_targets(
        featured,
        target_col="avg_cpu",
        horizons=horizons,
        group_col="vm_id",
        time_col="step_index",
    )
    featured = featured.sort_values(["timestamp", "vm_id"]).reset_index(drop=True)

    # Compute rich cohort statistics (without modifying original CPU values)
    per_vm = featured.drop_duplicates(subset=["vm_id"])
    step_diffs = (
        featured.sort_values(["vm_id", "step_index"]).groupby("vm_id")["step_index"].diff().dropna()
    )
    gap_count = int((step_diffs != 1).sum())
    total_possible_grid = int(featured["vm_id"].nunique()) * int(featured["step_index"].nunique())
    missing_grid_points = total_possible_grid - len(featured)

    stats = {
        "rows": int(len(featured)),
        "unique_vms": int(featured["vm_id"].nunique()),
        "unique_timestamps": int(featured["step_index"].nunique()),
        "timestamp_min_sec": int(featured["timestamp"].min()),
        "timestamp_max_sec": int(featured["timestamp"].max()),
        "step_index_min": int(featured["step_index"].min()),
        "step_index_max": int(featured["step_index"].max()),
        "duration_hours": round(
            (int(featured["timestamp"].max()) - int(featured["timestamp"].min())) / 3600.0, 4
        ),
        "duplicate_vm_timestamp_rows": dup_count,
        "per_vm_step_gap_count": gap_count,
        "legitimate_missing_vm_step_observations": missing_grid_points,
        "grid_completeness_pct": round(100.0 * len(featured) / max(total_possible_grid, 1), 2),
        "avg_cpu_distribution": {
            "mean": round(float(featured["avg_cpu"].mean()), 4),
            "std": round(float(featured["avg_cpu"].std()), 4),
            "median": round(float(featured["avg_cpu"].median()), 4),
            "p75": round(float(featured["avg_cpu"].quantile(0.75)), 4),
            "p90": round(float(featured["avg_cpu"].quantile(0.90)), 4),
            "p95": round(float(featured["avg_cpu"].quantile(0.95)), 4),
            "max": round(float(featured["avg_cpu"].max()), 4),
            "pct_rows_lt_10": round(float((featured["avg_cpu"] < 10.0).mean() * 100.0), 2),
            "pct_rows_ge_30": round(float((featured["avg_cpu"] >= 30.0).mean() * 100.0), 2),
            "pct_rows_ge_50": round(float((featured["avg_cpu"] >= 50.0).mean() * 100.0), 2),
            "pct_rows_ge_80": round(float((featured["avg_cpu"] >= 80.0).mean() * 100.0), 2),
        },
        "max_cpu_distribution": {
            "mean": round(float(featured["max_cpu"].mean()), 4),
            "p95": round(float(featured["max_cpu"].quantile(0.95)), 4),
            "pct_rows_ge_80": round(float((featured["max_cpu"] >= 80.0).mean() * 100.0), 2),
        },
        "hardware_metadata_from_vmtable": {
            "note": "Static provisioned core/RAM buckets from Azure 2019 vmtable.csv.gz; dynamic RAM utilization is absent in Azure 2019 CPU traces.",
            "total_vcpu": float(per_vm["vm_vcpu"].sum()),
            "total_ram_gb": float(per_vm["vm_ram_gb"].sum()),
            "mean_vcpu": round(float(per_vm["vm_vcpu"].mean()), 2),
            "mean_ram_gb": round(float(per_vm["vm_ram_gb"].mean()), 2),
            "category_distribution": per_vm["vm_category"].value_counts().to_dict(),
            "core_bucket_distribution": per_vm["vm_virtual_core_bucket"].value_counts().to_dict(),
            "memory_bucket_distribution": per_vm["vm_memory_bucket"].value_counts().to_dict(),
        },
    }
    return featured, stats


def build_expanded_10part_datasets(
    dataset_dir: Path,
    vmtable_path: Path,
    output_dir: Path,
    partition_limit: int = 10,
    cohort_a_target_vms: int = 300,
    cohort_b_target_vms: int = 200,
    cohort_a_pool_size: int = 10_000,
    cohort_b_pool_size: int = 25_000,
    train_selection_fraction: float = 0.55,
    random_seed: int = 42,
    chunk_size: int = 500_000,
    horizons: tuple[int, ...] = (1, 3, 6),
    checksums_map: dict[str, dict[str, Any]] | None = None,
    max_workers: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Validate 10 Azure 2019 partitions and build Cohort A & Cohort B Parquet datasets."""
    all_parts = discover_azure_2019_cpu_partitions(
        dataset_dir, "trace_data_vm_cpu_readings_vm_cpu_readings-file-*.csv.gz"
    )
    if len(all_parts) < partition_limit:
        raise FileNotFoundError(
            f"Expected at least {partition_limit} Azure 2019 CPU partitions in '{dataset_dir}', "
            f"found {len(all_parts)}."
        )
    selected_parts = all_parts[:partition_limit]

    # 1. Full 10-partition validation
    logger.info("Validating all %d Azure 2019 partitions ...", len(selected_parts))
    validation_report = validate_all_partitions(
        partition_paths=selected_parts,
        vmtable_path=vmtable_path,
        checksums_map=checksums_map,
        chunk_size=1_000_000,
        max_workers=max_workers,
    )
    summary = validation_report["summary"]
    complete_ts_max_sec = int(summary["complete_timestamp_max_sec"])
    complete_step_max = int(summary["complete_step_index_max"])

    # Strict chronological cutoff for Cohort B selection (only initial training period)
    train_cutoff_step = int(complete_step_max * train_selection_fraction)
    train_cutoff_ts_sec = train_cutoff_step * 300

    # 2. Collect deterministic initial VM pool at t=0 from Partition 1
    first_chunk = next(stream_cpu_readings(selected_parts[0], chunk_size=300_000, max_chunks=1))
    t0_valid = first_chunk[(first_chunk["timestamp"] == 0) & first_chunk["is_valid_reading"]]
    t0_vms_sorted = sorted(t0_valid["vm_id"].astype(str).unique().tolist())

    # Cohort A pool: first cohort_a_pool_size alphabetically deterministic VMs from t=0
    cohort_a_pool = t0_vms_sorted[:cohort_a_pool_size]
    meta_a_pool, meta_a_stats = load_vmtable_metadata_for_vms(
        vmtable_path=vmtable_path, vm_ids=set(cohort_a_pool), chunk_size=500_000
    )
    cohort_a_ids = stratified_sample_vms_multi(
        meta_a_pool,
        target_vms=cohort_a_target_vms,
        strata_cols=("vm_category", "vm_virtual_core_bucket", "vm_memory_bucket"),
        random_seed=random_seed,
    )
    cohort_a_set = set(cohort_a_ids)

    # Cohort B pool: next cohort_b_pool_size VMs from t=0 strictly DISJOINT from Cohort A
    cohort_b_candidates = [v for v in t0_vms_sorted if v not in cohort_a_set][:cohort_b_pool_size]
    meta_b_pool, meta_b_stats = load_vmtable_metadata_for_vms(
        vmtable_path=vmtable_path, vm_ids=set(cohort_b_candidates), chunk_size=500_000
    )

    logger.info(
        "Selecting Cohort B strictly on training steps 0..%d (ts <= %ds) from %d candidate VMs ...",
        train_cutoff_step,
        train_cutoff_ts_sec,
        len(cohort_b_candidates),
    )
    cohort_b_ids, cohort_b_profile_df, cohort_b_selection_info = select_cohort_b_training_only(
        partition_paths=selected_parts,
        candidate_vm_ids=cohort_b_candidates,
        train_cutoff_ts_sec=train_cutoff_ts_sec,
        target_vms=cohort_b_target_vms,
        chunk_size=chunk_size,
        random_seed=random_seed,
        vmtable_meta_df=meta_b_pool,
    )
    cohort_b_set = set(cohort_b_ids)
    assert cohort_a_set.isdisjoint(cohort_b_set), "Cohort A and Cohort B must be disjoint!"

    # 3. Single parallel chunked pass across all 10 partitions to extract both cohorts
    combined_targets = cohort_a_set | cohort_b_set
    extract_args = [(str(p), combined_targets, complete_ts_max_sec, chunk_size) for p in selected_parts]
    logger.info(
        "Streaming all %d partitions to extract %d VMs (%d Cohort A + %d Cohort B) ...",
        len(selected_parts),
        len(combined_targets),
        len(cohort_a_set),
        len(cohort_b_set),
    )
    if max_workers > 1 and len(selected_parts) > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(max_workers, len(selected_parts))) as ex:
            extracted_parts = list(ex.map(_extract_cohort_from_partition, extract_args))
    else:
        extracted_parts = [_extract_cohort_from_partition(a) for a in extract_args]

    raw_all = pd.concat([df for df, _, _ in extracted_parts if not df.empty], ignore_index=True)
    total_invalid_in_cohorts = sum(inv for _, _, inv in extracted_parts)

    raw_a = raw_all[raw_all["vm_id"].isin(cohort_a_set)].copy()
    raw_b = raw_all[raw_all["vm_id"].isin(cohort_b_set)].copy()

    cohort_a_df, cohort_a_stats = _finalize_cohort_dataframe(
        raw_df=raw_a,
        meta_df=meta_a_pool[meta_a_pool["vm_id"].isin(cohort_a_set)],
        horizons=horizons,
    )
    cohort_b_extra = cohort_b_profile_df[
        ["vm_id", "cohort_b_subgroup", "train_avg_cpu", "train_p95_max_cpu"]
    ]
    cohort_b_df, cohort_b_stats = _finalize_cohort_dataframe(
        raw_df=raw_b,
        meta_df=meta_b_pool[meta_b_pool["vm_id"].isin(cohort_b_set)],
        horizons=horizons,
        extra_vm_cols_df=cohort_b_extra,
    )
    cohort_b_stats["subgroup_distribution"] = (
        cohort_b_df.drop_duplicates("vm_id")["cohort_b_subgroup"].value_counts().to_dict()
    )

    # 4. Save Parquet datasets under output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    path_a = output_dir / "cohort_a_representative.parquet"
    path_b = output_dir / "cohort_b_high_cpu_bursty.parquet"
    cohort_a_df.to_parquet(path_a, index=False)
    cohort_b_df.to_parquet(path_b, index=False)

    manifest = {
        "dataset": "Azure Public Dataset v2 (2019) — Expanded 10-Partition Dataset",
        "partition_coverage_note": (
            f"Uses {len(selected_parts)} of 195 total Azure 2019 CPU reading partitions "
            f"(files 1..{len(selected_parts)}, covering {summary['complete_duration_hours']} complete hours / "
            f"{summary['complete_unique_timestamps']} complete 5-minute steps; does NOT represent the full 30-day 195-partition trace)."
        ),
        "raw_source_directory": str(dataset_dir),
        "vmtable_source": vmtable_path.name,
        "random_seed": random_seed,
        "horizons": list(horizons),
        "preprocessing_decisions": {
            "streaming_chunk_size": chunk_size,
            "raw_files_decompressed_to_disk": False,
            "original_cpu_readings_preserved_unmodified": True,
            "legitimate_missing_timestamps_preserved_without_imputation": True,
            "truncated_final_boundary_timestamp_trimmed": bool(summary["final_timestamp_truncated"]),
            "trimmed_timestamp_sec": int(summary["raw_timestamp_max_sec"])
            if summary["final_timestamp_truncated"]
            else None,
            "complete_timestamp_range_sec": [
                int(summary["raw_timestamp_min_sec"]),
                complete_ts_max_sec,
            ],
            "metadata_join_validation": "pandas merge(validate='many_to_one') against deduplicated Azure 2019 vmtable only",
            "azure_2020_sqlite_joined": False,
            "cohort_invalid_readings_skipped": total_invalid_in_cohorts,
            "cohort_a_and_b_disjoint_verified": True,
        },
        "validation": validation_report,
        "cohorts": {
            "cohort_a_representative": {
                "parquet_file": path_a.name,
                "parquet_size_mb": round(path_a.stat().st_size / (1024**2), 2),
                "sampling_method": "Deterministic proportional stratified sampling by (vm_category, vm_virtual_core_bucket, vm_memory_bucket) from t=0 pool",
                "candidate_pool_size": cohort_a_pool_size,
                "vmtable_lookup_stats": meta_a_stats,
                "stats": cohort_a_stats,
            },
            "cohort_b_high_cpu_bursty": {
                "parquet_file": path_b.name,
                "parquet_size_mb": round(path_b.stat().st_size / (1024**2), 2),
                "sampling_method": "Strictly training-period high-CPU & bursty selection (zero test leakage, zero synthetic CPU scaling) disjoint from Cohort A",
                "vmtable_lookup_stats": meta_b_stats,
                "selection_audit": cohort_b_selection_info,
                "stats": cohort_b_stats,
            },
        },
        "recommended_chronological_splits": {
            "note": "Validation, calibration, and test splits MUST begin strictly after Cohort B's training selection cutoff plus a 6-step purge gap.",
            "cohort_b_selection_cutoff_step": train_cutoff_step,
            "purge_gap_steps": 6,
            "suggested_train_select_steps": [3, train_cutoff_step],
            "suggested_val_select_start_step": train_cutoff_step + 7,
            "complete_step_max": complete_step_max,
        },
        "known_limitations": [
            "10 of 195 partitions cover ~36.9 hours (~1.54 diurnal cycles), which captures >1 full 24-hour cycle but not full multi-day/weekly seasonality.",
            "Azure 2019 vm_cpu_readings contains CPU telemetry only; dynamic RAM utilization time-series are unavailable, so static provisioned vm_memory_bucket values from vmtable.csv.gz are retained.",
            "Azure 2019 vmtable core/memory sizes are bucketed ('>24' -> 32 vCPU, '>64' -> 128 GB default lower-next-tier mapping).",
            "Azure 2019 and Azure 2020 SQLite remain strictly segregated and are never joined.",
        ],
    }
    return cohort_a_df, cohort_b_df, manifest
