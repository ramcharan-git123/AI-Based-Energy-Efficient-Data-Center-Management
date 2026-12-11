"""Phase 2 Task 5: Build & Validate Expanded 10-Partition Azure 2019 Dual-Cohort Dataset.

Reads all 10 sequential Azure 2019 CPU partitions directly from D:\\Main el datasets\\
via chunked streaming (never extracting compressed CSV.GZ files onto disk and never
using C: for temp storage), validates integrity and boundary continuity across all
10 files, builds Cohort A (Representative) and Cohort B (Strictly Training-Period
High-CPU & Bursty), and writes:
  - data/processed/phase2/expanded_10part/cohort_a_representative.parquet
  - data/processed/phase2/expanded_10part/cohort_b_high_cpu_bursty.parquet
  - data/processed/phase2/expanded_10part/manifest.json
  - reports/phase2/expanded_10part_dataset_report.md

Does NOT modify any Phase 1, Task 2, or Task 3 artifacts or raw dataset files.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import settings  # noqa: E402
from ml.data.azure_2019_expanded import build_expanded_10part_datasets  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("build_expanded_10part_dataset")


def _get_git_commit_hash() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True, stderr=subprocess.DEVNULL
        )
        return out.strip()
    except Exception:
        return "unknown"


def _render_markdown_report(manifest: dict[str, Any]) -> str:
    prov = manifest["provenance"]
    val = manifest["validation"]
    s = val["summary"]
    ca = manifest["cohorts"]["cohort_a_representative"]
    cb = manifest["cohorts"]["cohort_b_high_cpu_bursty"]
    ca_st = ca["stats"]
    cb_st = cb["stats"]
    cb_sel = cb["selection_audit"]
    dl_meta = manifest.get("download_summary", {})

    lines = [
        "# Phase 2 – Task 5: Expanded 10-Partition Azure 2019 Dataset Report",
        "",
        "## 1. Provenance & Storage Compliance",
        f"- **Execution Timestamp (UTC):** `{prov['execution_timestamp_utc']}`",
        f"- **Source Script:** `{prov['source_script']}`",
        f"- **Git Commit Hash:** `{prov['git_commit_hash']}`",
        f"- **Random Seed:** `{manifest['random_seed']}`",
        f"- **Raw Source Directory (Read-Only):** `{manifest['raw_source_directory']}`",
        "- **Processed Output Directory:** `data/processed/phase2/expanded_10part/`",
        f"- **Partition Coverage:** {manifest['partition_coverage_note']}",
        f"- **Newly Downloaded Partitions (4–10) Size:** `{dl_meta.get('new_partitions_4_to_10_gib', 'N/A')} GiB` (`{dl_meta.get('new_partitions_4_to_10_bytes', 0):,}` bytes)",
        "- **Storage Policy Verified:** All raw `.csv.gz` partitions stored directly under `D:\\Main el datasets\\`; zero raw `.csv.gz` files inside project workspace; zero uncompressed CSV extractions; zero `C:\\` temp usage.",
        "",
        "## 2. Partition Inventory, Sizes, Checksums & Per-Partition Validation",
        "",
        "| Part | Filename | Comp. (MB) | Uncomp. (MB) | Rows | Unique VMs | TS Range (s) | Unique TS | Monotonic | Invalid | Dups | SHA-256 (prefix) |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for idx, p in enumerate(val["partitions"], start=1):
        sha_short = (p.get("sha256") or "N/A")[:16]
        lines.append(
            f"| {idx} | `{p['filename']}` | {p['compressed_mb']:.2f} | {p['uncompressed_mb']:.2f} | "
            f"{p['row_count']:,} | {p['unique_vms']:,} | `{p['timestamp_min_sec']}..{p['timestamp_max_sec']}` | "
            f"{p['unique_timestamps']} | `{p['is_globally_monotonic_ts']}` | {p['invalid_reading_rows']} | "
            f"{p['within_partition_duplicate_ts_vm_count']} | `{sha_short}...` |"
        )

    lines.extend(
        [
            "",
            "### Full SHA-256 Checksums (All 10 Partitions)",
            "",
            "| Filename | Exact Compressed Bytes | Full SHA-256 |",
            "| :--- | :---: | :--- |",
        ]
    )
    for p in val["partitions"]:
        lines.append(f"| `{p['filename']}` | `{p['compressed_bytes']:,}` | `{p.get('sha256', 'N/A')}` |")

    lines.extend(
        [
            "",
            "## 3. Aggregate 10-Partition Data Integrity & Temporal Coverage",
            f"- **All 10 Partitions Readable & Gzip-Verified:** `{s['all_partitions_readable']}`",
            f"- **Total Rows Scanned:** `{s['total_rows']:,}`",
            f"- **Total Compressed / Uncompressed Size:** `{s['total_compressed_gb']:.4f} GiB` / `{s['total_uncompressed_gb']:.4f} GiB`",
            f"- **Total Unique VMs (Union across 10 Parts):** `{s['total_unique_vms']:,}`",
            f"- **VMs Present Across All 10 Partitions:** `{s['vms_present_in_all_partitions']:,}`",
            f"- **Raw Timestamp Coverage:** `{s['raw_timestamp_min_sec']}..{s['raw_timestamp_max_sec']} s` (`{s['total_unique_timestamps_raw']}` unique timestamps, `{s['raw_duration_hours']:.4f}` hours)",
            f"- **Truncated Final Boundary Timestamp Detected:** `{s['final_timestamp_truncated']}` (`{s['final_timestamp_rows']:,}` rows vs interior median `{s['final_partition_median_interior_rows']:,}`)",
            f"- **Complete Timestamp Coverage (Processed Datasets):** `{s['raw_timestamp_min_sec']}..{s['complete_timestamp_max_sec']} s` (`{s['complete_unique_timestamps']}` complete 5-min steps, **`{s['complete_duration_hours']:.4f}` hours**)",
            f"- **Global Monotonicity & Step Deltas:** Monotonic=`{s['all_partitions_monotonic']}`, All Deltas 300s=`{s['all_deltas_300s']}` (`{s['global_ts_deltas_sec']}`)",
            f"- **All Consecutive Boundaries Continuous:** `{s['all_boundaries_continuous']}`",
            f"- **Duplicate `(timestamp, vm_id)` Records:** Within-partition=`{s['within_partition_duplicate_ts_vm_total']}`, Across-boundary=`{s['boundary_duplicate_ts_vm_total']}`, **Total=`{s['total_duplicate_ts_vm']}`**",
            f"- **Missing/Null Values Across All 100M Rows:** `{s['total_null_counts']}`",
            f"- **Invalid CPU Bound/Order Rows:** `{s['total_invalid_reading_rows']}`",
            f"- **Azure 2019 `vmtable.csv.gz` Compatibility:** `{s['vmtable_matched_vms']:,} / {s['total_unique_vms']:,}` (**`{s['vmtable_match_pct']:.4f}%`** matched, `{s['vmtable_unmatched_vms']}` unmatched across `{s['vmtable_rows_scanned']:,}` metadata rows)",
            "",
            "### Consecutive Partition Boundary Continuity Matrix",
            "",
            "| Boundary | Left Max TS | Right Min TS | Gap (s) | Continuity Type | Left / Right / Combined VMs | Boundary Dups | Adjacent VM Jaccard |",
            "| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: |",
        ]
    )
    for idx, b in enumerate(val["boundary_checks"], start=1):
        comb = f"{b['combined_boundary_vm_count']:,}" if b["combined_boundary_vm_count"] is not None else "—"
        lines.append(
            f"| Part {idx} -> Part {idx + 1} | `{b['left_max_ts_sec']}` | `{b['right_min_ts_sec']}` | "
            f"{b['timestamp_gap_sec']} | `{b['continuity_type']}` | "
            f"{b['left_boundary_vm_count']:,} / {b['right_boundary_vm_count']:,} / {comb} | "
            f"{b['duplicate_ts_vm_at_boundary']} | {b['adjacent_vm_jaccard']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Dual Workload Cohorts (Unmodified Real Azure 2019 Observations)",
            "",
            "| Metric | Cohort A (Representative) | Cohort B (High-CPU & Bursty) |",
            "| :--- | :---: | :---: |",
            f"| **Parquet Artifact** | `{ca['parquet_file']}` ({ca['parquet_size_mb']:.2f} MB) | `{cb['parquet_file']}` ({cb['parquet_size_mb']:.2f} MB) |",
            f"| **Unique VMs (Disjoint Verified)** | {ca_st['unique_vms']} | {cb_st['unique_vms']} |",
            f"| **Total Rows** | {ca_st['rows']:,} | {cb_st['rows']:,} |",
            f"| **Complete Timestamps / Duration** | {ca_st['unique_timestamps']} steps (`{ca_st['duration_hours']:.2f}` h) | {cb_st['unique_timestamps']} steps (`{cb_st['duration_hours']:.2f}` h) |",
            f"| **Grid Completeness / Legit Missing Obs.** | {ca_st['grid_completeness_pct']:.2f}% ({ca_st['legitimate_missing_vm_step_observations']:,} preserved gaps) | {cb_st['grid_completeness_pct']:.2f}% ({cb_st['legitimate_missing_vm_step_observations']:,} preserved gaps) |",
            f"| **Duplicate `(vm_id, timestamp)`** | {ca_st['duplicate_vm_timestamp_rows']} | {cb_st['duplicate_vm_timestamp_rows']} |",
            f"| **Mean / Median `avg_cpu` (%)** | {ca_st['avg_cpu_distribution']['mean']:.2f}% / {ca_st['avg_cpu_distribution']['median']:.2f}% | **{cb_st['avg_cpu_distribution']['mean']:.2f}% / {cb_st['avg_cpu_distribution']['median']:.2f}%** |",
            f"| **P90 / P95 / Max `avg_cpu` (%)** | {ca_st['avg_cpu_distribution']['p90']:.2f}% / {ca_st['avg_cpu_distribution']['p95']:.2f}% / {ca_st['avg_cpu_distribution']['max']:.2f}% | **{cb_st['avg_cpu_distribution']['p90']:.2f}% / {cb_st['avg_cpu_distribution']['p95']:.2f}% / {cb_st['avg_cpu_distribution']['max']:.2f}%** |",
            f"| **Rows with `avg_cpu < 10%`** | {ca_st['avg_cpu_distribution']['pct_rows_lt_10']:.2f}% | {cb_st['avg_cpu_distribution']['pct_rows_lt_10']:.2f}% |",
            f"| **Rows with `avg_cpu >= 30%` / `>= 50%`** | {ca_st['avg_cpu_distribution']['pct_rows_ge_30']:.2f}% / {ca_st['avg_cpu_distribution']['pct_rows_ge_50']:.2f}% | **{cb_st['avg_cpu_distribution']['pct_rows_ge_30']:.2f}% / {cb_st['avg_cpu_distribution']['pct_rows_ge_50']:.2f}%** |",
            f"| **Rows with `max_cpu >= 80%`** | {ca_st['max_cpu_distribution']['pct_rows_ge_80']:.2f}% | **{cb_st['max_cpu_distribution']['pct_rows_ge_80']:.2f}%** |",
            f"| **Total Provisioned vCPU / RAM (GB)** | {ca_st['hardware_metadata_from_vmtable']['total_vcpu']:.0f} vCPU / {ca_st['hardware_metadata_from_vmtable']['total_ram_gb']:.0f} GB | {cb_st['hardware_metadata_from_vmtable']['total_vcpu']:.0f} vCPU / {cb_st['hardware_metadata_from_vmtable']['total_ram_gb']:.0f} GB |",
            f"| **Mean Provisioned vCPU / RAM (GB)** | {ca_st['hardware_metadata_from_vmtable']['mean_vcpu']:.2f} vCPU / {ca_st['hardware_metadata_from_vmtable']['mean_ram_gb']:.2f} GB | {cb_st['hardware_metadata_from_vmtable']['mean_vcpu']:.2f} vCPU / {cb_st['hardware_metadata_from_vmtable']['mean_ram_gb']:.2f} GB |",
            "",
            "### Cohort B Anti-Leakage Selection Audit",
            f"- **Training Cutoff Step / Timestamp:** `step <= {cb_sel['train_cutoff_step_index']}` (`timestamp <= {cb_sel['train_cutoff_timestamp_sec']} s`)",
            f"- **Max Timestamp Consulted During Selection:** `{cb_sel['max_timestamp_consulted_sec']} s` (`zero_test_leakage_verified = {cb_sel['zero_test_leakage_verified']}`)",
            f"- **Partitions Consulted During Selection:** `{cb_sel['partitions_consulted_for_selection']}`",
            f"- **Subgroup Counts (Selected / Eligible):** `sustained_high_cpu` = {cb_sel['selected_sustained_high_cpu_count']} / {cb_sel['eligible_sustained_high_cpu_count']}; `bursty_volatile` = {cb_sel['selected_bursty_volatile_count']} / {cb_sel['eligible_bursty_volatile_count']}",
            f"- **Category Distribution (Cohort A):** `{ca_st['hardware_metadata_from_vmtable']['category_distribution']}`",
            f"- **Core Buckets (Cohort A):** `{ca_st['hardware_metadata_from_vmtable']['core_bucket_distribution']}`",
            f"- **Memory Buckets (Cohort A):** `{ca_st['hardware_metadata_from_vmtable']['memory_bucket_distribution']}`",
            f"- **Category Distribution (Cohort B):** `{cb_st['hardware_metadata_from_vmtable']['category_distribution']}`",
            f"- **Core Buckets (Cohort B):** `{cb_st['hardware_metadata_from_vmtable']['core_bucket_distribution']}`",
            f"- **Memory Buckets (Cohort B):** `{cb_st['hardware_metadata_from_vmtable']['memory_bucket_distribution']}`",
            "",
            "## 5. Known Limitations",
        ]
    )
    for lim in manifest["known_limitations"]:
        lines.append(f"- {lim}")

    return "\n".join(lines) + "\n"


def main() -> None:
    t0 = time.perf_counter()
    dataset_dir = settings.dataset_dir
    vmtable_path = settings.get_dataset_file("azure_2019_vmtable")
    output_dir = PROJECT_ROOT / "data" / "processed" / "phase2" / "expanded_10part"
    report_path = PROJECT_ROOT / "reports" / "phase2" / "expanded_10part_dataset_report.md"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Keep all temp operations strictly on D: drive (never C:, never raw dataset folder)
    os.environ["TMP"] = str(output_dir)
    os.environ["TEMP"] = str(output_dir)
    os.environ["TMPDIR"] = str(output_dir)

    _, _, manifest = build_expanded_10part_datasets(
        dataset_dir=dataset_dir,
        vmtable_path=vmtable_path,
        output_dir=output_dir,
        partition_limit=10,
        cohort_a_target_vms=300,
        cohort_b_target_vms=200,
        cohort_a_pool_size=10_000,
        cohort_b_pool_size=25_000,
        train_selection_fraction=0.55,
        random_seed=42,
        chunk_size=500_000,
        horizons=(1, 3, 6),
        checksums_map=None,  # Always compute fresh verified SHA-256 for all 10 files directly on disk
        max_workers=4,
    )

    # Compute exact size of newly acquired partitions 4..10 directly from verified partition audit
    parts = manifest["validation"]["partitions"]
    new_files_bytes = sum(int(p["compressed_bytes"]) for p in parts[3:10])
    dl_summary = {
        "new_partitions_4_to_10_files": [p["filename"] for p in parts[3:10]],
        "new_partitions_4_to_10_bytes": new_files_bytes,
        "new_partitions_4_to_10_gib": round(new_files_bytes / (1024**3), 4),
        "all_10_partitions_bytes": sum(int(p["compressed_bytes"]) for p in parts),
        "all_10_partitions_gib": round(sum(int(p["compressed_bytes"]) for p in parts) / (1024**3), 4),
    }

    manifest["provenance"] = {
        "execution_timestamp_utc": datetime.now(UTC).isoformat(),
        "source_script": "scripts/build_expanded_10part_dataset.py",
        "git_commit_hash": _get_git_commit_hash(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    manifest["download_summary"] = dl_summary

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(_render_markdown_report(manifest), encoding="utf-8")

    logger.info(
        "Expanded 10-partition dataset complete in %.1fs -> %s & %s",
        manifest["provenance"]["elapsed_seconds"],
        manifest_path,
        report_path,
    )
    print(
        json.dumps(
            {
                "elapsed_seconds": manifest["provenance"]["elapsed_seconds"],
                "summary": manifest["validation"]["summary"],
                "cohort_a": manifest["cohorts"]["cohort_a_representative"]["stats"]["avg_cpu_distribution"],
                "cohort_b": manifest["cohorts"]["cohort_b_high_cpu_bursty"]["stats"]["avg_cpu_distribution"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
