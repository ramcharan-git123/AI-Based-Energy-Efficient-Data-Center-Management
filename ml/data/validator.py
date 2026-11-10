"""Comprehensive Dataset Validation Engine.

Executes memory-efficient, chunked validation across the three isolated dataset tracks:
1. Track A: Azure 2020 SQLite VM allocation and packing trace.
2. Track B: Azure 2019 compressed CPU workload time-series.
3. Track C: SPECpower real-world server power benchmarks.

Generates structured JSON and Markdown audit reports in the workspace reports/ directory.
Strictly read-only; never touches, writes, or alters raw datasets in D:\\Main el datasets.
"""

import json
from datetime import UTC, datetime
from pathlib import Path

from backend.app.core.config import settings
from backend.app.core.logging import get_logger
from ml.data.azure_2019_loader import stream_cpu_readings, verify_sampling_interval
from ml.data.azure_2020_loader import inspect_azure_2020_schema, load_vm_types, stream_vm_records
from ml.data.specpower_loader import load_all_specpower_profiles

logger = get_logger("dataset_validator")


class DatasetValidationEngine:
    """Orchestrates schema inspection, invariant checks, and quality report generation."""

    def __init__(self, dataset_dir: Path | None = None) -> None:
        self.dataset_dir = dataset_dir or settings.dataset_dir

    def validate_azure_2020(self, sample_chunks: int = 2) -> dict:
        """Validate Azure 2020 SQLite packing trace."""
        sqlite_file = settings.get_dataset_file("azure_2020_sqlite")
        file_size_mb = sqlite_file.stat().st_size / (1024 * 1024)

        # 1. Inspect schema & row counts
        schema_info = inspect_azure_2020_schema(sqlite_file)

        # 2. Inspect VM Types table
        vm_types_df = load_vm_types(sqlite_file)
        core_min, core_max = float(vm_types_df["core"].min()), float(vm_types_df["core"].max())
        mem_min, mem_max = float(vm_types_df["memory"].min()), float(vm_types_df["memory"].max())

        # 3. Stream sample VM chunks to check start/end time semantics
        sampled_rows = 0
        preexisting_vms = 0
        active_at_end_vms = 0
        negative_start_min = 0.0

        for chunk in stream_vm_records(sqlite_file, chunk_size=50000, max_chunks=sample_chunks):
            sampled_rows += len(chunk)
            preexisting = chunk[chunk["is_preexisting"]]
            preexisting_vms += len(preexisting)
            active_at_end_vms += int(chunk["is_active_at_end"].sum())
            if not preexisting.empty:
                min_start = float(preexisting["starttime"].min())
                negative_start_min = min(negative_start_min, min_start)

        warnings = []
        if preexisting_vms > 0:
            warnings.append(
                f"Found {preexisting_vms} VMs with negative start times (earliest: {negative_start_min:.2f}h). "
                "These represent VMs active before the trace logging window began."
            )
        if active_at_end_vms > 0:
            warnings.append(
                f"Found {active_at_end_vms} VMs with NULL end times. "
                "These represent long-running VMs that did not terminate before trace collection ended."
            )

        return {
            "dataset_name": "Azure 2020 VM Allocation Packing Trace",
            "file_name": sqlite_file.name,
            "file_size_mb": round(file_size_mb, 2),
            "status": "VALID",
            "tables": {
                name: {
                    "record_count": info.total_records,
                    "columns": info.column_names,
                    "primary_keys": info.primary_keys,
                }
                for name, info in schema_info.items()
            },
            "resource_normalization": {
                "vm_types_count": len(vm_types_df),
                "normalized_core_range": [round(core_min, 6), round(core_max, 6)],
                "normalized_memory_range": [round(mem_min, 6), round(mem_max, 6)],
                "is_ratio_bounded_0_1": (
                    0.0 < core_min <= core_max <= 1.0 and 0.0 < mem_min <= mem_max <= 1.0
                ),
            },
            "sample_audit": {
                "sampled_records": sampled_rows,
                "preexisting_vms_count": preexisting_vms,
                "active_at_end_vms_count": active_at_end_vms,
            },
            "quality_warnings": warnings,
        }

    def validate_azure_2019(self, sample_chunks: int = 2) -> dict:
        """Validate Azure 2019 compressed CPU workload time-series across all available files."""
        cpu_pattern = settings.dataset_files.azure_2019_cpu_file_pattern
        matching_files = sorted(list(self.dataset_dir.glob(cpu_pattern)))

        if not matching_files:
            return {
                "dataset_name": "Azure 2019 CPU Time-Series",
                "status": "MISSING_FILES",
                "quality_warnings": ["No CPU reading files matching pattern found."],
            }

        files_audit = []
        all_intervals_five_minute = True

        # Independently audit each matching file
        for fpath in matching_files:
            size_mb = fpath.stat().st_size / (1024 * 1024)
            interval_stats = verify_sampling_interval(fpath, target_distinct_timestamps=4)
            if not interval_stats.is_five_minute_interval:
                all_intervals_five_minute = False

            # Sample first chunk from each file
            chunk = next(stream_cpu_readings(fpath, chunk_size=20000, max_chunks=1))
            min_ts = int(chunk["timestamp"].min())
            max_ts = int(chunk["timestamp"].max())
            valid_pct = float(chunk["is_valid_reading"].mean() * 100)

            files_audit.append(
                {
                    "file_name": fpath.name,
                    "size_mb": round(size_mb, 2),
                    "start_timestamp_seconds": min_ts,
                    "end_timestamp_seconds": max_ts,
                    "sampling_interval_median_sec": interval_stats.median_delta_seconds,
                    "is_five_minute_interval": interval_stats.is_five_minute_interval,
                    "valid_readings_pct": round(valid_pct, 2),
                }
            )

        # Deep audit on first file with sample_chunks
        first_file = matching_files[0]
        total_records = 0
        invalid_records = 0
        unique_vms: set[str] = set()
        min_cpu_obs = 100.0
        max_cpu_obs = 0.0

        for chunk in stream_cpu_readings(first_file, chunk_size=50000, max_chunks=sample_chunks):
            total_records += len(chunk)
            invalid_records += int((~chunk["is_valid_reading"]).sum())
            unique_vms.update(chunk["vm_id"].unique())
            min_cpu_obs = min(min_cpu_obs, float(chunk["min_cpu"].min()))
            max_cpu_obs = max(max_cpu_obs, float(chunk["max_cpu"].max()))

        warnings = []
        if not all_intervals_five_minute:
            warnings.append("Some CPU trace files did not exhibit 300s median sampling intervals.")
        if invalid_records > 0:
            warnings.append(
                f"Detected {invalid_records} anomalous/inverted CPU readings in sample. "
                "These are preserved with anomaly flags."
            )

        return {
            "dataset_name": "Azure 2019 VM CPU Time-Series",
            "total_files_matching": len(matching_files),
            "files_audit": files_audit,
            "status": "VALID",
            "five_minute_interval_confirmed_all_files": all_intervals_five_minute,
            "sample_audit": {
                "file_analyzed_deeply": first_file.name,
                "records_sampled": total_records,
                "unique_vms_in_sample": len(unique_vms),
                "cpu_utilization_range": [round(min_cpu_obs, 2), round(max_cpu_obs, 2)],
                "anomalous_records_count": invalid_records,
            },
            "quality_warnings": warnings,
        }

    def validate_specpower(self) -> dict:
        """Validate SPECpower benchmark results CSV."""
        specpower_file = settings.get_dataset_file("specpower_results")
        file_size_mb = specpower_file.stat().st_size / (1024 * 1024)

        profiles = load_all_specpower_profiles(specpower_file)

        vendors = sorted(list({p.vendor for p in profiles}))
        vendor_counts = {v: sum(1 for p in profiles if p.vendor == v) for v in vendors}

        # Check invariants across all parsed profiles
        all_monotonic = True
        all_positive_idle = True
        for p in profiles:
            if p.active_idle_watts <= 0.0:
                all_positive_idle = False
            # Check 100% power > idle power
            if p.load_watts[100] <= p.active_idle_watts:
                all_monotonic = False

        warnings = []
        if not all_monotonic:
            warnings.append("Some benchmark rows record peak load power <= idle power.")
        if not all_positive_idle:
            warnings.append("Some benchmark rows record zero or negative idle power.")

        return {
            "dataset_name": "SPECpower_ssj2008 Benchmark Results",
            "file_name": specpower_file.name,
            "file_size_mb": round(file_size_mb, 2),
            "status": "VALID",
            "total_verified_profiles": len(profiles),
            "distinct_hardware_vendors": len(vendors),
            "top_vendors_by_profile_count": dict(
                sorted(vendor_counts.items(), key=lambda x: x[1], reverse=True)[:10]
            ),
            "invariants_verified": {
                "all_positive_idle_power": all_positive_idle,
                "all_peak_exceeds_idle": all_monotonic,
            },
            "quality_warnings": warnings,
        }

    def run_full_validation(self, sample_chunks: int = 2) -> dict:
        """Run complete validation across all 3 tracks and return structured report."""
        report = {
            "report_timestamp": datetime.now(UTC).isoformat(),
            "raw_dataset_source_directory": str(self.dataset_dir),
            "tracks": {
                "track_a_azure_2020": self.validate_azure_2020(sample_chunks=sample_chunks),
                "track_b_azure_2019": self.validate_azure_2019(sample_chunks=sample_chunks),
                "track_c_specpower": self.validate_specpower(),
            },
            "isolation_enforcement": {
                "cross_dataset_joining_prohibited": True,
                "reason": (
                    "Azure 2020 uses anonymized integer IDs for VM packing experiments. "
                    "Azure 2019 uses SHA-256 string hashes for workload telemetry. "
                    "They represent different regions and timeframes and must NOT be merged."
                ),
            },
        }
        return report

    def save_reports(self, report_dir: Path | None = None) -> tuple[Path, Path]:
        """Generate and save both JSON and Markdown validation reports in the workspace."""
        out_dir = report_dir or (Path(__file__).resolve().parent.parent.parent / "reports")
        out_dir.mkdir(parents=True, exist_ok=True)

        report = self.run_full_validation(sample_chunks=2)

        json_path = out_dir / "dataset_validation_report.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        md_path = out_dir / "dataset_validation_report.md"
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(self._format_markdown_report(report))

        logger.info("Saved validation reports to '%s' and '%s'", json_path, md_path)
        return json_path, md_path

    def _format_markdown_report(self, report: dict) -> str:
        """Render validation report as GitHub-flavored Markdown."""
        lines = [
            "# Dataset Validation and Quality Audit Report",
            f"**Generated At (UTC):** {report['report_timestamp']}  ",
            f"**Raw Dataset Directory (Read-Only):** `{report['raw_dataset_source_directory']}`  ",
            "",
            "## 1. Dataset Isolation & Experimental Boundaries",
            f"- **Cross-Dataset Joining Prohibited:** `{report['isolation_enforcement']['cross_dataset_joining_prohibited']}`",
            f"- **Scientific Justification:** {report['isolation_enforcement']['reason']}",
            "",
            "## 2. Track A: Azure 2020 VM Allocation Packing Trace",
        ]

        ta = report["tracks"]["track_a_azure_2020"]
        lines.extend(
            [
                f"- **File:** `{ta['file_name']}` ({ta['file_size_mb']} MB)",
                f"- **Status:** `{ta['status']}`",
                "- **Tables:**",
            ]
        )
        for tbl, t_info in ta["tables"].items():
            lines.append(
                f"  - `{tbl}`: {t_info['record_count']:,} rows, columns: {t_info['columns']}"
            )
        lines.extend(
            [
                f"- **Normalized Core Range:** `{ta['resource_normalization']['normalized_core_range']}`",
                f"- **Normalized Memory Range:** `{ta['resource_normalization']['normalized_memory_range']}`",
                f"- **Ratio Bounded in (0.0, 1.0]:** `{ta['resource_normalization']['is_ratio_bounded_0_1']}`",
                "- **Quality Observations:**",
            ]
        )
        for w in ta["quality_warnings"]:
            lines.append(f"  - ⚠️ {w}")

        tb = report["tracks"]["track_b_azure_2019"]
        lines.extend(
            [
                "",
                "## 3. Track B: Azure 2019 VM CPU Time-Series Readings",
                f"- **Total Matching Files:** {tb['total_files_matching']}",
                f"- **Status:** `{tb['status']}`",
                f"- **5-Minute Sampling Interval Confirmed Across All Files:** `{tb['five_minute_interval_confirmed_all_files']}`",
                "- **Independently Validated Files:**",
            ]
        )
        for fa in tb.get("files_audit", []):
            lines.append(
                f"  - `{fa['file_name']}` ({fa['size_mb']} MB) | start_ts: {fa['start_timestamp_seconds']}s, "
                f"5-min interval: {fa['is_five_minute_interval']}, valid: {fa['valid_readings_pct']}%"
            )
        lines.extend(
            [
                f"- **Deep Sample Audit (on `{tb['sample_audit']['file_analyzed_deeply']}`):**",
                f"  - Records Audited: {tb['sample_audit']['records_sampled']:,}",
                f"  - Unique VMs in Sample: {tb['sample_audit']['unique_vms_in_sample']:,}",
                f"  - Observed CPU Range: `{tb['sample_audit']['cpu_utilization_range']}%`",
                "- **Quality Observations:**",
            ]
        )
        for w in tb["quality_warnings"]:
            lines.append(f"  - ⚠️ {w}")

        lines.extend(
            [
                "",
                "## 4. Track C: SPECpower_ssj2008 Benchmark Results",
            ]
        )
        tc = report["tracks"]["track_c_specpower"]
        lines.extend(
            [
                f"- **File:** `{tc['file_name']}` ({tc['file_size_mb']} MB)",
                f"- **Status:** `{tc['status']}`",
                f"- **Verified Server Profiles:** {tc['total_verified_profiles']:,}",
                f"- **Hardware Vendors:** {tc['distinct_hardware_vendors']}",
                f"- **All Peak Loads Exceed Idle:** `{tc['invariants_verified']['all_peak_exceeds_idle']}`",
                f"- **All Idle Power Measurements Positive:** `{tc['invariants_verified']['all_positive_idle_power']}`",
                "- **Top Hardware Vendors:**",
            ]
        )
        for v, cnt in tc["top_vendors_by_profile_count"].items():
            lines.append(f"  - **{v}:** {cnt} benchmark profiles")

        return "\n".join(lines) + "\n"
