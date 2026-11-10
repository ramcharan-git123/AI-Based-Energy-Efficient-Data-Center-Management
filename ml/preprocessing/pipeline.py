"""Unified Data Preprocessing Pipeline.

Orchestrates memory-efficient feature engineering and exports standardized,
clean parquet partitions into the workspace data/processed/ directory.
Strictly read-only with respect to raw datasets in D:\\Main el datasets.
"""

from pathlib import Path

import pandas as pd

from backend.app.core.config import WORKSPACE_ROOT, settings
from backend.app.core.logging import get_logger
from ml.data.azure_2019_loader import stream_cpu_readings
from ml.data.azure_2020_loader import load_vm_types, stream_vm_records
from ml.data.specpower_loader import load_all_specpower_profiles
from ml.preprocessing.azure_2019_features import extract_azure_2019_features
from ml.preprocessing.azure_2020_features import prepare_azure_2020_allocation_features
from ml.preprocessing.specpower_features import vectorize_specpower_profiles

logger = get_logger("preprocessing_pipeline")


class PreprocessingPipeline:
    """Coordinates chunked feature transformation and persistent artifact generation."""

    def __init__(self, output_dir: Path | None = None) -> None:
        self.output_dir = output_dir or (WORKSPACE_ROOT / "data" / "processed")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def process_track_a_azure_2020(self, sample_vms_count: int = 100000) -> Path:
        """Process Azure 2020 VM allocations with normalized VM types and lifecycle features."""
        sqlite_file = settings.get_dataset_file("azure_2020_sqlite")
        vm_types_df = load_vm_types(sqlite_file)

        logger.info("Processing Track A (Azure 2020): streaming %d VM records...", sample_vms_count)
        collected_chunks = []
        rows_accumulated = 0

        # Stream in 50k chunks
        for chunk in stream_vm_records(sqlite_file, chunk_size=50000):
            enriched = prepare_azure_2020_allocation_features(chunk, vm_types_df)
            collected_chunks.append(enriched)
            rows_accumulated += len(enriched)
            if rows_accumulated >= sample_vms_count:
                break

        full_df = pd.concat(collected_chunks, ignore_index=True).iloc[:sample_vms_count]
        out_path = self.output_dir / "track_a_vm_allocations_sample.parquet"
        full_df.to_parquet(out_path, index=False)
        logger.info("Saved Track A processed dataset to %s (%d records)", out_path, len(full_df))
        return out_path

    def process_track_b_azure_2019(
        self,
        target_vms_cohort: int = 500,
        max_chunks_scan: int = 10,
    ) -> Path:
        """Process Azure 2019 CPU traces for a cohort of VMs tracked across time.

        Avoids reading all multi-gigabyte files into RAM by selecting an initial cohort of VMs
        and following their time-series telemetry.
        """
        cpu_pattern = settings.dataset_files.azure_2019_cpu_file_pattern
        matching_files = sorted(list(settings.dataset_dir.glob(cpu_pattern)))
        if not matching_files:
            raise FileNotFoundError("No Azure 2019 CPU reading files found.")

        first_file = matching_files[0]
        logger.info(
            "Processing Track B (Azure 2019): tracking cohort of %d VMs...", target_vms_cohort
        )

        cohort_vms: set[str] = set()
        cohort_records: list[pd.DataFrame] = []

        # Pass 1: Select first N active VMs from the first chunk
        for chunk_idx, chunk in enumerate(stream_cpu_readings(first_file, chunk_size=50000)):
            if not cohort_vms:
                valid_chunk = chunk[chunk["is_valid_reading"]]
                unique_ids = valid_chunk["vm_id"].unique()
                cohort_vms = set(unique_ids[:target_vms_cohort])
                logger.info(
                    "Selected %d unique VMs for time-series feature cohort.", len(cohort_vms)
                )

            # Filter chunk to selected cohort
            matched = chunk[chunk["vm_id"].isin(cohort_vms)]
            if not matched.empty:
                cohort_records.append(matched)

            if chunk_idx >= max_chunks_scan:
                break

        if not cohort_records:
            raise ValueError("No matching records found for cohort.")

        raw_cohort_df = pd.concat(cohort_records, ignore_index=True)

        # Feature Engineering: time, past lags, past rolling stats
        featured_df = extract_azure_2019_features(raw_cohort_df)

        out_path = self.output_dir / "track_b_workload_features_sample.parquet"
        featured_df.to_parquet(out_path, index=False)
        logger.info(
            "Saved Track B processed dataset to %s (%d records across %d VMs)",
            out_path,
            len(featured_df),
            featured_df["vm_id"].nunique(),
        )
        return out_path

    def process_track_c_specpower(self) -> Path:
        """Process all 1,159 SPECpower server benchmark profiles with power curve vectors."""
        specpower_file = settings.get_dataset_file("specpower_results")
        profiles = load_all_specpower_profiles(specpower_file)

        logger.info(
            "Processing Track C (SPECpower): vectorizing %d server profiles...", len(profiles)
        )
        vectorized_df = vectorize_specpower_profiles(profiles)

        out_path = self.output_dir / "track_c_specpower_profiles.parquet"
        vectorized_df.to_parquet(out_path, index=False)
        logger.info(
            "Saved Track C processed dataset to %s (%d server profiles)",
            out_path,
            len(vectorized_df),
        )
        return out_path

    def run_all(self) -> dict[str, Path]:
        """Execute full preprocessing pipeline across all 3 independent tracks."""
        p_a = self.process_track_a_azure_2020()
        p_b = self.process_track_b_azure_2019()
        p_c = self.process_track_c_specpower()
        return {
            "track_a": p_a,
            "track_b": p_b,
            "track_c": p_c,
        }
