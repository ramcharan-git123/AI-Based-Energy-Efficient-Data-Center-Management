"""Pipeline Execution Script: Preprocessing, Feature Engineering, and EDA.

Executes chunked feature transformations, creates clean Parquet partitions in
data/processed/, and exports scientific visualization figures to reports/eda/.
"""

import sys
import time
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.preprocessing.eda import generate_eda_suite  # noqa: E402
from ml.preprocessing.pipeline import PreprocessingPipeline  # noqa: E402


def main() -> None:
    start_time = time.time()
    print("=" * 70)
    print("STARTING PHASE 1 - MODULE 2: PREPROCESSING & EDA PIPELINE")
    print("=" * 70)

    pipeline = PreprocessingPipeline()

    print("\n[Step 1/3] Processing Track A: Azure 2020 VM Allocation Packing Trace...")
    path_a = pipeline.process_track_a_azure_2020(sample_vms_count=100000)
    print(f" -> Track A Parquet: {path_a} ({path_a.stat().st_size / (1024 * 1024):.2f} MB)")

    print("\n[Step 2/3] Processing Track B: Azure 2019 Workload Telemetry Cohort...")
    path_b = pipeline.process_track_b_azure_2019(target_vms_cohort=500, max_chunks_scan=10)
    print(f" -> Track B Parquet: {path_b} ({path_b.stat().st_size / (1024 * 1024):.2f} MB)")

    print("\n[Step 3/3] Processing Track C: SPECpower Verified Server Benchmark Profiles...")
    path_c = pipeline.process_track_c_specpower()
    print(f" -> Track C Parquet: {path_c} ({path_c.stat().st_size / (1024 * 1024):.2f} MB)")

    print("\n[Step 4/4] Generating Descriptive Statistics & EDA Visualizations...")
    eda_summary = generate_eda_suite(path_a, path_b, path_c)

    elapsed = time.time() - start_time
    print("\n" + "=" * 70)
    print(f"MODULE 2 PIPELINE COMPLETE in {elapsed:.2f} seconds")
    print("Generated Artifacts:")
    print("  Processed Parquet Datasets:")
    print(f"   - Track A: {path_a}")
    print(f"   - Track B: {path_b}")
    print(f"   - Track C: {path_c}")
    print("  EDA Visualizations & Metrics in reports/eda/:")
    for name, p in eda_summary["generated_plots"].items():
        print(f"   - {name}: {p}")
    print("=" * 70)


if __name__ == "__main__":
    main()
