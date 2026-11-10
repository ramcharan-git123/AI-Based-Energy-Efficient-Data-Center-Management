"""Unit tests for EDA visualization and statistics generation."""

import json
from pathlib import Path

import pandas as pd
import pytest

from ml.preprocessing.eda import generate_eda_suite


@pytest.fixture
def synthetic_parquet_suite(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create miniature synthetic parquet files for tracks A, B, and C."""
    # Track A
    df_a = pd.DataFrame(
        {
            "vm_id": list(range(100)),
            "duration_hours": [1.0, 5.0, 24.0, 100.0] * 25,
            "normalized_cpu_ratio": [0.05, 0.10, 0.20, 0.40] * 25,
            "normalized_memory_ratio": [0.05, 0.10, 0.20, 0.40] * 25,
            "priority": [0, 1, 0, 1] * 25,
            "is_preexisting": [False, True, False, False] * 25,
            "is_active_at_end": [False, False, False, True] * 25,
        }
    )
    p_a = tmp_path / "test_track_a.parquet"
    df_a.to_parquet(p_a, index=False)

    # Track B
    df_b = pd.DataFrame(
        {
            "step_index": [0, 1, 2, 3] * 25,
            "vm_id": [f"vm_{i}" for i in range(25)] * 4,
            "avg_cpu": [15.0, 25.0, 35.0, 45.0] * 25,
            "min_cpu": [10.0, 20.0, 30.0, 40.0] * 25,
            "max_cpu": [20.0, 30.0, 40.0, 50.0] * 25,
            "is_valid_reading": [True] * 90 + [False] * 10,
        }
    )
    p_b = tmp_path / "test_track_b.parquet"
    df_b.to_parquet(p_b, index=False)

    # Track C
    df_c = pd.DataFrame(
        {
            "vendor": ["Dell", "HPE", "Asus", "Fujitsu", "Lenovo"],
            "system_name": ["R640", "DL380", "ESC4000", "PRIMEQUEST", "ThinkSystem"],
            "total_cores": [56, 36, 64, 48, 32],
            "active_idle_watts": [80.0, 75.0, 110.0, 95.0, 85.0],
            "watts_10": [90.0, 85.0, 120.0, 105.0, 95.0],
            "watts_20": [100.0, 95.0, 130.0, 115.0, 105.0],
            "watts_30": [110.0, 105.0, 140.0, 125.0, 115.0],
            "watts_40": [120.0, 115.0, 150.0, 135.0, 125.0],
            "watts_50": [130.0, 125.0, 160.0, 145.0, 135.0],
            "watts_60": [140.0, 135.0, 170.0, 155.0, 145.0],
            "watts_70": [150.0, 145.0, 180.0, 165.0, 155.0],
            "watts_80": [160.0, 155.0, 190.0, 175.0, 165.0],
            "watts_90": [170.0, 165.0, 200.0, 185.0, 175.0],
            "watts_100": [180.0, 175.0, 210.0, 195.0, 185.0],
            "idle_to_peak_ratio": [0.44, 0.42, 0.52, 0.48, 0.45],
            "curve_convexity_ratio": [1.0, 1.0, 1.0, 1.0, 1.0],
        }
    )
    p_c = tmp_path / "test_track_c.parquet"
    df_c.to_parquet(p_c, index=False)

    return p_a, p_b, p_c


@pytest.mark.unit
def test_generate_eda_suite(
    synthetic_parquet_suite: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    """Verify generation of all EDA figures and summary JSON."""
    p_a, p_b, p_c = synthetic_parquet_suite
    out_dir = tmp_path / "reports_eda"

    summary = generate_eda_suite(p_a, p_b, p_c, output_dir=out_dir)
    assert summary is not None

    # Verify all 5 plots are generated
    assert (out_dir / "cpu_utilization_distribution.png").exists()
    assert (out_dir / "workload_time_series.png").exists()
    assert (out_dir / "vm_lifetime_and_allocation.png").exists()
    assert (out_dir / "specpower_curves.png").exists()
    assert (out_dir / "data_quality_and_anomalies.png").exists()

    # Verify summary metrics JSON
    json_path = out_dir / "eda_summary_metrics.json"
    assert json_path.exists()

    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    assert "track_a_azure_2020" in data
    assert "track_b_azure_2019" in data
    assert "track_c_specpower" in data
    assert data["track_a_azure_2020"]["total_records_processed"] == 100
