"""Unit tests for Azure 2019 workload loader using synthetic compressed fixtures."""

import gzip
from pathlib import Path

import pytest

from backend.app.core.exceptions import DatasetNotFoundError
from ml.data.azure_2019_loader import stream_cpu_readings, verify_sampling_interval


@pytest.fixture
def synthetic_cpu_gz_file(tmp_path: Path) -> Path:
    """Create a synthetic compressed CSV file matching Azure 2019 CPU readings."""
    file_path = tmp_path / "synthetic_cpu_readings.csv.gz"
    # Format: timestamp,vm_id,min_cpu,max_cpu,avg_cpu
    rows = [
        # Normal 5-minute interval readings (300s delta)
        "0,vm_alpha,10.0,20.0,15.0\n",
        "0,vm_beta,5.0,30.0,12.0\n",
        "300,vm_alpha,12.0,22.0,18.0\n",
        "300,vm_beta,6.0,32.0,14.0\n",
        "600,vm_alpha,14.0,24.0,20.0\n",
        # Anomalous row 1: min_cpu > max_cpu (inverted)
        "600,vm_beta,45.0,20.0,25.0\n",
        # Anomalous row 2: avg_cpu > max_cpu (inconsistent mean)
        "900,vm_alpha,10.0,20.0,25.0\n",
        # Anomalous row 3: max_cpu > 100.0 (out of range)
        "900,vm_beta,10.0,120.0,50.0\n",
    ]

    with gzip.open(file_path, "wt", encoding="utf-8") as f:
        f.writelines(rows)

    return file_path


@pytest.mark.unit
def test_verify_sampling_interval(synthetic_cpu_gz_file: Path) -> None:
    """Verify that sampling interval correctly identifies 300-second deltas."""
    stats = verify_sampling_interval(synthetic_cpu_gz_file)
    assert stats.unique_timestamps == 4  # 0, 300, 600, 900
    assert stats.median_delta_seconds == 300.0
    assert stats.is_five_minute_interval is True


@pytest.mark.unit
def test_stream_cpu_readings_anomalies(synthetic_cpu_gz_file: Path) -> None:
    """Verify streaming chunks and flagging anomalies without silent deletion."""
    chunks = list(stream_cpu_readings(synthetic_cpu_gz_file, chunk_size=4))
    assert len(chunks) == 2  # 8 total rows with chunk_size 4

    import pandas as pd

    full_df = pd.concat(chunks, ignore_index=True)
    assert len(full_df) == 8

    # Verify column existence
    assert "is_valid_reading" in full_df.columns
    assert "anomaly_flags" in full_df.columns

    # Rows 0-4 are valid (5 rows)
    valid_count = int(full_df["is_valid_reading"].sum())
    assert valid_count == 5

    # Rows 5, 6, 7 are invalid (3 rows)
    invalid_df = full_df[~full_df["is_valid_reading"]]
    assert len(invalid_df) == 3


@pytest.mark.unit
def test_stream_cpu_readings_missing_file(tmp_path: Path) -> None:
    """Verify DatasetNotFoundError on missing gzip file."""
    missing_path = tmp_path / "missing_trace.csv.gz"
    with pytest.raises(DatasetNotFoundError):
        list(stream_cpu_readings(missing_path))
