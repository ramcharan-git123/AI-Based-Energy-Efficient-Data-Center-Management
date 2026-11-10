"""Unit tests for SPECpower benchmark loader using synthetic benchmark fixtures."""

import csv
from pathlib import Path

import pytest

from backend.app.core.exceptions import DatasetNotFoundError
from ml.data.specpower_loader import (
    ServerPowerProfile,
    get_server_power_profile,
    load_all_specpower_profiles,
)


@pytest.fixture
def synthetic_specpower_csv(tmp_path: Path) -> Path:
    """Create a synthetic SPECpower CSV matching the benchmark result structure."""
    csv_file = tmp_path / "synthetic_specpower.csv"

    header = [
        "Benchmark",
        "Hardware Vendor",
        "System",
        "Result",
        "Processor",
        "Processor MHz",
        "# Cores",
        "# Chips",
        "# Threads Per Core",
        "Average watts @ active idle",
        "Average watts @ 10% of target load",
        "Average watts @ 20% of target load",
        "Average watts @ 30% of target load",
        "Average watts @ 40% of target load",
        "Average watts @ 50% of target load",
        "Average watts @ 60% of target load",
        "Average watts @ 70% of target load",
        "Average watts @ 80% of target load",
        "Average watts @ 90% of target load",
        "Average watts @ 100% of target load",
        "ssj_ops @ 10% of target load",
        "ssj_ops @ 100% of target load",
    ]

    row_dell = [
        "SPECpower_ssj2008",
        "Dell Inc.",
        "Dell PowerEdge R640",
        "10500",
        "Intel Xeon Platinum 8180",
        "2500",
        "56",
        "2",
        "2",
        "80.5",  # Idle
        "95.0",  # 10%
        "110.0",  # 20%
        "125.0",  # 30%
        "140.0",  # 40%
        "155.0",  # 50%
        "170.0",  # 60%
        "185.0",  # 70%
        "198.0",  # 80%
        "210.0",  # 90%
        "220.0",  # 100%
        "200000",
        "2000000",
    ]

    row_hpe = [
        "SPECpower_ssj2008",
        "Hewlett Packard Enterprise",
        "ProLiant DL380 Gen10",
        "9800",
        "Intel Xeon Gold 6140",
        "2300",
        "36",
        "2",
        "2",
        "75.0",  # Idle
        "88.0",
        "102.0",
        "115.0",
        "130.0",
        "145.0",
        "160.0",
        "175.0",
        "190.0",
        "202.0",
        "215.0",  # 100%
        "180000",
        "1800000",
    ]

    with open(csv_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerow(row_dell)
        writer.writerow(row_hpe)

    return csv_file


@pytest.mark.unit
def test_load_all_specpower_profiles(synthetic_specpower_csv: Path) -> None:
    """Verify loading and parsing of all server benchmark profiles."""
    profiles = load_all_specpower_profiles(synthetic_specpower_csv)
    assert len(profiles) == 2

    dell = profiles[0]
    assert dell.vendor == "Dell Inc."
    assert dell.system_name == "Dell PowerEdge R640"
    assert dell.active_idle_watts == pytest.approx(80.5)
    assert dell.load_watts[100] == pytest.approx(220.0)
    assert dell.total_cores == 56


@pytest.mark.unit
def test_get_server_power_profile(synthetic_specpower_csv: Path) -> None:
    """Verify substring search for specific server hardware profile."""
    profile = get_server_power_profile(synthetic_specpower_csv, "DL380")
    assert profile.vendor == "Hewlett Packard Enterprise"
    assert profile.active_idle_watts == pytest.approx(75.0)

    with pytest.raises(DatasetNotFoundError):
        get_server_power_profile(synthetic_specpower_csv, "NonExistentServerModel999")


@pytest.mark.unit
def test_empirical_load_interpolation() -> None:
    """Verify piecewise interpolation between verified load points."""
    profile = ServerPowerProfile(
        vendor="TestVendor",
        system_name="TestServer",
        benchmark_result="1000",
        processor_name="TestCPU",
        processor_mhz=2000.0,
        total_cores=16,
        total_chips=1,
        threads_per_core=1,
        active_idle_watts=50.0,
        load_watts={
            10: 60.0,
            20: 70.0,
            30: 80.0,
            40: 90.0,
            50: 100.0,
            60: 110.0,
            70: 120.0,
            80: 130.0,
            90: 140.0,
            100: 150.0,
        },
        ssj_ops={},
    )

    # Invariant at boundaries
    assert profile.get_power_at_load(0.0) == 50.0
    assert profile.get_power_at_load(1.0) == 150.0

    # Exact load points
    assert profile.get_power_at_load(0.5) == 100.0
    assert profile.get_power_at_load(0.1) == 60.0

    # Midpoint interpolation (e.g., 55% load is halfway between 50% and 60%)
    assert profile.get_power_at_load(0.55) == pytest.approx(105.0)
