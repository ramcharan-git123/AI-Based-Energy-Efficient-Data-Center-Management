"""Unit tests for SPECpower profile vectorization."""

import pytest

from ml.data.specpower_loader import ServerPowerProfile
from ml.preprocessing.specpower_features import vectorize_specpower_profiles


@pytest.mark.unit
def test_vectorize_specpower_profiles() -> None:
    """Verify vectorization of ServerPowerProfile objects into analytical features."""
    profile = ServerPowerProfile(
        vendor="TestVendor",
        system_name="TestSystem",
        benchmark_result="5000",
        processor_name="TestCPU",
        processor_mhz=2400.0,
        total_cores=32,
        total_chips=2,
        threads_per_core=2,
        active_idle_watts=100.0,
        load_watts={
            10: 120.0,
            20: 140.0,
            30: 160.0,
            40: 180.0,
            50: 200.0,
            60: 220.0,
            70: 240.0,
            80: 260.0,
            90: 280.0,
            100: 300.0,
        },
        ssj_ops={100: 3000000.0},
    )

    df = vectorize_specpower_profiles([profile])
    assert len(df) == 1
    row = df.iloc[0]

    assert row["vendor"] == "TestVendor"
    assert row["dynamic_power_range_watts"] == 200.0  # 300 - 100
    assert row["idle_to_peak_ratio"] == pytest.approx(100.0 / 300.0, abs=1e-4)
    assert row["power_per_core_idle_watts"] == pytest.approx(100.0 / 32.0, abs=1e-2)
    assert row["power_per_core_peak_watts"] == pytest.approx(300.0 / 32.0, abs=1e-2)
    assert row["peak_ops_per_watt"] == pytest.approx(3000000.0 / 300.0, abs=1e-2)
    # Linear midpoint is (100 + 300) / 2 = 200. P_50 is 200. Convexity is 1.0
    assert row["curve_convexity_ratio"] == pytest.approx(1.0, abs=1e-4)
