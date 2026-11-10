"""Unit tests for Azure 2019 feature engineering with strict zero-leakage verification."""

import pandas as pd
import pytest

from ml.preprocessing.azure_2019_features import (
    compute_lag_and_rolling_features,
    compute_time_features,
)


@pytest.mark.unit
def test_compute_time_features() -> None:
    """Verify conversion of timestamps to discrete step index and cyclical sine/cosine."""
    df = pd.DataFrame(
        {
            "timestamp": [0, 300, 3600, 7200],
            "vm_id": ["vm1"] * 4,
            "avg_cpu": [10.0, 15.0, 20.0, 25.0],
        }
    )
    res = compute_time_features(df)
    assert "step_index" in res.columns
    assert list(res["step_index"]) == [0, 1, 12, 24]
    assert "hour_sin" in res.columns
    assert "hour_cos" in res.columns
    assert (res["hour_sin"] >= -1.0).all() and (res["hour_sin"] <= 1.0).all()
    assert (res["hour_cos"] >= -1.0).all() and (res["hour_cos"] <= 1.0).all()


@pytest.mark.unit
def test_zero_future_leakage_in_lags_and_rolling() -> None:
    """Strict verification that lag and rolling statistics contain zero future information."""
    df = pd.DataFrame(
        {
            "timestamp": [0, 300, 600, 900, 1200],
            "vm_id": ["vm_alpha"] * 5,
            "avg_cpu": [10.0, 20.0, 30.0, 40.0, 50.0],
            "min_cpu": [8.0, 18.0, 28.0, 38.0, 48.0],
            "max_cpu": [12.0, 22.0, 32.0, 42.0, 52.0],
        }
    )

    featured = compute_lag_and_rolling_features(df, lag_steps=(1, 2), rolling_windows=(3,))

    # At t=0: lag_1 must be NaN (no past data)
    assert pd.isna(featured.iloc[0]["avg_cpu_lag_1"])
    assert pd.isna(featured.iloc[0]["avg_cpu_roll_mean_3"])

    # At t=1 (ts=300): lag_1 must be 10.0 (value from t=0)
    assert featured.iloc[1]["avg_cpu_lag_1"] == 10.0

    # At t=2 (ts=600): lag_1 is 20.0, lag_2 is 10.0
    assert featured.iloc[2]["avg_cpu_lag_1"] == 20.0
    assert featured.iloc[2]["avg_cpu_lag_2"] == 10.0

    # Rolling mean at t=3 (ts=900) over window 3 must only see t=0, 1, 2:
    # values: [10.0, 20.0, 30.0] -> mean is (10+20+30)/3 = 20.0
    assert featured.iloc[3]["avg_cpu_roll_mean_3"] == pytest.approx(20.0)

    # LEAKAGE RESISTANCE TEST:
    # If we alter the value at t=4 (future), it must NOT alter rolling or lag features at t=0, 1, 2, 3
    df_altered = df.copy()
    df_altered.loc[4, "avg_cpu"] = 999.0  # Spike in future

    featured_altered = compute_lag_and_rolling_features(
        df_altered, lag_steps=(1, 2), rolling_windows=(3,)
    )
    # Features at t=3 must be identical
    assert (
        featured.iloc[3]["avg_cpu_roll_mean_3"] == featured_altered.iloc[3]["avg_cpu_roll_mean_3"]
    )
    assert featured.iloc[3]["avg_cpu_lag_1"] == featured_altered.iloc[3]["avg_cpu_lag_1"]


@pytest.mark.unit
def test_multi_vm_isolation_in_rolling() -> None:
    """Verify that lag and rolling statistics do not bleed across different VM IDs."""
    df = pd.DataFrame(
        {
            "timestamp": [0, 300, 0, 300],
            "vm_id": ["vm1", "vm1", "vm2", "vm2"],
            "avg_cpu": [10.0, 20.0, 80.0, 90.0],
        }
    )
    featured = compute_lag_and_rolling_features(df, lag_steps=(1,))

    # vm2 at t=0 must have lag_1 as NaN, NOT bleeding from vm1
    vm2_t0 = featured[(featured["vm_id"] == "vm2") & (featured["timestamp"] == 0)].iloc[0]
    assert pd.isna(vm2_t0["avg_cpu_lag_1"])

    # vm2 at t=1 (300) must have lag_1 as 80.0
    vm2_t1 = featured[(featured["vm_id"] == "vm2") & (featured["timestamp"] == 300)].iloc[0]
    assert vm2_t1["avg_cpu_lag_1"] == 80.0
