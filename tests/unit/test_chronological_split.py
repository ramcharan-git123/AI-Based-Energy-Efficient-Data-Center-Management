"""Unit Tests for Chronological Splitting and Multi-Horizon Target Construction."""

import pandas as pd
import pytest

from ml.forecasting.split import chronological_split, create_multi_horizon_targets


def test_chronological_split_success() -> None:
    # 10 discrete timestamps across 2 VMs (20 rows total)
    data = []
    for t in range(10):
        data.append({"step_index": t, "vm_id": "vm_1", "avg_cpu": 10.0 + t})
        data.append({"step_index": t, "vm_id": "vm_2", "avg_cpu": 20.0 + t})
    df = pd.DataFrame(data)

    train_df, val_df, test_df = chronological_split(
        df, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, time_col="step_index"
    )

    assert not train_df.empty
    assert not val_df.empty
    assert not test_df.empty

    # Invariant: Strict non-overlapping chronological order
    assert train_df["step_index"].max() < val_df["step_index"].min()
    assert val_df["step_index"].max() < test_df["step_index"].min()

    # Total rows preserved
    assert len(train_df) + len(val_df) + len(test_df) == len(df)


def test_chronological_split_invalid_ratios() -> None:
    df = pd.DataFrame({"step_index": [0, 1, 2, 3], "avg_cpu": [1, 2, 3, 4]})
    with pytest.raises(ValueError, match="Split ratios must sum to 1.0"):
        chronological_split(df, train_ratio=0.5, val_ratio=0.2, test_ratio=0.2)


def test_chronological_split_insufficient_time_steps() -> None:
    df = pd.DataFrame({"step_index": [0, 1], "avg_cpu": [1, 2]})
    with pytest.raises(ValueError, match="Insufficient unique time steps"):
        chronological_split(df)


def test_create_multi_horizon_targets() -> None:
    # 5 steps for vm_1 and vm_2
    data = []
    for t in range(5):
        data.append({"step_index": t, "vm_id": "vm_1", "avg_cpu": float(t)})
        data.append({"step_index": t, "vm_id": "vm_2", "avg_cpu": float(t * 10)})
    df = pd.DataFrame(data)

    featured = create_multi_horizon_targets(
        df, target_col="avg_cpu", horizons=(1, 2), group_col="vm_id", time_col="step_index"
    )

    assert "target_h1" in featured.columns
    assert "target_h2" in featured.columns

    # vm_1 check
    vm1 = featured[featured["vm_id"] == "vm_1"].sort_values("step_index").reset_index(drop=True)
    # At t=0, avg_cpu=0, target_h1=1.0, target_h2=2.0
    assert vm1.loc[0, "target_h1"] == 1.0
    assert vm1.loc[0, "target_h2"] == 2.0
    # At t=4, target_h1 should be NaN (shifted past horizon)
    assert pd.isna(vm1.loc[4, "target_h1"])
