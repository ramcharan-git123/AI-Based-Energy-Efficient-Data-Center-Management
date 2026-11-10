"""Unit tests for Azure 2020 allocation feature preparation."""

import pandas as pd
import pytest

from ml.preprocessing.azure_2020_features import prepare_azure_2020_allocation_features


@pytest.fixture
def synthetic_vm_types() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "vmTypeId": [1, 2],
            "machineId": [101, 102],
            "core": [0.05, 0.20],
            "memory": [0.10, 0.20],
        }
    )


@pytest.mark.unit
def test_prepare_allocation_features_success(synthetic_vm_types: pd.DataFrame) -> None:
    """Verify enrichment of VM chunks with VM type dimensions and lifecycle flags."""
    vm_chunk = pd.DataFrame(
        {
            "vmId": [1, 2, 3],
            "tenantId": [10, 10, 20],
            "vmTypeId": [1, 1, 2],
            "priority": [0, 1, 0],
            "starttime": [-20.0, 10.0, 50.0],
            "endtime": [30.0, None, 100.0],
        }
    )

    enriched = prepare_azure_2020_allocation_features(vm_chunk, synthetic_vm_types)

    assert "normalized_cpu_ratio" in enriched.columns
    assert "normalized_memory_ratio" in enriched.columns
    assert "is_preexisting" in enriched.columns
    assert "is_active_at_end" in enriched.columns
    assert "duration_hours" in enriched.columns
    assert "cpu_to_memory_ratio" in enriched.columns

    # VM 1: pre-existing True, duration 50h, cpu 0.05, memory 0.10 -> ratio 0.5
    vm1 = enriched[enriched["vm_id"] == 1].iloc[0]
    assert vm1["is_preexisting"] is True or vm1["is_preexisting"] == 1
    assert vm1["is_active_at_end"] is False or vm1["is_active_at_end"] == 0
    assert vm1["duration_hours"] == pytest.approx(50.0)
    assert vm1["cpu_to_memory_ratio"] == pytest.approx(0.5)

    # VM 2: active at end True
    vm2 = enriched[enriched["vm_id"] == 2].iloc[0]
    assert vm2["is_active_at_end"] is True or vm2["is_active_at_end"] == 1
    assert pd.isna(vm2["duration_hours"])


@pytest.mark.unit
def test_unmatched_vm_type_raises_error(synthetic_vm_types: pd.DataFrame) -> None:
    """Verify that an unknown vmTypeId raises ValueError."""
    vm_chunk_invalid = pd.DataFrame(
        {
            "vmId": [999],
            "tenantId": [1],
            "vmTypeId": [99999],  # Unknown type
            "priority": [0],
            "starttime": [0.0],
            "endtime": [10.0],
        }
    )

    with pytest.raises(ValueError, match="unknown vmTypeId"):
        prepare_azure_2020_allocation_features(vm_chunk_invalid, synthetic_vm_types)
