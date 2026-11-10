"""Feature Engineering for Azure 2020 VM Allocation Packing Trace.

Prepares allocation and bin-packing features by joining raw VM allocation
records with VM Type metadata.

IMPORTANT SEMANTIC GUARD:
- Normalized CPU and Memory ratios are relative fractions of host physical capacity.
- They represent fractions in (0.0, 1.0], NOT absolute core counts or gigabytes.
- For example, normalized_cpu_ratio = 0.041666 corresponds to 1/24th of host CPU cores.
"""

import pandas as pd


def prepare_azure_2020_allocation_features(
    vm_chunk: pd.DataFrame,
    vm_types_df: pd.DataFrame,
) -> pd.DataFrame:
    """Enrich a chunk of VM allocation records with normalized VM type metadata.

    Args:
        vm_chunk: DataFrame containing [vmId, tenantId, vmTypeId, priority, starttime, endtime].
        vm_types_df: Reference DataFrame containing [vmTypeId, machineId, core, memory, etc.].

    Returns:
        DataFrame enriched with packing dimensions, lifetime flags, and ratio profiles.
    """
    # Standardize column naming
    vms = vm_chunk.rename(
        columns={
            "vmId": "vm_id",
            "tenantId": "tenant_id",
            "vmTypeId": "vm_type_id",
            "starttime": "start_time_hours",
            "endtime": "end_time_hours",
        }
    )

    types_ref = vm_types_df[["vmTypeId", "machineId", "core", "memory"]].rename(
        columns={
            "vmTypeId": "vm_type_id",
            "machineId": "target_machine_class_id",
            "core": "normalized_cpu_ratio",
            "memory": "normalized_memory_ratio",
        }
    )

    # Join VM records with type dimensions
    merged = pd.merge(vms, types_ref, on="vm_type_id", how="left")

    # Invariant check: Ensure no unmatched VM types
    if merged["normalized_cpu_ratio"].isna().any():
        unmatched_count = int(merged["normalized_cpu_ratio"].isna().sum())
        raise ValueError(
            f"Found {unmatched_count} VM records with unknown vmTypeId in vmType table."
        )

    # Derive lifecycle features
    merged["is_preexisting"] = merged["start_time_hours"] < 0.0
    merged["is_active_at_end"] = merged["end_time_hours"].isna()
    merged["duration_hours"] = merged["end_time_hours"] - merged["start_time_hours"]

    # Compute resource intensity ratio: compute-heavy (>1.0) vs memory-heavy (<1.0)
    merged["cpu_to_memory_ratio"] = (
        merged["normalized_cpu_ratio"] / (merged["normalized_memory_ratio"] + 1e-6)
    ).round(4)

    # Packing foot-print index (sum of dimensions as a proxy for physical density demand)
    merged["packing_footprint"] = (
        merged["normalized_cpu_ratio"] + merged["normalized_memory_ratio"]
    ).round(6)

    return merged
