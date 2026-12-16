"""Unit tests for Phase 2 Task 5: 10-Partition Validation & Leakage-Free Dual-Cohort Builder."""

from __future__ import annotations

import gzip
from pathlib import Path

import pytest

from ml.data.azure_2019_expanded import (
    build_expanded_10part_datasets,
    select_cohort_b_training_only,
    validate_all_partitions,
    validate_single_partition,
)


def _write_gz(path: Path, lines: list[str]) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.writelines(lines)


def _build_synthetic_multi_partition_fixture(
    tmp_path: Path,
    mutate_test_period_for_vm: str | None = None,
) -> tuple[Path, Path]:
    """Create 3 synthetic sequential gzip CPU partitions + matching vmtable.csv.gz."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # 12 VMs across 24 5-minute steps (0..6900s), split across 3 partitions with a shared boundary timestamp
    # VMs 0..5: low CPU (~5-10%), VMs 6..8: sustained high CPU (~45-55%), VMs 9..11: bursty (avg~18, spikes to 85)
    vm_ids = [f"vm_{i:03d}" for i in range(12)]
    all_rows: list[tuple[int, str, float, float, float]] = []
    for step in range(24):
        ts = step * 300
        for idx, vm in enumerate(vm_ids):
            # Legitimate missing step for vm_001 at step 5 to verify gap preservation
            if vm == "vm_001" and step == 5:
                continue
            if idx < 6:
                avg_c = 6.0 + (step % 3)
                min_c, max_c = avg_c - 2.0, avg_c + 3.0
            elif idx < 9:
                avg_c = 45.0 + (step % 5) * 2.0
                min_c, max_c = avg_c - 5.0, min(100.0, avg_c + 8.0)
            else:
                if step % 4 == 0:
                    avg_c, min_c, max_c = 35.0, 12.0, 88.0
                else:
                    avg_c, min_c, max_c = 12.0, 5.0, 22.0

            # Optional adversarial mutation STRICTLY in test window (step >= 16)
            if mutate_test_period_for_vm == vm and step >= 16:
                avg_c, min_c, max_c = 95.0, 90.0, 99.0

            all_rows.append((ts, vm, min_c, max_c, avg_c))

    # Split into 3 sequential partitions, bisecting timestamp 2400 (step 8) and 4800 (step 16) cleanly
    # and truncating the very last step 23 (ts=6900) to only 2 VMs to test tail truncation handling
    filtered_rows = [
        r for r in all_rows if not (r[0] == 6900 and r[1] not in ("vm_000", "vm_001"))
    ]
    cut1 = next(i for i, r in enumerate(filtered_rows) if r[0] == 2400) + 5
    cut2 = next(i for i, r in enumerate(filtered_rows) if r[0] == 4800) + 6

    splits = [filtered_rows[:cut1], filtered_rows[cut1:cut2], filtered_rows[cut2:]]
    for p_idx, p_rows in enumerate(splits, start=1):
        fname = f"trace_data_vm_cpu_readings_vm_cpu_readings-file-{p_idx}-of-195.csv.gz"
        lines = [f"{t},{v},{mn},{mx},{av}\n" for t, v, mn, mx, av in p_rows]
        _write_gz(raw_dir / fname, lines)

    # Create vmtable.csv.gz with 1-to-1 metadata for all 12 VMs
    vmtable_path = raw_dir / "trace_data_vmtable_vmtable.csv.gz"
    cats = ["Interactive", "Delay-insensitive", "Unknown"]
    cores = ["2", "4", "8"]
    mems = ["2", "4", "8", "32"]
    vm_lines = []
    for idx, vm in enumerate(vm_ids):
        vm_lines.append(
            f"{vm},sub_{idx},dep_{idx},0,6900,90.0,20.0,70.0,{cats[idx % 3]},{cores[idx % 3]},{mems[idx % 4]}\n"
        )
    _write_gz(vmtable_path, vm_lines)
    return raw_dir, vmtable_path


@pytest.mark.unit
def test_validate_single_partition_checksum_and_corruption_detection(tmp_path: Path) -> None:
    """Partition validator must compute SHA-256 on valid gzip files and reject corrupt streams."""
    valid_gz = tmp_path / "trace_data_vm_cpu_readings_vm_cpu_readings-file-1-of-195.csv.gz"
    _write_gz(valid_gz, ["0,vm_a,1.0,10.0,5.0\n", "300,vm_a,2.0,12.0,6.0\n"])
    info = validate_single_partition(valid_gz, compute_checksum=True)
    assert info["row_count"] == 2
    assert info["is_globally_monotonic_ts"] is True
    assert info["invalid_reading_rows"] == 0
    assert isinstance(info["sha256"], str) and len(info["sha256"]) == 64

    corrupt_gz = tmp_path / "corrupt.csv.gz"
    corrupt_gz.write_bytes(b"not-a-valid-gzip-stream")
    with pytest.raises((gzip.BadGzipFile, OSError)):
        validate_single_partition(corrupt_gz, compute_checksum=True)


@pytest.mark.unit
def test_validate_partitions_boundary_continuity_and_duplicates(tmp_path: Path) -> None:
    """Validation must verify seamless boundary splits, truncated tail detection, and duplicate detection."""
    raw_dir, vmtable_path = _build_synthetic_multi_partition_fixture(tmp_path)
    parts = sorted(raw_dir.glob("trace_data_vm_cpu_readings_*.csv.gz"))

    report = validate_all_partitions(parts, vmtable_path, max_workers=1)
    s = report["summary"]
    assert s["all_partitions_readable"] is True
    assert s["all_partitions_monotonic"] is True
    assert s["all_boundaries_continuous"] is True
    assert s["all_deltas_300s"] is True
    assert s["total_duplicate_ts_vm"] == 0
    assert s["vmtable_match_pct"] == 100.0
    assert s["final_timestamp_truncated"] is True
    assert s["complete_timestamp_max_sec"] == 6600  # Step 22 (trimmed truncated step 23)

    # Inject a duplicate (timestamp, vm_id) across boundary 1->2 and verify detection
    dup_file = parts[1]
    with gzip.open(dup_file, "rt", encoding="utf-8") as f:
        existing_lines = f.readlines()
    _write_gz(dup_file, ["2400,vm_000,4.0,9.0,6.0\n"] + existing_lines)
    dup_report = validate_all_partitions(parts, vmtable_path, max_workers=1)
    assert dup_report["summary"]["boundary_duplicate_ts_vm_total"] == 1
    assert dup_report["summary"]["all_boundaries_continuous"] is False


@pytest.mark.unit
def test_cohort_b_selection_zero_test_leakage_and_unmodified_values(tmp_path: Path) -> None:
    """Mutating test-period CPU to 95% for a low-CPU VM must NOT change Cohort B selection."""
    raw_a, vmtable_a = _build_synthetic_multi_partition_fixture(tmp_path / "run_clean")
    raw_b, vmtable_b = _build_synthetic_multi_partition_fixture(
        tmp_path / "run_mutated", mutate_test_period_for_vm="vm_002"
    )
    parts_a = sorted(raw_a.glob("trace_data_vm_cpu_readings_*.csv.gz"))
    parts_b = sorted(raw_b.glob("trace_data_vm_cpu_readings_*.csv.gz"))
    cands = [f"vm_{i:03d}" for i in range(12)]

    # Training cutoff strictly at step 12 (ts=3600s), well before mutated test step 16 (ts=4800s)
    ids_clean, _, info_clean = select_cohort_b_training_only(
        parts_a, candidate_vm_ids=cands, train_cutoff_ts_sec=3600, target_vms=4, random_seed=42
    )
    ids_mutated, _, info_mutated = select_cohort_b_training_only(
        parts_b, candidate_vm_ids=cands, train_cutoff_ts_sec=3600, target_vms=4, random_seed=42
    )
    assert ids_clean == ids_mutated
    assert "vm_002" not in ids_mutated
    assert info_clean["zero_test_leakage_verified"] is True
    assert info_mutated["max_timestamp_consulted_sec"] <= 3600

    # End-to-end dual cohort build verifies disjointness, preserved missing step, and zero M2M joins
    out_dir = tmp_path / "out_expanded"
    df_a, df_b, manifest = build_expanded_10part_datasets(
        dataset_dir=raw_a,
        vmtable_path=vmtable_a,
        output_dir=out_dir,
        partition_limit=3,
        cohort_a_target_vms=4,
        cohort_b_target_vms=4,
        cohort_a_pool_size=6,
        cohort_b_pool_size=12,
        train_selection_fraction=0.55,
        random_seed=42,
        max_workers=1,
    )
    assert set(df_a["vm_id"]).isdisjoint(set(df_b["vm_id"]))
    assert manifest["preprocessing_decisions"]["cohort_a_and_b_disjoint_verified"] is True
    assert manifest["preprocessing_decisions"]["truncated_final_boundary_timestamp_trimmed"] is True
    assert int(df_a["timestamp"].max()) == 6600
    assert int(df_b["timestamp"].max()) == 6600
    assert df_b["avg_cpu"].mean() > df_a["avg_cpu"].mean()
    # Verify legitimate missing step for vm_001 (step 5) was preserved, not fabricated
    if "vm_001" in set(df_a["vm_id"]):
        vm1_steps = set(df_a[df_a["vm_id"] == "vm_001"]["step_index"])
        assert 5 not in vm1_steps
