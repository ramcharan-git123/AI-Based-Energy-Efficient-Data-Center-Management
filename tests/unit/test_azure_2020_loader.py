"""Unit tests for Azure 2020 SQLite trace loader using synthetic fixtures."""

import sqlite3
from pathlib import Path

import pytest

from backend.app.core.exceptions import DatasetNotFoundError
from ml.data.azure_2020_loader import (
    inspect_azure_2020_schema,
    load_vm_types,
    stream_vm_records,
)


@pytest.fixture
def synthetic_sqlite_db(tmp_path: Path) -> Path:
    """Create a small synthetic SQLite database matching the Azure 2020 schema."""
    db_file = tmp_path / "test_packing_trace.sqlite"
    with sqlite3.connect(db_file) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            CREATE TABLE vmType (
                id INTEGER PRIMARY KEY,
                vmTypeId INTEGER,
                machineId INTEGER,
                core DOUBLE,
                memory DOUBLE,
                hdd DOUBLE,
                ssd DOUBLE,
                nic DOUBLE
            );
        """
        )
        cursor.execute(
            """
            CREATE TABLE vm (
                vmId INTEGER PRIMARY KEY,
                tenantId INTEGER,
                vmTypeId INTEGER,
                priority INTEGER,
                starttime REAL,
                endtime REAL
            );
        """
        )

        # Insert 3 synthetic VM types with normalized ratios
        cursor.executemany(
            "INSERT INTO vmType VALUES (?, ?, ?, ?, ?, ?, ?, ?);",
            [
                (1, 0, 101, 0.04166, 0.01562, None, 0.02, 0.005),
                (2, 1, 101, 0.08333, 0.03125, None, 0.04, 0.01),
                (3, 2, 102, 0.16666, 0.06250, None, 0.08, 0.02),
            ],
        )

        # Insert synthetic VMs:
        # - Row 1 & 2: Pre-existing VMs (negative starttime)
        # - Row 3: Active past end (endtime = NULL)
        # - Row 4, 5, 6: Normal bounded lifetimes
        cursor.executemany(
            "INSERT INTO vm VALUES (?, ?, ?, ?, ?, ?);",
            [
                (101, 1, 0, 0, -50.5, 20.0),
                (102, 1, 0, 0, -10.0, None),
                (103, 2, 1, 1, 5.0, None),
                (104, 2, 1, 1, 10.0, 30.0),
                (105, 3, 2, 0, 15.0, 45.0),
                (106, 3, 2, 0, 20.0, 50.0),
            ],
        )
        conn.commit()
    return db_file


@pytest.mark.unit
def test_inspect_azure_2020_schema(synthetic_sqlite_db: Path) -> None:
    """Verify schema inspection on synthetic database."""
    schema = inspect_azure_2020_schema(synthetic_sqlite_db)
    assert "vm" in schema
    assert "vmType" in schema

    assert schema["vm"].total_records == 6
    assert schema["vmType"].total_records == 3
    assert "starttime" in schema["vm"].column_names
    assert "endtime" in schema["vm"].column_names
    assert "vmId" in schema["vm"].primary_keys


@pytest.mark.unit
def test_load_vm_types(synthetic_sqlite_db: Path) -> None:
    """Verify loading of normalized VM type specs."""
    df = load_vm_types(synthetic_sqlite_db)
    assert len(df) == 3
    assert "core" in df.columns
    assert "memory" in df.columns
    assert (df["core"] > 0.0).all() and (df["core"] <= 1.0).all()
    assert (df["memory"] > 0.0).all() and (df["memory"] <= 1.0).all()


@pytest.mark.unit
def test_stream_vm_records_semantics(synthetic_sqlite_db: Path) -> None:
    """Verify streaming chunks and correct handling of negative start & NULL end times."""
    chunks = list(stream_vm_records(synthetic_sqlite_db, chunk_size=2))
    assert len(chunks) == 3  # 6 records with chunk size 2 = 3 chunks

    all_vms = sum(len(c) for c in chunks)
    assert all_vms == 6

    # Test semantics on first chunk
    c1 = chunks[0]
    assert "is_preexisting" in c1.columns
    assert "is_active_at_end" in c1.columns
    assert "duration_hours" in c1.columns

    # VM 101: starttime -50.5, endtime 20.0 -> preexisting True, duration 70.5
    vm101 = c1[c1["vmId"] == 101].iloc[0]
    assert vm101["is_preexisting"] is True or vm101["is_preexisting"] == 1
    assert vm101["duration_hours"] == pytest.approx(70.5)

    # Combine all to test NULL end times
    import pandas as pd

    full_df = pd.concat(chunks, ignore_index=True)
    null_ends = full_df[full_df["is_active_at_end"]]
    assert len(null_ends) == 2  # VM 102 and 103


@pytest.mark.unit
def test_stream_vm_records_missing_file(tmp_path: Path) -> None:
    """Verify DatasetNotFoundError when SQLite file does not exist."""
    missing_path = tmp_path / "non_existent.sqlite"
    with pytest.raises(DatasetNotFoundError):
        list(stream_vm_records(missing_path))
