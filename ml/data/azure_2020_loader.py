"""Azure 2020 VM Allocation Packing Trace Loader.

Provides memory-efficient, read-only streaming access to the Azure 2020
SQLite dataset (packing_trace_zone_a_v1.sqlite).

Dataset Semantics:
- Tracks VM allocation requests, packing dimensions, and lifetimes.
- Table 'vm': 5,559,800 records (vmId, tenantId, vmTypeId, priority, starttime, endtime).
- Table 'vmType': 4,619 records (id, vmTypeId, machineId, core, memory, hdd, ssd, nic).
- Core and memory values are normalized ratios relative to physical machine capacity.
- Negative start times represent VMs already active prior to trace start.
- NULL end times represent VMs that remained active past trace end.
"""

import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from backend.app.core.exceptions import DatasetCorruptionError, DatasetNotFoundError


@dataclass(frozen=True)
class TableSchemaInfo:
    """Metadata describing a table schema in the SQLite database."""

    table_name: str
    column_names: list[str]
    column_types: dict[str, str]
    primary_keys: list[str]
    total_records: int


def inspect_azure_2020_schema(db_path: Path) -> dict[str, TableSchemaInfo]:
    """Inspect tables, column specifications, and row counts in read-only mode."""
    if not db_path.exists():
        raise DatasetNotFoundError(
            f"Azure 2020 SQLite database not found at '{db_path}'",
            details={"path": str(db_path)},
        )

    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    try:
        with sqlite3.connect(uri, uri=True) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
            tables = [row[0] for row in cursor.fetchall()]

            schema_info = {}
            for table in tables:
                cursor.execute(f"PRAGMA table_info({table});")
                pragma_rows = cursor.fetchall()

                col_names = [row[1] for row in pragma_rows]
                col_types = {row[1]: row[2] for row in pragma_rows}
                pk_cols = [row[1] for row in pragma_rows if row[5] > 0]

                cursor.execute(f"SELECT COUNT(*) FROM {table};")
                count = cursor.fetchone()[0]

                schema_info[table] = TableSchemaInfo(
                    table_name=table,
                    column_names=col_names,
                    column_types=col_types,
                    primary_keys=pk_cols,
                    total_records=count,
                )
            return schema_info
    except sqlite3.Error as e:
        raise DatasetCorruptionError(
            f"Failed to inspect SQLite database at '{db_path}': {e}",
            details={"error": str(e)},
        ) from e


def load_vm_types(db_path: Path) -> pd.DataFrame:
    """Load the complete VM Type specifications table (small reference table).

    Returns:
        DataFrame with normalized resource ratios:
        - core: normalized CPU request in (0.0, 1.0]
        - memory: normalized RAM request in (0.0, 1.0]
    """
    if not db_path.exists():
        raise DatasetNotFoundError(f"Database not found at '{db_path}'")

    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    try:
        with sqlite3.connect(uri, uri=True) as conn:
            df = pd.read_sql_query("SELECT * FROM vmType ORDER BY id;", conn)
            # Enforce data types
            df["id"] = df["id"].astype(int)
            df["vmTypeId"] = df["vmTypeId"].astype(int)
            df["machineId"] = df["machineId"].astype(int)
            df["core"] = df["core"].astype(float)
            df["memory"] = df["memory"].astype(float)
            return df
    except sqlite3.Error as e:
        raise DatasetCorruptionError(f"Error querying vmType from '{db_path}': {e}") from e


def stream_vm_records(
    db_path: Path,
    chunk_size: int = 50000,
    max_chunks: int | None = None,
    order_by: str = "starttime",
) -> Iterator[pd.DataFrame]:
    """Stream VM allocation records in memory-efficient chunks.

    Handles:
    - Negative start times: Flagged via `is_preexisting = True`.
    - NULL end times: Preserved as NaN and flagged via `is_active_at_end = True`.
    - Calculated lifetime duration where both start and end exist.

    Args:
        db_path: Path to packing_trace_zone_a_v1.sqlite.
        chunk_size: Number of records per yielded DataFrame.
        max_chunks: Optional upper limit on yielded chunks (useful for testing/sampling).
        order_by: SQL column to order stream (defaults to 'starttime').

    Yields:
        DataFrame chunks containing verified VM allocation rows.
    """
    if not db_path.exists():
        raise DatasetNotFoundError(f"Database not found at '{db_path}'")

    valid_order_cols = {"starttime", "vmId", "tenantId", "vmTypeId", "priority"}
    if order_by not in valid_order_cols:
        raise ValueError(
            f"Invalid order_by column: '{order_by}'. Must be one of {valid_order_cols}."
        )

    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    query = f"SELECT vmId, tenantId, vmTypeId, priority, starttime, endtime FROM vm ORDER BY {order_by};"

    chunks_yielded = 0
    try:
        with sqlite3.connect(uri, uri=True) as conn:
            for chunk in pd.read_sql_query(query, conn, chunksize=chunk_size):
                # Enrich with explicit flags while preserving original values
                chunk["is_preexisting"] = chunk["starttime"] < 0.0
                chunk["is_active_at_end"] = chunk["endtime"].isna()

                # Calculate duration in hours where endtime is finite
                chunk["duration_hours"] = chunk["endtime"] - chunk["starttime"]

                yield chunk
                chunks_yielded += 1

                if max_chunks is not None and chunks_yielded >= max_chunks:
                    break
    except sqlite3.Error as e:
        raise DatasetCorruptionError(f"Error streaming VM records from '{db_path}': {e}") from e
