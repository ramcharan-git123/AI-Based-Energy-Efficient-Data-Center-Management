"""Centralized, persistent multi-algorithm benchmark experiment service."""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import statistics
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import numpy as np
import pandas as pd
from pydantic import ValidationError

from backend.app.core.config import settings
from backend.app.schemas.experiments import (
    ExperimentHistoryResponse,
    ExperimentRunRequest,
    ExperimentRunResponse,
    ExperimentSummary,
)
from ml.data.azure_2020_loader import load_vm_types, stream_vm_records
from optimization.algorithms.bfd import BFDOptimizer
from optimization.algorithms.ffd import FFDOptimizer
from optimization.algorithms.predictive import PredictiveEnergyAwareOptimizer
from optimization.algorithms.static import StaticAllocationOptimizer
from optimization.algorithms.threshold import ThresholdConsolidationOptimizer
from optimization.benchmark import OptimizationBenchmarkHarness

logger = logging.getLogger(__name__)


class ExperimentService:
    def __init__(self, history_dir: Path | None = None) -> None:
        self.history_dir = history_dir or (
            settings.base_dir / "reports" / "experiments" / "history"
        )
        self.history_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _utc_now() -> str:
        return datetime.now(UTC).isoformat()

    def list_datasets(self) -> dict[str, Any]:
        processed = settings.base_dir / "data" / "processed"
        azure2019 = processed / "phase2" / "azure_2019_3part_dataset.parquet"
        azure2019_basic = processed / "azure_2019_forecasting_dataset.parquet"
        azure2019_path = azure2019 if azure2019.exists() else azure2019_basic
        expanded_dir = processed / "phase2" / "expanded_10part"
        expanded_manifest_path = expanded_dir / "manifest.json"
        expanded_manifest = (
            json.loads(expanded_manifest_path.read_text(encoding="utf-8"))
            if expanded_manifest_path.exists()
            else {}
        )
        expanded_validation = expanded_manifest.get("validation", {}).get("summary", {})
        expanded_partition_records = expanded_manifest.get("validation", {}).get("partitions", [])
        expanded_is_valid = len(expanded_partition_records) == 10 and all(
            (
                expanded_validation.get("all_partitions_readable") is True,
                expanded_validation.get("all_partitions_monotonic") is True,
                expanded_validation.get("all_boundaries_continuous") is True,
                expanded_validation.get("all_deltas_300s") is True,
                expanded_validation.get("total_duplicate_ts_vm") == 0,
                expanded_validation.get("vmtable_unmatched_vms") == 0,
            )
        )
        expanded_cohorts = (
            (
                "azure_2019_expanded_cohort_a",
                "cohort_a_representative",
                "cohort_a_representative.parquet",
                "Representative 300-VM stratified cohort",
                "10-partition representative cohort with 300 VMs, 446 time steps, raw CPU telemetry, and vmtable-derived static CPU/RAM sizing.",
            ),
            (
                "azure_2019_expanded_cohort_b",
                "cohort_b_high_cpu_bursty",
                "cohort_b_high_cpu_bursty.parquet",
                "High-CPU/bursty 200-VM cohort",
                "10-partition high-CPU/bursty cohort selected using training-period telemetry only; CPU readings are unscaled and VM sizing is static.",
            ),
        )
        expanded_availability: dict[str, dict[str, bool]] = {}
        for name, manifest_key, filename, _label, _description in expanded_cohorts:
            artifact_path = expanded_dir / filename
            cohort_manifest = expanded_manifest.get("cohorts", {}).get(manifest_key, {})
            available = artifact_path.is_file()
            expanded_availability[name] = {
                "available": available,
                "supported": (
                    available
                    and expanded_manifest_path.is_file()
                    and expanded_is_valid
                    and cohort_manifest.get("parquet_file") == filename
                ),
            }
        azure2020 = settings.dataset_dir / settings.dataset_files.azure_2020_sqlite
        azure2020_supported = False
        azure2020_reason = "Azure 2020 SQLite dataset was not found."
        if azure2020.exists():
            try:
                uri = f"file:{azure2020.resolve().as_posix()}?mode=ro"
                with sqlite3.connect(uri, uri=True) as connection:
                    tables = {
                        row[0]
                        for row in connection.execute(
                            "SELECT name FROM sqlite_master WHERE type='table'"
                        ).fetchall()
                    }
                    vm_columns = {
                        row[1] for row in connection.execute("PRAGMA table_info(vm)").fetchall()
                    }
                    type_columns = {
                        row[1] for row in connection.execute("PRAGMA table_info(vmType)").fetchall()
                    }
                    schema_valid = (
                        {"vm", "vmType"}.issubset(tables)
                        and {"vmId", "vmTypeId", "starttime", "endtime", "priority"}.issubset(
                            vm_columns
                        )
                        and {"vmTypeId", "core", "memory"}.issubset(type_columns)
                    )
                    ambiguous_type_count = (
                        connection.execute(
                            """
                            SELECT COUNT(*) FROM (
                                SELECT vmTypeId
                                FROM vmType
                                GROUP BY vmTypeId
                                HAVING COUNT(DISTINCT core) > 1
                                    OR COUNT(DISTINCT memory) > 1
                            )
                            """
                        ).fetchone()[0]
                        if schema_valid
                        else 0
                    )
                azure2020_supported = schema_valid and ambiguous_type_count == 0
                azure2020_reason = (
                    "Required Azure 2020 vm/vmType schema columns are missing."
                    if not schema_valid
                    else (
                        f"Azure 2020 has {ambiguous_type_count} vmTypeId values with multiple "
                        "CPU/RAM shapes, but vm records contain no machineId for a valid join."
                    )
                    if ambiguous_type_count
                    else ""
                )
            except sqlite3.Error as exc:
                azure2020_reason = f"Could not validate Azure 2020 SQLite schema: {exc}"
        borg_paths: list[Path] = []
        for borg_dir in (settings.data_dir / "borg", settings.dataset_dir / "borg"):
            if borg_dir.exists():
                borg_paths.extend(path for path in borg_dir.rglob("*") if path.is_file())
        borg_available = False
        datasets = [
            {
                "name": "azure_2019_processed",
                "kind": "real",
                "available": azure2019_path.exists(),
                "supported": azure2019.exists(),
                "path": str(azure2019_path) if azure2019_path.exists() else None,
                "description": "Locally processed Microsoft Azure 2019 VM CPU telemetry and VM sizing.",
                "preprocessing_status": (
                    "Validated three-partition Azure 2019 telemetry with vmtable-derived CPU/RAM sizing."
                    if azure2019.exists()
                    else "Only CPU telemetry is available; VM resource sizing is unavailable."
                    if azure2019_basic.exists()
                    else "Processed Azure 2019 dataset is missing."
                ),
                "missing_reason": None if azure2019_path.exists() else "Processed Azure 2019 parquet is missing.",
            },
            *[
                {
                    "name": name,
                    "kind": "real",
                    "available": expanded_availability[name]["available"],
                    "supported": expanded_availability[name]["supported"],
                    "path": str(expanded_dir / filename)
                    if (expanded_dir / filename).is_file()
                    else None,
                    "description": description,
                    "preprocessing_status": (
                        "Validated 10-partition Azure 2019 telemetry; 100 million source rows, "
                        "446 continuous five-minute timestamps, zero duplicates/invalid readings, "
                        "and complete vmtable matching."
                        if expanded_availability[name]["supported"]
                        else "Processed cohort or its 10-partition validation manifest is missing or invalid."
                    ),
                    "missing_reason": (
                        None
                        if expanded_availability[name]["supported"]
                        else (
                            "Processed cohort parquet is missing."
                            if not (expanded_dir / filename).is_file()
                            else "The 10-partition Azure 2019 validation manifest is missing or invalid."
                        )
                    ),
                }
                for name, manifest_key, filename, _label, description in expanded_cohorts
            ],
            {
                "name": "azure_2020_available",
                "kind": "real",
                "available": azure2020.exists(),
                "supported": azure2020_supported,
                "path": str(azure2020) if azure2020.exists() else None,
                "description": "Microsoft Azure 2020 VM allocation/packing trace; CPU utilization telemetry is not included.",
                "preprocessing_status": (
                    "SQLite schema and unique VM type mapping validated."
                    if azure2020_supported
                    else "Source exists, but VM sizing cannot be joined unambiguously; not benchmarkable."
                    if azure2020.exists()
                    else "Not processed; source file missing."
                ),
                "missing_reason": azure2020_reason or None,
            },
            {
                "name": "google_borg",
                "kind": "real",
                "available": borg_available,
                "supported": False,
                "path": str(settings.data_dir / "borg") if borg_available else None,
                "description": "Google Borg cluster trace, when a compatible local trace is available.",
                "preprocessing_status": "Unsupported; no validated schema converter is implemented.",
                "missing_reason": (
                    "Borg files were found but no validated schema converter is implemented."
                    if borg_paths
                    else "No Google Borg trace files were found locally."
                ),
            },
            {
                "name": "synthetic",
                "kind": "synthetic",
                "available": True,
                "supported": True,
                "path": None,
                "description": "Deterministic synthetic workload derived by the existing benchmark harness.",
                "preprocessing_status": "Generated by deterministic simulation; not real dataset measurements.",
                "missing_reason": "Synthetic experiments are labeled separately and are not real dataset measurements.",
            },
        ]
        return {"datasets": datasets}

    def _load_telemetry(
        self,
        dataset_name: str,
        vm_count: int,
        simulation_steps: int,
        host_cpu_capacity: float | None,
        host_memory_capacity: float | None,
        candidate_vm_count: int | None = None,
    ) -> tuple[pd.DataFrame | None, dict[str, Any]]:
        expanded_cohort = {
            "azure_2019_expanded_cohort_a": (
                "cohort_a_representative",
                "cohort_a_representative.parquet",
                "azure-2019-10part-cohort-a-v1",
                "Cohort A (representative)",
            ),
            "azure_2019_expanded_cohort_b": (
                "cohort_b_high_cpu_bursty",
                "cohort_b_high_cpu_bursty.parquet",
                "azure-2019-10part-cohort-b-v1",
                "Cohort B (training-selected high-CPU/bursty)",
            ),
        }.get(dataset_name)
        if expanded_cohort is not None:
            manifest_key, filename, version, cohort_label = expanded_cohort
            expanded_dir = settings.base_dir / "data" / "processed" / "phase2" / "expanded_10part"
            path = expanded_dir / filename
            manifest_path = expanded_dir / "manifest.json"
            if not path.is_file() or not manifest_path.is_file():
                raise FileNotFoundError(
                    f"Validated Azure 2019 expanded cohort or manifest is missing: {path}"
                )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            validation = manifest.get("validation", {}).get("summary", {})
            partition_records = manifest.get("validation", {}).get("partitions", [])
            valid_manifest = len(partition_records) == 10 and all(
                (
                    validation.get("all_partitions_readable") is True,
                    validation.get("all_partitions_monotonic") is True,
                    validation.get("all_boundaries_continuous") is True,
                    validation.get("all_deltas_300s") is True,
                    validation.get("total_duplicate_ts_vm") == 0,
                    validation.get("vmtable_unmatched_vms") == 0,
                )
            )
            if not valid_manifest:
                raise ValueError("Azure 2019 expanded dataset validation manifest is invalid.")

            df = pd.read_parquet(path)
            required = {"vm_id", "step_index", "avg_cpu", "vm_vcpu", "vm_ram_gb"}
            missing = sorted(required.difference(df.columns))
            if missing:
                raise ValueError(f"Azure 2019 expanded cohort missing columns: {missing}")
            df = df.copy()
            df["vm_id"] = df["vm_id"].astype(str)
            numeric_columns = ("step_index", "avg_cpu", "vm_vcpu", "vm_ram_gb")
            for column in numeric_columns:
                df[column] = pd.to_numeric(df[column], errors="coerce")
            if df[list(numeric_columns)].isna().any().any():
                raise ValueError("Azure 2019 expanded cohort contains missing numeric values.")
            if (
                not df["avg_cpu"].between(0.0, 100.0).all()
                or not (df["vm_vcpu"] > 0.0).all()
                or not (df["vm_ram_gb"] > 0.0).all()
                or not np.equal(df["step_index"], np.floor(df["step_index"])).all()
            ):
                raise ValueError("Azure 2019 expanded cohort has invalid CPU, step, or VM sizing values.")
            if df.duplicated(["vm_id", "step_index"]).any():
                raise ValueError("Azure 2019 expanded cohort contains duplicate VM/time rows.")
            df["step_index"] = df["step_index"].astype("int64")

            cohort_manifest = manifest.get("cohorts", {}).get(manifest_key, {})
            expected_rows = cohort_manifest.get("stats", {}).get("rows")
            if expected_rows is not None and int(expected_rows) != len(df):
                raise ValueError("Azure 2019 expanded cohort row count does not match its manifest.")
            partitions = manifest.get("validation", {}).get("partitions", [])
            return df, {
                "name": f"Microsoft Azure 2019 {cohort_label}",
                "version": version,
                "kind": "real",
                "path": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                "source_partitions": [partition["filename"] for partition in partitions],
                "source_partition_sha256s": {
                    partition["filename"]: partition["sha256"]
                    for partition in partitions
                    if partition.get("sha256")
                },
                "raw_source_directory": manifest.get("raw_source_directory"),
                "cpu_telemetry_available": True,
                "vm_sizing_available": True,
                "preprocessing": (
                    "Read-only load of the locally validated first 10 of 195 Azure 2019 CPU "
                    "partitions (37.0833 hours/446 five-minute steps), with unmodified CPU "
                    "telemetry and vmtable-derived static VM sizing. Azure 2019 has no dynamic "
                    "RAM utilization series."
                ),
            }
        if dataset_name == "azure_2019_processed":
            processed = settings.base_dir / "data" / "processed"
            enriched_path = processed / "phase2" / "azure_2019_3part_dataset.parquet"
            basic_path = processed / "azure_2019_forecasting_dataset.parquet"
            path = enriched_path if enriched_path.exists() else basic_path
            if not path.exists():
                raise FileNotFoundError(f"Processed Azure 2019 dataset missing: {path}")
            df = pd.read_parquet(path)
            required = {"vm_id", "step_index", "avg_cpu"}
            missing = sorted(required.difference(df.columns))
            if missing:
                raise ValueError(f"Azure 2019 dataset missing columns: {missing}")
            df = df.copy()
            df["vm_id"] = df["vm_id"].astype(str)
            cpu = pd.to_numeric(df["avg_cpu"], errors="coerce")
            if cpu.isna().any() or not cpu.between(0.0, 100.0).all():
                raise ValueError("Azure 2019 avg_cpu contains missing or out-of-range values.")
            df["avg_cpu"] = cpu
            dataset_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            sizing_available = {"vm_vcpu", "vm_ram_gb"}.issubset(df.columns)
            return df, {
                "name": "Microsoft Azure 2019",
                "version": "azure-2019-3part-v1" if path == enriched_path else "cpu-only-v1",
                "kind": "real",
                "path": str(path),
                "sha256": dataset_hash,
                "preprocessing": (
                    "Read-only Parquet load of the locally validated three-partition Azure 2019 "
                    "CPU trace with vmtable-derived VM CPU/RAM sizing; raw avg_cpu values retained."
                    if sizing_available
                    else "Read-only Parquet load of Azure 2019 CPU telemetry; VM resource sizing is "
                    "absent, so the benchmark harness must use its documented synthetic VM shapes."
                ),
                "cpu_telemetry_available": True,
                "vm_sizing_available": sizing_available,
            }
        if dataset_name == "azure_2020_available":
            path = settings.dataset_dir / settings.dataset_files.azure_2020_sqlite
            if not path.exists():
                raise FileNotFoundError(f"Azure 2020 SQLite dataset missing: {path}")
            sample_size = max(1, int(candidate_vm_count or vm_count))
            record_chunks = list(stream_vm_records(
                path,
                chunk_size=sample_size,
                max_chunks=1,
                order_by="starttime",
            ))
            records = (
                pd.concat(record_chunks, ignore_index=True)
                if record_chunks
                else pd.DataFrame()
            )
            if records.empty:
                raise ValueError("Azure 2020 converter found no VM allocation rows.")

            vm_types = load_vm_types(path)
            size_counts = vm_types.groupby("vmTypeId")[["core", "memory"]].nunique()
            if (size_counts > 1).any().any():
                raise ValueError(
                    "Azure 2020 vmTypeId maps to multiple CPU/RAM shapes, and vm records "
                    "contain no machineId for a valid join."
                )
            vm_types = vm_types.drop_duplicates(subset=["vmTypeId"])
            records = records.merge(
                vm_types[["vmTypeId", "core", "memory"]],
                on="vmTypeId",
                how="left",
                validate="many_to_one",
            )
            if records[["core", "memory"]].isna().any().any():
                raise ValueError("Azure 2020 allocation rows reference missing VM type sizing.")
            ratios = records[["core", "memory"]]
            if not ratios.apply(lambda column: column.between(0.0, 1.0).all()).all():
                raise ValueError("Azure 2020 normalized CPU/RAM ratios must be within [0, 1].")
            if records["vmId"].duplicated().any():
                raise ValueError("Azure 2020 candidate allocation sample contains duplicate VM ids.")

            rows: list[dict[str, Any]] = []
            cpu_capacity = float(host_cpu_capacity or 56.0)
            memory_capacity = float(host_memory_capacity or 192.0)
            for _, record in records.iterrows():
                for step_index in range(max(1, int(simulation_steps))):
                    rows.append({
                        "vm_id": str(record["vmId"]),
                        "step_index": step_index + 3,
                        "avg_cpu": 100.0,
                        "vm_vcpu": float(record["core"] * cpu_capacity),
                        "vm_ram_gb": float(record["memory"] * memory_capacity),
                        "starttime": record["starttime"],
                        "endtime": record["endtime"],
                        "priority": record["priority"],
                    })
            df = pd.DataFrame(rows)
            return df, {
                "name": "Microsoft Azure 2020",
                "version": "packing-trace-static-allocation-bound-v2",
                "kind": "real",
                "path": str(path),
                "cpu_telemetry_available": False,
                "vm_sizing_available": True,
                "candidate_vm_count": int(records["vmId"].nunique()),
                "preprocessing": (
                    "Validated read-only SQLite vm/vmType conversion using the existing Azure 2020 "
                    "loaders. Normalized core/memory ratios are mapped to 56-core/192-GB R640 "
                    "requests. Because this trace has no CPU-utilization telemetry, the scenario "
                    "assumes 100% of each VM's requested CPU for every simulated step; VM arrival/"
                    "departure times are retained as provenance but not replayed by this static-cohort "
                    "benchmark. Results are allocation-bound simulation estimates, not measured CPU data."
                ),
            }
        if dataset_name == "google_borg":
            borg_paths: list[Path] = []
            for borg_dir in (settings.data_dir / "borg", settings.dataset_dir / "borg"):
                if borg_dir.exists():
                    borg_paths.extend(path for path in borg_dir.rglob("*") if path.is_file())
            if not borg_paths:
                raise FileNotFoundError("No compatible Google Borg trace files were found locally.")
            raise ValueError(
                "Google Borg trace files were found, but no validated Borg schema converter "
                "is implemented. No workload data was fabricated."
            )
        return None, {
            "name": "Synthetic benchmark workload",
            "version": "seeded-synthetic-v1",
            "kind": "synthetic",
            "path": None,
            "cpu_telemetry_available": False,
            "vm_sizing_available": True,
            "preprocessing": (
                "Workload generated deterministically for each run seed; not real dataset "
                "measurements or telemetry."
            ),
        }

    @staticmethod
    def _synthetic_telemetry(
        request: ExperimentRunRequest,
        random_seed: int,
    ) -> pd.DataFrame:
        rng = np.random.default_rng(random_seed)
        steps = request.simulation_steps + 4
        rows: list[dict[str, Any]] = []
        for vm_index in range(request.vm_count):
            vm_id = f"synthetic-vm-{vm_index:04d}"
            vcpu = float(rng.choice([1, 2, 4, 8]))
            ram_gb = float(rng.choice([2, 4, 8, 16, 32]))
            baseline = float(rng.uniform(0.08, 0.35))
            amplitude = float(rng.uniform(0.02, 0.12))
            phase = float(rng.uniform(0.0, 2.0 * np.pi))
            noise = rng.normal(0.0, 0.025, size=steps)
            for step_index in range(steps):
                utilization = baseline + amplitude * np.sin(step_index * 0.45 + phase) + noise[step_index]
                if rng.random() < 0.025:
                    utilization += float(rng.uniform(0.15, 0.45))
                rows.append({
                    "vm_id": vm_id,
                    "step_index": step_index,
                    "avg_cpu": float(np.clip(utilization * 100.0, 0.0, 100.0)),
                    "vm_vcpu": vcpu,
                    "vm_ram_gb": ram_gb,
                })
        return pd.DataFrame(rows)

    @staticmethod
    def _telemetry_sha256(telemetry: pd.DataFrame) -> str:
        if not {"vm_id", "step_index"}.issubset(telemetry.columns):
            raise ValueError("Workload fingerprint requires vm_id and step_index columns.")
        ordered = telemetry.copy()
        ordered["vm_id"] = ordered["vm_id"].astype(str)
        ordered = ordered.sort_values(
            ["vm_id", "step_index"],
            kind="mergesort",
        ).reindex(sorted(ordered.columns), axis=1)
        serialized = ordered.to_csv(
            index=False,
            float_format="%.17g",
            lineterminator="\n",
        )
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    @staticmethod
    def _manual_telemetry(request: ExperimentRunRequest) -> tuple[pd.DataFrame, dict[str, Any]] | None:
        if not request.manual_vms:
            return None

        steps = request.simulation_steps + 4
        rows: list[dict[str, Any]] = []
        for vm in request.manual_vms:
            history = vm.historical_cpu_pct
            for step_index in range(steps):
                history_index = min(step_index, len(history) - 1) if history else -1
                cpu_pct = history[history_index] if history_index >= 0 else vm.current_cpu_pct
                rows.append({
                    "vm_id": vm.vm_id,
                    "step_index": step_index,
                    "avg_cpu": float(cpu_pct),
                    "vm_vcpu": float(vm.vcpu),
                    "vm_ram_gb": float(vm.ram_gb),
                })
        return pd.DataFrame(rows), {
            "name": "User-supplied manual workload",
            "version": "manual-snapshot-v1",
            "kind": "synthetic",
            "path": None,
            "preprocessing": (
                "Workload shapes and CPU history supplied by the user. Existing observation "
                "is held constant after the final supplied history value; this is a scenario "
                "projection, not measured future telemetry."
            ),
        }

    @staticmethod
    def _algorithm_instances(request: ExperimentRunRequest) -> list[Any]:
        selected = set(request.algorithms)
        instances: list[Any] = []
        if "StaticAllocation" in selected:
            instances.append(StaticAllocationOptimizer())
        if "First Fit Decreasing (FFD)" in selected:
            instances.append(FFDOptimizer())
        if "Best Fit Decreasing (BFD)" in selected:
            instances.append(BFDOptimizer())
        if "Threshold-Based Consolidation" in selected:
            instances.append(ThresholdConsolidationOptimizer(upper_threshold=0.80, lower_threshold=0.20))
        if "Predictive Energy-Aware (Original)" in selected:
            instances.append(PredictiveEnergyAwareOptimizer(
                sla_target_headroom=request.sla_target_headroom,
                migration_penalty_factor=1.25,
                display_name="Predictive Energy-Aware (Original)",
            ))
        if "Predictive Energy-Aware (Proposed)" in selected:
            instances.append(PredictiveEnergyAwareOptimizer(
                sla_target_headroom=request.sla_target_headroom,
                migration_penalty_factor=request.migration_penalty_factor,
                display_name="Predictive Energy-Aware (Proposed)",
            ))
        if "Predictive Energy-Aware (Legacy)" in selected:
            instances.append(PredictiveEnergyAwareOptimizer(
                sla_target_headroom=request.sla_target_headroom,
                migration_penalty_factor=1.25,
                fallback_uncertainty_multiplier=1.20,
                display_name="Predictive Energy-Aware (Legacy)",
            ))
        return instances

    def _insights(
        self,
        algorithms: dict[str, Any],
        *,
        fallback_used: bool = True,
        migration_penalty_factor: float = 2.5,
    ) -> list[str]:
        if not algorithms:
            return ["No completed algorithm metrics were available."]
        completed = [
            (name, row)
            for name, row in algorithms.items()
            if isinstance(row, dict)
        ]
        if not completed:
            return ["No completed algorithm metrics were available."]
        methods_with_sla_data = [
            (name, row)
            for name, row in completed
            if isinstance(row.get("sla_violation_count"), (int, float))
        ]
        feasible = [
            (name, row)
            for name, row in methods_with_sla_data
            if float(row.get("sla_violation_count", float("inf"))) == 0.0
        ]
        ranking_pool = feasible or completed
        if feasible:
            ranking_label = "among zero-SLA methods"
        elif methods_with_sla_data:
            ranking_label = "across completed methods (none met zero-SLA feasibility)"
        else:
            ranking_label = "across completed methods (SLA feasibility unavailable)"
        lowest_name, lowest = min(
            ranking_pool,
            key=lambda item: float(item[1].get("total_energy_kwh", float("inf"))),
        )
        lowest_energy = float(lowest.get("total_energy_kwh", float("inf")))
        lowest_energy_algorithms = sorted(
            name
            for name, row in ranking_pool
            if abs(float(row.get("total_energy_kwh", float("inf"))) - lowest_energy) <= 1e-9
        )
        proposed = algorithms.get("Predictive Energy-Aware (Proposed)")
        original = algorithms.get("Predictive Energy-Aware (Original)")
        legacy = algorithms.get("Predictive Energy-Aware (Legacy)")
        insights: list[str] = []
        if not feasible and methods_with_sla_data:
            insights.append(
                "Warning: no completed method met the zero-SLA constraint; energy rankings "
                "are not acceptable as optimization outcomes."
            )
        elif not methods_with_sla_data:
            insights.append(
                "Warning: SLA metrics were unavailable; zero-SLA feasibility and an acceptable "
                "energy winner cannot be established."
            )
        if len(lowest_energy_algorithms) > 1:
            insights.append(
                f"Lowest mean energy {ranking_label} was tied between "
                f"{', '.join(lowest_energy_algorithms)} "
                f"at {lowest_energy:.4f} kWh."
            )
        else:
            insights.append(
                f"Lowest mean energy {ranking_label}: "
                f"{lowest.get('algorithm_name', lowest.get('name', lowest_name))} "
                f"at {lowest_energy:.4f} kWh."
            )
        if proposed and original:
            original_energy = float(original.get("total_energy_kwh", 0.0))
            proposed_energy = float(proposed.get("total_energy_kwh", 0.0))
            if original_energy > 0.0:
                energy_change_pct = (original_energy - proposed_energy) / original_energy * 100.0
                if energy_change_pct > 0:
                    insights.append(
                        f"Optimized Proposed used {energy_change_pct:.2f}% less mean energy "
                        "than Original Proposed."
                    )
                elif energy_change_pct < 0:
                    insights.append(
                        f"Warning: Optimized Proposed used {abs(energy_change_pct):.2f}% more "
                        "mean energy than Original Proposed."
                    )
                else:
                    insights.append("Optimized Proposed and Original Proposed tied on mean energy.")
            original_migrations = float(original.get("migration_count", 0.0))
            proposed_migrations = float(proposed.get("migration_count", 0.0))
            if original_migrations > 0.0:
                migration_reduction_pct = (
                    (original_migrations - proposed_migrations) / original_migrations * 100.0
                )
                if migration_reduction_pct < 0:
                    insights.append(
                        f"Optimized Proposed increased mean migrations by "
                        f"{abs(migration_reduction_pct):.2f}% relative to Original Proposed."
                    )
                else:
                    insights.append(
                        f"Optimized Proposed reduced mean migrations by "
                        f"{migration_reduction_pct:.2f}% relative to Original Proposed."
                    )
            original_sla = float(original.get("sla_violation_count", 0.0))
            proposed_sla = float(proposed.get("sla_violation_count", 0.0))
            if proposed_sla > original_sla:
                insights.append(
                    "Warning: Optimized Proposed increased measured SLA violations; "
                    "energy comparisons should not be treated as acceptable without resolving them."
                )
        if proposed and legacy:
            proposed_energy = float(proposed.get("total_energy_kwh", 0.0))
            legacy_energy = float(legacy.get("total_energy_kwh", 0.0))
            energy_difference = proposed_energy - legacy_energy
            if abs(energy_difference) <= 1e-9:
                energy_comparison = f"mean energy matched at {proposed_energy:.4f} kWh"
            elif energy_difference < 0:
                energy_comparison = f"used {abs(energy_difference):.4f} kWh less mean energy"
            else:
                energy_comparison = f"used {energy_difference:.4f} kWh more mean energy"
            fallback_context = (
                f"The run used observed-utilization fallback, so both the "
                f"{migration_penalty_factor:.2f} vs 1.25 migration "
                "gate and the 1.10 vs 1.20 fallback uncertainty multiplier can affect decisions."
                if fallback_used
                else f"Measured model forecasts were used, so fallback uncertainty multipliers did "
                f"not affect this run; the variants differ in their "
                f"{migration_penalty_factor:.2f} vs 1.25 migration gate."
            )
            insights.append(
                "Proposed AI vs Legacy: "
                f"{energy_comparison}; SLA events "
                f"{int(proposed.get('sla_violation_count', 0))} vs "
                f"{int(legacy.get('sla_violation_count', 0))}; migrations "
                f"{int(proposed.get('migration_count', 0))} vs "
                f"{int(legacy.get('migration_count', 0))}. {fallback_context}"
            )
        if proposed:
            active = float(proposed.get("active_hosts_mean", 0.0))
            migrations = int(proposed.get("migration_count", 0))
            insights.append(
                f"The proposed model retained a mean of {active:.2f} active hosts and performed "
                f"{migrations} migrations."
            )
            proposed_sla_violations = float(proposed.get("sla_violation_count", 0.0))
            if proposed_sla_violations > 0.0:
                insights.append(
                    f"Warning: Proposed AI recorded {proposed_sla_violations:.2f} mean SLA events; "
                    "its energy result is infeasible under the zero-SLA objective."
                )
            comparisons = [
                (name, row)
                for name, row in ranking_pool
                if name != "Predictive Energy-Aware (Proposed)"
            ] if proposed_sla_violations == 0.0 else []
            if comparisons:
                lowest_other_name, lowest_other = min(
                    comparisons,
                    key=lambda item: float(item[1].get("total_energy_kwh", float("inf"))),
                )
                proposed_energy = float(proposed.get("total_energy_kwh", 0.0))
                other_energy = float(lowest_other.get("total_energy_kwh", 0.0))
                if proposed_energy > other_energy:
                    insights.append(
                        f"The proposed model's mean energy exceeded {lowest_other_name} by "
                        f"{proposed_energy - other_energy:.4f} kWh across completed runs."
                    )
                elif proposed_energy < other_energy:
                    insights.append(
                        f"The proposed model used {other_energy - proposed_energy:.4f} kWh less "
                        f"mean energy than {lowest_other_name} across completed runs."
                    )
                if int(proposed.get("sla_violation_count", 0)) > 0:
                    insights.append(
                        "The proposed model had measured SLA violations; review its headroom and workload conditions."
                    )
                if int(proposed.get("migration_count", 0)) > int(lowest_other.get("migration_count", 0)):
                    insights.append(
                        f"The proposed model performed more migrations than {lowest_other_name}; "
                        "migration overhead should be reviewed alongside energy."
                    )
        return insights

    @staticmethod
    def _aggregate_run_results(
        run_results: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if not run_results:
            return {}, {}

        algorithm_names = sorted({
            name
            for run in run_results
            for name in run["algorithms"].keys()
        })
        aggregate: dict[str, Any] = {}
        statistics_out: dict[str, Any] = {}

        for name in algorithm_names:
            metric_rows = [
                run["algorithms"][name]
                for run in run_results
                if name in run["algorithms"]
            ]
            if not metric_rows:
                continue

            aggregate_row: dict[str, Any] = dict(metric_rows[0])
            decision_reason_counts: dict[str, int] = {}
            metadata_numeric_values: dict[str, list[float]] = {}
            for row in metric_rows:
                row_metadata = row.get("metadata")
                if not isinstance(row_metadata, dict):
                    continue
                for key, value in row_metadata.items():
                    if (
                        isinstance(value, (int, float))
                        and not isinstance(value, bool)
                    ):
                        metadata_numeric_values.setdefault(key, []).append(float(value))
                reason_counts = row_metadata.get("decision_reason_counts", {})
                if not isinstance(reason_counts, dict):
                    continue
                for reason, count in reason_counts.items():
                    if isinstance(count, int) and not isinstance(count, bool):
                        decision_reason_counts[reason] = (
                            decision_reason_counts.get(reason, 0) + count
                        )
            row_metadata = aggregate_row.get("metadata")
            aggregate_row["metadata"] = {
                **(row_metadata if isinstance(row_metadata, dict) else {}),
                "decision_reason_counts": decision_reason_counts,
                "runs_aggregated": len(metric_rows),
                **{
                    key: float(statistics.fmean(values))
                    for key, values in metadata_numeric_values.items()
                },
            }
            detail: dict[str, Any] = {}
            metric_keys = sorted({
                key
                for row in metric_rows
                for key, value in row.items()
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            })
            for key in metric_keys:
                values = [
                    float(row[key])
                    for row in metric_rows
                    if isinstance(row.get(key), (int, float))
                    and not isinstance(row.get(key), bool)
                ]
                if not values:
                    continue
                mean = float(statistics.fmean(values))
                stdev = float(statistics.stdev(values)) if len(values) > 1 else 0.0
                aggregate_row[key] = mean
                detail[key] = {
                    "mean": mean,
                    "std": stdev,
                    "min": float(min(values)),
                    "max": float(max(values)),
                }

            aggregate_row["algorithm_name"] = name
            aggregate[name] = aggregate_row
            statistics_out[name] = detail

        return aggregate, statistics_out

    def run(self, request: ExperimentRunRequest) -> ExperimentRunResponse:
        experiment_id = str(uuid4())
        started_at = self._utc_now()
        limitations: list[str] = []
        try:
            if request.dataset_name == "azure_2020_available":
                availability = next(
                    item
                    for item in self.list_datasets()["datasets"]
                    if item["name"] == request.dataset_name
                )
                if not availability["supported"]:
                    raise ValueError(
                        f"Azure 2020 is present but unsupported: {availability['missing_reason']}"
                    )
            candidate_vm_count = (
                max(request.vm_count, request.vm_count * 5)
                if request.dataset_name == "azure_2020_available"
                else request.vm_count
            )
            telemetry, dataset = self._load_telemetry(
                request.dataset_name,
                request.vm_count,
                request.simulation_steps,
                request.host_cpu_capacity,
                request.host_memory_capacity,
                candidate_vm_count=candidate_vm_count,
            )
            manual_workload = self._manual_telemetry(request)
            if manual_workload is not None:
                telemetry, dataset = manual_workload
            if request.dataset_name == "synthetic":
                limitations.append("Synthetic workload result; not a real dataset measurement.")
            if request.dataset_name == "azure_2020_available":
                limitations.append(
                    "Azure 2020 is an allocation-bound scenario: CPU demand is assumed equal "
                    "to requested CPU; VM lifecycle events and CPU telemetry are not replayed."
                )
            if not dataset.get("vm_sizing_available", False):
                limitations.append(
                    "Azure 2019 source has no VM sizing metadata; benchmark VM shapes are synthetic."
                )
            run_results: list[dict[str, Any]] = []
            aggregate: dict[str, Any] = {}
            timeseries: dict[str, Any] = {}
            metadata: dict[str, Any] = {}
            for seed_index in range(request.runs):
                seed = request.random_seed + seed_index
                run_telemetry = telemetry
                if manual_workload is None and request.dataset_name == "synthetic":
                    run_telemetry = self._synthetic_telemetry(request, seed)
                harness = OptimizationBenchmarkHarness(
                    cluster_size=request.cluster_size,
                    vm_count=request.vm_count,
                    simulation_steps=request.simulation_steps,
                    random_seed=seed,
                    evaluation_split=request.evaluation_split,
                    time_step_seconds=request.time_step_seconds,
                    workload_regime=request.workload_regime,
                    telemetry_df=run_telemetry,
                    host_cpu_capacity=request.host_cpu_capacity,
                    host_memory_capacity=request.host_memory_capacity,
                    disable_forecaster=request.manual_vms is not None
                    or request.dataset_name in {"azure_2020_available", "synthetic"},
                    sample_vms_randomly=True,
                    sla_target_headroom=request.sla_target_headroom,
                    save_summary=False,
                )
                result = harness.run_benchmark(
                    algorithms=self._algorithm_instances(request),
                    extra_metadata={
                        "experiment_id": experiment_id,
                        "dataset": dataset,
                        "run_seed": seed,
                        "provenance": "Measured local simulation; no published reference values mixed into ranking.",
                    },
                )
                metadata = result["metadata"]
                aggregate = result["algorithms"]
                run_results.append({
                    "seed": seed,
                    "algorithms": aggregate,
                    "step_timeseries": result["step_timeseries"],
                    "prediction_accuracy": (
                        result["metadata"]["prediction_accuracy"]
                        if dataset.get("cpu_telemetry_available", False)
                        else {
                            "status": "not_applicable",
                            "reason": "The dataset supplies no measured CPU-utilization telemetry.",
                        }
                    ),
                    "vm_sample_sha256": result["metadata"]["selected_vm_sample_sha256"],
                    "input_telemetry_sha256": self._telemetry_sha256(run_telemetry),
                })

            aggregate, aggregate_statistics = self._aggregate_run_results(run_results)
            for algorithm_name, metrics in aggregate.items():
                stats = aggregate_statistics[algorithm_name]
                metric_values = [
                    float(run["algorithms"][algorithm_name]["energy_reduction_pct"])
                    for run in run_results
                    if algorithm_name in run["algorithms"]
                    and "energy_reduction_pct" in run["algorithms"][algorithm_name]
                ]
                if metric_values:
                    stats["energy_reduction_pct"] = {
                        "mean": statistics.fmean(metric_values),
                        "std": statistics.stdev(metric_values) if len(metric_values) > 1 else 0.0,
                        "min": min(metric_values),
                        "max": max(metric_values),
                    }
                if metric_values:
                    metrics["energy_reduction_pct"] = statistics.fmean(metric_values)

            if run_results:
                # Timeseries are retained by seed to avoid presenting one run as the aggregate.
                timeseries = {
                    str(run["seed"]): run["step_timeseries"]
                    for run in run_results
                }
            if dataset.get("cpu_telemetry_available", False):
                forecast_runs = [
                    run["prediction_accuracy"]
                    for run in run_results
                    if run["prediction_accuracy"].get("status") == "measured"
                ]
                if forecast_runs:
                    metric_names = (
                        "p50_mae_percentage_points",
                        "p90_empirical_coverage",
                    )
                    metadata["prediction_accuracy"] = {
                        "status": "measured",
                        "source": forecast_runs[0]["source"],
                        "runs": len(forecast_runs),
                        **{
                            metric: {
                                "mean": statistics.fmean(float(run[metric]) for run in forecast_runs),
                                "std": (
                                    statistics.stdev(float(run[metric]) for run in forecast_runs)
                                    if len(forecast_runs) > 1
                                    else 0.0
                                ),
                                "min": min(float(run[metric]) for run in forecast_runs),
                                "max": max(float(run[metric]) for run in forecast_runs),
                            }
                            for metric in metric_names
                        },
                    }
                else:
                    metadata["prediction_accuracy"] = {
                        "status": "unavailable",
                        "reason": "No valid model forecasts were produced for the sampled test rows.",
                    }
            else:
                metadata["prediction_accuracy"] = {
                    "status": "not_applicable",
                    "reason": "The dataset supplies no measured CPU-utilization telemetry.",
                }
            metadata["random_seeds"] = [run["seed"] for run in run_results]
            metadata["objective"] = {
                "sla_constraint": (
                    "Primary feasibility condition: zero CPU and RAM host-step oversubscription."
                ),
                "selection_order": [
                    "sla_violation_count",
                    "total_energy_kwh",
                    "migration_count",
                    "transition_count",
                    "active_hosts_mean",
                    "total_execution_time_ms",
                ],
                "scalarized_fitness_usage": (
                    "Shown for continuity with existing reports; not used as the primary "
                    "winner-selection criterion."
                ),
                "optimizer_energy_gate": (
                    f"Projected energy savings must exceed {request.migration_penalty_factor:.2f} "
                    "times modeled migration and host-transition energy for Proposed. The default "
                    "factor 2.5 was selected on 10-part Azure 2019 validation cohorts, seeds 42-46."
                ),
                "result_units": "Simulation estimates, not real data-center measurements.",
            }
            response = ExperimentRunResponse(
                experiment_id=experiment_id,
                status="completed",
                started_at=started_at,
                completed_at=self._utc_now(),
                dataset=dataset,
                configuration={
                    "dataset_version_requested": request.dataset_version,
                    "scenario_label": request.scenario_label,
                    "cluster_size": request.cluster_size,
                    "vm_count": request.vm_count,
                    "simulation_steps": request.simulation_steps,
                    "time_step_seconds": request.time_step_seconds,
                    "host_cpu_capacity": request.host_cpu_capacity,
                    "host_memory_capacity": request.host_memory_capacity,
                    "sla_target_headroom": request.sla_target_headroom,
                    "workload_regime": request.workload_regime,
                    "migration_penalty_factor": request.migration_penalty_factor,
                    "random_seed": request.random_seed,
                    "runs": len(run_results),
                    "sample_vms_randomly": True,
                    "evaluation_split": request.evaluation_split,
                    "algorithms": request.algorithms,
                    "manual_vms": [
                        vm.model_dump(mode="json") for vm in request.manual_vms
                    ]
                    if request.manual_vms
                    else None,
                    "optimized_migration_penalty_factor": request.migration_penalty_factor,
                },
                algorithms=aggregate,
                aggregate_statistics=aggregate_statistics,
                step_timeseries=timeseries,
                metadata=metadata,
                run_results=run_results,
                insights=self._insights(
                    aggregate,
                    fallback_used=metadata["prediction_accuracy"]["status"] != "measured",
                    migration_penalty_factor=request.migration_penalty_factor,
                ),
                limitations=limitations,
            )
        except Exception as exc:
            logger.exception("Experiment %s failed", experiment_id)
            response = ExperimentRunResponse(
                experiment_id=experiment_id,
                status="failed",
                started_at=started_at,
                completed_at=self._utc_now(),
                dataset={"name": request.dataset_name, "kind": "unavailable"},
                configuration=request.model_dump(),
                algorithms={},
                step_timeseries={},
                metadata={"error": str(exc)},
                run_results=[],
                insights=[],
                limitations=[str(exc)],
            )

        path = self.history_dir / f"{experiment_id}.json"
        path.write_text(json.dumps(response.model_dump(), indent=2), encoding="utf-8")
        return response

    def get(self, experiment_id: str) -> ExperimentRunResponse:
        try:
            parsed_id = UUID(str(experiment_id))
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError("Experiment ID must be a UUID.") from exc

        history_root = self.history_dir.resolve()
        path = (history_root / f"{parsed_id}.json").resolve()
        if path.parent != history_root:
            raise ValueError("Experiment ID resolves outside the history directory.")
        if not path.exists():
            raise FileNotFoundError(f"Experiment not found: {experiment_id}")
        return ExperimentRunResponse.model_validate_json(path.read_text(encoding="utf-8"))

    def history(self) -> ExperimentHistoryResponse:
        summaries = []
        for path in sorted(self.history_dir.glob("*.json"), reverse=True):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    raise TypeError("record must be a JSON object")
                dataset = data.get("dataset", {})
                configuration = data.get("configuration", {})
                algorithms = data.get("algorithms", {})
                if not isinstance(dataset, dict) or not isinstance(configuration, dict):
                    raise TypeError("dataset and configuration must be JSON objects")
                if not isinstance(algorithms, dict):
                    raise TypeError("algorithms must be a JSON object")
                summaries.append(ExperimentSummary(
                    experiment_id=data["experiment_id"],
                    status=data["status"],
                    dataset_name=dataset.get("name", "Unavailable"),
                    dataset_version=dataset.get("version", "unknown"),
                    scenario_label=configuration.get("scenario_label"),
                    started_at=data["started_at"],
                    completed_at=data["completed_at"],
                    algorithm_count=len(algorithms),
                    seed=configuration.get("random_seed", 0),
                ))
            except (json.JSONDecodeError, KeyError, TypeError, ValidationError) as exc:
                logger.warning(
                    "Skipping malformed experiment history record %s: %s",
                    path.name,
                    exc,
                )
                continue
        summaries.sort(key=lambda summary: summary.started_at, reverse=True)
        return ExperimentHistoryResponse(experiments=summaries)

    def report(self, experiment_id: str) -> dict[str, Any]:
        experiment = self.get(experiment_id)
        return {
            "objective": "Compare measured energy efficiency and workload reliability across benchmark algorithms.",
            "experiment": experiment.model_dump(),
            "methodology": {
                "energy_model": "SPECpower empirical/linear active-load interpolation with modeled standby and transition assumptions.",
                "fairness": "All algorithms use independent copies of the same VM population, host configuration, workload trace and simulation duration.",
                "comparison_scope": "Measured local simulation results only; published references are separate and not ranked.",
            },
            "charts": {
                "mean_energy_kwh": {
                    name: float(row.get("total_energy_kwh", 0.0))
                    for name, row in experiment.algorithms.items()
                }
            },
            "interpretation": experiment.insights,
            "limitations": experiment.limitations,
            "references": self.research_baselines(),
        }

    @staticmethod
    def research_baselines() -> dict[str, Any]:
        baselines = [
            {
                "name": "Static Allocation",
                "baseline_type": "traditional",
                "method": "Preserves placement and does not consolidate or power down hosts.",
                "provenance": "Independently implemented local baseline.",
                "dataset": "Same selected workload and infrastructure as this experiment.",
                "locally_reproduced": True,
                "comparability": "Directly comparable within this project.",
            },
            {
                "name": "First Fit Decreasing",
                "baseline_type": "traditional",
                "method": "Descending VM demand with first-feasible host placement.",
                "provenance": "Independently implemented local bin-packing baseline.",
                "dataset": "Same selected workload and infrastructure as this experiment.",
                "locally_reproduced": True,
                "comparability": "Directly comparable within this project.",
            },
            {
                "name": "Best Fit Decreasing",
                "baseline_type": "traditional",
                "method": "Descending VM demand with tightest-feasible host placement.",
                "provenance": "Independently implemented local bin-packing baseline.",
                "dataset": "Same selected workload and infrastructure as this experiment.",
                "locally_reproduced": True,
                "comparability": "Directly comparable within this project.",
            },
            {
                "name": "Threshold-Based Consolidation",
                "baseline_type": "traditional",
                "method": "Upper/lower utilization thresholds with migration and standby transitions.",
                "provenance": "Locally implemented classical threshold heuristic; citation metadata must be linked separately before calling it a paper reproduction.",
                "dataset": "Same selected workload and infrastructure as this experiment.",
                "locally_reproduced": True,
                "comparability": "Directly comparable as an independently implemented baseline.",
            },
            {
                "name": "Beloglazov-Buyya Energy-Aware Consolidation",
                "title": (
                    "Energy-aware resource allocation heuristics for efficient management "
                    "of data centers for Cloud computing"
                ),
                "baseline_type": "published-reference",
                "method": "VM consolidation using host overutilization detection and VM migration.",
                "provenance": "Published-paper reference only. The local threshold heuristic is not an exact reproduction of the paper method.",
                "dataset": "PlanetLab workload traces and simulated workloads as described in the paper.",
                "locally_reproduced": False,
                "comparability": "Not directly ranked against local Azure/Synthetic runs.",
                "authors": "Anton Beloglazov, Jemal Abawajy, and Rajkumar Buyya",
                "year": 2012,
                "doi": "10.1016/j.future.2011.04.017",
                "publication_url": "https://doi.org/10.1016/j.future.2011.04.017",
                "implementation_available": False,
                "metrics": ["Energy consumption", "SLA violation", "VM migrations"],
            },
            {
                "name": "Cloud Computing Research Challenges Survey",
                "title": "Cloud computing: state-of-the-art and research challenges",
                "baseline_type": "published-reference",
                "method": "Survey of cloud architecture, implementation approaches, and research challenges; not an optimization algorithm.",
                "provenance": "Literature context only; no local reproduction or direct numerical comparison.",
                "dataset": "Not applicable; survey paper.",
                "locally_reproduced": False,
                "comparability": "Not an algorithm and excluded from numerical rankings.",
                "authors": "Qi Zhang, Lu Cheng, and Raouf Boutaba",
                "year": 2010,
                "doi": "10.1007/s13174-010-0007-6",
                "publication_url": "https://doi.org/10.1007/s13174-010-0007-6",
                "implementation_available": False,
                "metrics": [],
            },
        ]
        return {"baselines": baselines}
