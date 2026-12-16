"""Unified AI-Based Physical Server Consolidation Engine.

Connects infrastructure specification (SPECpower hardware profiles),
workload ingestion (manual VM inputs or chunked Azure 2019 traces),
AI forecasting (XGBoost & QuantileXGBoost with zero fabrication),
and VM consolidation simulation onto minimum active servers while
switching empty hosts OFF (0.0 W).
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from backend.app.core.config import settings
from backend.app.core.exceptions import (
    CapacityExceededError,
    ConfigurationError,
    DatasetCorruptionError,
    DatasetNotFoundError,
    InvariantViolationError,
)
from ml.data.azure_2019_loader import stream_cpu_readings
from ml.data.azure_2020_loader import load_vm_types
from ml.data.specpower_loader import ServerPowerProfile, load_all_specpower_profiles
from ml.forecasting.data import DEFAULT_FEATURE_COLS, PHASE2_FEATURE_COLS
from ml.forecasting.models import BaseForecaster
from ml.preprocessing.azure_2019_features import extract_azure_2019_features
from optimization.models import HostTransitionAction, MigrationAction, OptimizationPlan
from simulation.core import DataCenterSimulator
from simulation.energy.power_models import HostPowerState, calculate_host_power
from simulation.models.cluster import DataCenterCluster
from simulation.models.vm import VirtualMachine

logger = logging.getLogger(__name__)

MIN_HISTORY_READINGS_REQUIRED = 7
SUPPORTED_HORIZONS = (1, 3, 6)


@dataclass
class VMWorkloadSpec:
    """Specification and workload telemetry for one incoming VM."""

    vm_id: str
    vcpu: float
    ram_gb: float
    current_cpu_pct: float = 25.0
    current_mem_pct: float = 50.0
    historical_cpu_pct: list[float] = field(default_factory=list)


@dataclass
class ConsolidationConfig:
    """Complete request specification for a single consolidation run."""

    num_servers: int = 8
    cpu_cores_per_server: float = 56.0
    ram_gb_per_server: float = 256.0
    specpower_profile_id: str | None = None
    p_idle_watts: float | None = None
    p_max_watts: float | None = None

    workload_mode: Literal["manual", "azure_2019"] = "manual"
    vms: list[VMWorkloadSpec] = field(default_factory=list)
    azure_partition_file: str | None = None
    azure_vm_count: int = 12

    horizon_steps: int = 1
    simulation_steps: int = 12
    time_step_seconds: int = 300

    max_cpu_utilization: float = 0.85
    max_memory_utilization: float = 0.90
    p90_safety_margin_pct: float = 10.0
    sla_max_violation_pct: float = 1.0
    allow_migration: bool = True
    max_migrations_per_step: int = 20
    shutdown_empty_servers: bool = True


def _profile_identifier(profile: ServerPowerProfile) -> str:
    return f"{profile.vendor} | {profile.system_name} | {profile.total_cores}c"


def _rescale_power_profile(
    base: ServerPowerProfile,
    custom_idle: float | None,
    custom_max: float | None,
) -> tuple[ServerPowerProfile, bool]:
    """Return untouched profile unless user supplied modified idle/max overrides."""
    base_idle = float(base.active_idle_watts)
    base_max = float(base.load_watts[100])
    target_idle = float(custom_idle) if custom_idle is not None else base_idle
    target_max = float(custom_max) if custom_max is not None else base_max

    if target_idle < 0.0 or target_max < target_idle:
        raise ConfigurationError(
            f"Invalid server power limits: idle ({target_idle}W) must be in [0, max ({target_max}W)]."
        )

    if abs(target_idle - base_idle) < 1e-6 and abs(target_max - base_max) < 1e-6:
        return base, False

    base_span = max(1e-6, base_max - base_idle)
    target_span = target_max - target_idle
    scaled_load_watts = {
        pct: round(target_idle + ((watts - base_idle) / base_span) * target_span, 3)
        for pct, watts in base.load_watts.items()
    }
    scaled_load_watts[100] = round(target_max, 3)

    custom_profile = ServerPowerProfile(
        vendor=f"{base.vendor} (Custom)",
        system_name=base.system_name,
        benchmark_result=base.benchmark_result,
        processor_name=base.processor_name,
        processor_mhz=base.processor_mhz,
        total_cores=base.total_cores,
        total_chips=base.total_chips,
        threads_per_core=base.threads_per_core,
        active_idle_watts=round(target_idle, 3),
        load_watts=scaled_load_watts,
        ssj_ops=base.ssj_ops,
    )
    return custom_profile, True


class ConsolidationEngine:
    """End-to-end orchestrator for AI workload forecasting & server consolidation."""

    def __init__(self) -> None:
        self._specpower_cache: list[ServerPowerProfile] | None = None
        self._forecaster_cache: dict[tuple[str, int], Any] = {}
        self._azure_series_cache: dict[str, pd.DataFrame] = {}

    # ------------------------------------------------------------------
    # Hardware Catalog & Dataset Discovery
    # ------------------------------------------------------------------

    def get_all_profiles(self) -> list[ServerPowerProfile]:
        """Load and cache empirical SPECpower hardware profiles."""
        if self._specpower_cache is None:
            csv_path = settings.get_dataset_file("specpower_results")
            profiles = load_all_specpower_profiles(csv_path)
            if not profiles:
                raise DatasetNotFoundError(f"No valid SPECpower profiles found in '{csv_path}'.")
            # Deduplicate by profile identifier keeping first occurrence
            seen: set[str] = set()
            unique: list[ServerPowerProfile] = []
            for p in profiles:
                pid = _profile_identifier(p)
                if pid not in seen:
                    seen.add(pid)
                    unique.append(p)
            self._specpower_cache = unique
        return self._specpower_cache

    def list_specpower_catalog(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return curated SPECpower profiles with PowerEdge R640 first as default."""
        profiles = self.get_all_profiles()

        default_r640: list[ServerPowerProfile] = []
        others: list[ServerPowerProfile] = []
        for p in profiles:
            if "Dell" in p.vendor and "R640" in p.system_name and not default_r640:
                default_r640.append(p)
            else:
                others.append(p)

        # Pick diverse core counts across remaining profiles
        others.sort(key=lambda p: (p.total_cores, p.active_idle_watts))
        if len(others) > max(0, limit - len(default_r640)):
            step = max(1, len(others) // max(1, limit - len(default_r640)))
            selected_others = others[::step][: max(0, limit - len(default_r640))]
        else:
            selected_others = others

        curated = default_r640 + selected_others
        return [self._serialize_profile(p, is_default=(idx == 0)) for idx, p in enumerate(curated)]

    @staticmethod
    def _serialize_profile(p: ServerPowerProfile, is_default: bool = False) -> dict[str, Any]:
        return {
            "profile_id": _profile_identifier(p),
            "vendor": p.vendor,
            "system_name": p.system_name,
            "processor_name": p.processor_name,
            "total_cores": p.total_cores,
            "active_idle_watts": round(float(p.active_idle_watts), 2),
            "max_watts": round(float(p.load_watts[100]), 2),
            "load_watts": {str(k): round(float(v), 2) for k, v in p.load_watts.items()},
            "is_default": is_default,
        }

    def resolve_profile(
        self,
        profile_id: str | None,
        custom_idle: float | None = None,
        custom_max: float | None = None,
    ) -> tuple[ServerPowerProfile, bool]:
        """Resolve exact matching SPECpower profile (default: Dell PowerEdge R640)."""
        profiles = self.get_all_profiles()
        base: ServerPowerProfile | None = None
        if profile_id:
            for p in profiles:
                if _profile_identifier(p) == profile_id:
                    base = p
                    break
            if base is None:
                raise ConfigurationError(f"Unknown SPECpower profile_id: '{profile_id}'.")
        else:
            base = next(
                (p for p in profiles if "Dell" in p.vendor and "R640" in p.system_name),
                profiles[0],
            )
        return _rescale_power_profile(base, custom_idle, custom_max)

    def list_azure_2019_partitions(self) -> list[str]:
        """List available Azure 2019 CPU reading partition filenames."""
        if not settings.dataset_dir.exists():
            return []
        files = sorted(settings.dataset_dir.glob(settings.dataset_files.azure_2019_cpu_file_pattern))
        return [f.name for f in files]

    def get_model_status(self) -> dict[str, Any]:
        """Verify availability of trained XGBoost and QuantileXGBoost artifacts."""
        models_dir = settings.base_dir / "artifacts" / "models"
        available_horizons: list[int] = []
        for h in SUPPORTED_HORIZONS:
            xgb_path = models_dir / f"xgboost_h{h}.joblib"
            q_path = models_dir / f"quantilexgboost_h{h}.joblib"
            if xgb_path.exists() and q_path.exists():
                available_horizons.append(h)
        return {
            "models_ready": len(available_horizons) > 0,
            "available_horizons": available_horizons,
            "min_history_readings_required": MIN_HISTORY_READINGS_REQUIRED,
            "required_features_count": len(DEFAULT_FEATURE_COLS),
        }

    def _load_forecasters(self, horizon: int) -> tuple[Any, Any]:
        if horizon not in SUPPORTED_HORIZONS:
            raise ConfigurationError(
                f"Unsupported prediction horizon {horizon}; choose one of {SUPPORTED_HORIZONS}."
            )
        models_dir = settings.base_dir / "artifacts" / "models"
        for model_prefix in ("xgboost", "quantilexgboost"):
            key = (model_prefix, horizon)
            if key not in self._forecaster_cache:
                path = models_dir / f"{model_prefix}_h{horizon}.joblib"
                if not path.exists():
                    raise DatasetNotFoundError(f"Trained model artifact missing at '{path}'.")
                self._forecaster_cache[key] = BaseForecaster.load(path)
        return (
            self._forecaster_cache[("xgboost", horizon)],
            self._forecaster_cache[("quantilexgboost", horizon)],
        )

    # ------------------------------------------------------------------
    # Bounded Azure Trace Extraction
    # ------------------------------------------------------------------

    def preview_azure_workload(
        self,
        partition_file: str | None = None,
        vm_count: int = 12,
        min_steps: int = 20,
        cpu_cores_per_server: float = 56.0,
        ram_gb_per_server: float = 256.0,
    ) -> dict[str, Any]:
        """Stream a bounded slice of Azure 2019 telemetry without loading full archives."""
        partitions = self.list_azure_2019_partitions()
        if not partitions:
            raise DatasetNotFoundError(
                f"No Azure 2019 CPU reading partitions found in '{settings.dataset_dir}'."
            )

        selected_file = partition_file or partitions[0]
        if selected_file not in partitions:
            raise ConfigurationError(f"Partition '{selected_file}' not found in Azure 2019 dataset.")

        part_path = settings.dataset_dir / selected_file
        df, sampled_vms = self._extract_azure_vm_series(
            part_path=part_path,
            vm_count=vm_count,
            min_steps=min_steps,
        )

        # Optional reference VM shapes from Azure 2020 (never joined on VM IDs)
        shapes = self._sample_azure_2020_shapes(
            count=len(sampled_vms),
            server_cores=cpu_cores_per_server,
            server_ram_gb=ram_gb_per_server,
        )

        preview_vms = []
        for idx, vm_id in enumerate(sampled_vms):
            vm_rows = df[df["vm_id"] == vm_id].sort_values("timestamp")
            vcpu, ram_gb = shapes[idx]
            history_vals = [round(float(x), 2) for x in vm_rows["avg_cpu"].tolist()]
            preview_vms.append(
                {
                    "vm_id": str(vm_id)[:18],
                    "raw_vm_id": str(vm_id),
                    "vcpu": vcpu,
                    "ram_gb": ram_gb,
                    "readings_count": len(history_vals),
                    "latest_cpu_pct": history_vals[-1],
                    "mean_cpu_pct": round(float(np.mean(history_vals)), 2),
                    "peak_cpu_pct": round(float(np.max(history_vals)), 2),
                    "sample_history_tail": history_vals[-12:],
                }
            )

        return {
            "partition_file": selected_file,
            "vm_count": len(preview_vms),
            "min_steps_observed": min(v["readings_count"] for v in preview_vms),
            "max_steps_observed": max(v["readings_count"] for v in preview_vms),
            "shape_source": "Azure 2020 vmType Reference Shapes (unjoined)",
            "vms": preview_vms,
        }

    def _extract_azure_vm_series(
        self,
        part_path: Path,
        vm_count: int,
        min_steps: int,
        max_chunks: int = 80,
    ) -> tuple[pd.DataFrame, list[str]]:
        # Check whether cached partition trace already satisfies requested vm_count & min_steps
        cached = self._azure_series_cache.get(part_path.name)
        if cached is not None:
            vm_sizes = cached.groupby("vm_id").size()
            eligible_cached = [str(vid) for vid, cnt in vm_sizes.items() if int(cnt) >= min_steps]
            if len(eligible_cached) >= vm_count:
                selected_ids = eligible_cached[:vm_count]
                filtered = (
                    cached[cached["vm_id"].astype(str).isin(selected_ids)]
                    .sort_values(["vm_id", "timestamp"])
                    .drop_duplicates(subset=["vm_id", "timestamp"])
                    .copy()
                )
                return filtered, selected_ids

        partitions = self.list_azure_2019_partitions()
        try:
            start_idx = partitions.index(part_path.name)
        except ValueError:
            start_idx = 0
        files_to_scan = [part_path]
        if start_idx + 1 < len(partitions):
            files_to_scan.append(settings.dataset_dir / partitions[start_idx + 1])

        collected_frames: list[pd.DataFrame] = []
        cohort_counts: dict[str, int] = {}
        cohort_vms: set[str] | None = None
        chunks_scanned = 0

        for scan_path in files_to_scan:
            if chunks_scanned >= max_chunks:
                break
            for chunk in stream_cpu_readings(
                scan_path, chunk_size=250000, max_chunks=max_chunks - chunks_scanned, flag_anomalies=True
            ):
                chunks_scanned += 1
                if "is_cpu_anomaly" in chunk.columns:
                    chunk = chunk[~chunk["is_cpu_anomaly"]]
                if chunk.empty:
                    continue

                if cohort_vms is None:
                    unique_ids = [str(v) for v in chunk["vm_id"].unique()]
                    cohort_vms = set(unique_ids[: max(vm_count * 6, 120)])

                matched = chunk[chunk["vm_id"].astype(str).isin(cohort_vms)].copy()
                if matched.empty:
                    continue

                counts = matched.groupby("vm_id").size()
                for vid, cnt in counts.items():
                    cohort_counts[str(vid)] = cohort_counts.get(str(vid), 0) + int(cnt)
                collected_frames.append(matched)

                qualifying = [vid for vid, c in cohort_counts.items() if c >= min_steps]
                if len(qualifying) >= vm_count:
                    break
            qualifying = [vid for vid, c in cohort_counts.items() if c >= min_steps]
            if len(qualifying) >= vm_count:
                break

        if not collected_frames:
            raise DatasetNotFoundError(f"Partition '{part_path.name}' yielded zero valid rows.")

        combined = pd.concat(collected_frames, ignore_index=True)
        self._azure_series_cache[part_path.name] = combined
        vm_sizes = combined.groupby("vm_id").size()
        eligible_ids = [
            str(vid) for vid, cnt in vm_sizes.items() if int(cnt) >= min_steps
        ]
        if not eligible_ids:
            # Relax to top longest-lived VMs above minimum lag requirement
            eligible_ids = [
                str(vid)
                for vid, cnt in vm_sizes.sort_values(ascending=False).items()
                if int(cnt) >= MIN_HISTORY_READINGS_REQUIRED + 1
            ]
        if not eligible_ids:
            raise DatasetNotFoundError(
                f"No VMs with >= {MIN_HISTORY_READINGS_REQUIRED + 1} chronological readings found in sampled chunks."
            )

        selected_ids = eligible_ids[:vm_count]
        filtered = (
            combined[combined["vm_id"].astype(str).isin(selected_ids)]
            .sort_values(["vm_id", "timestamp"])
            .drop_duplicates(subset=["vm_id", "timestamp"])
            .copy()
        )
        return filtered, selected_ids

    @staticmethod
    def _sample_azure_2020_shapes(
        count: int,
        server_cores: float,
        server_ram_gb: float,
    ) -> list[tuple[float, float]]:
        """Sample realistic vCPU/RAM pairs from Azure 2020 vmType ratios without joining IDs."""
        fallback_shapes = [
            (max(1.0, round(server_cores * 0.07, 1)), max(2.0, round(server_ram_gb * 0.06, 1))),
            (max(1.0, round(server_cores * 0.14, 1)), max(4.0, round(server_ram_gb * 0.125, 1))),
            (max(1.0, round(server_cores * 0.21, 1)), max(8.0, round(server_ram_gb * 0.18, 1))),
        ]
        try:
            sqlite_path = settings.get_dataset_file("azure_2020_sqlite")
            vm_types = load_vm_types(sqlite_path)
            valid = vm_types[
                (vm_types["core"] > 0.0)
                & (vm_types["core"] <= 0.50)
                & (vm_types["memory"] > 0.0)
                & (vm_types["memory"] <= 0.50)
            ].drop_duplicates(subset=["core", "memory"])
            if valid.empty:
                return [fallback_shapes[i % len(fallback_shapes)] for i in range(count)]

            sampled = valid.sample(n=min(count, len(valid)), random_state=42).reset_index(drop=True)
            shapes: list[tuple[float, float]] = []
            for i in range(count):
                row = sampled.iloc[i % len(sampled)]
                vcpu = max(1.0, float(round(float(row["core"]) * server_cores)))
                ram_gb = max(2.0, float(round(float(row["memory"]) * server_ram_gb)))
                vcpu = min(vcpu, server_cores * 0.75)
                ram_gb = min(ram_gb, server_ram_gb * 0.75)
                shapes.append((vcpu, ram_gb))
            return shapes
        except Exception:
            return [fallback_shapes[i % len(fallback_shapes)] for i in range(count)]

    # ------------------------------------------------------------------
    # Forecasting (AI ML Mode vs Explicit Deterministic Fallback)
    # ------------------------------------------------------------------

    def _prepare_workload_and_forecasts(
        self,
        config: ConsolidationConfig,
    ) -> dict[str, Any]:
        """Build per-step actual & AI-predicted VM trajectories without fabricating features."""
        horizon = config.horizon_steps
        steps = config.simulation_steps
        xgb_model, q_model = self._load_forecasters(horizon)

        if config.workload_mode == "azure_2019":
            partitions = self.list_azure_2019_partitions()
            if not partitions:
                raise DatasetNotFoundError("No Azure 2019 CPU reading partitions available.")
            selected_file = config.azure_partition_file or partitions[0]
            part_path = settings.dataset_dir / selected_file
            min_needed = MIN_HISTORY_READINGS_REQUIRED + steps + 2
            raw_df, selected_ids = self._extract_azure_vm_series(
                part_path=part_path,
                vm_count=config.azure_vm_count,
                min_steps=min_needed,
            )
            shapes = self._sample_azure_2020_shapes(
                count=len(selected_ids),
                server_cores=config.cpu_cores_per_server,
                server_ram_gb=config.ram_gb_per_server,
            )
            vm_specs: list[VMWorkloadSpec] = []
            short_id_map: dict[str, str] = {}
            for idx, raw_id in enumerate(selected_ids):
                short_id = f"azure-vm-{idx + 1:02d}"
                short_id_map[raw_id] = short_id
                vcpu, ram_gb = shapes[idx]
                vm_rows = raw_df[raw_df["vm_id"].astype(str) == raw_id]
                last_cpu = float(vm_rows["avg_cpu"].iloc[-1])
                vm_specs.append(
                    VMWorkloadSpec(
                        vm_id=short_id,
                        vcpu=vcpu,
                        ram_gb=ram_gb,
                        current_cpu_pct=last_cpu,
                        current_mem_pct=round((ram_gb / config.ram_gb_per_server) * 100.0, 2),
                        historical_cpu_pct=[float(x) for x in vm_rows["avg_cpu"].tolist()],
                    )
                )

            feat_df = extract_azure_2019_features(raw_df)
            feat_df["short_id"] = feat_df["vm_id"].astype(str).map(short_id_map)
            valid_feat = feat_df.dropna(subset=DEFAULT_FEATURE_COLS).copy()

            per_vm_steps: dict[str, list[dict[str, float]]] = {}
            phase2_features: dict[str, dict[str, float]] = {}
            for spec in vm_specs:
                sub = valid_feat[valid_feat["short_id"] == spec.vm_id].sort_values("timestamp")
                if sub.empty:
                    continue
                take = sub.iloc[:steps].copy()
                phase2_features[spec.vm_id] = {
                    name: float(value)
                    for name, value in take[PHASE2_FEATURE_COLS].iloc[0].to_dict().items()
                }
                X = take[DEFAULT_FEATURE_COLS]
                xgb_preds = xgb_model.predict(X)
                q_preds = q_model.predict_quantiles(X)
                rows_list: list[dict[str, float]] = []
                for step_i in range(len(take)):
                    actual_val = float(take["avg_cpu"].iloc[step_i])
                    p90_val = float(q_preds["p90"][step_i])
                    margin_factor = 1.0 + (config.p90_safety_margin_pct / 100.0)
                    rows_list.append(
                        {
                            "actual_pct": actual_val,
                            "xgb_pct": float(xgb_preds[step_i]),
                            "p10_pct": float(q_preds["p10"][step_i]),
                            "p50_pct": float(q_preds["p50"][step_i]),
                            "p90_pct": p90_val,
                            "p90_safe_pct": min(100.0, p90_val * margin_factor),
                        }
                    )
                # Trim/pad length if trace ended cleanly at actual length
                per_vm_steps[spec.vm_id] = rows_list

            actual_steps = min(len(v) for v in per_vm_steps.values()) if per_vm_steps else 0
            if actual_steps == 0:
                raise DatasetCorruptionError(
                    "Selected Azure 2019 VMs had insufficient valid lag windows after preprocessing."
                )

            return {
                "vm_specs": vm_specs,
                "per_vm_steps": {k: v[:actual_steps] for k, v in per_vm_steps.items()},
                "effective_steps": actual_steps,
                "phase2_features": phase2_features,
                "ai_model_used": True,
                "prediction_mode": "ai_ml_azure_2019",
                "model_names": [f"XGBoost (h={horizon})", f"QuantileXGBoost (h={horizon})"],
                "missing_features": [],
                "diagnostic_message": (
                    f"AI models (XGBoost + QuantileXGBoost h={horizon}) inferred "
                    f"{len(DEFAULT_FEATURE_COLS)} causal features from real Azure 2019 "
                    f"partition '{selected_file}' across {actual_steps} steps."
                ),
            }

        # Manual workload mode
        if not config.vms:
            raise ConfigurationError("At least one VM must be configured in manual workload mode.")

        # Validate uniqueness of VM IDs
        vm_ids = [v.vm_id.strip() for v in config.vms]
        if len(set(vm_ids)) != len(vm_ids) or any(not vid for vid in vm_ids):
            raise ConfigurationError("Each VM must have a unique non-empty vm_id.")

        min_hist_len = min(len(v.historical_cpu_pct) for v in config.vms)
        if min_hist_len >= MIN_HISTORY_READINGS_REQUIRED:
            return self._predict_from_manual_history(config, xgb_model, q_model)

        # Strict Zero-Fabrication Fallback when manual history < 7 readings
        missing_features = [
            col for col in DEFAULT_FEATURE_COLS if "_lag_" in col or "_roll_" in col or "delta" in col
        ]
        margin_factor = 1.0 + (config.p90_safety_margin_pct / 100.0)
        per_vm_steps = {}
        for vm in config.vms:
            base_cpu = float(np.clip(vm.current_cpu_pct, 0.0, 100.0))
            p90_est = min(100.0, base_cpu * margin_factor)
            per_vm_steps[vm.vm_id] = [
                {
                    "actual_pct": base_cpu,
                    "xgb_pct": base_cpu,
                    "p10_pct": base_cpu,
                    "p50_pct": base_cpu,
                    "p90_pct": base_cpu,
                    "p90_safe_pct": p90_est,
                }
                for _ in range(steps)
            ]

        diagnostic = (
            f"ML forecasting skipped (no synthetic lag fabrication): XGBoost & QuantileXGBoost require "
            f"at least {MIN_HISTORY_READINGS_REQUIRED} chronological CPU readings per VM "
            f"(minimum provided: {min_hist_len}). Missing lag/rolling features: "
            f"{', '.join(missing_features[:6])}... Running deterministic consolidation from supplied VM snapshot."
        )
        return {
            "vm_specs": config.vms,
            "per_vm_steps": per_vm_steps,
            "effective_steps": steps,
            "phase2_features": {},
            "ai_model_used": False,
            "prediction_mode": "deterministic_snapshot",
            "model_names": [],
            "missing_features": missing_features,
            "diagnostic_message": diagnostic,
        }

    def _predict_from_manual_history(
        self,
        config: ConsolidationConfig,
        xgb_model: Any,
        q_model: Any,
    ) -> dict[str, Any]:
        """Run genuine ML inference when every manual VM provides >= 7 real readings."""
        horizon = config.horizon_steps
        steps = config.simulation_steps
        margin_factor = 1.0 + (config.p90_safety_margin_pct / 100.0)
        base_epoch = 1700000000

        per_vm_steps: dict[str, list[dict[str, float]]] = {}
        phase2_features: dict[str, dict[str, float]] = {}
        for vm in config.vms:
            history = [float(np.clip(x, 0.0, 100.0)) for x in vm.historical_cpu_pct]
            vm_step_rows: list[dict[str, float]] = []

            working_series = list(history)
            for _s in range(steps):
                timestamps = [
                    base_epoch + i * config.time_step_seconds for i in range(len(working_series))
                ]
                df_vm = pd.DataFrame(
                    {
                        "timestamp": timestamps,
                        "vm_id": [vm.vm_id] * len(working_series),
                        "min_cpu": working_series,
                        "max_cpu": working_series,
                        "avg_cpu": working_series,
                    }
                )
                feat_df = extract_azure_2019_features(df_vm).dropna(subset=DEFAULT_FEATURE_COLS)
                if feat_df.empty:
                    raise ConfigurationError(
                        f"VM '{vm.vm_id}' failed lag/rolling feature extraction despite >=7 readings."
                    )
                latest_X = feat_df[DEFAULT_FEATURE_COLS].iloc[[-1]]
                if _s == 0:
                    phase2_features[vm.vm_id] = {
                        name: float(value)
                        for name, value in latest_X[PHASE2_FEATURE_COLS].iloc[0].to_dict().items()
                    }
                xgb_val = float(xgb_model.predict(latest_X)[0])
                q_vals = q_model.predict_quantiles(latest_X)
                p10_val = float(q_vals["p10"][0])
                p50_val = float(q_vals["p50"][0])
                p90_val = float(q_vals["p90"][0])

                # Auto-regressive rollout uses p50 as realized expected workload when future trace isn't pre-supplied
                actual_val = float(np.clip(p50_val, 0.0, 100.0))
                p90_safe = min(100.0, max(actual_val, p90_val) * margin_factor)

                vm_step_rows.append(
                    {
                        "actual_pct": actual_val,
                        "xgb_pct": xgb_val,
                        "p10_pct": p10_val,
                        "p50_pct": p50_val,
                        "p90_pct": p90_val,
                        "p90_safe_pct": p90_safe,
                    }
                )
                working_series.append(actual_val)

            per_vm_steps[vm.vm_id] = vm_step_rows

        return {
            "vm_specs": config.vms,
            "per_vm_steps": per_vm_steps,
            "effective_steps": steps,
            "phase2_features": phase2_features,
            "ai_model_used": True,
            "prediction_mode": "ai_ml_manual_history",
            "model_names": [f"XGBoost (h={horizon})", f"QuantileXGBoost (h={horizon})"],
            "missing_features": [],
            "diagnostic_message": (
                f"AI models (XGBoost + QuantileXGBoost h={horizon}) computed real causal "
                f"features from supplied >=7 manual readings per VM (min_cpu/max_cpu matched "
                f"to scalar history; subsequent steps rolled forward via predicted P50)."
            ),
        }

    # ------------------------------------------------------------------
    # Feasibility Validation & Consolidation Execution
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_feasibility(
        config: ConsolidationConfig,
        vm_specs: list[VMWorkloadSpec],
        per_vm_steps: dict[str, list[dict[str, float]]],
        steps: int,
    ) -> None:
        """Fail explicitly if hardware capacity cannot physically host the requested workload."""
        max_cpu_ratio = config.max_cpu_utilization
        max_mem_ratio = config.max_memory_utilization
        if not (0.1 <= max_cpu_ratio <= 1.0) or not (0.1 <= max_mem_ratio <= 1.0):
            raise ConfigurationError("CPU and memory utilization caps must be in [0.1, 1.0].")

        usable_mem_per_server = config.ram_gb_per_server * max_mem_ratio
        total_cluster_usable_ram = config.num_servers * usable_mem_per_server
        total_cluster_usable_cpu = config.num_servers * config.cpu_cores_per_server * max_cpu_ratio

        for vm in vm_specs:
            if vm.vcpu <= 0 or vm.ram_gb <= 0:
                raise ConfigurationError(f"VM '{vm.vm_id}' must have positive vCPU and RAM.")
            if vm.vcpu > config.cpu_cores_per_server + 1e-7:
                raise CapacityExceededError(
                    f"Infeasible VM '{vm.vm_id}': {vm.vcpu} vCPUs exceeds single server limit of "
                    f"{config.cpu_cores_per_server} cores."
                )
            if vm.ram_gb > usable_mem_per_server + 1e-7:
                raise CapacityExceededError(
                    f"Infeasible VM '{vm.vm_id}': {vm.ram_gb} GB RAM exceeds usable server RAM limit of "
                    f"{usable_mem_per_server:.1f} GB ({config.ram_gb_per_server} GB * {max_mem_ratio:.0%})."
                )

        total_ram_req = sum(vm.ram_gb for vm in vm_specs)
        if total_ram_req > total_cluster_usable_ram + 1e-7:
            raise CapacityExceededError(
                f"Cluster RAM deficit: total VM RAM ({total_ram_req:.1f} GB) exceeds cluster usable "
                f"RAM ({total_cluster_usable_ram:.1f} GB across {config.num_servers} servers)."
            )

        for t in range(steps):
            total_safe_cores = sum(
                min(vm.vcpu, vm.vcpu * (per_vm_steps[vm.vm_id][t]["p90_safe_pct"] / 100.0))
                for vm in vm_specs
            )
            if total_safe_cores > total_cluster_usable_cpu + 1e-7:
                min_servers_needed = math.ceil(
                    total_safe_cores / (config.cpu_cores_per_server * max_cpu_ratio)
                )
                raise CapacityExceededError(
                    f"Cluster CPU deficit at step {t}: predicted P90-safe demand ({total_safe_cores:.2f} cores) "
                    f"exceeds usable cluster capacity ({total_cluster_usable_cpu:.2f} cores across "
                    f"{config.num_servers} servers). At least {min_servers_needed} servers are required."
                )

    @staticmethod
    def _build_vm_object(spec: VMWorkloadSpec, initial_cpu_pct: float) -> VirtualMachine:
        return VirtualMachine(
            vm_id=spec.vm_id,
            requested_cpu=float(spec.vcpu),
            requested_memory=float(spec.ram_gb),
            current_cpu_utilization=float(np.clip(initial_cpu_pct / 100.0, 0.0, 1.0)),
            current_memory_utilization=float(np.clip(spec.current_mem_pct / 100.0, 0.0, 1.0)),
        )

    @staticmethod
    def _vm_safe_cores(spec: VMWorkloadSpec, step_info: dict[str, float]) -> float:
        return min(spec.vcpu, spec.vcpu * (step_info["p90_safe_pct"] / 100.0))

    def prepare_comparison_workload(self, config: ConsolidationConfig) -> dict[str, Any]:
        """Materialize and validate the workload once for a comparative simulation."""
        forecast_bundle = self._prepare_workload_and_forecasts(config)
        self._validate_feasibility(
            config,
            forecast_bundle["vm_specs"],
            forecast_bundle["per_vm_steps"],
            forecast_bundle["effective_steps"],
        )
        return forecast_bundle

    def comparison_initial_placement(
        self,
        config: ConsolidationConfig,
        forecast_bundle: dict[str, Any],
    ) -> dict[str, str]:
        """Return the exact optimized-run placement generated by the Phase 1 policy."""
        profile, _ = self.resolve_profile(
            config.specpower_profile_id,
            config.p_idle_watts,
            config.p_max_watts,
        )
        total_vcpus = sum(spec.vcpu for spec in forecast_bundle["vm_specs"])
        overcommit_ratio = max(1.0, total_vcpus / config.cpu_cores_per_server + 1.0)
        cluster = DataCenterCluster.create(
            size=config.num_servers,
            cpu_capacity=float(config.cpu_cores_per_server),
            memory_capacity=float(config.ram_gb_per_server),
            power_profile=profile,
            initial_state=HostPowerState.ACTIVE,
        )
        for host in cluster.hosts.values():
            host.cpu_overcommit_ratio = overcommit_ratio
        simulator = DataCenterSimulator(cluster, time_step_seconds=config.time_step_seconds)
        spec_map = {spec.vm_id: spec for spec in forecast_bundle["vm_specs"]}
        return self._initialize_optimized_cluster(
            simulator,
            config,
            forecast_bundle["vm_specs"],
            spec_map,
            forecast_bundle["per_vm_steps"],
        )

    def _initialize_optimized_cluster(
        self,
        simulator: DataCenterSimulator,
        config: ConsolidationConfig,
        vm_specs: list[VMWorkloadSpec],
        spec_map: dict[str, VMWorkloadSpec],
        per_vm_steps: dict[str, list[dict[str, float]]],
    ) -> dict[str, str]:
        host_ids = sorted(simulator.cluster.hosts.keys())

        if config.allow_migration:
            for idx, spec in enumerate(vm_specs):
                init_cpu = per_vm_steps[spec.vm_id][0]["actual_pct"]
                placed = False
                for offset in range(len(host_ids)):
                    target_hid = host_ids[(idx + offset) % len(host_ids)]
                    vm_obj = self._build_vm_object(spec, init_cpu)
                    if simulator.allocate_vm(vm_obj, target_host_id=target_hid, reason="initial_identical"):
                        placed = True
                        break
                if not placed:
                    raise CapacityExceededError(
                        f"Optimized cluster failed identical initial placement for '{spec.vm_id}'."
                    )
        else:
            step0_order = sorted(
                vm_specs,
                key=lambda spec: (
                    self._vm_safe_cores(spec, per_vm_steps[spec.vm_id][0])
                    / config.cpu_cores_per_server,
                    spec.ram_gb / config.ram_gb_per_server,
                ),
                reverse=True,
            )
            max_cpu_cap = config.cpu_cores_per_server * config.max_cpu_utilization
            max_ram_cap = config.ram_gb_per_server * config.max_memory_utilization
            for spec in step0_order:
                init_cpu = per_vm_steps[spec.vm_id][0]["actual_pct"]
                vm_safe = self._vm_safe_cores(spec, per_vm_steps[spec.vm_id][0])
                placed = False
                for host_id in host_ids:
                    host = simulator.cluster.hosts[host_id]
                    current_safe = sum(
                        self._vm_safe_cores(spec_map[vm_id], per_vm_steps[vm_id][0])
                        for vm_id in host.allocated_vms
                    )
                    current_ram = host.get_memory_allocated()
                    if (
                        current_safe + vm_safe <= max_cpu_cap + 1e-7
                        and current_ram + spec.ram_gb <= max_ram_cap + 1e-7
                    ):
                        vm_obj = self._build_vm_object(spec, init_cpu)
                        if simulator.allocate_vm(
                            vm_obj,
                            target_host_id=host_id,
                            reason="bfd_initial_packing",
                        ):
                            placed = True
                            break
                if not placed:
                    raise CapacityExceededError(
                        f"Static BFD consolidation could not place VM '{spec.vm_id}'."
                    )

        return {
            vm_id: host.host_id
            for host in simulator.cluster.hosts.values()
            for vm_id in host.allocated_vms
        }

    def _run_consolidation_step(
        self,
        sim: DataCenterSimulator,
        config: ConsolidationConfig,
        spec_map: dict[str, VMWorkloadSpec],
        step_forecasts: dict[str, dict[str, float]],
    ) -> None:
        """Compute & apply one safe server consolidation step without losing VMs."""
        cluster = sim.cluster
        max_cpu_cap = config.cpu_cores_per_server * config.max_cpu_utilization
        max_ram_cap = config.ram_gb_per_server * config.max_memory_utilization
        inactive_target = HostPowerState.OFF if config.shutdown_empty_servers else HostPowerState.STANDBY

        # Working state maps per host for collision-free sequential planning
        host_vms: dict[str, list[str]] = {
            hid: list(h.allocated_vms.keys()) for hid, h in cluster.hosts.items()
        }
        host_safe_cpu: dict[str, float] = {
            hid: sum(self._vm_safe_cores(spec_map[vid], step_forecasts[vid]) for vid in vids)
            for hid, vids in host_vms.items()
        }
        host_ram: dict[str, float] = {
            hid: sum(spec_map[vid].ram_gb for vid in vids) for hid, vids in host_vms.items()
        }
        planned_state: dict[str, HostPowerState] = {
            hid: h.state for hid, h in cluster.hosts.items()
        }

        migrations: list[MigrationAction] = []
        transitions: list[HostTransitionAction] = []
        migrations_budget = config.max_migrations_per_step if config.allow_migration else 0

        def _incremental_watts(hid: str, add_cores: float) -> float:
            host = cluster.hosts[hid]
            u_before = min(1.0, max(0.0, host_safe_cpu[hid] / host.cpu_capacity))
            u_after = min(1.0, max(0.0, (host_safe_cpu[hid] + add_cores) / host.cpu_capacity))
            w_before = calculate_host_power(
                state=HostPowerState.ACTIVE,
                cpu_utilization=u_before,
                p_idle=host.p_idle_watts,
                p_max=host.p_max_watts,
                power_profile=host.power_profile,
            )
            w_after = calculate_host_power(
                state=HostPowerState.ACTIVE,
                cpu_utilization=u_after,
                p_idle=host.p_idle_watts,
                p_max=host.p_max_watts,
                power_profile=host.power_profile,
            )
            return max(0.0, w_after - w_before)

        def _find_destination(
            vm_id: str,
            exclude_hid: str,
            allow_wakeup: bool = False,
        ) -> str | None:
            spec = spec_map[vm_id]
            vm_cpu = self._vm_safe_cores(spec, step_forecasts[vm_id])
            vm_ram = spec.ram_gb

            active_cands = [
                hid
                for hid, st in planned_state.items()
                if hid != exclude_hid
                and st == HostPowerState.ACTIVE
                and host_safe_cpu[hid] + vm_cpu <= max_cpu_cap + 1e-7
                and host_ram[hid] + vm_ram <= max_ram_cap + 1e-7
            ]
            if active_cands:
                # Best-Fit: prefer hosts already hosting VMs (higher utilization + lower incremental watts)
                active_cands.sort(
                    key=lambda hid: (
                        0 if host_vms[hid] else 1,
                        _incremental_watts(hid, vm_cpu),
                        -(host_safe_cpu[hid] / max_cpu_cap + host_ram[hid] / max_ram_cap),
                        hid,
                    )
                )
                return active_cands[0]

            if allow_wakeup:
                dormant = [
                    hid
                    for hid, st in planned_state.items()
                    if st in (HostPowerState.OFF, HostPowerState.STANDBY)
                    and vm_cpu <= max_cpu_cap + 1e-7
                    and vm_ram <= max_ram_cap + 1e-7
                ]
                if dormant:
                    return sorted(dormant)[0]
            return None

        # Phase 1: Relieve any overloaded host (predicted safe CPU or RAM exceedance)
        if config.allow_migration and migrations_budget > 0:
            overloaded = [
                hid
                for hid, vids in host_vms.items()
                if vids
                and (host_safe_cpu[hid] > max_cpu_cap + 1e-7 or host_ram[hid] > max_ram_cap + 1e-7)
            ]
            for src_hid in overloaded:
                # Move largest CPU VMs first until source fits under caps
                sorted_vids = sorted(
                    list(host_vms[src_hid]),
                    key=lambda vid: self._vm_safe_cores(spec_map[vid], step_forecasts[vid]),
                    reverse=True,
                )
                for vid in sorted_vids:
                    if migrations_budget <= 0:
                        break
                    if (
                        host_safe_cpu[src_hid] <= max_cpu_cap + 1e-7
                        and host_ram[src_hid] <= max_ram_cap + 1e-7
                    ):
                        break
                    dst_hid = _find_destination(vid, src_hid, allow_wakeup=True)
                    if not dst_hid:
                        continue
                    if planned_state[dst_hid] != HostPowerState.ACTIVE:
                        transitions.append(
                            HostTransitionAction(
                                host_id=dst_hid,
                                target_state=HostPowerState.ACTIVE,
                                reason="proactive_wakeup_overload_relief",
                            )
                        )
                        if sim.enforce_startup_latency:
                            # Host enters STARTING and will become ACTIVE on the next step
                            planned_state[dst_hid] = HostPowerState.STARTING
                            continue
                        planned_state[dst_hid] = HostPowerState.ACTIVE
                    spec = spec_map[vid]
                    vm_cpu = self._vm_safe_cores(spec, step_forecasts[vid])
                    host_vms[src_hid].remove(vid)
                    host_vms[dst_hid].append(vid)
                    host_safe_cpu[src_hid] -= vm_cpu
                    host_ram[src_hid] -= spec.ram_gb
                    host_safe_cpu[dst_hid] += vm_cpu
                    host_ram[dst_hid] += spec.ram_gb
                    migrations.append(
                        MigrationAction(
                            vm_id=vid,
                            source_host_id=src_hid,
                            target_host_id=dst_hid,
                            reason="overload_relief",
                        )
                    )
                    migrations_budget -= 1

        # Phase 2: Consolidate lightly loaded active hosts atomically onto fuller hosts
        if config.allow_migration and migrations_budget > 0:
            # Sort non-empty active hosts by fewer VMs & lower utilization first
            drain_candidates = [
                hid
                for hid, vids in host_vms.items()
                if planned_state[hid] == HostPowerState.ACTIVE and len(vids) > 0
            ]
            drain_candidates.sort(
                key=lambda hid: (
                    len(host_vms[hid]),
                    host_safe_cpu[hid] / max_cpu_cap,
                    host_ram[hid] / max_ram_cap,
                )
            )
            for src_hid in drain_candidates:
                vids_to_move = list(host_vms[src_hid])
                if not vids_to_move or len(vids_to_move) > migrations_budget:
                    continue

                # Tentatively pack EVERY VM from src_hid onto non-empty destination hosts
                temp_cpu = dict(host_safe_cpu)
                temp_ram = dict(host_ram)
                temp_vms = {k: list(v) for k, v in host_vms.items()}
                tentative_moves: list[tuple[str, str]] = []

                vids_sorted = sorted(
                    vids_to_move,
                    key=lambda vid: (
                        self._vm_safe_cores(spec_map[vid], step_forecasts[vid]) / max_cpu_cap,
                        spec_map[vid].ram_gb / max_ram_cap,
                    ),
                    reverse=True,
                )
                all_fit = True
                for vid in vids_sorted:
                    spec = spec_map[vid]
                    vm_cpu = self._vm_safe_cores(spec, step_forecasts[vid])
                    vm_ram = spec.ram_gb
                    cands = [
                        hid
                        for hid in temp_vms
                        if hid != src_hid
                        and planned_state[hid] == HostPowerState.ACTIVE
                        and len(temp_vms[hid]) > 0
                        and temp_cpu[hid] + vm_cpu <= max_cpu_cap + 1e-7
                        and temp_ram[hid] + vm_ram <= max_ram_cap + 1e-7
                    ]
                    if not cands:
                        all_fit = False
                        break
                    cands.sort(
                        key=lambda hid: (
                            -(temp_cpu[hid] / max_cpu_cap + temp_ram[hid] / max_ram_cap),
                            hid,
                        )
                    )
                    chosen = cands[0]
                    temp_vms[chosen].append(vid)
                    temp_cpu[chosen] += vm_cpu
                    temp_ram[chosen] += vm_ram
                    tentative_moves.append((vid, chosen))

                if all_fit:
                    for vid, chosen in tentative_moves:
                        spec = spec_map[vid]
                        vm_cpu = self._vm_safe_cores(spec, step_forecasts[vid])
                        host_vms[src_hid].remove(vid)
                        host_vms[chosen].append(vid)
                        host_safe_cpu[src_hid] -= vm_cpu
                        host_ram[src_hid] -= spec.ram_gb
                        host_safe_cpu[chosen] += vm_cpu
                        host_ram[chosen] += spec.ram_gb
                        migrations.append(
                            MigrationAction(
                                vm_id=vid,
                                source_host_id=src_hid,
                                target_host_id=chosen,
                                reason="consolidation",
                            )
                        )
                        migrations_budget -= 1

        # Phase 3: Switch OFF / STANDBY every ACTIVE host with zero hosted VMs (never STARTING hosts)
        for hid, vids in host_vms.items():
            if len(vids) == 0 and planned_state[hid] == HostPowerState.ACTIVE:
                transitions.append(
                    HostTransitionAction(
                        host_id=hid,
                        target_state=inactive_target,
                        reason="empty_host_shutdown" if config.shutdown_empty_servers else "empty_host_standby",
                    )
                )

        if migrations or transitions:
            plan = OptimizationPlan(
                migrations=migrations,
                transitions=transitions,
            )
            # Execute transitions cleanly via simulator directly
            for tr in plan.transitions:
                if tr.target_state == HostPowerState.ACTIVE:
                    sim.transition_host(tr.host_id, tr.target_state)
            for mig in plan.migrations:
                sim.migrate_vm(mig.vm_id, mig.target_host_id, reason=mig.reason)
            for tr in plan.transitions:
                if tr.target_state != HostPowerState.ACTIVE:
                    host = sim.cluster.get_host(tr.host_id)
                    if not host.allocated_vms:
                        sim.transition_host(tr.host_id, tr.target_state)

    def run_consolidation(
        self,
        config: ConsolidationConfig,
        prepared_workload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run end-to-end INPUT -> AI PREDICTION -> CONSOLIDATION -> ENERGY -> RESULTS pipeline."""
        start_time = time.perf_counter()

        if config.num_servers < 1 or config.num_servers > 100:
            raise ConfigurationError("num_servers must be between 1 and 100.")
        if config.cpu_cores_per_server <= 0 or config.ram_gb_per_server <= 0:
            raise ConfigurationError("Server CPU cores and RAM capacity must be positive.")

        profile, is_custom_power = self.resolve_profile(
            config.specpower_profile_id, config.p_idle_watts, config.p_max_watts
        )

        # 1. AI Prediction / Deterministic Trajectory Resolution
        forecast_bundle = prepared_workload or self._prepare_workload_and_forecasts(config)
        vm_specs: list[VMWorkloadSpec] = forecast_bundle["vm_specs"]
        per_vm_steps: dict[str, list[dict[str, float]]] = forecast_bundle["per_vm_steps"]
        steps: int = forecast_bundle["effective_steps"]

        # 2. Strict Hardware Capacity Feasibility Validation
        self._validate_feasibility(config, vm_specs, per_vm_steps, steps)
        spec_map = {v.vm_id: v for v in vm_specs}

        # Safe overcommit allowance on HostServer (only limits vCPU virtual-to-core multiplexing;
        # single-VM core fit and RAM caps are strictly enforced in HostServer.can_allocate & planner)
        total_vcpus = sum(v.vcpu for v in vm_specs)
        overcommit_ratio = max(1.0, total_vcpus / config.cpu_cores_per_server + 1.0)

        base_cluster = DataCenterCluster.create(
            size=config.num_servers,
            cpu_capacity=float(config.cpu_cores_per_server),
            memory_capacity=float(config.ram_gb_per_server),
            power_profile=profile,
            initial_state=HostPowerState.ACTIVE,
        )
        opt_cluster = DataCenterCluster.create(
            size=config.num_servers,
            cpu_capacity=float(config.cpu_cores_per_server),
            memory_capacity=float(config.ram_gb_per_server),
            power_profile=profile,
            initial_state=HostPowerState.ACTIVE,
        )
        for h in list(base_cluster.hosts.values()) + list(opt_cluster.hosts.values()):
            h.cpu_overcommit_ratio = overcommit_ratio

        base_sim = DataCenterSimulator(base_cluster, time_step_seconds=config.time_step_seconds)
        opt_sim = DataCenterSimulator(opt_cluster, time_step_seconds=config.time_step_seconds)

        # 3. Initial Placement
        host_ids = sorted(base_cluster.hosts.keys())
        # Baseline spread placement: keep all servers active
        for idx, spec in enumerate(vm_specs):
            init_cpu = per_vm_steps[spec.vm_id][0]["actual_pct"]
            placed = False
            for offset in range(len(host_ids)):
                target_hid = host_ids[(idx + offset) % len(host_ids)]
                vm_obj = self._build_vm_object(spec, init_cpu)
                if base_sim.allocate_vm(vm_obj, target_host_id=target_hid, reason="baseline_spread"):
                    placed = True
                    break
            if not placed:
                raise CapacityExceededError(f"Baseline spread failed to place VM '{spec.vm_id}'.")

        optimized_initial_placements = self._initialize_optimized_cluster(
            opt_sim,
            config,
            vm_specs,
            spec_map,
            per_vm_steps,
        )

        # 4. Step Simulation Loop
        timeseries: list[dict[str, Any]] = []
        min_active_observed = config.num_servers
        max_active_observed = 0
        opt_soft_sla_violations = 0
        base_soft_sla_violations = 0

        for t in range(steps):
            step_forecasts = {vid: per_vm_steps[vid][t] for vid in per_vm_steps}
            before_energy = opt_sim.cumulative_energy_kwh
            before_migration_energy = opt_sim.cumulative_migration_energy_kwh
            before_transition_energy = opt_sim.cumulative_transition_energy_kwh
            self._run_consolidation_step(opt_sim, config, spec_map, step_forecasts)

            actual_load_map = {
                vid: float(np.clip(step_forecasts[vid]["actual_pct"] / 100.0, 0.0, 1.0))
                for vid in step_forecasts
            }
            base_metrics = base_sim.step(actual_load_map)
            opt_metrics = opt_sim.step(actual_load_map)

            # Assert strict zero-loss and zero-stranded-VM invariants
            if opt_sim.cluster.total_vms_count != len(vm_specs):
                raise InvariantViolationError(
                    f"VM conservation violated at step {t}: expected {len(vm_specs)}, got {opt_sim.cluster.total_vms_count}."
                )
            for h in opt_sim.cluster.hosts.values():
                if h.state in (HostPowerState.OFF, HostPowerState.STANDBY) and h.allocated_vms:
                    raise InvariantViolationError(
                        f"Host '{h.host_id}' has {len(h.allocated_vms)} VMs while in {h.state.value} state."
                    )
                if h.state == HostPowerState.ACTIVE:
                    if h.get_current_cpu_utilization() > 1.0 + 1e-7:
                        opt_soft_sla_violations += 1
            for h in base_sim.cluster.hosts.values():
                if h.state == HostPowerState.ACTIVE and h.get_current_cpu_utilization() > 1.0 + 1e-7:
                    base_soft_sla_violations += 1

            min_active_observed = min(min_active_observed, opt_metrics.active_hosts)
            max_active_observed = max(max_active_observed, opt_metrics.active_hosts)

            mean_actual = float(np.mean([step_forecasts[v.vm_id]["actual_pct"] for v in vm_specs]))
            mean_xgb = float(np.mean([step_forecasts[v.vm_id]["xgb_pct"] for v in vm_specs]))
            mean_p10 = float(np.mean([step_forecasts[v.vm_id]["p10_pct"] for v in vm_specs]))
            mean_p50 = float(np.mean([step_forecasts[v.vm_id]["p50_pct"] for v in vm_specs]))
            mean_p90 = float(np.mean([step_forecasts[v.vm_id]["p90_pct"] for v in vm_specs]))
            minutes = t * (config.time_step_seconds // 60)

            timeseries.append(
                {
                    "step_index": t,
                    "time_label": f"T+{minutes}m",
                    "actual_cpu_pct": round(mean_actual, 2),
                    "xgb_cpu_pct": round(mean_xgb, 2),
                    "p10_cpu_pct": round(mean_p10, 2),
                    "p50_cpu_pct": round(mean_p50, 2),
                    "p90_cpu_pct": round(mean_p90, 2),
                    "baseline_power_watts": round(base_metrics.instantaneous_power_watts, 2),
                    "optimized_power_watts": round(opt_metrics.instantaneous_power_watts, 2),
                    "baseline_cumulative_kwh": round(base_sim.cumulative_energy_kwh, 6),
                    "optimized_cumulative_kwh": round(opt_sim.cumulative_energy_kwh, 6),
                    "active_servers": opt_metrics.active_hosts,
                    "off_servers": opt_metrics.off_hosts,
                    "optimized_step_energy_kwh": round(
                        opt_sim.cumulative_energy_kwh - before_energy, 6
                    ),
                    "optimized_running_energy_kwh": round(opt_metrics.step_energy_kwh, 6),
                    "optimized_migration_energy_kwh": round(
                        opt_sim.cumulative_migration_energy_kwh - before_migration_energy, 6
                    ),
                    "optimized_transition_energy_kwh": round(
                        opt_sim.cumulative_transition_energy_kwh - before_transition_energy, 6
                    ),
                    "mean_cpu_utilization_pct": round(
                        opt_metrics.mean_cpu_utilization * 100.0, 4
                    ),
                    "mean_ram_utilization_pct": round(
                        opt_metrics.mean_memory_utilization * 100.0, 4
                    ),
                    "cpu_overload_host_count": opt_metrics.cpu_oversubscribed_hosts,
                    "ram_overload_host_count": opt_metrics.ram_oversubscribed_hosts,
                }
            )

        # 5. Final Energy, Server Topology & VM Placement Accounting
        base_energy = float(base_sim.cumulative_energy_kwh)
        opt_energy = float(opt_sim.cumulative_energy_kwh)
        energy_saved = max(0.0, base_energy - opt_energy)
        reduction_pct = (energy_saved / base_energy * 100.0) if base_energy > 0.0 else 0.0

        final_hosts = []
        final_vm_placements = []
        last_step_idx = steps - 1
        off_power_total = 0.0

        for hid in host_ids:
            h = opt_sim.cluster.hosts[hid]
            power_w = h.calculate_instantaneous_power()
            if h.state == HostPowerState.OFF:
                off_power_total += power_w
            vm_ids_on_host = sorted(h.allocated_vms.keys())
            cpu_used_cores = sum(vm.effective_cpu_demand for vm in h.allocated_vms.values())
            cpu_alloc_vcpu = h.get_cpu_allocated()
            ram_alloc_gb = h.get_memory_allocated()

            final_hosts.append(
                {
                    "host_id": hid,
                    "state": h.state.value,
                    "vm_count": len(vm_ids_on_host),
                    "allocated_vm_ids": vm_ids_on_host,
                    "cpu_capacity_cores": round(h.cpu_capacity, 1),
                    "cpu_allocated_vcpu": round(cpu_alloc_vcpu, 1),
                    "cpu_used_cores": round(cpu_used_cores, 2),
                    "cpu_utilization_pct": round(h.get_current_cpu_utilization() * 100.0, 2),
                    "ram_capacity_gb": round(h.memory_capacity, 1),
                    "ram_used_gb": round(ram_alloc_gb, 1),
                    "ram_utilization_pct": round((ram_alloc_gb / h.memory_capacity) * 100.0, 2),
                    "power_watts": round(power_w, 2),
                }
            )

            for vid in vm_ids_on_host:
                spec = spec_map[vid]
                last_info = per_vm_steps[vid][last_step_idx]
                final_vm_placements.append(
                    {
                        "vm_id": vid,
                        "host_id": hid,
                        "host_state": h.state.value,
                        "vcpu": round(spec.vcpu, 1),
                        "ram_gb": round(spec.ram_gb, 1),
                        "actual_cpu_pct": round(last_info["actual_pct"], 2),
                        "predicted_p50_pct": round(last_info["p50_pct"], 2),
                        "predicted_p90_pct": round(last_info["p90_pct"], 2),
                    }
                )

        final_vm_placements.sort(key=lambda item: (item["host_id"], item["vm_id"]))
        execution_time_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

        final_active = sum(1 for h in final_hosts if h["state"] == HostPowerState.ACTIVE.value)
        final_off = sum(1 for h in final_hosts if h["state"] == HostPowerState.OFF.value)
        final_standby = sum(1 for h in final_hosts if h["state"] == HostPowerState.STANDBY.value)

        total_host_steps = max(1, config.num_servers * steps)
        opt_sla_pct = round((opt_soft_sla_violations / total_host_steps) * 100.0, 3)

        return {
            "summary": {
                "total_servers": config.num_servers,
                "required_active_servers": final_active,
                "peak_active_servers": max_active_observed,
                "min_active_servers": min_active_observed,
                "servers_switched_off": final_off,
                "servers_standby": final_standby,
                "total_vms": len(vm_specs),
                "baseline_total_energy_kwh": round(base_energy, 6),
                "optimized_total_energy_kwh": round(opt_energy, 6),
                "energy_saved_kwh": round(energy_saved, 6),
                "energy_reduction_pct": round(reduction_pct, 2),
                "baseline_avg_power_watts": round(float(np.mean([r["baseline_power_watts"] for r in timeseries])), 2),
                "optimized_avg_power_watts": round(float(np.mean([r["optimized_power_watts"] for r in timeseries])), 2),
                "off_servers_power_watts": round(off_power_total, 2),
                "baseline_sla_violations": base_soft_sla_violations,
                "optimized_sla_violations": opt_soft_sla_violations,
                "sla_violation_rate_pct": opt_sla_pct,
                "sla_within_limit": opt_sla_pct <= config.sla_max_violation_pct,
                "total_migrations": opt_sim.allocation_manager.successful_migrations,
                "total_state_transitions": opt_sim.total_transitions_count,
                "migration_energy_kwh": round(opt_sim.cumulative_migration_energy_kwh, 6),
                "transition_energy_kwh": round(opt_sim.cumulative_transition_energy_kwh, 6),
                "execution_time_ms": execution_time_ms,
                "simulation_steps": steps,
                "simulation_duration_minutes": steps * (config.time_step_seconds // 60),
            },
            "prediction": {
                "ai_model_used": forecast_bundle["ai_model_used"],
                "prediction_mode": forecast_bundle["prediction_mode"],
                "horizon_steps": config.horizon_steps,
                "horizon_minutes": config.horizon_steps * 5,
                "model_names": forecast_bundle["model_names"],
                "missing_features": forecast_bundle["missing_features"],
                "diagnostic_message": forecast_bundle["diagnostic_message"],
                "comparison_strategy": (
                    "live_migration_from_identical_spread"
                    if config.allow_migration
                    else "static_best_fit_placement_zero_migration"
                ),
            },
            "hardware_profile": {
                **self._serialize_profile(profile, is_default=not is_custom_power),
                "is_custom_override": is_custom_power,
                "configured_cores_per_server": config.cpu_cores_per_server,
                "configured_ram_gb_per_server": config.ram_gb_per_server,
            },
            "initial_vm_placements": [
                {"vm_id": vm_id, "host_id": host_id}
                for vm_id, host_id in sorted(optimized_initial_placements.items())
            ],
            "servers": final_hosts,
            "vm_placements": final_vm_placements,
            "timeseries": timeseries,
            "disclaimer": (
                "Simulated server consolidation and energy estimates based on "
                "empirical SPECpower_ssj2008 server curves and user/Azure workload inputs, "
                "not real physical data-center instrumentation."
            ),
        }
