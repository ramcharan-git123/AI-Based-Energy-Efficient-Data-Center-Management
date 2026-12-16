"""Comparative Optimization Benchmark Harness.

Executes deterministic, strictly causal, out-of-sample multi-step simulation experiments
comparing baseline and predictive consolidation algorithms under identical conditions.

Information Available to Optimizers at Step k (Realizing Test Step t_k):
1. Current cluster state: host power states (ACTIVE, STARTING, STANDBY, OFF),
   VM placements, and allocated CPU/RAM capacities.
2. Observed VM CPU utilization strictly from step t_{k-1} (never t_k or future steps).
3. For predictive optimizers: P10/P50/P90 forecasts generated strictly from features
   observed at step t_{k-1}, with NO synthetic oracle regime/burst multipliers.
"""

import hashlib
import json
import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.app.core.config import settings
from ml.data.specpower_loader import ServerPowerProfile, get_reference_r640_profile
from ml.forecasting.data import (
    DEFAULT_FEATURE_COLS,
    PHASE2_FEATURE_COLS,
    load_or_create_forecasting_dataset,
)
from ml.forecasting.models import BaseForecaster
from ml.forecasting.split import compute_aligned_split_boundaries
from optimization.algorithms.base import BaseOptimizer
from optimization.algorithms.bfd import BFDOptimizer
from optimization.algorithms.ffd import FFDOptimizer
from optimization.algorithms.predictive import PredictiveEnergyAwareOptimizer
from optimization.algorithms.static import StaticAllocationOptimizer
from optimization.algorithms.threshold import ThresholdConsolidationOptimizer
from optimization.models import MultiObjectiveWeights, OptimizationMetrics
from optimization.multi_objective import MultiObjectiveEvaluator
from simulation.core import DataCenterSimulator
from simulation.energy.power_models import HostPowerState
from simulation.models.cluster import DataCenterCluster
from simulation.models.vm import VirtualMachine

logger = logging.getLogger(__name__)


def _stable_vm_hash(vm_id: str, modulo: int) -> int:
    """Deterministic cross-process hash for reproducible workload regime perturbations."""
    digest = hashlib.sha256(str(vm_id).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % modulo


def _apply_regime_to_cpu_pct(
    avg_cpu_pct: float,
    vm_id: str,
    step_idx: int,
    workload_regime: str,
) -> float:
    """Apply deterministic workload regime scaling to observed/realized CPU percentage."""
    val = float(avg_cpu_pct)
    if workload_regime == "low":
        val *= 0.50
    elif workload_regime == "high":
        val *= 1.80
    elif workload_regime == "bursty":
        if (step_idx % 6 == 0) and (_stable_vm_hash(vm_id, 3) == 0):
            val *= 2.50
    elif workload_regime == "volatile":
        phase = _stable_vm_hash(vm_id, 5)
        val *= 1.0 + 0.55 * float(np.sin(step_idx * 1.3 + phase))
    return float(np.clip(val, 0.0, 100.0))


class OptimizationBenchmarkHarness:
    """Rigorous benchmark runner executing all algorithms under identical experimental conditions."""

    def __init__(
        self,
        cluster_size: int = 20,
        vm_count: int = 50,
        simulation_steps: int = 30,
        random_seed: int = 42,
        time_step_seconds: int = 300,  # 5-minute intervals
        weights: MultiObjectiveWeights | None = None,
        sla_target_headroom: float = 0.85,
        workload_regime: str = "nominal",
        reports_dir: Path | None = None,
        save_summary: bool = True,
        sample_vms_randomly: bool = False,
        cpu_overcommit_ratio: float = 1.5,
        host_cpu_capacity: float | None = None,
        host_memory_capacity: float | None = None,
        telemetry_df: pd.DataFrame | None = None,
        forecaster: BaseForecaster | None = None,
        disable_forecaster: bool = False,
        forecaster_path: Path | None = None,
        feature_cols: Sequence[str] | None = None,
        evaluation_split: str = "test",
        enforce_startup_latency: bool = True,
        migration_energy_kwh: float = 0.0005,
        summary_filename: str = "optimization_comparison_summary.json",
    ) -> None:
        self.cluster_size = cluster_size
        self.vm_count = vm_count
        self.simulation_steps = simulation_steps
        self.random_seed = random_seed
        self.time_step_seconds = time_step_seconds
        self.weights = weights or MultiObjectiveWeights()
        self.sla_target_headroom = sla_target_headroom
        self.workload_regime = workload_regime
        self.save_summary = save_summary
        self.sample_vms_randomly = sample_vms_randomly
        self.cpu_overcommit_ratio = max(1.0, float(cpu_overcommit_ratio))
        self.evaluation_split = evaluation_split
        self.enforce_startup_latency = enforce_startup_latency
        self.migration_energy_kwh = migration_energy_kwh
        self.summary_filename = summary_filename
        self.reports_dir = (
            Path(reports_dir)
            if reports_dir
            else settings.base_dir / "reports" / "optimization"
        )
        self.reports_dir.mkdir(parents=True, exist_ok=True)

        self.evaluator = MultiObjectiveEvaluator(
            weights=self.weights,
            sla_target_headroom=self.sla_target_headroom,
            migration_energy_kwh=self.migration_energy_kwh,
        )

        # Single canonical reference SPECpower hardware profile (Dell PowerEdge R640: 55W / 469W)
        self.power_profile = self._load_reference_power_profile()

        # Load telemetry DataFrame (explicit Phase 2 3-partition df or fallback to cached Phase 1 df)
        self.telemetry_df = (
            telemetry_df.copy()
            if telemetry_df is not None
            else load_or_create_forecasting_dataset(target_vms=100, max_files=2)
        )

        # Determine whether verified Azure 2019 vmtable sizing is available
        self.uses_vmtable_sizing = (
            "vm_vcpu" in self.telemetry_df.columns and "vm_ram_gb" in self.telemetry_df.columns
        )
        if host_cpu_capacity is not None and host_memory_capacity is not None:
            self.host_cpu_capacity = float(host_cpu_capacity)
            self.host_memory_capacity = float(host_memory_capacity)
        elif self.uses_vmtable_sizing:
            # Verified Dell PowerEdge R640 specs (SPECpower CSV row 181: 56 cores, 192 GB RAM)
            self.host_cpu_capacity = float(self.power_profile.total_cores or 56)
            self.host_memory_capacity = 192.0
        else:
            self.host_cpu_capacity = 1.0
            self.host_memory_capacity = 1.0

        # Load trained forecaster (explicitly supplied, custom path, or default)
        if disable_forecaster:
            self.forecaster = None
        elif forecaster is not None:
            self.forecaster: BaseForecaster | None = forecaster
        else:
            self.forecaster = self._load_trained_forecaster(forecaster_path)

        # Match feature columns to forecaster expectations
        if feature_cols is not None:
            self.feature_cols = list(feature_cols)
        else:
            self.feature_cols = self._infer_forecaster_features()

        self.split_boundaries_used: dict[str, int] | None = None

    def _load_reference_power_profile(self) -> ServerPowerProfile:
        """Load the single canonical verified Dell PowerEdge R640 profile (55W idle / 469W peak)."""
        try:
            specpower_path = settings.get_dataset_file("specpower_results")
            return get_reference_r640_profile(specpower_path)
        except Exception as e:
            logger.warning(
                "Raw SPECpower CSV unavailable (%s); using canonical verified R640 row-181 profile.",
                e,
            )
            return get_reference_r640_profile(None)

    def _load_trained_forecaster(self, forecaster_path: Path | None = None) -> BaseForecaster | None:
        """Load trained quantile forecaster from explicit path or default artifacts directory."""
        model_path = (
            Path(forecaster_path)
            if forecaster_path is not None
            else settings.base_dir / "artifacts" / "models" / "quantilexgboost_h1.joblib"
        )
        if model_path.exists():
            try:
                forecaster = BaseForecaster.load(model_path)
                logger.info("Loaded pre-trained forecaster: %s from %s", forecaster.name, model_path)
                return forecaster
            except Exception as e:
                logger.warning("Error loading forecaster from %s: %s", model_path, e)
        return None

    def _infer_forecaster_features(self) -> list[str]:
        """Infer the exact feature list expected by the loaded forecaster."""
        if self.forecaster is not None:
            inner = getattr(self.forecaster, "model_p50", None) or getattr(
                self.forecaster, "model", None
            )
            if inner is not None and hasattr(inner, "feature_names_in_"):
                return [str(c) for c in inner.feature_names_in_]
        return list(PHASE2_FEATURE_COLS) if all(
            c in self.telemetry_df.columns for c in PHASE2_FEATURE_COLS
        ) else list(DEFAULT_FEATURE_COLS)

    def _resolve_evaluation_steps(self) -> list[int]:
        """Select a chronological evaluation split without using future workload rows."""
        df = self.telemetry_df
        horizons_present = [
            h for h in (1, 3, 6) if f"target_h{h}" in df.columns
        ]
        split_name = "validation" if self.evaluation_split == "val" else self.evaluation_split
        if split_name in {"validation", "test"} and horizons_present:
            boundaries = compute_aligned_split_boundaries(
                df,
                horizons=horizons_present,
                feature_cols=[c for c in self.feature_cols if c in df.columns],
                train_ratio=0.70,
                val_ratio=0.15,
                test_ratio=0.15,
                time_col="step_index",
            )
            self.split_boundaries_used = boundaries.to_dict()
            split_min, split_max = (
                (boundaries.val_step_min, boundaries.val_step_max)
                if split_name == "validation"
                else (boundaries.test_step_min, boundaries.test_step_max)
            )
            evaluation_steps = sorted(
                int(s)
                for s in df["step_index"].unique()
                if split_min <= int(s) <= split_max
            )
            return evaluation_steps[: self.simulation_steps]

        all_steps = sorted(int(s) for s in df["step_index"].unique())
        # Skip initial lag warm-up steps
        usable = [s for s in all_steps if s >= 3]
        return usable[: self.simulation_steps]

    def _build_initial_workload(
        self,
    ) -> tuple[list[VirtualMachine], dict[str, float], list[dict[str, float]], list[dict[str, Any]], list[int]]:
        """Construct identical VM instances, initial observed loads, realized test loads,
        and strictly causal forecasts (computed from step t-1 features only, zero oracle leakage).
        """
        eval_steps = self._resolve_evaluation_steps()
        if not eval_steps:
            raise ValueError("No valid evaluation steps available in telemetry_df.")

        # Choose VMs present across evaluation steps
        eval_df = self.telemetry_df[self.telemetry_df["step_index"].isin(eval_steps)]
        all_vms = sorted(eval_df["vm_id"].astype(str).unique().tolist())

        if self.sample_vms_randomly:
            rng = np.random.RandomState(self.random_seed)
            if self.vm_count < len(all_vms):
                selected_vms = sorted(rng.choice(all_vms, size=self.vm_count, replace=False).tolist())
            else:
                selected_vms = all_vms
        else:
            selected_vms = all_vms[: self.vm_count]

        # Build VM specifications from verified Azure 2019 vmtable metadata when available
        vm_instances: list[VirtualMachine] = []
        meta_lookup: dict[str, tuple[float, float]] = {}
        if self.uses_vmtable_sizing:
            vm_meta_rows = (
                self.telemetry_df[self.telemetry_df["vm_id"].isin(selected_vms)]
                .drop_duplicates(subset=["vm_id"], keep="first")
                .set_index("vm_id")
            )
            for v_id in selected_vms:
                if v_id in vm_meta_rows.index:
                    vcpu = float(vm_meta_rows.loc[v_id, "vm_vcpu"])
                    ram = float(vm_meta_rows.loc[v_id, "vm_ram_gb"])
                    meta_lookup[v_id] = (
                        min(vcpu, self.host_cpu_capacity),
                        min(ram, self.host_memory_capacity),
                    )

        for idx, v_id in enumerate(selected_vms):
            if v_id in meta_lookup:
                cpu_req, mem_req = meta_lookup[v_id]
            else:
                cpu_req = round(0.20 + (idx % 4) * 0.05, 2)
                mem_req = round(0.20 + (idx % 4) * 0.05, 2)
            vm_instances.append(
                VirtualMachine(
                    vm_id=v_id,
                    requested_cpu=cpu_req,
                    requested_memory=mem_req,
                )
            )

        # Pre-index telemetry by (step_index, vm_id) for O(1) causal lookups
        cohort_df = self.telemetry_df[self.telemetry_df["vm_id"].isin(selected_vms)].copy()
        by_step: dict[int, pd.DataFrame] = {
            int(s): grp for s, grp in cohort_df.groupby("step_index")
        }

        # Initial observed loads from step (eval_steps[0] - 1) so every algorithm starts causally
        prev_start_step = eval_steps[0] - 1
        init_loads: dict[str, float] = {}
        init_sub = by_step.get(prev_start_step)
        if init_sub is not None:
            for _, row in init_sub.iterrows():
                v_id = str(row["vm_id"])
                cpu_pct = _apply_regime_to_cpu_pct(
                    float(row["avg_cpu"]), v_id, prev_start_step, self.workload_regime
                )
                init_loads[v_id] = cpu_pct / 100.0
        for v_id in selected_vms:
            init_loads.setdefault(v_id, 0.15)

        step_loads: list[dict[str, float]] = []
        step_forecasts: list[dict[str, Any]] = []
        last_observed_load = dict(init_loads)

        for s in eval_steps:
            # 1. Realized ground-truth load at step s (applied AFTER optimize_step!)
            sub_curr = by_step.get(s)
            load_dict: dict[str, float] = {}
            if sub_curr is not None:
                for _, row in sub_curr.iterrows():
                    v_id = str(row["vm_id"])
                    cpu_pct = _apply_regime_to_cpu_pct(
                        float(row["avg_cpu"]), v_id, s, self.workload_regime
                    )
                    load_dict[v_id] = cpu_pct / 100.0
            for v_id in selected_vms:
                if v_id not in load_dict:
                    load_dict[v_id] = last_observed_load[v_id]
            step_loads.append(load_dict)

            # 2. Strictly CAUSAL forecasts for step s using ONLY features observed at step s - 1
            #    ZERO future readings, ZERO oracle burst/regime multipliers!
            prev_s = s - 1
            sub_prev = by_step.get(prev_s)
            p10_dict: dict[str, float] = {}
            p50_dict: dict[str, float] = {}
            p90_dict: dict[str, float] = {}
            model_forecast_vm_ids: set[str] = set()

            has_forecast_features = (
                sub_prev is not None
                and all(column in sub_prev.columns for column in self.feature_cols)
            )
            if self.forecaster is not None and sub_prev is not None and not sub_prev.empty and has_forecast_features:
                X_prev = sub_prev[self.feature_cols].copy()
                # Safe neutral fill for any leading NaNs without leaking future values
                for c in self.feature_cols:
                    if X_prev[c].isna().any():
                        if "delta" in c or "std" in c:
                            X_prev[c] = X_prev[c].fillna(0.0)
                        elif "avg_cpu" in X_prev.columns:
                            X_prev[c] = X_prev[c].fillna(X_prev["avg_cpu"])
                        else:
                            X_prev[c] = X_prev[c].fillna(0.0)

                if hasattr(self.forecaster, "predict_quantiles"):
                    q_preds = self.forecaster.predict_quantiles(X_prev)
                    raw_p10_arr = q_preds["p10"]
                    raw_p50_arr = q_preds["p50"]
                    raw_p90_arr = q_preds["p90"]
                else:
                    pred_arr = self.forecaster.predict(X_prev)
                    raw_p50_arr = pred_arr
                    raw_p10_arr = np.clip(pred_arr * 0.85, 0.0, 100.0)
                    raw_p90_arr = np.clip(pred_arr * 1.20, 0.0, 100.0)

                for i, row in sub_prev.reset_index(drop=True).iterrows():
                    v_id = str(row["vm_id"])
                    p10_dict[v_id] = float(np.clip(raw_p10_arr[i] / 100.0, 0.0, 1.0))
                    p50_dict[v_id] = float(np.clip(raw_p50_arr[i] / 100.0, 0.0, 1.0))
                    p90_dict[v_id] = float(np.clip(raw_p90_arr[i] / 100.0, 0.0, 1.0))
                    if v_id in selected_vms:
                        model_forecast_vm_ids.add(v_id)

            # Causal fallback strictly from last_observed_load (step s - 1, NEVER step s)
            for v_id in selected_vms:
                if v_id not in p50_dict:
                    obs_u = last_observed_load[v_id]
                    p50_dict[v_id] = obs_u
                    p90_dict[v_id] = min(1.0, obs_u * 1.20)
                    p10_dict[v_id] = max(0.0, obs_u * 0.85)

            step_forecasts.append({
                "p10": p10_dict,
                "p50": p50_dict,
                "p90": p90_dict,
                "model_forecast_vm_ids": sorted(model_forecast_vm_ids),
            })
            last_observed_load = dict(load_dict)

        return vm_instances, init_loads, step_loads, step_forecasts, eval_steps

    def _create_initial_cluster(
        self,
        vm_instances: list[VirtualMachine],
        init_loads: dict[str, float],
    ) -> DataCenterSimulator:
        """Construct a fresh simulator with identical initial VM placement and pre-test observed loads."""
        cluster = DataCenterCluster.create(
            size=self.cluster_size,
            cpu_capacity=self.host_cpu_capacity,
            memory_capacity=self.host_memory_capacity,
            power_profile=self.power_profile,
            initial_state=HostPowerState.ACTIVE,
            cpu_overcommit_ratio=self.cpu_overcommit_ratio,
        )
        sim = DataCenterSimulator(
            cluster=cluster,
            time_step_seconds=self.time_step_seconds,
            power_profile=self.power_profile,
            migration_energy_kwh=self.migration_energy_kwh,
            enforce_startup_latency=self.enforce_startup_latency,
            cpu_overcommit_ratio=self.cpu_overcommit_ratio,
            random_seed=self.random_seed,
        )

        # Distribute VMs evenly across hosts in deterministic round-robin order
        host_keys = sorted(cluster.hosts.keys())
        for idx, vm_template in enumerate(vm_instances):
            vm_clone = VirtualMachine(
                vm_id=vm_template.vm_id,
                requested_cpu=vm_template.requested_cpu,
                requested_memory=vm_template.requested_memory,
            )
            vm_clone.set_cpu_utilization(init_loads.get(vm_template.vm_id, 0.15))

            placed = False
            for offset in range(len(host_keys)):
                target_host_id = host_keys[(idx + offset) % len(host_keys)]
                if sim.allocate_vm(vm_clone, target_host_id=target_host_id):
                    placed = True
                    break
            if not placed:
                raise RuntimeError(
                    f"Initial cluster infeasible: cannot place VM '{vm_template.vm_id}' "
                    f"(cpu={vm_template.requested_cpu}, ram={vm_template.requested_memory}) "
                    f"on {self.cluster_size} hosts ({self.host_cpu_capacity} CPU, {self.host_memory_capacity} RAM)."
                )

        return sim

    def run_benchmark(
        self,
        algorithms: Sequence[BaseOptimizer] | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute the full comparative benchmark across all algorithms with strict causal ordering."""
        logger.info("Initializing strictly causal out-of-sample workload and cluster state...")
        (
            vm_templates,
            init_loads,
            step_workload_traces,
            step_forecasts,
            eval_steps,
        ) = self._build_initial_workload()

        p50_absolute_errors: list[float] = []
        p90_covered_observations = 0
        p90_observation_count = 0
        for forecasts, realized_loads in zip(
            step_forecasts,
            step_workload_traces,
            strict=True,
        ):
            for vm_id in forecasts["model_forecast_vm_ids"]:
                if vm_id not in realized_loads:
                    continue
                p50_absolute_errors.append(
                    abs(float(forecasts["p50"][vm_id]) - realized_loads[vm_id]) * 100.0
                )
                p90_covered_observations += (
                    float(realized_loads[vm_id]) <= float(forecasts["p90"][vm_id])
                )
                p90_observation_count += 1

        forecast_accuracy = {
            "status": "measured" if p50_absolute_errors else "unavailable",
            "source": (
                getattr(self.forecaster, "name", "unknown")
                if p50_absolute_errors
                else "no valid model forecasts for selected evaluation rows"
            ),
            "observation_count": len(p50_absolute_errors),
            "p50_mae_percentage_points": (
                round(float(np.mean(p50_absolute_errors)), 4) if p50_absolute_errors else None
            ),
            "p90_empirical_coverage": (
                round(p90_covered_observations / p90_observation_count, 4)
                if p90_observation_count
                else None
            ),
        }

        expected_vm_ids = {v.vm_id for v in vm_templates}
        expected_total_cpu = sum(v.requested_cpu for v in vm_templates)
        expected_total_ram = sum(v.requested_memory for v in vm_templates)

        if algorithms is None:
            algorithms = [
                StaticAllocationOptimizer(),
                FFDOptimizer(),
                BFDOptimizer(),
                ThresholdConsolidationOptimizer(upper_threshold=0.80, lower_threshold=0.20),
                PredictiveEnergyAwareOptimizer(
                    forecaster=self.forecaster,
                    evaluator=self.evaluator,
                    sla_target_headroom=self.sla_target_headroom,
                    migration_penalty_factor=2.5,
                    migration_energy_kwh=self.migration_energy_kwh,
                ),
            ]

        results: dict[str, Any] = {
            "metadata": {
                "cluster_size": self.cluster_size,
                "vm_count": len(vm_templates),
                "host_cpu_capacity": self.host_cpu_capacity,
                "host_memory_capacity": self.host_memory_capacity,
                "cpu_overcommit_ratio": self.cpu_overcommit_ratio,
                "memory_overcommit_ratio": 1.0,
                "uses_vmtable_sizing": self.uses_vmtable_sizing,
                "evaluation_split": self.evaluation_split,
                "eval_step_min": int(eval_steps[0]),
                "eval_step_max": int(eval_steps[-1]),
                "split_boundaries": self.split_boundaries_used,
                "simulation_steps": len(step_workload_traces),
                "step_duration_seconds": self.time_step_seconds,
                "total_simulated_hours": round(
                    len(step_workload_traces) * (self.time_step_seconds / 3600.0), 2
                ),
                "workload_regime": self.workload_regime,
                "random_seed": self.random_seed,
                "sample_vms_randomly": self.sample_vms_randomly,
                "selected_vm_sample_sha256": hashlib.sha256(
                    "\n".join(sorted(expected_vm_ids)).encode("utf-8")
                ).hexdigest(),
                "enforce_startup_latency": self.enforce_startup_latency,
                "migration_energy_kwh_assumption": self.migration_energy_kwh,
                "prediction_accuracy": forecast_accuracy,
                "reference_hardware": f"{self.power_profile.vendor} {self.power_profile.system_name}",
                "hardware_power_profile": {
                    "active_idle_watts_measured": self.power_profile.active_idle_watts,
                    "peak_100_watts_measured": self.power_profile.load_watts[100],
                    "load_watts_measured": self.power_profile.load_watts,
                    "standby_watts_assumption": 9.5,
                    "startup_latency_sec_assumption": 60.0,
                    "shutdown_latency_sec_assumption": 5.0,
                },
                "weights": self.weights.__dict__,
                **(extra_metadata or {}),
            },
            "algorithms": {},
            "step_timeseries": {},
        }

        raw_algo_outputs: list[tuple[str, OptimizationMetrics, dict[str, Any]]] = []

        for algo in algorithms:
            logger.info("--------------------------------------------------")
            logger.info("Executing Causal Benchmark: %s ...", algo.name)
            logger.info("--------------------------------------------------")

            sim = self._create_initial_cluster(vm_templates, init_loads)
            sim.verify_vm_conservation(expected_vm_ids, expected_total_cpu, expected_total_ram)

            algo_start_time = time.time()
            step_exec_times_ms: list[float] = []
            decision_reason_counts: dict[str, int] = {}

            for step_idx, realized_loads in enumerate(step_workload_traces):
                # Strictly causal context: forecasts built ONLY from step t-1 features
                context = {
                    "step_index": step_idx,
                    "trace_step_index": eval_steps[step_idx],
                    "forecasts": step_forecasts[step_idx],
                    "forecast_unit": "utilization",
                    "forecast_source": (
                        "model"
                        if self.forecaster is not None
                        and all(column in self.telemetry_df.columns for column in self.feature_cols)
                        else "observed_fallback"
                    ),
                }

                all_cluster_vms: dict[str, VirtualMachine] = {}
                for h in sim.cluster.hosts.values():
                    all_cluster_vms.update(h.allocated_vms)

                plan = algo.optimize_step(
                    cluster=sim.cluster,
                    step_index=step_idx,
                    vms=all_cluster_vms,
                    workload_context=context,
                )
                step_exec_times_ms.append(plan.execution_time_ms)
                for action in plan.migrations:
                    key = f"migration:{action.reason}"
                    decision_reason_counts[key] = decision_reason_counts.get(key, 0) + 1
                for action in plan.transitions:
                    key = f"transition:{action.reason}"
                    decision_reason_counts[key] = decision_reason_counts.get(key, 0) + 1

                # Apply plan actions (wake-ups -> migrations -> empty host standby)
                algo.apply_plan(sim, plan)

                # Verify strict VM and allocation conservation immediately after plan application
                sim.verify_vm_conservation(expected_vm_ids, expected_total_cpu, expected_total_ram)

                # Realize step t_k ground-truth workload AFTER decisions are committed
                sim.step(vm_load_updates=realized_loads)

                # Re-verify VM conservation after stepping simulator
                sim.verify_vm_conservation(expected_vm_ids, expected_total_cpu, expected_total_ram)

            algo_elapsed = time.time() - algo_start_time
            sim_df = sim.get_metrics_dataframe()
            sim_summary = sim.get_summary()

            total_energy = sim_summary["total_energy_kwh"]
            mean_active_hosts = float(sim_df["active_hosts"].mean())

            # Consistent float active_hosts in scalarized multi-objective fitness
            fitness = self.evaluator.calculate_scalarized_fitness(
                total_energy_kwh=total_energy,
                sla_violation_magnitude=sim_summary["total_sla_violation_magnitude"],
                migration_count=sim_summary["total_successful_migrations"],
                transition_count=sim_summary["total_state_transitions"],
                active_hosts=mean_active_hosts,
                total_hosts=self.cluster_size,
            )

            metrics = OptimizationMetrics(
                algorithm_name=algo.name,
                total_energy_kwh=total_energy,
                energy_reduction_pct=0.0,  # Populated order-independently below
                sla_violation_count=sim_summary["total_sla_violations"],
                sla_violation_magnitude=sim_summary["total_sla_violation_magnitude"],
                cpu_sla_violation_count=sim_summary["total_cpu_sla_violations"],
                ram_sla_violation_count=sim_summary["total_ram_sla_violations"],
                cpu_sla_violation_magnitude=sim_summary["total_cpu_sla_violation_magnitude"],
                ram_sla_violation_magnitude=sim_summary["total_ram_sla_violation_magnitude"],
                active_hosts_mean=round(mean_active_hosts, 2),
                active_hosts_peak=int(sim_df["active_hosts"].max()),
                mean_cpu_utilization=round(float(sim_df["mean_cpu_utilization"].mean()), 4),
                peak_cpu_utilization=round(float(sim_df["mean_cpu_utilization"].max()), 4),
                mean_ram_utilization=round(float(sim_df["mean_memory_utilization"].mean()), 4),
                peak_ram_utilization=round(float(sim_df["mean_memory_utilization"].max()), 4),
                migration_count=sim_summary["total_successful_migrations"],
                transition_count=sim_summary["total_state_transitions"],
                mean_execution_time_ms=round(float(pd.Series(step_exec_times_ms).mean()), 4),
                total_execution_time_ms=round(float(sum(step_exec_times_ms)), 2),
                scalarized_fitness=fitness,
                metadata={
                    "wall_clock_time_sec": round(algo_elapsed, 2),
                    "running_energy_kwh": sim_summary["running_energy_kwh"],
                    "transition_energy_kwh": sim_summary["transition_energy_kwh"],
                    "migration_energy_kwh": sim_summary["migration_energy_kwh"],
                    "decision_reason_counts": decision_reason_counts,
                },
            )

            ts_dict = {
                "step_index": sim_df["step_index"].tolist(),
                "instantaneous_power_watts": sim_df["instantaneous_power_watts"].tolist(),
                "active_hosts": sim_df["active_hosts"].tolist(),
                "starting_hosts": sim_df["starting_hosts"].tolist(),
                "cumulative_energy_kwh": sim_df["cumulative_energy_kwh"].tolist(),
                "sla_violations": sim_df["oversubscribed_hosts"].tolist(),
                "cpu_sla_violations": sim_df["cpu_oversubscribed_hosts"].tolist(),
                "ram_sla_violations": sim_df["ram_oversubscribed_hosts"].tolist(),
                "sla_magnitude": sim_df["sla_violation_magnitude"].tolist(),
                "mean_cpu_utilization": sim_df["mean_cpu_utilization"].tolist(),
            }
            raw_algo_outputs.append((algo.name, metrics, ts_dict))

        # Order-independent relative energy reduction against StaticAllocation baseline
        static_entry = next((m for name, m, _ in raw_algo_outputs if name == "StaticAllocation"), None)
        static_energy_kwh = static_entry.total_energy_kwh if static_entry else None

        for name, metrics, ts_dict in raw_algo_outputs:
            if static_energy_kwh and static_energy_kwh > 0:
                metrics.energy_reduction_pct = round(
                    ((static_energy_kwh - metrics.total_energy_kwh) / static_energy_kwh) * 100.0, 2
                )
            results["algorithms"][name] = metrics.__dict__
            results["step_timeseries"][name] = ts_dict
            logger.info(
                "  Result [%s]: Energy=%.4f kWh (%+.2f%%), CPU_SLA=%d (Mag=%.3f), RAM_SLA=%d, "
                "Active=%.2f, Migr=%d, Trans=%d, Fitness=%.4f",
                name,
                metrics.total_energy_kwh,
                metrics.energy_reduction_pct,
                metrics.cpu_sla_violation_count,
                metrics.cpu_sla_violation_magnitude,
                metrics.ram_sla_violation_count,
                metrics.active_hosts_mean,
                metrics.migration_count,
                metrics.transition_count,
                metrics.scalarized_fitness,
            )

        if self.save_summary:
            clean_json_path = self.reports_dir / self.summary_filename
            clean_results = {
                "metadata": results["metadata"],
                "algorithms": results["algorithms"],
                "step_timeseries": results["step_timeseries"],
            }
            with open(clean_json_path, "w", encoding="utf-8") as f:
                json.dump(clean_results, f, indent=2)
            logger.info("Saved optimization comparison summary to %s", clean_json_path)

        return results
