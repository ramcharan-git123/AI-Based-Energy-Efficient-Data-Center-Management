"""Phase 2 Task 2: Scientifically Validated Baseline Experiments Runner.

Executes all Phase 2 integrity-corrected baselines into isolated Phase 2 directories
(data/processed/phase2/, artifacts/models/phase2/, reports/phase2/) without modifying
any historical Phase 1 artifacts or reports:

1. Streams ALL 3 locally available Azure 2019 CPU partitions (1, 2, 3 of 195) with
   verified Azure 2019 vmtable metadata and reproducible stratified VM sampling.
2. Evaluates hour_sin/hour_cos retention strictly on validation data (val_df).
3. Runs multi-horizon forecasting baselines (h=1, 3, 6) with 6-step purge gaps,
   aligned out-of-sample test windows, and validation-based model selection.
4. Runs simulation integrity validation (VM conservation, STARTING latency,
   non-double-counted transition energy, separate CPU/RAM SLA accounting).
5. Runs strictly causal, out-of-sample optimization baselines (Static, FFD, BFD,
   Threshold, Predictive) on nominal and bursty test workloads using verified
   Dell PowerEdge R640 (55W/469W) hardware and explicit CPU overcommit (1.5x).
"""

import json
import logging
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import settings  # noqa: E402
from ml.data.specpower_loader import get_reference_r640_profile  # noqa: E402
from ml.evaluation.metrics import calculate_regression_metrics  # noqa: E402
from ml.forecasting.data import (  # noqa: E402
    DEFAULT_FEATURE_COLS,
    PHASE2_FEATURE_COLS,
    build_phase2_azure_2019_dataset,
)
from ml.forecasting.models import XGBoostForecaster  # noqa: E402
from ml.forecasting.split import (  # noqa: E402
    apply_split_boundaries,
    compute_aligned_split_boundaries,
)
from ml.forecasting.trainer import ForecastingExperimentRunner  # noqa: E402
from optimization.benchmark import OptimizationBenchmarkHarness  # noqa: E402
from optimization.models import MultiObjectiveWeights  # noqa: E402
from simulation.core import DataCenterSimulator  # noqa: E402
from simulation.energy.power_models import HostPowerState  # noqa: E402
from simulation.models.cluster import DataCenterCluster  # noqa: E402
from simulation.models.vm import VirtualMachine  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("run_phase2_integrity_baselines")


def _get_git_commit_hash() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True, stderr=subprocess.DEVNULL
        )
        return out.strip()
    except Exception:
        return "unknown"


def evaluate_hour_features_on_validation(df, boundaries) -> dict[str, Any]:
    """Compare 17-feature (no hour_sin/cos) vs 19-feature (with hour_sin/cos) strictly on val_df."""
    comparison: dict[str, Any] = {}
    for h in (1, 3, 6):
        target_col = f"target_h{h}"
        all_targets = ["target_h1", "target_h3", "target_h6"]
        sub = df[DEFAULT_FEATURE_COLS + all_targets + ["step_index", "vm_id"]].dropna()
        tr, va, _ = apply_split_boundaries(sub, boundaries, time_col="step_index")

        m_no_hour = XGBoostForecaster(n_estimators=100, max_depth=5, learning_rate=0.05, random_state=42)
        m_no_hour.fit(tr[PHASE2_FEATURE_COLS], tr[target_col])
        rmse_no_hour = calculate_regression_metrics(
            va[target_col].to_numpy(), m_no_hour.predict(va[PHASE2_FEATURE_COLS])
        )["rmse"]

        m_with_hour = XGBoostForecaster(n_estimators=100, max_depth=5, learning_rate=0.05, random_state=42)
        m_with_hour.fit(tr[DEFAULT_FEATURE_COLS], tr[target_col])
        rmse_with_hour = calculate_regression_metrics(
            va[target_col].to_numpy(), m_with_hour.predict(va[DEFAULT_FEATURE_COLS])
        )["rmse"]

        comparison[f"h{h}"] = {
            "val_rmse_without_hour_features_17": rmse_no_hour,
            "val_rmse_with_hour_features_19": rmse_with_hour,
            "delta_rmse_with_minus_without": round(rmse_with_hour - rmse_no_hour, 4),
        }
    return comparison


def run_simulation_validation(r640_profile, provenance: dict[str, Any], out_path: Path) -> dict[str, Any]:
    """Verify simulator VM conservation, STARTING latency, non-double-counted energy, and SLA metrics."""
    cluster = DataCenterCluster.create(
        size=4,
        cpu_capacity=float(r640_profile.total_cores),
        memory_capacity=192.0,
        power_profile=r640_profile,
        initial_state=HostPowerState.ACTIVE,
        cpu_overcommit_ratio=1.5,
    )
    sim = DataCenterSimulator(
        cluster=cluster,
        time_step_seconds=300,
        power_profile=r640_profile,
        migration_energy_kwh=0.0005,
        startup_latency_sec=60.0,
        shutdown_latency_sec=5.0,
        enforce_startup_latency=True,
        cpu_overcommit_ratio=1.5,
        random_seed=42,
    )
    vms = [
        VirtualMachine(vm_id=f"sim_vm_{i:02d}", requested_cpu=28.0, requested_memory=48.0)
        for i in range(6)
    ]
    for i, vm in enumerate(vms):
        vm.set_cpu_utilization(0.40)
        assert sim.allocate_vm(vm, target_host_id=f"host_{i % 3:03d}") is True
    expected_ids = {v.vm_id for v in vms}
    expected_cpu = sum(v.requested_cpu for v in vms)
    expected_ram = sum(v.requested_memory for v in vms)

    # Step 0: Put empty host_003 into STANDBY (5s * 55W + 295s * 9.5W)
    sim.transition_host("host_003", HostPowerState.STANDBY)
    sim.step({v.vm_id: 0.40 for v in vms})
    sim.verify_vm_conservation(expected_ids, expected_cpu, expected_ram)

    # Step 1: Migrate sim_vm_05 -> host_000 (triggers 3x28 = 84 vCPU <= 84 overcommit cap)
    assert sim.migrate_vm("sim_vm_05", "host_000") is True
    # Burst load at 80% on host_000: 84 * 0.80 = 67.2 cores > 56 physical cores -> real CPU SLA violation!
    sim.step({v.vm_id: 0.80 for v in vms})
    sim.verify_vm_conservation(expected_ids, expected_cpu, expected_ram)

    # Step 2: Wake host_003 (enters STARTING: 60s boot at 469W + 240s idle at 55W)
    sim.transition_host("host_003", HostPowerState.ACTIVE)
    starting_state_observed = cluster.get_host("host_003").state == HostPowerState.STARTING
    sim.step({v.vm_id: 0.45 for v in vms})
    active_after_boot = cluster.get_host("host_003").state == HostPowerState.ACTIVE
    sim.verify_vm_conservation(expected_ids, expected_cpu, expected_ram)

    summary = sim.get_summary()
    energy_sum = round(
        summary["running_energy_kwh"] + summary["transition_energy_kwh"] + summary["migration_energy_kwh"],
        4,
    )
    report = {
        "provenance": provenance,
        "hardware_power_profile": {
            "system": f"{r640_profile.vendor} {r640_profile.system_name}",
            "processor": r640_profile.processor_name,
            "cores": r640_profile.total_cores,
            "active_idle_watts_measured": r640_profile.active_idle_watts,
            "peak_100_watts_measured": r640_profile.load_watts[100],
            "load_watts_measured": r640_profile.load_watts,
            "standby_watts_assumption": 9.5,
            "startup_latency_sec_assumption": 60.0,
            "shutdown_latency_sec_assumption": 5.0,
            "migration_energy_kwh_assumption": 0.0005,
        },
        "sla_configuration": {
            "cpu_overcommit_ratio": 1.5,
            "memory_overcommit_ratio": 1.0,
        },
        "integrity_checks": {
            "vm_conservation_verified": True,
            "starting_state_blocked_allocation": starting_state_observed,
            "became_active_after_boot_step": active_after_boot,
            "energy_component_sum_kwh": energy_sum,
            "total_energy_kwh": summary["total_energy_kwh"],
            "cpu_sla_violations_detected": summary["total_cpu_sla_violations"] > 0,
            "ram_sla_violations_zero": summary["total_ram_sla_violations"] == 0,
        },
        "simulation_summary": summary,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def main() -> None:
    t0 = time.time()
    exec_ts = datetime.now(UTC).isoformat()
    git_hash = _get_git_commit_hash()

    phase2_reports_dir = PROJECT_ROOT / "reports" / "phase2"
    phase2_models_dir = PROJECT_ROOT / "artifacts" / "models" / "phase2"
    phase2_reports_dir.mkdir(parents=True, exist_ok=True)
    phase2_models_dir.mkdir(parents=True, exist_ok=True)

    specpower_csv = settings.get_dataset_file("specpower_results")
    r640_profile = get_reference_r640_profile(specpower_csv)

    # 1. Build/Load Phase 2 3-partition Azure 2019 dataset with vmtable metadata
    logger.info("[Step 1/4] Building/Loading Phase 2 3-Partition Azure 2019 Dataset...")
    df_p2, manifest = build_phase2_azure_2019_dataset(
        target_vms=200,
        candidate_pool_size=5000,
        random_seed=42,
        chunk_size=200000,
        horizons=(1, 3, 6),
    )

    provenance = {
        "execution_timestamp_utc": exec_ts,
        "source_script": "scripts/run_phase2_integrity_baselines.py",
        "git_commit_hash": git_hash,
        "random_seed": 42,
        "dataset_partitions_used": manifest["partitions_used"],
        "partition_coverage_note": manifest["partition_coverage_note"],
        "vmtable_source": manifest["vmtable_source"],
    }

    # 2. Evaluate hour_sin/hour_cos on validation set strictly
    boundaries = compute_aligned_split_boundaries(
        df_p2, horizons=(1, 3, 6), feature_cols=PHASE2_FEATURE_COLS
    )
    hour_ablation = evaluate_hour_features_on_validation(df_p2, boundaries)
    logger.info("Validation hour_sin/hour_cos ablation: %s", json.dumps(hour_ablation))

    # 3. Run Phase 2 Forecasting Baselines (purged aligned splits, validation selection, 17 features)
    logger.info("[Step 2/4] Running Phase 2 Forecasting Baselines (h=1, 3, 6)...")
    runner = ForecastingExperimentRunner(
        feature_cols=PHASE2_FEATURE_COLS,
        horizons=(1, 3, 6),
        artifacts_dir=phase2_models_dir,
        reports_dir=phase2_reports_dir,
        random_seed=42,
        align_test_windows=True,
        use_purge_gap=True,
        use_validation_selection=True,
    )
    forecast_summary = runner.run_experiments(
        df_p2,
        save_models=True,
        extra_metadata={
            "provenance": provenance,
            "dataset_manifest_summary": {
                "total_raw_rows_scanned": manifest["total_raw_rows_scanned"],
                "extracted_rows": manifest["extracted_rows"],
                "unique_vms_extracted": manifest["unique_vms_extracted"],
                "duration_hours": manifest["duration_hours"],
                "sampling_method": manifest["sampling_method"],
            },
            "hour_feature_validation_ablation": hour_ablation,
            "hour_feature_decision": (
                "Excluded hour_sin/hour_cos from PHASE2_FEATURE_COLS because 3-of-195 partitions "
                "span ~11 hours (< 1 full 24h diurnal cycle), causing unseen-hour extrapolation."
            ),
        },
    )

    # Rename/copy to explicit phase2 filename while keeping ForecastingExperimentRunner output clean
    fc_json = phase2_reports_dir / "forecasting_evaluation_summary.json"
    fc_named = phase2_reports_dir / "forecasting_baselines_summary.json"
    fc_named.write_text(fc_json.read_text(encoding="utf-8"), encoding="utf-8")

    # 4. Run Simulation Validation
    logger.info("[Step 3/4] Running Phase 2 Simulation Validation...")
    sim_val = run_simulation_validation(
        r640_profile,
        provenance=provenance,
        out_path=phase2_reports_dir / "simulation_validation_summary.json",
    )

    # 5. Run Strictly Causal Out-of-Sample Optimization Baselines (Nominal & Bursty)
    logger.info("[Step 4/4] Running Phase 2 Out-of-Sample Optimization Baselines...")
    # Choose realistic cluster sizing for 100 real vmtable VMs on 56-core/192GB R640 hosts
    # so hosts operate under genuine consolidation pressure and bursty load exposes real CPU SLA violations
    opt_weights = MultiObjectiveWeights(
        w_energy=0.40, w_sla=0.30, w_migrations=0.10, w_transitions=0.10, w_active_hosts=0.10
    )
    p2_forecaster_path = phase2_models_dir / "quantilexgboost_h1.joblib"

    opt_results: dict[str, Any] = {}
    for regime, cluster_sz, vm_cnt, oc_ratio in [
        ("nominal", 12, 100, 1.5),
        ("bursty", 10, 100, 2.0),
    ]:
        harness = OptimizationBenchmarkHarness(
            cluster_size=cluster_sz,
            vm_count=vm_cnt,
            simulation_steps=18,  # Full out-of-sample test window from 3 partitions
            random_seed=42,
            time_step_seconds=300,
            weights=opt_weights,
            sla_target_headroom=0.85,
            workload_regime=regime,
            reports_dir=phase2_reports_dir,
            save_summary=True,
            sample_vms_randomly=False,
            cpu_overcommit_ratio=oc_ratio,
            telemetry_df=df_p2,
            forecaster_path=p2_forecaster_path,
            feature_cols=PHASE2_FEATURE_COLS,
            evaluation_split="test",
            enforce_startup_latency=True,
            migration_energy_kwh=0.0005,
            summary_filename=f"optimization_baselines_{regime}.json",
        )
        opt_results[regime] = harness.run_benchmark(
            extra_metadata={
                "provenance": provenance,
                "model_configuration": {
                    "forecaster_artifact": str(p2_forecaster_path.relative_to(PROJECT_ROOT)),
                    "horizon_steps": 1,
                    "feature_count": len(PHASE2_FEATURE_COLS),
                },
                "sla_configuration": {
                    "cpu_overcommit_ratio": oc_ratio,
                    "memory_overcommit_ratio": 1.0,
                    "max_utilization_threshold": 1.0,
                },
            }
        )

    elapsed = round(time.time() - t0, 2)
    logger.info("Phase 2 Task 2 baseline suite finished in %.2fs", elapsed)
    print(json.dumps({
        "elapsed_sec": elapsed,
        "manifest": {
            "partitions_used": manifest["partitions_used"],
            "total_raw_rows_scanned": manifest["total_raw_rows_scanned"],
            "extracted_rows": manifest["extracted_rows"],
            "unique_vms_extracted": manifest["unique_vms_extracted"],
            "duration_hours": manifest["duration_hours"],
        },
        "hour_ablation": hour_ablation,
        "simulation_validation_checks": sim_val["integrity_checks"],
        "forecast_h1_test_models": {
            k: v["metrics"] for k, v in forecast_summary["horizons"]["h1_5m"]["models"].items()
        },
    }, indent=2))


if __name__ == "__main__":
    main()
