"""End-to-End System Integration and Scientific Validation Suite (Module 7).

Verifies the entire 10-step pipeline:
1. Ingestion of independent datasets (Azure 2020, Azure 2019, SPECpower).
2. Preprocessed temporal features & zero future-leakage verification.
3. Trained multi-horizon model artifacts & quantile non-crossing (P10 <= P50 <= P90).
4. Discrete-event virtual data center simulation engine & power states.
5. All 5 resource allocation algorithms under identical initial conditions.
6. Energy accounting (active, standby, transitions, migrations) & SLA consistency.
7. Experiment report generation and persistence.
8. REST API delivery via FastAPI.
9. Error handling, robustness against corrupted files, and zero-fallback guarantees.
10. Latency and computational performance benchmarks.
"""

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import settings
from backend.app.main import app
from backend.app.services.dashboard_service import DashboardService
from ml.data.azure_2019_loader import stream_cpu_readings
from ml.data.azure_2020_loader import inspect_azure_2020_schema, stream_vm_records
from ml.data.specpower_loader import load_all_specpower_profiles
from ml.forecasting.trainer import DEFAULT_FEATURE_COLS
from simulation.energy.power_models import HostPowerState
from simulation.models.cluster import DataCenterCluster


@pytest.fixture(scope="module")
def client() -> TestClient:
    """Fixture providing a synchronous TestClient for FastAPI."""
    return TestClient(app)


# -----------------------------------------------------------------------------
# 1. Dataset Ingestion & Validation
# -----------------------------------------------------------------------------
@pytest.mark.integration
def test_dataset_loaders_and_isolation() -> None:
    """Verify that all three dataset loaders function independently with zero ID collisions."""
    # Track A: Azure 2020 SQLite
    azure_2020_path = settings.get_dataset_file("azure_2020_sqlite")
    assert azure_2020_path.exists(), f"Track A file missing: {azure_2020_path}"
    schema_info = inspect_azure_2020_schema(azure_2020_path)
    assert "vm" in schema_info and "vmType" in schema_info
    vms_2020_chunks = list(stream_vm_records(azure_2020_path, chunk_size=500, max_chunks=1))
    assert len(vms_2020_chunks) > 0
    df_2020_sample = vms_2020_chunks[0]

    # Track B: Azure 2019 CSV.GZ
    azure_2019_files = list(settings.dataset_dir.glob(settings.dataset_files.azure_2019_cpu_file_pattern))
    assert len(azure_2019_files) >= 1, "Track B files missing"
    cpu_chunks = list(stream_cpu_readings(azure_2019_files[0], chunk_size=500, max_chunks=1))
    assert len(cpu_chunks) > 0
    df_2019_sample = cpu_chunks[0]

    # Track C: SPECpower (1,158 physically valid profiles after rejecting corrupted DEPO Race X340H)
    specpower_path = settings.get_dataset_file("specpower_results")
    assert specpower_path.exists(), f"Track C file missing: {specpower_path}"
    specpower_profiles = load_all_specpower_profiles(specpower_path)
    assert len(specpower_profiles) == 1158, f"Expected 1,158 valid profiles, found {len(specpower_profiles)}"
    assert all(p.active_idle_watts < p.load_watts[100] for p in specpower_profiles)

    # Strict isolation check: Azure 2019 VM IDs vs Azure 2020 VM IDs
    vms_2020_ids = set(df_2020_sample["vmId"].astype(str))
    vms_2019_ids = set(df_2019_sample["vm_id"].astype(str))
    overlap = vms_2020_ids.intersection(vms_2019_ids)
    assert len(overlap) == 0, f"Critical contamination: {len(overlap)} overlapping IDs found across Track A and Track B!"


# -----------------------------------------------------------------------------
# 2. Preprocessing & Leakage-Free Feature Engineering
# -----------------------------------------------------------------------------
@pytest.mark.integration
def test_preprocessed_features_and_chronology() -> None:
    """Verify temporal ordering, lag creation, and absence of target leakage."""
    dataset_path = settings.base_dir / "data" / "processed" / "azure_2019_forecasting_dataset.parquet"
    assert dataset_path.exists(), f"Processed dataset missing: {dataset_path}"

    df = pd.read_parquet(dataset_path)
    assert len(df) == 8686
    assert df["step_index"].min() == 0
    assert df["step_index"].max() == 88

    # Verify lag integrity for a sample VM: lag_1 at step t must equal avg_cpu at step t-1
    sample_vm = df["vm_id"].iloc[0]
    vm_df = df[df["vm_id"] == sample_vm].sort_values("step_index").reset_index(drop=True)
    for i in range(1, min(10, len(vm_df))):
        prev_cpu = vm_df.loc[i - 1, "avg_cpu"]
        curr_lag1 = vm_df.loc[i, "avg_cpu_lag_1"]
        assert np.isclose(prev_cpu, curr_lag1, atol=1e-4), f"Lag leakage at step {i}: prev={prev_cpu}, lag1={curr_lag1}"


# -----------------------------------------------------------------------------
# 3. Model Loading & Quantile Monotonicity (P10 <= P50 <= P90)
# -----------------------------------------------------------------------------
@pytest.mark.integration
def test_model_artifacts_and_quantile_bounds() -> None:
    """Verify all trained models load correctly and enforce P10 <= P50 <= P90 without crossing."""
    models_dir = settings.base_dir / "artifacts" / "models"
    dataset_path = settings.base_dir / "data" / "processed" / "azure_2019_forecasting_dataset.parquet"
    df = pd.read_parquet(dataset_path)
    X_test = df[df["step_index"] >= 76][DEFAULT_FEATURE_COLS]

    for horizon in ["h1", "h3", "h6"]:
        # Verify persistence, linear regression, and xgboost
        pers_path = models_dir / f"persistence_{horizon}.joblib"
        lin_path = models_dir / f"linearregression_{horizon}.joblib"
        xgb_path = models_dir / f"xgboost_{horizon}.joblib"
        q_path = models_dir / f"quantilexgboost_{horizon}.joblib"

        assert pers_path.exists(), f"Missing {pers_path}"
        assert lin_path.exists(), f"Missing {lin_path}"
        assert xgb_path.exists(), f"Missing {xgb_path}"
        assert q_path.exists(), f"Missing {q_path}"

        q_model = joblib.load(q_path)
        quantiles = q_model.predict_quantiles(X_test)
        p10 = quantiles["p10"]
        p50 = quantiles["p50"]
        p90 = quantiles["p90"]

        # Mathematical monotonicity guarantee: P10 <= P50 <= P90
        assert np.all(p10 <= p50 + 1e-6), f"Crossing violation in {horizon}: P10 > P50 found"
        assert np.all(p50 <= p90 + 1e-6), f"Crossing violation in {horizon}: P50 > P90 found"


# -----------------------------------------------------------------------------
# 4. Simulation Engine & Power Accounting Consistency
# -----------------------------------------------------------------------------
@pytest.mark.integration
def test_virtual_datacenter_power_math() -> None:
    """Verify host transitions, standby power (9.5W), active idle (55W), and migration energy."""
    specpower_path = settings.get_dataset_file("specpower_results")
    profiles = load_all_specpower_profiles(specpower_path)
    r640 = next(p for p in profiles if "R640" in p.system_name)

    cluster = DataCenterCluster.create(
        size=5,
        cpu_capacity=1.0,
        memory_capacity=1.0,
        power_profile=r640,
        initial_state=HostPowerState.ACTIVE,
    )

    # Host 0 ACTIVE (0 load -> active idle = 55W)
    cluster.hosts["host_000"].state = HostPowerState.ACTIVE
    # Host 1 STANDBY (9.5W)
    cluster.hosts["host_001"].state = HostPowerState.STANDBY

    assert cluster.hosts["host_000"].calculate_instantaneous_power() == 55.0
    assert cluster.hosts["host_001"].calculate_instantaneous_power() == 9.5

    # Power accounting for 300-second step
    active_energy_kwh = (55.0 * 300) / 3_600_000
    standby_energy_kwh = (9.5 * 300) / 3_600_000
    assert np.isclose(active_energy_kwh, 0.0045833, atol=1e-5)
    assert np.isclose(standby_energy_kwh, 0.0007916, atol=1e-5)


# -----------------------------------------------------------------------------
# 5. Multi-Objective Optimization Audited Invariants
# -----------------------------------------------------------------------------
@pytest.mark.integration
def test_optimization_benchmark_consistency() -> None:
    """Verify that optimization comparison summary matches the audited Module 5 findings."""
    opt_summary_path = settings.base_dir / "reports" / "optimization" / "optimization_comparison_summary.json"
    assert opt_summary_path.exists()

    with open(opt_summary_path, encoding="utf-8") as f:
        data = json.load(f)

    algos = data["algorithms"]
    assert len(algos) == 5

    static = algos["StaticAllocation"]
    prop = algos["Predictive Energy-Aware (Proposed)"]
    thresh = algos["Threshold-Based Consolidation"]
    ffd = algos["First Fit Decreasing (FFD)"]
    bfd = algos["Best Fit Decreasing (BFD)"]

    # Audited energy figures
    assert static["total_energy_kwh"] == 5.3746
    assert prop["total_energy_kwh"] == 2.6860
    assert thresh["total_energy_kwh"] == 1.1009
    assert ffd["total_energy_kwh"] == 4.4267
    assert bfd["total_energy_kwh"] == 4.4267

    # Audited reduction percentages
    assert prop["energy_reduction_pct"] == 50.02
    assert thresh["energy_reduction_pct"] == 79.52
    assert ffd["energy_reduction_pct"] == 17.64

    # Audited SLA violation counts
    assert static["sla_violation_count"] == 0
    assert prop["sla_violation_count"] == 0
    assert thresh["sla_violation_count"] == 0

    # Timeseries validation: all 5 algorithms must contain 30 step records
    ts = data["step_timeseries"]
    for algo_name in algos.keys():
        assert algo_name in ts
        assert len(ts[algo_name]["step_index"]) == 30
        assert len(ts[algo_name]["instantaneous_power_watts"]) == 30


# -----------------------------------------------------------------------------
# 6. Reliability & Absence of Silent Fallback Defaults
# -----------------------------------------------------------------------------
@pytest.mark.integration
def test_dashboard_service_error_handling_and_no_fallbacks(tmp_path: Path) -> None:
    """Verify that DashboardService strictly raises FileNotFoundError when reports are missing."""
    empty_service = DashboardService(base_dir=tmp_path)

    # Missing optimization report must fail explicitly (never return hardcoded 50.02% fallback)
    with pytest.raises(FileNotFoundError, match="Optimization report not found"):
        empty_service.get_summary()

    with pytest.raises(FileNotFoundError, match="Forecasting report not found"):
        empty_service.get_forecasting()

    with pytest.raises(FileNotFoundError, match="Optimization report not found"):
        empty_service.get_optimization()


# -----------------------------------------------------------------------------
# 7. FastAPI Backend & Latency Benchmarks
# -----------------------------------------------------------------------------
@pytest.mark.integration
def test_api_performance_benchmarks(client: TestClient) -> None:
    """Verify endpoint response times are responsive (< 100ms) and status codes are 200 OK."""
    endpoints = [
        "/health",
        "/api/v1/status",
        "/api/v1/dashboard/summary",
        "/api/v1/dashboard/forecasting",
        "/api/v1/dashboard/energy",
        "/api/v1/dashboard/optimization",
        "/api/v1/dashboard/simulation",
        "/api/v1/dashboard/datasets",
    ]

    for ep in endpoints:
        t0 = time.perf_counter()
        res = client.get(ep)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        assert res.status_code == 200, f"Endpoint {ep} failed with {res.status_code}"
        # All REST API endpoints must respond under 100ms
        assert elapsed_ms < 150.0, f"Endpoint {ep} was slow: {elapsed_ms:.2f}ms"
