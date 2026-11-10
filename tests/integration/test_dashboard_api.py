"""Integration tests for the Dashboard REST API endpoints."""

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app


@pytest.fixture(scope="module")
def client() -> TestClient:
    """Fixture providing a synchronous TestClient for FastAPI."""
    return TestClient(app)


@pytest.mark.integration
def test_root_serves_dashboard_spa(client: TestClient) -> None:
    """Verify GET / returns 200 OK and serves the built React SPA."""
    response = client.get("/")
    assert response.status_code == 200
    assert "AI-Based Energy-Efficient Data Center Management" in response.text


@pytest.mark.integration
def test_dashboard_summary_endpoint(client: TestClient) -> None:
    """Verify /api/v1/dashboard/summary returns executive metrics and status."""
    response = client.get("/api/v1/dashboard/summary")
    assert response.status_code == 200
    data = response.json()

    assert "Completed" in data["simulation_status"]
    assert data["energy_reduction_pct"] > 0
    assert data["baseline_energy_kwh"] > 0
    assert data["simulated_energy_kwh"] > 0
    assert data["total_hosts"] == 20
    assert data["active_hosts_mean"] > 0
    assert "XGBoost" in data["forecasting_model"]
    assert "SPECpower" in data["disclaimer"]


@pytest.mark.integration
def test_dashboard_forecasting_endpoint(client: TestClient) -> None:
    """Verify /api/v1/dashboard/forecasting returns model evaluations and traces."""
    response = client.get("/api/v1/dashboard/forecasting")
    assert response.status_code == 200
    data = response.json()

    assert "metadata" in data
    assert "horizons" in data
    assert len(data["horizons"]) >= 3
    assert "h1_5m" in data["horizons"]
    assert "sample_trace" in data
    assert len(data["sample_trace"]) > 0

    first_point = data["sample_trace"][0]
    assert "step_index" in first_point
    assert "y_true" in first_point
    assert "persistence" in first_point


@pytest.mark.integration
def test_dashboard_energy_endpoint(client: TestClient) -> None:
    """Verify /api/v1/dashboard/energy returns SPECpower profiles and energy breakdowns."""
    response = client.get("/api/v1/dashboard/energy")
    assert response.status_code == 200
    data = response.json()

    assert "PowerEdge R640" in data["hardware_system"]
    assert data["active_idle_watts"] == 55.0
    assert data["max_watts"] > data["active_idle_watts"]
    assert len(data["load_curve"]) == 11
    assert "energy_breakdowns" in data
    assert len(data["energy_breakdowns"]) >= 5


@pytest.mark.integration
def test_dashboard_optimization_endpoint(client: TestClient) -> None:
    """Verify /api/v1/dashboard/optimization returns audited 5-algorithm metrics."""
    response = client.get("/api/v1/dashboard/optimization")
    assert response.status_code == 200
    data = response.json()

    assert "algorithms" in data
    algos = data["algorithms"]
    assert len(algos) == 5
    # Check that keys or algorithm names cover the 5 algorithms
    algo_names = [a["algorithm_name"] for a in algos.values()]
    assert any("Static" in name for name in algo_names)
    assert any("FFD" in name or "First Fit" in name for name in algo_names)
    assert any("BFD" in name or "Best Fit" in name for name in algo_names)
    assert any("Threshold" in name for name in algo_names)
    assert any("Predictive" in name for name in algo_names)

    assert len(data["pareto_points"]) == 5
    assert "step_timeseries" in data


@pytest.mark.integration
def test_dashboard_simulation_endpoint(client: TestClient) -> None:
    """Verify /api/v1/dashboard/simulation returns 20-host cluster topology and VMs."""
    response = client.get("/api/v1/dashboard/simulation")
    assert response.status_code == 200
    data = response.json()

    assert data["total_hosts"] == 20
    assert len(data["hosts"]) == 20
    assert data["total_vms"] == 50
    assert len(data["vms"]) == 50
    assert len(data["recent_events"]) > 0


@pytest.mark.integration
def test_dashboard_datasets_endpoint(client: TestClient) -> None:
    """Verify /api/v1/dashboard/datasets returns dataset tracks and disclaimers."""
    response = client.get("/api/v1/dashboard/datasets")
    assert response.status_code == 200
    data = response.json()

    assert len(data["tracks"]) == 3
    track_names = [t["name"] for t in data["tracks"]]
    assert any("Track A" in name for name in track_names)
    assert any("Track B" in name for name in track_names)
    assert any("Track C" in name for name in track_names)
    assert "dataset_separation_notice" in data
    assert "disclaimer" in data
