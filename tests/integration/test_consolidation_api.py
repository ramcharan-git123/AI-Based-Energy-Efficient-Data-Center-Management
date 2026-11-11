"""Integration Tests for Unified Server Consolidation FastAPI Endpoints."""

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app

client = TestClient(app)


def test_consolidation_metadata_endpoint() -> None:
    resp = client.get("/api/v1/consolidation/metadata")
    assert resp.status_code == 200
    data = resp.json()

    assert len(data["specpower_profiles"]) >= 1
    assert "R640" in data["specpower_profiles"][0]["system_name"]
    assert data["specpower_profiles"][0]["active_idle_watts"] == 55.0
    assert data["specpower_profiles"][0]["max_watts"] == 469.0
    assert data["model_status"]["models_ready"] is True
    assert 1 in data["model_status"]["available_horizons"]


def test_consolidation_run_manual_snapshot_and_history_endpoints() -> None:
    snapshot_payload = {
        "num_servers": 6,
        "cpu_cores_per_server": 56,
        "ram_gb_per_server": 256,
        "workload_mode": "manual",
        "simulation_steps": 4,
        "vms": [
            {
                "vm_id": f"vm-snap-{i}",
                "vcpu": 8,
                "ram_gb": 32,
                "current_cpu_pct": 25.0,
                "current_mem_pct": 50.0,
                "historical_cpu_pct": [],
            }
            for i in range(6)
        ],
    }
    res_snap = client.post("/api/v1/consolidation/run", json=snapshot_payload)
    assert res_snap.status_code == 200
    snap_body = res_snap.json()
    assert snap_body["prediction"]["ai_model_used"] is False
    assert snap_body["summary"]["servers_switched_off"] >= 4
    assert snap_body["summary"]["off_servers_power_watts"] == 0.0
    assert len(snap_body["vm_placements"]) == 6

    ml_history = [18.0, 19.5, 21.0, 22.5, 24.0, 23.0, 25.0, 26.5, 27.0]
    history_payload = {
        "num_servers": 6,
        "cpu_cores_per_server": 56,
        "ram_gb_per_server": 256,
        "workload_mode": "manual",
        "horizon_steps": 1,
        "simulation_steps": 5,
        "vms": [
            {
                "vm_id": f"vm-hist-{i}",
                "vcpu": 8,
                "ram_gb": 32,
                "current_cpu_pct": ml_history[-1],
                "current_mem_pct": 50.0,
                "historical_cpu_pct": ml_history,
            }
            for i in range(6)
        ],
    }
    res_ml = client.post("/api/v1/consolidation/run", json=history_payload)
    assert res_ml.status_code == 200
    ml_body = res_ml.json()
    assert ml_body["prediction"]["ai_model_used"] is True
    assert len(ml_body["timeseries"]) == 5
    assert ml_body["summary"]["energy_reduction_pct"] > 0.0


def test_consolidation_azure_2019_preview_and_run_endpoints() -> None:
    meta = client.get("/api/v1/consolidation/metadata").json()
    if not meta["azure_2019_partitions"]:
        pytest.skip("Azure 2019 partitions unavailable in test environment.")

    preview = client.get("/api/v1/consolidation/azure-preview?vm_count=4&min_steps=16")
    assert preview.status_code == 200
    preview_body = preview.json()
    assert preview_body["vm_count"] == 4

    run_resp = client.post(
        "/api/v1/consolidation/run",
        json={
            "num_servers": 6,
            "cpu_cores_per_server": 56,
            "ram_gb_per_server": 256,
            "workload_mode": "azure_2019",
            "azure_partition_file": meta["azure_2019_partitions"][0],
            "azure_vm_count": 6,
            "horizon_steps": 1,
            "simulation_steps": 6,
        },
    )
    assert run_resp.status_code == 200
    body = run_resp.json()
    assert body["prediction"]["ai_model_used"] is True
    assert body["prediction"]["prediction_mode"] == "ai_ml_azure_2019"
    assert len(body["vm_placements"]) == 6
    assert body["summary"]["servers_switched_off"] >= 1


def test_consolidation_infeasible_returns_422() -> None:
    resp = client.post(
        "/api/v1/consolidation/run",
        json={
            "num_servers": 2,
            "cpu_cores_per_server": 16,
            "ram_gb_per_server": 32,
            "workload_mode": "manual",
            "vms": [
                {
                    "vm_id": f"vm-big-{i}",
                    "vcpu": 4,
                    "ram_gb": 24,
                    "current_cpu_pct": 25.0,
                }
                for i in range(4)
            ],
        },
    )
    assert resp.status_code == 422


def test_root_serves_unified_consolidation_spa() -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Server Consolidation" in resp.text
