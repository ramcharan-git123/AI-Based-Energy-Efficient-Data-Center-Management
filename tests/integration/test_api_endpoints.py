"""Integration tests for FastAPI endpoints."""

import pytest
from fastapi.testclient import TestClient


@pytest.mark.integration
def test_health_endpoint(api_client: TestClient) -> None:
    """Verify /health returns HTTP 200 and healthy status."""
    response = api_client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "version" in data


@pytest.mark.integration
def test_system_status_endpoint(api_client: TestClient) -> None:
    """Verify /api/v1/status reports operational status and dataset accessibility."""
    response = api_client.get("/api/v1/status")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "operational"
    assert data["phase"] == "Phase 1 Foundation"
    assert data["dataset_dir_accessible"] is True
