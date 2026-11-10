"""Integration tests for FastAPI endpoints."""

import pytest

from backend.app.main import health_check, system_status


@pytest.mark.integration
@pytest.mark.asyncio
async def test_health_endpoint() -> None:
    """Verify health endpoint directly returns healthy status."""
    data = await health_check()
    assert data["status"] == "healthy"
    assert "version" in data


@pytest.mark.integration
@pytest.mark.asyncio
async def test_system_status_endpoint() -> None:
    """Verify /api/v1/status reports operational status and dataset accessibility."""
    data = await system_status()
    assert data["status"] == "operational"
    assert data["phase"] == "Phase 1 Foundation"
    assert data["dataset_dir_accessible"] is True
