"""Pytest configuration and shared fixtures."""

import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import AppSettings, load_settings
from backend.app.main import app


@pytest.fixture(scope="session")
def test_settings() -> AppSettings:
    """Fixture providing loaded application settings."""
    return load_settings()


@pytest.fixture(scope="session")
def api_client() -> TestClient:
    """Fixture providing a synchronous test client for FastAPI."""
    return TestClient(app)
