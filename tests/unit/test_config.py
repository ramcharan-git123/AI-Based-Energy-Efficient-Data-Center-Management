"""Unit tests for centralized configuration and path management."""

from pathlib import Path

import pytest

from backend.app.core.config import AppSettings, PowerModelConfig
from backend.app.core.exceptions import ConfigurationError, DatasetNotFoundError


@pytest.mark.unit
def test_default_config_loading(test_settings: AppSettings) -> None:
    """Verify default configuration loads correctly."""
    assert test_settings.environment in ("development", "test", "production")
    assert test_settings.dataset_dir is not None
    assert test_settings.simulation.time_step_seconds == 300
    assert test_settings.simulation.power_model.p_idle_watts == 55.0
    assert test_settings.simulation.power_model.p_max_watts == 469.0
    assert test_settings.simulation.sla.cpu_overcommit_ratio == 1.5
    assert test_settings.simulation.sla.memory_overcommit_ratio == 1.0


@pytest.mark.unit
def test_power_model_invariants() -> None:
    """Verify that idle power cannot exceed max power."""
    with pytest.raises(ConfigurationError):
        PowerModelConfig(p_idle_watts=300.0, p_max_watts=200.0)

    with pytest.raises(ConfigurationError):
        PowerModelConfig(p_idle_watts=80.0, p_max_watts=200.0, p_standby_watts=100.0)


@pytest.mark.unit
def test_dataset_file_resolver_error(tmp_path: Path) -> None:
    """Verify that attempting to resolve a non-existent dataset file raises DatasetNotFoundError."""
    custom_settings = AppSettings(dataset_dir=tmp_path)
    with pytest.raises(DatasetNotFoundError):
        custom_settings.get_dataset_file("azure_2020_sqlite", must_exist=True)


@pytest.mark.unit
def test_dataset_unknown_key(test_settings: AppSettings) -> None:
    """Verify that querying an invalid dataset key raises ConfigurationError."""
    with pytest.raises(ConfigurationError):
        test_settings.get_dataset_file("non_existent_key_12345")
