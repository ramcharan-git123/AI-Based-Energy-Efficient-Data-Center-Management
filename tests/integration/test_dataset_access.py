"""Integration tests verifying read-only accessibility of the real raw datasets."""

import pytest

from backend.app.core.config import AppSettings


@pytest.mark.integration
@pytest.mark.dataset
def test_dataset_directory_exists(test_settings: AppSettings) -> None:
    """Verify that the configured dataset directory exists and is accessible."""
    assert test_settings.dataset_dir.exists(), f"Path does not exist: {test_settings.dataset_dir}"
    assert test_settings.dataset_dir.is_dir()


@pytest.mark.integration
@pytest.mark.dataset
def test_azure_2020_sqlite_exists(test_settings: AppSettings) -> None:
    """Verify that the Azure 2020 SQLite database is present and non-empty."""
    sqlite_file = test_settings.get_dataset_file("azure_2020_sqlite")
    assert sqlite_file.exists()
    assert sqlite_file.stat().st_size > 100 * 1024 * 1024  # > 100 MB


@pytest.mark.integration
@pytest.mark.dataset
def test_specpower_benchmark_file_exists(test_settings: AppSettings) -> None:
    """Verify that the SPECpower CSV file is present and non-empty."""
    specpower_file = test_settings.get_dataset_file("specpower_results")
    assert specpower_file.exists()
    assert specpower_file.stat().st_size > 1 * 1024 * 1024  # > 1 MB


@pytest.mark.integration
@pytest.mark.dataset
def test_azure_2019_vmtable_exists(test_settings: AppSettings) -> None:
    """Verify that the Azure 2019 vmtable compressed file is present and non-empty."""
    vmtable_file = test_settings.get_dataset_file("azure_2019_vmtable")
    assert vmtable_file.exists()
    assert vmtable_file.stat().st_size > 200 * 1024 * 1024  # > 200 MB


@pytest.mark.integration
@pytest.mark.dataset
def test_raw_files_read_only_access(test_settings: AppSettings) -> None:
    """Verify that files are read without write mode permissions."""
    specpower_file = test_settings.get_dataset_file("specpower_results")
    # Verify file can be opened for reading
    with open(specpower_file, encoding="utf-8", errors="replace") as f:
        first_line = f.readline()
        assert len(first_line) > 0
