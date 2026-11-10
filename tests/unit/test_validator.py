"""Unit tests for DatasetValidationEngine formatting and report generation."""

import pytest

from ml.data.validator import DatasetValidationEngine


@pytest.mark.unit
def test_validator_markdown_formatting() -> None:
    """Verify that validation report formatting produces valid markdown."""
    validator = DatasetValidationEngine()
    mock_report = {
        "report_timestamp": "2026-11-10T12:00:00Z",
        "raw_dataset_source_directory": "D:\\MockData",
        "isolation_enforcement": {
            "cross_dataset_joining_prohibited": True,
            "reason": "Test isolation explanation",
        },
        "tracks": {
            "track_a_azure_2020": {
                "file_name": "mock.sqlite",
                "file_size_mb": 10.0,
                "status": "VALID",
                "tables": {
                    "vm": {"record_count": 100, "columns": ["vmId"], "primary_keys": ["vmId"]}
                },
                "resource_normalization": {
                    "normalized_core_range": [0.01, 0.5],
                    "normalized_memory_range": [0.01, 0.5],
                    "is_ratio_bounded_0_1": True,
                },
                "quality_warnings": ["Test warning A"],
            },
            "track_b_azure_2019": {
                "total_files_matching": 1,
                "status": "VALID",
                "five_minute_interval_confirmed_all_files": True,
                "files_audit": [
                    {
                        "file_name": "mock_cpu.csv.gz",
                        "size_mb": 5.0,
                        "start_timestamp_seconds": 0,
                        "is_five_minute_interval": True,
                        "valid_readings_pct": 100.0,
                    }
                ],
                "sample_audit": {
                    "file_analyzed_deeply": "mock_cpu.csv.gz",
                    "records_sampled": 100,
                    "unique_vms_in_sample": 10,
                    "cpu_utilization_range": [5.0, 95.0],
                    "anomalous_records_count": 0,
                },
                "quality_warnings": [],
            },
            "track_c_specpower": {
                "file_name": "mock_specpower.csv",
                "file_size_mb": 1.0,
                "status": "VALID",
                "total_verified_profiles": 50,
                "distinct_hardware_vendors": 5,
                "top_vendors_by_profile_count": {"Dell": 20, "HPE": 15},
                "invariants_verified": {
                    "all_positive_idle_power": True,
                    "all_peak_exceeds_idle": True,
                },
                "quality_warnings": [],
            },
        },
    }

    md_output = validator._format_markdown_report(mock_report)
    assert "# Dataset Validation and Quality Audit Report" in md_output
    assert "Cross-Dataset Joining Prohibited" in md_output
    assert "Track A: Azure 2020" in md_output
    assert "Track B: Azure 2019" in md_output
    assert "Track C: SPECpower" in md_output
    assert "**Dell:** 20" in md_output
