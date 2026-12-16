"""Tests for the centralized experiment service."""

import json
from uuid import uuid4

import pandas as pd
import pytest
from pydantic import ValidationError

from backend.app.schemas.experiments import ExperimentRunRequest, ExperimentRunResponse
from backend.app.services import experiment_service as experiment_service_module
from backend.app.services.experiment_service import ExperimentService


def test_experiment_dataset_inventory_is_explicit(tmp_path):
    service = ExperimentService(history_dir=tmp_path)
    inventory = service.list_datasets()
    datasets = {item["name"]: item for item in inventory["datasets"]}

    assert "azure_2019_processed" in datasets
    assert "azure_2019_expanded_cohort_a" in datasets
    assert "azure_2019_expanded_cohort_b" in datasets
    assert "azure_2020_available" in datasets
    assert datasets["synthetic"]["kind"] == "synthetic"
    assert datasets["synthetic"]["available"] is True


def test_azure2020_conversion_is_transparent(tmp_path):
    service = ExperimentService(history_dir=tmp_path)
    inventory = service.list_datasets()
    azure2020 = next(item for item in inventory["datasets"] if item["name"] == "azure_2020_available")
    if azure2020["supported"]:
        df, dataset = service._load_telemetry(
            "azure_2020_available",
            vm_count=3,
            simulation_steps=2,
            host_cpu_capacity=56.0,
            host_memory_capacity=256.0,
        )
        assert df is not None and len(df) == df["vm_id"].nunique() * 2
        assert {"vm_id", "step_index", "avg_cpu", "vm_vcpu", "vm_ram_gb"}.issubset(df.columns)
        assert "100% of each VM's requested CPU" in dataset["preprocessing"]
    else:
        assert azure2020["available"] is True
        assert "machineId" in azure2020["missing_reason"]
        response = service.run(
            ExperimentRunRequest(
                dataset_name="azure_2020_available",
                vm_count=1,
                simulation_steps=1,
                runs=1,
                algorithms=["StaticAllocation"],
            )
        )
        assert response.status == "failed"
        assert "machineId" in response.limitations[0]


def test_research_baselines_do_not_claim_published_reproduction():
    baselines = ExperimentService.research_baselines()["baselines"]
    assert baselines
    locally_reproduced = [item for item in baselines if item["locally_reproduced"]]
    published_references = [item for item in baselines if item["baseline_type"] == "published-reference"]
    assert locally_reproduced
    assert published_references
    assert all(item["locally_reproduced"] is False for item in published_references)


def test_multi_run_aggregate_uses_all_completed_runs():
    runs = [
        {"seed": 42, "algorithms": {
            "StaticAllocation": {"total_energy_kwh": 10.0, "migration_count": 0, "active_hosts_mean": 20.0},
            "Predictive Energy-Aware (Proposed)": {"total_energy_kwh": 8.0, "migration_count": 4, "active_hosts_mean": 12.0},
        }},
        {"seed": 43, "algorithms": {
            "StaticAllocation": {"total_energy_kwh": 12.0, "migration_count": 0, "active_hosts_mean": 20.0},
            "Predictive Energy-Aware (Proposed)": {"total_energy_kwh": 10.0, "migration_count": 6, "active_hosts_mean": 14.0},
        }},
    ]
    aggregate, details = ExperimentService._aggregate_run_results(runs)

    assert aggregate["StaticAllocation"]["total_energy_kwh"] == 11.0
    assert aggregate["Predictive Energy-Aware (Proposed)"]["total_energy_kwh"] == 9.0
    assert details["StaticAllocation"]["total_energy_kwh"]["std"] > 0
    assert details["Predictive Energy-Aware (Proposed)"]["migration_count"]["mean"] == 5.0


def test_insights_report_energy_ties_without_selecting_a_single_winner(tmp_path):
    service = ExperimentService(history_dir=tmp_path)
    insights = service._insights({
        "Best Fit Decreasing (BFD)": {"algorithm_name": "Best Fit Decreasing (BFD)", "total_energy_kwh": 1.0},
        "Predictive Energy-Aware (Proposed)": {
            "algorithm_name": "Predictive Energy-Aware (Proposed)",
            "total_energy_kwh": 1.0,
            "sla_violation_count": 0,
            "migration_count": 0,
        },
        "Predictive Energy-Aware (Legacy)": {
            "algorithm_name": "Predictive Energy-Aware (Legacy)",
            "total_energy_kwh": 1.0,
            "sla_violation_count": 0,
            "migration_count": 0,
        },
        "StaticAllocation": {"algorithm_name": "StaticAllocation", "total_energy_kwh": 2.0},
    })

    assert any(
        "Lowest mean energy among zero-SLA methods was tied between" in insight
        for insight in insights
    )


def test_insights_distinguish_measured_forecasts_from_fallback():
    insights = ExperimentService()._insights(
        {
            "Predictive Energy-Aware (Proposed)": {
                "algorithm_name": "Predictive Energy-Aware (Proposed)",
                "total_energy_kwh": 1.0,
                "sla_violation_count": 0,
                "migration_count": 2,
            },
            "Predictive Energy-Aware (Legacy)": {
                "algorithm_name": "Predictive Energy-Aware (Legacy)",
                "total_energy_kwh": 1.1,
                "sla_violation_count": 0,
                "migration_count": 3,
            },
        },
        fallback_used=False,
    )

    assert any("Measured model forecasts were used" in insight for insight in insights)


def test_insights_exclude_sla_violating_energy_from_acceptable_winner():
    insights = ExperimentService()._insights(
        {
            "Predictive Energy-Aware (Proposed)": {
                "algorithm_name": "Predictive Energy-Aware (Proposed)",
                "total_energy_kwh": 0.5,
                "sla_violation_count": 1,
                "migration_count": 2,
            },
            "First Fit Decreasing (FFD)": {
                "algorithm_name": "First Fit Decreasing (FFD)",
                "total_energy_kwh": 0.8,
                "sla_violation_count": 0,
                "migration_count": 5,
            },
        }
    )

    assert any("Lowest mean energy among zero-SLA methods: First Fit Decreasing" in insight
               for insight in insights)
    assert any("its energy result is infeasible" in insight for insight in insights)


def test_experiment_history_and_failed_result_persist(tmp_path):
    service = ExperimentService(history_dir=tmp_path)
    response = service.run(
        ExperimentRunRequest(
            dataset_name="synthetic",
            cluster_size=2,
            vm_count=2,
            simulation_steps=1,
            runs=1,
            algorithms=["StaticAllocation"],
        )
    )

    assert response.status == "completed"
    assert response.aggregate_statistics
    stored = tmp_path / f"{response.experiment_id}.json"
    assert stored.exists()
    assert json.loads(stored.read_text(encoding="utf-8"))["experiment_id"] == response.experiment_id

    history = service.history()
    assert len(history.experiments) == 1
    report = service.report(response.experiment_id)
    assert report["experiment"]["algorithms"] == response.algorithms
    assert report["experiment"]["aggregate_statistics"] == response.aggregate_statistics
    assert report["charts"]["mean_energy_kwh"]


def test_get_reads_history_for_a_valid_uuid(tmp_path):
    service = ExperimentService(history_dir=tmp_path)
    experiment_id = str(uuid4())
    expected = ExperimentRunResponse(
        experiment_id=experiment_id,
        status="completed",
        started_at="2026-01-01T00:00:00+00:00",
        completed_at="2026-01-01T00:00:01+00:00",
        dataset={},
        configuration={},
        algorithms={},
        step_timeseries={},
        metadata={},
    )
    (tmp_path / f"{experiment_id}.json").write_text(
        expected.model_dump_json(),
        encoding="utf-8",
    )

    assert service.get(experiment_id) == expected


def test_get_rejects_malformed_experiment_id(tmp_path):
    service = ExperimentService(history_dir=tmp_path)

    with pytest.raises(ValueError, match="must be a UUID"):
        service.get("not-a-uuid")


def test_get_rejects_path_traversal_attempts(tmp_path):
    service = ExperimentService(history_dir=tmp_path)

    for experiment_id in ("../outside", r"..\..\outside"):
        with pytest.raises(ValueError, match="must be a UUID"):
            service.get(experiment_id)


def test_history_logs_malformed_records_when_skipping_them(tmp_path, caplog):
    service = ExperimentService(history_dir=tmp_path)
    (tmp_path / "corrupt.json").write_text("{invalid json", encoding="utf-8")
    (tmp_path / "not-an-object.json").write_text("[]", encoding="utf-8")

    with caplog.at_level("WARNING", logger=experiment_service_module.logger.name):
        history = service.history()

    assert history.experiments == []
    assert "Skipping malformed experiment history record corrupt.json" in caplog.text
    assert "Skipping malformed experiment history record not-an-object.json" in caplog.text


def test_synthetic_workload_is_reproducible_and_seed_sensitive():
    request = ExperimentRunRequest(
        dataset_name="synthetic",
        vm_count=3,
        simulation_steps=4,
    )

    seed_42 = ExperimentService._synthetic_telemetry(request, 42)
    repeat_seed_42 = ExperimentService._synthetic_telemetry(request, 42)
    seed_43 = ExperimentService._synthetic_telemetry(request, 43)

    assert seed_42.equals(repeat_seed_42)
    assert not seed_42.equals(seed_43)
    assert ExperimentService._telemetry_sha256(seed_42) == ExperimentService._telemetry_sha256(
        repeat_seed_42
    )
    assert ExperimentService._telemetry_sha256(seed_42) != ExperimentService._telemetry_sha256(
        seed_43
    )


def test_validation_split_is_restricted_to_azure_2019():
    with pytest.raises(ValidationError, match="Validation split evaluation"):
        ExperimentRunRequest(
            dataset_name="synthetic",
            evaluation_split="validation",
        )


def test_expanded_azure_cohort_is_loaded_with_manifest_provenance(tmp_path, monkeypatch):
    monkeypatch.setattr(experiment_service_module.settings, "base_dir", tmp_path)
    expanded_dir = tmp_path / "data" / "processed" / "phase2" / "expanded_10part"
    expanded_dir.mkdir(parents=True)
    partitions = [
        {"filename": f"trace_data_vm_cpu_readings-file-{index}-of-195.csv.gz", "sha256": f"hash-{index}"}
        for index in range(1, 11)
    ]
    (expanded_dir / "manifest.json").write_text(
        json.dumps({
            "validation": {
                "summary": {
                    "all_partitions_readable": True,
                    "all_partitions_monotonic": True,
                    "all_boundaries_continuous": True,
                    "all_deltas_300s": True,
                    "total_duplicate_ts_vm": 0,
                    "vmtable_unmatched_vms": 0,
                },
                "partitions": partitions,
            },
            "cohorts": {
                "cohort_a_representative": {
                    "parquet_file": "cohort_a_representative.parquet",
                    "stats": {"rows": 4},
                },
                "cohort_b_high_cpu_bursty": {
                    "parquet_file": "cohort_b_high_cpu_bursty.parquet",
                    "stats": {"rows": 4},
                },
            },
        }),
        encoding="utf-8",
    )
    cohort = pd.DataFrame({
        "vm_id": ["vm-a", "vm-a", "vm-b", "vm-b"],
        "step_index": [0, 1, 0, 1],
        "avg_cpu": [10.0, 20.0, 30.0, 40.0],
        "vm_vcpu": [2.0] * 4,
        "vm_ram_gb": [8.0] * 4,
    })
    cohort.to_parquet(expanded_dir / "cohort_a_representative.parquet", index=False)
    cohort.to_parquet(expanded_dir / "cohort_b_high_cpu_bursty.parquet", index=False)

    service = ExperimentService(history_dir=tmp_path / "history")
    inventory = {item["name"]: item for item in service.list_datasets()["datasets"]}
    loaded, provenance = service._load_telemetry(
        "azure_2019_expanded_cohort_a",
        vm_count=2,
        simulation_steps=1,
        host_cpu_capacity=56.0,
        host_memory_capacity=192.0,
    )

    assert inventory["azure_2019_expanded_cohort_a"]["supported"] is True
    assert loaded is not None and len(loaded) == 4
    assert provenance["source_partitions"] == [item["filename"] for item in partitions]
    assert provenance["source_partition_sha256s"][partitions[-1]["filename"]] == "hash-10"


def test_proposed_migration_penalty_is_configurable():
    request = ExperimentRunRequest(
        dataset_name="synthetic",
        migration_penalty_factor=2.5,
        algorithms=["Predictive Energy-Aware (Proposed)"],
    )

    optimizer = ExperimentService._algorithm_instances(request)[0]

    assert optimizer.migration_penalty_factor == 2.5


def test_aggregate_run_results_sums_decision_reasons_across_seeds():
    runs = [
        {
            "algorithms": {
                "Proposed": {
                    "total_energy_kwh": 1.0,
                    "metadata": {"decision_reason_counts": {"migration:consolidate": 2}},
                },
            },
        },
        {
            "algorithms": {
                "Proposed": {
                    "total_energy_kwh": 2.0,
                    "metadata": {"decision_reason_counts": {"migration:consolidate": 3}},
                },
            },
        },
    ]

    aggregate, _ = ExperimentService._aggregate_run_results(runs)

    assert aggregate["Proposed"]["total_energy_kwh"] == 1.5
    assert aggregate["Proposed"]["metadata"]["decision_reason_counts"] == {
        "migration:consolidate": 5,
    }
    assert aggregate["Proposed"]["metadata"]["runs_aggregated"] == 2


def test_experiment_history_is_ordered_by_start_time_not_filename(tmp_path):
    service = ExperimentService(history_dir=tmp_path)
    for experiment_id, started_at in (
        ("z-older", "2026-01-01T10:00:00+00:00"),
        ("a-newer", "2026-01-02T10:00:00+00:00"),
    ):
        (tmp_path / f"{experiment_id}.json").write_text(
            json.dumps({
                "experiment_id": experiment_id,
                "status": "completed",
                "dataset": {"name": "synthetic", "version": "test"},
                "started_at": started_at,
                "completed_at": started_at,
                "configuration": {"random_seed": 1},
                "algorithms": {},
            }),
            encoding="utf-8",
        )

    history = service.history()

    assert [item.experiment_id for item in history.experiments] == ["a-newer", "z-older"]


def test_all_algorithms_run_on_independent_manual_workload_with_multi_run_statistics(tmp_path):
    service = ExperimentService(history_dir=tmp_path)
    algorithms = [
        "StaticAllocation",
        "First Fit Decreasing (FFD)",
        "Best Fit Decreasing (BFD)",
        "Threshold-Based Consolidation",
        "Predictive Energy-Aware (Original)",
        "Predictive Energy-Aware (Proposed)",
        "Predictive Energy-Aware (Legacy)",
    ]
    response = service.run(
        ExperimentRunRequest(
            dataset_name="synthetic",
            cluster_size=3,
            vm_count=4,
            simulation_steps=3,
            random_seed=42,
            runs=2,
            algorithms=algorithms,
            host_cpu_capacity=56,
            host_memory_capacity=256,
            manual_vms=[
                {
                    "vm_id": f"vm-{index}",
                    "vcpu": 2,
                    "ram_gb": 4,
                    "current_cpu_pct": 35 + index,
                    "historical_cpu_pct": [30, 32, 35, 37],
                }
                for index in range(4)
            ],
        )
    )

    assert response.status == "completed", response.limitations
    assert set(response.algorithms) == set(algorithms)
    assert len(response.run_results) == 2
    assert len(response.step_timeseries) == 2
    assert response.configuration["runs"] == 2
    assert any(
        "Proposed AI vs Legacy:" in insight and "observed-utilization fallback" in insight
        for insight in response.insights
    )
    for name in algorithms:
        stats = response.aggregate_statistics[name]
        assert stats["total_energy_kwh"]["mean"] == response.algorithms[name]["total_energy_kwh"]
        assert stats["total_energy_kwh"]["std"] >= 0
        assert "sla_violation_count" in response.algorithms[name]
        assert "mean_ram_utilization" in response.algorithms[name]
        assert "mean_ram_utilization" in stats
