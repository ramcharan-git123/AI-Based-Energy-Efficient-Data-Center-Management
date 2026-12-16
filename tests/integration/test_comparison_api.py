from __future__ import annotations

from typing import Any

import pytest

from backend.app.main import app
from backend.app.schemas.comparison import ComparisonRunRequest
from backend.app.schemas.consolidation import ConsolidationRunRequest
from backend.app.services.comparison_service import ComparisonService
from backend.app.services.consolidation_service import ConsolidationService
from backend.app.services.phase2_operations import run_phase2_optimization
from ml.data.specpower_loader import get_reference_r640_profile
from ml.forecasting.data import PHASE2_FEATURE_COLS
from optimization.consolidation_engine import VMWorkloadSpec


def _feature_vector() -> dict[str, float]:
    values = {name: 20.0 for name in PHASE2_FEATURE_COLS}
    values.update(
        {
            "avg_cpu": 25.0,
            "min_cpu": 15.0,
            "max_cpu": 35.0,
            "cpu_delta_1": 2.0,
            "cpu_spread": 20.0,
            "peak_to_avg_ratio": 1.4,
        }
    )
    return values


def _request() -> ComparisonRunRequest:
    return ComparisonRunRequest(
        scenario=ConsolidationRunRequest(
            num_servers=2,
            cpu_cores_per_server=56.0,
            ram_gb_per_server=256.0,
            specpower_profile_id="phase1-r640",
            p_idle_watts=55.0,
            p_max_watts=469.0,
            workload_mode="manual",
            vms=[
                {
                    "vm_id": "vm-1",
                    "vcpu": 8.0,
                    "ram_gb": 16.0,
                    "current_cpu_pct": 25.0,
                    "current_mem_pct": 50.0,
                    "historical_cpu_pct": [18.0, 20.0, 22.0, 24.0, 23.0, 25.0, 25.0],
                }
            ],
            simulation_steps=2,
            time_step_seconds=300,
        )
    )


def _phase1_result(energy_kwh: float) -> dict[str, Any]:
    profile = get_reference_r640_profile()
    return {
        "summary": {
            "total_servers": 2,
            "required_active_servers": 1,
            "peak_active_servers": 1,
            "min_active_servers": 1,
            "servers_switched_off": 1,
            "servers_standby": 0,
            "total_vms": 1,
            "baseline_total_energy_kwh": energy_kwh + 0.1,
            "optimized_total_energy_kwh": energy_kwh,
            "energy_saved_kwh": 0.1,
            "energy_reduction_pct": 5.0,
            "baseline_avg_power_watts": 50.0,
            "optimized_avg_power_watts": 40.0,
            "off_servers_power_watts": 0.0,
            "baseline_sla_violations": 0,
            "optimized_sla_violations": 0,
            "sla_violation_rate_pct": 0.0,
            "sla_within_limit": True,
            "total_migrations": 0,
            "total_state_transitions": 1,
            "migration_energy_kwh": 0.0,
            "transition_energy_kwh": 0.0001,
            "execution_time_ms": 10.0,
            "simulation_steps": 1,
            "simulation_duration_minutes": 5,
        },
        "prediction": {
            "ai_model_used": True,
            "prediction_mode": "ai_ml_manual_history",
            "horizon_steps": 1,
            "horizon_minutes": 5,
            "model_names": ["XGBoost", "QuantileXGBoost"],
            "missing_features": [],
            "diagnostic_message": "test fixture",
            "comparison_strategy": "live_migration_from_identical_spread",
        },
        "hardware_profile": {
            "profile_id": "Dell Inc. | PowerEdge R640 | 56c",
            "vendor": profile.vendor,
            "system_name": profile.system_name,
            "processor_name": profile.processor_name,
            "total_cores": profile.total_cores,
            "active_idle_watts": profile.active_idle_watts,
            "max_watts": profile.load_watts[100],
            "load_watts": {str(key): value for key, value in profile.load_watts.items()},
            "is_default": False,
            "is_custom_override": False,
            "configured_cores_per_server": 56.0,
            "configured_ram_gb_per_server": 256.0,
        },
        "initial_vm_placements": [{"vm_id": "vm-1", "host_id": "host_000"}],
        "servers": [
            {
                "host_id": "host_000",
                "state": "ACTIVE",
                "vm_count": 1,
                "allocated_vm_ids": ["vm-1"],
                "cpu_capacity_cores": 56.0,
                "cpu_allocated_vcpu": 8.0,
                "cpu_used_cores": 2.0,
                "cpu_utilization_pct": 3.57,
                "ram_capacity_gb": 256.0,
                "ram_used_gb": 8.0,
                "ram_utilization_pct": 3.125,
                "power_watts": 56.0,
            },
            {
                "host_id": "host_001",
                "state": "OFF",
                "vm_count": 0,
                "allocated_vm_ids": [],
                "cpu_capacity_cores": 56.0,
                "cpu_allocated_vcpu": 0.0,
                "cpu_used_cores": 0.0,
                "cpu_utilization_pct": 0.0,
                "ram_capacity_gb": 256.0,
                "ram_used_gb": 0.0,
                "ram_utilization_pct": 0.0,
                "power_watts": 0.0,
            },
        ],
        "vm_placements": [],
        "timeseries": [
            {
                "step_index": 0,
                "time_label": "T+0m",
                "actual_cpu_pct": 25.0,
                "xgb_cpu_pct": 25.0,
                "p10_cpu_pct": 20.0,
                "p50_cpu_pct": 25.0,
                "p90_cpu_pct": 30.0,
                "baseline_power_watts": 50.0,
                "optimized_power_watts": 40.0,
                "baseline_cumulative_kwh": 0.01,
                "optimized_cumulative_kwh": energy_kwh,
                "active_servers": 1,
                "off_servers": 1,
                "optimized_step_energy_kwh": energy_kwh,
                "optimized_running_energy_kwh": energy_kwh - 0.0001,
                "optimized_migration_energy_kwh": 0.0,
                "optimized_transition_energy_kwh": 0.0001,
                "mean_cpu_utilization_pct": 3.5714,
                "mean_ram_utilization_pct": 3.125,
                "cpu_overload_host_count": 0,
                "ram_overload_host_count": 0,
            }
        ],
        "disclaimer": "Modeled only.",
    }


class _FakeEngine:
    def __init__(self, phase1_energy: float = 1.2) -> None:
        self.phase1_energy = phase1_energy
        self.r640 = get_reference_r640_profile()
        self.phase2_workload_steps: list[dict[str, float]] | None = None

    def prepare_comparison_workload(self, _config: Any) -> dict[str, Any]:
        return {
            "vm_specs": [
                VMWorkloadSpec(
                    vm_id="vm-1",
                    vcpu=8.0,
                    ram_gb=16.0,
                    current_cpu_pct=25.0,
                    current_mem_pct=50.0,
                    historical_cpu_pct=[18.0, 20.0, 22.0, 24.0, 23.0, 25.0, 25.0],
                )
            ],
            "per_vm_steps": {
                "vm-1": [
                    {
                        "actual_pct": 25.0,
                        "xgb_pct": 26.0,
                        "p10_pct": 20.0,
                        "p50_pct": 25.0,
                        "p90_pct": 30.0,
                        "p90_safe_pct": 33.0,
                    },
                    {
                        "actual_pct": 35.0,
                        "xgb_pct": 36.0,
                        "p10_pct": 30.0,
                        "p50_pct": 35.0,
                        "p90_pct": 40.0,
                        "p90_safe_pct": 44.0,
                    },
                ]
            },
            "effective_steps": 2,
            "phase2_features": {"vm-1": _feature_vector()},
            "ai_model_used": True,
            "prediction_mode": "ai_ml_manual_history",
            "model_names": ["XGBoost", "QuantileXGBoost"],
            "missing_features": [],
            "diagnostic_message": "fixture",
        }

    def comparison_initial_placement(self, _config: Any, _bundle: Any) -> dict[str, str]:
        return {"vm-1": "host_000"}

    def resolve_profile(self, *_args: Any) -> tuple[Any, bool]:
        return self.r640, False

    @staticmethod
    def _serialize_profile(profile: Any, is_default: bool = False) -> dict[str, Any]:
        return {
            "profile_id": "PowerEdge R640",
            "vendor": profile.vendor,
            "system_name": profile.system_name,
            "processor_name": profile.processor_name,
            "total_cores": profile.total_cores,
            "active_idle_watts": profile.active_idle_watts,
            "max_watts": profile.load_watts[100],
            "load_watts": {str(key): value for key, value in profile.load_watts.items()},
            "is_default": is_default,
        }

    def run_consolidation(self, _config: Any, prepared_workload: dict[str, Any]) -> dict[str, Any]:
        # A mutation in one execution must not alter the canonical Phase 2 request.
        prepared_workload["per_vm_steps"]["vm-1"][0]["actual_pct"] = 99.0
        return _phase1_result(self.phase1_energy)


class _FakeConsolidationService:
    def __init__(self, engine: _FakeEngine) -> None:
        self.engine = engine

    to_config = staticmethod(ConsolidationService.to_config)


class _FakePhase2Service:
    def __init__(
        self,
        energy_kwh: float = 1.4,
        failure: Exception | None = None,
        simulation_only: bool = True,
    ) -> None:
        self.energy_kwh = energy_kwh
        self.failure = failure
        self.simulation_only = simulation_only
        self.payload: dict[str, Any] | None = None

    def run_optimization(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.payload = payload
        if self.failure:
            raise self.failure
        self.energy_kwh = float(self.energy_kwh)
        return {
            "method": "proposed",
            "optimizer_name": "Proposed",
            "simulation_only": self.simulation_only,
            "physical_servers_modified": False,
            "is_modeled_estimate": True,
            "is_measured_energy": False,
            "feasibility_summary": {},
            "recommendations": {},
            "cluster_state": {"hosts": [], "vm_placements": []},
            "metrics": {
                "cumulative_energy_kwh": self.energy_kwh,
                "running_energy_kwh": self.energy_kwh - 0.0001,
                "migration_energy_kwh": 0.0,
                "transition_energy_kwh": 0.0001,
                "successful_migrations": 0,
                "comparison_metrics": {
                    "initial_host_count": 2,
                    "final_active_host_count": 1,
                    "peak_active_host_count": 1,
                    "mean_cpu_utilization_pct": 3.5714,
                    "mean_ram_utilization_pct": 3.125,
                    "cpu_overload_host_steps": 0,
                    "ram_overload_host_steps": 0,
                    "cpu_overload_duration_seconds": 0,
                    "ram_overload_duration_seconds": 0,
                    "empty_hosts_final": 1,
                    "powered_down_hosts_final": 1,
                },
            },
            "sla_metrics": {},
            "forecast_and_anomaly_context": {
                "vms_with_live_phase2_forecasts": 1,
                "vms_with_live_iforest_anomaly": 1,
                "vms_using_observed_fallback": 0,
            },
            "disclaimers": {},
        }


def _service(
    *,
    phase1_energy: float = 1.2,
    phase2_energy: float = 1.4,
    phase2_failure: Exception | None = None,
    phase2_simulation_only: bool = True,
) -> tuple[ComparisonService, _FakePhase2Service, _FakeEngine]:
    engine = _FakeEngine(phase1_energy)
    consolidation_service = _FakeConsolidationService(engine)
    phase2_service = _FakePhase2Service(
        phase2_energy,
        phase2_failure,
        phase2_simulation_only,
    )
    service = ComparisonService(
        consolidation_service=consolidation_service,  # type: ignore[arg-type]
        phase2_service_provider=lambda: phase2_service,  # type: ignore[arg-type]
    )
    return service, phase2_service, engine


def test_comparison_replays_identical_scenario_on_independent_copies() -> None:
    service, phase2, _engine = _service()

    result = service.run(_request())

    assert result.status == "completed"
    assert phase2.payload is not None
    assert phase2.payload["_simulation_mode"] is True
    assert phase2.payload["_include_comparison_signal_details"] is True
    assert phase2.payload["method"] == "proposed"
    assert phase2.payload["workload_steps"] == [{"vm-1": 0.25}, {"vm-1": 0.35}]
    assert phase2.payload["vms"][0]["assigned_host_id"] == "host_000"
    assert phase2.payload["vms"][0]["current_memory_utilization"] == 0.5
    assert phase2.payload["hosts"][0]["cpu_capacity_cores"] == 56.0
    assert phase2.payload["hosts"][0]["ram_capacity_gb"] == 256.0
    assert phase2.payload["hosts"][0]["cpu_overcommit_ratio"] == pytest.approx(1.0 + 8.0 / 56.0)
    assert phase2.payload["vms"][0]["features"] == _feature_vector()
    assert result.phase1.result.initial_vm_placements[0].host_id == "host_000"  # type: ignore[union-attr]
    assert result.scenario.evaluation_steps == 2
    assert result.scenario.phase2_ai_signals_used is True
    assert len(result.scenario.fingerprint) == 64


def test_comparison_preserves_signed_regression_and_zero_baseline() -> None:
    service, _phase2, _engine = _service(phase1_energy=1.2, phase2_energy=1.4)

    regression = service.run(_request())
    assert regression.comparison.energy_difference_kwh == pytest.approx(0.2)
    assert regression.comparison.energy_reduction_pct == pytest.approx(-16.6666667)
    assert "more modeled energy" in regression.comparison.interpretation

    zero_service, _zero_phase2, _zero_engine = _service(
        phase1_energy=0.0,
        phase2_energy=0.1,
    )
    zero = zero_service.run(_request())
    assert zero.comparison.energy_difference_kwh == pytest.approx(0.1)
    assert zero.comparison.energy_reduction_pct is None
    assert zero.comparison.energy_reduction_defined is False


def test_phase2_failure_is_explicit_and_does_not_claim_comparison() -> None:
    service, _phase2, _engine = _service(
        phase2_failure=RuntimeError("forecast bundle unavailable")
    )

    result = service.run(_request())

    assert result.status == "partial_failure"
    assert result.phase1.status == "completed"
    assert result.phase2.status == "failed"
    assert "forecast bundle unavailable" in (result.phase2.error or "")
    assert result.comparison.energy_difference_kwh is None
    assert result.comparison.energy_reduction_defined is False


def test_scenario_fingerprint_changes_with_input_scenario() -> None:
    service, _phase2, _engine = _service()
    first = service.run(_request())

    changed = _request()
    changed.scenario.vms[0].ram_gb = 24.0
    second = service.run(changed)

    assert first.scenario.fingerprint != second.scenario.fingerprint


def test_comparison_route_is_registered_in_the_application() -> None:
    assert "/api/v1/comparison/run" in app.openapi()["paths"]


def test_comparison_rejects_non_simulation_phase2_results() -> None:
    service, _phase2, _engine = _service(phase2_simulation_only=False)

    result = service.run(_request())

    assert result.status == "partial_failure"
    assert result.phase2.status == "failed"
    assert "simulation-only result" in (result.phase2.error or "")
    assert result.comparison.energy_difference_kwh is None


def test_comparison_does_not_exceed_phase2_cpu_overcommit_limit() -> None:
    service, phase2, _engine = _service()
    request = _request()
    request.scenario.cpu_cores_per_server = 1.0

    result = service.run(request)

    assert result.phase1.status == "completed"
    assert result.phase2.status == "failed"
    assert "maximum of 8" in (result.phase2.error or "")
    assert phase2.payload is None


def _phase2_payload(workload_steps: list[dict[str, float]] | None) -> dict[str, Any]:
    return {
        "_simulation_mode": True,
        "method": "static",
        "step_index": 0,
        "time_step_seconds": 300,
        "hosts": [
            {
                "host_id": "host-0",
                "cpu_capacity_cores": 56.0,
                "ram_capacity_gb": 256.0,
                "state": "ACTIVE",
                "cpu_overcommit_ratio": 1.5,
                "hardware_profile": "dell_r640",
                "assumed_standby_watts": 9.5,
                "assumed_low_power_watts": 12.0,
            },
            {
                "host_id": "host-1",
                "cpu_capacity_cores": 56.0,
                "ram_capacity_gb": 256.0,
                "state": "ACTIVE",
                "cpu_overcommit_ratio": 1.5,
                "hardware_profile": "dell_r640",
                "assumed_standby_watts": 9.5,
                "assumed_low_power_watts": 12.0,
            },
        ],
        "vms": [
            {
                "vm_id": "vm-1",
                "requested_cpu": 8.0,
                "requested_memory": 16.0,
                "current_cpu_utilization": 0.2,
                "current_memory_utilization": 0.5,
                "assigned_host_id": "host-0",
                "features": None,
            }
        ],
        "workload_steps": workload_steps,
        "use_live_phase2_signals": False,
        "cpu_safety_margin": 0.85,
        "upper_threshold": 0.8,
        "lower_threshold": 0.2,
        "safety_parameter": None,
        "interval_strategy": "hybrid_anomaly_cqr",
        "predictive_upper_bound_mode": "calibrated_upper",
        "idle_target_state": "OFF",
    }


def test_phase2_energy_accounts_once_for_each_workload_interval() -> None:
    result = run_phase2_optimization(
        service=None,
        payload=_phase2_payload(
            [{"vm-1": 0.2}, {"vm-1": 0.8}, {"vm-1": 0.4}]
        ),
    )

    metrics = result["metrics"]
    rows = metrics["comparison_timeseries"]
    assert [row["step_index"] for row in rows] == [0, 1, 2]
    assert all(row["step_energy_kwh"] > 0.0 for row in rows)
    assert rows[0]["step_energy_kwh"] < rows[1]["step_energy_kwh"]
    assert rows[2]["step_energy_kwh"] < rows[1]["step_energy_kwh"]
    assert sum(row["step_energy_kwh"] for row in rows) == pytest.approx(
        metrics["cumulative_energy_kwh"], abs=2e-6
    )
    assert result["simulation_only"] is True
    assert result["physical_servers_modified"] is False


def test_phase2_no_workload_trace_still_accounts_one_simulated_interval() -> None:
    result = run_phase2_optimization(
        service=None,
        payload=_phase2_payload(None),
    )

    metrics = result["metrics"]
    assert metrics["evaluation_mode"] == "single_step_simulation"
    assert len(metrics["comparison_timeseries"]) == 1
    assert metrics["cumulative_energy_kwh"] > 0.0
    assert result["is_modeled_estimate"] is True
    assert result["is_measured_energy"] is False


class _SignalService:
    def detect_anomaly(self, **_kwargs: Any) -> dict[str, Any]:
        return {
            "anomaly_score": -0.23,
            "anomaly_severity": 0.42,
            "threshold": -0.5,
            "is_anomaly": False,
            "direction": "normal",
            "score_semantics": "isolation_forest_decision_function",
            "is_probability": False,
            "score_explanation": "Detector score; not a probability.",
        }

    def predict_forecast(self, *, horizon_steps: int, **_kwargs: Any) -> dict[str, Any]:
        point = 20.0 + horizon_steps
        interval = {
            "method": "cqr",
            "nominal_coverage": 0.9,
            "point_cpu_pct": point,
            "lower_cpu_pct": point - 4.0,
            "upper_cpu_pct": point + 4.0,
            "width_cpu_pct": 8.0,
            "is_infinite_conformal_fallback": False,
        }
        return {
            "point_forecast_cpu_pct": point,
            "intervals": {
                "split_conformal_90": {**interval, "method": "split_conformal"},
                "cqr_90": interval,
            },
            "model_info": {"selected_point_model_name": "fixture forecaster"},
        }


def test_comparison_run_exposes_only_returned_forecast_and_anomaly_details() -> None:
    payload = _phase2_payload([{"vm-1": 0.2}])
    payload["vms"][0]["features"] = _feature_vector()
    payload["use_live_phase2_signals"] = True
    payload["_include_comparison_signal_details"] = True

    result = run_phase2_optimization(service=_SignalService(), payload=payload)  # type: ignore[arg-type]

    context = result["forecast_and_anomaly_context"]
    assert len(context["forecast_results"]) == 3
    assert {row["horizon_steps"] for row in context["forecast_results"]} == {1, 3, 6}
    assert context["forecast_results"][0]["selected_model"] == "fixture forecaster"
    assert context["forecast_results"][0]["intervals"]["cqr_90"]["nominal_coverage"] == 0.9
    assert context["anomaly_results"][0]["anomaly_score"] == -0.23
    assert context["anomaly_results"][0]["is_probability"] is False
