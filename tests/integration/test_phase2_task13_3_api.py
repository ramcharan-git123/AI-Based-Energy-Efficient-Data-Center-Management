"""Integration and validation tests for Task 13.3 Phase 2 Optimize, Migrate & SLA APIs."""

from __future__ import annotations

import asyncio
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app.api.v1.phase2 import router as phase2_router
from backend.app.core.config import settings
from backend.app.core.deployment import (
    install_operational_phase2_middleware,
    is_operational_phase2_validated,
    mark_operational_phase2_validated,
    reset_operational_phase2_validation,
)
from backend.app.main import (
    app,
    validate_phase2_single_worker_deployment,
    validate_phase2_worker_configuration,
)
from backend.app.services.phase2_service import (
    Phase2Service,
    clear_phase2_service_cache,
    get_phase2_service,
)
from simulation.core import DataCenterSimulator


def _sample_feature_payload(base_cpu: float = 20.0) -> dict[str, float]:
    avg = min(100.0, max(0.0, base_cpu))
    min_v = max(0.0, avg - 3.0)
    max_v = min(100.0, avg + 4.0)
    return {
        "avg_cpu": avg,
        "min_cpu": min_v,
        "max_cpu": max_v,
        "avg_cpu_lag_1": max(0.0, avg - 0.5),
        "avg_cpu_lag_2": max(0.0, avg - 1.0),
        "avg_cpu_lag_3": max(0.0, avg - 1.5),
        "avg_cpu_roll_min_3": max(0.0, avg - 2.0),
        "avg_cpu_roll_max_3": min(100.0, avg + 2.0),
        "avg_cpu_roll_mean_3": avg,
        "avg_cpu_roll_std_3": 1.25,
        "avg_cpu_roll_min_6": max(0.0, avg - 3.0),
        "avg_cpu_roll_max_6": min(100.0, avg + 3.0),
        "avg_cpu_roll_mean_6": max(0.0, avg - 0.25),
        "avg_cpu_roll_std_6": 1.75,
        "cpu_delta_1": 0.5,
        "cpu_spread": round(max_v - min_v, 4),
        "peak_to_avg_ratio": round(max_v / (avg + 1e-4), 4),
    }


def _create_synthetic_anomaly_parquet(path: Path, n_steps: int = 50, n_vms: int = 6) -> Path:
    rng = np.random.default_rng(77)
    rows = []
    for step in range(n_steps):
        ts = step * 300
        for vm_idx in range(n_vms):
            cpu = float(np.clip(14.0 + 3.0 * vm_idx + float(rng.normal(0.0, 1.2)), 2.0, 45.0))
            rows.append(
                {
                    "vm_id": f"synth-{vm_idx}",
                    "timestamp": ts,
                    "step_index": step,
                    **_sample_feature_payload(cpu),
                }
            )
    pd.DataFrame(rows).to_parquet(path, index=False)
    return path


@pytest.fixture(autouse=True)
def _reset_overrides_and_caches():
    app.dependency_overrides.clear()
    clear_phase2_service_cache()
    reset_operational_phase2_validation(app)
    # Explicitly establish test-only successful startup for existing operational API tests.
    mark_operational_phase2_validated(app)
    yield
    app.dependency_overrides.clear()
    clear_phase2_service_cache()
    reset_operational_phase2_validation(app)


client = TestClient(app)


def _optimize_base_payload(method: str = "proposed") -> dict:
    return {
        "method": method,
        "step_index": 5,
        "cluster": {
            "num_hosts": 4,
            "cpu_cores_per_host": 56.0,
            "ram_gb_per_host": 192.0,
            "cpu_overcommit_ratio": 1.5,
            "hardware_profile": "dell_r640",
        },
        "vms": [
            {
                "vm_id": f"vm-{i}",
                "requested_cpu": 4.0,
                "requested_memory": 16.0,
                "current_cpu_utilization": 0.15,
                "assigned_host_id": f"host_{i % 4:03d}",
            }
            for i in range(4)
        ],
    }


@pytest.mark.parametrize(
    "method",
    ["static", "ffd", "bfd", "threshold", "iqr_mmt", "mad_mmt", "lr_mmt", "predictive", "proposed"],
)
def test_phase2_optimize_supports_all_nine_methods(method: str) -> None:
    payload = _optimize_base_payload(method=method)
    resp = client.post("/api/v1/phase2/optimize", json=payload)
    assert resp.status_code == 200
    body = resp.json()

    assert body["method"] == method
    assert body["simulation_only"] is True
    assert body["physical_servers_modified"] is False
    assert body["is_modeled_estimate"] is True
    assert body["is_measured_energy"] is False
    assert body["sla_metrics"] is None  # No realized t+1 steps provided -> never fabricated

    inv = body["metrics"]["invariants"]
    assert inv["vm_conservation_verified"] is True
    assert inv["zero_vms_on_inactive_hosts"] is True
    assert inv["cpu_capacity_respected"] is True
    assert inv["ram_capacity_respected"] is True

    assert len(body["cluster_state"]["hosts"]) == 4
    assert len(body["cluster_state"]["vm_placements"]) == 4
    assert "not measured" in body["disclaimers"]["energy_disclaimer"].lower()
    assert "universally superior" in body["disclaimers"]["comparative_disclaimer"].lower()

    if method == "static":
        assert body["recommendations"]["planned_migrations"] == []
        assert body["metrics"]["active_hosts_after"] == 4
    else:
        assert body["metrics"]["active_hosts_after"] <= 4


def test_phase2_optimize_uses_live_calibrated_forecasts_and_anomaly(tmp_path: Path) -> None:
    synth_ref = _create_synthetic_anomaly_parquet(tmp_path / "synth_anom.parquet")
    svc = Phase2Service(
        auto_load=True,
        strict=True,
        anomaly_reference_path=synth_ref,
        use_shared_cache=False,
    )
    app.dependency_overrides[get_phase2_service] = lambda: svc

    payload = _optimize_base_payload(method="uncertainty_anomaly")
    for vm in payload["vms"]:
        vm["features"] = _sample_feature_payload(18.0)

    resp = client.post("/api/v1/phase2/optimize", json=payload)
    assert resp.status_code == 200
    body = resp.json()

    assert body["method"] == "proposed"
    ctx = body["forecast_and_anomaly_context"]
    assert ctx["vms_with_live_phase2_forecasts"] == 4
    assert ctx["vms_with_live_iforest_anomaly"] == 4
    assert "live_phase2_calibrated_forecasters" in ctx["signal_sources"]
    assert body["metrics"]["invariants"]["vm_conservation_verified"] is True


def test_phase2_optimize_multistep_computes_real_sla_metrics() -> None:
    payload = _optimize_base_payload(method="proposed")
    payload["workload_steps"] = [
        {"vm-0": 0.15, "vm-1": 0.15, "vm-2": 0.15, "vm-3": 0.15},
        {"vm-0": 0.25, "vm-1": 0.20, "vm-2": 0.18, "vm-3": 0.12},
        {"vm-0": 0.20, "vm-1": 0.20, "vm-2": 0.20, "vm-3": 0.20},
    ]
    resp = client.post("/api/v1/phase2/optimize", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["metrics"]["evaluation_mode"] == "multi_step_simulation"
    assert body["metrics"]["steps_evaluated"] == 3
    assert body["metrics"]["cumulative_energy_kwh"] > 0.0
    assert body["sla_metrics"] is not None
    assert body["sla_metrics"]["steps_recorded"] == 3
    assert body["sla_metrics"]["slatah_ratio"] == 0.0


def test_phase2_optimize_validation_and_capacity_constraints() -> None:
    # 1. Unknown optimizer method
    bad_method = _optimize_base_payload("proposed")
    bad_method["method"] = "imaginary_optimizer"
    assert client.post("/api/v1/phase2/optimize", json=bad_method).status_code == 422

    # 2. Infeasible cluster RAM capacity -> 422
    infeasible = _optimize_base_payload("ffd")
    infeasible["cluster"]["num_hosts"] = 1
    infeasible["cluster"]["ram_gb_per_host"] = 32.0
    for vm in infeasible["vms"]:
        vm["requested_memory"] = 16.0
        vm["assigned_host_id"] = None
    assert client.post("/api/v1/phase2/optimize", json=infeasible).status_code == 422

    # 3. lower_threshold >= upper_threshold -> 422
    bad_thr = _optimize_base_payload("threshold")
    bad_thr["lower_threshold"] = 0.85
    bad_thr["upper_threshold"] = 0.80
    assert client.post("/api/v1/phase2/optimize", json=bad_thr).status_code == 422

    # 4. Bad workload_steps value > 1.0 -> 422
    bad_steps = _optimize_base_payload("proposed")
    bad_steps["workload_steps"] = [{"vm-0": 1.25}]
    assert client.post("/api/v1/phase2/optimize", json=bad_steps).status_code == 422

    # 5. Extra forbidden field -> 422
    extra = _optimize_base_payload("proposed")
    extra["bypass_safety"] = True
    assert client.post("/api/v1/phase2/optimize", json=extra).status_code == 422


def _migration_hosts() -> list[dict]:
    return [
        {"host_id": "host-0", "cpu_capacity_cores": 56.0, "ram_capacity_gb": 192.0, "state": "ACTIVE"},
        {"host_id": "host-1", "cpu_capacity_cores": 56.0, "ram_capacity_gb": 192.0, "state": "ACTIVE"},
        {"host_id": "host-2", "cpu_capacity_cores": 56.0, "ram_capacity_gb": 192.0, "state": "STANDBY"},
        {"host_id": "host-3", "cpu_capacity_cores": 56.0, "ram_capacity_gb": 192.0, "state": "STARTING"},
    ]


def test_phase2_safe_migration_and_lifecycle_acceptance() -> None:
    payload = {
        "step_index": 12,
        "hosts": _migration_hosts(),
        "vms": [
            {
                "vm_id": "vm-small",
                "requested_cpu": 4.0,
                "requested_memory": 16.0,
                "current_cpu_utilization": 0.25,
                "assigned_host_id": "host-0",
            },
            {
                "vm_id": "vm-anchor",
                "requested_cpu": 8.0,
                "requested_memory": 32.0,
                "current_cpu_utilization": 0.50,
                "assigned_host_id": "host-1",
            },
        ],
        "migrations": [
            {
                "vm_id": "vm-small",
                "source_host_id": "host-0",
                "target_host_id": "host-1",
                "reason": "consolidation",
            }
        ],
        "transitions": [
            {"host_id": "host-0", "target_state": "STANDBY", "reason": "evacuated_standby"}
        ],
    }

    resp = client.post("/api/v1/phase2/migrate", json=payload)
    assert resp.status_code == 200
    body = resp.json()

    assert body["simulation_only"] is True
    assert body["physical_servers_modified"] is False
    assert body["migration_statistics"]["successful_migrations"] == 1
    assert body["migration_statistics"]["rejected_migrations"] == 0
    assert body["migration_events"][0]["status"] == "executed"
    assert body["energy_accounting"]["migration_energy_kwh"] > 0.0
    assert body["lifecycle_events"][0]["status"] == "executed"
    assert body["lifecycle_events"][0]["effective_state"] == "STANDBY"

    host_states = {h["host_id"]: h for h in body["hosts"]}
    assert host_states["host-0"]["state"] == "STANDBY"
    assert host_states["host-0"]["vm_count"] == 0
    assert host_states["host-1"]["allocated_vm_ids"] == ["vm-anchor", "vm-small"]
    assert body["invariants"]["vm_conservation_verified"] is True
    assert body["invariants"]["zero_vms_on_inactive_hosts"] is True


def test_phase2_safe_migration_preserves_task9_rejections_and_lifecycle_restrictions() -> None:
    payload = {
        "step_index": 12,
        "cooldown_steps": 2,
        "last_migrated_step": {"vm-cool": 11},
        "invalid_forecast_vms": ["vm-bad-fc"],
        "safe_demands": {"vm-heavy": 45.0, "vm-anchor": 10.0},
        "hosts": _migration_hosts(),
        "vms": [
            {
                "vm_id": "vm-standby-try",
                "requested_cpu": 4.0,
                "requested_memory": 16.0,
                "current_cpu_utilization": 0.25,
                "assigned_host_id": "host-0",
            },
            {
                "vm_id": "vm-cool",
                "requested_cpu": 4.0,
                "requested_memory": 16.0,
                "current_cpu_utilization": 0.25,
                "assigned_host_id": "host-0",
            },
            {
                "vm_id": "vm-bad-fc",
                "requested_cpu": 4.0,
                "requested_memory": 16.0,
                "current_cpu_utilization": 0.25,
                "assigned_host_id": "host-0",
            },
            {
                "vm_id": "vm-ram-over",
                "requested_cpu": 4.0,
                "requested_memory": 110.0,
                "current_cpu_utilization": 0.10,
                "assigned_host_id": "host-0",
            },
            {
                "vm_id": "vm-heavy",
                "requested_cpu": 48.0,
                "requested_memory": 8.0,
                "current_cpu_utilization": 0.90,
                "assigned_host_id": "host-0",
            },
            {
                "vm_id": "vm-anchor",
                "requested_cpu": 16.0,
                "requested_memory": 96.0,
                "current_cpu_utilization": 0.50,
                "assigned_host_id": "host-1",
            },
        ],
        "migrations": [
            # Rejected: destination host-2 is STANDBY
            {"vm_id": "vm-standby-try", "source_host_id": "host-0", "target_host_id": "host-2"},
            # Rejected: cooldown active (12 - 11 <= 2)
            {"vm_id": "vm-cool", "source_host_id": "host-0", "target_host_id": "host-1"},
            # Rejected: stale/invalid forecast
            {"vm_id": "vm-bad-fc", "source_host_id": "host-0", "target_host_id": "host-1"},
            # Rejected: RAM capacity exceeded (110 + 96 = 206 > 192)
            {"vm_id": "vm-ram-over", "source_host_id": "host-0", "target_host_id": "host-1"},
            # Rejected: safe headroom violated (45 + 10 = 55 > 0.85 * 56 = 47.6)
            {"vm_id": "vm-heavy", "source_host_id": "host-0", "target_host_id": "host-1"},
        ],
        "transitions": [
            # Rejected: host-0 is still non-empty because all migrations were rejected
            {"host_id": "host-0", "target_state": "STANDBY"},
            # Deferred: host-3 is currently STARTING
            {"host_id": "host-3", "target_state": "ACTIVE"},
        ],
    }

    resp = client.post("/api/v1/phase2/simulate/migrate", json=payload)
    assert resp.status_code == 200
    body = resp.json()

    assert body["migration_statistics"]["successful_migrations"] == 0
    assert body["migration_statistics"]["rejected_migrations"] == 5
    reasons = [e["rejection_reason"] for e in body["migration_events"]]
    assert reasons == [
        "destination_inactive",
        "cooldown_active",
        "invalid_forecast_data",
        "ram_capacity_exceeded",
        "insufficient_safe_headroom",
    ]
    assert body["energy_accounting"]["migration_energy_kwh"] == 0.0

    life_by_host = {e["host_id"]: e for e in body["lifecycle_events"]}
    assert life_by_host["host-0"]["status"] == "rejected"
    assert life_by_host["host-0"]["reason"] == "non_empty_host_transition_rejected"
    assert life_by_host["host-3"]["status"] == "deferred"
    assert life_by_host["host-3"]["reason"] == "host_currently_starting"
    assert body["invariants"]["vm_conservation_verified"] is True
    assert body["invariants"]["zero_vms_on_inactive_hosts"] is True


def test_phase2_sla_metrics_exact_calculations_and_boundaries() -> None:
    # Step 0: host-0 has vm-0a (40 vCPU * 0.8 = 32) + vm-0b (40 vCPU * 0.8 = 32) -> 64/56 = 1.142857 (overload!)
    # Step 1: host-0 has vm-0a (28 vCPU * 1.0 = 28) + vm-0b (28 vCPU * 1.0 = 28) -> 56/56 = 1.0 exact (NOT overload!)
    # Each VM requested_cpu <= 56 (physical host capacity) and host-0 total vCPU <= 112 (overcommit 2.0x).
    step_hosts = [
        {
            "host_id": "host-0",
            "cpu_capacity_cores": 56.0,
            "ram_capacity_gb": 192.0,
            "state": "ACTIVE",
            "cpu_overcommit_ratio": 2.0,
        },
        {
            "host_id": "host-1",
            "cpu_capacity_cores": 56.0,
            "ram_capacity_gb": 192.0,
            "state": "ACTIVE",
            "cpu_overcommit_ratio": 2.0,
        },
        {
            "host_id": "host-2",
            "cpu_capacity_cores": 56.0,
            "ram_capacity_gb": 192.0,
            "state": "STANDBY",
            "cpu_overcommit_ratio": 2.0,
        },
    ]
    req = {
        "total_energy_kwh": 2.0,
        "beta_mig": 0.10,
        "migration_duration_sec": 30.0,
        "time_step_seconds": 300.0,
        "beta_mig_sensitivity_grid": [0.05, 0.10, 0.15],
        "hypothetical": True,
        "steps": [
            {
                "hosts": step_hosts,
                "vms": [
                    {
                        "vm_id": "vm-0a",
                        "host_id": "host-0",
                        "requested_cpu": 40.0,
                        "requested_memory": 32.0,
                        "realized_cpu_utilization": 0.80,  # 32.0 cores
                    },
                    {
                        "vm_id": "vm-0b",
                        "host_id": "host-0",
                        "requested_cpu": 40.0,
                        "requested_memory": 32.0,
                        "realized_cpu_utilization": 0.80,  # 32.0 cores -> sum 64/56 = 1.142857
                    },
                    {
                        "vm_id": "vm-1",
                        "host_id": "host-1",
                        "requested_cpu": 32.0,
                        "requested_memory": 32.0,
                        "realized_cpu_utilization": 0.50,  # 16.0 / 56 = 0.2857
                    },
                ],
                "migrated_vm_ids": ["vm-0a"],
                "host_anomaly_flags": {"host-0": True, "host-1": False},
            },
            {
                "hosts": step_hosts,
                "vms": [
                    {
                        "vm_id": "vm-0a",
                        "host_id": "host-0",
                        "requested_cpu": 28.0,
                        "requested_memory": 32.0,
                        "realized_cpu_utilization": 1.0,
                    },
                    {
                        "vm_id": "vm-0b",
                        "host_id": "host-0",
                        "requested_cpu": 28.0,
                        "requested_memory": 32.0,
                        "realized_cpu_utilization": 1.0,  # sum 56.0 / 56 = 1.0 exact boundary (NOT overload)
                    },
                    {
                        "vm_id": "vm-1",
                        "host_id": "host-1",
                        "requested_cpu": 32.0,
                        "requested_memory": 32.0,
                        "realized_cpu_utilization": 0.50,
                    },
                ],
                "migrated_vm_ids": [],
                "host_anomaly_flags": {"host-0": False, "host-1": False},
            },
        ],
    }

    resp = client.post("/api/v1/phase2/simulate/sla", json=req)
    assert resp.status_code == 200
    body = resp.json()

    assert body["is_simulation_evaluation"] is True
    assert body["formulation"] == "modified_beloglazov_buyya_2012_uncapped_discrete_step"
    meas = body["measured_simulation_outcomes"]
    derived = body["assumption_dependent_and_derived_metrics"]

    # host-0 overloaded 1/2 steps (0.5), host-1 overloaded 0/2 steps (0.0); host-2 STANDBY excluded
    assert meas["active_hosts_evaluated"] == 2
    assert meas["cpu_overload_duration_sec"] == 300.0
    assert meas["slatah_ratio"] == pytest.approx(0.25, abs=1e-7)
    assert meas["normal_vs_anomaly"]["anomaly_flagged"]["cpu_overload_duration_sec"] == 300.0
    assert meas["normal_vs_anomaly"]["normal"]["cpu_overload_duration_sec"] == 0.0

    # vm-0a: total core-sec = (32 + 28)*300 = 18000; migrated = 32*30 = 960 -> 0.1*960/18000 = 0.00533333
    # vm-0b, vm-1: 0 migrations -> cluster avg across 3 VMs = 0.00533333 / 3
    expected_pdm = (0.10 * (32.0 * 30.0) / ((32.0 + 28.0) * 300.0)) / 3.0
    assert math.isclose(derived["pdm_ratio"], expected_pdm, rel_tol=1e-5)
    assert math.isclose(derived["slav_ratio"], 0.25 * expected_pdm, rel_tol=1e-5)
    assert math.isclose(derived["esv_kwh"], 2.0 * 0.25 * expected_pdm, rel_tol=1e-5)
    assert set(derived["pdm_sensitivity"].keys()) == {"beta_05pct", "beta_10pct", "beta_15pct"}
    assert body["assumptions"]["is_measured"] is False

    # Zero migrations -> PDM=0 -> SLAV=ESV=0 even when SLATAH=0.25
    req_nomig = {**req, "steps": [{**req["steps"][0], "migrated_vm_ids": []}, req["steps"][1]]}
    r_nomig = client.post("/api/v1/phase2/simulate/sla", json=req_nomig)
    assert r_nomig.status_code == 200
    assert r_nomig.json()["measured_simulation_outcomes"]["slatah_ratio"] == pytest.approx(0.25, abs=1e-7)
    assert r_nomig.json()["assumption_dependent_and_derived_metrics"]["pdm_ratio"] == 0.0
    assert r_nomig.json()["assumption_dependent_and_derived_metrics"]["esv_kwh"] == 0.0


def test_phase2_sla_malformed_and_missing_inputs() -> None:
    # Missing required steps
    assert client.post("/api/v1/phase2/sla", json={"total_energy_kwh": 1.0}).status_code == 422

    # migration_duration_sec > time_step_seconds -> 422
    bad_win = {
        "total_energy_kwh": 1.0,
        "migration_duration_sec": 400.0,
        "time_step_seconds": 300.0,
        "steps": [
            {
                "hosts": [{"host_id": "h0"}],
                "vms": [
                    {
                        "vm_id": "v0",
                        "host_id": "h0",
                        "requested_cpu": 4.0,
                        "realized_cpu_utilization": 0.5,
                    }
                ],
            }
        ],
    }
    assert client.post("/api/v1/phase2/sla", json=bad_win).status_code == 422


def test_phase2_forged_emergency_reason_remains_routine_and_cannot_bypass_cooldown() -> None:
    payload = {
        "step_index": 12,
        "cooldown_steps": 2,
        "last_migrated_step": {"vm-cool": 11},
        "hosts": _migration_hosts(),
        "vms": [
            {
                "vm_id": "vm-cool",
                "requested_cpu": 4.0,
                "requested_memory": 16.0,
                "current_cpu_utilization": 0.25,
                "assigned_host_id": "host-0",
            }
        ],
        "migrations": [
            {
                "vm_id": "vm-cool",
                "source_host_id": "host-0",
                "target_host_id": "host-1",
                "reason": "uncertainty_anomaly_overload_relief",
            }
        ],
        "transitions": [],
    }
    resp = client.post("/api/v1/phase2/migrate", json=payload)
    assert resp.status_code == 200
    event = resp.json()["migration_events"][0]
    assert event["reason"] == "consolidation"
    assert event["status"] == "executed"
    assert event["rejection_reason"] is None


def test_phase2_forged_emergency_reason_cannot_bypass_real_server_cooldown() -> None:
    first = {
        "step_index": 12,
        "hosts": _migration_hosts(),
        "vms": [
            {
                "vm_id": "vm-cool",
                "requested_cpu": 4.0,
                "requested_memory": 16.0,
                "current_cpu_utilization": 0.25,
                "assigned_host_id": "host-0",
            }
        ],
        "migrations": [
            {
                "vm_id": "vm-cool",
                "source_host_id": "host-0",
                "target_host_id": "host-1",
            }
        ],
        "transitions": [],
    }
    first_resp = client.post("/api/v1/phase2/migrate", json=first)
    assert first_resp.status_code == 200
    assert first_resp.json()["migration_events"][0]["status"] == "executed"

    forged = {
        **first,
        "step_index": 13,
        "vms": [
            {
                "vm_id": "vm-cool",
                "requested_cpu": 4.0,
                "requested_memory": 16.0,
                "current_cpu_utilization": 0.25,
                "assigned_host_id": "host-1",
            }
        ],
        "migrations": [
            {
                "vm_id": "vm-cool",
                "source_host_id": "host-1",
                "target_host_id": "host-0",
                "reason": "uncertainty_anomaly_overload_relief",
            }
        ],
    }
    forged_resp = client.post("/api/v1/phase2/migrate", json=forged)
    assert forged_resp.status_code == 200
    event = forged_resp.json()["migration_events"][0]
    assert event["status"] == "rejected"
    assert event["rejection_reason"] in {"cooldown_active", "reservation_active"}


def test_phase2_safe_demands_are_server_derived_not_caller_override() -> None:
    payload = {
        "step_index": 12,
        "cpu_safety_margin": 1.0,
        "safe_demands": {"vm-heavy": 1.0, "vm-anchor": 1.0},
        "hosts": _migration_hosts(),
        "vms": [
            {
                "vm_id": "vm-heavy",
                "requested_cpu": 48.0,
                "requested_memory": 8.0,
                "current_cpu_utilization": 0.90,
                "assigned_host_id": "host-0",
            },
            {
                "vm_id": "vm-anchor",
                "requested_cpu": 16.0,
                "requested_memory": 96.0,
                "current_cpu_utilization": 0.50,
                "assigned_host_id": "host-1",
            },
        ],
        "migrations": [
            {"vm_id": "vm-heavy", "source_host_id": "host-0", "target_host_id": "host-1"}
        ],
        "transitions": [],
    }
    resp = client.post("/api/v1/phase2/migrate", json=payload)
    assert resp.status_code == 200
    event = resp.json()["migration_events"][0]
    assert event["status"] == "rejected"
    assert event["rejection_reason"] in {
        "cpu_capacity_exceeded",
        "insufficient_safe_headroom",
    }


def test_phase2_cross_request_cooldown_uses_server_history() -> None:
    first = {
        "step_index": 12,
        "hosts": _migration_hosts(),
        "vms": [
            {
                "vm_id": "vm-small",
                "requested_cpu": 4.0,
                "requested_memory": 16.0,
                "current_cpu_utilization": 0.25,
                "assigned_host_id": "host-0",
            }
        ],
        "migrations": [
            {"vm_id": "vm-small", "source_host_id": "host-0", "target_host_id": "host-1"}
        ],
        "transitions": [],
    }
    first_resp = client.post("/api/v1/phase2/migrate", json=first)
    assert first_resp.status_code == 200
    assert first_resp.json()["migration_events"][0]["status"] == "executed"

    second = {
        **first,
        "step_index": 13,
        "last_migrated_step": {},
        "hosts": _migration_hosts(),
        "vms": [
            {
                "vm_id": "vm-small",
                "requested_cpu": 4.0,
                "requested_memory": 16.0,
                "current_cpu_utilization": 0.25,
                "assigned_host_id": "host-1",
            }
        ],
        "migrations": [
            {"vm_id": "vm-small", "source_host_id": "host-1", "target_host_id": "host-0"}
        ],
    }
    second_resp = client.post("/api/v1/phase2/migrate", json=second)
    assert second_resp.status_code == 200
    event = second_resp.json()["migration_events"][0]
    assert event["status"] == "rejected"
    assert event["rejection_reason"] == "cooldown_active"


def test_phase2_concurrent_same_vm_migration_reserves_atomically() -> None:
    payload = {
        "step_index": 12,
        "hosts": _migration_hosts(),
        "vms": [
            {
                "vm_id": "vm-concurrent",
                "requested_cpu": 4.0,
                "requested_memory": 16.0,
                "current_cpu_utilization": 0.25,
                "assigned_host_id": "host-0",
            }
        ],
        "migrations": [
            {
                "vm_id": "vm-concurrent",
                "source_host_id": "host-0",
                "target_host_id": "host-1",
            }
        ],
        "transitions": [],
    }
    barrier = Barrier(2)

    def _send(_ignored: int) -> dict:
        barrier.wait()
        response = client.post("/api/v1/phase2/migrate", json=payload)
        assert response.status_code == 200
        return response.json()["migration_events"][0]

    with ThreadPoolExecutor(max_workers=2) as pool:
        events = list(pool.map(_send, [0, 1]))

    statuses = [event["status"] for event in events]
    assert statuses.count("executed") == 1
    rejected = [event for event in events if event["status"] == "rejected"]
    assert len(rejected) == 1
    assert rejected[0]["rejection_reason"] in {"reservation_active", "cooldown_active"}


def test_phase2_reservation_releases_after_failure_and_exception() -> None:
    svc = Phase2Service(auto_load=True, strict=True, use_shared_cache=False)
    context = (("single-user-test", ("host-0", 56.0, 192.0, 1.5)),)
    acquired, rejected = svc.reserve_migrations(
        cluster_context=context,
        vm_ids=["vm-failure"],
        step_index=12,
        cooldown_steps=2,
    )
    assert set(acquired) == {"vm-failure"}
    assert len(acquired["vm-failure"]) >= 32
    assert rejected == {}

    svc.release_migration_reservations(context, acquired)
    reacquired, rejected = svc.reserve_migrations(
        cluster_context=context,
        vm_ids=["vm-failure"],
        step_index=13,
        cooldown_steps=2,
    )
    assert set(reacquired) == {"vm-failure"}
    assert rejected == {}
    svc.release_migration_reservations(context, reacquired)


def test_phase2_different_cluster_contexts_do_not_share_reservations() -> None:
    svc = Phase2Service(auto_load=True, strict=True, use_shared_cache=False)
    context_a = (("single-user-test", ("host-0", 56.0, 192.0, 1.5)),)
    context_b = (("single-user-test", ("host-1", 56.0, 192.0, 1.5)),)

    acquired_a, rejected_a = svc.reserve_migrations(
        context_a, ["vm-same"], 12, 2
    )
    acquired_b, rejected_b = svc.reserve_migrations(
        context_b, ["vm-same"], 12, 2
    )

    assert set(acquired_a) == {"vm-same"}
    assert set(acquired_b) == {"vm-same"}
    assert rejected_a == {}
    assert rejected_b == {}
    svc.release_migration_reservations(context_a, acquired_a)
    svc.release_migration_reservations(context_b, acquired_b)


def test_phase2_successful_migration_recorded_exactly_once() -> None:
    svc = Phase2Service(auto_load=True, strict=True, use_shared_cache=False)
    context = (("single-user-test", ("host-0", 56.0, 192.0, 1.5)),)
    acquired, _ = svc.reserve_migrations(context, ["vm-once"], 12, 2)
    assert set(acquired) == {"vm-once"}

    svc.commit_successful_migrations(context, 12, ["vm-once"], acquired)
    svc.commit_successful_migrations(context, 12, ["vm-once"], acquired)

    assert svc.get_server_migration_history(context) == {"vm-once": 12}
    with svc._migration_history_lock:
        assert svc._sla_migration_events[context][12] == {"vm-once"}


def test_phase2_old_token_cannot_release_or_commit_newer_reservation() -> None:
    svc = Phase2Service(auto_load=True, strict=True, use_shared_cache=False)
    context = (("single-user-test", ("host-0", 56.0, 192.0, 1.5)),)

    old_acquired, _ = svc.reserve_migrations(context, ["vm-owner"], 12, 2)
    old_token = old_acquired["vm-owner"]
    svc.release_migration_reservations(context, old_acquired)

    new_acquired, _ = svc.reserve_migrations(context, ["vm-owner"], 13, 2)
    new_token = new_acquired["vm-owner"]
    assert new_token != old_token

    svc.release_migration_reservations(context, {"vm-owner": old_token})
    assert (context, "vm-owner") in svc._migration_reservations

    svc.commit_successful_migrations(
        context,
        13,
        ["vm-owner"],
        {"vm-owner": old_token},
    )
    assert svc.get_server_migration_history(context) == {}
    assert (context, "vm-owner") in svc._migration_reservations

    svc.commit_successful_migrations(context, 13, ["vm-owner"], new_acquired)
    assert svc.get_server_migration_history(context) == {"vm-owner": 13}


def test_phase2_reservation_does_not_expire_during_long_migration() -> None:
    svc = Phase2Service(auto_load=True, strict=True, use_shared_cache=False)
    context = (("single-user-test", ("host-0", 56.0, 192.0, 1.5)),)

    acquired, rejected = svc.reserve_migrations(context, ["vm-long"], 12, 2)
    assert set(acquired) == {"vm-long"}
    assert rejected == {}

    duplicate, duplicate_rejected = svc.reserve_migrations(context, ["vm-long"], 13, 2)
    assert duplicate == {}
    assert duplicate_rejected["vm-long"] == "reservation_active"

    svc.commit_successful_migrations(context, 12, ["vm-long"], acquired)
    assert svc.get_server_migration_history(context) == {"vm-long": 12}


def test_phase2_operational_sla_accepts_verified_successful_migration() -> None:
    migrate_payload = {
        "step_index": 12,
        "hosts": _migration_hosts(),
        "vms": [
            {
                "vm_id": "vm-small",
                "requested_cpu": 4.0,
                "requested_memory": 16.0,
                "current_cpu_utilization": 0.25,
                "assigned_host_id": "host-0",
            }
        ],
        "migrations": [
            {"vm_id": "vm-small", "source_host_id": "host-0", "target_host_id": "host-1"}
        ],
        "transitions": [],
    }
    migrate_resp = client.post("/api/v1/phase2/migrate", json=migrate_payload)
    assert migrate_resp.status_code == 200
    assert migrate_resp.json()["migration_events"][0]["status"] == "executed"

    sla_payload = {
        "total_energy_kwh": 1.0,
        "steps": [
            {
                "step_index": 12,
                "hosts": _migration_hosts(),
                "vms": [
                    {
                        "vm_id": "vm-small",
                        "host_id": "host-1",
                        "requested_cpu": 4.0,
                        "realized_cpu_utilization": 0.25,
                    }
                ],
                "migrated_vm_ids": ["vm-small"],
            }
        ],
    }
    sla_resp = client.post("/api/v1/phase2/sla", json=sla_payload)
    assert sla_resp.status_code == 200
    assert sla_resp.json()["provenance"]["migration_claim_mode"] == "server_verified_successful_migrations"


def test_phase2_operational_sla_rejects_fabricated_migration_claim() -> None:
    payload = {
        "total_energy_kwh": 1.0,
        "steps": [
            {
                "hosts": _migration_hosts(),
                "vms": [
                    {
                        "vm_id": "fabricated-vm",
                        "host_id": "host-0",
                        "requested_cpu": 4.0,
                        "realized_cpu_utilization": 0.25,
                    }
                ],
                "migrated_vm_ids": ["fabricated-vm"],
            }
        ],
    }
    resp = client.post("/api/v1/phase2/sla", json=payload)
    assert resp.status_code == 400


def test_phase2_hypothetical_sla_is_isolated_to_simulation_route() -> None:
    payload = {
        "total_energy_kwh": 1.0,
        "hypothetical": True,
        "steps": [
            {
                "hosts": _migration_hosts(),
                "vms": [
                    {
                        "vm_id": "hypothetical-vm",
                        "host_id": "host-0",
                        "requested_cpu": 4.0,
                        "realized_cpu_utilization": 0.25,
                    }
                ],
                "migrated_vm_ids": ["hypothetical-vm"],
            }
        ],
    }
    operational = client.post("/api/v1/phase2/sla", json=payload)
    assert operational.status_code == 400

    simulation = client.post("/api/v1/phase2/simulate/sla", json=payload)
    assert simulation.status_code == 200
    assert simulation.json()["provenance"]["migration_claim_mode"] == "hypothetical_simulation"


def test_phase2_caller_forecast_override_is_isolated_to_simulation() -> None:
    payload = _optimize_base_payload(method="proposed")
    payload["vms"][0]["forecast_signal"] = {
        "predicted_cpu_pct": 90.0,
        "upper_bound_pct": 95.0,
        "anomaly_severity": 0.9,
        "anomaly_flag": True,
        "anomaly_direction": "surge",
    }

    operational = client.post("/api/v1/phase2/optimize", json=payload)
    assert operational.status_code == 400

    simulation = client.post("/api/v1/phase2/simulate/optimize", json=payload)
    assert simulation.status_code == 200
    assert "caller_supplied_forecast_signal" in simulation.json()["forecast_and_anomaly_context"]["signal_sources"]


def test_phase2_unknown_safe_demand_vm_is_rejected() -> None:
    payload = _optimize_base_payload(method="proposed")
    payload.pop("workload_steps", None)
    migrate_payload = {
        "step_index": 12,
        "hosts": _migration_hosts(),
        "vms": payload["vms"],
        "migrations": [],
        "transitions": [],
        "safe_demands": {"unknown-vm": 1.0},
    }
    resp = client.post("/api/v1/phase2/migrate", json=migrate_payload)
    assert resp.status_code == 400


def test_phase2_exception_cleanup_allows_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = {
        "step_index": 12,
        "hosts": _migration_hosts(),
        "vms": [
            {
                "vm_id": "vm-exception",
                "requested_cpu": 4.0,
                "requested_memory": 16.0,
                "current_cpu_utilization": 0.25,
                "assigned_host_id": "host-0",
            }
        ],
        "migrations": [
            {
                "vm_id": "vm-exception",
                "source_host_id": "host-0",
                "target_host_id": "host-1",
            }
        ],
        "transitions": [],
    }

    original_migrate_vm = DataCenterSimulator.migrate_vm

    def _raise_after_exception(
        self: DataCenterSimulator,
        vm_id: str,
        target_host_id: str,
        reason: str = "consolidation",
    ) -> bool:
        raise RuntimeError("forced migration exception")

    monkeypatch.setattr(DataCenterSimulator, "migrate_vm", _raise_after_exception)
    first = client.post("/api/v1/phase2/migrate", json=payload)
    assert first.status_code == 200
    assert first.json()["migration_events"][0]["status"] == "failed"
    monkeypatch.setattr(DataCenterSimulator, "migrate_vm", original_migrate_vm)

    retry = client.post("/api/v1/phase2/migrate", json={**payload, "step_index": 13})
    assert retry.status_code == 200
    assert retry.json()["migration_events"][0]["status"] == "executed"


def test_phase2_failed_migration_does_not_update_server_cooldown() -> None:
    payload = {
        "step_index": 12,
        "hosts": _migration_hosts(),
        "vms": [
            {
                "vm_id": "vm-ram",
                "requested_cpu": 4.0,
                "requested_memory": 110.0,
                "current_cpu_utilization": 0.10,
                "assigned_host_id": "host-0",
            },
            {
                "vm_id": "vm-anchor",
                "requested_cpu": 16.0,
                "requested_memory": 96.0,
                "current_cpu_utilization": 0.50,
                "assigned_host_id": "host-1",
            },
        ],
        "migrations": [
            {"vm_id": "vm-ram", "source_host_id": "host-0", "target_host_id": "host-1"}
        ],
        "transitions": [],
    }
    first = client.post("/api/v1/phase2/migrate", json=payload)
    assert first.status_code == 200
    assert first.json()["migration_events"][0]["status"] == "rejected"

    retry = {**payload, "step_index": 13, "last_migrated_step": {}}
    retry["vms"][0]["requested_memory"] = 16.0
    retry["vms"][1]["requested_memory"] = 96.0
    second = client.post("/api/v1/phase2/migrate", json=retry)
    assert second.status_code == 200
    event = second.json()["migration_events"][0]
    assert event["status"] == "executed"


def test_phase2_multi_worker_startup_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "phase2_single_worker_confirmed", True)
    monkeypatch.setattr(settings, "phase2_deployment_profile", "single-worker")
    monkeypatch.setenv("WEB_CONCURRENCY", "2")
    with pytest.raises(RuntimeError, match="requires one application worker"):
        validate_phase2_single_worker_deployment()


def test_phase2_multi_worker_override_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "phase2_single_worker_confirmed", True)
    monkeypatch.setattr(settings, "phase2_deployment_profile", "single-worker")
    monkeypatch.setenv("PHASE2_SINGLE_WORKER", "true")
    monkeypatch.setenv("UVICORN_WORKERS", "2")
    with pytest.raises(RuntimeError, match="requires one application worker"):
        validate_phase2_single_worker_deployment()


def test_phase2_missing_worker_confirmation_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "phase2_single_worker_confirmed", False)
    monkeypatch.setattr(settings, "phase2_deployment_profile", "unsupported")
    monkeypatch.delenv("WEB_CONCURRENCY", raising=False)
    monkeypatch.delenv("UVICORN_WORKERS", raising=False)
    monkeypatch.delenv("PHASE2_WORKERS", raising=False)
    monkeypatch.setattr(sys, "argv", ["uvicorn", "backend.app.main:app", "--workers", "1"])
    with pytest.raises(RuntimeError, match="PHASE2_DEPLOYMENT_PROFILE=single-worker"):
        validate_phase2_single_worker_deployment()


def test_phase2_contradictory_worker_environment_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "phase2_single_worker_confirmed", True)
    monkeypatch.setattr(settings, "phase2_deployment_profile", "single-worker")
    monkeypatch.setenv("WEB_CONCURRENCY", "1")
    monkeypatch.setenv("UVICORN_WORKERS", "2")
    monkeypatch.delenv("PHASE2_WORKERS", raising=False)
    with pytest.raises(RuntimeError, match="requires one application worker"):
        validate_phase2_single_worker_deployment()


def test_phase2_powershell_script_propagates_uvicorn_exit_status() -> None:
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "run_phase2_single_worker.ps1"
    script_text = script_path.read_text(encoding="utf-8")
    assert "--workers 1" in script_text
    assert "$LASTEXITCODE" in script_text
    assert "exit $uvicornExitCode" in script_text


def test_phase2_malformed_worker_environment_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "phase2_single_worker_confirmed", True)
    monkeypatch.setattr(settings, "phase2_deployment_profile", "single-worker")
    monkeypatch.setenv("WEB_CONCURRENCY", "not-a-number")
    monkeypatch.delenv("UVICORN_WORKERS", raising=False)
    monkeypatch.delenv("PHASE2_WORKERS", raising=False)
    with pytest.raises(RuntimeError, match="Unable to verify worker count"):
        validate_phase2_single_worker_deployment()


def test_phase2_supported_deployment_profile_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "phase2_single_worker_confirmed", True)
    monkeypatch.setattr(settings, "phase2_deployment_profile", "single-worker")
    monkeypatch.delenv("WEB_CONCURRENCY", raising=False)
    monkeypatch.delenv("UVICORN_WORKERS", raising=False)
    monkeypatch.delenv("PHASE2_WORKERS", raising=False)
    monkeypatch.setattr(sys, "argv", ["uvicorn", "backend.app.main:app", "--workers", "1"])
    validate_phase2_single_worker_deployment()


def test_phase2_uvicorn_multi_worker_config_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "phase2_single_worker_confirmed", True)
    monkeypatch.setattr(settings, "phase2_deployment_profile", "single-worker")
    monkeypatch.delenv("WEB_CONCURRENCY", raising=False)
    monkeypatch.delenv("UVICORN_WORKERS", raising=False)
    monkeypatch.delenv("PHASE2_WORKERS", raising=False)
    monkeypatch.setattr(sys, "argv", ["uvicorn", "backend.app.main:app", "--workers", "2"])
    with pytest.raises(RuntimeError, match="requires one application worker"):
        validate_phase2_single_worker_deployment()


def test_phase2_gunicorn_multi_worker_config_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "phase2_single_worker_confirmed", True)
    monkeypatch.setattr(settings, "phase2_deployment_profile", "single-worker")
    monkeypatch.delenv("WEB_CONCURRENCY", raising=False)
    monkeypatch.delenv("UVICORN_WORKERS", raising=False)
    monkeypatch.delenv("PHASE2_WORKERS", raising=False)
    monkeypatch.setattr(sys, "argv", ["gunicorn", "-w", "2", "backend.app.main:app"])
    with pytest.raises(RuntimeError, match="canonical Uvicorn"):
        validate_phase2_single_worker_deployment()


def test_phase2_gunicorn_config_is_not_supported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "phase2_single_worker_confirmed", True)
    monkeypatch.setattr(settings, "phase2_deployment_profile", "single-worker")
    monkeypatch.delenv("WEB_CONCURRENCY", raising=False)
    monkeypatch.delenv("UVICORN_WORKERS", raising=False)
    monkeypatch.delenv("PHASE2_WORKERS", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        ["gunicorn", "-c", "gunicorn.conf.py", "backend.app.main:app"],
    )
    with pytest.raises(RuntimeError, match="canonical Uvicorn"):
        validate_phase2_single_worker_deployment()


def test_phase2_external_gunicorn_config_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "phase2_single_worker_confirmed", True)
    monkeypatch.setattr(settings, "phase2_deployment_profile", "single-worker")
    monkeypatch.delenv("WEB_CONCURRENCY", raising=False)
    monkeypatch.delenv("UVICORN_WORKERS", raising=False)
    monkeypatch.delenv("PHASE2_WORKERS", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        ["gunicorn", "-c", "external.conf.py", "backend.app.main:app"],
    )
    with pytest.raises(RuntimeError, match="canonical Uvicorn"):
        validate_phase2_single_worker_deployment()


def test_phase2_gunicorn_config_multiple_workers_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(settings, "phase2_single_worker_confirmed", True)
    monkeypatch.setattr(settings, "phase2_deployment_profile", "single-worker")
    monkeypatch.delenv("WEB_CONCURRENCY", raising=False)
    monkeypatch.delenv("UVICORN_WORKERS", raising=False)
    monkeypatch.delenv("PHASE2_WORKERS", raising=False)

    config_path = tmp_path / "gunicorn.conf.py"
    config_path.write_text("workers = 2\n", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        ["gunicorn", "-c", str(config_path), "backend.app.main:app"],
    )
    with pytest.raises(RuntimeError, match="canonical Uvicorn"):
        validate_phase2_single_worker_deployment()


def test_phase2_application_instances_have_independent_deployment_state() -> None:
    app_a = FastAPI()
    app_b = FastAPI()
    install_operational_phase2_middleware(app_a)
    install_operational_phase2_middleware(app_b)
    app_a.include_router(phase2_router, prefix="/api/v1")
    app_b.include_router(phase2_router, prefix="/api/v1")

    mark_operational_phase2_validated(app_a)
    assert is_operational_phase2_validated(app_a) is True
    assert is_operational_phase2_validated(app_b) is False

    reset_operational_phase2_validation(app_a)
    assert is_operational_phase2_validated(app_a) is False
    assert is_operational_phase2_validated(app_b) is False


def test_phase2_validating_app_a_does_not_enable_app_b() -> None:
    app_a = FastAPI()
    app_b = FastAPI()
    install_operational_phase2_middleware(app_a)
    install_operational_phase2_middleware(app_b)
    app_a.include_router(phase2_router, prefix="/api/v1")
    app_b.include_router(phase2_router, prefix="/api/v1")

    mark_operational_phase2_validated(app_a)
    payload = _optimize_base_payload(method="proposed")
    assert TestClient(app_a).post("/api/v1/phase2/optimize", json=payload).status_code == 200
    assert TestClient(app_b).post("/api/v1/phase2/optimize", json=payload).status_code == 503


def test_phase2_shutdown_app_a_does_not_disable_app_b() -> None:
    app_a = FastAPI()
    app_b = FastAPI()
    install_operational_phase2_middleware(app_a)
    install_operational_phase2_middleware(app_b)
    mark_operational_phase2_validated(app_a)
    mark_operational_phase2_validated(app_b)

    reset_operational_phase2_validation(app_a)
    assert is_operational_phase2_validated(app_a) is False
    assert is_operational_phase2_validated(app_b) is True


def test_phase2_shutdown_resets_application_state_repeatedly() -> None:
    app_cycle = FastAPI()
    install_operational_phase2_middleware(app_cycle)

    mark_operational_phase2_validated(app_cycle)
    assert is_operational_phase2_validated(app_cycle) is True

    reset_operational_phase2_validation(app_cycle)
    assert is_operational_phase2_validated(app_cycle) is False

    mark_operational_phase2_validated(app_cycle)
    assert is_operational_phase2_validated(app_cycle) is True

    reset_operational_phase2_validation(app_cycle)
    assert is_operational_phase2_validated(app_cycle) is False


def test_phase2_dependency_override_cannot_bypass_application_middleware() -> None:
    app_override = FastAPI()
    install_operational_phase2_middleware(app_override)
    app_override.include_router(phase2_router, prefix="/api/v1")

    app_override.dependency_overrides[get_phase2_service] = lambda: Phase2Service(
        auto_load=False,
        use_shared_cache=False,
    )
    payload = _optimize_base_payload(method="proposed")
    response = TestClient(app_override).post("/api/v1/phase2/optimize", json=payload)
    assert response.status_code == 503


def test_phase2_simulation_migration_does_not_mutate_operational_ledgers() -> None:
    clear_phase2_service_cache()
    svc = Phase2Service(auto_load=True, strict=True, use_shared_cache=False)
    app.dependency_overrides[get_phase2_service] = lambda: svc

    before_history = dict(svc._migration_history)
    before_sla = {
        context: dict(step_map)
        for context, step_map in svc._sla_migration_events.items()
    }
    before_reservations = dict(svc._migration_reservations)

    payload = {
        "step_index": 12,
        "hosts": _migration_hosts(),
        "vms": [
            {
                "vm_id": "vm-sim-only",
                "requested_cpu": 4.0,
                "requested_memory": 16.0,
                "assigned_host_id": "host-0",
            }
        ],
        "migrations": [
            {
                "vm_id": "vm-sim-only",
                "source_host_id": "host-0",
                "target_host_id": "host-1",
            }
        ],
        "transitions": [],
    }
    response = client.post("/api/v1/phase2/simulate/migrate", json=payload)
    assert response.status_code == 200
    assert svc._migration_history == before_history
    assert svc._sla_migration_events == before_sla
    assert svc._migration_reservations == before_reservations


def test_phase2_simulation_sla_does_not_mutate_operational_ledgers() -> None:
    clear_phase2_service_cache()
    svc = Phase2Service(auto_load=True, strict=True, use_shared_cache=False)
    app.dependency_overrides[get_phase2_service] = lambda: svc

    before_history = dict(svc._migration_history)
    before_sla = {
        context: dict(step_map)
        for context, step_map in svc._sla_migration_events.items()
    }

    payload = {
        "hypothetical": True,
        "steps": [
            {
                "hosts": _migration_hosts(),
                "vms": [
                    {
                        "vm_id": "vm-hypothetical",
                        "host_id": "host-0",
                        "requested_cpu": 4.0,
                        "realized_cpu_utilization": 0.25,
                    }
                ],
                "migrated_vm_ids": ["vm-hypothetical"],
            }
        ],
        "total_energy_kwh": 1.0,
    }
    response = client.post("/api/v1/phase2/simulate/sla", json=payload)
    assert response.status_code == 200
    assert svc._migration_history == before_history
    assert svc._sla_migration_events == before_sla


def test_phase2_simulation_optimization_does_not_mutate_operational_ledgers() -> None:
    clear_phase2_service_cache()
    svc = Phase2Service(auto_load=True, strict=True, use_shared_cache=False)
    app.dependency_overrides[get_phase2_service] = lambda: svc

    before_history = dict(svc._migration_history)
    before_sla = {
        context: dict(step_map)
        for context, step_map in svc._sla_migration_events.items()
    }
    before_reservations = dict(svc._migration_reservations)

    payload = _optimize_base_payload(method="proposed")
    response = client.post("/api/v1/phase2/simulate/optimize", json=payload)
    assert response.status_code == 200
    assert svc._migration_history == before_history
    assert svc._sla_migration_events == before_sla
    assert svc._migration_reservations == before_reservations


def test_phase2_operational_endpoints_reject_when_runtime_gate_unvalidated() -> None:
    reset_operational_phase2_validation(app)

    optimize_payload = _optimize_base_payload(method="proposed")
    migrate_payload = {
        "step_index": 12,
        "hosts": _migration_hosts(),
        "vms": [
            {
                "vm_id": "vm-gate",
                "requested_cpu": 4.0,
                "requested_memory": 16.0,
                "assigned_host_id": "host-0",
            }
        ],
        "migrations": [],
        "transitions": [],
    }
    sla_payload = {
        "steps": [
            {
                "hosts": _migration_hosts(),
                "vms": [
                    {
                        "vm_id": "vm-gate",
                        "host_id": "host-0",
                        "requested_cpu": 4.0,
                        "realized_cpu_utilization": 0.25,
                    }
                ],
            }
        ],
        "total_energy_kwh": 1.0,
    }

    assert client.post("/api/v1/phase2/optimize", json=optimize_payload).status_code == 503
    assert client.post("/api/v1/phase2/migrate", json=migrate_payload).status_code == 503
    assert client.post("/api/v1/phase2/sla", json=sla_payload).status_code == 503


def test_phase2_simulation_endpoints_work_when_runtime_gate_unvalidated() -> None:
    reset_operational_phase2_validation(app)

    optimize_payload = _optimize_base_payload(method="proposed")
    assert client.post(
        "/api/v1/phase2/simulate/optimize",
        json=optimize_payload,
    ).status_code == 200

    migrate_payload = {
        "step_index": 12,
        "hosts": _migration_hosts(),
        "vms": [
            {
                "vm_id": "vm-sim",
                "requested_cpu": 4.0,
                "requested_memory": 16.0,
                "assigned_host_id": "host-0",
            }
        ],
        "migrations": [],
        "transitions": [],
    }
    assert client.post(
        "/api/v1/phase2/simulate/migrate",
        json=migrate_payload,
    ).status_code == 200

    sla_payload = {
        "hypothetical": True,
        "steps": [
            {
                "hosts": _migration_hosts(),
                "vms": [
                    {
                        "vm_id": "vm-sim",
                        "host_id": "host-0",
                        "requested_cpu": 4.0,
                        "realized_cpu_utilization": 0.25,
                    }
                ],
                "migrated_vm_ids": ["vm-sim"],
            }
        ],
        "total_energy_kwh": 1.0,
    }
    assert client.post(
        "/api/v1/phase2/simulate/sla",
        json=sla_payload,
    ).status_code == 200


def test_phase2_successful_startup_validation_opens_operational_endpoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_operational_phase2_validation(app)
    monkeypatch.setattr(settings, "phase2_deployment_profile", "single-worker")
    monkeypatch.setattr(settings, "phase2_single_worker_confirmed", True)
    monkeypatch.setenv("WEB_CONCURRENCY", "1")
    monkeypatch.setenv("UVICORN_WORKERS", "1")
    monkeypatch.setenv("PHASE2_WORKERS", "1")
    monkeypatch.setattr(
        sys,
        "argv",
        ["uvicorn", "backend.app.main:app", "--workers", "1"],
    )

    asyncio.run(validate_phase2_worker_configuration())

    payload = _optimize_base_payload(method="proposed")
    assert client.post("/api/v1/phase2/optimize", json=payload).status_code == 200

    migrate_payload = {
        "step_index": 12,
        "hosts": _migration_hosts(),
        "vms": [
            {
                "vm_id": "vm-gate",
                "requested_cpu": 4.0,
                "requested_memory": 16.0,
                "assigned_host_id": "host-0",
            }
        ],
        "migrations": [],
        "transitions": [],
    }
    assert client.post("/api/v1/phase2/migrate", json=migrate_payload).status_code == 200

    sla_payload = {
        "steps": [
            {
                "hosts": _migration_hosts(),
                "vms": [
                    {
                        "vm_id": "vm-gate",
                        "host_id": "host-0",
                        "requested_cpu": 4.0,
                        "realized_cpu_utilization": 0.25,
                    }
                ],
            }
        ],
        "total_energy_kwh": 1.0,
    }
    assert client.post("/api/v1/phase2/sla", json=sla_payload).status_code == 200


def test_phase2_failed_startup_validation_keeps_operational_endpoints_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_operational_phase2_validation(app)
    monkeypatch.setattr(settings, "phase2_deployment_profile", "unsupported")
    monkeypatch.setattr(settings, "phase2_single_worker_confirmed", False)
    monkeypatch.delenv("WEB_CONCURRENCY", raising=False)
    monkeypatch.delenv("UVICORN_WORKERS", raising=False)
    monkeypatch.delenv("PHASE2_WORKERS", raising=False)
    monkeypatch.setattr(sys, "argv", ["uvicorn", "backend.app.main:app", "--workers", "1"])

    with pytest.raises(RuntimeError):
        asyncio.run(validate_phase2_worker_configuration())

    payload = _optimize_base_payload(method="proposed")
    assert client.post("/api/v1/phase2/optimize", json=payload).status_code == 503

    simulation_payload = _optimize_base_payload(method="proposed")
    assert client.post(
        "/api/v1/phase2/simulate/optimize",
        json=simulation_payload,
    ).status_code == 200


def test_phase2_client_cannot_manipulate_validation_state() -> None:
    reset_operational_phase2_validation(app)
    payload = _optimize_base_payload(method="proposed")

    response = client.post(
        "/api/v1/phase2/optimize",
        json=payload,
        headers={
            "X-Phase2-Deployment-Validated": "true",
            "X-Single-Worker-Confirmed": "true",
        },
    )
    assert response.status_code == 503


def test_status_lists_phase2_optimizers_and_phase1_unaffected() -> None:
    st = client.get("/api/v1/phase2/status")
    assert st.status_code == 200
    assert set(st.json()["supported_optimizers"]) == {
        "static",
        "ffd",
        "bfd",
        "threshold",
        "iqr_mmt",
        "mad_mmt",
        "lr_mmt",
        "predictive",
        "proposed",
    }

    p1_health = client.get("/health")
    assert p1_health.status_code == 200
    assert p1_health.json()["status"] == "healthy"
