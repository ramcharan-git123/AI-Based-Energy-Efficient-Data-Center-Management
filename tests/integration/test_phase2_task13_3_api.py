"""Integration and validation tests for Task 13.3 Phase 2 Optimize, Migrate & SLA APIs."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services.phase2_service import (
    Phase2Service,
    clear_phase2_service_cache,
    get_phase2_service,
)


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
    yield
    app.dependency_overrides.clear()
    clear_phase2_service_cache()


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

    resp = client.post("/api/v1/phase2/migrate", json=payload)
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

    resp = client.post("/api/v1/phase2/sla", json=req)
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
    r_nomig = client.post("/api/v1/phase2/sla", json=req_nomig)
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
