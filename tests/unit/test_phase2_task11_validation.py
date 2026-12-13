"""Unit & integration tests for Phase 2 Task 11 (Azure 2020 Packing, Calibration, SPECpower, Pareto, Surge)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from optimization.algorithms.uncertainty_anomaly import UncertaintyAnomalyConfig
from optimization.phase2_benchmark import Phase2HardwareSpec
from optimization.phase2_task10_validation import HostTierSpec, get_supermicro_1029u_tr4_profile
from optimization.phase2_task11_validation import (
    analyze_azure2019_calibration_stability,
    analyze_specpower_profiles,
    compute_pareto_frontier,
    load_azure2020_packing_events,
    run_azure2020_packing_policy,
    run_controlled_surge_stress_test,
    summarize_azure2020_arrival_coverage,
)


def test_azure2020_online_packing_policies_and_conservation() -> None:
    """Verify online placement, departures, periodic consolidation, and VM conservation."""
    events = [
        {"vm_id": "v1", "vm_type_id": 1, "start_day": 0.001, "end_day": 0.050, "core_frac": 0.40, "mem_frac": 0.40},
        {"vm_id": "v2", "vm_type_id": 1, "start_day": 0.002, "end_day": 0.500, "core_frac": 0.40, "mem_frac": 0.40},
        {"vm_id": "v3", "vm_type_id": 2, "start_day": 0.003, "end_day": 0.500, "core_frac": 0.35, "mem_frac": 0.35},
        {"vm_id": "v4", "vm_type_id": 2, "start_day": 0.004, "end_day": 0.060, "core_frac": 0.35, "mem_frac": 0.35},
        {"vm_id": "v5", "vm_type_id": 3, "start_day": 0.010, "end_day": 0.500, "core_frac": 0.20, "mem_frac": 0.20},
    ]
    res_ff = run_azure2020_packing_policy(events, "online_first_fit_no_consolidation", window_days=0.5)
    res_bf = run_azure2020_packing_policy(events, "online_best_fit_no_consolidation", window_days=0.5)
    res_thr = run_azure2020_packing_policy(events, "periodic_threshold_consolidation", window_days=0.5)
    res_bfd = run_azure2020_packing_policy(events, "periodic_bfd_consolidation", window_days=0.5)

    for r in (res_ff, res_bf, res_thr, res_bfd):
        assert r["placement_rejections"] == 0
        assert r["vm_conservation_checks_passed"] == 144  # 0.5 days / 5 min
        assert r["active_host_hours"] > 0.0
        assert "Allocation/packing metrics only" in r["provenance_warning"]

    assert res_ff["total_migrations"] == 0
    assert res_bf["total_migrations"] == 0
    # After v1 & v4 depart, periodic consolidation should pack v2+v3+v5 (0.95 total) onto 1 host
    assert res_bfd["active_host_hours"] <= res_ff["active_host_hours"]

    with pytest.raises(ValueError, match="policy_name"):
        run_azure2020_packing_policy(events, "invalid_policy")


def test_azure2019_calibration_stability_helper() -> None:
    df = pd.DataFrame(
        [
            {
                "split": "test",
                "nominal_coverage": 0.90,
                "calibration_method": "cqr",
                "horizon_steps": 1,
                "step_index": 380,
                "actual_cpu": 50.0,
                "predicted_cpu": 48.0,
                "lower_bound": 40.0,
                "upper_bound": 60.0,
                "anomaly_flag": False,
            },
            {
                "split": "test",
                "nominal_coverage": 0.90,
                "calibration_method": "cqr",
                "horizon_steps": 1,
                "step_index": 400,
                "actual_cpu": 80.0,
                "predicted_cpu": 55.0,
                "lower_bound": 45.0,
                "upper_bound": 70.0,
                "anomaly_flag": True,
            },
        ]
    )
    out = analyze_azure2019_calibration_stability(df, nominal_coverage=0.90, calibration_method="cqr")
    h1 = out["horizons"]["h1"]
    assert h1["overall"]["n_rows"] == 2
    assert h1["overall"]["picp_pct"] == pytest.approx(50.0)
    assert h1["normal_period"]["picp_pct"] == pytest.approx(100.0)
    assert h1["anomaly_flagged"]["picp_pct"] == pytest.approx(0.0)


def test_specpower_analysis_and_pareto_frontier() -> None:
    sp = analyze_specpower_profiles()
    assert set(sp.keys()) == {"Dell PowerEdge R640", "Supermicro SYS-1029U-TR4", "Dell PowerEdge R760"}
    assert sp["Dell PowerEdge R640"]["idle_watts_measured"] == pytest.approx(55.0)
    assert sp["Supermicro SYS-1029U-TR4"]["idle_watts_measured"] == pytest.approx(61.8)
    assert sp["Dell PowerEdge R760"]["idle_watts_measured"] == pytest.approx(251.0)
    # R760 has the highest idle-to-peak ratio (33.56%)
    assert sp["Dell PowerEdge R760"]["idle_to_peak_ratio_pct"] > sp["Supermicro SYS-1029U-TR4"]["idle_to_peak_ratio_pct"]

    algos = {
        "a_opt": {"total_energy_kwh": 6.0, "vm_migration_count": 100, "sla_metrics": {"p99_host_cpu_utilization_pct": 80.0}},
        "b_dom": {"total_energy_kwh": 6.5, "vm_migration_count": 110, "sla_metrics": {"p99_host_cpu_utilization_pct": 85.0}},
        "c_opt": {"total_energy_kwh": 7.0, "vm_migration_count": 50, "sla_metrics": {"p99_host_cpu_utilization_pct": 50.0}},
    }
    pf = {p["algorithm"]: p["is_pareto_optimal"] for p in compute_pareto_frontier(algos)}
    assert pf == {"a_opt": True, "b_dom": False, "c_opt": True}


def test_azure2020_full_window_modulo_sampling_and_validation(tmp_path: Path) -> None:
    """Task 11.2 Stage 1 (HIGH-1): Verify full-window modulo sampling, determinism & validation."""
    db_path = tmp_path / "mini_az2020.sqlite"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE vmType (id INTEGER PRIMARY KEY, vmTypeId INTEGER, machineId INTEGER, "
            "core DOUBLE, memory DOUBLE, hdd DOUBLE, ssd DOUBLE, nic DOUBLE);"
        )
        conn.execute(
            "CREATE TABLE vm (vmId INTEGER PRIMARY KEY, tenantId INTEGER, vmTypeId INTEGER, "
            "priority INTEGER, starttime REAL, endtime REAL);"
        )
        conn.execute("INSERT INTO vmType VALUES (1, 10, 16, 0.25, 0.25, NULL, 0.1, 0.1);")
        # 10 preexisting VMs (starttime < 0) that must be excluded
        for i in range(10):
            conn.execute("INSERT INTO vm VALUES (?, 1, 10, 0, ?, 0.5);", (i, -1.0 - i))
        # 100 arrivals evenly spread across [0.0, 1.0) day
        for i in range(100):
            vid = 100 + i
            st = i / 100.0
            et = st + 0.10 if i % 2 == 0 else None
            conn.execute("INSERT INTO vm VALUES (?, 1, 10, 0, ?, ?);", (vid, st, et))

    ev1 = load_azure2020_packing_events(db_path, machine_id=16, window_days=1.0, sample_stride=5)
    ev2 = load_azure2020_packing_events(db_path, machine_id=16, window_days=1.0, sample_stride=5)
    assert ev1 == ev2  # Deterministic
    assert len(ev1) == 20  # 100 / 5 = 20 (preexisting excluded)
    assert all(e["start_day"] >= 0.0 for e in ev1)

    cov = summarize_azure2020_arrival_coverage(ev1, window_days=1.0, num_segments=4)
    assert cov["selected_vm_count"] == 20
    assert cov["covered_span_hours"] > 20.0  # Spans full 24h window, not earliest arrivals only
    assert all(cnt == 5 for cnt in cov["arrivals_per_segment"].values())

    # Invalid inputs rejected
    with pytest.raises(ValueError, match="sample_stride"):
        load_azure2020_packing_events(db_path, machine_id=16, sample_stride=0)
    with pytest.raises(ValueError, match="machineId"):
        load_azure2020_packing_events(db_path, machine_id=999, sample_stride=5)

    # Capacity overflow rejected (never silently accepted)
    bad_events = [
        {"vm_id": "bad", "vm_type_id": 1, "start_day": 0.01, "end_day": 0.5, "core_frac": 1.25, "mem_frac": 0.5}
    ]
    with pytest.raises(ValueError, match="Capacity overflow"):
        run_azure2020_packing_policy(bad_events, "online_first_fit_no_consolidation", window_days=0.5)


def test_azure2020_proxy_energy_migration_accounting() -> None:
    """Task 11.2 Stage 3 (MEDIUM-2): Verify zero, successful, and failed migration proxy energy."""
    # Case A: Consolidatable events (successful migrations) vs First-Fit (0 migrations)
    events_cons = [
        {"vm_id": "v1", "vm_type_id": 1, "start_day": 0.001, "end_day": 0.020, "core_frac": 0.60, "mem_frac": 0.60},
        {"vm_id": "v2", "vm_type_id": 1, "start_day": 0.002, "end_day": 0.500, "core_frac": 0.40, "mem_frac": 0.40},
        {"vm_id": "v3", "vm_type_id": 1, "start_day": 0.003, "end_day": 0.500, "core_frac": 0.40, "mem_frac": 0.40},
    ]
    r_ff = run_azure2020_packing_policy(
        events_cons, "online_first_fit_no_consolidation", window_days=0.5, migration_energy_kwh=0.0005
    )
    r_bfd = run_azure2020_packing_policy(
        events_cons, "periodic_bfd_consolidation", window_days=0.5, migration_energy_kwh=0.0005
    )
    assert r_ff["total_migrations"] == 0
    assert r_ff["conditional_migration_proxy_energy_kwh"] == 0.0
    assert r_ff["conditional_proxy_energy_kwh"] == pytest.approx(r_ff["conditional_running_proxy_energy_kwh"], abs=1e-4)

    assert r_bfd["total_migrations"] >= 1
    assert r_bfd["conditional_migration_proxy_energy_kwh"] == pytest.approx(
        r_bfd["total_migrations"] * 0.0005, abs=1e-4
    )
    assert r_bfd["conditional_proxy_energy_kwh"] == pytest.approx(
        r_bfd["conditional_running_proxy_energy_kwh"] + r_bfd["conditional_migration_proxy_energy_kwh"],
        abs=2e-4,
    )
    assert r_bfd["energy_proxy_assumptions"]["is_measured_electricity"] is False

    # Case B: Unconsolidatable VMs (2 VMs each 0.70 core -> cannot fit on 1 host -> 0 migrations)
    events_full = [
        {"vm_id": "b1", "vm_type_id": 1, "start_day": 0.001, "end_day": 0.500, "core_frac": 0.70, "mem_frac": 0.70},
        {"vm_id": "b2", "vm_type_id": 1, "start_day": 0.002, "end_day": 0.500, "core_frac": 0.70, "mem_frac": 0.70},
    ]
    r_fail = run_azure2020_packing_policy(
        events_full, "periodic_bfd_consolidation", window_days=0.5, migration_energy_kwh=0.0005
    )
    assert r_fail["total_migrations"] == 0
    assert r_fail["conditional_migration_proxy_energy_kwh"] == 0.0


def test_surge_stress_test_information_isolation() -> None:
    """Task 11.2 Stage 4 (MEDIUM-1): Surge applies only to realized t+1 after optimizer decisions."""
    win = {
        "eval_steps": [377, 378, 379],
        "vm_specs": [
            {"vm_id": f"v{i}", "requested_cpu": 40.0, "requested_memory": 32.0, "initial_cpu_util": 0.50}
            for i in range(4)
        ],
        "step_cpu_map": {
            s: {f"v{i}": 0.50 for i in range(4)} for s in (377, 378, 379, 380)
        },
        "vm_count": 4,
    }

    class _EmptyProvider:
        def get_step_predictions(self, *args, **kwargs):
            return {}

    sm = get_supermicro_1029u_tr4_profile()
    tiers = [HostTierSpec("Supermicro", 2, 56.0, 384.0, sm, 2.5, True, "test")]
    tuned = {
        "threshold": {"upper_threshold": 0.90, "lower_threshold": 0.35},
        "iqr_mmt": {"safety_parameter": 0.5, "lower_threshold": 0.25},
        "proposed": UncertaintyAnomalyConfig().to_dict(),
    }
    res = run_controlled_surge_stress_test(
        test_window_data=win,
        test_forecast_provider=_EmptyProvider(),
        tuned_params=tuned,
        tiers=tiers,
        hardware_spec=Phase2HardwareSpec(),
        surge_levels=(0.0, 0.30),
    )
    # Because optimizers see identical unperturbed step-t loads (0.50), migration decisions match!
    assert res["surge_plus_00pct"]["is_synthetic_perturbation"] is False
    assert res["surge_plus_30pct"]["is_synthetic_perturbation"] is True
    for ak in ("static", "bfd", "threshold", "iqr_mmt", "predictive_uncalibrated", "proposed"):
        assert (
            res["surge_plus_00pct"]["algorithms"][ak]["migrations"]
            == res["surge_plus_30pct"]["algorithms"][ak]["migrations"]
        )
    # Realized +30% surge strictly increases realized P99 host CPU on static (from 71.4% to 114.3% -> SLATAH=100%)
    assert res["surge_plus_00pct"]["algorithms"]["static"]["slatah_pct"] == 0.0
    assert res["surge_plus_30pct"]["algorithms"]["static"]["slatah_pct"] == pytest.approx(100.0)

