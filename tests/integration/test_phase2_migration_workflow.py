"""Integration Tests for Phase 2 Task 9 End-to-End Consolidation & Migration Workflow.

Covers Test Item 25 (End-to-end consolidation workflow) plus verification of all
generated Task 9 reports, JSON summaries, event logs, energy conservation, and safety invariants.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from ml.forecasting.integration import UnifiedForecastProvider
from optimization.algorithms.uncertainty_anomaly import UncertaintyAnomalyConfig
from optimization.migration import ConsolidationOrchestrator, ConsolidationOrchestratorConfig
from optimization.phase2_benchmark import (
    TEST_STEP_MIN,
    Phase2HardwareSpec,
    load_canonical_r640_profile,
    preindex_forecast_provider,
    prepare_cohort_window_data,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MIG_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "phase2" / "migration_integration"
REPORTS_DIR = PROJECT_ROOT / "reports" / "phase2"

REQUIRED_REPORTS = [
    "vm_consolidation_migration_design.md",
    "vm_migration_experimental_results.md",
    "host_lifecycle_energy_analysis.md",
    "task9_implementation_summary.md",
]


def test_task9_reports_and_json_artifacts_exist() -> None:
    for fname in REQUIRED_REPORTS:
        p = REPORTS_DIR / fname
        assert p.exists(), f"Missing required Task 9 report: {p}"
        assert p.stat().st_size > 400

    for fname in ("migration_integration_summary.json", "migration_event_logs.json", "manifest.json"):
        p = MIG_DATA_DIR / fname
        assert p.exists(), f"Missing required Task 9 JSON artifact: {p}"
        assert p.stat().st_size > 100


def test_task9_summary_energy_safety_and_scenarios_consistency() -> None:
    data = json.loads((MIG_DATA_DIR / "migration_integration_summary.json").read_text(encoding="utf-8"))

    # Verify all 7 scenarios + lifecycle state comparison exist
    for key in (
        "scenario_a_cohort_a",
        "scenario_a_cohort_b",
        "scenario_b1_real_rising",
        "scenario_b2_controlled_activation",
        "scenario_c_real_decreasing",
        "scenario_d_real_burst",
        "scenario_e_real_anomaly",
        "scenario_f_migration_failure",
        "scenario_g_insufficient_capacity",
        "host_lifecycle_state_comparison",
    ):
        assert key in data

    # Verify exact energy conservation and zero safety violations across real scenarios & lifecycle policies
    to_check = [
        data["scenario_a_cohort_a"]["proposed"],
        data["scenario_a_cohort_b"]["proposed"],
        data["scenario_b1_real_rising"]["proposed"],
        data["scenario_c_real_decreasing"]["proposed"],
        data["scenario_d_real_burst"]["proposed"],
        data["scenario_e_real_anomaly"]["anomaly_on"],
        data["scenario_e_real_anomaly"]["anomaly_off"],
        data["host_lifecycle_state_comparison"]["standby"],
        data["host_lifecycle_state_comparison"]["low_power"],
        data["host_lifecycle_state_comparison"]["off"],
    ]
    for m in to_check:
        e = m["energy"]
        sf = m["safety"]
        e_sum = e["running_energy_kwh"] + e["migration_energy_kwh"] + e["transition_energy_kwh"]
        assert abs(e["total_energy_kwh"] - e_sum) < 2e-6
        dur_h = (m["steps_executed"] * 300.0) / 3600.0
        assert abs(e["average_running_power_watts"] - (e["running_energy_kwh"] * 1000.0 / dur_h)) < 0.02
        assert abs(e["effective_average_total_power_watts"] - (e["total_energy_kwh"] * 1000.0 / dur_h)) < 0.02
        assert sf["vm_conservation_violations"] == 0
        assert sf["cpu_capacity_violations"] == 0
        assert sf["ram_capacity_violations"] == 0
        assert sf["inactive_host_vm_violations"] == 0
        assert sf["unplaced_vm_count"] == 0

    # Verify Scenario B2 controlled host activation & Scenario F rollback integrity
    assert data["scenario_b2_controlled_activation"]["is_controlled_simulation"] is True
    assert data["scenario_b2_controlled_activation"]["starting_steps_observed"] >= 1
    assert data["scenario_f_migration_failure"]["rollback_verified"] is True
    assert data["scenario_f_migration_failure"]["migration_energy_charged_kwh"] == 0.0
    assert data["scenario_g_insufficient_capacity"]["explicit_probe_rejection"]["rejection_reason"] == "ram_capacity_exceeded"

    # Verify Task 9.2 report consistency corrections
    lifecycle_md = (REPORTS_DIR / "host_lifecycle_energy_analysis.md").read_text(encoding="utf-8")
    assert "both `STANDBY -> ACTIVE` and `OFF -> ACTIVE` share the exact same configurable startup assumption" in lifecycle_md
    assert "0.1 s" in lifecycle_md
    design_md = (REPORTS_DIR / "vm_consolidation_migration_design.md").read_text(encoding="utf-8")
    assert "14. Record execution latency" in design_md
    exp_md = (REPORTS_DIR / "vm_migration_experimental_results.md").read_text(encoding="utf-8")
    assert "Why Proposed Consumed More Energy Than BFD" in exp_md


def test_task9_end_to_end_real_azure_cohort_b_workflow() -> None:
    wl_path = PROJECT_ROOT / "data" / "processed" / "phase2" / "expanded_10part" / "cohort_b_high_cpu_bursty.parquet"
    pred_path = PROJECT_ROOT / "data" / "processed" / "phase2" / "forecasting_uncertainty" / "cohort_b_unified_predictions.parquet"
    if not wl_path.exists() or not pred_path.exists():
        pytest.skip("Expanded Phase 2 Parquets not present.")

    df = pd.read_parquet(wl_path)
    prov = UnifiedForecastProvider.from_parquet(pred_path)
    steps = list(range(TEST_STEP_MIN, TEST_STEP_MIN + 8))
    win = prepare_cohort_window_data(df, steps[0], steps[-1])
    preidx = preindex_forecast_provider(prov, eval_steps=steps, nominal_coverage=0.90)

    cfg = ConsolidationOrchestratorConfig(
        hardware_spec=Phase2HardwareSpec(),
        optimizer_config=UncertaintyAnomalyConfig(
            interval_strategy="split_conformal",
            cpu_safety_margin=0.80,
            consolidation_threshold=0.25,
            migration_penalty_factor=1.00,
        ),
    )
    orch = ConsolidationOrchestrator.from_window_data(
        window_data=win,
        cluster_size=14,
        config=cfg,
        power_profile=load_canonical_r640_profile(None),
        preindexed_predictions=preidx,
    )
    orch.run_trace(steps, win["step_cpu_map"])
    summ = orch.get_summary()

    assert summ["steps_executed"] == 8
    assert summ["migration"]["successful_migrations"] > 0
    assert summ["consolidation"]["evacuated_hosts"] > 0
    assert summ["safety"]["vm_conservation_violations"] == 0
    assert summ["safety"]["ram_capacity_violations"] == 0
    assert summ["safety"]["inactive_host_vm_violations"] == 0
