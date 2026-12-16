"""Integration Tests for Phase 2 Task 8 Multi-Objective Optimization Pipeline & Artifacts.

Verifies:
- End-to-end execution of `run_test_comparison_and_ablation` on real Cohort B test slice.
- Presence, schema completeness, and cross-consistency of all generated Task 8 JSON artifacts
  and 5 Markdown reports under `reports/phase2/` and `data/processed/phase2/optimization/`.
- Zero hard constraint violations, zero unplaced VMs, zero RAM violations, and strict
  Validation-only tuning boundaries across both Cohort A and Cohort B.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from ml.forecasting.integration import UnifiedForecastProvider
from optimization.algorithms.uncertainty_anomaly import UncertaintyAnomalyConfig
from optimization.phase2_benchmark import (
    TEST_STEP_MAX,
    TEST_STEP_MIN,
    VAL_STEP_MAX,
    VAL_STEP_MIN,
    Phase2HardwareSpec,
    load_canonical_r640_profile,
    prepare_cohort_window_data,
    run_test_comparison_and_ablation,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OPT_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "phase2" / "optimization"
REPORTS_DIR = PROJECT_ROOT / "reports" / "phase2"

REQUIRED_REPORTS = [
    "multi_objective_optimization_design.md",
    "optimization_experimental_results.md",
    "optimization_ablation_study.md",
    "optimization_sensitivity_analysis.md",
    "task8_implementation_summary.md",
]

REQUIRED_DATA_JSONS = [
    "optimization_experiment_summary.json",
    "ablation_results.json",
    "sensitivity_results.json",
    "cohort_a_validation_tuning.json",
    "cohort_b_validation_tuning.json",
    "cohort_a_test_timeseries.json",
    "cohort_b_test_timeseries.json",
    "manifest.json",
]


def test_task8_reports_and_json_artifacts_exist() -> None:
    for fname in REQUIRED_REPORTS:
        p = REPORTS_DIR / fname
        assert p.exists(), f"Missing required Task 8 report: {p}"
        assert p.stat().st_size > 500, f"Report unexpectedly empty: {p}"

    for fname in REQUIRED_DATA_JSONS:
        p = OPT_DATA_DIR / fname
        assert p.exists(), f"Missing required Task 8 JSON artifact: {p}"
        assert p.stat().st_size > 100, f"JSON artifact unexpectedly empty: {p}"


def test_task8_experiment_summary_integrity_and_zero_leakage() -> None:
    summary = json.loads((OPT_DATA_DIR / "optimization_experiment_summary.json").read_text(encoding="utf-8"))
    prov = summary["provenance"]

    assert prov["validation_steps"] == [VAL_STEP_MIN, VAL_STEP_MAX]
    assert prov["test_steps"] == [TEST_STEP_MIN, TEST_STEP_MAX]
    assert prov["hardware_spec"]["measured_idle_watts"] == 55.0
    assert prov["hardware_spec"]["measured_peak_watts"] == 469.0
    assert prov["hardware_spec"]["ram_overcommit_ratio"] == 1.0

    for ck in ("cohort_a", "cohort_b"):
        cdata = summary["cohorts"][ck]
        assert cdata["validation_prediction_provenance"]["test_data_accessed"] is False
        assert cdata["validation_tuning"]["test_data_accessed"] is False
        assert cdata["sensitivity"]["evaluation_split"] == "validation_only"
        assert cdata["sensitivity"]["validation_steps"] == [VAL_STEP_MIN, VAL_STEP_MAX]

        main = cdata["test_results"]["main_comparison"]
        assert set(main.keys()) == {"static", "ffd", "bfd", "threshold", "proposed"}
        for ak, metrics in main.items():
            assert metrics["constraint_violations"] == 0, f"{ck}/{ak} had constraint violations"
            assert metrics["unplaced_vm_count"] == 0, f"{ck}/{ak} had unplaced VMs"
            assert metrics["ram_capacity_violations"] == 0, f"{ck}/{ak} had RAM violations"
            assert metrics["total_energy_kwh"] > 0.0
            assert "average_running_power_watts" in metrics
            assert "effective_average_total_power_watts" in metrics
            dur_h = metrics["simulated_duration_hours"]
            assert abs(metrics["average_running_power_watts"] - (metrics["running_energy_kwh"] * 1000.0 / dur_h)) < 0.05
            assert abs(metrics["effective_average_total_power_watts"] - (metrics["total_energy_kwh"] * 1000.0 / dur_h)) < 0.05
            assert metrics["effective_average_total_power_watts"] >= metrics["average_running_power_watts"] - 1e-6

        abl = cdata["test_results"]["ablation_study"]
        assert set(abl.keys()) == {
            "without_both",
            "without_anomaly",
            "without_uncertainty",
            "complete_proposed",
        }
        iv = cdata["test_results"]["interval_strategy_comparison"]
        assert set(iv.keys()) == {"split_conformal", "cqr", "hybrid_anomaly_cqr"}

    # Verify Task 8.1 audit clarifications exist in design and sensitivity reports
    sens_md = (REPORTS_DIR / "optimization_sensitivity_analysis.md").read_text(encoding="utf-8")
    assert "not directly comparable" in sens_md
    design_md = (REPORTS_DIR / "multi_objective_optimization_design.md").read_text(encoding="utf-8")
    assert "greedy per-step multi-objective online heuristic" in design_md
    assert "not** tuned on Validation" in design_md


def test_task8_end_to_end_real_cohort_slice_execution() -> None:
    wl_path = PROJECT_ROOT / "data" / "processed" / "phase2" / "expanded_10part" / "cohort_b_high_cpu_bursty.parquet"
    pred_path = PROJECT_ROOT / "data" / "processed" / "phase2" / "forecasting_uncertainty" / "cohort_b_unified_predictions.parquet"
    if not wl_path.exists() or not pred_path.exists():
        pytest.skip("Expanded Phase 2 Parquets not present.")

    wl_df = pd.read_parquet(wl_path)
    provider = UnifiedForecastProvider.from_parquet(pred_path)
    # Fast 5-step real test slice [377..381] verifying full 5-algorithm + 4-ablation pipeline
    window = prepare_cohort_window_data(wl_df, TEST_STEP_MIN, TEST_STEP_MIN + 4)
    res = run_test_comparison_and_ablation(
        test_window_data=window,
        test_forecast_provider=provider,
        selected_threshold_params={"upper_threshold": 0.75, "lower_threshold": 0.25},
        selected_proposed_config=UncertaintyAnomalyConfig(interval_strategy="hybrid_anomaly_cqr"),
        cluster_size=14,
        hardware_spec=Phase2HardwareSpec(),
        power_profile=load_canonical_r640_profile(None),
    )
    assert res["step_count"] == 5
    for ak, m in res["main_comparison"].items():
        assert m["constraint_violations"] == 0, f"{ak} violated constraints"
        assert m["unplaced_vm_count"] == 0
        assert m["ram_capacity_violations"] == 0
    assert len(res["ablation_study"]) == 4
