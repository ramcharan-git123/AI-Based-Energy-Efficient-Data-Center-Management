"""Integration test validating Task 7 expanded forecasting, calibration & anomaly integration outputs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.forecasting.integration import UNIFIED_PREDICTION_COLUMNS, UnifiedForecastProvider

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = PROJECT_ROOT / "data" / "processed" / "phase2" / "forecasting_uncertainty"
SUMMARY_JSON = PROJECT_ROOT / "reports" / "phase2" / "forecasting_integration_summary.json"


@pytest.mark.integration
def test_phase2_expanded_integration_artifacts_and_contracts() -> None:
    """Verify all Task 7 outputs, reports, interval validity, and Task 8 provider API."""
    if not SUMMARY_JSON.exists():
        pytest.skip("Task 7 integration outputs not yet generated.")

    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    for rep in (
        "expanded_forecasting_report.md",
        "expanded_uncertainty_calibration_report.md",
        "forecast_anomaly_integration_report.md",
        "forecasting_integration_summary.json",
    ):
        assert (PROJECT_ROOT / "reports" / "phase2" / rep).exists()

    for fname in ("manifest.json", "model_comparison_results.json", "calibration_results.json"):
        assert (OUT_DIR / fname).exists()

    for cohort_key in ("cohort_a", "cohort_b"):
        pq = OUT_DIR / f"{cohort_key}_unified_predictions.parquet"
        viz = OUT_DIR / f"{cohort_key}_viz_data.json"
        assert pq.exists()
        assert viz.exists()

        b = summary["cohorts"][cohort_key]["split_boundaries"]
        assert b["train_step_max"] <= 244
        assert b["train_step_max"] + 6 < b["val_step_min"]
        assert b["val_step_max"] + 6 < b["cal_step_min"]
        assert b["cal_step_max"] + 6 < b["test_step_min"]

        df = pd.read_parquet(pq)
        assert list(df.columns) == UNIFIED_PREDICTION_COLUMNS
        assert set(df["horizon_steps"].unique()) == {1, 3, 6}
        assert set(df["calibration_method"].unique()) == {"split_conformal", "cqr"}
        assert np.all(df["lower_bound"] >= 0.0)
        assert np.all(df["upper_bound"] <= 100.0)
        assert np.all(df["lower_bound"] <= df["upper_bound"] + 1e-7)
        assert np.all((df["combined_anomaly_severity"] >= 0.0) & (df["combined_anomaly_severity"] <= 1.0))

        # Verify zero duplicate keys per (split, horizon, coverage, calibration_method, timestamp, vm_id)
        assert not df.duplicated(
            subset=["split", "horizon_steps", "nominal_coverage", "calibration_method", "timestamp", "vm_id"]
        ).any()

        # Verify Task 8 provider interface returns clean UnifiedPredictionRecords
        provider = UnifiedForecastProvider(df)
        recs = provider.get_step_predictions(
            step_index=b["test_step_min"],
            horizon_steps=1,
            nominal_coverage=0.90,
            calibration_method="split_conformal",
        )
        assert len(recs) > 0
