"""Integration test verifying Task 6 anomaly detection artifacts & cross-cohort schema integrity."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.anomaly.base import ANOMALY_OUTPUT_COLUMNS

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
ANOMALY_DIR = PROJECT_ROOT / "data" / "processed" / "phase2" / "anomaly_detection"
SUMMARY_JSON = PROJECT_ROOT / "reports" / "phase2" / "anomaly_detection_summary.json"
REPORT_MD = PROJECT_ROOT / "reports" / "phase2" / "anomaly_detection_report.md"


@pytest.mark.integration
def test_phase2_anomaly_detection_outputs_and_invariants() -> None:
    """Verify generated Task 6 outputs exist, match schema, preserve cohorts, and enforce splits."""
    if not SUMMARY_JSON.exists():
        pytest.skip("Task 6 anomaly detection outputs not yet generated.")

    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    assert REPORT_MD.exists()
    assert (ANOMALY_DIR / "manifest.json").exists()

    for cohort_key in ("cohort_a", "cohort_b"):
        c_meta = summary["cohorts"][cohort_key]
        pq_path = ANOMALY_DIR / f"{cohort_key}_anomaly_scores.parquet"
        viz_path = ANOMALY_DIR / f"{cohort_key}_viz_data.json"
        assert pq_path.exists()
        assert viz_path.exists()

        b = c_meta["split_boundaries"]
        assert b["train_step_max"] <= 244
        assert b["train_step_max"] + b["purge_gap_steps"] < b["val_step_min"]
        assert b["val_step_max"] + b["purge_gap_steps"] < b["cal_step_min"]
        assert b["cal_step_max"] + b["purge_gap_steps"] < b["test_step_min"]

        df = pd.read_parquet(pq_path)
        assert list(df.columns) == ANOMALY_OUTPUT_COLUMNS
        assert set(df["detector_name"].unique()) == {
            "isolation_forest",
            "rolling_mad",
            "forecast_residual",
        }
        assert np.all((df["anomaly_severity"] >= 0.0) & (df["anomaly_severity"] <= 1.0))

        # Verify threshold consistency on every finite row
        finite = np.isfinite(df["anomaly_score"].to_numpy())
        assert np.all(
            df.loc[finite, "is_anomaly"] == (df.loc[finite, "anomaly_score"] > df.loc[finite, "threshold"])
        )
        assert np.all(~df.loc[~finite, "is_anomaly"])

    # Verify Cohort A and Cohort B VM IDs remain strictly disjoint
    df_a = pd.read_parquet(ANOMALY_DIR / "cohort_a_anomaly_scores.parquet", columns=["vm_id"])
    df_b = pd.read_parquet(ANOMALY_DIR / "cohort_b_anomaly_scores.parquet", columns=["vm_id"])
    assert set(df_a["vm_id"].unique()).isdisjoint(set(df_b["vm_id"].unique()))
