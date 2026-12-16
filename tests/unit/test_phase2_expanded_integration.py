"""Unit tests for Phase 2 Task 7: Forecasting, Uncertainty Calibration & Anomaly Integration."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.anomaly.base import compute_expanded_10part_split_boundaries
from ml.forecasting.calibration import conformal_finite_sample_quantile
from ml.forecasting.integration import (
    UNIFIED_PREDICTION_COLUMNS,
    UnifiedForecastProvider,
    UnifiedPredictionRecord,
    build_unified_prediction_dataframe,
    compute_aligned_expanded_boundaries,
    pivot_and_align_anomaly_signals,
)
from ml.forecasting.split import create_multi_horizon_targets
from ml.preprocessing.azure_2019_features import extract_azure_2019_features


def _make_workload_and_anomalies(
    n_vms: int = 4,
    n_steps: int = 90,
    seed: int = 42,
    mutate_test_anomalies: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.RandomState(seed)
    wl_rows = []
    for v in range(n_vms):
        for s in range(n_steps):
            cpu = float(np.clip(20.0 + 5.0 * np.sin(s / 5.0) + rng.normal(0, 1.5), 1.0, 95.0))
            wl_rows.append(
                {
                    "timestamp": s * 300,
                    "vm_id": f"vm_{v:02d}",
                    "min_cpu": max(0.0, cpu - 2.0),
                    "max_cpu": min(100.0, cpu + 3.0),
                    "avg_cpu": cpu,
                    "vm_category": "Interactive",
                    "vm_vcpu": 4.0,
                    "vm_ram_gb": 8.0,
                }
            )
    wl_df = create_multi_horizon_targets(
        extract_azure_2019_features(pd.DataFrame(wl_rows)), horizons=(1, 3, 6)
    ).sort_values(["timestamp", "vm_id"]).reset_index(drop=True)

    # Create synthetic long-format Task 6 anomaly outputs for all 3 detectors
    anom_rows = []
    for det in ("isolation_forest", "rolling_mad", "forecast_residual"):
        for r in wl_df.itertuples(index=False):
            # Inject intentional NaN on step 0 to test missing-value preservation
            if r.step_index == 0 and det == "rolling_mad":
                sc, sev, flg, dr = np.nan, 0.0, False, "insufficient_history"
            else:
                base_sc = float(rng.uniform(0.1, 1.0))
                if mutate_test_anomalies and r.step_index >= 70:
                    base_sc = 50.0
                    sev = 0.99
                    flg = True
                    dr = "surge"
                else:
                    sev = float(np.clip(base_sc * 0.6, 0.0, 1.0))
                    flg = sev > 0.55
                    dr = "surge" if flg else "normal"
                sc = base_sc
            anom_rows.append(
                {
                    "vm_id": r.vm_id,
                    "timestamp": int(r.timestamp),
                    "step_index": int(r.step_index),
                    "avg_cpu": float(r.avg_cpu),
                    "detector_name": det,
                    "anomaly_score": sc,
                    "anomaly_severity": sev,
                    "threshold": 0.9,
                    "is_anomaly": flg,
                    "direction": dr,
                }
            )
    return wl_df, pd.DataFrame(anom_rows)


@pytest.mark.unit
def test_aligned_boundaries_enforce_purge_gaps_and_h6_tail_trim() -> None:
    """Multi-horizon alignment must preserve purge gaps and trim tail steps lacking target_h6."""
    wl_df, _ = _make_workload_and_anomalies(n_vms=4, n_steps=90)
    base = compute_expanded_10part_split_boundaries(wl_df, cohort_b_cutoff_step=40, purge_gap_steps=6)
    aligned, note = compute_aligned_expanded_boundaries(wl_df, base_boundaries=base, horizons=(1, 3, 6))

    assert aligned.train_step_max + 6 < aligned.val_step_min
    assert aligned.val_step_max + 6 < aligned.cal_step_min
    assert aligned.cal_step_max + 6 < aligned.test_step_min
    assert aligned.test_step_max == 83  # 89 - 6
    assert note["trimmed_tail_steps_for_h6_alignment"] == 6


@pytest.mark.unit
def test_anomaly_alignment_prevents_duplicates_missing_values_and_test_leakage() -> None:
    """Alignment must be strictly 1-to-1, preserve NaNs, reject duplicate keys, and have zero test leakage."""
    wl_clean, anom_clean = _make_workload_and_anomalies(n_vms=4, n_steps=90, mutate_test_anomalies=False)
    wl_mut, anom_mut = _make_workload_and_anomalies(n_vms=4, n_steps=90, mutate_test_anomalies=True)

    # Calibration window strictly steps 50..62 (well before test mutation at step >= 70)
    aligned_c, audit_c = pivot_and_align_anomaly_signals(
        wl_clean, anom_clean, cal_step_min=50, cal_step_max=62, target_tail_rate=0.05
    )
    aligned_m, audit_m = pivot_and_align_anomaly_signals(
        wl_mut, anom_mut, cal_step_min=50, cal_step_max=62, target_tail_rate=0.05
    )

    assert len(aligned_c) == len(wl_clean)
    assert audit_c["exact_row_conservation"] is True
    # Zero test leakage: mutating test-step anomalies must NOT change calibrated combined threshold!
    assert audit_c["combined_anomaly_threshold"] == pytest.approx(
        audit_m["combined_anomaly_threshold"], abs=1e-12
    )
    # Missing detector score on step 0 preserved as NaN (not fabricated), while other detectors still combine
    step0_rm = aligned_c.loc[aligned_c["step_index"] == 0, "rolling_mad_score"]
    assert step0_rm.isna().all()
    assert aligned_c.loc[aligned_c["step_index"] == 0, "combined_anomaly_severity"].notna().all()

    # Duplicate key guard: injecting duplicate (vm_id, timestamp, detector_name) must raise ValueError
    dup_anom = pd.concat([anom_clean, anom_clean.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        pivot_and_align_anomaly_signals(wl_clean, dup_anom, cal_step_min=50, cal_step_max=62)


@pytest.mark.unit
def test_unified_prediction_schema_interval_validity_and_provider_reproducibility(tmp_path) -> None:
    """Unified prediction builder & provider must enforce schema, bounds, finite-sample edge cases & determinism."""
    wl_df, anom_df = _make_workload_and_anomalies(n_vms=4, n_steps=90)
    aligned_1, _ = pivot_and_align_anomaly_signals(wl_df, anom_df, cal_step_min=50, cal_step_max=62)
    aligned_2, _ = pivot_and_align_anomaly_signals(wl_df, anom_df, cal_step_min=50, cal_step_max=62)
    pd.testing.assert_frame_equal(aligned_1, aligned_2)

    sub = aligned_1[aligned_1["step_index"] == 75].copy().reset_index(drop=True)
    pred = np.array([20.0, 35.0, 50.0, 10.0])
    lo = np.array([15.0, 28.0, 42.0, 0.0])
    hi = np.array([25.0, 42.0, 58.0, 18.0])

    # Inverted interval must be rejected
    with pytest.raises(ValueError, match="lower_bound > upper_bound"):
        build_unified_prediction_dataframe(
            sub, "cohort_a", 1, pred, hi, lo, 0.90, "XGBoost", "split_conformal", "test"
        )

    # Conformal finite-sample edge case: k > n -> +inf
    assert np.isinf(conformal_finite_sample_quantile([1.0, 2.0, 3.0], alpha=0.05))

    uni = build_unified_prediction_dataframe(
        sub, "cohort_a", 1, pred, lo, hi, 0.90, "XGBoost", "split_conformal", "test"
    )
    assert list(uni.columns) == UNIFIED_PREDICTION_COLUMNS
    assert np.all(uni["lower_bound"] <= uni["upper_bound"])
    assert np.allclose(uni["uncertainty_width"], uni["upper_bound"] - uni["lower_bound"])

    pq_path = tmp_path / "unified.parquet"
    uni.to_parquet(pq_path, index=False)
    provider = UnifiedForecastProvider.from_parquet(pq_path)
    step_map = provider.get_step_predictions(step_index=75, horizon_steps=1, nominal_coverage=0.90)
    assert len(step_map) == 4
    rec = step_map["vm_00"]
    assert isinstance(rec, UnifiedPredictionRecord)
    assert rec.lower_bound <= rec.upper_bound
    assert 0.0 <= rec.combined_anomaly_severity <= 1.0
