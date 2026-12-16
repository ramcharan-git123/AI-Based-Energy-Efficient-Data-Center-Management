"""Unit tests for Phase 2 Task 6: Anomaly Detection Models, Leakage Guards & Output Contract."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.anomaly.base import (
    ANOMALY_OUTPUT_COLUMNS,
    AnomalySignal,
    compute_expanded_10part_split_boundaries,
    label_split_column,
)
from ml.anomaly.detectors import (
    ANOMALY_FEATURE_COLS,
    ForecastResidualDetector,
    IsolationForestDetector,
    RollingMADDetector,
)
from ml.anomaly.evaluation import (
    compute_cross_detector_agreement,
    run_synthetic_perturbation_sensitivity,
)
from ml.forecasting.split import create_multi_horizon_targets
from ml.preprocessing.azure_2019_features import extract_azure_2019_features


def _make_synthetic_workload(
    n_vms: int = 8,
    n_steps: int = 90,
    seed: int = 42,
    inject_gap: tuple[str, int] | None = ("vm_000", 72),
    mutate_test_after_step: int | None = None,
) -> pd.DataFrame:
    """Create a realistic synthetic multi-VM time-series with exact Azure 2019 columns."""
    rng = np.random.RandomState(seed)
    rows = []
    for v in range(n_vms):
        vm_id = f"vm_{v:03d}"
        base = 15.0 + 5.0 * (v % 4)
        for s in range(n_steps):
            if inject_gap is not None and vm_id == inject_gap[0] and s == inject_gap[1]:
                continue
            cpu = float(np.clip(base + 4.0 * np.sin(s / 6.0) + rng.normal(0.0, 1.2), 1.0, 95.0))
            if mutate_test_after_step is not None and s >= mutate_test_after_step:
                cpu = 96.0
            rows.append(
                {
                    "timestamp": s * 300,
                    "vm_id": vm_id,
                    "min_cpu": max(0.0, cpu - 2.0),
                    "max_cpu": min(100.0, cpu + 3.0),
                    "avg_cpu": cpu,
                    "vm_category": "Interactive" if v % 2 == 0 else "Delay-insensitive",
                    "vm_vcpu": 4.0,
                    "vm_ram_gb": 8.0,
                }
            )
    df = pd.DataFrame(rows)
    df = extract_azure_2019_features(df)
    df = create_multi_horizon_targets(df, target_col="avg_cpu", horizons=(1, 3, 6))
    return df.sort_values(["timestamp", "vm_id"]).reset_index(drop=True)


@pytest.mark.unit
def test_split_boundaries_enforce_purge_gaps_and_ordering() -> None:
    """4-way split boundaries must enforce strict chronological ordering and purge gaps."""
    df = _make_synthetic_workload(n_vms=4, n_steps=90)
    b = compute_expanded_10part_split_boundaries(df, cohort_b_cutoff_step=244, purge_gap_steps=6)
    assert b.train_step_max + 6 < b.val_step_min
    assert b.val_step_max + 6 < b.cal_step_min
    assert b.cal_step_max + 6 < b.test_step_min

    # Verify full 10-partition timeline (0..445) respects Cohort B cutoff <= 244
    long_steps = pd.DataFrame({"step_index": list(range(446))})
    b_long = compute_expanded_10part_split_boundaries(
        long_steps, cohort_b_cutoff_step=244, purge_gap_steps=6
    )
    assert b_long.train_step_max == 244
    assert b_long.val_step_min == 251
    assert b_long.val_step_max + 6 < b_long.cal_step_min
    assert b_long.cal_step_max + 6 < b_long.test_step_min
    assert b_long.test_step_max == 445


@pytest.mark.unit
@pytest.mark.parametrize(
    "detector_factory",
    [
        lambda: IsolationForestDetector(n_estimators=50, random_seed=42),
        lambda: RollingMADDetector(window_steps=8, min_periods=4, random_seed=42),
        lambda: ForecastResidualDetector(random_seed=42),
    ],
)
def test_detector_correctness_missing_values_schema_and_interface(detector_factory) -> None:
    """Every detector must handle gaps without fabrication, emit exact schema & valid AnomalySignals."""
    df = _make_synthetic_workload(n_vms=6, n_steps=90, inject_gap=("vm_000", 72))
    b = compute_expanded_10part_split_boundaries(df, cohort_b_cutoff_step=40, purge_gap_steps=4)
    splits = label_split_column(df, b)

    train_df = df[splits == "train"]
    val_df = df[splits == "val"]
    pre_test = df[df["step_index"] <= b.cal_step_max]
    cal_mask = (pre_test["step_index"] >= b.cal_step_min).to_numpy()

    det = detector_factory()
    det.fit(train_df, val_df=val_df)
    cal_params = det.calibrate_threshold(pre_test, target_tail_rate=0.05, eval_mask=cal_mask)
    assert np.isfinite(cal_params.threshold)

    scored = det.score_dataframe(df, split_labels=splits)
    assert list(scored.columns) == ANOMALY_OUTPUT_COLUMNS
    assert len(scored) == len(df)

    # Threshold & severity invariants
    finite = np.isfinite(scored["anomaly_score"].to_numpy())
    assert np.all(scored.loc[finite, "is_anomaly"] == (scored.loc[finite, "anomaly_score"] > cal_params.threshold))
    assert np.all(~scored.loc[~finite, "is_anomaly"])
    assert np.all((scored["anomaly_severity"] >= 0.0) & (scored["anomaly_severity"] <= 1.0))

    # Row immediately after gap (vm_000, step 73) must NOT fabricate history -> NaN score & insufficient_history
    post_gap = scored[(scored["vm_id"] == "vm_000") & (scored["step_index"] == 73)].iloc[0]
    assert pd.isna(post_gap["anomaly_score"])
    assert bool(post_gap["is_anomaly"]) is False
    assert post_gap["direction"] == "insufficient_history"

    # Integration contract: predict_signals returns AnomalySignal instances with no cluster mutation methods
    signals = det.predict_signals(df.tail(10))
    assert len(signals) == 10
    assert isinstance(signals[0], AnomalySignal)
    assert not hasattr(det, "shutdown_host")
    assert not hasattr(det, "migrate_vm")


@pytest.mark.unit
def test_strict_leakage_prevention_test_mutation_cannot_affect_fit_or_threshold() -> None:
    """Mutating test-period CPU to 96% must leave all fitted models & thresholds bit-identical."""
    df_clean = _make_synthetic_workload(n_vms=6, n_steps=90, inject_gap=None)
    b = compute_expanded_10part_split_boundaries(df_clean, cohort_b_cutoff_step=40, purge_gap_steps=4)
    df_mutated = _make_synthetic_workload(
        n_vms=6, n_steps=90, inject_gap=None, mutate_test_after_step=b.test_step_min
    )
    splits_c = label_split_column(df_clean, b)
    splits_m = label_split_column(df_mutated, b)

    for factory in (
        lambda: IsolationForestDetector(n_estimators=40, random_seed=42),
        lambda: RollingMADDetector(window_steps=8, min_periods=4, random_seed=42),
        lambda: ForecastResidualDetector(random_seed=42),
    ):
        d1 = factory().fit(df_clean[splits_c == "train"], val_df=df_clean[splits_c == "val"])
        pre1 = df_clean[df_clean["step_index"] <= b.cal_step_max]
        p1 = d1.calibrate_threshold(
            pre1, target_tail_rate=0.05, eval_mask=(pre1["step_index"] >= b.cal_step_min).to_numpy()
        )

        d2 = factory().fit(df_mutated[splits_m == "train"], val_df=df_mutated[splits_m == "val"])
        pre2 = df_mutated[df_mutated["step_index"] <= b.cal_step_max]
        p2 = d2.calibrate_threshold(
            pre2, target_tail_rate=0.05, eval_mask=(pre2["step_index"] >= b.cal_step_min).to_numpy()
        )

        assert p1.threshold == pytest.approx(p2.threshold, rel=0.0, abs=1e-12)
        assert p1.scale_cal == pytest.approx(p2.scale_cal, rel=0.0, abs=1e-12)


@pytest.mark.unit
def test_reproducibility_and_synthetic_spike_sensitivity() -> None:
    """Repeated runs with same seed are deterministic and detect injected +50% spikes strongly."""
    df = _make_synthetic_workload(n_vms=8, n_steps=90, inject_gap=None)
    b = compute_expanded_10part_split_boundaries(df, cohort_b_cutoff_step=40, purge_gap_steps=4)
    splits = label_split_column(df, b)
    pre_test = df[df["step_index"] <= b.cal_step_max]
    cal_mask = (pre_test["step_index"] >= b.cal_step_min).to_numpy()

    def _fit_all() -> dict[str, object]:
        dets = {
            "isolation_forest": IsolationForestDetector(n_estimators=50, random_seed=42),
            "rolling_mad": RollingMADDetector(window_steps=8, min_periods=4, random_seed=42),
            "forecast_residual": ForecastResidualDetector(random_seed=42),
        }
        for det in dets.values():
            det.fit(df[splits == "train"], val_df=df[splits == "val"])
            det.calibrate_threshold(pre_test, target_tail_rate=0.05, eval_mask=cal_mask)
        return dets

    dets_1 = _fit_all()
    dets_2 = _fit_all()
    scored_1 = {}
    for k in dets_1:
        s1 = dets_1[k].score_dataframe(df, split_labels=splits)
        s2 = dets_2[k].score_dataframe(df, split_labels=splits)
        pd.testing.assert_frame_equal(s1, s2)
        scored_1[k] = s1

    # Cross-detector agreement structure check
    ag = compute_cross_detector_agreement(scored_1, split_name="test")
    assert len(ag["pairwise"]) == 3
    assert ag["consensus"]["common_scored_rows"] > 0

    # Synthetic sensitivity check on isolated copy (does not mutate original df!)
    orig_sum = float(df["avg_cpu"].sum())
    syn = run_synthetic_perturbation_sensitivity(
        base_df=df,
        detectors=dets_1,
        eval_step_min=b.test_step_min,
        eval_step_max=b.test_step_max,
        random_seed=42,
        events_per_archetype=8,
    )
    assert float(df["avg_cpu"].sum()) == pytest.approx(orig_sum, abs=1e-12)
    spike50 = syn["archetypes"]["point_spike_plus50"]["detectors"]
    for det_name in ("isolation_forest", "rolling_mad", "forecast_residual"):
        assert spike50[det_name]["onset_detection_sensitivity_pct"] >= 75.0
        assert spike50[det_name]["onset_mean_severity"] > 0.5
        assert len(ANOMALY_FEATURE_COLS) == 17
