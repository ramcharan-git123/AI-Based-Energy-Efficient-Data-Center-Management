"""Phase 2 Task 3: Conformal Uncertainty Calibration & 4-Way Purged Split Regression Tests.

Covers:
1. No future target leakage across train/val/cal/test boundaries.
2. Chronological 4-way calibration split ordering & identical test window vs Task 2.
3. Exact finite-sample conformal quantile formula k = ceil((n + 1) * (1 - alpha)),
   including k > n -> +inf, ties, NaN/+inf/-inf rejection, invalid alpha, non-1D, empty.
4. Safe infinite interval handling -> [0, 100] with zero NaNs for both Split-Conformal & CQR.
5. Exact CQR conformity score E_i = max(q_lo - y, y - q_hi), negative shrinking & positive expansion.
6. Prediction interval non-inversion invariant (0 <= lower <= upper <= 100) and inverted error check.
7. Generic q_low/q_high keys, backward-compatible p10/p90 aliases, and P05/P95 metadata accuracy.
8. Exact PICP, MPIW, test_coverage_error_pct, Winkler score, and full float precision preservation.
9. Timestamp-block conservative prediction (use_block_conservative_q=True) and bundle reproducibility.
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.forecasting.calibration import (
    CalibratedForecasterBundle,
    CQRCalibrator,
    SplitConformalResidualCalibrator,
    calculate_interval_metrics,
    compute_timestamp_block_sensitivity,
    conformal_finite_sample_quantile,
)
from ml.forecasting.data import PHASE2_FEATURE_COLS
from ml.forecasting.models import (
    BaseForecaster,
    LinearRegressionForecaster,
    QuantileXGBoostForecaster,
)
from ml.forecasting.split import (
    apply_calibrated_split_boundaries,
    compute_aligned_split_boundaries,
    compute_calibrated_split_boundaries,
    create_multi_horizon_targets,
)
from ml.preprocessing.azure_2019_features import extract_azure_2019_features


class _ConstPointModel(BaseForecaster):
    def __init__(self, value: float = 50.0) -> None:
        super().__init__(name="ConstPoint")
        self.value = value
        self.is_fitted = True

    def fit(self, X, y):
        self.is_fitted = True
        return self

    def predict(self, X) -> np.ndarray:
        return np.full(len(X), self.value, dtype=float)


class _FixedQuantileModel(QuantileXGBoostForecaster):
    """Deterministic stub quantile model for exact CQR shrink/expand/infinity tests."""

    def __init__(self, low: float, med: float, high: float, alpha_low: float = 0.10, alpha_high: float = 0.90) -> None:
        super().__init__(n_estimators=2, alpha_low=alpha_low, alpha_high=alpha_high)
        self._low = low
        self._med = med
        self._high = high
        self.is_fitted = True

    def predict_quantiles(self, X) -> dict[str, np.ndarray]:
        n = len(X)
        lo = np.full(n, self._low, dtype=float)
        p50 = np.full(n, self._med, dtype=float)
        hi = np.full(n, self._high, dtype=float)
        return {
            "q_low": lo,
            "q_high": hi,
            "p10": lo,
            "p50": p50,
            "p90": hi,
            "uncertainty_width": hi - lo,
        }


def _make_synthetic_panel(n_vms: int = 8, n_steps: int = 90, seed: int = 42) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    rows = []
    for v in range(n_vms):
        base = 10.0 + 5.0 * v
        for s in range(n_steps):
            cpu = float(np.clip(base + 6.0 * np.sin(s / 4.0 + v) + rng.normal(0.0, 2.0), 0.5, 99.0))
            rows.append(
                {
                    "timestamp": s * 300,
                    "vm_id": f"vm_{v:02d}",
                    "min_cpu": max(0.0, cpu - 2.0),
                    "max_cpu": min(100.0, cpu + 3.0),
                    "avg_cpu": cpu,
                }
            )
    df = extract_azure_2019_features(pd.DataFrame(rows))
    return create_multi_horizon_targets(df, horizons=(1, 3, 6))


@pytest.mark.unit
def test_four_way_purged_split_zero_leakage_and_test_alignment() -> None:
    """Verify strict purge gaps across all 4 splits and identical test window vs Task 2."""
    df = _make_synthetic_panel(n_vms=6, n_steps=110)
    req = list(PHASE2_FEATURE_COLS) + ["target_h1", "target_h3", "target_h6", "step_index", "vm_id"]
    clean = df[req].dropna().reset_index(drop=True)

    base_bounds = compute_aligned_split_boundaries(clean, horizons=(1, 3, 6), feature_cols=PHASE2_FEATURE_COLS)
    cal_bounds = compute_calibrated_split_boundaries(
        clean, horizons=(1, 3, 6), feature_cols=PHASE2_FEATURE_COLS, val_steps=10, cal_steps=10
    )

    assert cal_bounds.test_step_min == base_bounds.test_step_min
    assert cal_bounds.test_step_max == base_bounds.test_step_max
    assert cal_bounds.purge_gap_steps == 6

    tr, va, ca, te = apply_calibrated_split_boundaries(clean, cal_bounds)
    assert len(tr) > 0 and len(va) > 0 and len(ca) > 0 and len(te) > 0

    assert int(tr["step_index"].max()) + 6 < int(va["step_index"].min())
    assert int(va["step_index"].max()) + 6 < int(ca["step_index"].min())
    assert int(ca["step_index"].max()) + 6 < int(te["step_index"].min())

    assert set(ca["step_index"].unique()).isdisjoint(set(te["step_index"].unique()))
    assert set(va["step_index"].unique()).isdisjoint(set(ca["step_index"].unique()))


@pytest.mark.unit
def test_finite_sample_conformal_quantile_exact_formula_and_edge_cases() -> None:
    """Verify k = ceil((n + 1) * (1 - alpha)), k > n -> +inf, ties, and input validation."""
    scores = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])  # n = 9
    # n=9, alpha=0.20 -> k = ceil(10 * 0.80) = 8 -> 8th smallest = 8.0
    assert conformal_finite_sample_quantile(scores, alpha=0.20) == pytest.approx(8.0)
    # n=9, alpha=0.10 -> k = ceil(10 * 0.90) = 9 -> 9th smallest = 9.0
    assert conformal_finite_sample_quantile(scores, alpha=0.10) == pytest.approx(9.0)
    # n=9, alpha=0.05 -> k = ceil(10 * 0.95) = 10 > n=9 -> +inf
    assert math.isinf(conformal_finite_sample_quantile(scores, alpha=0.05))
    assert conformal_finite_sample_quantile(scores, alpha=0.05) > 0
    # n=5, alpha=0.10 -> k = ceil(6 * 0.90) = 6 > n=5 -> +inf
    assert math.isinf(conformal_finite_sample_quantile([0.5, 1.0, 1.5, 2.0, 2.5], alpha=0.10))

    # Ties handled deterministically
    tied = np.array([2.0, 1.0, 2.0, 5.0, 2.0, 9.0])  # sorted: [1, 2, 2, 2, 5, 9], n = 6
    assert conformal_finite_sample_quantile(tied, alpha=0.50) == pytest.approx(2.0)  # k=4
    assert conformal_finite_sample_quantile(tied, alpha=0.20) == pytest.approx(9.0)  # k=6

    # Negative CQR scores
    neg_scores = np.array([-5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
    assert conformal_finite_sample_quantile(neg_scores, alpha=0.20) == pytest.approx(2.0)

    # Validation errors: invalid alpha, empty, non-1D, NaN, +inf, -inf
    for bad_alpha in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            conformal_finite_sample_quantile(scores, alpha=bad_alpha)
    with pytest.raises(ValueError):
        conformal_finite_sample_quantile(np.array([]), alpha=0.20)
    with pytest.raises(ValueError):
        conformal_finite_sample_quantile(np.array([[1.0, 2.0], [3.0, 4.0]]), alpha=0.20)
    with pytest.raises(ValueError):
        conformal_finite_sample_quantile(np.array([1.0, np.nan, 3.0]), alpha=0.20)
    with pytest.raises(ValueError):
        conformal_finite_sample_quantile(np.array([1.0, np.inf, 3.0]), alpha=0.20)
    with pytest.raises(ValueError):
        conformal_finite_sample_quantile(np.array([1.0, -np.inf, 3.0]), alpha=0.20)


@pytest.mark.unit
def test_infinite_quantile_intervals_and_cqr_shrink_expand_behavior() -> None:
    """Verify k > n (+inf) yields [0, 100] without NaN, and CQR shrinks/expands cleanly."""
    X_cal_small = np.zeros((5, 2))
    X_test = np.zeros((4, 2))

    # 1. Split-Conformal with n=5, alpha=0.10 -> k=6 > 5 -> q_hat=+inf -> [0, 100]
    sc = SplitConformalResidualCalibrator(_ConstPointModel(42.0), horizon_steps=1)
    sc.calibrate(X_cal_small, np.array([40.0, 41.0, 42.0, 43.0, 44.0]), alpha=0.10)
    assert math.isinf(float(sc.q_hat))
    sc_pred = sc.predict_interval(X_test)
    assert not np.any(np.isnan(sc_pred["lower"]))
    assert not np.any(np.isnan(sc_pred["upper"]))
    np.testing.assert_allclose(sc_pred["lower"], np.zeros(4))
    np.testing.assert_allclose(sc_pred["upper"], np.full(4, 100.0))

    # 2. CQR with n=5, alpha=0.10 -> k=6 > 5 -> q_hat=+inf -> [0, 100] (no (-inf+inf)/2 NaN!)
    cqr_inf = CQRCalibrator(_FixedQuantileModel(30.0, 50.0, 70.0), horizon_steps=1)
    cqr_inf.calibrate(X_cal_small, np.array([48.0, 49.0, 50.0, 51.0, 52.0]), alpha=0.10)
    assert math.isinf(float(cqr_inf.q_hat))
    cqr_inf_pred = cqr_inf.predict_interval(X_test)
    assert not np.any(np.isnan(cqr_inf_pred["lower"]))
    assert not np.any(np.isnan(cqr_inf_pred["upper"]))
    assert not np.any(np.isnan(cqr_inf_pred["point"]))
    np.testing.assert_allclose(cqr_inf_pred["lower"], np.zeros(4))
    np.testing.assert_allclose(cqr_inf_pred["upper"], np.full(4, 100.0))

    # 3. Negative finite CQR correction shrinks over-covering interval [20, 80]
    X_cal_9 = np.zeros((9, 2))
    cqr_shrink = CQRCalibrator(_FixedQuantileModel(20.0, 50.0, 80.0), horizon_steps=1)
    # y all near 50 -> E_i = max(20-y, y-80) around -30 -> negative q_hat = -25 -> [45, 55]
    y_tight = np.array([50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 55.0, 60.0])
    cqr_shrink.calibrate(X_cal_9, y_tight, alpha=0.20)  # k=8 -> E = [-30..-30, -25, -20] -> -25
    assert float(cqr_shrink.q_hat) == pytest.approx(-25.0)
    shrunk = cqr_shrink.predict_interval(X_test)
    np.testing.assert_allclose(shrunk["lower"], np.full(4, 45.0))
    np.testing.assert_allclose(shrunk["upper"], np.full(4, 55.0))
    assert np.all(shrunk["width"] < 60.0)

    # 4. Positive finite CQR correction expands under-covering interval [48, 52]
    cqr_expand = CQRCalibrator(_FixedQuantileModel(48.0, 50.0, 52.0), horizon_steps=1)
    y_wide = np.array([50.0, 51.0, 52.0, 55.0, 56.0, 58.0, 60.0, 62.0, 70.0])
    cqr_expand.calibrate(X_cal_9, y_wide, alpha=0.20)  # k=8 -> 62 - 52 = +10.0
    assert float(cqr_expand.q_hat) == pytest.approx(10.0)
    expanded = cqr_expand.predict_interval(X_test)
    np.testing.assert_allclose(expanded["lower"], np.full(4, 38.0))
    np.testing.assert_allclose(expanded["upper"], np.full(4, 62.0))
    assert np.all(expanded["width"] > 4.0)

    # 5. Clipping to [0, 100] when expansion exceeds bounds
    cqr_clip = CQRCalibrator(_FixedQuantileModel(2.0, 5.0, 98.0), horizon_steps=1)
    cqr_clip.q_hat = 15.0
    clipped = cqr_clip.predict_interval(X_test)
    np.testing.assert_allclose(clipped["lower"], np.zeros(4))
    np.testing.assert_allclose(clipped["upper"], np.full(4, 100.0))


@pytest.mark.unit
def test_cqr_conformity_score_exact_math() -> None:
    """Verify E_i = max(q_lo - y, y - q_hi): negative inside interval, positive outside."""
    y = np.array([15.0, 8.0, 25.0, 10.0])
    q_lo = np.array([10.0, 10.0, 10.0, 10.0])
    q_hi = np.array([20.0, 20.0, 20.0, 20.0])
    scores = CQRCalibrator.compute_conformity_scores(y, q_lo, q_hi)
    np.testing.assert_allclose(scores, np.array([-5.0, 2.0, 5.0, 0.0]))


@pytest.mark.unit
def test_interval_metrics_naming_inverted_rejection_and_full_precision() -> None:
    """Verify test_coverage_error_pct naming, inverted-interval rejection, and unrounded precision."""
    y = np.array([10.0, 20.0, 30.0, 45.0])  # 3 of 4 covered -> 75% PICP
    lo = np.array([5.0, 15.0, 25.0, 30.0])
    hi = np.array([15.0, 25.0, 35.0, 40.0])
    ts = np.array([1, 1, 2, 2])

    m = calculate_interval_metrics(y, lo, hi, nominal_coverage=0.80, timestamps=ts)
    assert m["nominal_coverage_pct"] == pytest.approx(80.0)
    assert m["picp_coverage_pct"] == pytest.approx(75.0)
    assert m["test_coverage_error_pct"] == pytest.approx(5.0)
    assert m["signed_test_coverage_error_pct"] == pytest.approx(-5.0)
    assert "calibration_error_pct" not in m
    assert m["below_lower_pct"] == pytest.approx(0.0)
    assert m["above_upper_pct"] == pytest.approx(25.0)
    assert m["mpiw_width"] == pytest.approx(10.0)
    assert m["winkler_score"] == pytest.approx(22.5)
    assert m["n_eval_timestamps"] == 2

    # Inverted interval (lower > upper) must raise ValueError
    with pytest.raises(ValueError, match="lower bound strictly greater than upper bound"):
        calculate_interval_metrics(y, np.array([20.0, 15.0, 25.0, 30.0]), hi)

    # Full float precision preserved in timestamp-block sensitivity (no premature 4-decimal rounding)
    precise_scores = np.array(
        [0.123456789, 0.234567891, 0.345678912, 0.456789123, 0.567891234, 0.678912345]
        * 2
    )
    precise_ts = np.array([1] * 6 + [2] * 6)
    sens = compute_timestamp_block_sensitivity(precise_scores, precise_ts, alpha=0.50)
    # Within each ts (n=6, alpha=0.5 -> k=4 -> 0.456789123); across 2 ts (n=2, alpha=0.5 -> k=2 -> 0.456789123)
    assert sens["timestamp_block_conformal_q"] == pytest.approx(0.456789123, abs=1e-9)
    assert sens["timestamp_block_conformal_q"] != round(0.456789123, 4)


@pytest.mark.unit
def test_quantile_generic_keys_aliases_p05_p95_metadata_and_block_conservative(
    tmp_path: Path,
) -> None:
    """Verify q_low/q_high keys, p10/p90 aliases, P05/P95 metadata, block-q inference & bundle round-trip."""
    df = _make_synthetic_panel(n_vms=8, n_steps=110)
    req = list(PHASE2_FEATURE_COLS) + ["target_h1", "target_h3", "target_h6", "step_index", "vm_id"]
    clean = df[req].dropna().reset_index(drop=True)
    bounds = compute_calibrated_split_boundaries(
        clean, horizons=(1, 3, 6), feature_cols=PHASE2_FEATURE_COLS, val_steps=10, cal_steps=10
    )
    tr, va, ca, te = apply_calibrated_split_boundaries(clean, bounds)
    tr_refit = pd.concat([tr, va], ignore_index=True)

    X_tr, X_ca, X_te = tr_refit[PHASE2_FEATURE_COLS], ca[PHASE2_FEATURE_COLS], te[PHASE2_FEATURE_COLS]
    ts_ca = ca["step_index"].to_numpy()

    q_hats_by_h: dict[int, float] = {}
    for h in (1, 6):
        pt = LinearRegressionForecaster(alpha=1.0, random_state=42).fit(X_tr, tr_refit[f"target_h{h}"])
        qm80 = QuantileXGBoostForecaster(
            n_estimators=30, max_depth=4, learning_rate=0.08, alpha_low=0.10, alpha_high=0.90, random_state=42, n_jobs=1
        ).fit(X_tr, tr_refit[f"target_h{h}"])
        qm90 = QuantileXGBoostForecaster(
            n_estimators=30, max_depth=4, learning_rate=0.08, alpha_low=0.05, alpha_high=0.95, random_state=42, n_jobs=1
        ).fit(X_tr, tr_refit[f"target_h{h}"])

        # Verify generic keys & backward-compatible aliases match identically
        q90_out = qm90.predict_quantiles(X_te)
        assert "q_low" in q90_out and "q_high" in q90_out
        assert "p10" in q90_out and "p90" in q90_out
        np.testing.assert_array_equal(q90_out["q_low"], q90_out["p10"])
        np.testing.assert_array_equal(q90_out["q_high"], q90_out["p90"])
        assert qm90.get_quantile_levels() == (0.05, 0.50, 0.95)

        sc80 = SplitConformalResidualCalibrator(pt, horizon_steps=h)
        sc80.calibrate(X_ca, ca[f"target_h{h}"], alpha=0.20, timestamps_cal=ts_ca)
        sc90 = SplitConformalResidualCalibrator(pt, horizon_steps=h)
        sc90.calibrate(X_ca, ca[f"target_h{h}"], alpha=0.10, timestamps_cal=ts_ca)
        assert sc90.q_hat >= sc80.q_hat - 1e-9

        cqr80 = CQRCalibrator(qm80, horizon_steps=h)
        cqr80_meta = cqr80.calibrate(X_ca, ca[f"target_h{h}"], alpha=0.20, timestamps_cal=ts_ca)
        cqr90 = CQRCalibrator(qm90, horizon_steps=h)
        cqr90_meta = cqr90.calibrate(X_ca, ca[f"target_h{h}"], alpha=0.10, timestamps_cal=ts_ca)

        # Verify exact quantile levels recorded in CQR metadata (P05/P95 not mislabeled P10/P90)
        assert cqr80_meta.quantile_levels == {"alpha_low": 0.10, "alpha_median": 0.50, "alpha_high": 0.90}
        assert cqr90_meta.quantile_levels == {"alpha_low": 0.05, "alpha_median": 0.50, "alpha_high": 0.95}

        # Verify full precision preserved between calibrator attribute and metadata
        assert sc80.q_hat == sc80.metadata.quantile_correction
        assert sc80.q_hat_block_conservative == sc80.metadata.timestamp_block_sensitivity["timestamp_block_conformal_q"]

        q_hats_by_h[h] = float(sc80.q_hat)

        # Test both standard and use_block_conservative_q=True predictions
        for pred in (
            sc80.predict_interval(X_te, use_block_conservative_q=False),
            sc80.predict_interval(X_te, use_block_conservative_q=True),
            sc90.predict_interval(X_te, use_block_conservative_q=False),
            sc90.predict_interval(X_te, use_block_conservative_q=True),
            cqr80.predict_interval(X_te, use_block_conservative_q=False),
            cqr80.predict_interval(X_te, use_block_conservative_q=True),
            cqr90.predict_interval(X_te, use_block_conservative_q=False),
            cqr90.predict_interval(X_te, use_block_conservative_q=True),
        ):
            assert np.all(np.isfinite(pred["lower"]))
            assert np.all(np.isfinite(pred["upper"]))
            assert np.all(pred["lower"] >= 0.0)
            assert np.all(pred["upper"] <= 100.0)
            assert np.all(pred["lower"] <= pred["upper"] + 1e-9)

        # Force extreme negative q_hat to verify CQR non-inversion guard
        cqr80_orig = cqr80.q_hat
        cqr80.q_hat = -50.0
        shrunk = cqr80.predict_interval(X_te)
        assert np.all(shrunk["lower"] <= shrunk["upper"] + 1e-9)
        cqr80.q_hat = cqr80_orig

        bundle = CalibratedForecasterBundle(
            horizon_steps=h,
            feature_cols=list(PHASE2_FEATURE_COLS),
            selected_point_model_name="Ridge",
            point_model=pt,
            split_conformal_80=sc80,
            split_conformal_90=sc90,
            cqr_80=cqr80,
            cqr_90=cqr90,
            split_boundaries=bounds.to_dict(),
        )
        bpath = tmp_path / f"bundle_h{h}.joblib"
        bundle.save(bpath)
        loaded = CalibratedForecasterBundle.load(bpath)
        np.testing.assert_allclose(
            loaded.cqr_80.predict_interval(X_te)["upper"],
            cqr80.predict_interval(X_te)["upper"],
        )
        np.testing.assert_allclose(
            loaded.split_conformal_80.predict_interval(X_te)["lower"],
            sc80.predict_interval(X_te)["lower"],
        )

    assert q_hats_by_h[1] != q_hats_by_h[6]
