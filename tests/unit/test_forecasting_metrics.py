"""Unit Tests for Workload Forecasting Evaluation Metrics."""

import numpy as np
import pytest

from ml.evaluation.metrics import (
    calculate_pinball_loss,
    calculate_quantile_metrics,
    calculate_regression_metrics,
    calculate_relative_improvement,
)


def test_calculate_regression_metrics_known_values() -> None:
    y_true = np.array([10.0, 20.0, 30.0, 40.0])
    y_pred = np.array([12.0, 18.0, 33.0, 38.0])

    # residuals: -2, +2, -3, +2
    # abs residuals: 2, 2, 3, 2 -> mean = 2.25
    # sq residuals: 4, 4, 9, 4 -> mean = 5.25 -> sqrt = 2.2913
    res = calculate_regression_metrics(y_true, y_pred)

    assert res["mae"] == 2.25
    assert pytest.approx(res["rmse"], rel=1e-3) == 2.2913
    assert res["r2"] > 0.90
    assert 0.0 <= res["smape"] <= 200.0
    assert res["smoothed_mape"] > 0.0


def test_calculate_regression_metrics_zero_values() -> None:
    # All zeros
    y_true = np.array([0.0, 0.0, 0.0])
    y_pred = np.array([0.0, 0.0, 0.0])
    res = calculate_regression_metrics(y_true, y_pred)
    assert res["mae"] == 0.0
    assert res["rmse"] == 0.0

    # Empty array
    empty_res = calculate_regression_metrics([], [])
    assert empty_res["mae"] == 0.0


def test_calculate_relative_improvement() -> None:
    # Lower is better (MAE): Baseline=10, Model=7 -> 30% improvement
    impr = calculate_relative_improvement(7.0, 10.0, lower_is_better=True)
    assert impr == 30.0

    # Model is worse: Baseline=10, Model=12 -> -20% improvement
    worse = calculate_relative_improvement(12.0, 10.0, lower_is_better=True)
    assert worse == -20.0

    # Higher is better (R2): Baseline=0.5, Model=0.8 -> 60% improvement
    r2_impr = calculate_relative_improvement(0.8, 0.5, lower_is_better=False)
    assert r2_impr == 60.0

    # Zero baseline
    assert calculate_relative_improvement(5.0, 0.0) == 0.0


def test_calculate_pinball_loss() -> None:
    y_true = np.array([10.0, 20.0])
    # Case 1: Under-prediction (y > q)
    # err = [5.0, 5.0]
    # For alpha=0.9: loss = 0.9 * 5 = 4.5
    q_under = np.array([5.0, 15.0])
    loss_under = calculate_pinball_loss(y_true, q_under, alpha=0.90)
    assert pytest.approx(loss_under, rel=1e-3) == 4.5

    # Case 2: Over-prediction (y < q)
    # err = [-5.0, -5.0]
    # For alpha=0.1: loss = (0.1 - 1.0) * (-5.0) = 4.5
    q_over = np.array([15.0, 25.0])
    loss_over = calculate_pinball_loss(y_true, q_over, alpha=0.10)
    assert pytest.approx(loss_over, rel=1e-3) == 4.5


def test_calculate_quantile_metrics() -> None:
    y_true = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    y_p10 = np.array([8.0, 17.0, 25.0, 35.0, 45.0])
    y_p50 = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    y_p90 = np.array([12.0, 23.0, 35.0, 45.0, 55.0])

    q_res = calculate_quantile_metrics(y_true, y_p10, y_p50, y_p90)

    # All true observations are within [p10, p90]
    assert q_res["picp_coverage_pct"] == 100.0
    # Average width = (4 + 6 + 10 + 10 + 10) / 5 = 8.0
    assert q_res["mpiw_width"] == 8.0
    assert q_res["mean_pinball_loss"] > 0.0
