"""Evaluation Metrics for Workload Forecasting.

Implements standard regression metrics (MAE, RMSE, R2, sMAPE, epsilon-smoothed MAPE)
and probabilistic quantile evaluation metrics (Pinball Loss, PICP Coverage, MPIW Width).
Handles zero actual values defensively to prevent division-by-zero errors.
"""

import numpy as np


def calculate_regression_metrics(
    y_true: np.ndarray | list[float],
    y_pred: np.ndarray | list[float],
    eps: float = 1e-4,
) -> dict[str, float]:
    """Calculate point-forecast regression accuracy metrics.

    Metrics:
    - MAE: Mean Absolute Error
    - RMSE: Root Mean Squared Error
    - R2: Coefficient of Determination
    - sMAPE: Symmetric Mean Absolute Percentage Error in [0, 200]%
    - smoothed_mape: Epsilon-smoothed MAPE in %
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)

    if len(yt) == 0:
        return {"mae": 0.0, "rmse": 0.0, "r2": 0.0, "smape": 0.0, "smoothed_mape": 0.0}

    # Error residuals
    residuals = yt - yp
    mae = float(np.mean(np.abs(residuals)))
    rmse = float(np.sqrt(np.mean(residuals**2)))

    # R-squared
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((yt - np.mean(yt)) ** 2)
    r2 = float(1.0 - (ss_res / (ss_tot + eps))) if ss_tot > eps else 0.0

    # sMAPE: 200 * |yt - yp| / (|yt| + |yp| + eps)
    smape_denom = np.abs(yt) + np.abs(yp) + eps
    smape = float(np.mean(200.0 * np.abs(residuals) / smape_denom))

    # Epsilon-smoothed MAPE: 100 * |yt - yp| / (|yt| + eps)
    smoothed_mape = float(np.mean(100.0 * np.abs(residuals) / (np.abs(yt) + eps)))

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "smape": round(smape, 2),
        "smoothed_mape": round(smoothed_mape, 2),
    }


def calculate_relative_improvement(
    model_metric: float,
    baseline_metric: float,
    lower_is_better: bool = True,
) -> float:
    """Calculate percentage improvement of model over baseline.

    Positive percentage indicates superior performance.
    """
    if baseline_metric == 0.0:
        return 0.0

    if lower_is_better:
        return round(((baseline_metric - model_metric) / baseline_metric) * 100.0, 2)
    return round(((model_metric - baseline_metric) / abs(baseline_metric)) * 100.0, 2)


def calculate_pinball_loss(
    y_true: np.ndarray,
    y_pred_quantile: np.ndarray,
    alpha: float,
) -> float:
    """Calculate pinball loss (quantile loss) for target quantile alpha in (0, 1).

    Formula:
        L_alpha(y, q) = max(alpha * (y - q), (alpha - 1) * (y - q))
    """
    err = y_true - y_pred_quantile
    loss = np.maximum(alpha * err, (alpha - 1.0) * err)
    return float(np.mean(loss))


def calculate_quantile_metrics(
    y_true: np.ndarray | list[float],
    y_p10: np.ndarray | list[float],
    y_p50: np.ndarray | list[float],
    y_p90: np.ndarray | list[float],
) -> dict[str, float]:
    """Calculate probabilistic forecast evaluation metrics for P10-P50-P90 prediction bands.

    Metrics:
    - pinball_loss_p10, p50, p90, and mean pinball loss
    - picp_coverage_pct: Prediction Interval Coverage Probability (fraction of y in [P10, P90])
    - mpiw_width: Mean Prediction Interval Width (mean of P90 - P10)
    """
    yt = np.asarray(y_true, dtype=float)
    p10 = np.asarray(y_p10, dtype=float)
    p50 = np.asarray(y_p50, dtype=float)
    p90 = np.asarray(y_p90, dtype=float)

    l10 = calculate_pinball_loss(yt, p10, alpha=0.10)
    l50 = calculate_pinball_loss(yt, p50, alpha=0.50)
    l90 = calculate_pinball_loss(yt, p90, alpha=0.90)
    mean_pinball = (l10 + l50 + l90) / 3.0

    # PICP: Fraction of true observations covered by [P10, P90]
    covered = (yt >= p10) & (yt <= p90)
    picp_pct = float(np.mean(covered) * 100.0)

    # MPIW: Sharpness / width of interval
    mpiw = float(np.mean(p90 - p10))

    return {
        "pinball_loss_p10": round(l10, 4),
        "pinball_loss_p50": round(l50, 4),
        "pinball_loss_p90": round(l90, 4),
        "mean_pinball_loss": round(mean_pinball, 4),
        "picp_coverage_pct": round(picp_pct, 2),
        "mpiw_width": round(mpiw, 4),
    }
