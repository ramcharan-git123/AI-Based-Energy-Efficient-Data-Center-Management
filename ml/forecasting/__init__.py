"""Workload Forecasting Package.

Provides baseline, regularized linear, ensemble, and probabilistic quantile forecasters
along with chronological splitting and multi-horizon experiment runners.
"""

from ml.forecasting.calibration import (
    CalibratedForecasterBundle,
    CalibrationMetadata,
    CQRCalibrator,
    SplitConformalResidualCalibrator,
    calculate_interval_metrics,
    compute_timestamp_block_sensitivity,
    conformal_finite_sample_quantile,
)
from ml.forecasting.data import (
    DEFAULT_FEATURE_COLS,
    PHASE2_FEATURE_COLS,
    load_or_create_forecasting_dataset,
    prepare_horizon_data,
)
from ml.forecasting.models import (
    BaseForecaster,
    LinearRegressionForecaster,
    PersistenceForecaster,
    QuantileXGBoostForecaster,
    RandomForestForecaster,
    XGBoostForecaster,
    get_forecaster,
)
from ml.forecasting.split import (
    CalibratedSplitBoundaries,
    SplitBoundaries,
    apply_calibrated_split_boundaries,
    apply_split_boundaries,
    chronological_split,
    compute_aligned_split_boundaries,
    compute_calibrated_split_boundaries,
    create_multi_horizon_targets,
)
from ml.forecasting.trainer import ForecastingExperimentRunner
from ml.forecasting.visualization import generate_forecasting_figures

__all__ = [
    "DEFAULT_FEATURE_COLS",
    "PHASE2_FEATURE_COLS",
    "load_or_create_forecasting_dataset",
    "prepare_horizon_data",
    "BaseForecaster",
    "PersistenceForecaster",
    "LinearRegressionForecaster",
    "RandomForestForecaster",
    "XGBoostForecaster",
    "QuantileXGBoostForecaster",
    "get_forecaster",
    "SplitBoundaries",
    "CalibratedSplitBoundaries",
    "chronological_split",
    "compute_aligned_split_boundaries",
    "compute_calibrated_split_boundaries",
    "apply_split_boundaries",
    "apply_calibrated_split_boundaries",
    "create_multi_horizon_targets",
    "conformal_finite_sample_quantile",
    "compute_timestamp_block_sensitivity",
    "calculate_interval_metrics",
    "CalibrationMetadata",
    "SplitConformalResidualCalibrator",
    "CQRCalibrator",
    "CalibratedForecasterBundle",
    "ForecastingExperimentRunner",
    "generate_forecasting_figures",
]
