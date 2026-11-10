"""Workload Forecasting Package.

Provides baseline, regularized linear, ensemble, and probabilistic quantile forecasters
along with chronological splitting and multi-horizon experiment runners.
"""

from ml.forecasting.data import (
    DEFAULT_FEATURE_COLS,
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
from ml.forecasting.split import chronological_split, create_multi_horizon_targets
from ml.forecasting.trainer import ForecastingExperimentRunner
from ml.forecasting.visualization import generate_forecasting_figures

__all__ = [
    "DEFAULT_FEATURE_COLS",
    "load_or_create_forecasting_dataset",
    "prepare_horizon_data",
    "BaseForecaster",
    "PersistenceForecaster",
    "LinearRegressionForecaster",
    "RandomForestForecaster",
    "XGBoostForecaster",
    "QuantileXGBoostForecaster",
    "get_forecaster",
    "chronological_split",
    "create_multi_horizon_targets",
    "ForecastingExperimentRunner",
    "generate_forecasting_figures",
]
