"""Preprocessing and feature engineering root package."""

from ml.preprocessing.azure_2019_features import (
    compute_lag_and_rolling_features,
    compute_time_features,
    extract_azure_2019_features,
)
from ml.preprocessing.azure_2020_features import (
    prepare_azure_2020_allocation_features,
)
from ml.preprocessing.eda import generate_eda_suite
from ml.preprocessing.pipeline import PreprocessingPipeline
from ml.preprocessing.specpower_features import vectorize_specpower_profiles

__all__ = [
    "compute_time_features",
    "compute_lag_and_rolling_features",
    "extract_azure_2019_features",
    "prepare_azure_2020_allocation_features",
    "vectorize_specpower_profiles",
    "PreprocessingPipeline",
    "generate_eda_suite",
]
