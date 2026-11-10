"""Forecasting Model Architectures for Cloud Workload Prediction.

Implements baseline, linear, non-linear ensemble, and uncertainty-aware probabilistic forecasters:
1. PersistenceBaseline: Naive no-change baseline (y_{t+h} = y_t).
2. LinearRegressionForecaster: Ridge regression with StandardScaler fitted strictly on train.
3. RandomForestForecaster: Multi-tree non-linear ensemble.
4. XGBoostForecaster: Gradient boosted regression tree for point forecasting.
5. QuantileXGBoostForecaster: Proposed uncertainty-aware multi-quantile forecaster
   estimating P10, P50, and P90 with non-crossing quantile calibration.
"""

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class BaseForecaster(ABC):
    """Abstract Base Class for all workload forecasters."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.is_fitted = False

    @abstractmethod
    def fit(self, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray) -> "BaseForecaster":
        """Fit model strictly on training data."""
        pass

    @abstractmethod
    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Generate point forecast predictions bounded in [0.0, 100.0]%."""
        pass

    def save(self, file_path: Path | str) -> None:
        """Persist model artifacts to disk."""
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        logger.info("Saved forecaster '%s' to %s", self.name, path)

    @classmethod
    def load(cls, file_path: Path | str) -> "BaseForecaster":
        """Load persisted forecaster from disk."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        model = joblib.load(path)
        if not isinstance(model, BaseForecaster):
            raise TypeError(f"Loaded object is not a BaseForecaster: {type(model)}")
        logger.info("Loaded forecaster '%s' from %s", model.name, path)
        return model


class PersistenceForecaster(BaseForecaster):
    """Persistence (Naive) Baseline Forecaster.

    Predicts that future CPU utilization equals the most recently observed value:
    y_hat_{t+h} = y_t (or feature 'avg_cpu').
    """

    def __init__(self, cpu_feature_name: str = "avg_cpu", cpu_feature_idx: int = 0) -> None:
        super().__init__(name="PersistenceBaseline")
        self.cpu_feature_name = cpu_feature_name
        self.cpu_feature_idx = cpu_feature_idx

    def fit(self, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray) -> "PersistenceForecaster":
        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            if self.cpu_feature_name in X.columns:
                preds = X[self.cpu_feature_name].to_numpy(dtype=float)
            else:
                preds = X.iloc[:, self.cpu_feature_idx].to_numpy(dtype=float)
        else:
            arr = np.asarray(X, dtype=float)
            preds = arr[:, self.cpu_feature_idx]

        return np.clip(preds, 0.0, 100.0)


class LinearRegressionForecaster(BaseForecaster):
    """Regularized Linear / Ridge Forecaster with zero-leakage StandardScaler."""

    def __init__(self, alpha: float = 1.0, random_state: int = 42) -> None:
        super().__init__(name="LinearRegression")
        self.alpha = alpha
        self.random_state = random_state
        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=self.alpha, random_state=self.random_state)),
        ])

    def fit(
        self, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray
    ) -> "LinearRegressionForecaster":
        self.pipeline.fit(X, y)
        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError(f"Model {self.name} is not fitted yet.")
        preds = self.pipeline.predict(X)
        return np.clip(preds, 0.0, 100.0)


class RandomForestForecaster(BaseForecaster):
    """Random Forest Regressor Forecaster."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 12,
        min_samples_split: int = 5,
        random_state: int = 42,
        n_jobs: int = -1,
    ) -> None:
        super().__init__(name="RandomForest")
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=random_state,
            n_jobs=n_jobs,
        )

    def fit(
        self, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray
    ) -> "RandomForestForecaster":
        self.model.fit(X, y)
        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError(f"Model {self.name} is not fitted yet.")
        preds = self.model.predict(X)
        return np.clip(preds, 0.0, 100.0)


class XGBoostForecaster(BaseForecaster):
    """Gradient Boosted Decision Tree Point Forecaster (XGBoost)."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 6,
        learning_rate: float = 0.08,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        random_state: int = 42,
        n_jobs: int = -1,
    ) -> None:
        super().__init__(name="XGBoost")
        self.model = xgb.XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            random_state=random_state,
            n_jobs=n_jobs,
        )

    def fit(self, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray) -> "XGBoostForecaster":
        self.model.fit(X, y)
        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError(f"Model {self.name} is not fitted yet.")
        preds = self.model.predict(X)
        return np.clip(preds, 0.0, 100.0)


class QuantileXGBoostForecaster(BaseForecaster):
    """Proposed Uncertainty-Aware Multi-Quantile XGBoost Forecaster.

    Trains three distinct quantile regression heads using pinball loss objective:
    - P10 (alpha=0.10): Lower conservative bound
    - P50 (alpha=0.50): Robust median point forecast
    - P90 (alpha=0.90): Upper risk bound for SLA violation mitigation

    Enforces monotonic non-crossing calibration: P10 <= P50 <= P90.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 6,
        learning_rate: float = 0.08,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        random_state: int = 42,
        n_jobs: int = -1,
    ) -> None:
        super().__init__(name="QuantileXGBoost (Proposed)")
        self.params: dict[str, Any] = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "random_state": random_state,
            "n_jobs": n_jobs,
            "objective": "reg:quantileerror",
        }
        self.model_p10 = xgb.XGBRegressor(**self.params, quantile_alpha=0.10)
        self.model_p50 = xgb.XGBRegressor(**self.params, quantile_alpha=0.50)
        self.model_p90 = xgb.XGBRegressor(**self.params, quantile_alpha=0.90)

    def fit(
        self, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray
    ) -> "QuantileXGBoostForecaster":
        self.model_p10.fit(X, y)
        self.model_p50.fit(X, y)
        self.model_p90.fit(X, y)
        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return calibrated P50 median point prediction."""
        quantiles = self.predict_quantiles(X)
        return quantiles["p50"]

    def predict_quantiles(self, X: pd.DataFrame | np.ndarray) -> dict[str, np.ndarray]:
        """Generate calibrated P10, P50, P90 predictions and prediction interval width.

        Post-processes raw predictions to strictly enforce P10 <= P50 <= P90 (no crossing).
        """
        if not self.is_fitted:
            raise RuntimeError(f"Model {self.name} is not fitted yet.")

        raw_p10 = np.clip(self.model_p10.predict(X), 0.0, 100.0)
        raw_p50 = np.clip(self.model_p50.predict(X), 0.0, 100.0)
        raw_p90 = np.clip(self.model_p90.predict(X), 0.0, 100.0)

        # Monotonic sorting to eliminate quantile crossing
        p10 = np.minimum(raw_p10, np.minimum(raw_p50, raw_p90))
        p90 = np.maximum(raw_p90, np.maximum(raw_p10, raw_p50))
        p50 = np.clip(raw_p50, p10, p90)

        width = p90 - p10

        return {
            "p10": p10,
            "p50": p50,
            "p90": p90,
            "uncertainty_width": width,
        }


def get_forecaster(model_type: str, **kwargs: Any) -> BaseForecaster:
    """Factory helper to instantiate forecasting models."""
    registry: dict[str, type[BaseForecaster]] = {
        "persistence": PersistenceForecaster,
        "linear": LinearRegressionForecaster,
        "random_forest": RandomForestForecaster,
        "xgboost": XGBoostForecaster,
        "quantile_xgboost": QuantileXGBoostForecaster,
    }
    key = model_type.lower().strip()
    if key not in registry:
        raise ValueError(
            f"Unknown model type '{model_type}'. Supported: {list(registry.keys())}"
        )
    return registry[key](**kwargs)
