"""Unit Tests for Forecaster Model Implementations."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.forecasting.models import (
    BaseForecaster,
    LinearRegressionForecaster,
    PersistenceForecaster,
    QuantileXGBoostForecaster,
    RandomForestForecaster,
    XGBoostForecaster,
    get_forecaster,
)


@pytest.fixture
def synthetic_train_data() -> tuple[pd.DataFrame, pd.Series]:
    np.random.seed(42)
    n = 60
    X = pd.DataFrame({
        "avg_cpu": np.random.uniform(10.0, 80.0, size=n),
        "avg_cpu_lag_1": np.random.uniform(10.0, 80.0, size=n),
        "hour_sin": np.sin(np.linspace(0, 2 * np.pi, n)),
    })
    # Target is lag_1 + some noise
    y = pd.Series(X["avg_cpu_lag_1"] * 0.9 + np.random.normal(0, 2, size=n))
    return X, y


def test_persistence_forecaster(synthetic_train_data: tuple[pd.DataFrame, pd.Series]) -> None:
    X, y = synthetic_train_data
    model = PersistenceForecaster(cpu_feature_name="avg_cpu")
    model.fit(X, y)
    preds = model.predict(X)

    # Predictions must equal avg_cpu values
    np.testing.assert_allclose(preds, X["avg_cpu"].to_numpy())
    assert np.all(preds >= 0.0) and np.all(preds <= 100.0)


def test_persistence_numpy_input() -> None:
    X_arr = np.array([[25.5, 10.0], [80.2, 50.0]])
    model = PersistenceForecaster(cpu_feature_idx=0)
    preds = model.predict(X_arr)
    np.testing.assert_allclose(preds, [25.5, 80.2])


def test_linear_regression_forecaster(synthetic_train_data: tuple[pd.DataFrame, pd.Series]) -> None:
    X, y = synthetic_train_data
    model = LinearRegressionForecaster(alpha=1.0)
    with pytest.raises(RuntimeError, match="not fitted yet"):
        model.predict(X)

    model.fit(X, y)
    preds = model.predict(X)
    assert len(preds) == len(X)
    assert np.all(preds >= 0.0) and np.all(preds <= 100.0)


def test_random_forest_forecaster(synthetic_train_data: tuple[pd.DataFrame, pd.Series]) -> None:
    X, y = synthetic_train_data
    model = RandomForestForecaster(n_estimators=10, max_depth=4, random_state=42)
    model.fit(X, y)
    preds = model.predict(X)
    assert len(preds) == len(X)
    assert np.all(preds >= 0.0) and np.all(preds <= 100.0)


def test_xgboost_forecaster(synthetic_train_data: tuple[pd.DataFrame, pd.Series]) -> None:
    X, y = synthetic_train_data
    model = XGBoostForecaster(n_estimators=10, max_depth=3, random_state=42)
    model.fit(X, y)
    preds = model.predict(X)
    assert len(preds) == len(X)
    assert np.all(preds >= 0.0) and np.all(preds <= 100.0)


def test_quantile_xgboost_forecaster(synthetic_train_data: tuple[pd.DataFrame, pd.Series]) -> None:
    X, y = synthetic_train_data
    model = QuantileXGBoostForecaster(n_estimators=10, max_depth=3, random_state=42)
    model.fit(X, y)

    # Point forecast returns P50
    p50_point = model.predict(X)
    assert len(p50_point) == len(X)

    # Quantile outputs
    q_dict = model.predict_quantiles(X)
    assert "p10" in q_dict and "p50" in q_dict and "p90" in q_dict and "uncertainty_width" in q_dict

    p10 = q_dict["p10"]
    p50 = q_dict["p50"]
    p90 = q_dict["p90"]
    width = q_dict["uncertainty_width"]

    # Point prediction matches p50
    np.testing.assert_allclose(p50_point, p50)

    # Strict Monotonic Non-Crossing Invariant: P10 <= P50 <= P90
    assert np.all(p10 <= p50 + 1e-6), "P10 must be <= P50"
    assert np.all(p50 <= p90 + 1e-6), "P50 must be <= P90"
    assert np.all(width >= 0.0), "Uncertainty width must be non-negative"


def test_model_serialization(
    tmp_path: Path, synthetic_train_data: tuple[pd.DataFrame, pd.Series]
) -> None:
    X, y = synthetic_train_data
    model = QuantileXGBoostForecaster(n_estimators=10, max_depth=3, random_state=42)
    model.fit(X, y)
    orig_preds = model.predict(X)

    save_file = tmp_path / "test_quantile_xgb.joblib"
    model.save(save_file)
    assert save_file.exists()

    loaded = BaseForecaster.load(save_file)
    assert isinstance(loaded, QuantileXGBoostForecaster)
    loaded_preds = loaded.predict(X)
    np.testing.assert_allclose(orig_preds, loaded_preds)


def test_get_forecaster_factory() -> None:
    m1 = get_forecaster("persistence")
    assert isinstance(m1, PersistenceForecaster)

    m2 = get_forecaster("linear")
    assert isinstance(m2, LinearRegressionForecaster)

    m3 = get_forecaster("random_forest")
    assert isinstance(m3, RandomForestForecaster)

    m4 = get_forecaster("xgboost")
    assert isinstance(m4, XGBoostForecaster)

    m5 = get_forecaster("quantile_xgboost")
    assert isinstance(m5, QuantileXGBoostForecaster)

    with pytest.raises(ValueError, match="Unknown model type"):
        get_forecaster("unsupported_model_abc")
