"""Unit tests for Phase 2 Backend Service Foundation (Task 13.1)."""

from __future__ import annotations

import copy
from pathlib import Path

import joblib
import pytest

from backend.app.core.exceptions import (
    ConfigurationError,
    DatasetCorruptionError,
    DatasetNotFoundError,
)
from backend.app.services.phase2_service import (
    Phase2Service,
    clear_phase2_service_cache,
    get_phase2_service,
)
from ml.forecasting.calibration import CalibratedForecasterBundle
from ml.forecasting.data import PHASE2_FEATURE_COLS
from ml.forecasting.models import XGBoostForecaster


@pytest.fixture(autouse=True)
def _reset_phase2_caches():
    clear_phase2_service_cache()
    yield
    clear_phase2_service_cache()


def test_phase2_service_init_and_load_three_real_bundles() -> None:
    """Service initializes cleanly and loads/validates real h=1, h=3, h=6 Phase 2 bundles."""
    svc = Phase2Service()
    assert svc.disk_loads_performed == 3

    status = svc.get_model_status()
    assert status["models_ready"] is True
    assert status["silent_phase1_fallback_disabled"] is True
    assert status["expected_horizons"] == [1, 3, 6]
    assert status["available_horizons"] == [1, 3, 6]
    assert status["unavailable_horizons"] == []
    assert status["expected_feature_count"] == 17
    assert status["expected_feature_cols"] == PHASE2_FEATURE_COLS
    assert status["errors"] == {}

    expected_models = {1: "XGBoost", 3: "Ridge", 6: "Ridge"}
    for h in (1, 3, 6):
        bundle = svc.get_bundle(h)
        assert isinstance(bundle, CalibratedForecasterBundle)
        assert bundle.horizon_steps == h
        assert bundle.selected_point_model_name == expected_models[h]
        assert bundle.point_model.is_fitted is True
        assert bundle.feature_cols == PHASE2_FEATURE_COLS

        b_meta = status["bundles"][str(h)]
        assert b_meta["selected_point_model_name"] == expected_models[h]
        assert set(b_meta["calibrators"].keys()) == {
            "split_conformal_80",
            "split_conformal_90",
            "cqr_80",
            "cqr_90",
        }
        assert b_meta["split_boundaries"]["train_step_max"] < b_meta["split_boundaries"]["val_step_min"]
        assert b_meta["split_boundaries"]["cal_step_max"] < b_meta["split_boundaries"]["test_step_min"]

    with pytest.raises(ConfigurationError, match="Unsupported Phase 2 horizon"):
        svc.get_bundle(2)


def test_repeated_initialization_reuses_cache_without_reloading() -> None:
    """Repeated load calls and repeated Phase2Service() initializations avoid disk reloads."""
    svc1 = Phase2Service()
    assert svc1.disk_loads_performed == 3
    assert svc1.cache_hits == 0

    # Same instance repeated load_bundles() reuses in-instance bundles
    svc1.load_bundles()
    assert svc1.disk_loads_performed == 3
    assert svc1.cache_hits == 1

    # Fresh instance on identical models_dir hits shared validated cache (0 disk reads)
    svc2 = Phase2Service()
    assert svc2.disk_loads_performed == 0
    assert svc2.cache_hits == 1
    for h in (1, 3, 6):
        assert svc2.get_bundle(h) is svc1.get_bundle(h)

    # Singleton dependency accessor returns same cached instance
    singleton_a = get_phase2_service()
    singleton_b = get_phase2_service()
    assert singleton_a is singleton_b
    assert singleton_a.disk_loads_performed == 0


def test_missing_artifact_handling_and_degraded_status(tmp_path: Path) -> None:
    """Missing Phase 2 bundles raise DatasetNotFoundError and never fall back to Phase 1."""
    real_dir = Phase2Service(auto_load=False).models_dir
    partial_dir = tmp_path / "partial_models"
    partial_dir.mkdir(parents=True)
    # Copy only h=1; omit h=3 and h=6
    (partial_dir / "calibrated_bundle_h1.joblib").write_bytes(
        (real_dir / "calibrated_bundle_h1.joblib").read_bytes()
    )

    with pytest.raises(DatasetNotFoundError, match="Refusing to fall back to Phase 1"):
        Phase2Service(models_dir=partial_dir, strict=True)

    # Non-strict mode allows inspecting availability & explicit error messages
    degraded = Phase2Service(models_dir=partial_dir, strict=False)
    status = degraded.get_model_status()
    assert status["models_ready"] is False
    assert status["available_horizons"] == [1]
    assert status["unavailable_horizons"] == [3, 6]
    assert "3" in status["errors"] and "6" in status["errors"]
    assert degraded.get_bundle(1).horizon_steps == 1
    with pytest.raises(DatasetNotFoundError, match="not found"):
        degraded.get_bundle(3)


def test_invalid_or_corrupt_artifact_handling(tmp_path: Path) -> None:
    """Corrupt files, non-bundle objects, wrong features, or uncalibrated bundles fail validation."""
    # 1. Corrupt bytes in h=1 artifact
    corrupt_dir = tmp_path / "corrupt"
    corrupt_dir.mkdir()
    (corrupt_dir / "calibrated_bundle_h1.joblib").write_bytes(b"not-a-valid-joblib-payload")
    with pytest.raises(DatasetCorruptionError, match="Failed to deserialize"):
        Phase2Service(models_dir=corrupt_dir, expected_horizons=(1,), strict=True)

    # 2. Wrong object type (e.g., Phase 1 point forecaster saved instead of CalibratedForecasterBundle)
    wrong_type_dir = tmp_path / "wrong_type"
    wrong_type_dir.mkdir()
    joblib.dump(XGBoostForecaster(), wrong_type_dir / "calibrated_bundle_h1.joblib")
    with pytest.raises(DatasetCorruptionError, match="Expected CalibratedForecasterBundle"):
        Phase2Service(models_dir=wrong_type_dir, expected_horizons=(1,), strict=True)

    # 3. Structural tampering: horizon mismatch, bad feature schema, missing q_hat
    real_h1 = Phase2Service(auto_load=False).get_bundle(1)
    tamper_dir = tmp_path / "tamper"
    tamper_dir.mkdir()

    bad_horizon = copy.copy(real_h1)
    bad_horizon.horizon_steps = 99
    bad_horizon.save(tamper_dir / "calibrated_bundle_h1.joblib")
    with pytest.raises(DatasetCorruptionError, match="horizon mismatch"):
        Phase2Service(models_dir=tamper_dir, expected_horizons=(1,), strict=True)

    bad_feats = copy.copy(real_h1)
    bad_feats.feature_cols = ["avg_cpu", "hour_sin"]  # Leakage / invalid schema
    bad_feats.save(tamper_dir / "calibrated_bundle_h1.joblib")
    with pytest.raises(DatasetCorruptionError, match="feature schema"):
        Phase2Service(models_dir=tamper_dir, expected_horizons=(1,), strict=True)

    bad_uncal = copy.copy(real_h1)
    bad_uncal.cqr_90 = copy.copy(real_h1.cqr_90)
    bad_uncal.cqr_90.q_hat = None
    bad_uncal.save(tamper_dir / "calibrated_bundle_h1.joblib")
    with pytest.raises(DatasetCorruptionError, match="uncalibrated"):
        Phase2Service(models_dir=tamper_dir, expected_horizons=(1,), strict=True)

    bad_bounds = copy.copy(real_h1)
    bad_bounds.split_boundaries = {**real_h1.split_boundaries, "cal_step_max": 200, "test_step_min": 110}
    bad_bounds.save(tamper_dir / "calibrated_bundle_h1.joblib")
    with pytest.raises(DatasetCorruptionError, match="non-chronological split_boundaries"):
        Phase2Service(models_dir=tamper_dir, expected_horizons=(1,), strict=True)
