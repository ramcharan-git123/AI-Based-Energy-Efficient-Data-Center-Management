"""Integration and validation tests for Phase 2 Forecasting & Anomaly APIs (Task 13.2)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services.phase2_service import (
    Phase2Service,
    clear_phase2_service_cache,
    get_phase2_service,
)
from ml.forecasting.calibration import conformal_finite_sample_quantile
from ml.forecasting.data import PHASE2_FEATURE_COLS
from ml.forecasting.models import XGBoostForecaster


def _sample_feature_payload(base_cpu: float = 18.0, spike: float = 0.0) -> dict[str, float]:
    avg = min(100.0, base_cpu + spike)
    min_v = max(0.0, base_cpu - 3.0)
    max_v = min(100.0, avg + 4.0)
    return {
        "avg_cpu": avg,
        "min_cpu": min_v,
        "max_cpu": max_v,
        "avg_cpu_lag_1": max(0.0, base_cpu - 0.5),
        "avg_cpu_lag_2": max(0.0, base_cpu - 1.0),
        "avg_cpu_lag_3": max(0.0, base_cpu - 1.5),
        "avg_cpu_roll_min_3": max(0.0, base_cpu - 2.0),
        "avg_cpu_roll_max_3": min(100.0, base_cpu + 2.0),
        "avg_cpu_roll_mean_3": base_cpu,
        "avg_cpu_roll_std_3": 1.25,
        "avg_cpu_roll_min_6": max(0.0, base_cpu - 3.0),
        "avg_cpu_roll_max_6": min(100.0, base_cpu + 3.0),
        "avg_cpu_roll_mean_6": max(0.0, base_cpu - 0.25),
        "avg_cpu_roll_std_6": 1.75,
        "cpu_delta_1": round(avg - max(0.0, base_cpu - 0.5), 4),
        "cpu_spread": round(max_v - min_v, 4),
        "peak_to_avg_ratio": round(max_v / (avg + 1e-4), 4),
    }


def _create_synthetic_reference_parquet(path: Path, n_steps: int = 36, n_vms: int = 4) -> Path:
    """Create a compact deterministic reference parquet with train/val/cal/test steps."""
    rng = np.random.default_rng(123)
    rows: list[dict[str, float | int | str]] = []
    for step in range(n_steps):
        ts = step * 300
        for vm_idx in range(n_vms):
            base = 12.0 + 4.0 * vm_idx + float(rng.normal(0.0, 1.5))
            base = float(np.clip(base, 2.0, 50.0))
            feat = _sample_feature_payload(base_cpu=base, spike=0.0)
            # Inject obvious test-only perturbation to verify test split is excluded
            if step >= n_steps - 6:
                feat = _sample_feature_payload(base_cpu=92.0, spike=6.0)
            rows.append(
                {
                    "vm_id": f"synth-vm-{vm_idx}",
                    "timestamp": ts,
                    "step_index": step,
                    **feat,
                }
            )
    df = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


@pytest.fixture(autouse=True)
def _clean_overrides_and_caches():
    app.dependency_overrides.clear()
    clear_phase2_service_cache()
    yield
    app.dependency_overrides.clear()
    clear_phase2_service_cache()


client = TestClient(app)


def test_phase2_status_endpoint_healthy() -> None:
    resp = client.get("/api/v1/phase2/status")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ready"
    assert body["models_ready"] is True
    assert body["forecasting_ready"] is True
    assert body["anomaly_reference_available"] is True
    assert body["silent_phase1_fallback_disabled"] is True
    assert body["supported_horizons"] == [1, 3, 6]
    assert body["available_horizons"] == [1, 3, 6]
    assert body["unavailable_horizons"] == []
    assert body["expected_feature_count"] == 17
    assert body["expected_feature_cols"] == PHASE2_FEATURE_COLS
    assert body["errors"] == {}
    assert body["anomaly_error"] is None


@pytest.mark.parametrize("horizon_steps,expected_model", [(1, "XGBoost"), (3, "Ridge"), (6, "Ridge")])
def test_phase2_forecast_endpoint_all_horizons(horizon_steps: int, expected_model: str) -> None:
    payload = {
        "horizon_steps": horizon_steps,
        "features": _sample_feature_payload(base_cpu=22.0),
    }
    resp = client.post("/api/v1/phase2/forecast", json=payload)
    assert resp.status_code == 200
    body = resp.json()

    assert body["horizon_steps"] == horizon_steps
    assert body["horizon_minutes"] == horizon_steps * 5
    assert body["prediction_target"] == "future_vm_avg_cpu_utilization_pct"
    assert body["is_model_prediction"] is True
    assert body["is_measured_future_energy"] is False
    assert "not measured future energy consumption" in body["prediction_notice"].lower()
    assert 0.0 <= body["point_forecast_cpu_pct"] <= 100.0

    assert body["model_info"]["selected_point_model_name"] == expected_model
    assert body["feature_metadata"]["feature_count"] == 17
    assert body["feature_metadata"]["feature_names"] == PHASE2_FEATURE_COLS
    assert body["feature_metadata"]["input_schema_validated"] is True
    assert "calibrators" in body["calibration_info"]

    expected_intervals = {"split_conformal_80", "split_conformal_90", "cqr_80", "cqr_90"}
    assert set(body["intervals"].keys()) == expected_intervals
    for name, iv in body["intervals"].items():
        assert 0.0 <= iv["lower_cpu_pct"] <= iv["upper_cpu_pct"] <= 100.0
        assert iv["width_cpu_pct"] == pytest.approx(iv["upper_cpu_pct"] - iv["lower_cpu_pct"], abs=1e-6)
        assert iv["n_calibration_samples"] > 0
        if name.startswith("cqr"):
            assert iv["raw_lower_cpu_pct"] is not None
            assert iv["raw_upper_cpu_pct"] is not None


def test_phase2_forecast_validation_rejects_bad_horizon_features_and_non_finite() -> None:
    valid_feats = _sample_feature_payload()

    # 1. Invalid horizons
    for bad_h in (0, 2, 12, -1, True):
        r = client.post("/api/v1/phase2/forecast", json={"horizon_steps": bad_h, "features": valid_feats})
        assert r.status_code == 422

    # 2. Missing feature
    missing_feats = dict(valid_feats)
    del missing_feats["avg_cpu_roll_std_6"]
    r_miss = client.post("/api/v1/phase2/forecast", json={"horizon_steps": 1, "features": missing_feats})
    assert r_miss.status_code == 422

    # 3. Extra forbidden Phase 1 / arbitrary feature
    extra_feats = dict(valid_feats)
    extra_feats["hour_sin"] = 0.5
    r_extra = client.post("/api/v1/phase2/forecast", json={"horizon_steps": 1, "features": extra_feats})
    assert r_extra.status_code == 422

    # 4. Extra top-level field
    r_top_extra = client.post(
        "/api/v1/phase2/forecast",
        json={"horizon_steps": 1, "features": valid_feats, "unexpected": 1},
    )
    assert r_top_extra.status_code == 422

    # 5. Non-finite input values (NaN / Inf string or raw JSON tokens) & invalid physical ranges
    for bad_num in ("NaN", "Infinity", "-Infinity", -5.0, 125.0, True):
        bad_feats = dict(valid_feats)
        bad_feats["avg_cpu"] = bad_num
        r_bad = client.post("/api/v1/phase2/forecast", json={"horizon_steps": 1, "features": bad_feats})
        assert r_bad.status_code == 422

    raw_nan_json = json.dumps({"horizon_steps": 1, "features": valid_feats}).replace(
        '"avg_cpu": 18.0', '"avg_cpu": NaN'
    )
    r_raw_nan = client.post(
        "/api/v1/phase2/forecast",
        content=raw_nan_json,
        headers={"Content-Type": "application/json"},
    )
    assert r_raw_nan.status_code == 422

    # 6. min_cpu > max_cpu consistency check
    inv_feats = dict(valid_feats)
    inv_feats["min_cpu"] = 60.0
    inv_feats["max_cpu"] = 20.0
    r_inv = client.post("/api/v1/phase2/forecast", json={"horizon_steps": 1, "features": inv_feats})
    assert r_inv.status_code == 422


def test_phase2_missing_and_corrupt_artifacts_errors_and_status(tmp_path: Path) -> None:
    empty_models = tmp_path / "empty_models"
    empty_models.mkdir()
    missing_ref = tmp_path / "missing_cohort_a.parquet"

    missing_svc = Phase2Service(
        models_dir=empty_models,
        anomaly_reference_path=missing_ref,
        auto_load=True,
        strict=False,
        use_shared_cache=False,
    )
    app.dependency_overrides[get_phase2_service] = lambda: missing_svc

    # /status must NOT report success when required artifacts are missing
    st_resp = client.get("/api/v1/phase2/status")
    assert st_resp.status_code == 503
    st_body = st_resp.json()
    assert st_body["status"] == "unavailable"
    assert st_body["models_ready"] is False
    assert st_body["forecasting_ready"] is False
    assert st_body["anomaly_reference_available"] is False
    assert st_body["unavailable_horizons"] == [1, 3, 6]
    assert st_body["silent_phase1_fallback_disabled"] is True

    # /forecast fails cleanly with 404 (no Phase 1 fallback)
    fc_resp = client.post(
        "/api/v1/phase2/forecast",
        json={"horizon_steps": 1, "features": _sample_feature_payload()},
    )
    assert fc_resp.status_code == 404

    # /anomaly fails cleanly with 404 when reference dataset missing
    an_resp = client.post(
        "/api/v1/phase2/anomaly",
        json={"features": _sample_feature_payload()},
    )
    assert an_resp.status_code == 404

    # Corrupt model bundle returns 500
    corrupt_models = tmp_path / "corrupt_models"
    corrupt_models.mkdir()
    (corrupt_models / "calibrated_bundle_h1.joblib").write_bytes(b"corrupted-payload")
    joblib.dump(XGBoostForecaster(), corrupt_models / "calibrated_bundle_h3.joblib")

    corrupt_svc = Phase2Service(
        models_dir=corrupt_models,
        anomaly_reference_path=missing_ref,
        auto_load=False,
        strict=False,
        use_shared_cache=False,
    )
    corrupt_svc.load_bundles(strict=False)
    app.dependency_overrides[get_phase2_service] = lambda: corrupt_svc

    assert client.post(
        "/api/v1/phase2/forecast",
        json={"horizon_steps": 1, "features": _sample_feature_payload()},
    ).status_code == 500
    assert client.get("/api/v1/phase2/status").status_code == 503


def test_phase2_infinite_conformal_quantile_json_safe(tmp_path: Path) -> None:
    """Bundle with infinite finite-sample quantile (k > n) still serializes valid JSON."""
    real_svc = Phase2Service(auto_load=True, strict=True, use_shared_cache=False)
    bundle = copy.deepcopy(real_svc.get_bundle(1))
    inf_q = conformal_finite_sample_quantile(np.array([1.0, 2.0, 3.0]), alpha=0.05)
    assert np.isinf(inf_q)
    bundle.split_conformal_90.q_hat = inf_q
    bundle.split_conformal_90.metadata.quantile_correction = inf_q

    tmp_models = tmp_path / "inf_models"
    tmp_models.mkdir()
    bundle.save(tmp_models / "calibrated_bundle_h1.joblib")
    for h in (3, 6):
        (tmp_models / f"calibrated_bundle_h{h}.joblib").write_bytes(
            (real_svc.models_dir / f"calibrated_bundle_h{h}.joblib").read_bytes()
        )

    inf_svc = Phase2Service(models_dir=tmp_models, auto_load=True, strict=True, use_shared_cache=False)
    app.dependency_overrides[get_phase2_service] = lambda: inf_svc

    resp = client.post(
        "/api/v1/phase2/forecast",
        json={"horizon_steps": 1, "features": _sample_feature_payload()},
    )
    assert resp.status_code == 200
    sc90 = resp.json()["intervals"]["split_conformal_90"]
    assert sc90["q_hat"] is None
    assert sc90["is_infinite_conformal_fallback"] is True
    assert sc90["lower_cpu_pct"] == 0.0
    assert sc90["upper_cpu_pct"] == 100.0


def test_phase2_anomaly_reference_fitting_and_request_isolation(tmp_path: Path) -> None:
    """Anomaly detector fits only on pre-test reference splits and never fits on request payloads."""
    synth_ref = _create_synthetic_reference_parquet(tmp_path / "synth_cohort_a.parquet", n_steps=56, n_vms=6)
    svc = Phase2Service(
        auto_load=False,
        anomaly_reference_path=synth_ref,
        use_shared_cache=False,
    )
    app.dependency_overrides[get_phase2_service] = lambda: svc

    normal_req = {
        "features": _sample_feature_payload(base_cpu=18.0, spike=0.0),
        "vm_id": "vm-req-1",
        "timestamp": 10800,
        "step_index": 36,
    }
    resp1 = client.post("/api/v1/phase2/anomaly", json=normal_req)
    assert resp1.status_code == 200
    body1 = resp1.json()
    assert svc.anomaly_fits_performed == 1

    assert body1["sufficient_history"] is True
    assert body1["is_probability"] is False
    assert body1["score_semantics"] == "isolation_forest_negated_score_samples"
    assert "not" in body1["score_explanation"].lower() and "probability" in body1["score_explanation"].lower()
    assert body1["anomaly_score"] is not None
    assert body1["threshold"] is not None
    assert body1["is_infinite_threshold_fallback"] is False
    assert 0.0 <= body1["anomaly_severity"] <= 1.0
    assert isinstance(body1["is_anomaly"], bool)
    assert body1["request_context"]["vm_id"] == "vm-req-1"

    det_info = body1["detector_info"]
    assert det_info["detector_name"] == "isolation_forest"
    assert det_info["test_split_used_for_fitting_or_calibration"] is False
    assert det_info["fitted_on_request_data"] is False
    assert det_info["test_rows_excluded"] > 0
    assert det_info["split_boundaries"]["cal_step_max"] < det_info["split_boundaries"]["test_step_min"]

    threshold_before = body1["threshold"]

    # Send sustained high-CPU surge request and verify detector is NOT refitted or altered
    surge_req = {"features": _sample_feature_payload(base_cpu=95.0, spike=4.0)}
    resp2 = client.post("/api/v1/phase2/anomaly", json=surge_req)
    assert resp2.status_code == 200
    body2 = resp2.json()
    assert svc.anomaly_fits_performed == 1
    assert body2["threshold"] == threshold_before
    assert body2["anomaly_score"] > body1["anomaly_score"]
    assert body2["is_anomaly"] is True
    assert body2["direction"] == "surge"

    # Re-sending identical normal request gives bit-exact identical score and threshold
    resp3 = client.post("/api/v1/phase2/anomaly", json=normal_req)
    assert resp3.status_code == 200
    assert resp3.json()["anomaly_score"] == body1["anomaly_score"]
    assert resp3.json()["threshold"] == threshold_before

    # Verify tiny calibration pool (n_cal < 19 at alpha=0.05) triggers safe +inf conformal fallback
    tiny_ref = _create_synthetic_reference_parquet(tmp_path / "tiny_cohort.parquet", n_steps=32, n_vms=3)
    tiny_svc = Phase2Service(auto_load=False, anomaly_reference_path=tiny_ref, use_shared_cache=False)
    app.dependency_overrides[get_phase2_service] = lambda: tiny_svc
    tiny_resp = client.post("/api/v1/phase2/anomaly", json=surge_req)
    assert tiny_resp.status_code == 200
    tiny_body = tiny_resp.json()
    assert tiny_body["threshold"] is None
    assert tiny_body["is_infinite_threshold_fallback"] is True
    assert tiny_body["is_anomaly"] is False
    app.dependency_overrides[get_phase2_service] = lambda: svc

    # Verify status reports anomaly_detector_fitted=True now
    st = client.get("/api/v1/phase2/status")
    assert st.status_code == 503  # models_dir wasn't loaded when auto_load=False
    svc.load_bundles(strict=True)
    st_ready = client.get("/api/v1/phase2/status")
    assert st_ready.status_code == 200
    assert st_ready.json()["anomaly_detector_fitted"] is True


def test_phase2_anomaly_request_validation() -> None:
    valid_feats = _sample_feature_payload()

    missing = dict(valid_feats)
    del missing["cpu_delta_1"]
    assert client.post("/api/v1/phase2/anomaly", json={"features": missing}).status_code == 422

    extra = dict(valid_feats)
    extra["hour_cos"] = 0.2
    assert client.post("/api/v1/phase2/anomaly", json={"features": extra}).status_code == 422

    nan_feats = dict(valid_feats)
    nan_feats["max_cpu"] = "NaN"
    assert client.post("/api/v1/phase2/anomaly", json={"features": nan_feats}).status_code == 422


@pytest.mark.integration
def test_phase2_anomaly_endpoint_real_cohort_a_reference() -> None:
    """Verify real Cohort A IsolationForest initialization reproduces Task 6 calibrated threshold."""
    clear_phase2_service_cache()
    resp = client.post(
        "/api/v1/phase2/anomaly",
        json={"features": _sample_feature_payload(base_cpu=8.5), "vm_id": "probe-vm"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["detector_info"]["selected_params"]["max_samples"] == 512
    assert body["threshold"] == pytest.approx(0.5808150889960146, rel=1e-4)
    assert body["detector_info"]["test_split_used_for_fitting_or_calibration"] is False
    assert body["detector_info"]["fitted_on_request_data"] is False
    assert body["is_probability"] is False
    assert body["feature_metadata"]["feature_names"] == PHASE2_FEATURE_COLS

    # Subsequent /status reuses cached fitted detector without blocking
    st = client.get("/api/v1/phase2/status")
    assert st.status_code == 200
    assert st.json()["anomaly_detector_fitted"] is True


def test_phase1_api_endpoints_unaffected_regression() -> None:
    """Ensure Phase 1 endpoints continue operating unchanged after adding Phase 2 routes."""
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "healthy"

    sys_status = client.get("/api/v1/status")
    assert sys_status.status_code == 200
    assert sys_status.json()["phase"] == "Phase 1 Foundation"
    assert sys_status.json()["status"] == "operational"
