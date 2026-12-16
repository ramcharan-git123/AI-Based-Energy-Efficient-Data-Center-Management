"""Phase 2 Research Backend Service Foundation.

Coordinates loading, structural validation, caching, and metadata inspection for
Phase 2 leakage-safe calibrated forecasting bundles (`CalibratedForecasterBundle`)
without duplicating ML/optimization logic or silently falling back to Phase 1 models.
"""

from __future__ import annotations

import math
import secrets
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.app.core.config import settings
from backend.app.core.exceptions import (
    ConfigurationError,
    DatasetCorruptionError,
    DatasetNotFoundError,
)
from backend.app.core.logging import get_logger
from ml.anomaly.base import (
    compute_expanded_10part_split_boundaries,
    compute_severity_from_scores,
    label_split_column,
)
from ml.anomaly.detectors import ANOMALY_FEATURE_COLS, IsolationForestDetector
from ml.forecasting.calibration import (
    CalibratedForecasterBundle,
    CQRCalibrator,
    SplitConformalResidualCalibrator,
)
from ml.forecasting.data import PHASE2_FEATURE_COLS
from ml.forecasting.models import BaseForecaster

logger = get_logger("phase2_service")

DEFAULT_PHASE2_HORIZONS: tuple[int, ...] = (1, 3, 6)
REQUIRED_SPLIT_BOUNDARY_KEYS: tuple[str, ...] = (
    "train_step_min",
    "train_step_max",
    "val_step_min",
    "val_step_max",
    "cal_step_min",
    "cal_step_max",
    "test_step_min",
    "test_step_max",
    "purge_gap_steps",
)
CALIBRATOR_SPECS: tuple[tuple[str, type[Any], float], ...] = (
    ("split_conformal_80", SplitConformalResidualCalibrator, 0.80),
    ("split_conformal_90", SplitConformalResidualCalibrator, 0.90),
    ("cqr_80", CQRCalibrator, 0.80),
    ("cqr_90", CQRCalibrator, 0.90),
)
DEFAULT_ANOMALY_COHORT_B_CUTOFF_STEP = 244
DEFAULT_ANOMALY_PURGE_GAP_STEPS = 6
DEFAULT_ANOMALY_TAIL_RATE = 0.05
DEFAULT_ANOMALY_RANDOM_SEED = 42


def _finite_or_none(value: float | None) -> float | None:
    if value is None:
        return None
    fval = float(value)
    return fval if math.isfinite(fval) else None


class Phase2Service:
    """Dedicated Phase 2 service managing validated calibrated bundles and metadata.

    Strictly refuses to substitute Phase 1 uncalibrated models if Phase 2 artifacts
    are missing or fail structural validation, and fits anomaly detectors strictly
    on chronological non-test reference data (never on incoming request payloads).
    """

    _shared_cache_lock = threading.Lock()
    _shared_bundle_cache: dict[tuple[Path, tuple[int, ...]], dict[int, CalibratedForecasterBundle]] = {}
    _shared_metadata_cache: dict[tuple[Path, tuple[int, ...]], dict[int, dict[str, Any]]] = {}
    _shared_anomaly_cache: dict[tuple[Path, float, int], tuple[IsolationForestDetector, dict[str, Any]]] = {}

    def __init__(
        self,
        base_dir: Path | None = None,
        models_dir: Path | None = None,
        expected_horizons: Sequence[int] = DEFAULT_PHASE2_HORIZONS,
        auto_load: bool = True,
        strict: bool = True,
        use_shared_cache: bool = True,
        anomaly_reference_path: Path | None = None,
        anomaly_tail_rate: float = DEFAULT_ANOMALY_TAIL_RATE,
        anomaly_random_seed: int = DEFAULT_ANOMALY_RANDOM_SEED,
        auto_load_anomaly: bool = False,
    ) -> None:
        horizons = tuple(sorted({int(h) for h in expected_horizons}))
        if not horizons or any(h <= 0 for h in horizons):
            raise ConfigurationError(
                f"expected_horizons must contain positive integers, got {expected_horizons}."
            )
        if not (0.0 < float(anomaly_tail_rate) < 1.0):
            raise ConfigurationError(
                f"anomaly_tail_rate must lie in (0, 1), got {anomaly_tail_rate}."
            )

        self.base_dir = Path(base_dir) if base_dir is not None else settings.base_dir
        self.models_dir = (
            Path(models_dir)
            if models_dir is not None
            else (self.base_dir / "artifacts" / "models" / "phase2" / "forecasting_calibrated")
        ).resolve()
        self.anomaly_reference_path = (
            Path(anomaly_reference_path)
            if anomaly_reference_path is not None
            else (
                self.base_dir
                / "data"
                / "processed"
                / "phase2"
                / "expanded_10part"
                / "cohort_a_representative.parquet"
            )
        ).resolve()
        self.anomaly_tail_rate = float(anomaly_tail_rate)
        self.anomaly_random_seed = int(anomaly_random_seed)
        self.expected_horizons: tuple[int, ...] = horizons
        self.expected_feature_cols: list[str] = list(PHASE2_FEATURE_COLS)
        self.use_shared_cache = bool(use_shared_cache)

        self._bundles: dict[int, CalibratedForecasterBundle] = {}
        self._bundle_summaries: dict[int, dict[str, Any]] = {}
        self._load_errors: dict[int, str] = {}
        self._anomaly_detector: IsolationForestDetector | None = None
        self._anomaly_metadata: dict[str, Any] | None = None
        self._anomaly_error: str | None = None
        self._migration_history_lock = threading.RLock()
        self._migration_history: dict[tuple, dict[str, int]] = {}
        self._sla_migration_events: dict[tuple, dict[int, set[str]]] = {}
        self._migration_reservations: dict[tuple, tuple[str, int]] = {}
        self.disk_loads_performed: int = 0
        self.cache_hits: int = 0
        self.anomaly_fits_performed: int = 0
        self.anomaly_cache_hits: int = 0

        if auto_load:
            self.load_bundles(strict=strict)
        if auto_load_anomaly:
            self.load_anomaly_detector(strict=strict)

    @property
    def _cache_key(self) -> tuple[Path, tuple[int, ...]]:
        return (self.models_dir, self.expected_horizons)

    @property
    def _anomaly_cache_key(self) -> tuple[Path, float, int]:
        return (self.anomaly_reference_path, self.anomaly_tail_rate, self.anomaly_random_seed)

    @classmethod
    def clear_shared_cache(cls) -> None:
        """Clear the process-wide validated Phase 2 bundle and anomaly caches (for tests)."""
        with cls._shared_cache_lock:
            cls._shared_bundle_cache.clear()
            cls._shared_metadata_cache.clear()
            cls._shared_anomaly_cache.clear()

    def bundle_path_for_horizon(self, horizon_steps: int) -> Path:
        """Return canonical artifact path for a given forecast horizon."""
        return self.models_dir / f"calibrated_bundle_h{int(horizon_steps)}.joblib"

    def _validate_calibrator(
        self,
        bundle: CalibratedForecasterBundle,
        attr_name: str,
        expected_type: type[Any],
        expected_cov: float,
        horizon_steps: int,
        artifact_path: Path,
    ) -> dict[str, Any]:
        cal = getattr(bundle, attr_name, None)
        if not isinstance(cal, expected_type):
            raise DatasetCorruptionError(
                f"Bundle '{artifact_path.name}' missing valid calibrator '{attr_name}'.",
                details={"path": str(artifact_path), "actual_type": type(cal).__name__},
            )
        if int(getattr(cal, "horizon_steps", -1)) != horizon_steps:
            raise DatasetCorruptionError(
                f"Calibrator '{attr_name}' horizon mismatch in '{artifact_path.name}'.",
                details={"expected": horizon_steps, "actual": getattr(cal, "horizon_steps", None)},
            )
        if getattr(cal, "q_hat", None) is None:
            raise DatasetCorruptionError(
                f"Calibrator '{attr_name}' in '{artifact_path.name}' is uncalibrated (q_hat=None).",
                details={"path": str(artifact_path)},
            )
        if isinstance(cal, CQRCalibrator):
            q_model = getattr(cal, "quantile_model", None)
            if not isinstance(q_model, BaseForecaster) or not getattr(q_model, "is_fitted", False):
                raise DatasetCorruptionError(
                    f"CQR quantile_model for '{attr_name}' in '{artifact_path.name}' is not fitted.",
                    details={"path": str(artifact_path)},
                )
        meta = getattr(cal, "metadata", None)
        if meta is None:
            raise DatasetCorruptionError(
                f"Calibrator '{attr_name}' in '{artifact_path.name}' is missing metadata.",
                details={"path": str(artifact_path)},
            )
        if abs(float(meta.nominal_coverage) - expected_cov) > 1e-6:
            raise DatasetCorruptionError(
                f"Calibrator '{attr_name}' nominal coverage mismatch in '{artifact_path.name}'.",
                details={"expected": expected_cov, "actual": meta.nominal_coverage},
            )
        return {
            "method": meta.method,
            "nominal_coverage": float(meta.nominal_coverage),
            "q_hat": float(cal.q_hat),
            "n_calibration_samples": int(meta.n_calibration_samples),
            "n_calibration_timestamps": int(meta.n_calibration_timestamps),
        }

    def _validate_bundle(
        self,
        bundle: Any,
        expected_horizon: int,
        artifact_path: Path,
    ) -> dict[str, Any]:
        """Validate structure, feature schema, fitted estimators, and chronological splits."""
        if not isinstance(bundle, CalibratedForecasterBundle):
            raise DatasetCorruptionError(
                f"Artifact '{artifact_path.name}' is not a CalibratedForecasterBundle.",
                details={"path": str(artifact_path), "actual_type": type(bundle).__name__},
            )
        if int(bundle.horizon_steps) != expected_horizon:
            raise DatasetCorruptionError(
                f"Bundle horizon mismatch in '{artifact_path.name}': expected {expected_horizon}, "
                f"got {bundle.horizon_steps}.",
                details={"path": str(artifact_path)},
            )
        if not isinstance(bundle.feature_cols, list) or not all(
            isinstance(c, str) and bool(c) for c in bundle.feature_cols
        ):
            raise DatasetCorruptionError(
                f"Bundle '{artifact_path.name}' has invalid feature_cols metadata.",
                details={"path": str(artifact_path)},
            )
        if bundle.feature_cols != self.expected_feature_cols:
            raise DatasetCorruptionError(
                f"Bundle '{artifact_path.name}' feature schema does not match Phase 2 leakage-safe features.",
                details={"expected": self.expected_feature_cols, "actual": bundle.feature_cols},
            )
        if not isinstance(bundle.point_model, BaseForecaster) or not getattr(
            bundle.point_model, "is_fitted", False
        ):
            raise DatasetCorruptionError(
                f"Bundle '{artifact_path.name}' point_model is invalid or not fitted.",
                details={"path": str(artifact_path)},
            )

        bounds = bundle.split_boundaries
        if not isinstance(bounds, dict) or any(k not in bounds for k in REQUIRED_SPLIT_BOUNDARY_KEYS):
            raise DatasetCorruptionError(
                f"Bundle '{artifact_path.name}' is missing required split_boundaries keys.",
                details={"required": list(REQUIRED_SPLIT_BOUNDARY_KEYS)},
            )
        if not (
            int(bounds["train_step_max"]) < int(bounds["val_step_min"])
            and int(bounds["cal_step_max"]) < int(bounds["test_step_min"])
        ):
            raise DatasetCorruptionError(
                f"Bundle '{artifact_path.name}' has non-chronological split_boundaries.",
                details={"split_boundaries": bounds},
            )

        if not isinstance(bundle.metadata, dict):
            raise DatasetCorruptionError(
                f"Bundle '{artifact_path.name}' metadata must be a dictionary.",
                details={"path": str(artifact_path)},
            )

        calibrators_summary = {
            attr_name: self._validate_calibrator(
                bundle=bundle,
                attr_name=attr_name,
                expected_type=cls_type,
                expected_cov=cov,
                horizon_steps=expected_horizon,
                artifact_path=artifact_path,
            )
            for attr_name, cls_type, cov in CALIBRATOR_SPECS
        }

        return {
            "horizon_steps": int(bundle.horizon_steps),
            "artifact_path": str(artifact_path),
            "artifact_size_bytes": int(artifact_path.stat().st_size),
            "selected_point_model_name": str(bundle.selected_point_model_name),
            "point_model_class": type(bundle.point_model).__name__,
            "feature_count": len(bundle.feature_cols),
            "feature_cols": list(bundle.feature_cols),
            "split_boundaries": {k: int(v) for k, v in bounds.items()},
            "calibrators": calibrators_summary,
            "provenance": dict(bundle.metadata.get("provenance", {})),
        }

    def load_bundles(self, force_reload: bool = False, strict: bool = True) -> dict[int, CalibratedForecasterBundle]:
        """Load and validate all expected Phase 2 calibrated bundles, reusing cache when valid."""
        if not force_reload and len(self._bundles) == len(self.expected_horizons):
            self.cache_hits += 1
            return dict(self._bundles)

        if self.use_shared_cache and not force_reload:
            with self._shared_cache_lock:
                cached = self._shared_bundle_cache.get(self._cache_key)
                cached_meta = self._shared_metadata_cache.get(self._cache_key)
                if cached is not None and cached_meta is not None:
                    self._bundles = dict(cached)
                    self._bundle_summaries = dict(cached_meta)
                    self._load_errors = {}
                    self.cache_hits += 1
                    return dict(self._bundles)

        loaded: dict[int, CalibratedForecasterBundle] = {}
        summaries: dict[int, dict[str, Any]] = {}
        errors: dict[int, str] = {}
        first_exc: Exception | None = None

        for h in self.expected_horizons:
            path = self.bundle_path_for_horizon(h)
            try:
                if not path.exists():
                    raise DatasetNotFoundError(
                        f"Phase 2 calibrated bundle for h={h} not found at '{path}'. "
                        "Refusing to fall back to Phase 1 uncalibrated models.",
                        details={"horizon_steps": h, "expected_path": str(path)},
                    )
                try:
                    raw_obj = CalibratedForecasterBundle.load(path)
                except Exception as exc:
                    raise DatasetCorruptionError(
                        f"Failed to deserialize Phase 2 bundle '{path.name}': {exc}",
                        details={"horizon_steps": h, "path": str(path), "error": str(exc)},
                    ) from exc

                summary = self._validate_bundle(raw_obj, expected_horizon=h, artifact_path=path)
                loaded[h] = raw_obj
                summaries[h] = summary
                self.disk_loads_performed += 1
                logger.info(
                    "Validated Phase 2 bundle h=%d (%s, %d features) from %s",
                    h,
                    raw_obj.selected_point_model_name,
                    len(raw_obj.feature_cols),
                    path.name,
                )
            except Exception as exc:
                errors[h] = str(exc)
                if first_exc is None:
                    first_exc = exc

        self._bundles = loaded
        self._bundle_summaries = summaries
        self._load_errors = errors

        if first_exc is not None:
            if strict:
                raise first_exc
            return dict(self._bundles)

        if self.use_shared_cache:
            with self._shared_cache_lock:
                self._shared_bundle_cache[self._cache_key] = dict(loaded)
                self._shared_metadata_cache[self._cache_key] = dict(summaries)

        return dict(self._bundles)

    def get_bundle(self, horizon_steps: int) -> CalibratedForecasterBundle:
        """Return validated CalibratedForecasterBundle for a supported horizon, loading if needed."""
        h = int(horizon_steps)
        if h not in self.expected_horizons:
            raise ConfigurationError(
                f"Unsupported Phase 2 horizon {h}; expected one of {self.expected_horizons}."
            )
        if h not in self._bundles:
            self.load_bundles(strict=True)
        if h not in self._bundles:
            raise DatasetNotFoundError(
                f"Phase 2 calibrated bundle for horizon h={h} is unavailable.",
                details={"horizon_steps": h, "error": self._load_errors.get(h)},
            )
        return self._bundles[h]

    def get_model_status(self) -> dict[str, Any]:
        """Expose Phase 2 bundle availability, calibration metadata, and any load errors."""
        available_horizons = sorted(self._bundles.keys())
        missing_or_invalid = sorted(set(self.expected_horizons) - set(available_horizons))
        models_ready = len(available_horizons) == len(self.expected_horizons) and not self._load_errors

        return {
            "service": "phase2_research_service",
            "models_ready": models_ready,
            "silent_phase1_fallback_disabled": True,
            "models_dir": str(self.models_dir),
            "expected_horizons": list(self.expected_horizons),
            "available_horizons": available_horizons,
            "unavailable_horizons": missing_or_invalid,
            "expected_feature_count": len(self.expected_feature_cols),
            "expected_feature_cols": list(self.expected_feature_cols),
            "disk_loads_performed": self.disk_loads_performed,
            "cache_hits": self.cache_hits,
            "bundles": {str(h): self._bundle_summaries[h] for h in available_horizons},
            "errors": {str(h): err for h, err in sorted(self._load_errors.items())},
        }

    def _validate_and_order_features(self, features: Mapping[str, Any]) -> pd.DataFrame:
        """Validate exact 17-feature schema and finiteness, returning a 1-row ordered DataFrame."""
        if not isinstance(features, Mapping):
            raise ConfigurationError("features must be a mapping matching Phase 2 feature schema.")

        expected_set = set(self.expected_feature_cols)
        provided_set = set(features.keys())
        missing = sorted(expected_set - provided_set)
        extra = sorted(provided_set - expected_set)
        if missing or extra:
            raise ConfigurationError(
                "Input features do not match the required 17-feature Phase 2 schema.",
                details={"missing_features": missing, "extra_features": extra},
            )

        ordered_row: dict[str, float] = {}
        for col in self.expected_feature_cols:
            raw_val = features[col]
            if isinstance(raw_val, bool):
                raise ConfigurationError(
                    f"Feature '{col}' cannot be boolean; expected a finite numeric value."
                )
            try:
                fval = float(raw_val)
            except (TypeError, ValueError) as exc:
                raise ConfigurationError(
                    f"Feature '{col}' must be numeric, got {raw_val!r}."
                ) from exc
            if not math.isfinite(fval):
                raise ConfigurationError(
                    f"Feature '{col}' must be finite (NaN/Inf are not allowed)."
                )
            ordered_row[col] = fval

        return pd.DataFrame([ordered_row], columns=self.expected_feature_cols)

    def predict_forecast(
        self,
        horizon_steps: int,
        features: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Run calibrated multi-horizon CPU forecast on a validated Phase 2 feature vector."""
        if isinstance(horizon_steps, bool):
            raise ConfigurationError("horizon_steps must be an integer (1, 3, or 6), not boolean.")
        h = int(horizon_steps)
        if h not in self.expected_horizons:
            raise ConfigurationError(
                f"Unsupported Phase 2 horizon {h}; expected one of {list(self.expected_horizons)}."
            )

        feat_df = self._validate_and_order_features(features)
        bundle = self.get_bundle(h)
        bundle_meta = self._bundle_summaries.get(h, {})

        raw_point = float(bundle.point_model.predict(feat_df)[0])
        clipped_point = float(np.clip(raw_point, 0.0, 100.0))

        intervals: dict[str, dict[str, Any]] = {}
        calibration_calibrators: dict[str, Any] = {}
        for attr_name, _, _ in CALIBRATOR_SPECS:
            calibrator = getattr(bundle, attr_name)
            cal_meta = calibrator.metadata
            pred = calibrator.predict_interval(feat_df)
            q_hat_raw = float(calibrator.q_hat) if calibrator.q_hat is not None else float("nan")
            is_inf = bool(math.isinf(q_hat_raw))
            entry: dict[str, Any] = {
                "method": cal_meta.method,
                "nominal_coverage": float(cal_meta.nominal_coverage),
                "point_cpu_pct": float(pred["point"][0]),
                "lower_cpu_pct": float(pred["lower"][0]),
                "upper_cpu_pct": float(pred["upper"][0]),
                "width_cpu_pct": float(pred["width"][0]),
                "q_hat": _finite_or_none(q_hat_raw),
                "is_infinite_conformal_fallback": is_inf,
                "n_calibration_samples": int(cal_meta.n_calibration_samples),
                "n_calibration_timestamps": int(cal_meta.n_calibration_timestamps),
            }
            if "raw_lower" in pred and "raw_upper" in pred:
                entry["raw_lower_cpu_pct"] = float(pred["raw_lower"][0])
                entry["raw_upper_cpu_pct"] = float(pred["raw_upper"][0])
            intervals[attr_name] = entry
            calibration_calibrators[attr_name] = {
                "method": cal_meta.method,
                "nominal_coverage": float(cal_meta.nominal_coverage),
                "q_hat": _finite_or_none(q_hat_raw),
                "is_infinite_conformal_fallback": is_inf,
                "n_calibration_samples": int(cal_meta.n_calibration_samples),
                "n_calibration_timestamps": int(cal_meta.n_calibration_timestamps),
            }

        return {
            "horizon_steps": h,
            "horizon_minutes": h * 5,
            "prediction_target": "future_vm_avg_cpu_utilization_pct",
            "is_model_prediction": True,
            "is_measured_future_energy": False,
            "point_forecast_cpu_pct": clipped_point,
            "raw_point_forecast_cpu_pct": raw_point,
            "intervals": intervals,
            "model_info": {
                "selected_point_model_name": str(bundle.selected_point_model_name),
                "point_model_class": type(bundle.point_model).__name__,
                "artifact_path": bundle_meta.get("artifact_path", str(self.bundle_path_for_horizon(h))),
                "split_boundaries": {k: int(v) for k, v in bundle.split_boundaries.items()},
                "provenance": dict(bundle.metadata.get("provenance", {})),
            },
            "calibration_info": {
                "coverage_guarantee_note": (
                    "Split-conformal and CQR intervals use empirical quantiles from the held-out "
                    "chronological calibration split; finite-sample guarantees rely on exchangeability "
                    "and are not unconditional guarantees under workload regime shift."
                ),
                "calibrators": calibration_calibrators,
            },
            "feature_metadata": {
                "feature_count": len(bundle.feature_cols),
                "feature_names": list(bundle.feature_cols),
                "input_schema_validated": True,
            },
            "prediction_notice": (
                "Outputs are calibrated ML model predictions of future VM average CPU utilization (%), "
                "not measured future energy consumption or physical hardware telemetry."
            ),
        }

    def load_anomaly_detector(
        self,
        force_reload: bool = False,
        strict: bool = True,
    ) -> tuple[IsolationForestDetector, dict[str, Any]] | tuple[None, None]:
        """Fit/calibrate IsolationForestDetector strictly on non-test reference splits (cached)."""
        if (
            not force_reload
            and self._anomaly_detector is not None
            and self._anomaly_metadata is not None
        ):
            self.anomaly_cache_hits += 1
            return self._anomaly_detector, dict(self._anomaly_metadata)

        if self.use_shared_cache and not force_reload:
            with self._shared_cache_lock:
                cached = self._shared_anomaly_cache.get(self._anomaly_cache_key)
                if cached is not None:
                    self._anomaly_detector, self._anomaly_metadata = cached[0], dict(cached[1])
                    self._anomaly_error = None
                    self.anomaly_cache_hits += 1
                    return self._anomaly_detector, dict(self._anomaly_metadata)

        ref_path = self.anomaly_reference_path
        try:
            if not ref_path.exists():
                raise DatasetNotFoundError(
                    f"Phase 2 anomaly reference dataset not found at '{ref_path}'. "
                    "Refusing to fit anomaly detector on incoming API request data.",
                    details={"expected_path": str(ref_path)},
                )

            required_cols = ["vm_id", "timestamp", "step_index", *ANOMALY_FEATURE_COLS]
            try:
                ref_df = pd.read_parquet(ref_path, columns=required_cols)
            except Exception as exc:
                raise DatasetCorruptionError(
                    f"Failed to read Phase 2 anomaly reference parquet '{ref_path.name}': {exc}",
                    details={"path": str(ref_path), "error": str(exc)},
                ) from exc

            missing_cols = [c for c in required_cols if c not in ref_df.columns]
            if missing_cols or ref_df.empty:
                raise DatasetCorruptionError(
                    f"Anomaly reference dataset '{ref_path.name}' is empty or missing required columns.",
                    details={"missing_cols": missing_cols, "row_count": int(len(ref_df))},
                )

            try:
                boundaries = compute_expanded_10part_split_boundaries(
                    ref_df,
                    cohort_b_cutoff_step=DEFAULT_ANOMALY_COHORT_B_CUTOFF_STEP,
                    purge_gap_steps=DEFAULT_ANOMALY_PURGE_GAP_STEPS,
                    time_col="step_index",
                )
                split_labels = label_split_column(ref_df, boundaries, time_col="step_index")
                train_df = ref_df[split_labels == "train"].copy()
                val_df = ref_df[split_labels == "val"].copy()
                pre_test_df = ref_df[ref_df["step_index"] <= boundaries.cal_step_max].copy()
                cal_eval_mask = (pre_test_df["step_index"] >= boundaries.cal_step_min).to_numpy()
                test_rows_excluded = int((split_labels == "test").sum())

                if pre_test_df.empty or not (
                    int(pre_test_df["step_index"].max()) + boundaries.purge_gap_steps
                    < int(boundaries.test_step_min)
                ):
                    raise DatasetCorruptionError(
                        "Chronological split boundary leakage detected in anomaly reference dataset."
                    )

                detector = IsolationForestDetector(
                    feature_cols=ANOMALY_FEATURE_COLS,
                    n_estimators=200,
                    random_seed=self.anomaly_random_seed,
                    n_jobs=1,
                )
                detector.fit(train_df, val_df=val_df)
                cal_params = detector.calibrate_threshold(
                    pre_test_df,
                    target_tail_rate=self.anomaly_tail_rate,
                    time_col="step_index",
                    eval_mask=cal_eval_mask,
                )
            except DatasetCorruptionError:
                raise
            except Exception as exc:
                raise DatasetCorruptionError(
                    f"Failed to initialize IsolationForestDetector from '{ref_path.name}': {exc}",
                    details={"path": str(ref_path), "error": str(exc)},
                ) from exc

            meta: dict[str, Any] = {
                "detector_name": detector.detector_name,
                "detector_class": type(detector).__name__,
                "reference_dataset_path": str(ref_path),
                "reference_total_rows": int(len(ref_df)),
                "train_rows_used": int(len(train_df)),
                "val_rows_used": int(len(val_df)),
                "cal_rows_used": int(cal_params.n_cal_rows),
                "test_rows_excluded": test_rows_excluded,
                "test_split_used_for_fitting_or_calibration": False,
                "fitted_on_request_data": False,
                "split_boundaries": boundaries.to_dict(),
                "selected_params": dict(detector.selected_params_),
                "calibration_params": {
                    **cal_params.to_dict(),
                    "threshold": _finite_or_none(cal_params.threshold),
                    "is_infinite_threshold_fallback": bool(math.isinf(cal_params.threshold)),
                },
                "feature_cols": list(detector.feature_cols),
                "architecture_limitation": (
                    "Single-vector API scoring connects IsolationForestDetector over the 17 Phase 2 "
                    "backward-looking features. RollingMADDetector and ForecastResidualDetector require "
                    "contiguous multi-step per-VM histories and are not executed on isolated request vectors."
                ),
            }

            self._anomaly_detector = detector
            self._anomaly_metadata = meta
            self._anomaly_error = None
            self.anomaly_fits_performed += 1

            if self.use_shared_cache:
                with self._shared_cache_lock:
                    self._shared_anomaly_cache[self._anomaly_cache_key] = (detector, dict(meta))

            logger.info(
                "Initialized Phase 2 %s from %s (train=%d, val=%d, cal=%d, excluded_test=%d, threshold=%s)",
                detector.detector_name,
                ref_path.name,
                len(train_df),
                len(val_df),
                cal_params.n_cal_rows,
                test_rows_excluded,
                cal_params.threshold,
            )
            return detector, dict(meta)
        except Exception as exc:
            self._anomaly_detector = None
            self._anomaly_metadata = None
            self._anomaly_error = str(exc)
            if strict:
                raise
            return None, None

    def ensure_anomaly_detector(self) -> tuple[IsolationForestDetector, dict[str, Any]]:
        """Return fitted/calibrated IsolationForestDetector, initializing lazily if needed."""
        det, meta = self.load_anomaly_detector(strict=True)
        assert det is not None and meta is not None
        return det, meta

    def detect_anomaly(
        self,
        features: Mapping[str, Any],
        vm_id: str | None = None,
        timestamp: int | None = None,
        step_index: int | None = None,
    ) -> dict[str, Any]:
        """Score a single validated Phase 2 feature vector using the reference-fitted detector."""
        feat_df = self._validate_and_order_features(features)
        detector, det_meta = self.ensure_anomaly_detector()
        cal_params = detector.calibration_params_
        assert cal_params is not None

        raw_scores, signed_dev, directions = detector.compute_raw_scores(feat_df)
        raw_score = float(raw_scores[0])
        sufficient_history = bool(np.isfinite(raw_score))
        tau = float(cal_params.threshold)
        is_inf_threshold = bool(math.isinf(tau))
        severity = float(compute_severity_from_scores(raw_scores, cal_params)[0])
        is_anomaly = bool(sufficient_history and raw_score > tau)

        if not sufficient_history:
            final_dir = "insufficient_history"
        elif not is_anomaly:
            final_dir = "normal"
        else:
            final_dir = str(directions[0])

        sdev = float(signed_dev[0]) if np.isfinite(signed_dev[0]) else None

        return {
            "anomaly_score": _finite_or_none(raw_score),
            "anomaly_severity": severity,
            "threshold": _finite_or_none(tau),
            "is_infinite_threshold_fallback": is_inf_threshold,
            "is_anomaly": is_anomaly,
            "direction": final_dir,
            "signed_deviation": sdev,
            "sufficient_history": sufficient_history,
            "score_semantics": "isolation_forest_negated_score_samples",
            "is_probability": False,
            "score_explanation": (
                "anomaly_score is the negated sklearn IsolationForest score_samples depth score "
                "(-score_samples in (0, 1]; higher = more isolated/anomalous); anomaly_severity is a "
                "monotonic [0, 1] mapping calibrated against the finite-sample conformal quantile "
                "threshold. Neither anomaly_score nor anomaly_severity is a probability."
            ),
            "detector_info": det_meta,
            "feature_metadata": {
                "feature_count": len(detector.feature_cols),
                "feature_names": list(detector.feature_cols),
                "input_schema_validated": True,
            },
            "request_context": {
                "vm_id": vm_id,
                "timestamp": timestamp,
                "step_index": step_index,
            },
        }

    def get_api_status(self) -> dict[str, Any]:
        """Return combined Phase 2 forecasting & anomaly artifact readiness for /api/v1/phase2/status."""
        base_status = self.get_model_status()
        forecasting_ready = bool(base_status["models_ready"])
        anomaly_ref_exists = bool(self.anomaly_reference_path.exists())

        if self._anomaly_detector is None and self.use_shared_cache:
            with self._shared_cache_lock:
                cached = self._shared_anomaly_cache.get(self._anomaly_cache_key)
                if cached is not None:
                    self._anomaly_detector, self._anomaly_metadata = cached[0], dict(cached[1])

        anomaly_fitted = bool(
            self._anomaly_detector is not None and getattr(self._anomaly_detector, "is_fitted_", False)
        )
        anomaly_err = self._anomaly_error
        if not anomaly_ref_exists and anomaly_err is None:
            anomaly_err = (
                f"Phase 2 anomaly reference dataset not found at '{self.anomaly_reference_path}'."
            )

        overall_ready = forecasting_ready and anomaly_ref_exists and anomaly_err is None

        from backend.app.services.phase2_operations import SUPPORTED_OPTIMIZER_METHODS

        return {
            "status": "ready" if overall_ready else "unavailable",
            "service": base_status["service"],
            "models_ready": overall_ready,
            "forecasting_ready": forecasting_ready,
            "anomaly_reference_available": anomaly_ref_exists,
            "anomaly_detector_fitted": anomaly_fitted,
            "silent_phase1_fallback_disabled": True,
            "supported_horizons": list(self.expected_horizons),
            "supported_optimizers": list(SUPPORTED_OPTIMIZER_METHODS),
            "available_horizons": list(base_status["available_horizons"]),
            "unavailable_horizons": list(base_status["unavailable_horizons"]),
            "expected_feature_count": base_status["expected_feature_count"],
            "expected_feature_cols": list(base_status["expected_feature_cols"]),
            "models_dir": base_status["models_dir"],
            "anomaly_reference_path": str(self.anomaly_reference_path),
            "bundles": dict(base_status["bundles"]),
            "anomaly_detector_metadata": (
                dict(self._anomaly_metadata) if self._anomaly_metadata is not None else None
            ),
            "errors": dict(base_status["errors"]),
            "anomaly_error": anomaly_err,
        }

    def get_server_migration_history(self, cluster_context: tuple) -> dict[str, int]:
        """Return a copy of process-local successful-migration history."""
        with self._migration_history_lock:
            return dict(self._migration_history.get(cluster_context, {}))

    def reserve_migrations(
        self,
        cluster_context: tuple,
        vm_ids: list[str],
        step_index: int,
        cooldown_steps: int,
        emergency_vm_ids: set[str] | None = None,
        simulation_history: dict[str, int] | None = None,
    ) -> tuple[dict[str, str], dict[str, str]]:
        """Atomically reserve each unique VM before migration execution."""
        emergency_vm_ids = emergency_vm_ids or set()
        acquired: dict[str, str] = {}
        rejected: dict[str, str] = {}

        with self._migration_history_lock:
            history = dict(self._migration_history.get(cluster_context, {}))
            if simulation_history:
                for vm_id, migrated_step in simulation_history.items():
                    history[vm_id] = max(history.get(vm_id, -999), int(migrated_step))

            for vm_id in sorted(set(vm_ids)):
                reservation_key = (cluster_context, vm_id)
                if reservation_key in self._migration_reservations:
                    rejected[vm_id] = "reservation_active"
                    continue
                last_step = history.get(vm_id)
                if (
                    vm_id not in emergency_vm_ids
                    and cooldown_steps > 0
                    and last_step is not None
                    and (int(step_index) - int(last_step)) <= cooldown_steps
                ):
                    rejected[vm_id] = "cooldown_active"
                    continue
                token = secrets.token_urlsafe(32)
                self._migration_reservations[reservation_key] = (
                    token,
                    int(step_index),
                )
                acquired[vm_id] = token

        return acquired, rejected

    def commit_successful_migrations(
        self,
        cluster_context: tuple,
        step_index: int,
        executed_vm_ids: list[str],
        reservation_tokens: dict[str, str],
    ) -> None:
        """Atomically release reservations and record only confirmed successful migrations."""
        unique_vm_ids = sorted(set(str(vm_id) for vm_id in executed_vm_ids))
        with self._migration_history_lock:
            committed_vm_ids: set[str] = set()
            for vm_id in unique_vm_ids:
                reservation_key = (cluster_context, vm_id)
                reservation = self._migration_reservations.get(reservation_key)
                token = reservation_tokens.get(vm_id)
                if reservation is None or token is None or reservation[0] != token:
                    continue
                self._migration_reservations.pop(reservation_key, None)
                committed_vm_ids.add(vm_id)

            history = self._migration_history.setdefault(cluster_context, {})
            for vm_id in committed_vm_ids:
                history[vm_id] = int(step_index)

            verified_steps = self._sla_migration_events.setdefault(cluster_context, {})
            verified_steps.setdefault(int(step_index), set()).update(committed_vm_ids)

    def release_migration_reservations(
        self,
        cluster_context: tuple,
        reservation_tokens: dict[str, str],
    ) -> None:
        """Release reservations after rejection, failure, or exception."""
        with self._migration_history_lock:
            for vm_id, token in reservation_tokens.items():
                reservation_key = (cluster_context, str(vm_id))
                reservation = self._migration_reservations.get(reservation_key)
                if reservation is not None and reservation[0] == token:
                    self._migration_reservations.pop(reservation_key, None)

    def record_successful_migrations(
        self,
        cluster_context: tuple,
        step_index: int,
        executed_vm_ids: list[str],
        reservation_tokens: dict[str, str],
    ) -> None:
        """Record only successful migrations for cooldown and SLA provenance."""
        self.commit_successful_migrations(
            cluster_context,
            step_index,
            executed_vm_ids,
            reservation_tokens,
        )

    def verify_sla_migration_claim(
        self,
        cluster_context: tuple,
        step_index: int,
        migrated_vm_ids: list[str],
    ) -> None:
        """Require standalone SLA claims to match recorded successful migration events."""
        if not migrated_vm_ids:
            return
        with self._migration_history_lock:
            verified = set(
                self._sla_migration_events.get(cluster_context, {}).get(int(step_index), set())
            )
        unverified = sorted(set(migrated_vm_ids) - verified)
        if unverified:
            from backend.app.core.exceptions import ConfigurationError

            raise ConfigurationError(
                "SLA migrated_vm_ids contains migration claims not verified by successful "
                f"server migration events: {unverified}.",
                details={"step_index": step_index, "unverified_vm_ids": unverified},
            )

    def clear_migration_state(self) -> None:
        """Clear process-local migration and SLA provenance state."""
        with self._migration_history_lock:
            self._migration_history.clear()
            self._sla_migration_events.clear()
            self._migration_reservations.clear()

    def run_optimization(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run Phase 2 optimization over existing Task 8-10 algorithms and Task 9 safety guards."""
        from backend.app.services.phase2_operations import run_phase2_optimization

        return run_phase2_optimization(service=self, payload=payload)

    def execute_safe_migration(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Execute proposed VM migrations & host lifecycle transitions through Task 9 safety guards."""
        from backend.app.services.phase2_operations import execute_phase2_safe_migration

        return execute_phase2_safe_migration(service=self, payload=payload)

    def evaluate_sla_metrics(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Evaluate realized host/VM workload steps through Task 10A.2 SLAMetricsTracker."""
        from backend.app.services.phase2_operations import evaluate_phase2_sla_metrics

        return evaluate_phase2_sla_metrics(service=self, payload=payload)


_DEFAULT_SERVICE_LOCK = threading.Lock()
_DEFAULT_PHASE2_SERVICE: Phase2Service | None = None


def get_phase2_service() -> Phase2Service:
    """Return cached singleton Phase2Service instance using project default settings."""
    global _DEFAULT_PHASE2_SERVICE
    with _DEFAULT_SERVICE_LOCK:
        if _DEFAULT_PHASE2_SERVICE is None:
            _DEFAULT_PHASE2_SERVICE = Phase2Service(auto_load=True, strict=True)
        return _DEFAULT_PHASE2_SERVICE


def get_phase2_status_service() -> Phase2Service:
    """Return Phase2Service without raising on missing/corrupt artifacts for /phase2/status."""
    with _DEFAULT_SERVICE_LOCK:
        if _DEFAULT_PHASE2_SERVICE is not None:
            return _DEFAULT_PHASE2_SERVICE
    return Phase2Service(auto_load=True, strict=False)


def clear_phase2_service_cache() -> None:
    """Reset singleton Phase2Service and shared bundle cache (for tests)."""
    global _DEFAULT_PHASE2_SERVICE
    with _DEFAULT_SERVICE_LOCK:
        _DEFAULT_PHASE2_SERVICE = None
    Phase2Service.clear_shared_cache()
