"""Pydantic v2 Schemas for Phase 2 Forecasting, Conformal Intervals, and Anomaly APIs."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SUPPORTED_PHASE2_HORIZONS: tuple[int, ...] = (1, 3, 6)


class Phase2FeatureVector(BaseModel):
    """Exact 17-feature leakage-safe Phase 2 input vector (`PHASE2_FEATURE_COLS`)."""

    model_config = ConfigDict(extra="forbid")

    avg_cpu: float = Field(..., ge=0.0, le=100.0)
    min_cpu: float = Field(..., ge=0.0, le=100.0)
    max_cpu: float = Field(..., ge=0.0, le=100.0)
    avg_cpu_lag_1: float = Field(..., ge=0.0, le=100.0)
    avg_cpu_lag_2: float = Field(..., ge=0.0, le=100.0)
    avg_cpu_lag_3: float = Field(..., ge=0.0, le=100.0)
    avg_cpu_roll_min_3: float = Field(..., ge=0.0, le=100.0)
    avg_cpu_roll_max_3: float = Field(..., ge=0.0, le=100.0)
    avg_cpu_roll_mean_3: float = Field(..., ge=0.0, le=100.0)
    avg_cpu_roll_std_3: float = Field(..., ge=0.0, le=100.0)
    avg_cpu_roll_min_6: float = Field(..., ge=0.0, le=100.0)
    avg_cpu_roll_max_6: float = Field(..., ge=0.0, le=100.0)
    avg_cpu_roll_mean_6: float = Field(..., ge=0.0, le=100.0)
    avg_cpu_roll_std_6: float = Field(..., ge=0.0, le=100.0)
    cpu_delta_1: float = Field(..., ge=-100.0, le=100.0)
    cpu_spread: float = Field(..., ge=0.0, le=100.0)
    peak_to_avg_ratio: float = Field(..., ge=0.0, le=1000000.0)

    @field_validator("*", mode="before")
    @classmethod
    def _reject_bool_values(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Boolean values are not valid numeric Phase 2 CPU features.")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("Feature values must be finite real numbers (NaN/Inf rejected).")
        return value

    @field_validator("*", mode="after")
    @classmethod
    def _require_finite_float(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Feature values must be finite real numbers (NaN/Inf rejected).")
        return value

    @model_validator(mode="after")
    def _validate_interval_ordering(self) -> Phase2FeatureVector:
        if self.min_cpu > self.max_cpu:
            raise ValueError("min_cpu cannot exceed max_cpu.")
        if self.avg_cpu_roll_min_3 > self.avg_cpu_roll_max_3:
            raise ValueError("avg_cpu_roll_min_3 cannot exceed avg_cpu_roll_max_3.")
        if self.avg_cpu_roll_min_6 > self.avg_cpu_roll_max_6:
            raise ValueError("avg_cpu_roll_min_6 cannot exceed avg_cpu_roll_max_6.")
        return self


class Phase2ForecastRequest(BaseModel):
    """Request payload for Phase 2 multi-horizon calibrated CPU forecasting."""

    model_config = ConfigDict(extra="forbid")

    horizon_steps: int = Field(
        default=1,
        description="Forecast horizon in 5-minute steps (supported: 1, 3, 6).",
    )
    features: Phase2FeatureVector

    @field_validator("horizon_steps", mode="before")
    @classmethod
    def _reject_bool_horizon(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("horizon_steps must be an integer (1, 3, or 6), not boolean.")
        return value

    @field_validator("horizon_steps", mode="after")
    @classmethod
    def _validate_supported_horizon(cls, value: int) -> int:
        if value not in SUPPORTED_PHASE2_HORIZONS:
            raise ValueError(
                f"Unsupported Phase 2 horizon_steps={value}; supported horizons are {list(SUPPORTED_PHASE2_HORIZONS)}."
            )
        return value


class CalibratedIntervalSchema(BaseModel):
    """Single conformal prediction interval entry (Split Conformal or CQR)."""

    method: str
    nominal_coverage: float
    point_cpu_pct: float
    lower_cpu_pct: float
    upper_cpu_pct: float
    width_cpu_pct: float
    q_hat: float | None = None
    is_infinite_conformal_fallback: bool
    n_calibration_samples: int
    n_calibration_timestamps: int
    raw_lower_cpu_pct: float | None = None
    raw_upper_cpu_pct: float | None = None


class Phase2ForecastResponse(BaseModel):
    """Response payload containing calibrated Phase 2 CPU workload predictions and metadata."""

    horizon_steps: int
    horizon_minutes: int
    prediction_target: str
    is_model_prediction: bool
    is_measured_future_energy: bool
    point_forecast_cpu_pct: float
    raw_point_forecast_cpu_pct: float
    intervals: dict[str, CalibratedIntervalSchema]
    model_info: dict[str, Any]
    calibration_info: dict[str, Any]
    feature_metadata: dict[str, Any]
    prediction_notice: str


class Phase2AnomalyRequest(BaseModel):
    """Request payload for Phase 2 reference-fitted Isolation Forest anomaly scoring."""

    model_config = ConfigDict(extra="forbid")

    features: Phase2FeatureVector
    vm_id: str | None = Field(default=None, min_length=1, max_length=128)
    timestamp: int | None = Field(default=None, ge=0)
    step_index: int | None = Field(default=None, ge=0)


class Phase2AnomalyResponse(BaseModel):
    """Response payload for Phase 2 anomaly scoring with explicit non-probability semantics."""

    anomaly_score: float | None
    anomaly_severity: float
    threshold: float | None
    is_infinite_threshold_fallback: bool
    is_anomaly: bool
    direction: str
    signed_deviation: float | None
    sufficient_history: bool
    score_semantics: str
    is_probability: bool
    score_explanation: str
    detector_info: dict[str, Any]
    feature_metadata: dict[str, Any]
    request_context: dict[str, Any]


class Phase2StatusResponse(BaseModel):
    """Phase 2 artifact readiness, supported horizons, and calibration/detector status."""

    status: Literal["ready", "unavailable"]
    service: str
    models_ready: bool
    forecasting_ready: bool
    anomaly_reference_available: bool
    anomaly_detector_fitted: bool
    silent_phase1_fallback_disabled: bool
    supported_horizons: list[int]
    supported_optimizers: list[str] = Field(default_factory=list)
    available_horizons: list[int]
    unavailable_horizons: list[int]
    expected_feature_count: int
    expected_feature_cols: list[str]
    models_dir: str
    anomaly_reference_path: str
    bundles: dict[str, Any]
    anomaly_detector_metadata: dict[str, Any] | None = None
    errors: dict[str, str]
    anomaly_error: str | None = None


def _reject_bool_or_nonfinite(value: Any, name: str = "value") -> Any:
    if isinstance(value, bool):
        raise ValueError(f"Boolean is not valid for numeric field '{name}'.")
    if isinstance(value, (int, float)) and not math.isfinite(float(value)):
        raise ValueError(f"Field '{name}' must be finite (NaN/Inf rejected).")
    return value


class Phase2HostSpec(BaseModel):
    """Host hardware configuration and discrete power state for Phase 2 cluster requests."""

    model_config = ConfigDict(extra="forbid")

    host_id: str = Field(..., min_length=1, max_length=64)
    cpu_capacity_cores: float = Field(default=56.0, gt=0.0, le=512.0)
    ram_capacity_gb: float = Field(default=192.0, gt=0.0, le=8192.0)
    state: Literal["ACTIVE", "STARTING", "LOW_POWER", "STANDBY", "OFF"] = "ACTIVE"
    cpu_overcommit_ratio: float = Field(default=1.5, ge=1.0, le=8.0)
    hardware_profile: Literal["dell_r640", "supermicro_tr4", "dell_r760"] = "dell_r640"
    assumed_standby_watts: float = Field(default=9.5, ge=0.0, le=500.0)
    assumed_low_power_watts: float = Field(default=12.0, ge=0.0, le=500.0)

    @field_validator(
        "cpu_capacity_cores",
        "ram_capacity_gb",
        "cpu_overcommit_ratio",
        "assumed_standby_watts",
        "assumed_low_power_watts",
        mode="before",
    )
    @classmethod
    def _validate_numeric(cls, value: Any) -> Any:
        return _reject_bool_or_nonfinite(value, "host_spec")


class Phase2ClusterConfig(BaseModel):
    """Homogeneous cluster configuration used when explicit hosts list is omitted."""

    model_config = ConfigDict(extra="forbid")

    num_hosts: int = Field(default=4, ge=1, le=200)
    cpu_cores_per_host: float = Field(default=56.0, gt=0.0, le=512.0)
    ram_gb_per_host: float = Field(default=192.0, gt=0.0, le=8192.0)
    cpu_overcommit_ratio: float = Field(default=1.5, ge=1.0, le=8.0)
    hardware_profile: Literal["dell_r640", "supermicro_tr4", "dell_r760"] = "dell_r640"
    assumed_standby_watts: float = Field(default=9.5, ge=0.0, le=500.0)
    assumed_low_power_watts: float = Field(default=12.0, ge=0.0, le=500.0)

    @field_validator(
        "num_hosts",
        "cpu_cores_per_host",
        "ram_gb_per_host",
        "cpu_overcommit_ratio",
        "assumed_standby_watts",
        "assumed_low_power_watts",
        mode="before",
    )
    @classmethod
    def _validate_numeric(cls, value: Any) -> Any:
        return _reject_bool_or_nonfinite(value, "cluster_config")


class Phase2VMForecastOverride(BaseModel):
    """Caller-supplied forecast & anomaly signal entry in % CPU utilization units."""

    model_config = ConfigDict(extra="forbid")

    predicted_cpu_pct: float = Field(..., ge=0.0, le=100.0)
    lower_bound_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    upper_bound_pct: float = Field(..., ge=0.0, le=100.0)
    anomaly_severity: float = Field(default=0.0, ge=0.0, le=1.0)
    anomaly_flag: bool = False
    anomaly_direction: Literal[
        "normal", "surge", "drop", "insufficient_history", "multivariate"
    ] = "normal"

    @field_validator(
        "predicted_cpu_pct",
        "lower_bound_pct",
        "upper_bound_pct",
        "anomaly_severity",
        mode="before",
    )
    @classmethod
    def _validate_numeric(cls, value: Any) -> Any:
        if value is None:
            return value
        return _reject_bool_or_nonfinite(value, "forecast_signal")

    @model_validator(mode="after")
    def _validate_bounds(self) -> Phase2VMForecastOverride:
        if self.lower_bound_pct is not None and self.lower_bound_pct > self.upper_bound_pct:
            raise ValueError("lower_bound_pct cannot exceed upper_bound_pct.")
        return self


class Phase2VMInput(BaseModel):
    """VM workload & capacity specification for Phase 2 optimization and migration."""

    model_config = ConfigDict(extra="forbid")

    vm_id: str = Field(..., min_length=1, max_length=128)
    requested_cpu: float = Field(..., gt=0.0, le=512.0)
    requested_memory: float = Field(..., gt=0.0, le=8192.0)
    current_cpu_utilization: float = Field(default=0.25, ge=0.0, le=1.0)
    current_memory_utilization: float = Field(default=1.0, ge=0.0, le=1.0)
    assigned_host_id: str | None = Field(default=None, min_length=1, max_length=64)
    features: Phase2FeatureVector | None = None
    forecast_signal: Phase2VMForecastOverride | None = None

    @field_validator(
        "requested_cpu",
        "requested_memory",
        "current_cpu_utilization",
        "current_memory_utilization",
        mode="before",
    )
    @classmethod
    def _validate_numeric(cls, value: Any) -> Any:
        return _reject_bool_or_nonfinite(value, "vm_input")


class Phase2OptimizeRequest(BaseModel):
    """Request payload for Phase 2 consolidation optimization."""

    model_config = ConfigDict(extra="forbid")

    method: Literal[
        "static",
        "ffd",
        "bfd",
        "threshold",
        "iqr_mmt",
        "mad_mmt",
        "lr_mmt",
        "predictive",
        "proposed",
        "uncertainty_anomaly",
    ] = "proposed"
    step_index: int = Field(default=0, ge=0)
    time_step_seconds: int = Field(default=300, ge=60, le=3600)
    cluster: Phase2ClusterConfig = Field(default_factory=Phase2ClusterConfig)
    hosts: list[Phase2HostSpec] | None = Field(default=None, min_length=1, max_length=200)
    vms: list[Phase2VMInput] = Field(..., min_length=1, max_length=500)
    workload_steps: list[dict[str, float]] | None = Field(default=None, min_length=1, max_length=200)
    use_live_phase2_signals: bool = True
    cpu_safety_margin: float = Field(default=0.85, gt=0.0, le=1.0)
    upper_threshold: float = Field(default=0.80, gt=0.0, le=1.0)
    lower_threshold: float = Field(default=0.20, ge=0.0, lt=1.0)
    safety_parameter: float | None = Field(default=None, gt=0.0, le=10.0)
    interval_strategy: Literal["split_conformal", "cqr", "hybrid_anomaly_cqr"] = (
        "hybrid_anomaly_cqr"
    )
    predictive_upper_bound_mode: Literal["uncalibrated_heuristic", "calibrated_upper"] = (
        "calibrated_upper"
    )
    idle_target_state: Literal["STANDBY", "LOW_POWER", "OFF"] = "STANDBY"

    @field_validator("step_index", "time_step_seconds", mode="before")
    @classmethod
    def _reject_bool_ints(cls, value: Any) -> Any:
        return _reject_bool_or_nonfinite(value, "step_config")

    @field_validator("cpu_safety_margin", "upper_threshold", "lower_threshold", "safety_parameter", mode="before")
    @classmethod
    def _reject_bad_floats(cls, value: Any) -> Any:
        if value is None:
            return value
        return _reject_bool_or_nonfinite(value, "threshold_param")

    @field_validator("workload_steps", mode="after")
    @classmethod
    def _validate_workload_steps(cls, steps: list[dict[str, float]] | None) -> list[dict[str, float]] | None:
        if steps is None:
            return None
        for idx, step_map in enumerate(steps):
            for vid, util in step_map.items():
                if isinstance(util, bool) or not math.isfinite(float(util)) or not (0.0 <= float(util) <= 1.0):
                    raise ValueError(
                        f"workload_steps[{idx}]['{vid}'] must be a finite utilization ratio in [0.0, 1.0]."
                    )
        return steps

    @model_validator(mode="after")
    def _validate_threshold_order(self) -> Phase2OptimizeRequest:
        if self.lower_threshold >= self.upper_threshold:
            raise ValueError("lower_threshold must be strictly less than upper_threshold.")
        return self


class Phase2OptimizeResponse(BaseModel):
    """Response payload for Phase 2 optimization and modeled energy estimates."""

    method: str
    optimizer_name: str
    simulation_only: bool
    physical_servers_modified: bool
    is_modeled_estimate: bool
    is_measured_energy: bool
    feasibility_summary: dict[str, Any]
    recommendations: dict[str, Any]
    cluster_state: dict[str, Any]
    metrics: dict[str, Any]
    sla_metrics: dict[str, Any] | None = None
    forecast_and_anomaly_context: dict[str, Any]
    disclaimers: dict[str, str]


class Phase2MigrationActionInput(BaseModel):
    """Single proposed VM migration evaluated through Task 9 safety checks."""

    model_config = ConfigDict(extra="forbid")

    vm_id: str = Field(..., min_length=1, max_length=128)
    source_host_id: str = Field(..., min_length=1, max_length=64)
    target_host_id: str = Field(..., min_length=1, max_length=64)
    reason: str = Field(default="consolidation", min_length=1, max_length=64)


class Phase2HostTransitionInput(BaseModel):
    """Single proposed host power-state transition evaluated through Task 9 lifecycle checks."""

    model_config = ConfigDict(extra="forbid")

    host_id: str = Field(..., min_length=1, max_length=64)
    target_state: Literal["ACTIVE", "STANDBY", "LOW_POWER", "OFF"]
    reason: str = Field(default="lifecycle_transition", min_length=1, max_length=64)


class Phase2MigrateRequest(BaseModel):
    """Request payload for Task 9 safe VM migration & host lifecycle execution."""

    model_config = ConfigDict(extra="forbid")

    step_index: int = Field(default=10, ge=0)
    time_step_seconds: int = Field(default=300, ge=60, le=3600)
    hosts: list[Phase2HostSpec] = Field(..., min_length=1, max_length=200)
    vms: list[Phase2VMInput] = Field(..., min_length=1, max_length=500)
    migrations: list[Phase2MigrationActionInput] = Field(default_factory=list)
    transitions: list[Phase2HostTransitionInput] = Field(default_factory=list)
    idle_target_state: Literal["STANDBY", "LOW_POWER", "OFF"] = "STANDBY"
    cpu_safety_margin: float = Field(default=0.85, gt=0.0, le=1.0)
    cooldown_steps: int = Field(default=2, ge=0, le=100)
    last_migrated_step: dict[str, int] = Field(
        default_factory=dict,
        description="Deprecated simulation-only hint; server-owned migration history is authoritative.",
    )
    safe_demands: dict[str, float] | None = Field(
        default=None,
        description="Deprecated simulation hint; server-derived VM demand is authoritative.",
    )
    invalid_forecast_vms: list[str] = Field(default_factory=list)

    @field_validator("step_index", "time_step_seconds", "cooldown_steps", "cpu_safety_margin", mode="before")
    @classmethod
    def _reject_bool_scalars(cls, value: Any) -> Any:
        return _reject_bool_or_nonfinite(value, "migration_config")

    @field_validator("last_migrated_step", mode="before")
    @classmethod
    def _validate_last_migrated_step(cls, value: Any) -> Any:
        if value is None:
            return value
        if not isinstance(value, dict):
            raise ValueError("last_migrated_step must be a string-keyed object.")
        for vm_id, step in value.items():
            if not isinstance(vm_id, str) or not vm_id:
                raise ValueError("last_migrated_step VM IDs must be non-empty strings.")
            if isinstance(step, bool) or not isinstance(step, int):
                raise ValueError("last_migrated_step values must be integers.")
            if step < 0:
                raise ValueError("last_migrated_step values must be non-negative.")
        return value

    @field_validator("safe_demands", mode="before")
    @classmethod
    def _validate_safe_demand_hints(cls, value: Any) -> Any:
        if value is None:
            return value
        if not isinstance(value, dict):
            raise ValueError("safe_demands must be a string-keyed object.")
        for vm_id, demand in value.items():
            if not isinstance(vm_id, str) or not vm_id:
                raise ValueError("safe_demands VM IDs must be non-empty strings.")
            if isinstance(demand, bool) or not isinstance(demand, (int, float)):
                raise ValueError("safe_demands values must be finite numbers.")
            if not math.isfinite(float(demand)) or float(demand) < 0.0:
                raise ValueError("safe_demands values must be finite and non-negative.")
        return value


class Phase2MigrateResponse(BaseModel):
    """Response payload reporting executed/rejected migrations, lifecycle events, and invariants."""

    simulation_only: bool
    physical_servers_modified: bool
    execution_notice: str
    step_index: int
    safety_mechanisms_enforced: list[str]
    migration_statistics: dict[str, Any]
    lifecycle_statistics: dict[str, Any]
    migration_events: list[dict[str, Any]]
    lifecycle_events: list[dict[str, Any]]
    energy_accounting: dict[str, Any]
    invariants: dict[str, Any]
    hosts: list[dict[str, Any]]
    vm_placements: list[dict[str, Any]]


class Phase2SLAVMStepInput(BaseModel):
    """Realized t+1 VM CPU demand state inside one SLA evaluation step."""

    model_config = ConfigDict(extra="forbid")

    vm_id: str = Field(..., min_length=1, max_length=128)
    host_id: str = Field(..., min_length=1, max_length=64)
    requested_cpu: float = Field(..., gt=0.0, le=512.0)
    requested_memory: float = Field(default=4.0, gt=0.0, le=8192.0)
    realized_cpu_utilization: float = Field(..., ge=0.0, le=1.0)

    @field_validator("requested_cpu", "requested_memory", "realized_cpu_utilization", mode="before")
    @classmethod
    def _validate_numeric(cls, value: Any) -> Any:
        return _reject_bool_or_nonfinite(value, "sla_vm")


class Phase2SLAStepInput(BaseModel):
    """One completed discrete step snapshot for SLAMetricsTracker evaluation."""

    model_config = ConfigDict(extra="forbid")

    step_index: int | None = Field(default=None, ge=0)
    hosts: list[Phase2HostSpec] = Field(..., min_length=1, max_length=200)
    vms: list[Phase2SLAVMStepInput] = Field(..., min_length=1, max_length=500)
    migrated_vm_ids: list[str] = Field(default_factory=list)
    host_anomaly_flags: dict[str, bool] = Field(default_factory=dict)


class Phase2SLARequest(BaseModel):
    """Request payload for Task 10A.2 SLAMetricsTracker evaluation."""

    model_config = ConfigDict(extra="forbid")

    steps: list[Phase2SLAStepInput] = Field(..., min_length=1, max_length=500)
    total_energy_kwh: float = Field(..., ge=0.0)
    beta_mig: float = Field(default=0.10, ge=0.0, le=1.0)
    migration_duration_sec: float = Field(default=30.0, gt=0.0)
    time_step_seconds: float = Field(default=300.0, gt=0.0)
    beta_mig_sensitivity_grid: list[float] = Field(default_factory=lambda: [0.05, 0.10, 0.15])
    hypothetical: bool = Field(
        default=False,
        description="Explicitly allow hypothetical migration claims for simulation-only SLA studies.",
    )

    @field_validator(
        "total_energy_kwh",
        "beta_mig",
        "migration_duration_sec",
        "time_step_seconds",
        mode="before",
    )
    @classmethod
    def _validate_numeric(cls, value: Any) -> Any:
        return _reject_bool_or_nonfinite(value, "sla_param")

    @model_validator(mode="after")
    def _validate_pdm_window(self) -> Phase2SLARequest:
        if self.migration_duration_sec > self.time_step_seconds:
            raise ValueError("migration_duration_sec cannot exceed time_step_seconds.")
        for idx, b in enumerate(self.beta_mig_sensitivity_grid):
            if isinstance(b, bool) or not math.isfinite(float(b)) or not (0.0 <= float(b) <= 1.0):
                raise ValueError(f"beta_mig_sensitivity_grid[{idx}] must be in [0.0, 1.0].")
        return self


class Phase2SLAResponse(BaseModel):
    """Response payload clearly separating measured outcomes, derived metrics, and assumptions."""

    is_simulation_evaluation: bool
    formulation: str
    steps_recorded: int
    measured_simulation_outcomes: dict[str, Any]
    assumption_dependent_and_derived_metrics: dict[str, Any]
    assumptions: dict[str, Any]
    provenance: dict[str, Any]
