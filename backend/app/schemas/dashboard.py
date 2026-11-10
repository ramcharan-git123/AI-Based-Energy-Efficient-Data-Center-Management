"""Pydantic Schemas for Dashboard API Endpoints.

Defines validated response models for overview metrics, forecasting evaluations,
energy profiles, comparative optimization benchmarks, simulation state, and datasets.
"""

from typing import Any

from pydantic import BaseModel, Field


class DashboardSummaryResponse(BaseModel):
    """Executive Summary KPI card metrics."""

    simulated_energy_kwh: float = Field(..., description="Proposed optimizer total energy in kWh")
    baseline_energy_kwh: float = Field(..., description="Static allocation baseline energy in kWh")
    energy_reduction_pct: float = Field(..., description="Percentage energy reduction vs static")
    active_hosts_mean: float = Field(..., description="Average active physical hosts running")
    active_hosts_peak: int = Field(..., description="Peak active physical hosts running")
    total_hosts: int = Field(..., description="Total cluster server capacity")
    sla_violation_count: int = Field(..., description="Host oversubscription violation count")
    sla_violation_magnitude: float = Field(..., description="Cumulative SLA violation magnitude")
    migration_count: int = Field(..., description="Total VM migrations executed")
    transition_count: int = Field(..., description="Total server power transitions executed")
    forecasting_model: str = Field(..., description="Primary forecasting model architecture")
    forecasting_horizons_minutes: list[int] = Field(..., description="Evaluation horizons in minutes")
    cluster_hardware: str = Field(..., description="Reference server hardware profile")
    simulated_duration_hours: float = Field(..., description="Total simulated duration in hours")
    total_steps: int = Field(..., description="Total discrete simulation steps")
    simulation_status: str = Field(default="Completed", description="Current simulation engine status")
    disclaimer: str = Field(
        default="Simulated estimates based on Azure workload traces and SPECpower benchmark profiles, not real physical data-center measurements.",
        description="Scientific integrity disclaimer",
    )


class ModelRegressionMetrics(BaseModel):
    mae: float
    rmse: float
    r2: float
    smape: float
    smoothed_mape: float
    mae_reduction_pct: float | None = None
    rmse_reduction_pct: float | None = None


class QuantileUncertaintyMetrics(BaseModel):
    picp_coverage_pct: float
    mpiw_width: float
    mean_pinball_loss: float
    pinball_loss_p10: float
    pinball_loss_p50: float
    pinball_loss_p90: float


class HorizonForecastingResult(BaseModel):
    horizon_steps: int
    lead_time_minutes: int
    split_sizes: dict[str, int]
    models: dict[str, Any]
    quantile_uncertainty: QuantileUncertaintyMetrics | None = None


class ForecastingTimeSeriesPoint(BaseModel):
    step_index: int
    y_true: float
    persistence: float
    linear_regression: float | None = None
    xgboost: float | None = None
    quantile_p50: float | None = None
    quantile_p10: float | None = None
    quantile_p90: float | None = None


class ForecastingResponse(BaseModel):
    metadata: dict[str, Any]
    horizons: dict[str, HorizonForecastingResult]
    sample_trace: list[ForecastingTimeSeriesPoint]
    selected_vm_id: str


class SPECpowerLoadPoint(BaseModel):
    load_pct: int
    watts: float
    ssj_ops: float
    ops_per_watt: float


class EnergyProfileResponse(BaseModel):
    hardware_system: str
    active_idle_watts: float
    max_watts: float
    standby_watts: float
    load_curve: list[SPECpowerLoadPoint]
    energy_breakdowns: dict[str, dict[str, float]]
    timeline: dict[str, list[float]]
    timeline_steps: list[int]


class AlgorithmComparisonItem(BaseModel):
    algorithm_name: str
    total_energy_kwh: float
    energy_reduction_pct: float
    sla_violation_count: int
    sla_violation_magnitude: float
    active_hosts_mean: float
    active_hosts_peak: int
    mean_cpu_utilization: float
    peak_cpu_utilization: float
    migration_count: int
    transition_count: int
    mean_execution_time_ms: float
    total_execution_time_ms: float
    scalarized_fitness: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class OptimizationResponse(BaseModel):
    metadata: dict[str, Any]
    algorithms: dict[str, AlgorithmComparisonItem]
    weights: dict[str, float]
    step_timeseries: dict[str, Any]
    pareto_points: list[dict[str, Any]]


class HostStateItem(BaseModel):
    host_id: str
    cpu_capacity: float
    memory_capacity: float
    current_cpu_utilization: float
    current_memory_utilization: float
    state: str
    vm_count: int
    vm_ids: list[str]
    instantaneous_power_watts: float


class VMStateItem(BaseModel):
    vm_id: str
    requested_cpu: float
    requested_memory: float
    current_cpu_utilization: float
    assigned_host_id: str | None


class SimulationStateResponse(BaseModel):
    step_index: int
    sim_time_seconds: int
    total_hosts: int
    active_hosts: int
    standby_hosts: int
    total_vms: int
    mean_cpu_utilization: float
    mean_memory_utilization: float
    total_power_watts: float
    cumulative_energy_kwh: float
    oversubscribed_hosts: int
    hosts: list[HostStateItem]
    vms: list[VMStateItem]
    recent_events: list[dict[str, Any]]


class DatasetTrackInfo(BaseModel):
    name: str
    source_file: str
    total_records: int
    extracted_features_count: int
    validation_status: str
    description: str
    primary_usage: str
    leakage_safeguards: str


class DatasetMetadataResponse(BaseModel):
    tracks: list[DatasetTrackInfo]
    dataset_separation_notice: str
    disclaimer: str
