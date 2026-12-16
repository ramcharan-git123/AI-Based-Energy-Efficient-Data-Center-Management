"""Pydantic v2 Schemas for Unified AI-Based Server Consolidation API."""

from typing import Literal

from pydantic import BaseModel, Field


class SpecPowerProfileSchema(BaseModel):
    profile_id: str
    vendor: str
    system_name: str
    processor_name: str
    total_cores: int
    active_idle_watts: float
    max_watts: float
    load_watts: dict[str, float]
    is_default: bool = False


class ModelStatusSchema(BaseModel):
    models_ready: bool
    available_horizons: list[int]
    min_history_readings_required: int
    required_features_count: int


class ConsolidationMetadataResponse(BaseModel):
    specpower_profiles: list[SpecPowerProfileSchema]
    azure_2019_partitions: list[str]
    model_status: ModelStatusSchema
    defaults: dict[str, float | int | str | bool]


class AzurePreviewVM(BaseModel):
    vm_id: str
    raw_vm_id: str
    vcpu: float
    ram_gb: float
    readings_count: int
    latest_cpu_pct: float
    mean_cpu_pct: float
    peak_cpu_pct: float
    sample_history_tail: list[float]


class AzurePreviewResponse(BaseModel):
    partition_file: str
    vm_count: int
    min_steps_observed: int
    max_steps_observed: int
    shape_source: str
    vms: list[AzurePreviewVM]


class VMInputItem(BaseModel):
    vm_id: str = Field(..., min_length=1, max_length=64)
    vcpu: float = Field(..., gt=0.0, le=512.0)
    ram_gb: float = Field(..., gt=0.0, le=4096.0)
    current_cpu_pct: float = Field(default=25.0, ge=0.0, le=100.0)
    current_mem_pct: float = Field(default=50.0, ge=0.0, le=100.0)
    historical_cpu_pct: list[float] = Field(default_factory=list)


class ConsolidationRunRequest(BaseModel):
    num_servers: int = Field(default=8, ge=1, le=100)
    cpu_cores_per_server: float = Field(default=56.0, gt=0.0, le=512.0)
    ram_gb_per_server: float = Field(default=256.0, gt=0.0, le=8192.0)
    specpower_profile_id: str | None = None
    p_idle_watts: float | None = Field(default=None, ge=0.0, le=5000.0)
    p_max_watts: float | None = Field(default=None, ge=0.0, le=10000.0)

    workload_mode: Literal["manual", "azure_2019"] = "manual"
    vms: list[VMInputItem] = Field(default_factory=list)
    azure_partition_file: str | None = None
    azure_vm_count: int = Field(default=12, ge=1, le=60)

    horizon_steps: Literal[1, 3, 6] = 1
    simulation_steps: int = Field(default=12, ge=1, le=48)
    time_step_seconds: int = Field(default=300, ge=60, le=3600)

    max_cpu_utilization: float = Field(default=0.85, ge=0.1, le=1.0)
    max_memory_utilization: float = Field(default=0.90, ge=0.1, le=1.0)
    p90_safety_margin_pct: float = Field(default=10.0, ge=0.0, le=50.0)
    sla_max_violation_pct: float = Field(default=1.0, ge=0.0, le=100.0)
    allow_migration: bool = True
    max_migrations_per_step: int = Field(default=20, ge=0, le=200)
    shutdown_empty_servers: bool = True


class ConsolidationSummarySchema(BaseModel):
    total_servers: int
    required_active_servers: int
    peak_active_servers: int
    min_active_servers: int
    servers_switched_off: int
    servers_standby: int
    total_vms: int
    baseline_total_energy_kwh: float
    optimized_total_energy_kwh: float
    energy_saved_kwh: float
    energy_reduction_pct: float
    baseline_avg_power_watts: float
    optimized_avg_power_watts: float
    off_servers_power_watts: float
    baseline_sla_violations: int
    optimized_sla_violations: int
    sla_violation_rate_pct: float
    sla_within_limit: bool
    total_migrations: int
    total_state_transitions: int
    migration_energy_kwh: float
    transition_energy_kwh: float
    execution_time_ms: float
    simulation_steps: int
    simulation_duration_minutes: int


class PredictionDiagnosticSchema(BaseModel):
    ai_model_used: bool
    prediction_mode: str
    horizon_steps: int
    horizon_minutes: int
    model_names: list[str]
    missing_features: list[str]
    diagnostic_message: str
    comparison_strategy: str


class HardwareProfileOutputSchema(SpecPowerProfileSchema):
    is_custom_override: bool
    configured_cores_per_server: float
    configured_ram_gb_per_server: float


class ServerNodeResultSchema(BaseModel):
    host_id: str
    state: str
    vm_count: int
    allocated_vm_ids: list[str]
    cpu_capacity_cores: float
    cpu_allocated_vcpu: float
    cpu_used_cores: float
    cpu_utilization_pct: float
    ram_capacity_gb: float
    ram_used_gb: float
    ram_utilization_pct: float
    power_watts: float


class VMPlacementResultSchema(BaseModel):
    vm_id: str
    host_id: str
    host_state: str
    vcpu: float
    ram_gb: float
    actual_cpu_pct: float
    predicted_p50_pct: float
    predicted_p90_pct: float


class InitialVMPlacementSchema(BaseModel):
    vm_id: str
    host_id: str


class TimeSeriesPointSchema(BaseModel):
    step_index: int
    time_label: str
    actual_cpu_pct: float
    xgb_cpu_pct: float
    p10_cpu_pct: float
    p50_cpu_pct: float
    p90_cpu_pct: float
    baseline_power_watts: float
    optimized_power_watts: float
    baseline_cumulative_kwh: float
    optimized_cumulative_kwh: float
    active_servers: int
    off_servers: int
    optimized_step_energy_kwh: float
    optimized_running_energy_kwh: float
    optimized_migration_energy_kwh: float
    optimized_transition_energy_kwh: float
    mean_cpu_utilization_pct: float
    mean_ram_utilization_pct: float
    cpu_overload_host_count: int
    ram_overload_host_count: int


class ConsolidationRunResponse(BaseModel):
    summary: ConsolidationSummarySchema
    prediction: PredictionDiagnosticSchema
    hardware_profile: HardwareProfileOutputSchema
    initial_vm_placements: list[InitialVMPlacementSchema]
    servers: list[ServerNodeResultSchema]
    vm_placements: list[VMPlacementResultSchema]
    timeseries: list[TimeSeriesPointSchema]
    disclaimer: str
