"""Contracts for simulation-only Phase 1 versus Phase 2 comparison runs."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

from backend.app.schemas.consolidation import (
    ConsolidationRunRequest,
    ConsolidationRunResponse,
)
from backend.app.schemas.phase2 import Phase2OptimizeResponse


class ComparisonRunRequest(BaseModel):
    """A single Phase 1 form scenario and the Phase 2 method to compare against it."""

    model_config = ConfigDict(extra="forbid")

    scenario: ConsolidationRunRequest
    phase2_method: Literal["proposed"] = "proposed"


class ComparisonMethodMetrics(BaseModel):
    energy_kwh: float
    running_energy_kwh: float
    migration_energy_kwh: float
    transition_energy_kwh: float
    initial_host_count: int
    final_active_host_count: int
    peak_active_host_count: int
    mean_cpu_utilization_pct: float
    mean_ram_utilization_pct: float
    migration_count: int
    cpu_overload_host_steps: int
    ram_overload_host_steps: int
    cpu_overload_duration_seconds: int
    ram_overload_duration_seconds: int
    empty_hosts_final: int
    powered_down_hosts_final: int
    execution_time_ms: float


class ComparisonScenarioSummary(BaseModel):
    fingerprint: str
    workload_mode: str
    vm_count: int
    host_count: int
    evaluation_steps: int
    time_step_seconds: int
    duration_seconds: int
    workload_provenance: str
    assumptions: list[str]
    phase2_ai_signals_used: bool
    phase2_signal_note: str


class ComparisonMethodResult(BaseModel):
    status: Literal["completed", "failed"]
    result: ConsolidationRunResponse | Phase2OptimizeResponse | None
    error: str | None
    execution_time_ms: float | None
    common_metrics: ComparisonMethodMetrics | None


class ComparisonMetrics(BaseModel):
    phase1_energy_kwh: float | None
    phase2_energy_kwh: float | None
    energy_difference_kwh: float | None
    energy_reduction_pct: float | None
    energy_reduction_defined: bool
    interpretation: str


class ComparisonRunResponse(BaseModel):
    comparison_id: str
    status: Literal["completed", "partial_failure", "failed"]
    scenario: ComparisonScenarioSummary
    phase1: ComparisonMethodResult
    phase2: ComparisonMethodResult
    comparison: ComparisonMetrics
