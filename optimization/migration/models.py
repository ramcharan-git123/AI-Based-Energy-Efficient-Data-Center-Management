"""Data Models and Configuration for Phase 2 Task 9 VM Consolidation & Migration Integration."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from optimization.algorithms.uncertainty_anomaly import UncertaintyAnomalyConfig
from optimization.phase2_benchmark import Phase2HardwareSpec
from simulation.energy.power_models import HostPowerState


@dataclass(frozen=True)
class MigrationEvent:
    """Auditable record for every proposed, executed, rejected, or failed VM migration."""

    step_index: int
    vm_id: str
    source_host_id: str
    target_host_id: str
    status: str  # "executed" | "rejected" | "failed"
    reason: str
    rejection_reason: str | None = None
    migration_energy_kwh: float = 0.0
    execution_time_ms: float = 0.0
    expected_saving_kwh: float = 0.0
    uncertainty_width_pct: float = 0.0
    anomaly_severity: float = 0.0
    rollback_verified: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HostLifecycleEvent:
    """Auditable record for every host power-state transition attempt."""

    step_index: int
    host_id: str
    from_state: str
    requested_state: str
    effective_state: str
    status: str  # "executed" | "rejected" | "deferred"
    reason: str
    transition_latency_sec: float = 0.0
    transition_energy_kwh: float = 0.0
    hosted_vm_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ForecastAuditEvent:
    """Record emitted when forecast/anomaly retrieval triggers a safe fallback."""

    step_index: int
    reason: str
    affected_vm_count: int
    details: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StepOrchestrationRecord:
    """Per-step consolidated telemetry across optimizer, migration, lifecycle, and simulator."""

    step_index: int
    active_hosts: int
    starting_hosts: int
    standby_hosts: int
    low_power_hosts: int
    off_hosts: int
    mean_cpu_utilization: float
    mean_memory_utilization: float
    instantaneous_power_watts: float
    cumulative_energy_kwh: float
    migration_attempts: int
    migrations_executed: int
    migrations_rejected: int
    migrations_failed: int
    hosts_evacuated: int
    transitions_executed: int
    transitions_rejected: int
    cpu_oversubscribed_hosts: int
    ram_oversubscribed_hosts: int
    cpu_sla_violation_magnitude: float
    forecast_fallback_triggered: bool
    anomaly_flagged_vms: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ConsolidationOrchestratorConfig:
    """Configuration for the integrated VM consolidation & migration orchestrator."""

    hardware_spec: Phase2HardwareSpec = field(default_factory=Phase2HardwareSpec)
    optimizer_config: UncertaintyAnomalyConfig = field(default_factory=UncertaintyAnomalyConfig)

    # Target power state for evacuated empty hosts (STANDBY=9.5W, LOW_POWER=12W, OFF=0W)
    idle_target_state: HostPowerState = HostPowerState.STANDBY

    # Migration safety, anti-ping-pong & benefit controls
    cooldown_steps: int = 2
    enforce_safe_headroom_on_migration: bool = True
    enforce_migration_benefit_gate: bool = True
    enforce_transition_benefit_gate: bool = True

    # Forecast freshness & defensive fallback controls
    enforce_forecast_freshness: bool = True
    max_forecast_staleness_steps: int = 0
    block_consolidation_on_fallback: bool = True

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["idle_target_state"] = self.idle_target_state.value
        return d
