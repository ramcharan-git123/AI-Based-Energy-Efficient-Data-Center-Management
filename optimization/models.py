"""Optimization Models and Action Data Structures.

Defines the core data structures for multi-objective optimization plans,
migration and host state transition actions, configurable objective weights,
and experimental benchmark metrics.
"""

from dataclasses import dataclass, field
from typing import Any

from simulation.energy.power_models import HostPowerState


@dataclass
class MigrationAction:
    """Action specifying a VM migration between two physical hosts."""

    vm_id: str
    source_host_id: str
    target_host_id: str
    reason: str = "consolidation"


@dataclass
class HostTransitionAction:
    """Action specifying a host power state transition."""

    host_id: str
    target_state: HostPowerState
    reason: str = "energy_management"


@dataclass
class OptimizationPlan:
    """Decision plan output by an optimization algorithm at a discrete step."""

    migrations: list[MigrationAction] = field(default_factory=list)
    transitions: list[HostTransitionAction] = field(default_factory=list)
    execution_time_ms: float = 0.0
    predicted_energy_savings_kwh: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class MultiObjectiveWeights:
    """Configurable weights for the scalarized multi-objective objective function.

    Objectives:
    - w_energy: Weight for total normalized energy consumption.
    - w_sla: Weight for SLA violations (oversubscription magnitude).
    - w_migrations: Penalty weight for VM migrations.
    - w_transitions: Penalty weight for server power state transitions.
    - w_active_hosts: Penalty weight for count of running active servers.
    """

    w_energy: float = 0.40
    w_sla: float = 0.30
    w_migrations: float = 0.10
    w_transitions: float = 0.10
    w_active_hosts: float = 0.10

    def __post_init__(self) -> None:
        total = (
            self.w_energy
            + self.w_sla
            + self.w_migrations
            + self.w_transitions
            + self.w_active_hosts
        )
        if not (0.99 <= total <= 1.01):
            raise ValueError(f"Multi-objective weights must sum to 1.0, got {total:.4f}")
        for k, v in self.__dict__.items():
            if v < 0.0:
                raise ValueError(f"Weight '{k}' must be non-negative, got {v}")


@dataclass
class OptimizationMetrics:
    """Analytical metrics collected for an algorithm across a simulation experiment."""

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
    cpu_sla_violation_count: int = 0
    ram_sla_violation_count: int = 0
    cpu_sla_violation_magnitude: float = 0.0
    ram_sla_violation_magnitude: float = 0.0
    mean_ram_utilization: float = 0.0
    peak_ram_utilization: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
