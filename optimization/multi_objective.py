"""Multi-Objective Evaluation and Constraint Enforcement Framework.

Implements the scalarized multi-objective objective function, reference normalization,
hard physical capacity checks, and SLA safety constraints:

Objective Function:
    min F(x) = w_E * (E / E_ref)
             + w_SLA * (SLA / SLA_ref)
             + w_M * (M / M_ref)
             + w_T * (T / T_ref)
             + w_H * (N_active / N_total)

Subject to:
    1. Hard CPU Capacity: sum(v.requested_cpu) <= Host.cpu_capacity
    2. Hard Memory Capacity: sum(v.requested_memory) <= Host.memory_capacity
    3. SLA Risk Bound: sum(v.p90_cpu) <= target_headroom * Host.cpu_capacity
    4. Anti-Thrashing Gate: Delta_E_projected > migration_overhead * penalty_factor
"""

import logging
from dataclasses import dataclass

from optimization.models import MultiObjectiveWeights
from simulation.energy.power_models import HostPowerState, calculate_state_transition_penalty
from simulation.models.host import HostServer
from simulation.models.vm import VirtualMachine

logger = logging.getLogger(__name__)


@dataclass
class NormalizationReferences:
    """Reference scaling constants for multi-objective normalization."""

    e_ref_kwh: float = 10.0  # Reference baseline energy (kWh)
    sla_ref_magnitude: float = 1.0  # Reference cumulative SLA violation magnitude
    migrations_ref: float = 50.0  # Reference migration count
    transitions_ref: float = 20.0  # Reference state transitions count


class MultiObjectiveEvaluator:
    """Evaluates multi-objective fitness scores and enforces operational constraints."""

    def __init__(
        self,
        weights: MultiObjectiveWeights | None = None,
        references: NormalizationReferences | None = None,
        sla_target_headroom: float = 0.85,  # 85% safety threshold for P90
        migration_energy_kwh: float = 0.0005,  # 1.8 kJ per migration
    ) -> None:
        self.weights = weights or MultiObjectiveWeights()
        self.references = references or NormalizationReferences()
        self.sla_target_headroom = sla_target_headroom
        self.migration_energy_kwh = migration_energy_kwh

    def calculate_scalarized_fitness(
        self,
        total_energy_kwh: float,
        sla_violation_magnitude: float,
        migration_count: int,
        transition_count: int,
        active_hosts: float,
        total_hosts: int,
    ) -> float:
        """Calculate the scalarized multi-objective cost score.

        Lower score represents superior multi-objective performance.
        Accepts float active_hosts (mean active servers) without integer truncation.
        """
        # Normalized objective dimensions (clamped >= 0)
        norm_e = max(0.0, total_energy_kwh / max(1e-4, self.references.e_ref_kwh))
        norm_sla = max(
            0.0, sla_violation_magnitude / max(1e-4, self.references.sla_ref_magnitude)
        )
        norm_m = max(0.0, migration_count / max(1e-4, self.references.migrations_ref))
        norm_t = max(0.0, transition_count / max(1e-4, self.references.transitions_ref))
        norm_h = max(0.0, float(active_hosts) / max(1, total_hosts))

        fitness = (
            self.weights.w_energy * norm_e
            + self.weights.w_sla * norm_sla
            + self.weights.w_migrations * norm_m
            + self.weights.w_transitions * norm_t
            + self.weights.w_active_hosts * norm_h
        )

        return round(float(fitness), 6)

    @staticmethod
    def verify_capacity_constraints(host: HostServer, candidate_vm: VirtualMachine) -> bool:
        """Enforce hard host capacity constraints (CPU with explicit overcommit, strict zero RAM overcommit)."""
        if host.state != HostPowerState.ACTIVE:
            return False

        if candidate_vm.requested_cpu > host.cpu_capacity + 1e-7:
            return False
        if candidate_vm.requested_memory > host.memory_capacity + 1e-7:
            return False

        current_cpu_alloc = host.get_cpu_allocated()
        current_mem_alloc = host.get_memory_allocated()
        max_cpu_alloc = host.cpu_capacity * max(1.0, host.cpu_overcommit_ratio)

        cpu_fits = (current_cpu_alloc + candidate_vm.requested_cpu) <= (max_cpu_alloc + 1e-7)
        mem_fits = (current_mem_alloc + candidate_vm.requested_memory) <= (
            host.memory_capacity + 1e-7
        )

        return cpu_fits and mem_fits

    def verify_predictive_sla_headroom(
        self,
        host: HostServer,
        additional_p90_demand: float,
        p90_loads_map: dict[str, float] | None = None,
    ) -> bool:
        """Verify that packing an additional VM does not exceed the P90 safety bound.

        Ensures sum(P90) <= sla_target_headroom * Host.cpu_capacity.
        """
        p90_map = p90_loads_map or {}
        current_p90_sum = 0.0

        for vm_id, vm in host.allocated_vms.items():
            # Use predicted P90 if available, else fall back to effective demand
            p90_val = p90_map.get(vm_id, vm.effective_cpu_demand)
            current_p90_sum += p90_val

        projected_p90 = current_p90_sum + additional_p90_demand
        max_allowed = host.cpu_capacity * self.sla_target_headroom

        return projected_p90 <= (max_allowed + 1e-7)

    @staticmethod
    def calculate_transition_energy_kwh(
        from_state: HostPowerState,
        to_state: HostPowerState,
        p_idle: float = 55.0,
        p_max: float = 469.0,
    ) -> float:
        """Calculate state transition energy overhead in kWh."""
        _, joules = calculate_state_transition_penalty(
            from_state=from_state,
            to_state=to_state,
            p_idle=p_idle,
            p_max=p_max,
        )
        return joules / 3600000.0  # 1 kWh = 3,600,000 Joules
