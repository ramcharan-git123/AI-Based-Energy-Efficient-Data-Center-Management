"""Abstract Base Optimizer for Data Center Resource Allocation.

Defines the contract for all baseline allocation algorithms and our proposed
predictive multi-objective optimizer.
"""

import logging
from abc import ABC, abstractmethod
from typing import Any

from optimization.models import OptimizationPlan
from optimization.multi_objective import MultiObjectiveEvaluator
from simulation.core import DataCenterSimulator
from simulation.energy.power_models import HostPowerState
from simulation.models.cluster import DataCenterCluster
from simulation.models.vm import VirtualMachine

logger = logging.getLogger(__name__)


class BaseOptimizer(ABC):
    """Abstract base class for resource allocation and consolidation optimizers."""

    def __init__(
        self,
        name: str,
        evaluator: MultiObjectiveEvaluator | None = None,
    ) -> None:
        self.name = name
        self.evaluator = evaluator or MultiObjectiveEvaluator()

    @abstractmethod
    def optimize_step(
        self,
        cluster: DataCenterCluster,
        step_index: int,
        vms: dict[str, VirtualMachine],
        workload_context: dict[str, Any] | None = None,
    ) -> OptimizationPlan:
        """Compute migration and host power state transition actions for this time step.

        Args:
            cluster: Current virtual data center cluster state.
            step_index: Current discrete simulation step index.
            vms: Dictionary of all virtual machines (vm_id -> VirtualMachine).
            workload_context: Optional contextual data (e.g. current readings, forecasts).

        Returns:
            OptimizationPlan containing ordered migrations and power transitions.
        """
        pass

    def apply_plan(
        self,
        simulator: DataCenterSimulator,
        plan: OptimizationPlan,
    ) -> None:
        """Apply an OptimizationPlan to the simulation engine.

        Executes wake-ups first, then migrations, and only powers down empty hosts.
        """
        # 1. Execute wake-up transitions first so destination hosts are ACTIVE before migrations
        for transition in plan.transitions:
            if transition.target_state == HostPowerState.ACTIVE:
                simulator.transition_host(
                    host_id=transition.host_id,
                    target_state=transition.target_state,
                )

        # 2. Execute migrations
        for action in plan.migrations:
            simulator.migrate_vm(
                vm_id=action.vm_id,
                target_host_id=action.target_host_id,
                reason=action.reason,
            )

        # 3. Execute power-down transitions only when host is ACTIVE and has zero remaining VMs
        for transition in plan.transitions:
            if transition.target_state == HostPowerState.ACTIVE:
                continue
            host = simulator.cluster.get_host(transition.host_id)
            if host.state == HostPowerState.STARTING:
                continue
            if (
                transition.target_state
                in (HostPowerState.STANDBY, HostPowerState.LOW_POWER, HostPowerState.OFF)
                and host.allocated_vms
            ):
                logger.warning(
                    "Skipping %s transition on non-empty host '%s' (%d VMs remaining).",
                    transition.target_state.value,
                    transition.host_id,
                    len(host.allocated_vms),
                )
                continue
            simulator.transition_host(
                host_id=transition.host_id,
                target_state=transition.target_state,
            )
