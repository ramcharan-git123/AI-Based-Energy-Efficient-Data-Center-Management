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

        Executes transitions and migrations, recording energy and latency overheads.
        """
        # 1. Execute migrations
        for action in plan.migrations:
            simulator.migrate_vm(
                vm_id=action.vm_id,
                target_host_id=action.target_host_id,
                reason=action.reason,
            )

        # 2. Execute power state transitions (e.g. putting empty hosts to STANDBY)
        for transition in plan.transitions:
            simulator.transition_host(
                host_id=transition.host_id,
                target_state=transition.target_state,
            )
