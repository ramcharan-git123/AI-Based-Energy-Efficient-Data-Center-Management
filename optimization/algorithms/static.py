"""Static Allocation Optimizer (Baseline 1).

Maintains static VM placements across active physical hosts without consolidation
or sleep state transitions. Represents traditional over-provisioned enterprise infrastructure.
"""

import time
from typing import Any

from optimization.algorithms.base import BaseOptimizer
from optimization.models import OptimizationPlan
from simulation.models.cluster import DataCenterCluster
from simulation.models.vm import VirtualMachine


class StaticAllocationOptimizer(BaseOptimizer):
    """Static resource allocation baseline: no migrations, no power state changes."""

    def __init__(self) -> None:
        super().__init__(name="StaticAllocation")

    def optimize_step(
        self,
        cluster: DataCenterCluster,
        step_index: int,
        vms: dict[str, VirtualMachine],
        workload_context: dict[str, Any] | None = None,
    ) -> OptimizationPlan:
        start_time = time.perf_counter()
        # Static baseline maintains original placement: no actions
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return OptimizationPlan(
            migrations=[],
            transitions=[],
            execution_time_ms=round(elapsed_ms, 4),
            metadata={"strategy": "static_no_op"},
        )
