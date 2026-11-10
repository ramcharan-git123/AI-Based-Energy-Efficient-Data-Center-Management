"""Best Fit Decreasing (BFD) Consolidation Optimizer (Baseline 3).

Sorts virtual machines in descending order of current CPU demand and assigns each VM
to the host with the minimum residual capacity (tightest fit). Unused hosts transition to STANDBY.
"""

import time
from typing import Any

from optimization.algorithms.base import BaseOptimizer
from optimization.models import HostTransitionAction, MigrationAction, OptimizationPlan
from simulation.energy.power_models import HostPowerState
from simulation.models.cluster import DataCenterCluster
from simulation.models.vm import VirtualMachine


class BFDOptimizer(BaseOptimizer):
    """Best Fit Decreasing (BFD) Bin-Packing Allocation Optimizer."""

    def __init__(self) -> None:
        super().__init__(name="Best Fit Decreasing (BFD)")

    def optimize_step(
        self,
        cluster: DataCenterCluster,
        step_index: int,
        vms: dict[str, VirtualMachine],
        workload_context: dict[str, Any] | None = None,
    ) -> OptimizationPlan:
        start_time = time.perf_counter()

        sorted_vms = sorted(
            vms.values(),
            key=lambda v: v.effective_cpu_demand,
            reverse=True,
        )

        host_ids = sorted(list(cluster.hosts.keys()))
        host_allocations: dict[str, list[VirtualMachine]] = {h_id: [] for h_id in host_ids}
        host_cpu_used: dict[str, float] = {h_id: 0.0 for h_id in host_ids}
        host_mem_used: dict[str, float] = {h_id: 0.0 for h_id in host_ids}

        migrations: list[MigrationAction] = []
        transitions: list[HostTransitionAction] = []

        for vm in sorted_vms:
            best_host_id: str | None = None
            min_residual_cpu: float = float("inf")

            for h_id in host_ids:
                host = cluster.get_host(h_id)
                avail_cpu = host.cpu_capacity - host_cpu_used[h_id]
                avail_mem = host.memory_capacity - host_mem_used[h_id]

                if (vm.requested_cpu <= avail_cpu + 1e-7) and (
                    vm.requested_memory <= avail_mem + 1e-7
                ):
                    residual = avail_cpu - vm.requested_cpu
                    # Tightest residual capacity
                    if residual < min_residual_cpu:
                        min_residual_cpu = residual
                        best_host_id = h_id

            if best_host_id is not None:
                host_allocations[best_host_id].append(vm)
                host_cpu_used[best_host_id] += vm.requested_cpu
                host_mem_used[best_host_id] += vm.requested_memory

                if vm.assigned_host_id and vm.assigned_host_id != best_host_id:
                    migrations.append(
                        MigrationAction(
                            vm_id=vm.vm_id,
                            source_host_id=vm.assigned_host_id,
                            target_host_id=best_host_id,
                            reason="bfd_consolidation",
                        )
                    )

        # Host transitions
        for h_id in host_ids:
            host = cluster.get_host(h_id)
            num_vms = len(host_allocations[h_id])

            if num_vms == 0 and host.state == HostPowerState.ACTIVE:
                transitions.append(
                    HostTransitionAction(
                        host_id=h_id,
                        target_state=HostPowerState.STANDBY,
                        reason="bfd_idle_standby",
                    )
                )
            elif num_vms > 0 and host.state != HostPowerState.ACTIVE:
                transitions.append(
                    HostTransitionAction(
                        host_id=h_id,
                        target_state=HostPowerState.ACTIVE,
                        reason="bfd_wakeup",
                    )
                )

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return OptimizationPlan(
            migrations=migrations,
            transitions=transitions,
            execution_time_ms=round(elapsed_ms, 4),
            metadata={"sorted_vm_count": len(sorted_vms)},
        )
