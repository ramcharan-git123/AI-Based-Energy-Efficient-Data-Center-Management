"""First Fit Decreasing (FFD) Consolidation Optimizer (Baseline 2).

Sorts virtual machines in descending order of current CPU demand and assigns each VM
to the first active host with sufficient remaining capacity. Unused hosts transition to STANDBY.
"""

import time
from typing import Any

from optimization.algorithms.base import BaseOptimizer
from optimization.models import HostTransitionAction, MigrationAction, OptimizationPlan
from simulation.energy.power_models import HostPowerState
from simulation.models.cluster import DataCenterCluster
from simulation.models.vm import VirtualMachine


class FFDOptimizer(BaseOptimizer):
    """First Fit Decreasing (FFD) Bin-Packing Allocation Optimizer."""

    def __init__(self) -> None:
        super().__init__(name="First Fit Decreasing (FFD)")

    def optimize_step(
        self,
        cluster: DataCenterCluster,
        step_index: int,
        vms: dict[str, VirtualMachine],
        workload_context: dict[str, Any] | None = None,
    ) -> OptimizationPlan:
        start_time = time.perf_counter()

        # Sort VMs in descending order of effective CPU demand
        sorted_vms = sorted(
            vms.values(),
            key=lambda v: v.effective_cpu_demand,
            reverse=True,
        )

        # Track simulated host state and remaining capacity
        host_ids = sorted(list(cluster.hosts.keys()))
        host_allocations: dict[str, list[VirtualMachine]] = {h_id: [] for h_id in host_ids}
        host_cpu_used: dict[str, float] = {h_id: 0.0 for h_id in host_ids}
        host_mem_used: dict[str, float] = {h_id: 0.0 for h_id in host_ids}

        migrations: list[MigrationAction] = []
        transitions: list[HostTransitionAction] = []

        for vm in sorted_vms:
            placed = False
            for h_id in host_ids:
                host = cluster.get_host(h_id)
                avail_cpu = host.cpu_capacity - host_cpu_used[h_id]
                avail_mem = host.memory_capacity - host_mem_used[h_id]

                if (vm.requested_cpu <= avail_cpu + 1e-7) and (
                    vm.requested_memory <= avail_mem + 1e-7
                ):
                    host_allocations[h_id].append(vm)
                    host_cpu_used[h_id] += vm.requested_cpu
                    host_mem_used[h_id] += vm.requested_memory

                    # If VM was assigned to a different host, plan migration
                    if vm.assigned_host_id and vm.assigned_host_id != h_id:
                        migrations.append(
                            MigrationAction(
                                vm_id=vm.vm_id,
                                source_host_id=vm.assigned_host_id,
                                target_host_id=h_id,
                                reason="ffd_consolidation",
                            )
                        )
                    placed = True
                    break

            if not placed and vm.assigned_host_id:
                # Retain existing assignment if no host found
                pass

        # Identify host power transitions
        for h_id in host_ids:
            host = cluster.get_host(h_id)
            num_vms = len(host_allocations[h_id])

            if num_vms == 0 and host.state == HostPowerState.ACTIVE:
                # Empty host -> STANDBY
                transitions.append(
                    HostTransitionAction(
                        host_id=h_id,
                        target_state=HostPowerState.STANDBY,
                        reason="ffd_idle_standby",
                    )
                )
            elif num_vms > 0 and host.state != HostPowerState.ACTIVE:
                # Active VMs on standby host -> ACTIVE
                transitions.append(
                    HostTransitionAction(
                        host_id=h_id,
                        target_state=HostPowerState.ACTIVE,
                        reason="ffd_wakeup",
                    )
                )

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return OptimizationPlan(
            migrations=migrations,
            transitions=transitions,
            execution_time_ms=round(elapsed_ms, 4),
            metadata={"sorted_vm_count": len(sorted_vms)},
        )
