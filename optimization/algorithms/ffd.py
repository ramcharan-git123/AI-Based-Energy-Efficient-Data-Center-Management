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
    """First Fit Decreasing (FFD) Bin-Packing Consolidation Optimizer.

    Performs safe incremental consolidation without cyclic swaps or ping-pong:
    1. Relieves any host exceeding physical CPU or RAM capacity onto the first feasible
       ACTIVE host (or wakes one STANDBY host for the next step if none fits).
    2. Attempts atomic evacuation of active hosts (highest-index / least-loaded first)
       onto lower-index non-evacuated ACTIVE hosts in First-Fit order, sorting VMs
       descending by effective CPU demand.
    3. Transitions empty ACTIVE hosts to STANDBY.
    """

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

        host_ids = sorted(cluster.hosts.keys())
        active_ids = [h_id for h_id in host_ids if cluster.get_host(h_id).state == HostPowerState.ACTIVE]
        standby_ids = [h_id for h_id in host_ids if cluster.get_host(h_id).state == HostPowerState.STANDBY]

        host_vms: dict[str, list[VirtualMachine]] = {
            h_id: list(cluster.get_host(h_id).allocated_vms.values()) for h_id in host_ids
        }
        host_cpu_alloc: dict[str, float] = {
            h_id: sum(v.requested_cpu for v in host_vms[h_id]) for h_id in host_ids
        }
        host_mem_alloc: dict[str, float] = {
            h_id: sum(v.requested_memory for v in host_vms[h_id]) for h_id in host_ids
        }
        host_cpu_demand: dict[str, float] = {
            h_id: sum(v.effective_cpu_demand for v in host_vms[h_id]) for h_id in host_ids
        }

        migrations: list[MigrationAction] = []
        transitions: list[HostTransitionAction] = []
        evacuated_hosts: set[str] = set()
        woken_hosts: set[str] = set()

        def _can_fit_cumulatively(
            tgt_id: str,
            vm: VirtualMachine,
            cpu_alloc_map: dict[str, float],
            mem_alloc_map: dict[str, float],
            cpu_demand_map: dict[str, float],
            enforce_dynamic_cap: bool = True,
        ) -> bool:
            tgt = cluster.get_host(tgt_id)
            if tgt.state != HostPowerState.ACTIVE or tgt_id in evacuated_hosts:
                return False
            max_cpu_alloc = tgt.cpu_capacity * max(1.0, tgt.cpu_overcommit_ratio)
            if vm.requested_cpu > tgt.cpu_capacity + 1e-7:
                return False
            if cpu_alloc_map[tgt_id] + vm.requested_cpu > max_cpu_alloc + 1e-7:
                return False
            if mem_alloc_map[tgt_id] + vm.requested_memory > tgt.memory_capacity + 1e-7:
                return False
            if enforce_dynamic_cap and (
                cpu_demand_map[tgt_id] + vm.effective_cpu_demand > tgt.cpu_capacity + 1e-7
            ):
                return False
            return True

        # Phase 1: Overload relief for hosts exceeding 100% physical CPU demand
        for src_id in active_ids:
            src_host = cluster.get_host(src_id)
            if host_cpu_demand[src_id] <= src_host.cpu_capacity + 1e-7:
                continue

            sorted_src_vms = sorted(
                list(host_vms[src_id]),
                key=lambda v: v.effective_cpu_demand,
                reverse=True,
            )
            for vm in sorted_src_vms:
                if host_cpu_demand[src_id] <= src_host.cpu_capacity + 1e-7:
                    break
                moved = False
                for tgt_id in active_ids:
                    if tgt_id == src_id:
                        continue
                    if _can_fit_cumulatively(
                        tgt_id, vm, host_cpu_alloc, host_mem_alloc, host_cpu_demand, True
                    ):
                        migrations.append(
                            MigrationAction(
                                vm_id=vm.vm_id,
                                source_host_id=src_id,
                                target_host_id=tgt_id,
                                reason="ffd_overload_relief",
                            )
                        )
                        host_vms[src_id].remove(vm)
                        host_vms[tgt_id].append(vm)
                        host_cpu_alloc[src_id] -= vm.requested_cpu
                        host_mem_alloc[src_id] -= vm.requested_memory
                        host_cpu_demand[src_id] -= vm.effective_cpu_demand
                        host_cpu_alloc[tgt_id] += vm.requested_cpu
                        host_mem_alloc[tgt_id] += vm.requested_memory
                        host_cpu_demand[tgt_id] += vm.effective_cpu_demand
                        moved = True
                        break
                if not moved and standby_ids:
                    wake_id = standby_ids.pop(0)
                    woken_hosts.add(wake_id)
                    transitions.append(
                        HostTransitionAction(
                            host_id=wake_id,
                            target_state=HostPowerState.ACTIVE,
                            reason="ffd_wakeup",
                        )
                    )
                    break

        # Phase 2: Atomic evacuation of active hosts (least-loaded / highest-index first)
        # onto lower-index ACTIVE hosts in First-Fit order
        drain_order = sorted(
            [h_id for h_id in active_ids if host_vms[h_id]],
            key=lambda h_id: (host_cpu_demand[h_id], -active_ids.index(h_id)),
        )
        for src_id in drain_order:
            if src_id in evacuated_hosts or not host_vms[src_id]:
                continue
            vms_to_move = sorted(
                list(host_vms[src_id]),
                key=lambda v: v.effective_cpu_demand,
                reverse=True,
            )
            temp_cpu_alloc = dict(host_cpu_alloc)
            temp_mem_alloc = dict(host_mem_alloc)
            temp_cpu_demand = dict(host_cpu_demand)
            temp_moves: list[tuple[VirtualMachine, str]] = []
            all_fit = True

            for vm in vms_to_move:
                placed = False
                for tgt_id in active_ids:
                    if tgt_id == src_id or tgt_id in evacuated_hosts:
                        continue
                    if not host_vms[tgt_id]:
                        continue
                    if _can_fit_cumulatively(
                        tgt_id, vm, temp_cpu_alloc, temp_mem_alloc, temp_cpu_demand, True
                    ):
                        temp_cpu_alloc[tgt_id] += vm.requested_cpu
                        temp_mem_alloc[tgt_id] += vm.requested_memory
                        temp_cpu_demand[tgt_id] += vm.effective_cpu_demand
                        temp_moves.append((vm, tgt_id))
                        placed = True
                        break
                if not placed:
                    all_fit = False
                    break

            if all_fit and temp_moves:
                for vm, tgt_id in temp_moves:
                    migrations.append(
                        MigrationAction(
                            vm_id=vm.vm_id,
                            source_host_id=src_id,
                            target_host_id=tgt_id,
                            reason="ffd_consolidation",
                        )
                    )
                    host_vms[src_id].remove(vm)
                    host_vms[tgt_id].append(vm)
                    host_cpu_alloc[src_id] -= vm.requested_cpu
                    host_mem_alloc[src_id] -= vm.requested_memory
                    host_cpu_demand[src_id] -= vm.effective_cpu_demand
                    host_cpu_alloc[tgt_id] += vm.requested_cpu
                    host_mem_alloc[tgt_id] += vm.requested_memory
                    host_cpu_demand[tgt_id] += vm.effective_cpu_demand
                evacuated_hosts.add(src_id)

        # Phase 3: Transition empty ACTIVE hosts to STANDBY
        for h_id in active_ids:
            if not host_vms[h_id] and h_id not in woken_hosts:
                transitions.append(
                    HostTransitionAction(
                        host_id=h_id,
                        target_state=HostPowerState.STANDBY,
                        reason="ffd_idle_standby",
                    )
                )

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return OptimizationPlan(
            migrations=migrations,
            transitions=transitions,
            execution_time_ms=round(elapsed_ms, 4),
            metadata={"sorted_vm_count": len(vms)},
        )
