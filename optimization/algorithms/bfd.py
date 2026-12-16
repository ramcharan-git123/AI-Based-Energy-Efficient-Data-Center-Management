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
    """Best Fit Decreasing (BFD) Bin-Packing Consolidation Optimizer.

    Performs safe incremental consolidation choosing the tightest-fitting ACTIVE host
    (minimum residual CPU capacity after placement) without cyclic swaps or ping-pong.
    """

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

        def _best_fit_target(
            src_id: str,
            vm: VirtualMachine,
            cpu_alloc_map: dict[str, float],
            mem_alloc_map: dict[str, float],
            cpu_demand_map: dict[str, float],
            require_non_empty: bool = False,
        ) -> str | None:
            best_id: str | None = None
            best_key: tuple[float, float, str] | None = None
            for tgt_id in active_ids:
                if tgt_id == src_id or tgt_id in evacuated_hosts:
                    continue
                if require_non_empty and not host_vms[tgt_id]:
                    continue
                tgt = cluster.get_host(tgt_id)
                if tgt.state != HostPowerState.ACTIVE:
                    continue
                max_cpu_alloc = tgt.cpu_capacity * max(1.0, tgt.cpu_overcommit_ratio)
                avail_cpu = max_cpu_alloc - cpu_alloc_map[tgt_id]
                avail_mem = tgt.memory_capacity - mem_alloc_map[tgt_id]
                if vm.requested_cpu > tgt.cpu_capacity + 1e-7:
                    continue
                if vm.requested_cpu > avail_cpu + 1e-7 or vm.requested_memory > avail_mem + 1e-7:
                    continue
                if cpu_demand_map[tgt_id] + vm.effective_cpu_demand > tgt.cpu_capacity + 1e-7:
                    continue
                residual_alloc = avail_cpu - vm.requested_cpu
                residual_dyn = tgt.cpu_capacity - (cpu_demand_map[tgt_id] + vm.effective_cpu_demand)
                key = (round(residual_alloc, 6), round(residual_dyn, 6), tgt_id)
                if best_key is None or key < best_key:
                    best_key = key
                    best_id = tgt_id
            return best_id

        # Phase 1: Overload relief onto tightest-fitting feasible ACTIVE host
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
                tgt_id = _best_fit_target(
                    src_id, vm, host_cpu_alloc, host_mem_alloc, host_cpu_demand, False
                )
                if tgt_id is not None:
                    migrations.append(
                        MigrationAction(
                            vm_id=vm.vm_id,
                            source_host_id=src_id,
                            target_host_id=tgt_id,
                            reason="bfd_overload_relief",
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
                elif standby_ids:
                    wake_id = standby_ids.pop(0)
                    woken_hosts.add(wake_id)
                    transitions.append(
                        HostTransitionAction(
                            host_id=wake_id,
                            target_state=HostPowerState.ACTIVE,
                            reason="bfd_wakeup",
                        )
                    )
                    break

        # Phase 2: Atomic evacuation of least-loaded active hosts onto tightest-fit hosts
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
                tgt_id = _best_fit_target(
                    src_id, vm, temp_cpu_alloc, temp_mem_alloc, temp_cpu_demand, True
                )
                if tgt_id is not None:
                    temp_cpu_alloc[tgt_id] += vm.requested_cpu
                    temp_mem_alloc[tgt_id] += vm.requested_memory
                    temp_cpu_demand[tgt_id] += vm.effective_cpu_demand
                    temp_moves.append((vm, tgt_id))
                else:
                    all_fit = False
                    break

            if all_fit and temp_moves:
                for vm, tgt_id in temp_moves:
                    migrations.append(
                        MigrationAction(
                            vm_id=vm.vm_id,
                            source_host_id=src_id,
                            target_host_id=tgt_id,
                            reason="bfd_consolidation",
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

        # Phase 3: Empty active hosts -> STANDBY
        for h_id in active_ids:
            if not host_vms[h_id] and h_id not in woken_hosts:
                transitions.append(
                    HostTransitionAction(
                        host_id=h_id,
                        target_state=HostPowerState.STANDBY,
                        reason="bfd_idle_standby",
                    )
                )

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return OptimizationPlan(
            migrations=migrations,
            transitions=transitions,
            execution_time_ms=round(elapsed_ms, 4),
            metadata={"sorted_vm_count": len(vms)},
        )
