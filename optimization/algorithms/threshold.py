"""Threshold-Based Dynamic Consolidation Optimizer (Baseline 4).

Implements the classical two-threshold consolidation heuristic (Beloglazov & Buyya):
1. Overutilized hosts (u > upper_threshold, e.g. 80%): Migrates VMs away to eliminate SLA hotspots.
2. Underutilized hosts (0 < u < lower_threshold, e.g. 20%): Migrates all VMs off to consolidate load
   and transitions the evacuated server to STANDBY.
"""

import time
from typing import Any

from optimization.algorithms.base import BaseOptimizer
from optimization.models import HostTransitionAction, MigrationAction, OptimizationPlan
from simulation.energy.power_models import HostPowerState
from simulation.models.cluster import DataCenterCluster
from simulation.models.vm import VirtualMachine


class ThresholdConsolidationOptimizer(BaseOptimizer):
    """Classical Upper/Lower Threshold Dynamic Consolidation Optimizer."""

    def __init__(
        self,
        upper_threshold: float = 0.80,
        lower_threshold: float = 0.20,
    ) -> None:
        super().__init__(name="Threshold-Based Consolidation")
        self.upper_threshold = upper_threshold
        self.lower_threshold = lower_threshold

    def optimize_step(
        self,
        cluster: DataCenterCluster,
        step_index: int,
        vms: dict[str, VirtualMachine],
        workload_context: dict[str, Any] | None = None,
    ) -> OptimizationPlan:
        start_time = time.perf_counter()

        migrations: list[MigrationAction] = []
        transitions: list[HostTransitionAction] = []

        # Cumulative tracking of host capacities and dynamic utilization
        active_hosts = sorted(
            [h for h in cluster.hosts.values() if h.state == HostPowerState.ACTIVE],
            key=lambda h: h.host_id,
        )
        standby_hosts = sorted(
            [h for h in cluster.hosts.values() if h.state == HostPowerState.STANDBY],
            key=lambda h: h.host_id,
        )

        host_util: dict[str, float] = {h.host_id: h.get_current_cpu_utilization() for h in active_hosts}
        host_cpu_alloc: dict[str, float] = {h.host_id: h.get_cpu_allocated() for h in active_hosts}
        host_mem_alloc: dict[str, float] = {h.host_id: h.get_memory_allocated() for h in active_hosts}
        host_vms: dict[str, list[VirtualMachine]] = {
            h.host_id: list(h.allocated_vms.values()) for h in active_hosts
        }
        evacuated_hosts: set[str] = set()
        woken_hosts: set[str] = set()

        def _fits_capacity(
            tgt_h,
            vm: VirtualMachine,
            cpu_alloc_map: dict[str, float],
            mem_alloc_map: dict[str, float],
        ) -> bool:
            t_id = tgt_h.host_id
            if t_id in evacuated_hosts or tgt_h.state != HostPowerState.ACTIVE:
                return False
            if vm.requested_cpu > tgt_h.cpu_capacity + 1e-7:
                return False
            max_cpu_alloc = tgt_h.cpu_capacity * max(1.0, tgt_h.cpu_overcommit_ratio)
            return (
                cpu_alloc_map[t_id] + vm.requested_cpu <= max_cpu_alloc + 1e-7
                and mem_alloc_map[t_id] + vm.requested_memory <= tgt_h.memory_capacity + 1e-7
            )

        # 1. Overutilized Host Mitigation (SLA Hotspot Relief)
        for h in active_hosts:
            h_id = h.host_id
            if host_util[h_id] > self.upper_threshold:
                vms_on_host = sorted(host_vms[h_id], key=lambda v: v.effective_cpu_demand)
                for vm in vms_on_host:
                    if host_util[h_id] <= self.upper_threshold:
                        break

                    placed = False
                    for target_h in active_hosts:
                        t_id = target_h.host_id
                        if t_id == h_id or t_id in evacuated_hosts:
                            continue
                        vm_cpu_ratio = vm.effective_cpu_demand / max(1e-4, target_h.cpu_capacity)
                        can_fit_util = (
                            (host_util[t_id] + vm_cpu_ratio) <= self.upper_threshold + 1e-7
                            or (host_util[t_id] == 0.0 and vm_cpu_ratio <= 1.0 + 1e-7)
                        )
                        if can_fit_util and _fits_capacity(
                            target_h, vm, host_cpu_alloc, host_mem_alloc
                        ):
                            migrations.append(
                                MigrationAction(
                                    vm_id=vm.vm_id,
                                    source_host_id=h_id,
                                    target_host_id=t_id,
                                    reason="threshold_hotspot_relief",
                                )
                            )
                            src_ratio = vm.effective_cpu_demand / max(1e-4, h.cpu_capacity)
                            host_util[h_id] = max(0.0, host_util[h_id] - src_ratio)
                            host_util[t_id] += vm_cpu_ratio
                            host_cpu_alloc[h_id] -= vm.requested_cpu
                            host_mem_alloc[h_id] -= vm.requested_memory
                            host_cpu_alloc[t_id] += vm.requested_cpu
                            host_mem_alloc[t_id] += vm.requested_memory
                            host_vms[h_id].remove(vm)
                            host_vms[t_id].append(vm)
                            placed = True
                            break

                    if not placed and standby_hosts:
                        wake_h = standby_hosts.pop(0)
                        woken_hosts.add(wake_h.host_id)
                        transitions.append(
                            HostTransitionAction(
                                host_id=wake_h.host_id,
                                target_state=HostPowerState.ACTIVE,
                                reason="threshold_hotspot_wakeup",
                            )
                        )
                        break

        # 2. Underutilized Host Consolidation (Atomic Evacuation, Zero Ping-Pong)
        underutilized = sorted(
            [
                h
                for h in active_hosts
                if h.host_id not in evacuated_hosts
                and host_vms[h.host_id]
                and host_util[h.host_id] < self.lower_threshold
            ],
            key=lambda h: (host_util[h.host_id], len(host_vms[h.host_id]), -active_hosts.index(h)),
        )
        for h in underutilized:
            h_id = h.host_id
            if not host_vms[h_id] or host_util[h_id] >= self.lower_threshold:
                continue

            evacuation_feasible = True
            temp_moves: list[tuple[VirtualMachine, str]] = []
            temp_util = dict(host_util)
            temp_cpu_alloc = dict(host_cpu_alloc)
            temp_mem_alloc = dict(host_mem_alloc)

            for vm in sorted(host_vms[h_id], key=lambda v: v.effective_cpu_demand, reverse=True):
                placed = False
                # Prefer non-empty fuller targets first so we pack rather than scatter
                targets = sorted(
                    [
                        t
                        for t in active_hosts
                        if t.host_id != h_id
                        and t.host_id not in evacuated_hosts
                        and len(host_vms[t.host_id]) > 0
                    ],
                    key=lambda t: (-temp_util[t.host_id], t.host_id),
                )
                for target_h in targets:
                    t_id = target_h.host_id
                    vm_cpu_ratio = vm.effective_cpu_demand / max(1e-4, target_h.cpu_capacity)
                    if (
                        temp_util[t_id] + vm_cpu_ratio <= self.upper_threshold + 1e-7
                        and _fits_capacity(target_h, vm, temp_cpu_alloc, temp_mem_alloc)
                    ):
                        src_ratio = vm.effective_cpu_demand / max(1e-4, h.cpu_capacity)
                        temp_util[h_id] = max(0.0, temp_util[h_id] - src_ratio)
                        temp_util[t_id] += vm_cpu_ratio
                        temp_cpu_alloc[h_id] -= vm.requested_cpu
                        temp_mem_alloc[h_id] -= vm.requested_memory
                        temp_cpu_alloc[t_id] += vm.requested_cpu
                        temp_mem_alloc[t_id] += vm.requested_memory
                        temp_moves.append((vm, t_id))
                        placed = True
                        break

                if not placed:
                    evacuation_feasible = False
                    break

            if evacuation_feasible and temp_moves:
                for vm, t_id in temp_moves:
                    migrations.append(
                        MigrationAction(
                            vm_id=vm.vm_id,
                            source_host_id=h_id,
                            target_host_id=t_id,
                            reason="threshold_evacuation",
                        )
                    )
                    host_vms[h_id].remove(vm)
                    host_vms[t_id].append(vm)
                host_util = temp_util
                host_cpu_alloc = temp_cpu_alloc
                host_mem_alloc = temp_mem_alloc
                evacuated_hosts.add(h_id)
                transitions.append(
                    HostTransitionAction(
                        host_id=h_id,
                        target_state=HostPowerState.STANDBY,
                        reason="threshold_evacuated_standby",
                    )
                )

        # 3. Any already-empty ACTIVE host -> STANDBY
        for h in active_hosts:
            h_id = h.host_id
            if not host_vms[h_id] and h_id not in woken_hosts:
                if not any(t.host_id == h_id for t in transitions):
                    transitions.append(
                        HostTransitionAction(
                            host_id=h_id,
                            target_state=HostPowerState.STANDBY,
                            reason="threshold_empty_standby",
                        )
                    )

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return OptimizationPlan(
            migrations=migrations,
            transitions=transitions,
            execution_time_ms=round(elapsed_ms, 4),
            metadata={"active_hosts_evaluated": len(active_hosts)},
        )
