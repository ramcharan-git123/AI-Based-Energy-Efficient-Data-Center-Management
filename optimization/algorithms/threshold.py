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

        # Local tracking of host loads
        active_hosts = [h for h in cluster.hosts.values() if h.state == HostPowerState.ACTIVE]
        host_util: dict[str, float] = {h.host_id: h.get_current_cpu_utilization() for h in active_hosts}
        host_vms: dict[str, list[VirtualMachine]] = {
            h.host_id: list(h.allocated_vms.values()) for h in active_hosts
        }

        # 1. Overutilized Host Mitigation (SLA Hotspot Relief)
        for h in active_hosts:
            h_id = h.host_id
            if host_util[h_id] > self.upper_threshold:
                # Sort VMs on this host by CPU demand ascending (migrate smallest first)
                vms_on_host = sorted(host_vms[h_id], key=lambda v: v.effective_cpu_demand)
                for vm in vms_on_host:
                    if host_util[h_id] <= self.upper_threshold:
                        break

                    # Find a target host that will not exceed upper_threshold
                    for target_h in active_hosts:
                        t_id = target_h.host_id
                        if t_id == h_id:
                            continue
                        vm_cpu_ratio = vm.effective_cpu_demand / max(1e-4, target_h.cpu_capacity)
                        can_fit = (
                            (host_util[t_id] + vm_cpu_ratio) <= self.upper_threshold
                            or (host_util[t_id] == 0.0 and vm_cpu_ratio <= 1.0)
                        )
                        if can_fit and target_h.can_allocate(vm):
                            # Plan migration
                            migrations.append(
                                MigrationAction(
                                    vm_id=vm.vm_id,
                                    source_host_id=h_id,
                                    target_host_id=t_id,
                                    reason="threshold_hotspot_relief",
                                )
                            )
                            host_util[h_id] -= vm_cpu_ratio
                            host_util[t_id] += vm_cpu_ratio
                            host_vms[h_id].remove(vm)
                            host_vms[t_id].append(vm)
                            break

        # 2. Underutilized Host Consolidation (Energy Reduction)
        for h in active_hosts:
            h_id = h.host_id
            curr_u = host_util[h_id]
            if 0.0 < curr_u < self.lower_threshold and host_vms[h_id]:
                # Attempt to evacuate all VMs
                evacuation_feasible = True
                temp_migrations: list[MigrationAction] = []
                temp_util = dict(host_util)
                temp_vms = {k: list(v) for k, v in host_vms.items()}

                for vm in list(temp_vms[h_id]):
                    placed = False
                    for target_h in active_hosts:
                        t_id = target_h.host_id
                        if t_id == h_id:
                            continue
                        vm_cpu_ratio = vm.effective_cpu_demand / max(1e-4, target_h.cpu_capacity)
                        if (
                            temp_util[t_id] + vm_cpu_ratio
                        ) <= self.upper_threshold and target_h.can_allocate(vm):
                            temp_migrations.append(
                                MigrationAction(
                                    vm_id=vm.vm_id,
                                    source_host_id=h_id,
                                    target_host_id=t_id,
                                    reason="threshold_evacuation",
                                )
                            )
                            temp_util[h_id] -= vm_cpu_ratio
                            temp_util[t_id] += vm_cpu_ratio
                            placed = True
                            break

                    if not placed:
                        evacuation_feasible = False
                        break

                if evacuation_feasible:
                    migrations.extend(temp_migrations)
                    host_util = temp_util
                    transitions.append(
                        HostTransitionAction(
                            host_id=h_id,
                            target_state=HostPowerState.STANDBY,
                            reason="threshold_evacuated_standby",
                        )
                    )

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return OptimizationPlan(
            migrations=migrations,
            transitions=transitions,
            execution_time_ms=round(elapsed_ms, 4),
            metadata={"active_hosts_evaluated": len(active_hosts)},
        )
