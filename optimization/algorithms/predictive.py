"""Predictive Energy-Aware Multi-Objective Optimizer (Proposed Research Approach).

Synthesizes:
1. Probabilistic P50 median workload for expected energy modeling.
2. P90 upper workload as a strict SLA safety headroom bound.
3. Empirical SPECpower non-linear power profiles for optimal server operating points.
4. Anti-thrashing cost-benefit gate balancing projected energy savings vs. migration overhead.
5. Predictive server power state management (proactive wakeup before workload surges and
   risk-free standby transitions).
"""

import time
from typing import Any

from ml.forecasting.models import BaseForecaster
from optimization.algorithms.base import BaseOptimizer
from optimization.models import HostTransitionAction, MigrationAction, OptimizationPlan
from optimization.multi_objective import MultiObjectiveEvaluator
from simulation.energy.power_models import HostPowerState
from simulation.models.cluster import DataCenterCluster
from simulation.models.host import HostServer
from simulation.models.vm import VirtualMachine


class PredictiveEnergyAwareOptimizer(BaseOptimizer):
    """Proposed Uncertainty-Aware Multi-Objective Dynamic Resource Allocator."""

    def __init__(
        self,
        forecaster: BaseForecaster | None = None,
        evaluator: MultiObjectiveEvaluator | None = None,
        sla_target_headroom: float = 0.85,  # 85% safety bound for P90
        migration_penalty_factor: float = 2.5,  # Selected on 10-part Azure 2019 validation data
        horizon_hours: float = 0.25,  # 15-minute prediction horizon
        migration_energy_kwh: float = 0.0005,  # 1.8 kJ per migration
        fallback_uncertainty_multiplier: float = 1.10,
        display_name: str | None = None,
    ) -> None:
        super().__init__(
            name=display_name or "Predictive Energy-Aware (Proposed)",
            evaluator=evaluator,
        )
        self.forecaster = forecaster
        self.sla_target_headroom = sla_target_headroom
        self.migration_penalty_factor = migration_penalty_factor
        self.horizon_hours = horizon_hours
        self.migration_energy_kwh = migration_energy_kwh
        self.fallback_uncertainty_multiplier = fallback_uncertainty_multiplier

    def _extract_workload_forecasts(
        self,
        vms: dict[str, VirtualMachine],
        workload_context: dict[str, Any] | None,
    ) -> tuple[dict[str, float], dict[str, float]]:
        """Extract or derive P50 and P90 CPU demand in host capacity units (cores or normalized ratio).

        Supports explicit forecast_unit in workload_context:
        - 'utilization': p50/p90 values are VM-internal CPU ratios in [0, 1], scaled by vm.requested_cpu.
        - 'demand' (default for direct unit tests): p50/p90 values are already in host capacity units.
        """
        p50_loads: dict[str, float] = {}
        p90_loads: dict[str, float] = {}

        if workload_context and "forecasts" in workload_context:
            fcasts = workload_context["forecasts"]
            p50_in = fcasts.get("p50", {})
            p90_in = fcasts.get("p90", {})
            unit = str(workload_context.get("forecast_unit", "demand")).lower()
            fallback_source = workload_context.get("forecast_source") == "observed_fallback"
            for vm_id, vm in vms.items():
                if unit == "utilization":
                    u50 = float(p50_in.get(vm_id, vm.current_cpu_utilization))
                    u90 = (
                        min(1.0, u50 * self.fallback_uncertainty_multiplier)
                        if fallback_source
                        else float(p90_in.get(vm_id, min(1.0, u50 * self.fallback_uncertainty_multiplier)))
                    )
                    p50_loads[vm_id] = vm.requested_cpu * max(0.0, u50)
                    p90_loads[vm_id] = vm.requested_cpu * max(0.0, u90)
                else:
                    p50_loads[vm_id] = float(p50_in.get(vm_id, vm.effective_cpu_demand))
                    p90_loads[vm_id] = (
                        vm.effective_cpu_demand * self.fallback_uncertainty_multiplier
                        if fallback_source
                        else float(p90_in.get(vm_id, vm.effective_cpu_demand * self.fallback_uncertainty_multiplier))
                    )
            return p50_loads, p90_loads

        # Default defensive fallback strictly from currently observed telemetry
        for vm_id, vm in vms.items():
            base_demand = vm.effective_cpu_demand
            p50_loads[vm_id] = base_demand
            p90_loads[vm_id] = min(vm.requested_cpu, base_demand * self.fallback_uncertainty_multiplier)

        return p50_loads, p90_loads

    def _calculate_specpower_increment(
        self, host: HostServer, current_demand: float, additional_p50: float
    ) -> float:
        """Calculate incremental power draw (Watts) using empirical SPECpower curve."""
        cap = max(1e-7, host.cpu_capacity)
        u_before = min(1.0, max(0.0, current_demand / cap))
        u_after = min(1.0, max(0.0, (current_demand + additional_p50) / cap))

        if host.power_profile is not None:
            p_before = host.power_profile.get_power_at_load(u_before)
            p_after = host.power_profile.get_power_at_load(u_after)
            return max(0.0, p_after - p_before)

        p_before = host.p_idle_watts + (host.p_max_watts - host.p_idle_watts) * (
            2.0 * u_before - (u_before**1.4)
        )
        p_after = host.p_idle_watts + (host.p_max_watts - host.p_idle_watts) * (
            2.0 * u_after - (u_after**1.4)
        )
        return max(0.0, p_after - p_before)

    def _host_active_power_watts(self, host: HostServer, cpu_demand: float) -> float:
        u = min(1.0, max(0.0, cpu_demand / max(1e-7, host.cpu_capacity)))
        if host.power_profile is not None:
            return host.power_profile.get_power_at_load(u)
        return host.p_idle_watts + (host.p_max_watts - host.p_idle_watts) * (
            2.0 * u - (u**1.4)
        )

    def optimize_step(
        self,
        cluster: DataCenterCluster,
        step_index: int,
        vms: dict[str, VirtualMachine],
        workload_context: dict[str, Any] | None = None,
    ) -> OptimizationPlan:
        start_time = time.perf_counter()

        # 1. Causal extraction of P50 and P90 CPU demands in host capacity units
        p50_map, p90_map = self._extract_workload_forecasts(vms, workload_context)

        migrations: list[MigrationAction] = []
        transitions: list[HostTransitionAction] = []

        active_hosts = sorted(
            [h for h in cluster.hosts.values() if h.state == HostPowerState.ACTIVE],
            key=lambda h: h.host_id,
        )
        standby_hosts = sorted(
            [h for h in cluster.hosts.values() if h.state == HostPowerState.STANDBY],
            key=lambda h: h.host_id,
        )

        # Cumulative state tracking across all hosts
        host_vms: dict[str, list[VirtualMachine]] = {
            h.host_id: list(h.allocated_vms.values()) for h in cluster.hosts.values()
        }
        host_cpu_alloc: dict[str, float] = {
            h.host_id: h.get_cpu_allocated() for h in cluster.hosts.values()
        }
        host_mem_alloc: dict[str, float] = {
            h.host_id: h.get_memory_allocated() for h in cluster.hosts.values()
        }
        host_p50: dict[str, float] = {
            h.host_id: sum(p50_map.get(v.vm_id, v.effective_cpu_demand) for v in host_vms[h.host_id])
            for h in cluster.hosts.values()
        }
        host_p90: dict[str, float] = {
            h.host_id: sum(p90_map.get(v.vm_id, v.effective_cpu_demand) for v in host_vms[h.host_id])
            for h in cluster.hosts.values()
        }
        evacuated_hosts: set[str] = set()
        woken_hosts: set[str] = set()

        def _can_place(
            tgt_h: HostServer,
            vm: VirtualMachine,
            vm_p90: float,
            cpu_alloc_map: dict[str, float],
            mem_alloc_map: dict[str, float],
            p90_host_map: dict[str, float],
        ) -> bool:
            tgt_id = tgt_h.host_id
            if tgt_h.state != HostPowerState.ACTIVE or tgt_id in evacuated_hosts:
                return False
            if vm.requested_cpu > tgt_h.cpu_capacity + 1e-7:
                return False
            max_cpu_alloc = tgt_h.cpu_capacity * max(1.0, tgt_h.cpu_overcommit_ratio)
            if cpu_alloc_map[tgt_id] + vm.requested_cpu > max_cpu_alloc + 1e-7:
                return False
            if mem_alloc_map[tgt_id] + vm.requested_memory > tgt_h.memory_capacity + 1e-7:
                return False
            if p90_host_map[tgt_id] + vm_p90 > self.sla_target_headroom * tgt_h.cpu_capacity + 1e-7:
                return False
            return True

        # 2. Per-Host Predictive Overload Relief & Proactive Wakeup
        total_active_cpu_capacity = sum(h.cpu_capacity for h in active_hosts)
        total_p90_demand = sum(host_p90[h.host_id] for h in active_hosts)

        # 2a. Relieve individual hosts whose predicted P90 exceeds sla_target_headroom
        for src_h in active_hosts:
            src_id = src_h.host_id
            if host_p90[src_id] <= self.sla_target_headroom * src_h.cpu_capacity + 1e-7:
                continue
            src_vms_sorted = sorted(
                list(host_vms[src_id]),
                key=lambda v: p90_map.get(v.vm_id, v.effective_cpu_demand),
                reverse=True,
            )
            for vm in src_vms_sorted:
                if host_p90[src_id] <= self.sla_target_headroom * src_h.cpu_capacity + 1e-7:
                    break
                vm_p50 = p50_map.get(vm.vm_id, vm.effective_cpu_demand)
                vm_p90 = p90_map.get(vm.vm_id, vm.effective_cpu_demand * self.fallback_uncertainty_multiplier)
                best_tgt_id: str | None = None
                min_inc = float("inf")
                for tgt_h in active_hosts:
                    if tgt_h.host_id == src_id:
                        continue
                    if _can_place(tgt_h, vm, vm_p90, host_cpu_alloc, host_mem_alloc, host_p90):
                        inc = self._calculate_specpower_increment(tgt_h, host_p50[tgt_h.host_id], vm_p50)
                        if inc < min_inc:
                            min_inc = inc
                            best_tgt_id = tgt_h.host_id
                if best_tgt_id is not None:
                    migrations.append(
                        MigrationAction(
                            vm_id=vm.vm_id,
                            source_host_id=src_id,
                            target_host_id=best_tgt_id,
                            reason="predictive_overload_relief",
                        )
                    )
                    host_vms[src_id].remove(vm)
                    host_vms[best_tgt_id].append(vm)
                    host_cpu_alloc[src_id] -= vm.requested_cpu
                    host_mem_alloc[src_id] -= vm.requested_memory
                    host_p50[src_id] = max(0.0, host_p50[src_id] - vm_p50)
                    host_p90[src_id] = max(0.0, host_p90[src_id] - vm_p90)
                    host_cpu_alloc[best_tgt_id] += vm.requested_cpu
                    host_mem_alloc[best_tgt_id] += vm.requested_memory
                    host_p50[best_tgt_id] += vm_p50
                    host_p90[best_tgt_id] += vm_p90
                elif standby_hosts:
                    # Wake 1 standby host (enters STARTING; usable next step)
                    wake_h = standby_hosts.pop(0)
                    woken_hosts.add(wake_h.host_id)
                    transitions.append(
                        HostTransitionAction(
                            host_id=wake_h.host_id,
                            target_state=HostPowerState.ACTIVE,
                            reason="predictive_proactive_wakeup",
                        )
                    )
                    break

        # 2b. Cluster-wide proactive wakeup if aggregate P90 exceeds headroom and no wakeup issued yet
        if total_active_cpu_capacity > 0 and not woken_hosts:
            cluster_p90_ratio = total_p90_demand / total_active_cpu_capacity
            if cluster_p90_ratio > self.sla_target_headroom and standby_hosts:
                target_wakeup = standby_hosts.pop(0)
                woken_hosts.add(target_wakeup.host_id)
                transitions.append(
                    HostTransitionAction(
                        host_id=target_wakeup.host_id,
                        target_state=HostPowerState.ACTIVE,
                        reason="predictive_proactive_wakeup",
                    )
                )

        # 3. Predictive Consolidation: Atomic evacuation of under-utilized hosts
        underutilized_hosts = sorted(
            [
                h
                for h in active_hosts
                if h.host_id not in evacuated_hosts
                and host_vms[h.host_id]
                and host_p50[h.host_id] < 0.35 * h.cpu_capacity
            ],
            key=lambda h: (host_p50[h.host_id], len(host_vms[h.host_id]), -active_hosts.index(h)),
        )

        for src_host in underutilized_hosts:
            src_id = src_host.host_id
            vms_to_move = sorted(
                list(host_vms[src_id]),
                key=lambda v: p90_map.get(v.vm_id, v.effective_cpu_demand),
                reverse=True,
            )
            if not vms_to_move:
                continue

            candidate_targets = [
                h
                for h in active_hosts
                if h.host_id != src_id
                and h.host_id not in evacuated_hosts
                and len(host_vms[h.host_id]) > 0
            ]

            plan_moves: list[tuple[VirtualMachine, str]] = []
            temp_cpu_alloc = dict(host_cpu_alloc)
            temp_mem_alloc = dict(host_mem_alloc)
            temp_p50 = dict(host_p50)
            temp_p90 = dict(host_p90)
            total_dest_inc_watts = 0.0
            all_vms_placed = True

            for vm in vms_to_move:
                vm_p50 = p50_map.get(vm.vm_id, vm.effective_cpu_demand)
                vm_p90 = p90_map.get(vm.vm_id, vm.effective_cpu_demand * self.fallback_uncertainty_multiplier)

                best_target_id: str | None = None
                min_incremental_power: float = float("inf")

                for tgt_h in candidate_targets:
                    tgt_id = tgt_h.host_id
                    if _can_place(tgt_h, vm, vm_p90, temp_cpu_alloc, temp_mem_alloc, temp_p90):
                        inc_power = self._calculate_specpower_increment(
                            tgt_h, temp_p50[tgt_id], vm_p50
                        )
                        if inc_power < min_incremental_power:
                            min_incremental_power = inc_power
                            best_target_id = tgt_id

                if best_target_id is not None:
                    plan_moves.append((vm, best_target_id))
                    temp_cpu_alloc[src_id] -= vm.requested_cpu
                    temp_mem_alloc[src_id] -= vm.requested_memory
                    temp_p50[src_id] = max(0.0, temp_p50[src_id] - vm_p50)
                    temp_p90[src_id] = max(0.0, temp_p90[src_id] - vm_p90)
                    temp_cpu_alloc[best_target_id] += vm.requested_cpu
                    temp_mem_alloc[best_target_id] += vm.requested_memory
                    temp_p50[best_target_id] += vm_p50
                    temp_p90[best_target_id] += vm_p90
                    total_dest_inc_watts += min_incremental_power
                else:
                    all_vms_placed = False
                    break

            if all_vms_placed and plan_moves:
                # 4. Anti-Thrashing Cost-Benefit Gate (includes dest dynamic power + transition cost)
                src_power_w = self._host_active_power_watts(src_host, host_p50[src_id])
                net_power_saving_w = max(0.0, (src_power_w - src_host.p_standby_watts) - total_dest_inc_watts)
                projected_energy_saving_kwh = (net_power_saving_w * self.horizon_hours) / 1000.0

                transition_overhead_kwh = self.evaluator.calculate_transition_energy_kwh(
                    from_state=HostPowerState.ACTIVE,
                    to_state=HostPowerState.STANDBY,
                    p_idle=src_host.p_idle_watts,
                    p_max=src_host.p_max_watts,
                )
                total_overhead_kwh = (
                    len(plan_moves) * self.migration_energy_kwh + transition_overhead_kwh
                )

                if projected_energy_saving_kwh > self.migration_penalty_factor * total_overhead_kwh:
                    for vm, tgt_id in plan_moves:
                        migrations.append(
                            MigrationAction(
                                vm_id=vm.vm_id,
                                source_host_id=src_id,
                                target_host_id=tgt_id,
                                reason="predictive_specpower_consolidation",
                            )
                        )
                        host_vms[src_id].remove(vm)
                        host_vms[tgt_id].append(vm)
                    host_cpu_alloc = temp_cpu_alloc
                    host_mem_alloc = temp_mem_alloc
                    host_p50 = temp_p50
                    host_p90 = temp_p90
                    evacuated_hosts.add(src_id)
                    transitions.append(
                        HostTransitionAction(
                            host_id=src_id,
                            target_state=HostPowerState.STANDBY,
                            reason="predictive_anti_thrashing_standby",
                        )
                    )

        # 5. Any previously empty ACTIVE host -> STANDBY
        for h in active_hosts:
            h_id = h.host_id
            if not host_vms[h_id] and h_id not in woken_hosts:
                if not any(t.host_id == h_id for t in transitions):
                    transitions.append(
                        HostTransitionAction(
                            host_id=h_id,
                            target_state=HostPowerState.STANDBY,
                            reason="predictive_empty_host_standby",
                        )
                    )

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return OptimizationPlan(
            migrations=migrations,
            transitions=transitions,
            execution_time_ms=round(elapsed_ms, 4),
            metadata={
                "active_hosts_count": len(active_hosts),
                "total_p90_demand": round(total_p90_demand, 4),
            },
        )
