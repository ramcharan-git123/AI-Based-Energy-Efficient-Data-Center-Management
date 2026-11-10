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
        migration_penalty_factor: float = 1.25,  # Savings must exceed 1.25x migration cost
        horizon_hours: float = 0.25,  # 15-minute prediction horizon
        migration_energy_kwh: float = 0.0005,  # 1.8 kJ per migration
    ) -> None:
        super().__init__(name="Predictive Energy-Aware (Proposed)", evaluator=evaluator)
        self.forecaster = forecaster
        self.sla_target_headroom = sla_target_headroom
        self.migration_penalty_factor = migration_penalty_factor
        self.horizon_hours = horizon_hours
        self.migration_energy_kwh = migration_energy_kwh

    def _extract_workload_forecasts(
        self,
        vms: dict[str, VirtualMachine],
        workload_context: dict[str, Any] | None,
    ) -> tuple[dict[str, float], dict[str, float]]:
        """Extract or derive P50 and P90 CPU demand for active VMs without future leakage."""
        p50_loads: dict[str, float] = {}
        p90_loads: dict[str, float] = {}

        # 1. Check if pre-computed forecasts passed in context
        if workload_context and "forecasts" in workload_context:
            fcasts = workload_context["forecasts"]
            p50_in = fcasts.get("p50", {})
            p90_in = fcasts.get("p90", {})
            for vm_id, vm in vms.items():
                p50_loads[vm_id] = p50_in.get(vm_id, vm.effective_cpu_demand)
                p90_loads[vm_id] = p90_in.get(vm_id, vm.effective_cpu_demand * 1.20)
            return p50_loads, p90_loads

        # 2. Derive defensively from current telemetry (default fallback)
        for vm_id, vm in vms.items():
            base_demand = vm.effective_cpu_demand
            p50_loads[vm_id] = base_demand
            # Default 20% safety margin if no forecaster available
            p90_loads[vm_id] = min(1.0, base_demand * 1.20)

        return p50_loads, p90_loads

    def _calculate_specpower_increment(
        self, host: HostServer, current_u: float, additional_p50: float
    ) -> float:
        """Calculate incremental power draw (Watts) using empirical SPECpower curve."""
        u_before = min(1.0, max(0.0, current_u))
        u_after = min(1.0, max(0.0, current_u + additional_p50))

        if host.power_profile is not None:
            p_before = host.power_profile.get_power_at_load(u_before)
            p_after = host.power_profile.get_power_at_load(u_after)
            return max(0.0, p_after - p_before)

        # Fallback linear-polynomial SPECpower model
        p_before = host.p_idle_watts + (host.p_max_watts - host.p_idle_watts) * (
            2.0 * u_before - (u_before**1.4)
        )
        p_after = host.p_idle_watts + (host.p_max_watts - host.p_idle_watts) * (
            2.0 * u_after - (u_after**1.4)
        )
        return max(0.0, p_after - p_before)

    def optimize_step(
        self,
        cluster: DataCenterCluster,
        step_index: int,
        vms: dict[str, VirtualMachine],
        workload_context: dict[str, Any] | None = None,
    ) -> OptimizationPlan:
        start_time = time.perf_counter()

        # 1. Zero-leakage extraction of P50 and P90 demands
        p50_map, p90_map = self._extract_workload_forecasts(vms, workload_context)

        migrations: list[MigrationAction] = []
        transitions: list[HostTransitionAction] = []

        # Local simulation tracking of hosts
        active_hosts = [h for h in cluster.hosts.values() if h.state == HostPowerState.ACTIVE]
        standby_hosts = [h for h in cluster.hosts.values() if h.state == HostPowerState.STANDBY]

        # Host tracking structures
        host_vms: dict[str, list[VirtualMachine]] = {
            h.host_id: list(h.allocated_vms.values()) for h in cluster.hosts.values()
        }
        host_p50: dict[str, float] = {}
        host_p90: dict[str, float] = {}

        for h in cluster.hosts.values():
            h_id = h.host_id
            host_p50[h_id] = sum(p50_map.get(v.vm_id, v.effective_cpu_demand) for v in host_vms[h_id])
            host_p90[h_id] = sum(p90_map.get(v.vm_id, v.effective_cpu_demand) for v in host_vms[h_id])

        # 2. Predictive Proactive Wakeup: Check if aggregate P90 exceeds active cluster capacity
        total_active_cpu_capacity = sum(h.cpu_capacity for h in active_hosts)
        total_p90_demand = sum(host_p90[h.host_id] for h in active_hosts)

        if total_active_cpu_capacity > 0:
            cluster_p90_ratio = total_p90_demand / total_active_cpu_capacity
            if cluster_p90_ratio > self.sla_target_headroom and standby_hosts:
                # Proactively wake 1 standby host 15m ahead to absorb latency penalty
                target_wakeup = standby_hosts[0]
                transitions.append(
                    HostTransitionAction(
                        host_id=target_wakeup.host_id,
                        target_state=HostPowerState.ACTIVE,
                        reason="predictive_proactive_wakeup",
                    )
                )
                active_hosts.append(target_wakeup)
                standby_hosts.remove(target_wakeup)

        # 3. Predictive Consolidation: Identify under-utilized hosts to evacuate
        # Sort active hosts by current P50 utilization ascending (least loaded first)
        underutilized_hosts = sorted(
            [h for h in active_hosts if 0 < host_p50[h.host_id] < 0.35 * h.cpu_capacity],
            key=lambda h: host_p50[h.host_id],
        )

        for src_host in underutilized_hosts:
            src_id = src_host.host_id
            vms_to_move = list(host_vms[src_id])
            if not vms_to_move:
                continue

            # Candidate target hosts (must be active and different)
            candidate_targets = [
                h for h in active_hosts if h.host_id != src_id and h.state == HostPowerState.ACTIVE
            ]

            plan_for_src: list[MigrationAction] = []
            temp_p50 = dict(host_p50)
            temp_p90 = dict(host_p90)
            all_vms_placed = True

            for vm in vms_to_move:
                vm_p50 = p50_map.get(vm.vm_id, vm.effective_cpu_demand)
                vm_p90 = p90_map.get(vm.vm_id, vm.effective_cpu_demand * 1.20)

                best_target_id: str | None = None
                min_incremental_power: float = float("inf")

                for tgt_h in candidate_targets:
                    tgt_id = tgt_h.host_id
                    # Hard capacity check
                    avail_cpu = tgt_h.cpu_capacity - temp_p50[tgt_id]
                    avail_mem = tgt_h.memory_capacity - sum(
                        v.requested_memory for v in host_vms[tgt_id]
                    )

                    if (vm.requested_cpu <= avail_cpu + 1e-7) and (
                        vm.requested_memory <= avail_mem + 1e-7
                    ):
                        # P90 Safety Headroom Check: sum(P90) <= target_headroom * C_host
                        if (temp_p90[tgt_id] + vm_p90) <= (
                            self.sla_target_headroom * tgt_h.cpu_capacity + 1e-7
                        ):
                            # SPECpower incremental power selection
                            inc_power = self._calculate_specpower_increment(
                                tgt_h, temp_p50[tgt_id], vm_p50
                            )
                            if inc_power < min_incremental_power:
                                min_incremental_power = inc_power
                                best_target_id = tgt_id

                if best_target_id is not None:
                    plan_for_src.append(
                        MigrationAction(
                            vm_id=vm.vm_id,
                            source_host_id=src_id,
                            target_host_id=best_target_id,
                            reason="predictive_specpower_consolidation",
                        )
                    )
                    temp_p50[best_target_id] += vm_p50
                    temp_p90[best_target_id] += vm_p90
                else:
                    all_vms_placed = False
                    break

            if all_vms_placed and plan_for_src:
                # 4. Anti-Thrashing Cost-Benefit Gate:
                # Projected Energy Saved by putting src_host to STANDBY over horizon (15 min = 0.25h)
                # Saved energy = (P_idle_src - P_standby_src) * horizon_hours / 1000 kWh
                idle_power_saving_w = max(0.0, src_host.p_idle_watts - src_host.p_standby_watts)
                projected_energy_saving_kwh = (idle_power_saving_w * self.horizon_hours) / 1000.0

                # Migration overhead: N_migrations * migration_energy_kwh
                total_migration_overhead_kwh = len(plan_for_src) * self.migration_energy_kwh

                # Commit only if projected savings substantially exceed migration overhead
                if (
                    projected_energy_saving_kwh
                    > self.migration_penalty_factor * total_migration_overhead_kwh
                ):
                    migrations.extend(plan_for_src)
                    host_p50 = temp_p50
                    host_p90 = temp_p90
                    host_vms[src_id].clear()
                    transitions.append(
                        HostTransitionAction(
                            host_id=src_id,
                            target_state=HostPowerState.STANDBY,
                            reason="predictive_anti_thrashing_standby",
                        )
                    )

        # 5. Check if any previously empty active hosts can safely transition to STANDBY
        for h in active_hosts:
            h_id = h.host_id
            if not host_vms[h_id] and h.state == HostPowerState.ACTIVE:
                # Verify not already transitioned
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
