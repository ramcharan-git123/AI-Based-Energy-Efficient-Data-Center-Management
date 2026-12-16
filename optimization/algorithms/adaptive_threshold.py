"""Adaptive-Threshold + Minimum Migration Time (MMT) Consolidation Baselines (Phase 2 Task 10).

Implements three adaptive-threshold host overload detection algorithms paired with
Minimum Migration Time (MMT) VM selection and Power-Aware Best Fit Decreasing (PABFD)
placement, adapted from Beloglazov & Buyya (2012) for this discrete-step simulator:

1. IQR-MMT (Interquartile Range):
     T_upper(h) = clip(1.0 - s * IQR(U_h), min_upper_threshold, max_upper_threshold)
2. MAD-MMT (Median Absolute Deviation):
     T_upper(h) = clip(1.0 - s * MAD(U_h), min_upper_threshold, max_upper_threshold)
3. LR-MMT (Local Regression / Tricube-Weighted Linear Fit):
     Estimates next-step host utilization u_hat(h, t+1) via tricube-weighted linear
     regression over the last k host utilization observations; flags overload when
     s * u_hat(h, t+1) >= 1.0 (or current u > max_upper_threshold).

Explicit Implementation Assumptions (documented for scientific transparency):
- Because Azure 2019 provides provisioned VM RAM (requested_memory) rather than
  measured dynamic working-set RAM, MMT ranks candidate VMs by smallest requested_memory
  (tie-broken by vm_id for determinism).
- During the initial warm-up steps (< min_history_len observations per host), IQR/MAD/LR
  fall back to a deterministic static upper threshold (warmup_upper_threshold = 0.85).
- Underutilized host consolidation evacuates active hosts below lower_threshold atomically
  (only powering down a host to STANDBY when 100% of its VMs fit safely on other active
  hosts under PABFD without pushing any destination over its adaptive upper threshold).
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from typing import Any

import numpy as np

from optimization.algorithms.base import BaseOptimizer
from optimization.models import HostTransitionAction, MigrationAction, OptimizationPlan
from optimization.multi_objective import MultiObjectiveEvaluator
from simulation.energy.power_models import HostPowerState
from simulation.models.cluster import DataCenterCluster
from simulation.models.host import HostServer
from simulation.models.vm import VirtualMachine


def _tricube_local_regression_next(history: list[float]) -> float:
    """Predict next-step host CPU utilization via tricube-weighted linear regression (LOESS)."""
    n = len(history)
    if n == 0:
        return 0.0
    if n == 1:
        return float(history[0])
    if n == 2:
        return max(0.0, float(2.0 * history[1] - history[0]))

    x = np.arange(1, n + 1, dtype=np.float64)
    y = np.asarray(history, dtype=np.float64)
    # Tricube weights centered at the most recent observation x_n = n
    max_dist = max(1e-9, float(n - 1))
    u = np.clip((n - x) / max_dist, 0.0, 1.0)
    w = (1.0 - u**3) ** 3
    if float(np.sum(w)) <= 1e-12:
        return float(y[-1])

    w_sum = float(np.sum(w))
    x_bar = float(np.sum(w * x) / w_sum)
    y_bar = float(np.sum(w * y) / w_sum)
    denom = float(np.sum(w * (x - x_bar) ** 2))
    if denom <= 1e-12:
        return max(0.0, y_bar)
    slope = float(np.sum(w * (x - x_bar) * (y - y_bar)) / denom)
    intercept = y_bar - slope * x_bar
    pred_next = intercept + slope * float(n + 1)
    return max(0.0, float(pred_next))


class _AdaptiveThresholdMMTBase(BaseOptimizer):
    """Shared MMT + PABFD consolidation engine for IQR-MMT, MAD-MMT, and LR-MMT."""

    def __init__(
        self,
        name: str,
        safety_parameter: float,
        lower_threshold: float = 0.20,
        history_window: int = 10,
        min_history_len: int = 3,
        warmup_upper_threshold: float = 0.85,
        min_upper_threshold: float = 0.50,
        max_upper_threshold: float = 0.95,
        evaluator: MultiObjectiveEvaluator | None = None,
    ) -> None:
        super().__init__(name=name, evaluator=evaluator)
        self.safety_parameter = float(safety_parameter)
        self.lower_threshold = float(lower_threshold)
        self.history_window = int(history_window)
        self.min_history_len = int(min_history_len)
        self.warmup_upper_threshold = float(warmup_upper_threshold)
        self.min_upper_threshold = float(min_upper_threshold)
        self.max_upper_threshold = float(max_upper_threshold)
        self._host_util_history: dict[str, deque[float]] = defaultdict(
            lambda: deque(maxlen=self.history_window)
        )

    def reset_state(self) -> None:
        """Clear accumulated per-host CPU utilization history between independent runs."""
        self._host_util_history.clear()

    def _compute_host_overload_and_threshold(
        self, host_id: str, current_util: float
    ) -> tuple[bool, float]:
        """Return (is_overloaded, effective_upper_threshold) for host_id."""
        raise NotImplementedError

    @staticmethod
    def _incremental_power_watts(host: HostServer, current_u: float, add_u: float) -> float:
        u0 = min(1.0, max(0.0, current_u))
        u1 = min(1.0, max(0.0, current_u + add_u))
        if host.power_profile is not None:
            return max(0.0, host.power_profile.get_power_at_load(u1) - host.power_profile.get_power_at_load(u0))
        p0 = host.p_idle_watts + (host.p_max_watts - host.p_idle_watts) * (2.0 * u0 - u0**1.4)
        p1 = host.p_idle_watts + (host.p_max_watts - host.p_idle_watts) * (2.0 * u1 - u1**1.4)
        return max(0.0, p1 - p0)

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

        active_hosts = sorted(
            [h for h in cluster.hosts.values() if h.state == HostPowerState.ACTIVE],
            key=lambda h: h.host_id,
        )
        standby_hosts = sorted(
            [h for h in cluster.hosts.values() if h.state == HostPowerState.STANDBY],
            key=lambda h: h.host_id,
        )

        # Record strictly causal current utilization at decision time t for every ACTIVE host
        host_util: dict[str, float] = {}
        host_upper_thr: dict[str, float] = {}
        host_overloaded: dict[str, bool] = {}
        for h in active_hosts:
            u_cur = float(h.get_current_cpu_utilization())
            self._host_util_history[h.host_id].append(u_cur)
            host_util[h.host_id] = u_cur
            is_ovl, thr = self._compute_host_overload_and_threshold(h.host_id, u_cur)
            host_overloaded[h.host_id] = is_ovl
            host_upper_thr[h.host_id] = thr

        host_cpu_alloc: dict[str, float] = {h.host_id: h.get_cpu_allocated() for h in active_hosts}
        host_mem_alloc: dict[str, float] = {h.host_id: h.get_memory_allocated() for h in active_hosts}
        host_vms: dict[str, list[VirtualMachine]] = {
            h.host_id: list(h.allocated_vms.values()) for h in active_hosts
        }
        evacuated_hosts: set[str] = set()
        woken_hosts: set[str] = set()
        attempted_placements = 0
        feasible_placements = 0

        def _can_place(
            tgt_h: HostServer,
            vm: VirtualMachine,
            cpu_alloc_map: dict[str, float],
            mem_alloc_map: dict[str, float],
            util_map: dict[str, float],
        ) -> bool:
            t_id = tgt_h.host_id
            if t_id in evacuated_hosts or tgt_h.state != HostPowerState.ACTIVE:
                return False
            if vm.requested_cpu > tgt_h.cpu_capacity + 1e-7:
                return False
            max_cpu_alloc = tgt_h.cpu_capacity * max(1.0, tgt_h.cpu_overcommit_ratio)
            if cpu_alloc_map[t_id] + vm.requested_cpu > max_cpu_alloc + 1e-7:
                return False
            if mem_alloc_map[t_id] + vm.requested_memory > tgt_h.memory_capacity + 1e-7:
                return False
            add_u = vm.effective_cpu_demand / max(1e-7, tgt_h.cpu_capacity)
            thr = host_upper_thr.get(t_id, self.warmup_upper_threshold)
            return (util_map[t_id] + add_u <= thr + 1e-7) or (
                util_map[t_id] == 0.0 and add_u <= 1.0 + 1e-7
            )

        # 1. Overload Relief via MMT (smallest requested_memory first) + PABFD placement
        for src_h in active_hosts:
            src_id = src_h.host_id
            if not host_overloaded[src_id]:
                continue
            src_thr = host_upper_thr[src_id]
            # MMT: smallest RAM footprint first, deterministic tie-break on vm_id
            mmt_candidates = sorted(
                list(host_vms[src_id]),
                key=lambda v: (v.requested_memory, v.vm_id),
            )
            for vm in mmt_candidates:
                if host_util[src_id] <= src_thr + 1e-7:
                    break
                attempted_placements += 1
                best_tgt: HostServer | None = None
                best_delta_p = float("inf")
                for tgt_h in active_hosts:
                    if tgt_h.host_id == src_id:
                        continue
                    if _can_place(tgt_h, vm, host_cpu_alloc, host_mem_alloc, host_util):
                        add_u = vm.effective_cpu_demand / max(1e-7, tgt_h.cpu_capacity)
                        dp = self._incremental_power_watts(tgt_h, host_util[tgt_h.host_id], add_u)
                        if dp < best_delta_p - 1e-9:
                            best_delta_p = dp
                            best_tgt = tgt_h

                if best_tgt is not None:
                    feasible_placements += 1
                    t_id = best_tgt.host_id
                    migrations.append(
                        MigrationAction(
                            vm_id=vm.vm_id,
                            source_host_id=src_id,
                            target_host_id=t_id,
                            reason=f"{self.name.lower().replace(' ', '_')}_overload_mmt",
                        )
                    )
                    src_delta_u = vm.effective_cpu_demand / max(1e-7, src_h.cpu_capacity)
                    tgt_delta_u = vm.effective_cpu_demand / max(1e-7, best_tgt.cpu_capacity)
                    host_util[src_id] = max(0.0, host_util[src_id] - src_delta_u)
                    host_util[t_id] += tgt_delta_u
                    host_cpu_alloc[src_id] -= vm.requested_cpu
                    host_mem_alloc[src_id] -= vm.requested_memory
                    host_cpu_alloc[t_id] += vm.requested_cpu
                    host_mem_alloc[t_id] += vm.requested_memory
                    host_vms[src_id].remove(vm)
                    host_vms[t_id].append(vm)
                elif standby_hosts:
                    wake_h = standby_hosts.pop(0)
                    woken_hosts.add(wake_h.host_id)
                    transitions.append(
                        HostTransitionAction(
                            host_id=wake_h.host_id,
                            target_state=HostPowerState.ACTIVE,
                            reason=f"{self.name.lower().replace(' ', '_')}_wakeup",
                        )
                    )
                    break

        # 2. Underutilized Host Atomic Evacuation (PABFD) -> STANDBY
        underutilized = sorted(
            [
                h
                for h in active_hosts
                if h.host_id not in evacuated_hosts
                and host_vms[h.host_id]
                and host_util[h.host_id] < self.lower_threshold
            ],
            key=lambda h: (host_util[h.host_id], len(host_vms[h.host_id]), h.host_id),
        )
        for src_h in underutilized:
            src_id = src_h.host_id
            if not host_vms[src_id] or host_util[src_id] >= self.lower_threshold:
                continue
            temp_cpu = dict(host_cpu_alloc)
            temp_mem = dict(host_mem_alloc)
            temp_util = dict(host_util)
            temp_moves: list[tuple[VirtualMachine, HostServer]] = []
            feasible_all = True

            # Place largest VMs first (BFD order) onto minimum incremental-power hosts
            for vm in sorted(host_vms[src_id], key=lambda v: (-v.effective_cpu_demand, v.vm_id)):
                attempted_placements += 1
                best_tgt = None
                best_dp = float("inf")
                for tgt_h in active_hosts:
                    if tgt_h.host_id == src_id or tgt_h.host_id in evacuated_hosts:
                        continue
                    if _can_place(tgt_h, vm, temp_cpu, temp_mem, temp_util):
                        add_u = vm.effective_cpu_demand / max(1e-7, tgt_h.cpu_capacity)
                        dp = self._incremental_power_watts(tgt_h, temp_util[tgt_h.host_id], add_u)
                        if dp < best_dp - 1e-9:
                            best_dp = dp
                            best_tgt = tgt_h
                if best_tgt is None:
                    feasible_all = False
                    break
                feasible_placements += 1
                t_id = best_tgt.host_id
                temp_cpu[t_id] += vm.requested_cpu
                temp_mem[t_id] += vm.requested_memory
                temp_util[t_id] += vm.effective_cpu_demand / max(1e-7, best_tgt.cpu_capacity)
                temp_moves.append((vm, best_tgt))

            if feasible_all and temp_moves:
                for vm, tgt_h in temp_moves:
                    t_id = tgt_h.host_id
                    migrations.append(
                        MigrationAction(
                            vm_id=vm.vm_id,
                            source_host_id=src_id,
                            target_host_id=t_id,
                            reason=f"{self.name.lower().replace(' ', '_')}_consolidation",
                        )
                    )
                    host_cpu_alloc[src_id] -= vm.requested_cpu
                    host_mem_alloc[src_id] -= vm.requested_memory
                    host_cpu_alloc[t_id] += vm.requested_cpu
                    host_mem_alloc[t_id] += vm.requested_memory
                    host_util[t_id] += vm.effective_cpu_demand / max(1e-7, tgt_h.cpu_capacity)
                    host_vms[src_id].remove(vm)
                    host_vms[t_id].append(vm)
                host_util[src_id] = 0.0
                evacuated_hosts.add(src_id)
                transitions.append(
                    HostTransitionAction(
                        host_id=src_id,
                        target_state=HostPowerState.STANDBY,
                        reason=f"{self.name.lower().replace(' ', '_')}_evacuated_standby",
                    )
                )

        # 3. Power down any already-empty ACTIVE host
        for h in active_hosts:
            if h.host_id not in evacuated_hosts and not host_vms[h.host_id]:
                evacuated_hosts.add(h.host_id)
                transitions.append(
                    HostTransitionAction(
                        host_id=h.host_id,
                        target_state=HostPowerState.STANDBY,
                        reason=f"{self.name.lower().replace(' ', '_')}_empty_standby",
                    )
                )

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        return OptimizationPlan(
            migrations=migrations,
            transitions=transitions,
            execution_time_ms=round(elapsed_ms, 4),
            metadata={
                "algorithm_name": self.name,
                "step_index": step_index,
                "attempted_placements": attempted_placements,
                "feasible_placements": feasible_placements,
                "predicted_overloaded_hosts": sum(1 for v in host_overloaded.values() if v),
                "safety_parameter": self.safety_parameter,
                "lower_threshold": self.lower_threshold,
            },
        )


class IQRMMTOptimizer(_AdaptiveThresholdMMTBase):
    """Interquartile Range (IQR) Adaptive Threshold + MMT Optimizer."""

    def __init__(
        self,
        safety_parameter: float = 1.5,
        lower_threshold: float = 0.20,
        history_window: int = 10,
        evaluator: MultiObjectiveEvaluator | None = None,
    ) -> None:
        super().__init__(
            name="IQR-MMT",
            safety_parameter=safety_parameter,
            lower_threshold=lower_threshold,
            history_window=history_window,
            evaluator=evaluator,
        )

    def _compute_host_overload_and_threshold(
        self, host_id: str, current_util: float
    ) -> tuple[bool, float]:
        hist = list(self._host_util_history[host_id])
        if len(hist) < self.min_history_len:
            thr = self.warmup_upper_threshold
        else:
            q1, q3 = np.percentile(np.asarray(hist, dtype=np.float64), [25.0, 75.0])
            iqr = float(q3 - q1)
            thr = float(
                np.clip(
                    1.0 - self.safety_parameter * iqr,
                    self.min_upper_threshold,
                    self.max_upper_threshold,
                )
            )
        return current_util > thr + 1e-7, thr


class MADMMTOptimizer(_AdaptiveThresholdMMTBase):
    """Median Absolute Deviation (MAD) Adaptive Threshold + MMT Optimizer."""

    def __init__(
        self,
        safety_parameter: float = 2.5,
        lower_threshold: float = 0.20,
        history_window: int = 10,
        evaluator: MultiObjectiveEvaluator | None = None,
    ) -> None:
        super().__init__(
            name="MAD-MMT",
            safety_parameter=safety_parameter,
            lower_threshold=lower_threshold,
            history_window=history_window,
            evaluator=evaluator,
        )

    def _compute_host_overload_and_threshold(
        self, host_id: str, current_util: float
    ) -> tuple[bool, float]:
        hist = list(self._host_util_history[host_id])
        if len(hist) < self.min_history_len:
            thr = self.warmup_upper_threshold
        else:
            arr = np.asarray(hist, dtype=np.float64)
            med = float(np.median(arr))
            mad = float(np.median(np.abs(arr - med)))
            thr = float(
                np.clip(
                    1.0 - self.safety_parameter * mad,
                    self.min_upper_threshold,
                    self.max_upper_threshold,
                )
            )
        return current_util > thr + 1e-7, thr


class LRMMTOptimizer(_AdaptiveThresholdMMTBase):
    """Local Regression (Tricube LOESS) Overload Detection + MMT Optimizer."""

    def __init__(
        self,
        safety_parameter: float = 1.2,
        lower_threshold: float = 0.20,
        history_window: int = 10,
        evaluator: MultiObjectiveEvaluator | None = None,
    ) -> None:
        super().__init__(
            name="LR-MMT",
            safety_parameter=safety_parameter,
            lower_threshold=lower_threshold,
            history_window=history_window,
            evaluator=evaluator,
        )

    def _compute_host_overload_and_threshold(
        self, host_id: str, current_util: float
    ) -> tuple[bool, float]:
        hist = list(self._host_util_history[host_id])
        if len(hist) < self.min_history_len:
            thr = self.warmup_upper_threshold
            return current_util > thr + 1e-7, thr

        pred_next = _tricube_local_regression_next(hist)
        eff_thr = float(
            np.clip(
                1.0 / max(1e-6, self.safety_parameter),
                self.min_upper_threshold,
                self.max_upper_threshold,
            )
        )
        is_ovl = (self.safety_parameter * pred_next >= 1.0 - 1e-7) or (
            current_util > self.max_upper_threshold + 1e-7
        )
        return is_ovl, eff_thr
