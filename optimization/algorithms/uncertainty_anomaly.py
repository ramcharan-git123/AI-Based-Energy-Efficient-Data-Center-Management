"""Uncertainty-Aware, Anomaly-Informed Multi-Objective Consolidation Optimizer (Phase 2 Task 8).

Combines:
1. Multi-horizon workload forecasts (h=1, h=3, h=6) from Task 7's unified prediction contract.
2. Calibrated conformal prediction intervals (Split-Conformal, CQR, or Hybrid SC-Normal/CQR-Anomaly).
3. Causal anomaly severity, anomaly flags, and surge/drop directions from Task 6.
4. Verified Dell PowerEdge R640 SPECpower non-linear power interpolation (55W idle / 469W peak).
5. Strict separate CPU (explicit overcommit) and RAM (strict zero overcommit) constraints.
6. Transparent normalized multi-objective evaluation with anti-thrashing & anti-ping-pong guards.

Strictly preserves all simulation invariants:
- Never places VMs on STANDBY, LOW_POWER, OFF, or STARTING hosts.
- Never transitions non-empty hosts to inactive states.
- Accounts for host startup latency (60s STARTING) and migration energy (0.0005 kWh).
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from ml.forecasting.integration import UnifiedPredictionRecord
from optimization.algorithms.base import BaseOptimizer
from optimization.models import (
    HostTransitionAction,
    MigrationAction,
    OptimizationPlan,
)
from optimization.multi_objective import MultiObjectiveEvaluator
from simulation.energy.power_models import HostPowerState
from simulation.models.cluster import DataCenterCluster
from simulation.models.host import HostServer
from simulation.models.vm import VirtualMachine

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class UncertaintyAnomalyConfig:
    """Explicit, serializable configuration for UncertaintyAnomalyOptimizer."""

    # Component toggles (used directly by the 4-variant ablation study)
    use_uncertainty: bool = True
    use_anomaly: bool = True

    # Calibration interval strategy: "split_conformal", "cqr", or "hybrid_anomaly_cqr"
    interval_strategy: str = "hybrid_anomaly_cqr"
    nominal_coverage: float = 0.90

    # Multi-horizon conservative envelope weights for (h=1, h=3, h=6)
    horizon_weights: tuple[float, float, float] = (1.0, 0.95, 0.90)

    # Operational safety & consolidation parameters (tuned strictly on Validation)
    cpu_safety_margin: float = 0.85
    consolidation_threshold: float = 0.35
    anomaly_risk_threshold: float = 0.40
    anomaly_margin_scale: float = 0.35
    anomaly_host_severity_cap: float = 1.50
    anomaly_drop_hold: bool = True

    # Anti-thrashing & anti-ping-pong parameters
    migration_penalty_factor: float = 1.25
    horizon_hours: float = 0.50  # 30-minute amortization matching h=6
    migration_energy_kwh: float = 0.0005
    cooldown_steps: int = 2
    fallback_uncertainty_buffer: float = 0.15

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class UncertaintyAnomalyOptimizer(BaseOptimizer):
    """Proposed Uncertainty-Aware, Anomaly-Informed Multi-Objective Consolidation Optimizer."""

    def __init__(
        self,
        config: UncertaintyAnomalyConfig | None = None,
        evaluator: MultiObjectiveEvaluator | None = None,
        name: str = "Uncertainty-Aware Anomaly-Informed (Proposed)",
    ) -> None:
        super().__init__(name=name, evaluator=evaluator)
        self.config = config or UncertaintyAnomalyConfig()
        # Track last migration step per VM for anti-ping-pong cooldown (reset per simulation run)
        self._last_migrated_step: dict[str, int] = {}

    def reset_state(self) -> None:
        """Reset per-run stateful trackers (e.g., migration cooldowns)."""
        self._last_migrated_step.clear()

    @staticmethod
    def _is_valid_number(val: Any) -> bool:
        try:
            f = float(val)
            return math.isfinite(f)
        except (TypeError, ValueError):
            return False

    def _compute_vm_demands_and_risk(
        self,
        vms: dict[str, VirtualMachine],
        workload_context: dict[str, Any] | None,
    ) -> tuple[dict[str, float], dict[str, float], dict[str, dict[str, Any]]]:
        """Compute expected CPU demand, conservative safe CPU demand, and anomaly context per VM.

        Expected demand (cores): drives SPECpower incremental energy estimation.
        Safe demand (cores): incorporates multi-horizon calibrated uncertainty bounds and
        causal anomaly risk margins for proactive SLA headroom protection.
        """
        cfg = self.config
        ctx = workload_context or {}

        # Multi-horizon prediction maps: {horizon_steps: {vm_id: UnifiedPredictionRecord}}
        # Support both primary method map and optional secondary CQR map for hybrid_anomaly_cqr
        mh_primary: dict[int, dict[str, UnifiedPredictionRecord]] = ctx.get(
            "multi_horizon_predictions", {}
        )
        mh_cqr: dict[int, dict[str, UnifiedPredictionRecord]] = ctx.get(
            "multi_horizon_cqr_predictions", {}
        )
        h_weights = {
            1: cfg.horizon_weights[0],
            3: cfg.horizon_weights[1],
            6: cfg.horizon_weights[2],
        }

        expected_demands: dict[str, float] = {}
        safe_demands: dict[str, float] = {}
        risk_meta: dict[str, dict[str, Any]] = {}

        for vm_id, vm in vms.items():
            current_u_pct = float(np.clip(vm.current_cpu_utilization * 100.0, 0.0, 100.0))

            rec_h1 = mh_primary.get(1, {}).get(vm_id)
            rec_h3 = mh_primary.get(3, {}).get(vm_id)
            rec_h6 = mh_primary.get(6, {}).get(vm_id)

            # Extract causal anomaly signals strictly at decision time t (from h1 record if available)
            anom_rec = rec_h1 or rec_h3 or rec_h6
            if cfg.use_anomaly and anom_rec is not None:
                sev = (
                    float(anom_rec.combined_anomaly_severity)
                    if self._is_valid_number(anom_rec.combined_anomaly_severity)
                    else 0.0
                )
                sev = min(1.0, max(0.0, sev))
                anom_flag = bool(anom_rec.anomaly_flag) or (sev >= cfg.anomaly_risk_threshold)
                anom_dir = str(anom_rec.anomaly_direction or "normal")
            else:
                sev = 0.0
                anom_flag = False
                anom_dir = "normal"

            # Expected CPU% from h=1 forecast (or defensive fallback to current observed CPU%)
            if rec_h1 is not None and self._is_valid_number(rec_h1.predicted_cpu):
                exp_u_pct = min(100.0, max(0.0, float(rec_h1.predicted_cpu)))
            else:
                exp_u_pct = current_u_pct

            # Multi-horizon conservative envelope
            horizon_candidates: list[float] = []
            width_candidates: list[float] = []

            use_cqr_for_vm = (
                cfg.interval_strategy == "cqr"
                or (cfg.interval_strategy == "hybrid_anomaly_cqr" and anom_flag)
            )

            for h_step, w_h in h_weights.items():
                src_map = mh_cqr.get(h_step, {}) if (use_cqr_for_vm and mh_cqr.get(h_step)) else mh_primary.get(h_step, {})
                rec = src_map.get(vm_id) or mh_primary.get(h_step, {}).get(vm_id)
                if rec is None:
                    continue
                if cfg.use_uncertainty and self._is_valid_number(rec.upper_bound):
                    bound_val = min(100.0, max(0.0, float(rec.upper_bound)))
                    lo_val = (
                        min(bound_val, max(0.0, float(rec.lower_bound)))
                        if self._is_valid_number(rec.lower_bound)
                        else exp_u_pct
                    )
                    width_candidates.append(max(0.0, bound_val - lo_val))
                    horizon_candidates.append(w_h * bound_val)
                elif self._is_valid_number(rec.predicted_cpu):
                    horizon_candidates.append(w_h * min(100.0, max(0.0, float(rec.predicted_cpu))))

            if horizon_candidates:
                safe_u_pct = max(exp_u_pct, max(horizon_candidates))
                unc_width = max(width_candidates) if width_candidates else 0.0
            else:
                # Missing forecast fallback: strictly causal current reading + optional buffer
                unc_width = (
                    current_u_pct * cfg.fallback_uncertainty_buffer
                    if cfg.use_uncertainty
                    else 0.0
                )
                safe_u_pct = min(100.0, current_u_pct + unc_width)

            # Anomaly-informed safety margin:
            # Task 7 proved anomaly-flagged rows suffer 3x-5x higher forecast error and 20-27%
            # upper-bound misses; amplify margin proportionally to anomaly severity & uncertainty width.
            if cfg.use_anomaly and anom_flag:
                # Base width fallback if use_uncertainty=False (e.g. ablation variant without uncertainty)
                eff_scale_base = unc_width if unc_width > 1.0 else max(15.0, 0.5 * exp_u_pct)
                # Stronger protection for upward surges/general anomalies than isolated drops
                dir_mult = 1.0 if anom_dir != "drop" else 0.35
                anom_extra_pct = cfg.anomaly_margin_scale * sev * eff_scale_base * dir_mult
                safe_u_pct = min(100.0, safe_u_pct + anom_extra_pct)

            expected_demands[vm_id] = vm.requested_cpu * (exp_u_pct / 100.0)
            safe_demands[vm_id] = vm.requested_cpu * (safe_u_pct / 100.0)
            risk_meta[vm_id] = {
                "expected_cpu_pct": exp_u_pct,
                "safe_cpu_pct": safe_u_pct,
                "uncertainty_width_pct": unc_width,
                "anomaly_severity": sev,
                "anomaly_flag": anom_flag,
                "anomaly_direction": anom_dir,
                "used_cqr_fallback": use_cqr_for_vm,
            }

        return expected_demands, safe_demands, risk_meta

    @staticmethod
    def _host_power_watts(host: HostServer, cpu_demand: float) -> float:
        """Evaluate host power strictly through the attached SPECpower profile (zero duplication)."""
        u = min(1.0, max(0.0, cpu_demand / max(1e-7, host.cpu_capacity)))
        if host.power_profile is not None:
            return host.power_profile.get_power_at_load(u)
        return host.p_idle_watts + (host.p_max_watts - host.p_idle_watts) * (
            2.0 * u - (u**1.4)
        )

    def _cluster_window_energy_ref(self, cluster: DataCenterCluster) -> float:
        """Compute canonical decision-window energy reference E_win,ref (kWh).

        Normalizes single-window (cfg.horizon_hours, default 0.50h = 30 min) energy terms
        consistently across both incremental VM placement and Phase 3 host evacuation:
            E_win,ref = max(1e-4, sum(h.p_idle_watts for h in cluster) * horizon_hours / 1000)
        """
        return max(
            1e-4,
            sum(h.p_idle_watts for h in cluster.hosts.values())
            * self.config.horizon_hours
            / 1000.0,
        )

    def _incremental_placement_score(
        self,
        tgt_host: HostServer,
        cur_exp_demand: float,
        cur_safe_demand: float,
        cur_anom_sev: float,
        vm_exp: float,
        vm_safe: float,
        vm_anom_sev: float,
        window_e_ref_kwh: float | None = None,
    ) -> float:
        """Normalized online incremental placement cost on the 30-minute decision window (lower is better).

        Uses the same decision-window energy reference E_win,ref as Phase 3 evacuation gating
        (never full-experiment refs.e_ref_kwh), keeping energy and SLA risk on consistent scales.
        """
        p_before = self._host_power_watts(tgt_host, cur_exp_demand)
        p_after = self._host_power_watts(tgt_host, cur_exp_demand + vm_exp)
        delta_energy_kwh = max(0.0, (p_after - p_before) * self.config.horizon_hours / 1000.0)

        w = self.evaluator.weights
        refs = self.evaluator.references
        eff_window_e_ref = (
            max(1e-4, float(window_e_ref_kwh))
            if window_e_ref_kwh is not None
            else max(1e-4, (tgt_host.p_idle_watts * self.config.horizon_hours) / 1000.0)
        )
        norm_e = delta_energy_kwh / eff_window_e_ref

        # Headroom risk term: penalize placing near cpu_safety_margin ceiling
        post_safe_ratio = (cur_safe_demand + vm_safe) / max(1e-7, tgt_host.cpu_capacity)
        risk_excess = max(0.0, post_safe_ratio - 0.70 * self.config.cpu_safety_margin)
        # Co-location anomaly risk penalty when stacking anomalous VMs together
        coloc_anom_risk = (
            cur_anom_sev * vm_anom_sev if (self.config.use_anomaly and vm_anom_sev > 0.0) else 0.0
        )
        norm_sla_risk = (risk_excess + 0.5 * coloc_anom_risk) / max(1e-4, refs.sla_ref_magnitude)

        return float(w.w_energy * norm_e + w.w_sla * norm_sla_risk)

    def optimize_step(
        self,
        cluster: DataCenterCluster,
        step_index: int,
        vms: dict[str, VirtualMachine],
        workload_context: dict[str, Any] | None = None,
    ) -> OptimizationPlan:
        """Compute uncertainty-aware, anomaly-informed migrations & power transitions."""
        t0 = time.perf_counter()
        cfg = self.config

        exp_map, safe_map, risk_meta = self._compute_vm_demands_and_risk(vms, workload_context)

        active_hosts = sorted(
            [h for h in cluster.hosts.values() if h.state == HostPowerState.ACTIVE],
            key=lambda h: h.host_id,
        )
        standby_hosts = sorted(
            [h for h in cluster.hosts.values() if h.state == HostPowerState.STANDBY],
            key=lambda h: h.host_id,
        )
        total_hosts = max(1, len(cluster.hosts))
        cluster_window_e_ref = self._cluster_window_energy_ref(cluster)

        # Cumulative host state trackers (preventing capacity oversubscription & VM stranding)
        host_vms: dict[str, list[VirtualMachine]] = {
            h.host_id: list(h.allocated_vms.values()) for h in cluster.hosts.values()
        }
        host_cpu_alloc: dict[str, float] = {
            h.host_id: h.get_cpu_allocated() for h in cluster.hosts.values()
        }
        host_mem_alloc: dict[str, float] = {
            h.host_id: h.get_memory_allocated() for h in cluster.hosts.values()
        }
        host_exp: dict[str, float] = {
            h.host_id: sum(exp_map.get(v.vm_id, v.effective_cpu_demand) for v in host_vms[h.host_id])
            for h in cluster.hosts.values()
        }
        host_safe: dict[str, float] = {
            h.host_id: sum(safe_map.get(v.vm_id, v.effective_cpu_demand) for v in host_vms[h.host_id])
            for h in cluster.hosts.values()
        }
        host_anom_sev: dict[str, float] = {
            h.host_id: sum(risk_meta.get(v.vm_id, {}).get("anomaly_severity", 0.0) for v in host_vms[h.host_id])
            for h in cluster.hosts.values()
        }

        migrations: list[MigrationAction] = []
        transitions: list[HostTransitionAction] = []
        evacuated_hosts: set[str] = set()
        woken_hosts: set[str] = set()
        attempted_placements = 0
        feasible_placements = 0
        anomaly_protected_hosts = 0

        def _can_place(
            tgt_h: HostServer,
            vm: VirtualMachine,
            vm_safe: float,
            vm_anom_sev: float,
            cpu_alloc_m: dict[str, float],
            mem_alloc_m: dict[str, float],
            safe_m: dict[str, float],
            anom_m: dict[str, float],
            is_emergency_relief: bool = False,
        ) -> bool:
            tid = tgt_h.host_id
            # Hard invariant 1: only ACTIVE non-evacuated hosts may receive VMs (never STARTING/STANDBY/OFF)
            if tgt_h.state != HostPowerState.ACTIVE or tid in evacuated_hosts:
                return False
            # Hard invariant 2: single VM cannot exceed physical host cores or RAM
            if vm.requested_cpu > tgt_h.cpu_capacity + 1e-7:
                return False
            if vm.requested_memory > tgt_h.memory_capacity + 1e-7:
                return False
            # Hard invariant 3: explicit CPU overcommit & strict zero RAM overcommit
            max_cpu_alloc = tgt_h.cpu_capacity * max(1.0, tgt_h.cpu_overcommit_ratio)
            if cpu_alloc_m[tid] + vm.requested_cpu > max_cpu_alloc + 1e-7:
                return False
            if mem_alloc_m[tid] + vm.requested_memory > tgt_h.memory_capacity + 1e-7:
                return False
            # Soft-hard safety invariant 4: conservative uncertainty+anomaly CPU headroom
            if safe_m[tid] + vm_safe > cfg.cpu_safety_margin * tgt_h.cpu_capacity + 1e-7:
                return False
            # Anomaly co-location cap during routine consolidation (relaxed for emergency overload relief)
            if (
                not is_emergency_relief
                and cfg.use_anomaly
                and vm_anom_sev >= cfg.anomaly_risk_threshold
                and (anom_m[tid] + vm_anom_sev) > cfg.anomaly_host_severity_cap + 1e-7
            ):
                return False
            return True

        # ------------------------------------------------------------------
        # Phase 1: Proactive Uncertainty & Anomaly-Informed Overload Relief
        # ------------------------------------------------------------------
        predicted_overloaded_hosts = 0
        for src_h in active_hosts:
            sid = src_h.host_id
            safe_cap = cfg.cpu_safety_margin * src_h.cpu_capacity
            if host_safe[sid] <= safe_cap + 1e-7:
                continue
            predicted_overloaded_hosts += 1

            # Prioritize moving highest-risk / surging anomalous VMs off overloaded host
            src_vms_sorted = sorted(
                list(host_vms[sid]),
                key=lambda v: (
                    1 if risk_meta.get(v.vm_id, {}).get("anomaly_flag", False) else 0,
                    safe_map.get(v.vm_id, v.effective_cpu_demand),
                    v.vm_id,
                ),
                reverse=True,
            )

            for vm in src_vms_sorted:
                if host_safe[sid] <= safe_cap + 1e-7:
                    break
                vm_exp = exp_map.get(vm.vm_id, vm.effective_cpu_demand)
                vm_safe = safe_map.get(vm.vm_id, vm.effective_cpu_demand)
                vm_sev = risk_meta.get(vm.vm_id, {}).get("anomaly_severity", 0.0)

                attempted_placements += 1
                best_tgt_id: str | None = None
                best_cost = float("inf")
                for tgt_h in active_hosts:
                    tid = tgt_h.host_id
                    if tid == sid:
                        continue
                    if _can_place(
                        tgt_h,
                        vm,
                        vm_safe,
                        vm_sev,
                        host_cpu_alloc,
                        host_mem_alloc,
                        host_safe,
                        host_anom_sev,
                        is_emergency_relief=True,
                    ):
                        cost = self._incremental_placement_score(
                            tgt_h,
                            host_exp[tid],
                            host_safe[tid],
                            host_anom_sev[tid],
                            vm_exp,
                            vm_safe,
                            vm_sev,
                            window_e_ref_kwh=cluster_window_e_ref,
                        )
                        if cost < best_cost:
                            best_cost = cost
                            best_tgt_id = tid

                if best_tgt_id is not None:
                    feasible_placements += 1
                    migrations.append(
                        MigrationAction(
                            vm_id=vm.vm_id,
                            source_host_id=sid,
                            target_host_id=best_tgt_id,
                            reason="uncertainty_anomaly_overload_relief",
                        )
                    )
                    self._last_migrated_step[vm.vm_id] = step_index
                    host_vms[sid].remove(vm)
                    host_vms[best_tgt_id].append(vm)
                    host_cpu_alloc[sid] -= vm.requested_cpu
                    host_mem_alloc[sid] -= vm.requested_memory
                    host_exp[sid] = max(0.0, host_exp[sid] - vm_exp)
                    host_safe[sid] = max(0.0, host_safe[sid] - vm_safe)
                    host_anom_sev[sid] = max(0.0, host_anom_sev[sid] - vm_sev)

                    host_cpu_alloc[best_tgt_id] += vm.requested_cpu
                    host_mem_alloc[best_tgt_id] += vm.requested_memory
                    host_exp[best_tgt_id] += vm_exp
                    host_safe[best_tgt_id] += vm_safe
                    host_anom_sev[best_tgt_id] += vm_sev
                elif standby_hosts:
                    # Wake 1 standby host proactively (enters STARTING for 60s; available next step)
                    wake_h = standby_hosts.pop(0)
                    woken_hosts.add(wake_h.host_id)
                    transitions.append(
                        HostTransitionAction(
                            host_id=wake_h.host_id,
                            target_state=HostPowerState.ACTIVE,
                            reason="uncertainty_anomaly_proactive_wakeup",
                        )
                    )
                    break

        # ------------------------------------------------------------------
        # Phase 2: Cluster-Wide Proactive Wakeup Before Aggregate Surge
        # ------------------------------------------------------------------
        total_active_cap = sum(h.cpu_capacity for h in active_hosts)
        total_safe_demand = sum(host_safe[h.host_id] for h in active_hosts)
        if total_active_cap > 0 and not woken_hosts:
            if (total_safe_demand / total_active_cap) > cfg.cpu_safety_margin and standby_hosts:
                wake_h = standby_hosts.pop(0)
                woken_hosts.add(wake_h.host_id)
                transitions.append(
                    HostTransitionAction(
                        host_id=wake_h.host_id,
                        target_state=HostPowerState.ACTIVE,
                        reason="cluster_headroom_proactive_wakeup",
                    )
                )

        # ------------------------------------------------------------------
        # Phase 3: Multi-Objective Atomic Consolidation & Anti-Thrashing Gate
        # ------------------------------------------------------------------
        underutilized = sorted(
            [
                h
                for h in active_hosts
                if h.host_id not in evacuated_hosts
                and host_vms[h.host_id]
                and (host_exp[h.host_id] / max(1e-7, h.cpu_capacity)) < cfg.consolidation_threshold
            ],
            key=lambda h: (host_exp[h.host_id], len(host_vms[h.host_id]), -active_hosts.index(h)),
        )

        projected_savings_total_kwh = 0.0
        for src_h in underutilized:
            sid = src_h.host_id
            vms_on_src = list(host_vms[sid])
            if not vms_on_src:
                continue

            # Anomaly-informed consolidation guard: defer shutting down hosts with anomalous drops
            # or active high-severity anomalies to prevent costly shutdown -> 60s boot thrashing.
            if cfg.use_anomaly and cfg.anomaly_drop_hold:
                has_protected_anom = any(
                    risk_meta.get(v.vm_id, {}).get("anomaly_flag", False)
                    and (
                        risk_meta.get(v.vm_id, {}).get("anomaly_direction") == "drop"
                        or risk_meta.get(v.vm_id, {}).get("anomaly_severity", 0.0)
                        >= cfg.anomaly_risk_threshold
                    )
                    for v in vms_on_src
                )
                if has_protected_anom:
                    anomaly_protected_hosts += 1
                    continue

            # Cooldown anti-ping-pong guard: skip evacuating if a hosted VM was just migrated
            if cfg.cooldown_steps > 0 and any(
                (step_index - self._last_migrated_step.get(v.vm_id, -999)) <= cfg.cooldown_steps
                for v in vms_on_src
            ):
                continue

            vms_to_move = sorted(
                vms_on_src,
                key=lambda v: (safe_map.get(v.vm_id, v.effective_cpu_demand), v.requested_memory),
                reverse=True,
            )
            candidate_targets = [
                h
                for h in active_hosts
                if h.host_id != sid
                and h.host_id not in evacuated_hosts
                and len(host_vms[h.host_id]) > 0
            ]
            # Fast necessary condition: combined free RAM across targets must hold source host's VMs
            total_target_free_ram = sum(
                max(0.0, h.memory_capacity - host_mem_alloc[h.host_id]) for h in candidate_targets
            )
            if not candidate_targets or host_mem_alloc[sid] > total_target_free_ram + 1e-7:
                continue

            temp_cpu = dict(host_cpu_alloc)
            temp_mem = dict(host_mem_alloc)
            temp_exp = dict(host_exp)
            temp_safe = dict(host_safe)
            temp_anom = dict(host_anom_sev)
            plan_moves: list[tuple[VirtualMachine, str]] = []
            dest_inc_watts = 0.0
            all_fit = True

            for vm in vms_to_move:
                vm_exp = exp_map.get(vm.vm_id, vm.effective_cpu_demand)
                vm_safe = safe_map.get(vm.vm_id, vm.effective_cpu_demand)
                vm_sev = risk_meta.get(vm.vm_id, {}).get("anomaly_severity", 0.0)

                attempted_placements += 1
                best_tid: str | None = None
                best_cost = float("inf")
                best_inc_w = 0.0

                for tgt_h in candidate_targets:
                    tid = tgt_h.host_id
                    if _can_place(
                        tgt_h,
                        vm,
                        vm_safe,
                        vm_sev,
                        temp_cpu,
                        temp_mem,
                        temp_safe,
                        temp_anom,
                        is_emergency_relief=False,
                    ):
                        cost = self._incremental_placement_score(
                            tgt_h,
                            temp_exp[tid],
                            temp_safe[tid],
                            temp_anom[tid],
                            vm_exp,
                            vm_safe,
                            vm_sev,
                            window_e_ref_kwh=cluster_window_e_ref,
                        )
                        if cost < best_cost:
                            best_cost = cost
                            best_tid = tid
                            best_inc_w = max(
                                0.0,
                                self._host_power_watts(tgt_h, temp_exp[tid] + vm_exp)
                                - self._host_power_watts(tgt_h, temp_exp[tid]),
                            )

                if best_tid is not None:
                    feasible_placements += 1
                    plan_moves.append((vm, best_tid))
                    temp_cpu[sid] -= vm.requested_cpu
                    temp_mem[sid] -= vm.requested_memory
                    temp_exp[sid] = max(0.0, temp_exp[sid] - vm_exp)
                    temp_safe[sid] = max(0.0, temp_safe[sid] - vm_safe)
                    temp_anom[sid] = max(0.0, temp_anom[sid] - vm_sev)

                    temp_cpu[best_tid] += vm.requested_cpu
                    temp_mem[best_tid] += vm.requested_memory
                    temp_exp[best_tid] += vm_exp
                    temp_safe[best_tid] += vm_safe
                    temp_anom[best_tid] += vm_sev
                    dest_inc_watts += best_inc_w
                else:
                    all_fit = False
                    break

            if all_fit and plan_moves:
                # Multi-objective & energy anti-thrashing cost-benefit gate
                src_power_w = self._host_power_watts(src_h, host_exp[sid])
                net_power_saving_w = max(0.0, (src_power_w - src_h.p_standby_watts) - dest_inc_watts)
                projected_saving_kwh = (net_power_saving_w * cfg.horizon_hours) / 1000.0

                trans_kwh = self.evaluator.calculate_transition_energy_kwh(
                    from_state=HostPowerState.ACTIVE,
                    to_state=HostPowerState.STANDBY,
                    p_idle=src_h.p_idle_watts,
                    p_max=src_h.p_max_watts,
                )
                overhead_kwh = len(plan_moves) * cfg.migration_energy_kwh + trans_kwh

                # Normalized multi-objective delta F on the exact same 30-minute decision window
                # E_win,ref used by _incremental_placement_score() (negative => net improvement)
                w = self.evaluator.weights
                refs = self.evaluator.references
                eff_mig_ref = max(refs.migrations_ref, float(max(1, len(vms))))
                eff_trans_ref = max(refs.transitions_ref, float(2 * total_hosts))
                net_energy_delta = overhead_kwh - projected_saving_kwh
                delta_f = (
                    w.w_energy * (net_energy_delta / cluster_window_e_ref)
                    + w.w_migrations * (len(plan_moves) / eff_mig_ref)
                    + w.w_transitions * (1.0 / eff_trans_ref)
                    - w.w_active_hosts * (1.0 / total_hosts)
                )

                passes_energy_gate = projected_saving_kwh > (
                    cfg.migration_penalty_factor * overhead_kwh
                )
                passes_mo_gate = delta_f < 0.0

                if passes_energy_gate and passes_mo_gate:
                    for vm, tid in plan_moves:
                        migrations.append(
                            MigrationAction(
                                vm_id=vm.vm_id,
                                source_host_id=sid,
                                target_host_id=tid,
                                reason="uncertainty_anomaly_consolidation",
                            )
                        )
                        self._last_migrated_step[vm.vm_id] = step_index
                        host_vms[sid].remove(vm)
                        host_vms[tid].append(vm)
                    host_cpu_alloc = temp_cpu
                    host_mem_alloc = temp_mem
                    host_exp = temp_exp
                    host_safe = temp_safe
                    host_anom_sev = temp_anom
                    evacuated_hosts.add(sid)
                    projected_savings_total_kwh += max(0.0, projected_saving_kwh - overhead_kwh)
                    transitions.append(
                        HostTransitionAction(
                            host_id=sid,
                            target_state=HostPowerState.STANDBY,
                            reason="uncertainty_anomaly_standby",
                        )
                    )

        # ------------------------------------------------------------------
        # Phase 4: Transition Any Remaining Empty ACTIVE Host -> STANDBY
        # ------------------------------------------------------------------
        for h in active_hosts:
            hid = h.host_id
            if not host_vms[hid] and hid not in woken_hosts:
                if not any(t.host_id == hid for t in transitions):
                    transitions.append(
                        HostTransitionAction(
                            host_id=hid,
                            target_state=HostPowerState.STANDBY,
                            reason="empty_host_standby",
                        )
                    )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        anom_vm_count = sum(1 for r in risk_meta.values() if r.get("anomaly_flag", False))

        return OptimizationPlan(
            migrations=migrations,
            transitions=transitions,
            execution_time_ms=round(elapsed_ms, 4),
            predicted_energy_savings_kwh=round(projected_savings_total_kwh, 6),
            metadata={
                "predicted_overloaded_hosts": predicted_overloaded_hosts,
                "anomaly_flagged_vm_count": anom_vm_count,
                "anomaly_protected_hosts": anomaly_protected_hosts,
                "attempted_placements": attempted_placements,
                "feasible_placements": feasible_placements,
                "total_safe_cpu_demand": round(total_safe_demand, 4),
            },
        )
