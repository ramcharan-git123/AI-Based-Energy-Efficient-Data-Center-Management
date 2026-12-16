"""Standard Data Center SLA & Migration Degradation Metrics (Phase 2 Task 10A.2).

Implements a modified Beloglazov & Buyya (2012) SLA evaluation formulation adapted
for uncapped-demand discrete-step simulation (not claimed to be strictly identical to
CloudSim's capped-at-100% implementation), strictly separating empirically measured
simulation outcomes from explicit configurable modeling assumptions:

Measured Simulation Outcomes (computed strictly from realized t+1 workloads):
  1. SLATAH (Modified SLA Violation Time per Active Host):
       SLATAH = (1 / |H_active|) * sum_{h in H_active} (T_overload,h / T_active,h)
     - Active-host averaging: averages over hosts with T_active,h > 0 (excluding
       permanently inactive STANDBY/LOW_POWER/OFF/STARTING hosts to avoid 0/0).
     - Strict overload threshold: u > 1.0 + 1e-9 (realized CPU demand strictly
       exceeding physical cores; exact u == 1.0 is NOT an overload because host
       demand is uncapped in this simulator).
  2. CPU Overload Duration (seconds) & Active Host-Time Overloaded (%).
  3. P95 & P99 Active Host CPU Utilization (%).
  4. P95 & P99 Positive CPU Overload Excess (%) over strictly overloaded host-steps.
  5. Normal-period vs. Anomaly-period stratified SLA metrics.

Modeling-Assumption-Dependent Metrics (explicitly flagged as non-measured):
  6. PDM (Modified Performance Degradation due to Migrations):
       For each demand-bearing VM j (with sum_t d_{j,t} * dt_step > 1e-12):
         PDM_j(beta_mig, dt_mig) = min(
             1.0,
             (sum_{m in M_j} beta_mig * d_{j,m} * dt_mig) / (sum_t d_{j,t} * dt_step)
         )
       PDM = (1 / |V_dem|) * sum_{j in V_dem} PDM_j
     - Demand-bearing VM averaging: averages across VMs with positive realized CPU
       demand, using each VM's own total realized CPU core-seconds denominator.
     - Per-VM degradation cap: each VM's fractional degradation is capped at 1.0.
     - beta_mig (default 0.10; sensitivity sweep {0.05, 0.10, 0.15}) is the assumed
       fraction of VM CPU demand degraded during live migration.
     - dt_mig (default 30.0 s) is the assumed live migration duration in seconds,
       strictly applied over dt_mig (NOT the full 300-second workload step).
  7. SLAV (Combined SLA Violation): SLAV = SLATAH * PDM.
  8. ESV (Energy and SLA Violation): ESV = E_total_kwh * SLAV.
     - Zero-migration behaviour: any zero-migration baseline (e.g., Static) has
       PDM = 0, which forces SLAV = 0 and ESV = 0 even when SLATAH > 0. Therefore,
       SLATAH, CPU overload duration, P95/P99 utilization/excess, and PDM must
       always be presented separately alongside SLAV and ESV.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from simulation.energy.power_models import HostPowerState
from simulation.models.cluster import DataCenterCluster
from simulation.models.vm import VirtualMachine

OVERLOAD_EPS = 1e-9
DEFAULT_BETA_MIG_SENSITIVITY: tuple[float, ...] = (0.05, 0.10, 0.15)


@dataclass(frozen=True)
class PDMAssumptions:
    """Explicit configurable modeling assumptions for PDM, SLAV, and ESV.

    Neither beta_mig nor migration_duration_sec is a measured Azure 2019 value;
    both are exposed for transparent sensitivity analysis.
    """

    beta_mig: float = 0.10
    migration_duration_sec: float = 30.0
    time_step_seconds: float = 300.0
    beta_mig_sensitivity_grid: tuple[float, ...] = DEFAULT_BETA_MIG_SENSITIVITY
    is_measured: bool = False

    def __post_init__(self) -> None:
        if not (0.0 <= self.beta_mig <= 1.0):
            raise ValueError(f"beta_mig must be in [0.0, 1.0], got {self.beta_mig}.")
        if self.time_step_seconds <= 0.0:
            raise ValueError(
                f"time_step_seconds must be strictly positive, got {self.time_step_seconds}."
            )
        if not (0.0 < self.migration_duration_sec <= self.time_step_seconds):
            raise ValueError(
                f"migration_duration_sec ({self.migration_duration_sec}s) must lie in "
                f"(0, time_step_seconds={self.time_step_seconds}s]."
            )
        for b in self.beta_mig_sensitivity_grid:
            if not (0.0 <= b <= 1.0):
                raise ValueError(f"All beta_mig_sensitivity_grid entries must be in [0, 1], got {b}.")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["beta_mig_sensitivity_grid"] = list(self.beta_mig_sensitivity_grid)
        return d


def _safe_percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


class SLAMetricsTracker:
    """Accumulates realized per-step host/VM telemetry to compute standard SLA metrics."""

    def __init__(self, assumptions: PDMAssumptions | None = None) -> None:
        self.assumptions = assumptions or PDMAssumptions()
        self.time_step_seconds: float = float(self.assumptions.time_step_seconds)

        # Per-host active and overloaded time (seconds)
        self._host_active_sec: dict[str, float] = defaultdict(float)
        self._host_overload_sec: dict[str, float] = defaultdict(float)

        # Active host-step realized CPU utilizations (ratio) & positive excess (u - 1.0)
        self._active_cpu_utils: list[float] = []
        self._positive_overload_excesses: list[float] = []

        # Stratified normal vs anomaly-flagged active host-step metrics
        self._strat_utils: dict[str, list[float]] = {"normal": [], "anomaly_flagged": []}
        self._strat_excesses: dict[str, list[float]] = {"normal": [], "anomaly_flagged": []}
        self._strat_active_sec: dict[str, float] = {"normal": 0.0, "anomaly_flagged": 0.0}
        self._strat_overload_sec: dict[str, float] = {"normal": 0.0, "anomaly_flagged": 0.0}

        # Per-VM realized demand (core-seconds) & unscaled migrated demand (core-seconds over dt_mig)
        self._vm_total_demand_core_sec: dict[str, float] = defaultdict(float)
        self._vm_migrated_demand_core_sec: dict[str, float] = defaultdict(float)
        self._total_successful_migrations_recorded: int = 0
        self._steps_recorded: int = 0

    def record_step(
        self,
        cluster: DataCenterCluster,
        vms: dict[str, VirtualMachine],
        migrated_vm_ids: Sequence[str] | None = None,
        host_anomaly_flags: dict[str, bool] | None = None,
        active_host_ids_for_step: set[str] | None = None,
    ) -> None:
        """Record realized t+1 host CPU utilizations and VM CPU demands for one completed step.

        Args:
            cluster: Cluster AFTER executing realized t+1 workload updates.
            vms: All managed VMs carrying realized t+1 CPU utilization.
            migrated_vm_ids: VM IDs that completed a successful live migration at this step.
            host_anomaly_flags: Mapping of host_id -> bool indicating whether the host held
                any anomaly-flagged VM at decision time t (strictly causal).
            active_host_ids_for_step: Optional explicit set of host IDs that were ACTIVE during
                this step (useful because simulator.step() promotes STARTING -> ACTIVE at the
                very end of step(); defaults to all currently ACTIVE hosts if omitted).
        """
        dt_step = self.time_step_seconds
        dt_mig = float(self.assumptions.migration_duration_sec)
        anom_map = host_anomaly_flags or {}
        self._steps_recorded += 1

        # 1. Host-level realized CPU utilization & overload (ACTIVE hosts only)
        for host in cluster.hosts.values():
            if active_host_ids_for_step is not None:
                is_active = host.host_id in active_host_ids_for_step
            else:
                is_active = host.state == HostPowerState.ACTIVE
            if not is_active:
                continue

            u_cpu = float(host.get_current_cpu_utilization())
            self._host_active_sec[host.host_id] += dt_step
            self._active_cpu_utils.append(u_cpu)

            bucket = "anomaly_flagged" if anom_map.get(host.host_id, False) else "normal"
            self._strat_active_sec[bucket] += dt_step
            self._strat_utils[bucket].append(u_cpu)

            # Exact boundary: u == 1.0 (100%) is NOT an overload; strictly u > 1.0 + OVERLOAD_EPS
            if u_cpu > 1.0 + OVERLOAD_EPS:
                excess = u_cpu - 1.0
                self._host_overload_sec[host.host_id] += dt_step
                self._positive_overload_excesses.append(excess)
                self._strat_overload_sec[bucket] += dt_step
                self._strat_excesses[bucket].append(excess)

        # 2. VM-level realized CPU demand (core-seconds) & migration degradation exposure
        for vm_id, vm in vms.items():
            realized_cores = max(0.0, float(vm.effective_cpu_demand))
            self._vm_total_demand_core_sec[vm_id] += realized_cores * dt_step

        if migrated_vm_ids:
            for vm_id in migrated_vm_ids:
                vm = vms.get(vm_id)
                if vm is None:
                    continue
                realized_cores = max(0.0, float(vm.effective_cpu_demand))
                # Degradation applies strictly over migration_duration_sec (e.g., 30s), NOT 300s
                self._vm_migrated_demand_core_sec[vm_id] += realized_cores * dt_mig
                self._total_successful_migrations_recorded += 1

    def _compute_pdm_ratio(self, beta_mig: float) -> float:
        """Compute PDM ratio in [0, 1] for a given beta_mig assumption."""
        per_vm_degs: list[float] = []
        for vm_id, total_core_sec in self._vm_total_demand_core_sec.items():
            if total_core_sec <= 1e-12:
                continue
            mig_core_sec = self._vm_migrated_demand_core_sec.get(vm_id, 0.0)
            deg = min(1.0, (beta_mig * mig_core_sec) / total_core_sec)
            per_vm_degs.append(deg)
        if not per_vm_degs:
            return 0.0
        return float(sum(per_vm_degs) / len(per_vm_degs))

    def compute(self, total_energy_kwh: float) -> dict[str, Any]:
        """Compute all standard SLA, overload, PDM, SLAV, ESV, and stratified metrics."""
        # 1. SLATAH across all hosts that were ACTIVE for > 0 seconds
        active_host_ratios = [
            self._host_overload_sec.get(hid, 0.0) / active_sec
            for hid, active_sec in self._host_active_sec.items()
            if active_sec > 0.0
        ]
        slatah_ratio = (
            float(sum(active_host_ratios) / len(active_host_ratios))
            if active_host_ratios
            else 0.0
        )

        # 2. Aggregate active host-time & overload duration (seconds)
        total_active_sec = float(sum(self._host_active_sec.values()))
        total_overload_sec = float(sum(self._host_overload_sec.values()))
        active_time_overloaded_pct = (
            (total_overload_sec / total_active_sec) * 100.0 if total_active_sec > 0.0 else 0.0
        )

        # 3. P95 & P99 active host CPU utilization (%) and positive overload excess (%)
        p95_util_pct = _safe_percentile(self._active_cpu_utils, 95.0) * 100.0
        p99_util_pct = _safe_percentile(self._active_cpu_utils, 99.0) * 100.0
        p95_excess_pct = _safe_percentile(self._positive_overload_excesses, 95.0) * 100.0
        p99_excess_pct = _safe_percentile(self._positive_overload_excesses, 99.0) * 100.0

        # 4. PDM, SLAV, ESV at configured beta_mig + sensitivity across {0.05, 0.10, 0.15}
        beta_default = float(self.assumptions.beta_mig)
        pdm_ratio = self._compute_pdm_ratio(beta_default)
        slav_ratio = slatah_ratio * pdm_ratio
        esv_kwh = max(0.0, float(total_energy_kwh)) * slav_ratio

        pdm_sensitivity: dict[str, dict[str, float]] = {}
        for beta_val in self.assumptions.beta_mig_sensitivity_grid:
            b_pdm = self._compute_pdm_ratio(float(beta_val))
            b_slav = slatah_ratio * b_pdm
            b_esv = max(0.0, float(total_energy_kwh)) * b_slav
            key = f"beta_{int(round(beta_val * 100)):02d}pct"
            pdm_sensitivity[key] = {
                "beta_mig": float(beta_val),
                "pdm_ratio": round(b_pdm, 8),
                "pdm_pct": round(b_pdm * 100.0, 6),
                "slav_ratio": round(b_slav, 10),
                "slav_pct": round(b_slav * 100.0, 8),
                "esv_kwh": round(b_esv, 10),
            }

        # 5. Normal vs. Anomaly-period stratified SLA metrics
        normal_vs_anomaly: dict[str, dict[str, Any]] = {}
        for bucket in ("normal", "anomaly_flagged"):
            b_utils = self._strat_utils[bucket]
            b_exc = self._strat_excesses[bucket]
            b_act_sec = self._strat_active_sec[bucket]
            b_ovl_sec = self._strat_overload_sec[bucket]
            normal_vs_anomaly[bucket] = {
                "active_host_steps": len(b_utils),
                "active_host_seconds": round(b_act_sec, 2),
                "overload_host_steps": len(b_exc),
                "cpu_overload_duration_sec": round(b_ovl_sec, 2),
                "active_host_time_overloaded_pct": round(
                    (b_ovl_sec / b_act_sec) * 100.0 if b_act_sec > 0.0 else 0.0, 4
                ),
                "cumulative_overload_magnitude": round(float(sum(b_exc)), 6),
                "p95_host_cpu_utilization_pct": round(_safe_percentile(b_utils, 95.0) * 100.0, 3),
                "p99_host_cpu_utilization_pct": round(_safe_percentile(b_utils, 99.0) * 100.0, 3),
                "p95_positive_cpu_overload_excess_pct": round(
                    _safe_percentile(b_exc, 95.0) * 100.0, 4
                ),
                "p99_positive_cpu_overload_excess_pct": round(
                    _safe_percentile(b_exc, 99.0) * 100.0, 4
                ),
            }

        return {
            # Measured simulation outcomes (from realized t+1 CPU demand)
            "slatah_ratio": round(slatah_ratio, 8),
            "slatah_pct": round(slatah_ratio * 100.0, 4),
            "cpu_overload_duration_sec": round(total_overload_sec, 2),
            "total_active_host_seconds": round(total_active_sec, 2),
            "active_host_time_overloaded_pct": round(active_time_overloaded_pct, 4),
            "active_hosts_evaluated": len(active_host_ratios),
            "overload_host_steps": len(self._positive_overload_excesses),
            "p95_host_cpu_utilization_pct": round(p95_util_pct, 3),
            "p99_host_cpu_utilization_pct": round(p99_util_pct, 3),
            "p95_positive_cpu_overload_excess_pct": round(p95_excess_pct, 4),
            "p99_positive_cpu_overload_excess_pct": round(p99_excess_pct, 4),
            "normal_vs_anomaly": normal_vs_anomaly,
            # Modeling-assumption-dependent metrics (explicitly non-measured)
            "pdm_ratio": round(pdm_ratio, 8),
            "pdm_pct": round(pdm_ratio * 100.0, 6),
            "slav_ratio": round(slav_ratio, 10),
            "slav_pct": round(slav_ratio * 100.0, 8),
            "esv_kwh": round(esv_kwh, 10),
            "pdm_sensitivity": pdm_sensitivity,
            "migrations_recorded_for_pdm": self._total_successful_migrations_recorded,
            "vms_with_positive_demand": sum(
                1 for d in self._vm_total_demand_core_sec.values() if d > 1e-12
            ),
            "steps_recorded": self._steps_recorded,
            "assumptions": self.assumptions.to_dict(),
            "provenance": {
                "measured_simulation_outcomes": [
                    "slatah_ratio",
                    "slatah_pct",
                    "cpu_overload_duration_sec",
                    "total_active_host_seconds",
                    "active_host_time_overloaded_pct",
                    "p95_host_cpu_utilization_pct",
                    "p99_host_cpu_utilization_pct",
                    "p95_positive_cpu_overload_excess_pct",
                    "p99_positive_cpu_overload_excess_pct",
                    "normal_vs_anomaly",
                ],
                "assumption_dependent_metrics": [
                    "pdm_ratio",
                    "pdm_pct",
                    "slav_ratio",
                    "slav_pct",
                    "esv_kwh",
                    "pdm_sensitivity",
                ],
                "formulation": "modified_beloglazov_buyya_2012_uncapped_discrete_step",
                "note": (
                    "Uses a modified Beloglazov & Buyya (2012) formulation adapted for uncapped-"
                    "demand discrete-step simulation (not claimed identical to CloudSim's capped "
                    "100% convention). SLATAH (active-host average, strict u > 1.0 + 1e-9), "
                    "overload durations, and P95/P99 metrics are measured from realized t+1 CPU "
                    "demand. PDM (demand-bearing VM average using per-VM denominators, capped at "
                    "1.0), SLAV, and ESV depend on configurable modeling assumptions (beta_mig, "
                    "migration_duration_sec). Because zero-migration baselines have PDM=0 -> "
                    "SLAV=ESV=0 even when SLATAH>0, always report SLATAH, overload duration, "
                    "P95/P99, and PDM separately alongside SLAV/ESV."
                ),
            },
        }
