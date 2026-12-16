"""Phase 2 Task 11 — Existing-Data Research Strengthening & Validation Engine.

Extracts maximum scientifically defensible value strictly from locally available datasets
(zero new downloads, zero paid queries, zero dataset timeline mixing):

1. Track B — Independent Azure 2020 Dynamic Arrival/Departure Packing Benchmark:
   Uses `packing_trace_zone_a_v1.sqlite` (read-only) to evaluate online VM placement and
   periodic defragmentation/consolidation under real cloud arrivals and departures.
   Explicitly reports allocation/packing metrics (never misrepresented as dynamic utilization).
2. Track A — Azure 2019 Multi-Horizon Forecast & Conformal Calibration Stability:
   Analyzes existing Task 7 unified prediction Parquets across 3 disjoint chronological
   test segments and Normal vs. Anomaly-Flagged periods for h=1, 3, 6.
3. Track C — SPECpower_ssj2008 Hardware Efficiency & Non-Linearity Analysis:
   Quantifies idle-to-peak ratios, watts/core, and marginal power slopes across all 11
   measured load points for Dell R640, Supermicro SYS-1029U-TR4, and Dell R760.
4. Controlled Synthetic Surge Stress Test & Pareto Frontier Analysis:
   Evaluates how unforecasted realized t+1 surges (+15%, +25%, +35%) affect SLATAH,
   overload duration, and P99 excess across baselines vs. Proposed (explicitly labeled
   as controlled synthetic perturbation, never modifying original datasets).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.data.azure_2020_loader import load_vm_types
from ml.data.specpower_loader import ServerPowerProfile
from ml.forecasting.integration import UnifiedForecastProvider
from optimization.algorithms.adaptive_threshold import IQRMMTOptimizer
from optimization.algorithms.base import BaseOptimizer
from optimization.algorithms.bfd import BFDOptimizer
from optimization.algorithms.predictive import PredictiveEnergyAwareOptimizer
from optimization.algorithms.static import StaticAllocationOptimizer
from optimization.algorithms.threshold import ThresholdConsolidationOptimizer
from optimization.algorithms.uncertainty_anomaly import (
    UncertaintyAnomalyConfig,
    UncertaintyAnomalyOptimizer,
)
from optimization.metrics.sla_metrics import PDMAssumptions, SLAMetricsTracker
from optimization.phase2_benchmark import (
    Phase2HardwareSpec,
    build_predictive_baseline_context,
    load_canonical_r640_profile,
    preindex_forecast_provider,
)
from optimization.phase2_task10_validation import (
    HostTierSpec,
    build_cluster_from_tiers,
    get_dell_r760_profile,
    get_supermicro_1029u_tr4_profile,
)
from simulation.core import DataCenterSimulator
from simulation.energy.power_models import HostPowerState
from simulation.models.vm import VirtualMachine

# ---------------------------------------------------------------------------
# 1. Track B — Independent Azure 2020 Online Arrival/Departure Packing Benchmark
# ---------------------------------------------------------------------------


def load_azure2020_packing_events(
    db_path: Path,
    machine_id: int = 16,
    window_days: float = 1.0,
    sample_stride: int = 200,
) -> list[dict[str, Any]]:
    """Load real Azure 2020 VM arrival/departure requests sampled uniformly across [0, window_days).

    Uses deterministic modulo sampling `(vmId % sample_stride) = 0` across the complete
    arrival interval `[0.0, window_days)` (never truncating to only earliest arrivals).
    Preexisting VMs (`starttime < 0.0`) are excluded so the benchmark represents a clean,
    reproducible cold-start online arrival/departure stream.

    Args:
        db_path: Path to packing_trace_zone_a_v1.sqlite (opened strictly read-only).
        machine_id: Physical machine SKU in `vmType` (default 16: widest VM-type coverage).
        window_days: Arrival window [0, window_days) in trace days (must be > 0).
        sample_stride: Deterministic modulo stride on `vmId` (integer >= 1).

    Returns:
        Deterministic list of dicts with vm_id, start_day, end_day, core_frac, mem_frac.
        Strictly allocation/packing metadata — ZERO measured dynamic utilization.
    """
    if int(sample_stride) < 1:
        raise ValueError(f"sample_stride must be an integer >= 1, got {sample_stride}.")
    if float(window_days) <= 0.0:
        raise ValueError(f"window_days must be strictly positive, got {window_days}.")

    vm_types = load_vm_types(db_path)
    sku_types = vm_types[vm_types["machineId"] == int(machine_id)].drop_duplicates("vmTypeId")
    if sku_types.empty:
        raise ValueError(f"No vmType records found for machineId={machine_id}.")
    type_map: dict[int, tuple[float, float]] = {
        int(row.vmTypeId): (float(row.core), float(row.memory))
        for row in sku_types.itertuples(index=False)
        if 0.0 < float(row.core) <= 1.0 and 0.0 < float(row.memory) <= 1.0
    }
    valid_ids_sql = ",".join(str(k) for k in sorted(type_map.keys()))

    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    query = (
        f"SELECT vmId, vmTypeId, starttime, endtime FROM vm "
        f"WHERE starttime >= 0.0 AND starttime < ? "
        f"AND vmTypeId IN ({valid_ids_sql}) "
        f"AND (vmId % ?) = 0 "
        f"ORDER BY starttime ASC, vmId ASC;"
    )
    events: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    with sqlite3.connect(uri, uri=True) as conn:
        rows = conn.execute(query, (float(window_days), int(sample_stride))).fetchall()
    for vm_id, vm_type_id, st, et in rows:
        vid_int = int(vm_id)
        if vid_int in seen_ids:
            continue
        seen_ids.add(vid_int)
        core_f, mem_f = type_map[int(vm_type_id)]
        events.append(
            {
                "vm_id": f"az2020_vm_{vid_int}",
                "vm_type_id": int(vm_type_id),
                "start_day": float(st),
                "end_day": float(et) if et is not None else float("inf"),
                "core_frac": core_f,
                "mem_frac": mem_f,
            }
        )
    return events


def summarize_azure2020_arrival_coverage(
    events: list[dict[str, Any]],
    window_days: float = 1.0,
    num_segments: int = 4,
) -> dict[str, Any]:
    """Quantify arrival-time distribution, coverage span, and lifetime mix for Azure 2020 cohort."""
    if not events:
        return {
            "selected_vm_count": 0,
            "first_arrival_hour": 0.0,
            "last_arrival_hour": 0.0,
            "covered_span_hours": 0.0,
            "arrivals_per_segment": {},
            "departing_within_window": 0,
            "active_past_window": 0,
            "median_finite_lifetime_hours": 0.0,
        }
    starts_h = [float(e["start_day"]) * 24.0 for e in events]
    window_h = float(window_days) * 24.0
    seg_w = window_h / max(1, num_segments)
    seg_counts: dict[str, int] = {}
    for i in range(num_segments):
        lo_h = i * seg_w
        hi_h = (i + 1) * seg_w
        cnt = sum(
            1 for sh in starts_h if (lo_h <= sh < hi_h) or (i == num_segments - 1 and sh == hi_h)
        )
        seg_counts[f"{lo_h:.0f}–{hi_h:.0f}h"] = int(cnt)

    departing = [e for e in events if float(e["end_day"]) <= float(window_days)]
    finite_lifetimes_h = [
        (float(e["end_day"]) - float(e["start_day"])) * 24.0
        for e in events
        if float(e["end_day"]) < 1e9 and float(e["end_day"]) >= float(e["start_day"])
    ]
    return {
        "selected_vm_count": len(events),
        "first_arrival_hour": round(min(starts_h), 4),
        "last_arrival_hour": round(max(starts_h), 4),
        "covered_span_hours": round(max(starts_h) - min(starts_h), 4),
        "window_hours": round(window_h, 2),
        "arrivals_per_segment": seg_counts,
        "departing_within_window": len(departing),
        "active_past_window": len(events) - len(departing),
        "median_finite_lifetime_hours": round(float(np.median(finite_lifetimes_h)), 4)
        if finite_lifetimes_h
        else 0.0,
        "preexisting_vms_note": "Cold-start online arrival stream: preexisting VMs (starttime < 0) are excluded.",
    }


def run_azure2020_packing_policy(
    events: list[dict[str, Any]],
    policy_name: str,
    window_days: float = 1.0,
    step_minutes: int = 5,
    consolidation_interval_steps: int = 6,
    underutil_threshold: float = 0.30,
    proxy_power_profile: ServerPowerProfile | None = None,
    migration_energy_kwh: float = 0.0005,
) -> dict[str, Any]:
    """Simulate online VM arrivals, departures, and periodic packing consolidation on Azure 2020.

    All host capacities are normalized (1.0 core, 1.0 memory) matching Azure 2020 `vmType`
    semantics. Zero dynamic utilization is fabricated; energy is reported ONLY as an
    explicitly labeled allocation-proportional proxy including modeled migration energy
    (0.0005 kWh per successful migration).
    """
    valid_policies = {
        "online_first_fit_no_consolidation",
        "online_best_fit_no_consolidation",
        "periodic_bfd_consolidation",
        "periodic_threshold_consolidation",
    }
    if policy_name not in valid_policies:
        raise ValueError(f"Unsupported policy_name '{policy_name}'. Expected one of {valid_policies}.")
    for ev in events:
        if not (0.0 < float(ev["core_frac"]) <= 1.0 + 1e-9) or not (0.0 < float(ev["mem_frac"]) <= 1.0 + 1e-9):
            raise ValueError(
                f"Capacity overflow in Azure 2020 event '{ev.get('vm_id')}': "
                f"core_frac={ev['core_frac']}, mem_frac={ev['mem_frac']} must lie in (0, 1.0]."
            )

    power_prof = proxy_power_profile or get_supermicro_1029u_tr4_profile()
    total_steps = max(1, int(round((window_days * 24.0 * 60.0) / step_minutes)))
    step_days = step_minutes / (24.0 * 60.0)
    step_hours = step_minutes / 60.0

    # Active hosts: host_id -> dict[vm_id, (core_frac, mem_frac)]
    hosts: dict[int, dict[str, tuple[float, float]]] = {}
    vm_to_host: dict[str, int] = {}
    next_host_id = 0

    def _host_usage(hid: int) -> tuple[float, float]:
        vms_h = hosts[hid]
        return (
            sum(v[0] for v in vms_h.values()),
            sum(v[1] for v in vms_h.values()),
        )

    def _place_vm(vm_id: str, c: float, m: float, mode: str) -> None:
        nonlocal next_host_id
        best_hid: int | None = None
        best_rem = float("inf")
        for hid in sorted(hosts.keys()):
            hc, hm = _host_usage(hid)
            if hc + c <= 1.0 + 1e-9 and hm + m <= 1.0 + 1e-9:
                if mode == "first_fit":
                    best_hid = hid
                    break
                rem = (1.0 - (hc + c)) + (1.0 - (hm + m))
                if rem < best_rem - 1e-12:
                    best_rem = rem
                    best_hid = hid
        if best_hid is None:
            best_hid = next_host_id
            next_host_id += 1
            hosts[best_hid] = {}
        hosts[best_hid][vm_id] = (c, m)
        vm_to_host[vm_id] = best_hid

    # Pre-sort events by arrival
    ordered = sorted(events, key=lambda e: (e["start_day"], e["vm_id"]))
    ev_idx = 0
    active_end_day: dict[str, float] = {}

    total_migrations = 0
    active_host_steps = 0
    peak_active_hosts = 0
    cpu_densities: list[float] = []
    ram_densities: list[float] = []
    frag_scores: list[float] = []
    proxy_energy_kwh = 0.0
    vm_conservation_checks = 0

    for step in range(total_steps):
        t_day = (step + 1) * step_days

        # 1. Process real departures (end_day <= t_day)
        departed = [vid for vid, ed in active_end_day.items() if ed <= t_day]
        for vid in departed:
            hid = vm_to_host.pop(vid)
            del hosts[hid][vid]
            if not hosts[hid]:
                del hosts[hid]
            del active_end_day[vid]

        # 2. Process real arrivals (start_day < t_day)
        place_mode = "first_fit" if policy_name == "online_first_fit_no_consolidation" else "best_fit"
        while ev_idx < len(ordered) and ordered[ev_idx]["start_day"] < t_day:
            ev = ordered[ev_idx]
            ev_idx += 1
            if ev["end_day"] <= t_day:
                continue  # Arrived and departed within same 5-minute bin
            _place_vm(ev["vm_id"], ev["core_frac"], ev["mem_frac"], mode=place_mode)
            active_end_day[ev["vm_id"]] = ev["end_day"]

        # 3. Periodic consolidation / defragmentation (preserving VM conservation strictly)
        if step > 0 and step % consolidation_interval_steps == 0 and len(hosts) > 1:
            if policy_name == "periodic_threshold_consolidation":
                # Evacuate underutilized hosts (< underutil_threshold in both core & mem) atomically
                under = sorted(
                    [
                        hid
                        for hid in hosts
                        if _host_usage(hid)[0] < underutil_threshold
                        and _host_usage(hid)[1] < underutil_threshold
                    ],
                    key=lambda hid: (_host_usage(hid)[0] + _host_usage(hid)[1], hid),
                )
                for src_hid in under:
                    if src_hid not in hosts or len(hosts) <= 1:
                        continue
                    src_vms = sorted(hosts[src_hid].items(), key=lambda kv: -(kv[1][0] + kv[1][1]))
                    temp_usage = {hid: list(_host_usage(hid)) for hid in hosts if hid != src_hid}
                    plan_moves: list[tuple[str, int, tuple[float, float]]] = []
                    feasible = True
                    for vid, (c, m) in src_vms:
                        tgt = None
                        best_r = float("inf")
                        for hid in sorted(temp_usage.keys()):
                            hc, hm = temp_usage[hid]
                            if hc + c <= 1.0 + 1e-9 and hm + m <= 1.0 + 1e-9:
                                rem = (1.0 - (hc + c)) + (1.0 - (hm + m))
                                if rem < best_r - 1e-12:
                                    best_r = rem
                                    tgt = hid
                        if tgt is None:
                            feasible = False
                            break
                        temp_usage[tgt][0] += c
                        temp_usage[tgt][1] += m
                        plan_moves.append((vid, tgt, (c, m)))
                    if feasible and plan_moves:
                        for vid, tgt, (c, m) in plan_moves:
                            del hosts[src_hid][vid]
                            hosts[tgt][vid] = (c, m)
                            vm_to_host[vid] = tgt
                            total_migrations += 1
                        if not hosts[src_hid]:
                            del hosts[src_hid]

            elif policy_name == "periodic_bfd_consolidation":
                # Evacuate least-loaded hosts greedily via BFD until no full host evacuation fits
                ordered_hids = sorted(
                    list(hosts.keys()),
                    key=lambda hid: (_host_usage(hid)[0] + _host_usage(hid)[1], hid),
                )
                for src_hid in ordered_hids:
                    if src_hid not in hosts or len(hosts) <= 1:
                        continue
                    src_vms = sorted(hosts[src_hid].items(), key=lambda kv: -(kv[1][0] + kv[1][1]))
                    temp_usage = {hid: list(_host_usage(hid)) for hid in hosts if hid != src_hid}
                    plan_moves = []
                    feasible = True
                    for vid, (c, m) in src_vms:
                        tgt = None
                        best_r = float("inf")
                        for hid in sorted(temp_usage.keys()):
                            hc, hm = temp_usage[hid]
                            if hc + c <= 1.0 + 1e-9 and hm + m <= 1.0 + 1e-9:
                                rem = (1.0 - (hc + c)) + (1.0 - (hm + m))
                                if rem < best_r - 1e-12:
                                    best_r = rem
                                    tgt = hid
                        if tgt is None:
                            feasible = False
                            break
                        temp_usage[tgt][0] += c
                        temp_usage[tgt][1] += m
                        plan_moves.append((vid, tgt, (c, m)))
                    if feasible and plan_moves:
                        for vid, tgt, (c, m) in plan_moves:
                            del hosts[src_hid][vid]
                            hosts[tgt][vid] = (c, m)
                            vm_to_host[vid] = tgt
                            total_migrations += 1
                        if not hosts[src_hid]:
                            del hosts[src_hid]

        # 4. Assert VM conservation & hard per-host 1.0x capacity limits
        assert sum(len(v) for v in hosts.values()) == len(active_end_day)
        vm_conservation_checks += 1

        n_act = len(hosts)
        active_host_steps += n_act
        peak_active_hosts = max(peak_active_hosts, n_act)
        if n_act > 0:
            usages = [_host_usage(hid) for hid in hosts]
            for hc, hm in usages:
                assert hc <= 1.0 + 1e-9 and hm <= 1.0 + 1e-9, f"Host capacity exceeded: cpu={hc}, ram={hm}"
            mean_c = float(np.mean([u[0] for u in usages]))
            mean_m = float(np.mean([u[1] for u in usages]))
            cpu_densities.append(mean_c * 100.0)
            ram_densities.append(mean_m * 100.0)
            # Resource imbalance / fragmentation: mean(|core_alloc - mem_alloc|) across active hosts
            frag_scores.append(float(np.mean([abs(u[0] - u[1]) for u in usages])) * 100.0)
            # Conditional allocation-proportional SPECpower running proxy (NOT dynamic telemetry)
            for hc, _hm in usages:
                w = power_prof.get_power_at_load(min(1.0, max(0.0, hc)))
                proxy_energy_kwh += (w * step_hours) / 1000.0

    migration_proxy_energy_kwh = float(total_migrations) * float(migration_energy_kwh)
    total_proxy_energy_kwh = proxy_energy_kwh + migration_proxy_energy_kwh

    return {
        "policy_name": policy_name,
        "dataset": "Azure 2020 Packing Trace (packing_trace_zone_a_v1.sqlite — isolated Track B)",
        "events_processed": len(ordered),
        "simulated_hours": round(window_days * 24.0, 2),
        "active_host_hours": round(active_host_steps * step_hours, 3),
        "average_active_hosts": round(active_host_steps / total_steps, 3),
        "peak_active_hosts": int(peak_active_hosts),
        "mean_allocated_cpu_density_pct": round(float(np.mean(cpu_densities)) if cpu_densities else 0.0, 2),
        "mean_allocated_ram_density_pct": round(float(np.mean(ram_densities)) if ram_densities else 0.0, 2),
        "mean_resource_imbalance_pct": round(float(np.mean(frag_scores)) if frag_scores else 0.0, 2),
        "total_migrations": int(total_migrations),
        "placement_rejections": 0,
        "resource_violations": 0,
        "vm_conservation_checks_passed": vm_conservation_checks,
        "conditional_running_proxy_energy_kwh": round(proxy_energy_kwh, 4),
        "conditional_migration_proxy_energy_kwh": round(migration_proxy_energy_kwh, 4),
        "conditional_proxy_energy_kwh": round(total_proxy_energy_kwh, 4),
        "energy_proxy_assumptions": {
            "power_profile": f"{power_prof.vendor} {power_prof.system_name}",
            "load_mapping": "u = allocated_cpu_ratio (piecewise linear over 11 measured SPECpower points)",
            "migration_energy_kwh_per_success": float(migration_energy_kwh),
            "omitted_costs": ["standby_power", "startup_energy", "shutdown_energy"],
            "cohort_scope": "cold_start_arrivals_only (preexisting VMs with starttime < 0 excluded)",
            "is_measured_electricity": False,
        },
        "provenance_warning": (
            "Allocation/packing metrics only; Azure 2020 SQLite contains zero measured dynamic "
            "CPU/RAM utilization. conditional_proxy_energy_kwh is an assumption-based proxy "
            "(running u=allocated_cpu_ratio + 0.0005 kWh/successful migration; omits standby/boot/shutdown)."
        ),
    }


# ---------------------------------------------------------------------------
# 2. Track A — Azure 2019 Multi-Horizon Calibration & Anomaly Stratification
# ---------------------------------------------------------------------------


def analyze_azure2019_calibration_stability(
    unified_pred_df: pd.DataFrame,
    nominal_coverage: float = 0.90,
    calibration_method: str = "cqr",
) -> dict[str, Any]:
    """Evaluate h=1,3,6 accuracy & conformal calibration across 3 chronological segments & anomaly flags."""
    df = unified_pred_df[
        (unified_pred_df["split"] == "test")
        & (np.isclose(unified_pred_df["nominal_coverage"], nominal_coverage))
        & (unified_pred_df["calibration_method"] == calibration_method)
        & (unified_pred_df["actual_cpu"].notna())
    ].copy()
    alpha = 1.0 - nominal_coverage

    def _metrics(sub: pd.DataFrame) -> dict[str, float | int]:
        if sub.empty:
            return {"n_rows": 0, "mae": 0.0, "rmse": 0.0, "picp_pct": 0.0, "mpiw": 0.0, "winkler": 0.0}
        y = sub["actual_cpu"].to_numpy(dtype=np.float64)
        yhat = sub["predicted_cpu"].to_numpy(dtype=np.float64)
        lo = sub["lower_bound"].to_numpy(dtype=np.float64)
        hi = sub["upper_bound"].to_numpy(dtype=np.float64)
        err = y - yhat
        covered = (y >= lo - 1e-9) & (y <= hi + 1e-9)
        width = np.maximum(0.0, hi - lo)
        winkler = width + (2.0 / alpha) * np.maximum(0.0, lo - y) + (2.0 / alpha) * np.maximum(0.0, y - hi)
        return {
            "n_rows": int(len(sub)),
            "mae": round(float(np.mean(np.abs(err))), 4),
            "rmse": round(float(np.sqrt(np.mean(err**2))), 4),
            "picp_pct": round(float(np.mean(covered)) * 100.0, 2),
            "mpiw": round(float(np.mean(width)), 4),
            "winkler": round(float(np.mean(winkler)), 4),
        }

    segments = [("Segment 1 (377-397)", 377, 397), ("Segment 2 (398-418)", 398, 418), ("Segment 3 (419-439)", 419, 439)]
    by_horizon: dict[str, Any] = {}
    for h in (1, 3, 6):
        sub_h = df[df["horizon_steps"] == h]
        seg_out = {}
        for label, s0, s1 in segments:
            seg_out[label] = _metrics(sub_h[(sub_h["step_index"] >= s0) & (sub_h["step_index"] <= s1)])
        by_horizon[f"h{h}"] = {
            "overall": _metrics(sub_h),
            "normal_period": _metrics(sub_h[~sub_h["anomaly_flag"].astype(bool)]),
            "anomaly_flagged": _metrics(sub_h[sub_h["anomaly_flag"].astype(bool)]),
            "chronological_segments": seg_out,
        }
    return {
        "nominal_coverage": nominal_coverage,
        "calibration_method": calibration_method,
        "horizons": by_horizon,
    }


# ---------------------------------------------------------------------------
# 3. Track C — SPECpower_ssj2008 Hardware Efficiency & Non-Linearity Analysis
# ---------------------------------------------------------------------------


def analyze_specpower_profiles() -> dict[str, Any]:
    """Quantify measured SPECpower efficiency, idle-to-peak ratios, and marginal power slopes."""
    profiles: list[tuple[str, float, ServerPowerProfile, str]] = [
        ("Dell PowerEdge R640", 192.0, load_canonical_r640_profile(), "CSV line 183 (row 181)"),
        ("Supermicro SYS-1029U-TR4", 384.0, get_supermicro_1029u_tr4_profile(), "CSV line 1122"),
        ("Dell PowerEdge R760", 512.0, get_dell_r760_profile(), "CSV line 208"),
    ]
    out: dict[str, Any] = {}
    for name, ram_gb, prof, src in profiles:
        pts = [prof.active_idle_watts] + [prof.load_watts[p] for p in range(10, 110, 10)]
        deltas = [round(pts[i + 1] - pts[i], 2) for i in range(10)]
        idle_w = prof.active_idle_watts
        peak_w = prof.load_watts[100]
        # Break-even hours in STANDBY (9.5 W) to pay back 1 boot+shutdown cycle (60s @ peak + 5s @ idle)
        cycle_kwh = ((peak_w * 60.0) + (idle_w * 5.0)) / 3_600_000.0
        hourly_idle_saving_kw = max(1e-6, (idle_w - 9.5) / 1000.0)
        breakeven_min = (cycle_kwh / hourly_idle_saving_kw) * 60.0
        out[name] = {
            "specpower_source": src,
            "physical_cores": prof.total_cores,
            "measured_ram_gb": ram_gb,
            "idle_watts_measured": idle_w,
            "peak_watts_measured": peak_w,
            "idle_to_peak_ratio_pct": round((idle_w / peak_w) * 100.0, 2),
            "idle_watts_per_core": round(idle_w / prof.total_cores, 3),
            "peak_watts_per_core": round(peak_w / prof.total_cores, 3),
            "measured_11pt_watts": pts,
            "marginal_watts_per_10pct_step": deltas,
            "max_marginal_slope_band": f"{deltas.index(max(deltas))*10}–{(deltas.index(max(deltas))+1)*10}% (+{max(deltas)} W)",
            "min_marginal_slope_band": f"{deltas.index(min(deltas))*10}–{(deltas.index(min(deltas))+1)*10}% (+{min(deltas)} W)",
            "modeled_standby_breakeven_minutes": round(breakeven_min, 2),
        }
    return out


# ---------------------------------------------------------------------------
# 4. Controlled Synthetic Surge Stress Test & Pareto Frontier (Stage 4 & 6)
# ---------------------------------------------------------------------------


def run_controlled_surge_stress_test(
    test_window_data: dict[str, Any],
    test_forecast_provider: UnifiedForecastProvider,
    tuned_params: dict[str, Any],
    tiers: list[HostTierSpec],
    hardware_spec: Phase2HardwareSpec,
    surge_levels: tuple[float, ...] = (0.0, 0.15, 0.25, 0.35),
) -> dict[str, Any]:
    """Controlled synthetic uniform unforecasted surge stress test on real Azure 2019 Cohort B base trace.

    IMPORTANT PROVENANCE:
    - Base workloads and causal forecasts are real Azure 2019 Cohort B Test (steps 377–439).
    - At every step t, optimizers observe ONLY unperturbed decision-time t loads and causal
      Task 7 forecasts; they cannot access future realized loads.
    - For surge_delta > 0, a uniform additive CPU utilization increase (+surge_delta, capped
      at 1.0 per VM) is applied strictly AFTER the optimization decision to ALL VMs' realized
      next-step (t+1) loads during sim.step().
    - Every competing algorithm receives the exact same perturbed realized t+1 workload.
    - This tests simulated headroom resilience against unforecasted surges, NOT real-world
      surge prediction.
    """
    prop_dict = {k: v for k, v in tuned_params["proposed"].items() if k != "validation_fitness"}
    prop_cfg = UncertaintyAnomalyConfig(**prop_dict)
    preidx = preindex_forecast_provider(test_forecast_provider, test_window_data["eval_steps"], 0.90)

    eval_steps: list[int] = test_window_data["eval_steps"]
    vm_specs: list[dict[str, Any]] = list(test_window_data["vm_specs"])
    step_cpu_map: dict[int, dict[str, float]] = test_window_data["step_cpu_map"]

    def _run_algo_under_surge(opt: BaseOptimizer, surge_delta: float) -> dict[str, Any]:
        if hasattr(opt, "reset_state"):
            opt.reset_state()
        cluster = build_cluster_from_tiers(
            tiers=tiers,
            assumed_standby_watts=hardware_spec.assumed_standby_watts,
            assumed_low_power_watts=hardware_spec.assumed_low_power_watts,
        )
        sim = DataCenterSimulator(
            cluster=cluster,
            time_step_seconds=hardware_spec.time_step_seconds,
            power_profile=tiers[0].power_profile if len(tiers) == 1 else None,
            migration_energy_kwh=hardware_spec.assumed_migration_energy_kwh,
            startup_latency_sec=hardware_spec.assumed_startup_latency_sec,
            shutdown_latency_sec=hardware_spec.assumed_shutdown_latency_sec,
            enforce_startup_latency=hardware_spec.enforce_startup_latency,
            cpu_overcommit_ratio=tiers[0].cpu_overcommit_ratio,
            random_seed=42,
        )
        host_ids = sorted(sim.cluster.hosts.keys())
        vms: dict[str, VirtualMachine] = {}
        first_loads = step_cpu_map.get(eval_steps[0], {})
        for idx, spec in enumerate(vm_specs):
            vid = spec["vm_id"]
            vm = VirtualMachine(
                vm_id=vid,
                requested_cpu=spec["requested_cpu"],
                requested_memory=spec["requested_memory"],
                current_cpu_utilization=first_loads.get(vid, spec["initial_cpu_util"]),
                current_memory_utilization=1.0,
            )
            placed = sim.allocate_vm(vm, target_host_id=host_ids[idx % len(host_ids)])
            if not placed:
                placed = sim.allocate_vm(vm, target_host_id=None)
            if placed:
                vms[vid] = vm

        sla_tracker = SLAMetricsTracker(PDMAssumptions(time_step_seconds=float(hardware_spec.time_step_seconds)))
        primary_cal = "cqr" if (isinstance(opt, UncertaintyAnomalyOptimizer) and opt.config.interval_strategy == "cqr") else "split_conformal"

        for step_idx in eval_steps:
            cur_t = step_cpu_map.get(step_idx, {})
            sim.update_vm_loads({vid: cur_t.get(vid, 0.0) for vid in vms})

            mh_p = {h: preidx.get((int(step_idx), h, primary_cal), {}) for h in (1, 3, 6)}
            mh_cqr = {h: preidx.get((int(step_idx), h, "cqr"), {}) for h in (1, 3, 6)}
            wctx: dict[str, Any] = {
                "multi_horizon_predictions": mh_p,
                "multi_horizon_cqr_predictions": mh_cqr,
            }
            anom_t = {vid: bool(rec.anomaly_flag) for vid, rec in mh_p.get(1, {}).items()}
            if isinstance(opt, PredictiveEnergyAwareOptimizer):
                wctx.update(build_predictive_baseline_context(mh_p.get(1, {}), vms, expected_step_index=step_idx))

            plan = opt.optimize_step(sim.cluster, step_idx, vms, workload_context=wctx)
            h_before = len(sim.allocation_manager.allocation_history)
            opt.apply_plan(sim, plan)
            succ_migs = [
                r.vm_id for r in sim.allocation_manager.allocation_history[h_before:]
                if r.action == "MIGRATE" and r.success
            ]
            host_anom = {
                h.host_id: any(anom_t.get(vid, False) for vid in h.allocated_vms)
                for h in sim.cluster.hosts.values()
                if h.state == HostPowerState.ACTIVE
            }

            # Realized t+1 loads + controlled unforecasted surge perturbation (if surge_delta > 0)
            nxt = step_cpu_map.get(step_idx + 1, cur_t)
            realized_next: dict[str, float] = {}
            for vid in vms:
                base_u = float(nxt.get(vid, 0.0))
                if surge_delta > 0.0:
                    realized_next[vid] = min(1.0, base_u + surge_delta)
                else:
                    realized_next[vid] = base_u

            sim.step(vm_load_updates=realized_next)
            sla_tracker.record_step(
                cluster=sim.cluster,
                vms=vms,
                migrated_vm_ids=succ_migs,
                host_anomaly_flags=host_anom,
                active_host_ids_for_step=set(host_anom.keys()),
            )

        sm = sla_tracker.compute(total_energy_kwh=float(sim.cumulative_energy_kwh))
        return {
            "total_energy_kwh": round(float(sim.cumulative_energy_kwh), 4),
            "slatah_pct": sm["slatah_pct"],
            "cpu_overload_duration_sec": sm["cpu_overload_duration_sec"],
            "p95_cpu_pct": sm["p95_host_cpu_utilization_pct"],
            "p99_cpu_pct": sm["p99_host_cpu_utilization_pct"],
            "p99_excess_pct": sm["p99_positive_cpu_overload_excess_pct"],
            "pdm_pct": sm["pdm_pct"],
            "slav_pct": sm["slav_pct"],
            "migrations": int(sim.allocation_manager.successful_migrations),
        }

    results_by_surge: dict[str, dict[str, Any]] = {}
    for delta in surge_levels:
        key = f"surge_plus_{int(round(delta * 100)):02d}pct"
        pred_opt = PredictiveEnergyAwareOptimizer(
            sla_target_headroom=prop_cfg.cpu_safety_margin,
            migration_penalty_factor=prop_cfg.migration_penalty_factor,
            horizon_hours=prop_cfg.horizon_hours,
            migration_energy_kwh=hardware_spec.assumed_migration_energy_kwh,
        )
        algos: list[tuple[str, BaseOptimizer]] = [
            ("static", StaticAllocationOptimizer()),
            ("bfd", BFDOptimizer()),
            (
                "threshold",
                ThresholdConsolidationOptimizer(
                    upper_threshold=tuned_params["threshold"]["upper_threshold"],
                    lower_threshold=tuned_params["threshold"]["lower_threshold"],
                ),
            ),
            (
                "iqr_mmt",
                IQRMMTOptimizer(
                    safety_parameter=tuned_params["iqr_mmt"]["safety_parameter"],
                    lower_threshold=tuned_params["iqr_mmt"]["lower_threshold"],
                ),
            ),
            ("predictive_uncalibrated", pred_opt),
            ("proposed", UncertaintyAnomalyOptimizer(config=prop_cfg)),
        ]
        results_by_surge[key] = {
            "surge_delta": delta,
            "is_synthetic_perturbation": delta > 0.0,
            "algorithms": {ak: _run_algo_under_surge(opt, delta) for ak, opt in algos},
        }
    return results_by_surge


def compute_pareto_frontier(
    algo_results: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Identify non-dominated algorithms on (minimize Energy, minimize P99 Host CPU, minimize Migrations)."""
    points = [
        (
            k,
            float(r["total_energy_kwh"]),
            float(r["sla_metrics"]["p99_host_cpu_utilization_pct"]),
            int(r["vm_migration_count"]),
        )
        for k, r in algo_results.items()
    ]
    frontier: list[dict[str, Any]] = []
    for k, e, p99, m in points:
        dominated = any(
            (e2 <= e and p99_2 <= p99 and m2 <= m) and (e2 < e or p99_2 < p99 or m2 < m)
            for k2, e2, p99_2, m2 in points
            if k2 != k
        )
        frontier.append(
            {
                "algorithm": k,
                "total_energy_kwh": e,
                "p99_cpu_pct": p99,
                "migrations": m,
                "is_pareto_optimal": not dominated,
            }
        )
    return frontier
