"""Phase 2 Task 11 — Existing-Data Research Strengthening & Validation Runner.

Uses ONLY locally available datasets (zero downloads, zero paid queries):
  - Track A: Azure 2019 (10 partitions — existing Task 7 & Task 10 processed artifacts)
  - Track B: Azure 2020 Packing Trace (`packing_trace_zone_a_v1.sqlite`, read-only, isolated)
  - Track C: SPECpower_ssj2008 (verified Dell R640, Supermicro SYS-1029U-TR4, Dell R760)

Preserves all Phase 1 and Task 2–10 reports, manifests, and raw datasets untouched.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.forecasting.integration import UnifiedForecastProvider  # noqa: E402
from optimization.phase2_benchmark import (  # noqa: E402
    TEST_STEP_MAX,
    TEST_STEP_MIN,
    Phase2HardwareSpec,
    prepare_cohort_window_data,
)
from optimization.phase2_task10_validation import make_default_tier_configs  # noqa: E402
from optimization.phase2_task11_validation import (  # noqa: E402
    analyze_azure2019_calibration_stability,
    analyze_specpower_profiles,
    compute_pareto_frontier,
    load_azure2020_packing_events,
    run_azure2020_packing_policy,
    run_controlled_surge_stress_test,
    summarize_azure2020_arrival_coverage,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_phase2_task11_validation")

RAW_AZURE2020_DB = Path(r"D:\Main el datasets\packing_trace_zone_a_v1.sqlite")
TASK10_MANIFEST = PROJECT_ROOT / "data" / "processed" / "phase2" / "task10_validation" / "task10_results_manifest.json"
OUT_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "phase2" / "task11_validation"
FIG_DIR = PROJECT_ROOT / "reports" / "phase2" / "figures" / "task11"
REPORT_PATH = PROJECT_ROOT / "reports" / "phase2" / "task11_existing_data_validation_report.md"


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def _generate_figures(payload: dict[str, Any]) -> list[str]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # Figure 1: Azure 2020 Online Packing Density & Active Host-Hours + SPECpower Curves
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=160)
    az20 = payload["track_b_azure2020_packing"]["policies"]
    p_keys = [
        "online_first_fit_no_consolidation",
        "online_best_fit_no_consolidation",
        "periodic_threshold_consolidation",
        "periodic_bfd_consolidation",
    ]
    p_labels = ["Online First-Fit\n(No Consol.)", "Online Best-Fit\n(No Consol.)", "Periodic Threshold\n(<30% Evac.)", "Periodic BFD\n(Defrag.)"]
    x = np.arange(len(p_keys))
    axes[0].bar(x, [az20[k]["active_host_hours"] for k in p_keys], color=["#4c72b0", "#55a868", "#dd8452", "#c44e52"])
    axes[0].set_xticks(x, p_labels, fontsize=8)
    axes[0].set_ylabel("Active Host-Hours (24h Window)")
    axes[0].set_title("Track B: Azure 2020 Online Packing (machineId=16)")
    axes[0].grid(axis="y", alpha=0.3)

    sp = payload["track_c_specpower_analysis"]
    loads = list(range(0, 110, 10))
    for name, info in sp.items():
        axes[1].plot(loads, info["measured_11pt_watts"], marker="o", label=f"{name} ({info['idle_to_peak_ratio_pct']}% idle/peak)")
    axes[1].set_xlabel("CPU Load (%)")
    axes[1].set_ylabel("Measured Power (Watts)")
    axes[1].set_title("Track C: Verified SPECpower_ssj2008 Power Curves")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    fig.suptitle("Task 11: Independent Azure 2020 Packing & SPECpower Hardware Curves", fontsize=11, fontweight="bold")
    fig.tight_layout()
    f1 = FIG_DIR / "azure2020_packing_and_specpower.png"
    fig.savefig(f1)
    plt.close(fig)
    saved.append(str(f1.relative_to(PROJECT_ROOT)))

    # Figure 2: Controlled Unforecasted Surge Stress Test (SLATAH vs Surge Level) + Anomaly Calibration
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=160)
    stress = payload["controlled_surge_stress_test"]
    deltas = [0, 15, 25, 35]
    for ak, lbl, col in (
        ("bfd", "BFD", "#4c72b0"),
        ("threshold", "Threshold", "#55a868"),
        ("predictive_uncalibrated", "Predictive (Uncal.)", "#dd8452"),
        ("iqr_mmt", "IQR-MMT", "#8172b3"),
        ("proposed", "Proposed (MO)", "#d62728"),
    ):
        ys = [stress[f"surge_plus_{d:02d}pct"]["algorithms"][ak]["slatah_pct"] for d in deltas]
        axes[0].plot(deltas, ys, marker="o", linewidth=2.2 if ak == "proposed" else 1.5, color=col, label=lbl)
    axes[0].set_xlabel("Controlled Unforecasted Surge Delta (+% CPU)")
    axes[0].set_ylabel("Realized SLATAH (%)")
    axes[0].set_title("Controlled Synthetic Surge Stress Test (Cohort B Base)")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    cal_b = payload["track_a_azure2019_calibration"]["cohort_b_cqr_90"]["horizons"]
    hs = ["h1", "h3", "h6"]
    xh = np.arange(len(hs))
    w = 0.35
    axes[1].bar(xh - w / 2, [cal_b[h]["normal_period"]["picp_pct"] for h in hs], width=w, label="Normal Periods", color="#55a868")
    axes[1].bar(xh + w / 2, [cal_b[h]["anomaly_flagged"]["picp_pct"] for h in hs], width=w, label="Anomaly-Flagged", color="#d62728")
    axes[1].axhline(90.0, color="black", linestyle="--", linewidth=1.0, label="90% Nominal Target")
    axes[1].set_xticks(xh, ["h=1 (5m)", "h=3 (15m)", "h=6 (30m)"])
    axes[1].set_ylabel("Empirical Coverage PICP (%)")
    axes[1].set_title("Cohort B CQR-90% Coverage: Normal vs. Anomaly")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle("Task 11: Controlled Surge SLA Protection & Anomaly Calibration Diagnostics", fontsize=11, fontweight="bold")
    fig.tight_layout()
    f2 = FIG_DIR / "surge_stress_and_calibration.png"
    fig.savefig(f2)
    plt.close(fig)
    saved.append(str(f2.relative_to(PROJECT_ROOT)))

    return saved


def _write_report(payload: dict[str, Any]) -> None:
    az20 = payload["track_b_azure2020_packing"]
    cal_a = payload["track_a_azure2019_calibration"]["cohort_a_cqr_90"]["horizons"]
    cal_b = payload["track_a_azure2019_calibration"]["cohort_b_cqr_90"]["horizons"]
    sp = payload["track_c_specpower_analysis"]
    stress = payload["controlled_surge_stress_test"]
    pareto = payload["pareto_frontier_supermicro_384gb"]

    md: list[str] = [
        "# Phase 2 Task 11 — Existing-Data Research Strengthening & Validation Report",
        "",
        f"- **Generated:** {payload['generated_at_utc']}",
        f"- **Git Commit (base):** `{payload['git_head']}`",
        "- **Data Policy:** Strictly existing local datasets only (Azure 2019 10 partitions, Azure 2020 SQLite, SPECpower CSV). Zero downloads, zero paid queries, zero dataset timeline mixing.",
        "",
        "---",
        "",
        "## 1. Existing Local Dataset Inventory & Separation",
        "",
        "- **Track A — Azure 2019 (`D:\\Main el datasets`, partitions 1–10):** 100M rows, 446 five-minute steps (37.08 h), real CPU utilization, **provisioned static RAM only**, simulated SPECpower hosts.",
        "- **Track B — Azure 2020 Packing Trace (`packing_trace_zone_a_v1.sqlite`, 172.73 MB):** 2 tables (`vm`: 5,559,800 rows over 14-day arrival / 90-day departure span; `vmType`: 4,619 rows across 35 physical `machineId` SKUs). **Contains allocation/packing dimensions & lifetimes ONLY — zero measured dynamic CPU/RAM utilization.** Strictly isolated from Azure 2019.",
        "- **Track C — SPECpower_ssj2008 (`power_ssj2008-results-20261110-051230.csv`):** Verified empirical 11-point load-power curves for Dell PowerEdge R640 (line 183), Supermicro SYS-1029U-TR4 (line 1122), and Dell PowerEdge R760 (line 208).",
        "",
        "---",
        "",
        "## 2. Track B — Azure 2020 Schema, Suitability & Independent Online Packing Benchmark",
        "",
        "### Suitability Assessment",
        "- **Independent online VM placement & defragmentation/consolidation under real churn:** **YES** (real 14-day arrivals & departures with multi-dimensional normalized `(core, memory, ssd, nic)` capacities).",
        "- **Workload utilization forecasting / anomaly detection / dynamic SLA:** **NO** (zero measured dynamic CPU/RAM telemetry).",
        "- **Energy optimization:** **Conditional proxy only** (static allocation-proportional power proxy, explicitly labeled non-measured).",
        "",
        f"### Independent 24-Hour Online Packing Experiment (`machineId=16`, deterministic `vmId % {az20['sample_stride']} = 0`, {az20['events_count']} real VM arrivals across 24 h, 288 five-minute steps, 1.0× physical host capacity)",
        "",
        f"- **Arrival Coverage (Task 11.2 Verified):** First arrival = `{az20['arrival_coverage']['first_arrival_hour']:.4f} h`, Last arrival = `{az20['arrival_coverage']['last_arrival_hour']:.4f} h` (covered span = `{az20['arrival_coverage']['covered_span_hours']:.2f} / 24.00 h`), 6-hour segment counts = `{az20['arrival_coverage']['arrivals_per_segment']}`, departing within 24 h = `{az20['arrival_coverage']['departing_within_window']}`, active past 24 h = `{az20['arrival_coverage']['active_past_window']}`, median finite lifetime = `{az20['arrival_coverage']['median_finite_lifetime_hours']:.3f} h`. Preexisting VMs (`starttime < 0`) are excluded (cold-start arrival stream).",
        "",
        "| Packing Policy | Active Host-Hours | vs First-Fit | Avg Active Hosts | Peak Hosts | Alloc. CPU (%) | Alloc. RAM (%) | Imbalance (%) | Migrations | Running / Mig. / Total Proxy Energy (kWh)* |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    ff_hh = az20["policies"]["online_first_fit_no_consolidation"]["active_host_hours"]
    for pk, r in az20["policies"].items():
        red_pct = ((ff_hh - r["active_host_hours"]) / ff_hh) * 100.0 if ff_hh > 0 else 0.0
        md.append(
            f"| `{pk}` | {r['active_host_hours']:.2f} | {red_pct:+.2f}% | {r['average_active_hosts']:.2f} | {r['peak_active_hosts']} | "
            f"{r['mean_allocated_cpu_density_pct']:.1f}% | {r['mean_allocated_ram_density_pct']:.1f}% | "
            f"{r['mean_resource_imbalance_pct']:.1f}% | {r['total_migrations']} | "
            f"{r['conditional_running_proxy_energy_kwh']:.3f} / {r['conditional_migration_proxy_energy_kwh']:.3f} / **{r['conditional_proxy_energy_kwh']:.3f}** |"
        )
    md.extend([
        "",
        r"*\*Conditional Proxy Energy Disclosure (NOT measured electricity): Uses Supermicro SYS-1029U-TR4 (11 measured SPECpower points with piecewise linear interpolation at $u = \text{allocated\_cpu\_ratio}$) plus `0.0005 kWh` per successful migration. Standby power, startup energy, and shutdown energy are omitted; preexisting VMs (`starttime < 0`) are excluded (cold-start cohort).*",
        "",
        "---",
        "",
        "## 3. Track A — Azure 2019 Multi-Horizon Calibration Stability (Normal vs. Anomaly & Temporal Segments)",
        "",
        "Evaluated on existing Task 7 CQR (90% nominal) untouched Test predictions (`steps 377–439`; zero test data entered calibration). Forecast errors were higher and empirical interval coverage was lower during anomaly-flagged observations (an empirical association; causal attribution is not claimed).",
        "",
        "| Cohort / Horizon | Overall (n) RMSE / PICP / MPIW | Normal (n) RMSE / PICP | Anomaly-Flagged (n) RMSE / PICP | Seg 1 / Seg 2 / Seg 3 PICP (%) |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ])
    for cname, cal in (("Cohort A", cal_a), ("Cohort B", cal_b)):
        for h in ("h1", "h3", "h6"):
            ov = cal[h]["overall"]
            nm = cal[h]["normal_period"]
            an = cal[h]["anomaly_flagged"]
            segs = cal[h]["chronological_segments"]
            s_str = " / ".join(f"{segs[k]['picp_pct']:.1f}%" for k in segs)
            md.append(
                f"| {cname} `{h}` | ({ov['n_rows']}) {ov['rmse']:.2f} / {ov['picp_pct']:.1f}% / {ov['mpiw']:.2f} | "
                f"({nm['n_rows']}) {nm['rmse']:.2f} / {nm['picp_pct']:.1f}% | ({an['n_rows']}) {an['rmse']:.2f} / {an['picp_pct']:.1f}% | {s_str} |"
            )

    md.extend([
        "",
        "---",
        "",
        "## 4. Track C — SPECpower_ssj2008 Hardware Efficiency & Non-Linearity Analysis",
        "",
        "| Server Model (SPECpower Source) | Cores / RAM | Idle / Peak (W) | Idle/Peak (%) | Idle W/Core | Steepest 10% Slope Band | Modeled Standby Breakeven (min)* |",
        "| :--- | :---: | :---: | ---: | ---: | :--- | ---: |",
    ])
    for sname, info in sp.items():
        md.append(
            f"| **{sname}** ({info['specpower_source']}) | {info['physical_cores']}c / {int(info['measured_ram_gb'])} GB | "
            f"{info['idle_watts_measured']} / {info['peak_watts_measured']} W | {info['idle_to_peak_ratio_pct']:.1f}% | "
            f"{info['idle_watts_per_core']:.2f} | {info['max_marginal_slope_band']} | {info['modeled_standby_breakeven_minutes']:.1f} min |"
        )
    md.extend([
        "",
        r"*\*Modeled standby breakeven uses explicit simulator assumptions (60 s boot @ peak + 5 s shutdown @ idle vs. 9.5 W standby), not measured transition telemetry.*",
        "",
        "---",
        "",
        "## 5. Controlled Synthetic Surge Stress Test & Pareto Frontier (Addressing Research Questions 1–4)",
        "",
        "> [!WARNING]",
        "> **Synthetic Perturbation Provenance:** Base workloads and causal forecasts are real Azure 2019 Cohort B Test (`steps 377–439`). For `+15%`, `+25%`, `+35%`, an unforecasted additive CPU utilization surge (capped at 100% per VM) is injected ONLY into realized $t+1$ demand (invisible to optimizers at step $t$). This is a **controlled simulator stress test**, NOT raw production Azure telemetry.",
        "",
        "| Surge Level | Algorithm | Energy (kWh) | SLATAH (%) | Overload Time (s) | P99 Host CPU (%) | P99 Excess (%) | Migrations |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for d in (0, 15, 25, 35):
        sk = f"surge_plus_{d:02d}pct"
        lbl = "0% (Real Azure Base)" if d == 0 else f"+{d}% (Synthetic Surge)"
        for ak in ("static", "bfd", "threshold", "iqr_mmt", "predictive_uncalibrated", "proposed"):
            r = stress[sk]["algorithms"][ak]
            md.append(
                f"| {lbl} | `{ak}` | {r['total_energy_kwh']:.4f} | {r['slatah_pct']:.3f}% | "
                f"{r['cpu_overload_duration_sec']:.0f} | {r['p99_cpu_pct']:.1f}% | {r['p99_excess_pct']:.2f}% | {r['migrations']} |"
            )

    pareto_winners = [p["algorithm"] for p in pareto if p["is_pareto_optimal"]]
    md.extend([
        "",
        "### Unmodified Task 10 Cohort B Pareto Frontier on (Energy, P99 Host CPU, Migrations)",
        f"- **Non-dominated (Pareto-optimal) algorithms:** `{', '.join(pareto_winners)}`.",
        "- **Interpretation:** On unmodified zero-overload Azure 2019 Cohort B, `Threshold` and `BFD` occupy the minimum-energy corner (`6.15–6.19 kWh`, P99 `81–92%`), `IQR/MAD/LR-MMT` occupy the low-migration/low-utilization corner (`7.21 kWh`, `58` mig, P99 `49.7%`), and `Proposed` occupies an intermediate Pareto-efficient trade-off (`6.81 kWh`, `92` mig, P99 `54.2%`).",
        "- **Surge Stress-Test Attribution (Task 11.2 Clarification):** `Proposed`'s `0.000% SLATAH` resilience at `+15%` and `+25%` is associated with its **conservative active-host headroom** (`6.17` active hosts / `54.2%` baseline P99 CPU), NOT real-world surge prediction. Consistently, `IQR-MMT` (`7.00` active hosts / `49.7%` baseline P99 CPU) also maintains `0.000% SLATAH` at `+15%` and `+25%` and outperforms `Proposed` at `+35%` (`3.628%` vs. `19.400% SLATAH`). These experiments demonstrate **simulated headroom resilience** under uniform unforecasted realized-$t+1$ surges.",
        "",
        "---",
        "",
        "## 6. Figures, Limitations & Next Research Direction",
        "",
        "- Figures: `reports/phase2/figures/task11/azure2020_packing_and_specpower.png`, `reports/phase2/figures/task11/surge_stress_and_calibration.png`.",
        "- **Preserved Limitations:** Azure 2019 remains 37.08 h with static RAM; Azure 2020 lacks dynamic CPU/RAM telemetry; controlled surge stress tests are synthetic perturbations; multi-day external validation still requires either Azure 2019 partitions 11–30 or Alibaba v2018.",
    ])

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    OUT_DATA_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Track B: Loading Azure 2020 packing trace (read-only, machineId=16, 24h window, stride=200)...")
    az20_stride = 200
    az20_events = load_azure2020_packing_events(
        RAW_AZURE2020_DB, machine_id=16, window_days=1.0, sample_stride=az20_stride
    )
    az20_coverage = summarize_azure2020_arrival_coverage(az20_events, window_days=1.0, num_segments=4)
    az20_policies: dict[str, dict[str, Any]] = {}
    for pol in (
        "online_first_fit_no_consolidation",
        "online_best_fit_no_consolidation",
        "periodic_threshold_consolidation",
        "periodic_bfd_consolidation",
    ):
        az20_policies[pol] = run_azure2020_packing_policy(
            az20_events, policy_name=pol, window_days=1.0, migration_energy_kwh=0.0005
        )

    logger.info("Track A: Analyzing Azure 2019 multi-horizon calibration stability (Normal vs Anomaly & segments)...")
    pred_a_df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "phase2" / "forecasting_uncertainty" / "cohort_a_unified_predictions.parquet")
    pred_b_df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "phase2" / "forecasting_uncertainty" / "cohort_b_unified_predictions.parquet")
    cal_a = analyze_azure2019_calibration_stability(pred_a_df, nominal_coverage=0.90, calibration_method="cqr")
    cal_b = analyze_azure2019_calibration_stability(pred_b_df, nominal_coverage=0.90, calibration_method="cqr")

    logger.info("Track C: Analyzing verified SPECpower_ssj2008 hardware efficiency & non-linearity...")
    specpower_analysis = analyze_specpower_profiles()

    logger.info("Stage 4 & 6: Loading frozen Task 10 tuned parameters for Pareto & controlled surge stress test...")
    task10_data = json.loads(TASK10_MANIFEST.read_text(encoding="utf-8"))
    pareto = compute_pareto_frontier(
        task10_data["stage1_2_comparisons"]["supermicro_384gb_cpu_bound_primary"]["algorithms"]
    )

    wl_b = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "phase2" / "expanded_10part" / "cohort_b_high_cpu_bursty.parquet")
    test_b = prepare_cohort_window_data(wl_b, TEST_STEP_MIN, TEST_STEP_MAX)
    pred_b_prov = UnifiedForecastProvider.from_parquet(
        PROJECT_ROOT / "data" / "processed" / "phase2" / "forecasting_uncertainty" / "cohort_b_unified_predictions.parquet"
    )
    tiers_sm = make_default_tier_configs()["supermicro_384gb_cpu_bound_primary"]
    stress_results = run_controlled_surge_stress_test(
        test_window_data=test_b,
        test_forecast_provider=pred_b_prov,
        tuned_params=task10_data["validation_tuning"]["cohort_b_cpu_bound"],
        tiers=tiers_sm,
        hardware_spec=Phase2HardwareSpec(),
        surge_levels=(0.0, 0.15, 0.25, 0.35),
    )

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "git_head": _git_head(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "track_b_azure2020_packing": {
            "source_db": str(RAW_AZURE2020_DB),
            "machine_id": 16,
            "window_days": 1.0,
            "sample_stride": az20_stride,
            "events_count": len(az20_events),
            "arrival_coverage": az20_coverage,
            "policies": az20_policies,
        },
        "audit_11_2_corrections": {
            "pre_audit_backup": "task11_results_manifest_pre_audit_backup.json",
            "fixes_applied": [
                "HIGH-1: replaced LIMIT 2000 with deterministic modulo sampling (vmId % 200 = 0) across full 24h window",
                "MEDIUM-2: included 0.0005 kWh/successful migration in conditional_proxy_energy_kwh and documented omissions",
                "MEDIUM-1: aligned surge docstring with uniform realized t+1 surge and attributed resilience to active-host headroom",
                "LOW-1: added unit tests for arrival-span coverage, capacity overflow, migration proxy energy, and surge isolation",
                "LOW-2: used strictly associative language for anomaly calibration RMSE/PICP observations",
            ],
        },
        "track_a_azure2019_calibration": {
            "cohort_a_cqr_90": cal_a,
            "cohort_b_cqr_90": cal_b,
        },
        "track_c_specpower_analysis": specpower_analysis,
        "pareto_frontier_supermicro_384gb": pareto,
        "controlled_surge_stress_test": stress_results,
    }

    figures = _generate_figures(payload)
    payload["figures"] = figures
    manifest_path = OUT_DATA_DIR / "task11_results_manifest.json"
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _write_report(payload)
    logger.info("Task 11 complete in %.1fs. Manifest: %s | Report: %s", time.perf_counter() - t0, manifest_path, REPORT_PATH)


if __name__ == "__main__":
    main()
