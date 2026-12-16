"""Phase 2 Task 10 — Comprehensive Research & Experimental Validation Runner.

Executes Stages 1–8 of Task 10 deterministically on unmodified Azure 2019 10-partition
traces and verified SPECpower_ssj2008 server profiles:
  - Stage 1 & 2: CPU-bound evaluation (Supermicro SYS-1029U-TR4 384 GB measured,
    Dell R640 512 GB controlled capacity-scaling + DRAM offset, Dell R640 192 GB
    RAM-bound reference, Cohort A control) across all 9 algorithms (Static, FFD, BFD,
    Threshold, IQR-MMT, MAD-MMT, LR-MMT, PredictiveEnergyAware, Proposed).
  - Stage 3: 14-dimension sensitivity analysis + 5-variant ablation study.
  - Stage 4: Rolling-origin temporal evaluation across 3 disjoint chronological test windows
    + local 10-partition coverage audit.
  - Stage 5: Genuine 3-tier measured heterogeneous SPECpower hardware pool evaluation.
  - Stage 6: External dataset feasibility & acquisition plan (Alibaba 2018, Google 2019).
  - Stage 7: Paired statistical analysis (independent seeds + disjoint windows).
  - Stage 8: Machine-readable manifest, publication-quality figures, and full report.

Preserves all Phase 1 and Task 2–9 artifacts and raw datasets untouched.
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
from optimization.algorithms.uncertainty_anomaly import (  # noqa: E402
    UncertaintyAnomalyConfig,
    UncertaintyAnomalyOptimizer,
)
from optimization.metrics.sla_metrics import PDMAssumptions  # noqa: E402
from optimization.models import MultiObjectiveWeights  # noqa: E402
from optimization.multi_objective import (  # noqa: E402
    MultiObjectiveEvaluator,
    NormalizationReferences,
)
from optimization.phase2_benchmark import (  # noqa: E402
    TEST_STEP_MAX,
    TEST_STEP_MIN,
    VAL_STEP_MAX,
    VAL_STEP_MIN,
    Phase2HardwareSpec,
    build_validation_unified_predictions,
    load_canonical_r640_profile,
    preindex_forecast_provider,
    prepare_cohort_window_data,
)
from optimization.phase2_task10_validation import (  # noqa: E402
    HostTierSpec,
    apply_modeled_dram_power_offset,
    get_supermicro_1029u_tr4_profile,
    make_default_tier_configs,
    run_nine_algorithm_comparison,
    run_task10_simulation,
    summarize_paired_samples,
    tune_task10_algorithms_on_validation,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_phase2_task10_validation")

OUT_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "phase2" / "task10_validation"
FIG_DIR = PROJECT_ROOT / "reports" / "phase2" / "figures" / "task10"
REPORT_PATH = PROJECT_ROOT / "reports" / "phase2" / "task10_comprehensive_validation_report.md"

ALGO_ORDER = [
    "static",
    "ffd",
    "bfd",
    "threshold",
    "iqr_mmt",
    "mad_mmt",
    "lr_mmt",
    "predictive_uncalibrated",
    "proposed",
]
ALGO_SHORT = {
    "static": "Static",
    "ffd": "FFD",
    "bfd": "BFD",
    "threshold": "Threshold",
    "iqr_mmt": "IQR-MMT",
    "mad_mmt": "MAD-MMT",
    "lr_mmt": "LR-MMT",
    "predictive_uncalibrated": "Predictive (Uncal.)",
    "proposed": "Proposed (MO)",
}


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def _load_cohort(cohort_key: str) -> tuple[pd.DataFrame, pd.DataFrame, UnifiedForecastProvider]:
    base_data = PROJECT_ROOT / "data" / "processed" / "phase2"
    if cohort_key == "cohort_b":
        wl = pd.read_parquet(base_data / "expanded_10part" / "cohort_b_high_cpu_bursty.parquet")
        anom = pd.read_parquet(base_data / "anomaly_detection" / "cohort_b_anomaly_scores.parquet")
        pred_path = base_data / "forecasting_uncertainty" / "cohort_b_unified_predictions.parquet"
    else:
        wl = pd.read_parquet(base_data / "expanded_10part" / "cohort_a_representative.parquet")
        anom = pd.read_parquet(base_data / "anomaly_detection" / "cohort_a_anomaly_scores.parquet")
        pred_path = base_data / "forecasting_uncertainty" / "cohort_a_unified_predictions.parquet"
    return wl, anom, UnifiedForecastProvider.from_parquet(pred_path)


def _run_14dim_sensitivity(
    test_window: dict[str, Any],
    test_provider: UnifiedForecastProvider,
    tuned_proposed: dict[str, Any],
    base_tiers: list[HostTierSpec],
    base_hw: Phase2HardwareSpec,
) -> dict[str, list[dict[str, Any]]]:
    """Run all 14 Task 10 Stage 3 sensitivity dimensions cleanly on Cohort B CPU-bound."""
    prop_dict = {k: v for k, v in tuned_proposed.items() if k != "validation_fitness"}
    base_cfg = UncertaintyAnomalyConfig(**prop_dict)
    preidx_90 = preindex_forecast_provider(test_provider, test_window["eval_steps"], 0.90)
    preidx_80 = preindex_forecast_provider(test_provider, test_window["eval_steps"], 0.80)

    def _run_one(
        tiers: list[HostTierSpec] = base_tiers,
        hw: Phase2HardwareSpec = base_hw,
        cfg: UncertaintyAnomalyConfig = base_cfg,
        pdm: PDMAssumptions | None = None,
        placement_mode: str = "round_robin",
        seed: int = 42,
        preidx: dict[tuple[int, int, str], dict[str, Any]] = preidx_90,
    ) -> dict[str, Any]:
        opt = UncertaintyAnomalyOptimizer(config=cfg, name="Proposed (Sensitivity)")
        r = run_task10_simulation(
            optimizer=opt,
            window_data=test_window,
            tiers=tiers,
            hardware_spec=hw,
            preindexed_predictions=preidx,
            pdm_assumptions=pdm,
            initial_placement_mode=placement_mode,
            placement_seed=seed,
        )
        sm = r["sla_metrics"]
        return {
            "total_energy_kwh": r["total_energy_kwh"],
            "effective_power_w": r["effective_average_total_power_watts"],
            "slatah_pct": sm["slatah_pct"],
            "pdm_pct": sm["pdm_pct"],
            "slav_pct": sm["slav_pct"],
            "esv_kwh": sm["esv_kwh"],
            "cpu_overload_sec": sm["cpu_overload_duration_sec"],
            "p95_util_pct": sm["p95_host_cpu_utilization_pct"],
            "p99_util_pct": sm["p99_host_cpu_utilization_pct"],
            "migrations": r["vm_migration_count"],
            "avg_active_hosts": r["average_active_hosts"],
            "unplaced_vms": r["unplaced_vm_count"],
        }

    sm_prof = get_supermicro_1029u_tr4_profile()
    r640_prof = load_canonical_r640_profile()
    sweeps: dict[str, list[dict[str, Any]]] = {}

    # 1. CPU overcommit ratios
    sweeps["1_cpu_overcommit_ratio"] = []
    for oc in (1.5, 2.0, 2.5, 3.0):
        t = [HostTierSpec("Supermicro 384GB", 10, 56.0, 384.0, sm_prof, oc, True, "overcommit sweep")]
        sweeps["1_cpu_overcommit_ratio"].append({"value": oc, **_run_one(tiers=t)})

    # 2. Host RAM capacity
    sweeps["2_host_ram_capacity_gb"] = []
    for ram_gb, cnt in ((192.0, 14), (384.0, 10), (512.0, 10)):
        t = [HostTierSpec(f"Supermicro {int(ram_gb)}GB", cnt, 56.0, ram_gb, sm_prof, 2.5, ram_gb == 384.0, "RAM sweep")]
        sweeps["2_host_ram_capacity_gb"].append({"value_gb": ram_gb, "hosts": cnt, **_run_one(tiers=t)})

    # 3. Standby power (modeled assumption)
    sweeps["3_standby_power_watts"] = []
    for p_stby in (5.0, 9.5, 15.0, 25.0):
        hw = Phase2HardwareSpec(**{**base_hw.__dict__, "assumed_standby_watts": p_stby})
        sweeps["3_standby_power_watts"].append({"value_w": p_stby, **_run_one(hw=hw)})

    # 4. Low-power consumption (modeled assumption)
    sweeps["4_low_power_watts"] = []
    for p_low in (8.0, 12.0, 20.0):
        hw = Phase2HardwareSpec(**{**base_hw.__dict__, "assumed_low_power_watts": p_low})
        sweeps["4_low_power_watts"].append({"value_w": p_low, **_run_one(hw=hw)})

    # 5. Startup latency (modeled assumption)
    sweeps["5_startup_latency_sec"] = []
    for lat in (30.0, 60.0, 120.0):
        hw = Phase2HardwareSpec(**{**base_hw.__dict__, "assumed_startup_latency_sec": lat})
        sweeps["5_startup_latency_sec"].append({"value_sec": lat, **_run_one(hw=hw)})

    # 6. Shutdown latency (modeled assumption)
    sweeps["6_shutdown_latency_sec"] = []
    for lat in (2.0, 5.0, 15.0):
        hw = Phase2HardwareSpec(**{**base_hw.__dict__, "assumed_shutdown_latency_sec": lat})
        sweeps["6_shutdown_latency_sec"].append({"value_sec": lat, **_run_one(hw=hw)})

    # 7. Migration energy (modeled assumption)
    sweeps["7_migration_energy_kwh"] = []
    for e_mig in (0.00025, 0.0005, 0.001, 0.002):
        hw = Phase2HardwareSpec(**{**base_hw.__dict__, "assumed_migration_energy_kwh": e_mig})
        cfg = UncertaintyAnomalyConfig(**{**prop_dict, "migration_energy_kwh": e_mig})
        sweeps["7_migration_energy_kwh"].append({"value_kwh": e_mig, **_run_one(hw=hw, cfg=cfg)})

    # 8. Migration duration (PDM modeling assumption)
    sweeps["8_migration_duration_sec"] = []
    for dt_mig in (15.0, 30.0, 60.0, 120.0):
        pdm = PDMAssumptions(beta_mig=0.10, migration_duration_sec=dt_mig, time_step_seconds=300.0)
        sweeps["8_migration_duration_sec"].append({"value_sec": dt_mig, **_run_one(pdm=pdm)})

    # 9. PDM beta_mig degradation assumption
    sweeps["9_pdm_beta_mig"] = []
    for beta in (0.05, 0.10, 0.15):
        pdm = PDMAssumptions(beta_mig=beta, migration_duration_sec=30.0, time_step_seconds=300.0)
        sweeps["9_pdm_beta_mig"].append({"value": beta, **_run_one(pdm=pdm)})

    # 10. DRAM power offset (explicitly modeled sensitivity on R640 512 GB)
    sweeps["10_dram_power_offset_watts"] = []
    for off_w in (0.0, 10.0, 20.0, 30.0):
        prof = apply_modeled_dram_power_offset(r640_prof, off_w)
        t = [HostTierSpec(f"R640 512GB +{int(off_w)}W", 10, 56.0, 512.0, prof, 2.5, False, "modeled DRAM offset")]
        sweeps["10_dram_power_offset_watts"].append({"value_w": off_w, **_run_one(tiers=t)})

    # 11. Initial placement fairness
    sweeps["11_initial_placement"] = []
    for mode, seed in (
        ("round_robin", 42),
        ("distributed_load_balanced", 42),
        ("seeded_random", 42),
        ("seeded_random", 101),
        ("seeded_random", 202),
    ):
        sweeps["11_initial_placement"].append(
            {"mode": mode, "seed": seed, **_run_one(placement_mode=mode, seed=seed)}
        )

    # 12. Forecast uncertainty (coverage + calibration strategy)
    sweeps["12_forecast_uncertainty"] = []
    for label, strat, cov, pidx in (
        ("no_uncertainty", "split_conformal", 0.90, preidx_90),
        ("split_conformal_80pct", "split_conformal", 0.80, preidx_80),
        ("split_conformal_90pct", "split_conformal", 0.90, preidx_90),
        ("cqr_90pct", "cqr", 0.90, preidx_90),
        ("hybrid_anomaly_cqr_90pct", "hybrid_anomaly_cqr", 0.90, preidx_90),
    ):
        cfg = UncertaintyAnomalyConfig(
            **{
                **prop_dict,
                "use_uncertainty": label != "no_uncertainty",
                "interval_strategy": strat,
                "nominal_coverage": cov,
            }
        )
        sweeps["12_forecast_uncertainty"].append({"variant": label, **_run_one(cfg=cfg, preidx=pidx)})

    # 13. Anomaly detection contribution
    sweeps["13_anomaly_detection"] = []
    for label, use_a, thr in (
        ("disabled", False, 0.50),
        ("thr_0.25", True, 0.25),
        ("thr_0.40", True, 0.40),
        ("thr_0.55", True, 0.55),
        ("thr_0.75", True, 0.75),
    ):
        cfg = UncertaintyAnomalyConfig(**{**prop_dict, "use_anomaly": use_a, "anomaly_risk_threshold": thr})
        sweeps["13_anomaly_detection"].append({"variant": label, **_run_one(cfg=cfg)})

    # 14. Consolidation & migration penalties
    sweeps["14_consolidation_and_migration_penalties"] = []
    for cons_thr, mig_pen in ((0.20, 1.0), (0.30, 1.25), (0.40, 1.25), (0.45, 1.50), (0.45, 2.50)):
        cfg = UncertaintyAnomalyConfig(
            **{**prop_dict, "consolidation_threshold": cons_thr, "migration_penalty_factor": mig_pen}
        )
        sweeps["14_consolidation_and_migration_penalties"].append(
            {"consolidation_threshold": cons_thr, "migration_penalty_factor": mig_pen, **_run_one(cfg=cfg)}
        )

    return sweeps


def _run_5variant_ablation(
    test_window: dict[str, Any],
    test_provider: UnifiedForecastProvider,
    tuned_proposed: dict[str, Any],
    tiers: list[HostTierSpec],
    hardware_spec: Phase2HardwareSpec,
    static_ref_energy: float,
) -> dict[str, dict[str, Any]]:
    """Run 5-variant ablation study (preserving production Task 9 safety untouched)."""
    prop_dict = {k: v for k, v in tuned_proposed.items() if k != "validation_fitness"}
    preidx = preindex_forecast_provider(test_provider, test_window["eval_steps"], 0.90)
    cluster_size = sum(t.count for t in tiers)
    evaluator = MultiObjectiveEvaluator(
        weights=MultiObjectiveWeights(),
        references=NormalizationReferences(
            e_ref_kwh=max(1e-4, static_ref_energy),
            sla_ref_magnitude=1.0,
            migrations_ref=float(max(50, test_window["vm_count"])),
            transitions_ref=float(max(20, 2 * cluster_size)),
        ),
    )

    specs: list[tuple[str, str, dict[str, Any], bool]] = [
        ("full_proposed", "Full Proposed (Uncertainty + Anomaly + Predictive MO)", prop_dict, False),
        ("without_uncertainty", "Without Uncertainty (Point + Anomaly MO)", {**prop_dict, "use_uncertainty": False}, False),
        ("without_anomaly", "Without Anomaly (Uncertainty-Only MO)", {**prop_dict, "use_anomaly": False}, False),
        ("without_predictive_forecasting", "Without Predictive Forecasting (Persistence Fallback MO)", {**prop_dict, "use_uncertainty": False, "use_anomaly": False}, True),
        ("without_migration_safeguard_isolated", "Without Migration Cooldown/Benefit Safeguard (Isolated Sim Ablation)", {**prop_dict, "cooldown_steps": 0, "migration_penalty_factor": 0.0}, False),
    ]

    out: dict[str, dict[str, Any]] = {}
    for key, label, cfg_d, no_fcast in specs:
        cfg = UncertaintyAnomalyConfig(**cfg_d)
        opt = UncertaintyAnomalyOptimizer(config=cfg, evaluator=evaluator, name=label)
        out[key] = run_task10_simulation(
            optimizer=opt,
            window_data=test_window,
            tiers=tiers,
            hardware_spec=hardware_spec,
            static_reference_energy_kwh=static_ref_energy,
            evaluator=evaluator,
            preindexed_predictions=preidx,
            use_persistence_forecasts_for_ablation=no_fcast,
        )
    return out


def _generate_figures(payload: dict[str, Any]) -> list[str]:
    """Generate 4 publication-quality PNG figures strictly from experiment outputs."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    sm_algos = payload["stage1_2_comparisons"]["supermicro_384gb_cpu_bound_primary"]["algorithms"]
    r640_512 = payload["stage1_2_comparisons"]["r640_512gb_controlled_scaling"]["algorithms"]

    # Figure 1: Energy vs SLATAH Trade-Off (Supermicro 384 GB & R640 512 GB)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)
    for ax, data, title in (
        (axes[0], sm_algos, "Supermicro SYS-1029U-TR4 (384 GB Measured, 2.5x)"),
        (axes[1], r640_512, "Dell R640 (512 GB Controlled Scaling, 2.5x)"),
    ):
        for k in ALGO_ORDER:
            r = data[k]
            e = r["total_energy_kwh"]
            s = r["sla_metrics"]["slatah_pct"]
            marker = "*" if k == "proposed" else "o"
            size = 180 if k == "proposed" else 70
            color = "#d62728" if k == "proposed" else ("#1f77b4" if k == "static" else "#2ca02c")
            ax.scatter(e, s, s=size, marker=marker, color=color, zorder=4)
            ax.annotate(ALGO_SHORT[k], (e, s), textcoords="offset points", xytext=(5, 4), fontsize=8)
        ax.set_xlabel("Total Energy (kWh)")
        ax.set_ylabel("SLATAH (%)")
        ax.set_title(title, fontsize=10)
        ax.grid(True, alpha=0.3)
    fig.suptitle("Task 10: Energy vs. CPU Overload (SLATAH) Trade-Off — Cohort B", fontsize=11, fontweight="bold")
    fig.tight_layout()
    p1 = FIG_DIR / "cpu_bound_energy_vs_slatah.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(str(p1.relative_to(PROJECT_ROOT)))

    # Figure 2: 4-Panel 9-Algorithm Comparison (Supermicro 384 GB Primary)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), dpi=160)
    labels = [ALGO_SHORT[k] for k in ALGO_ORDER]
    colors = ["#4c72b0" if k != "proposed" else "#d62728" for k in ALGO_ORDER]
    x = np.arange(len(labels))

    axes[0, 0].bar(x, [sm_algos[k]["total_energy_kwh"] for k in ALGO_ORDER], color=colors)
    axes[0, 0].set_title("Total Energy (kWh)")
    axes[0, 0].set_xticks(x, labels, rotation=30, ha="right", fontsize=8)
    axes[0, 0].grid(axis="y", alpha=0.3)

    axes[0, 1].bar(x, [sm_algos[k]["sla_metrics"]["slatah_pct"] for k in ALGO_ORDER], color=colors)
    axes[0, 1].set_title("SLATAH (%) — Realized CPU Overload")
    axes[0, 1].set_xticks(x, labels, rotation=30, ha="right", fontsize=8)
    axes[0, 1].grid(axis="y", alpha=0.3)

    w = 0.38
    axes[1, 0].bar(x - w / 2, [sm_algos[k]["sla_metrics"]["p95_host_cpu_utilization_pct"] for k in ALGO_ORDER], width=w, label="P95 CPU %", color="#55a868")
    axes[1, 0].bar(x + w / 2, [sm_algos[k]["sla_metrics"]["p99_host_cpu_utilization_pct"] for k in ALGO_ORDER], width=w, label="P99 CPU %", color="#c44e52")
    axes[1, 0].axhline(100.0, color="black", linestyle="--", linewidth=1.0, label="100% Physical Cores")
    axes[1, 0].set_title("Tail Active Host CPU Utilization (%)")
    axes[1, 0].set_xticks(x, labels, rotation=30, ha="right", fontsize=8)
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(axis="y", alpha=0.3)

    axes[1, 1].bar(x, [sm_algos[k]["vm_migration_count"] for k in ALGO_ORDER], color=colors)
    axes[1, 1].set_title("Successful VM Migrations")
    axes[1, 1].set_xticks(x, labels, rotation=30, ha="right", fontsize=8)
    axes[1, 1].grid(axis="y", alpha=0.3)

    fig.suptitle("Task 10: Nine-Algorithm Comparison on Supermicro SYS-1029U-TR4 (384 GB, 2.5x)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    p2 = FIG_DIR / "algorithm_comparison_panels.png"
    fig.savefig(p2)
    plt.close(fig)
    saved.append(str(p2.relative_to(PROJECT_ROOT)))

    # Figure 3: Key Sensitivity Curves & 5-Variant Ablation
    sens = payload["stage3_sensitivity"]
    abl = payload["stage3_ablation"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), dpi=160)

    oc_rows = sens["1_cpu_overcommit_ratio"]
    axes[0].plot([r["value"] for r in oc_rows], [r["total_energy_kwh"] for r in oc_rows], marker="o", label="Energy (kWh)")
    ax0b = axes[0].twinx()
    ax0b.plot([r["value"] for r in oc_rows], [r["slatah_pct"] for r in oc_rows], marker="s", color="#d62728", label="SLATAH (%)")
    axes[0].set_xlabel("CPU Overcommit Ratio")
    axes[0].set_ylabel("Energy (kWh)")
    ax0b.set_ylabel("SLATAH (%)", color="#d62728")
    axes[0].set_title("Sensitivity: CPU Overcommit")
    axes[0].grid(True, alpha=0.3)

    dram_rows = sens["10_dram_power_offset_watts"]
    axes[1].plot([r["value_w"] for r in dram_rows], [r["total_energy_kwh"] for r in dram_rows], marker="o", color="#8172b3")
    axes[1].set_xlabel("Modeled DRAM Power Offset (W/host)")
    axes[1].set_ylabel("Total Energy (kWh)")
    axes[1].set_title("Sensitivity: R640 512GB DRAM Offset")
    axes[1].grid(True, alpha=0.3)

    abl_keys = list(abl.keys())
    abl_short = ["Full\nProposed", "No\nUncert.", "No\nAnomaly", "No\nForecast", "No Mig.\nSafeguard"]
    axes[2].bar(np.arange(len(abl_keys)), [abl[k]["total_energy_kwh"] for k in abl_keys], color="#4c72b0")
    axes[2].set_xticks(np.arange(len(abl_keys)), abl_short, fontsize=8)
    axes[2].set_ylabel("Total Energy (kWh)")
    axes[2].set_title("5-Variant Ablation Study")
    axes[2].grid(axis="y", alpha=0.3)

    fig.suptitle("Task 10: Sensitivity Analysis & Component Ablation — Cohort B", fontsize=11, fontweight="bold")
    fig.tight_layout()
    p3 = FIG_DIR / "sensitivity_and_ablation.png"
    fig.savefig(p3)
    plt.close(fig)
    saved.append(str(p3.relative_to(PROJECT_ROOT)))

    # Figure 4: Heterogeneous Pool & Initial Placement Seed Stability
    het = payload["stage5_heterogeneous"]["algorithms"]
    seed_runs = payload["stage7_statistics"]["seed_runs"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=160)

    axes[0].bar(x, [het[k]["total_energy_kwh"] for k in ALGO_ORDER], color=colors)
    axes[0].set_xticks(x, labels, rotation=30, ha="right", fontsize=8)
    axes[0].set_ylabel("Total Energy (kWh)")
    axes[0].set_title("Stage 5: 3-Tier Measured Heterogeneous Pool")
    axes[0].grid(axis="y", alpha=0.3)

    key_algos = ["static", "threshold", "iqr_mmt", "lr_mmt", "predictive_uncalibrated", "proposed"]
    box_data = [[sr["algorithms"][k]["total_energy_kwh"] for sr in seed_runs] for k in key_algos]
    axes[1].boxplot(box_data, tick_labels=[ALGO_SHORT[k] for k in key_algos])
    axes[1].tick_params(axis="x", rotation=25, labelsize=8)
    axes[1].set_ylabel("Total Energy (kWh)")
    axes[1].set_title("Stage 7: Energy Stability Across 5 Placement Seeds")
    axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle("Task 10: Heterogeneous Hardware & Multi-Seed Robustness", fontsize=11, fontweight="bold")
    fig.tight_layout()
    p4 = FIG_DIR / "heterogeneous_and_placement.png"
    fig.savefig(p4)
    plt.close(fig)
    saved.append(str(p4.relative_to(PROJECT_ROOT)))

    return saved


def _algo_table_md(algos: dict[str, dict[str, Any]]) -> str:
    lines = [
        "| Algorithm | Energy (kWh) | vs Static (%) | Eff. Power (W) | SLATAH (%) | Ovl. Time (s) | P95 / P99 CPU (%) | PDM (%) | SLAV (%) | ESV (kWh) | Migrations | Avg Hosts |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k in ALGO_ORDER:
        r = algos[k]
        sm = r["sla_metrics"]
        lines.append(
            f"| {ALGO_SHORT[k]} | {r['total_energy_kwh']:.4f} | {r['energy_reduction_pct']:+.2f}% | "
            f"{r['effective_average_total_power_watts']:.1f} | {sm['slatah_pct']:.3f}% | "
            f"{sm['cpu_overload_duration_sec']:.0f} | "
            f"{sm['p95_host_cpu_utilization_pct']:.1f} / {sm['p99_host_cpu_utilization_pct']:.1f} | "
            f"{sm['pdm_pct']:.4f}% | {sm['slav_pct']:.6f}% | {sm['esv_kwh']:.6f} | "
            f"{r['vm_migration_count']} | {r['average_active_hosts']:.2f} |"
        )
    return "\n".join(lines)


def _write_comprehensive_report(payload: dict[str, Any]) -> None:
    """Write comprehensive Stage 8 research report from verified experiment JSON."""
    sm_res = payload["stage1_2_comparisons"]["supermicro_384gb_cpu_bound_primary"]
    r640_512 = payload["stage1_2_comparisons"]["r640_512gb_controlled_scaling"]
    r640_192 = payload["stage1_2_comparisons"]["r640_192gb_ram_bound_ref"]
    cohort_a = payload["stage1_2_comparisons"]["cohort_a_ram_bound_control"]
    het = payload["stage5_heterogeneous"]
    abl = payload["stage3_ablation"]
    sens = payload["stage3_sensitivity"]
    roll = payload["stage4_rolling_origin"]
    stat_res = payload["stage7_statistics"]

    md: list[str] = [
        "# Phase 2 Task 10 — Comprehensive Research & Experimental Validation Report",
        "",
        f"- **Generated:** {payload['generated_at_utc']}",
        f"- **Git Commit (base):** `{payload['git_head']}`",
        "- **Dataset:** Azure Public Dataset v2 (2019), 10 sequential CPU partitions (37.08 hours / 446 five-minute steps; untouched Test steps 377–439 = 5.25 hours).",
        "- **Scientific Integrity:** Zero workload modification; zero test-set tuning; explicit separation of measured SPECpower values, simulated capacity approximations, and modeling assumptions.",
        "- **Task 10.2 Audit Corrections Applied:** Corrected resource-binding classification (`co_bound` vs `vcpu_overcommit_and_peak_cpu_bound` vs `ram_bound`), symmetric validation-only `lower_threshold` search for `IQR-MMT`/`MAD-MMT`/`LR-MMT`, explicit placement-robustness statistical scope, heterogeneous `power_profile=None` simulator initialization, and post-hoc sensitivity labeling. Pre-audit manifest archived as `task10_results_manifest_pre_audit_backup.json`.",
        "",
        "---",
        "",
        "## 1. Hardware Configurations & Power Model Provenance",
        "",
        "| Configuration | Provenance | Hosts | Cores / Host | RAM / Host | CPU OC | Min Hosts (RAM / vCPU OC / Peak CPU / Avg CPU) | Audited Binding Regime (Cohort B) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :--- |",
        f"| **Supermicro SYS-1029U-TR4 (384 GB Measured)** | **Measured** SPECpower CSV line 1122 | 10 | 56 | 384 GB (measured) | 2.5× | {sm_res['feasibility']['min_hosts_by_ram']} / {sm_res['feasibility']['min_hosts_by_vcpu_overcommit']} / {sm_res['feasibility']['min_hosts_by_peak_physical_cpu']} / {sm_res['feasibility']['min_hosts_by_avg_physical_cpu']} | `{sm_res['feasibility']['binding_regime']}` (RAM {sm_res['feasibility']['cluster_ram_allocation_pct']}%, vCPU {sm_res['feasibility']['cluster_vcpu_allocation_pct']}%, Peak Phys CPU {sm_res['feasibility']['cluster_peak_physical_cpu_pct']}%) |",
        f"| **Dell PowerEdge R640 (512 GB Controlled Scaling)** | **Simulated capacity** + measured R640 power curve (CSV line 183) | 10 | 56 | 512 GB (simulated) | 2.5× | {r640_512['feasibility']['min_hosts_by_ram']} / {r640_512['feasibility']['min_hosts_by_vcpu_overcommit']} / {r640_512['feasibility']['min_hosts_by_peak_physical_cpu']} / {r640_512['feasibility']['min_hosts_by_avg_physical_cpu']} | `{r640_512['feasibility']['binding_regime']}` (RAM {r640_512['feasibility']['cluster_ram_allocation_pct']}%, vCPU {r640_512['feasibility']['cluster_vcpu_allocation_pct']}%, Peak Phys CPU {r640_512['feasibility']['cluster_peak_physical_cpu_pct']}%) |",
        f"| **Dell PowerEdge R640 (192 GB RAM-Bound Ref.)** | **Measured** SPECpower CSV line 183 (row 181) | 14 | 56 | 192 GB (measured) | 1.5× | {r640_192['feasibility']['min_hosts_by_ram']} / {r640_192['feasibility']['min_hosts_by_vcpu_overcommit']} / {r640_192['feasibility']['min_hosts_by_peak_physical_cpu']} / {r640_192['feasibility']['min_hosts_by_avg_physical_cpu']} | `{r640_192['feasibility']['binding_regime']}` (RAM {r640_192['feasibility']['cluster_ram_allocation_pct']}%, vCPU {r640_192['feasibility']['cluster_vcpu_allocation_pct']}%, Peak Phys CPU {r640_192['feasibility']['cluster_peak_physical_cpu_pct']}%) |",
        f"| **3-Tier Heterogeneous Pool** | **100% Measured** (4× Supermicro + 3× R640 + 3× R760 CSV line 208) | 10 | 56–64 | 192–512 GB (measured) | 2.5× | {het['feasibility']['min_hosts_by_ram']} / {het['feasibility']['min_hosts_by_vcpu_overcommit']} / {het['feasibility']['min_hosts_by_peak_physical_cpu']} / {het['feasibility']['min_hosts_by_avg_physical_cpu']} | `{het['feasibility']['binding_regime']}` (RAM {het['feasibility']['cluster_ram_allocation_pct']}%, vCPU {het['feasibility']['cluster_vcpu_allocation_pct']}%, Peak Phys CPU {het['feasibility']['cluster_peak_physical_cpu_pct']}%) |",
        "",
        "> [!IMPORTANT]",
        r"> **Provisioned Memory & Modeling Assumptions:** Provisioned vCPU allocation is strictly separated from realized dynamic CPU core demand. Azure 2019 does not report measured dynamic RAM utilization; all experiments treat VM RAM as 100% static provisioned occupancy. PDM ($\beta_{\text{mig}} \in \{0.05, 0.10, 0.15\}$, $\Delta t_{\text{mig}} = 30\text{ s}$), standby power (9.5 W), startup latency (60 s), migration energy (0.0005 kWh), and the +20 W DRAM offset are explicit configurable modeling assumptions, not measured hardware telemetry.",
        "",
        "---",
        "",
        "## 2. Stage 1 & 2 — Nine-Algorithm Comparison & Standard SLA Evaluation",
        "",
        "### 2.1 Primary Measured CPU-Bound Hardware: Supermicro SYS-1029U-TR4 (384 GB, 2.5×, Cohort B)",
        "",
        _algo_table_md(sm_res["algorithms"]),
        "",
        "### 2.2 Controlled Capacity-Scaling Hardware: Dell R640 (Simulated 512 GB, 2.5×, Cohort B)",
        "",
        _algo_table_md(r640_512["algorithms"]),
        "",
        "### 2.3 Original RAM-Bound Reference: Dell R640 (192 GB, 1.5×, Cohort B)",
        "",
        _algo_table_md(r640_192["algorithms"]),
        "",
        "### 2.4 Non-CPU-Bound Control: Cohort A (Dell R640, 192 GB, 1.5×, 22 Hosts)",
        "",
        _algo_table_md(cohort_a["algorithms"]),
        "",
        "### 2.5 Predictive Baseline & Adaptive-Threshold Provenance",
        "",
        r"- **PredictiveEnergyAware (`Predictive (Uncal.)`):** Consumes Task 7 $h=1$ point forecasts (`predicted_cpu / 100`) as P50 and an explicit **uncalibrated** $+20\%$ heuristic (`min(1.0, P50 * 1.20)`) as P90 (`predictive_baseline_calibrated=False`). Inherits validation-selected `cpu_safety_margin`, `migration_penalty_factor`, and `horizon_hours` from Proposed for apples-to-apples comparison (zero test tuning).",
        "- **Adaptive-Threshold Baselines (`IQR-MMT`, `MAD-MMT`, `LR-MMT`):** Adapted from Beloglazov & Buyya (2012) with Minimum Migration Time (MMT ranked by provisioned `requested_memory`) and PABFD placement. Each adaptive baseline received a symmetric validation-only search over `lower_threshold` in `{0.15, 0.25, 0.35}` alongside its own safety parameter grid on Validation steps 251–307 (zero test data used).",
        f"  - `IQR-MMT` (Supermicro 384 GB): selected `safety_parameter={payload['validation_tuning']['cohort_b_cpu_bound']['iqr_mmt']['safety_parameter']}`, `lower_threshold={payload['validation_tuning']['cohort_b_cpu_bound']['iqr_mmt']['lower_threshold']}`; Test upper-threshold overload triggers = `{sm_res['algorithms']['iqr_mmt']['upper_threshold_trigger_host_steps']}` host-steps.",
        f"  - `MAD-MMT` (Supermicro 384 GB): selected `safety_parameter={payload['validation_tuning']['cohort_b_cpu_bound']['mad_mmt']['safety_parameter']}`, `lower_threshold={payload['validation_tuning']['cohort_b_cpu_bound']['mad_mmt']['lower_threshold']}`; Test upper-threshold overload triggers = `{sm_res['algorithms']['mad_mmt']['upper_threshold_trigger_host_steps']}` host-steps.",
        f"  - `LR-MMT` (Supermicro 384 GB): selected `safety_parameter={payload['validation_tuning']['cohort_b_cpu_bound']['lr_mmt']['safety_parameter']}`, `lower_threshold={payload['validation_tuning']['cohort_b_cpu_bound']['lr_mmt']['lower_threshold']}`; Test upper-threshold overload triggers = `{sm_res['algorithms']['lr_mmt']['upper_threshold_trigger_host_steps']}` host-steps.",
        "  - *Note on identical outputs when overload triggers = 0:* Whenever no active host crosses any adaptive upper threshold during the test window, `IQR-MMT`, `MAD-MMT`, and `LR-MMT` execute only their shared underutilized-host PABFD evacuation rule using their validation-selected `lower_threshold`, producing identical trajectories.",
        "- **Zero-Migration `SLAV` Caveat:** Because $\\text{SLAV} = \\text{SLATAH} \\times \\text{PDM}$, `Static` has $\\text{PDM} = 0 \\implies \\text{SLAV} = \\text{ESV} = 0$ regardless of CPU overloads. Direct CPU overload metrics (`SLATAH`, overload seconds, P95/P99 host CPU) are therefore presented alongside `SLAV`/`ESV`.",
        "",
        "---",
        "",
        "## 3. Stage 3 — Post-Hoc Sensitivity Analysis on the Fixed Test Window & 5-Variant Ablation",
        "",
        "> [!NOTE]",
        "> **Sensitivity Methodology Clarification:** All primary algorithm hyperparameters were selected strictly on Validation steps 251–307 and frozen before test evaluation. The 14-dimension sensitivity sweeps below are **post-hoc exploratory sensitivity analyses on the fixed test window (steps 377–439)**—they are NOT a validation-only hyperparameter tuning process and do not establish independent out-of-sample generalization.",
        "",
        "### 3.1 Five-Variant Ablation Study (Supermicro 384 GB, 2.5×, Cohort B Test)",
        "",
        "| Variant | Energy (kWh) | vs Static (%) | SLATAH (%) | PDM (%) | Migrations | Avg Hosts |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _k, r in abl.items():
        sm = r["sla_metrics"]
        md.append(
            f"| {r['algorithm_name']} | {r['total_energy_kwh']:.4f} | {r['energy_reduction_pct']:+.2f}% | "
            f"{sm['slatah_pct']:.3f}% | {sm['pdm_pct']:.4f}% | {r['vm_migration_count']} | {r['average_active_hosts']:.2f} |"
        )

    md.extend([
        "",
        "### 3.2 Selected Sensitivity Highlights (All 14 Dimensions Stored in JSON Manifest)",
        "",
        "- **CPU Overcommit (1.5× → 3.0×):** "
        + ", ".join(f"{r['value']}×: {r['total_energy_kwh']:.3f} kWh (SLATAH {r['slatah_pct']:.2f}%)" for r in sens["1_cpu_overcommit_ratio"]),
        "- **R640 512 GB Modeled DRAM Offset (0 → +30 W/host):** "
        + ", ".join(f"+{int(r['value_w'])}W: {r['total_energy_kwh']:.3f} kWh" for r in sens["10_dram_power_offset_watts"]),
        "- **PDM $\\beta_{\\text{mig}}$ (0.05 / 0.10 / 0.15):** "
        + ", ".join(f"$\\beta$={r['value']}: PDM={r['pdm_pct']:.4f}%" for r in sens["9_pdm_beta_mig"]),
        "- **Migration Duration (15 / 30 / 60 / 120 s):** "
        + ", ".join(f"{int(r['value_sec'])}s: PDM={r['pdm_pct']:.4f}%" for r in sens["8_migration_duration_sec"]),
        "",
        "---",
        "",
        "## 4. Stage 4 — Dataset Coverage & Rolling-Origin Temporal Evaluation",
        "",
        "- **Local Raw Data Coverage:** Exactly 10 of 195 Azure 2019 CPU partitions (`file-1` through `file-10`, 8.17 GB compressed, 37.08 hours / 446 five-minute steps). Partitions 11–30 are **not** present locally; expanding to 24–30 partitions requires ~11.4–16.3 GB additional download and was **not** initiated without explicit approval.",
        "- **Rolling-Origin Sub-Window Analysis:** The untouched 5.25-hour Test period (steps 377–439) was partitioned into **3 disjoint 1.75-hour chronological windows** (`377–397`, `398–418`, `419–439`). This tests intra-day stability only and does **not** support diurnal, weekly, or seasonal generalization claims.",
        "",
        "| Window (Steps) | Static (kWh) | Threshold (kWh) | IQR-MMT (kWh) | LR-MMT (kWh) | Predictive (kWh) | Proposed (kWh) | Proposed SLATAH (%) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for w in roll["windows"]:
        a = w["algorithms"]
        md.append(
            f"| {w['window_label']} | {a['static']['total_energy_kwh']:.4f} | {a['threshold']['total_energy_kwh']:.4f} | "
            f"{a['iqr_mmt']['total_energy_kwh']:.4f} | {a['lr_mmt']['total_energy_kwh']:.4f} | "
            f"{a['predictive_uncalibrated']['total_energy_kwh']:.4f} | {a['proposed']['total_energy_kwh']:.4f} | "
            f"{a['proposed']['sla_metrics']['slatah_pct']:.3f}% |"
        )

    md.extend([
        "",
        "---",
        "",
        "## 5. Stage 5 — Genuine 3-Tier Measured Heterogeneous Hardware Pool",
        "",
        "Pool composition: `4 × Supermicro SYS-1029U-TR4 (56c/384GB)` + `3 × Dell PowerEdge R640 (56c/192GB)` + `3 × Dell PowerEdge R760 (64c/512GB)` — 100% verified SPECpower profiles.",
        "",
        _algo_table_md(het["algorithms"]),
        "",
        "---",
        "",
        "## 6. Stage 6 — External Dataset Feasibility Assessment",
        "",
        "- **Local Status:** Neither Alibaba Cluster Trace v2018 nor Google Cluster Data 2019 is present in `D:\\Main el datasets`. Zero external results were fabricated and no large download or paid BigQuery query was executed.",
        "- **Alibaba Cluster Trace v2018:** ~4,000 physical machines over 8 days (~10-second / 1-minute container & machine CPU + **actual dynamic memory utilization**). Compressed size ~48 GB (selected `machine_usage` subset ~2–5 GB). High research value because it resolves Azure 2019's missing dynamic RAM telemetry. License: Alibaba Open Research License (academic/non-commercial).",
        "- **Google Cluster Data 2019 (Borg):** 8 cells over 31 days with 5-minute CPU and **measured dynamic memory** usage. Hosted via Google Cloud Storage / BigQuery (requires free-tier GCS export or controlled Parquet subset to avoid BigQuery query costs; single-cell subset ~5–15 GB). License: CC-BY 4.0.",
        "- **Isolation Policy:** Any future external validation must remain in an independent pipeline and must never be joined with Azure 2019 VM identifiers.",
        "",
        "---",
        "",
        "## 7. Stage 7 — Paired Statistical Analysis: Initial-Placement Robustness on One Fixed Workload Trace",
        "",
        "Paired comparisons evaluate `Proposed` minus `Baseline` across 5 initial-placement seeds (`{42, 101, 202, 303, 404}`) on `Supermicro SYS-1029U-TR4 (384 GB, 2.5×, Cohort B)`. **All 5 seeds reuse the exact same 5.25-hour Cohort B test workload trace (steps 377–439) and vary only initial VM-to-host placement.** Consequently, this analysis measures **initial-placement robustness on one fixed workload trace**—it does **not** establish generalization across independent workload traces, independent days, different data centers, or broad workload populations. With $n=5$ seeds, the minimum possible two-sided exact Wilcoxon $p$-value is $0.0625$; results are reported with 95% confidence intervals and effect sizes rather than claiming $p < 0.05$ statistical significance.",
        "",
        "| Comparison (Proposed − Baseline) | Metric | Mean Diff | 95% CI | Cohen's $d$ | Wilcoxon $p$ | Note |",
        "| :--- | :--- | ---: | :--- | ---: | ---: | :--- |",
    ])
    for comp_key, entry in stat_res["paired_comparisons"].items():
        p_str = f"{entry['wilcoxon_p_value']:.4f}" if entry["wilcoxon_p_value"] is not None else "N/A"
        md.append(
            f"| {comp_key} | {entry['metric']} | {entry['mean_diff_proposed_minus_baseline']:+.6f} | "
            f"[{entry['ci95_diff'][0]:+.5f}, {entry['ci95_diff'][1]:+.5f}] | {entry['cohens_d_paired']:+.3f} | "
            f"{p_str} | {entry['wilcoxon_note']} |"
        )

    md.extend([
        "",
        "---",
        "",
        "## 8. Figures, Reproducibility & Limitations",
        "",
        "Generated publication-quality figures (all derived strictly from `task10_results_manifest.json`):",
        "- `reports/phase2/figures/task10/cpu_bound_energy_vs_slatah.png`",
        "- `reports/phase2/figures/task10/algorithm_comparison_panels.png`",
        "- `reports/phase2/figures/task10/sensitivity_and_ablation.png`",
        "- `reports/phase2/figures/task10/heterogeneous_and_placement.png`",
        "",
        "### Key Limitations & Threats to Validity",
        "1. **Temporal span (37.08 h total / 5.25 h test):** Insufficient for diurnal, multi-day, or seasonal generalization.",
        "2. **Static provisioned RAM:** Azure 2019 lacks measured dynamic RAM utilization.",
        "3. **Modeled cost parameters:** PDM ($\\beta_{\\text{mig}}$, 30 s migration), standby/low-power watts, startup/shutdown latency, migration energy, and R640 512 GB DRAM offset are explicit modeling assumptions.",
        "4. **Statistical sample size ($n=5$ seeds, 3 sub-windows):** Two-sided Wilcoxon cannot reach $p < 0.05$ at $n=5$; multi-day partitions are needed for formal multi-window hypothesis testing.",
        "5. **No universal superiority claim:** Trade-offs depend strongly on whether workloads are RAM-bound vs. CPU-bound, hardware idle-to-peak ratios, and the weight placed on energy savings vs. migration count and overload risk.",
        "",
        "### Reproducibility Command",
        "```powershell",
        r".\.venv\Scripts\python.exe scripts\run_phase2_task10_validation.py",
        "```",
    ])

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    OUT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    hw_base = Phase2HardwareSpec()
    tier_configs = make_default_tier_configs()
    # Match Task 8 exact 14-host RAM-bound Cohort B reference
    tier_configs["r640_192gb_ram_bound_ref"] = [
        HostTierSpec(
            tier_name="Dell PowerEdge R640 (192 GB Measured)",
            count=14,
            cpu_cores=56.0,
            ram_gb=192.0,
            power_profile=load_canonical_r640_profile(),
            cpu_overcommit_ratio=1.5,
            is_measured_hardware_config=True,
            provenance_note="Measured SPECpower CSV line 183 (row 181): 14 hosts, 56c, 192 GB RAM, 55–469 W.",
        )
    ]
    cohort_a_tiers = [
        HostTierSpec(
            tier_name="Dell PowerEdge R640 (192 GB Measured)",
            count=22,
            cpu_cores=56.0,
            ram_gb=192.0,
            power_profile=load_canonical_r640_profile(),
            cpu_overcommit_ratio=1.5,
            is_measured_hardware_config=True,
            provenance_note="Measured SPECpower CSV line 183 (row 181): 22 hosts, 56c, 192 GB RAM, 55–469 W.",
        )
    ]

    logger.info("Loading Cohort B and Cohort A datasets + Task 7 unified predictions...")
    wl_b, anom_b, pred_b = _load_cohort("cohort_b")
    wl_a, anom_a, pred_a = _load_cohort("cohort_a")

    val_b = prepare_cohort_window_data(wl_b, VAL_STEP_MIN, VAL_STEP_MAX)
    test_b = prepare_cohort_window_data(wl_b, TEST_STEP_MIN, TEST_STEP_MAX)
    val_a = prepare_cohort_window_data(wl_a, VAL_STEP_MIN, VAL_STEP_MAX)
    test_a = prepare_cohort_window_data(wl_a, TEST_STEP_MIN, TEST_STEP_MAX)

    logger.info("Building leakage-free Validation forecasts (SubTrain 3..193 -> SubCal 200..244 -> Val 251..307)...")
    val_pred_b, _ = build_validation_unified_predictions("cohort_b", wl_b, anom_b, nominal_coverage=0.90)
    val_pred_a, _ = build_validation_unified_predictions("cohort_a", wl_a, anom_a, nominal_coverage=0.90)

    logger.info("Stage 1 & 2: Validation-only tuning on Supermicro 384 GB CPU-bound & Cohort A control...")
    tuned_b_cpu = tune_task10_algorithms_on_validation(
        val_b, val_pred_b, tier_configs["supermicro_384gb_cpu_bound_primary"], hw_base
    )
    tuned_b_ram = tune_task10_algorithms_on_validation(
        val_b, val_pred_b, tier_configs["r640_192gb_ram_bound_ref"], hw_base
    )
    tuned_a = tune_task10_algorithms_on_validation(val_a, val_pred_a, cohort_a_tiers, hw_base)

    logger.info("Stage 1 & 2: Running untouched Test 9-algorithm comparisons across 4 hardware configs...")
    comp_sm = run_nine_algorithm_comparison(
        test_b, pred_b, tuned_b_cpu, tier_configs["supermicro_384gb_cpu_bound_primary"], hw_base
    )
    comp_r640_512 = run_nine_algorithm_comparison(
        test_b, pred_b, tuned_b_cpu, tier_configs["r640_512gb_controlled_scaling"], hw_base
    )
    comp_r640_192 = run_nine_algorithm_comparison(
        test_b, pred_b, tuned_b_ram, tier_configs["r640_192gb_ram_bound_ref"], hw_base
    )
    comp_cohort_a = run_nine_algorithm_comparison(
        test_a, pred_a, tuned_a, cohort_a_tiers, hw_base
    )

    logger.info("Stage 3: Running 14-dimension sensitivity analysis & 5-variant ablation study...")
    sensitivity = _run_14dim_sensitivity(
        test_b, pred_b, tuned_b_cpu["proposed"], tier_configs["supermicro_384gb_cpu_bound_primary"], hw_base
    )
    ablation = _run_5variant_ablation(
        test_b,
        pred_b,
        tuned_b_cpu["proposed"],
        tier_configs["supermicro_384gb_cpu_bound_primary"],
        hw_base,
        static_ref_energy=comp_sm["algorithms"]["static"]["total_energy_kwh"],
    )

    logger.info("Stage 4: Running rolling-origin temporal evaluation across 3 disjoint chronological test windows...")
    rolling_windows: list[dict[str, Any]] = []
    for label, s_min, s_max in (
        ("Window 1 (377-397)", 377, 397),
        ("Window 2 (398-418)", 398, 418),
        ("Window 3 (419-439)", 419, 439),
    ):
        w_data = prepare_cohort_window_data(wl_b, s_min, s_max)
        w_res = run_nine_algorithm_comparison(
            w_data, pred_b, tuned_b_cpu, tier_configs["supermicro_384gb_cpu_bound_primary"], hw_base
        )
        rolling_windows.append({"window_label": label, "steps": [s_min, s_max], **w_res})

    logger.info("Stage 5: Running genuine 3-tier measured heterogeneous hardware pool evaluation...")
    tuned_het = tune_task10_algorithms_on_validation(
        val_b, val_pred_b, tier_configs["heterogeneous_measured_pool"], hw_base
    )
    comp_het = run_nine_algorithm_comparison(
        test_b, pred_b, tuned_het, tier_configs["heterogeneous_measured_pool"], hw_base
    )

    logger.info("Stage 7: Running 5-seed initial-placement robustness & paired statistical tests...")
    seed_runs: list[dict[str, Any]] = []
    for seed in (42, 101, 202, 303, 404):
        sr = run_nine_algorithm_comparison(
            test_b,
            pred_b,
            tuned_b_cpu,
            tier_configs["supermicro_384gb_cpu_bound_primary"],
            hw_base,
            initial_placement_mode="seeded_random",
            placement_seed=seed,
        )
        seed_runs.append(sr)

    balanced_run = run_nine_algorithm_comparison(
        test_b,
        pred_b,
        tuned_b_cpu,
        tier_configs["supermicro_384gb_cpu_bound_primary"],
        hw_base,
        initial_placement_mode="distributed_load_balanced",
        placement_seed=42,
    )

    paired_stats: dict[str, dict[str, Any]] = {}
    for base_k in ("static", "threshold", "iqr_mmt", "mad_mmt", "lr_mmt", "predictive_uncalibrated"):
        paired_stats[f"energy_vs_{base_k}"] = summarize_paired_samples(
            [sr["algorithms"]["proposed"]["total_energy_kwh"] for sr in seed_runs],
            [sr["algorithms"][base_k]["total_energy_kwh"] for sr in seed_runs],
            metric_name="total_energy_kwh",
        )
        paired_stats[f"slatah_vs_{base_k}"] = summarize_paired_samples(
            [sr["algorithms"]["proposed"]["sla_metrics"]["slatah_pct"] for sr in seed_runs],
            [sr["algorithms"][base_k]["sla_metrics"]["slatah_pct"] for sr in seed_runs],
            metric_name="slatah_pct",
        )

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "git_head": _git_head(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "validation_tuning": {
            "cohort_b_cpu_bound": tuned_b_cpu,
            "cohort_b_ram_bound": tuned_b_ram,
            "cohort_b_heterogeneous": tuned_het,
            "cohort_a_control": tuned_a,
        },
        "stage1_2_comparisons": {
            "supermicro_384gb_cpu_bound_primary": comp_sm,
            "r640_512gb_controlled_scaling": comp_r640_512,
            "r640_192gb_ram_bound_ref": comp_r640_192,
            "cohort_a_ram_bound_control": comp_cohort_a,
            "supermicro_384gb_balanced_init": balanced_run,
        },
        "stage3_sensitivity": sensitivity,
        "stage3_ablation": ablation,
        "stage4_rolling_origin": {
            "local_partitions": 10,
            "total_duration_hours": 37.0833,
            "additional_partitions_available_locally": False,
            "windows": rolling_windows,
        },
        "stage5_heterogeneous": comp_het,
        "stage6_external_datasets": {
            "alibaba_2018_local": False,
            "google_2019_local": False,
            "downloads_executed": False,
            "status": "acquisition_and_validation_plan_documented",
        },
        "stage7_statistics": {
            "scope": "initial_placement_robustness_on_fixed_5.25h_cohort_b_test_trace",
            "reuses_identical_workload_trace": True,
            "establishes_cross_trace_or_multi_day_generalization": False,
            "seeds": [42, 101, 202, 303, 404],
            "seed_runs": seed_runs,
            "paired_comparisons": paired_stats,
        },
        "stage3_sensitivity_methodology": {
            "evaluation_type": "post_hoc_sensitivity_on_fixed_test_window",
            "hyperparameters_frozen_from_validation": True,
            "is_validation_hyperparameter_tuning": False,
        },
        "audit_10_2_corrections": {
            "pre_audit_backup": "task10_results_manifest_pre_audit_backup.json",
            "fixes_applied": [
                "HIGH-1: analyze_workload_feasibility distinguishes ram_bound, co_bound, vcpu_overcommit_and_peak_cpu_bound, dynamic_cpu_bound",
                "MEDIUM-2: symmetric validation-only lower_threshold in {0.15, 0.25, 0.35} search for IQR-MMT, MAD-MMT, LR-MMT + overload trigger tracking",
                "MEDIUM-1: explicit initial-placement robustness statistical scope on one fixed 5.25h trace",
                "LOW-1: power_profile=None passed to DataCenterSimulator for heterogeneous multi-tier clusters",
                "LOW-2: Stage 3 explicitly labeled post-hoc sensitivity on fixed test window",
            ],
        },
    }

    logger.info("Stage 8: Generating publication-quality figures & comprehensive report...")
    figures = _generate_figures(payload)
    payload["figures"] = figures

    manifest_path = OUT_DATA_DIR / "task10_results_manifest.json"
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _write_comprehensive_report(payload)
    logger.info(
        "Task 10 complete in %.1fs. Manifest: %s | Report: %s | Figures: %d",
        time.perf_counter() - t0,
        manifest_path,
        REPORT_PATH,
        len(figures),
    )


if __name__ == "__main__":
    main()
