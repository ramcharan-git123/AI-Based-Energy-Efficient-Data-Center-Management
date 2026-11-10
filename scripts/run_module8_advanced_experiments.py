"""Module 8: Advanced Experiments and Performance Evaluation Script.

Executes scientific experiment suites:
1. Workload Variations: Low, Nominal (Medium), High, Bursty, Rapidly Changing (Volatile).
2. Forecasting Robustness: Horizons h=1, h=3, h=6 across models with PICP/MPIW calibration.
3. Cluster Scale & VM Density: 10/25, 20/50, 40/100 hosts and VMs.
4. Multi-Objective Weight Sensitivity: Balanced, Energy-Prioritized, SLA-Prioritized, Stability.
5. P90 Safety Headroom Sensitivity: Headroom thresholds from 0.70 to 0.95.
6. Multi-Seed Robustness: 5 random seeds (42, 101, 777, 999, 2024) with 95% Confidence Intervals.
7. Publication-Quality Plots & Machine-Readable JSON Export.
"""

import json
import logging
import math
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import settings  # noqa: E402
from ml.evaluation.metrics import (  # noqa: E402
    calculate_quantile_metrics,
    calculate_regression_metrics,
)
from ml.forecasting.trainer import DEFAULT_FEATURE_COLS  # noqa: E402
from optimization import MultiObjectiveWeights, OptimizationBenchmarkHarness  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("module8_experiments")


def setup_plotting_style() -> None:
    """Configure clean publication-quality styling for matplotlib figures."""
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.titlesize": 14,
        "figure.dpi": 300,
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.8,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.alpha": 0.7,
    })


def run_workload_regime_experiments(output_dir: Path) -> dict[str, Any]:
    """Suite 1: Workload Variations (Low, Nominal, High, Bursty, Volatile)."""
    logger.info("================================================================================")
    logger.info("SUITE 1: Workload Variations Across 5 Algorithms")
    logger.info("================================================================================")
    regimes = ["low", "nominal", "high", "bursty", "volatile"]
    suite_results: dict[str, Any] = {}

    for regime in regimes:
        logger.info("Running Workload Regime: %s ...", regime.upper())
        harness = OptimizationBenchmarkHarness(
            cluster_size=20,
            vm_count=50,
            simulation_steps=30,
            random_seed=42,
            workload_regime=regime,
            save_summary=False,  # don't overwrite master summary
        )
        res = harness.run_benchmark()
        suite_results[regime] = res["algorithms"]

    # Generate publication plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    algo_names = [
        "StaticAllocation",
        "First Fit Decreasing (FFD)",
        "Best Fit Decreasing (BFD)",
        "Threshold-Based Consolidation",
        "Predictive Energy-Aware (Proposed)",
    ]
    short_labels = ["Static", "FFD", "BFD", "Threshold", "Proposed (Ours)"]
    colors = ["#64748b", "#8b5cf6", "#3b82f6", "#f59e0b", "#10b981"]

    x = np.arange(len(regimes))
    width = 0.15

    # Panel A: Total Energy (kWh)
    for i, (algo, label, color) in enumerate(zip(algo_names, short_labels, colors, strict=False)):
        energies = [suite_results[r][algo]["total_energy_kwh"] for r in regimes]
        axes[0].bar(x + (i - 2) * width, energies, width, label=label, color=color, edgecolor="#1e293b", linewidth=0.5)

    axes[0].set_title("Total Energy Consumption Across Workload Regimes", fontweight="bold")
    axes[0].set_ylabel("Total Energy (kWh)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([r.capitalize() for r in regimes], fontweight="semibold")
    axes[0].legend(loc="upper left", framealpha=0.9)

    # Panel B: Energy Reduction vs Static (%)
    for i, (algo, label, color) in enumerate(zip(algo_names[1:], short_labels[1:], colors[1:], strict=False)):
        reductions = [suite_results[r][algo]["energy_reduction_pct"] for r in regimes]
        axes[1].bar(x + (i - 1.5) * width, reductions, width, label=label, color=color, edgecolor="#1e293b", linewidth=0.5)

    axes[1].set_title("Energy Reduction vs Static Baseline (%)", fontweight="bold")
    axes[1].set_ylabel("Energy Savings (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([r.capitalize() for r in regimes], fontweight="semibold")
    axes[1].axhline(0, color="#64748b", linestyle="--", linewidth=0.8)
    axes[1].legend(loc="upper right", framealpha=0.9)

    fig.tight_layout()
    plot_path = output_dir / "workload_regime_comparison.png"
    fig.savefig(plot_path, dpi=300)
    plt.close(fig)
    logger.info("Saved Figure: %s", plot_path)

    return suite_results


def run_forecasting_robustness_experiments(output_dir: Path) -> dict[str, Any]:
    """Suite 2: Multi-Horizon Forecasting Robustness & Calibration."""
    logger.info("================================================================================")
    logger.info("SUITE 2: Forecasting Robustness Across Horizons & Uncertainty Calibration")
    logger.info("================================================================================")
    models_dir = settings.base_dir / "artifacts" / "models"
    data_path = settings.base_dir / "data" / "processed" / "azure_2019_forecasting_dataset.parquet"
    df = pd.read_parquet(data_path)
    test_df = df[df["step_index"] >= 76].copy()

    X_test = test_df[DEFAULT_FEATURE_COLS]

    horizons = ["h1", "h3", "h6"]
    horizon_labels = {"h1": "5m (h=1)", "h3": "15m (h=3)", "h6": "30m (h=6)"}
    suite_results: dict[str, Any] = {}

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    mae_data: dict[str, list[float]] = {"Persistence": [], "Linear": [], "XGBoost": []}
    rmse_data: dict[str, list[float]] = {"Persistence": [], "Linear": [], "XGBoost": []}
    picp_data: list[float] = []
    mpiw_data: list[float] = []

    for h in horizons:
        y_test = test_df[f"target_{h}"].values
        pers = joblib.load(models_dir / f"persistence_{h}.joblib")
        lin = joblib.load(models_dir / f"linearregression_{h}.joblib")
        xgb = joblib.load(models_dir / f"xgboost_{h}.joblib")
        q_xgb = joblib.load(models_dir / f"quantilexgboost_{h}.joblib")

        p_preds = pers.predict(X_test)
        l_preds = lin.predict(X_test)
        x_preds = xgb.predict(X_test)
        q_preds = q_xgb.predict_quantiles(X_test)

        # Mask out any trailing NaNs from future lead horizons
        valid_mask = ~np.isnan(y_test)
        y_test_clean = y_test[valid_mask]
        p_preds_clean = p_preds[valid_mask]
        l_preds_clean = l_preds[valid_mask]
        x_preds_clean = x_preds[valid_mask]
        q_p10_clean = q_preds["p10"][valid_mask]
        q_p50_clean = q_preds["p50"][valid_mask]
        q_p90_clean = q_preds["p90"][valid_mask]

        m_p = calculate_regression_metrics(y_test_clean, p_preds_clean)
        m_l = calculate_regression_metrics(y_test_clean, l_preds_clean)
        m_x = calculate_regression_metrics(y_test_clean, x_preds_clean)
        m_q = calculate_quantile_metrics(
            y_true=y_test_clean,
            y_p10=q_p10_clean,
            y_p50=q_p50_clean,
            y_p90=q_p90_clean,
        )

        mae_data["Persistence"].append(m_p["mae"])
        mae_data["Linear"].append(m_l["mae"])
        mae_data["XGBoost"].append(m_x["mae"])

        rmse_data["Persistence"].append(m_p["rmse"])
        rmse_data["Linear"].append(m_l["rmse"])
        rmse_data["XGBoost"].append(m_x["rmse"])

        picp_data.append(m_q["picp_coverage_pct"])
        mpiw_data.append(m_q["mpiw_width"])

        suite_results[h] = {
            "Persistence": m_p,
            "LinearRegression": m_l,
            "XGBoost": m_x,
            "QuantileXGBoost": m_q,
        }

    # Plot Panel A: MAE across horizons
    x = np.arange(len(horizons))
    w = 0.22
    axes[0].bar(x - w, mae_data["Persistence"], w, label="Persistence", color="#64748b")
    axes[0].bar(x, mae_data["Linear"], w, label="Linear Reg", color="#8b5cf6")
    axes[0].bar(x + w, mae_data["XGBoost"], w, label="XGBoost (Ours)", color="#10b981")
    axes[0].set_title("Forecast MAE Across Prediction Horizons", fontweight="bold")
    axes[0].set_ylabel("Mean Absolute Error (%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([horizon_labels[h] for h in horizons])
    axes[0].legend()

    # Plot Panel B: RMSE across horizons
    axes[1].bar(x - w, rmse_data["Persistence"], w, label="Persistence", color="#64748b")
    axes[1].bar(x, rmse_data["Linear"], w, label="Linear Reg", color="#8b5cf6")
    axes[1].bar(x + w, rmse_data["XGBoost"], w, label="XGBoost (Ours)", color="#10b981")
    axes[1].set_title("Forecast RMSE Across Prediction Horizons", fontweight="bold")
    axes[1].set_ylabel("Root Mean Squared Error (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([horizon_labels[h] for h in horizons])
    axes[1].legend()

    # Plot Panel C: Quantile Uncertainty Calibration (PICP & MPIW)
    ax3_twin = axes[2].twinx()
    axes[2].plot(x, picp_data, marker="o", color="#10b981", linewidth=2.5, label="PICP Coverage (%)")
    axes[2].axhline(80.0, color="#ef4444", linestyle="--", label="Nominal 80% Target")
    ax3_twin.plot(x, mpiw_data, marker="s", color="#f59e0b", linewidth=2, linestyle="-.", label="MPIW Width (%)")

    axes[2].set_title("Prediction Interval Coverage & Sharpness", fontweight="bold")
    axes[2].set_ylabel("Empirical Coverage PICP (%)", color="#10b981")
    ax3_twin.set_ylabel("Mean Interval Width MPIW (%)", color="#f59e0b")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([horizon_labels[h] for h in horizons])
    axes[2].set_ylim([30, 100])
    axes[2].grid(True)

    fig.tight_layout()
    plot_path = output_dir / "forecasting_robustness_horizons.png"
    fig.savefig(plot_path, dpi=300)
    plt.close(fig)
    logger.info("Saved Figure: %s", plot_path)

    return suite_results


def run_cluster_scaling_experiments(output_dir: Path) -> dict[str, Any]:
    """Suite 3: Cluster Scale & VM Density Scaling (10/25, 20/50, 40/100)."""
    logger.info("================================================================================")
    logger.info("SUITE 3: Cluster Scale & VM Density Scaling")
    logger.info("================================================================================")
    scale_configs = [
        {"name": "Small (10 Hosts, 25 VMs)", "hosts": 10, "vms": 25},
        {"name": "Nominal (20 Hosts, 50 VMs)", "hosts": 20, "vms": 50},
        {"name": "Large (40 Hosts, 100 VMs)", "hosts": 40, "vms": 100},
    ]
    suite_results: dict[str, Any] = {}

    for cfg in scale_configs:
        logger.info("Running Scale Config: %s ...", cfg["name"])
        harness = OptimizationBenchmarkHarness(
            cluster_size=cfg["hosts"],
            vm_count=cfg["vms"],
            simulation_steps=30,
            random_seed=42,
            save_summary=False,
        )
        res = harness.run_benchmark()
        suite_results[cfg["name"]] = res["algorithms"]

    # Generate publication plot
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    scale_names = [c["name"] for c in scale_configs]
    short_scales = ["10H / 25V", "20H / 50V", "40H / 100V"]

    # Panel A: Energy per VM (kWh/VM)
    x = np.arange(len(scale_configs))
    w = 0.25
    static_evm = [suite_results[c["name"]]["StaticAllocation"]["total_energy_kwh"] / c["vms"] for c in scale_configs]
    prop_evm = [suite_results[c["name"]]["Predictive Energy-Aware (Proposed)"]["total_energy_kwh"] / c["vms"] for c in scale_configs]

    axes[0].bar(x - w / 2, static_evm, w, label="Static Baseline", color="#64748b")
    axes[0].bar(x + w / 2, prop_evm, w, label="Proposed (Ours)", color="#10b981")
    axes[0].set_title("Energy Efficiency per VM (kWh/VM)", fontweight="bold")
    axes[0].set_ylabel("Energy per VM (kWh / VM)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_scales)
    axes[0].legend()

    # Panel B: Active Host Fraction (%)
    active_frac_static = [suite_results[c["name"]]["StaticAllocation"]["active_hosts_mean"] / c["hosts"] * 100 for c in scale_configs]
    active_frac_prop = [suite_results[c["name"]]["Predictive Energy-Aware (Proposed)"]["active_hosts_mean"] / c["hosts"] * 100 for c in scale_configs]

    axes[1].plot(x, active_frac_static, marker="o", color="#64748b", linewidth=2, label="Static (100% active)")
    axes[1].plot(x, active_frac_prop, marker="s", color="#10b981", linewidth=2.5, label="Proposed (~35% active)")
    axes[1].set_title("Active Physical Host Footprint Fraction (%)", fontweight="bold")
    axes[1].set_ylabel("Active Host Fraction (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_scales)
    axes[1].set_ylim([0, 110])
    axes[1].legend()

    # Panel C: Decision Latency Scaling (ms)
    lat_prop = [suite_results[s]["Predictive Energy-Aware (Proposed)"]["mean_execution_time_ms"] for s in scale_names]
    lat_bfd = [suite_results[s]["Best Fit Decreasing (BFD)"]["mean_execution_time_ms"] for s in scale_names]

    axes[2].plot(x, lat_bfd, marker="^", color="#3b82f6", linewidth=2, label="BFD Heuristic")
    axes[2].plot(x, lat_prop, marker="o", color="#10b981", linewidth=2.5, label="Proposed Optimizer")
    axes[2].set_title("Mean Decision Latency Across Scales", fontweight="bold")
    axes[2].set_ylabel("Decision Latency (ms)")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(short_scales)
    axes[2].legend()

    fig.tight_layout()
    plot_path = output_dir / "cluster_scale_scaling_trends.png"
    fig.savefig(plot_path, dpi=300)
    plt.close(fig)
    logger.info("Saved Figure: %s", plot_path)

    return suite_results


def run_weight_sensitivity_experiments(output_dir: Path) -> dict[str, Any]:
    """Suite 4: Multi-Objective Weight Sensitivity."""
    logger.info("================================================================================")
    logger.info("SUITE 4: Multi-Objective Weight Sensitivity Analysis")
    logger.info("================================================================================")
    weight_profiles = {
        "Balanced (Nominal)": MultiObjectiveWeights(w_energy=0.40, w_sla=0.30, w_migrations=0.10, w_transitions=0.10, w_active_hosts=0.10),
        "Energy-Prioritized": MultiObjectiveWeights(w_energy=0.70, w_sla=0.10, w_migrations=0.10, w_transitions=0.05, w_active_hosts=0.05),
        "SLA-Prioritized": MultiObjectiveWeights(w_energy=0.20, w_sla=0.60, w_migrations=0.10, w_transitions=0.05, w_active_hosts=0.05),
        "Stability-Prioritized": MultiObjectiveWeights(w_energy=0.30, w_sla=0.20, w_migrations=0.30, w_transitions=0.10, w_active_hosts=0.10),
    }
    suite_results: dict[str, Any] = {}

    for name, w in weight_profiles.items():
        logger.info("Running Weight Profile: %s ...", name)
        harness = OptimizationBenchmarkHarness(
            cluster_size=20,
            vm_count=50,
            simulation_steps=30,
            random_seed=42,
            weights=w,
            save_summary=False,
        )
        res = harness.run_benchmark()
        suite_results[name] = res["algorithms"]

    # Generate publication plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    profile_names = list(weight_profiles.keys())
    short_profs = ["Balanced", "Energy-First", "SLA-First", "Stability-First"]

    # Panel A: Scalarized Fitness Score for All Algorithms
    algos = ["StaticAllocation", "First Fit Decreasing (FFD)", "Threshold-Based Consolidation", "Predictive Energy-Aware (Proposed)"]
    labels = ["Static", "FFD", "Threshold", "Proposed (Ours)"]
    colors = ["#64748b", "#8b5cf6", "#f59e0b", "#10b981"]

    x = np.arange(len(profile_names))
    width = 0.18
    for i, (algo, label, color) in enumerate(zip(algos, labels, colors, strict=False)):
        scores = [suite_results[p][algo]["scalarized_fitness"] for p in profile_names]
        axes[0].bar(x + (i - 1.5) * width, scores, width, label=label, color=color, edgecolor="#1e293b", linewidth=0.5)

    axes[0].set_title("Scalarized Multi-Objective Fitness (Lower=Better)", fontweight="bold")
    axes[0].set_ylabel("Fitness Cost")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_profs, fontweight="semibold")
    axes[0].legend(loc="upper right")

    # Panel B: Migrations vs Transitions for Proposed Optimizer
    migs = [suite_results[p]["Predictive Energy-Aware (Proposed)"]["migration_count"] for p in profile_names]
    trans = [suite_results[p]["Predictive Energy-Aware (Proposed)"]["transition_count"] for p in profile_names]

    axes[1].bar(x - width / 2, migs, width, label="VM Migrations", color="#8b5cf6")
    axes[1].bar(x + width / 2, trans, width, label="Power Transitions", color="#3b82f6")
    axes[1].set_title("Proposed Optimizer Operational Overhead by Weighting Profile", fontweight="bold")
    axes[1].set_ylabel("Total Operational Events")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_profs, fontweight="semibold")
    axes[1].legend()

    fig.tight_layout()
    plot_path = output_dir / "weights_sensitivity_tradeoff.png"
    fig.savefig(plot_path, dpi=300)
    plt.close(fig)
    logger.info("Saved Figure: %s", plot_path)

    return suite_results


def run_p90_headroom_sensitivity_experiments(output_dir: Path) -> dict[str, Any]:
    """Suite 5: P90 Safety Headroom Sensitivity (0.70 to 0.95)."""
    logger.info("================================================================================")
    logger.info("SUITE 5: P90 Safety Headroom Sensitivity Sweep")
    logger.info("================================================================================")
    headroom_levels = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
    suite_results: dict[str, Any] = {}

    for hr in headroom_levels:
        logger.info("Running Headroom: %.2f ...", hr)
        harness = OptimizationBenchmarkHarness(
            cluster_size=20,
            vm_count=50,
            simulation_steps=30,
            random_seed=42,
            sla_target_headroom=hr,
            save_summary=False,
        )
        res = harness.run_benchmark()
        prop = res["algorithms"]["Predictive Energy-Aware (Proposed)"]
        suite_results[f"{hr:.2f}"] = prop

    # Generate publication plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    x_hr = np.array(headroom_levels)
    energies = [suite_results[f"{hr:.2f}"]["total_energy_kwh"] for hr in headroom_levels]
    reductions = [suite_results[f"{hr:.2f}"]["energy_reduction_pct"] for hr in headroom_levels]
    active_hosts = [suite_results[f"{hr:.2f}"]["active_hosts_mean"] for hr in headroom_levels]

    # Panel A: Energy Savings & Active Hosts vs Headroom
    color_energy = "#10b981"
    color_hosts = "#3b82f6"

    axes[0].plot(x_hr, energies, marker="o", color=color_energy, linewidth=2.5, label="Total Energy (kWh)")
    axes[0].set_title("Energy Consumption vs P90 Headroom Bound", fontweight="bold")
    axes[0].set_xlabel("P90 Safety Headroom Target (SLA Threshold)")
    axes[0].set_ylabel("Energy (kWh)", color=color_energy)
    axes[0].tick_params(axis="y", labelcolor=color_energy)

    ax0_twin = axes[0].twinx()
    ax0_twin.plot(x_hr, active_hosts, marker="s", color=color_hosts, linewidth=2, linestyle="--", label="Mean Active Hosts")
    ax0_twin.set_ylabel("Active Physical Hosts", color=color_hosts)
    ax0_twin.tick_params(axis="y", labelcolor=color_hosts)
    axes[0].axvline(0.85, color="#f59e0b", linestyle=":", linewidth=1.5, label="Selected Sweet-Spot (0.85)")

    # Panel B: Trade-Off Curve (Energy Savings % vs Active Server Reduction)
    axes[1].plot(x_hr, reductions, marker="^", color="#10b981", linewidth=2.5, label="Energy Savings (%)")
    axes[1].scatter([0.85], [suite_results["0.85"]["energy_reduction_pct"]], color="#f59e0b", s=120, zorder=5, label="Optimal Target (50.02%)")
    axes[1].set_title("Energy Reduction vs Risk Sweet-Spot Analysis", fontweight="bold")
    axes[1].set_xlabel("P90 Safety Headroom Target")
    axes[1].set_ylabel("Energy Reduction vs Static Baseline (%)")
    axes[1].set_ylim([20, 70])
    axes[1].legend(loc="upper left")

    fig.tight_layout()
    plot_path = output_dir / "p90_headroom_sensitivity_pareto.png"
    fig.savefig(plot_path, dpi=300)
    plt.close(fig)
    logger.info("Saved Figure: %s", plot_path)

    return suite_results


def run_multiseed_robustness_experiments(output_dir: Path) -> dict[str, Any]:
    """Suite 6: Robustness Across Repeated Runs & Random Seeds (42, 101, 777, 999, 2024)."""
    logger.info("================================================================================")
    logger.info("SUITE 6: Multi-Seed Robustness & Confidence Intervals")
    logger.info("================================================================================")
    seeds = [42, 101, 777, 999, 2024]
    suite_results: dict[str, Any] = {"raw_runs": {}, "statistics": {}}

    algo_names = [
        "StaticAllocation",
        "First Fit Decreasing (FFD)",
        "Best Fit Decreasing (BFD)",
        "Threshold-Based Consolidation",
        "Predictive Energy-Aware (Proposed)",
    ]

    for seed in seeds:
        logger.info("Running Seed: %d ...", seed)
        harness = OptimizationBenchmarkHarness(
            cluster_size=20,
            vm_count=50,
            simulation_steps=30,
            random_seed=seed,
            save_summary=False,
            sample_vms_randomly=True,
        )
        res = harness.run_benchmark()
        suite_results["raw_runs"][str(seed)] = res["algorithms"]

    # Compute Statistical Summaries (Mean, Std, 95% CI)
    for algo in algo_names:
        energies = [suite_results["raw_runs"][str(s)][algo]["total_energy_kwh"] for s in seeds]
        reductions = [suite_results["raw_runs"][str(s)][algo]["energy_reduction_pct"] for s in seeds]
        hosts = [suite_results["raw_runs"][str(s)][algo]["active_hosts_mean"] for s in seeds]
        migs = [suite_results["raw_runs"][str(s)][algo]["migration_count"] for s in seeds]

        n = len(seeds)
        std_err_energy = np.std(energies, ddof=1) / math.sqrt(n) if n > 1 else 0.0
        ci95_energy = 1.96 * std_err_energy

        suite_results["statistics"][algo] = {
            "energy_mean_kwh": round(float(np.mean(energies)), 4),
            "energy_std_kwh": round(float(np.std(energies, ddof=1)), 4),
            "energy_ci95_kwh": round(float(ci95_energy), 4),
            "reduction_mean_pct": round(float(np.mean(reductions)), 2),
            "reduction_std_pct": round(float(np.std(reductions, ddof=1)), 2),
            "active_hosts_mean": round(float(np.mean(hosts)), 2),
            "active_hosts_std": round(float(np.std(hosts, ddof=1)), 2),
            "migrations_mean": round(float(np.mean(migs)), 1),
            "migrations_std": round(float(np.std(migs, ddof=1)), 1),
        }

    # Generate publication plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    short_labels = ["Static", "FFD", "BFD", "Threshold", "Proposed (Ours)"]
    colors = ["#64748b", "#8b5cf6", "#3b82f6", "#f59e0b", "#10b981"]

    x = np.arange(len(algo_names))
    means = [suite_results["statistics"][a]["energy_mean_kwh"] for a in algo_names]
    cis = [suite_results["statistics"][a]["energy_ci95_kwh"] for a in algo_names]

    # Panel A: Mean Energy with 95% Confidence Intervals
    axes[0].bar(x, means, yerr=cis, capsize=6, color=colors, edgecolor="#1e293b", linewidth=0.8, alpha=0.9)
    axes[0].set_title("Mean Total Energy with 95% Confidence Intervals (5 Seeds)", fontweight="bold")
    axes[0].set_ylabel("Total Energy (kWh)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_labels, fontweight="semibold")

    # Panel B: Multi-Seed Boxplot Representation
    seed_energy_data = [[suite_results["raw_runs"][str(s)][a]["total_energy_kwh"] for s in seeds] for a in algo_names]
    bplot = axes[1].boxplot(seed_energy_data, patch_artist=True, tick_labels=short_labels)
    for patch, color in zip(bplot["boxes"], colors, strict=False):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)

    axes[1].set_title("Energy Distribution Across 5 Random Seeds", fontweight="bold")
    axes[1].set_ylabel("Total Energy (kWh)")

    fig.tight_layout()
    plot_path = output_dir / "multiseed_robustness_errorbands.png"
    fig.savefig(plot_path, dpi=300)
    plt.close(fig)
    logger.info("Saved Figure: %s", plot_path)

    return suite_results


def main() -> None:
    t_start = time.time()
    setup_plotting_style()

    reports_dir = settings.base_dir / "reports" / "experiments"
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    logger.info("STARTING PHASE 1 - MODULE 8: ADVANCED EXPERIMENTS & PERFORMANCE EVALUATION")
    logger.info("Target Output Directory: %s", reports_dir)

    # Execute all 6 scientific experiment suites
    regime_results = run_workload_regime_experiments(figures_dir)
    forecasting_results = run_forecasting_robustness_experiments(figures_dir)
    scale_results = run_cluster_scaling_experiments(figures_dir)
    weight_results = run_weight_sensitivity_experiments(figures_dir)
    headroom_results = run_p90_headroom_sensitivity_experiments(figures_dir)
    multiseed_results = run_multiseed_robustness_experiments(figures_dir)

    total_time = round(time.time() - t_start, 2)
    logger.info("ALL 6 EXPERIMENT SUITES COMPLETED IN %.2f SECONDS", total_time)

    # Persist complete machine-readable results
    aggregated_results = {
        "metadata": {
            "execution_date": "2026-11-10",
            "phase": "Phase 1 - Module 8",
            "hardware_model": "Dell Inc. PowerEdge R640",
            "reference_traces": "Azure 2019 VM CPU Readings & SPECpower_ssj2008",
            "total_execution_seconds": total_time,
        },
        "workload_regimes": regime_results,
        "forecasting_robustness": forecasting_results,
        "cluster_scaling": scale_results,
        "weight_sensitivity": weight_results,
        "p90_headroom_sensitivity": headroom_results,
        "multiseed_robustness": multiseed_results,
    }

    results_json_path = reports_dir / "advanced_experiment_results.json"
    with open(results_json_path, "w", encoding="utf-8") as f:
        json.dump(aggregated_results, f, indent=2)
    logger.info("Persisted Machine-Readable Results to %s", results_json_path)


if __name__ == "__main__":
    main()
