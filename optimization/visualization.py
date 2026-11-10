"""Visualization and Scientific Plot Generation for Optimization Engine.

Generates publication-quality figures:
1. Energy Consumption Comparison (with % reduction annotations).
2. SLA Violations (Count and Cumulative Magnitude).
3. Active Server Count Timeline.
4. Multi-Objective Pareto Frontier (Energy vs. SLA Violations).
5. Cluster Instantaneous Power Draw Timeline.
"""

import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)

# Consistent publication color palette
PALETTE = {
    "StaticAllocation": "#7f8c8d",  # Neutral Slate Gray
    "First Fit Decreasing (FFD)": "#e67e22",  # Carrot Orange
    "Best Fit Decreasing (BFD)": "#2980b9",  # Belize Hole Blue
    "Threshold-Based Consolidation": "#8e44ad",  # Wisteria Purple
    "Predictive Energy-Aware (Proposed)": "#27ae60",  # Emerald Green (Proposed)
}


def plot_energy_comparison_bar(
    results: dict[str, Any],
    output_path: Path | str,
) -> Path:
    """Bar chart comparing total energy consumption (kWh) with percentage reductions."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    algos = list(results["algorithms"].keys())
    energies = [results["algorithms"][a]["total_energy_kwh"] for a in algos]
    reductions = [results["algorithms"][a]["energy_reduction_pct"] for a in algos]
    colors = [PALETTE.get(a, "#333333") for a in algos]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(algos, energies, color=colors, alpha=0.9, edgecolor="black", linewidth=0.6, width=0.55)

    # Annotate percentage reductions above bars
    for bar, reduc in zip(bars, reductions, strict=False):
        yval = bar.get_height()
        label = f"{reduc:+.1f}%" if reduc != 0.0 else "Baseline"
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            yval + max(energies) * 0.02,
            label,
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_title("Total Data Center Energy Consumption (kWh) across Algorithms", fontsize=12, fontweight="bold")
    ax.set_ylabel("Total Energy (kWh)", fontsize=11)
    ax.set_ylim(0, max(energies) * 1.15)
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")
    plt.xticks(rotation=15, ha="right", fontsize=9)

    plt.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    logger.info("Saved energy comparison bar chart to %s", path)
    return path


def plot_sla_violations_comparison(
    results: dict[str, Any],
    output_path: Path | str,
) -> Path:
    """Dual-panel chart comparing SLA violation count and violation magnitude."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    algos = list(results["algorithms"].keys())
    sla_counts = [results["algorithms"][a]["sla_violation_count"] for a in algos]
    sla_mags = [results["algorithms"][a]["sla_violation_magnitude"] for a in algos]
    colors = [PALETTE.get(a, "#333333") for a in algos]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.bar(algos, sla_counts, color=colors, alpha=0.85, edgecolor="black", linewidth=0.6, width=0.55)
    ax1.set_title("SLA Violation Events (Oversubscribed Host Steps)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Violation Count", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.5, axis="y")
    ax1.tick_params(axis="x", labelrotation=20, labelsize=8)

    ax2.bar(algos, sla_mags, color=colors, alpha=0.85, edgecolor="black", linewidth=0.6, width=0.55)
    ax2.set_title("Cumulative SLA Violation Magnitude (Excess CPU Demand)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Violation Magnitude", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.5, axis="y")
    ax2.tick_params(axis="x", labelrotation=20, labelsize=8)

    plt.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    logger.info("Saved SLA violations chart to %s", path)
    return path


def plot_active_hosts_timeline(
    results: dict[str, Any],
    output_path: Path | str,
) -> Path:
    """Timeline of active server count across simulation steps."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    timeseries = results["step_timeseries"]
    fig, ax = plt.subplots(figsize=(12, 6))

    for algo_name, ts in timeseries.items():
        steps = ts["step_index"]
        active = ts["active_hosts"]
        color = PALETTE.get(algo_name, "#333333")
        linestyle = "-" if "Proposed" in algo_name else ("--" if "Static" in algo_name else "-.")
        linewidth = 2.2 if "Proposed" in algo_name else 1.5

        ax.plot(
            steps,
            active,
            label=algo_name,
            color=color,
            linestyle=linestyle,
            linewidth=linewidth,
            alpha=0.9,
        )

    ax.set_title("Active Server Count Timeline across Simulation Steps (5-min intervals)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Simulation Step Index", fontsize=11)
    ax.set_ylabel("Number of Active Physical Hosts", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(frameon=True, fontsize=9, loc="best")

    plt.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    logger.info("Saved active hosts timeline to %s", path)
    return path


def plot_pareto_frontier(
    results: dict[str, Any],
    output_path: Path | str,
) -> Path:
    """Multi-objective Pareto trade-off scatter plot: Energy vs. SLA Violations."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    algos = list(results["algorithms"].keys())
    fig, ax = plt.subplots(figsize=(9, 6))

    for a in algos:
        m = results["algorithms"][a]
        x_energy = m["total_energy_kwh"]
        y_sla = m["sla_violation_magnitude"]
        color = PALETTE.get(a, "#333333")
        marker = "*" if "Proposed" in a else "o"
        size = 200 if "Proposed" in a else 120

        ax.scatter(x_energy, y_sla, color=color, s=size, marker=marker, edgecolors="black", linewidth=1.2, label=a, zorder=5)

        # Offset text label
        ax.annotate(
            a,
            (x_energy, y_sla),
            textcoords="offset points",
            xytext=(10, 5),
            fontsize=9,
            fontweight="bold" if "Proposed" in a else "normal",
        )

    ax.set_title("Multi-Objective Pareto Trade-Off: Energy Consumption vs. SLA Violations", fontsize=12, fontweight="bold")
    ax.set_xlabel("Total Energy Consumption (kWh) [Lower is Better]", fontsize=11)
    ax.set_ylabel("Cumulative SLA Violation Magnitude [Lower is Better]", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    logger.info("Saved Pareto frontier scatter plot to %s", path)
    return path


def plot_power_profile_timeline(
    results: dict[str, Any],
    output_path: Path | str,
) -> Path:
    """Cluster instantaneous power draw (Watts) timeline across simulation steps."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    timeseries = results["step_timeseries"]
    fig, ax = plt.subplots(figsize=(12, 6))

    for algo_name, ts in timeseries.items():
        steps = ts["step_index"]
        power = ts["instantaneous_power_watts"]
        color = PALETTE.get(algo_name, "#333333")
        linestyle = "-" if "Proposed" in algo_name else ("--" if "Static" in algo_name else "-.")
        linewidth = 2.0 if "Proposed" in algo_name else 1.4

        ax.plot(
            steps,
            power,
            label=algo_name,
            color=color,
            linestyle=linestyle,
            linewidth=linewidth,
            alpha=0.85,
        )

    ax.set_title("Cluster Instantaneous Power Draw Timeline (Watts)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Simulation Step Index", fontsize=11)
    ax.set_ylabel("Instantaneous Power (Watts)", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(frameon=True, fontsize=9, loc="best")

    plt.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    logger.info("Saved power profile timeline to %s", path)
    return path


def generate_optimization_figures(
    results: dict[str, Any],
    reports_dir: Path | str,
) -> dict[str, Path]:
    """Generate and save the complete suite of 5 optimization figures."""
    r_dir = Path(reports_dir)
    r_dir.mkdir(parents=True, exist_ok=True)

    p1 = plot_energy_comparison_bar(results, r_dir / "energy_comparison_bar.png")
    p2 = plot_sla_violations_comparison(results, r_dir / "sla_violations_comparison.png")
    p3 = plot_active_hosts_timeline(results, r_dir / "active_hosts_timeline.png")
    p4 = plot_pareto_frontier(results, r_dir / "pareto_frontier_energy_vs_sla.png")
    p5 = plot_power_profile_timeline(results, r_dir / "per_step_power_profile.png")

    return {
        "energy_comparison": p1,
        "sla_violations": p2,
        "active_hosts_timeline": p3,
        "pareto_frontier": p4,
        "power_profile_timeline": p5,
    }
