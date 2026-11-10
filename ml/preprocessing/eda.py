"""Exploratory Data Analysis (EDA) Engine.

Computes comprehensive descriptive statistics and generates publication-grade
scientific figures for:
1. Track A: VM allocation lifetimes and normalized resource distributions.
2. Track B: CPU utilization distributions, temporal variability, and anomaly breakdown.
3. Track C: Empirical SPECpower curves for representative server architectures.

Outputs saved in workspace reports/eda/ directory.
"""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # Headless backend for server/script execution
import matplotlib.pyplot as plt  # noqa: E402

from backend.app.core.config import WORKSPACE_ROOT  # noqa: E402
from backend.app.core.logging import get_logger  # noqa: E402

logger = get_logger("eda_engine")


def generate_eda_suite(
    track_a_parquet: Path,
    track_b_parquet: Path,
    track_c_parquet: Path,
    output_dir: Path | None = None,
) -> dict:
    """Generate all descriptive statistics and scientific visualizations."""
    out_dir = output_dir or (WORKSPACE_ROOT / "reports" / "eda")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load processed partitions
    df_a = pd.read_parquet(track_a_parquet)
    df_b = pd.read_parquet(track_b_parquet)
    df_c = pd.read_parquet(track_c_parquet)

    # Apply professional styling
    plt.style.use(
        "seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default"
    )
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    plt.rcParams["axes.edgecolor"] = "#cccccc"
    plt.rcParams["axes.linewidth"] = 0.8

    generated_plots = {}

    # -------------------------------------------------------------
    # Plot 1: CPU Utilization Distribution (Track B)
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(
        df_b["avg_cpu"].dropna(),
        bins=50,
        density=True,
        alpha=0.6,
        color="#2563eb",
        edgecolor="#1d4ed8",
        label="Observed Avg CPU %",
    )
    median_cpu = float(df_b["avg_cpu"].median())
    mean_cpu = float(df_b["avg_cpu"].mean())
    ax.axvline(
        median_cpu,
        color="#dc2626",
        linestyle="--",
        linewidth=1.5,
        label=f"Median: {median_cpu:.1f}%",
    )
    ax.axvline(
        mean_cpu,
        color="#16a34a",
        linestyle=":",
        linewidth=1.5,
        label=f"Mean: {mean_cpu:.1f}%",
    )
    ax.set_title(
        "Azure 2019: VM CPU Utilization Density Distribution",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("CPU Utilization (%)", fontsize=10)
    ax.set_ylabel("Probability Density", fontsize=10)
    ax.set_xlim(0, 100)
    ax.legend(frameon=True, facecolor="white")
    plt.tight_layout()
    p1_path = out_dir / "cpu_utilization_distribution.png"
    fig.savefig(p1_path, dpi=200)
    plt.close(fig)
    generated_plots["cpu_distribution"] = str(p1_path)

    # -------------------------------------------------------------
    # Plot 2: Workload Aggregate Time-Series (Track B)
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5))
    step_agg = (
        df_b.groupby("step_index")["avg_cpu"]
        .agg(
            mean="mean",
            p10=lambda x: np.percentile(x, 10),
            p50="median",
            p90=lambda x: np.percentile(x, 90),
        )
        .reset_index()
    )

    hours_timeline = (step_agg["step_index"] * 300) / 3600.0
    ax.plot(
        hours_timeline,
        step_agg["p50"],
        color="#2563eb",
        linewidth=2.0,
        label="Median CPU (P50)",
    )
    ax.plot(
        hours_timeline,
        step_agg["mean"],
        color="#16a34a",
        linestyle="--",
        linewidth=1.5,
        label="Mean CPU",
    )
    ax.fill_between(
        hours_timeline,
        step_agg["p10"],
        step_agg["p90"],
        color="#93c5fd",
        alpha=0.4,
        label="P10 - P90 Uncertainty Interval",
    )
    ax.set_title(
        "Azure 2019: Cluster Workload Fluctuation Over Time",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Timeline (Hours from Trace Start)", fontsize=10)
    ax.set_ylabel("CPU Utilization (%)", fontsize=10)
    ax.set_ylim(0, 100)
    ax.legend(frameon=True, loc="upper right")
    plt.tight_layout()
    p2_path = out_dir / "workload_time_series.png"
    fig.savefig(p2_path, dpi=200)
    plt.close(fig)
    generated_plots["workload_time_series"] = str(p2_path)

    # -------------------------------------------------------------
    # Plot 3: VM Lifetime and Resource Allocation (Track A)
    # -------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Subplot 3A: Finished VM Duration distribution (log scale)
    finished_durations = df_a[df_a["duration_hours"] > 0]["duration_hours"].dropna()
    ax1.hist(
        np.log10(finished_durations + 0.01),
        bins=40,
        color="#6366f1",
        edgecolor="#4f46e5",
        alpha=0.7,
    )
    ax1.set_title("Azure 2020: VM Lifetime Duration", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Log10(Duration in Hours)", fontsize=10)
    ax1.set_ylabel("Number of VMs", fontsize=10)

    # Subplot 3B: Normalized Core vs Memory Ratio Scatter
    types_sample = df_a.sample(min(2000, len(df_a)), random_state=42)
    scatter = ax2.scatter(
        types_sample["normalized_cpu_ratio"],
        types_sample["normalized_memory_ratio"],
        c=types_sample["priority"],
        cmap="viridis",
        alpha=0.5,
        s=15,
    )
    ax2.set_title("Azure 2020: Normalized Resource Demands", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Normalized CPU Ratio (Fraction of Host)", fontsize=10)
    ax2.set_ylabel("Normalized Memory Ratio (Fraction of Host)", fontsize=10)
    cbar = plt.colorbar(scatter, ax=ax2)
    cbar.set_label("Priority Tier", fontsize=9)

    plt.tight_layout()
    p3_path = out_dir / "vm_lifetime_and_allocation.png"
    fig.savefig(p3_path, dpi=200)
    plt.close(fig)
    generated_plots["vm_allocation"] = str(p3_path)

    # -------------------------------------------------------------
    # Plot 4: SPECpower Real Empirical Power Curves (Track C)
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 5))
    target_loads = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]

    # Select 5 representative server models across diverse vendors
    representative_keywords = ["R640", "DL380", "ESC4000", "PRIMEQUEST", "ThinkSystem"]
    colors = ["#dc2626", "#2563eb", "#16a34a", "#9333ea", "#d97706"]

    plotted_count = 0
    for kw, color in zip(representative_keywords, colors, strict=False):
        match = df_c[df_c["system_name"].str.contains(kw, case=False, na=False)]
        if not match.empty:
            row = match.iloc[0]
            curve = [row["active_idle_watts"]] + [row[f"watts_{p}"] for p in range(10, 110, 10)]
            label_name = f"{row['vendor'].split()[0]} {kw} ({row['total_cores']}c)"
            ax.plot(
                target_loads,
                curve,
                marker="o",
                markersize=4,
                linewidth=1.8,
                color=color,
                label=label_name,
            )
            plotted_count += 1

    ax.set_title(
        "SPECpower_ssj2008: Measured Power vs Target Load Across Architectures",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Target Load Percentage (%)", fontsize=10)
    ax.set_ylabel("Average Measured Power (Watts)", fontsize=10)
    ax.set_xlim(0, 100)
    ax.legend(frameon=True, loc="upper left")
    plt.tight_layout()
    p4_path = out_dir / "specpower_curves.png"
    fig.savefig(p4_path, dpi=200)
    plt.close(fig)
    generated_plots["specpower_curves"] = str(p4_path)

    # -------------------------------------------------------------
    # Plot 5: Data Quality and Quality Flag Breakdown
    # -------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    # Track A quality bars
    preexisting_pct = float(df_a["is_preexisting"].mean() * 100)
    active_end_pct = float(df_a["is_active_at_end"].mean() * 100)
    normal_pct = 100.0 - preexisting_pct - active_end_pct

    ax1.bar(
        ["Pre-existing", "Normal Lifetime", "Active at End"],
        [preexisting_pct, normal_pct, active_end_pct],
        color=["#f59e0b", "#10b981", "#3b82f6"],
        edgecolor="#333333",
        alpha=0.8,
    )
    ax1.set_title("Track A (Azure 2020): VM Lifecycle Status", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Percentage of Total VMs (%)", fontsize=10)
    ax1.set_ylim(0, 100)

    # Track B quality bars
    valid_readings_pct = float(df_b["is_valid_reading"].mean() * 100)
    anomalous_readings_pct = 100.0 - valid_readings_pct

    ax2.bar(
        ["Valid Reading", "Anomalous Reading"],
        [valid_readings_pct, anomalous_readings_pct],
        color=["#10b981", "#ef4444"],
        edgecolor="#333333",
        alpha=0.8,
    )
    ax2.set_title("Track B (Azure 2019): Reading Quality Integrity", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Percentage of Records (%)", fontsize=10)
    ax2.set_ylim(0, 100)

    plt.tight_layout()
    p5_path = out_dir / "data_quality_and_anomalies.png"
    fig.savefig(p5_path, dpi=200)
    plt.close(fig)
    generated_plots["quality_flags"] = str(p5_path)

    # -------------------------------------------------------------
    # Descriptive Statistics Summary (JSON Export)
    # -------------------------------------------------------------
    summary_stats = {
        "track_a_azure_2020": {
            "total_records_processed": len(df_a),
            "preexisting_vms_pct": round(preexisting_pct, 2),
            "active_at_end_vms_pct": round(active_end_pct, 2),
            "normalized_cpu_ratio": {
                "mean": round(float(df_a["normalized_cpu_ratio"].mean()), 6),
                "std": round(float(df_a["normalized_cpu_ratio"].std()), 6),
                "min": round(float(df_a["normalized_cpu_ratio"].min()), 6),
                "median": round(float(df_a["normalized_cpu_ratio"].median()), 6),
                "max": round(float(df_a["normalized_cpu_ratio"].max()), 6),
            },
            "normalized_memory_ratio": {
                "mean": round(float(df_a["normalized_memory_ratio"].mean()), 6),
                "std": round(float(df_a["normalized_memory_ratio"].std()), 6),
                "min": round(float(df_a["normalized_memory_ratio"].min()), 6),
                "median": round(float(df_a["normalized_memory_ratio"].median()), 6),
                "max": round(float(df_a["normalized_memory_ratio"].max()), 6),
            },
        },
        "track_b_azure_2019": {
            "total_records_processed": len(df_b),
            "unique_vms_tracked": int(df_b["vm_id"].nunique()),
            "valid_readings_pct": round(valid_readings_pct, 2),
            "avg_cpu_stats": {
                "mean": round(float(df_b["avg_cpu"].mean()), 2),
                "std": round(float(df_b["avg_cpu"].std()), 2),
                "median": round(float(df_b["avg_cpu"].median()), 2),
                "p90": round(float(np.percentile(df_b["avg_cpu"].dropna(), 90)), 2),
                "min": round(float(df_b["avg_cpu"].min()), 2),
                "max": round(float(df_b["avg_cpu"].max()), 2),
            },
        },
        "track_c_specpower": {
            "total_profiles_processed": len(df_c),
            "active_idle_watts": {
                "mean": round(float(df_c["active_idle_watts"].mean()), 2),
                "min": round(float(df_c["active_idle_watts"].min()), 2),
                "max": round(float(df_c["active_idle_watts"].max()), 2),
            },
            "peak_watts": {
                "mean": round(float(df_c["watts_100"].mean()), 2),
                "min": round(float(df_c["watts_100"].min()), 2),
                "max": round(float(df_c["watts_100"].max()), 2),
            },
            "idle_to_peak_ratio_mean": round(float(df_c["idle_to_peak_ratio"].mean()), 4),
            "curve_convexity_ratio_mean": round(float(df_c["curve_convexity_ratio"].mean()), 4),
        },
        "generated_plots": generated_plots,
    }

    json_path = out_dir / "eda_summary_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary_stats, f, indent=2)

    logger.info("Saved EDA figures and summary metrics to %s", out_dir)
    return summary_stats
