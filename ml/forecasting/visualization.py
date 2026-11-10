"""Visualization and Scientific Plot Generation for Workload Forecasting.

Generates publication-quality figures comparing models across horizons,
actual vs. predicted time-series trajectories with uncertainty intervals,
error residual distributions, and per-VM error box plots.
"""

import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Consistent publication color palette
PALETTE = {
    "Persistence": "#7f8c8d",  # Neutral Gray
    "LinearRegression": "#e67e22",  # Carrot Orange
    "RandomForest": "#2980b9",  # Belize Hole Blue
    "XGBoost": "#8e44ad",  # Wisteria Purple
    "QuantileXGBoost": "#27ae60",  # Emerald Green (Proposed)
}


def plot_model_comparison_mae_rmse(
    experiment_summary: dict[str, Any],
    output_path: Path | str,
) -> Path:
    """Grouped bar charts comparing MAE and RMSE across all models and horizons."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    horizons_data = experiment_summary["horizons"]
    h_labels = [f"{d['lead_time_minutes']} min\n(h={d['horizon_steps']})" for d in horizons_data.values()]
    models_list = ["Persistence", "LinearRegression", "RandomForest", "XGBoost", "QuantileXGBoost"]

    fig, (ax_mae, ax_rmse) = plt.subplots(1, 2, figsize=(14, 6), sharey=False)

    x = np.arange(len(h_labels))
    width = 0.15

    for i, model_name in enumerate(models_list):
        mae_vals = []
        rmse_vals = []
        for h_key in horizons_data:
            m_res = horizons_data[h_key]["models"].get(model_name, {})
            metrics = m_res.get("metrics", {})
            mae_vals.append(metrics.get("mae", 0.0))
            rmse_vals.append(metrics.get("rmse", 0.0))

        offset = (i - 2) * width
        color = PALETTE.get(model_name, "#333333")
        label = f"{model_name} (Proposed)" if model_name == "QuantileXGBoost" else model_name

        ax_mae.bar(x + offset, mae_vals, width, label=label, color=color, alpha=0.9, edgecolor="black", linewidth=0.5)
        ax_rmse.bar(x + offset, rmse_vals, width, label=label, color=color, alpha=0.9, edgecolor="black", linewidth=0.5)

    ax_mae.set_title("Mean Absolute Error (MAE) across Forecast Horizons", fontsize=12, fontweight="bold")
    ax_mae.set_ylabel("MAE (% CPU Utilization)", fontsize=11)
    ax_mae.set_xticks(x)
    ax_mae.set_xticklabels(h_labels, fontsize=10)
    ax_mae.grid(True, linestyle="--", alpha=0.5, axis="y")
    ax_mae.legend(frameon=True, fontsize=9)

    ax_rmse.set_title("Root Mean Squared Error (RMSE) across Forecast Horizons", fontsize=12, fontweight="bold")
    ax_rmse.set_ylabel("RMSE (% CPU Utilization)", fontsize=11)
    ax_rmse.set_xticks(x)
    ax_rmse.set_xticklabels(h_labels, fontsize=10)
    ax_rmse.grid(True, linestyle="--", alpha=0.5, axis="y")
    ax_rmse.legend(frameon=True, fontsize=9)

    plt.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    logger.info("Saved model comparison bar chart to %s", path)
    return path


def plot_actual_vs_predicted_horizon15m(
    experiment_summary: dict[str, Any],
    output_path: Path | str,
    target_horizon_key: str = "h3_15m",
) -> Path:
    """Time-series trajectory comparing actual vs. predicted with P10-P90 uncertainty band."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    h_data = experiment_summary["horizons"].get(target_horizon_key)
    if not h_data or "test_df_sample" not in h_data:
        # Fallback if horizon key missing
        h_data = next(iter(experiment_summary["horizons"].values()))

    sample = h_data["test_df_sample"]
    vm_ids = sample["vm_id"]
    y_true = np.array(sample["y_true"])
    preds = sample["predictions"]
    quantiles = sample.get("quantiles", {})
    steps = np.array(sample["step_index"])

    # Pick representative VM with sufficient test steps and active variation
    unique_vms, counts = np.unique(vm_ids, return_counts=True)
    selected_vm = unique_vms[0]
    for v, c in zip(unique_vms, counts, strict=False):
        if c >= 8:
            selected_vm = v
            break

    mask = np.array(vm_ids) == selected_vm
    t_steps = steps[mask]
    sort_idx = np.argsort(t_steps)
    t_steps = t_steps[sort_idx]
    y_act = y_true[mask][sort_idx]

    fig, ax = plt.subplots(figsize=(13, 6))

    # Actual trace
    ax.plot(t_steps, y_act, label="Actual Ground Truth", color="black", marker="o", linewidth=2.2, zorder=5)

    # Persistence
    if "Persistence" in preds:
        y_persist = np.array(preds["Persistence"])[mask][sort_idx]
        ax.plot(
            t_steps,
            y_persist,
            label="Persistence Baseline",
            color=PALETTE["Persistence"],
            linestyle="--",
            alpha=0.8,
            linewidth=1.5,
        )

    # Point XGBoost
    if "XGBoost" in preds:
        y_xgb = np.array(preds["XGBoost"])[mask][sort_idx]
        ax.plot(
            t_steps,
            y_xgb,
            label="XGBoost Point Regressor",
            color=PALETTE["XGBoost"],
            linestyle="-.",
            alpha=0.85,
            linewidth=1.8,
        )

    # Proposed Quantile Model with P10-P90 shaded band
    if quantiles and "p50" in quantiles:
        p10 = np.array(quantiles["p10"])[mask][sort_idx]
        p50 = np.array(quantiles["p50"])[mask][sort_idx]
        p90 = np.array(quantiles["p90"])[mask][sort_idx]

        ax.plot(
            t_steps,
            p50,
            label="Quantile XGBoost P50 Median (Proposed)",
            color=PALETTE["QuantileXGBoost"],
            linewidth=2.0,
            marker="s",
            markersize=4,
        )
        ax.fill_between(
            t_steps,
            p10,
            p90,
            color=PALETTE["QuantileXGBoost"],
            alpha=0.25,
            label="80% Uncertainty Band [P10, P90]",
        )

    lead_min = h_data.get("lead_time_minutes", 15)
    ax.set_title(
        f"Actual vs. Forecasted Workload at {lead_min}-Minute Ahead Horizon (VM: {selected_vm[:12]}...)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Timeline Step Index (5-min intervals)", fontsize=11)
    ax.set_ylabel("CPU Utilization (%)", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(frameon=True, fontsize=10, loc="best")

    plt.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    logger.info("Saved actual vs predicted time series plot to %s", path)
    return path


def plot_error_residuals_distribution(
    experiment_summary: dict[str, Any],
    output_path: Path | str,
    target_horizon_key: str = "h3_15m",
) -> Path:
    """Histogram of prediction error residuals (y_true - y_pred) comparing models."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    h_data = experiment_summary["horizons"].get(target_horizon_key)
    if not h_data or "test_df_sample" not in h_data:
        h_data = next(iter(experiment_summary["horizons"].values()))

    sample = h_data["test_df_sample"]
    y_true = np.array(sample["y_true"])
    preds = sample["predictions"]

    fig, ax = plt.subplots(figsize=(10, 6))

    bins = np.linspace(-30.0, 30.0, 61)

    for model_name in ["Persistence", "LinearRegression", "XGBoost", "QuantileXGBoost"]:
        if model_name in preds:
            y_pred = np.array(preds[model_name])
            residuals = y_true - y_pred
            ax.hist(
                residuals,
                bins=bins,
                alpha=0.5,
                label=f"{model_name} (mean={np.mean(residuals):.2f}, std={np.std(residuals):.2f})",
                color=PALETTE.get(model_name, "#333333"),
                edgecolor="black",
                linewidth=0.5,
                density=True,
            )

    ax.axvline(0, color="black", linestyle="--", linewidth=1.2, alpha=0.8)
    lead_min = h_data.get("lead_time_minutes", 15)
    ax.set_title(
        f"Prediction Error Residuals Distribution (Actual - Predicted) at {lead_min}m Horizon",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Error Residual (% CPU)", fontsize=11)
    ax.set_ylabel("Probability Density", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(frameon=True, fontsize=9)

    plt.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    logger.info("Saved error residuals plot to %s", path)
    return path


def plot_per_vm_error_distribution(
    experiment_summary: dict[str, Any],
    output_path: Path | str,
    target_horizon_key: str = "h3_15m",
) -> Path:
    """Box plots showing per-VM MAE distribution across candidate models."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    h_data = experiment_summary["horizons"].get(target_horizon_key)
    if not h_data or "test_df_sample" not in h_data:
        h_data = next(iter(experiment_summary["horizons"].values()))

    sample = h_data["test_df_sample"]
    test_df = pd.DataFrame({
        "vm_id": sample["vm_id"],
        "y_true": sample["y_true"],
    })
    for m, p in sample["predictions"].items():
        test_df[m] = p

    models_list = ["Persistence", "LinearRegression", "RandomForest", "XGBoost", "QuantileXGBoost"]
    data_to_plot = []
    labels = []

    for m in models_list:
        if m in test_df.columns:
            vm_maes = []
            for _, grp in test_df.groupby("vm_id"):
                mae = np.mean(np.abs(grp["y_true"] - grp[m]))
                vm_maes.append(mae)
            data_to_plot.append(vm_maes)
            labels.append(f"{m}\n(Proposed)" if m == "QuantileXGBoost" else m)

    fig, ax = plt.subplots(figsize=(10, 6))

    box = ax.boxplot(
        data_to_plot,
        tick_labels=labels,
        patch_artist=True,
        showmeans=True,
        meanline=True,
    )

    for patch, m in zip(box["boxes"], models_list, strict=False):
        patch.set_facecolor(PALETTE.get(m, "#bdc3c7"))
        patch.set_alpha(0.7)

    lead_min = h_data.get("lead_time_minutes", 15)
    ax.set_title(f"Per-VM MAE Distribution across Forecasting Models ({lead_min}m Horizon)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Per-VM MAE (% CPU)", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")

    plt.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    logger.info("Saved per-VM error boxplot to %s", path)
    return path


def generate_forecasting_figures(
    experiment_summary: dict[str, Any],
    reports_dir: Path | str,
) -> dict[str, Path]:
    """Generate and save the complete suite of forecasting figures."""
    r_dir = Path(reports_dir)
    r_dir.mkdir(parents=True, exist_ok=True)

    p1 = plot_model_comparison_mae_rmse(experiment_summary, r_dir / "model_comparison_mae_rmse.png")
    p2 = plot_actual_vs_predicted_horizon15m(experiment_summary, r_dir / "actual_vs_predicted_horizon15m.png")
    p3 = plot_error_residuals_distribution(experiment_summary, r_dir / "error_residuals_distribution.png")
    p4 = plot_per_vm_error_distribution(experiment_summary, r_dir / "per_vm_error_distribution.png")

    return {
        "model_comparison": p1,
        "actual_vs_predicted": p2,
        "error_residuals": p3,
        "per_vm_error": p4,
    }
