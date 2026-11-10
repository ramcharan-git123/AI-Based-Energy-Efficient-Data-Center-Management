"""Pipeline Execution Script: Multi-Horizon Workload Forecasting Experiments.

Executes Phase 1 - Module 4:
1. Builds/loads the 100-VM continuous time-series telemetry cohort from Azure 2019.
2. Performs chronological train/val/test splits (70/15/15) across horizons h=1 (5m), h=3 (15m), and h=6 (30m).
3. Trains Persistence, Linear Regression, Random Forest, XGBoost, and Proposed Quantile XGBoost.
4. Evaluates regression and probabilistic uncertainty metrics (PICP, MPIW, Pinball loss).
5. Persists trained models to artifacts/models/.
6. Generates scientific figures to reports/forecasting/.
"""

import logging
import sys
import time
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.forecasting import (  # noqa: E402
    ForecastingExperimentRunner,
    generate_forecasting_figures,
    load_or_create_forecasting_dataset,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("run_forecasting_experiments")


def main() -> None:
    start_time = time.time()
    print("=" * 80)
    print("STARTING PHASE 1 - MODULE 4: AI-BASED WORKLOAD FORECASTING ENGINE")
    print("=" * 80)

    # 1. Dataset Loading / Feature Ingestion
    print("\n[Step 1/3] Loading / Preparing Azure 2019 Forecasting Telemetry Cohort...")
    df = load_or_create_forecasting_dataset(target_vms=100, max_files=2)
    print(f" -> Telemetry Cohort: {len(df)} records across {df['vm_id'].nunique()} VMs")
    print(f" -> Time steps: {df['step_index'].nunique()} (range: {df['step_index'].min()} to {df['step_index'].max()})")

    # 2. Experiment Execution
    print("\n[Step 2/3] Running Multi-Horizon Forecasting Experiments (5m, 15m, 30m)...")
    runner = ForecastingExperimentRunner(horizons=(1, 3, 6))
    summary = runner.run_experiments(df, save_models=True)

    # 3. Scientific Visualizations
    print("\n[Step 3/3] Generating Forecasting Figures and Performance Reports...")
    reports_dir = PROJECT_ROOT / "reports" / "forecasting"
    figures = generate_forecasting_figures(summary, reports_dir=reports_dir)

    elapsed = time.time() - start_time
    print("\n" + "=" * 80)
    print(f"MODULE 4 EXPERIMENTS COMPLETED IN {elapsed:.2f} SECONDS")
    print("=" * 80)

    # Print summary tables
    for _h_key, h_info in summary["horizons"].items():
        print(f"\n--- Horizon: {h_info['lead_time_minutes']} Minutes Ahead (h={h_info['horizon_steps']}) ---")
        print(f"{'Model':<26} {'MAE':<8} {'RMSE':<8} {'R2':<8} {'sMAPE':<8} {'MAE Impr%':<10} {'RMSE Impr%'}")
        print("-" * 80)
        for m_name, m_data in h_info["models"].items():
            met = m_data["metrics"]
            impr = m_data.get("relative_improvements", {})
            mae_impr = f"{impr.get('mae_reduction_pct', 0.0):+.2f}%" if "mae_reduction_pct" in impr else "N/A"
            rmse_impr = f"{impr.get('rmse_reduction_pct', 0.0):+.2f}%" if "rmse_reduction_pct" in impr else "N/A"
            print(
                f"{m_name:<26} {met['mae']:<8.4f} {met['rmse']:<8.4f} {met['r2']:<8.4f} "
                f"{met['smape']:<7.2f}% {mae_impr:<10} {rmse_impr}"
            )

        # Print quantile metrics for proposed model
        q_mod = h_info["models"].get("QuantileXGBoost", {})
        if "quantile_metrics" in q_mod:
            qm = q_mod["quantile_metrics"]
            print(f"  * Proposed Quantile Uncertainty: PICP={qm['picp_coverage_pct']:.2f}% | MPIW={qm['mpiw_width']:.2f}% | Mean Pinball Loss={qm['mean_pinball_loss']:.4f}")

    print("\nGenerated Artifacts:")
    print("  Artifact Models in artifacts/models/:")
    for p in (PROJECT_ROOT / "artifacts" / "models").glob("*.joblib"):
        print(f"   - {p.name}")
    print("  Visualizations in reports/forecasting/:")
    for name, p in figures.items():
        print(f"   - {name}: {p}")
    print(f"  Summary JSON: {reports_dir / 'forecasting_evaluation_summary.json'}")
    print("=" * 80)


if __name__ == "__main__":
    main()
