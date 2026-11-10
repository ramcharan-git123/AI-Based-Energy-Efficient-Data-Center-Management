"""Integration Tests for Workload Forecasting Pipeline."""

from pathlib import Path

import numpy as np
import pandas as pd

from ml.forecasting.trainer import ForecastingExperimentRunner
from ml.forecasting.visualization import generate_forecasting_figures


def test_end_to_end_forecasting_pipeline(tmp_path: Path) -> None:
    # Generate synthetic telemetry with 20 discrete time steps and 5 VMs
    np.random.seed(42)
    rows = []
    for t in range(20):
        for v in range(5):
            cpu = float(20.0 + 5.0 * np.sin(t) + np.random.normal(0, 1.0))
            rows.append({
                "step_index": t,
                "vm_id": f"vm_{v:02d}",
                "avg_cpu": cpu,
                "min_cpu": max(0.0, cpu - 2.0),
                "max_cpu": min(100.0, cpu + 3.0),
                "hour_sin": float(np.sin(2 * np.pi * t / 24)),
                "hour_cos": float(np.cos(2 * np.pi * t / 24)),
                "avg_cpu_lag_1": cpu - 0.5,
                "avg_cpu_lag_2": cpu - 0.8,
                "avg_cpu_lag_3": cpu - 1.0,
                "avg_cpu_roll_min_3": cpu - 2.0,
                "avg_cpu_roll_max_3": cpu + 2.0,
                "avg_cpu_roll_mean_3": cpu,
                "avg_cpu_roll_std_3": 1.0,
                "avg_cpu_roll_min_6": cpu - 3.0,
                "avg_cpu_roll_max_6": cpu + 3.0,
                "avg_cpu_roll_mean_6": cpu,
                "avg_cpu_roll_std_6": 1.2,
                "cpu_delta_1": 0.5,
                "cpu_spread": 5.0,
                "peak_to_avg_ratio": 1.15,
                # Targets for h=1 and h=2
                "target_h1": cpu + 0.2,
                "target_h2": cpu + 0.5,
            })
    synth_df = pd.DataFrame(rows)

    artifacts_dir = tmp_path / "artifacts"
    reports_dir = tmp_path / "reports"

    runner = ForecastingExperimentRunner(
        horizons=(1, 2),
        artifacts_dir=artifacts_dir,
        reports_dir=reports_dir,
    )

    summary = runner.run_experiments(synth_df, save_models=True)

    # 1. Verify summary structure
    assert "metadata" in summary
    assert "horizons" in summary
    assert "h1_5m" in summary["horizons"]
    assert "h2_10m" in summary["horizons"]

    h1_models = summary["horizons"]["h1_5m"]["models"]
    assert "Persistence" in h1_models
    assert "LinearRegression" in h1_models
    assert "RandomForest" in h1_models
    assert "XGBoost" in h1_models
    assert "QuantileXGBoost" in h1_models

    # 2. Check saved model artifacts
    saved_models = list(artifacts_dir.glob("*.joblib"))
    assert len(saved_models) >= 10  # 5 models * 2 horizons

    # 3. Check summary JSON
    summary_json = reports_dir / "forecasting_evaluation_summary.json"
    assert summary_json.exists()

    # 4. Generate Figures
    figs = generate_forecasting_figures(summary, reports_dir=reports_dir)
    for fig_path in figs.values():
        assert fig_path.exists()
        assert fig_path.stat().st_size > 1000  # valid image file
