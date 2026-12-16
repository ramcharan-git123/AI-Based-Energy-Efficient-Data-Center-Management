"""Integration Tests for Comparative Optimization Benchmark Suite."""

from pathlib import Path

from optimization.benchmark import OptimizationBenchmarkHarness
from optimization.visualization import generate_optimization_figures


def test_end_to_end_optimization_benchmark(tmp_path: Path) -> None:
    reports_dir = tmp_path / "reports"

    harness = OptimizationBenchmarkHarness(
        cluster_size=6,
        vm_count=12,
        simulation_steps=5,  # 5 time steps for fast integration test
        random_seed=42,
        reports_dir=reports_dir,
    )

    results = harness.run_benchmark()

    # 1. Structure validation
    assert "metadata" in results
    assert "algorithms" in results
    assert "step_timeseries" in results

    algos = results["algorithms"]
    assert "StaticAllocation" in algos
    assert "First Fit Decreasing (FFD)" in algos
    assert "Best Fit Decreasing (BFD)" in algos
    assert "Threshold-Based Consolidation" in algos
    assert "Predictive Energy-Aware (Proposed)" in algos

    # 2. Check metrics contents
    for _algo_name, m in algos.items():
        assert m["total_energy_kwh"] > 0.0
        assert m["active_hosts_mean"] > 0.0
        assert m["active_hosts_peak"] <= 6
        assert m["mean_execution_time_ms"] >= 0.0
        assert m["scalarized_fitness"] >= 0.0

    # 3. Check JSON export
    json_path = reports_dir / "optimization_comparison_summary.json"
    assert json_path.exists()
    assert json_path.stat().st_size > 500

    # 4. Generate all figures
    figs = generate_optimization_figures(results, reports_dir=reports_dir)
    assert len(figs) == 5
    for p in figs.values():
        assert p.exists()
        assert p.stat().st_size > 1000  # valid image file


def test_benchmark_resolves_validation_split_without_using_test_steps(tmp_path: Path) -> None:
    import pandas as pd

    telemetry = pd.DataFrame({
        "step_index": range(120),
        "vm_id": ["vm-1"] * 120,
        "avg_cpu": [25.0] * 120,
        "target_h1": [25.0] * 120,
        "target_h3": [25.0] * 120,
        "target_h6": [25.0] * 120,
    })
    harness = OptimizationBenchmarkHarness(
        cluster_size=1,
        vm_count=1,
        simulation_steps=500,
        telemetry_df=telemetry,
        feature_cols=["avg_cpu"],
        evaluation_split="validation",
        reports_dir=tmp_path,
        save_summary=False,
    )

    validation_steps = harness._resolve_evaluation_steps()
    assert validation_steps
    assert min(validation_steps) == harness.split_boundaries_used["val_step_min"]
    assert max(validation_steps) == harness.split_boundaries_used["val_step_max"]
    assert max(validation_steps) < harness.split_boundaries_used["test_step_min"]
