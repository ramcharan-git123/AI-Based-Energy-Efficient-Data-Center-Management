"""Pipeline Execution Script: Multi-Objective Resource Allocation Experiments.

Executes Phase 1 - Module 5:
1. Loads identical initial conditions, cluster topology (20 hosts), and SPECpower profile.
2. Ingests 50 real VMs and continuous telemetry from Azure 2019 dataset across 30 time steps (2.5h).
3. Benchmarks all 5 algorithms:
   - Static Allocation (Baseline 1)
   - First Fit Decreasing (FFD) (Baseline 2)
   - Best Fit Decreasing (BFD) (Baseline 3)
   - Threshold-Based Consolidation (Baseline 4)
   - Predictive Energy-Aware Optimizer (Proposed)
4. Evaluates total energy, SLA violations, migrations, transitions, and execution times.
5. Generates 5 publication-quality figures into reports/optimization/.
6. Persists machine-readable JSON summary report.
"""

import logging
import sys
import time
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from optimization import (  # noqa: E402
    MultiObjectiveWeights,
    OptimizationBenchmarkHarness,
    generate_optimization_figures,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("run_optimization_experiments")


def main() -> None:
    start_time = time.time()
    print("=" * 80)
    print("STARTING PHASE 1 - MODULE 5: ENERGY-AWARE MULTI-OBJECTIVE OPTIMIZATION")
    print("=" * 80)

    # 1. Initialize Benchmark Harness
    print("\n[Step 1/3] Initializing Benchmark Harness with Reference Hardware & Real Workload...")
    weights = MultiObjectiveWeights(
        w_energy=0.40,
        w_sla=0.30,
        w_migrations=0.10,
        w_transitions=0.10,
        w_active_hosts=0.10,
    )
    harness = OptimizationBenchmarkHarness(
        cluster_size=20,
        vm_count=50,
        simulation_steps=30,  # 30 steps x 300s = 2.5 hours
        random_seed=42,
        weights=weights,
    )

    # 2. Run Experiments across all 5 algorithms
    print("\n[Step 2/3] Executing Comparative Multi-Step Optimization Simulations...")
    results = harness.run_benchmark()

    # 3. Generate Visualizations & Reports
    print("\n[Step 3/3] Generating Optimization Figures and Performance Reports...")
    reports_dir = PROJECT_ROOT / "reports" / "optimization"
    figures = generate_optimization_figures(results, reports_dir=reports_dir)

    elapsed = time.time() - start_time
    print("\n" + "=" * 80)
    print(f"MODULE 5 EXPERIMENTS COMPLETED IN {elapsed:.2f} SECONDS")
    print("=" * 80)

    # Formatted Comparison Table
    print("\n--- COMPARATIVE EXPERIMENTAL RESULTS (30 STEPS / 2.5 SIMULATED HOURS) ---")
    headers = [
        "Algorithm",
        "Energy(kWh)",
        "Reduc.%",
        "SLA Count",
        "SLA Mag.",
        "Act.Hosts",
        "Migr.",
        "Trans.",
        "Time(ms)",
        "Fitness",
    ]
    fmt = "{:<32} {:<11} {:<9} {:<10} {:<10} {:<10} {:<7} {:<7} {:<9} {:<8}"
    print(fmt.format(*headers))
    print("-" * 118)

    for algo_name, m in results["algorithms"].items():
        reduc_str = f"{m['energy_reduction_pct']:+.1f}%" if m["energy_reduction_pct"] != 0.0 else "Baseline"
        print(
            fmt.format(
                algo_name,
                f"{m['total_energy_kwh']:.4f}",
                reduc_str,
                f"{m['sla_violation_count']}",
                f"{m['sla_violation_magnitude']:.2f}",
                f"{m['active_hosts_mean']:.1f}",
                f"{m['migration_count']}",
                f"{m['transition_count']}",
                f"{m['mean_execution_time_ms']:.2f}",
                f"{m['scalarized_fitness']:.4f}",
            )
        )

    print("\nGenerated Artifacts:")
    print("  Visualizations in reports/optimization/:")
    for name, p in figures.items():
        print(f"   - {name}: {p}")
    print(f"  Summary JSON: {reports_dir / 'optimization_comparison_summary.json'}")
    print("=" * 80)


if __name__ == "__main__":
    main()
