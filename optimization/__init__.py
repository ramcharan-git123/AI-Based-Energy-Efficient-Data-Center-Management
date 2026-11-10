"""Energy-Aware Multi-Objective Optimization Engine Package.

Exports models, metrics, multi-objective evaluator, baseline algorithms,
proposed predictive optimizer, and benchmarking harness.
"""

from optimization.algorithms import (
    BaseOptimizer,
    BFDOptimizer,
    FFDOptimizer,
    PredictiveEnergyAwareOptimizer,
    StaticAllocationOptimizer,
    ThresholdConsolidationOptimizer,
)
from optimization.benchmark import OptimizationBenchmarkHarness
from optimization.models import (
    HostTransitionAction,
    MigrationAction,
    MultiObjectiveWeights,
    OptimizationMetrics,
    OptimizationPlan,
)
from optimization.multi_objective import MultiObjectiveEvaluator, NormalizationReferences
from optimization.visualization import generate_optimization_figures

__all__ = [
    "BaseOptimizer",
    "StaticAllocationOptimizer",
    "FFDOptimizer",
    "BFDOptimizer",
    "ThresholdConsolidationOptimizer",
    "PredictiveEnergyAwareOptimizer",
    "MigrationAction",
    "HostTransitionAction",
    "OptimizationPlan",
    "MultiObjectiveWeights",
    "OptimizationMetrics",
    "MultiObjectiveEvaluator",
    "NormalizationReferences",
    "OptimizationBenchmarkHarness",
    "generate_optimization_figures",
]
