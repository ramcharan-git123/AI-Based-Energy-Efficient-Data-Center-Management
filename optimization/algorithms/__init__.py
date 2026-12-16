"""Optimization Algorithms Package.

Exports baseline and proposed resource allocation algorithms:
- StaticAllocationOptimizer: Static allocation baseline (no consolidation).
- FFDOptimizer: First Fit Decreasing bin-packing consolidation.
- BFDOptimizer: Best Fit Decreasing bin-packing consolidation.
- ThresholdConsolidationOptimizer: Classical two-threshold heuristic.
- PredictiveEnergyAwareOptimizer: Proposed uncertainty-aware multi-objective optimizer.
"""

from optimization.algorithms.adaptive_threshold import (
    IQRMMTOptimizer,
    LRMMTOptimizer,
    MADMMTOptimizer,
)
from optimization.algorithms.base import BaseOptimizer
from optimization.algorithms.bfd import BFDOptimizer
from optimization.algorithms.ffd import FFDOptimizer
from optimization.algorithms.predictive import PredictiveEnergyAwareOptimizer
from optimization.algorithms.static import StaticAllocationOptimizer
from optimization.algorithms.threshold import ThresholdConsolidationOptimizer

__all__ = [
    "BaseOptimizer",
    "StaticAllocationOptimizer",
    "FFDOptimizer",
    "BFDOptimizer",
    "ThresholdConsolidationOptimizer",
    "IQRMMTOptimizer",
    "MADMMTOptimizer",
    "LRMMTOptimizer",
    "PredictiveEnergyAwareOptimizer",
]
