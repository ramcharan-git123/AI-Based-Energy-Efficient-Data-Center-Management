"""Unit Tests for Optimization Models and Configuration Data Structures."""

import pytest

from optimization.models import (
    HostTransitionAction,
    MigrationAction,
    MultiObjectiveWeights,
    OptimizationMetrics,
    OptimizationPlan,
)
from simulation.energy.power_models import HostPowerState


def test_multi_objective_weights_valid() -> None:
    weights = MultiObjectiveWeights(
        w_energy=0.40,
        w_sla=0.30,
        w_migrations=0.10,
        w_transitions=0.10,
        w_active_hosts=0.10,
    )
    assert weights.w_energy == 0.40
    assert weights.w_sla == 0.30


def test_multi_objective_weights_invalid_sum() -> None:
    with pytest.raises(ValueError, match="must sum to 1.0"):
        MultiObjectiveWeights(
            w_energy=0.50,
            w_sla=0.50,
            w_migrations=0.20,
            w_transitions=0.10,
            w_active_hosts=0.10,
        )


def test_multi_objective_weights_negative() -> None:
    with pytest.raises(ValueError, match="must be non-negative"):
        MultiObjectiveWeights(
            w_energy=-0.10,
            w_sla=0.50,
            w_migrations=0.20,
            w_transitions=0.20,
            w_active_hosts=0.20,
        )


def test_optimization_plan_defaults() -> None:
    plan = OptimizationPlan()
    assert plan.migrations == []
    assert plan.transitions == []
    assert plan.execution_time_ms == 0.0


def test_migration_and_transition_actions() -> None:
    m = MigrationAction(vm_id="vm_01", source_host_id="host_01", target_host_id="host_02")
    assert m.vm_id == "vm_01"
    assert m.reason == "consolidation"

    t = HostTransitionAction(host_id="host_03", target_state=HostPowerState.STANDBY)
    assert t.target_state == HostPowerState.STANDBY
    assert t.reason == "energy_management"


def test_optimization_metrics_instantiation() -> None:
    metrics = OptimizationMetrics(
        algorithm_name="TestAlgo",
        total_energy_kwh=5.5,
        energy_reduction_pct=15.2,
        sla_violation_count=2,
        sla_violation_magnitude=0.12,
        active_hosts_mean=8.5,
        active_hosts_peak=10,
        mean_cpu_utilization=0.65,
        peak_cpu_utilization=0.82,
        migration_count=12,
        transition_count=4,
        mean_execution_time_ms=1.2,
        total_execution_time_ms=36.0,
        scalarized_fitness=0.45,
    )
    assert metrics.algorithm_name == "TestAlgo"
    assert metrics.total_energy_kwh == 5.5
    assert metrics.energy_reduction_pct == 15.2
