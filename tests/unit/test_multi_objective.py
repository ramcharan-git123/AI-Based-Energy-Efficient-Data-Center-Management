"""Unit Tests for Multi-Objective Evaluation and Constraint Enforcement."""

import pytest

from optimization.models import MultiObjectiveWeights
from optimization.multi_objective import MultiObjectiveEvaluator, NormalizationReferences
from simulation.energy.power_models import HostPowerState
from simulation.models.host import HostServer
from simulation.models.vm import VirtualMachine


def test_scalarized_fitness_calculation() -> None:
    weights = MultiObjectiveWeights(
        w_energy=0.40,
        w_sla=0.30,
        w_migrations=0.10,
        w_transitions=0.10,
        w_active_hosts=0.10,
    )
    refs = NormalizationReferences(
        e_ref_kwh=10.0,
        sla_ref_magnitude=1.0,
        migrations_ref=50.0,
        transitions_ref=20.0,
    )
    evaluator = MultiObjectiveEvaluator(weights=weights, references=refs)

    # Perfect scenario: 5.0 kWh (norm 0.5), 0 SLA (0.0), 10 mig (norm 0.2), 4 trans (norm 0.2), 10/20 hosts (norm 0.5)
    # Expected: 0.40*0.5 + 0.30*0.0 + 0.10*0.2 + 0.10*0.2 + 0.10*0.5
    # = 0.20 + 0.0 + 0.02 + 0.02 + 0.05 = 0.29
    score = evaluator.calculate_scalarized_fitness(
        total_energy_kwh=5.0,
        sla_violation_magnitude=0.0,
        migration_count=10,
        transition_count=4,
        active_hosts=10,
        total_hosts=20,
    )
    assert score == pytest.approx(0.29, abs=1e-4)


def test_capacity_constraints_active_host() -> None:
    host = HostServer(host_id="host_01", cpu_capacity=1.0, memory_capacity=1.0)
    vm1 = VirtualMachine(vm_id="vm_01", requested_cpu=0.6, requested_memory=0.5)
    host.allocate_vm(vm1)

    evaluator = MultiObjectiveEvaluator()

    # Candidate that fits: 0.3 CPU, 0.4 RAM (total 0.9 CPU, 0.9 RAM <= 1.0)
    vm_fits = VirtualMachine(vm_id="vm_fits", requested_cpu=0.3, requested_memory=0.4)
    assert evaluator.verify_capacity_constraints(host, vm_fits) is True

    # Candidate that exceeds CPU: 0.5 CPU (total 1.1 CPU > 1.0)
    vm_too_large_cpu = VirtualMachine(vm_id="vm_large_cpu", requested_cpu=0.5, requested_memory=0.2)
    assert evaluator.verify_capacity_constraints(host, vm_too_large_cpu) is False

    # Candidate that exceeds RAM: 0.6 RAM (total 1.1 RAM > 1.0)
    vm_too_large_mem = VirtualMachine(vm_id="vm_large_mem", requested_cpu=0.2, requested_memory=0.6)
    assert evaluator.verify_capacity_constraints(host, vm_too_large_mem) is False


def test_capacity_constraints_inactive_host() -> None:
    standby_host = HostServer(
        host_id="host_standby", cpu_capacity=1.0, memory_capacity=1.0, state=HostPowerState.STANDBY
    )
    vm = VirtualMachine(vm_id="vm_01", requested_cpu=0.2, requested_memory=0.2)
    evaluator = MultiObjectiveEvaluator()

    # Inactive host must reject direct allocation without wake-up
    assert evaluator.verify_capacity_constraints(standby_host, vm) is False


def test_sla_safety_headroom_verification() -> None:
    host = HostServer(host_id="host_01", cpu_capacity=1.0)
    vm1 = VirtualMachine(vm_id="vm_01", requested_cpu=0.5, requested_memory=0.5, current_cpu_utilization=0.6)
    host.allocate_vm(vm1)

    evaluator = MultiObjectiveEvaluator(sla_target_headroom=0.85)

    # Current P90 for vm_01 = 0.5 * 0.6 * 1.25 = 0.375
    p90_map = {"vm_01": 0.375}

    # Case 1: Additional demand of 0.40 -> Projected: 0.375 + 0.40 = 0.775 <= 0.85 (Allowed)
    assert evaluator.verify_predictive_sla_headroom(host, additional_p90_demand=0.40, p90_loads_map=p90_map) is True

    # Case 2: Additional demand of 0.55 -> Projected: 0.375 + 0.55 = 0.925 > 0.85 (Rejected for SLA safety)
    assert evaluator.verify_predictive_sla_headroom(host, additional_p90_demand=0.55, p90_loads_map=p90_map) is False


def test_transition_energy_kwh_calculation() -> None:
    evaluator = MultiObjectiveEvaluator()
    # Transition from ACTIVE to STANDBY: 5s latency at 100W = 500 Joules
    # 500 J / 3,600,000 = 0.00013888 kWh
    kwh = evaluator.calculate_transition_energy_kwh(
        from_state=HostPowerState.ACTIVE,
        to_state=HostPowerState.STANDBY,
        p_idle=100.0,
        p_max=200.0,
    )
    assert kwh == pytest.approx(500.0 / 3600000.0, rel=1e-4)
