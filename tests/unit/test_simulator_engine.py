"""Unit tests for DataCenterSimulator execution, energy calculations, and SLA tracking."""

import pytest

from simulation.core import DataCenterSimulator
from simulation.energy.power_models import HostPowerState
from simulation.models.cluster import DataCenterCluster
from simulation.models.vm import VirtualMachine


@pytest.mark.unit
def test_exact_energy_calculation_kwh_formula() -> None:
    """Verify that Energy (kWh) = Power (W) * Time (hours) / 1000 strictly holds."""
    # Test Case 1: Exactly 1,000 Watts for 3,600 seconds (1.0 hour) -> exactly 1.0 kWh
    sim_1h = DataCenterSimulator(
        cluster_size=1,
        time_step_seconds=3600,  # 1 hour
    )
    h0 = sim_1h.cluster.get_host("host_000")
    h0.p_idle_watts = 1000.0
    h0.p_max_watts = 1000.0

    step_m1 = sim_1h.step()
    assert step_m1.instantaneous_power_watts == pytest.approx(1000.0)
    # Energy = 1000 W * 1.0 h / 1000 = 1.0 kWh
    assert step_m1.step_energy_kwh == pytest.approx(1.0)
    assert sim_1h.cumulative_energy_kwh == pytest.approx(1.0)

    # Test Case 2: Exactly 1,200 Watts for 300 seconds (5 minutes = 1/12 hour)
    # Energy = 1200 W * (300 / 3600) h / 1000 = 1200 * 0.083333 / 1000 = 0.1 kWh
    sim_5m = DataCenterSimulator(
        cluster_size=1,
        time_step_seconds=300,
    )
    h0_5m = sim_5m.cluster.get_host("host_000")
    h0_5m.p_idle_watts = 1200.0
    h0_5m.p_max_watts = 1200.0

    step_m2 = sim_5m.step()
    assert step_m2.instantaneous_power_watts == pytest.approx(1200.0)
    assert step_m2.step_energy_kwh == pytest.approx(0.1)
    assert sim_5m.cumulative_energy_kwh == pytest.approx(0.1)


@pytest.mark.unit
def test_sla_violation_tracking() -> None:
    """Verify detection of host oversubscription and calculation of violation magnitude."""
    sim = DataCenterSimulator(cluster_size=1)

    # Allocate VM with 140% dynamic load (0.4 oversubscription)
    vm = VirtualMachine(
        vm_id="vm_hotspot",
        requested_cpu=1.0,
        requested_memory=0.5,
        current_cpu_utilization=1.4,
    )
    sim.allocate_vm(vm, target_host_id="host_000")

    m = sim.step()
    assert m.oversubscribed_hosts == 1
    # Magnitude: 1.4 - 1.0 = 0.4
    assert m.sla_violation_magnitude == pytest.approx(0.4)


@pytest.mark.unit
def test_host_state_transition_and_energy_accumulation() -> None:
    """Verify transition to STANDBY reduces instantaneous power and records overhead."""
    sim = DataCenterSimulator(cluster_size=2, time_step_seconds=300)
    h0 = sim.cluster.get_host("host_000")
    h1 = sim.cluster.get_host("host_001")
    h0.p_idle_watts = 100.0
    h1.p_idle_watts = 100.0
    h1.p_standby_watts = 10.0

    # Step 0: Both active idle -> 100 + 100 = 200 W
    m0 = sim.step()
    assert m0.instantaneous_power_watts == pytest.approx(200.0)

    # Transition h1 to STANDBY
    # Latency: 5s, Energy: 5s * 100W = 500 Joules = 500 / 3,600,000 kWh = 0.00013888 kWh
    lat, energy_kwh = sim.transition_host("host_001", HostPowerState.STANDBY)
    assert lat == pytest.approx(5.0)
    assert energy_kwh == pytest.approx(500.0 / 3600000.0)
    assert sim.total_transitions_count == 1

    # Step 1: h0 (100W) + h1 standby (10W) -> 110 W
    m1 = sim.step()
    assert m1.instantaneous_power_watts == pytest.approx(110.0)
    assert m1.standby_hosts == 1
    assert m1.active_hosts == 1


@pytest.mark.unit
def test_simulation_reproducibility() -> None:
    """Verify deterministic execution with identical cluster configuration and seed."""

    def run_sim(seed: int) -> float:
        cluster = DataCenterCluster.create(size=5)
        sim = DataCenterSimulator(cluster=cluster, random_seed=seed)
        for i in range(10):
            vm = VirtualMachine(vm_id=f"vm_{i}", requested_cpu=0.2, requested_memory=0.1)
            sim.allocate_vm(vm)
            sim.step()
        return sim.cumulative_energy_kwh

    energy1 = run_sim(seed=42)
    energy2 = run_sim(seed=42)
    assert energy1 == pytest.approx(energy2)
