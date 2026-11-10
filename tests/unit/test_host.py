"""Unit tests for physical HostServer model, states, and capacity invariants."""

import pytest

from backend.app.core.exceptions import CapacityExceededError
from ml.data.specpower_loader import ServerPowerProfile
from simulation.energy.power_models import HostPowerState
from simulation.models.host import HostServer
from simulation.models.vm import VirtualMachine


@pytest.fixture
def sample_specpower_profile() -> ServerPowerProfile:
    return ServerPowerProfile(
        vendor="TestDell",
        system_name="PowerEdge R640 Test",
        benchmark_result="10000",
        processor_name="Xeon Platinum",
        processor_mhz=2500.0,
        total_cores=48,
        total_chips=2,
        threads_per_core=2,
        active_idle_watts=80.0,
        load_watts={
            10: 95.0,
            20: 110.0,
            30: 125.0,
            40: 140.0,
            50: 155.0,
            60: 170.0,
            70: 185.0,
            80: 200.0,
            90: 215.0,
            100: 230.0,
        },
        ssj_ops={},
    )


@pytest.mark.unit
def test_host_initialization_with_power_profile(
    sample_specpower_profile: ServerPowerProfile,
) -> None:
    """Verify that host adopts SPECpower profile idle and max power values."""
    host = HostServer(host_id="h01", power_profile=sample_specpower_profile)
    assert host.p_idle_watts == 80.0
    assert host.p_max_watts == 230.0
    assert host.state == HostPowerState.ACTIVE
    assert len(host.allocated_vms) == 0


@pytest.mark.unit
def test_host_allocation_and_capacity_limit() -> None:
    """Verify VM allocation and capacity exceeded invariant."""
    host = HostServer(host_id="h01", cpu_capacity=1.0, memory_capacity=1.0)

    vm1 = VirtualMachine(vm_id="vm1", requested_cpu=0.6, requested_memory=0.5)
    assert host.can_allocate(vm1) is True
    host.allocate_vm(vm1)
    assert host.get_cpu_allocated() == pytest.approx(0.6)
    assert host.get_memory_allocated() == pytest.approx(0.5)

    # Second VM that exceeds remaining CPU (0.6 + 0.5 = 1.1 > 1.0)
    vm2 = VirtualMachine(vm_id="vm2", requested_cpu=0.5, requested_memory=0.2)
    assert host.can_allocate(vm2) is False
    with pytest.raises(CapacityExceededError):
        host.allocate_vm(vm2)

    # Allocation state must remain untouched after failed attempt
    assert len(host.allocated_vms) == 1
    assert host.get_cpu_allocated() == pytest.approx(0.6)


@pytest.mark.unit
def test_host_removal() -> None:
    """Verify VM deallocation."""
    host = HostServer(host_id="h01", cpu_capacity=1.0, memory_capacity=1.0)
    vm = VirtualMachine(vm_id="vm_rem", requested_cpu=0.3, requested_memory=0.3)
    host.allocate_vm(vm)
    assert len(host.allocated_vms) == 1

    removed = host.remove_vm("vm_rem")
    assert removed.vm_id == "vm_rem"
    assert removed.assigned_host_id is None
    assert len(host.allocated_vms) == 0
    assert host.get_cpu_allocated() == 0.0

    with pytest.raises(KeyError):
        host.remove_vm("non_existent_vm")


@pytest.mark.unit
def test_host_power_calculation_across_states(
    sample_specpower_profile: ServerPowerProfile,
) -> None:
    """Verify host power draws across operating states."""
    host = HostServer(
        host_id="h01",
        power_profile=sample_specpower_profile,
        p_standby_watts=9.5,
        p_low_watts=12.0,
    )

    # Active with 0 VMs -> Active Idle
    assert host.calculate_instantaneous_power() == pytest.approx(80.0)

    # Active with 50% load -> SPECpower 50% target load (155W)
    vm = VirtualMachine(
        vm_id="vm_half",
        requested_cpu=1.0,
        requested_memory=0.5,
        current_cpu_utilization=0.5,
    )
    host.allocate_vm(vm)
    assert host.get_current_cpu_utilization() == pytest.approx(0.5)
    assert host.calculate_instantaneous_power() == pytest.approx(155.0)

    # Standby state
    host.state = HostPowerState.STANDBY
    assert host.calculate_instantaneous_power() == pytest.approx(9.5)

    # Low-Power state
    host.state = HostPowerState.LOW_POWER
    assert host.calculate_instantaneous_power() == pytest.approx(12.0)

    # Off state
    host.state = HostPowerState.OFF
    assert host.calculate_instantaneous_power() == 0.0


@pytest.mark.unit
def test_host_state_transition_penalties() -> None:
    """Verify transition latencies, energy accounting, and history logging."""
    host = HostServer(host_id="h01", p_idle_watts=80.0, p_max_watts=200.0)
    assert host.state == HostPowerState.ACTIVE

    # Active -> Standby: 5s, 5 * 80 = 400 J
    lat, energy = host.transition_to(HostPowerState.STANDBY)
    assert host.state == HostPowerState.STANDBY
    assert lat == pytest.approx(5.0)
    assert energy == pytest.approx(400.0)

    # Standby -> Active: 60s, 60 * 200 = 12,000 J
    lat, energy = host.transition_to(HostPowerState.ACTIVE)
    assert host.state == HostPowerState.ACTIVE
    assert lat == pytest.approx(60.0)
    assert energy == pytest.approx(12000.0)

    # History audit
    assert len(host.state_transition_history) == 2
    assert host.state_transition_history[0]["from_state"] == "ACTIVE"
    assert host.state_transition_history[0]["to_state"] == "STANDBY"
