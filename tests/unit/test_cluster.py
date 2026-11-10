"""Unit tests for DataCenterCluster topology model."""

import pytest

from simulation.energy.power_models import HostPowerState
from simulation.models.cluster import DataCenterCluster
from simulation.models.vm import VirtualMachine


@pytest.mark.unit
def test_cluster_creation_and_topology() -> None:
    """Verify cluster creation and initial metrics."""
    cluster = DataCenterCluster.create(size=5, cpu_capacity=1.0, memory_capacity=1.0)
    assert cluster.total_hosts == 5
    assert cluster.active_hosts_count == 5
    assert cluster.standby_hosts_count == 0
    assert cluster.total_vms_count == 0

    h0 = cluster.get_host("host_000")
    assert h0.host_id == "host_000"

    with pytest.raises(KeyError):
        cluster.get_host("non_existent_host")


@pytest.mark.unit
def test_cluster_power_and_utilization() -> None:
    """Verify aggregate cluster power and utilization calculations."""
    cluster = DataCenterCluster.create(size=2, cpu_capacity=1.0, memory_capacity=1.0)
    h0 = cluster.get_host("host_000")
    h1 = cluster.get_host("host_001")

    # Set known power values
    h0.p_idle_watts = 100.0
    h0.p_max_watts = 200.0
    h1.p_idle_watts = 100.0
    h1.p_max_watts = 200.0

    # Idle cluster power: 100 + 100 = 200 W
    assert cluster.total_power_watts() == pytest.approx(200.0)

    # Put h1 to STANDBY (9.5 W)
    h1.transition_to(HostPowerState.STANDBY)
    assert cluster.active_hosts_count == 1
    assert cluster.standby_hosts_count == 1
    assert cluster.total_power_watts() == pytest.approx(109.5)

    # Allocate VM on h0 with 50% load
    vm = VirtualMachine(
        vm_id="vm1",
        requested_cpu=1.0,
        requested_memory=0.5,
        current_cpu_utilization=0.5,
    )
    h0.allocate_vm(vm)
    assert cluster.mean_cpu_utilization() == pytest.approx(0.5)


@pytest.mark.unit
def test_cluster_oversubscription_detection() -> None:
    """Verify detection of hosts experiencing CPU oversubscription."""
    cluster = DataCenterCluster.create(size=2)
    h0 = cluster.get_host("host_000")

    # VM with 120% CPU load (burst / oversubscription)
    vm_burst = VirtualMachine(
        vm_id="vm_burst",
        requested_cpu=1.0,
        requested_memory=0.5,
        current_cpu_utilization=1.2,
    )
    h0.allocate_vm(vm_burst)

    oversubscribed = cluster.get_oversubscribed_hosts()
    assert len(oversubscribed) == 1
    assert oversubscribed[0].host_id == "host_000"
