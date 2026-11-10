"""Unit tests for AllocationManager placement and migration operations."""

import pytest

from simulation.allocation.manager import AllocationManager
from simulation.models.cluster import DataCenterCluster
from simulation.models.vm import VirtualMachine


@pytest.fixture
def cluster_with_manager() -> tuple[DataCenterCluster, AllocationManager]:
    cluster = DataCenterCluster.create(size=2, cpu_capacity=1.0, memory_capacity=1.0)
    manager = AllocationManager(cluster)
    return cluster, manager


@pytest.mark.unit
def test_allocation_success_and_history(
    cluster_with_manager: tuple[DataCenterCluster, AllocationManager],
) -> None:
    """Verify successful allocation and audit history recording."""
    cluster, manager = cluster_with_manager
    h0 = cluster.get_host("host_000")

    vm = VirtualMachine(vm_id="vm1", requested_cpu=0.4, requested_memory=0.4)
    success = manager.allocate_to_host(vm, h0, step_index=1, reason="initial_test")

    assert success is True
    assert manager.successful_allocations == 1
    assert manager.failed_allocations == 0
    assert len(manager.allocation_history) == 1

    rec = manager.allocation_history[0]
    assert rec.vm_id == "vm1"
    assert rec.target_host_id == "host_000"
    assert rec.action == "ALLOCATE"
    assert rec.success is True


@pytest.mark.unit
def test_allocation_failure_on_full_host(
    cluster_with_manager: tuple[DataCenterCluster, AllocationManager],
) -> None:
    """Verify allocation failure recording when host is full."""
    cluster, manager = cluster_with_manager
    h0 = cluster.get_host("host_000")

    vm1 = VirtualMachine(vm_id="vm1", requested_cpu=0.8, requested_memory=0.8)
    manager.allocate_to_host(vm1, h0, step_index=0)

    # Exceeds remaining capacity (0.8 + 0.4 = 1.2 > 1.0)
    vm2 = VirtualMachine(vm_id="vm2", requested_cpu=0.4, requested_memory=0.4)
    success = manager.allocate_to_host(vm2, h0, step_index=1)

    assert success is False
    assert manager.failed_allocations == 1
    assert len(manager.allocation_history) == 2
    assert manager.allocation_history[1].success is False


@pytest.mark.unit
def test_vm_migration_success(
    cluster_with_manager: tuple[DataCenterCluster, AllocationManager],
) -> None:
    """Verify live VM migration between hosts."""
    cluster, manager = cluster_with_manager
    h0 = cluster.get_host("host_000")
    h1 = cluster.get_host("host_001")

    vm = VirtualMachine(vm_id="vm_mig", requested_cpu=0.3, requested_memory=0.3)
    manager.allocate_to_host(vm, h0, step_index=0)
    assert "vm_mig" in h0.allocated_vms

    # Migrate from h0 to h1
    success = manager.migrate_vm("vm_mig", "host_001", step_index=2, reason="consolidation")
    assert success is True
    assert manager.successful_migrations == 1
    assert "vm_mig" not in h0.allocated_vms
    assert "vm_mig" in h1.allocated_vms
    assert vm.assigned_host_id == "host_001"

    # Audit history has 2 records: initial allocation and migration
    assert len(manager.allocation_history) == 2
    mig_rec = manager.allocation_history[1]
    assert mig_rec.action == "MIGRATE"
    assert mig_rec.source_host_id == "host_000"
    assert mig_rec.target_host_id == "host_001"
    assert mig_rec.success is True


@pytest.mark.unit
def test_vm_migration_failure_when_target_full(
    cluster_with_manager: tuple[DataCenterCluster, AllocationManager],
) -> None:
    """Verify migration failure when target host cannot accommodate VM."""
    cluster, manager = cluster_with_manager
    h0 = cluster.get_host("host_000")
    h1 = cluster.get_host("host_001")

    # Place vm1 on h0 (0.6 cpu)
    vm1 = VirtualMachine(vm_id="vm1", requested_cpu=0.6, requested_memory=0.5)
    manager.allocate_to_host(vm1, h0, step_index=0)

    # Fill h1 with vm2 (0.7 cpu)
    vm2 = VirtualMachine(vm_id="vm2", requested_cpu=0.7, requested_memory=0.5)
    manager.allocate_to_host(vm2, h1, step_index=0)

    # Attempt to migrate vm1 to h1 (0.7 + 0.6 = 1.3 > 1.0)
    success = manager.migrate_vm("vm1", "host_001", step_index=1)
    assert success is False
    assert manager.failed_migrations == 1

    # Invariant: vm1 MUST still be safely on h0
    assert "vm1" in h0.allocated_vms
    assert "vm1" not in h1.allocated_vms
