"""VM Allocation and Migration Manager.

Executes placement requests, enforces hard physical capacity constraints,
coordinates live migrations between hosts, and maintains a complete,
auditable allocation history.
"""

import time
from dataclasses import dataclass, field

from backend.app.core.exceptions import CapacityExceededError
from backend.app.core.logging import get_logger
from simulation.models.cluster import DataCenterCluster
from simulation.models.host import HostServer
from simulation.models.vm import VirtualMachine

logger = get_logger("allocation_manager")


@dataclass
class AllocationRecord:
    """Historical audit record for VM placement or migration."""

    step_index: int
    vm_id: str
    action: str  # "ALLOCATE", "DEALLOCATE", "MIGRATE"
    source_host_id: str | None
    target_host_id: str | None
    requested_cpu: float
    requested_memory: float
    success: bool
    reason: str
    timestamp: float = field(default_factory=time.time)


class AllocationManager:
    """Coordinates placement and migration across cluster hosts."""

    def __init__(self, cluster: DataCenterCluster) -> None:
        self.cluster = cluster
        self.allocation_history: list[AllocationRecord] = []
        self.successful_allocations: int = 0
        self.failed_allocations: int = 0
        self.successful_migrations: int = 0
        self.failed_migrations: int = 0

    def allocate_to_host(
        self,
        vm: VirtualMachine,
        target_host: HostServer,
        step_index: int = 0,
        reason: str = "initial_placement",
    ) -> bool:
        """Attempt to allocate a VM to a designated host."""
        if not target_host.can_allocate(vm):
            record = AllocationRecord(
                step_index=step_index,
                vm_id=vm.vm_id,
                action="ALLOCATE",
                source_host_id=None,
                target_host_id=target_host.host_id,
                requested_cpu=vm.requested_cpu,
                requested_memory=vm.requested_memory,
                success=False,
                reason="Capacity exceeded or host inactive",
            )
            self.allocation_history.append(record)
            self.failed_allocations += 1
            return False

        target_host.allocate_vm(vm)
        record = AllocationRecord(
            step_index=step_index,
            vm_id=vm.vm_id,
            action="ALLOCATE",
            source_host_id=None,
            target_host_id=target_host.host_id,
            requested_cpu=vm.requested_cpu,
            requested_memory=vm.requested_memory,
            success=True,
            reason=reason,
        )
        self.allocation_history.append(record)
        self.successful_allocations += 1
        return True

    def deallocate_vm(
        self,
        vm_id: str,
        step_index: int = 0,
        reason: str = "vm_termination",
    ) -> VirtualMachine | None:
        """Find and remove a VM from its currently assigned host."""
        for host in self.cluster.hosts.values():
            if vm_id in host.allocated_vms:
                vm = host.remove_vm(vm_id)
                record = AllocationRecord(
                    step_index=step_index,
                    vm_id=vm_id,
                    action="DEALLOCATE",
                    source_host_id=host.host_id,
                    target_host_id=None,
                    requested_cpu=vm.requested_cpu,
                    requested_memory=vm.requested_memory,
                    success=True,
                    reason=reason,
                )
                self.allocation_history.append(record)
                return vm

        logger.warning("Attempted to deallocate VM '%s', but it was not found on any host.", vm_id)
        return None

    def migrate_vm(
        self,
        vm_id: str,
        target_host_id: str,
        step_index: int = 0,
        reason: str = "consolidation",
    ) -> bool:
        """Migrate a VM from its current host to a designated target host."""
        # 1. Locate source host
        source_host = None
        target_vm = None
        for h in self.cluster.hosts.values():
            if vm_id in h.allocated_vms:
                source_host = h
                target_vm = h.allocated_vms[vm_id]
                break

        if source_host is None or target_vm is None:
            self.failed_migrations += 1
            return False

        if source_host.host_id == target_host_id:
            return True  # Already on target

        target_host = self.cluster.get_host(target_host_id)

        # 2. Check target capacity
        if not target_host.can_allocate(target_vm):
            record = AllocationRecord(
                step_index=step_index,
                vm_id=vm_id,
                action="MIGRATE",
                source_host_id=source_host.host_id,
                target_host_id=target_host_id,
                requested_cpu=target_vm.requested_cpu,
                requested_memory=target_vm.requested_memory,
                success=False,
                reason="Target host capacity exceeded",
            )
            self.allocation_history.append(record)
            self.failed_migrations += 1
            return False

        # 3. Perform atomic transfer
        vm = source_host.remove_vm(vm_id)
        try:
            target_host.allocate_vm(vm)
        except CapacityExceededError:
            # Rollback to source if unexpected failure
            source_host.allocate_vm(vm)
            self.failed_migrations += 1
            return False

        record = AllocationRecord(
            step_index=step_index,
            vm_id=vm_id,
            action="MIGRATE",
            source_host_id=source_host.host_id,
            target_host_id=target_host_id,
            requested_cpu=vm.requested_cpu,
            requested_memory=vm.requested_memory,
            success=True,
            reason=reason,
        )
        self.allocation_history.append(record)
        self.successful_migrations += 1
        return True
