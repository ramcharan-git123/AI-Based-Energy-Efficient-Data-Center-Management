"""Data Center Cluster Model.

Manages the topology of physical host servers, aggregating cluster-wide
power draw, utilization, and state distribution.
"""

from dataclasses import dataclass, field

from backend.app.core.exceptions import InvariantViolationError
from ml.data.specpower_loader import ServerPowerProfile
from simulation.energy.power_models import HostPowerState
from simulation.models.host import HostServer


@dataclass
class DataCenterCluster:
    """Cluster of physical host servers in the virtual data center."""

    hosts: dict[str, HostServer] = field(default_factory=dict)
    cluster_id: str = "cluster_default"

    @classmethod
    def create(
        cls,
        size: int = 50,
        cpu_capacity: float = 1.0,
        memory_capacity: float = 1.0,
        power_profile: ServerPowerProfile | None = None,
        initial_state: HostPowerState = HostPowerState.ACTIVE,
        cpu_overcommit_ratio: float = 1.0,
    ) -> "DataCenterCluster":
        """Factory method to construct a cluster with uniform or customized host specs."""
        cluster = cls()
        for idx in range(size):
            h_id = f"host_{idx:03d}"
            host = HostServer(
                host_id=h_id,
                cpu_capacity=cpu_capacity,
                memory_capacity=memory_capacity,
                power_profile=power_profile,
                state=initial_state,
                cpu_overcommit_ratio=cpu_overcommit_ratio,
            )
            cluster.hosts[h_id] = host
        return cluster

    def get_host(self, host_id: str) -> HostServer:
        """Retrieve host by ID."""
        if host_id not in self.hosts:
            raise KeyError(f"Host '{host_id}' not found in cluster '{self.cluster_id}'.")
        return self.hosts[host_id]

    @property
    def total_hosts(self) -> int:
        return len(self.hosts)

    @property
    def active_hosts_count(self) -> int:
        return sum(1 for h in self.hosts.values() if h.state == HostPowerState.ACTIVE)

    @property
    def starting_hosts_count(self) -> int:
        return sum(1 for h in self.hosts.values() if h.state == HostPowerState.STARTING)

    @property
    def standby_hosts_count(self) -> int:
        return sum(1 for h in self.hosts.values() if h.state == HostPowerState.STANDBY)

    @property
    def low_power_hosts_count(self) -> int:
        return sum(1 for h in self.hosts.values() if h.state == HostPowerState.LOW_POWER)

    @property
    def off_hosts_count(self) -> int:
        return sum(1 for h in self.hosts.values() if h.state == HostPowerState.OFF)

    @property
    def total_vms_count(self) -> int:
        return sum(len(h.allocated_vms) for h in self.hosts.values())

    def get_all_vm_ids(self) -> set[str]:
        """Return the set of all VM IDs currently hosted in the cluster."""
        return {vm_id for h in self.hosts.values() for vm_id in h.allocated_vms}

    def total_power_watts(self) -> float:
        """Calculate total instantaneous power draw across all hosts."""
        return sum(h.calculate_instantaneous_power() for h in self.hosts.values())

    def mean_cpu_utilization(self) -> float:
        """Mean CPU utilization across all active hosts."""
        active = [h for h in self.hosts.values() if h.state == HostPowerState.ACTIVE]
        if not active:
            return 0.0
        return sum(h.get_current_cpu_utilization() for h in active) / len(active)

    def mean_memory_utilization(self) -> float:
        """Mean memory utilization across all active hosts."""
        active = [h for h in self.hosts.values() if h.state == HostPowerState.ACTIVE]
        if not active:
            return 0.0
        return sum(h.get_current_memory_utilization() for h in active) / len(active)

    def get_cpu_oversubscribed_hosts(self) -> list[HostServer]:
        """Return list of hosts currently exceeding 100% physical CPU capacity."""
        return [h for h in self.hosts.values() if h.is_cpu_oversubscribed()]

    def get_memory_oversubscribed_hosts(self) -> list[HostServer]:
        """Return list of hosts currently exceeding 100% physical memory capacity."""
        return [h for h in self.hosts.values() if h.is_memory_oversubscribed()]

    def get_oversubscribed_hosts(self) -> list[HostServer]:
        """Return list of hosts currently exceeding 100% physical CPU or memory capacity."""
        return [h for h in self.hosts.values() if h.is_oversubscribed()]

    def verify_vm_conservation(
        self,
        expected_vm_ids: set[str] | None = None,
        expected_total_cpu_requested: float | None = None,
        expected_total_memory_requested: float | None = None,
    ) -> None:
        """Assert strict VM conservation and physical placement invariants across the cluster."""
        seen_vms: dict[str, str] = {}
        total_cpu_req = 0.0
        total_mem_req = 0.0

        for h in self.hosts.values():
            if h.state != HostPowerState.ACTIVE and h.allocated_vms:
                raise InvariantViolationError(
                    f"VM conservation violated: host '{h.host_id}' is in state {h.state.value} "
                    f"with {len(h.allocated_vms)} stranded VMs."
                )

            cpu_alloc = h.get_cpu_allocated()
            mem_alloc = h.get_memory_allocated()
            max_cpu_alloc = h.cpu_capacity * max(1.0, h.cpu_overcommit_ratio)
            if cpu_alloc > max_cpu_alloc + 1e-6:
                raise InvariantViolationError(
                    f"CPU allocation limit violated on host '{h.host_id}': "
                    f"{cpu_alloc:.4f} > {max_cpu_alloc:.4f}."
                )
            if mem_alloc > h.memory_capacity + 1e-6:
                raise InvariantViolationError(
                    f"RAM allocation limit violated on host '{h.host_id}': "
                    f"{mem_alloc:.4f} > {h.memory_capacity:.4f}."
                )

            for vm_id, vm in h.allocated_vms.items():
                if vm_id in seen_vms:
                    raise InvariantViolationError(
                        f"Duplicate VM '{vm_id}' found on hosts '{seen_vms[vm_id]}' and '{h.host_id}'."
                    )
                if vm.assigned_host_id != h.host_id:
                    raise InvariantViolationError(
                        f"VM '{vm_id}' assigned_host_id='{vm.assigned_host_id}' mismatches host '{h.host_id}'."
                    )
                seen_vms[vm_id] = h.host_id
                total_cpu_req += vm.requested_cpu
                total_mem_req += vm.requested_memory

        if expected_vm_ids is not None and set(seen_vms.keys()) != expected_vm_ids:
            missing = expected_vm_ids - set(seen_vms.keys())
            extra = set(seen_vms.keys()) - expected_vm_ids
            raise InvariantViolationError(
                f"VM identity conservation violated: missing={sorted(missing)}, extra={sorted(extra)}."
            )
        if expected_total_cpu_requested is not None and abs(total_cpu_req - expected_total_cpu_requested) > 1e-5:
            raise InvariantViolationError(
                f"Total allocated CPU conservation violated: {total_cpu_req:.6f} != {expected_total_cpu_requested:.6f}."
            )
        if expected_total_memory_requested is not None and abs(total_mem_req - expected_total_memory_requested) > 1e-5:
            raise InvariantViolationError(
                f"Total allocated RAM conservation violated: {total_mem_req:.6f} != {expected_total_memory_requested:.6f}."
            )
