"""Data Center Cluster Model.

Manages the topology of physical host servers, aggregating cluster-wide
power draw, utilization, and state distribution.
"""

from dataclasses import dataclass, field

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

    def get_oversubscribed_hosts(self) -> list[HostServer]:
        """Return list of hosts currently exceeding 100% CPU capacity."""
        return [h for h in self.hosts.values() if h.is_oversubscribed()]
