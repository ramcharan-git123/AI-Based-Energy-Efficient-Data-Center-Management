"""Virtual Machine (VM) State Model.

Represents an individual virtual machine instance with requested capacity,
dynamic workload demand, and host assignment tracking.
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class VirtualMachine:
    """Virtual Machine instance inside the virtual data center."""

    vm_id: str
    requested_cpu: float  # Normalized CPU ratio in (0.0, 1.0] or core count
    requested_memory: float  # Normalized memory ratio in (0.0, 1.0] or GB RAM
    current_cpu_utilization: float = 0.0  # Dynamic load u in [0.0, 1.0] relative to requested
    current_memory_utilization: float = 0.0
    assigned_host_id: str | None = None
    priority: int = 0
    tenant_id: int | str = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def effective_cpu_demand(self) -> float:
        """Absolute or scaled CPU demand placed on the physical host.

        If requested_cpu is a fraction of host (e.g. 0.05), and current utilization
        is 50% (0.5), host load contributed is 0.05 * 0.5 = 0.025.
        If current_cpu_utilization is 0.0 (idle/unspecified), defaults to requested_cpu.
        """
        if self.current_cpu_utilization > 0.0:
            return self.requested_cpu * self.current_cpu_utilization
        return self.requested_cpu

    @property
    def effective_memory_demand(self) -> float:
        """Memory load placed on the physical host."""
        if self.current_memory_utilization > 0.0:
            return self.requested_memory * self.current_memory_utilization
        return self.requested_memory
