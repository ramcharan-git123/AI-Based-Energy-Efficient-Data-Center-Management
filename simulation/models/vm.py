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
    current_cpu_utilization: float = 0.0  # Dynamic load u in [0.0, 1.0+] relative to requested
    current_memory_utilization: float = 0.0
    assigned_host_id: str | None = None
    priority: int = 0
    tenant_id: int | str = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    has_cpu_telemetry: bool = False
    has_memory_telemetry: bool = False

    def set_cpu_utilization(self, utilization: float) -> None:
        """Record an explicit CPU utilization reading (allowing true 0.0 idle telemetry)."""
        self.current_cpu_utilization = max(0.0, float(utilization))
        self.has_cpu_telemetry = True

    def set_memory_utilization(self, utilization: float) -> None:
        """Record an explicit memory utilization reading (allowing true 0.0 idle telemetry)."""
        self.current_memory_utilization = max(0.0, float(utilization))
        self.has_memory_telemetry = True

    @property
    def effective_cpu_demand(self) -> float:
        """Absolute or scaled CPU demand placed on the physical host.

        When telemetry has been explicitly updated (or current_cpu_utilization > 0.0),
        returns requested_cpu * current_cpu_utilization. When no telemetry has been
        observed yet (default uninitialized VM), falls back to requested_cpu.
        """
        if self.has_cpu_telemetry or self.current_cpu_utilization > 0.0:
            return self.requested_cpu * self.current_cpu_utilization
        return self.requested_cpu

    @property
    def effective_memory_demand(self) -> float:
        """Memory load placed on the physical host."""
        if self.has_memory_telemetry or self.current_memory_utilization > 0.0:
            return self.requested_memory * self.current_memory_utilization
        return self.requested_memory
