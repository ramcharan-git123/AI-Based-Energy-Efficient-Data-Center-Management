"""Physical Host Server State Model.

Represents a physical server node in the virtual data center, managing VM
allocations, capacity limits, discrete operational states (Active, Low-Power,
Standby, Off), and empirical SPECpower power consumption.
"""

import time
from dataclasses import dataclass, field

from backend.app.core.exceptions import CapacityExceededError
from ml.data.specpower_loader import ServerPowerProfile
from simulation.energy.power_models import (
    HostPowerState,
    calculate_host_power,
    calculate_state_transition_penalty,
)
from simulation.models.vm import VirtualMachine


@dataclass
class HostServer:
    """Physical server host node in the virtual data center."""

    host_id: str
    cpu_capacity: float = 1.0  # Normalized 1.0 or physical core capacity
    memory_capacity: float = 1.0  # Normalized 1.0 or GB RAM capacity
    power_profile: ServerPowerProfile | None = None
    state: HostPowerState = HostPowerState.ACTIVE
    p_idle_watts: float = 80.5
    p_max_watts: float = 220.0
    p_standby_watts: float = 9.5
    p_low_watts: float = 12.0
    cpu_overcommit_ratio: float = 1.0

    # VM mapping: vm_id -> VirtualMachine
    allocated_vms: dict[str, VirtualMachine] = field(default_factory=dict)
    state_transition_history: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        # If a real SPECpower profile is attached, adopt its exact verified idle & peak values
        if self.power_profile is not None:
            self.p_idle_watts = self.power_profile.active_idle_watts
            self.p_max_watts = self.power_profile.load_watts.get(100, self.p_max_watts)

    def can_allocate(self, vm: VirtualMachine) -> bool:
        """Check whether host has sufficient available capacity to place the VM."""
        # Host must not be OFF or in STANDBY to accept allocations without wake-up
        if self.state in (HostPowerState.OFF, HostPowerState.STANDBY):
            return False

        # Never allocate a single VM larger than physical cores or physical memory
        if vm.requested_cpu > self.cpu_capacity + 1e-7:
            return False

        effective_cpu_cap = self.cpu_capacity * max(1.0, self.cpu_overcommit_ratio)
        available_cpu = effective_cpu_cap - self.get_cpu_allocated()
        available_mem = self.memory_capacity - self.get_memory_allocated()

        return (vm.requested_cpu <= available_cpu + 1e-7) and (
            vm.requested_memory <= available_mem + 1e-7
        )

    def allocate_vm(self, vm: VirtualMachine) -> None:
        """Place a virtual machine on this host.

        Raises:
            CapacityExceededError: If CPU or RAM capacity limit is violated.
        """
        if not self.can_allocate(vm):
            raise CapacityExceededError(
                f"Cannot allocate VM '{vm.vm_id}' on host '{self.host_id}': capacity exceeded or host inactive.",
                details={
                    "host_id": self.host_id,
                    "host_state": self.state,
                    "cpu_allocated": self.get_cpu_allocated(),
                    "cpu_requested": vm.requested_cpu,
                    "cpu_capacity": self.cpu_capacity,
                    "memory_allocated": self.get_memory_allocated(),
                    "memory_requested": vm.requested_memory,
                    "memory_capacity": self.memory_capacity,
                },
            )

        vm.assigned_host_id = self.host_id
        self.allocated_vms[vm.vm_id] = vm

    def remove_vm(self, vm_id: str) -> VirtualMachine:
        """Remove and return an allocated virtual machine from this host."""
        if vm_id not in self.allocated_vms:
            raise KeyError(f"VM '{vm_id}' is not allocated on host '{self.host_id}'.")

        vm = self.allocated_vms.pop(vm_id)
        vm.assigned_host_id = None
        return vm

    def get_cpu_allocated(self) -> float:
        """Sum of requested CPU capacity allocated to VMs on this host."""
        return sum(vm.requested_cpu for vm in self.allocated_vms.values())

    def get_memory_allocated(self) -> float:
        """Sum of requested memory capacity allocated to VMs on this host."""
        return sum(vm.requested_memory for vm in self.allocated_vms.values())

    def get_current_cpu_utilization(self) -> float:
        """Aggregate dynamic CPU load relative to physical capacity."""
        if not self.allocated_vms or self.cpu_capacity <= 0:
            return 0.0

        total_demand = sum(vm.effective_cpu_demand for vm in self.allocated_vms.values())
        return total_demand / self.cpu_capacity

    def get_current_memory_utilization(self) -> float:
        """Aggregate dynamic memory load relative to physical capacity."""
        if not self.allocated_vms or self.memory_capacity <= 0:
            return 0.0

        total_demand = sum(vm.effective_memory_demand for vm in self.allocated_vms.values())
        return total_demand / self.memory_capacity

    def is_oversubscribed(self) -> bool:
        """True if dynamic CPU or memory demand exceeds physical host capacity (u > 1.0)."""
        return (self.get_current_cpu_utilization() > 1.0) or (
            self.get_current_memory_utilization() > 1.0
        )

    def calculate_instantaneous_power(self) -> float:
        """Calculate host power draw (Watts) based on state and current load.

        Uses the attached empirical SPECpower curve if available; otherwise
        falls back to the validated SPECpower non-linear model.
        """
        if self.state == HostPowerState.OFF:
            return 0.0
        if self.state == HostPowerState.STANDBY:
            return self.p_standby_watts
        if self.state == HostPowerState.LOW_POWER:
            return self.p_low_watts

        u = self.get_current_cpu_utilization()
        # Cap load input to power curve at 1.0 (oversubscribed CPU saturates host power)
        effective_u = min(1.0, max(0.0, u))

        if self.power_profile is not None:
            return self.power_profile.get_power_at_load(effective_u)

        return calculate_host_power(
            state=self.state,
            cpu_utilization=effective_u,
            p_idle=self.p_idle_watts,
            p_max=self.p_max_watts,
            p_low=self.p_low_watts,
            p_standby=self.p_standby_watts,
        )

    def transition_to(self, target_state: HostPowerState) -> tuple[float, float]:
        """Transition host to a new power state and record latency/energy penalties.

        Returns:
            (latency_seconds, energy_joules)
        """
        if self.state == target_state:
            return 0.0, 0.0

        latency, energy = calculate_state_transition_penalty(
            from_state=self.state,
            to_state=target_state,
            p_idle=self.p_idle_watts,
            p_max=self.p_max_watts,
        )

        transition_record = {
            "timestamp": time.time(),
            "from_state": self.state.value,
            "to_state": target_state.value,
            "latency_seconds": latency,
            "energy_joules": energy,
        }
        self.state_transition_history.append(transition_record)
        self.state = target_state

        return latency, energy
