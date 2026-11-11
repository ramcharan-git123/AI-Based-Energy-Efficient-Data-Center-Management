"""Core Virtual Data Center Simulation Engine.

Coordinates discrete-step simulation of host operational states, workload execution,
power calculations, cumulative energy accounting (kWh), and SLA violation tracking.

Strictly adheres to the energy formula:
    Energy (kWh) = Power (Watts) * Time (Hours) / 1000
"""

from dataclasses import dataclass

import pandas as pd

from backend.app.core.exceptions import HostStateTransitionError
from ml.data.specpower_loader import ServerPowerProfile
from simulation.allocation.manager import AllocationManager
from simulation.energy.power_models import HostPowerState
from simulation.models.cluster import DataCenterCluster
from simulation.models.vm import VirtualMachine


@dataclass
class StepMetrics:
    """Telemetry metrics recorded at each discrete simulation step."""

    step_index: int
    sim_time_seconds: int
    active_hosts: int
    standby_hosts: int
    low_power_hosts: int
    off_hosts: int
    total_vms: int
    mean_cpu_utilization: float
    mean_memory_utilization: float
    instantaneous_power_watts: float
    step_energy_kwh: float
    cumulative_energy_kwh: float
    oversubscribed_hosts: int
    sla_violation_magnitude: float
    successful_allocations: int
    failed_allocations: int
    successful_migrations: int
    transition_count: int
    transition_energy_kwh: float


class DataCenterSimulator:
    """Deterministic discrete-time virtual data center simulator."""

    def __init__(
        self,
        cluster: DataCenterCluster | None = None,
        cluster_size: int = 50,
        time_step_seconds: int = 300,  # 5-minute default
        power_profile: ServerPowerProfile | None = None,
        initial_state: HostPowerState = HostPowerState.ACTIVE,
        migration_energy_kwh: float = 0.0005,  # ~1.8 kJ (180W over 10s transfer)
        random_seed: int = 42,
    ) -> None:
        self.random_seed = random_seed
        self.time_step_seconds = time_step_seconds
        self.time_step_hours = time_step_seconds / 3600.0
        self.migration_energy_kwh = migration_energy_kwh

        self.cluster = cluster or DataCenterCluster.create(
            size=cluster_size,
            power_profile=power_profile,
            initial_state=initial_state,
        )
        self.allocation_manager = AllocationManager(self.cluster)

        self.current_step: int = 0
        self.current_time_seconds: int = 0
        self.cumulative_energy_kwh: float = 0.0
        self.cumulative_transition_energy_kwh: float = 0.0
        self.cumulative_migration_energy_kwh: float = 0.0
        self.total_transitions_count: int = 0

        self.history: list[StepMetrics] = []

    def allocate_vm(
        self,
        vm: VirtualMachine,
        target_host_id: str | None = None,
        reason: str = "placement",
    ) -> bool:
        """Place a VM on a host.

        If target_host_id is None, uses first active host with sufficient capacity.
        """
        if target_host_id:
            target = self.cluster.get_host(target_host_id)
            return self.allocation_manager.allocate_to_host(
                vm, target, step_index=self.current_step, reason=reason
            )

        # Default first-fit search among active hosts
        for host in self.cluster.hosts.values():
            if host.can_allocate(vm):
                return self.allocation_manager.allocate_to_host(
                    vm, host, step_index=self.current_step, reason=reason
                )

        # All hosts full or unavailable
        self.allocation_manager.failed_allocations += 1
        return False

    def migrate_vm(
        self,
        vm_id: str,
        target_host_id: str,
        reason: str = "consolidation",
    ) -> bool:
        """Migrate an allocated VM to a different host and account for migration energy."""
        # Check if VM is already on target host (avoid charging no-op migration)
        target_host = self.cluster.hosts.get(target_host_id)
        if target_host and vm_id in target_host.allocated_vms:
            return False

        success = self.allocation_manager.migrate_vm(
            vm_id, target_host_id, step_index=self.current_step, reason=reason
        )
        if success:
            self.cumulative_migration_energy_kwh += self.migration_energy_kwh
            self.cumulative_energy_kwh += self.migration_energy_kwh
        return success

    def transition_host(
        self,
        host_id: str,
        target_state: HostPowerState,
    ) -> tuple[float, float]:
        """Transition host power state and record transition overhead."""
        host = self.cluster.get_host(host_id)
        prev_state = host.state

        if target_state == HostPowerState.OFF and host.allocated_vms:
            raise HostStateTransitionError(
                f"Cannot switch OFF host '{host_id}' while {len(host.allocated_vms)} VMs remain hosted.",
                details={"host_id": host_id, "vm_count": len(host.allocated_vms)},
            )

        latency, energy_joules = host.transition_to(target_state)
        if target_state != prev_state:
            self.total_transitions_count += 1

        if energy_joules > 0.0:
            # 1 kWh = 3,600,000 Joules
            trans_kwh = energy_joules / 3600000.0
            self.cumulative_transition_energy_kwh += trans_kwh
            self.cumulative_energy_kwh += trans_kwh
            return latency, trans_kwh

        return latency, 0.0

    def update_vm_loads(self, vm_load_updates: dict[str, float]) -> None:
        """Update dynamic CPU utilization for active VMs.

        Args:
            vm_load_updates: dict mapping vm_id -> utilization in [0.0, 1.0].
        """
        for host in self.cluster.hosts.values():
            for vm_id, vm in host.allocated_vms.items():
                if vm_id in vm_load_updates:
                    vm.current_cpu_utilization = max(0.0, vm_load_updates[vm_id])

    def step(
        self,
        vm_load_updates: dict[str, float] | None = None,
    ) -> StepMetrics:
        """Advance the simulation by one discrete time step.

        1. Updates dynamic VM workload loads.
        2. Computes total instantaneous power (Watts).
        3. Accumulates energy: Energy (kWh) = Power (W) * Time (hours) / 1000.
        4. Evaluates capacity oversubscriptions and SLA violations.
        5. Logs metrics to step history.
        """
        if vm_load_updates:
            self.update_vm_loads(vm_load_updates)

        # 1. Instantaneous Power
        power_w = self.cluster.total_power_watts()

        # 2. Strict Energy Calculation in kWh
        # Energy (kWh) = Power (W) * Time (hours) / 1000
        step_kwh = (power_w * self.time_step_hours) / 1000.0
        self.cumulative_energy_kwh += step_kwh

        # 3. SLA Violations (hosts exceeding 100% CPU or memory capacity)
        oversubscribed = self.cluster.get_oversubscribed_hosts()
        sla_violation_count = len(oversubscribed)
        sla_violation_mag = sum(
            max(0.0, h.get_current_cpu_utilization() - 1.0)
            + max(0.0, h.get_current_memory_utilization() - 1.0)
            for h in oversubscribed
        )

        metrics = StepMetrics(
            step_index=self.current_step,
            sim_time_seconds=self.current_time_seconds,
            active_hosts=self.cluster.active_hosts_count,
            standby_hosts=self.cluster.standby_hosts_count,
            low_power_hosts=self.cluster.low_power_hosts_count,
            off_hosts=self.cluster.off_hosts_count,
            total_vms=self.cluster.total_vms_count,
            mean_cpu_utilization=self.cluster.mean_cpu_utilization(),
            mean_memory_utilization=self.cluster.mean_memory_utilization(),
            instantaneous_power_watts=round(power_w, 2),
            step_energy_kwh=round(step_kwh, 6),
            cumulative_energy_kwh=round(self.cumulative_energy_kwh, 6),
            oversubscribed_hosts=sla_violation_count,
            sla_violation_magnitude=round(sla_violation_mag, 4),
            successful_allocations=self.allocation_manager.successful_allocations,
            failed_allocations=self.allocation_manager.failed_allocations,
            successful_migrations=self.allocation_manager.successful_migrations,
            transition_count=self.total_transitions_count,
            transition_energy_kwh=round(self.cumulative_transition_energy_kwh, 6),
        )

        self.history.append(metrics)
        self.current_step += 1
        self.current_time_seconds += self.time_step_seconds

        return metrics

    def get_metrics_dataframe(self) -> pd.DataFrame:
        """Return history as an analytical DataFrame."""
        return pd.DataFrame([m.__dict__ for m in self.history])

    def get_summary(self) -> dict:
        """Return end-of-run simulation summary KPIs."""
        df = self.get_metrics_dataframe()
        if df.empty:
            return {"status": "NO_STEPS_EXECUTED"}

        return {
            "total_steps": len(df),
            "simulated_duration_hours": round(len(df) * self.time_step_hours, 2),
            "total_energy_kwh": round(self.cumulative_energy_kwh, 4),
            "transition_energy_kwh": round(self.cumulative_transition_energy_kwh, 4),
            "migration_energy_kwh": round(self.cumulative_migration_energy_kwh, 4),
            "mean_power_watts": round(float(df["instantaneous_power_watts"].mean()), 2),
            "peak_power_watts": round(float(df["instantaneous_power_watts"].max()), 2),
            "mean_cpu_utilization": round(float(df["mean_cpu_utilization"].mean()), 4),
            "total_sla_violations": int(df["oversubscribed_hosts"].sum()),
            "total_sla_violation_magnitude": round(float(df["sla_violation_magnitude"].sum()), 4),
            "total_successful_allocations": self.allocation_manager.successful_allocations,
            "total_failed_allocations": self.allocation_manager.failed_allocations,
            "total_successful_migrations": self.allocation_manager.successful_migrations,
            "total_state_transitions": self.total_transitions_count,
        }
