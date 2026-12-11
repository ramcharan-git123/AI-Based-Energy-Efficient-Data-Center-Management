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
from simulation.models.host import INACTIVE_HOST_STATES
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
    starting_hosts: int = 0
    cpu_oversubscribed_hosts: int = 0
    ram_oversubscribed_hosts: int = 0
    cpu_sla_violation_magnitude: float = 0.0
    ram_sla_violation_magnitude: float = 0.0


class DataCenterSimulator:
    """Deterministic discrete-time virtual data center simulator."""

    def __init__(
        self,
        cluster: DataCenterCluster | None = None,
        cluster_size: int = 50,
        time_step_seconds: int = 300,  # 5-minute default
        power_profile: ServerPowerProfile | None = None,
        initial_state: HostPowerState = HostPowerState.ACTIVE,
        migration_energy_kwh: float = 0.0005,  # Configurable assumption (~1.8 kJ/migration)
        startup_latency_sec: float = 60.0,  # Configurable assumption (Wake-on-LAN / boot)
        shutdown_latency_sec: float = 5.0,  # Configurable assumption (suspend / poweroff)
        enforce_startup_latency: bool = True,
        cpu_overcommit_ratio: float = 1.0,
        random_seed: int = 42,
    ) -> None:
        self.random_seed = random_seed
        self.time_step_seconds = time_step_seconds
        self.time_step_hours = time_step_seconds / 3600.0
        self.migration_energy_kwh = migration_energy_kwh
        self.startup_latency_sec = startup_latency_sec
        self.shutdown_latency_sec = shutdown_latency_sec
        self.enforce_startup_latency = enforce_startup_latency

        self.cluster = cluster or DataCenterCluster.create(
            size=cluster_size,
            power_profile=power_profile,
            initial_state=initial_state,
            cpu_overcommit_ratio=cpu_overcommit_ratio,
        )
        self.allocation_manager = AllocationManager(self.cluster)

        self.current_step: int = 0
        self.current_time_seconds: int = 0
        self.cumulative_energy_kwh: float = 0.0
        self.cumulative_running_energy_kwh: float = 0.0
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
        """Transition host power state and record transition overhead without double-counting.

        - Enforces VM conservation: no host with VMs may enter STANDBY, LOW_POWER, or OFF.
        - If waking from STANDBY/OFF with enforce_startup_latency=True, the host enters
          HostPowerState.STARTING and cannot host VMs until startup_latency_sec elapses.
          Boot energy is accrued during step() over the exact startup duration so it is
          never double-counted with steady-state step energy.
        - For immediate transitions (e.g., ACTIVE -> STANDBY/OFF), transition energy is
          charged once and host.step_transition_seconds is deducted from the next step's
          steady-state interval to prevent time/energy double counting.
        """
        host = self.cluster.get_host(host_id)
        prev_state = host.state

        if target_state in INACTIVE_HOST_STATES and host.allocated_vms:
            raise HostStateTransitionError(
                f"Cannot transition host '{host_id}' to {target_state.value} "
                f"while {len(host.allocated_vms)} VMs remain hosted.",
                details={
                    "host_id": host_id,
                    "target_state": target_state.value,
                    "vm_count": len(host.allocated_vms),
                },
            )

        latency, energy_joules = host.transition_to(
            target_state,
            enforce_startup_latency=self.enforce_startup_latency,
            startup_latency_sec=self.startup_latency_sec,
            shutdown_latency_sec=self.shutdown_latency_sec,
        )
        if host.state != prev_state:
            self.total_transitions_count += 1

        trans_kwh = energy_joules / 3600000.0 if energy_joules > 0.0 else 0.0

        if host.state == HostPowerState.STARTING:
            # Startup boot energy will be accounted exactly once as startup_remaining_seconds
            # elapses across subsequent step() calls (zero double-counting).
            return latency, trans_kwh

        if energy_joules > 0.0:
            self.cumulative_transition_energy_kwh += trans_kwh
            self.cumulative_energy_kwh += trans_kwh
            # Deduct transition duration from steady-state time in the upcoming step
            host.step_transition_seconds = min(
                float(self.time_step_seconds),
                host.step_transition_seconds + latency,
            )
            return latency, trans_kwh

        return latency, 0.0

    def verify_vm_conservation(
        self,
        expected_vm_ids: set[str] | None = None,
        expected_total_cpu_requested: float | None = None,
        expected_total_memory_requested: float | None = None,
    ) -> None:
        """Verify cluster-wide VM and allocation conservation invariants."""
        self.cluster.verify_vm_conservation(
            expected_vm_ids=expected_vm_ids,
            expected_total_cpu_requested=expected_total_cpu_requested,
            expected_total_memory_requested=expected_total_memory_requested,
        )

    def update_vm_loads(
        self,
        vm_load_updates: dict[str, float],
        vm_memory_updates: dict[str, float] | None = None,
    ) -> None:
        """Update dynamic CPU (and optional memory) utilization for active VMs.

        Args:
            vm_load_updates: dict mapping vm_id -> CPU utilization in [0.0, 1.0+].
            vm_memory_updates: optional dict mapping vm_id -> memory utilization in [0.0, 1.0+].
        """
        for host in self.cluster.hosts.values():
            for vm_id, vm in host.allocated_vms.items():
                if vm_id in vm_load_updates:
                    vm.set_cpu_utilization(vm_load_updates[vm_id])
                if vm_memory_updates and vm_id in vm_memory_updates:
                    vm.set_memory_utilization(vm_memory_updates[vm_id])

    def step(
        self,
        vm_load_updates: dict[str, float] | None = None,
        vm_memory_updates: dict[str, float] | None = None,
    ) -> StepMetrics:
        """Advance the simulation by one discrete time step.

        1. Enforces VM conservation invariants.
        2. Updates dynamic VM workload loads.
        3. Computes exact step energy without double-counting transition/boot intervals,
           and advances any STARTING hosts toward ACTIVE once startup latency completes.
        4. Evaluates CPU and RAM capacity oversubscriptions separately.
        5. Logs metrics to step history.
        """
        if vm_load_updates or vm_memory_updates:
            self.update_vm_loads(vm_load_updates or {}, vm_memory_updates=vm_memory_updates)

        # Enforce VM conservation before accounting
        self.verify_vm_conservation()

        # 1. Instantaneous Power at start of step
        power_w = self.cluster.total_power_watts()

        # 2. Exact Energy Conservation in kWh (zero overlap between transition and steady-state)
        dt = float(self.time_step_seconds)
        step_running_kwh = 0.0
        hosts_finishing_startup: list = []

        for host in self.cluster.hosts.values():
            if host.state == HostPowerState.STARTING:
                boot_sec = min(dt, host.startup_remaining_seconds)
                active_sec = max(0.0, dt - boot_sec)

                boot_kwh = (host.p_max_watts * boot_sec) / 3_600_000.0
                self.cumulative_transition_energy_kwh += boot_kwh
                self.cumulative_energy_kwh += boot_kwh

                if active_sec > 0.0:
                    rem_kwh = (host.calculate_active_power_watts() * active_sec) / 3_600_000.0
                    step_running_kwh += rem_kwh
                    self.cumulative_running_energy_kwh += rem_kwh
                    self.cumulative_energy_kwh += rem_kwh

                host.startup_remaining_seconds = max(0.0, host.startup_remaining_seconds - boot_sec)
                if host.startup_remaining_seconds <= 1e-9:
                    host.startup_remaining_seconds = 0.0
                    hosts_finishing_startup.append(host)
            else:
                steady_sec = max(0.0, dt - host.step_transition_seconds)
                host_kwh = (host.calculate_instantaneous_power() * steady_sec) / 3_600_000.0
                step_running_kwh += host_kwh
                self.cumulative_running_energy_kwh += host_kwh
                self.cumulative_energy_kwh += host_kwh
                host.step_transition_seconds = 0.0

        # 3. SLA Violations (CPU and RAM tracked separately + combined)
        cpu_oversub = self.cluster.get_cpu_oversubscribed_hosts()
        ram_oversub = self.cluster.get_memory_oversubscribed_hosts()
        oversubscribed = self.cluster.get_oversubscribed_hosts()

        cpu_sla_mag = sum(max(0.0, h.get_current_cpu_utilization() - 1.0) for h in cpu_oversub)
        ram_sla_mag = sum(max(0.0, h.get_current_memory_utilization() - 1.0) for h in ram_oversub)
        sla_violation_mag = cpu_sla_mag + ram_sla_mag

        metrics = StepMetrics(
            step_index=self.current_step,
            sim_time_seconds=self.current_time_seconds,
            active_hosts=self.cluster.active_hosts_count,
            starting_hosts=self.cluster.starting_hosts_count,
            standby_hosts=self.cluster.standby_hosts_count,
            low_power_hosts=self.cluster.low_power_hosts_count,
            off_hosts=self.cluster.off_hosts_count,
            total_vms=self.cluster.total_vms_count,
            mean_cpu_utilization=self.cluster.mean_cpu_utilization(),
            mean_memory_utilization=self.cluster.mean_memory_utilization(),
            instantaneous_power_watts=round(power_w, 2),
            step_energy_kwh=round(step_running_kwh, 6),
            cumulative_energy_kwh=round(self.cumulative_energy_kwh, 6),
            oversubscribed_hosts=len(oversubscribed),
            sla_violation_magnitude=round(sla_violation_mag, 4),
            cpu_oversubscribed_hosts=len(cpu_oversub),
            ram_oversubscribed_hosts=len(ram_oversub),
            cpu_sla_violation_magnitude=round(cpu_sla_mag, 4),
            ram_sla_violation_magnitude=round(ram_sla_mag, 4),
            successful_allocations=self.allocation_manager.successful_allocations,
            failed_allocations=self.allocation_manager.failed_allocations,
            successful_migrations=self.allocation_manager.successful_migrations,
            transition_count=self.total_transitions_count,
            transition_energy_kwh=round(self.cumulative_transition_energy_kwh, 6),
        )

        # Complete startup transitions at end of step so hosts become available on the next step
        for host in hosts_finishing_startup:
            host.state = HostPowerState.ACTIVE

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
            "running_energy_kwh": round(self.cumulative_running_energy_kwh, 4),
            "transition_energy_kwh": round(self.cumulative_transition_energy_kwh, 4),
            "migration_energy_kwh": round(self.cumulative_migration_energy_kwh, 4),
            "mean_power_watts": round(float(df["instantaneous_power_watts"].mean()), 2),
            "peak_power_watts": round(float(df["instantaneous_power_watts"].max()), 2),
            "mean_cpu_utilization": round(float(df["mean_cpu_utilization"].mean()), 4),
            "total_sla_violations": int(df["oversubscribed_hosts"].sum()),
            "total_cpu_sla_violations": int(df["cpu_oversubscribed_hosts"].sum()),
            "total_ram_sla_violations": int(df["ram_oversubscribed_hosts"].sum()),
            "total_sla_violation_magnitude": round(float(df["sla_violation_magnitude"].sum()), 4),
            "total_cpu_sla_violation_magnitude": round(
                float(df["cpu_sla_violation_magnitude"].sum()), 4
            ),
            "total_ram_sla_violation_magnitude": round(
                float(df["ram_sla_violation_magnitude"].sum()), 4
            ),
            "total_successful_allocations": self.allocation_manager.successful_allocations,
            "total_failed_allocations": self.allocation_manager.failed_allocations,
            "total_successful_migrations": self.allocation_manager.successful_migrations,
            "total_state_transitions": self.total_transitions_count,
        }
