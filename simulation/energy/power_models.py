"""Mathematically Validated Server Power and Transition Cost Models.

Implements grounded server power equations derived from SPECpower_ssj2008 benchmarks,
incorporating discrete operational states (ACTIVE, STARTING, LOW_POWER, STANDBY, OFF)
and explicitly documented transition energy/latency assumptions.

Measured vs. Simulation Assumptions:
- MEASURED (SPECpower_ssj2008 CSV row 181, Dell Inc. PowerEdge R640, Xeon Platinum 8180):
    Active Idle = 55.0 W; 10%..100% load points = 125, 151, 176, 202, 232, 261, 301, 357, 421, 469 W.
- SIMULATION ASSUMPTIONS (not measured by SPECpower_ssj2008; configurable for sensitivity studies):
    p_standby = 9.5 W (ACPI S3), p_low = 12.0 W (deep C-state),
    startup_latency_sec = 60.0 s at p_max, shutdown_latency_sec = 5.0 s at p_idle,
    migration_energy_kwh = 0.0005 kWh (~1.8 kJ) per live VM migration.
"""

from enum import StrEnum
from typing import TYPE_CHECKING

from backend.app.core.exceptions import InvariantViolationError

if TYPE_CHECKING:
    from ml.data.specpower_loader import ServerPowerProfile


class HostPowerState(StrEnum):
    """Discrete operational power states of a physical host server."""

    ACTIVE = "ACTIVE"
    STARTING = "STARTING"
    LOW_POWER = "LOW_POWER"
    STANDBY = "STANDBY"
    OFF = "OFF"


def calculate_linear_power(cpu_utilization: float, p_idle: float, p_max: float) -> float:
    """Calculate instantaneous power using the standard linear power model.

    Formula:
        P(u) = P_idle + (P_max - P_idle) * u

    Args:
        cpu_utilization: Aggregate CPU utilization u in [0.0, 1.0].
        p_idle: Host power draw at active idle (W).
        p_max: Host power draw at 100% CPU utilization (W).

    Returns:
        Power in Watts.

    Raises:
        InvariantViolationError: If utilization is outside [0.0, 1.0] or p_idle > p_max.
    """
    if not (0.0 <= cpu_utilization <= 1.0):
        raise InvariantViolationError(
            f"CPU utilization must be in range [0.0, 1.0], got {cpu_utilization}."
        )
    if p_idle < 0.0 or p_max < 0.0:
        raise InvariantViolationError("Power values must be non-negative.")
    if p_idle > p_max:
        raise InvariantViolationError(
            f"Active idle power ({p_idle}W) cannot exceed max power ({p_max}W)."
        )

    return p_idle + (p_max - p_idle) * cpu_utilization


def calculate_specpower_empirical_power(
    cpu_utilization: float, p_idle: float, p_max: float
) -> float:
    """Calculate instantaneous power using the non-linear SPECpower benchmark curve.

    Formula:
        P(u) = P_idle + (P_max - P_idle) * (2*u - u^1.4)

    Origin:
        SPECpower_ssj2008 benchmark empirical profile for dual-socket Intel Xeon / AMD EPYC servers.

    Args:
        cpu_utilization: Aggregate CPU utilization u in [0.0, 1.0].
        p_idle: Host power draw at active idle (W).
        p_max: Host power draw at 100% CPU utilization (W).

    Returns:
        Power in Watts.

    Raises:
        InvariantViolationError: If utilization is outside [0.0, 1.0] or p_idle > p_max.
    """
    if not (0.0 <= cpu_utilization <= 1.0):
        raise InvariantViolationError(
            f"CPU utilization must be in range [0.0, 1.0], got {cpu_utilization}."
        )
    if p_idle < 0.0 or p_max < 0.0:
        raise InvariantViolationError("Power values must be non-negative.")
    if p_idle > p_max:
        raise InvariantViolationError(
            f"Active idle power ({p_idle}W) cannot exceed max power ({p_max}W)."
        )

    # Invariant: At u=0.0 -> factor is 0.0 -> P = P_idle
    # Invariant: At u=1.0 -> factor is 2(1) - (1)^1.4 = 1.0 -> P = P_max
    load_factor = (2.0 * cpu_utilization) - (cpu_utilization**1.4)
    return p_idle + (p_max - p_idle) * load_factor


def calculate_host_power(
    state: HostPowerState,
    cpu_utilization: float,
    p_idle: float = 55.0,
    p_max: float = 469.0,
    p_low: float = 12.0,
    p_standby: float = 9.5,
    model_type: str = "specpower_empirical",
    power_profile: "ServerPowerProfile | None" = None,
) -> float:
    """Calculate total host power based on its operational state and load.

    Args:
        state: HostPowerState enum value.
        cpu_utilization: Aggregate CPU load in [0.0, 1.0] (relevant only if ACTIVE).
        p_idle: Active idle power in Watts (default: verified R640 = 55.0 W).
        p_max: 100% load power in Watts (default: verified R640 = 469.0 W).
        p_low: Low-power / C-state power in Watts (simulation assumption = 12.0 W).
        p_standby: Soft-off / Standby power in Watts (simulation assumption = 9.5 W).
        model_type: 'specpower_empirical' or 'linear' (used only if power_profile is None).
        power_profile: Optional verified 11-point SPECpower ServerPowerProfile.

    Returns:
        Instantaneous power draw in Watts.
    """
    if state == HostPowerState.OFF:
        return 0.0
    if state == HostPowerState.STANDBY:
        return p_standby
    if state == HostPowerState.LOW_POWER:
        return p_low
    if state == HostPowerState.STARTING:
        if power_profile is not None:
            return power_profile.load_watts.get(100, p_max)
        return p_max

    if state == HostPowerState.ACTIVE:
        if power_profile is not None:
            return power_profile.get_power_at_load(cpu_utilization)
        if model_type == "linear":
            return calculate_linear_power(cpu_utilization, p_idle, p_max)
        return calculate_specpower_empirical_power(cpu_utilization, p_idle, p_max)

    raise InvariantViolationError(f"Unsupported HostPowerState: {state}")


def calculate_state_transition_penalty(
    from_state: HostPowerState,
    to_state: HostPowerState,
    p_idle: float = 55.0,
    p_max: float = 469.0,
    startup_latency_sec: float = 60.0,
    shutdown_latency_sec: float = 5.0,
) -> tuple[float, float]:
    """Calculate latency and energy penalty when transitioning host power states.

    All transition latencies and energies are explicit, configurable simulation assumptions
    (not measured by SPECpower_ssj2008).

    Returns:
        (latency_seconds, energy_joules)
    """
    if from_state == to_state:
        return 0.0, 0.0

    # Boot completion (STARTING -> ACTIVE) has already incurred startup penalty
    if from_state == HostPowerState.STARTING and to_state == HostPowerState.ACTIVE:
        return 0.0, 0.0

    # Standby/Off -> Active (or Starting): Wake-on-LAN / cold boot cycle at full peak power P_max
    if from_state in (HostPowerState.STANDBY, HostPowerState.OFF) and to_state in (
        HostPowerState.ACTIVE,
        HostPowerState.STARTING,
    ):
        latency = startup_latency_sec
        energy = latency * p_max
        return latency, energy

    # Active -> Standby or Active -> Off: Flush buffers, suspend/shutdown at idle power P_idle
    if from_state == HostPowerState.ACTIVE and to_state in (
        HostPowerState.STANDBY,
        HostPowerState.OFF,
    ):
        latency = shutdown_latency_sec
        energy = latency * p_idle
        return latency, energy

    # Active <-> Low-Power: Fast C-state transition
    if (from_state == HostPowerState.ACTIVE and to_state == HostPowerState.LOW_POWER) or (
        from_state == HostPowerState.LOW_POWER and to_state == HostPowerState.ACTIVE
    ):
        latency = 0.1
        energy = latency * p_idle
        return latency, energy

    # Standby -> Off or other low-power transitions
    return 1.0, 0.0
