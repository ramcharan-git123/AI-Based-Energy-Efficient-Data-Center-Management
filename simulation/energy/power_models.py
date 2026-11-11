"""Mathematically Validated Server Power and Transition Cost Models.

Implements grounded server power equations derived from SPECpower benchmarks,
incorporating discrete operational states (Active, Low-Power, Standby, Off)
and documented transition energy/latency penalties.
"""

from enum import StrEnum

from backend.app.core.exceptions import InvariantViolationError


class HostPowerState(StrEnum):
    """Discrete operational power states of a physical host server."""

    ACTIVE = "ACTIVE"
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
    p_idle: float = 80.5,
    p_max: float = 220.0,
    p_low: float = 12.0,
    p_standby: float = 9.5,
    model_type: str = "specpower_empirical",
) -> float:
    """Calculate total host power based on its operational state and load.

    Args:
        state: HostPowerState enum value.
        cpu_utilization: Aggregate CPU load in [0.0, 1.0] (relevant only if ACTIVE).
        p_idle: Active idle power in Watts.
        p_max: 100% load power in Watts.
        p_low: Low-power / C-state power in Watts.
        p_standby: Soft-off / Standby power in Watts.
        model_type: 'specpower_empirical' or 'linear'.

    Returns:
        Instantaneous power draw in Watts.
    """
    if state == HostPowerState.OFF:
        return 0.0
    if state == HostPowerState.STANDBY:
        return p_standby
    if state == HostPowerState.LOW_POWER:
        return p_low

    if state == HostPowerState.ACTIVE:
        if model_type == "linear":
            return calculate_linear_power(cpu_utilization, p_idle, p_max)
        return calculate_specpower_empirical_power(cpu_utilization, p_idle, p_max)

    raise InvariantViolationError(f"Unsupported HostPowerState: {state}")


def calculate_state_transition_penalty(
    from_state: HostPowerState,
    to_state: HostPowerState,
    p_idle: float = 80.5,
    p_max: float = 220.0,
) -> tuple[float, float]:
    """Calculate latency and energy penalty when transitioning host power states.

    Returns:
        (latency_seconds, energy_joules)
    """
    if from_state == to_state:
        return 0.0, 0.0

    # Standby -> Active: Wake-on-LAN boot cycle (60s at full peak power P_max)
    if from_state == HostPowerState.STANDBY and to_state == HostPowerState.ACTIVE:
        latency = 60.0
        energy = latency * p_max  # e.g., 60 * 220 = 13,200 Joules
        return latency, energy

    # Active -> Standby or Active -> Off: Flush buffers, suspend/shutdown (5s at idle power P_idle)
    if from_state == HostPowerState.ACTIVE and to_state in (
        HostPowerState.STANDBY,
        HostPowerState.OFF,
    ):
        latency = 5.0
        energy = latency * p_idle  # e.g., 5 * 80.5 = 402.5 Joules
        return latency, energy

    # Off -> Active: Cold boot / wake cycle (60s at full peak power P_max)
    if from_state == HostPowerState.OFF and to_state == HostPowerState.ACTIVE:
        latency = 60.0
        energy = latency * p_max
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
