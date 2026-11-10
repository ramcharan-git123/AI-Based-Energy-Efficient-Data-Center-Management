"""Unit tests for mathematical accuracy of server power equations."""

import pytest

from backend.app.core.exceptions import InvariantViolationError
from simulation.energy.power_models import (
    HostPowerState,
    calculate_host_power,
    calculate_linear_power,
    calculate_specpower_empirical_power,
    calculate_state_transition_penalty,
)


@pytest.mark.unit
def test_linear_power_model_accuracy() -> None:
    """Verify linear power interpolation."""
    p_idle = 100.0
    p_max = 300.0

    assert calculate_linear_power(0.0, p_idle, p_max) == pytest.approx(100.0)
    assert calculate_linear_power(0.5, p_idle, p_max) == pytest.approx(200.0)
    assert calculate_linear_power(1.0, p_idle, p_max) == pytest.approx(300.0)


@pytest.mark.unit
def test_specpower_empirical_boundary_invariants() -> None:
    """Verify SPECpower empirical model boundary conditions and monotonicity."""
    p_idle = 80.5
    p_max = 220.0

    # Boundary invariants: Exactly P_idle at 0% load and P_max at 100% load
    p_0 = calculate_specpower_empirical_power(0.0, p_idle, p_max)
    p_100 = calculate_specpower_empirical_power(1.0, p_idle, p_max)

    assert p_0 == pytest.approx(p_idle, abs=1e-5)
    assert p_100 == pytest.approx(p_max, abs=1e-5)

    # Monotonicity invariant: Power strictly increases with CPU load
    p_20 = calculate_specpower_empirical_power(0.2, p_idle, p_max)
    p_50 = calculate_specpower_empirical_power(0.5, p_idle, p_max)
    p_80 = calculate_specpower_empirical_power(0.8, p_idle, p_max)

    assert p_0 < p_20 < p_50 < p_80 < p_100


@pytest.mark.unit
def test_power_model_out_of_bounds_validation() -> None:
    """Verify that illegal CPU utilization values raise InvariantViolationError."""
    with pytest.raises(InvariantViolationError):
        calculate_linear_power(-0.01, 80.0, 200.0)

    with pytest.raises(InvariantViolationError):
        calculate_linear_power(1.05, 80.0, 200.0)

    with pytest.raises(InvariantViolationError):
        calculate_specpower_empirical_power(-0.1, 80.0, 200.0)

    with pytest.raises(InvariantViolationError):
        calculate_specpower_empirical_power(1.0001, 80.0, 200.0)


@pytest.mark.unit
def test_power_model_illegal_power_values() -> None:
    """Verify that negative power or idle > max raises InvariantViolationError."""
    with pytest.raises(InvariantViolationError):
        calculate_linear_power(0.5, -10.0, 200.0)

    with pytest.raises(InvariantViolationError):
        calculate_linear_power(0.5, 250.0, 200.0)


@pytest.mark.unit
def test_host_power_states() -> None:
    """Verify host power values across discrete states."""
    p_idle = 80.5
    p_max = 220.0
    p_low = 12.0
    p_standby = 9.5

    assert calculate_host_power(HostPowerState.OFF, 0.0) == 0.0
    assert calculate_host_power(HostPowerState.STANDBY, 0.0, p_standby=p_standby) == p_standby
    assert calculate_host_power(HostPowerState.LOW_POWER, 0.0, p_low=p_low) == p_low
    assert calculate_host_power(
        HostPowerState.ACTIVE, 0.0, p_idle=p_idle, p_max=p_max
    ) == pytest.approx(p_idle)


@pytest.mark.unit
def test_state_transition_penalties() -> None:
    """Verify transition latencies and energy penalties."""
    p_idle = 80.5
    p_max = 220.0

    # Same state transition incurs 0 latency and 0 energy
    latency, energy = calculate_state_transition_penalty(
        HostPowerState.ACTIVE, HostPowerState.ACTIVE
    )
    assert latency == 0.0
    assert energy == 0.0

    # Standby -> Active incurs 60s boot latency and 60 * 220 = 13200 Joules
    latency, energy = calculate_state_transition_penalty(
        HostPowerState.STANDBY, HostPowerState.ACTIVE, p_idle=p_idle, p_max=p_max
    )
    assert latency == pytest.approx(60.0)
    assert energy == pytest.approx(13200.0)

    # Active -> Standby incurs 5s latency and 5 * 80.5 = 402.5 Joules
    latency, energy = calculate_state_transition_penalty(
        HostPowerState.ACTIVE, HostPowerState.STANDBY, p_idle=p_idle, p_max=p_max
    )
    assert latency == pytest.approx(5.0)
    assert energy == pytest.approx(402.5)
