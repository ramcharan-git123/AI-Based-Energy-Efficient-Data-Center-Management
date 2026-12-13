"""Host Evacuation & Power-State Lifecycle Manager (Phase 2 Task 9).

Wraps DataCenterSimulator.transition_host() and HostServer.transition_to() without
bypassing existing transition validation or energy accounting. Enforces:
- Strict empty-host verification before STANDBY, LOW_POWER, or OFF transitions.
- Explicit transition energy vs. 30-minute idle power saving benefit check.
- Startup latency respect (STARTING state prevents duplicate wakeups & premature placement).
- Structured HostLifecycleEvent audit logging.
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import Any

from backend.app.core.exceptions import HostStateTransitionError
from optimization.migration.models import HostLifecycleEvent
from optimization.models import HostTransitionAction
from simulation.core import DataCenterSimulator
from simulation.energy.power_models import HostPowerState, calculate_state_transition_penalty
from simulation.models.host import INACTIVE_HOST_STATES, HostServer

logger = logging.getLogger(__name__)


class HostLifecycleManager:
    """Coordinates safe host wake-up and post-evacuation low-power transitions."""

    def __init__(
        self,
        idle_target_state: HostPowerState = HostPowerState.STANDBY,
        horizon_hours: float = 0.50,
        enforce_benefit_gate: bool = True,
    ) -> None:
        if idle_target_state not in INACTIVE_HOST_STATES:
            raise ValueError(
                f"idle_target_state must be one of {[s.value for s in INACTIVE_HOST_STATES]}, "
                f"got {idle_target_state.value}."
            )
        self.idle_target_state = idle_target_state
        self.horizon_hours = horizon_hours
        self.enforce_benefit_gate = enforce_benefit_gate

        self.events: list[HostLifecycleEvent] = []
        self.evacuated_hosts_count: int = 0
        self.executed_transitions: int = 0
        self.rejected_transitions: int = 0
        self.deferred_transitions: int = 0
        self._rejection_reasons: Counter[str] = Counter()

    def reset(self) -> None:
        self.events.clear()
        self.evacuated_hosts_count = 0
        self.executed_transitions = 0
        self.rejected_transitions = 0
        self.deferred_transitions = 0
        self._rejection_reasons.clear()

    def _target_state_watts(self, host: HostServer, state: HostPowerState) -> float:
        if state == HostPowerState.OFF:
            return 0.0
        if state == HostPowerState.STANDBY:
            return host.p_standby_watts
        if state == HostPowerState.LOW_POWER:
            return host.p_low_watts
        return host.p_idle_watts

    def _is_powerdown_beneficial(
        self,
        simulator: DataCenterSimulator,
        host: HostServer,
        target_state: HostPowerState,
    ) -> bool:
        target_w = self._target_state_watts(host, target_state)
        expected_saving_kwh = max(0.0, (host.p_idle_watts - target_w) * self.horizon_hours / 1000.0)
        _, trans_j = calculate_state_transition_penalty(
            from_state=host.state,
            to_state=target_state,
            p_idle=host.p_idle_watts,
            p_max=host.p_max_watts,
            startup_latency_sec=simulator.startup_latency_sec,
            shutdown_latency_sec=simulator.shutdown_latency_sec,
        )
        trans_kwh = trans_j / 3_600_000.0
        return expected_saving_kwh > trans_kwh

    def execute_transition(
        self,
        simulator: DataCenterSimulator,
        action: HostTransitionAction,
        step_index: int,
        was_evacuated_this_step: bool = False,
    ) -> HostLifecycleEvent:
        """Safely execute or reject a single host power-state transition."""
        hid = action.host_id
        if hid not in simulator.cluster.hosts:
            self.rejected_transitions += 1
            self._rejection_reasons["unknown_host_id"] += 1
            evt = HostLifecycleEvent(
                step_index=step_index,
                host_id=hid,
                from_state="unknown",
                requested_state=action.target_state.value,
                effective_state="unknown",
                status="rejected",
                reason="unknown_host_id",
            )
            self.events.append(evt)
            return evt

        host = simulator.cluster.get_host(hid)
        prev_state = host.state
        req_state = (
            self.idle_target_state
            if action.target_state in INACTIVE_HOST_STATES
            else action.target_state
        )
        vm_count = len(host.allocated_vms)

        # Already in target state -> no-op deferred
        if prev_state == req_state:
            self.deferred_transitions += 1
            evt = HostLifecycleEvent(
                step_index=step_index,
                host_id=hid,
                from_state=prev_state.value,
                requested_state=req_state.value,
                effective_state=host.state.value,
                status="deferred",
                reason="already_in_target_state",
                hosted_vm_count=vm_count,
            )
            self.events.append(evt)
            return evt

        # Already booting -> respect startup delay, never interrupt or double-boot
        if prev_state == HostPowerState.STARTING:
            self.deferred_transitions += 1
            evt = HostLifecycleEvent(
                step_index=step_index,
                host_id=hid,
                from_state=prev_state.value,
                requested_state=req_state.value,
                effective_state=host.state.value,
                status="deferred",
                reason="host_currently_starting",
                hosted_vm_count=vm_count,
            )
            self.events.append(evt)
            return evt

        # Hard invariant: never transition non-empty host to STANDBY, LOW_POWER, or OFF
        if req_state in INACTIVE_HOST_STATES and vm_count > 0:
            self.rejected_transitions += 1
            self._rejection_reasons["non_empty_host_transition_rejected"] += 1
            evt = HostLifecycleEvent(
                step_index=step_index,
                host_id=hid,
                from_state=prev_state.value,
                requested_state=req_state.value,
                effective_state=host.state.value,
                status="rejected",
                reason="non_empty_host_transition_rejected",
                hosted_vm_count=vm_count,
            )
            self.events.append(evt)
            return evt

        # Benefit gate for power-down transitions
        if (
            self.enforce_benefit_gate
            and req_state in INACTIVE_HOST_STATES
            and not self._is_powerdown_beneficial(simulator, host, req_state)
        ):
            self.rejected_transitions += 1
            self._rejection_reasons["unbeneficial_transition"] += 1
            evt = HostLifecycleEvent(
                step_index=step_index,
                host_id=hid,
                from_state=prev_state.value,
                requested_state=req_state.value,
                effective_state=host.state.value,
                status="rejected",
                reason="unbeneficial_transition",
                hosted_vm_count=vm_count,
            )
            self.events.append(evt)
            return evt

        try:
            latency_sec, trans_kwh = simulator.transition_host(hid, req_state)
        except HostStateTransitionError as exc:
            self.rejected_transitions += 1
            self._rejection_reasons["host_state_transition_error"] += 1
            evt = HostLifecycleEvent(
                step_index=step_index,
                host_id=hid,
                from_state=prev_state.value,
                requested_state=req_state.value,
                effective_state=host.state.value,
                status="rejected",
                reason=f"host_state_transition_error: {exc}",
                hosted_vm_count=len(host.allocated_vms),
            )
            self.events.append(evt)
            return evt

        self.executed_transitions += 1
        if was_evacuated_this_step and req_state in INACTIVE_HOST_STATES:
            self.evacuated_hosts_count += 1

        evt = HostLifecycleEvent(
            step_index=step_index,
            host_id=hid,
            from_state=prev_state.value,
            requested_state=req_state.value,
            effective_state=host.state.value,
            status="executed",
            reason=action.reason,
            transition_latency_sec=round(float(latency_sec), 3),
            transition_energy_kwh=round(float(trans_kwh), 6),
            hosted_vm_count=len(host.allocated_vms),
        )
        self.events.append(evt)
        return evt

    def execute_wakeups(
        self,
        simulator: DataCenterSimulator,
        transitions: list[HostTransitionAction],
        step_index: int,
    ) -> list[HostLifecycleEvent]:
        """Execute ACTIVE wake-up transitions prior to migrations."""
        return [
            self.execute_transition(simulator, t, step_index)
            for t in transitions
            if t.target_state == HostPowerState.ACTIVE
        ]

    def execute_powerdowns(
        self,
        simulator: DataCenterSimulator,
        transitions: list[HostTransitionAction],
        step_index: int,
        evacuated_host_ids: set[str],
    ) -> list[HostLifecycleEvent]:
        """Execute low-power / standby / off transitions after migrations succeed."""
        return [
            self.execute_transition(
                simulator,
                t,
                step_index,
                was_evacuated_this_step=(t.host_id in evacuated_host_ids),
            )
            for t in transitions
            if t.target_state != HostPowerState.ACTIVE
        ]

    def get_statistics(self) -> dict[str, Any]:
        return {
            "evacuated_hosts_count": self.evacuated_hosts_count,
            "executed_transitions": self.executed_transitions,
            "rejected_transitions": self.rejected_transitions,
            "deferred_transitions": self.deferred_transitions,
            "rejection_reasons": dict(sorted(self._rejection_reasons.items())),
        }
