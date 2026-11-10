"""Workload Trace Drivers for Simulation.

Provides deterministic step-by-step workload replay drivers for:
1. Track A: Event-driven VM allocation packing requests and terminations (Azure 2020).
2. Track B: Time-series dynamic CPU utilization fluctuation updates (Azure 2019).

Strictly isolates Track A and Track B to prevent cross-dataset contamination.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import pandas as pd

from simulation.models.vm import VirtualMachine


@dataclass
class AllocationEvent:
    """Event representing VM arrival or termination at a given simulation time."""

    step_index: int
    time_hours: float
    arrivals: list[VirtualMachine]
    terminations: list[str]  # List of vm_ids terminating at this step


class Azure2020AllocationDriver:
    """Replays VM arrival and departure lifecycle events from Azure 2020."""

    def __init__(self, df_allocations: pd.DataFrame, time_step_hours: float = 1.0) -> None:
        self.df = df_allocations.copy()
        self.time_step_hours = time_step_hours

        # Align start times to non-negative discrete steps
        min_start = self.df["start_time_hours"].min()
        offset = abs(min_start) if min_start < 0 else 0.0
        self.df["aligned_start_hours"] = self.df["start_time_hours"] + offset
        self.df["aligned_end_hours"] = self.df["end_time_hours"] + offset

        self.df["arrival_step"] = (self.df["aligned_start_hours"] / self.time_step_hours).astype(
            int
        )

    def generate_steps(self, max_steps: int = 100) -> Iterator[AllocationEvent]:
        """Generate discrete step events containing arriving and terminating VMs."""
        for step in range(max_steps):
            step_time = step * self.time_step_hours

            # Arriving VMs
            arriving_rows = self.df[self.df["arrival_step"] == step]
            arrivals = [
                VirtualMachine(
                    vm_id=str(row["vm_id"]),
                    requested_cpu=float(row["normalized_cpu_ratio"]),
                    requested_memory=float(row["normalized_memory_ratio"]),
                    priority=int(row.get("priority", 0)),
                    tenant_id=row.get("tenant_id", 0),
                    metadata={"duration_hours": row.get("duration_hours", 0.0)},
                )
                for _, row in arriving_rows.iterrows()
            ]

            # Terminating VMs
            terminating_rows = self.df[
                (self.df["aligned_end_hours"] >= step_time)
                & (self.df["aligned_end_hours"] < step_time + self.time_step_hours)
            ]
            terminations = [str(vid) for vid in terminating_rows["vm_id"].unique()]

            yield AllocationEvent(
                step_index=step,
                time_hours=step_time,
                arrivals=arrivals,
                terminations=terminations,
            )


class Azure2019TelemetryDriver:
    """Replays time-series dynamic CPU utilization fluctuations from Azure 2019."""

    def __init__(self, df_telemetry: pd.DataFrame) -> None:
        self.df = df_telemetry.sort_values(["step_index", "vm_id"]).copy()
        self.unique_steps = sorted(list(self.df["step_index"].unique()))

    def get_total_steps(self) -> int:
        return len(self.unique_steps)

    def generate_steps(
        self, max_steps: int | None = None
    ) -> Iterator[tuple[int, int, dict[str, float]]]:
        """Yield (step_index, timestamp_seconds, {vm_id: cpu_utilization_ratio}).

        cpu_utilization_ratio is normalized to [0.0, 1.0] (dividing raw 0-100% by 100).
        """
        steps_to_run = self.unique_steps[:max_steps] if max_steps is not None else self.unique_steps

        for step in steps_to_run:
            step_data = self.df[self.df["step_index"] == step]
            ts = int(step_data["timestamp"].iloc[0]) if not step_data.empty else step * 300

            # Map vm_id -> utilization ratio in [0.0, 1.0]
            # avg_cpu is 0-100% in raw trace
            vm_loads = {
                str(row["vm_id"]): float(row["avg_cpu"]) / 100.0 for _, row in step_data.iterrows()
            }

            yield step, ts, vm_loads
