"""Unit tests for workload simulation drivers (Track A and Track B)."""

import pandas as pd
import pytest

from simulation.workloads.drivers import Azure2019TelemetryDriver, Azure2020AllocationDriver


@pytest.mark.unit
def test_azure_2020_allocation_driver() -> None:
    """Verify event-driven VM arrival and termination generation from allocation data."""
    df_alloc = pd.DataFrame(
        {
            "vm_id": ["v1", "v2", "v3"],
            "normalized_cpu_ratio": [0.1, 0.2, 0.3],
            "normalized_memory_ratio": [0.1, 0.2, 0.3],
            "start_time_hours": [-10.0, 0.0, 5.0],
            "end_time_hours": [2.0, 10.0, None],
            "priority": [0, 1, 0],
        }
    )

    driver = Azure2020AllocationDriver(df_alloc, time_step_hours=1.0)
    events = list(driver.generate_steps(max_steps=20))

    assert len(events) == 20
    # Total arriving VMs across all steps must equal total input records (3)
    total_arrivals = sum(len(e.arrivals) for e in events)
    assert total_arrivals == 3

    # Check that arriving VMs have correct properties
    v1 = next(vm for e in events for vm in e.arrivals if vm.vm_id == "v1")
    assert v1.requested_cpu == 0.1


@pytest.mark.unit
def test_azure_2019_telemetry_driver() -> None:
    """Verify time-series CPU load map generation per discrete step."""
    df_telemetry = pd.DataFrame(
        {
            "step_index": [0, 0, 1, 1],
            "timestamp": [0, 0, 300, 300],
            "vm_id": ["vA", "vB", "vA", "vB"],
            "avg_cpu": [20.0, 40.0, 30.0, 50.0],  # percentage 0-100%
        }
    )

    driver = Azure2019TelemetryDriver(df_telemetry)
    assert driver.get_total_steps() == 2

    steps = list(driver.generate_steps())
    assert len(steps) == 2

    # Step 0
    step_0, ts_0, loads_0 = steps[0]
    assert step_0 == 0
    assert ts_0 == 0
    assert loads_0["vA"] == pytest.approx(0.20)
    assert loads_0["vB"] == pytest.approx(0.40)

    # Step 1
    step_1, ts_1, loads_1 = steps[1]
    assert step_1 == 1
    assert ts_1 == 300
    assert loads_1["vA"] == pytest.approx(0.30)
    assert loads_1["vB"] == pytest.approx(0.50)
