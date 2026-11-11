"""Unit Tests for Unified AI-Based Server Consolidation Engine and Safety Fixes."""

import pytest

from backend.app.core.exceptions import CapacityExceededError, HostStateTransitionError
from optimization.consolidation_engine import (
    ConsolidationConfig,
    ConsolidationEngine,
    VMWorkloadSpec,
)
from simulation.core import DataCenterSimulator
from simulation.energy.power_models import HostPowerState, calculate_state_transition_penalty
from simulation.models.cluster import DataCenterCluster
from simulation.models.vm import VirtualMachine


def test_active_off_transition_penalties_and_non_empty_guard() -> None:
    """Verify explicit ACTIVE<->OFF transition costs and HostStateTransitionError guard."""
    lat_off, eng_off = calculate_state_transition_penalty(
        HostPowerState.ACTIVE, HostPowerState.OFF, p_idle=55.0, p_max=469.0
    )
    lat_boot, eng_boot = calculate_state_transition_penalty(
        HostPowerState.OFF, HostPowerState.ACTIVE, p_idle=55.0, p_max=469.0
    )
    assert lat_off == 5.0 and eng_off == 275.0
    assert lat_boot == 60.0 and eng_boot == pytest.approx(60.0 * 469.0)

    cluster = DataCenterCluster.create(size=2, cpu_capacity=16.0, memory_capacity=64.0)
    sim = DataCenterSimulator(cluster)
    sim.allocate_vm(
        VirtualMachine("vm-guard", requested_cpu=4.0, requested_memory=8.0),
        target_host_id="host_000",
    )

    with pytest.raises(HostStateTransitionError):
        sim.transition_host("host_000", HostPowerState.OFF)

    # Empty host can transition cleanly to OFF and consumes 0.0 W
    sim.transition_host("host_001", HostPowerState.OFF)
    assert cluster.get_host("host_001").state == HostPowerState.OFF
    assert cluster.get_host("host_001").calculate_instantaneous_power() == 0.0
    assert sim.total_transitions_count == 1


def test_snapshot_manual_mode_no_fabrication_fallback() -> None:
    """Manual inputs with <7 readings must not fabricate ML lags and must report missing features."""
    engine = ConsolidationEngine()
    vms = [
        VMWorkloadSpec(vm_id=f"vm-{i:02d}", vcpu=8.0, ram_gb=32.0, current_cpu_pct=20.0)
        for i in range(6)
    ]
    cfg = ConsolidationConfig(
        num_servers=6,
        cpu_cores_per_server=56.0,
        ram_gb_per_server=256.0,
        workload_mode="manual",
        vms=vms,
        simulation_steps=4,
        allow_migration=True,
        shutdown_empty_servers=True,
    )

    result = engine.run_consolidation(cfg)
    assert result["prediction"]["ai_model_used"] is False
    assert result["prediction"]["prediction_mode"] == "deterministic_snapshot"
    assert "avg_cpu_lag_1" in result["prediction"]["missing_features"]

    summary = result["summary"]
    assert summary["total_vms"] == 6
    assert summary["required_active_servers"] < summary["total_servers"]
    assert summary["servers_switched_off"] >= 4
    assert summary["off_servers_power_watts"] == 0.0
    assert summary["energy_reduction_pct"] > 0.0
    assert len(result["vm_placements"]) == 6

    for host in result["servers"]:
        if host["state"] == "OFF":
            assert host["vm_count"] == 0
            assert host["power_watts"] == 0.0


def test_manual_history_triggers_real_ml_models() -> None:
    """Providing >=7 chronological CPU readings executes trained XGBoost and QuantileXGBoost."""
    engine = ConsolidationEngine()
    history = [18.0, 20.0, 22.0, 24.0, 23.0, 25.0, 27.0, 26.0, 28.0]
    vms = [
        VMWorkloadSpec(
            vm_id=f"vm-ml-{i:02d}",
            vcpu=8.0,
            ram_gb=32.0,
            current_cpu_pct=history[-1],
            historical_cpu_pct=history,
        )
        for i in range(8)
    ]
    cfg = ConsolidationConfig(
        num_servers=6,
        cpu_cores_per_server=56.0,
        ram_gb_per_server=256.0,
        workload_mode="manual",
        vms=vms,
        horizon_steps=1,
        simulation_steps=5,
        shutdown_empty_servers=True,
    )

    result = engine.run_consolidation(cfg)
    assert result["prediction"]["ai_model_used"] is True
    assert result["prediction"]["prediction_mode"] == "ai_ml_manual_history"
    assert result["prediction"]["missing_features"] == []
    assert any("XGBoost" in m for m in result["prediction"]["model_names"])

    summary = result["summary"]
    assert summary["required_active_servers"] <= 3
    assert summary["servers_switched_off"] >= 3
    assert summary["off_servers_power_watts"] == 0.0
    assert len(result["vm_placements"]) == 8


def test_no_migration_mode_packs_initially_with_zero_migrations() -> None:
    """When live migration is disabled, BFD packs initially and unneeded servers turn OFF."""
    engine = ConsolidationEngine()
    vms = [
        VMWorkloadSpec(vm_id=f"vm-static-{i}", vcpu=8.0, ram_gb=32.0, current_cpu_pct=25.0)
        for i in range(6)
    ]
    cfg = ConsolidationConfig(
        num_servers=6,
        cpu_cores_per_server=56.0,
        ram_gb_per_server=256.0,
        workload_mode="manual",
        vms=vms,
        simulation_steps=3,
        allow_migration=False,
        shutdown_empty_servers=True,
    )

    result = engine.run_consolidation(cfg)
    assert result["summary"]["total_migrations"] == 0
    assert result["summary"]["required_active_servers"] == 1
    assert result["summary"]["servers_switched_off"] == 5
    assert result["summary"]["off_servers_power_watts"] == 0.0
    assert result["summary"]["energy_reduction_pct"] > 50.0


def test_infeasible_vm_and_cluster_raise_explicit_capacity_errors() -> None:
    """Impossible cluster or per-VM specs must fail explicitly instead of silently dropping VMs."""
    engine = ConsolidationEngine()

    oversized_vcpu_cfg = ConsolidationConfig(
        num_servers=4,
        cpu_cores_per_server=16.0,
        ram_gb_per_server=128.0,
        workload_mode="manual",
        vms=[VMWorkloadSpec(vm_id="vm-huge-cpu", vcpu=32.0, ram_gb=16.0, current_cpu_pct=50.0)],
    )
    with pytest.raises(CapacityExceededError):
        engine.run_consolidation(oversized_vcpu_cfg)

    oversized_ram_cfg = ConsolidationConfig(
        num_servers=2,
        cpu_cores_per_server=32.0,
        ram_gb_per_server=64.0,
        workload_mode="manual",
        vms=[
            VMWorkloadSpec(vm_id=f"vm-ram-{i}", vcpu=4.0, ram_gb=40.0, current_cpu_pct=20.0)
            for i in range(4)
        ],
    )
    with pytest.raises(CapacityExceededError):
        engine.run_consolidation(oversized_ram_cfg)
