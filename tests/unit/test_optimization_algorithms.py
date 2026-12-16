"""Unit Tests for Allocation and Consolidation Algorithm Implementations."""

from optimization.algorithms.bfd import BFDOptimizer
from optimization.algorithms.ffd import FFDOptimizer
from optimization.algorithms.predictive import PredictiveEnergyAwareOptimizer
from optimization.algorithms.static import StaticAllocationOptimizer
from optimization.algorithms.threshold import ThresholdConsolidationOptimizer
from simulation.energy.power_models import HostPowerState
from simulation.models.cluster import DataCenterCluster
from simulation.models.vm import VirtualMachine


def test_static_optimizer_no_actions() -> None:
    cluster = DataCenterCluster.create(size=3)
    vm1 = VirtualMachine(vm_id="vm_01", requested_cpu=0.3, requested_memory=0.3)
    cluster.get_host("host_000").allocate_vm(vm1)

    opt = StaticAllocationOptimizer()
    plan = opt.optimize_step(cluster, step_index=0, vms={"vm_01": vm1})

    assert plan.migrations == []
    assert plan.transitions == []
    assert plan.execution_time_ms >= 0.0


def test_ffd_optimizer_consolidation() -> None:
    # 3 hosts, 2 small VMs initially placed on separate hosts (host_000 and host_001)
    cluster = DataCenterCluster.create(size=3)
    vm1 = VirtualMachine(vm_id="vm_01", requested_cpu=0.25, requested_memory=0.2, current_cpu_utilization=0.5)
    vm2 = VirtualMachine(vm_id="vm_02", requested_cpu=0.25, requested_memory=0.2, current_cpu_utilization=0.5)

    cluster.get_host("host_000").allocate_vm(vm1)
    cluster.get_host("host_001").allocate_vm(vm2)

    opt = FFDOptimizer()
    vms = {"vm_01": vm1, "vm_02": vm2}
    plan = opt.optimize_step(cluster, step_index=0, vms=vms)

    # FFD should pack both VMs onto host_000, leaving host_001 and host_002 empty (STANDBY)
    # vm_02 should migrate from host_001 to host_000
    assert any(m.vm_id == "vm_02" and m.target_host_id == "host_000" for m in plan.migrations)
    # host_001 and host_002 should transition to STANDBY
    standby_host_ids = [t.host_id for t in plan.transitions if t.target_state == HostPowerState.STANDBY]
    assert "host_002" in standby_host_ids


def test_bfd_optimizer_tightest_fit() -> None:
    cluster = DataCenterCluster.create(size=3)
    # host_000 has 0.7 used (0.3 avail), host_001 has 0.5 used (0.5 avail)
    h0 = cluster.get_host("host_000")
    h1 = cluster.get_host("host_001")
    dummy1 = VirtualMachine(vm_id="d1", requested_cpu=0.7, requested_memory=0.5)
    dummy2 = VirtualMachine(vm_id="d2", requested_cpu=0.5, requested_memory=0.5)
    h0.allocate_vm(dummy1)
    h1.allocate_vm(dummy2)

    # Candidate VM needs 0.25 CPU
    # Fits on host_000 (residual: 0.3 - 0.25 = 0.05) and host_001 (residual: 0.5 - 0.25 = 0.25)
    # BFD must select host_000 (tightest fit)
    vm_cand = VirtualMachine(vm_id="cand", requested_cpu=0.25, requested_memory=0.2, assigned_host_id="host_002")
    cluster.get_host("host_002").allocate_vm(vm_cand)

    opt = BFDOptimizer()
    vms = {"d1": dummy1, "d2": dummy2, "cand": vm_cand}
    plan = opt.optimize_step(cluster, step_index=0, vms=vms)

    # cand should migrate to host_000
    mig = next((m for m in plan.migrations if m.vm_id == "cand"), None)
    assert mig is not None
    assert mig.target_host_id == "host_000"


def test_threshold_optimizer_hotspot_relief() -> None:
    cluster = DataCenterCluster.create(size=2)
    h0 = cluster.get_host("host_000")

    # host_000 is overutilized at 90% (upper threshold 80%)
    vm1 = VirtualMachine(vm_id="vm_hot", requested_cpu=0.5, requested_memory=0.2, current_cpu_utilization=1.8)
    h0.allocate_vm(vm1)  # 0.5 * 1.8 = 0.90 utilization

    opt = ThresholdConsolidationOptimizer(upper_threshold=0.80, lower_threshold=0.20)
    vms = {"vm_hot": vm1}
    plan = opt.optimize_step(cluster, step_index=0, vms=vms)

    # Hotspot vm_hot must be migrated to host_001
    assert any(m.vm_id == "vm_hot" and m.target_host_id == "host_001" for m in plan.migrations)


def test_predictive_optimizer_anti_thrashing_gate() -> None:
    # Test that proposed optimizer rejects migration if projected energy savings do not exceed migration cost
    cluster = DataCenterCluster.create(size=2)
    h0 = cluster.get_host("host_000")

    # Suppose idle power saving is tiny (e.g. 0.01 W difference), while migration cost is high
    h0.p_idle_watts = 10.0
    h0.p_standby_watts = 9.99  # negligible saving of 0.01W

    vm1 = VirtualMachine(vm_id="vm_01", requested_cpu=0.1, requested_memory=0.1, current_cpu_utilization=0.5)
    h0.allocate_vm(vm1)

    opt = PredictiveEnergyAwareOptimizer(
        migration_penalty_factor=2.0,
        migration_energy_kwh=0.01,  # high migration cost
        horizon_hours=0.25,
    )
    vms = {"vm_01": vm1}
    plan = opt.optimize_step(cluster, step_index=0, vms=vms)

    # Anti-thrashing gate should reject the migration
    assert len(plan.migrations) == 0


def test_predictive_optimizer_higher_penalty_reduces_migration_churn() -> None:
    def build_plan(penalty_factor: float) -> list:
        cluster = DataCenterCluster.create(size=2)
        target = cluster.get_host("host_000")
        source = cluster.get_host("host_001")
        target_vm = VirtualMachine(
            vm_id="target",
            requested_cpu=0.6,
            requested_memory=0.5,
            current_cpu_utilization=0.8,
        )
        source_vm = VirtualMachine(
            vm_id="source",
            requested_cpu=0.1,
            requested_memory=0.1,
            current_cpu_utilization=0.5,
        )
        target.allocate_vm(target_vm)
        source.allocate_vm(source_vm)
        optimizer = PredictiveEnergyAwareOptimizer(
            migration_penalty_factor=penalty_factor,
            migration_energy_kwh=0.006,
        )
        return optimizer.optimize_step(
            cluster,
            step_index=0,
            vms={"target": target_vm, "source": source_vm},
        ).migrations

    original_plan = build_plan(1.25)
    optimized_plan = build_plan(3.0)

    assert [action.vm_id for action in original_plan] == ["source"]
    assert optimized_plan == []


def test_predictive_optimizer_uses_configured_default_penalty() -> None:
    assert PredictiveEnergyAwareOptimizer().migration_penalty_factor == 2.5


def test_predictive_optimizer_proactive_wakeup() -> None:
    cluster = DataCenterCluster.create(size=2)
    h0 = cluster.get_host("host_000")
    h1 = cluster.get_host("host_001")
    h1.state = HostPowerState.STANDBY

    # Suppose h0 has high P90 load of 0.92 (> 0.85 safety threshold)
    vm1 = VirtualMachine(vm_id="vm_surge", requested_cpu=0.8, requested_memory=0.5, current_cpu_utilization=1.0)
    h0.allocate_vm(vm1)

    opt = PredictiveEnergyAwareOptimizer(sla_target_headroom=0.85)
    # Pass forecasted P90 = 0.90
    context = {"forecasts": {"p50": {"vm_surge": 0.8}, "p90": {"vm_surge": 0.92}}}

    vms = {"vm_surge": vm1}
    plan = opt.optimize_step(cluster, step_index=0, vms=vms, workload_context=context)

    # Should proactively plan to wake host_001
    assert any(t.host_id == "host_001" and t.target_state == HostPowerState.ACTIVE for t in plan.transitions)
