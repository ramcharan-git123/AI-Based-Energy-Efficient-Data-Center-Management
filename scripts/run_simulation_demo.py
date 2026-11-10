"""Demonstration Simulation Script.

Executes a deterministic demonstration run of the Virtual Data Center Simulation
Engine using verified SPECpower server curves, dynamic VM loads, host state
transitions (Standby), and VM migrations.

Saves step-by-step metrics and summary KPIs to reports/simulation_demo/.
"""

import json
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from backend.app.core.config import WORKSPACE_ROOT, settings  # noqa: E402
from ml.data.specpower_loader import get_server_power_profile  # noqa: E402
from simulation.core import DataCenterSimulator  # noqa: E402
from simulation.energy.power_models import HostPowerState  # noqa: E402
from simulation.models.cluster import DataCenterCluster  # noqa: E402
from simulation.models.vm import VirtualMachine  # noqa: E402


def run_demo() -> None:
    print("=" * 75)
    print("STARTING VIRTUAL DATA CENTER SIMULATION DEMONSTRATION (MODULE 3)")
    print("=" * 75)

    out_dir = WORKSPACE_ROOT / "reports" / "simulation_demo"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load verified Dell PowerEdge R640 SPECpower profile
    specpower_csv = settings.get_dataset_file("specpower_results")
    profile = get_server_power_profile(specpower_csv, "R640")
    print(f"Server Hardware Profile: {profile.system_name} ({profile.total_cores} Cores)")
    print(
        f"Verified Power Curve: Active Idle = {profile.active_idle_watts}W | 100% Load = {profile.load_watts[100]}W"
    )

    # 2. Build 10-host cluster
    cluster = DataCenterCluster.create(
        size=10,
        cpu_capacity=1.0,
        memory_capacity=1.0,
        power_profile=profile,
        initial_state=HostPowerState.ACTIVE,
    )
    sim = DataCenterSimulator(
        cluster=cluster,
        time_step_seconds=300,  # 5-minute steps
        random_seed=42,
    )
    print(f"Created virtual data center cluster with {cluster.total_hosts} hosts.")

    # 3. Allocate 30 initial VMs across hosts
    print("\nAllocating 30 VMs across cluster hosts...")
    for idx in range(30):
        vm = VirtualMachine(
            vm_id=f"vm_{idx:03d}",
            requested_cpu=0.15,  # 15% of host capacity
            requested_memory=0.10,  # 10% of host RAM
            current_cpu_utilization=0.40,  # Initial 40% load
        )
        # Distribute across hosts (3 VMs per host on first 10 hosts)
        target_h = f"host_{idx % 10:03d}"
        success = sim.allocate_vm(vm, target_host_id=target_h)
        assert success, f"Failed to allocate VM {vm.vm_id}"

    print(
        f"Allocated {cluster.total_vms_count} VMs. Initial Power: {cluster.total_power_watts():.2f} W"
    )

    # 4. Load dynamic workload trace from Track B processed dataset
    workload_path = (
        WORKSPACE_ROOT / "data" / "processed" / "track_b_workload_features_sample.parquet"
    )
    if workload_path.exists():
        df_workload = pd.read_parquet(workload_path)
        unique_vms = list(df_workload["vm_id"].unique())
        print(f"Loaded dynamic workload trace with {len(unique_vms)} VMs.")
    else:
        df_workload = pd.DataFrame()
        unique_vms = []

    # 5. Execute 30-step simulation
    print("\nExecuting 30-step discrete simulation loop (2.5 simulated hours)...")
    for step in range(30):
        # Update VM loads from trace if available
        load_updates = {}
        if not df_workload.empty:
            step_slice = df_workload[df_workload["step_index"] == (step % 5)]
            for i in range(30):
                mapped_vm = unique_vms[i % len(unique_vms)]
                match = step_slice[step_slice["vm_id"] == mapped_vm]
                if not match.empty:
                    load_updates[f"vm_{i:03d}"] = float(match["avg_cpu"].iloc[0]) / 100.0
                else:
                    load_updates[f"vm_{i:03d}"] = 0.25 + (step % 4) * 0.15
        else:
            for i in range(30):
                load_updates[f"vm_{i:03d}"] = 0.20 + (i % 5) * 0.12

        # At step 10: Perform VM migrations (consolidate from host_008 and host_009 onto host_000..host_004)
        if step == 10:
            print(
                " -> [Step 10] Triggering consolidation migrations away from host_008 and host_009..."
            )
            sim.migrate_vm("vm_008", "host_000", reason="consolidation")
            sim.migrate_vm("vm_018", "host_001", reason="consolidation")
            sim.migrate_vm("vm_028", "host_002", reason="consolidation")
            sim.migrate_vm("vm_009", "host_003", reason="consolidation")
            sim.migrate_vm("vm_019", "host_004", reason="consolidation")
            sim.migrate_vm("vm_029", "host_000", reason="consolidation")

        # At step 12: Transition empty hosts (host_008, host_009) to STANDBY
        if step == 12:
            print(
                " -> [Step 12] Transitioning empty host_008 and host_009 into STANDBY (power drop)..."
            )
            sim.transition_host("host_008", HostPowerState.STANDBY)
            sim.transition_host("host_009", HostPowerState.STANDBY)

        m = sim.step(vm_load_updates=load_updates)

        if step % 5 == 0 or step == 29:
            print(
                f" Step {m.step_index:02d} ({m.sim_time_seconds / 60:.0f}m): "
                f"Power = {m.instantaneous_power_watts:7.1f}W | "
                f"Cum Energy = {m.cumulative_energy_kwh:6.4f} kWh | "
                f"Active = {m.active_hosts}/{cluster.total_hosts} | "
                f"Standby = {m.standby_hosts} | "
                f"Mean CPU = {m.mean_cpu_utilization * 100:5.1f}%"
            )

    # 6. Save demo artifacts
    df_metrics = sim.get_metrics_dataframe()
    parquet_path = out_dir / "simulation_demo_metrics.parquet"
    df_metrics.to_parquet(parquet_path, index=False)

    summary = sim.get_summary()
    summary["power_profile_used"] = {
        "system": profile.system_name,
        "vendor": profile.vendor,
        "active_idle_watts": profile.active_idle_watts,
        "peak_watts": profile.load_watts[100],
    }
    json_path = out_dir / "simulation_demo_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 75)
    print("SIMULATION DEMONSTRATION COMPLETE")
    print(f"Metrics Parquet: {parquet_path} ({parquet_path.stat().st_size / 1024:.2f} KB)")
    print(f"Summary JSON:    {json_path}")
    print(f"Total Cumulative Energy: {summary['total_energy_kwh']:.4f} kWh")
    print(f"Successful Migrations:   {summary['total_successful_migrations']}")
    print(f"State Transitions:       {summary['total_state_transitions']}")
    print("=" * 75)


if __name__ == "__main__":
    run_demo()
