# Phase 2 Task 9: Host Lifecycle & Energy Analysis

- **Generated (UTC):** `2026-12-13T04:57:55.816145+00:00`
- **Source Script:** `scripts/run_phase2_migration_integration.py`
- **Git Commit:** `162fb492b50ec989ecee0d84812e78d5679d7d2b`
- **Test Trace:** Real Azure 2019 Cohort B Test (`steps 377..439`, 63 steps = `5.25 h`, 14 Dell PowerEdge R640 hosts, 195 VMs)

## 1. Idle Power-State Policy Comparison (`STANDBY` vs. `LOW_POWER` vs. `OFF`)

All three runs use identical initial placement, forecasts, migrations, and the verified Dell PowerEdge R640 active power curve (`55 W` idle / `469 W` peak), varying only the target inactive state for evacuated empty hosts under the explicit simulation assumptions (`STANDBY = 9.5 W`, `LOW_POWER = 12.0 W`, `OFF = 0.0 W`, `shutdown = 5 s`, `migration = 0.0005 kWh`):

| Target Idle State | Assumed Idle State Power (W) | Running Energy (kWh) | Migration Energy (kWh) | Transition Energy (kWh) | Total Energy (kWh) | Energy Red. vs Static | Avg Run Power (W) | Eff. Total Power (W) | Evacuated Hosts | Final Inactive Hosts |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `STANDBY` | `9.5` | `8.298833` | `0.042000` | `0.000458` | `8.341291` | `+23.91%` | `1580.73` | `1588.82` | `6` | `6` |
| `LOW_POWER` | `12.0` | `8.375160` | `0.042000` | `0.000009` | `8.417169` | `+23.22%` | `1595.27` | `1603.27` | `6` | `6` |
| `OFF` | `0.0` | `8.009162` | `0.042000` | `0.000458` | `8.051620` | `+26.55%` | `1525.55` | `1533.64` | `6` | `6` |

## 2. Energy Accounting & Transition Cost Breakdown

- **Exact Energy Conservation Verified:** Across every scenario and lifecycle policy, `running_energy_kwh + migration_energy_kwh + transition_energy_kwh == total_energy_kwh` holds to `<= 2e-6 kWh`, confirming zero double-counting of shutdown transition intervals or migration overhead.
- **Running vs. Effective Total Power:** Across Cohort B (`84` migrations = `0.0420 kWh` migration energy), effective total power exceeds steady-state running power by exactly `~8.09 W` (`(0.0420 + 0.00046) * 1000 / 5.25 h`), reconciling `E_total / 5.25 h` transparently.
- **Operational Trade-off & Simulator Assumptions (`STANDBY` vs. `LOW_POWER` vs. `OFF`):** Powering evacuated hosts fully `OFF` (`0.0 W`) saves an additional `~0.29 kWh` over `5.25 h` relative to `STANDBY` (`9.5 W`) when no wake-ups occur. **Important Simulator Assumption Note:** In the current simulator (`simulation/energy/power_models.py:175-198`), both `STANDBY -> ACTIVE` and `OFF -> ACTIVE` share the exact same configurable startup assumption (`60.0 s` latency at `469 W` peak = `0.00782 kWh` per startup), whereas `LOW_POWER <-> ACTIVE` uses a fast `0.1 s` transition assumption (`55 W` idle). These latencies and powers are explicit configurable simulator assumptions—not measured hardware behavior—so any real-hardware wake-up speed advantage of `STANDBY` over `OFF` is not differentiated in this model.
- **Startup Latency Verification:** Scenario B2 confirms that waking a `STANDBY` host transitions it into `HostPowerState.STARTING` for `60 s`, during which `SafeMigrationManager` rejects any placement with `destination_starting`, charging exact boot energy once during `simulator.step()` before transitioning the host to `ACTIVE` on the next step.
