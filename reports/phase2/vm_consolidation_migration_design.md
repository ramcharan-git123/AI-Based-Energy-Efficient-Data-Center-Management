# Phase 2 Task 9: VM Consolidation, Migration & Host Lifecycle Integration Design

- **Generated (UTC):** `2026-12-13T04:57:55.816145+00:00`
- **Source Script:** `scripts/run_phase2_migration_integration.py`
- **Git Commit:** `162fb492b50ec989ecee0d84812e78d5679d7d2b`
- **Random Seed:** `42`

## 1. Architectural Separation of Concerns

Task 9 integrates Task 7's unified forecasting/anomaly interface and Task 8's `UncertaintyAnomalyOptimizer` with the existing `DataCenterSimulator`, `AllocationManager`, and `HostServer` state machine through a modular orchestration layer (`optimization/migration/`) without duplicating migration mechanics, host state machines, or energy models:

| Component | Module | Responsibility |
| :--- | :--- | :--- |
| **Forecast & Anomaly Guard** | `optimization/migration/forecast_guard.py` (`ForecastContextBuilder`) | Retrieves Task 7 `h=1, 3, 6` forecasts, calibrated intervals, and Task 6 causal anomaly signals; checks timestamp alignment (stale detection), numerical finiteness, and interval ordering (`0 <= lower <= upper <= 100`); blocks aggressive consolidation on missing/stale/invalid forecasts while logging `ForecastAuditEvent`. |
| **Optimization Decision** | `optimization/algorithms/uncertainty_anomaly.py` (`UncertaintyAnomalyOptimizer`) | Reuses Task 8's validation-tuned greedy per-step multi-objective heuristic with consistent 30-minute `E_win,ref` energy normalization (no duplicate optimizer). |
| **Safe Migration Manager** | `optimization/migration/manager.py` (`SafeMigrationManager`) | Validates source/destination existence, `ACTIVE`-only target state, separate CPU (`1.5x`) and RAM (`1.0x`) capacities, conservative safe CPU headroom, duplicate-in-step & cooldown guards, and migration benefit; executes via `DataCenterSimulator.migrate_vm()`, verifies atomic rollback on failure, asserts VM conservation, and logs `MigrationEvent`. |
| **Host Lifecycle Manager** | `optimization/migration/lifecycle.py` (`HostLifecycleManager`) | Coordinates wake-ups (`STARTING` 60s latency respected) and post-evacuation power-downs (`STANDBY`, `LOW_POWER`, or `OFF`) via `DataCenterSimulator.transition_host()`, strictly rejecting non-empty host transitions and unbeneficial power-downs while logging `HostLifecycleEvent`. |
| **Closed-Loop Orchestrator** | `optimization/migration/orchestrator.py` (`ConsolidationOrchestrator`) | Orchestrates the causal step loop (`observe(t) -> validate_forecasts(t) -> optimize(t) -> wakeups -> safe_migrations -> powerdowns -> verify_invariants -> execute_realized(t+1)`) and emits Task 8-aligned energy, running/effective power, migration, consolidation, and safety metrics. |

## 2. 14-Step Safe Migration Validation & Rollback Workflow

Every proposed `MigrationAction(vm_id, source_host_id, target_host_id, reason)` passes through 14 explicit verification and accounting steps:
1. Identify and verify `source_host_id` exists in the cluster (`invalid_source_host`).
2. Verify `vm_id` is currently allocated on `source_host_id` (`vm_not_on_source_host`).
3. Reject self-migrations (`source_equals_target`) and duplicate migrations of the same VM within the same step (`duplicate_migration_in_step`).
4. Enforce per-VM anti-ping-pong cooldown (`cooldown_steps = 2`, waived only for emergency overload relief; `cooldown_active`).
5. Reject routine consolidation of VMs with stale or numerically invalid forecasts (`invalid_forecast_data`).
6. Verify `target_host_id` exists (`invalid_destination_host`) and is strictly `ACTIVE`, distinguishing `STARTING` (`destination_starting`) from `STANDBY`/`LOW_POWER`/`OFF` (`destination_inactive`).
7. Enforce destination physical CPU allocation limit (`<= 1.5 * 56 = 84 vCPU`, `cpu_capacity_exceeded`).
8. Enforce destination physical RAM allocation limit with strict zero overcommit (`<= 192 GB`, `ram_capacity_exceeded`).
9. Enforce conservative multi-horizon uncertainty + anomaly safe CPU headroom (`<= cpu_safety_margin * 56`, `insufficient_safe_headroom`).
10. Estimate 30-minute net migration savings vs. `0.0005 kWh` migration energy overhead and fail safely when expected savings are zero, negative, or unavailable (`unbeneficial_migration`).
11. Execute live migration via `DataCenterSimulator.migrate_vm()` after snapshotting source and target CPU/RAM allocations.
12. On any execution failure or partial mid-flight exception, restore exclusive source-host residency across all partial-failure states, verify exact CPU/RAM accounting restoration, charge `0.0 kWh`, and raise `InvariantViolationError` if restoration fails (`rollback_verified`).
13. Verify cluster-wide VM conservation (`simulator.verify_vm_conservation(...)`) and synchronize optimizer cooldown state strictly to executed migrations.
14. Record execution latency, exact charged migration energy (`0.0005 kWh` once per successful migration), uncertainty width, anomaly severity, and rejection reason in `MigrationEvent`.

## 3. Hardware & Explicit Simulation Assumptions

- **Measured SPECpower_ssj2008 (Dell PowerEdge R640, CSV Row 181):** `56` cores, `192 GB` RAM, `55.0 W` idle, `469.0 W` peak, 11-point measured curve.
- **Configurable Simulation Assumptions (NOT measured SPECpower):** Standby `9.5 W`, Low-Power `12.0 W`, Startup `60.0 s` (`STARTING` state blocks placement), Shutdown `5.0 s`, Live Migration `0.0005 kWh` per successful migration, CPU overcommit `1.50x`, RAM overcommit `1.00x` (provisioned static RAM metadata; no dynamic RAM telemetry).
