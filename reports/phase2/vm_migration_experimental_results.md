# Phase 2 Task 9: VM Migration & Consolidation Integration Experimental Results

- **Generated (UTC):** `2026-12-13T04:57:55.816145+00:00`
- **Source Script:** `scripts/run_phase2_migration_integration.py`
- **Git Commit:** `162fb492b50ec989ecee0d84812e78d5679d7d2b`
- **Random Seed:** `42`

Real Azure 2019 trace scenarios (A, B1, C, D, E) are explicitly distinguished from controlled software-verification simulations (B2, F, G).

## 1. Real Azure 2019 Trace Scenarios (A, B1, C, D, E)

| Scenario | Trace Source & Steps | Optimizer | Energy (kWh) | Energy Red. vs Static | Avg Run Power (W) | Eff. Total Power (W) | Attempts / Exec / Rej | Evacuated Hosts | Mean Active Hosts | CPU SLA Viol. | Safety Viol. |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| A (Cohort A) | Azure Cohort A `377..439` (63 steps) | Uncertainty-Aware Anomaly-Informed (Proposed) | `8.1207` | `+21.25%` | `1534.68` | `1546.81` | `126 / 126 / 0` | `9` | `13.14` | `0` | `0` |
| A (Cohort B) | Azure Cohort B `377..439` (63 steps) | Uncertainty-Aware Anomaly-Informed (Proposed) | `8.3413` | `+23.91%` | `1580.73` | `1588.82` | `84 / 84 / 0` | `6` | `8.19` | `0` | `0` |
| B1 (Rising) | Azure Cohort B `414..425` (12 steps) | Uncertainty-Aware Anomaly-Informed (Proposed) | `1.7095` | `+18.50%` | `1664.03` | `1709.49` | `90 / 90 / 0` | `6` | `9.00` | `0` | `0` |
| C (Decreasing) | Azure Cohort B `400..411` (12 steps) | Uncertainty-Aware Anomaly-Informed (Proposed) | `1.6278` | `+21.38%` | `1579.80` | `1627.76` | `95 / 95 / 0` | `6` | `8.42` | `0` | `0` |
| D (Burst — Proposed) | Azure Cohort B `418..428` (11 steps, burst @423) | Uncertainty-Aware Anomaly-Informed (Proposed) | `1.5841` | `+17.88%` | `1674.75` | `1728.16` | `97 / 97 / 0` | `6` | `9.09` | `0` | `0` |
| D (Burst — BFD) | Azure Cohort B `418..428` (11 steps, burst @423) | Best Fit Decreasing (BFD) | `1.4900` | `+22.75%` | `1579.17` | `1625.49` | `84 / 84 / 0` | `6` | `8.00` | `0` | `0` |
| E (Anomaly ON) | Azure Cohort B `388..399` (12 steps, 95 flags) | Uncertainty-Aware Anomaly-Informed (Proposed) | `1.7033` | `+18.38%` | `1650.84` | `1703.29` | `104 / 104 / 0` | `6` | `9.00` | `0` | `0` |
| E (Anomaly OFF) | Azure Cohort B `388..399` (12 steps, 95 flags) | Uncertainty-Aware Anomaly-Informed (Proposed) | `1.6303` | `+21.88%` | `1581.84` | `1630.30` | `96 / 96 / 0` | `6` | `8.25` | `0` | `0` |

### Scenario D — Burst Comparison Analysis (Proposed vs. BFD, Real Azure Cohort B `418..428`)

- **Energy & Migration Delta (Proposed minus BFD):** Energy `+0.0941 kWh` (`1.5841` vs `1.4900 kWh`), Migrations `+13` (`97` vs `84`), Mean Active Hosts `+1.09` (`9.09` vs `8.00`).
- **Why Proposed Consumed More Energy Than BFD:** Starting from identical distributed placement on step `418`, BFD immediately packed all VMs to the `8`-host RAM floor on step `418` (`max_migrations_per_vm = 1`). In contrast, Proposed retained anomalous hosts open longer across the burst window due to `anomaly_drop_hold` and `cooldown_steps = 2`, and re-migrated some VMs up to `3` times. Because strict `192 GB` RAM limits already kept CPU headroom below saturation, both methods achieved `0` CPU SLA violations in this RAM-bound workload. Proposed is therefore **not** universally superior to BFD on raw short-window energy in RAM-bound regimes.

### Scenario E — Honest Anomaly Conservatism Comparison (Real Azure Cohort B `388..399`)

- **Anomaly-Aware ON (`use_anomaly=True`):** Energy `1.7033 kWh` (`+18.38%` vs Static), `104` migrations, `9.00` mean active hosts, `0` CPU SLA violations.
- **Anomaly-Aware OFF (`use_anomaly=False`):** Energy `1.6303 kWh` (`+21.88%` vs Static), `96` migrations, `8.25` mean active hosts, `0` CPU SLA violations.
- **Delta (ON minus OFF):** Energy `+0.0730 kWh`, Migrations `+8`, Mean Hosts `+0.75`. Under the 95-flag peak anomaly window, conservative anomaly drop-hold defers aggressive host evacuations, trading a small measurable energy increment for conservative headroom stability.

## 2. Controlled Software-Verification Simulations (B2, F, G — Synthetic / Fault-Injected)

> **Labeling Notice:** Scenarios B2, F, and G are **controlled simulations** designed to test host startup latency, migration failure rollback, and insufficient-capacity rejection; they must not be interpreted as real-world Azure accuracy.

### Scenario B2 — Tight-Headroom Rising Workload Host Activation (Controlled)

- **Setup:** 6 R640 hosts (`4 ACTIVE` + `2 STANDBY` reserves), 16 VMs ramping `40% -> 92%` CPU across 6 steps.
- **Observed Behavior:** Host startups executed = `2`, steps with hosts in `STARTING` (60s latency) = `1`, final active hosts = `6`, overload-relief migrations executed = `4`, inactive/STARTING host VM violations = `0`, VM conservation violations = `0`.

### Scenario F — Migration Failure, Invalid Destinations & Atomic Rollback (Controlled)

- **Attempts / Executed / Rejected / Failed:** `5 / 0 / 4 / 1`.
- **Rejection Reasons Recorded:** `{'destination_inactive': 1, 'destination_starting': 1, 'execution_failed_rolled_back': 1, 'invalid_destination_host': 1, 'ram_capacity_exceeded': 1}`.
- **Non-Empty Shutdown Attempt:** status=`rejected`, reason=`non_empty_host_transition_rejected`.
- **Integrity Verification:** `rollback_verified = True`, `vm_conservation_verified = True`, migration energy charged = `0.000000 kWh` (zero energy billed on rejected/failed migrations).

### Scenario G — Insufficient Destination Capacity (Controlled)

- **Setup:** 3 R640 hosts each packed to `168 / 192 GB` RAM (`56 GB` VMs; zero destination has `56 GB` free).
- **Observed Behavior:** Executed migrations = `0`, explicit probe rejection reason = `ram_capacity_exceeded`, unplaced VMs = `0`, VM conservation violations = `0`.
