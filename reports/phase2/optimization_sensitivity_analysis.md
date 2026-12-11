# Phase 2 Task 8: Validation-Only Parameter Sensitivity Analysis

- **Generated (UTC):** `2026-12-11T17:38:32.614781+00:00`
- **Source Script:** `scripts/run_phase2_multi_objective_optimization.py`
- **Git Commit:** `3472844b03ee5ca80437f320b26e7c98fd489c48`
- **Evaluation Split:** Strictly **Validation (`steps 251..307`)** — Test data (`377..439`) was completely untouched.

## Cohort A (Representative Workload) (`22` R640 Hosts)

### CPU Safety Margin (`cpu_safety_margin`)

| Safety Margin | Total Energy (kWh) | Energy Red. (%) | CPU SLA Viol. | Mean Active Hosts | Migrations | Transitions | Scalarized Fitness |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.70` | `7.4450` | `+20.93%` | `0` | `13.14` | `124` | `9` | `0.4401` |
| `0.75` | `7.4450` | `+20.93%` | `0` | `13.14` | `124` | `9` | `0.4401` |
| `0.80` | `7.4450` | `+20.93%` | `0` | `13.14` | `124` | `9` | `0.4401` |
| `0.85` | `7.4450` | `+20.93%` | `0` | `13.14` | `124` | `9` | `0.4401` |
| `0.90` | `7.4450` | `+20.93%` | `0` | `13.14` | `124` | `9` | `0.4401` |
| `0.95` | `7.4450` | `+20.93%` | `0` | `13.14` | `124` | `9` | `0.4401` |

### Anomaly Risk Threshold (`anomaly_risk_threshold`)

| Anom. Threshold | Total Energy (kWh) | Energy Red. (%) | CPU SLA Viol. | Mean Active Hosts | Migrations | Transitions | Scalarized Fitness |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.20` | `7.7129` | `+18.09%` | `0` | `14.30` | `136` | `9` | `0.4610` |
| `0.30` | `7.4482` | `+20.90%` | `0` | `13.32` | `132` | `9` | `0.4439` |
| `0.40` | `7.4450` | `+20.93%` | `0` | `13.14` | `124` | `9` | `0.4401` |
| `0.50` | `7.4540` | `+20.84%` | `0` | `13.12` | `124` | `9` | `0.4404` |
| `0.65` | `7.4980` | `+20.37%` | `0` | `13.11` | `130` | `9` | `0.4443` |
| `0.80` | `7.4980` | `+20.37%` | `0` | `13.11` | `130` | `9` | `0.4443` |

### Host Consolidation Threshold (`consolidation_threshold`)

| Consol. Threshold | Total Energy (kWh) | Energy Red. (%) | CPU SLA Viol. | Mean Active Hosts | Migrations | Transitions | Scalarized Fitness |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.15` | `7.4450` | `+20.93%` | `0` | `13.14` | `124` | `9` | `0.4401` |
| `0.25` | `7.4450` | `+20.93%` | `0` | `13.14` | `124` | `9` | `0.4401` |
| `0.35` | `7.4450` | `+20.93%` | `0` | `13.14` | `124` | `9` | `0.4401` |
| `0.45` | `7.4450` | `+20.93%` | `0` | `13.14` | `124` | `9` | `0.4401` |
| `0.55` | `7.4450` | `+20.93%` | `0` | `13.14` | `124` | `9` | `0.4401` |
| `0.65` | `7.4450` | `+20.93%` | `0` | `13.14` | `124` | `9` | `0.4401` |

### Migration Penalty Factor (`migration_penalty_factor`)

| Mig. Penalty | Total Energy (kWh) | Energy Red. (%) | CPU SLA Viol. | Mean Active Hosts | Migrations | Transitions | Scalarized Fitness |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.50` | `7.4450` | `+20.93%` | `0` | `13.14` | `124` | `9` | `0.4401` |
| `1.00` | `7.4450` | `+20.93%` | `0` | `13.14` | `124` | `9` | `0.4401` |
| `1.25` | `7.4450` | `+20.93%` | `0` | `13.14` | `124` | `9` | `0.4401` |
| `1.50` | `7.4450` | `+20.93%` | `0` | `13.14` | `124` | `9` | `0.4401` |
| `2.00` | `7.4450` | `+20.93%` | `0` | `13.14` | `124` | `9` | `0.4401` |
| `3.00` | `7.4450` | `+20.93%` | `0` | `13.14` | `124` | `9` | `0.4401` |

### Energy vs. SLA Weight Trade-Off `(w_energy, w_sla)`

> **Methodological Caution (Non-Comparable Cross-Weight Fitness):** Scalarized fitness values computed under different `(w_energy, w_sla)` weight vectors are **not directly comparable**, because changing weights changes the mathematical objective function itself. When `CPU SLA Viol. = 0`, lowering `w_energy` mechanically reduces `Scalarized Fitness` even if operational placements are identical. Compare **physical metrics** (Energy, SLA violations, Active Hosts, Migrations) across rows — do **not** interpret a lower fitness under a smaller `w_energy` as an operational improvement.

| `(w_energy, w_sla)` | Total Energy (kWh) | Energy Red. (%) | CPU SLA Viol. | Mean Active Hosts | Migrations | Transitions | Scalarized Fitness (Not Cross-Row Comparable) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `(0.60, 0.10)` | `7.4144` | `+21.26%` | `0` | `13.14` | `124` | `9` | `0.5963` |
| `(0.50, 0.20)` | `7.4236` | `+21.16%` | `0` | `13.14` | `124` | `9` | `0.5180` |
| `(0.40, 0.30)` | `7.4450` | `+20.93%` | `0` | `13.14` | `124` | `9` | `0.4401` |
| `(0.30, 0.40)` | `7.4342` | `+21.05%` | `0` | `13.14` | `124` | `9` | `0.3607` |
| `(0.20, 0.50)` | `7.4342` | `+21.05%` | `0` | `13.14` | `124` | `9` | `0.2817` |
| `(0.10, 0.60)` | `7.6973` | `+18.25%` | `0` | `14.11` | `104` | `8` | `0.2007` |

## Cohort B (High-CPU & Bursty Workload) (`14` R640 Hosts)

### CPU Safety Margin (`cpu_safety_margin`)

| Safety Margin | Total Energy (kWh) | Energy Red. (%) | CPU SLA Viol. | Mean Active Hosts | Migrations | Transitions | Scalarized Fitness |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.70` | `7.8370` | `+22.68%` | `0` | `8.46` | `90` | `6` | `0.4363` |
| `0.75` | `7.7551` | `+23.49%` | `0` | `8.26` | `87` | `6` | `0.4302` |
| `0.80` | `7.7551` | `+23.49%` | `0` | `8.26` | `87` | `6` | `0.4302` |
| `0.85` | `7.7574` | `+23.47%` | `0` | `8.26` | `87` | `6` | `0.4303` |
| `0.90` | `7.7595` | `+23.45%` | `0` | `8.26` | `87` | `6` | `0.4304` |
| `0.95` | `7.7595` | `+23.45%` | `0` | `8.26` | `87` | `6` | `0.4304` |

### Anomaly Risk Threshold (`anomaly_risk_threshold`)

| Anom. Threshold | Total Energy (kWh) | Energy Red. (%) | CPU SLA Viol. | Mean Active Hosts | Migrations | Transitions | Scalarized Fitness |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.20` | `8.2485` | `+18.62%` | `0` | `9.40` | `91` | `6` | `0.4598` |
| `0.30` | `7.8723` | `+22.34%` | `0` | `8.53` | `96` | `6` | `0.4412` |
| `0.40` | `7.7551` | `+23.49%` | `0` | `8.26` | `87` | `6` | `0.4302` |
| `0.50` | `7.7551` | `+23.49%` | `0` | `8.26` | `87` | `6` | `0.4302` |
| `0.65` | `7.7625` | `+23.42%` | `0` | `8.28` | `88` | `6` | `0.4311` |
| `0.80` | `7.7625` | `+23.42%` | `0` | `8.28` | `88` | `6` | `0.4311` |

### Host Consolidation Threshold (`consolidation_threshold`)

| Consol. Threshold | Total Energy (kWh) | Energy Red. (%) | CPU SLA Viol. | Mean Active Hosts | Migrations | Transitions | Scalarized Fitness |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.15` | `8.9722` | `+11.48%` | `0` | `11.18` | `43` | `3` | `0.4662` |
| `0.25` | `7.7551` | `+23.49%` | `0` | `8.26` | `87` | `6` | `0.4302` |
| `0.35` | `7.7551` | `+23.49%` | `0` | `8.26` | `87` | `6` | `0.4302` |
| `0.45` | `7.7491` | `+23.55%` | `0` | `8.23` | `93` | `6` | `0.4327` |
| `0.55` | `7.7491` | `+23.55%` | `0` | `8.23` | `93` | `6` | `0.4327` |
| `0.65` | `7.7491` | `+23.55%` | `0` | `8.23` | `93` | `6` | `0.4327` |

### Migration Penalty Factor (`migration_penalty_factor`)

| Mig. Penalty | Total Energy (kWh) | Energy Red. (%) | CPU SLA Viol. | Mean Active Hosts | Migrations | Transitions | Scalarized Fitness |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.50` | `7.7551` | `+23.49%` | `0` | `8.26` | `87` | `6` | `0.4302` |
| `1.00` | `7.7551` | `+23.49%` | `0` | `8.26` | `87` | `6` | `0.4302` |
| `1.25` | `7.7551` | `+23.49%` | `0` | `8.26` | `87` | `6` | `0.4302` |
| `1.50` | `7.7551` | `+23.49%` | `0` | `8.26` | `87` | `6` | `0.4302` |
| `2.00` | `7.7551` | `+23.49%` | `0` | `8.26` | `87` | `6` | `0.4302` |
| `3.00` | `7.7551` | `+23.49%` | `0` | `8.26` | `87` | `6` | `0.4302` |

### Energy vs. SLA Weight Trade-Off `(w_energy, w_sla)`

> **Methodological Caution (Non-Comparable Cross-Weight Fitness):** Scalarized fitness values computed under different `(w_energy, w_sla)` weight vectors are **not directly comparable**, because changing weights changes the mathematical objective function itself. When `CPU SLA Viol. = 0`, lowering `w_energy` mechanically reduces `Scalarized Fitness` even if operational placements are identical. Compare **physical metrics** (Energy, SLA violations, Active Hosts, Migrations) across rows — do **not** interpret a lower fitness under a smaller `w_energy` as an operational improvement.

| `(w_energy, w_sla)` | Total Energy (kWh) | Energy Red. (%) | CPU SLA Viol. | Mean Active Hosts | Migrations | Transitions | Scalarized Fitness (Not Cross-Row Comparable) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `(0.60, 0.10)` | `7.7562` | `+23.48%` | `0` | `8.26` | `87` | `6` | `0.5833` |
| `(0.50, 0.20)` | `7.7616` | `+23.43%` | `0` | `8.26` | `87` | `6` | `0.5070` |
| `(0.40, 0.30)` | `7.7551` | `+23.49%` | `0` | `8.26` | `87` | `6` | `0.4302` |
| `(0.30, 0.40)` | `7.8277` | `+22.77%` | `0` | `8.42` | `91` | `6` | `0.3590` |
| `(0.20, 0.50)` | `7.8279` | `+22.77%` | `0` | `8.42` | `91` | `6` | `0.2818` |
| `(0.10, 0.60)` | `7.8279` | `+22.77%` | `0` | `8.42` | `91` | `6` | `0.2045` |
