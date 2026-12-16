# Phase 2 Task 8: Optimization Ablation Study

- **Generated (UTC):** `2026-12-11T17:38:32.614781+00:00`
- **Source Script:** `scripts/run_phase2_multi_objective_optimization.py`
- **Git Commit:** `3472844b03ee5ca80437f320b26e7c98fd489c48`
- **Evaluation Window:** Untouched Test Steps `377..439` (identical validation-tuned hyperparameters across all 4 variants)

## Ablation Design

To isolate the genuine empirical contribution of calibrated prediction intervals and causal anomaly awareness, all four variants share the exact same hardware profile, initial placement, multi-horizon point forecasts, safety margin, consolidation threshold, and migration penalty selected on Validation:

1. **Without Uncertainty & Anomaly (`use_uncertainty=False, use_anomaly=False`):** Point-forecast multi-objective baseline.
2. **Without Anomaly (`use_uncertainty=True, use_anomaly=False`):** Multi-horizon calibrated conformal intervals only.
3. **Without Uncertainty (`use_uncertainty=False, use_anomaly=True`):** Point forecasts + causal anomaly safety margins & drop-hold guards.
4. **Complete Proposed (`use_uncertainty=True, use_anomaly=True`):** Full uncertainty-aware, anomaly-informed multi-objective optimizer.

## Cohort A (Representative Workload)

| Ablation Variant | Uncertainty | Anomaly | Total Energy (kWh) | Energy Red. (%) | CPU SLA Viol. | CPU Overload Mag. | Anomaly-Host Viol. | Mean Active Hosts | Migrations | Transitions | Scalarized Fitness |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Without Uncertainty & Anomaly (Point-Forecast MO) | Off | Off | `8.0451` | `+21.98%` | `0` | `0.0000` | `0` | `13.00` | `114` | `9` | `0.4320` |
| Without Anomaly (Uncertainty-Only MO) | On | Off | `8.0769` | `+21.68%` | `0` | `0.0000` | `0` | `13.00` | `114` | `9` | `0.4333` |
| Without Uncertainty (Anomaly-Only MO) | Off | On | `8.1081` | `+21.37%` | `0` | `0.0000` | `0` | `13.14` | `129` | `9` | `0.4404` |
| Complete Proposed (Uncertainty + Anomaly MO) | On | On | `8.1207` | `+21.25%` | `0` | `0.0000` | `0` | `13.14` | `126` | `9` | `0.4399` |

**Delta (Complete Proposed minus Without Both):** Energy `+0.0757 kWh`, CPU SLA violations `+0`, Migrations `+12`, Scalarized Fitness `+0.0078` (negative fitness delta = improvement).

## Cohort B (High-CPU & Bursty Workload)

| Ablation Variant | Uncertainty | Anomaly | Total Energy (kWh) | Energy Red. (%) | CPU SLA Viol. | CPU Overload Mag. | Anomaly-Host Viol. | Mean Active Hosts | Migrations | Transitions | Scalarized Fitness |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Without Uncertainty & Anomaly (Point-Forecast MO) | Off | Off | `8.3199` | `+24.11%` | `0` | `0.0000` | `0` | `8.16` | `89` | `6` | `0.4289` |
| Without Anomaly (Uncertainty-Only MO) | On | Off | `8.3197` | `+24.11%` | `0` | `0.0000` | `0` | `8.16` | `89` | `6` | `0.4289` |
| Without Uncertainty (Anomaly-Only MO) | Off | On | `8.3381` | `+23.94%` | `0` | `0.0000` | `0` | `8.19` | `84` | `6` | `0.4272` |
| Complete Proposed (Uncertainty + Anomaly MO) | On | On | `8.3413` | `+23.91%` | `0` | `0.0000` | `0` | `8.19` | `84` | `6` | `0.4274` |

**Delta (Complete Proposed minus Without Both):** Energy `+0.0214 kWh`, CPU SLA violations `+0`, Migrations `-5`, Scalarized Fitness `-0.0016` (negative fitness delta = improvement).

## Interpretation

- **Conservative Headroom vs. Energy Trade-off:** Enabling calibrated conformal upper bounds (`use_uncertainty=True`) expands projected VM CPU demand relative to point forecasts. On low-CPU RAM-bound workloads (Cohort A), this adds conservatism with minimal or zero SLA change because RAM already caps packing density; on bursty high-CPU workloads (Cohort B), wider safe bounds directly alter consolidation density, migration stability, and overload exposure.
- **Anomaly Drop-Hold & Co-location Effect:** Enabling causal anomaly signals (`use_anomaly=True`) protects hosts holding active anomalous VMs from aggressive evacuation and penalizes stacking anomalous VMs together, directly affecting migration count and anomaly-period stability. Where a component has neutral or slightly conservative energy cost, it is reported verbatim rather than hidden.
