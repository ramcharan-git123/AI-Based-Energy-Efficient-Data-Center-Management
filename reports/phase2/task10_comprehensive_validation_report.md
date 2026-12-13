# Phase 2 Task 10 — Comprehensive Research & Experimental Validation Report

- **Generated:** 2026-12-13T09:29:23.205613+00:00
- **Git Commit (base):** `de268eb013c325068d0957a3b97ebe84b685b678`
- **Dataset:** Azure Public Dataset v2 (2019), 10 sequential CPU partitions (37.08 hours / 446 five-minute steps; untouched Test steps 377–439 = 5.25 hours).
- **Scientific Integrity:** Zero workload modification; zero test-set tuning; explicit separation of measured SPECpower values, simulated capacity approximations, and modeling assumptions.
- **Task 10.2 Audit Corrections Applied:** Corrected resource-binding classification (`co_bound` vs `vcpu_overcommit_and_peak_cpu_bound` vs `ram_bound`), symmetric validation-only `lower_threshold` search for `IQR-MMT`/`MAD-MMT`/`LR-MMT`, explicit placement-robustness statistical scope, heterogeneous `power_profile=None` simulator initialization, and post-hoc sensitivity labeling. Pre-audit manifest archived as `task10_results_manifest_pre_audit_backup.json`.

---

## 1. Hardware Configurations & Power Model Provenance

| Configuration | Provenance | Hosts | Cores / Host | RAM / Host | CPU OC | Min Hosts (RAM / vCPU OC / Peak CPU / Avg CPU) | Audited Binding Regime (Cohort B) |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :--- |
| **Supermicro SYS-1029U-TR4 (384 GB Measured)** | **Measured** SPECpower CSV line 1122 | 10 | 56 | 384 GB (measured) | 2.5× | 4 / 4 / 4 / 3 | `co_bound` (RAM 35.42%, vCPU 37.29%, Peak Phys CPU 30.53%) |
| **Dell PowerEdge R640 (512 GB Controlled Scaling)** | **Simulated capacity** + measured R640 power curve (CSV line 183) | 10 | 56 | 512 GB (simulated) | 2.5× | 3 / 4 / 4 / 3 | `vcpu_overcommit_and_peak_cpu_bound` (RAM 26.56%, vCPU 37.29%, Peak Phys CPU 30.53%) |
| **Dell PowerEdge R640 (192 GB RAM-Bound Ref.)** | **Measured** SPECpower CSV line 183 (row 181) | 14 | 56 | 192 GB (measured) | 1.5× | 8 / 7 / 4 / 3 | `ram_bound` (RAM 50.6%, vCPU 44.39%, Peak Phys CPU 21.81%) |
| **3-Tier Heterogeneous Pool** | **100% Measured** (4× Supermicro + 3× R640 + 3× R760 CSV line 208) | 10 | 56–64 | 192–512 GB (measured) | 2.5× | 4 / 4 / 3 / 3 | `co_bound` (RAM 37.28%, vCPU 35.75%, Peak Phys CPU 29.27%) |

> [!IMPORTANT]
> **Provisioned Memory & Modeling Assumptions:** Provisioned vCPU allocation is strictly separated from realized dynamic CPU core demand. Azure 2019 does not report measured dynamic RAM utilization; all experiments treat VM RAM as 100% static provisioned occupancy. PDM ($\beta_{\text{mig}} \in \{0.05, 0.10, 0.15\}$, $\Delta t_{\text{mig}} = 30\text{ s}$), standby power (9.5 W), startup latency (60 s), migration energy (0.0005 kWh), and the +20 W DRAM offset are explicit configurable modeling assumptions, not measured hardware telemetry.

---

## 2. Stage 1 & 2 — Nine-Algorithm Comparison & Standard SLA Evaluation

### 2.1 Primary Measured Co-Bound Hardware: Supermicro SYS-1029U-TR4 (384 GB, 2.5×, Cohort B)

| Algorithm | Energy (kWh) | vs Static (%) | Eff. Power (W) | SLATAH (%) | Ovl. Time (s) | P95 / P99 CPU (%) | PDM (%) | SLAV (%) | ESV (kWh) | Migrations | Avg Hosts |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Static | 8.7495 | +0.00% | 1666.6 | 0.000% | 0 | 42.3 / 44.6 | 0.0000% | 0.000000% | 0.000000 | 0 | 10.00 |
| FFD | 6.2945 | +28.06% | 1199.0 | 0.000% | 0 | 89.0 / 92.2 | 0.0140% | 0.000000% | 0.000000 | 149 | 4.00 |
| BFD | 6.1886 | +29.27% | 1178.8 | 0.000% | 0 | 90.3 / 92.4 | 0.0113% | 0.000000% | 0.000000 | 116 | 4.00 |
| Threshold | 6.1472 | +29.74% | 1170.9 | 0.000% | 0 | 79.2 / 81.1 | 0.0113% | 0.000000% | 0.000000 | 116 | 4.00 |
| IQR-MMT | 7.2097 | +17.60% | 1373.3 | 0.000% | 0 | 46.4 / 49.7 | 0.0059% | 0.000000% | 0.000000 | 58 | 7.00 |
| MAD-MMT | 7.2097 | +17.60% | 1373.3 | 0.000% | 0 | 46.4 / 49.7 | 0.0059% | 0.000000% | 0.000000 | 58 | 7.00 |
| LR-MMT | 7.2097 | +17.60% | 1373.3 | 0.000% | 0 | 46.4 / 49.7 | 0.0059% | 0.000000% | 0.000000 | 58 | 7.00 |
| Predictive (Uncal.) | 6.3444 | +27.49% | 1208.5 | 0.000% | 0 | 61.6 / 63.3 | 0.0124% | 0.000000% | 0.000000 | 131 | 5.00 |
| Proposed (MO) | 6.8135 | +22.13% | 1297.8 | 0.000% | 0 | 52.0 / 54.2 | 0.0076% | 0.000000% | 0.000000 | 92 | 6.17 |

### 2.2 Controlled Capacity-Scaling Hardware: Dell R640 (Simulated 512 GB, 2.5×, Cohort B)

| Algorithm | Energy (kWh) | vs Static (%) | Eff. Power (W) | SLATAH (%) | Ovl. Time (s) | P95 / P99 CPU (%) | PDM (%) | SLAV (%) | ESV (kWh) | Migrations | Avg Hosts |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Static | 8.9495 | +0.00% | 1704.7 | 0.000% | 0 | 42.3 / 44.6 | 0.0000% | 0.000000% | 0.000000 | 0 | 10.00 |
| FFD | 6.9560 | +22.27% | 1325.0 | 0.000% | 0 | 88.3 / 92.3 | 0.0141% | 0.000000% | 0.000000 | 151 | 4.00 |
| BFD | 6.7936 | +24.09% | 1294.0 | 0.000% | 0 | 90.3 / 92.4 | 0.0113% | 0.000000% | 0.000000 | 116 | 4.00 |
| Threshold | 6.6847 | +25.31% | 1273.3 | 0.000% | 0 | 79.2 / 81.1 | 0.0113% | 0.000000% | 0.000000 | 116 | 4.00 |
| IQR-MMT | 7.6858 | +14.12% | 1464.0 | 0.000% | 0 | 44.3 / 46.4 | 0.0057% | 0.000000% | 0.000000 | 59 | 7.25 |
| MAD-MMT | 7.6858 | +14.12% | 1464.0 | 0.000% | 0 | 44.3 / 46.4 | 0.0057% | 0.000000% | 0.000000 | 59 | 7.25 |
| LR-MMT | 7.6858 | +14.12% | 1464.0 | 0.000% | 0 | 44.3 / 46.4 | 0.0057% | 0.000000% | 0.000000 | 59 | 7.25 |
| Predictive (Uncal.) | 6.8460 | +23.50% | 1304.0 | 0.000% | 0 | 65.8 / 68.4 | 0.0141% | 0.000000% | 0.000000 | 139 | 5.00 |
| Proposed (MO) | 7.2978 | +18.46% | 1390.1 | 0.000% | 0 | 55.4 / 58.2 | 0.0079% | 0.000000% | 0.000000 | 90 | 6.27 |

### 2.3 Original RAM-Bound Reference: Dell R640 (192 GB, 1.5×, Cohort B)

| Algorithm | Energy (kWh) | vs Static (%) | Eff. Power (W) | SLATAH (%) | Ovl. Time (s) | P95 / P99 CPU (%) | PDM (%) | SLAV (%) | ESV (kWh) | Migrations | Avg Hosts |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Static | 10.9627 | +0.00% | 2088.1 | 0.000% | 0 | 31.8 / 35.6 | 0.0000% | 0.000000% | 0.000000 | 0 | 14.00 |
| FFD | 8.2871 | +24.41% | 1578.5 | 0.000% | 0 | 50.7 / 52.9 | 0.0125% | 0.000000% | 0.000000 | 125 | 8.00 |
| BFD | 8.2525 | +24.72% | 1571.9 | 0.000% | 0 | 42.7 / 45.0 | 0.0098% | 0.000000% | 0.000000 | 102 | 8.00 |
| Threshold | 8.2776 | +24.49% | 1576.7 | 0.000% | 0 | 54.1 / 57.6 | 0.0082% | 0.000000% | 0.000000 | 84 | 8.00 |
| IQR-MMT | 8.2776 | +24.49% | 1576.7 | 0.000% | 0 | 45.4 / 50.5 | 0.0092% | 0.000000% | 0.000000 | 96 | 8.05 |
| MAD-MMT | 8.2776 | +24.49% | 1576.7 | 0.000% | 0 | 45.4 / 50.5 | 0.0092% | 0.000000% | 0.000000 | 96 | 8.05 |
| LR-MMT | 8.2776 | +24.49% | 1576.7 | 0.000% | 0 | 45.4 / 50.5 | 0.0092% | 0.000000% | 0.000000 | 96 | 8.05 |
| Predictive (Uncal.) | 8.2511 | +24.73% | 1571.6 | 0.000% | 0 | 46.8 / 49.4 | 0.0084% | 0.000000% | 0.000000 | 86 | 8.00 |
| Proposed (MO) | 8.3494 | +23.84% | 1590.4 | 0.000% | 0 | 50.1 / 54.5 | 0.0087% | 0.000000% | 0.000000 | 89 | 8.19 |

### 2.4 Non-CPU-Bound Control: Cohort A (Dell R640, 192 GB, 1.5×, 22 Hosts)

| Algorithm | Energy (kWh) | vs Static (%) | Eff. Power (W) | SLATAH (%) | Ovl. Time (s) | P95 / P99 CPU (%) | PDM (%) | SLAV (%) | ESV (kWh) | Migrations | Avg Hosts |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Static | 10.3123 | +0.00% | 1964.2 | 0.000% | 0 | 11.5 / 15.6 | 0.0000% | 0.000000% | 0.000000 | 0 | 22.00 |
| FFD | 8.1255 | +21.20% | 1547.7 | 0.000% | 0 | 14.9 / 15.8 | 0.0073% | 0.000000% | 0.000000 | 127 | 13.00 |
| BFD | 8.1285 | +21.18% | 1548.3 | 0.000% | 0 | 17.3 / 18.9 | 0.0079% | 0.000000% | 0.000000 | 140 | 13.00 |
| Threshold | 8.0132 | +22.29% | 1526.3 | 0.000% | 0 | 17.5 / 18.2 | 0.0065% | 0.000000% | 0.000000 | 115 | 13.00 |
| IQR-MMT | 8.0795 | +21.65% | 1539.0 | 0.000% | 0 | 17.8 / 19.5 | 0.0074% | 0.000000% | 0.000000 | 131 | 13.00 |
| MAD-MMT | 8.0795 | +21.65% | 1539.0 | 0.000% | 0 | 17.8 / 19.5 | 0.0074% | 0.000000% | 0.000000 | 131 | 13.00 |
| LR-MMT | 8.0795 | +21.65% | 1539.0 | 0.000% | 0 | 17.8 / 19.5 | 0.0074% | 0.000000% | 0.000000 | 131 | 13.00 |
| Predictive (Uncal.) | 8.0807 | +21.64% | 1539.2 | 0.000% | 0 | 17.8 / 19.5 | 0.0065% | 0.000000% | 0.000000 | 118 | 13.00 |
| Proposed (MO) | 8.1011 | +21.44% | 1543.1 | 0.000% | 0 | 16.1 / 17.0 | 0.0071% | 0.000000% | 0.000000 | 126 | 13.11 |

### 2.5 Predictive Baseline & Adaptive-Threshold Provenance

- **PredictiveEnergyAware (`Predictive (Uncal.)`):** Consumes Task 7 $h=1$ point forecasts (`predicted_cpu / 100`) as P50 and an explicit **uncalibrated** $+20\%$ heuristic (`min(1.0, P50 * 1.20)`) as P90 (`predictive_baseline_calibrated=False`). Inherits validation-selected `cpu_safety_margin`, `migration_penalty_factor`, and `horizon_hours` from Proposed for apples-to-apples comparison (zero test tuning).
- **Adaptive-Threshold Baselines (`IQR-MMT`, `MAD-MMT`, `LR-MMT`):** Adapted from Beloglazov & Buyya (2012) with Minimum Migration Time (MMT ranked by provisioned `requested_memory`) and PABFD placement. Each adaptive baseline received a symmetric validation-only search over `lower_threshold` in `{0.15, 0.25, 0.35}` alongside its own safety parameter grid on Validation steps 251–307 (zero test data used).
  - `IQR-MMT` (Supermicro 384 GB): selected `safety_parameter=0.5`, `lower_threshold=0.25`; Test upper-threshold overload triggers = `0` host-steps.
  - `MAD-MMT` (Supermicro 384 GB): selected `safety_parameter=1.0`, `lower_threshold=0.25`; Test upper-threshold overload triggers = `0` host-steps.
  - `LR-MMT` (Supermicro 384 GB): selected `safety_parameter=1.0`, `lower_threshold=0.25`; Test upper-threshold overload triggers = `0` host-steps.
  - *Note on identical outputs when overload triggers = 0:* Whenever no active host crosses any adaptive upper threshold during the test window, `IQR-MMT`, `MAD-MMT`, and `LR-MMT` execute only their shared underutilized-host PABFD evacuation rule using their validation-selected `lower_threshold`, producing identical trajectories.
- **Zero-Migration `SLAV` Caveat:** Because $\text{SLAV} = \text{SLATAH} \times \text{PDM}$, `Static` has $\text{PDM} = 0 \implies \text{SLAV} = \text{ESV} = 0$ regardless of CPU overloads. Direct CPU overload metrics (`SLATAH`, overload seconds, P95/P99 host CPU) are therefore presented alongside `SLAV`/`ESV`.

---

## 3. Stage 3 — Post-Hoc Sensitivity Analysis on the Fixed Test Window & 5-Variant Ablation

> [!NOTE]
> **Sensitivity Methodology Clarification:** All primary algorithm hyperparameters were selected strictly on Validation steps 251–307 and frozen before test evaluation. The 14-dimension sensitivity sweeps below are **post-hoc exploratory sensitivity analyses on the fixed test window (steps 377–439)**—they are NOT a validation-only hyperparameter tuning process and do not establish independent out-of-sample generalization.

### 3.1 Five-Variant Ablation Study (Supermicro 384 GB, 2.5×, Cohort B Test)

| Variant | Energy (kWh) | vs Static (%) | SLATAH (%) | PDM (%) | Migrations | Avg Hosts |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full Proposed (Uncertainty + Anomaly + Predictive MO) | 6.8135 | +22.13% | 0.000% | 0.0076% | 92 | 6.17 |
| Without Uncertainty (Point + Anomaly MO) | 6.8575 | +21.62% | 0.000% | 0.0076% | 90 | 6.17 |
| Without Anomaly (Uncertainty-Only MO) | 6.8160 | +22.10% | 0.000% | 0.0092% | 96 | 6.17 |
| Without Predictive Forecasting (Persistence Fallback MO) | 6.6497 | +24.00% | 0.000% | 0.0112% | 124 | 5.73 |
| Without Migration Cooldown/Benefit Safeguard (Isolated Sim Ablation) | 6.7789 | +22.52% | 0.000% | 0.0088% | 102 | 6.08 |

### 3.2 Selected Sensitivity Highlights (All 14 Dimensions Stored in JSON Manifest)

- **CPU Overcommit (1.5× → 3.0×):** 1.5×: 7.247 kWh (SLATAH 0.00%), 2.0×: 6.813 kWh (SLATAH 0.00%), 2.5×: 6.813 kWh (SLATAH 0.00%), 3.0×: 6.813 kWh (SLATAH 0.00%)
- **R640 512 GB Modeled DRAM Offset (0 → +30 W/host):** +0W: 7.298 kWh, +10W: 7.627 kWh, +20W: 7.956 kWh, +30W: 8.286 kWh
- **PDM $\beta_{\text{mig}}$ (0.05 / 0.10 / 0.15):** $\beta$=0.05: PDM=0.0038%, $\beta$=0.1: PDM=0.0076%, $\beta$=0.15: PDM=0.0114%
- **Migration Duration (15 / 30 / 60 / 120 s):** 15s: PDM=0.0038%, 30s: PDM=0.0076%, 60s: PDM=0.0152%, 120s: PDM=0.0305%

---

## 4. Stage 4 — Dataset Coverage & Rolling-Origin Temporal Evaluation

- **Local Raw Data Coverage:** Exactly 10 of 195 Azure 2019 CPU partitions (`file-1` through `file-10`, 8.17 GB compressed, 37.08 hours / 446 five-minute steps). Partitions 11–30 are **not** present locally; expanding to 24–30 partitions requires ~11.4–16.3 GB additional download and was **not** initiated without explicit approval.
- **Rolling-Origin Sub-Window Analysis:** The untouched 5.25-hour Test period (steps 377–439) was partitioned into **3 disjoint 1.75-hour chronological windows** (`377–397`, `398–418`, `419–439`). This tests intra-day stability only and does **not** support diurnal, weekly, or seasonal generalization claims.

| Window (Steps) | Static (kWh) | Threshold (kWh) | IQR-MMT (kWh) | LR-MMT (kWh) | Predictive (kWh) | Proposed (kWh) | Proposed SLATAH (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Window 1 (377-397) | 2.9184 | 2.0929 | 2.4240 | 2.4240 | 2.1607 | 2.3643 | 0.000% |
| Window 2 (398-418) | 2.8994 | 2.0577 | 2.4058 | 2.4058 | 2.1423 | 2.3965 | 0.000% |
| Window 3 (419-439) | 2.9318 | 2.1285 | 2.4370 | 2.4370 | 2.1839 | 2.4825 | 0.000% |

---

## 5. Stage 5 — Genuine 3-Tier Measured Heterogeneous Hardware Pool

Pool composition: `4 × Supermicro SYS-1029U-TR4 (56c/384GB)` + `3 × Dell PowerEdge R640 (56c/192GB)` + `3 × Dell PowerEdge R760 (64c/512GB)` — 100% verified SPECpower profiles.

| Algorithm | Energy (kWh) | vs Static (%) | Eff. Power (W) | SLATAH (%) | Ovl. Time (s) | P95 / P99 CPU (%) | PDM (%) | SLAV (%) | ESV (kWh) | Migrations | Avg Hosts |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Static | 12.2387 | +0.00% | 2331.2 | 0.000% | 0 | 42.3 / 44.6 | 0.0000% | 0.000000% | 0.000000 | 0 | 10.00 |
| FFD | 6.6247 | +45.87% | 1261.9 | 0.000% | 0 | 81.8 / 84.7 | 0.0095% | 0.000000% | 0.000000 | 96 | 5.00 |
| BFD | 6.5868 | +46.18% | 1254.6 | 0.000% | 0 | 78.1 / 80.3 | 0.0095% | 0.000000% | 0.000000 | 96 | 5.00 |
| Threshold | 6.5876 | +46.17% | 1254.8 | 0.000% | 0 | 78.1 / 80.3 | 0.0095% | 0.000000% | 0.000000 | 96 | 5.00 |
| IQR-MMT | 8.0218 | +34.45% | 1528.0 | 0.000% | 0 | 53.5 / 57.5 | 0.0075% | 0.000000% | 0.000000 | 77 | 6.00 |
| MAD-MMT | 8.0218 | +34.45% | 1528.0 | 0.000% | 0 | 53.5 / 57.5 | 0.0075% | 0.000000% | 0.000000 | 77 | 6.00 |
| LR-MMT | 8.0218 | +34.45% | 1528.0 | 0.000% | 0 | 53.5 / 57.5 | 0.0075% | 0.000000% | 0.000000 | 77 | 6.00 |
| Predictive (Uncal.) | 6.6658 | +45.53% | 1269.7 | 0.000% | 0 | 64.3 / 66.3 | 0.0113% | 0.000000% | 0.000000 | 120 | 5.29 |
| Proposed (MO) | 8.3087 | +32.11% | 1582.6 | 0.000% | 0 | 56.3 / 60.8 | 0.0158% | 0.000000% | 0.000000 | 181 | 6.33 |

---

## 6. Stage 6 — External Dataset Feasibility Assessment

- **Local Status:** Neither Alibaba Cluster Trace v2018 nor Google Cluster Data 2019 is present in `D:\Main el datasets`. Zero external results were fabricated and no large download or paid BigQuery query was executed.
- **Alibaba Cluster Trace v2018:** ~4,000 physical machines over 8 days (~10-second / 1-minute container & machine CPU + **actual dynamic memory utilization**). Compressed size ~48 GB (selected `machine_usage` subset ~2–5 GB). High research value because it resolves Azure 2019's missing dynamic RAM telemetry. License: Alibaba Open Research License (academic/non-commercial).
- **Google Cluster Data 2019 (Borg):** 8 cells over 31 days with 5-minute CPU and **measured dynamic memory** usage. Hosted via Google Cloud Storage / BigQuery (requires free-tier GCS export or controlled Parquet subset to avoid BigQuery query costs; single-cell subset ~5–15 GB). License: CC-BY 4.0.
- **Isolation Policy:** Any future external validation must remain in an independent pipeline and must never be joined with Azure 2019 VM identifiers.

---

## 7. Stage 7 — Paired Statistical Analysis: Initial-Placement Robustness on One Fixed Workload Trace

Paired comparisons evaluate `Proposed` minus `Baseline` across 5 initial-placement seeds (`{42, 101, 202, 303, 404}`) on `Supermicro SYS-1029U-TR4 (384 GB, 2.5×, Cohort B)`. **All 5 seeds reuse the exact same 5.25-hour Cohort B test workload trace (steps 377–439) and vary only initial VM-to-host placement.** Consequently, this analysis measures **initial-placement robustness on one fixed workload trace**—it does **not** establish generalization across independent workload traces, independent days, different data centers, or broad workload populations. With $n=5$ seeds, the minimum possible two-sided exact Wilcoxon $p$-value is $0.0625$; results are reported with 95% confidence intervals and effect sizes rather than claiming $p < 0.05$ statistical significance.

| Comparison (Proposed − Baseline) | Metric | Mean Diff | 95% CI | Cohen's $d$ | Wilcoxon $p$ | Note |
| :--- | :--- | ---: | :--- | ---: | ---: | :--- |
| energy_vs_static | total_energy_kwh | -1.884485 | [-1.95151, -1.81746] | -34.913 | 0.0625 | exact_or_asymptotic_two_sided |
| slatah_vs_static | slatah_pct | +0.000000 | [+0.00000, +0.00000] | +0.000 | N/A | insufficient_nonzero_pairs (n_nonzero=0 < 5) |
| energy_vs_threshold | total_energy_kwh | +0.697240 | [+0.64485, +0.74963] | +16.524 | 0.0625 | exact_or_asymptotic_two_sided |
| slatah_vs_threshold | slatah_pct | +0.000000 | [+0.00000, +0.00000] | +0.000 | N/A | insufficient_nonzero_pairs (n_nonzero=0 < 5) |
| energy_vs_iqr_mmt | total_energy_kwh | -0.238392 | [-0.48667, +0.00988] | -1.192 | 0.1250 | exact_or_asymptotic_two_sided |
| slatah_vs_iqr_mmt | slatah_pct | +0.000000 | [+0.00000, +0.00000] | +0.000 | N/A | insufficient_nonzero_pairs (n_nonzero=0 < 5) |
| energy_vs_mad_mmt | total_energy_kwh | -0.238392 | [-0.48667, +0.00988] | -1.192 | 0.1250 | exact_or_asymptotic_two_sided |
| slatah_vs_mad_mmt | slatah_pct | +0.000000 | [+0.00000, +0.00000] | +0.000 | N/A | insufficient_nonzero_pairs (n_nonzero=0 < 5) |
| energy_vs_lr_mmt | total_energy_kwh | -0.238392 | [-0.48667, +0.00988] | -1.192 | 0.1250 | exact_or_asymptotic_two_sided |
| slatah_vs_lr_mmt | slatah_pct | +0.000000 | [+0.00000, +0.00000] | +0.000 | N/A | insufficient_nonzero_pairs (n_nonzero=0 < 5) |
| energy_vs_predictive_uncalibrated | total_energy_kwh | +0.498564 | [+0.40214, +0.59499] | +6.420 | 0.0625 | exact_or_asymptotic_two_sided |
| slatah_vs_predictive_uncalibrated | slatah_pct | +0.000000 | [+0.00000, +0.00000] | +0.000 | N/A | insufficient_nonzero_pairs (n_nonzero=0 < 5) |

---

## 8. Figures, Reproducibility & Limitations

Generated publication-quality figures (all derived strictly from `task10_results_manifest.json`):
- `reports/phase2/figures/task10/cpu_bound_energy_vs_slatah.png`
- `reports/phase2/figures/task10/algorithm_comparison_panels.png`
- `reports/phase2/figures/task10/sensitivity_and_ablation.png`
- `reports/phase2/figures/task10/heterogeneous_and_placement.png`

### Key Limitations & Threats to Validity
1. **Temporal span (37.08 h total / 5.25 h test):** Insufficient for diurnal, multi-day, or seasonal generalization.
2. **Static provisioned RAM:** Azure 2019 lacks measured dynamic RAM utilization.
3. **Modeled cost parameters:** PDM ($\beta_{\text{mig}}$, 30 s migration), standby/low-power watts, startup/shutdown latency, migration energy, and R640 512 GB DRAM offset are explicit modeling assumptions.
4. **Statistical sample size ($n=5$ seeds, 3 sub-windows):** Two-sided Wilcoxon cannot reach $p < 0.05$ at $n=5$; multi-day partitions are needed for formal multi-window hypothesis testing.
5. **No universal superiority claim:** Trade-offs depend strongly on whether workloads are RAM-bound vs. CPU-bound, hardware idle-to-peak ratios, and the weight placed on energy savings vs. migration count and overload risk.

### Reproducibility Command
```powershell
.\.venv\Scripts\python.exe scripts\run_phase2_task10_validation.py
```
