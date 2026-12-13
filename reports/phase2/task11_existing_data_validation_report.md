# Phase 2 Task 11 — Existing-Data Research Strengthening & Validation Report

- **Generated:** 2026-12-13T10:29:07.829573+00:00
- **Git Commit (base):** `a44e79ed4d0f8aebcd6bbf541d7819c9f2f51fc2`
- **Data Policy:** Strictly existing local datasets only (Azure 2019 10 partitions, Azure 2020 SQLite, SPECpower CSV). Zero downloads, zero paid queries, zero dataset timeline mixing.

---

## 1. Existing Local Dataset Inventory & Separation

- **Track A — Azure 2019 (`D:\Main el datasets`, partitions 1–10):** 100M rows, 446 five-minute steps (37.08 h), real CPU utilization, **provisioned static RAM only**, simulated SPECpower hosts.
- **Track B — Azure 2020 Packing Trace (`packing_trace_zone_a_v1.sqlite`, 172.73 MB):** 2 tables (`vm`: 5,559,800 rows over 14-day arrival / 90-day departure span; `vmType`: 4,619 rows across 35 physical `machineId` SKUs). **Contains allocation/packing dimensions & lifetimes ONLY — zero measured dynamic CPU/RAM utilization.** Strictly isolated from Azure 2019.
- **Track C — SPECpower_ssj2008 (`power_ssj2008-results-20261110-051230.csv`):** Verified empirical 11-point load-power curves for Dell PowerEdge R640 (line 183), Supermicro SYS-1029U-TR4 (line 1122), and Dell PowerEdge R760 (line 208).

---

## 2. Track B — Azure 2020 Schema, Suitability & Independent Online Packing Benchmark

### Suitability Assessment
- **Independent online VM placement & defragmentation/consolidation under real churn:** **YES** (real 14-day arrivals & departures with multi-dimensional normalized `(core, memory, ssd, nic)` capacities).
- **Workload utilization forecasting / anomaly detection / dynamic SLA:** **NO** (zero measured dynamic CPU/RAM telemetry).
- **Energy optimization:** **Conditional proxy only** (static allocation-proportional power proxy, explicitly labeled non-measured).

### Independent 24-Hour Online Packing Experiment (`machineId=16`, deterministic `vmId % 200 = 0`, 2103 real VM arrivals across 24 h, 288 five-minute steps, 1.0× physical host capacity)

- **Arrival Coverage (Task 11.2 Verified):** First arrival = `0.0028 h`, Last arrival = `23.9778 h` (covered span = `23.98 / 24.00 h`), 6-hour segment counts = `{'0–6h': 515, '6–12h': 545, '12–18h': 530, '18–24h': 513}`, departing within 24 h = `1742`, active past 24 h = `361`, median finite lifetime = `0.646 h`. Preexisting VMs (`starttime < 0`) are excluded (cold-start arrival stream).

| Packing Policy | Active Host-Hours | vs First-Fit | Avg Active Hosts | Peak Hosts | Alloc. CPU (%) | Alloc. RAM (%) | Imbalance (%) | Migrations | Running / Mig. / Total Proxy Energy (kWh)* |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `online_first_fit_no_consolidation` | 436.42 | +0.00% | 18.18 | 27 | 88.9% | 73.2% | 22.4% | 0 | 166.871 / 0.000 / **166.871** |
| `online_best_fit_no_consolidation` | 437.42 | -0.23% | 18.23 | 27 | 89.0% | 73.3% | 23.0% | 0 | 166.919 / 0.000 / **166.919** |
| `periodic_threshold_consolidation` | 432.75 | +0.84% | 18.03 | 27 | 89.8% | 74.0% | 23.2% | 7 | 166.699 / 0.004 / **166.702** |
| `periodic_bfd_consolidation` | 425.67 | +2.46% | 17.74 | 27 | 90.9% | 74.9% | 22.2% | 124 | 166.604 / 0.062 / **166.666** |

*\*Conditional Proxy Energy Disclosure (NOT measured electricity): Uses Supermicro SYS-1029U-TR4 (11 measured SPECpower points with piecewise linear interpolation at $u = \text{allocated\_cpu\_ratio}$) plus `0.0005 kWh` per successful migration. Standby power, startup energy, and shutdown energy are omitted; preexisting VMs (`starttime < 0`) are excluded (cold-start cohort).*

### Sampling Limitation — Deterministic Modulo Thinning

- **Selection Design:** The `2,103`-VM Azure 2020 cohort was selected from the `414,438` eligible `machineId = 16` arrivals in `[0.0, 1.0)` days via deterministic modulo thinning (`vmId % 200 = 0`; sampling fraction `0.5074%`). This is **deterministic thinning, not probability random sampling**, and empirical alignment checks do **not** prove the sample is universally unbiased.
- **Empirical Alignment Against Eligible Population (`N = 414,438` vs. `n = 2,103`):**
  - **VM-Type Distribution:** Top-10 `vmTypeId` shares match within `-0.64 pp` to `+0.53 pp` (TVD = `0.0495`; chi-square goodness-of-fit on Top-10 + Other, df = 10: $\chi^2 = 5.510, p = 0.8546$).
  - **Tenant Concentration:** Top-1 / Top-5 / Top-10 tenant shares match closely (`0.62% / 2.38% / 3.52%` sample vs. `0.63% / 2.22% / 3.26%` eligible); no small set of tenants dominates the sample.
  - **Resource Distributions:** Two-sample KS tests show close agreement for both `core_frac` ($D = 0.0145, p = 0.7676$) and `mem_frac` ($D = 0.0111, p = 0.9557$; P10–P99 quantiles identical).
  - **Lifetimes & Censoring:** Finite lifetimes align closely (KS $D = 0.0131, p = 0.8634$; median `0.646 h` sample vs. `0.649 h` eligible), as do right-censoring (`endtime IS NULL`: `0.76%` vs. `0.97%`) and 24-hour survival (`17.17%` vs. `17.00%`).
- **Disclosed Limitations:**
  1. **Missing Rare VM Types & Extreme Tail Demands:** Only `73` of `150` eligible `vmTypeId`s appear in the `0.5074%` sample, omitting rare jumbo VMs (`max core_frac = 0.3462` in sample vs. `1.0000` in eligible pool; `max mem_frac = 0.8960` vs. `1.0000`).
  2. **Attenuated Same-Tenant Burst Co-Arrivals:** 1-in-200 thinning reduces per-tenant VM counts (`max 13` vs. `2,610`; mean `1.09` vs. `3.23`), dampening simultaneous multi-VM tenant bursts.
  3. **Cold-Start Exclusion:** Preexisting VMs with `starttime < 0` are excluded from the arrival cohort.

---

## 3. Track A — Azure 2019 Multi-Horizon Calibration Stability (Normal vs. Anomaly & Temporal Segments)

Evaluated on existing Task 7 CQR (90% nominal) untouched Test predictions (`steps 377–439`; zero test data entered calibration). Forecast errors were higher and empirical interval coverage was lower during anomaly-flagged observations (an empirical association; causal attribution is not claimed).

| Cohort / Horizon | Overall (n) RMSE / PICP / MPIW | Normal (n) RMSE / PICP | Anomaly-Flagged (n) RMSE / PICP | Seg 1 / Seg 2 / Seg 3 PICP (%) |
| :--- | :--- | :--- | :--- | :--- |
| Cohort A `h1` | (17444) 3.81 / 90.3% / 15.16 | (16837) 2.62 / 90.6% | (607) 15.06 / 82.5% | 89.9% / 90.6% / 90.4% |
| Cohort A `h3` | (17444) 4.62 / 90.5% / 15.80 | (16837) 3.66 / 90.7% | (607) 15.56 / 84.8% | 89.8% / 90.9% / 90.8% |
| Cohort A `h6` | (17444) 4.93 / 90.8% / 16.15 | (16837) 4.35 / 91.1% | (607) 13.11 / 83.0% | 89.9% / 91.1% / 91.5% |
| Cohort B `h1` | (12154) 7.49 / 88.3% / 44.26 | (11697) 6.42 / 88.7% | (457) 20.90 / 78.3% | 89.2% / 87.8% / 87.9% |
| Cohort B `h3` | (12154) 9.80 / 88.4% / 47.85 | (11697) 8.72 / 88.9% | (457) 24.67 / 77.2% | 89.2% / 88.0% / 88.0% |
| Cohort B `h6` | (12154) 10.44 / 88.2% / 50.05 | (11697) 9.40 / 88.7% | (457) 25.26 / 76.6% | 89.3% / 87.3% / 88.1% |

---

## 4. Track C — SPECpower_ssj2008 Hardware Efficiency & Non-Linearity Analysis

| Server Model (SPECpower Source) | Cores / RAM | Idle / Peak (W) | Idle/Peak (%) | Idle W/Core | Steepest 10% Slope Band | Modeled Standby Breakeven (min)* |
| :--- | :---: | :---: | ---: | ---: | :--- | ---: |
| **Dell PowerEdge R640** (CSV line 183 (row 181)) | 56c / 192 GB | 55.0 / 469.0 W | 11.7% | 0.98 | 0–10% (+70.0 W) | 10.4 min |
| **Supermicro SYS-1029U-TR4** (CSV line 1122) | 56c / 384 GB | 61.8 / 426.0 W | 14.5% | 1.10 | 90–100% (+67.0 W) | 8.2 min |
| **Dell PowerEdge R760** (CSV line 208) | 64c / 512 GB | 251.0 / 748.0 W | 33.6% | 3.92 | 70–80% (+148.0 W) | 3.2 min |

*\*Modeled standby breakeven uses explicit simulator assumptions (60 s boot @ peak + 5 s shutdown @ idle vs. 9.5 W standby), not measured transition telemetry.*

---

## 5. Controlled Synthetic Surge Stress Test & Pareto Frontier (Addressing Research Questions 1–4)

> [!WARNING]
> **Synthetic Perturbation Provenance:** Base workloads and causal forecasts are real Azure 2019 Cohort B Test (`steps 377–439`). For `+15%`, `+25%`, `+35%`, an unforecasted additive CPU utilization surge (capped at 100% per VM) is injected ONLY into realized $t+1$ demand (invisible to optimizers at step $t$). This is a **controlled simulator stress test**, NOT raw production Azure telemetry.

| Surge Level | Algorithm | Energy (kWh) | SLATAH (%) | Overload Time (s) | P99 Host CPU (%) | P99 Excess (%) | Migrations |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0% (Real Azure Base) | `static` | 8.7495 | 0.000% | 0 | 44.6% | 0.00% | 0 |
| 0% (Real Azure Base) | `bfd` | 6.1886 | 0.000% | 0 | 92.4% | 0.00% | 116 |
| 0% (Real Azure Base) | `threshold` | 6.1472 | 0.000% | 0 | 81.1% | 0.00% | 116 |
| 0% (Real Azure Base) | `iqr_mmt` | 7.2097 | 0.000% | 0 | 49.7% | 0.00% | 58 |
| 0% (Real Azure Base) | `predictive_uncalibrated` | 6.3444 | 0.000% | 0 | 63.3% | 0.00% | 131 |
| 0% (Real Azure Base) | `proposed` | 6.8135 | 0.000% | 0 | 54.2% | 0.00% | 92 |
| +15% (Synthetic Surge) | `static` | 10.3462 | 0.000% | 0 | 63.9% | 0.00% | 0 |
| +15% (Synthetic Surge) | `bfd` | 8.7788 | 54.365% | 41100 | 128.5% | 29.68% | 116 |
| +15% (Synthetic Surge) | `threshold` | 8.8825 | 71.429% | 54000 | 117.5% | 17.67% | 116 |
| +15% (Synthetic Surge) | `iqr_mmt` | 9.0553 | 0.000% | 0 | 71.3% | 0.00% | 58 |
| +15% (Synthetic Surge) | `predictive_uncalibrated` | 8.9516 | 0.000% | 0 | 91.9% | 0.00% | 131 |
| +15% (Synthetic Surge) | `proposed` | 8.9265 | 0.000% | 0 | 77.4% | 0.00% | 92 |
| +25% (Synthetic Surge) | `static` | 11.5409 | 0.000% | 0 | 77.9% | 0.00% | 0 |
| +25% (Synthetic Surge) | `bfd` | 9.2987 | 96.429% | 72900 | 151.6% | 51.59% | 116 |
| +25% (Synthetic Surge) | `threshold` | 9.2987 | 96.429% | 72900 | 140.2% | 40.26% | 116 |
| +25% (Synthetic Surge) | `iqr_mmt` | 10.6806 | 0.000% | 0 | 85.7% | 0.00% | 58 |
| +25% (Synthetic Surge) | `predictive_uncalibrated` | 11.1595 | 60.635% | 57300 | 110.0% | 10.65% | 131 |
| +25% (Synthetic Surge) | `proposed` | 10.7407 | 0.000% | 0 | 92.8% | 0.00% | 92 |
| +35% (Synthetic Surge) | `static` | 12.8399 | 0.000% | 0 | 91.8% | 0.00% | 0 |
| +35% (Synthetic Surge) | `bfd` | 9.3037 | 100.000% | 75600 | 172.9% | 72.86% | 116 |
| +35% (Synthetic Surge) | `threshold` | 9.3037 | 100.000% | 75600 | 162.6% | 62.58% | 116 |
| +35% (Synthetic Surge) | `iqr_mmt` | 12.6344 | 3.628% | 4800 | 100.6% | 2.29% | 58 |
| +35% (Synthetic Surge) | `predictive_uncalibrated` | 11.4977 | 100.000% | 94500 | 128.3% | 28.32% | 131 |
| +35% (Synthetic Surge) | `proposed` | 12.9447 | 19.400% | 33000 | 108.1% | 8.96% | 92 |

### Unmodified Task 10 Cohort B Pareto Frontier on (Energy, P99 Host CPU, Migrations)
- **Non-dominated (Pareto-optimal) algorithms:** `static, threshold, iqr_mmt, mad_mmt, lr_mmt, predictive_uncalibrated, proposed`.
- **Interpretation:** On unmodified zero-overload Azure 2019 Cohort B, `Threshold` and `BFD` occupy the minimum-energy corner (`6.15–6.19 kWh`, P99 `81–92%`), `IQR/MAD/LR-MMT` occupy the low-migration/low-utilization corner (`7.21 kWh`, `58` mig, P99 `49.7%`), and `Proposed` occupies an intermediate Pareto-efficient trade-off (`6.81 kWh`, `92` mig, P99 `54.2%`).
- **Surge Stress-Test Attribution (Task 11.2 Clarification):** `Proposed`'s `0.000% SLATAH` resilience at `+15%` and `+25%` is associated with its **conservative active-host headroom** (`6.17` active hosts / `54.2%` baseline P99 CPU), NOT real-world surge prediction. Consistently, `IQR-MMT` (`7.00` active hosts / `49.7%` baseline P99 CPU) also maintains `0.000% SLATAH` at `+15%` and `+25%` and outperforms `Proposed` at `+35%` (`3.628%` vs. `19.400% SLATAH`). These experiments demonstrate **simulated headroom resilience** under uniform unforecasted realized-$t+1$ surges.

---

## 6. Figures, Limitations & Next Research Direction

- Figures: `reports/phase2/figures/task11/azure2020_packing_and_specpower.png`, `reports/phase2/figures/task11/surge_stress_and_calibration.png`.
- **Preserved Limitations:** Azure 2019 remains 37.08 h with static RAM; Azure 2020 lacks dynamic CPU/RAM telemetry; controlled surge stress tests are synthetic perturbations; multi-day external validation still requires either Azure 2019 partitions 11–30 or Alibaba v2018.
