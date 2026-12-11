# Phase 2 – Task 7: Expanded 10-Partition Uncertainty Calibration Report

## 1. Provenance & Calibration Integrity
- **Execution Timestamp (UTC):** `2026-12-11T16:56:18.170092+00:00`
- **Git Commit Hash:** `09682d503932a5bf2df03e8703c4ccec1d819d86`
- **Calibration Window:** `steps 314..370` (**57 distinct timestamps**; Cohort A: `15,963` rows, Cohort B: `11,078` rows)
- **Test Window:** `steps 377..439` (**63 distinct timestamps**)
- **Statistical Caveat:** Finite-sample conformal quantiles (`ceil((n+1)*(1-alpha))`) are computed strictly on held-out calibration residuals. Because multiple VMs share temporal cluster dynamics and workload distributions evolve over 37 hours, empirical test coverage is reported honestly without claiming a formal i.i.d. distribution-free guarantee.

## Cohort A — Representative Production Workloads (300 VMs)

### Nominal 80% Prediction Interval

| Horizon | Method | Q Shift / Half-Width | Test PICP (%) | Test Coverage Error (%) | Below / Above (%) | MPIW | Winkler | Per-TS PICP (Mean ± SD) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `h1_5m` | Uncalibrated QuantileXGB | `—` | 92.30% | **12.30%** | 2.6% / 5.1% | 6.0785 | 8.5741 | 92.3% ± 1.8% |
| `h1_5m` | Split-Conformal (XGBoost) | `+1.6174` | 82.77% | **2.77%** | 8.5% / 8.8% | 3.1927 | 8.7672 | 82.8% ± 1.8% |
| `h1_5m` | Split-Conformal (TS-Block Sens.) | `+2.0497` | 86.02% | **6.02%** | 6.7% / 7.3% | 4.0060 | 8.9106 | 86.0% ± 1.7% |
| `h1_5m` | CQR (QuantileXGB) | `-0.1285` | 80.39% | **0.39%** | 14.2% / 5.4% | 5.8215 | 8.4755 | 80.4% ± 2.8% |
| `h1_5m` | CQR (TS-Block Sens.) | `-0.1115` | 82.46% | **2.46%** | 12.2% / 5.3% | 5.8554 | 8.4779 | 82.5% ± 2.5% |
| `h3_15m` | Uncalibrated QuantileXGB | `—` | 92.25% | **12.25%** | 2.7% / 5.0% | 6.3700 | 9.8670 | 92.2% ± 1.6% |
| `h3_15m` | Split-Conformal (XGBoost) | `+1.7253` | 83.42% | **3.42%** | 8.3% / 8.2% | 3.4114 | 10.5388 | 83.4% ± 1.9% |
| `h3_15m` | Split-Conformal (TS-Block Sens.) | `+2.2394` | 86.92% | **6.92%** | 6.3% / 6.7% | 4.3811 | 10.7555 | 86.9% ± 1.6% |
| `h3_15m` | CQR (QuantileXGB) | `-0.1264` | 81.01% | **1.01%** | 13.6% / 5.4% | 6.1171 | 9.7657 | 81.0% ± 2.4% |
| `h3_15m` | CQR (TS-Block Sens.) | `-0.0992` | 84.63% | **4.63%** | 10.1% / 5.3% | 6.1717 | 9.7730 | 84.6% ± 2.4% |
| `h6_30m` | Uncalibrated QuantileXGB | `—` | 91.64% | **11.64%** | 2.9% / 5.5% | 6.5760 | 10.6029 | 91.6% ± 1.7% |
| `h6_30m` | Split-Conformal (XGBoost) | `+1.9486` | 83.52% | **3.52%** | 7.9% / 8.6% | 3.8488 | 11.4781 | 83.5% ± 2.0% |
| `h6_30m` | Split-Conformal (TS-Block Sens.) | `+2.5413` | 86.93% | **6.93%** | 5.9% / 7.2% | 4.9484 | 11.7125 | 86.9% ± 1.9% |
| `h6_30m` | CQR (QuantileXGB) | `-0.1246` | 81.01% | **1.01%** | 13.3% / 5.7% | 6.3267 | 10.5068 | 81.0% ± 2.8% |
| `h6_30m` | CQR (TS-Block Sens.) | `-0.1000` | 84.29% | **4.29%** | 10.0% / 5.7% | 6.3759 | 10.5132 | 84.3% ± 2.8% |

### Nominal 90% Prediction Interval

| Horizon | Method | Q Shift / Half-Width | Test PICP (%) | Test Coverage Error (%) | Below / Above (%) | MPIW | Winkler | Per-TS PICP (Mean ± SD) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `h1_5m` | Uncalibrated QuantileXGB | `—` | 98.37% | **8.37%** | 0.3% / 1.4% | 15.6293 | 17.6941 | 98.4% ± 0.6% |
| `h1_5m` | Split-Conformal (XGBoost) | `+3.2747` | 91.73% | **1.73%** | 3.6% / 4.7% | 6.1917 | 13.3458 | 91.7% ± 1.4% |
| `h1_5m` | Split-Conformal (TS-Block Sens.) | `+4.6608` | 95.29% | **5.29%** | 1.7% / 3.0% | 8.4554 | 13.8688 | 95.3% ± 1.3% |
| `h1_5m` | CQR (QuantileXGB) | `-0.2342` | 90.28% | **0.28%** | 8.3% / 1.5% | 15.1610 | 17.4122 | 90.3% ± 1.5% |
| `h1_5m` | CQR (TS-Block Sens.) | `-0.1876` | 93.48% | **3.48%** | 5.1% / 1.4% | 15.2542 | 17.4288 | 93.5% ± 1.6% |
| `h3_15m` | Uncalibrated QuantileXGB | `—` | 98.21% | **8.21%** | 0.3% / 1.5% | 16.2690 | 19.5723 | 98.2% ± 0.8% |
| `h3_15m` | Split-Conformal (XGBoost) | `+3.7307` | 92.49% | **2.49%** | 3.2% / 4.3% | 7.0020 | 16.7563 | 92.5% ± 1.3% |
| `h3_15m` | Split-Conformal (TS-Block Sens.) | `+5.3049` | 95.33% | **5.33%** | 1.8% / 2.9% | 9.5187 | 17.4110 | 95.3% ± 1.1% |
| `h3_15m` | CQR (QuantileXGB) | `-0.2322` | 90.51% | **0.51%** | 8.0% / 1.6% | 15.8047 | 19.2956 | 90.5% ± 1.7% |
| `h3_15m` | CQR (TS-Block Sens.) | `-0.1930` | 92.88% | **2.88%** | 5.6% / 1.5% | 15.8830 | 19.3086 | 92.9% ± 1.5% |
| `h6_30m` | Uncalibrated QuantileXGB | `—` | 98.06% | **8.06%** | 0.4% / 1.5% | 16.6006 | 20.6059 | 98.1% ± 0.6% |
| `h6_30m` | Split-Conformal (XGBoost) | `+4.1275` | 92.47% | **2.47%** | 3.0% / 4.6% | 7.6915 | 18.0166 | 92.5% ± 1.4% |
| `h6_30m` | Split-Conformal (TS-Block Sens.) | `+5.5929` | 95.27% | **5.27%** | 1.7% / 3.0% | 9.9908 | 18.5860 | 95.3% ± 1.1% |
| `h6_30m` | CQR (QuantileXGB) | `-0.2259` | 90.80% | **0.80%** | 7.6% / 1.6% | 16.1487 | 20.3340 | 90.8% ± 1.6% |
| `h6_30m` | CQR (TS-Block Sens.) | `-0.1953` | 92.98% | **2.98%** | 5.5% / 1.6% | 16.2099 | 20.3451 | 93.0% ± 1.5% |

## Cohort B — Naturally High-CPU & Bursty Workloads (200 VMs)

### Nominal 80% Prediction Interval

| Horizon | Method | Q Shift / Half-Width | Test PICP (%) | Test Coverage Error (%) | Below / Above (%) | MPIW | Winkler | Per-TS PICP (Mean ± SD) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `h1_5m` | Uncalibrated QuantileXGB | `—` | 91.43% | **11.43%** | 5.2% / 3.4% | 22.5235 | 25.5761 | 91.4% ± 2.6% |
| `h1_5m` | Split-Conformal (XGBoost) | `+5.8575` | 82.99% | **2.99%** | 8.4% / 8.6% | 11.5256 | 23.7991 | 83.0% ± 4.1% |
| `h1_5m` | Split-Conformal (TS-Block Sens.) | `+6.8576` | 86.07% | **6.07%** | 6.7% / 7.3% | 13.4287 | 24.1682 | 86.1% ± 4.0% |
| `h1_5m` | CQR (QuantileXGB) | `-0.6790` | 78.57% | **1.43%** | 17.0% / 4.5% | 21.1656 | 25.1721 | 78.6% ± 3.5% |
| `h1_5m` | CQR (TS-Block Sens.) | `-0.4620` | 83.64% | **3.64%** | 12.4% / 4.0% | 21.5995 | 25.1966 | 83.6% ± 3.5% |
| `h3_15m` | Uncalibrated QuantileXGB | `—` | 90.78% | **10.78%** | 5.2% / 4.1% | 25.5386 | 30.5323 | 90.8% ± 2.8% |
| `h3_15m` | Split-Conformal (XGBoost) | `+7.4377` | 83.39% | **3.39%** | 8.3% / 8.3% | 14.7083 | 31.6998 | 83.4% ± 3.5% |
| `h3_15m` | Split-Conformal (TS-Block Sens.) | `+8.7846` | 86.65% | **6.65%** | 6.5% / 6.9% | 17.2268 | 32.2211 | 86.7% ± 2.7% |
| `h3_15m` | CQR (QuantileXGB) | `-0.6183` | 79.09% | **0.91%** | 16.0% / 4.9% | 24.3020 | 30.1663 | 79.1% ± 3.3% |
| `h3_15m` | CQR (TS-Block Sens.) | `-0.4424` | 83.49% | **3.49%** | 11.9% / 4.6% | 24.6537 | 30.1857 | 83.5% ± 3.3% |
| `h6_30m` | Uncalibrated QuantileXGB | `—` | 90.97% | **10.97%** | 5.0% / 4.1% | 27.2403 | 32.7779 | 91.0% ± 2.3% |
| `h6_30m` | Split-Conformal (XGBoost) | `+7.6209` | 82.10% | **2.10%** | 9.6% / 8.3% | 15.0495 | 35.2891 | 82.1% ± 3.3% |
| `h6_30m` | Split-Conformal (TS-Block Sens.) | `+8.8800` | 84.79% | **4.79%** | 8.1% / 7.1% | 17.4093 | 35.5744 | 84.8% ± 3.1% |
| `h6_30m` | CQR (QuantileXGB) | `-0.6461` | 78.95% | **1.05%** | 16.3% / 4.8% | 25.9482 | 32.4113 | 78.9% ± 2.9% |
| `h6_30m` | CQR (TS-Block Sens.) | `-0.5046` | 81.92% | **1.92%** | 13.6% / 4.5% | 26.2312 | 32.4158 | 81.9% ± 3.0% |

### Nominal 90% Prediction Interval

| Horizon | Method | Q Shift / Half-Width | Test PICP (%) | Test Coverage Error (%) | Below / Above (%) | MPIW | Winkler | Per-TS PICP (Mean ± SD) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `h1_5m` | Uncalibrated QuantileXGB | `—` | 98.27% | **8.27%** | 1.0% / 0.8% | 46.1989 | 47.6025 | 98.3% ± 0.9% |
| `h1_5m` | Split-Conformal (XGBoost) | `+9.9350` | 92.17% | **2.17%** | 3.5% / 4.3% | 18.9942 | 34.0097 | 92.2% ± 2.4% |
| `h1_5m` | Split-Conformal (TS-Block Sens.) | `+12.9385` | 95.02% | **5.02%** | 2.2% / 2.8% | 24.0079 | 35.2383 | 95.0% ± 1.4% |
| `h1_5m` | CQR (QuantileXGB) | `-0.9696` | 88.28% | **1.72%** | 10.6% / 1.1% | 44.2597 | 46.6471 | 88.3% ± 2.0% |
| `h1_5m` | CQR (TS-Block Sens.) | `-0.6699` | 93.44% | **3.44%** | 5.6% / 0.9% | 44.8591 | 46.6844 | 93.4% ± 1.6% |
| `h3_15m` | Uncalibrated QuantileXGB | `—` | 97.75% | **7.75%** | 1.2% / 1.1% | 49.7197 | 52.4005 | 97.8% ± 1.0% |
| `h3_15m` | Split-Conformal (XGBoost) | `+12.7621` | 92.08% | **2.08%** | 3.6% / 4.3% | 24.0851 | 45.9367 | 92.1% ± 2.0% |
| `h3_15m` | Split-Conformal (TS-Block Sens.) | `+16.9398` | 94.72% | **4.72%** | 2.4% / 2.9% | 30.5609 | 47.0379 | 94.7% ± 1.5% |
| `h3_15m` | CQR (QuantileXGB) | `-0.9349` | 88.42% | **1.58%** | 10.2% / 1.3% | 47.8500 | 51.5027 | 88.4% ± 2.0% |
| `h3_15m` | CQR (TS-Block Sens.) | `-0.6747` | 93.08% | **3.08%** | 5.7% / 1.3% | 48.3704 | 51.5409 | 93.1% ± 1.7% |
| `h6_30m` | Uncalibrated QuantileXGB | `—` | 97.61% | **7.61%** | 1.2% / 1.1% | 51.9573 | 55.1018 | 97.6% ± 1.1% |
| `h6_30m` | Split-Conformal (XGBoost) | `+14.0549` | 91.39% | **1.39%** | 4.7% / 3.9% | 26.2891 | 50.8826 | 91.4% ± 1.9% |
| `h6_30m` | Split-Conformal (TS-Block Sens.) | `+18.4022` | 93.89% | **3.89%** | 3.3% / 2.8% | 32.9553 | 51.1979 | 93.9% ± 1.8% |
| `h6_30m` | CQR (QuantileXGB) | `-0.9525` | 88.25% | **1.75%** | 10.3% / 1.4% | 50.0523 | 54.2191 | 88.2% ± 2.0% |
| `h6_30m` | CQR (TS-Block Sens.) | `-0.7233` | 92.27% | **2.27%** | 6.4% / 1.3% | 50.5107 | 54.2205 | 92.3% ± 1.8% |

