# Phase 2 – Task 7: Expanded 10-Partition Multi-Horizon Forecasting Report

## 1. Provenance & Chronological Split Protocol
- **Execution Timestamp (UTC):** `2026-12-11T16:56:18.170092+00:00`
- **Source Script:** `scripts/run_phase2_expanded_integration.py`
- **Git Commit Hash:** `09682d503932a5bf2df03e8703c4ccec1d819d86`
- **Random Seed:** `42`
- **Feature Set (Base Variant A):** `17` backward-looking CPU features (`PHASE2_FEATURE_COLS`)
- **Split Alignment Note:** Steps 440..445 lack target_h6 (which would extend past step 445); trimming test_step_max to 439 guarantees identical test timestamps across h=[1, 3, 6] while preserving Task 6 Train/Val/Cal boundaries and 6-step purge gaps verbatim.

| Split | Step Indices | Distinct Timestamps | Cohort A Rows | Cohort B Rows | Role |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Train (Selection)** | `3..244` | 242 | 68,630 | 47,675 | Fit candidate models (strictly `<= 244` Cohort B cutoff) |
| Purge Gap 1 | `245..250` | 6 | — | — | Prevents h=6 target leakage into Val |
| **Validation (Select)** | `251..307` | 57 | 15,455 | 10,928 | Strict model & hyperparameter selection |
| **Train (Refit)** | `3..307` | 305 | 85,654 | 59,741 | Refit winning config (`max target 313 < 314`) |
| Purge Gap 2 | `308..313` | 6 | — | — | Prevents h=6 target leakage into Cal |
| **Calibration** | `314..370` | 57 | 15,963 | 11,078 | Strictly conformal uncertainty calibration (`max target 376 < 377`) |
| Purge Gap 3 | `371..376` | 6 | — | — | Prevents h=6 target leakage into Test |
| **Test (Aligned Eval)** | `377..439` | 63 | 17,444 | 12,154 | Identical test samples across h=1, 3, 6 |

## Cohort A — Representative Production Workloads (300 VMs)

### Horizon `h1_5m` (5 min) — Selected by Val RMSE: **XGBoost**

| Model | Val RMSE | Test MAE | Test RMSE | Test $R^2$ | RMSE Impr. vs Pers. | Train (ms) | Predict (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Persistence | 4.5850 | 1.7439 | 4.0192 | 0.8355 | +0.00% | 0.0 | 0.64 |
| Ridge | 4.0629 | 1.6253 | 3.6044 | 0.8677 | +10.32% | 153.5 | 17.35 |
| RandomForest | 3.9954 | 1.1880 | 3.2707 | 0.8911 | +18.62% | 58792.8 | 130.95 |
| XGBoost | 3.8971 | 1.2360 | 3.2898 | 0.8898 | +18.15% | 1928.2 | 26.14 |
| QuantileXGBoost_P50 | pinball=0.5473 | 1.2390 | 3.8113 | 0.8521 | +5.17% | 10410.5 | 86.46 |

### Horizon `h3_15m` (15 min) — Selected by Val RMSE: **XGBoost**

| Model | Val RMSE | Test MAE | Test RMSE | Test $R^2$ | RMSE Impr. vs Pers. | Train (ms) | Predict (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Persistence | 6.0408 | 1.8815 | 5.1587 | 0.7310 | +0.00% | 0.0 | 0.92 |
| Ridge | 4.8963 | 1.7005 | 4.5314 | 0.7925 | +12.16% | 85.3 | 10.15 |
| RandomForest | 4.8707 | 1.4713 | 4.2666 | 0.8160 | +17.29% | 38356.4 | 101.98 |
| XGBoost | 4.8119 | 1.4582 | 4.3388 | 0.8097 | +15.89% | 1815.2 | 27.55 |
| QuantileXGBoost_P50 | pinball=0.6143 | 1.3348 | 4.6222 | 0.7841 | +10.40% | 8699.2 | 97.94 |

### Horizon `h6_30m` (30 min) — Selected by Val RMSE: **XGBoost**

| Model | Val RMSE | Test MAE | Test RMSE | Test $R^2$ | RMSE Impr. vs Pers. | Train (ms) | Predict (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Persistence | 6.5512 | 2.1982 | 6.0543 | 0.6351 | +0.00% | 0.0 | 0.42 |
| Ridge | 4.9454 | 1.8856 | 4.9446 | 0.7566 | +18.33% | 105.7 | 12.13 |
| RandomForest | 4.8643 | 1.5803 | 4.5881 | 0.7904 | +24.22% | 37825.8 | 111.80 |
| XGBoost | 4.8154 | 1.6099 | 4.6435 | 0.7853 | +23.30% | 1250.2 | 19.20 |
| QuantileXGBoost_P50 | pinball=0.6381 | 1.4395 | 4.9264 | 0.7584 | +18.63% | 10203.6 | 124.54 |

## Cohort B — Naturally High-CPU & Bursty Workloads (200 VMs)

### Horizon `h1_5m` (5 min) — Selected by Val RMSE: **XGBoost**

| Model | Val RMSE | Test MAE | Test RMSE | Test $R^2$ | RMSE Impr. vs Pers. | Train (ms) | Predict (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Persistence | 8.8572 | 4.5512 | 8.4187 | 0.8808 | +0.00% | 0.0 | 0.41 |
| Ridge | 8.1654 | 4.3838 | 7.7321 | 0.8995 | +8.16% | 76.9 | 8.22 |
| RandomForest | 7.7099 | 3.6852 | 7.1239 | 0.9147 | +15.38% | 37799.1 | 119.44 |
| XGBoost | 7.5548 | 3.6947 | 7.0452 | 0.9165 | +16.31% | 1387.2 | 23.62 |
| QuantileXGBoost_P50 | pinball=1.5835 | 3.7557 | 7.4932 | 0.9056 | +10.99% | 7078.9 | 62.79 |

### Horizon `h3_15m` (15 min) — Selected by Val RMSE: **XGBoost**

| Model | Val RMSE | Test MAE | Test RMSE | Test $R^2$ | RMSE Impr. vs Pers. | Train (ms) | Predict (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Persistence | 11.8274 | 5.3957 | 11.2968 | 0.7855 | +0.00% | 0.0 | 0.53 |
| Ridge | 10.3692 | 5.1357 | 9.7770 | 0.8394 | +13.45% | 93.6 | 10.29 |
| RandomForest | 10.2993 | 4.9712 | 9.6145 | 0.8447 | +14.89% | 23623.2 | 92.90 |
| XGBoost | 10.2291 | 4.8839 | 9.4935 | 0.8485 | +15.96% | 1505.8 | 22.21 |
| QuantileXGBoost_P50 | pinball=1.9241 | 4.4452 | 9.8045 | 0.8385 | +13.21% | 7405.0 | 87.67 |

### Horizon `h6_30m` (30 min) — Selected by Val RMSE: **XGBoost**

| Model | Val RMSE | Test MAE | Test RMSE | Test $R^2$ | RMSE Impr. vs Pers. | Train (ms) | Predict (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Persistence | 13.2200 | 6.0136 | 12.2528 | 0.7472 | +0.00% | 0.0 | 0.96 |
| Ridge | 11.4003 | 5.5318 | 10.5158 | 0.8138 | +14.18% | 92.9 | 15.54 |
| RandomForest | 11.3367 | 5.3489 | 10.3386 | 0.8200 | +15.62% | 38049.3 | 36.60 |
| XGBoost | 11.1815 | 5.3008 | 10.3095 | 0.8210 | +15.86% | 311.9 | 6.16 |
| QuantileXGBoost_P50 | pinball=2.1103 | 4.7201 | 10.4389 | 0.8165 | +14.80% | 1483.5 | 14.69 |

