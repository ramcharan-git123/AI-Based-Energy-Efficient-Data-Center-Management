# Phase 2 — Task 3: Forecasting Upgrade & Uncertainty Calibration Report

## 1. Provenance & Experimental Configuration
- **Execution Timestamp (UTC):** `2026-12-11T09:28:09.862501+00:00`
- **Source Script:** `scripts/run_phase2_forecasting_calibration.py`
- **Git Commit Hash:** `8328ed7c65f8bb3a64973249ac3e7cdb33aef35a`
- **Random Seed:** `42`
- **Dataset:** `Azure Public Dataset v2 (2019)` (Uses 3 of 195 total Azure 2019 CPU reading partitions (all locally available partitions; does NOT represent the full 30-day 195-partition trace).)
- **Partitions Used:** `trace_data_vm_cpu_readings_vm_cpu_readings-file-1-of-195.csv.gz`, `trace_data_vm_cpu_readings_vm_cpu_readings-file-2-of-195.csv.gz`, `trace_data_vm_cpu_readings_vm_cpu_readings-file-3-of-195.csv.gz`
- **Feature Set:** `17` leakage-safe features (`PHASE2_FEATURE_COLS`, omitting `hour_sin`/`hour_cos`)
- **LightGBM Status:** Not installed in project .venv or requirements.txt; skipped to avoid unverified external dependency changes.
- **LSTM/GRU Feasibility:** `False` — PyTorch/TensorFlow are not installed, and more fundamentally the 3-of-195 locally available Azure 2019 partitions span only 11.08 hours (125 usable 5-minute steps, <1 diurnal cycle; only 27/197 VMs have unbroken timelines; 63 training steps before val/cal/test purge gaps and 18 test steps). Sequence models with a 12-24 step lookback window would have ~45-55 highly autocorrelated training timestamps and cannot support a scientifically valid deep-learning comparison.

## 2. Purged 4-Way Chronological Split Boundaries (`purge_gap_steps = 6`)

| Split | Step Indices | Distinct Timestamps | VM-Level Rows | Role |
| :--- | :---: | :---: | :---: | :--- |
| Train (Selection) | `3..65` | 63 | 12140 | Candidate fitting during hyperparameter search |
| Purge Gap 1 | `66..71` | 6 | — | Eliminates target leakage into validation |
| Validation (Model Selection) | `72..84` | 13 | 2463 | Strictly model & hyperparameter selection |
| Train (Refit) | `3..84` | 82 | 15757 | Refit winning configuration after selection |
| Purge Gap 2 | `85..90` | 6 | — | Eliminates target leakage into calibration |
| Calibration | `91..103` | 13 | 2452 | Strictly conformal calibration (unseen by fit & selection) |
| Purge Gap 3 | `104..109` | 6 | — | Eliminates target leakage into test |
| **Test (Untouched Final Eval)** | **`110..127`** | **18** | **3213** | **Identical to Task 2; evaluated once** |

## 3. Point Forecasting Results on Test Set (`steps 110..127`)

### Horizon `h1_5m` (5 min) — Selected Best Point Model (by Val RMSE): **XGBoost**

| Model | Val RMSE (Select) | Test MAE | Test RMSE | Test $R^2$ | RMSE Impr% vs Pers. | Train (ms) | Predict (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Persistence | 5.3140 | 1.6937 | 3.7529 | 0.9013 | +0.00% | 0.00 | 0.39 |
| Ridge | 4.6919 | 1.6827 | 3.3135 | 0.9231 | +11.71% | 42.08 | 4.08 |
| RandomForest | 4.4660 | 1.4077 | 3.2277 | 0.9270 | +13.99% | 3931.42 | 42.71 |
| XGBoost | 4.2681 | 1.4427 | 3.1606 | 0.9300 | +15.78% | 166.05 | 3.40 |

### Horizon `h3_15m` (15 min) — Selected Best Point Model (by Val RMSE): **Ridge**

| Model | Val RMSE (Select) | Test MAE | Test RMSE | Test $R^2$ | RMSE Impr% vs Pers. | Train (ms) | Predict (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Persistence | 6.9063 | 1.9547 | 4.6694 | 0.8492 | +0.00% | 0.07 | 0.24 |
| Ridge | 5.4779 | 1.8500 | 3.8877 | 0.8955 | +16.74% | 21.01 | 5.17 |
| RandomForest | 5.5467 | 1.7761 | 4.5482 | 0.8569 | +2.60% | 6720.56 | 179.06 |
| XGBoost | 5.5732 | 1.7628 | 3.9032 | 0.8946 | +16.41% | 443.48 | 7.01 |

### Horizon `h6_30m` (30 min) — Selected Best Point Model (by Val RMSE): **Ridge**

| Model | Val RMSE (Select) | Test MAE | Test RMSE | Test $R^2$ | RMSE Impr% vs Pers. | Train (ms) | Predict (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Persistence | 7.9382 | 2.3326 | 5.9547 | 0.7623 | +0.00% | 0.00 | 0.16 |
| Ridge | 6.4058 | 2.0428 | 4.8224 | 0.8441 | +19.02% | 18.02 | 2.81 |
| RandomForest | 6.6959 | 1.9383 | 5.2894 | 0.8125 | +11.17% | 3954.96 | 118.61 |
| XGBoost | 6.6537 | 2.0165 | 5.3620 | 0.8073 | +9.95% | 552.92 | 7.50 |

## 4. Uncertainty Calibration Comparison on Test Set (`steps 110..127`)

Calibration used **2,452 VM-level observations** spanning **13 distinct calibration timestamps** (multiple VMs per timestamp are temporally dependent, NOT 2,452 independent time points).

### Nominal 80% Prediction Interval

| Horizon | Method | Q Shift / Half-Width | Test PICP (%) | Test Coverage Error (%) | Below / Above (%) | MPIW | Winkler | Per-TS PICP (Mean ± SD) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `h1_5m` | Uncalibrated QuantileXGBoost | `—` | 88.39% | **8.39%** | 5.8% / 5.8% | 5.4037 | 7.7872 | 88.4% ± 1.8% |
| `h1_5m` | Split-Conformal (XGBoost) | `+1.9053` | 79.96% | **0.04%** | 10.6% / 9.5% | 3.7038 | 9.6958 | 80.2% ± 2.9% |
| `h1_5m` | Split-Conformal (TS-Block Sensitivity) | `+2.2043` | 82.60% | **2.60%** | 8.9% / 8.5% | 4.2503 | 9.6846 | 82.7% ± 2.6% |
| `h1_5m` | CQR (QuantileXGBoost) | `-0.0817` | 79.77% | **0.23%** | 14.0% / 6.2% | 5.2403 | 7.7482 | 80.2% ± 3.3% |
| `h1_5m` | CQR (TS-Block Sensitivity) | `-0.0528` | 83.57% | **3.57%** | 10.3% / 6.1% | 5.2980 | 7.7537 | 83.8% ± 2.7% |
| `h3_15m` | Uncalibrated QuantileXGBoost | `—` | 87.74% | **7.74%** | 5.3% / 6.9% | 5.9373 | 9.1966 | 88.0% ± 2.9% |
| `h3_15m` | Split-Conformal (Ridge) | `+2.0929` | 78.56% | **1.44%** | 9.2% / 12.2% | 4.0969 | 11.8056 | 78.2% ± 2.7% |
| `h3_15m` | Split-Conformal (TS-Block Sensitivity) | `+2.4291` | 81.17% | **1.17%** | 7.7% / 11.1% | 4.7176 | 11.7498 | 80.8% ± 2.5% |
| `h3_15m` | CQR (QuantileXGBoost) | `-0.0760` | 78.59% | **1.41%** | 14.2% / 7.2% | 5.7852 | 9.1676 | 78.9% ± 3.2% |
| `h3_15m` | CQR (TS-Block Sensitivity) | `-0.0539` | 82.20% | **2.20%** | 10.6% / 7.2% | 5.8294 | 9.1691 | 82.3% ± 2.9% |
| `h6_30m` | Uncalibrated QuantileXGBoost | `—` | 87.46% | **7.46%** | 5.3% / 7.2% | 6.2089 | 10.2439 | 87.7% ± 2.9% |
| `h6_30m` | Split-Conformal (Ridge) | `+2.1846` | 77.40% | **2.60%** | 9.4% / 13.2% | 4.2881 | 13.0317 | 76.9% ± 3.4% |
| `h6_30m` | Split-Conformal (TS-Block Sensitivity) | `+2.5303` | 80.52% | **0.52%** | 7.5% / 11.9% | 4.9269 | 12.9452 | 80.4% ± 1.9% |
| `h6_30m` | CQR (QuantileXGBoost) | `-0.0817` | 77.40% | **2.60%** | 15.0% / 7.6% | 6.0456 | 10.2156 | 77.8% ± 3.7% |
| `h6_30m` | CQR (TS-Block Sensitivity) | `-0.0681` | 80.45% | **0.45%** | 12.0% / 7.5% | 6.0727 | 10.2141 | 80.9% ± 3.5% |

### Nominal 90% Prediction Interval

| Horizon | Method | Q Shift / Half-Width | Test PICP (%) | Test Coverage Error (%) | Below / Above (%) | MPIW | Winkler | Per-TS PICP (Mean ± SD) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `h1_5m` | Uncalibrated QuantileXGBoost | `—` | 97.67% | **7.67%** | 1.2% / 1.1% | 13.9514 | 15.5491 | 97.6% ± 1.0% |
| `h1_5m` | Split-Conformal (XGBoost) | `+3.1134` | 88.39% | **1.61%** | 5.5% / 6.1% | 5.8521 | 14.0936 | 88.2% ± 2.1% |
| `h1_5m` | Split-Conformal (TS-Block Sensitivity) | `+4.7999` | 94.43% | **4.43%** | 2.0% / 3.5% | 8.5402 | 14.0272 | 94.2% ± 2.1% |
| `h1_5m` | CQR (QuantileXGBoost) | `-0.1710` | 89.39% | **0.61%** | 9.4% / 1.2% | 13.6094 | 15.3839 | 89.7% ± 2.5% |
| `h1_5m` | CQR (TS-Block Sensitivity) | `-0.1461` | 91.63% | **1.63%** | 7.2% / 1.2% | 13.6592 | 15.3862 | 91.8% ± 1.9% |
| `h3_15m` | Uncalibrated QuantileXGBoost | `—` | 97.48% | **7.48%** | 1.0% / 1.5% | 14.8722 | 17.4752 | 97.4% ± 0.8% |
| `h3_15m` | Split-Conformal (Ridge) | `+3.8478` | 89.20% | **0.80%** | 3.8% / 7.0% | 7.1896 | 17.1562 | 88.8% ± 2.7% |
| `h3_15m` | Split-Conformal (TS-Block Sensitivity) | `+4.2986` | 91.19% | **1.19%** | 3.0% / 5.8% | 7.9189 | 17.0140 | 90.7% ± 2.9% |
| `h3_15m` | CQR (QuantileXGBoost) | `-0.1685` | 90.07% | **0.07%** | 8.3% / 1.6% | 14.5352 | 17.3087 | 90.2% ± 1.7% |
| `h3_15m` | CQR (TS-Block Sensitivity) | `-0.1399` | 92.44% | **2.44%** | 6.0% / 1.6% | 14.5924 | 17.3162 | 92.6% ± 1.4% |
| `h6_30m` | Uncalibrated QuantileXGBoost | `—` | 97.26% | **7.26%** | 1.3% / 1.4% | 15.2431 | 18.8388 | 97.4% ± 1.2% |
| `h6_30m` | Split-Conformal (Ridge) | `+3.7656` | 89.01% | **0.99%** | 3.4% / 7.6% | 7.0968 | 19.4326 | 88.7% ± 2.5% |
| `h6_30m` | Split-Conformal (TS-Block Sensitivity) | `+5.0803` | 93.28% | **3.28%** | 2.1% / 4.6% | 9.1864 | 19.2570 | 93.1% ± 1.9% |
| `h6_30m` | CQR (QuantileXGBoost) | `-0.1740` | 89.70% | **0.30%** | 8.8% / 1.5% | 14.8951 | 18.6750 | 90.0% ± 2.1% |
| `h6_30m` | CQR (TS-Block Sensitivity) | `-0.1416` | 92.69% | **2.69%** | 5.8% / 1.5% | 14.9598 | 18.6836 | 92.9% ± 1.4% |

## 5. Known Limitations
- Only 3 of 195 Azure 2019 CPU partitions are locally available (`11.08 hours`), yielding 13 calibration timestamps and 18 test timestamps.
- Multiple VM observations at the same timestamp share cross-VM cluster shocks and temporal autocorrelation; split-conformal and CQR provide empirical calibration diagnostics here rather than formal i.i.d. exchangeability guarantees.
- Timestamp-block sensitivity quantiles quantify cross-timestamp dispersion across `T=13` blocks and are more conservative than pooled VM-level quantiles.
