# Phase 2 – Task 6: Workload Anomaly Detection Evaluation Report

## 1. Provenance & Methodology Overview
- **Execution Timestamp (UTC):** `2026-12-11T16:13:58.129446+00:00`
- **Source Script:** `scripts/run_phase2_anomaly_detection.py`
- **Git Commit Hash:** `e41640f76691c4cd5959a6c6b6a4cef31abb783f`
- **Random Seed:** `42`
- **Target Calibration Tail Rate (`alpha`):** `0.05` (nominal `5.0%` upper-tail flagging rate calibrated via finite-sample conformal quantile strictly on `Calibration`)
- **Feature Set (`IsolationForest` & `ForecastResidual`):** `17` backward-looking CPU features (`ANOMALY_FEATURE_COLS`, zero future targets, zero hour-of-day extrapolation)
- **Scientific Honesty Note:** Azure 2019 CPU traces do **not** provide verified ground-truth anomaly labels. Real-world evaluation therefore reports unlabeled score distributions, empirical detection rates vs. nominal tail rates, temporal dynamics, surge/drop ratios, and cross-detector consistency — **never** fabricated real-world precision/recall/F1. Controlled synthetic perturbation sensitivity tests are executed strictly on isolated in-memory copies and reported in a dedicated section below.

## 2. Implemented Anomaly Detection Models
1. **Isolation Forest (`isolation_forest`):** Multivariate tree-isolation detector (`StandardScaler` + `IsolationForest`, `n_estimators=200`) fitted strictly on `Train`; `max_samples` selected on `Validation` by minimizing train-to-validation quantile shift. Uses textbook Liu et al. (2008) positive anomaly score `-score_samples(X) ∈ (0, 1]` (higher = more anomalous). Rows with missing backward features receive `NaN` scores without imputation.
2. **Rolling Statistical MAD (`rolling_mad`):** Strictly causal per-VM rolling median & Median Absolute Deviation detector over contiguous past window `[t - W .. t - 1]` (never bridging across missing timestamp gaps). Minimum MAD floor fitted strictly on `Train`; window `W ∈ {6, 12, 18}` selected on `Validation`. Score: `|cpu(t) - median| / max(1.4826 * MAD, floor)`.
3. **Forecast-Residual Anomaly Detector (`forecast_residual`):** Causal 1-step-ahead (`h=1`) forecaster (`Ridge` / `XGBoost` candidates fitted strictly on `Train` pairs with target step `<= train_step_max`, winner selected by `Validation` RMSE). Observation `(vm, t)` is scored strictly by `|avg_cpu(t) - y_hat(t | t-1)|` using contiguous prior step `t-1`.

## 3. Purged 4-Way Chronological Split Alignment (`purge_gap_steps = 6`)

| Split | Step Range | Distinct Timestamps | Cohort A Rows | Cohort B Rows | Role |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Train** | `3..244` | 242 | 69,451 | 48,139 | Fit scalers, Isolation Forest, MAD floor, h=1 forecasters (aligned with Cohort B cutoff `<= 244`) |
| Purge Gap 1 | `245..250` | 6 | — | — | Eliminates leakage into validation |
| **Validation** | `251..307` | 57 | 15,818 | 11,199 | Model & hyperparameter selection only |
| Purge Gap 2 | `308..313` | 6 | — | — | Eliminates leakage into calibration |
| **Calibration** | `314..370` | 57 | 16,028 | 11,186 | Conformal threshold `tau` & `[0, 1]` severity scale calibration only |
| Purge Gap 3 | `371..376` | 6 | — | — | Eliminates leakage into test |
| **Test (Untouched)** | `377..445` | 69 | 19,249 | 13,387 | Final out-of-sample unlabeled evaluation |

## 4. Real-World Unlabeled Evaluation on Test Split (`steps 377..445`)

### Cohort A — Representative Production Workloads (`300` VMs, Mean CPU `8.31%`, P95 `29.63%`)

| Detector | Selected Config | Cal. Threshold (`tau`) | Cal. Rate (%) | Test Rate (%) | Drift vs 5% | Test Scored Cov. (%) | Surge Share (%) | Score Median / P95 / Max | Per-TS Rate (Mean ± SD / Max) | Fit / Score (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `isolation_forest` | trees=200, max_s=512 | `0.5808` | 4.99% | **4.32%** | -0.68% | 99.72% | 48.1% | 0.372 / 0.577 / 0.79 | 4.32% ± 0.65% / 5.40% | 11829 / 3545 |
| `rolling_mad` | W=12, floor=0.500 | `3.4242` | 4.99% | **4.23%** | -0.77% | 99.52% | 94.7% | 0.452 / 3.025 / 170.54 | 4.23% ± 1.27% / 7.14% | 65181 / 18098 |
| `forecast_residual` | XGBoost_d5_lr0.05 (val_rmse=3.961) | `5.5139` | 4.99% | **3.42%** | -1.57% | 99.65% | 67.7% | 0.478 / 4.508 / 84.79 | 3.42% ± 0.89% / 5.71% | 2792 / 861 |

**Cross-Detector Consistency on Test (`19,156` common scored rows):**
- At least 1 detector flagged: `1,727` (`9.02%`)
- Consensus ≥ 2 detectors: `466` (`2.43%`)
- Unanimous (all 3 detectors): `93` (`0.48%`)

| Detector Pair | Both Flagged | Jaccard Overlap | Spearman Score Corr (`rho`) |
| :--- | :---: | :---: | :---: |
| `forecast_residual vs isolation_forest` | 274 | 0.2281 | 0.4373 |
| `forecast_residual vs rolling_mad` | 264 | 0.2202 | 0.5185 |
| `isolation_forest vs rolling_mad` | 114 | 0.0750 | 0.3202 |

### Cohort B — Naturally High-CPU & Bursty Workloads (`200` VMs, Mean CPU `30.87%`, P95 `89.23%`)

| Detector | Selected Config | Cal. Threshold (`tau`) | Cal. Rate (%) | Test Rate (%) | Drift vs 5% | Test Scored Cov. (%) | Surge Share (%) | Score Median / P95 / Max | Per-TS Rate (Mean ± SD / Max) | Fit / Score (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `isolation_forest` | trees=200, max_s=512 | `0.5656` | 4.99% | **3.52%** | -1.48% | 99.84% | 35.1% | 0.421 / 0.549 / 0.70 | 3.51% ± 1.00% / 6.28% | 10223 / 2656 |
| `rolling_mad` | W=18, floor=1.513 | `3.7720` | 4.99% | **4.53%** | -0.47% | 99.69% | 69.8% | 0.652 / 3.491 / 63.61 | 4.53% ± 1.37% / 8.76% | 12992 / 5862 |
| `forecast_residual` | XGBoost_d5_lr0.05 (val_rmse=7.514) | `16.5619` | 4.99% | **3.61%** | -1.39% | 99.79% | 58.7% | 1.847 / 13.401 / 80.59 | 3.61% ± 1.12% / 5.91% | 2772 / 548 |

**Cross-Detector Consistency on Test (`13,345` common scored rows):**
- At least 1 detector flagged: `1,123` (`8.41%`)
- Consensus ≥ 2 detectors: `356` (`2.67%`)
- Unanimous (all 3 detectors): `77` (`0.58%`)

| Detector Pair | Both Flagged | Jaccard Overlap | Spearman Score Corr (`rho`) |
| :--- | :---: | :---: | :---: |
| `forecast_residual vs isolation_forest` | 211 | 0.2851 | 0.3174 |
| `forecast_residual vs rolling_mad` | 160 | 0.1726 | 0.3628 |
| `isolation_forest vs rolling_mad` | 139 | 0.1487 | -0.0351 |

## 5. Controlled Synthetic Perturbation Sensitivity Validation (Isolated In-Memory Copy)

> **Strictly Segregated from Real-World Evaluation:** Perturbations were injected exclusively into an isolated in-memory copy of the test window without altering original datasets or refitting detectors. Values measure controlled perturbation sensitivity, **not** real-world Azure ground-truth accuracy.

### Cohort A — Representative Production Workloads — Synthetic Sensitivity

| Archetype | Injected Onsets | IsolationForest Onset Sens. (Lift / Sev.) | RollingMAD Onset Sens. (Lift / Sev.) | ForecastResidual Onset Sens. (Lift / Sev.) |
| :--- | :---: | :---: | :---: | :---: |
| `point_spike_plus25` | 40 | **12.5%** (1.34x / 0.39) | **100.0%** (33.94x / 0.92) | **100.0%** (20.23x / 0.88) |
| `point_spike_plus50` | 40 | **32.5%** (1.45x / 0.50) | **97.5%** (64.20x / 0.95) | **100.0%** (40.35x / 0.98) |
| `sustained_shift_plus30_4steps` | 40 | **15.0%** (1.37x / 0.42) | **100.0%** (40.77x / 0.93) | **100.0%** (24.49x / 0.92) |
| `sudden_drop_minus35` | 25 | **79.2%** (1.59x / 0.67) | **78.3%** (23.02x / 0.69) | **95.8%** (22.00x / 0.85) |

### Cohort B — Naturally High-CPU & Bursty Workloads — Synthetic Sensitivity

| Archetype | Injected Onsets | IsolationForest Onset Sens. (Lift / Sev.) | RollingMAD Onset Sens. (Lift / Sev.) | ForecastResidual Onset Sens. (Lift / Sev.) |
| :--- | :---: | :---: | :---: | :---: |
| `point_spike_plus25` | 40 | **5.0%** (1.13x / 0.26) | **87.5%** (8.89x / 0.66) | **92.5%** (6.19x / 0.64) |
| `point_spike_plus50` | 40 | **22.5%** (1.26x / 0.47) | **95.0%** (16.43x / 0.81) | **100.0%** (12.76x / 0.91) |
| `sustained_shift_plus30_4steps` | 40 | **5.0%** (1.14x / 0.28) | **95.0%** (9.80x / 0.69) | **97.5%** (7.65x / 0.73) |
| `sudden_drop_minus35` | 40 | **32.5%** (1.23x / 0.42) | **75.0%** (7.44x / 0.55) | **85.0%** (7.31x / 0.68) |

## 6. Optimization Integration Contract
- Downstream multi-objective consolidation consumes standardized `AnomalySignal` records (`vm_id`, `timestamp`, `anomaly_score`, `anomaly_severity ∈ [0, 1]`, `is_anomaly`, `direction`) from `ml/anomaly/base.py` or the saved Parquet tables in `data/processed/phase2/anomaly_detection/`.
- Anomaly detectors are strictly read-only advisors and never trigger host shutdowns or VM migrations directly.

## 7. Known Limitations
- **No Ground-Truth Anomaly Labels:** Azure 2019 does not publish verified incident/anomaly labels; threshold `tau` controls nominal calibration-period tail flagging rate (`5%`), not true anomaly prevalence.
- **Temporal Span (37.08 hours / 10 of 195 partitions):** Captures >1.5 diurnal cycles, so time-of-day shifts across Train (`0..20.3h`), Val (`20.9..25.7h`), Cal (`26.3..31.0h`), and Test (`31.6..37.1h`) can induce mild non-stationarity in empirical test flagging rates relative to the nominal 5% calibration target.
- **CPU-Only Dynamics:** Anomaly detection operates on dynamic CPU telemetry only; RAM capacity metadata from `vmtable.csv.gz` is static.
- **Cross-VM Temporal Dependence:** Like Task 3 conformal intervals, multiple VMs at the same timestamp share cluster shocks; finite-sample quantiles across VM-timestamp calibration pairs provide empirical calibration rather than an i.i.d. coverage theorem.
