# Phase 2 – Task 7: Forecast, Uncertainty & Anomaly Integration Report

## 1. Provenance & Causal Alignment Verification
- **Execution Timestamp (UTC):** `2026-12-11T16:56:18.170092+00:00`
- **Git Commit Hash:** `09682d503932a5bf2df03e8703c4ccec1d819d86`
- **Join Guarantee:** Strictly `one_to_one` left join on `(vm_id, timestamp)` at decision time `t` (zero many-to-many expansion; zero future anomaly leakage from `t + h`).
- **Combined Anomaly Aggregation (No Arbitrary Weights):** Parameter-free equal-weight mean (`nanmean`) across available finite calibrated `[0, 1]` per-detector severities (`iforest_severity`, `rolling_mad_severity`, `forecast_residual_severity`), thresholded via finite-sample conformal quantile (`alpha = 0.05`) strictly on `Calibration (steps 314..370)`. All individual raw detector scores and severities are preserved.
- **Cohort A Combined Flag Rate:** Cal=`4.98%` -> Test=`3.48%` (threshold=`0.3819`)
- **Cohort B Combined Flag Rate:** Cal=`4.93%` -> Test=`3.76%` (threshold=`0.4006`)

## 2. Forecasting Ablation: Without (Variant A) vs. With Causal Anomaly Features (Variant B)

> Variant B adds ONLY strictly causal raw anomaly scores (`iforest_score`, `rolling_mad_score`, `forecast_residual_score`, zero Calibration threshold leakage) to the 17 base features, evaluated on identical common-valid test rows.

| Cohort | Horizon | Variant A Model (Test RMSE / MAE / $R^2$) | Variant B Model (Test RMSE / MAE / $R^2$) | Val RMSE Delta (B - A) | Test RMSE Delta (B - A) | Justified by Val? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| cohort_a | `h1_5m` | XGBoost (3.2586 / 1.2308 / 0.8916) | XGBoost (3.2737 / 1.2984 / 0.8906) | -0.0261 | **+0.0151** | `True` |
| cohort_a | `h3_15m` | XGBoost (4.3105 / 1.4512 / 0.8125) | Ridge (4.4817 / 1.6740 / 0.7973) | +0.0185 | **+0.1712** | `False` |
| cohort_a | `h6_30m` | XGBoost (4.6085 / 1.6014 / 0.7888) | XGBoost (4.6234 / 1.6051 / 0.7875) | +0.0155 | **+0.0149** | `False` |
| cohort_b | `h1_5m` | XGBoost (7.0432 / 3.6926 / 0.9165) | XGBoost (7.1286 / 3.7591 / 0.9144) | +0.0145 | **+0.0854** | `False` |
| cohort_b | `h3_15m` | XGBoost (9.4805 / 4.8764 / 0.8488) | XGBoost (9.4569 / 4.8364 / 0.8495) | +0.0012 | **-0.0236** | `False` |
| cohort_b | `h6_30m` | XGBoost (10.3022 / 5.2949 / 0.8210) | XGBoost (10.0936 / 5.1640 / 0.8282) | -0.0512 | **-0.2086** | `True` |

## 3. Anomaly-Stratified Uncertainty Evaluation on Test (Nominal 90% Intervals)

Demonstrates how forecast errors and upper-bound SLA misses behave on **Normal** vs. **Anomaly-Flagged** test observations, directly informing Task 8's anomaly-aware consolidation headroom:

| Cohort | Horizon | Method | Normal Rows (RMSE / PICP / Above%) | Anomaly-Flagged Rows (RMSE / PICP / Above%) |
| :--- | :---: | :--- | :---: | :---: |
| cohort_a | `h1_5m` | Split-Conformal 90% | 16,837 (2.45 / 93.5% / 3.9%) | 607 (12.04 / 41.2% / 27.4%) |
| cohort_a | `h1_5m` | CQR 90% | 16,837 (2.62 / 90.6% / 1.1%) | 607 (15.06 / 82.5% / 12.5%) |
| cohort_a | `h3_15m` | Split-Conformal 90% | 16,837 (3.51 / 94.2% / 3.6%) | 607 (14.11 / 44.5% / 22.2%) |
| cohort_a | `h3_15m` | CQR 90% | 16,837 (3.66 / 90.7% / 1.2%) | 607 (15.56 / 84.8% / 9.9%) |
| cohort_a | `h6_30m` | Split-Conformal 90% | 16,837 (4.11 / 94.1% / 4.0%) | 607 (12.29 / 47.8% / 21.2%) |
| cohort_a | `h6_30m` | CQR 90% | 16,837 (4.35 / 91.1% / 1.3%) | 607 (13.11 / 83.0% / 10.4%) |
| cohort_b | `h1_5m` | Split-Conformal 90% | 11,697 (6.10 / 93.8% / 3.6%) | 457 (19.15 / 50.5% / 23.0%) |
| cohort_b | `h1_5m` | CQR 90% | 11,697 (6.42 / 88.7% / 0.9%) | 457 (20.90 / 78.3% / 6.6%) |
| cohort_b | `h3_15m` | Split-Conformal 90% | 11,697 (8.40 / 94.0% / 3.6%) | 457 (24.33 / 44.4% / 22.5%) |
| cohort_b | `h3_15m` | CQR 90% | 11,697 (8.72 / 88.9% / 1.1%) | 457 (24.67 / 77.2% / 6.3%) |
| cohort_b | `h6_30m` | Split-Conformal 90% | 11,697 (9.26 / 93.2% / 3.2%) | 457 (25.11 / 44.2% / 19.9%) |
| cohort_b | `h6_30m` | CQR 90% | 11,697 (9.40 / 88.7% / 1.3%) | 457 (25.26 / 76.6% / 4.2%) |

## 4. Unified Prediction Interface Ready for Task 8
- **Cohort A Unified Parquet:** `data/processed/phase2/forecasting_uncertainty/cohort_a_unified_predictions.parquet` (`400,884` rows, `14.88` MB)
- **Cohort B Unified Parquet:** `data/processed/phase2/forecasting_uncertainty/cohort_b_unified_predictions.parquet` (`278,784` rows, `10.31` MB)
- **Optimizer Provider API:** `ml.forecasting.integration.UnifiedForecastProvider.from_parquet(...).get_step_predictions(step_index, horizon_steps, nominal_coverage, calibration_method)` returns `{vm_id: UnifiedPredictionRecord}` with calibrated lower/upper bounds, individual detector scores, combined anomaly severity, anomaly flag, and surge/drop direction.

## 5. Known Limitations
- Adding raw anomaly scores as point-forecast input features yields modest, mixed, or neutral RMSE shifts depending on horizon and cohort; the primary value of anomaly signals is **risk stratification and dynamic safety-margin modulation** (Section 3 shows substantially higher forecast error and upper-bound exceedance during anomaly-flagged steps), not point-RMSE magic.
- Conformal calibration reduces coverage error dramatically relative to uncalibrated Quantile XGBoost, though non-stationary shifts across the 37-hour trace mean no formal i.i.d. distribution-free guarantee holds.
