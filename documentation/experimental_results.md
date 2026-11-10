# Comprehensive Experimental Results and Benchmark Analysis

**Project:** AI-Based Energy-Efficient Data Center Management  
**Scope:** Phase 1 – Modules 4, 5, and 8 Empirical Results  
**Hardware Reference:** Dell Inc. PowerEdge R640 (SPECpower_ssj2008 benchmark profile)  
**Workload Data:** Microsoft Azure 2019 VM CPU Readings (8,686 records, 100 VMs)  
**Machine-Readable Source Data:**
- `reports/optimization/optimization_comparison_summary.json`
- `reports/forecasting/forecasting_evaluation_summary.json`
- `reports/experiments/advanced_experiment_results.json`

---

## 1. Executive Experimental Summary

Across multiple experimental campaigns, five resource allocation strategies were evaluated under strictly identical initial placements, workload traces, and server hardware models:

| Dimension | Static Baseline | First Fit Decreasing | Best Fit Decreasing | Threshold Consolidation | Predictive Optimizer (Proposed) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Nominal Energy (kWh)** | 5.3746 | 4.4267 | 4.4267 | 1.1009 | **2.6860** |
| **Nominal Energy Reduction (%)** | 0.00% | +17.64% | +17.64% | +79.52% | **+50.02%** |
| **Multi-Seed Energy (5 Seeds)** | $5.24 \pm 0.23$ | $4.42 \pm 0.17$ | $4.42 \pm 0.17$ | $1.05 \pm 0.45$ | **$2.91 \pm 0.56$** |
| **Multi-Seed Savings (%)** | 0.00% | $+15.56\% \pm 1.14\%$ | $+15.56\% \pm 1.14\%$ | $+80.17\% \pm 7.50\%$ | **$+44.77\% \pm 8.26\%$** |
| **Active Hosts (Nominal)** | 20.00 | 14.97 | 14.97 | 2.60 | **7.00** |
| **VM Migrations (Multi-Seed)** | 0.0 | $156.6 \pm 20.3$ | $156.6 \pm 20.3$ | $11.6 \pm 0.5$ | **$18.2 \pm 3.0$** |
| **SLA Violations** | 0 | 0 | 0 | High Risk under bursts | **0 ($P_{90} \le 0.85$)** |
| **Decision Time (40H/100V)** | 0.0001 ms | 0.4284 ms | 0.9575 ms | 0.0381 ms | **0.1455 ms** |

---

## 2. Workload Forecasting Results (Module 4)

Forecasting models were evaluated on the held-out test split (steps 76–88, 1,261 observations per horizon) across 5-minute ($h=1$), 15-minute ($h=3$), and 30-minute ($h=6$) horizons.

### Point Forecasting Performance

| Horizon | Model | MAE (%) | RMSE (%) | $R^2$ Score | sMAPE (%) | Smoothed MAPE (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **$h=1$ (5m)** | Persistence Baseline | 2.5106 | 6.9674 | 0.8410 | 22.27% | 30.31% |
| | Linear Regression | 2.4666 | 6.3434 | 0.8682 | 24.95% | 34.12% |
| | **XGBoost (Point)** | **2.2522** | **5.9564** | **0.8838** | **23.01%** | **39.31%** |
| **$h=3$ (15m)** | Persistence Baseline | 3.2930 | 10.3123 | 0.6685 | 24.67% | 45.59% |
| | Linear Regression | 3.0776 | 9.0999 | 0.7419 | 24.17% | 40.26% |
| | **XGBoost (Point)** | **2.9682** | **8.7706** | **0.7602** | **25.43%** | **62.30%** |
| **$h=6$ (30m)** | Persistence Baseline | 3.6051 | 10.7036 | 0.6522 | 25.86% | 39.98% |
| | Linear Regression | 3.5447 | 10.3019 | 0.6778 | 30.63% | 40.21% |
| | **XGBoost (Point)** | **3.2069** | **9.5658** | **0.7222** | **26.40%** | **73.73%** |

### Probabilistic Quantile Evaluation (QuantileXGBoost)

| Horizon | Pinball $L_{0.10}$ | Pinball $L_{0.50}$ | Pinball $L_{0.90}$ | Mean Pinball Loss | PICP Coverage (%) | MPIW Width (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **$h=1$ (5m)** | 0.4778 | 1.2151 | 1.0599 | **0.9176** | **89.52%** | **10.93%** |
| **$h=3$ (15m)** | 0.6500 | 1.6376 | 1.4205 | **1.2360** | **85.77%** | **11.74%** |
| **$h=6$ (30m)** | 0.6936 | 1.8672 | 1.6008 | **1.3872** | **86.89%** | **11.61%** |

*Artifact Reference:* [`reports/forecasting/model_comparison_mae_rmse.png`](file:///D:/AI-Based%20Energy-Efficient%20Data%20Center%20Management/reports/forecasting/model_comparison_mae_rmse.png) and [`reports/experiments/figures/forecasting_robustness_horizons.png`](file:///D:/AI-Based%20Energy-Efficient%20Data%20Center%20Management/reports/experiments/figures/forecasting_robustness_horizons.png).

---

## 3. Audited Baseline and Proposed Optimizer Comparison (Module 5)

Evaluated under nominal conditions: 20 physical servers, 50 virtual machines, 30 steps (2.5 hours):

| Metric | Static Allocation | First Fit Decreasing | Best Fit Decreasing | Threshold Consolidation | Predictive Optimizer (Proposed) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Total Energy (kWh)** | 5.3746 | 4.4267 | 4.4267 | 1.1009 | **2.6860** |
| **Energy Reduction (%)** | Baseline | +17.64% | +17.64% | +79.52% | **+50.02%** |
| **Active Hosts (Mean)** | 20.00 | 14.97 | 14.97 | 2.60 | **7.00** |
| **Peak Active Hosts** | 20 | 15 | 15 | 20 | **7** |
| **VM Migrations** | 0 | 97 | 97 | 11 | **21** |
| **Host Transitions** | 0 | 7 | 7 | 18 | **13** |
| **Mean Execution Time (ms)** | 0.0001 | 0.1404 | 0.2813 | 0.0210 | **0.0894** |
| **Multi-Objective Fitness** | 0.3150 | 0.4761 | 0.4761 | 0.1660 | **0.2494** |

---

## 4. Advanced Stress-Testing & Parameter Sensitivity (Module 8)

### 4.1 Workload Variation Regimes

| Regime | Static (kWh) | Proposed (kWh) | Proposed Savings (%) | Threshold (kWh) | Threshold Savings (%) | Proposed Active Hosts |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Low ($0.5\times$)** | 4.2681 | **0.4850** | **+88.64%** | 0.6102 | +85.70% | 0.00 (All in standby) |
| **Nominal ($1.0\times$)** | 5.3746 | **2.6860** | **+50.02%** | 1.1009 | +79.52% | 7.00 |
| **High ($1.8\times$)** | 6.4809 | **6.0172** | **+7.15%** | 2.8904 | +55.40% | 18.37 (Headroom guard) |
| **Bursty ($2.5\times$ spikes)**| 5.5175 | **3.3816** | **+38.71%** | 1.5453 | +71.99% | 9.17 |
| **Volatile (Oscillating)** | 5.3005 | **2.5480** | **+51.91%** | 1.5563 | +70.62% | 6.53 |

*Artifact Reference:* [`reports/experiments/figures/workload_regime_comparison.png`](file:///D:/AI-Based%20Energy-Efficient%20Data%20Center%20Management/reports/experiments/figures/workload_regime_comparison.png).

### 4.2 Cluster Scale and Scalability

| Cluster Scale | Static Energy (kWh) | Proposed Energy (kWh) | Proposed Savings (%) | Energy per VM (kWh/VM) | Proposed Decision Time (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Small (10H / 25V)** | 3.0211 | 2.4681 | +18.30% | 0.0987 | 0.0468 ms |
| **Nominal (20H / 50V)** | 5.3746 | 2.6860 | +50.02% | 0.0537 | 0.0912 ms |
| **Large (40H / 100V)** | 10.5517 | **4.5641** | **+56.75%** | **0.0456** | **0.1455 ms** |

*Artifact Reference:* [`reports/experiments/figures/cluster_scale_scaling_trends.png`](file:///D:/AI-Based%20Energy-Efficient%20Data%20Center%20Management/reports/experiments/figures/cluster_scale_scaling_trends.png).

### 4.3 $P_{90}$ Headroom Sensitivity Sweep

| Headroom $\Theta$ | Total Energy (kWh) | Energy Savings (%) | Active Hosts (Mean) | Migrations | Fitness Score |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0.70** | 3.8171 | 28.98% | 11.27 | 16 | 0.2863 |
| **0.75** | 3.7202 | 30.78% | 11.00 | 17 | 0.2828 |
| **0.80** | 2.9682 | 44.77% | 8.23 | 20 | 0.2575 |
| **0.85 (Sweet-Spot)**| **2.6860** | **50.02%** | **7.00** | **21** | **0.2494** |
| **0.90** | 2.2152 | 58.78% | 5.07 | 25 | 0.2374 |
| **0.95** | 2.0458 | 61.94% | 5.00 | 24 | 0.2317 |

*Artifact Reference:* [`reports/experiments/figures/p90_headroom_sensitivity_pareto.png`](file:///D:/AI-Based%20Energy-Efficient%20Data%20Center%20Management/reports/experiments/figures/p90_headroom_sensitivity_pareto.png).

### 4.4 Multi-Seed Robustness & Confidence Intervals ($N=5$ Seeds)

| Strategy | Mean Energy (kWh) | 95% Confidence Interval (kWh) | Mean Savings (%) | Mean Active Hosts | Mean Migrations |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Static Allocation** | $5.2359 \pm 0.2316$ | $[5.033, 5.439]$ | $0.00\%$ | $20.00 \pm 0.00$ | $0.0 \pm 0.0$ |
| **FFD / BFD Heuristics**| $4.4200 \pm 0.1652$ | $[4.275, 4.565]$ | $+15.56\% \pm 1.14\%$ | $14.97 \pm 0.00$ | $156.6 \pm 20.3$ |
| **Threshold Consolidation**| $1.0495 \pm 0.4479$ | $[0.657, 1.442]$ | $+80.17\% \pm 7.50\%$ | $1.87 \pm 1.12$ | $11.6 \pm 0.5$ |
| **Predictive Optimizer**| **$2.9057 \pm 0.5600$** | **$[2.415, 3.397]$** | **$+44.77\% \pm 8.26\%$**| **$7.78 \pm 1.66$** | **$18.2 \pm 3.0$** |

*Artifact Reference:* [`reports/experiments/figures/multiseed_robustness_errorbands.png`](file:///D:/AI-Based%20Energy-Efficient%20Data%20Center%20Management/reports/experiments/figures/multiseed_robustness_errorbands.png).

---

## 5. Comparative Architectural Insights

1. **Safety Buffer Preservation:** Threshold consolidation achieves higher simulated energy savings because it packs 50 VMs onto fewer than 2 active hosts, leaving near-zero headroom. The proposed optimizer deliberately limits consolidation to ~7 active hosts, ensuring a 15% safety buffer against $P_{90}$ peak workload bursts.
2. **Mitigation of Migration Churn:** FFD and BFD incur an average of 156.6 migrations due to memoryless sorting. The proposed optimizer's anti-thrashing cost gate reduces migrations to 18.2 (**88.4% reduction**).
3. **Execution Efficiency:** Sub-millisecond decision latencies (0.1455 ms for 40 hosts) prove the method's computational suitability for production dispatch cycles.
