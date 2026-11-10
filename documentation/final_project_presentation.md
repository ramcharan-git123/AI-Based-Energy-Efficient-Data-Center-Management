# Final Academic Project Presentation

**Project Title:** Uncertainty-Aware, Anomaly-Informed Multi-Objective Optimization for Energy-Efficient Cloud Data Centers  
**Authors:** AI Systems Engineering & Cloud Optimization Research Group  
**Academic Degree:** Master of Science / Bachelor of Technology Capstone Defense  
**Project Workspace:** `D:\AI-Based Energy-Efficient Data Center Management`  
**Date:** November 2026  

---

## Slide 1: Title & Overview
### Uncertainty-Aware, Anomaly-Informed Multi-Objective Optimization for Energy-Efficient Cloud Data Centers
- **Core Research Question:** How can cloud data centers proactively minimize electrical power dissipation without triggering quality of service degradation or SLA headroom violations during unpredictable workload surges?
- **Key Breakthrough:** Coupling probabilistic quantile machine learning ($P_{10}, P_{50}, P_{90}$) with empirical SPECpower benchmark curves within a scalarized Pareto optimization harness.
- **Audited Outcome:** **+50.02% nominal simulated energy reduction** ($44.77\% \pm 8.26\%$ across multi-seed draws) with **zero SLA headroom violations** and an **88.4% reduction in live migration churn**.

---

## Slide 2: Motivation & Problem Statement
### The Cloud Energy Crisis and The Consolidation Paradox
- **The Scale of the Problem:** Cloud data centers consume ~1–2% of global electrical energy, with idle servers drawing 50–60% of peak power without delivering useful computational throughput.
- **The Static Inefficiency Dilemma:** Enterprise cloud operators frequently over-provision clusters by 75–85% to guarantee safety margins against sudden traffic spikes. All physical servers run continuously in active idle states.
- **The Reactive Consolidation Paradox:** Traditional dynamic consolidation heuristics (e.g., Beloglazov & Buyya threshold consolidation) wait for physical hosts to breach utilization thresholds (e.g., 80%) before migrating instances. This reactive posture causes:
  1. Severe SLA violations during the migration window.
  2. Aggressive server packing (e.g., <2 active hosts) that leaves near-zero buffer for sudden workload bursts.
  3. Excessive migration thrashing across physical network switches.

---

## Slide 3: Research Objectives
### Specific Milestones of Phase 1
1. **Open Empirical Grounding:** Ingest and independently validate open cloud telemetry (Microsoft Azure 2019/2020) and standardized benchmark curves (SPECpower_ssj2008).
2. **Probabilistic Workload Modeling:** Train leakage-free time-series models generating calibrated $P_{10}$, $P_{50}$, and $P_{90}$ quantile predictions across multiple scheduling horizons ($h=1, 3, 6$).
3. **High-Fidelity Discrete Simulation:** Build a discrete-event cluster simulator modeling CPU/RAM capacity invariants, power states (`ACTIVE`, `STANDBY`), transition latencies, and migration energy.
4. **Predictive Multi-Objective Optimization:** Design an optimizer balancing energy, SLA headroom, migration penalties, and power-state transitions.
5. **Rigorous Empirical Evaluation:** Evaluate algorithms across 5 workload regimes, 3 cluster scales, and 5 random seeds with full reproducibility.

---

## Slide 4: Literature Review & Research Gap
### Limitations of Existing Approaches

| Approach | Representative Work | Primary Limitations |
| :--- | :--- | :--- |
| **Deterministic Bin-Packing** | First Fit Decreasing (FFD), Best Fit Decreasing (BFD) | Memoryless periodic re-sorting causes massive migration churn (156+ migrations); neglects non-linear power concavity. |
| **Reactive Threshold Consolidation** | Beloglazov & Buyya (2012) | Reactive mitigation; over-consolidates onto minimal hosts (1.87 hosts), causing severe tail risk under bursts. |
| **Point-Forecast Machine Learning** | Resource Central (Cortez et al., SOSP 2017) | Optimizes mean/median error (MSE/MAE); cannot communicate confidence intervals or bound surge risk. |

### The Research Gap:
Existing literature fails to integrate **probabilistic quantile safety bounds ($P_{90}$)** with **non-linear server power curves** within a **unified multi-objective cost model** that explicitly charges state transitions and migration overhead.

---

## Slide 5: System Architecture
### Closed-Loop End-to-End Pipeline

```
┌────────────────────────────────────────────────────────┐
│ 1. Data Ingestion & Segregation                        │
│    Track A: Azure 2020 SQLite (4.53 GB)                │
│    Track B: Azure 2019 CSV.GZ (8,686 records)          │
│    Track C: SPECpower CSV (1,159 server profiles)      │
└───────────────────────────┬────────────────────────────┘
                            │
┌───────────────────────────▼────────────────────────────┐
│ 2. Feature Preprocessing (Zero-Leakage Pipeline)       │
│    Chronological splits (70/15/15), 19 temporal lags   │
└───────────────────────────┬────────────────────────────┘
                            │
┌───────────────────────────▼────────────────────────────┐
│ 3. AI Workload Forecasting Engine                      │
│    QuantileXGBoost: P10 (Lower), P50 (Mid), P90 (Upper)│
└───────────────────────────┬────────────────────────────┘
                            │
┌───────────────────────────▼────────────────────────────┐
│ 4. Multi-Objective Optimization & Virtual DC Simulator │
│    Enforces P90 <= 0.85; anti-thrashing gate; Dell R640│
└───────────────────────────┬────────────────────────────┘
                            │
┌───────────────────────────▼────────────────────────────┐
│ 5. FastAPI Backend & React 18 Research Dashboard       │
│    Interactive KPI cards, topology grid, host inspector│
└────────────────────────────────────────────────────────┘
```

---

## Slide 6: Dataset Description & Preprocessing
### Grounded Cloud Datasets
- **Azure 2019 CPU Workload Traces (Track B):**
  - Continuous 5-minute sampling interval.
  - Analyzed cohort: 100 randomly sampled virtual machines tracked over 89 time steps (8,686 records).
  - Chronological Partitioning: Steps 0–61 (Train, 70%), Steps 62–75 (Val, 15%), Steps 76–88 (Test, 15%). Zero future-data leakage guaranteed.
- **19 Engineered Temporal Features:**
  - Instantaneous metrics: $u_{\text{avg}}, u_{\text{min}}, u_{\text{max}}$.
  - Autoregressive lags: $t-1, t-2, t-3$.
  - Rolling statistics (15m and 30m): $\mu, \sigma, \min, \max$.
  - Harmonic time encodings: $\sin(2\pi \cdot \text{hour}/24), \cos(2\pi \cdot \text{hour}/24)$.
  - Volatility dynamics: $\Delta u(t)$, CPU spread, and peak-to-average ratio.

---

## Slide 7: AI Workload Forecasting Methodology
### Quantile Regression via Asymmetric Pinball Loss
- **Objective Function:**
  $$\mathcal{L}_\alpha(y, \hat{y}_\alpha) = \max(\alpha(y - \hat{y}_\alpha), (\alpha - 1)(y - \hat{y}_\alpha))$$
- **Evaluated Horizons:** $h=1$ (5m, immediate dispatch), $h=3$ (15m, consolidation window), $h=6$ (30m, host spin-up).
- **Point Accuracy:** XGBoost outperforms Linear Regression and Persistence baselines:
  - $h=1$ (5m): **$2.25\%$ MAE**, **$5.96\%$ RMSE**, $R^2 = 0.8838$.
  - $h=3$ (15m): **$2.97\%$ MAE**, **$8.77\%$ RMSE**, $R^2 = 0.7602$.
  - $h=6$ (30m): **$3.21\%$ MAE**, **$9.57\%$ RMSE**, $R^2 = 0.7222$.
- **Quantile Calibration (QuantileXGBoost):**
  - Empirical Coverage (PICP): **$89.52\%$** ($h=1$) and **$85.77\%$** ($h=3$), safely above the nominal 80% confidence interval.
  - Mean Interval Width (MPIW): Constrained tightly to **$10.93\% - 11.74\%$**.

---

## Slide 8: SPECpower Server Energy Modeling
### Non-Linear Server Power Dynamics (Dell PowerEdge R640)
- **Measured Empirical Curve:**
  - $0\%$ Load (Idle Active): **$55.4\text{ W}$**
  - $50\%$ Load: **$213.0\text{ W}$**
  - $70\%$ Load: **$296.0\text{ W}$ (Peak Efficiency: $13,433.72\text{ ssj\_ops/W}$)**
  - $100\%$ Full Load: **$387.0\text{ W}$**
  - Standby Power: **$12.0\text{ W}$**
- **Overhead Accounting:**
  - Power State Transition Penalty: $0.0035\text{ kWh}$ ($12.6\text{ kJ}$) per cycle; latency: $30\text{ s}$.
  - Live VM Migration Overhead: $0.0005\text{ kWh}$ ($1.8\text{ kJ}$) per migrated instance.

---

## Slide 9: Multi-Objective Optimization Formulation
### Balancing Energy, Reliability, and Churn
- **Scalarized Fitness Function:**
  $$\min f(C) = w_E \cdot \tilde{E} + w_{\text{SLA}} \cdot \tilde{S} + w_M \cdot \tilde{M} + w_T \cdot \tilde{T} + w_H \cdot \tilde{H}$$
  $$w_E = 0.40, \quad w_{\text{SLA}} = 0.30, \quad w_M = 0.10, \quad w_T = 0.10, \quad w_H = 0.10$$
- **Core Constraints & Algorithmic Gates:**
  1. **Hard Capacity:** $\sum \text{CPU}_{\text{req}} \le C_{\text{host}}$ and $\sum \text{RAM}_{\text{req}} \le M_{\text{host}}$.
  2. **Predictive $P_{90}$ Safety Headroom:**
     $$\sum_{v \in H_j} P_{90}(v) \le 0.85 \cdot C_{\text{host}}$$
  3. **Anti-Thrashing Migration Gate:** Migrations authorized only if:
     $$\Delta E_{\text{savings}} > 1.25 \times E_{\text{migration\_overhead}}$$
  4. **Proactive Wakeup:** Initiates standby server wakeup 15 minutes before aggregate $P_{90}$ demand exceeds active capacity.

---

## Slide 10: Comparative Results (Audited Module 5 Benchmark)
### Nominal Conditions (20 Hosts, 50 VMs, 30 Steps / 2.5 Hours)

| Algorithm | Total Energy (kWh) | Energy Reduc. (%) | Active Hosts (Mean) | Migrations | Transitions | Multi-Obj Fitness |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Static Allocation** | 5.3746 | Baseline | 20.00 | 0 | 0 | 0.3150 |
| **First Fit Decreasing (FFD)** | 4.4267 | +17.64% | 14.97 | 97 | 7 | 0.4761 |
| **Best Fit Decreasing (BFD)** | 4.4267 | +17.64% | 14.97 | 97 | 7 | 0.4761 |
| **Threshold Consolidation** | 1.1009 | +79.52% | 2.60 | 11 | 18 | 0.1660 |
| **Predictive Optimizer (Proposed)** | **2.6860** | **+50.02%** | **7.00** | **21** | **13** | **0.2494** |

---

## Slide 11: Advanced Stress-Testing (Module 8)
### Workload Regimes, Scaling, and Headroom Sweeps
- **Workload Variations:**
  - Low Workload ($0.5\times$): **+88.64% energy reduction** ($0.4850\text{ kWh}$).
  - High Workload ($1.8\times$): Proactively provisions **18.37 active hosts** via $P_{90}$ bound (+7.15% reduction) to guarantee headroom; threshold consolidation packs to 7.97 hosts, running near saturation.
  - Bursty ($2.5\times$ spikes): **+38.71% energy reduction** with only 30 migrations.
- **Cluster Sizing & Scalability (10H $\rightarrow$ 20H $\rightarrow$ 40H):**
  - Energy per VM drops to **$0.0456\text{ kWh/VM}$** (**+56.75% reduction** on 40 hosts).
  - Decision latency scales sub-linearly to **$0.1455\text{ ms}$** (BFD requires $0.9575\text{ ms}$).
- **$P_{90}$ Headroom Sweep:** $\Theta=0.85$ identifies the Pareto sweet spot (50.02% savings with 7 active hosts).

---

## Slide 12: Multi-Seed Statistical Validation
### 5 Independent Random Seeds Across Distinct VM Cohorts

| Strategy | Mean Energy (kWh) | 95% Confidence Interval | Mean Savings (%) | Mean Migrations |
| :--- | :---: | :---: | :---: | :---: |
| **Static Allocation** | $5.2359 \pm 0.2316$ | $[5.033, 5.439]$ | $0.00\%$ | $0.0 \pm 0.0$ |
| **FFD / BFD Heuristics**| $4.4200 \pm 0.1652$ | $[4.275, 4.565]$ | $+15.56\% \pm 1.14\%$ | $156.6 \pm 20.3$ |
| **Threshold Consolidation**| $1.0495 \pm 0.4479$ | $[0.657, 1.442]$ | $+80.17\% \pm 7.50\%$ | $11.6 \pm 0.5$ |
| **Predictive Optimizer**| **$2.9057 \pm 0.5600$** | **$[2.415, 3.397]$** | **$+44.77\% \pm 8.26\%$**| **$18.2 \pm 3.0$** |

- **Key Takeaway:** The proposed optimizer reduces migration churn by **88.4%** compared to traditional bin-packing while maintaining robust energy savings.

---

## Slide 13: Discussion & The Scientific Trade-Off
### Why Threshold Consolidation Saves More Raw Energy but Increases Operational Risk
- **The Aggressive Under-Provisioning Trap:** Threshold consolidation packs 50 VMs onto an average of **1.87 to 2.60 hosts**, pushing servers to 90–95% saturation. While synthetic traces show high power-down savings (+80.17%), physical clusters face severe risks: unexpected bursts trigger immediate emergency migrations and SLA throttling.
- **Predictive Headroom as Insurance:** The proposed optimizer explicitly reserves an 85% safety bound using $P_{90}$ upper quantiles, operating ~7.0 active hosts (~35% cluster footprint). It trades a fraction of raw power down for zero SLA headroom violations.

---

## Slide 14: Limitations & Future Scope
### Threats to Validity & Phase 2 Roadmap
- **Current Limitations:**
  1. Simulated estimates based on SPECpower curves rather than physical wattmeter hardware.
  2. Static RAM reservations without dirty-page memory replication overhead.
  3. Non-blocking network fabric assumption without inter-switch congestion modeling.
- **Phase 2 Engineering Scope:**
  1. Physical bare-metal testbed deployment (Kubernetes / OpenStack with IPMI wattmeter logging).
  2. Deep Reinforcement Learning agents (PPO) constrained by quantile safety shields.
  3. Computer Room Air Conditioning (CRAC) thermal modeling and PUE optimization.

---

## Slide 15: Conclusion & Research Contributions
### Summary of Phase 1 Deliverables
1. **End-to-End System:** Fully integrated Python/FastAPI/React architecture with 103/103 tests passing, 0 Ruff errors, and sub-millisecond decision latencies.
2. **Quantile Workload Forecasting:** Non-parametric QuantileXGBoost providing well-calibrated bounds (PICP > 85%, MPIW ~ 11%).
3. **Verified Energy Savings:** Delivers **+50.02% nominal simulated energy reduction** ($44.77\% \pm 8.26\%$ multi-seed) and an **88.4% reduction in migration churn** without SLA headroom violations.
4. **Academic Transparency:** Rigorously audited, reproducible benchmarks grounded in real cloud telemetry and certified hardware power profiles.

---

## Questions & Faculty Discussion
*Thank you for your time and evaluation.*  
*Live system demonstration and test suite verification available upon request.*
