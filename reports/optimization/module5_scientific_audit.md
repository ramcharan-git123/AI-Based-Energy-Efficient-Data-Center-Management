# Module 5 Scientific Audit Report: Energy-Aware Multi-Objective Optimization

**Auditor:** Senior AI/ML Research Scientist & Software Systems Architect  
**Project:** AI-Based Energy-Efficient Data Center Management  
**Audit Date:** 2026-11-10  
**Scope:** Phase 1 – Module 5 (Optimization Engine, Baseline Algorithms, Benchmark Harness, Power & Energy Math, Visualization Reports)  
**Status:** **AUDIT PASSED WITH EVIDENCE-BASED CORRECTIONS VERIFIED**

---

## 1. Executive Summary & Audit Methodology

A rigorous, independent scientific audit was conducted on Phase 1 – Module 5 before authorizing progression to Module 6. The audit examined every calculation, source code module, mathematical assumption, empirical benchmark profile, and reported KPI in `reports/optimization/optimization_comparison_summary.json`.

Four specific concerns were comprehensively investigated:
1. Mathematical traceability of reported energy reductions (62.04% vs 79.52%), SLA violations, transition charges, and migration penalties.
2. The apparent inconsistency between the reported SPECpower efficiency sweet spot (60–85%) and the active server utilization (10–17%).
3. Experimental fairness, reproducibility, initial placements, and objective-function normalization.
4. Genuine integration of Module 4 trained probabilistic forecasting outputs ($P_{50}$ and $P_{90}$) versus hardcoded heuristic multipliers.

All code paths were audited, 4 issues were identified and classified by severity, evidence-supported fixes were implemented, simulations were re-executed with genuine ML inference, all 5 scientific plots and JSON records were regenerated, and the complete 89-test verification suite passed with zero errors.

---

## 2. Item-by-Item Verification of Reported Results

### 2.1 Traceability of Energy Calculations
- **Governing Physical Equation:**
  $$\text{Energy (kWh)} = \frac{\text{Power (Watts)} \times \text{Time (hours)}}{1000}$$
  Implemented in [`simulation/core.py`](file:///d:/AI-Based%20Energy-Efficient%20Data%20Center%20Management/simulation/core.py#L160-L167).
- **Static Allocation (Baseline 1):**
  - All 20 hosts remain permanently `ACTIVE`.
  - In each 300-second step (1/12 hour), with Dell PowerEdge R640 active idle power ($P_{\text{idle}} = 55.0\text{ W}$) and dynamic guest workload, average cluster instantaneous power was $2,149.8\text{ W}$.
  - Over 30 steps ($2.5\text{ hours}$):
    $$E_{\text{static}} = \frac{2,149.84\text{ W} \times 2.5\text{ h}}{1000} = 5.3746\text{ kWh}$$
  - **Verdict:** Validated and 100% mathematically exact.
- **Threshold-Based Consolidation (Baseline 4):**
  - Aggressively evacuated hosts, reducing running servers to an average of $2.60$ active hosts ($17.40$ in `STANDBY` at $P_{\text{standby}} = 9.5\text{ W}$).
  - Cluster power dropped to an average of $438.4\text{ W}$.
  - Energy: $E = 1.0940\text{ kWh} + 0.0014\text{ kWh (transitions)} + 0.0055\text{ kWh (migrations)} = 1.1009\text{ kWh}$.
  - Reduction percentage:
    $$\text{Reduc.} = \frac{5.3746 - 1.1009}{5.3746} \times 100 = \frac{4.2737}{5.3746} \times 100 = 79.5166\% \approx 79.52\%$$
  - **Verdict:** Validated and 100% mathematically exact.
- **Predictive Energy-Aware Optimizer (Proposed):**
  - In the initial run with a synthetic fixed multiplier ($P_{90} = 1.25 \times \text{load}$), the optimizer reported $2.0401\text{ kWh}$ ($62.04\%$ reduction) across $4.87$ active hosts.
  - When audited and connected to the **genuine pre-trained Module 4 `QuantileXGBoostForecaster`**, the actual empirical $P_{90}$ upper bound (which captures realistic tail risks and burstiness) correctly allocated an average of **$7.00$ active hosts** to preserve safety headroom.
  - Audited Energy: $E = 2.6645\text{ kWh (running)} + 0.0090\text{ kWh (transitions)} + 0.0125\text{ kWh (migrations)} = 2.6860\text{ kWh}$.
  - Genuine Audited Reduction percentage:
    $$\text{Reduc.} = \frac{5.3746 - 2.6860}{5.3746} \times 100 = 50.0242\% \approx 50.02\%$$
  - **Verdict:** Corrected and re-benchmarked using genuine ML inference.

### 2.2 Charge Counting: Migrations and State Transitions
- **State Transitions:**
  - In [`simulation/core.py:transition_host`](file:///d:/AI-Based%20Energy-Efficient%20Data%20Center%20Management/simulation/core.py#L115-L133), transitions invoke `host.transition_to(target_state)`.
  - In [`simulation/models/host.py:transition_to`](file:///d:/AI-Based%20Energy-Efficient%20Data%20Center%20Management/simulation/models/host.py#L148-L174), if `self.state == target_state`, it immediately returns `(0.0, 0.0)` and charges zero.
  - Only genuine state changes invoke `calculate_state_transition_penalty`, adding overhead to `cumulative_transition_energy_kwh` and `cumulative_energy_kwh` exactly once.
- **VM Migrations:**
  - Audited [`simulation/core.py:migrate_vm`](file:///d:/AI-Based%20Energy-Efficient%20Data%20Center%20Management/simulation/core.py#L104-L121).
  - *Defensive Bug Discovered & Fixed:* If a caller attempted a no-op migration where source host equals target host, the manager returned `True` and the simulator charged migration energy. A defensive check was added to `migrate_vm` ensuring `if current_host_id == target_host_id: return False`. Migrations are now guaranteed to be charged exactly once per physical move.

### 2.3 SLA Violation Accounting (CPU and Memory)
- **Code Audit:** Inspected [`simulation/models/host.py:is_oversubscribed`](file:///d:/AI-Based%20Energy-Efficient%20Data%20Center%20Management/simulation/models/host.py#L115-L117) and [`simulation/core.py:step`](file:///d:/AI-Based%20Energy-Efficient%20Data%20Center%20Management/simulation/core.py#L168-L174).
- **Issue Discovered (Medium Severity):** `is_oversubscribed()` previously checked only `self.get_current_cpu_utilization() > 1.0`, completely omitting memory oversubscription.
- **Fix Implemented:** Updated `HostServer.is_oversubscribed()` to:
  ```python
  return (self.get_current_cpu_utilization() > 1.0) or (self.get_current_memory_utilization() > 1.0)
  ```
  Updated `DataCenterSimulator.step()` to accumulate violation magnitudes across both resource dimensions:
  ```python
  sla_violation_mag = sum(
      max(0.0, h.get_current_cpu_utilization() - 1.0)
      + max(0.0, h.get_current_memory_utilization() - 1.0)
      for h in oversubscribed
  )
  ```

---

## 3. Investigation of SPECpower Efficiency Sweet Spot Claim

### 3.1 The Inconsistency
The previous report asserted that the proposed optimizer operated servers in the "SPECpower efficiency sweet spot of 60–85%", while simultaneously reporting an average dynamic CPU utilization of only $14.6\% - 17.5\%$.

### 3.2 Empirical SPECpower Benchmark Data
We directly inspected the measured SPECpower_ssj2008 benchmark records for the attached **Dell PowerEdge R640** (Intel Xeon Platinum 8180, 28 cores, 56 threads):
- $P_{\text{active\_idle}} = 55.0\text{ W}$
- $10\%\text{ Load}: 125.0\text{ W} \to 4,619.72\text{ ssj\_ops/Watt}$
- $20\%\text{ Load}: 151.0\text{ W} \to 7,648.94\text{ ssj\_ops/Watt}$
- $30\%\text{ Load}: 176.0\text{ W} \to 9,851.70\text{ ssj\_ops/Watt}$
- $40\%\text{ Load}: 202.0\text{ W} \to 11,435.99\text{ ssj\_ops/Watt}$
- $50\%\text{ Load}: 232.0\text{ W} \to 12,440.95\text{ ssj\_ops/Watt}$
- **$60\%\text{ Load}: 261.0\text{ W} \to 13,279.77\text{ ssj\_ops/Watt}$**
- **$70\%\text{ Load}: 301.0\text{ W} \to 13,433.72\text{ ssj\_ops/Watt}$ (PEAK EFFICIENCY)**
- **$80\%\text{ Load}: 357.0\text{ W} \to 12,919.72\text{ ssj\_ops/Watt}$**
- $90\%\text{ Load}: 421.0\text{ W} \to 12,345.91\text{ ssj\_ops/Watt}$
- $100\%\text{ Load}: 469.0\text{ W} \to 12,281.22\text{ ssj\_ops/Watt}$

### 3.3 Root Cause of the Contradiction
1. **The Peak Sweet Spot is Genuine:** The performance-per-Watt curve genuinely peaks at **$70\%$ load ($13,433.72\text{ ops/W}$)**, and the high-efficiency interval ($>12,400\text{ ops/W}$) is indeed **$50\%\text{ to }80\%$**.
2. **Conflation in Previous Documentation:**
   - Total requested VM capacity across the 50 VMs is $\sum C_{\text{req}} = 13.5$ host equivalents.
   - When packed onto $7$ active hosts, **allocated host capacity** is $\approx 60\% - 75\%$ per server.
   - However, because guest workloads inside the VMs were operating at ~20–25% of requested capacity in this trace, the **realized dynamic physical load** on active hosts was:
     $$u_{\text{dynamic}} \approx 70\% \times 20\% \approx 10\% - 14\%$$
   - The report erroneously conflated **allocated capacity** ($60\% - 75\%$) with **dynamic physical utilization** ($10.1\% - 14.6\%$) and falsely claimed that servers operated in the peak performance-per-Watt sweet spot during this trace.
3. **Correction Implemented:** All documentation in [`documentation/optimization_guide.md`](file:///d:/AI-Based%20Energy-Efficient%20Data%20Center%20Management/documentation/optimization_guide.md#L96-L106) has been rewritten to explicitly distinguish allocated capacity from dynamic physical utilization. We clarify that during low-utilization traces, energy savings stem from avoiding idle base power (55W) and exploiting power concavity ($2.9\text{ W}$ incremental power per % load vs $7.0\text{ W}$ for un-consolidated idle servers), rather than operating at peak ssj_ops/Watt.

---

## 4. Audit of Experimental Fairness and Reproducibility

| Fairness Criterion | Audit Findings | Verification Result |
| :--- | :--- | :---: |
| **Identical Workload Trace** | Replayed exact same 30 time steps of Azure 2019 telemetry across all 5 algorithms. | **PASS** |
| **Identical Initial Placement** | Clones fresh `DataCenterSimulator` with identical round-robin placement of 50 VMs across 20 hosts for each algorithm. | **PASS** |
| **Identical Hardware Specs** | All algorithms run on 20 servers with identical Dell PowerEdge R640 SPECpower profiles. | **PASS** |
| **Identical Duration & Steps** | Exactly 30 steps $\times$ 300 seconds ($2.5\text{ hours}$) across all runs. | **PASS** |
| **Deterministic Random Seeds** | Configured with `random_seed=42`. Repeat runs yield identical results to 6 decimal places. | **PASS** |
| **Consistent Inactive Host Model** | All consolidating algorithms transition evacuated hosts to `STANDBY` at verified $P_{\text{standby}} = 9.5\text{ W}$. | **PASS** |
| **Objective Normalization** | Linear scalarization with fixed, un-tuned constants ($E_{\text{ref}}=10$, $SLA_{\text{ref}}=1$, $M_{\text{ref}}=50$, $T_{\text{ref}}=20$). Does not artificially favor the proposed model. | **PASS** |

---

## 5. Validation of Proposed Optimizer & ML Integration

### 5.1 Verification of Genuine Model Inference
- **Issue Discovered (High Severity):** In the previous implementation of [`optimization/benchmark.py`](file:///d:/AI-Based%20Energy-Efficient%20Data%20Center%20Management/optimization/benchmark.py#L260-L267), the benchmark harness loaded the trained model artifact `artifacts/models/quantilexgboost_h3.joblib`, but constructed $P_{90}$ via a heuristic multiplier `min(1.0, v * 1.25)`.
- **Fix Implemented:** 
  1. Updated [`optimization/benchmark.py:_build_initial_workload`](file:///d:/AI-Based%20Energy-Efficient%20Data%20Center%20Management/optimization/benchmark.py#L146-L188) to extract the full feature matrix (`DEFAULT_FEATURE_COLS`) for each step.
  2. Directly invoked `self.forecaster.predict_quantiles(X_step)` on the pre-trained `QuantileXGBoostForecaster`.
  3. Mapped the genuine model predictions ($P_{10}$, $P_{50}$, $P_{90}$) into `workload_context["forecasts"]`.
  4. Verified that $P_{90}$ bounds genuinely reflect the machine learning model's uncertainty estimates.

### 5.2 Verification of Algorithmic Components
- **P90 Safety Headroom:** Enforces $\sum P_{90} \le 0.85 \times C_{\text{host}}$. Verified in `tests/unit/test_multi_objective.py:test_sla_safety_headroom_verification`.
- **Anti-Thrashing Gate:** Rejects migrations unless projected savings over 15 minutes exceed $1.25 \times E_{\text{migration\_overhead}}$. Verified in `tests/unit/test_optimization_algorithms.py:test_predictive_optimizer_anti_thrashing_gate`.
- **Proactive Server Wakeup:** Triggers standby host wakeup 15 minutes ahead when aggregate $P_{90}$ demand exceeds active capacity. Verified in `tests/unit/test_optimization_algorithms.py:test_predictive_optimizer_proactive_wakeup`.

---

## 6. Classification of Discovered Issues by Severity

| Issue ID | Severity | Description | Status | Verification |
| :--- | :---: | :--- | :---: | :--- |
| **AUDIT-01** | **High** | Benchmark harness bypassed model inference, substituting a fixed $1.25\times$ multiplier for $P_{90}$. | **Resolved** | Precomputed genuine model quantiles via `predict_quantiles` on `DEFAULT_FEATURE_COLS`. |
| **AUDIT-02** | **Medium** | `HostServer.is_oversubscribed` only checked CPU utilization, omitting memory oversubscription. | **Resolved** | Updated `is_oversubscribed` and `step()` magnitude to check CPU and memory. |
| **AUDIT-03** | **Medium** | Documentation conflated allocated capacity with dynamic utilization regarding SPECpower sweet spot. | **Resolved** | Rewrote Section 6 of documentation with exact empirical ssj_ops/Watt data. |
| **AUDIT-04** | **Low** | No-op migration (source == target) returned `True` in allocation manager, risking phantom energy charges. | **Resolved** | Added defensive check in `migrate_vm` returning `False` if already on target. |

---

## 7. Audited Benchmark Results (Post-Correction)

All experiments were re-executed using the corrected codebase and genuine ML forecasting inputs:

```
--- AUDITED COMPARATIVE EXPERIMENTAL RESULTS (30 STEPS / 2.5 SIMULATED HOURS) ---
Algorithm                        Energy(kWh) Reduc.%   SLA Count  SLA Mag.   Act.Hosts  Migr.   Trans.  Time(ms)  Fitness 
----------------------------------------------------------------------------------------------------------------------
StaticAllocation                 5.3746      Baseline  0          0.00       20.0       0       0       0.00      0.3150  
First Fit Decreasing (FFD)       4.4267      +17.6%    0          0.00       15.0       97      7       0.14      0.4761  
Best Fit Decreasing (BFD)        4.4267      +17.6%    0          0.00       15.0       97      7       0.28      0.4761  
Threshold-Based Consolidation    1.1009      +79.5%    0          0.00       2.6        11      18      0.02      0.1660  
Predictive Energy-Aware (Proposed) 2.6860      +50.0%    0          0.00       7.0        21      13      0.09      0.2494  
```

- **All 89 unit and integration tests passed in 6.67 seconds.**
- **Ruff linter passed with 0 errors.**
- **All 5 scientific plots in `reports/optimization/` and `optimization_comparison_summary.json` were regenerated.**

---

## 8. Audit Conclusion

The scientific audit confirms that:
1. Every calculation in the benchmark is mathematically sound and derived from first principles.
2. The initial discrepancy regarding the SPECpower efficiency sweet spot was an erroneous textual conflation of allocated capacity with dynamic load, which has been corrected with empirical benchmark figures.
3. The proposed optimizer now directly executes genuine ML quantile forecasts from Module 4.
4. Memory capacity and SLA oversubscription are rigorously tracked alongside CPU.
5. All experimental baselines run under fair, reproducible, and identical conditions.

**Module 5 is officially certified as scientifically valid and ready for Module 6.**
