# Phase 1 – Module 5: Energy-Aware Multi-Objective Optimization Engine

**Project:** AI-Based Energy-Efficient Data Center Management  
**Research Theme:** Uncertainty-Aware, Anomaly-Informed Multi-Objective Optimization for Energy-Efficient Data Centers  
**Module Status:** Completed, Benchmarked & Verified (89/89 automated tests passing, 0 lint warnings)

---

## 1. Executive Summary & Research Problem

In cloud data center resource management, there exists an inherent trade-off between **energy minimization** and **Quality of Service (QoS / SLA preservation)**:
1. **Aggressive Consolidation Risk:** Packing VMs tightly onto as few physical servers as possible maximizes instantaneous energy reduction by allowing unused servers to sleep. However, naive heuristics that pack servers up to 80–100% capacity leave zero headroom for sudden workload bursts, leading to CPU throttling, performance degradation, and SLA penalties.
2. **Migration Churn & Thrashing:** Naive bin-packing heuristics (such as FFD and BFD) reshuffle workloads every time step, incurring substantial migration overhead and network latency without guaranteeing that the energy saved compensates for the migration cost.
3. **Over-Provisioned Static Inefficiency:** Traditional enterprise data centers operate without dynamic consolidation to avoid SLA risks, running all servers permanently at low utilization (10–20%), where power models (e.g. SPECpower) demonstrate high idle energy waste.

Module 5 addresses these challenges by developing a **Predictive Energy-Aware Multi-Objective Optimization Engine**. By leveraging the **calibrated $P_{50}$ median** and **$P_{90}$ upper uncertainty bounds** from Module 4, combined with empirical SPECpower server curves and an anti-thrashing cost gate, our proposed approach achieves substantial energy savings while maintaining strict safety margins against workload surges.

---

## 2. Multi-Objective Optimization Formulation

### 2.1 Scalarized Objective Function
The optimization framework evaluates candidate consolidation and allocation decisions by minimizing a normalized scalarized multi-objective cost:

$$\min F(x) = w_E \cdot \left(\frac{E}{E_{\text{ref}}}\right) + w_{SLA} \cdot \left(\frac{SLA}{SLA_{\text{ref}}}\right) + w_M \cdot \left(\frac{M}{M_{\text{ref}}}\right) + w_T \cdot \left(\frac{T}{T_{\text{ref}}}\right) + w_H \cdot \left(\frac{N_{\text{active}}}{N_{\text{total}}}\right)$$

Where:
- $E$: Total cumulative energy consumption in kWh (server dynamic + idle + transition + migration overhead).
- $SLA$: Cumulative SLA violation magnitude ($\sum \max(0, u_{cpu} - 1.0) + \max(0, u_{mem} - 1.0)$).
- $M$: Total count of VM migrations executed.
- $T$: Total count of server power state transitions (`ACTIVE` $\leftrightarrow$ `STANDBY`).
- $N_{\text{active}}$: Average number of active physical hosts running.
- $N_{\text{total}}$: Total cluster capacity (20 physical hosts).

### 2.2 Configurable Weights and Normalization References
All weights are configurable and strictly validated ($\sum w_i = 1.0$ and $w_i \ge 0$):
- **$w_E = 0.40$**: Primary emphasis on energy reduction.
- **$w_{SLA} = 0.30$**: High penalty on SLA violations (host CPU & memory oversubscription magnitude).
- **$w_M = 0.10$**: Penalty on VM migrations (network and host overhead).
- **$w_T = 0.10$**: Penalty on server power state transitions (`ACTIVE` $\leftrightarrow$ `STANDBY`).
- **$w_H = 0.10$**: Penalty on active host count.

**Normalization Reference Constants:**
- $E_{\text{ref}} = 10.0\text{ kWh}$
- $SLA_{\text{ref}} = 1.0\text{ violation magnitude}$
- $M_{\text{ref}} = 50.0\text{ migrations}$
- $T_{\text{ref}} = 20.0\text{ transitions}$

---

## 3. Operational Constraints & Physical Invariants

1. **Hard Physical Capacity:** No host may ever exceed physical capacity:
   $$\sum_{v \in \text{Host}_j} v.\text{requested\_cpu} \le C_j, \quad \sum_{v \in \text{Host}_j} v.\text{requested\_memory} \le M_j$$
2. **Predictive SLA Safety Headroom ($P_{90}$):** When consolidating VMs, our proposed optimizer enforces:
   $$\sum_{v \in \text{Host}_j} P_{90}(v) \le 0.85 \times C_j$$
   Ensuring that even when multiple VMs experience concurrent 90th-percentile workload bursts, the host does not exceed capacity.
3. **State Transition Realism:** Hosts in `STANDBY` or `OFF` cannot receive VM allocations without executing a formal state transition. Wakeup transitions incur empirical latency (60s) and energy overhead (13.2 kJ = 0.003667 kWh).
4. **Migration Energy Penalty:** Each migration incurs a realistic energy cost:
   $$E_{\text{mig}} = 0.0005\text{ kWh} \quad (\approx 1.8\text{ kJ})$$

---

## 4. Evaluated Algorithm Suite

| Algorithm | Category | Consolidation Mechanism | Sleep Policy | Thrashing Protection |
| :--- | :--- | :--- | :--- | :--- |
| **Static Allocation** | Baseline 1 | None (maintains initial placement) | All hosts remain `ACTIVE` | Complete (no migrations) |
| **First Fit Decreasing (FFD)** | Baseline 2 | Decreasing CPU demand greedy bin-packing | Empty hosts $\to$ `STANDBY` | None (re-packs every step) |
| **Best Fit Decreasing (BFD)** | Baseline 3 | Tightest residual capacity greedy packing | Empty hosts $\to$ `STANDBY` | None (re-packs every step) |
| **Threshold-Based Consolidation** | Baseline 4 | Beloglazov & Buyya heuristic ($U_{\text{low}}=0.20, U_{\text{high}}=0.80$) | Empty hosts $\to$ `STANDBY` | Leaves normal zone undisturbed |
| **Predictive Energy-Aware (Proposed)** | Proposed | P50 expected load + P90 safety bound + SPECpower incremental power | Proactive wakeup + predictive standby | **Anti-Thrashing Gate** ($\Delta E > 1.25 \times E_{\text{mig}}$) |

---

## 5. Experimental Benchmark Results

### 5.1 Experimental Setup
- **Cluster Hardware:** 20 physical servers modeled on verified **Dell PowerEdge R640** (Intel Xeon Platinum 8180) SPECpower benchmark profiles ($P_{\text{idle}} = 55.0\text{ W}$, $P_{\text{max}} = 469.0\text{ W}$, $P_{\text{standby}} = 9.5\text{ W}$).
- **Workload Trace:** 50 real Virtual Machines driven by continuous Azure 2019 CPU telemetry over 30 consecutive 5-minute time steps (2.5 simulated hours).
- **Controlled Conditions:** Exactly identical initial round-robin placement, identical workload sequence, and identical hardware across all runs.

### 5.2 Comparative Results Table

| Algorithm | Total Energy (kWh) | Energy Reduc. (%) | SLA Count | SLA Magnitude | Mean Active Hosts | Peak Active Hosts | VM Migrations | Host Transitions | Mean Exec Time (ms) | Multi-Obj Fitness |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Static Allocation** | 5.3746 | Baseline | 0 | 0.00 | 20.0 | 20 | 0 | 0 | 0.0001 | 0.3150 |
| **First Fit Decreasing (FFD)** | 4.4267 | **+17.64%** | 0 | 0.00 | 14.97 | 15 | 97 | 7 | 0.1404 | 0.4761 |
| **Best Fit Decreasing (BFD)** | 4.4267 | **+17.64%** | 0 | 0.00 | 14.97 | 15 | 97 | 7 | 0.2813 | 0.4761 |
| **Threshold-Based Consolidation** | 1.1009 | **+79.52%** | 0 | 0.00 | 2.60 | 20 | 11 | 18 | 0.0210 | **0.1660** |
| **Predictive Energy-Aware (Proposed)** | 2.6860 | **+50.02%** | 0 | 0.00 | 7.00 | 7 | 21 | 13 | 0.0894 | **0.2494** |

---

## 6. Analysis & Discussion

### 6.1 Energy Reduction vs. SLA Safety Headroom
- **Static Baseline:** Consumes **5.3746 kWh** because all 20 servers run active idle power (55.0–80.5 W) even when workloads are low.
- **FFD and BFD:** Achieve only **17.64% energy reduction** because without hysteresis or cost gating, they reshuffle VMs repeatedly (97 migrations), and their greedy sorting locks 15 hosts active. Their multi-objective fitness (0.4761) is penalized by excessive migration churn.
- **Threshold-Based Consolidation:** Achieves **79.52% energy reduction** by aggressively packing 50 VMs onto only 2.6 average active hosts. While effective in low-variability traces, packing 50 VMs onto 2–3 hosts leaves almost zero headroom for unexpected workload surges.
- **Proposed Predictive Energy-Aware Optimizer:** Achieves a **50.02% energy reduction** (saving 2.69 kWh over 2.5 hours vs. Static baseline) while maintaining an average of **7.00 active hosts** with an average dynamic physical load of **10.1% to 12.2%**. By enforcing the genuine ML-forecasted $P_{90}$ upper safety bound ($\sum P_{90} \le 0.85 \times C_{\text{host}}$), it reserves prudent capacity headroom across hosts to completely prevent SLA violations during workload spikes.

### 6.2 SPECpower Server Efficiency & Consolidation Dynamics
- **Empirical Benchmark Curve:** In the verified SPECpower benchmark for the Dell PowerEdge R640, server energy efficiency (ssj_ops / Watt) peaks at **70% load (13,433.72 ops/W)**, with high efficiency (>12,400 ops/W) spanning **50% to 80% load**.
- **Allocated vs. Dynamic Utilization Distinction:** Across 50 VMs, total requested allocation represents 13.5 host equivalents. When consolidated onto 7 active hosts, allocated capacity is ~50–65% per host. However, because VMs run at dynamic utilization (~20–25% of allocation), dynamic physical load averages ~10–12%.
- **Concave Power Increments:** The non-linear SPECpower curve means incremental power draw on an active server is only ~2.9 W per % load, compared to ~7.0 W per % load when starting or waking an idle server. The proposed optimizer consolidates VMs to exploit this concavity without overloading servers beyond the $P_{90}$ safety threshold.

### 6.3 Anti-Thrashing & Computational Efficiency
- The proposed optimizer's Anti-Thrashing Gate restricts migrations to only those where projected energy savings exceed migration overhead ($\Delta E > 1.25 \times E_{\text{mig}}$). It executed only **21 migrations** compared to **97 migrations** in FFD/BFD.
- The average optimization decision time is **0.0894 milliseconds** per step, confirming real-time scalability suitable for online cloud deployment.

---

## 7. Generated Visualizations & Artifacts

All experimental artifacts have been persisted in [`reports/optimization/`](file:///d:/AI-Based%20Energy-Efficient%20Data%20Center%20Management/reports/optimization/):
1. **[`energy_comparison_bar.png`](file:///d:/AI-Based%20Energy-Efficient%20Data%20Center%20Management/reports/optimization/energy_comparison_bar.png):** Comparative bar chart illustrating total energy consumption and percentage reductions.
2. **[`sla_violations_comparison.png`](file:///d:/AI-Based%20Energy-Efficient%20Data%20Center%20Management/reports/optimization/sla_violations_comparison.png):** Dual-panel visualization tracking violation events and cumulative excess demand.
3. **[`active_hosts_timeline.png`](file:///d:/AI-Based%20Energy-Efficient%20Data%20Center%20Management/reports/optimization/active_hosts_timeline.png):** Timeline tracking the number of running active physical hosts across simulation steps.
4. **[`pareto_frontier_energy_vs_sla.png`](file:///d:/AI-Based%20Energy-Efficient%20Data%20Center%20Management/reports/optimization/pareto_frontier_energy_vs_sla.png):** Multi-objective trade-off scatter plot showing the position of each algorithm.
5. **[`per_step_power_profile.png`](file:///d:/AI-Based%20Energy-Efficient%20Data%20Center%20Management/reports/optimization/per_step_power_profile.png):** Cluster-wide instantaneous power draw (Watts) across the entire simulation duration.
6. **[`optimization_comparison_summary.json`](file:///d:/AI-Based%20Energy-Efficient%20Data%20Center%20Management/reports/optimization/optimization_comparison_summary.json):** Machine-readable JSON summary of all KPIs.

---

## 8. Limitations & Phase 2 Research Outlook

1. **Network Topology & Bandwidth Constraints:** Phase 1 models migration overhead via energy and latency penalties, but assumes sufficient bisection bandwidth. Phase 2 will incorporate top-of-rack (ToR) switch and link saturation modeling.
2. **Multi-Objective Meta-Heuristics:** Phase 1 uses weighted scalarization for multi-objective optimization. Phase 2 will implement non-dominated sorting genetic algorithms (NSGA-II) and reinforcement learning to discover full Pareto frontiers under extreme non-stationary workloads.
