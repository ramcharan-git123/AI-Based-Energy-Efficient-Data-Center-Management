# Phase 1 – Module 5: Energy-Aware Multi-Objective Optimization Engine

**Project:** AI-Based Energy-Efficient Data Center Management  
**Research Theme:** Uncertainty-Aware, Anomaly-Informed Multi-Objective Optimization for Energy-Efficient Data Centers  
**Module Status:** Historical benchmark documentation with a final pre-Git validation addendum in Section 6.5. Run the current repository checks before relying on test-status claims.

---

## 1. Executive Summary & Research Problem

In cloud data center resource management, there exists an inherent trade-off between **energy minimization** and **Quality of Service (QoS / SLA preservation)**:
1. **Aggressive Consolidation Risk:** Packing VMs tightly onto as few physical servers as possible maximizes instantaneous energy reduction by allowing unused servers to sleep. However, naive heuristics that pack servers up to 80–100% capacity leave zero headroom for sudden workload bursts, leading to CPU throttling, performance degradation, and SLA penalties.
2. **Migration Churn & Thrashing:** Naive bin-packing heuristics (such as FFD and BFD) reshuffle workloads every time step, incurring substantial migration overhead and network latency without guaranteeing that the energy saved compensates for the migration cost.
3. **Over-Provisioned Static Inefficiency:** Traditional enterprise data centers operate without dynamic consolidation to avoid SLA risks, running all servers permanently at low utilization (10–20%), where power models (e.g. SPECpower) demonstrate high idle energy waste.

Module 5 addresses these challenges with a **Predictive Energy-Aware Multi-Objective Optimization Engine**. It uses forecast $P_{50}$/$P_{90}$ estimates, empirical SPECpower server curves, and a migration/transition cost gate. It is a forecast-assisted heuristic, not a learned placement policy; later validation shows conditional results rather than universal energy or SLA superiority.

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
| **Predictive Energy-Aware (Original)** | Reference variant | Existing forecast-assisted placement + P90 safety bound + SPECpower power model | Proactive wakeup + predictive standby | Migration/transition gate ($\Delta E > 1.25 \times (nE_{\text{mig}} + E_{\text{transition}})$) |
| **Predictive Energy-Aware (Proposed)** | Optimized variant | Same placement and forecast logic as Original | Proactive wakeup + predictive standby | Current validation-selected gate ($\Delta E > 2.5 \times (nE_{\text{mig}} + E_{\text{transition}})$) |
| **Predictive Energy-Aware (Legacy)** | Fallback comparison | Original gate with larger uncertainty multiplier for observed-load fallback | Proactive wakeup + predictive standby | 1.25 migration/transition gate; fallback multiplier 1.20 vs 1.10 for other variants |

---

## 5. Experimental Benchmark Results

> **Historical record notice:** The single-run values in Sections 5–6 below are
> preserved from an earlier benchmark configuration. They are not a rerun of
> the current multi-seed workflow, and the 1.25 gate / 50-VM / 20-host
> conditions do not describe the current Proposed AI default or the updated
> held-out comparison in Section 6.4. Keep these records as historical
> references; do not compare them directly with the new results.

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
- The historical report above used a 1.25 migration-cost gate and reported 21 migrations versus 97 for FFD/BFD.
- Its average optimization decision time was 0.0894 milliseconds per step. This old single-run timing is not a production latency guarantee.

### 6.4 Historical multi-seed optimization study (three partitions; factor 3.0)

> **Historical configuration:** This three-partition study selected factor 3.0.
> The later validation in Section 6.5 expands the locally available Azure 2019
> coverage to ten source partitions and selects factor 2.5. The old runs and
> reports are retained as history and were not overwritten.

The current objective is lexicographic rather than a weighted score: (1) require
zero CPU and RAM SLA host-steps, (2) compare mean modeled energy, then
migrations, state transitions, active hosts, and optimizer decision time.
Methods with SLA violations are not acceptable energy winners. The
multi-objective fitness value remains available for compatibility but is not
used to select the result leader.

The tuned setting in this historical study was `migration_penalty_factor=3.0`. It was evaluated on
Azure 2019 validation steps 88–103 across seeds 42–46; the final held-out
comparison used test steps 110–127, with a six-step purge gap. Each run used a
22-host cluster (56 CPU cores and 192 GB RAM per host), 150 VMs sampled from
the same 200-VM three-partition Azure 2019 trace, 18 five-minute steps, and
0.85 P90 headroom. All seven variants received each seed's same VM cohort,
initial placement procedure, trace window, and resource constraints. The trace
contains 200 VMs and 134 steps across only 3 of 195 Azure source partitions;
its SHA-256 is
`e8b62d230d3a0f519467bc13f88bbf21a22e4b711d216ee16ad5b351386be980`.

| Azure 2019 held-out test method | Energy mean ± SD, range (kWh) | SLA mean | Migrations mean ± SD | CPU / RAM utilization | Active hosts | Decision time mean ± SD (ms/run) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Allocation | 2.46994 ± 0.03790 [2.41150–2.51230] | 0 | 0.0 ± 0.00 | 2.83% / 28.50% | 22.00 | 0.000 ± 0.000 |
| FFD | 1.49864 ± 0.03276 [1.45530–1.53720] | 0 | 188.8 ± 12.56 | 8.91% / 89.55% | 7.00 | 10.306 ± 1.444 |
| BFD | 1.47474 ± 0.03155 [1.42920–1.51180] | 0 | 139.0 ± 10.95 | 8.91% / 89.55% | 7.00 | 16.398 ± 4.494 |
| Threshold-Based | 1.45910 ± 0.03260 [1.41160–1.49140] | 0 | 101.8 ± 0.45 | 8.91% / 89.55% | 7.00 | 12.422 ± 4.786 |
| Original Proposed | 1.45312 ± 0.03368 [1.40050–1.49140] | 0 | 121.4 ± 11.26 | 8.91% / 89.55% | 7.00 | 10.334 ± 1.677 |
| Optimized Proposed | **1.43880 ± 0.02480 [1.39910–1.46510]** | 0 | **101.0 ± 0.00** | 8.91% / 89.55% | 7.00 | 9.774 ± 2.300 |
| Legacy | 1.45312 ± 0.03368 [1.40050–1.49140] | 0 | 121.4 ± 11.26 | 8.91% / 89.55% | 7.00 | 9.918 ± 1.831 |

Relative to Original, optimized Proposed reduced held-out mean energy by
0.99% and mean migrations by 16.80%, with no SLA events for either and the
same seven active hosts. Its mean energy was 41.75% below Static, 3.99% below
FFD, 2.44% below BFD, 1.39% below Threshold-Based, and 0.99% below Legacy.
These are measured local simulator outputs, not physical facility readings.
The test forecaster had P50 MAE 1.69774 ± 0.08822 CPU percentage points and
empirical P90 coverage 95.75% ± 0.57 percentage points.

The validation sweep selected the gate before test evaluation: optimized
Proposed measured 1.28774 ± 0.02078 kWh (range 1.25490–1.30580), versus
1.30236 ± 0.01869 kWh (1.28070–1.33080) for Original. Both had zero SLA
events; migration means were 101.2 versus 123.0. The independent seeded
synthetic experiment used 12 VMs, 4 hosts, 12 steps, and seeds 42–46.
Optimized Proposed tied Original, Legacy, and Threshold-Based at
0.27742 ± 0.04002 kWh, with zero SLA events and 6.6 ± 1.34 migrations; it
therefore did not win every experiment. Its forecast-accuracy field is
not-applicable because the generated synthetic workload is not measured
telemetry.

The seven-method validation, test, and synthetic records are persisted under
`reports/experiments/history/` and are available through the experiment
history/report APIs:

| Record | Experiment ID |
| :--- | :--- |
| Azure 2019 validation (seeds 42–46) | `f68841eb-3592-4fef-b49d-b8e18a8dc2ef` |
| Azure 2019 held-out test (seeds 42–46) | `ee49f27a-e48b-4df0-8416-e294aa3fd369` |
| Seeded synthetic (seeds 42–46) | `7ebc1d20-4dca-4e54-9324-92b8af5f32f2` |

Reports retain per-seed result rows, sample and telemetry fingerprints,
forecast accuracy, decision reasons, and mean/standard deviation/minimum/
maximum for measured metrics. Azure 2020 is present but unsupported because
its VM type mapping is ambiguous and `vm` rows lack `machineId`; Google Borg
is absent and has no validated converter. Neither is included in the ranking.

### 6.5 Final pre-Git validation (ten Azure partitions; factor 2.5)

The final validation re-hashed the ten locally available raw Azure 2019 CPU
partitions (10 of 195; 100 million rows, 446 five-minute timestamps, 37.08
hours). All observed VM IDs matched the vmtable; the raw audit found no null,
invalid, or duplicate VM/timestamp records. Processed Cohort A contains a
representative 300-VM sample; Cohort B contains 100 sustained-high and 100
bursty VMs selected using training rows through step 244, with a six-step
purge. The shared windows are train 3-299, validation 306-368, and held-out
test 375-439; the evaluation used test steps 375-392. Cohort B selection and
the migration-factor choice did not use held-out test values.

The validation-only sweep compared migration factors 1.25, 2.0, 2.5, 3.0,
3.5, 4.0, and 5.0 using seeds 42-46 on both cohorts. Each of the seven
benchmark methods received the same seed-specific VM sample, workload trace,
18 five-minute simulation steps, and 22-host (56 CPU core / 192 GB RAM)
capacity constraints. Every candidate had zero SLA events across both
validation cohorts. Factor 2.5 minimized equal-cohort mean modeled energy
(1.79629 kWh, compared with 1.80106 kWh at 3.0) and was selected; it used
1.45% more migrations than 3.0. This small, local validation margin does not
establish a universally robust setting.

| Held-out cohort | Proposed energy (kWh, mean +/- SD) | Original energy (kWh, mean +/- SD) | SLA total / CPU / RAM | Migrations: Proposed vs Original | Active hosts; CPU / RAM utilization |
|---|---:|---:|---:|---:|---:|
| Cohort A, representative | 1.44140 +/- 0.02489 | 1.45322 +/- 0.01939 | 0 / 0 / 0 | 102.4 +/- 2.19 vs 116.2 +/- 13.14 (11.86% fewer) | 7.0; 8.82% / 93.37% |
| Cohort B, high-CPU/bursty | 2.07972 +/- 0.09294 | 2.05772 +/- 0.08926 | 0 / 0 / 0 | 109.0 +/- 6.16 vs 117.4 +/- 12.88 (7.16% fewer) | 6.4; 34.45% / 91.16% |

Proposed saved 0.81% energy versus Original on Cohort A but regressed by
1.07% versus Original/Legacy on Cohort B and 1.36% versus Threshold-Based.
All methods met the zero-SLA constraint in these held-out windows. Proposed
reduced migrations but did not consistently reduce energy. P50 forecast MAE
was 1.383 CPU percentage points on Cohort A and 5.734 on Cohort B; empirical
P90 coverage was 97.13% and 83.05%, respectively. Cohort B is below the
nominal 90% target.

Six additional five-seed, seven-method scenarios covered normal, high CPU,
high RAM, bursty, sudden workload increase, and low-workload consolidation.
In the sudden-increase scenario, Proposed, Original, Legacy, and
Threshold-Based averaged two CPU SLA events; FFD/BFD averaged one and Static
Allocation zero. Results with SLA events are infeasible under the comparison
objective, regardless of lower energy. High CPU reached 84.86% mean CPU
utilization; high RAM reached 100% RAM utilization without a modeled
over-capacity event. Proposed used more energy than FFD and Threshold-Based
in the low-workload scenario. These are simulation scenarios and estimates,
not measured Azure or facility workloads.

Azure 2019 provides CPU telemetry only; RAM utilization is modeled from
provisioned sizing and is not measured. The 10 partitions represent 37.08
hours, not the full 30-day dataset. Azure 2020 remains unsupported because
352 `vmTypeId` values map to multiple CPU/RAM shapes without a `machineId`
join. Google Borg remains unsupported without a valid dataset and verified
converter. Partition and processed-cohort SHA-256 values, per-seed results,
all seven-method comparisons, full stress tables, scenario definitions,
experiment IDs, and configurations are in the [final validation report](../reports/phase2/pre_github_validation_results.md)
and [machine-readable results](../reports/phase2/pre_github_validation_results.json).

The API persistence check used experiment
`893c8fb8-0a42-4759-85ba-9d66aa836322`; its metrics, report, and history entry
were retrieved after restarting the backend with
`.\scripts\run_phase2_single_worker.ps1`. The experiment and historical
records remain under `reports/experiments/history/`.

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
