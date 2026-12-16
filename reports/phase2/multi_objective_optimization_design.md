# Multi-Objective, Uncertainty-Aware & Anomaly-Informed Data Center Optimization Design

- **Generated (UTC):** `2026-12-11T17:38:32.614781+00:00`
- **Source Script:** `scripts/run_phase2_multi_objective_optimization.py`
- **Git Commit:** `3472844b03ee5ca80437f320b26e7c98fd489c48`
- **Random Seed:** `42`

## 1. Research Problem & Architectural Overview

Conventional dynamic server consolidation heuristics (FFD, BFD, and static upper/lower threshold policies) react solely to instantaneous CPU readings at decision time $t$. Under bursty cloud workloads, packing VMs tightly on instantaneous readings leads to two failure modes: (i) **proactive SLA blind spots** when sudden CPU surges arrive during `[t, t+1)` while waking a `STANDBY` host incurs a 60-second `STARTING` boot latency, and (ii) **consolidation thrashing** when temporary anomalous workload drops trigger unnecessary evacuations and server shutdowns.

The proposed **`UncertaintyAnomalyOptimizer`** (`optimization/algorithms/uncertainty_anomaly.py`) integrates Task 6 causal anomaly signals and Task 7 multi-horizon conformalized forecasts into the project's existing `BaseOptimizer` / `MultiObjectiveEvaluator` / `DataCenterSimulator` stack without duplicating energy models or breaking simulator conservation invariants.

## 2. Hardware Profile & Explicit Simulation Assumptions

All five competing algorithms, four ablation variants, and sensitivity sweeps use the **exact same** server power model (`ml/data/specpower_loader.py`, `get_reference_r640_profile()`).

### 2.1 Measured SPECpower_ssj2008 Values (CSV Row 181 — Dell PowerEdge R640)

| Parameter | Measured Value | Provenance |
| :--- | :---: | :--- |
| Server Model | `Dell Inc. PowerEdge R640` | SPECpower_ssj2008 CSV row 181 |
| Physical CPU Cores | `56` | Measured hardware spec |
| Provisioned RAM Capacity | `192 GB` | Configured host RAM capacity |
| Active Idle Power (0% Load) | `55.0 W` | Measured SPECpower |
| Peak Power (100% Load) | `469.0 W` | Measured SPECpower |
| 11-Point Power Curve (0%..100%) | `55, 125, 151, 176, 202, 232, 261, 301, 357, 421, 469 W` | Measured SPECpower piecewise-linear interpolation |

### 2.2 Explicit Configurable Simulation Assumptions (NOT Measured SPECpower)

| Assumption | Value | Operational Effect |
| :--- | :---: | :--- |
| Standby Power | `9.5 W` | Power draw in `STANDBY` state |
| Low-Power State | `12.0 W` | Power draw in `LOW_POWER` state |
| Host Startup Latency | `60.0 s` | Explicit `STARTING` state; host cannot accept VMs until boot completes |
| Host Shutdown Latency | `5.0 s` | Deducted from steady-state step time (zero energy double-counting) |
| Live Migration Energy | `0.0005 kWh` | Charged exactly once per successful VM migration (~1.8 kJ) |
| Discrete Time Step | `300 s` (5 min) | Matches Azure 2019 CPU reading interval |
| CPU Overcommit Ratio | `1.50x` (`84 vCPU/host`) | Explicit allocation limit; actual CPU demand > 56 cores causes genuine CPU SLA violation |
| RAM Overcommit Ratio | `1.00x` (strict zero overcommit) | Provisioned Azure RAM metadata treated as hard static capacity constraint (no dynamic RAM telemetry exists) |

## 3. Causal Decision-Time Formulation

At each discrete decision step $t$, the optimizer observes only strictly causal inputs available at $\le t$:
1. Current VM CPU readings $u_i(t)$ and provisioned Azure metadata $(c_i^{\text{req}}, m_i^{\text{req}})$.
2. Task 7 multi-horizon point predictions $\hat{y}_{i,h}(t)$ and calibrated conformal bounds $[\hat{L}_{i,h}(t), \hat{U}_{i,h}(t)]$ for horizons $h \in \{1, 3, 6\}$ (5, 15, 30 min).
3. Task 6 causal anomaly severity $s_i(t) \in [0, 1]$, anomaly flag $a_i(t) \in \{0, 1\}$, and direction $d_i(t) \in \{\text{normal}, \text{surge}, \text{drop}\}$.

After the optimizer applies migrations and power transitions at step $t$, the simulator executes the realized actual Azure workload $u_i(t+1)$ over $[t, t+1)$ to evaluate energy and retrospective SLA violations. No algorithm receives future readings $u_i(t+1)$ when making decisions at step $t$.

### 3.1 Uncertainty-Aware & Anomaly-Informed Safe Demand Envelope

For each VM $i$, expected CPU core demand (used for SPECpower incremental power estimation) and conservative safe CPU demand (used for SLA headroom protection) are:

$$d_i^{\text{exp}}(t) = c_i^{\text{req}} \cdot \frac{\hat{y}_{i,1}(t)}{100}, \qquad u_i^{\text{env}}(t) = \max\left(\hat{y}_{i,1}(t),\; \max_{h \in \{1,3,6\}} w_h \hat{U}_{i,h}(t)\right)$$

with horizon weights $(w_1, w_3, w_6) = (1.0, 0.95, 0.90)$. Because Task 7 empirically proved that anomaly-flagged observations incur 3x–5x higher forecast error and degraded interval coverage, an anomaly-proportional safety expansion is added strictly when $a_i(t) = 1$:

$$u_i^{\text{safe}}(t) = \min\left(100,\; u_i^{\text{env}}(t) + \gamma_{\text{anom}} \cdot s_i(t) \cdot W_i(t) \cdot \delta(d_i(t))\right), \qquad d_i^{\text{safe}}(t) = c_i^{\text{req}} \cdot \frac{u_i^{\text{safe}}(t)}{100}$$

where $W_i(t) = \max_h(\hat{U}_{i,h}(t) - \hat{L}_{i,h}(t))$ is the calibrated interval width and $\delta(\text{drop}) = 0.35$, $\delta(\text{surge}) = 1.0$.

### 3.2 Global Evaluation Objective vs. Online Heuristic Decision Formulation

**Important Methodological Distinction:** `UncertaintyAnomalyOptimizer` is a **greedy per-step multi-objective online heuristic** (making sequential decisions at each 5-minute step $t$ without lookahead), **not** a globally solved multi-period mixed-integer program (MIP). We explicitly distinguish the **global end-of-run evaluation fitness** used to benchmark all five algorithms from the **internal 30-minute online decision scores** used inside the optimizer at each step.

#### A. Global Evaluation Objective (`optimization/multi_objective.py`)

Every competing algorithm, ablation variant, and interval strategy is scored over the full evaluation horizon using the exact same normalized scalarized fitness (lower is better):

$$F(x) = w_E \frac{E_{\text{total}}}{E_{\text{ref}}} + w_{\text{SLA}} \frac{\text{SLA}_{\text{CPU}} + \text{SLA}_{\text{RAM}}}{\text{SLA}_{\text{ref}}} + w_M \frac{M}{M_{\text{ref}}} + w_T \frac{T}{T_{\text{ref}}} + w_H \frac{\bar{N}_{\text{active}}}{N_{\text{total}}}$$

| Term | Meaning | Normalization Reference | Fixed Default Weight |
| :--- | :--- | :--- | :---: |
| Energy ($E_{\text{total}} / E_{\text{ref}}$) | $E_{\text{total}} = E_{\text{running}} + E_{\text{transition}} + E_{\text{migration}}$ (kWh) | $E_{\text{ref}} = E_{\text{static}}$ (Static baseline run energy) | $w_E = 0.40$ |
| SLA Overload ($\text{SLA} / \text{SLA}_{\text{ref}}$) | Cumulative $\sum_{t,h} \max(0, u_{h,t} - 1.0)$ across CPU + RAM | $\text{SLA}_{\text{ref}} = 1.0$ | $w_{\text{SLA}} = 0.30$ |
| Migrations ($M / M_{\text{ref}}$) | Total successful VM migrations | $M_{\text{ref}} = \max(50, N_{\text{VMs}})$ | $w_M = 0.10$ |
| Transitions ($T / T_{\text{ref}}$) | Total host power state transitions | $T_{\text{ref}} = \max(20, 2 N_{\text{total}})$ | $w_T = 0.10$ |
| Active Hosts ($\bar{N}_{\text{active}} / N_{\text{total}}$) | Mean active physical hosts across the window | $N_{\text{total}}$ (`22` Cohort A; `14` Cohort B) | $w_H = 0.10$ |

- **Fixed Default Weights:** The five weights `(0.40, 0.30, 0.10, 0.10, 0.10)` are fixed defaults from `MultiObjectiveWeights` (`optimization/models.py`) and were **not** tuned on Validation. Their behavioral impact is inspected separately via one-at-a-time Validation sensitivity sweeps.
- **Validation-Tuned Parameters:** Strictly four operational parameters of the Proposed optimizer (`interval_strategy`, `cpu_safety_margin`, `consolidation_threshold`, `migration_penalty_factor`) and two Threshold parameters (`upper_threshold`, `lower_threshold`) were tuned on Validation (`steps 251..307`) under those fixed weights.

#### B. Internal Online 30-Minute Decision Scores (`optimization/algorithms/uncertainty_anomaly.py`)

Both online decision stages use the **same consistent 30-minute decision-window energy reference** ($H = 0.50\text{ h}$, matching forecast horizon $h = 6$):

$$E_{\text{win,ref}} = \max\left(10^{-4},\; \frac{\sum_{h \in \mathcal{H}} P_{\text{idle},h} \cdot H}{1000}\right)$$

1. **Incremental Target Host Placement Score** (`_incremental_placement_score()`, lower is better):
   $$\Delta f_{\text{place}}(v \to h) = w_E \frac{\Delta E_{v \to h}^{(30\text{m})}}{E_{\text{win,ref}}} + w_{\text{SLA}} \frac{\max\left(0,\; \frac{D^{\text{safe}}_h + d^{\text{safe}}_v}{C_h} - 0.70\beta_{\text{safe}}\right) + 0.5\, S_h s_v}{\text{SLA}_{\text{ref}}}$$
   where $\Delta E_{v \to h}^{(30\text{m})}$ is the 30-minute incremental energy on host $h$ from the Dell R640 SPECpower curve and $S_h s_v$ penalizes co-locating anomalous VMs.
2. **Phase 3 Atomic Evacuation Gate** (evacuate host $h$ to `STANDBY` only if both gates pass):
   $$E_{\text{save}}^{(30\text{m})} > \lambda_{\text{mig}} \cdot E_{\text{overhead}} \quad \text{AND} \quad \Delta f_{\text{evac}} = w_E \frac{E_{\text{overhead}} - E_{\text{save}}^{(30\text{m})}}{E_{\text{win,ref}}} + w_M \frac{|V_h|}{M_{\text{ref}}} + w_T \frac{1}{T_{\text{ref}}} - w_H \frac{1}{N_{\text{total}}} < 0$$

#### C. Hard Physical & Safety Constraints (Enforced at Every Step)

- **VM conservation:** Exact VM ID set, total vCPU, and total RAM remain strictly invariant.
- **Inactive/booting isolation:** Zero VMs may ever reside on `STANDBY`, `LOW_POWER`, `OFF`, or `STARTING` hosts.
- **Separate CPU & RAM limits:** $\sum c_i^{\text{req}} \le 1.5 \times 56 = 84\text{ vCPU}$ and $\sum m_i^{\text{req}} \le 192\text{ GB RAM}$ (zero RAM overcommit).
- **Safe headroom bound:** $\sum d_i^{\text{safe}}(t) \le \beta_{\text{safe}} \times 56$ physical cores on every target host.
- **Anomaly co-location & drop-hold guards:** Caps cumulative anomaly severity per host during routine consolidation and defers shutting down hosts experiencing active anomalous workload drops to prevent 60-second boot thrashing.

## 4. Validation-Only Parameter Selection Summary (Zero Test Leakage)

To prevent test-set leakage, validation predictions for steps `251..307` were generated strictly from `SubTrain (3..193)` and `SubCal (200..244)` (with 6-step purge gaps `194..199` and `245..250`). Neither Calibration (`314..370`) nor Test (`377..439`) was accessed during parameter tuning.

| Cohort | Cluster Size (R640) | Selected Threshold `(upper, lower)` | Selected Proposed `interval_strategy` | `cpu_safety_margin` | `consolidation_threshold` | `migration_penalty_factor` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Cohort A (Representative Workload) | `22` | `(0.75, 0.15)` | `split_conformal` | `0.80` | `0.25` | `1.00` |
| Cohort B (High-CPU & Bursty Workload) | `14` | `(0.75, 0.25)` | `split_conformal` | `0.80` | `0.25` | `1.00` |
