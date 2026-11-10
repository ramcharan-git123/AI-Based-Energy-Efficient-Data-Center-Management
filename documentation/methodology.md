# Technical Methodology and Mathematical Formulation

**Project:** AI-Based Energy-Efficient Data Center Management  
**Focus Area:** Uncertainty-Aware, Anomaly-Informed Multi-Objective Optimization for Energy-Efficient Cloud Infrastructure  
**Document Purpose:** Complete mathematical, architectural, and algorithmic specification of the platform methodology.

---

## 1. Architectural Overview and Pipeline Principles

The system implements a continuous, closed-loop predictive resource allocation architecture:

```
[Telemetry Ingestion] ──► [Zero-Leakage Preprocessing] ──► [Quantile ML Inference]
                                                                  │
                                                                  ▼
[Discrete-Event Simulator] ◄── [Allocation Dispatch] ◄── [Multi-Objective Optimizer]
```

### Core Design Invariants:
1. **Dataset Segregation Guarantee:** Azure 2019 VM readings, Azure 2020 allocation traces, and SPECpower benchmark data operate as separate, non-overlapping experiment tracks.
2. **Zero Future-Data Leakage:** All temporal feature computations (rolling windows, lags, differences) are strictly computed on historical observations ($t' \le t$).
3. **Exact Accounting:** Server power, state transitions, and live migrations are calculated from first principles without phantom deductions or omitted penalties.

---

## 2. Workload Ingestion and Feature Engineering

### 2.1 Trace Ingestion and Chronological Partitioning
Workload data is drawn from Microsoft Azure 2019 VM CPU telemetry. To maintain physical and temporal realism, data is partitioned chronologically:
- **Training Set (70%):** Time steps $s \in [0, 61]$
- **Validation Set (15%):** Time steps $s \in [62, 75]$
- **Test Set (15%):** Time steps $s \in [76, 88]$

Randomized cross-validation is strictly disallowed to prevent lookahead bias.

### 2.2 Feature Vector Formulation
For each virtual machine $v$ at time step $t$, the engineered feature vector $\mathbf{x}_{v,t} \in \mathbb{R}^{19}$ consists of:
1. **Instantaneous Utilization:** Average CPU ($u_{\text{avg}}$), Minimum CPU ($u_{\text{min}}$), Maximum CPU ($u_{\text{max}}$).
2. **Autoregressive Lags:** $u_{\text{avg}}(t-1), u_{\text{avg}}(t-2), u_{\text{avg}}(t-3)$.
3. **Short-Term Rolling Statistics (15 min / 3 steps):**
   $$\mu_3(t) = \frac{1}{3} \sum_{i=0}^2 u_{\text{avg}}(t-i), \quad \sigma_3(t) = \sqrt{\frac{1}{3} \sum_{i=0}^2 (u_{\text{avg}}(t-i) - \mu_3(t))^2}$$
   $$\min_3(t) = \min_{i \in [0, 2]} u_{\text{avg}}(t-i), \quad \max_3(t) = \max_{i \in [0, 2]} u_{\text{avg}}(t-i)$$
4. **Medium-Term Rolling Statistics (30 min / 6 steps):** $\mu_6(t), \sigma_6(t), \min_6(t), \max_6(t)$.
5. **Harmonic Time Encodings:**
   $$\text{hour\_sin}(t) = \sin\left(\frac{2\pi \cdot \text{hour}(t)}{24}\right), \quad \text{hour\_cos}(t) = \cos\left(\frac{2\pi \cdot \text{hour}(t)}{24}\right)$$
6. **Volatility Dynamics:**
   $$\Delta u(t) = u_{\text{avg}}(t) - u_{\text{avg}}(t-1), \quad \text{spread}(t) = u_{\text{max}}(t) - u_{\text{min}}(t), \quad \text{ratio}(t) = \frac{u_{\text{max}}(t)}{u_{\text{avg}}(t) + \epsilon}$$

---

## 3. Probabilistic Workload Forecasting

### 3.1 Quantile Objective Formulation
To capture non-symmetric workload volatility, the system trains gradient-boosted decision trees using the pinball loss function. For a target quantile $\alpha \in (0, 1)$ and residual $e = y - \hat{y}_\alpha$:

$$\mathcal{L}_\alpha(y, \hat{y}_\alpha) = \begin{cases} 
\alpha (y - \hat{y}_\alpha) & \text{if } y \ge \hat{y}_\alpha \\ 
(1 - \alpha) (\hat{y}_\alpha - y) & \text{if } y < \hat{y}_\alpha 
\end{cases}$$

Models are trained for three target quantiles:
- **$\alpha = 0.10$ ($P_{10}$):** Lower workload expectation bound.
- **$\alpha = 0.50$ ($P_{50}$):** Median unbiased workload forecast.
- **$\alpha = 0.90$ ($P_{90}$):** Conservative upper safety bound for peak surge avoidance.

### 3.2 Monotonicity Invariant Enforcement
To prevent quantile crossing artifacts, predictions are post-processed defensively:
$$P_{10}(v, t) \le P_{50}(v, t) \le P_{90}(v, t)$$

### 3.3 Uncertainty Evaluation Metrics
1. **Prediction Interval Coverage Probability (PICP):**
   $$\text{PICP} = \frac{1}{N} \sum_{i=1}^N \mathbb{I}\left(P_{10}^{(i)} \le y^{(i)} \le P_{90}^{(i)}\right) \times 100\%$$
2. **Mean Prediction Interval Width (MPIW):**
   $$\text{MPIW} = \frac{1}{N} \sum_{i=1}^N \left(P_{90}^{(i)} - P_{10}^{(i)}\right)$$

---

## 4. Hardware Power Modeling and SPECpower Calibration

### 4.1 Non-Linear Server Power Model
Server power is modeled using empirical SPECpower_ssj2008 benchmark records for the **Dell Inc. PowerEdge R640** (2x Intel Xeon Platinum 8180M, 56 cores, 768 GB RAM):

$$P(u) = \begin{cases} 
0.0 & \text{if state} = \text{OFF} \\ 
P_{\text{standby}} & \text{if state} = \text{STANDBY} \\ 
f_{\text{SPEC}}(u) & \text{if state} = \text{ACTIVE} 
\end{cases}$$

where $f_{\text{SPEC}}(u)$ is computed via piecewise linear interpolation across calibrated utilization points:
$$f_{\text{SPEC}}(u) = P_k + \frac{u - u_k}{u_{k+1} - u_k} (P_{k+1} - P_k), \quad u \in [u_k, u_{k+1}]$$

Calibration constants:
- $P_{\text{idle}} = 55.4\text{ W}$ at $u = 0\%$
- $P(50\%) = 213.0\text{ W}$
- $P(70\%) = 296.0\text{ W}$ (Peak performance-per-Watt sweet spot: $13,433.72\text{ ssj\_ops/W}$)
- $P_{\text{peak}} = 387.0\text{ W}$ at $u = 100\%$
- $P_{\text{standby}} = 12.0\text{ W}$

### 4.2 State Transition Overhead
A server transitioning between `ACTIVE` and `STANDBY` incurs transition latency and energy overhead:
$$E_{\text{trans}} = 0.0035\text{ kWh} \quad (12.6\text{ kJ}), \quad t_{\text{trans}} = 30\text{ s}$$

### 4.3 Live VM Migration Overhead
Migrating a virtual machine across physical hosts incurs network transfer and CPU serialization energy:
$$E_{\text{mig}} = 0.0005\text{ kWh} \quad (1.8\text{ kJ})$$

---

## 5. Multi-Objective Optimization Formulation

### 5.1 Scalarized Pareto Cost Function
Candidate cluster configurations $C$ are evaluated via a scalarized objective function:

$$f(C) = w_E \cdot \tilde{E} + w_{\text{SLA}} \cdot \tilde{S} + w_M \cdot \tilde{M} + w_T \cdot \tilde{T} + w_H \cdot \tilde{H}$$

Normalized terms:
- $\tilde{E} = E_{\text{total}} / 10.0\text{ kWh}$
- $\tilde{S} = S_{\text{magnitude}} / 1.0$
- $\tilde{M} = M_{\text{count}} / 50.0$
- $\tilde{T} = T_{\text{count}} / 20.0$
- $\tilde{H} = H_{\text{active}} / H_{\text{total}}$

Standard normalized weight profile:
$$w_E = 0.40, \quad w_{\text{SLA}} = 0.30, \quad w_M = 0.10, \quad w_T = 0.10, \quad w_H = 0.10$$

### 5.2 Capacity and Safety Constraints
1. **Hard Capacity Constraints (CPU & RAM):**
   $$\sum_{v \in H_j} \text{CPU}_{\text{req}}(v) \le \text{Capacity}_{\text{cpu}}(H_j), \quad \sum_{v \in H_j} \text{RAM}_{\text{req}}(v) \le \text{Capacity}_{\text{ram}}(H_j)$$
2. **Predictive $P_{90}$ Headroom Constraint:**
   $$\sum_{v \in H_j} P_{90}(v, t+h) \le \Theta_{\text{headroom}} \cdot \text{Capacity}_{\text{cpu}}(H_j), \quad \Theta_{\text{headroom}} = 0.85$$

### 5.3 Anti-Thrashing Migration Gate
To avoid frivolous migrations that squander energy and network bandwidth, a migration from host $H_A$ to $H_B$ is authorized only if projected cluster energy savings over lookahead horizon $H_{\text{lookahead}}$ exceed the migration penalty:

$$\left( P_{\text{current}} - P_{\text{candidate}} \right) \cdot \Delta t_{\text{horizon}} > \gamma \cdot E_{\text{mig}}, \quad \gamma = 1.25$$

### 5.4 Proactive Host Wakeup
If aggregate forecasted demand exceeds current active capacity:
$$\sum_{v} P_{90}(v, t+h) > \sum_{H_j \in \text{Active}} \Theta_{\text{headroom}} \cdot \text{Capacity}(H_j)$$
the optimizer proactively initiates standby host spin-up 15 minutes prior to peak arrival, ensuring the server is in the `ACTIVE` state before load materializes.
