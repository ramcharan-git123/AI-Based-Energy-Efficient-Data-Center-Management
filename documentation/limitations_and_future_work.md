# Scientific Limitations, Threats to Validity, and Future Scope

**Project:** AI-Based Energy-Efficient Data Center Management  
**Focus Area:** Uncertainty-Aware, Anomaly-Informed Multi-Objective Optimization for Energy-Efficient Cloud Infrastructure  
**Document Purpose:** Transparent documentation of model assumptions, experimental boundaries, and future research directions.

---

## 1. Threats to Validity and Limitations

### 1.1 Simulated Energy Estimations vs. Physical Testbeds
- **Constraint:** All electrical consumption values reported throughout this project are simulated estimates derived from SPECpower_ssj2008 benchmark profiles rather than direct physical wattmeter telemetry.
- **Scientific Implication:** While SPECpower benchmark data provides certified, manufacturer-calibrated non-linear power curves, real hardware exhibits secondary dynamic effects such as thermal leakage (where hotter servers draw slightly higher static current), voltage regulation inefficiencies, and dynamic power fluctuations from active cooling fans.
- **Mitigation:** The simulator incorporates empirical standby power ($12.0\text{ W}$), realistic transition latencies ($30\text{ s}$), transition energy penalties ($0.0035\text{ kWh}$ / $12.6\text{ kJ}$), and migration penalties ($0.0005\text{ kWh}$ / $1.8\text{ kJ}$) to prevent over-optimistic consolidation reporting.

### 1.2 Memory and Storage Dynamics
- **Constraint:** Virtual machine CPU utilization fluctuates dynamically based on real Azure 2019 traces, whereas RAM demands are represented as static requested capacities.
- **Scientific Implication:** In production hypervisors, dirty-page memory replication during pre-copy live migrations incurs memory bus bandwidth and CPU overhead proportional to the memory write rate.
- **Mitigation:** The simulator enforces strict multi-dimensional host capacity invariants ($\sum \text{CPU} \le C_{\text{host}}$ and $\sum \text{RAM} \le M_{\text{host}}$), ensuring zero memory oversubscription occurs throughout consolidation.

### 1.3 Network Topology and Inter-Host Fabric
- **Constraint:** Physical hosts are modeled within a unified cluster pool assuming uniform bisection bandwidth.
- **Scientific Implication:** Real data center networks feature spine-leaf, fat-tree, or Clos topologies. Migrations across different top-of-rack (ToR) switches cross core aggregation switches, incurring greater latency and potential packet contention.
- **Mitigation:** Future expansions can incorporate network topology affinity matrices into the multi-objective fitness formulation.

### 1.4 Workload Trace Homogeneity
- **Constraint:** Workload evaluations utilize Microsoft Azure enterprise VM traces.
- **Scientific Implication:** While Azure traces reflect production enterprise cloud behavior (diurnal cycles, batch processing, burst spikes), specialized workloads such as large-scale distributed machine learning training, real-time multimedia streaming, or scientific High-Performance Computing (HPC) exhibit distinct communication patterns and prolonged multi-node synchronization phases.

---

## 2. Distinction between Established Literature and Project Inventions

| Dimension | Established Literature | Project Contribution |
| :--- | :--- | :--- |
| **Consolidation Paradigm** | Heuristic bin-packing (FFD, BFD) or reactive utilization thresholds. | Proactive multi-objective optimization with anti-thrashing cost gating. |
| **Uncertainty Modeling** | Deterministic point forecasts (ARIMA, MSE regression) without confidence bounds. | Probabilistic quantile regression generating calibrated $P_{10}$, $P_{50}$, and $P_{90}$ bounds. |
| **Power Modeling** | Linear power scaling between $P_{\text{idle}}$ and $P_{\text{max}}$. | Empirical SPECpower piecewise-linear interpolation capturing power concavity. |
| **SLA Guard** | Reactive migration upon threshold breach. | Proactive $P_{90}$ upper safety bound constraint ($\sum P_{90} \le 0.85 \cdot C_{\text{host}}$). |

---

## 3. Future Scope and Phase 2 Engineering Roadmap

### 3.1 Phase 2: Physical Testbed Deployment
Deploy the optimization harness onto a physical, bare-metal cloud testbed (e.g., OpenStack or Kubernetes bare-metal cluster):
1. Interface with intelligent platform management interfaces (IPMI) and onboard power distribution unit (PDU) meters.
2. Validate simulated SPECpower curves against actual hardware energy readings under live guest workloads.
3. Quantify dirty-page memory thrashing and network contention across physical switches during live migrations.

### 3.2 Deep Reinforcement Learning with Safety Shields
Investigate actor-critic reinforcement learning agents (e.g., Proximal Policy Optimization, PPO) to learn adaptive placement policies:
1. Formulate the state space using the 19-dimensional temporal feature representations.
2. Incorporate the $P_{90}$ safety headroom as a hard safety shield (formal action-masking), ensuring exploration never triggers SLA violations.

### 3.3 Thermal and Facility-Level Integration
Expand the optimization objective from IT server power to holistic facility-level power:
1. Model Computer Room Air Conditioning (CRAC) thermal dissipation and airflow recirculation.
2. Dynamically adjust server target utilization based on ambient intake temperatures and Power Usage Effectiveness (PUE) multipliers.

### 3.4 Heterogeneous and Accelerator-Aware Scheduling
Extend cluster models to heterogeneous hardware architectures:
1. Support mixed clusters combining general-purpose CPUs with GPU accelerators (e.g., NVIDIA H100 / A100) and specialized AI accelerators (TPUs).
2. Model accelerator power profiles and high-bandwidth interconnect (NVLink / PCIe) migration constraints.
