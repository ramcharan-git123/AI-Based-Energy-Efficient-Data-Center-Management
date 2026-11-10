# Virtual Data Center Simulation Engine Guide

## Module 3: Architecture, Mathematical Specifications & Execution

This document provides a comprehensive technical reference for the discrete-event **Virtual Data Center Simulation Engine** built for Phase 1 of the *AI-Based Energy-Efficient Data Center Management* research project.

---

## 1. Architectural Overview

The simulator models a virtual cloud data center composed of heterogeneous or homogeneous physical server hosts, supporting dynamic virtual machine allocations, host power state transitions, live VM migrations, and SPECpower-grounded energy accounting.

```text
               ┌────────────────────────────────────────────────────────┐
               │              DataCenterSimulator Engine                │
               │                                                        │
               │  • Discrete Time Step Loop (default Δt = 300 seconds)  │
               │  • Deterministic Execution with Configurable Seed      │
               └───────────┬────────────────────────────────┬───────────┘
                           │                                │
            ┌──────────────▼─────────────┐    ┌─────────────▼──────────────┐
            │     DataCenterCluster      │    │     AllocationManager      │
            │                            │    │                            │
            │ • HostServer Topology      │    │ • Capacity Invariant Guard │
            │ • State Distribution       │    │ • Atomic VM Migration      │
            │ • Cluster-wide Telemetry   │    │ • Audit Allocation History │
            └──────────────┬─────────────┘    └────────────────────────────┘
                           │
            ┌──────────────▼─────────────┐
            │         HostServer         │
            │                            │
            │ • Operational State:       │
            │   ACTIVE, LOW_POWER,       │
            │   STANDBY, OFF             │
            │ • Empirical SPECpower      │
            │   Power Profile            │
            │ • Allocated VMs Map        │
            └────────────────────────────┘
```

---

## 2. Mathematical Formulations & Physical Models

### 1. Instantaneous Server Power Draw
Each server node $i$ operates under one of four discrete states $S_i(t) \in \{\text{Active}, \text{Low-Power}, \text{Standby}, \text{Off}\}$:

$$P_i(t) = \begin{cases} 
0\,\text{W}, & \text{if } S_i(t) = \text{Off} \\
P_{standby} \approx 9.5\,\text{W}, & \text{if } S_i(t) = \text{Standby} \\
P_{low} \approx 12.0\,\text{W}, & \text{if } S_i(t) = \text{Low-Power} \\
\mathcal{P}_{spec}(u_i(t)), & \text{if } S_i(t) = \text{Active}
\end{cases}$$

Where:
- $u_i(t) = \frac{\sum_{j \in \mathcal{V}_i} c_{demand, j}(t)}{C_{host, i}}$ is the aggregate dynamic CPU utilization of VMs assigned to host $i$.
- $\mathcal{P}_{spec}(u)$ represents piecewise linear interpolation across the 11 verified target load points (Active Idle, 10%, 20%, ..., 100%) extracted directly from the official **SPECpower_ssj2008 benchmark profile** (e.g., Dell PowerEdge R640: $P_{idle} = 80.5\,\text{W}$, $P_{100} = 220.0\,\text{W}$).

### 2. Strict Energy Accounting in Kilowatt-Hours (kWh)
At each discrete time step with duration $\Delta t$ seconds ($\Delta t / 3600.0$ hours):

$$\text{Step Energy (kWh)} = \frac{P_{cluster}(t) \times \left( \frac{\Delta t}{3600.0} \right)}{1000.0}$$

$$\text{Cumulative Energy (kWh)} = \sum_{k=0}^{t} \text{Step Energy}_k + \sum \text{Transition Energy (kWh)}$$

*Example Verification:* A 1,000 W cluster load running for 3,600 seconds (1 hour) consumes exactly $1.0000\,\text{kWh}$. Running for 300 seconds (5 minutes) consumes exactly $1000 \times (300/3600) / 1000 = 0.083333\,\text{kWh}$.

### 3. State Transition Latency & Energy Costs
Host state transitions are not instantaneous and incur documented physical penalties:
- **Active $\to$ Standby:** Latency $\tau = 5.0\,\text{s}$, Energy $E = \tau \cdot P_{idle} = 5.0 \times 80.5 = 402.5\,\text{J}$ ($0.000112\,\text{kWh}$).
- **Standby $\to$ Active (Wake-on-LAN boot cycle):** Latency $\tau = 60.0\,\text{s}$, Energy $E = \tau \cdot P_{max} = 60.0 \times 220.0 = 13,200.0\,\text{J}$ ($0.003667\,\text{kWh}$).
- **Active $\leftrightarrow$ Low-Power (C-State sleep):** Latency $\tau = 0.1\,\text{s}$, Energy $E = \tau \cdot P_{idle}$.

### 4. Service Level Agreement (SLA) Violations
An SLA violation occurs at simulation step $t$ on host $i$ whenever dynamic CPU demand exceeds $100\%$ physical capacity:

$$\text{Oversubscription Condition:} \quad u_i(t) > 1.0$$
$$\text{Violation Magnitude:} \quad \mathcal{M}_{sla}(t) = \sum_{i \in \mathcal{H}} \max(0.0, u_i(t) - 1.0)$$

---

## 3. Grounded Values vs. Simulation Assumptions

| Parameter / Dynamic | Classification | Provenance / Justification |
| :--- | :--- | :--- |
| **Server Power Curve** | **Measured (Ground Truth)** | Extracted from official SPECpower_ssj2008 benchmark records (1,159 verified profiles). |
| **Target Load Steps** | **Measured (Ground Truth)** | Real measured power at Idle, 10%, 20%, ..., 100% target load points. |
| **Workload Variations** | **Measured (Ground Truth)** | Replayed directly from Azure 2019 CPU traces and Azure 2020 allocation logs. |
| **Normalized Ratios** | **Derived (Ground Truth)** | Fractional capacities in $(0.0, 1.0]$ derived from Azure 2020 `vmType` metadata. |
| **Wake-up Latency ($60\,\text{s}$)** | **Simulation Assumption** | Standard enterprise IPMI / BIOS / hypervisor boot duration. |
| **Standby Power ($9.5\,\text{W}$)** | **Simulation Assumption** | ACPI S3 (Suspend-to-RAM) power draw based on enterprise server specs. |

---

## 4. Execution & Demonstration

### Run the Automated Test Suite
```powershell
.\.venv\Scripts\pytest -v
```

### Run the Simulation Demonstration Script
```powershell
.\.venv\Scripts\python.exe scripts/run_simulation_demo.py
```

### Outputs Generated in Workspace:
- `reports/simulation_demo/simulation_demo_metrics.parquet`: Step-by-step telemetry DataFrame (Power, Energy kWh, Active/Standby counts, SLA violations).
- `reports/simulation_demo/simulation_demo_summary.json`: Summary KPIs and power profile metadata.
