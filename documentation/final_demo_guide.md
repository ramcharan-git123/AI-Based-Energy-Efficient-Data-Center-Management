# Phase 1: Final Demonstration and Faculty Walkthrough Guide

**Project Title:** Uncertainty-Aware, Anomaly-Informed Multi-Objective Optimization for Energy-Efficient Cloud Data Centers  
**Project Workspace:** `D:\AI-Based Energy-Efficient Data Center Management`  
**Target Audience:** Academic Reviewers, Faculty Examination Panel, and Systems Researchers  
**Estimated Demonstration Duration:** 15–20 minutes  

---

## 1. Quickstart Demonstration Environment Setup

Ensure your terminal (PowerShell) is navigated to the project workspace root:

```powershell
Set-Location "D:\AI-Based Energy-Efficient Data Center Management"
```

### Step 1: Activate the Python Virtual Environment
```powershell
.\.venv\Scripts\Activate.ps1
```
*Verification Check:* Terminal prompt prefixes with `(.venv)`. Python version is 3.13.

### Step 2: Start the Integrated Backend & Dashboard Service
```powershell
.\.venv\Scripts\uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```
*Expected Output:*
```
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
INFO:     Started reloader process
INFO:     Started server process
INFO:     Waiting for application startup.
INFO:     Application startup complete.
```

### Step 3: Launch the Web Browser
Open your browser and navigate to:
- **Interactive Research Dashboard:** [http://127.0.0.1:8000](http://127.0.0.1:8000)
- **Interactive OpenAPI Specification:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## 2. Step-by-Step Demonstration Script (15-Minute Panel Presentation)

```mermaid
sequenceDiagram
    autonumber
    actor Presenter
    actor Faculty as Faculty Panel
    participant UI as React 18 Research Dashboard
    participant API as FastAPI Backend (:8000)
    participant Core as Simulation & ML Engines

    Presenter->>UI: 1. Executive Overview (KPIs & Problem Context)
    Presenter->>UI: 2. Workload Forecasting Engine (P10/P50/P90 Envelopes)
    Presenter->>UI: 3. SPECpower Energy Model (Dell R640 Concavity Curve)
    Presenter->>UI: 4. Optimization Benchmarks (5-Algorithm Comparison)
    Presenter->>UI: 5. Virtual Data Center (Live 20-Host Topology Grid)
    Presenter->>UI: 6. Datasets & Integrity (Track Separation & Disclaimers)
    Faculty->>Presenter: Technical Inquiries & Validation Questions
    Presenter->>Core: Live CLI Verification (pytest & benchmarks)
```

---

### Segment 1: Executive Overview (2–3 Minutes)
**Goal:** Establish the research motivation, high-level KPIs, and certified energy savings.

1. **Dashboard Navigation:** Click on **"Executive Overview"** in the sidebar.
2. **Talking Points:**
   - *"Enterprise data centers frequently over-provision compute by 75–85% to ensure safety headroom against workload surges, wasting substantial electrical power in idle states."*
   - Point to the **KPI Cards**:
     - **Nominal Energy Reduction:** **+50.02%** ($2.6860\text{ kWh}$ vs. $5.3746\text{ kWh}$ static baseline).
     - **Multi-Seed Robustness (5 Seeds):** **$44.77\% \pm 8.26\%$ energy savings**.
     - **Migration Churn Reduction:** **18.2 migrations** vs. **156.6 migrations** in traditional bin-packing (**88.4% reduction in churn**).
     - **SLA Headroom Violations:** **0 violations** enforced across all test sets.
   - Point to the **Simulation Disclaimer Banner**:
     - *"All energy metrics represent simulated estimates calculated by pairing real Microsoft Azure 2019 VM CPU traces with empirically certified SPECpower_ssj2008 benchmark curves for the Dell PowerEdge R640."*

---

### Segment 2: AI Workload Forecasting Engine (3–4 Minutes)
**Goal:** Demonstrate how probabilistic machine learning predicts uncertainty envelopes to prevent capacity exhaustion.

1. **Dashboard Navigation:** Click on **"Workload Forecasting"**.
2. **Talking Points:**
   - *"Deterministic point forecasts (mean squared error) cannot communicate risk. If a point forecast predicts 50% CPU, a 40% surge will saturate the server. Our system trains Quantile Gradient Boosted Trees (QuantileXGBoost) optimizing the pinball loss function."*
3. **Interactive Demonstrations:**
   - **Switch Prediction Horizons:** Toggle between **5-minute ($h=1$)**, **15-minute ($h=3$)**, and **30-minute ($h=6$)** tabs.
   - **Explain the Uncertainty Envelope ($P_{10}, P_{50}, P_{90}$):**
     - $P_{50}$ (Dark Green Line): Median expected workload used to evaluate incremental power.
     - $P_{90}$ (Upper Bound Shading): Conservative safety limit used to enforce the 85% headroom invariant.
     - $P_{10}$ (Lower Bound Shading): Baseline lower expectation.
   - Point to the **Calibration Metrics Table**:
     - Empirical Coverage (PICP): **$89.52\%$** ($h=1$) and **$85.77\%$** ($h=3$), exceeding the nominal 80% confidence interval.
     - Sharpness (MPIW): Constrained tightly to **$\approx 10.9\% - 11.7\%$ CPU width**.
     - MAE: **$2.25\%$** ($h=1$) and **$2.97\%$** ($h=3$).

---

### Segment 3: SPECpower Server Energy Analysis (2–3 Minutes)
**Goal:** Explain why linear power models fail and how non-linear concave power curves govern data center efficiency.

1. **Dashboard Navigation:** Click on **"SPECpower Server Energy"**.
2. **Talking Points:**
   - *"Most academic literature assumes an idealized linear power relationship. Real enterprise servers exhibit distinct concave curves."*
3. **Interactive Elements:**
   - **Dell PowerEdge R640 Power Curve:**
     - Idle Active ($0\%$): **$55.4\text{ W}$** (un-consolidated servers waste 55W simply idling).
     - Full Load ($100\%$): **$387.0\text{ W}$**.
     - Standby Sleep State: **$12.0\text{ W}$**.
   - **The Performance-per-Watt Efficiency Curve (ssj_ops/Watt):**
     - Emphasize that server efficiency is not flat: it peaks at **$70\%$ load ($13,433.72\text{ ssj\_ops/W}$)**.
     - Clarify our scientific audit finding: during low-utilization traces, energy savings stem from parking empty servers into standby ($12\text{ W}$) rather than operating in the peak ops/W zone.

---

### Segment 4: Optimization Benchmarks & Comparative Analysis (3–4 Minutes)
**Goal:** Defend our multi-objective Pareto trade-off and explain the contrast with reactive threshold consolidation.

1. **Dashboard Navigation:** Click on **"Optimization Benchmarks"**.
2. **Talking Points:**
   - *"We benchmarked five resource allocation strategies under identical conditions: 20 physical servers, 50 virtual machines, 30 steps (2.5 hours)."*
3. **Walkthrough of Evaluated Algorithms:**
   - **Static Allocation (Baseline 1):** Leaves all 20 servers active ($5.3746\text{ kWh}$). Zero migrations, zero SLA risk, maximum energy waste.
   - **First Fit Decreasing & Best Fit Decreasing (Baselines 2 & 3):** Periodic bin-packing yields only **17.64% savings** ($4.4267\text{ kWh}$) and causes severe migration thrashing (**97 migrations in nominal run, 156.6 in multi-seed**).
   - **Threshold-Based Consolidation (Baseline 4):** Achieves **79.52% nominal savings** ($1.1009\text{ kWh}$) by aggressively packing 50 VMs onto only **2.60 active hosts** (mean 1.87 in multi-seed).
     - *Faculty Clarification:* *"Why does threshold consolidation achieve higher raw energy reduction? Because it runs physical servers at 90–95% saturation. Under sudden bursts or volatile traces, this leaves near-zero buffer, triggering emergency migrations and SLA violations."*
   - **Predictive Energy-Aware Optimizer (Proposed):** Delivers **+50.02% nominal savings** ($2.6860\text{ kWh}$) while explicitly reserving an 85% safety buffer ($\sum P_{90} \le 0.85 \cdot C$). It provisions **7.00 active hosts** and damps migration churn down to **21 migrations** (18.2 multi-seed).

---

### Segment 5: Virtual Data Center Simulation (2–3 Minutes)
**Goal:** Show real-time host states, capacity invariants, and telemetry inspection.

1. **Dashboard Navigation:** Click on **"Virtual Data Center"**.
2. **Interactive Elements:**
   - **Cluster Topology Grid:** 20 physical host cards color-coded by state:
     - Green: `ACTIVE` running guest VMs.
     - Yellow/Amber: `STANDBY` parked low-power state ($12\text{ W}$).
     - Gray: `OFF`.
   - **Host Utilization Gauges:** CPU and RAM percentage bars showing multi-dimensional capacity allocation.
   - **Host Inspector Drawer:** Click on any active host card (e.g., `Host-0001` or `Host-0003`) to inspect:
     - Real-time CPU & RAM allocation ratios.
     - List of hosted Virtual Machine IDs.
     - Instantaneous power draw in Watts.
     - Current state transition history.

---

### Segment 6: Datasets & Scientific Integrity (1–2 Minutes)
**Goal:** Demonstrate empirical rigor, dataset separation, and reproducible research standards.

1. **Dashboard Navigation:** Click on **"Datasets & Integrity"**.
2. **Talking Points:**
   - **Track A:** Microsoft Azure 2020 SQLite VM allocation dataset ($4.53\text{ GB}$, read-only).
   - **Track B:** Microsoft Azure 2019 VM CPU readings ($8,686$ observations across $100$ VMs, read-only).
   - **Track C:** SPECpower_ssj2008 benchmark records ($1,159$ empirical server profiles).
   - **Track Separation Guarantee:** Track A, Track B, and Track C remain completely segregated; records are never joined.

---

## 3. Live Technical Validation for Faculty Panel

If the examination panel requests live verification of the codebase, execute the following commands in a secondary terminal:

### Verification 1: Full Test Suite Execution
```powershell
.\.venv\Scripts\pytest -v
```
*Expected Outcome:* **103 passed, 0 failed** in ~6–8 seconds.

### Verification 2: Linter and Code Quality Audit
```powershell
.\.venv\Scripts\ruff check .
```
*Expected Outcome:* **All checks passed! (0 errors, 0 warnings)**.

### Verification 3: Re-Run Module 8 Advanced Experiments
```powershell
.\.venv\Scripts\python scripts/run_module8_advanced_experiments.py
```
*Expected Outcome:* Executes all 6 experimental suites across workload variations, horizons, cluster scaling, and 5 random seeds in ~12 seconds, generating 6 publication plots in `reports/experiments/figures/`.
