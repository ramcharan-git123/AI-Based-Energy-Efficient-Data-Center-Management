# AI-Based Energy-Efficient Data Center Management

[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com/)
[![React 18](https://img.shields.io/badge/React-18.3-61DAFB.svg)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.6-3178C6.svg)](https://www.typescriptlang.org/)
[![Vite](https://img.shields.io/badge/Vite-6.0-646CFF.svg)](https://vitejs.dev/)
[![Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://docs.astral.sh/ruff/)
[![Tests Passing](https://img.shields.io/badge/tests-113%2F113%20passing-brightgreen.svg)](tests/)

> **Operational System Objective:**  
> **AI-Based Physical Server Consolidation & Energy Optimization**  
> Predict the minimum number of physical servers required to handle an incoming VM workload using calibrated probabilistic ML models ($P_{10}, P_{50}, P_{90}$), pack virtual machines onto active servers under CPU/RAM/SLA limits, and switch unneeded empty hosts **OFF (`0.0 W`)** along empirical SPECpower_ssj2008 curves.  
>
> **Unified User Workflow:** `INPUT → AI PREDICTION → SERVER CONSOLIDATION → ENERGY CALCULATION → RESULTS`

---

> [!IMPORTANT]
> **Scientific Modeling & Simulation Disclaimer**  
> All electrical energy consumption figures and savings percentages reported in this repository represent **simulated estimates** calculated by combining real Microsoft Azure 2019 virtual machine telemetry traces with empirically certified SPECpower_ssj2008 server power benchmark curves (Dell Inc. PowerEdge R640). They do not represent direct physical wattmeter measurements from an operational cloud facility. Azure 2019 and Azure 2020 datasets remain strictly segregated as independent experimental tracks.

---

## 1. Key Scientific Findings & Benchmarks

| Metric / Dimension | Static Baseline | First Fit Decreasing (FFD) | Best Fit Decreasing (BFD) | Threshold-Based Consolidation | Predictive Energy-Aware Optimizer (Proposed) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Nominal Energy (kWh)** | 5.3746 | 4.4267 | 4.4267 | 1.1009 | **2.6860** |
| **Nominal Energy Savings (%)** | Baseline (0.0%) | +17.64% | +17.64% | +79.52% | **+50.02%** |
| **Multi-Seed Energy (5 Seeds)** | $5.24 \pm 0.23\text{ kWh}$ | $4.42 \pm 0.17\text{ kWh}$ | $4.42 \pm 0.17\text{ kWh}$ | $1.05 \pm 0.45\text{ kWh}$ | **$2.91 \pm 0.56\text{ kWh}$** |
| **Multi-Seed Savings (%)** | 0.00% | $+15.56\% \pm 1.14\%$ | $+15.56\% \pm 1.14\%$ | $+80.17\% \pm 7.50\%$ | **$+44.77\% \pm 8.26\%$** |
| **Mean Active Hosts** | 20.00 | 14.97 | 14.97 | 2.60 | **7.00** (~35% cluster footprint) |
| **VM Migrations (Multi-Seed)** | 0.0 | $156.6 \pm 20.3$ | $156.6 \pm 20.3$ | $11.6 \pm 0.5$ | **$18.2 \pm 3.0$** (**88.4% reduction**) |
| **SLA Headroom Violations** | 0 | 0 | 0 | High Risk under bursts | **0 ($P_{90} \le 0.85$ headroom enforced)** |
| **Decision Latency (40H / 100V)**| 0.0001 ms | 0.4284 ms | 0.9575 ms | 0.0381 ms | **0.1455 ms** (Sub-millisecond) |

### Why Threshold Consolidation Saves More Raw Energy but Increases Operational Risk
- **Aggressive Under-Provisioning:** Threshold consolidation packs 50 virtual machines onto an average of only **1.87 to 2.60 physical hosts**, running them near 90–95% capacity. In low-volatility traces, this yields maximum power-down savings (+80.17%). However, running servers at saturation leaves near-zero headroom for sudden bursts, precipitating emergency migrations, CPU throttling, and SLA penalties.
- **Proactive Headroom Preservation:** Our proposed optimizer enforces the probabilistic safety constraint $\sum P_{90} \le 0.85 \cdot C_{\text{host}}$. It explicitly reserves a 15% safety buffer against 90th-percentile workload bursts, maintaining **7.00 to 7.78 active physical hosts**.
- **Migration Damping:** While traditional FFD/BFD heuristics incur an average of **156.6 migrations** due to memoryless re-sorting churn, our anti-thrashing cost gate reduces migrations to **18.2** (an **88.4% reduction in churn**).

---

## 2. Project Directory Structure

```text
├── backend/                  # RESTful API service orchestration
│   └── app/
│       ├── api/v1/           # Consolidation (/api/v1/consolidation/*) & archive routes
│       ├── core/             # Central configuration, structured logging, CORS
│       ├── schemas/          # Pydantic v2 request/response schemas
│       └── services/         # ConsolidationEngine & archive service layer
├── configs/                  # Centralized configuration profiles (base.yaml)
├── documentation/            # Migration plan, research papers, and technical specifications
│   ├── consolidation_migration_plan.md # Unified server consolidation architecture & audit
│   ├── research_paper.md     # Full academic research paper (23 sections)
│   ├── methodology.md        # Mathematical formulation & optimization equations
│   ├── experimental_results.md # Comprehensive cross-module results & comparisons
│   ├── limitations_and_future_work.md # Scientific threats to validity & Phase 2 roadmap
│   ├── project_architecture.md # Layered system blueprint & component breakdown
│   ├── dashboard_guide.md    # Interactive UI manual and API contracts
│   ├── forecasting_guide.md  # Probabilistic forecasting & uncertainty calibration
│   ├── optimization_guide.md # Multi-objective optimization & benchmark details
│   └── simulator_guide.md    # Discrete-event simulation engine architecture
├── frontend/                 # Unified Server Consolidation SPA (React 18 + TS + Vite)
│   ├── src/                  # InputConsole, ResultsPanel, Header & API client
│   └── dist/                 # Compiled production assets served directly by FastAPI
├── ml/                       # Machine learning & data engineering components
│   ├── data/                 # Streaming read-only loaders (Azure 2019, Azure 2020, SPECpower)
│   ├── evaluation/           # Scoring metrics (Pinball loss, PICP, MPIW, MAE, RMSE)
│   ├── forecasting/          # Quantile gradient boosting (QuantileXGBoost) & trainers
│   └── preprocessing/        # Leakage-free temporal rolling windows & lag features
├── optimization/             # ConsolidationEngine, VM placement algorithms & benchmark harness
│   ├── algorithms/           # Static, FFD, BFD, Threshold, and Proposed Optimizer
│   ├── consolidation_engine.py # Unified AI-based physical server consolidation orchestrator
│   └── benchmark.py          # Automated evaluation harness for identical initial conditions
├── reports/                  # Generated benchmark summaries, audit reports, and figures
│   ├── experiments/          # Module 8 advanced stress-test results and 300-DPI plots
│   ├── forecasting/          # Multi-horizon forecast evaluation metrics and plots
│   ├── integration/          # Module 7 end-to-end system validation reports
│   └── optimization/         # Module 5 audited benchmark results and Pareto curves
├── scripts/                  # Automated execution scripts
│   └── run_module8_advanced_experiments.py # Comprehensive 6-suite experiment runner
├── simulation/               # Discrete-event virtual data center simulation engine
│   ├── allocation/           # Placement executors & capacity invariant guards
│   ├── energy/               # SPECpower-calibrated server power & state transition models
│   └── models/               # PhysicalHost, DataCenterCluster, and VirtualMachine models
├── tests/                    # Automated test suite (113/113 tests passing)
│   ├── unit/                 # Unit tests for mathematics, simulators, and ML models
│   └── integration/          # Integration tests for datasets, APIs, and workflows
├── pyproject.toml            # Build, test (pytest), and linting (ruff) configuration
├── README.md                 # Primary project overview and quickstart guide
└── requirements.txt          # Pinned Python dependencies
```

---

## 3. Technology Stack

- **Backend & Simulation:** Python 3.13, FastAPI, Pydantic v2, NumPy, Pandas, Scikit-learn, XGBoost, Joblib, SciPy.
- **Frontend & Visualization:** React 18, TypeScript, Vite, TailwindCSS, Chart.js, Recharts, Lucide-react.
- **Testing & Code Quality:** Pytest, Pytest-asyncio, AnyIO, Ruff (Linter & Formatter).
- **Data Engineering:** SQLite3, Parquet (Fastparquet / PyArrow), Gzip, SPECpower CSV.

---

## 4. Setup & Installation

### Prerequisites
- Python 3.13 (or 3.11/3.12)
- Node.js (v18+ or v20+) and npm
- Windows PowerShell, macOS zsh, or Linux bash

### Step 1: Clone and Activate Python Environment
```powershell
# Clone the repository
git clone https://github.com/your-username/AI-Based-Energy-Efficient-Data-Center-Management.git
cd "AI-Based Energy-Efficient Data Center Management"

# Activate the local virtual environment (PowerShell)
.\.venv\Scripts\Activate.ps1

# Or create a new virtual environment if needed:
# python -m venv .venv
# .\.venv\Scripts\Activate.ps1
# pip install -r requirements.txt
```

### Step 2: Build the Frontend Dashboard
```powershell
# Navigate to the frontend directory and build production assets
cd frontend
npm install
npm run build
cd ..
```

---

## 5. Execution Commands

### 1. Launch the Integrated Research Dashboard (Recommended)
FastAPI serves both the RESTful API endpoints and the compiled React SPA from a single port:
```powershell
.\.venv\Scripts\uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```
Navigate to:
- **Interactive Research Dashboard:** [http://127.0.0.1:8000](http://127.0.0.1:8000)
- **FastAPI OpenAPI Interactive Docs:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **ReDoc API Documentation:** [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)

### 2. Run the Full Automated Test Suite
```powershell
.\.venv\Scripts\pytest -v
```

### 3. Run Code Quality & Linting Checks
```powershell
.\.venv\Scripts\ruff check .
```

### 4. Phase 2 Operational Worker Restriction
Phase 2 migration cooldown and SLA provenance ledgers are process-local. Run the
operational API only through the canonical supported Uvicorn startup:

```powershell
.\scripts\run_phase2_single_worker.ps1
```

Gunicorn and external Gunicorn configuration files are not a supported
deployment method for operational migration APIs. Environment variables are
configuration declarations, not proof of actual worker topology. External
supervisors must enforce exactly one application worker.

Operational Phase 2 `/optimize`, `/migrate`, and `/sla` endpoints remain
disabled until the server startup validation completes successfully. The
`/simulate/optimize`, `/simulate/migrate`, and `/simulate/sla` routes remain
independently available and do not activate operational deployment validation.

Runtime deployment validation is stored on each FastAPI application instance.
Repeated startup/shutdown cycles reset that application's operational gate
without affecting another application instance. Simulation migration and
optimization do not update operational migration history, cooldown state, or SLA
provenance.

`PHASE2_CLUSTER_ID` identifies the server-owned single-user cluster context.
It is deployment configuration, not a caller-authenticated tenant identity.
Authentication, durable cluster IDs, shared ledger storage, and distributed
locking are required in a later persistence milestone before multi-tenant or
multi-worker production deployment.

### 4. Execute Module 8 Advanced Experiments Runner
Re-run all 6 scientific experiment suites (Workload Regimes, Horizon Robustness, Cluster Sizing, Weight Sensitivity, $P_{90}$ Headroom, and Multi-Seed Robustness):
```powershell
.\.venv\Scripts\python scripts/run_module8_advanced_experiments.py
```
This regenerates all machine-readable records in `reports/experiments/advanced_experiment_results.json` and all publication-quality figures in `reports/experiments/figures/`.

---

## 6. Unified Server Consolidation Workflow

Opening [http://127.0.0.1:8000](http://127.0.0.1:8000) launches directly into the single unified consolidation pipeline:

1. **Physical Infrastructure & SPECpower Selection:** Configure server count, CPU cores, RAM capacity, and any verified SPECpower hardware profile (defaults to Dell Inc. PowerEdge R640: 56 cores, 55.0 W idle, 469.0 W peak) with optional custom wattage overrides.
2. **Incoming VM Workload (`Manual` or `Historical Azure 2019 Trace`):** Enter custom VMs (vCPU, RAM, current CPU%, optional chronological CPU history) or stream a bounded trace slice from any Azure 2019 partition via `/api/v1/consolidation/azure-preview`.
3. **Zero-Fabrication AI Prediction vs. Deterministic Fallback:** When `>= 7` chronological CPU readings are available, trained `XGBoost` and `QuantileXGBoost` models predict future load ($P_{10}, P_{50}, P_{90}$). For snapshot-only inputs with `< 7` readings, missing lag/rolling features are reported transparently without synthetic fabrication and deterministic evaluation executes instead.
4. **Server Consolidation & OFF-State Energy Savings:** Clicking **`RUN OPTIMIZATION`** packs all VMs onto the minimum required active physical servers under CPU, strict RAM, $P_{90}$ headroom, and migration limits, transitions empty servers to `OFF` (`0.0 W`), and visualizes the ON/OFF server map, predicted CPU trajectory, baseline vs. consolidated power comparison, and VM allocation table. (Phase 1 research benchmarks remain inspectable via the secondary **Research Archives** modal.)

---

## 7. Complete Research Documentation Index

Detailed scientific papers and architectural specifications are available in [`documentation/`](documentation/):
- **Full Academic Research Paper:** [`documentation/research_paper.md`](documentation/research_paper.md) (23 sections, complete bibliography)
- **Technical Methodology:** [`documentation/methodology.md`](documentation/methodology.md) (Mathematical derivations & optimization equations)
- **Comprehensive Experimental Results:** [`documentation/experimental_results.md`](documentation/experimental_results.md) (Full cross-module analysis)
- **Limitations & Future Scope:** [`documentation/limitations_and_future_work.md`](documentation/limitations_and_future_work.md) (Threats to validity & Phase 2 roadmap)
- **Software Architecture Blueprint:** [`documentation/project_architecture.md`](documentation/project_architecture.md) (Component interfaces & design patterns)
- **Interactive Dashboard Manual:** [`documentation/dashboard_guide.md`](documentation/dashboard_guide.md) (UI views & API schemas)
- **Forecasting Engine Guide:** [`documentation/forecasting_guide.md`](documentation/forecasting_guide.md) (Quantile models & uncertainty calibration)
- **Optimization Engine Guide:** [`documentation/optimization_guide.md`](documentation/optimization_guide.md) (Multi-objective placement & anti-thrashing)
- **Simulation Engine Guide:** [`documentation/simulator_guide.md`](documentation/simulator_guide.md) (Discrete-event state machine & power modeling)
