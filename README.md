# AI-Based Energy-Efficient Data Center Management

## Phase 1 Research Focus
**Uncertainty-Aware, Anomaly-Informed Multi-Objective Optimization for Energy-Efficient Data Centers**

This repository provides a modular, reproducible simulation and benchmarking framework comparing traditional resource allocation approaches (Static, First-Fit Decreasing, Best-Fit Decreasing, and Threshold-Based Consolidation) against an initial proposed uncertainty-buffered allocation method.

---

## 1. Project Directory Structure

```text
├── backend/                  # Application backend and API services
│   └── app/
│       ├── api/              # RESTful API route definitions and WebSocket endpoints
│       ├── core/             # Central configuration, structured logging, custom exceptions
│       ├── schemas/          # Pydantic schemas for request/response serialization
│       └── services/         # Application service orchestration
├── configs/                  # Centralized configuration profiles (base.yaml)
├── documentation/            # Research notes, mathematical specifications, API contracts
├── frontend/                 # Modular client interface directory (reserved for Phase 1 UI)
├── logs/                     # Application and simulation run logs (auto-rotated)
├── ml/                       # Machine learning components
│   ├── data/                 # Streaming data access and chunked batch iterators
│   ├── evaluation/           # Probabilistic scoring metrics (Pinball loss, PICP, MPIW)
│   ├── forecasting/          # Quantile workload prediction and anomaly detection
│   └── preprocessing/        # Leakage-free temporal rolling windows and normalization
├── optimization/             # VM placement algorithms and comparative benchmarks
│   ├── algorithms/           # Baseline allocators (FFD, BFD, Threshold) & proposed methods
│   └── metrics/              # Objective metrics: Total Energy (kWh), SLAV, Migrations
├── reports/                  # Generated benchmark summaries, validation tables, charts
├── simulation/               # Discrete-event data center simulation engine
│   ├── allocation/           # Resource placement executors and capacity invariant guards
│   ├── energy/               # SPECpower-calibrated server power & state transition models
│   ├── models/               # Physical host, cluster, and virtual machine state models
│   └── workloads/            # Workload trace replay and synthetic generators
├── tests/                    # Automated testing suite
│   ├── unit/                 # Mathematical and isolated component unit tests
│   └── integration/          # Dataset accessibility, invariant, and API integration tests
├── .env.example              # Template for local environment variables
├── .gitignore                # Git ignore configuration
├── pyproject.toml            # Build, test (pytest), and linting (ruff) configurations
├── README.md                 # Setup and execution guide
└── requirements.txt          # Pinned Phase 1 Python dependencies
```

---

## 2. Configuration System

- **`configs/base.yaml`**: The primary configuration file defining simulation step duration (300 seconds), default cluster size, SPECpower baseline server characteristics (Dell PowerEdge R640: $P_{idle}=80.5\,\text{W}$, $P_{max}=220.0\,\text{W}$), transition latencies, and file paths.
- **`.env`**: Local environment overrides. Set `DATASET_DIR` to the path of your raw datasets (default: `D:\Main el datasets`).
- **Read-Only Dataset Rule**: Raw dataset files are never opened in write mode, never modified, and never committed to version control.

---

## 3. Environment Setup & Execution

### Prerequisites
- Python 3.13 (or 3.11/3.12)
- Windows PowerShell or standard terminal

### Virtual Environment Activation
The project utilizes an isolated `.venv` virtual environment in the workspace root:

```powershell
# Activate on Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

### Dependency Installation
Dependencies are pinned in `requirements.txt`:
```powershell
pip install -r requirements.txt
```

### Running the API Server
Start the FastAPI development server:
```powershell
.\.venv\Scripts\uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```
Interactive OpenAPI documentation is available at: `http://127.0.0.1:8000/docs`

---

## 4. Testing & Quality Assurance

### Run the Complete Test Suite
```powershell
.\.venv\Scripts\pytest -v
```

### Run Unit Tests Only
```powershell
.\.venv\Scripts\pytest -m unit -v
```

### Run Integration Tests (Dataset & API Verification)
```powershell
.\.venv\Scripts\pytest -m integration -v
```

### Run Code Formatting & Linting Checks
```powershell
.\.venv\Scripts\ruff check .
.\.venv\Scripts\ruff format --check .
```

---

## 5. Research Dashboard & System Integration (Module 6)

The project includes an interactive research dashboard built with React 18, TypeScript, and Vite, tightly integrated with the FastAPI backend.

### Launching the Dashboard (Single-Server Integrated Mode)
When the frontend is built (`frontend/dist`), FastAPI serves the web application directly at the root URL:

```powershell
.\.venv\Scripts\uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```
Navigate to:
- **Interactive Research Dashboard**: [http://127.0.0.1:8000](http://127.0.0.1:8000)
- **FastAPI OpenAPI Documentation**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **ReDoc Interactive Reference**: [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)

### Frontend Development Mode (Hot-Reload)
```powershell
cd frontend
npm install
npm run dev
```
Navigate to: [http://localhost:3000](http://localhost:3000) (Proxies `/api` requests to port 8000).

### Dashboard Views
1. **Executive Overview**: High-level KPIs, audited 50.02% energy reduction vs static baseline, peak active hosts, and hardware profile.
2. **Workload Forecasting Engine**: Multi-horizon forecast view (5m, 15m, 30m), empirical $P_{10}/P_{50}/P_{90}$ uncertainty bands, Actual vs Predicted chart, and error metrics table.
3. **SPECpower Server Energy Analysis**: Measured power load curve for Dell PowerEdge R640, ssj_ops/W efficiency curve (peak at 70%), energy state breakdowns, and power timeline.
4. **Optimization Benchmarks**: Audited 5-algorithm comparative table, Pareto trade-off scatter plot, and architectural findings on predictive safety buffers.
5. **Virtual Data Center Simulation**: 20-host cluster topology grid, CPU/RAM utilization gauges, interactive host inspector, and real-time event log.
6. **Datasets & Integrity**: Track A (Azure 2020), Track B (Azure 2019), and Track C (SPECpower) metadata, track separation guarantees, and simulation disclaimers.

For detailed architecture and API schema specifications, see [documentation/dashboard_guide.md](documentation/dashboard_guide.md).
