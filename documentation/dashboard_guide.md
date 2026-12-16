# Module 6: Dashboard & System Integration Guide

## 1. Executive Summary

The interactive research dashboard and unified RESTful API layer for the **AI-Based Energy-Efficient Data Center Management** platform synthesizes the outputs of:
- **Module 1 & 2**: Azure 2019/2020 and SPECpower empirical datasets.
- **Module 3**: Virtual Data Center Simulation Engine (20 hosts, 50 VMs, Dell PowerEdge R640 profile).
- **Module 4**: Multi-Horizon Workload Forecasting Engine (Quantile XGBoost $P_{10}/P_{50}/P_{90}$).
- **Module 5 & Audit**: Energy-Aware Multi-Objective Optimization Engine (Static, FFD, BFD, Threshold Consolidation, and Proposed Predictive Optimizer).

The system architecture cleanly decouples the high-performance Python FastAPI backend from a responsive React + TypeScript frontend powered by Vite and Recharts, with automated static build integration enabling single-server deployment.

---

## 2. System Architecture

```mermaid
graph TD
    subgraph Frontend ["React 18 + TypeScript + Vite SPA"]
        UI[Interactive Research Dashboard]
        Tab1[Executive Overview]
        Tab2[Workload Forecasting]
        Tab3[SPECpower Energy]
        Tab4[Optimization Benchmarks]
        Tab5[Virtual Data Center]
        Tab6[Datasets & Integrity]
        UI --> Tab1
        UI --> Tab2
        UI --> Tab3
        UI --> Tab4
        UI --> Tab5
        UI --> Tab6
    end

    subgraph Backend ["FastAPI RESTful Backend"]
        Router["/api/v1/dashboard Router"]
        Service["DashboardService"]
        Schemas["Pydantic v2 Schemas"]
        Static["SPA Static Files Handler"]
        Router --> Service
        Service --> Schemas
    end

    subgraph SourceOfTruth ["Audited Experiment Artifacts & Models"]
        OptRep["reports/optimization/optimization_comparison_summary.json"]
        ForeRep["reports/forecasting/forecasting_evaluation_summary.json"]
        SpecLoad["ml/data/specpower_loader.py (1,159 profiles)"]
        SimEng["simulation/models/cluster.py (Virtual Cluster)"]
    end

    UI -->|HTTP / JSON| Router
    Service --> OptRep
    Service --> ForeRep
    Service --> SpecLoad
    Service --> SimEng
    Static -.->|Serves Built Dist| UI
```

---

## 3. RESTful API Endpoints Reference

All endpoints return validated JSON conforming to strictly typed Pydantic models.

### `GET /`
- **Description**: Serves the pre-compiled React SPA `index.html` from `frontend/dist/`.
- **Status**: `200 OK` (Content-Type: `text/html`).

### `GET /health`
- **Description**: Basic liveness probe.
- **Response**: `{"status": "healthy", "version": "0.1.0"}`

### `GET /api/v1/status`
- **Description**: Environment and dataset availability diagnostics.
- **Response**:
  ```json
  {
    "status": "operational",
    "environment": "development",
    "debug": false,
    "dataset_directory": "D:\\Main el datasets",
    "dataset_dir_accessible": true,
    "simulation_time_step_sec": 300
  }
  ```

### `GET /api/v1/dashboard/summary`
- **Schema**: `DashboardSummaryResponse`
- **Description**: Top-level executive KPIs including baseline vs proposed energy, reduction percentage (+50.02%), mean/peak active host count, SLA violation metrics, total migrations and transitions, and scientific disclaimer.

### `GET /api/v1/dashboard/forecasting`
- **Schema**: `ForecastingResponse`
- **Description**: Multi-horizon evaluations (5m, 15m, 30m), model error metrics (MAE, RMSE, $R^2$, sMAPE), empirical quantile uncertainty diagnostics (PICP coverage, MPIW width, pinball losses), and time-series trace comparing ground truth with $P_{10}/P_{50}/P_{90}$ predictions.

### `GET /api/v1/dashboard/energy`
- **Schema**: `EnergyProfileResponse`
- **Description**: SPECpower benchmark profile for Dell PowerEdge R640, 11-point load vs power curve (0% to 100%), operations/Watt efficiency curve, energy component breakdowns (running, standby, transitions, migrations), and step-by-step timeline power draws.

### `GET /api/v1/dashboard/optimization`
- **Schema**: `OptimizationResponse`
- **Description**: Audited metrics for all 5 comparative algorithms (Static, FFD, BFD, Threshold Consolidation, Proposed Predictive Optimizer), multi-objective weights, timeline metrics, and 2D/3D Pareto trade-off points.

### `GET /api/v1/dashboard/simulation`
- **Schema**: `SimulationStateResponse`
- **Description**: 20-host cluster topology, per-host operating state (ACTIVE, STANDBY), instantaneous CPU/RAM loads, power draws, allocated VM IDs (50 VMs), and recent simulation event logs.

### `GET /api/v1/dashboard/datasets`
- **Schema**: `DatasetMetadataResponse`
- **Description**: Inventories for Track A (Azure 2020 SQLite), Track B (Azure 2019 CSV.GZ), and Track C (SPECpower), track isolation documentation, and simulation disclaimers.

### `POST /api/v1/comparison/run`
- **Schema**: `ComparisonRunRequest` → `ComparisonRunResponse`
- **Description**: Runs the Existing Implementation and Proposed AI Implementation from one input scenario. The coordinator freezes the prepared workload, initial VM placement, power profile, optimizer request, and evaluation parameters before either simulation runs. Response metrics include each method's modeled energy, utilization, host overloads, migrations, and execution time, plus a signed energy difference.
- **Limitations**: The proposed method requires a matching supported SPECpower profile, 300-second workload intervals, and a CPU overcommit ratio within its supported limit. Unsupported scenarios are reported as partial failures rather than silently substituted. Energy is modeled, not measured.

---

## 4. Frontend Interactive Views

The React application uses one shared workload and host input console:

| View | Current controls and output |
| :--- | :--- |
| **Simulation Setup** | Enter one workload and host configuration, then click **Start Simulation** to run both implementations against the same prepared workload, initial placement, capacities, and evaluation timeline. |
| **Dashboard** | Latest simulation status, scenario fingerprint, workload provenance, and backend readiness. |
| **Energy Analytics** | Side-by-side modeled energy and signed Proposed AI-minus-Existing difference; positive means higher proposed energy and negative means lower proposed energy. |
| **Workload Forecast** | Calibrated predictions and intervals actually returned by the latest comparison. Missing signals are identified as unavailable; no forecasts are fabricated. |
| **Anomaly Detection** | Detector output from the latest comparison, with scores explicitly identified as non-probability values. |
| **Server Optimization** | Proposed AI Implementation results from the latest simulation. |
| **Migration & SLA** | Reported migration and overload metrics only; this view does not issue operational migration or independent SLA requests. |
| **System Information** | Backend/model readiness and simulation provenance. |
| **Experiment History** | Read-only research archive. |

Generated VM histories are editable example inputs, not live telemetry. Azure trace samples remain identified as historical workload data, not measured energy. All comparison runs are simulations; the dashboard does not perform physical server operations or claim universal superiority. Backend connection status is derived from the actual status endpoint.

---

## 5. Development & Launch Instructions

### Option A: Integrated Single-Server Launch (Recommended)
FastAPI automatically serves the compiled frontend assets from `frontend/dist/`.

1. Ensure the virtual environment is activated:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. Start the Uvicorn web server:
   ```powershell
   uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
   ```
3. Open your browser:
   - Research Dashboard: `http://127.0.0.1:8000`
   - Interactive Swagger API Docs: `http://127.0.0.1:8000/docs`
   - ReDoc Documentation: `http://127.0.0.1:8000/redoc`

### Option B: Dual-Process Hot-Reload Development
1. **Terminal 1 (Backend)**:
   ```powershell
   uvicorn backend.app.main:app --port 8000 --reload
   ```
2. **Terminal 2 (Frontend)**:
   ```powershell
   cd frontend
   npm run dev
   ```
3. Open `http://localhost:3000` (Vite dev server with automatic `/api` proxying to port 8000).

---

## 6. Verification and Testing

To verify the complete integrated system:

1. **Backend Linter & Formatting**:
   ```powershell
   .\.venv\Scripts\ruff.exe check .
   ```
   *Expected: All checks passed! (0 errors)*

2. **Automated Unit & Integration Test Suite**:
   ```powershell
   .\.venv\Scripts\pytest.exe -v
   ```
   *The collected count varies with the repository's test files; use the current pytest output rather than a fixed historical count.*

3. **Frontend TypeScript & Vite Build Check**:
   ```powershell
   cd frontend
   npm run build
   ```
   *Expected: `tsc` and `vite build` complete with 0 errors and output clean bundle in `dist/`.*
