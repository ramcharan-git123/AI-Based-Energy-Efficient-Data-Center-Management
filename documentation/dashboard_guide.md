# Module 6: Dashboard & System Integration Guide

## 1. Executive Summary

Phase 1 – Module 6 provides the interactive research dashboard and unified RESTful API layer for the **AI-Based Energy-Efficient Data Center Management** platform. The dashboard synthesizes the outputs of:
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
    "phase": "Phase 1 Foundation",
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

---

## 4. Frontend Interactive Views

The frontend provides 6 interactive views accessible via top navigation tabs:

| View Name | Primary Visualizations & Controls | Key Insights Provided |
| :--- | :--- | :--- |
| **1. Executive Overview** | 6 KPI Metric Cards, Comparative Energy Bar Chart, Hardware Spec Panel | High-level confirmation of the audited 50.02% energy reduction without SLA violations. |
| **2. Workload Forecasting** | Lead-time Horizon Selector (5m, 15m, 30m), Composed Actual vs Predicted Chart with shaded $P_{10}-P_{90}$ area, Model Comparison Table, Uncertainty Calibration Card | Shows XGBoost outperforming baselines and demonstrates empirical 79.54% interval coverage (PICP). |
| **3. SPECpower Energy** | SPECpower Load vs Watts Line Chart, ssj_ops/Watt Area Chart, Energy Component Stacked Bar Chart, Cluster Power Timeline Chart | Visualizes 55W active idle, 9.5W standby, and peak efficiency at 70% load (13,433.72 ssj_ops/W). |
| **4. Optimization Benchmarks** | Comprehensive Multi-Metric Side-by-Side Table, Pareto Scatter Chart (Energy vs Migrations vs Hosts), Scientific Audit Analysis Box | Details why Threshold Consolidation is more aggressive (79.52% reduction on 2.6 hosts) but fragile, while Proposed balances energy (50.02% reduction on 7.0 hosts) with proactive SLA headroom. |
| **5. Virtual Data Center** | Host State Filter Buttons (All, Active, Standby), Cluster Status Bar, 20-Host Topology Grid with CPU/RAM progress bars, Host Inspector Card, Recent Event History Log | Enables clicking any host to inspect real-time VM placements, instant power draw, and migration logs. |
| **6. Datasets & Integrity** | 3 Dataset Track Cards, Strict Dataset Separation Architecture Box, Simulation vs Physical Telemetry Notice | Confirms independent validation tracks, zero cross-dataset ID joins, and scientific integrity. |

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
   *Expected: 96 passed in ~6 seconds across all modules.*

3. **Frontend TypeScript & Vite Build Check**:
   ```powershell
   cd frontend
   npm run build
   ```
   *Expected: `tsc` and `vite build` complete with 0 errors and output clean bundle in `dist/`.*
