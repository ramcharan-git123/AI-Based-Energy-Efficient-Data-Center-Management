# Software and System Architecture Specification

**Project:** AI-Based Energy-Efficient Data Center Management  
**Focus Area:** Uncertainty-Aware, Anomaly-Informed Multi-Objective Optimization for Energy-Efficient Cloud Infrastructure  
**Document Purpose:** In-depth blueprint of software components, interfaces, data pipelines, and architectural invariants.

---

## 1. System Architecture Blueprint

The platform is engineered as a modular, layered system adhering to clean architecture principles:

```
┌────────────────────────────────────────────────────────────────────────┐
│                   Layer 7: Interactive Research UI                     │
│          (React 18, TypeScript, Vite, TailwindCSS, Chart.js)          │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ HTTP / JSON API
┌───────────────────────────────────▼────────────────────────────────────┐
│                    Layer 6: Application Backend                        │
│             (FastAPI, Pydantic v2, CORS, Structured Logging)           │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ In-Process Orchestration
┌───────────────────────────────────▼────────────────────────────────────┐
│              Layer 5: Multi-Objective Optimization Engine              │
│       (Predictive Optimizer, FFD, BFD, Threshold, Benchmark Harness)   │
└───────────────────┬────────────────────────────────┬───────────────────┘
                    │ Allocation Directives          │ Workload Forecasts
┌───────────────────▼──────────────┐  ┌──────────────▼───────────────────┐
│ Layer 4: Discrete Simulation     │  │ Layer 3: Probabilistic Forecast  │
│ - Virtual Cluster (20 Hosts)     │  │ - QuantileXGBoost (P10, P50, P90)│
│ - Physical Host State Machines   │  │ - Multi-Horizon Models (h=1,3,6) │
│ - SPECpower Calibration Math     │  │ - Pinball & Calibration Scoring  │
└───────────────────┬──────────────┘  └──────────────┬───────────────────┘
                    │                                │ Clean Features
                    │                 ┌──────────────▼───────────────────┐
                    │                 │ Layer 2: Feature Engineering     │
                    │                 │ - Autoregressive Lags & Rolling  │
                    │                 │ - Cyclical Encodings (sin/cos)   │
                    │                 └──────────────┬───────────────────┘
                    │                                │ Validated Records
┌───────────────────▼────────────────────────────────▼───────────────────┐
│                    Layer 1: Data Ingestion & Storage                   │
│   - Track A: Azure 2020 SQLite (packing_trace_zone_a_v1.sqlite)        │
│   - Track B: Azure 2019 CSV.GZ (trace_data_vm_cpu_readings)           │
│   - Track C: SPECpower CSV (1,159 empirical server benchmark profiles) │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Layer-by-Layer Architectural Breakdown

### Layer 1: Data Ingestion & Storage (`ml/data/`)
- **Module Purpose:** Provides streaming, read-only, chunked access to external cloud telemetry without modifying raw source files.
- **Components:**
  - `Azure2019Loader`: Parses compressed CSV traces, extracts continuous 5-minute CPU readings, and handles missing observations defensively.
  - `Azure2020Loader`: Connects to SQLite databases via read-only URIs (`file:...mode=ro`), reading VM allocation and lifetime tables.
  - `SPECpowerLoader`: Ingests and cleans 1,159 server benchmark records, standardizing power consumption across 0% to 100% target loads.
- **Architectural Guard:** The three tracks remain logically and physically decoupled. Raw files in `D:\Main el datasets` are strictly read-only.

### Layer 2: Feature Engineering & Preprocessing (`ml/preprocessing/`)
- **Module Purpose:** Computes temporal transformations while guaranteeing zero future-data leakage.
- **Key Pipeline Steps:**
  - Chronological dataset partitioning (70% train, 15% validation, 15% test).
  - Lag generation ($t-1, t-2, t-3$).
  - Rolling-window aggregation ($\min, \max, \mu, \sigma$ over 15m and 30m windows).
  - Parquet serialization for high-performance vectorized loading.

### Layer 3: AI Workload Forecasting Engine (`ml/forecasting/`)
- **Module Purpose:** Generates point estimates and non-crossing quantile envelopes ($P_{10}, P_{50}, P_{90}$) across multiple horizons ($h=1, 3, 6$).
- **Key Classes:**
  - `PersistenceForecaster`: Baseline repeating last known observations.
  - `RidgeLinearForecaster`: Linear regression baseline with $L_2$ regularization.
  - `XGBoostForecaster`: Standard gradient-boosted point regressor.
  - `QuantileXGBoostForecaster`: Tri-quantile model trained with asymmetric pinball loss.
  - `ForecastingEvaluator`: Evaluates MAE, RMSE, $R^2$, sMAPE, Pinball Loss, PICP, and MPIW.

### Layer 4: Virtual Data Center Simulation Engine (`simulation/`)
- **Module Purpose:** Provides a discrete-event execution environment modeling cloud data center dynamics.
- **Core Entities:**
  - `VirtualMachine`: Encapsulates unique VM identifiers, CPU requirements, and memory allocations.
  - `HostServer`: Maintains CPU/RAM capacity bounds, current utilization, and power states (`ACTIVE`, `STANDBY`, `TRANSITIONING`, `OFF`).
  - `DataCenterCluster`: Manages topology collections and aggregate capacity accounting.
  - `DataCenterSimulator`: Advances cluster state in 300-second discrete steps, tracking energy, migration costs, and transition penalties.
  - `SPECpowerModel`: Implements piecewise-linear power interpolation using empirical Dell PowerEdge R640 benchmark points.

### Layer 5: Multi-Objective Optimization Engine (`optimization/`)
- **Module Purpose:** Formulates and executes candidate placement decisions balancing energy, SLA risk, and operational churn.
- **Algorithms Implemented:**
  - `StaticAllocation`: Invariant baseline maintaining initial VM placements.
  - `FirstFitDecreasing`: Classical bin-packing heuristic re-sorted at each interval.
  - `BestFitDecreasing`: Tightest residual capacity heuristic.
  - `ThresholdBasedConsolidation`: Reactive heuristic with lower and upper thresholds ($0.20, 0.80$).
  - `PredictiveEnergyAwareOptimizer`: Proposed multi-objective method integrating $P_{50}$ expected load, $P_{90}$ safety headroom bounds, anti-thrashing cost gates, and proactive host wakeup.
  - `OptimizationBenchmarkHarness`: Automated execution engine ensuring identical initial states, workloads, and metrics across all evaluated algorithms.

### Layer 6: Application Backend (`backend/app/`)
- **Module Purpose:** Exposes RESTful API endpoints for system control, metric retrieval, and dashboard integration.
- **Endpoints:**
  - `/api/v1/dashboard/overview`: High-level KPIs and summary metrics.
  - `/api/v1/dashboard/forecasting`: Multi-horizon forecasts and uncertainty envelopes.
  - `/api/v1/dashboard/specpower`: SPECpower benchmark curves and efficiency profiles.
  - `/api/v1/dashboard/optimization`: Audited 5-algorithm benchmark comparison data.
  - `/api/v1/dashboard/simulation`: Live cluster topology grid and host inspector telemetry.
  - `/api/v1/dashboard/datasets`: Track metadata and data integrity assurances.

### Layer 7: Interactive Research Dashboard (`frontend/`)
- **Module Purpose:** Production-grade web interface for researchers and operators.
- **Tech Stack:** React 18, TypeScript, Vite, TailwindCSS, Chart.js / Recharts, Lucide-react.
- **Deployment:** Compiled static assets (`frontend/dist`) are served directly by FastAPI at the root URL (`http://127.0.0.1:8000/`), enabling unified, single-port execution.

---

## 3. Key Design Patterns & Engineering Invariants

1. **Defensive Immutability:** When initializing the benchmark harness, the simulator clones virtual machine templates and host definitions, ensuring that algorithm executions do not mutate the base workload or cluster state.
2. **Deterministic Reproducibility:** Every benchmark and multi-seed suite accepts explicit random seed seeds ($42, 101, \dots$), guaranteeing bitwise reproducible results across repeat runs.
3. **Fail-Fast Invariant Guards:** Simulation methods strictly validate capacity constraints; any attempt to oversubscribe host memory or CPU raises custom exceptions (`CapacityViolationError`), ensuring no invalid placement goes undetected.
4. **Zero-Metric Fallback Guarantee:** Backend API services serve metrics directly from validated JSON artifacts and runtime simulations; fallback placeholders or synthetic approximations are strictly prohibited.
