# Migration Plan: Unified AI-Based Server Consolidation System

## 1. Objective
Transform the Phase 1 multi-tab analytics dashboard (`Overview`, `Forecasting`, `Energy`, `Optimization`, `Simulation`, `Datasets`) into a single unified interactive application dedicated to one operational objective:

> **Predict the minimum number of physical servers required to handle an incoming VM workload, consolidate the VMs onto those servers, and switch unnecessary empty physical servers OFF (`0.0 W`) to minimize energy consumption.**

Single unified workflow:
`INPUT -> AI PREDICTION -> SERVER CONSOLIDATION -> ENERGY CALCULATION -> RESULTS`

---

## 2. Phase 1 Project Audit & Reused Components

### 2.1 Preserved Research & Data Assets
- **Trained Forecasting Artifacts (`artifacts/models/`):** Reuses `xgboost_h{1,3,6}.joblib` (`XGBoostForecaster`) and `quantilexgboost_h{1,3,6}.joblib` (`QuantileXGBoostForecaster` producing `P10`, `P50`, and `P90` predictions).
- **Feature Engineering (`ml/preprocessing/azure_2019_features.py`):** Reuses `extract_azure_2019_features` computing the 19 `DEFAULT_FEATURE_COLS` (`min_cpu`, `max_cpu`, `avg_cpu`, cyclical time features `hour_sin`/`hour_cos`, `avg_cpu_lag_{1,2,3}`, and rolling `6`-step `lag_1` statistics).
- **Dataset Loaders (`ml/data/`):**
  - `specpower_loader.py` (`load_all_specpower_profiles`, `ServerPowerProfile`): Loads 1,159 empirical SPECpower profiles including the default Dell Inc. PowerEdge R640 (`56` cores, `55.0 W` idle, `469.0 W` peak at `100%` load).
  - `azure_2019_loader.py` (`stream_cpu_readings`): Streams Azure 2019 `.csv.gz` partitions in bounded chunks (`chunk_size`, `max_chunks`).
  - `azure_2020_loader.py` (`stream_vm_records`): Optionally samples Azure 2020 VM vCPU/RAM shapes from SQLite without joining Azure 2019 and Azure 2020 IDs.
- **Simulation & Energy Models (`simulation/`):**
  - `HostServer`, `DataCenterCluster`, `VirtualMachine`, `DataCenterSimulator`.
  - `HostPowerState.OFF` consumes `0.0 W` (`calculate_host_power`).
- **Historical Reports & Research Documentation (`reports/`, `documentation/`):** Completely preserved in place; Phase 1 `api/v1/dashboard` routes remain available for backward-compatible test validation and an optional secondary *Research Archives* modal.

### 2.2 Simulation & Execution Safety Defects Fixed
1. **Explicit `ACTIVE <-> OFF` Transition Penalties (`simulation/energy/power_models.py`):**
   Added explicit latency and energy penalties in `calculate_state_transition_penalty` for `ACTIVE -> OFF` (`5s * p_idle`) and `OFF -> ACTIVE` (`60s * p_max`).
2. **State Transition Guard & Counting (`simulation/core.py`):**
   Updated `DataCenterSimulator.transition_host` to raise `HostStateTransitionError` if switching `OFF` a non-empty host, and count every actual state change even when energy cost is `0.0`.
3. **Controlled CPU Overcommitment Ratio (`simulation/models/host.py`):**
   Added optional `cpu_overcommit_ratio: float = 1.0` to `HostServer` while always preventing any single VM from exceeding physical `cpu_capacity` or `memory_capacity`.
4. **Safe Plan Ordering (`optimization/algorithms/base.py`):**
   Updated `BaseOptimizer.apply_plan` to run `ACTIVE` wake-ups before migrations, execute migrations, and apply `STANDBY`/`OFF` shutdowns only on hosts with zero remaining VMs.

---

## 3. Unified Consolidation Architecture

### 3.1 Consolidation Engine (`optimization/consolidation_engine.py`)
Implements `ConsolidationEngine` supporting two workload modes:
- **Historical Azure 2019 Data Mode:** Streams a bounded chunk of a selected Azure 2019 CPU partition via `stream_cpu_readings`, builds causal time-series features via `extract_azure_2019_features`, and executes trained `XGBoostForecaster` and `QuantileXGBoostForecaster` models for horizon `h1`, `h3`, or `h6`.
- **Manual Workload Input Mode:** Validates whether each VM provides `>= 7` consecutive historical readings with valid lag/rolling features:
  - When `>= 7` real readings are provided, executes the trained ML models on the causal feature vectors without fabricating missing values.
  - When fewer than `7` historical readings are provided (e.g., current snapshot inputs), explicitly reports which lag/rolling features cannot be derived and executes deterministic workload projection using the supplied utilization inputs and `P90` safety margin multiplier.

For both modes, `ConsolidationEngine` executes two fair `DataCenterSimulator` runs starting from identical initial VM placements:
1. **Baseline Run:** Keeps provisioned servers `ACTIVE` without consolidation.
2. **AI-Optimized Consolidation Run:** Packs VMs via Best-Fit Decreasing with incremental SPECpower energy cost across every time step, enforcing:
   - Single-VM fit (`vm.requested_cpu <= server_cores`, `vm.requested_memory <= server_ram`),
   - Max CPU (`<= max_cpu_utilization`) and strict physical RAM ceilings (`<= max_memory_utilization`),
   - `P90` safety bound on CPU demand,
   - Migration controls (`allow_migration`, `max_migrations_per_step`),
   - Automatic wake-up of `OFF` hosts on workload spikes,
   - Automatic transition of empty unused servers to `HostPowerState.OFF` (`0.0 W`),
   - Post-step invariant assertions guaranteeing zero lost VMs and zero VMs hosted on `OFF`/`STANDBY` servers.

### 3.2 Backend API (`backend/app/api/v1/consolidation.py`)
- `GET /api/v1/consolidation/metadata`: Curated SPECpower profiles, available Azure 2019 partitions, and ML artifact readiness.
- `GET /api/v1/consolidation/azure-preview`: Bounded chunked preview of Azure 2019 VM series and optional Azure 2020 shape presets.
- `POST /api/v1/consolidation/run`: Runs end-to-end consolidation and returns KPIs, ON/OFF server topology, VM placement table, forecasted vs baseline time series, energy comparison breakdown, and diagnostic mode metadata.

### 3.3 Unified Frontend SPA (`frontend/src/`)
Removes the 6 primary navigation tabs and opens directly into the single unified `INPUT -> AI PREDICTION -> SERVER CONSOLIDATION -> ENERGY CALCULATION -> RESULTS` workspace, featuring:
- Interactive Infrastructure, Workload (`Manual` or `Historical Azure`), and Optimization Constraints form,
- Single `RUN OPTIMIZATION` trigger,
- Live Server Consolidation Grid showing `ACTIVE` vs `OFF (0 W)` hosts, per-host CPU/RAM bars, and hosted VMs,
- Predicted CPU Workload chart (`P10–P90` band + `P50` / `XGBoost`), Baseline vs Optimized power/energy charts, and full VM allocation table.
