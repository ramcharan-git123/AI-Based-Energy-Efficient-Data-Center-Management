# AI-Based Energy-Efficient Data Center Management

[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com/)
[![React 18](https://img.shields.io/badge/React-18.3-61DAFB.svg)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.6-3178C6.svg)](https://www.typescriptlang.org/)
[![Vite](https://img.shields.io/badge/Vite-6.0-646CFF.svg)](https://vitejs.dev/)
[![Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://docs.astral.sh/ruff/)
[![Backend Tests Collected](https://img.shields.io/badge/backend%20tests-333%20collected-blue.svg)](tests/)

> **Operational System Objective:**  
> **AI-Based Physical Server Consolidation & Energy Optimization**  
> Predict the minimum number of physical servers required to handle an incoming VM workload using calibrated probabilistic ML models ($P_{10}, P_{50}, P_{90}$), pack virtual machines onto active servers under CPU/RAM/SLA limits, and switch unneeded empty hosts **OFF (`0.0 W`)** along empirical SPECpower_ssj2008 curves.  
>
> **Unified User Workflow:** `INPUT → AI PREDICTION → SERVER CONSOLIDATION → ENERGY CALCULATION → RESULTS`

---

> [!IMPORTANT]
> **Scientific Modeling & Simulation Disclaimer**  
> Energy consumption figures and savings percentages are **simulated estimates**, not direct physical data-center wattmeter measurements. Supported Azure 2019 runs combine local VM CPU telemetry and vmtable-derived VM sizing with SPECpower_ssj2008 power curves. Azure 2020 is present locally but is not benchmarkable: duplicate `vmTypeId` values map to different CPU/RAM shapes, and VM rows do not contain the machine join key needed to disambiguate them. No Azure 2020 performance results are reported.

---

## 1. Historical Benchmark Records

The figures below are pre-existing recorded simulation results, not guaranteed
outcomes and not measurements from a physical data center. They were not
re-generated as part of this continuation. Use the experiment workflow below
to obtain results for the current local datasets, configuration, and code.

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

The following interpretation is also based on those historical runs; evaluate
energy, SLA, migration, and runtime metrics together for each new experiment.

### Historical Threshold Consolidation Trade-offs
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
├── tests/                    # Automated Python and frontend test suites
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
- Python 3.13 or newer (the project metadata requires Python >=3.13)
- Node.js 20+ and npm
- Windows PowerShell for the commands below

### Step 1: Create and Activate the Python Environment
```powershell
# Run from the repository root
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Step 2: Build the Frontend Dashboard
```powershell
# Run from the repository root
Push-Location frontend
npm ci
npm run build
Pop-Location
```

---

## 5. Execution Commands

### Start the integrated dashboard

From the repository root, start a single backend worker. FastAPI serves the
production frontend from `frontend/dist` on the same origin:
```powershell
.\scripts\run_phase2_single_worker.ps1
```
The script sets the required single-worker deployment confirmation and starts
Uvicorn on `127.0.0.1:8000`.

Open the dashboard at [http://127.0.0.1:8000](http://127.0.0.1:8000),
the OpenAPI documentation at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs),
or ReDoc at [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc).

For frontend development, leave the backend running in one terminal and run
this from the repository root in another:
```powershell
Push-Location frontend
npm ci
npm run dev -- --host 127.0.0.1
Pop-Location
```
Use the local Vite URL printed in the terminal.

### Tests and lint
```powershell
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\python.exe -m pytest
Push-Location frontend
npm test
npm run build
Pop-Location
```

### Run a benchmark experiment

In the dashboard, choose an available dataset, configure the VM/host workload,
run count and seed, then select **Run Benchmark Experiment**. The default is
five seeded runs. The application compares Static Allocation, FFD, BFD,
Threshold-Based, Original Proposed, optimized Proposed, and Legacy under
isolated simulator state. Each algorithm receives the same workload and
resource constraints within each seed. Results include mean, standard
deviation, minimum and maximum for energy, active hosts, CPU/RAM utilization,
migrations, SLA events, and execution time. Seed-level inputs and outputs are
stored as JSON under
`reports/experiments/history/` (local, git-ignored data). The Benchmark,
AI Insights, Experiment History, Research, and Reports pages read the stored
results; reports are downloadable as JSON. Energy is considered only among
methods meeting the zero-SLA constraint; if none do, the dashboard warns
instead of naming an acceptable energy winner.

The API equivalents are `GET /api/v1/experiments/datasets`,
`POST /api/v1/experiments/run`, `GET /api/v1/experiments/history`,
`GET /api/v1/experiments/{experiment_id}`, and
`GET /api/v1/experiments/{experiment_id}/report`. Published references are
listed separately at `GET /api/v1/experiments/research/baselines`; citation
metadata does not imply that paper results were reproduced.

### Dataset and result limitations

- Azure 2019 uses `azure_2019_3part_dataset.parquet`, a locally processed
  three-partition subset (3 of 195 source partitions; 200 VMs and 134 steps)
  for the preserved historical experiment. Two additional validated cohorts
  use the locally available first 10 of 195 CPU partitions (100 million raw
  rows, 446 five-minute steps): a 300-VM representative cohort and a
  200-VM training-selected high-CPU/bursty cohort. This is still only 37.08
  hours, not the full Azure trace.
- Azure 2020 and Google Borg are not benchmarked: Azure 2020 has an ambiguous
  VM type mapping, and no validated Borg converter is implemented.
- Manual workloads are synthetic scenarios. Where a user-provided CPU history
  ends, the scenario projection holds the last supplied value.
- Proposed AI is forecast-assisted, but its placement and consolidation
  decisions are deterministic heuristics, not a learned policy. Original uses
  a 1.25 migration/transition-energy gate, current Proposed defaults to 2.5
  following validation-only testing on both 10-partition cohorts, and Legacy
  uses the original gate plus a 1.20 fallback uncertainty multiplier (versus
  1.10 for the other variants). The fallback multiplier matters only when
  forecasts are unavailable.

### Historical three-partition optimization snapshot (factor 3.0)

The comparison objective treats zero CPU/RAM SLA events as a hard feasibility
constraint. Among feasible methods, results are compared lexicographically by
mean energy, migrations, host transitions, active hosts, and decision time;
the existing scalarized fitness is retained for compatibility but is not used
to pick a winner. The following earlier study selected a 3.0 migration/transition-cost gate on Azure 2019 validation
steps 88–103 using seeds 42–46; the held-out test used steps 110–127 with a
six-step purge gap. Both used 22 modeled 56-core/192-GB hosts, 150 VMs sampled
per seed from the same 200-VM trace cohort, and 18 five-minute steps. The
input parquet SHA-256 is
`e8b62d230d3a0f519467bc13f88bbf21a22e4b711d216ee16ad5b351386be980`.

| Azure 2019 test method | Energy mean ± SD (kWh) | Range (kWh) | SLA mean | Migrations mean ± SD | Active hosts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Static Allocation | 2.46994 ± 0.03790 | 2.41150–2.51230 | 0 | 0 | 22 |
| FFD | 1.49864 ± 0.03276 | 1.45530–1.53720 | 0 | 188.8 ± 12.56 | 7 |
| BFD | 1.47474 ± 0.03155 | 1.42920–1.51180 | 0 | 139.0 ± 10.95 | 7 |
| Threshold-Based | 1.45910 ± 0.03260 | 1.41160–1.49140 | 0 | 101.8 ± 0.45 | 7 |
| Original Proposed | 1.45312 ± 0.03368 | 1.40050–1.49140 | 0 | 121.4 ± 11.26 | 7 |
| Optimized Proposed | **1.43880 ± 0.02480** | 1.39910–1.46510 | 0 | **101.0 ± 0.00** | 7 |
| Legacy | 1.45312 ± 0.03368 | 1.40050–1.49140 | 0 | 121.4 ± 11.26 | 7 |

On this held-out slice, optimized Proposed used 0.99% less energy and 16.80%
fewer migrations than Original Proposed, with the same zero-SLA result and
active-host mean. It used 1.39% less energy than Threshold-Based, but did not
reduce the mean active-host count versus the other consolidating methods.
Against Original/Legacy, Threshold-Based, BFD, FFD, and Static, test energy was
0.99%, 0.99%, 1.39%, 2.44%, 3.99%, and 41.75% lower, respectively. All seven
methods had zero SLA events. Optimized Proposed used 46.50% fewer migrations
than FFD, 27.34% fewer than BFD, 0.79% fewer than Threshold-Based, and 68.18%
fewer active hosts than Static; it matched the seven-host mean of the other
consolidating methods.

The validation sweep itself measured optimized Proposed at 1.28774 ± 0.02078
kWh (range 1.25490–1.30580), versus 1.30236 ± 0.01869 kWh
(1.28070–1.33080) for Original, with zero SLA events for both. The optimized
variant averaged 101.2 migrations versus 123.0 (17.72% fewer).

| Seeded synthetic method | Energy mean ± SD (kWh) | Range (kWh) | SLA mean | Migrations mean ± SD |
| --- | ---: | ---: | ---: | ---: |
| Static Allocation | 0.42408 ± 0.01083 | 0.41280–0.43590 | 0 | 0.0 ± 0.0 |
| FFD | 0.28292 ± 0.04251 | 0.20780–0.31050 | 0 | 7.8 ± 2.68 |
| BFD | 0.27812 ± 0.04058 | 0.20630–0.30510 | 0 | 6.6 ± 1.34 |
| Threshold-Based | 0.27742 ± 0.04002 | 0.20630–0.30160 | 0 | 6.6 ± 1.34 |
| Original Proposed | 0.27742 ± 0.04002 | 0.20630–0.30160 | 0 | 6.6 ± 1.34 |
| Optimized Proposed | 0.27742 ± 0.04002 | 0.20630–0.30160 | 0 | 6.6 ± 1.34 |
| Legacy | 0.27742 ± 0.04002 | 0.20630–0.30160 | 0 | 6.6 ± 1.34 |

Thus optimized Proposed tied Original, Legacy, and Threshold-Based on that
seeded synthetic workload; it did not win every experiment. Prediction
accuracy on the Azure test slice was P50 MAE 1.69774 ± 0.08822 CPU percentage
points and empirical P90 coverage 95.75% ± 0.57 percentage points. The
validation, test, and synthetic records
are persisted in experiment history (IDs `f68841eb-3592-4fef-b49d-b8e18a8dc2ef`,
`ee49f27a-e48b-4df0-8416-e294aa3fd369`, and
`7ebc1d20-4dca-4e54-9324-92b8af5f32f2` respectively); those JSON reports carry
the full per-metric distributions, seeds, dataset/workload fingerprints, and
decision-reason totals. These results are one local simulation study, not
evidence of universal superiority or measured facility energy.

### Final pre-Git validation (10-partition cohorts; selected factor 2.5)

The 10-partition validation sweep tested factors 1.25, 2.0, 2.5, 3.0, 3.5,
4.0, and 5.0 on validation steps 306–368 only, with seeds 42–46. All candidates
had zero SLA events across both cohorts; 2.5 had the lowest equal-cohort mean
energy (1.79629 kWh, versus 1.80106 kWh at 3.0) and became the current default.
The 0.265% difference is small, and the 2.5 setting averaged 1.45% more
migrations than 3.0. It is a local validation choice, not a universal optimum.
The held-out test was run afterward, once, at steps 375–392; it was not used to
select the factor.

| Held-out cohort | Proposed energy (kWh, mean ± SD) | Original energy (kWh, mean ± SD) | SLA total / CPU / RAM | Proposed migrations vs Original | Active hosts; CPU / RAM utilization |
|---|---:|---:|---:|---:|---:|
| Azure 2019 Cohort A, representative | 1.44140 ± 0.02489 | 1.45322 ± 0.01939 | 0 / 0 / 0 | 102.4 ± 2.19 vs 116.2 ± 13.14 (11.86% fewer) | 7.0; 8.82% / 93.37% |
| Azure 2019 Cohort B, high-CPU/bursty | 2.07972 ± 0.09294 | 2.05772 ± 0.08926 | 0 / 0 / 0 | 109.0 ± 6.16 vs 117.4 ± 12.88 (7.16% fewer) | 6.4; 34.45% / 91.16% |

Proposed saved 0.81% energy versus Original on Cohort A, but used 1.07% more
energy on Cohort B; it also used 1.36% more energy than Threshold-Based on
Cohort B. All methods met the zero-SLA constraint in these test windows, so
these are genuine energy-ranking losses, not SLA tradeoffs. Cohort B forecast
P90 coverage was 83.05%, below the nominal 90% target.

Six additional five-seed, seven-method scenarios covered normal, high CPU,
high RAM, bursty, sudden increase, and low-workload consolidation. The sudden
increase caused CPU SLA events for Proposed (2), Original/Legacy (2),
Threshold-Based (2), and FFD/BFD (1); only Static Allocation remained at zero.
Its lower energy must not be presented as a feasible win. High RAM reached
100% modeled RAM utilization without exceeding capacity; the high-CPU manual
scenario reached 84.86% mean CPU utilization. Proposed also used more energy
than FFD and Threshold-Based in the low-workload scenario. Full per-method
metrics, ranges, scenario definitions, partition hashes, and experiment IDs
are in the [pre-Git validation report](reports/phase2/pre_github_validation_results.md)
and [machine-readable results](reports/phase2/pre_github_validation_results.json).

Ten raw Azure 2019 partitions were independently re-hashed against the
existing audit. They cover 37.08 hours with zero invalid rows or duplicate
VM/timestamp pairs; all observed VMs match the vmtable. RAM telemetry remains
unavailable, so RAM utilization is simulated from provisioned sizing. Azure
2020 remains present-but-unsupported because 352 `vmTypeId` values have
ambiguous CPU/RAM shapes without a `machineId` join; Google Borg remains
unsupported without a validated converter.

The seven-method validation, factor sweep, held-out tests, and stress
experiments are persisted under `reports/experiments/history/`. A real API
experiment (`893c8fb8-0a42-4759-85ba-9d66aa836322`) was retrieved with its
metrics, report, and history entry after stopping and restarting the backend
with `.\scripts\run_phase2_single_worker.ps1`.

### Operational worker restriction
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

### Module 8 advanced experiments runner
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
