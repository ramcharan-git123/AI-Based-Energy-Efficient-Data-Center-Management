# Phase 2 – Task 4: Dataset Expansion Audit and Acquisition Plan

**Project:** AI-Based Energy-Efficient Data Center Management  
**Research Direction:** Uncertainty-Aware, Anomaly-Informed Multi-Objective Optimization for Energy-Efficient Cloud Data Centers  
**Git Branch:** `phase2/scientific-integrity`  
**Base Commit:** `0458d57e05011d5002682bc3cba52367903e0da1`  
**Audit Date (UTC):** `2026-12-11`  
**Status:** Audit Only — No New Downloads Performed; All Existing Raw Datasets and Phase 1 / Task 2 / Task 3 Artifacts Preserved Read-Only

---

## Executive Summary

A complete, read-only streaming audit of all locally downloaded Azure 2019 raw files (`D:\Main el datasets`), processed Parquet artifacts (`data/processed/`), preprocessing pipelines (`ml/data/`, `ml/preprocessing/`, `ml/forecasting/data.py`), official Microsoft Azure Public Dataset V2 documentation, and local disk capacity establishes five decisive findings:

1. **Exact Partitioning Mechanism Verified Empirically:** The Azure 2019 `vm_cpu_readings` trace (195 files total) is **strictly partitioned chronologically in fixed 10,000,000-row slices sorted monotonically by `timestamp`** — **not** sharded by VM ID. Each partition spans **~3.67–3.75 hours** (~44.3 full 5-minute steps across ~225,000 active VMs), with a single boundary timestamp split cleanly across adjacent files (**0 duplicate `(timestamp, vm_id)` pairs**).
2. **Expanding Partitions Directly Solves Our Temporal Limitation:** Adding sequential partitions (`file-4`, `file-5`, ..., `file-K`) extends continuous temporal coverage by **~3.692 hours per partition (~6.50 partitions per 24-hour day)** while tracking the same core fleet (`>93.7%` adjacent VM overlap; **190,061 VMs** remain continuously active from `t = 0` for ≥ 14 days and **179,241 VMs** for the entire 30-day trace).
3. **Critical Disk Constraint Discovered on `C:\` vs. Ample Space on `D:\`:** Drive `D:\` (which houses both `D:\Main el datasets` and the project workspace) has **640.82 GB free (93.74% of 683.59 GB)**, easily supporting expansion. However, **`C:\` has only 2.45 GB free (0.91% of 268.21 GB)** — all downloads, temporary buffers, and caches **must** be directed strictly to `D:\` and never touch `C:\`.
4. **Why the Current Cohort Is RAM-Bound & Low-CPU — and How Real Azure 2019 Data Fixes It Without Synthetic Scaling:** The current 200-VM stratified sample has a mean CPU of **9.27%** (`73.44%` of readings `< 10%`), causing consolidation benchmarks on Dell PowerEdge R640 hosts (56 cores, 192 GB RAM) to saturate RAM at only **7.96%–11.60% CPU** with **0 SLA violations**. Our full audit of `vmtable.csv.gz` (2,695,548 VMs) proves Azure 2019 naturally contains **12,846 real VMs** active ≥ 14 days with `avg_cpu >= 25%` (mean `41.32%`, mean P95 `83.08%`, including **10,840** with memory bucket ≤ 8 GB) and **77,855 bursty VMs** (`p95_cpu - avg_cpu >= 30%`). A **dual-cohort design** (Representative Stratified Cohort + High-CPU/Bursty Cohort selected strictly via training-period statistics to prevent leakage) eliminates synthetic workload modification.
5. **Recommended Acquisition Strategy (Option A — Staged 14-Day Azure 2019 Expansion):** Acquire **88 additional sequential partitions** (`file-4` through `file-91`, total **91 of 195 partitions** = **14.0 continuous days / ~4,032 steps / 2 full weekly cycles**, **~70.2 GiB** new download, **0 GiB** unpacked disk overhead via direct gzip streaming), executed in two verifiable checkpoints:
   - **Stage 1 (7-Day Milestone):** `file-4`..`file-46` (43 files, **~34.3 GiB**) → 7.08 days (~2,038 steps).
   - **Stage 2 (14-Day Target):** `file-47`..`file-91` (45 files, **~35.9 GiB**; cumulative **~70.2 GiB** new / **~72.6 GiB** total raw, **11.3%** of free `D:\` space).
   - **Optional Secondary Track (Post-Azure):** Bitbrains `GWA-T-12` (`fastStorage`, ~128 MB compressed, 1,250 VMs, 1 month, with dynamic RAM traces) strictly as an isolated cross-dataset generalization benchmark.

---

## Step 1 – Audit of Existing Local Datasets & Pipeline

### 1.1 Raw Dataset Inventory (`D:\Main el datasets`)

All files in `D:\Main el datasets` were inspected strictly read-only. No files were modified.

| File | Track / Role | Compressed Size | Uncompressed Size | Records | Status |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `trace_data_vm_cpu_readings_vm_cpu_readings-file-1-of-195.csv.gz` | Track B (Azure 2019 CPU Part 1) | 816.59 MB (0.7975 GiB) | 1,217.81 MB (1.1893 GiB) | 10,000,000 | Verified |
| `trace_data_vm_cpu_readings_vm_cpu_readings-file-2-of-195.csv.gz` | Track B (Azure 2019 CPU Part 2) | 817.11 MB (0.7980 GiB) | 1,226.46 MB (1.1977 GiB) | 10,000,000 | Verified |
| `trace_data_vm_cpu_readings_vm_cpu_readings-file-3-of-195.csv.gz` | Track B (Azure 2019 CPU Part 3) | 817.02 MB (0.7979 GiB) | 1,226.50 MB (1.1978 GiB) | 10,000,000 | Verified |
| `trace_data_vmtable_vmtable.csv.gz` | Track B (Azure 2019 VM Metadata — full 30d) | 417.32 MB (0.4075 GiB) | 783.15 MB (0.7648 GiB) | 2,695,548 | Verified (0 nulls) |
| `trace_data_deployments_deployments.csv.gz` | Track B (Azure 2019 Deployments) | 1.93 MB | N/A | — | Present |
| `trace_data_subscriptions_subscriptions.csv.gz` | Track B (Azure 2019 Subscriptions) | 0.34 MB | N/A | — | Present |
| `schema.csv` | Track B (Official Schema Spec) | 1.45 KB | 1.45 KB | 25 fields | Verified |
| `azure2019_data_*.txt` (6 summary files) | Track B (Official Summary Distributions) | ~15.2 KB total | ~15.2 KB | 6 tables | Verified |
| `packing_trace_zone_a_v1.sqlite` | Track A (Azure 2020 Packing Trace — isolated) | 172.73 MB | 172.73 MB | 5,559,800 VMs / 4,619 types | Segregated |
| `power_ssj2008-results-20261110-051230.csv` | Track C (SPECpower_ssj2008 Benchmarks) | 1.92 MB | 1.92 MB | 1,159 server profiles | Verified |

### 1.2 Detailed Audit of Downloaded Azure 2019 CPU Partitions (Full 30,000,000-Row Scan)

| Metric | Partition 1 (`file-1-of-195`) | Partition 2 (`file-2-of-195`) | Partition 3 (`file-3-of-195`) | Combined (Parts 1–3) |
| :--- | :---: | :---: | :---: | :---: |
| **Compressed Size** | 816.59 MB | 817.11 MB | 817.02 MB | **2,450.73 MB (2.39 GiB)** |
| **Exact Uncompressed Size** | 1,217.81 MB | 1,226.46 MB | 1,226.50 MB | **3,670.78 MB (3.58 GiB)** |
| **Compression Ratio** | 1.49× | 1.50× | 1.50× | **1.50×** |
| **Exact Record Count** | 10,000,000 | 10,000,000 | 10,000,000 | **30,000,000** |
| **Unique VM IDs** | 241,490 | 239,182 | 236,266 | **266,316** (221,409 in all 3) |
| **Timestamp Range (sec)** | `0 .. 13,200` | `13,200 .. 26,400` | `26,400 .. 39,900` | **`0 .. 39,900`** |
| **Unique Timestamps** | 45 | 45 | 46 | **134** (step 133 partial) |
| **Duration (hours)** | 3.6667 h | 3.6667 h | 3.7500 h | **11.0833 h** |
| **Globally Monotonic Timestamps** | `True` (0 out-of-order) | `True` (0 out-of-order) | `True` (0 out-of-order) | **`True`** |
| **Unique Step Deltas (sec)** | `[300]` | `[300]` | `[300]` | **`[300]` (exact 5-min)** |
| **Rows at Min / Interior Median / Max TS** | 227,316 / 226,722 / 18,322 | 207,895 / 225,569 / 109,061 | 114,763 / 223,953 / 31,935 | — |
| **Invalid CPU Readings** | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | **0** |
| **Mean `avg_cpu` (All Rows)** | 9.6849% | 9.6490% | 9.2527% | **9.5289%** |
| **Rows with `avg_cpu >= 50%`** | 3.214% | 3.388% | 3.179% | **3.260%** |
| **Rows with `avg_cpu >= 80%`** | 1.314% | 1.287% | 1.244% | **1.282%** |

### 1.3 Partition Overlap & Boundary Split Verification

| Comparison | VM Overlap Count | VM Jaccard | % of Left VMs | % of Right VMs | Overlapping Timestamps | Boundary Split Verification |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Part 1 vs. Part 2** | 226,472 | 0.8909 | 93.78% | 94.69% | **1** (`t = 13,200 s`) | 18,322 (P1) + 207,895 (P2) = **226,217 VMs**, **0 duplicate `(ts, vm_id)`** |
| **Part 2 vs. Part 3** | 224,146 | 0.8919 | 93.71% | 94.87% | **1** (`t = 26,400 s`) | 109,061 (P2) + 114,763 (P3) = **223,824 VMs**, **0 duplicate `(ts, vm_id)`** |
| **Part 1 vs. Part 3** | 221,413 | 0.8637 | 91.69% | 93.71% | **0** (`[]`) | Strictly disjoint in time |

**Direct Answers to Step 1 Questions 7–9:**
- **VM & Timestamp Overlap:** Adjacent partitions share **93.7%–94.9%** of active VMs (normal cloud fleet churn over ~3.7 hours) and overlap on **exactly one boundary timestamp** where the 10,000,000-row cut bisects a single 5-minute snapshot with **zero duplicate `(timestamp, vm_id)` records**. Non-adjacent partitions (1 vs. 3) have **zero timestamp overlap**.
- **Chronological vs. VM Sharding:** The files are **definitively chronological fixed-row partitions** (10M rows each) of a single globally timestamp-sorted stream — **not** sharded by VM ID. Note also that the final timestamp of Partition 3 (`t = 39,900 s`, step 133) contains only 31,935 of ~224,000 VMs because the remaining readings for `t = 39,900 s` begin in Partition 4 (`file-4-of-195`).
- **Effect of Combining More Partitions:** Adding sequential partitions (`file-4`, `file-5`, ..., `file-K`) **primarily increases continuous temporal coverage** (~3.692 hours / ~44.3 steps per file). Because ~225,000 VMs are already active at every timestamp, temporal length — not initial VM count — is the dominant gain from additional sequential partitions.

### 1.4 Existing Processed Parquet Files, Manifests & Scripts Inspected

| Artifact / Script | Size | Rows / VMs / Steps | Key Audit Findings |
| :--- | :---: | :---: | :--- |
| `data/processed/phase2/azure_2019_3part_dataset.parquet` | 4.44 MB | 25,572 rows / 200 VMs / 134 steps (`0..39,900 s`) | Stratified by `(category, core_bucket)`; mean `avg_cpu = 9.27%`, median `5.11%`, P90 `20.31%`, P95 `35.23%`; `73.44%` of rows `< 10%` CPU; total cohort = 586 vCPU & 1,722 GB RAM (mean 2.93 vCPU, 8.61 GB RAM). |
| `data/processed/phase2/azure_2019_3part_manifest.json` | 2.0 KB | Provenance manifest | Accurately documents 3-of-195 partitions, 30M rows scanned, 5,000/5,000 `vmtable` matches, 16 per-VM step gaps. |
| `data/processed/azure_2019_forecasting_dataset.parquet` | 1.49 MB | 8,686 rows / 100 VMs / 89 steps (`0..26,400 s`) | Phase 1 historical artifact (Parts 1–2 only; preserved untouched). |
| `data/processed/track_a_vm_allocations_sample.parquet` | 217 KB | 100,000 rows / 6,209 VMs | Azure 2020 SQLite Track A (isolated; never joined with Azure 2019). |
| `data/processed/track_b_workload_features_sample.parquet` | 199 KB | 1,497 rows / 500 VMs / 3 steps | Phase 1 EDA sample (preserved untouched). |
| `data/processed/track_c_specpower_profiles.parquet` | 127 KB | 1,159 server profiles | SPECpower Track C (preserved untouched). |
| `ml/data/azure_2019_loader.py` | 11.4 KB | Streaming loader | Already implements `discover_azure_2019_cpu_partitions()` (numeric sort by `file-(\d+)-of-(\d+)`), chunked `stream_cpu_readings()`, and `load_vmtable_metadata_for_vms()`. Ready to scale to `K` partitions with zero schema changes; adding optional parallel file-level streaming will speed up multi-day builds by ~4×. |
| `ml/forecasting/data.py` | 14.3 KB | Phase 2 dataset builder | `build_phase2_azure_2019_dataset()` selects candidate VMs from partition 1 chunk 1 (`candidate_pool_size=5000`), matches `vmtable`, stratifies, and streams all discovered partitions. Should be extended in a future task with (a) optional max-partition / window selector, (b) training-window lifetime & high-CPU cohort selection without future leakage, and (c) handling of the truncated final boundary timestamp of the last downloaded file. |
| `ml/preprocessing/azure_2019_features.py` | 4.8 KB | Gap-safe feature pipeline | Already prevents lags/rolling windows from crossing missing timestamps; already computes `hour_sin` and `hour_cos` (which become scientifically valid once ≥ 2 full 24-hour diurnal cycles are present in training!). |

---

## Step 2 – Official Microsoft Azure Public Dataset V2 (2019) Investigation

Based on the official `Azure/AzurePublicDataset` GitHub repository (`AzurePublicDatasetV2.md`, `AzurePublicDatasetLinksV2.txt`, `schema.csv`) and cross-verified directly against our local `vmtable.csv.gz` and partitions 1–3:

- **Total CPU Trace Partitions:** **195** compressed CSV files (`file-1-of-195.csv.gz` through `file-195-of-195.csv.gz`), totaling ~1.95 billion rows (~155–156 GiB compressed, ~233 GiB uncompressed) across **30 consecutive days** (`0` to `2,591,400 s` = 29.993 days = **8,639** 5-minute intervals).
- **Partitioning Structure:** Chronologically ordered 10,000,000-row sequential slices of the 30-day trace (confirmed empirically on files 1–3; note that some informal third-party forum posts incorrectly describe them as VM-hashed shards — our raw-file inspection conclusively disproves VM-sharding for files 1–3).
- **Per-Partition Coverage:** Each file holds **~3.692 hours** (~44.3 steps) of the full active Azure VM population (~225k VMs/step), **not** the full 30-day period for a subset of VMs.
- **VM ID to Metadata Mapping:** `vm_cpu_readings` column `vm_id` (SHA-256 hash string) joins 1-to-1 with `vmtable.csv.gz` column `vm_id`. In our full audit, **266,316 / 266,316 (100.00%)** of unique VMs observed across partitions 1–3 matched `vmtable.csv.gz` with **0 unmatched IDs** and **0 missing values** across all 11 metadata columns.
- **Timestamp Reconstruction:** Integer `timestamp` is seconds elapsed from trace start (`t = 0`), incrementing strictly in multiples of `300 s` (5 minutes). Exact wall-clock date/day-of-week is anonymized, so **24-hour diurnal periodicity** (`t mod 86400`) and **7-day weekly periodicity** (`t mod 604800`) are fully consistent and reconstructible, whereas calendar dates/holidays are intentionally absent.
- **Additional Files Needed?** **No.** All auxiliary metadata tables (`trace_data_vmtable_vmtable.csv.gz`, `trace_data_deployments_deployments.csv.gz`, `trace_data_subscriptions_subscriptions.csv.gz`, `schema.csv`, and `azure2019_data_*.txt`) are **already present locally** and cover the entire 30-day trace (`timestamp_created` and `timestamp_deleted` span `[0, 2,591,400 s]`). Only additional `vm_cpu_readings` partitions (`file-4`..`file-K`) are required.
- **Official Download Mechanism & URL Pattern:** Microsoft migrated official `AzurePublicDatasetV2` assets from legacy Azure Blob Storage to **GitHub Releases (`dataset-v2`)**, indexed in `AzurePublicDatasetLinksV2.txt` (`https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/AzurePublicDatasetLinksV2.txt`). The asset URL format matches our existing local filenames exactly:
  ```text
  https://github.com/Azure/AzurePublicDataset/releases/download/dataset-v2/trace_data_vm_cpu_readings_vm_cpu_readings-file-<N>-of-195.csv.gz
  ```
- **Recommended Download Method (When Approved):** Use a resumable, checksum/gzip-verified Python or `curl -L -C -` download script that reads URLs from `AzurePublicDatasetLinksV2.txt`, writes **directly to `D:\Main el datasets`** (never `C:\`), verifies non-empty gzip integrity (`gzip.open` footer/CRC or size check) per file, and supports clean resume after transient GitHub Releases timeouts/rate limits.

---

## Step 3 – System Storage and Download Feasibility

### 3.1 Measured Local Disk Capacity

| Drive | Mount / Purpose | Total Capacity | Used | Free Space | Free % | Feasibility Assessment |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`D:\`** | `D:\Main el datasets` + Project Workspace | 683.59 GB | 42.77 GB | **640.82 GB** | **93.74%** | **EXCELLENT** — Comfortably accommodates 7-day, 14-day, or even 30-day raw + processed datasets |
| **`C:\`** | OS / System / `%TEMP%` / User Profile | 268.21 GB | 265.76 GB | **2.45 GB** | **0.91%** | **CRITICAL BOTTLENECK** — Must NEVER be used for downloads, browser staging, or temp extraction |

### 3.2 Storage, Bandwidth & Compute Estimates by Expansion Tier

Estimates use exact empirically measured averages from local partitions 1–3: **0.7978 GiB (816.91 MB)** compressed per file, **1.1949 GiB (1,223.59 MB)** uncompressed per file, **~3.692 hours** per file. Our streaming loader reads `.csv.gz` directly in chunks — **zero uncompressed CSV files need to be stored on disk**.

| Expansion Tier | Partitions (Total / New) | Temporal Span (Steps) | New Download Size | Total Raw `.csv.gz` on `D:\` | If Extracted (NOT Needed) | Intermediate Disk Overhead (Streaming) | Final Processed Parquet (Dual Cohorts, ~600–800 VMs) | Total Added Disk on `D:\` (% of Free `D:\`) | Est. Download Time (50 / 100 Mbps) | Est. One-Time Streaming Build (1 / 4 Workers) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Current Baseline** | 3 / 0 (`1..3`) | 11.08 h (134) | 0 GiB | 2.39 GiB | 3.58 GiB | < 0.05 GiB | 4.4 MB | 0 GiB (0.0%) | — | ~3 min / ~1 min |
| **Tier 1: 7-Day Milestone** | 46 / 43 (`1..46`) | **7.08 days (~2,038)** | **~34.3 GiB** | ~36.7 GiB | ~55.0 GiB | < 0.5 GiB | ~0.20–0.30 GiB | **~34.6 GiB (5.4%)** | ~1.6 h / ~0.8 h | ~50 min / ~14 min |
| **Tier 2: 14-Day Target (Recommended)** | 91 / 88 (`1..91`) | **14.00 days (~4,032)** | **~70.2 GiB** | ~72.6 GiB | ~108.7 GiB | < 0.5 GiB | ~0.40–0.65 GiB | **~70.8 GiB (11.0%)** | ~3.2 h / ~1.6 h | ~99 min / ~27 min |
| **Tier 3: Full 30-Day Trace** | 195 / 192 (`1..195`) | **29.99 days (8,639)** | **~153.2 GiB** | ~155.6 GiB | ~233.0 GiB | < 1.0 GiB | ~0.85–1.35 GiB | **~154.5 GiB (24.1%)** | ~7.0 h / ~3.5 h | ~3.5 h / ~55 min |

**Verdict:** `D:\` (640.82 GB free) can comfortably handle Tier 1 (5.4% of free space) and Tier 2 (11.0% of free space) with >565 GB remaining headroom, provided all download and processing temp paths stay strictly on `D:\` and raw `.csv.gz` files are streamed directly without unpacking.

---

## Step 4 – Expanded Dataset & Dual-Cohort Scientific Design

### 4.1 Why Current 3-Partition Dataset Blocks Phase 2 Research Goals

1. **Insufficient Temporal Coverage (11.08 h / 134 steps):** Covers `< 0.5` diurnal cycle (`hour_sin`/`hour_cos` had to be removed to avoid unseen-hour extrapolation), yields only **13 calibration timestamps** and **18 test timestamps**, and cannot support sequence models (LSTM/GRU), multi-day diurnal anomaly detection, or realistic multi-day host sleep/wake optimization.
2. **Low-CPU, RAM-Bound Consolidation Regime:** Across the 200-VM stratified sample, mean `avg_cpu` is **9.27%** (`73.44% < 10%`), while average VM RAM is **8.61 GB**. On Dell PowerEdge R640 hosts (56 cores, 192 GB RAM, 1.0× strict RAM limit), 100 VMs pack onto 4 active hosts reaching **~100% RAM** at only **7.96%–11.60% CPU** — resulting in **0 CPU SLA violations** for all algorithms (`optimization_baselines_nominal.json` and `optimization_baselines_bursty.json`), preventing meaningful differentiation of uncertainty-aware SLA guards or anomaly-informed overload relief.

### 4.2 Empirical Evidence of Natural High-CPU & Bursty Cohorts in Azure 2019 (`vmtable.csv.gz`)

Full inspection of all **2,695,548** real Azure 2019 VMs confirms abundant long-lived, CPU-intensive, and bursty workloads without any synthetic scaling:

| Real Azure 2019 VM Subpopulation (Unmodified) | Alive ≥ 7 Days from `t=0` | Alive ≥ 14 Days from `t=0` | Alive Full 30 Days (`0..2,591,400 s`) |
| :--- | :---: | :---: | :---: |
| **Total Continuous VMs** | 202,045 | 190,061 | 179,241 |
| **`avg_cpu >= 20%`** | 18,788 | 18,056 | 15,954 |
| **`avg_cpu >= 25%`** | — | **12,846** (mean avg `41.32%`, mean P95 `83.08%`) | — |
| **`avg_cpu >= 25%` AND Memory Bucket `<= 8 GB`** | — | **10,840** (naturally CPU-bound on R640!) | — |
| **`avg_cpu >= 30%`** | 9,411 | 8,992 | 8,569 |
| **`avg_cpu >= 50%`** | 2,865 | 2,679 | 2,481 |
| **`p95_cpu >= 80%`** | 20,016 | 17,791 | 17,265 |
| **Bursty (`p95_cpu - avg_cpu >= 30%`)** | 81,745 | 77,855 | 74,540 |

Among the 9,411 VMs alive ≥ 7 days with `avg_cpu >= 30%`, workload diversity is strong: **5,673 Interactive** and **3,736 Delay-insensitive** across all core buckets (`2`: 6,823; `4`: 1,945; `8`: 527; `24`: 99; `>24`: 17) and memory buckets (`2 GB`: 1,228; `4 GB`: 3,137; `8 GB`: 3,771; `32 GB`: 1,110; `64 GB`: 148; `>64 GB`: 17).

### 4.3 Recommended Dual-Cohort Architecture (Strictly Leakage-Free)

Rather than artificially multiplying CPU values, maintain **two strictly unmodified real Azure 2019 cohorts** extracted from the same 14-day (91-partition) trace, keeping Azure 2019 completely segregated from Azure 2020 SQLite:

1. **Cohort A — Representative Stratified Production Cohort (300–500 VMs):**
   - Stratified proportionally by `(vm_category, vm_virtual_core_bucket)` among VMs present at `t = 0` (seed `42`), preserving the exact production mix of Azure 2019 and enabling direct apples-to-apples continuity with Task 2 / Task 3 baselines.
   - Evaluates typical cloud energy-saving potential under realistic low-to-moderate utilization and RAM-constrained packing.
2. **Cohort B — High-Utilization & Bursty Production Cohort (200–300 VMs):**
   - Selected strictly from real, unmodified Azure 2019 VMs using **ONLY training-period telemetry (Days 1–7)** — **NOT** `vmtable`'s 30-day summary `avg_cpu`/`p95_cpu` (which would subtly peek into future Days 8–30!).
   - Concrete leakage-free selection rule on Days 1–7 training readings:
     - Active across ≥ 95% of training timestamps, AND
     - Training-window `avg_cpu >= 25%` OR (`p95_cpu >= 70%` and `p95_cpu - avg_cpu >= 25%`), stratified across Interactive & Delay-insensitive categories and compact-to-medium RAM buckets (`2–32 GB`).
   - Evaluates CPU contention, genuine overload SLA violations, anomaly bursts, conformal safety headroom, and proactive migration under real high-CPU cloud stress.

### 4.4 Proposed Chronological 4-Way Purged Split (14-Day / ~4,032-Step Trace)

Drop the truncated partial last timestamp of the final file (`file-91`) so every timestamp in the processed dataset represents a complete 5-minute snapshot. With `purge_gap = 6` steps (matching max forecast horizon `h = 6` = 30 min; optionally testable at `12` steps = 1 h):

| Split | Days | Approx. Step Range | Distinct Timestamps | Role & Scientific Advantage |
| :--- | :---: | :---: | :---: | :--- |
| **Train (Selection)** | Days 1–7 | `6 .. 2,015` | ~2,010 (1 full week) | Captures 7 diurnal cycles + full weekday/weekend cycle; enables valid `hour_sin`/`hour_cos` & LSTM/GRU training |
| **Purge Gap 1** | — | `2,016 .. 2,021` | 6 | Zero target leakage into validation |
| **Validation (Model Selection)** | Days 8–9 | `2,022 .. 2,597` | ~576 (48 hours) | Model/hyperparameter selection & anomaly threshold tuning across 2 full diurnal cycles |
| **Train (Refit)** | Days 1–9 | `6 .. 2,597` | ~2,586 (9 days) | Refit selected models prior to calibration |
| **Purge Gap 2** | — | `2,598 .. 2,603` | 6 | Zero target leakage into calibration |
| **Calibration (Conformal / CQR)** | Days 10–11 | `2,604 .. 3,179` | **~576 (48 hours)** | **44× more distinct timestamps than Task 3 (13)** — supports rigorous timestamp-block conformal quantiles at 80%, 90%, and 95% nominal coverage! |
| **Purge Gap 3** | — | `3,180 .. 3,185` | 6 | Zero target leakage into test |
| **Test (Untouched Final Eval)** | Days 12–14 | `3,186 .. 4,025` | **~840 (70 hours / ~3 days)** | **47× more test timestamps than Task 3 (18)** — supports multi-day consolidation simulation, anomaly evaluation, and tight confidence intervals |

*(Note: Under Stage 1's 7-day milestone of ~2,038 steps, the proportional split is Days 1–3.5 Train(select) → Day 4 Val (~288 steps) → Day 5 Cal (~288 steps) → Days 6–7 Test (~550 steps), already 22×–30× larger than Task 3.)*

---

## Step 5 – Comparison of Acquisition Strategies

| Criterion | Option A: Selected Sequential Azure 2019 Partitions (`file-1..91`, 14 Days) | Option B: Complete Azure 2019 Trace (`file-1..195`, 30 Days) | Option C: Complementary External Dataset (Bitbrains `GWA-T-12` / Alibaba 2018 / Google 2019) |
| :--- | :--- | :--- | :--- |
| **Temporal Coverage** | **14.0 continuous days** (~4,032 steps; 2 full weekly cycles) | **29.99 continuous days** (8,639 steps; ~4.3 weekly cycles) | Bitbrains: 1–3 months (5-min); Alibaba v2018: 8 days; Google 2019: 1 month (BigQuery) |
| **VM Diversity & Realism** | 190,061+ continuously active hyperscale Azure VMs; both low-CPU and 12,846+ high-CPU/bursty VMs | 179,241+ continuously active VMs across 30 days; maximal long-term drift coverage | Bitbrains: 1,750 enterprise VMs (includes **dynamic RAM**); Alibaba/Google: container/Borg task workloads (not IaaS VMs) |
| **Download Size (New)** | **~70.2 GiB** (88 files; Stage 1 = ~34.3 GiB for 43 files) | **~153.2 GiB** (192 files) | Bitbrains: **~0.28 GiB** (`fastStorage` 128 MB + `Rnd` 156 MB); Alibaba v2018: ~270 GB; Google 2019: ~2.4 TiB (BigQuery only) |
| **Storage on `D:\` (640.82 GB Free)** | **~70.8 GiB added (11.0% of free `D:\`)** — streaming, 0 GiB unpacked | **~154.5 GiB added (24.1% of free `D:\`)** — streaming, 0 GiB unpacked | Bitbrains: **< 1 GiB**; Alibaba: >300 GiB (heavy); Google: cloud-hosted |
| **Processing Complexity** | **Low** — reuses existing `azure_2019_loader.py` & `vmtable.csv.gz` verbatim (~27 min with 4 workers) | **Medium-High** — 2.2× download time (~3.5–7 h), higher GitHub Release interruption risk, ~55 min 4-worker build | **Medium-High** — requires new schema adapter, unit normalization (MHz/KB → %/GB), separate validation suite; Alibaba/Google mismatch VM model |
| **Improves Temporal Coverage or VM Diversity?** | **Directly multiplies temporal coverage by 30×** (11.08 h → 336 h) AND unlocks High-CPU/Bursty Cohort B | Multiplies temporal coverage by 65× (11.08 h → 720 h); diminishing returns beyond 2 weekly cycles for 5–30 min forecasting | Bitbrains adds **dynamic memory** & external cross-datacenter generalization, but loses hyperscale Azure diversity |
| **Fair Comparison with Phase 1 / Task 2 / Task 3?** | **YES (100% direct continuity)** — exact same schema, `vmtable`, SPECpower hardware, and overlapping `steps 0..133` | **YES (100% direct continuity)** | **NO as primary replacement** — different schema, era (2013 for Bitbrains), and workload type; valid ONLY as a secondary isolated generalization track |

### Final Recommendation

- **Adopt Option A (Staged 14-Day Azure 2019 Sequential Expansion: `file-1` through `file-91`) as the Primary Research Dataset**, executed in two clean checkpoints:
  1. **Stage 1 (7-Day Checkpoint):** Download `file-4`..`file-46` (43 files, ~34.3 GiB) directly to `D:\Main el datasets`, verify gzip integrity and boundary continuity, and run a fast parallel cohort builder.
  2. **Stage 2 (14-Day Target):** Download `file-47`..`file-91` (45 files, ~35.9 GiB; total 88 new files / ~70.2 GiB) to secure **2 full weekly cycles**, ~576 calibration timestamps, ~840 test timestamps, diurnal seasonality, LSTM/GRU feasibility, and leakage-free Dual-Cohort (Representative + High-CPU/Bursty) benchmarking.
- **Defer Option B (Full 195 Partitions / 30 Days)** unless post-14-day experiments show significant multi-week concept drift requiring a 30-day study.
- **Optionally Add Bitbrains `GWA-T-12` (`fastStorage`, ~128 MB) Later (Option C-lite)** strictly as an **isolated Track D external generalization benchmark** (never merged with Azure 2019 or Azure 2020) once the Phase 2 anomaly-informed, uncertainty-aware optimizer is finalized on Azure 2019.

---

## Next Recommended Implementation Step (Pending Your Approval)

Upon approval, **Task 5 (Controlled Dataset Acquisition & Multi-Day Dual-Cohort Pipeline)** should:
1. Fetch `AzurePublicDatasetLinksV2.txt` from `Azure/AzurePublicDataset` and build a resumable, gzip-verified downloader writing strictly to `D:\Main el datasets` (guarding `C:\` free space).
2. Download Stage 1 (`file-4`..`file-46`, ~34.3 GiB) and verify continuity, then proceed to Stage 2 (`file-47`..`file-91`, ~35.9 GiB).
3. Extend `ml/forecasting/data.py` with parallel file streaming, truncated-boundary trimming, and leakage-free **Cohort A (Stratified Representative)** + **Cohort B (Training-Period High-CPU/Bursty)** builders saved under `data/processed/phase2/expanded_14d/` with full SHA/provenance manifests (preserving all existing 3-partition Task 2/Task 3 datasets untouched).
