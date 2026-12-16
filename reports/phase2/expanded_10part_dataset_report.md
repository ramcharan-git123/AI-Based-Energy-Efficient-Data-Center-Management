# Phase 2 – Task 5: Expanded 10-Partition Azure 2019 Dataset Report

## 1. Provenance & Storage Compliance
- **Execution Timestamp (UTC):** `2026-12-11T14:06:14.860644+00:00`
- **Source Script:** `scripts/build_expanded_10part_dataset.py`
- **Git Commit Hash:** `0458d57e05011d5002682bc3cba52367903e0da1`
- **Random Seed:** `42`
- **Raw Source Directory (Read-Only):** `D:\Main el datasets`
- **Processed Output Directory:** `data/processed/phase2/expanded_10part/`
- **Partition Coverage:** Uses 10 of 195 total Azure 2019 CPU reading partitions (files 1..10, covering 37.0833 complete hours / 446 complete 5-minute steps; does NOT represent the full 30-day 195-partition trace).
- **Newly Downloaded Partitions (4–10) Size:** `5.5867 GiB` (`5,998,662,072` bytes)
- **Storage Policy Verified:** All raw `.csv.gz` partitions stored directly under `D:\Main el datasets\`; zero raw `.csv.gz` files inside project workspace; zero uncompressed CSV extractions; zero `C:\` temp usage.

## 2. Partition Inventory, Sizes, Checksums & Per-Partition Validation

| Part | Filename | Comp. (MB) | Uncomp. (MB) | Rows | Unique VMs | TS Range (s) | Unique TS | Monotonic | Invalid | Dups | SHA-256 (prefix) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `trace_data_vm_cpu_readings_vm_cpu_readings-file-1-of-195.csv.gz` | 816.59 | 1217.81 | 10,000,000 | 241,490 | `0..13200` | 45 | `True` | 0 | 0 | `010c375e5e69624c...` |
| 2 | `trace_data_vm_cpu_readings_vm_cpu_readings-file-2-of-195.csv.gz` | 817.11 | 1226.46 | 10,000,000 | 239,182 | `13200..26400` | 45 | `True` | 0 | 0 | `26d03dee50b36ae4...` |
| 3 | `trace_data_vm_cpu_readings_vm_cpu_readings-file-3-of-195.csv.gz` | 817.02 | 1226.50 | 10,000,000 | 236,266 | `26400..39900` | 46 | `True` | 0 | 0 | `497c73bf85d02628...` |
| 4 | `trace_data_vm_cpu_readings_vm_cpu_readings-file-4-of-195.csv.gz` | 817.17 | 1226.47 | 10,000,000 | 237,414 | `39900..53100` | 45 | `True` | 0 | 0 | `a446be62063e7ae4...` |
| 5 | `trace_data_vm_cpu_readings_vm_cpu_readings-file-5-of-195.csv.gz` | 817.19 | 1226.47 | 10,000,000 | 239,853 | `53100..66600` | 46 | `True` | 0 | 0 | `91b1a7648c98d845...` |
| 6 | `trace_data_vm_cpu_readings_vm_cpu_readings-file-6-of-195.csv.gz` | 817.15 | 1226.52 | 10,000,000 | 242,693 | `66600..80100` | 46 | `True` | 0 | 0 | `4a833ef372af04db...` |
| 7 | `trace_data_vm_cpu_readings_vm_cpu_readings-file-7-of-195.csv.gz` | 817.12 | 1226.56 | 10,000,000 | 242,738 | `80100..93600` | 46 | `True` | 0 | 0 | `49433ca91af5c26b...` |
| 8 | `trace_data_vm_cpu_readings_vm_cpu_readings-file-8-of-195.csv.gz` | 817.33 | 1231.33 | 10,000,000 | 239,676 | `93600..106800` | 45 | `True` | 0 | 0 | `9b3a3cfc4741808c...` |
| 9 | `trace_data_vm_cpu_readings_vm_cpu_readings-file-9-of-195.csv.gz` | 817.42 | 1236.13 | 10,000,000 | 235,644 | `106800..120000` | 45 | `True` | 0 | 0 | `4a75b4ff577bd417...` |
| 10 | `trace_data_vm_cpu_readings_vm_cpu_readings-file-10-of-195.csv.gz` | 817.39 | 1236.14 | 10,000,000 | 233,754 | `120000..133500` | 46 | `True` | 0 | 0 | `ef3388fb670b2b15...` |

### Full SHA-256 Checksums (All 10 Partitions)

| Filename | Exact Compressed Bytes | Full SHA-256 |
| :--- | :---: | :--- |
| `trace_data_vm_cpu_readings_vm_cpu_readings-file-1-of-195.csv.gz` | `856,259,637` | `010c375e5e69624c300a2dad1460762364b89b8ca030e1de05dcd808e9d7032a` |
| `trace_data_vm_cpu_readings_vm_cpu_readings-file-2-of-195.csv.gz` | `856,805,928` | `26d03dee50b36ae4d572d17206431905b3ebb18faa9851efb985d2239eb43389` |
| `trace_data_vm_cpu_readings_vm_cpu_readings-file-3-of-195.csv.gz` | `856,709,133` | `497c73bf85d026286b113d62e4a775637c7c9792ccfd406cc9b74c077f185637` |
| `trace_data_vm_cpu_readings_vm_cpu_readings-file-4-of-195.csv.gz` | `856,861,294` | `a446be62063e7ae4c2742bac592fb486c04fb5c2004e742c663b154964f443da` |
| `trace_data_vm_cpu_readings_vm_cpu_readings-file-5-of-195.csv.gz` | `856,884,103` | `91b1a7648c98d845387173bbccd645271f0600134faa38c1996855ecb411c269` |
| `trace_data_vm_cpu_readings_vm_cpu_readings-file-6-of-195.csv.gz` | `856,841,550` | `4a833ef372af04db5122572ec435e8107f915c11c7c9c6e086c9ec567969eed0` |
| `trace_data_vm_cpu_readings_vm_cpu_readings-file-7-of-195.csv.gz` | `856,817,527` | `49433ca91af5c26b9121d266c00cd45c69c2c6a36ed58ce4b333fd499f938f3b` |
| `trace_data_vm_cpu_readings_vm_cpu_readings-file-8-of-195.csv.gz` | `857,034,077` | `9b3a3cfc4741808c01865ab01f12b5818c9afa4b1884f0f8331fdeec4ee43633` |
| `trace_data_vm_cpu_readings_vm_cpu_readings-file-9-of-195.csv.gz` | `857,125,232` | `4a75b4ff577bd417b1c1ce4e6138a3f15e4af1fb75d0284b5e5e0754de9fd79b` |
| `trace_data_vm_cpu_readings_vm_cpu_readings-file-10-of-195.csv.gz` | `857,098,289` | `ef3388fb670b2b159f6407520a77aa4d35e8d6906abd12f76a9e40afca35d910` |

## 3. Aggregate 10-Partition Data Integrity & Temporal Coverage
- **All 10 Partitions Readable & Gzip-Verified:** `True`
- **Total Rows Scanned:** `100,000,000`
- **Total Compressed / Uncompressed Size:** `7.9800 GiB` / `11.9926 GiB`
- **Total Unique VMs (Union across 10 Parts):** `357,750`
- **VMs Present Across All 10 Partitions:** `213,798`
- **Raw Timestamp Coverage:** `0..133500 s` (`446` unique timestamps, `37.0833` hours)
- **Truncated Final Boundary Timestamp Detected:** `False` (`209,397` rows vs interior median `222,869`)
- **Complete Timestamp Coverage (Processed Datasets):** `0..133500 s` (`446` complete 5-min steps, **`37.0833` hours**)
- **Global Monotonicity & Step Deltas:** Monotonic=`True`, All Deltas 300s=`True` (`[300]`)
- **All Consecutive Boundaries Continuous:** `True`
- **Duplicate `(timestamp, vm_id)` Records:** Within-partition=`0`, Across-boundary=`0`, **Total=`0`**
- **Missing/Null Values Across All 100M Rows:** `{'timestamp': 0, 'vm_id': 0, 'min_cpu': 0, 'max_cpu': 0, 'avg_cpu': 0}`
- **Invalid CPU Bound/Order Rows:** `0`
- **Azure 2019 `vmtable.csv.gz` Compatibility:** `357,750 / 357,750` (**`100.0000%`** matched, `0` unmatched across `2,695,548` metadata rows)

### Consecutive Partition Boundary Continuity Matrix

| Boundary | Left Max TS | Right Min TS | Gap (s) | Continuity Type | Left / Right / Combined VMs | Boundary Dups | Adjacent VM Jaccard |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| Part 1 -> Part 2 | `13200` | `13200` | 0 | `split_timestamp_seamless` | 18,322 / 207,895 / 226,217 | 0 | 0.8909 |
| Part 2 -> Part 3 | `26400` | `26400` | 0 | `split_timestamp_seamless` | 109,061 / 114,763 / 223,824 | 0 | 0.8919 |
| Part 3 -> Part 4 | `39900` | `39900` | 0 | `split_timestamp_seamless` | 31,935 / 192,332 / 224,267 | 0 | 0.9017 |
| Part 4 -> Part 5 | `53100` | `53100` | 0 | `split_timestamp_seamless` | 133,195 / 91,999 / 225,194 | 0 | 0.8957 |
| Part 5 -> Part 6 | `66600` | `66600` | 0 | `split_timestamp_seamless` | 122,269 / 100,608 / 222,877 | 0 | 0.8823 |
| Part 6 -> Part 7 | `80100` | `80100` | 0 | `split_timestamp_seamless` | 151,905 / 70,932 / 222,837 | 0 | 0.8826 |
| Part 7 -> Part 8 | `93600` | `93600` | 0 | `split_timestamp_seamless` | 18,047 / 209,145 / 227,192 | 0 | 0.8939 |
| Part 8 -> Part 9 | `106800` | `106800` | 0 | `split_timestamp_seamless` | 68,054 / 156,853 / 224,907 | 0 | 0.9004 |
| Part 9 -> Part 10 | `120000` | `120000` | 0 | `split_timestamp_seamless` | 219,714 / 3,467 / 223,181 | 0 | 0.9089 |

## 4. Dual Workload Cohorts (Unmodified Real Azure 2019 Observations)

| Metric | Cohort A (Representative) | Cohort B (High-CPU & Bursty) |
| :--- | :---: | :---: |
| **Parquet Artifact** | `cohort_a_representative.parquet` (21.83 MB) | `cohort_b_high_cpu_bursty.parquet` (15.21 MB) |
| **Unique VMs (Disjoint Verified)** | 300 | 200 |
| **Total Rows** | 126,487 | 88,034 |
| **Complete Timestamps / Duration** | 446 steps (`37.08` h) | 446 steps (`37.08` h) |
| **Grid Completeness / Legit Missing Obs.** | 94.53% (7,313 preserved gaps) | 98.69% (1,166 preserved gaps) |
| **Duplicate `(vm_id, timestamp)`** | 0 | 0 |
| **Mean / Median `avg_cpu` (%)** | 8.31% / 5.16% | **30.87% / 22.88%** |
| **P90 / P95 / Max `avg_cpu` (%)** | 17.25% / 29.63% / 98.81% | **67.74% / 89.23% / 99.25%** |
| **Rows with `avg_cpu < 10%`** | 77.41% | 22.92% |
| **Rows with `avg_cpu >= 30%` / `>= 50%`** | 4.83% / 1.24% | **42.76% / 20.68%** |
| **Rows with `max_cpu >= 80%`** | 1.29% | **16.67%** |
| **Total Provisioned vCPU / RAM (GB)** | 864 vCPU / 2648 GB | 534 vCPU / 1388 GB |
| **Mean Provisioned vCPU / RAM (GB)** | 2.88 vCPU / 8.83 GB | 2.67 vCPU / 6.94 GB |

### Cohort B Anti-Leakage Selection Audit
- **Training Cutoff Step / Timestamp:** `step <= 244` (`timestamp <= 73200 s`)
- **Max Timestamp Consulted During Selection:** `73200 s` (`zero_test_leakage_verified = True`)
- **Partitions Consulted During Selection:** `['trace_data_vm_cpu_readings_vm_cpu_readings-file-1-of-195.csv.gz', 'trace_data_vm_cpu_readings_vm_cpu_readings-file-2-of-195.csv.gz', 'trace_data_vm_cpu_readings_vm_cpu_readings-file-3-of-195.csv.gz', 'trace_data_vm_cpu_readings_vm_cpu_readings-file-4-of-195.csv.gz', 'trace_data_vm_cpu_readings_vm_cpu_readings-file-5-of-195.csv.gz', 'trace_data_vm_cpu_readings_vm_cpu_readings-file-6-of-195.csv.gz']`
- **Subgroup Counts (Selected / Eligible):** `sustained_high_cpu` = 100 / 1401; `bursty_volatile` = 100 / 3240
- **Category Distribution (Cohort A):** `{'Delay-insensitive': 182, 'Interactive': 84, 'Unknown': 34}`
- **Core Buckets (Cohort A):** `{'2': 222, '4': 59, '8': 17, '24': 2}`
- **Memory Buckets (Cohort A):** `{'2': 116, '4': 70, '8': 67, '32': 44, '64': 3}`
- **Category Distribution (Cohort B):** `{'Delay-insensitive': 117, 'Interactive': 69, 'Unknown': 14}`
- **Core Buckets (Cohort B):** `{'2': 163, '4': 26, '8': 10, '24': 1}`
- **Memory Buckets (Cohort B):** `{'2': 76, '8': 57, '4': 51, '32': 14, '64': 2}`

## 5. Known Limitations
- 10 of 195 partitions cover ~36.9 hours (~1.54 diurnal cycles), which captures >1 full 24-hour cycle but not full multi-day/weekly seasonality.
- Azure 2019 vm_cpu_readings contains CPU telemetry only; dynamic RAM utilization time-series are unavailable, so static provisioned vm_memory_bucket values from vmtable.csv.gz are retained.
- Azure 2019 vmtable core/memory sizes are bucketed ('>24' -> 32 vCPU, '>64' -> 128 GB default lower-next-tier mapping).
- Azure 2019 and Azure 2020 SQLite remain strictly segregated and are never joined.
