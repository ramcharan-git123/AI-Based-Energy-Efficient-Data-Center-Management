# Dataset Validation and Quality Audit Report
**Generated At (UTC):** 2026-11-10T12:42:30.864081+00:00  
**Raw Dataset Directory (Read-Only):** `D:\Main el datasets`  

## 1. Dataset Isolation & Experimental Boundaries
- **Cross-Dataset Joining Prohibited:** `True`
- **Scientific Justification:** Azure 2020 uses anonymized integer IDs for VM packing experiments. Azure 2019 uses SHA-256 string hashes for workload telemetry. They represent different regions and timeframes and must NOT be merged.

## 2. Track A: Azure 2020 VM Allocation Packing Trace
- **File:** `packing_trace_zone_a_v1.sqlite` (172.73 MB)
- **Status:** `VALID`
- **Tables:**
  - `vm`: 5,559,800 rows, columns: ['vmId', 'tenantId', 'vmTypeId', 'priority', 'starttime', 'endtime']
  - `vmType`: 4,619 rows, columns: ['id', 'vmTypeId', 'machineId', 'core', 'memory', 'hdd', 'ssd', 'nic']
- **Normalized Core Range:** `[0.000962, 1.0]`
- **Normalized Memory Range:** `[0.000868, 1.0]`
- **Ratio Bounded in (0.0, 1.0]:** `True`
- **Quality Observations:**
  - ⚠️ Found 100000 VMs with negative start times (earliest: -7157.00h). These represent VMs active before the trace logging window began.
  - ⚠️ Found 87020 VMs with NULL end times. These represent long-running VMs that did not terminate before trace collection ended.

## 3. Track B: Azure 2019 VM CPU Time-Series Readings
- **Total Matching Files:** 3
- **Status:** `VALID`
- **5-Minute Sampling Interval Confirmed Across All Files:** `True`
- **Independently Validated Files:**
  - `trace_data_vm_cpu_readings_vm_cpu_readings-file-1-of-195.csv.gz` (816.59 MB) | start_ts: 0s, 5-min interval: True, valid: 100.0%
  - `trace_data_vm_cpu_readings_vm_cpu_readings-file-2-of-195.csv.gz` (817.11 MB) | start_ts: 13200s, 5-min interval: True, valid: 100.0%
  - `trace_data_vm_cpu_readings_vm_cpu_readings-file-3-of-195.csv.gz` (817.02 MB) | start_ts: 26400s, 5-min interval: True, valid: 100.0%
- **Deep Sample Audit (on `trace_data_vm_cpu_readings_vm_cpu_readings-file-1-of-195.csv.gz`):**
  - Records Audited: 100,000
  - Unique VMs in Sample: 100,000
  - Observed CPU Range: `[0.0, 99.63]%`
- **Quality Observations:**

## 4. Track C: SPECpower_ssj2008 Benchmark Results
- **File:** `power_ssj2008-results-20261110-051230.csv` (1.92 MB)
- **Status:** `VALID`
- **Verified Server Profiles:** 1,159
- **Hardware Vendors:** 62
- **All Peak Loads Exceed Idle:** `False`
- **All Idle Power Measurements Positive:** `True`
- **Top Hardware Vendors:**
  - **Hewlett Packard Enterprise:** 184 benchmark profiles
  - **Dell Inc.:** 131 benchmark profiles
  - **Lenovo Global Technology:** 128 benchmark profiles
  - **Fujitsu:** 119 benchmark profiles
  - **Acer Incorporated:** 81 benchmark profiles
  - **IBM Corporation:** 58 benchmark profiles
  - **Huawei Technologies Co., Ltd:** 57 benchmark profiles
  - **Hewlett-Packard Company:** 55 benchmark profiles
  - **Supermicro:** 40 benchmark profiles
  - **ASUSTeK Computer Inc.:** 28 benchmark profiles
