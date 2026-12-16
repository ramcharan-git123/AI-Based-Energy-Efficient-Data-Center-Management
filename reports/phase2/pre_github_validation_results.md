# Final Pre-Git Workload and Stability Validation

Validation date: 2026-12-16. **Energy values below are simulator estimates, not measured facility energy.**

## Azure 2019 provenance and coverage

Ten of 195 Azure 2019 CPU-reading partitions (files 1-10) are locally available and validated; the processed expanded cohorts use all ten. The audit streamed 100,000,000 rows over 446 complete five-minute timestamps (37.0833 hours; 0-133,500 seconds). The raw schema is headerless `timestamp, vm_id, min_cpu, max_cpu, avg_cpu`. Nulls, invalid values, and duplicate `(timestamp, vm_id)` rows were all zero; all 357,750 observed VM IDs matched the 2,695,548-row vmtable. The vmtable SHA-256 is `e8c9a0ab0e06b4322747147b49f8b44c07cf017327a150a92b6fb95aab8de3e5`. Azure 2019 has CPU telemetry only; RAM utilization is not measured, and static provisioned RAM sizing is from vmtable buckets.

| Partition | Rows | Timestamp range (s) | SHA-256 |
|---:|---:|---:|---|
| 1 | 10,000,000 | 0-13200 | `010c375e5e69624c300a2dad1460762364b89b8ca030e1de05dcd808e9d7032a` |
| 2 | 10,000,000 | 13200-26400 | `26d03dee50b36ae4d572d17206431905b3ebb18faa9851efb985d2239eb43389` |
| 3 | 10,000,000 | 26400-39900 | `497c73bf85d026286b113d62e4a775637c7c9792ccfd406cc9b74c077f185637` |
| 4 | 10,000,000 | 39900-53100 | `a446be62063e7ae4c2742bac592fb486c04fb5c2004e742c663b154964f443da` |
| 5 | 10,000,000 | 53100-66600 | `91b1a7648c98d845387173bbccd645271f0600134faa38c1996855ecb411c269` |
| 6 | 10,000,000 | 66600-80100 | `4a833ef372af04db5122572ec435e8107f915c11c7c9c6e086c9ec567969eed0` |
| 7 | 10,000,000 | 80100-93600 | `49433ca91af5c26b9121d266c00cd45c69c2c6a36ed58ce4b333fd499f938f3b` |
| 8 | 10,000,000 | 93600-106800 | `9b3a3cfc4741808c01865ab01f12b5818c9afa4b1884f0f8331fdeec4ee43633` |
| 9 | 10,000,000 | 106800-120000 | `4a75b4ff577bd417b1c1ce4e6138a3f15e4af1fb75d0284b5e5e0754de9fd79b` |
| 10 | 10,000,000 | 120000-133500 | `ef3388fb670b2b159f6407520a77aa4d35e8d6906abd12f76a9e40afca35d910` |

| Processed cohort | VM/row count | Parquet SHA-256 | Sampling and limitations |
|---|---:|---|---|
| A representative | 300 / 126,487 | `b0f56ebb170d137ae8c94049d07dd9760128829cc65963050b632759f2e54cce` | Stratified by category/core/RAM sizing; CPU trace retained. |
| B high-CPU/bursty | 200 / 88,034 | `fcd6898a7f926758f81b5421150c22e4445818352e1617fb3e5a2433366393f9` | 100 sustained-high + 100 bursty VMs; selected using training rows through step 244 only; CPU unscaled. |

Cohort B selection cutoff is step 244 with a six-step purge; suggested validation begins at 251. Actual shared split boundaries are training 3-299, validation 306-368, test 375-439, with a six-step gap. The source covers only ~1.54 days, not the full 30-day, 195-partition trace.

## Experimental conditions and objective

Azure validation/test used seeds 42-46, 22 modeled hosts (56 CPU cores/192 GB RAM), 150 VMs sampled per seed from each cohort, 18 five-minute simulation steps, and 0.85 P90 headroom. Seven methods were run on identical seed-specific workload traces, VM samples, host constraints, and duration. Results are simulator estimates using the project's existing energy calculation.

The objective requires zero CPU and RAM host-step SLA events before energy can be considered feasible. Among feasible results, comparison is lexicographic by mean energy, migrations, host transitions, active hosts, and decision time. SLA-violating energy reductions are diagnostic only.

## Validation-only migration-factor sweep

Candidates were 1.25, 2.0, 2.5, 3.0, 3.5, 4.0, and 5.0. Every candidate had zero SLA events across all five seeds in both cohorts (10/10 cohort-seed pairs). Selection therefore minimized equal-cohort-weighted mean energy; migration/transition counts were tie-breakers. **The selected factor is 2.5.** Only validation runs informed the selection; the held-out test was run after this setting was frozen.

| Factor | Cohort A energy (kWh) | Cohort B energy (kWh) | Equal-cohort energy (kWh) | Mean migrations | Mean transitions | SLA pairs | Cohort A experiment | Cohort B experiment |
|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1.25 | 1.51006 | 2.11502 | 1.81254 | 118.40 | 15.20 | 10/10 | `85df01cf-2aaa-4971-bb70-3abe9bdccc09` | `8d4aa3a1-8b93-405c-ae45-83763c5bd811` |
| 2.00 | 1.48528 | 2.10908 | 1.79718 | 106.10 | 15.20 | 10/10 | `7495fc07-f2c5-4f5e-a633-7e69e07529b0` | `a9861e4f-1fff-4c45-8338-924a964b9876` |
| 2.50 | 1.48350 | 2.10908 | 1.79629 | 104.70 | 15.20 | 10/10 | `1a6d9edf-8c14-43e9-aa33-40045ea7b89a` | `77af7ba2-ebe8-45ca-a9d3-ee5f93ce08f1` |
| 3.00 | 1.49304 | 2.10908 | 1.80106 | 103.20 | 15.20 | 10/10 | `d891a029-301d-4fd4-ad54-0172e95867b2` | `fd2bcfd3-d3ce-45a6-933b-a41c10568f02` |
| 3.50 | 1.93018 | 2.10908 | 2.01963 | 79.20 | 11.80 | 10/10 | `391e00f3-09c2-41b4-aeb7-aa8f1fc448ca` | `a8aed3cd-f2a4-4e48-8af9-f7fab8a08752` |
| 4.00 | 2.22428 | 2.10908 | 2.16668 | 65.10 | 9.70 | 10/10 | `0993e698-9600-4309-a552-0c68f34b68b0` | `d154b9cb-e2c5-46b8-8504-788bd26234cc` |
| 5.00 | 2.38204 | 2.31506 | 2.34855 | 52.30 | 7.70 | 10/10 | `01b4c102-95d6-461e-b4a9-7bb9bd57ea1e` | `df59331f-6751-4c43-92cc-c80819c01856` |

At 2.5, equal-cohort mean energy was 1.79629 kWh vs 1.80106 kWh at 3.0 (0.265% lower), while average migrations were 104.7 vs 103.2 (1.45% higher). Versus 1.25, energy was 0.90% lower and migrations 11.57% lower. The energy margin over 3.0 is small; factors 2.0-3.0 were close, and higher settings reduced migrations but raised energy and active-host count on the representative cohort. This is a local validation choice, not a universal optimum.

## Held-out Azure test (selected factor 2.5)

After selection, one all-seven-method test experiment per cohort used seeds 42-46 on steps 375-392. Every method recorded zero total, CPU, and RAM SLA events in both test cohorts.

| Cohort / method | Energy kWh (mean +/- SD [min-max]) | SLA total / CPU / RAM | Migrations (mean +/- SD) | Transitions | Active hosts | CPU / RAM utilization | Planner ms/run (mean +/- SD) |
|---|---:|---:|---:|---:|---:|---:|---:|
| azure_2019_expanded_cohort_a / StaticAllocation | 2.4605 +/- 0.0480 [2.4077-2.5299] | 0.00 / 0.00 / 0.00 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 22.00 +/- 0.00 | 2.81% / 29.71% | 0.00 +/- 0.00 |
| azure_2019_expanded_cohort_a / First Fit Decreasing (FFD) | 1.4854 +/- 0.0401 [1.4512-1.5535] | 0.00 / 0.00 / 0.00 | 179.00 +/- 16.96 | 15.00 +/- 0.00 | 7.00 +/- 0.00 | 8.82% / 93.37% | 8.53 +/- 4.29 |
| azure_2019_expanded_cohort_a / Best Fit Decreasing (BFD) | 1.4591 +/- 0.0413 [1.4068-1.5216] | 0.00 / 0.00 / 0.00 | 131.60 +/- 12.93 | 15.00 +/- 0.00 | 7.00 +/- 0.00 | 8.82% / 93.37% | 12.18 +/- 5.48 |
| azure_2019_expanded_cohort_a / Threshold-Based Consolidation | 1.4560 +/- 0.0447 [1.4043-1.5262] | 0.00 / 0.00 / 0.00 | 102.20 +/- 0.45 | 15.00 +/- 0.00 | 7.00 +/- 0.00 | 8.82% / 93.37% | 9.13 +/- 4.07 |
| azure_2019_expanded_cohort_a / Predictive Energy-Aware (Original) | 1.4532 +/- 0.0194 [1.4211-1.4690] | 0.00 / 0.00 / 0.00 | 116.20 +/- 13.14 | 15.00 +/- 0.00 | 7.00 +/- 0.00 | 8.82% / 93.37% | 10.04 +/- 2.41 |
| azure_2019_expanded_cohort_a / Predictive Energy-Aware (Proposed) | 1.4414 +/- 0.0249 [1.4140-1.4679] | 0.00 / 0.00 / 0.00 | 102.40 +/- 2.19 | 15.00 +/- 0.00 | 7.00 +/- 0.00 | 8.82% / 93.37% | 8.85 +/- 3.01 |
| azure_2019_expanded_cohort_a / Predictive Energy-Aware (Legacy) | 1.4532 +/- 0.0194 [1.4211-1.4690] | 0.00 / 0.00 / 0.00 | 116.20 +/- 13.14 | 15.00 +/- 0.00 | 7.00 +/- 0.00 | 8.82% / 93.37% | 8.55 +/- 3.18 |
| azure_2019_expanded_cohort_b / StaticAllocation | 3.8228 +/- 0.0583 [3.7430-3.8869] | 0.00 / 0.00 / 0.00 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 22.00 +/- 0.00 | 9.98% / 26.43% | 0.00 +/- 0.00 |
| azure_2019_expanded_cohort_b / First Fit Decreasing (FFD) | 2.0926 +/- 0.0684 [2.0417-2.2121] | 0.00 / 0.00 / 0.00 | 185.00 +/- 55.55 | 15.80 +/- 0.45 | 6.20 +/- 0.45 | 35.48% / 94.01% | 5.46 +/- 2.84 |
| azure_2019_expanded_cohort_b / Best Fit Decreasing (BFD) | 2.0914 +/- 0.0936 [2.0106-2.2238] | 0.00 / 0.00 / 0.00 | 125.80 +/- 13.27 | 15.60 +/- 0.55 | 6.40 +/- 0.55 | 34.45% / 91.16% | 11.31 +/- 5.70 |
| azure_2019_expanded_cohort_b / Threshold-Based Consolidation | 2.0517 +/- 0.0896 [2.0003-2.2093] | 0.00 / 0.00 / 0.00 | 107.20 +/- 3.49 | 15.80 +/- 0.45 | 6.20 +/- 0.45 | 35.48% / 94.01% | 2.19 +/- 0.12 |
| azure_2019_expanded_cohort_b / Predictive Energy-Aware (Original) | 2.0577 +/- 0.0893 [2.0007-2.2150] | 0.00 / 0.00 / 0.00 | 117.40 +/- 12.88 | 15.80 +/- 0.45 | 6.20 +/- 0.45 | 35.48% / 94.01% | 8.24 +/- 1.07 |
| azure_2019_expanded_cohort_b / Predictive Energy-Aware (Proposed) | 2.0797 +/- 0.0929 [2.0007-2.2150] | 0.00 / 0.00 / 0.00 | 109.00 +/- 6.16 | 15.60 +/- 0.55 | 6.40 +/- 0.55 | 34.45% / 91.16% | 8.24 +/- 3.48 |
| azure_2019_expanded_cohort_b / Predictive Energy-Aware (Legacy) | 2.0577 +/- 0.0893 [2.0007-2.2150] | 0.00 / 0.00 / 0.00 | 117.40 +/- 12.88 | 15.80 +/- 0.45 | 6.20 +/- 0.45 | 35.48% / 94.01% | 6.53 +/- 1.83 |

| Cohort | P50 MAE (CPU percentage points) | P90 empirical coverage |
|---|---:|---:|
| azure_2019_expanded_cohort_a | 1.383 +/- 0.086 | 97.13% +/- 0.43% |
| azure_2019_expanded_cohort_b | 5.734 +/- 0.262 | 83.05% +/- 1.05% |

On Cohort A, Proposed used 1.44140 kWh vs Original/Legacy 1.45322 (0.81% less), with 11.86% fewer migrations and the same 7.0 active-host mean. On Cohort B, Proposed used 2.07972 kWh vs Original/Legacy 2.05772 (1.07% more) and vs Threshold 2.05174 (1.36% more); it did use 7.16% fewer migrations than Original/Legacy. Thus Proposed regressed on energy in the high-CPU/bursty held-out cohort; it did not win every comparison. Cohort B P90 coverage was 83.05%, below the nominal 90% target.


| Cohort | Comparison baseline | Proposed energy savings (%) | Proposed migration reduction (%) |
|---|---|---:|---:|
| azure_2019_expanded_cohort_a | StaticAllocation | +41.42% | n/a (zero baseline) |
| azure_2019_expanded_cohort_a | First Fit Decreasing (FFD) | +2.96% | +42.79% |
| azure_2019_expanded_cohort_a | Best Fit Decreasing (BFD) | +1.22% | +22.19% |
| azure_2019_expanded_cohort_a | Threshold-Based Consolidation | +1.01% | -0.20% |
| azure_2019_expanded_cohort_a | Predictive Energy-Aware (Original) | +0.81% | +11.88% |
| azure_2019_expanded_cohort_a | Predictive Energy-Aware (Legacy) | +0.81% | +11.88% |
| azure_2019_expanded_cohort_b | StaticAllocation | +45.60% | n/a (zero baseline) |
| azure_2019_expanded_cohort_b | First Fit Decreasing (FFD) | +0.62% | +41.08% |
| azure_2019_expanded_cohort_b | Best Fit Decreasing (BFD) | +0.56% | +13.35% |
| azure_2019_expanded_cohort_b | Threshold-Based Consolidation | -1.36% | -1.68% |
| azure_2019_expanded_cohort_b | Predictive Energy-Aware (Original) | -1.07% | +7.16% |
| azure_2019_expanded_cohort_b | Predictive Energy-Aware (Legacy) | -1.07% | +7.16% |

Positive energy values mean Proposed used less energy; negative values mean a regression. Positive migration values mean fewer migrations; negative values mean more. All paired methods had zero CPU/RAM SLA events in these two held-out windows.

## Workload stress scenarios

Every scenario used seeds 42-46, all seven methods, 18 five-minute steps, and the same input trace and selected VM cohort per seed across all methods. Synthetic/manual cases are designed simulation scenarios, not measured Azure workloads.

| Scenario | Workload definition | Sample / hosts | Host capacity |
|---|---|---:|---|
| Normal | Seeded synthetic, nominal | 24 / 6 | 56 CPU / 192 GB RAM |
| High CPU | 30 manual VMs, 8 vCPU/8 GB, 55% CPU, high regime; 24 sampled | 24 / 4 | 56 CPU / 192 GB RAM |
| High RAM | 30 manual VMs, 2 vCPU/32 GB, 25% CPU; 24 sampled | 24 / 8 | 56 CPU / 128 GB RAM |
| Bursty | Seeded synthetic, existing bursty regime | 24 / 6 | 56 CPU / 192 GB RAM |
| Sudden increase | 30 manual VMs, 8 vCPU/8 GB; CPU rises 15% to 80% at step 8; 24 sampled | 24 / 4 | 56 CPU / 192 GB RAM |
| Low consolidation | Seeded synthetic, existing low regime | 24 / 6 | 56 CPU / 192 GB RAM |

The table reports energy, SLA counts, migrations, transitions, active hosts, CPU/RAM utilization, and planner time over the five seeds. Prediction accuracy is measured for the Azure CPU telemetry cohorts; it is not applicable to synthetic/manual traces because those have no measured CPU targets.

| Cohort / method | Experiment ID | Energy kWh (mean +/- SD [min-max]) | SLA total / CPU / RAM | Migrations (mean +/- SD) | Transitions | Active hosts | CPU / RAM utilization | Planner ms/run (mean +/- SD) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| normal / StaticAllocation | 188f0520-27bb-4f5f-a94d-106f658686bd | 0.8809 +/- 0.0636 [0.8268-0.9834] | 0.00 / 0.00 / 0.00 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 6.00 +/- 0.00 | 6.31% / 25.69% | 0.00 +/- 0.00 |
| normal / First Fit Decreasing (FFD) | 188f0520-27bb-4f5f-a94d-106f658686bd | 0.5066 +/- 0.0303 [0.4878-0.5580] | 0.00 / 0.00 / 0.00 | 21.00 +/- 5.39 | 4.00 +/- 0.00 | 2.00 +/- 0.00 | 18.91% / 77.08% | 0.55 +/- 0.07 |
| normal / Best Fit Decreasing (BFD) | 188f0520-27bb-4f5f-a94d-106f658686bd | 0.5054 +/- 0.0283 [0.4863-0.5519] | 0.00 / 0.00 / 0.00 | 16.00 +/- 0.00 | 4.00 +/- 0.00 | 2.00 +/- 0.00 | 18.91% / 77.08% | 0.80 +/- 0.20 |
| normal / Threshold-Based Consolidation | 188f0520-27bb-4f5f-a94d-106f658686bd | 0.5055 +/- 0.0282 [0.4868-0.5519] | 0.00 / 0.00 / 0.00 | 16.00 +/- 0.00 | 4.00 +/- 0.00 | 2.00 +/- 0.00 | 18.91% / 77.08% | 0.42 +/- 0.18 |
| normal / Predictive Energy-Aware (Original) | 188f0520-27bb-4f5f-a94d-106f658686bd | 0.5050 +/- 0.0286 [0.4845-0.5519] | 0.00 / 0.00 / 0.00 | 16.20 +/- 0.45 | 4.00 +/- 0.00 | 2.00 +/- 0.00 | 18.91% / 77.08% | 1.11 +/- 0.21 |
| normal / Predictive Energy-Aware (Proposed) | 188f0520-27bb-4f5f-a94d-106f658686bd | 0.5050 +/- 0.0286 [0.4845-0.5519] | 0.00 / 0.00 / 0.00 | 16.20 +/- 0.45 | 4.00 +/- 0.00 | 2.00 +/- 0.00 | 18.91% / 77.08% | 1.35 +/- 0.51 |
| normal / Predictive Energy-Aware (Legacy) | 188f0520-27bb-4f5f-a94d-106f658686bd | 0.5050 +/- 0.0286 [0.4845-0.5519] | 0.00 / 0.00 / 0.00 | 16.20 +/- 0.45 | 4.00 +/- 0.00 | 2.00 +/- 0.00 | 18.91% / 77.08% | 1.11 +/- 0.22 |
| high_cpu / StaticAllocation | 7178a1aa-5e75-48df-8a69-3cafef015953 | 2.3285 +/- 0.0000 [2.3285-2.3285] | 0.00 / 0.00 / 0.00 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 4.00 +/- 0.00 | 84.86% / 25.00% | 0.00 +/- 0.00 |
| high_cpu / First Fit Decreasing (FFD) | 7178a1aa-5e75-48df-8a69-3cafef015953 | 2.3285 +/- 0.0000 [2.3285-2.3285] | 0.00 / 0.00 / 0.00 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 4.00 +/- 0.00 | 84.86% / 25.00% | 0.69 +/- 0.03 |
| high_cpu / Best Fit Decreasing (BFD) | 7178a1aa-5e75-48df-8a69-3cafef015953 | 2.3285 +/- 0.0000 [2.3285-2.3285] | 0.00 / 0.00 / 0.00 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 4.00 +/- 0.00 | 84.86% / 25.00% | 1.13 +/- 0.06 |
| high_cpu / Threshold-Based Consolidation | 7178a1aa-5e75-48df-8a69-3cafef015953 | 2.3285 +/- 0.0000 [2.3285-2.3285] | 0.00 / 0.00 / 0.00 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 4.00 +/- 0.00 | 84.86% / 25.00% | 0.62 +/- 0.15 |
| high_cpu / Predictive Energy-Aware (Original) | 7178a1aa-5e75-48df-8a69-3cafef015953 | 2.3285 +/- 0.0000 [2.3285-2.3285] | 0.00 / 0.00 / 0.00 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 4.00 +/- 0.00 | 84.86% / 25.00% | 1.12 +/- 0.02 |
| high_cpu / Predictive Energy-Aware (Proposed) | 7178a1aa-5e75-48df-8a69-3cafef015953 | 2.3285 +/- 0.0000 [2.3285-2.3285] | 0.00 / 0.00 / 0.00 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 4.00 +/- 0.00 | 84.86% / 25.00% | 1.43 +/- 0.46 |
| high_cpu / Predictive Energy-Aware (Legacy) | 7178a1aa-5e75-48df-8a69-3cafef015953 | 2.3285 +/- 0.0000 [2.3285-2.3285] | 0.00 / 0.00 / 0.00 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 4.00 +/- 0.00 | 84.86% / 25.00% | 1.37 +/- 0.50 |
| high_ram / StaticAllocation | f910c2ad-4e27-4789-9d11-a1044a3219ad | 0.8850 +/- 0.0000 [0.8850-0.8850] | 0.00 / 0.00 / 0.00 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 8.00 +/- 0.00 | 2.68% / 75.00% | 0.00 +/- 0.00 |
| high_ram / First Fit Decreasing (FFD) | f910c2ad-4e27-4789-9d11-a1044a3219ad | 0.7516 +/- 0.0000 [0.7516-0.7516] | 0.00 / 0.00 / 0.00 | 6.00 +/- 0.00 | 2.00 +/- 0.00 | 6.00 +/- 0.00 | 3.57% / 100.00% | 0.74 +/- 0.11 |
| high_ram / Best Fit Decreasing (BFD) | f910c2ad-4e27-4789-9d11-a1044a3219ad | 0.7516 +/- 0.0000 [0.7516-0.7516] | 0.00 / 0.00 / 0.00 | 6.00 +/- 0.00 | 2.00 +/- 0.00 | 6.00 +/- 0.00 | 3.57% / 100.00% | 0.75 +/- 0.05 |
| high_ram / Threshold-Based Consolidation | f910c2ad-4e27-4789-9d11-a1044a3219ad | 0.7516 +/- 0.0000 [0.7516-0.7516] | 0.00 / 0.00 / 0.00 | 6.00 +/- 0.00 | 2.00 +/- 0.00 | 6.00 +/- 0.00 | 3.57% / 100.00% | 0.85 +/- 0.04 |
| high_ram / Predictive Energy-Aware (Original) | f910c2ad-4e27-4789-9d11-a1044a3219ad | 0.7516 +/- 0.0000 [0.7516-0.7516] | 0.00 / 0.00 / 0.00 | 6.00 +/- 0.00 | 2.00 +/- 0.00 | 6.00 +/- 0.00 | 3.57% / 100.00% | 1.08 +/- 0.06 |
| high_ram / Predictive Energy-Aware (Proposed) | f910c2ad-4e27-4789-9d11-a1044a3219ad | 0.7516 +/- 0.0000 [0.7516-0.7516] | 0.00 / 0.00 / 0.00 | 6.00 +/- 0.00 | 2.00 +/- 0.00 | 6.00 +/- 0.00 | 3.57% / 100.00% | 1.17 +/- 0.08 |
| high_ram / Predictive Energy-Aware (Legacy) | f910c2ad-4e27-4789-9d11-a1044a3219ad | 0.7516 +/- 0.0000 [0.7516-0.7516] | 0.00 / 0.00 / 0.00 | 6.00 +/- 0.00 | 2.00 +/- 0.00 | 6.00 +/- 0.00 | 3.57% / 100.00% | 1.12 +/- 0.05 |
| bursty / StaticAllocation | c53a357b-5c60-4fa9-ab7d-e28a4df4af80 | 0.8939 +/- 0.0641 [0.8411-0.9967] | 0.00 / 0.00 / 0.00 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 6.00 +/- 0.00 | 6.60% / 25.69% | 0.00 +/- 0.00 |
| bursty / First Fit Decreasing (FFD) | c53a357b-5c60-4fa9-ab7d-e28a4df4af80 | 0.5144 +/- 0.0317 [0.4924-0.5682] | 0.00 / 0.00 / 0.00 | 21.00 +/- 5.39 | 4.00 +/- 0.00 | 2.00 +/- 0.00 | 19.82% / 77.08% | 0.57 +/- 0.11 |
| bursty / Best Fit Decreasing (BFD) | c53a357b-5c60-4fa9-ab7d-e28a4df4af80 | 0.5129 +/- 0.0292 [0.4924-0.5612] | 0.00 / 0.00 / 0.00 | 16.00 +/- 0.00 | 4.00 +/- 0.00 | 2.00 +/- 0.00 | 19.82% / 77.08% | 0.76 +/- 0.14 |
| bursty / Threshold-Based Consolidation | c53a357b-5c60-4fa9-ab7d-e28a4df4af80 | 0.5130 +/- 0.0292 [0.4924-0.5612] | 0.00 / 0.00 / 0.00 | 16.00 +/- 0.00 | 4.00 +/- 0.00 | 2.00 +/- 0.00 | 19.82% / 77.08% | 0.42 +/- 0.12 |
| bursty / Predictive Energy-Aware (Original) | c53a357b-5c60-4fa9-ab7d-e28a4df4af80 | 0.5126 +/- 0.0295 [0.4924-0.5612] | 0.00 / 0.00 / 0.00 | 16.20 +/- 0.45 | 4.00 +/- 0.00 | 2.00 +/- 0.00 | 19.82% / 77.08% | 1.14 +/- 0.18 |
| bursty / Predictive Energy-Aware (Proposed) | c53a357b-5c60-4fa9-ab7d-e28a4df4af80 | 0.5126 +/- 0.0295 [0.4924-0.5612] | 0.00 / 0.00 / 0.00 | 16.20 +/- 0.45 | 4.00 +/- 0.00 | 2.00 +/- 0.00 | 19.82% / 77.08% | 1.11 +/- 0.11 |
| bursty / Predictive Energy-Aware (Legacy) | c53a357b-5c60-4fa9-ab7d-e28a4df4af80 | 0.5126 +/- 0.0295 [0.4924-0.5612] | 0.00 / 0.00 / 0.00 | 16.20 +/- 0.45 | 4.00 +/- 0.00 | 2.00 +/- 0.00 | 19.82% / 77.08% | 1.07 +/- 0.18 |
| sudden_increase / StaticAllocation | 41bfed42-1b05-4cbd-9136-25c022c71508 | 1.5003 +/- 0.0000 [1.5003-1.5003] | 0.00 / 0.00 / 0.00 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 4.00 +/- 0.00 | 53.10% / 25.00% | 0.00 +/- 0.00 |
| sudden_increase / First Fit Decreasing (FFD) | 41bfed42-1b05-4cbd-9136-25c022c71508 | 1.5806 +/- 0.0000 [1.5806-1.5806] | 1.00 / 1.00 / 0.00 | 8.00 +/- 0.00 | 1.00 +/- 0.00 | 3.00 +/- 0.00 | 70.79% / 33.33% | 0.47 +/- 0.04 |
| sudden_increase / Best Fit Decreasing (BFD) | 41bfed42-1b05-4cbd-9136-25c022c71508 | 1.5806 +/- 0.0000 [1.5806-1.5806] | 1.00 / 1.00 / 0.00 | 8.00 +/- 0.00 | 1.00 +/- 0.00 | 3.00 +/- 0.00 | 70.79% / 33.33% | 0.58 +/- 0.08 |
| sudden_increase / Threshold-Based Consolidation | 41bfed42-1b05-4cbd-9136-25c022c71508 | 1.5578 +/- 0.0000 [1.5578-1.5578] | 2.00 / 2.00 / 0.00 | 10.00 +/- 0.00 | 2.00 +/- 0.00 | 3.61 +/- 0.00 | 56.83% / 28.24% | 0.42 +/- 0.07 |
| sudden_increase / Predictive Energy-Aware (Original) | 41bfed42-1b05-4cbd-9136-25c022c71508 | 1.4831 +/- 0.0000 [1.4831-1.4831] | 2.00 / 2.00 / 0.00 | 12.00 +/- 0.00 | 2.00 +/- 0.00 | 3.61 +/- 0.00 | 56.83% / 28.24% | 0.76 +/- 0.02 |
| sudden_increase / Predictive Energy-Aware (Proposed) | 41bfed42-1b05-4cbd-9136-25c022c71508 | 1.4831 +/- 0.0000 [1.4831-1.4831] | 2.00 / 2.00 / 0.00 | 12.00 +/- 0.00 | 2.00 +/- 0.00 | 3.61 +/- 0.00 | 56.83% / 28.24% | 0.82 +/- 0.07 |
| sudden_increase / Predictive Energy-Aware (Legacy) | 41bfed42-1b05-4cbd-9136-25c022c71508 | 1.4831 +/- 0.0000 [1.4831-1.4831] | 2.00 / 2.00 / 0.00 | 12.00 +/- 0.00 | 2.00 +/- 0.00 | 3.61 +/- 0.00 | 56.83% / 28.24% | 0.84 +/- 0.13 |
| low_consolidation / StaticAllocation | 3365b29e-3da2-4321-a408-8eebdb5b823e | 0.6936 +/- 0.0364 [0.6628-0.7522] | 0.00 / 0.00 / 0.00 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 6.00 +/- 0.00 | 3.15% / 25.69% | 0.00 +/- 0.00 |
| low_consolidation / First Fit Decreasing (FFD) | 3365b29e-3da2-4321-a408-8eebdb5b823e | 0.4071 +/- 0.0202 [0.3933-0.4420] | 0.00 / 0.00 / 0.00 | 21.00 +/- 5.39 | 4.00 +/- 0.00 | 2.00 +/- 0.00 | 9.46% / 77.08% | 0.53 +/- 0.06 |
| low_consolidation / Best Fit Decreasing (BFD) | 3365b29e-3da2-4321-a408-8eebdb5b823e | 0.4088 +/- 0.0264 [0.3933-0.4550] | 0.00 / 0.00 / 0.00 | 16.00 +/- 0.00 | 4.00 +/- 0.00 | 2.00 +/- 0.00 | 9.46% / 77.08% | 0.77 +/- 0.17 |
| low_consolidation / Threshold-Based Consolidation | 3365b29e-3da2-4321-a408-8eebdb5b823e | 0.4091 +/- 0.0261 [0.3933-0.4550] | 0.00 / 0.00 / 0.00 | 16.00 +/- 0.00 | 4.00 +/- 0.00 | 2.00 +/- 0.00 | 9.46% / 77.08% | 0.61 +/- 0.13 |
| low_consolidation / Predictive Energy-Aware (Original) | 3365b29e-3da2-4321-a408-8eebdb5b823e | 0.4114 +/- 0.0244 [0.3927-0.4541] | 0.00 / 0.00 / 0.00 | 22.60 +/- 4.45 | 4.00 +/- 0.00 | 2.00 +/- 0.00 | 9.46% / 77.08% | 1.13 +/- 0.19 |
| low_consolidation / Predictive Energy-Aware (Proposed) | 3365b29e-3da2-4321-a408-8eebdb5b823e | 0.4123 +/- 0.0262 [0.3927-0.4582] | 0.00 / 0.00 / 0.00 | 20.60 +/- 3.58 | 4.00 +/- 0.00 | 2.00 +/- 0.00 | 9.46% / 77.08% | 1.18 +/- 0.20 |
| low_consolidation / Predictive Energy-Aware (Legacy) | 3365b29e-3da2-4321-a408-8eebdb5b823e | 0.4114 +/- 0.0244 [0.3927-0.4541] | 0.00 / 0.00 / 0.00 | 22.60 +/- 4.45 | 4.00 +/- 0.00 | 2.00 +/- 0.00 | 9.46% / 77.08% | 1.17 +/- 0.22 |

The sudden increase caused mean CPU SLA counts of 2 for Proposed, Original, Legacy, and Threshold, 1 for FFD/BFD, and 0 for Static; therefore, lower energy for the other methods is not a feasible win under the stated objective. High CPU reached 84.86% mean CPU utilization with no event, close to the 85% headroom target. High RAM reached 100% RAM utilization with no over-capacity event, leaving no modeled RAM reserve. In the low-load scenario Proposed used 0.41226 kWh vs FFD 0.40706 and Threshold 0.40914; fewer migrations did not imply lower energy.

## Dashboard, API, and restart persistence

The app was started using `scripts/run_phase2_single_worker.ps1`. Dataset API/UI indicated both expanded Azure 2019 cohorts supported, Azure 2020 present but unsupported due 352 ambiguous `vmTypeId` shapes without `machineId`, and Google Borg unavailable without a validated converter. Seven-method synthetic benchmark `893c8fb8-0a42-4759-85ba-9d66aa836322` completed through the API. After stopping the exact backend PID and restarting with the same script, the same experiment metrics, seven-chart report, six research references, and history record were retrieved. The browser showed the persisted scenario in Experiment History and its JSON report in Reports.

## Limitations and reproducibility

- Energy is modeled from SPECpower and assumed transition/migration costs; no facility meter readings are present.
- Azure 2019 has CPU telemetry and static bucketed RAM sizing only.
- Ten partitions cover only 37.08 hours. This is not a full-trace or long-horizon generalization claim.
- The 2.5 factor is narrowly better than 3.0 on validation, and is worse than simpler methods in some stress/test conditions.
- High-CPU cohort P90 coverage is under target; sudden workload increases produce CPU SLA events for non-static methods in this configuration.
- Azure 2020 and Google Borg remain unsupported under the stated ambiguity/converter criteria.

Per-seed results, metric distributions, dataset fingerprints, manual workload definitions, and configurations remain in `reports/experiments/history/*.json`. The machine-readable summary is `pre_github_validation_results.json`. Historical three-partition experiment records and reports were not overwritten.
