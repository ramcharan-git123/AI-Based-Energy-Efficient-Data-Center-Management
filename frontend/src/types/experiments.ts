export interface DatasetAvailability {
  name: 'azure_2019_processed' | 'azure_2019_expanded_cohort_a' | 'azure_2019_expanded_cohort_b' | 'azure_2020_available' | 'google_borg' | 'synthetic';
  kind: 'real' | 'synthetic' | 'unavailable';
  available: boolean;
  supported: boolean;
  path: string | null;
  description: string;
  preprocessing_status: string;
  missing_reason: string | null;
}

export interface ExperimentRunRequest {
  dataset_name: 'azure_2019_processed' | 'azure_2019_expanded_cohort_a' | 'azure_2019_expanded_cohort_b' | 'azure_2020_available' | 'google_borg' | 'synthetic';
  dataset_version: string;
  scenario_label?: string | null;
  cluster_size: number;
  vm_count: number;
  simulation_steps: number;
  random_seed: number;
  evaluation_split?: 'validation' | 'test';
  time_step_seconds: number;
  host_cpu_capacity: number | null;
  host_memory_capacity: number | null;
  sla_target_headroom: number;
  workload_regime: 'nominal' | 'low' | 'high' | 'bursty' | 'volatile';
  migration_penalty_factor?: number;
  algorithms: string[];
  runs: number;
  manual_vms?: Array<{
    vm_id: string;
    vcpu: number;
    ram_gb: number;
    current_cpu_pct: number;
    historical_cpu_pct: number[];
  }> | null;
}

export interface ExperimentResult {
  experiment_id: string;
  status: 'completed' | 'partial_failure' | 'failed';
  started_at: string;
  completed_at: string;
  dataset: Record<string, unknown>;
  configuration: Record<string, unknown>;
  algorithms: Record<string, AlgorithmExperimentMetrics>;
  aggregate_statistics: Record<string, Record<string, { mean: number; std?: number; min?: number; max?: number }>>;
  step_timeseries: Record<string, Record<string, number[]>>;
  metadata: ExperimentMetadata;
  run_results: Record<string, unknown>[];
  insights: string[];
  limitations: string[];
}

export interface AlgorithmExperimentMetadata {
  decision_reason_counts?: Record<string, number>;
  runs_aggregated?: number;
}

export interface AlgorithmExperimentMetrics {
  [key: string]: number | string | AlgorithmExperimentMetadata | undefined;
  metadata?: AlgorithmExperimentMetadata;
}

export interface MetricDistribution {
  mean: number;
  std?: number;
  min?: number;
  max?: number;
}

export interface PredictionAccuracySummary {
  status: 'measured' | 'unavailable' | 'not_applicable' | string;
  source?: string;
  runs?: number;
  p50_mae_percentage_points?: MetricDistribution;
  p90_empirical_coverage?: MetricDistribution;
  reason?: string;
}

export interface ExperimentMetadata {
  prediction_accuracy?: PredictionAccuracySummary;
  [key: string]: unknown;
}
