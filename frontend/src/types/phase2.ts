export interface Phase2FeatureVector {
  avg_cpu: number;
  min_cpu: number;
  max_cpu: number;
  avg_cpu_lag_1: number;
  avg_cpu_lag_2: number;
  avg_cpu_lag_3: number;
  avg_cpu_roll_min_3: number;
  avg_cpu_roll_max_3: number;
  avg_cpu_roll_mean_3: number;
  avg_cpu_roll_std_3: number;
  avg_cpu_roll_min_6: number;
  avg_cpu_roll_max_6: number;
  avg_cpu_roll_mean_6: number;
  avg_cpu_roll_std_6: number;
  cpu_delta_1: number;
  cpu_spread: number;
  peak_to_avg_ratio: number;
}

export interface Phase2Status {
  status: 'ready' | 'unavailable';
  models_ready: boolean;
  forecasting_ready: boolean;
  anomaly_reference_available: boolean;
  anomaly_detector_fitted: boolean;
  supported_horizons: number[];
  supported_optimizers: string[];
  available_horizons: number[];
  unavailable_horizons: number[];
  expected_feature_count: number;
  expected_feature_cols: string[];
  models_dir: string;
  anomaly_reference_path: string;
  errors: Record<string, string>;
  anomaly_error: string | null;
  bundles: Record<string, unknown>;
}

export interface CalibratedInterval {
  method: string;
  nominal_coverage: number;
  point_cpu_pct: number;
  lower_cpu_pct: number;
  upper_cpu_pct: number;
  width_cpu_pct: number;
  q_hat: number | null;
  is_infinite_conformal_fallback: boolean;
  n_calibration_samples: number;
  n_calibration_timestamps: number;
  raw_lower_cpu_pct: number | null;
  raw_upper_cpu_pct: number | null;
}

export interface Phase2ForecastResponse {
  horizon_steps: number;
  horizon_minutes: number;
  prediction_target: string;
  is_model_prediction: boolean;
  is_measured_future_energy: boolean;
  point_forecast_cpu_pct: number;
  raw_point_forecast_cpu_pct: number;
  intervals: Record<string, CalibratedInterval>;
  model_info: Record<string, unknown>;
  calibration_info: Record<string, unknown>;
  feature_metadata: Record<string, unknown>;
  prediction_notice: string;
}

export interface Phase2AnomalyResponse {
  anomaly_score: number | null;
  anomaly_severity: number;
  threshold: number | null;
  is_infinite_threshold_fallback: boolean;
  is_anomaly: boolean;
  direction: string;
  signed_deviation: number | null;
  sufficient_history: boolean;
  score_semantics: string;
  is_probability: boolean;
  score_explanation: string;
  detector_info: Record<string, unknown>;
  feature_metadata: Record<string, unknown>;
  request_context: Record<string, unknown>;
}

export interface Phase2AnomalyRequest {
  features: Phase2FeatureVector;
  vm_id?: string | null;
  timestamp?: number | null;
  step_index?: number | null;
}

export interface Phase2HostSpec {
  host_id: string;
  cpu_capacity_cores: number;
  ram_capacity_gb: number;
  state: 'ACTIVE' | 'STARTING' | 'LOW_POWER' | 'STANDBY' | 'OFF';
  cpu_overcommit_ratio: number;
  hardware_profile: 'dell_r640' | 'supermicro_tr4' | 'dell_r760';
  assumed_standby_watts: number;
  assumed_low_power_watts: number;
}

export interface Phase2VMInput {
  vm_id: string;
  requested_cpu: number;
  requested_memory: number;
  current_cpu_utilization: number;
  assigned_host_id?: string | null;
  features?: Phase2FeatureVector | null;
}

export interface Phase2OptimizeRequest {
  method: string;
  step_index: number;
  time_step_seconds: number;
  cluster: {
    num_hosts: number;
    cpu_cores_per_host: number;
    ram_gb_per_host: number;
    cpu_overcommit_ratio: number;
    hardware_profile: 'dell_r640' | 'supermicro_tr4' | 'dell_r760';
    assumed_standby_watts: number;
    assumed_low_power_watts: number;
  };
  hosts?: Phase2HostSpec[] | null;
  vms: Phase2VMInput[];
  workload_steps?: Record<string, number>[] | null;
  use_live_phase2_signals: boolean;
  cpu_safety_margin: number;
  upper_threshold: number;
  lower_threshold: number;
  safety_parameter: number | null;
  interval_strategy: 'split_conformal' | 'cqr' | 'hybrid_anomaly_cqr';
  predictive_upper_bound_mode: 'uncalibrated_heuristic' | 'calibrated_upper';
  idle_target_state: 'STANDBY' | 'LOW_POWER' | 'OFF';
}

export interface Phase2OptimizeResponse {
  method: string;
  optimizer_name: string;
  simulation_only: boolean;
  physical_servers_modified: boolean;
  is_modeled_estimate: boolean;
  is_measured_energy: boolean;
  feasibility_summary: Record<string, unknown>;
  recommendations: Record<string, unknown>;
  cluster_state: {
    hosts: Array<Record<string, unknown>>;
    vm_placements: Array<Record<string, unknown>>;
  };
  metrics: Phase2OptimizeMetrics;
  sla_metrics: Record<string, unknown> | null;
  forecast_and_anomaly_context: Phase2ForecastAndAnomalyContext;
  disclaimers: Record<string, string>;
}

export interface Phase2ForecastAndAnomalyContext extends Record<string, unknown> {
  forecast_results?: Array<{
    vm_id: string;
    status: 'available' | 'unavailable';
    reason?: string;
    horizon_steps?: number;
    horizon_minutes?: number;
    point_forecast_cpu_pct?: number;
    selected_model?: string;
    intervals?: Record<
      string,
      {
        method: string;
        nominal_coverage: number;
        point_cpu_pct: number;
        lower_cpu_pct: number;
        upper_cpu_pct: number;
        width_cpu_pct: number;
        is_infinite_conformal_fallback: boolean;
      }
    >;
  }>;
  anomaly_results?: Array<{
    vm_id: string;
    status: 'available' | 'unavailable';
    reason?: string;
    anomaly_score?: number | null;
    anomaly_severity?: number;
    threshold?: number | null;
    is_anomaly?: boolean;
    direction?: string;
    score_semantics?: string;
    is_probability?: boolean;
    score_explanation?: string;
  }>;
  anomaly_detector_note?: string;
}

export interface Phase2OptimizeMetrics {
  active_hosts_after?: number;
  inactive_or_transitioning_hosts_after?: number;
  cumulative_energy_kwh?: number;
  migration_energy_kwh?: number;
  transition_energy_kwh?: number;
  [metric: string]: unknown;
}

export interface Phase2MigrationRequest {
  step_index: number;
  time_step_seconds: number;
  hosts: Phase2HostSpec[];
  vms: Phase2VMInput[];
  migrations: Array<{ vm_id: string; source_host_id: string; target_host_id: string; reason?: string }>;
  transitions: Array<{ host_id: string; target_state: 'ACTIVE' | 'STANDBY' | 'LOW_POWER' | 'OFF'; reason?: string }>;
  idle_target_state: 'STANDBY' | 'LOW_POWER' | 'OFF';
  cpu_safety_margin: number;
  cooldown_steps: number;
  last_migrated_step?: Record<string, number>;
  safe_demands?: Record<string, number> | null;
  invalid_forecast_vms?: string[];
}

export interface Phase2MigrationResponse {
  simulation_only: boolean;
  physical_servers_modified: boolean;
  execution_notice: string;
  step_index: number;
  safety_mechanisms_enforced: string[];
  migration_statistics: Record<string, unknown>;
  lifecycle_statistics: Record<string, unknown>;
  migration_events: Array<Record<string, unknown>>;
  lifecycle_events: Array<Record<string, unknown>>;
  energy_accounting: Record<string, unknown>;
  invariants: Record<string, unknown>;
  hosts: Array<Record<string, unknown>>;
  vm_placements: Array<Record<string, unknown>>;
}

export interface Phase2SLARequest {
  steps: Array<{
    step_index?: number;
    hosts: Phase2HostSpec[];
    vms: Array<{
      vm_id: string;
      host_id: string;
      requested_cpu: number;
      requested_memory?: number;
      realized_cpu_utilization: number;
    }>;
    migrated_vm_ids?: string[];
    host_anomaly_flags?: Record<string, boolean>;
  }>;
  total_energy_kwh: number;
  beta_mig: number;
  migration_duration_sec: number;
  time_step_seconds: number;
  beta_mig_sensitivity_grid: number[];
  hypothetical?: boolean;
}

export interface Phase2SLAResponse {
  is_simulation_evaluation: boolean;
  formulation: string;
  steps_recorded: number;
  measured_simulation_outcomes: Phase2MeasuredSLAOutcomes;
  assumption_dependent_and_derived_metrics: Phase2DerivedSLAMetrics;
  assumptions: Phase2SLAAssumptions;
  provenance: Record<string, unknown>;
}

export interface Phase2MeasuredSLAOutcomes {
  slatah_ratio?: number;
  slatah_pct?: number;
  cpu_overload_duration_sec?: number;
  total_active_host_seconds?: number;
  active_host_time_overloaded_pct?: number;
  active_hosts_evaluated?: number;
  overload_host_steps?: number;
  p95_host_cpu_utilization_pct?: number;
  p99_host_cpu_utilization_pct?: number;
  p95_positive_cpu_overload_excess_pct?: number;
  p99_positive_cpu_overload_excess_pct?: number;
  [metric: string]: unknown;
}

export interface Phase2DerivedSLAMetrics {
  pdm_ratio?: number;
  pdm_pct?: number;
  slav_ratio?: number;
  slav_pct?: number;
  esv_kwh?: number;
  migrations_recorded_for_pdm?: number;
  vms_with_positive_demand?: number;
  pdm_sensitivity?: Record<string, {
    beta_mig: number;
    pdm_ratio: number;
    pdm_pct: number;
    slav_ratio: number;
    slav_pct: number;
    esv_kwh: number;
  }>;
  [metric: string]: unknown;
}

export interface Phase2SLAAssumptions {
  beta_mig?: number;
  migration_duration_sec?: number;
  time_step_seconds?: number;
  beta_mig_sensitivity_grid?: number[];
  [assumption: string]: unknown;
}