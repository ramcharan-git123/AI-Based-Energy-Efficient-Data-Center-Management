export interface DashboardSummaryResponse {
  simulated_energy_kwh: number;
  baseline_energy_kwh: number;
  energy_reduction_pct: number;
  active_hosts_mean: number;
  active_hosts_peak: number;
  total_hosts: number;
  sla_violation_count: number;
  sla_violation_magnitude: number;
  migration_count: number;
  transition_count: number;
  forecasting_model: string;
  forecasting_horizons_minutes: number[];
  cluster_hardware: string;
  simulated_duration_hours: number;
  total_steps: number;
  simulation_status: string;
  disclaimer: string;
}

export interface ModelRegressionMetrics {
  mae: number;
  rmse: number;
  r2: number;
  smape: number;
  smoothed_mape: number;
  mae_reduction_pct?: number | null;
  rmse_reduction_pct?: number | null;
}

export interface QuantileUncertaintyMetrics {
  picp_coverage_pct: number;
  mpiw_width: number;
  mean_pinball_loss: number;
  pinball_loss_p10: number;
  pinball_loss_p50: number;
  pinball_loss_p90: number;
}

export interface HorizonForecastingResult {
  horizon_steps: number;
  lead_time_minutes: number;
  split_sizes: {
    train: number;
    val: number;
    test: number;
  };
  models: Record<string, ModelRegressionMetrics>;
  quantile_uncertainty?: QuantileUncertaintyMetrics | null;
}

export interface ForecastingTimeSeriesPoint {
  step_index: number;
  y_true: number;
  persistence: number;
  linear_regression?: number | null;
  xgboost?: number | null;
  quantile_p50?: number | null;
  quantile_p10?: number | null;
  quantile_p90?: number | null;
}

export interface ForecastingResponse {
  metadata: Record<string, any>;
  horizons: Record<string, HorizonForecastingResult>;
  sample_trace: ForecastingTimeSeriesPoint[];
  selected_vm_id: string;
}

export interface SPECpowerLoadPoint {
  load_pct: number;
  watts: number;
  ssj_ops: number;
  ops_per_watt: number;
}

export interface EnergyProfileResponse {
  hardware_system: string;
  active_idle_watts: number;
  max_watts: number;
  standby_watts: number;
  load_curve: SPECpowerLoadPoint[];
  energy_breakdowns: Record<string, {
    active_running_kwh: number;
    standby_kwh: number;
    transition_kwh: number;
    migration_kwh: number;
    total_energy_kwh: number;
  }>;
  timeline: Record<string, number[]>;
  timeline_steps: number[];
}

export interface AlgorithmComparisonItem {
  algorithm_name: string;
  total_energy_kwh: number;
  energy_reduction_pct: number;
  sla_violation_count: number;
  sla_violation_magnitude: number;
  active_hosts_mean: number;
  active_hosts_peak: number;
  mean_cpu_utilization: number;
  peak_cpu_utilization: number;
  migration_count: number;
  transition_count: number;
  mean_execution_time_ms: number;
  total_execution_time_ms: number;
  scalarized_fitness: number;
  metadata?: Record<string, any>;
}

export interface OptimizationResponse {
  metadata: Record<string, any>;
  algorithms: Record<string, AlgorithmComparisonItem>;
  weights: Record<string, number>;
  step_timeseries: Record<string, any>;
  pareto_points: Array<{
    algorithm_name: string;
    total_energy_kwh: number;
    sla_violation_count: number;
    migration_count: number;
    active_hosts_mean: number;
    scalarized_fitness: number;
  }>;
}

export interface HostStateItem {
  host_id: string;
  cpu_capacity: number;
  memory_capacity: number;
  current_cpu_utilization: number;
  current_memory_utilization: number;
  state: 'ACTIVE' | 'STANDBY' | 'TRANSITIONING_UP' | 'TRANSITIONING_DOWN';
  vm_count: number;
  vm_ids: string[];
  instantaneous_power_watts: number;
}

export interface VMStateItem {
  vm_id: string;
  requested_cpu: number;
  requested_memory: number;
  current_cpu_utilization: number;
  assigned_host_id: string | null;
}

export interface SimulationStateResponse {
  step_index: number;
  sim_time_seconds: number;
  total_hosts: number;
  active_hosts: number;
  standby_hosts: number;
  total_vms: number;
  mean_cpu_utilization: number;
  mean_memory_utilization: number;
  total_power_watts: number;
  cumulative_energy_kwh: number;
  oversubscribed_hosts: number;
  hosts: HostStateItem[];
  vms: VMStateItem[];
  recent_events: Array<{
    step: number;
    type: string;
    details: string;
    timestamp_sec: number;
  }>;
}

export interface DatasetTrackInfo {
  name: string;
  source_file: string;
  total_records: number;
  extracted_features_count: number;
  validation_status: string;
  description: string;
  primary_usage: string;
  leakage_safeguards: string;
}

export interface DatasetMetadataResponse {
  tracks: DatasetTrackInfo[];
  dataset_separation_notice: string;
  disclaimer: string;
}
