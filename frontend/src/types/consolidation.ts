export interface SpecPowerProfile {
  profile_id: string;
  vendor: string;
  system_name: string;
  processor_name: string;
  total_cores: number;
  active_idle_watts: number;
  max_watts: number;
  load_watts: Record<string, number>;
  is_default: boolean;
}

export interface ModelStatus {
  models_ready: boolean;
  available_horizons: number[];
  min_history_readings_required: number;
  required_features_count: number;
}

export interface ConsolidationMetadataResponse {
  specpower_profiles: SpecPowerProfile[];
  azure_2019_partitions: string[];
  model_status: ModelStatus;
  defaults: {
    num_servers: number;
    cpu_cores_per_server: number;
    ram_gb_per_server: number;
    specpower_profile_id: string;
    p_idle_watts: number;
    p_max_watts: number;
    horizon_steps: 1 | 3 | 6;
    simulation_steps: number;
    time_step_seconds: number;
    max_cpu_utilization: number;
    max_memory_utilization: number;
    p90_safety_margin_pct: number;
    sla_max_violation_pct: number;
    allow_migration: boolean;
    max_migrations_per_step: number;
    shutdown_empty_servers: boolean;
  };
}

export interface AzurePreviewVM {
  vm_id: string;
  raw_vm_id: string;
  vcpu: number;
  ram_gb: number;
  readings_count: number;
  latest_cpu_pct: number;
  mean_cpu_pct: number;
  peak_cpu_pct: number;
  sample_history_tail: number[];
}

export interface AzurePreviewResponse {
  partition_file: string;
  vm_count: number;
  min_steps_observed: number;
  max_steps_observed: number;
  shape_source: string;
  vms: AzurePreviewVM[];
}

export interface VMInputItem {
  vm_id: string;
  vcpu: number;
  ram_gb: number;
  current_cpu_pct: number;
  current_mem_pct: number;
  historical_cpu_pct: number[];
}

export interface ConsolidationRunRequest {
  num_servers: number;
  cpu_cores_per_server: number;
  ram_gb_per_server: number;
  specpower_profile_id: string | null;
  p_idle_watts: number | null;
  p_max_watts: number | null;

  workload_mode: 'manual' | 'azure_2019';
  vms: VMInputItem[];
  azure_partition_file: string | null;
  azure_vm_count: number;

  horizon_steps: 1 | 3 | 6;
  simulation_steps: number;
  time_step_seconds: number;

  max_cpu_utilization: number;
  max_memory_utilization: number;
  p90_safety_margin_pct: number;
  sla_max_violation_pct: number;
  allow_migration: boolean;
  max_migrations_per_step: number;
  shutdown_empty_servers: boolean;
}

export interface ConsolidationSummary {
  total_servers: number;
  required_active_servers: number;
  peak_active_servers: number;
  min_active_servers: number;
  servers_switched_off: number;
  servers_standby: number;
  total_vms: number;
  baseline_total_energy_kwh: number;
  optimized_total_energy_kwh: number;
  energy_saved_kwh: number;
  energy_reduction_pct: number;
  baseline_avg_power_watts: number;
  optimized_avg_power_watts: number;
  off_servers_power_watts: number;
  baseline_sla_violations: number;
  optimized_sla_violations: number;
  sla_violation_rate_pct: number;
  sla_within_limit: boolean;
  total_migrations: number;
  total_state_transitions: number;
  migration_energy_kwh: number;
  transition_energy_kwh: number;
  execution_time_ms: number;
  simulation_steps: number;
  simulation_duration_minutes: number;
}

export interface PredictionDiagnostic {
  ai_model_used: boolean;
  prediction_mode: string;
  horizon_steps: number;
  horizon_minutes: number;
  model_names: string[];
  missing_features: string[];
  diagnostic_message: string;
  comparison_strategy: string;
}

export interface HardwareProfileOutput extends SpecPowerProfile {
  is_custom_override: boolean;
  configured_cores_per_server: number;
  configured_ram_gb_per_server: number;
}

export interface ServerNodeResult {
  host_id: string;
  state: string;
  vm_count: number;
  allocated_vm_ids: string[];
  cpu_capacity_cores: number;
  cpu_allocated_vcpu: number;
  cpu_used_cores: number;
  cpu_utilization_pct: number;
  ram_capacity_gb: number;
  ram_used_gb: number;
  ram_utilization_pct: number;
  power_watts: number;
}

export interface VMPlacementResult {
  vm_id: string;
  host_id: string;
  host_state: string;
  vcpu: number;
  ram_gb: number;
  actual_cpu_pct: number;
  predicted_p50_pct: number;
  predicted_p90_pct: number;
}

export interface TimeSeriesPoint {
  step_index: number;
  time_label: string;
  actual_cpu_pct: number;
  xgb_cpu_pct: number;
  p10_cpu_pct: number;
  p50_cpu_pct: number;
  p90_cpu_pct: number;
  baseline_power_watts: number;
  optimized_power_watts: number;
  baseline_cumulative_kwh: number;
  optimized_cumulative_kwh: number;
  active_servers: number;
  off_servers: number;
}

export interface ConsolidationRunResponse {
  summary: ConsolidationSummary;
  prediction: PredictionDiagnostic;
  hardware_profile: HardwareProfileOutput;
  servers: ServerNodeResult[];
  vm_placements: VMPlacementResult[];
  timeseries: TimeSeriesPoint[];
  disclaimer: string;
}
