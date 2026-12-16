import { ConsolidationRunRequest, ConsolidationRunResponse } from './consolidation';
import { Phase2OptimizeResponse } from './phase2';

export interface ComparisonMethodMetrics {
  energy_kwh: number;
  running_energy_kwh: number;
  migration_energy_kwh: number;
  transition_energy_kwh: number;
  initial_host_count: number;
  final_active_host_count: number;
  peak_active_host_count: number;
  mean_cpu_utilization_pct: number;
  mean_ram_utilization_pct: number;
  migration_count: number;
  cpu_overload_host_steps: number;
  ram_overload_host_steps: number;
  cpu_overload_duration_seconds: number;
  ram_overload_duration_seconds: number;
  empty_hosts_final: number;
  powered_down_hosts_final: number;
  execution_time_ms: number;
}

export interface ComparisonMethodResult<T> {
  status: 'completed' | 'failed';
  result: T | null;
  error: string | null;
  execution_time_ms: number | null;
  common_metrics: ComparisonMethodMetrics | null;
}

export interface ConsolidationComparisonResponse {
  comparison_id: string;
  status: 'completed' | 'partial_failure' | 'failed';
  scenario: {
    fingerprint: string;
    workload_mode: string;
    vm_count: number;
    host_count: number;
    evaluation_steps: number;
    time_step_seconds: number;
    duration_seconds: number;
    workload_provenance: string;
    assumptions: string[];
    phase2_ai_signals_used: boolean;
    phase2_signal_note: string;
  };
  phase1: ComparisonMethodResult<ConsolidationRunResponse>;
  phase2: ComparisonMethodResult<Phase2OptimizeResponse>;
  comparison: {
    phase1_energy_kwh: number | null;
    phase2_energy_kwh: number | null;
    energy_difference_kwh: number | null;
    energy_reduction_pct: number | null;
    energy_reduction_defined: boolean;
    interpretation: string;
  };
}

export interface ConsolidationComparisonRequest {
  scenario: ConsolidationRunRequest;
  phase2_method: 'proposed';
}
