import {
  AzurePreviewResponse,
  ConsolidationMetadataResponse,
  ConsolidationRunRequest,
  ConsolidationRunResponse,
} from '../types/consolidation';
import { DashboardSummaryResponse, OptimizationResponse } from '../types/dashboard';
import {
  Phase2AnomalyRequest,
  Phase2AnomalyResponse,
  Phase2FeatureVector,
  Phase2ForecastResponse,
  Phase2MigrationRequest,
  Phase2MigrationResponse,
  Phase2OptimizeRequest,
  Phase2OptimizeResponse,
  Phase2SLARequest,
  Phase2SLAResponse,
  Phase2Status,
} from '../types/phase2';
import {
  ConsolidationComparisonRequest,
  ConsolidationComparisonResponse,
} from '../types/comparison';
import type { DatasetAvailability, ExperimentRunRequest, ExperimentResult } from '../types/experiments';

async function requestJson<T>(
  url: string,
  options?: RequestInit,
  acceptedErrorStatuses: number[] = [],
): Promise<T> {
  const res = await fetch(url, options);
  if (!res.ok && !acceptedErrorStatuses.includes(res.status)) {
    let message = `${res.status} ${res.statusText}`;
    try {
      const payload = await res.json();
      if (payload?.detail) {
        message = typeof payload.detail === 'string' ? payload.detail : JSON.stringify(payload.detail);
      }
    } catch {
      // Fallback to status text if non-JSON error body
    }
    throw new Error(message);
  }
  return res.json() as Promise<T>;
}

export const consolidationApi = {
  getMetadata: (): Promise<ConsolidationMetadataResponse> =>
    requestJson<ConsolidationMetadataResponse>('/api/v1/consolidation/metadata'),

  previewAzure: (params: {
    partition_file?: string | null;
    vm_count: number;
    min_steps: number;
    cpu_cores_per_server: number;
    ram_gb_per_server: number;
  }): Promise<AzurePreviewResponse> => {
    const query = new URLSearchParams({
      vm_count: String(params.vm_count),
      min_steps: String(params.min_steps),
      cpu_cores_per_server: String(params.cpu_cores_per_server),
      ram_gb_per_server: String(params.ram_gb_per_server),
    });
    if (params.partition_file) {
      query.set('partition_file', params.partition_file);
    }
    return requestJson<AzurePreviewResponse>(`/api/v1/consolidation/azure-preview?${query.toString()}`);
  },

  runConsolidation: (payload: ConsolidationRunRequest): Promise<ConsolidationRunResponse> =>
    requestJson<ConsolidationRunResponse>('/api/v1/consolidation/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
};

export const comparisonApi = {
  run: (payload: ConsolidationComparisonRequest): Promise<ConsolidationComparisonResponse> =>
    requestJson<ConsolidationComparisonResponse>('/api/v1/comparison/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
};

export const experimentApi = {
  listDatasets: (): Promise<{ datasets: DatasetAvailability[] }> =>
    requestJson('/api/v1/experiments/datasets'),
  run: (payload: ExperimentRunRequest): Promise<ExperimentResult> =>
    requestJson('/api/v1/experiments/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  history: (): Promise<{ experiments: Array<{
    experiment_id: string;
    status: string;
    dataset_name: string;
    dataset_version: string;
    scenario_label: string | null;
    started_at: string;
    completed_at: string;
    algorithm_count: number;
    seed: number;
  }> }> => requestJson('/api/v1/experiments/history'),
  get: (experimentId: string): Promise<ExperimentResult> =>
    requestJson(`/api/v1/experiments/${encodeURIComponent(experimentId)}`),
  getReport: (experimentId: string): Promise<Record<string, unknown>> =>
    requestJson(`/api/v1/experiments/${encodeURIComponent(experimentId)}/report`),
  research: (): Promise<{ baselines: Array<Record<string, unknown>> }> =>
    requestJson('/api/v1/experiments/research/baselines'),
};

export const archiveApi = {
  getSummary: (): Promise<DashboardSummaryResponse> =>
    requestJson<DashboardSummaryResponse>('/api/v1/dashboard/summary'),
  getOptimization: (): Promise<OptimizationResponse> =>
    requestJson<OptimizationResponse>('/api/v1/dashboard/optimization'),
};

async function phase2Post<T>(path: string, payload: unknown): Promise<T> {
  return requestJson<T>(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export const phase2Api = {
  getStatus: (): Promise<Phase2Status> =>
    requestJson<Phase2Status>('/api/v1/phase2/status', undefined, [503]),

  forecast: (horizonSteps: number, features: Phase2FeatureVector): Promise<Phase2ForecastResponse> =>
    phase2Post<Phase2ForecastResponse>('/api/v1/phase2/forecast', {
      horizon_steps: horizonSteps,
      features,
    }),

  anomaly: (payload: Phase2AnomalyRequest): Promise<Phase2AnomalyResponse> =>
    phase2Post<Phase2AnomalyResponse>('/api/v1/phase2/anomaly', payload),

  simulateOptimize: (payload: Phase2OptimizeRequest): Promise<Phase2OptimizeResponse> =>
    phase2Post<Phase2OptimizeResponse>('/api/v1/phase2/simulate/optimize', payload),

  operationalOptimize: (payload: Phase2OptimizeRequest): Promise<Phase2OptimizeResponse> =>
    phase2Post<Phase2OptimizeResponse>('/api/v1/phase2/optimize', payload),

  simulateMigrate: (payload: Phase2MigrationRequest): Promise<Phase2MigrationResponse> =>
    phase2Post<Phase2MigrationResponse>('/api/v1/phase2/simulate/migrate', payload),

  operationalMigrate: (payload: Phase2MigrationRequest): Promise<Phase2MigrationResponse> =>
    phase2Post<Phase2MigrationResponse>('/api/v1/phase2/migrate', payload),

  simulateSLA: (payload: Phase2SLARequest): Promise<Phase2SLAResponse> =>
    phase2Post<Phase2SLAResponse>('/api/v1/phase2/simulate/sla', payload),

  operationalSLA: (payload: Phase2SLARequest): Promise<Phase2SLAResponse> =>
    phase2Post<Phase2SLAResponse>('/api/v1/phase2/sla', payload),
};
