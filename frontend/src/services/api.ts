import {
  AzurePreviewResponse,
  ConsolidationMetadataResponse,
  ConsolidationRunRequest,
  ConsolidationRunResponse,
} from '../types/consolidation';
import { DashboardSummaryResponse, OptimizationResponse } from '../types/dashboard';

async function requestJson<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(url, options);
  if (!res.ok) {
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

export const archiveApi = {
  getSummary: (): Promise<DashboardSummaryResponse> =>
    requestJson<DashboardSummaryResponse>('/api/v1/dashboard/summary'),
  getOptimization: (): Promise<OptimizationResponse> =>
    requestJson<OptimizationResponse>('/api/v1/dashboard/optimization'),
};
