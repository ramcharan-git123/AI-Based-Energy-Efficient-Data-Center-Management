import {
  DashboardSummaryResponse,
  DatasetMetadataResponse,
  EnergyProfileResponse,
  ForecastingResponse,
  OptimizationResponse,
  SimulationStateResponse,
} from '../types/dashboard';

const BASE_URL = '/api/v1/dashboard';

async function fetchJson<T>(url: string): Promise<T> {
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`API error ${res.status}: ${res.statusText} at ${url}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getSummary: (): Promise<DashboardSummaryResponse> => fetchJson<DashboardSummaryResponse>(`${BASE_URL}/summary`),
  getForecasting: (): Promise<ForecastingResponse> => fetchJson<ForecastingResponse>(`${BASE_URL}/forecasting`),
  getEnergy: (): Promise<EnergyProfileResponse> => fetchJson<EnergyProfileResponse>(`${BASE_URL}/energy`),
  getOptimization: (): Promise<OptimizationResponse> => fetchJson<OptimizationResponse>(`${BASE_URL}/optimization`),
  getSimulation: (): Promise<SimulationStateResponse> => fetchJson<SimulationStateResponse>(`${BASE_URL}/simulation`),
  getDatasets: (): Promise<DatasetMetadataResponse> => fetchJson<DatasetMetadataResponse>(`${BASE_URL}/datasets`),
};
