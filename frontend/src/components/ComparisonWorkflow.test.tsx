// @vitest-environment jsdom

import '@testing-library/jest-dom/vitest';
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { App } from '../App';
import { comparisonApi, consolidationApi, phase2Api } from '../services/api';
import type { ConsolidationComparisonResponse } from '../types/comparison';
import type { ConsolidationMetadataResponse } from '../types/consolidation';
import type { Phase2Status } from '../types/phase2';

vi.mock('recharts', () => {
  const NullPart = () => null;
  const Container = ({ children }: { children: React.ReactNode }) => <div>{children}</div>;
  return {
    Area: NullPart,
    Bar: NullPart,
    BarChart: Container,
    CartesianGrid: NullPart,
    ComposedChart: Container,
    Legend: NullPart,
    Line: NullPart,
    ResponsiveContainer: Container,
    Tooltip: NullPart,
    XAxis: NullPart,
    YAxis: NullPart,
  };
});

vi.mock('../services/api', () => ({
  archiveApi: { getOptimization: vi.fn(), getSummary: vi.fn() },
  comparisonApi: { run: vi.fn() },
  consolidationApi: { getMetadata: vi.fn(), previewAzure: vi.fn(), runConsolidation: vi.fn() },
  phase2Api: {
    anomaly: vi.fn(),
    forecast: vi.fn(),
    getStatus: vi.fn(),
    operationalMigrate: vi.fn(),
    operationalOptimize: vi.fn(),
    operationalSLA: vi.fn(),
    simulateMigrate: vi.fn(),
    simulateOptimize: vi.fn(),
    simulateSLA: vi.fn(),
  },
}));

const metadata: ConsolidationMetadataResponse = {
  specpower_profiles: [{
    profile_id: 'fixture-server',
    vendor: 'Fixture',
    system_name: 'Fixture host',
    processor_name: 'Fixture CPU',
    total_cores: 32,
    active_idle_watts: 90,
    max_watts: 250,
    load_watts: {},
    is_default: true,
  }],
  azure_2019_partitions: ['partition.csv'],
  model_status: {
    models_ready: true,
    available_horizons: [1, 3, 6],
    min_history_readings_required: 10,
    required_features_count: 10,
  },
  defaults: {
    num_servers: 4,
    cpu_cores_per_server: 32,
    ram_gb_per_server: 128,
    specpower_profile_id: 'fixture-server',
    p_idle_watts: 90,
    p_max_watts: 250,
    horizon_steps: 3,
    simulation_steps: 12,
    time_step_seconds: 300,
    max_cpu_utilization: 0.8,
    max_memory_utilization: 0.85,
    p90_safety_margin_pct: 10,
    sla_max_violation_pct: 2,
    allow_migration: true,
    max_migrations_per_step: 2,
    shutdown_empty_servers: true,
  },
};

const status: Phase2Status = {
  status: 'ready',
  models_ready: true,
  forecasting_ready: true,
  anomaly_reference_available: true,
  anomaly_detector_fitted: true,
  supported_horizons: [1, 3, 6],
  supported_optimizers: ['proposed'],
  available_horizons: [1, 3, 6],
  unavailable_horizons: [],
  expected_feature_count: 17,
  expected_feature_cols: [],
  models_dir: 'models',
  anomaly_reference_path: 'reference',
  errors: {},
  anomaly_error: null,
  bundles: {},
};

const methodMetrics = (energy: number) => ({
  energy_kwh: energy,
  running_energy_kwh: energy - 0.1,
  migration_energy_kwh: 0.02,
  transition_energy_kwh: 0.03,
  initial_host_count: 4,
  final_active_host_count: 2,
  peak_active_host_count: 3,
  mean_cpu_utilization_pct: 45,
  mean_ram_utilization_pct: 61,
  migration_count: 1,
  cpu_overload_host_steps: 0,
  ram_overload_host_steps: 0,
  cpu_overload_duration_seconds: 0,
  ram_overload_duration_seconds: 0,
  empty_hosts_final: 2,
  powered_down_hosts_final: 2,
  execution_time_ms: 12,
});

function comparisonResponse(
  overrides: Partial<ConsolidationComparisonResponse> = {},
): ConsolidationComparisonResponse {
  const phase1 = methodMetrics(3.5);
  const phase2 = methodMetrics(2.5);
  return {
    comparison_id: 'comparison-fixture-01',
    status: 'completed',
    scenario: {
      fingerprint: 'sha256:fixture-fingerprint',
      workload_mode: 'manual',
      vm_count: 12,
      host_count: 4,
      evaluation_steps: 12,
      time_step_seconds: 300,
      duration_seconds: 3600,
      workload_provenance: 'Editable example VM histories supplied by the user.',
      assumptions: ['Hardware power is modeled using the selected SPECpower profile.'],
      phase2_ai_signals_used: false,
      phase2_signal_note: 'No AI forecast signals were used.',
    },
    phase1: {
      status: 'completed',
      result: {
        summary: {
          baseline_total_energy_kwh: 4.2,
          optimized_total_energy_kwh: 3.5,
          energy_saved_kwh: 0.7,
          required_active_servers: 2,
          total_servers: 4,
          total_migrations: 1,
          optimized_sla_violations: 0,
          sla_violation_rate_pct: 0,
        },
        prediction: { ai_model_used: true },
      } as ConsolidationComparisonResponse['phase1']['result'],
      error: null,
      execution_time_ms: 14,
      common_metrics: phase1,
    },
    phase2: {
      status: 'completed',
      result: {
        metrics: phase2,
        sla_metrics: {
          overload_host_steps: 0,
          slatah_pct: 0,
          slav_pct: 0,
        },
        forecast_and_anomaly_context: {
          forecast_results: [{
            vm_id: 'vm-app-01',
            status: 'available',
            horizon_steps: 1,
            horizon_minutes: 5,
            point_forecast_cpu_pct: 22.4,
            selected_model: 'fixture model',
            intervals: {
              cqr_90: {
                method: 'cqr',
                nominal_coverage: 0.9,
                point_cpu_pct: 22.4,
                lower_cpu_pct: 18.1,
                upper_cpu_pct: 27.3,
                width_cpu_pct: 9.2,
                is_infinite_conformal_fallback: false,
              },
            },
          }],
          anomaly_results: [{
            vm_id: 'vm-app-01',
            status: 'available',
            anomaly_score: -0.231,
            anomaly_severity: 0.42,
            threshold: -0.5,
            is_anomaly: false,
            direction: 'normal',
            score_semantics: 'isolation_forest_decision_function',
            is_probability: false,
            score_explanation: 'IsolationForest decision-function score; not a probability.',
          }],
        },
      } as unknown as ConsolidationComparisonResponse['phase2']['result'],
      error: null,
      execution_time_ms: 12,
      common_metrics: phase2,
    },
    comparison: {
      phase1_energy_kwh: 3.5,
      phase2_energy_kwh: 2.5,
      energy_difference_kwh: -1,
      energy_reduction_pct: 28.57,
      energy_reduction_defined: true,
      interpretation: 'Proposed AI Implementation used less energy for this comparison.',
    },
    ...overrides,
  };
}

function renderApp() {
  vi.mocked(consolidationApi.getMetadata).mockResolvedValue(metadata);
  vi.mocked(phase2Api.getStatus).mockResolvedValue(status);
  return render(<App />);
}

async function openComparison() {
  fireEvent.click(within(screen.getByRole('navigation')).getByRole('button', { name: 'Simulation Setup' }));
  await screen.findByRole('button', { name: 'Start Simulation' });
}

beforeEach(() => {
  vi.resetAllMocks();
});

afterEach(() => cleanup());

describe('shared-scenario comparison workflow', () => {
  it('does not execute on metadata load and submits the current scenario once for both implementations', async () => {
    vi.mocked(comparisonApi.run).mockResolvedValue(comparisonResponse());
    renderApp();
    await openComparison();

    expect(consolidationApi.getMetadata).toHaveBeenCalledTimes(1);
    expect(comparisonApi.run).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole('button', { name: 'Start Simulation' }));

    await screen.findByText('Simulation completed');
    expect(comparisonApi.run).toHaveBeenCalledTimes(1);
    expect(comparisonApi.run).toHaveBeenCalledWith({
      scenario: expect.objectContaining({
        num_servers: 4,
        cpu_cores_per_server: 32,
        workload_mode: 'manual',
        vms: expect.arrayContaining([expect.objectContaining({ vm_id: 'vm-app-01' })]),
      }),
      phase2_method: 'proposed',
    });
    expect(phase2Api.operationalOptimize).not.toHaveBeenCalled();
    expect(phase2Api.operationalMigrate).not.toHaveBeenCalled();
  });

  it('shows loading, both implementation results, provenance, and a signed energy delta', async () => {
    let resolveRun!: (response: ConsolidationComparisonResponse) => void;
    vi.mocked(comparisonApi.run).mockReturnValue(
      new Promise((resolve) => { resolveRun = resolve; }),
    );
    renderApp();
    await openComparison();
    fireEvent.click(screen.getByRole('button', { name: 'Start Simulation' }));

    expect(screen.getByRole('button', { name: /SIMULATION RUNNING/ })).toBeDisabled();
    expect(screen.getByText('Simulation running')).toBeInTheDocument();
    resolveRun(comparisonResponse());

    expect(await screen.findByText('Simulation completed')).toBeInTheDocument();
    expect(screen.getByText('-1.0000 kWh')).toBeInTheDocument();
    expect(screen.getByText('Baseline energy')).toBeInTheDocument();
    expect(screen.getAllByText('2.500 kWh')).toHaveLength(2);
    expect(screen.getByText('sha256:fixture-fingerprint')).toBeInTheDocument();
    expect(screen.getByText(/Editable example VM histories/)).toBeInTheDocument();
    expect(screen.getByText('AI forecasts not used')).toBeInTheDocument();
    expect(screen.getAllByRole('heading', { name: 'Existing Implementation' })).toHaveLength(2);
    expect(screen.getAllByRole('heading', { name: 'Proposed AI Implementation' })).toHaveLength(2);
    expect(screen.getByText('Proposed AI Implementation used less modeled energy in this scenario.')).toBeInTheDocument();
    expect(screen.getAllByText('0 %')).toHaveLength(3);
    expect(screen.getAllByText('CPU overload host-steps')).toHaveLength(2);
    expect(screen.queryByText(/Phase\s*[12]/i)).not.toBeInTheDocument();
    expect(screen.queryByText('Regression')).not.toBeInTheDocument();
  });

  it('shows partial method failure and request errors instead of stale results', async () => {
    vi.mocked(comparisonApi.run).mockResolvedValueOnce(comparisonResponse({
      status: 'partial_failure',
      phase2: {
        status: 'failed',
        result: null,
        error: 'Phase 2 unavailable',
        execution_time_ms: null,
        common_metrics: null,
      },
    }));
    renderApp();
    await openComparison();
    fireEvent.click(screen.getByRole('button', { name: 'Start Simulation' }));

    expect(await screen.findByText('Simulation partially completed')).toBeInTheDocument();
    expect(screen.getByText('Failed: Proposed AI Implementation unavailable')).toBeInTheDocument();
    expect(document.body).not.toHaveTextContent(/Phase\s*[12]/i);

    vi.mocked(comparisonApi.run).mockRejectedValueOnce(new Error('Comparison endpoint unavailable'));
    fireEvent.click(screen.getByRole('button', { name: 'Start Simulation' }));
    expect(await screen.findByText(/Comparison endpoint unavailable/)).toBeInTheDocument();
    expect(screen.queryByText('Simulation partially completed')).not.toBeInTheDocument();
  });

  it('labels positive energy deltas as regressions', async () => {
    vi.mocked(comparisonApi.run).mockResolvedValue(comparisonResponse({
      phase2: {
        ...comparisonResponse().phase2,
        common_metrics: methodMetrics(4.5),
      },
      comparison: {
        phase1_energy_kwh: 2.5,
        phase2_energy_kwh: 3.5,
        energy_difference_kwh: 1,
        energy_reduction_pct: -40,
        energy_reduction_defined: true,
        interpretation: 'Proposed AI Implementation consumed more energy.',
      },
    }));
    renderApp();
    await openComparison();
    fireEvent.click(screen.getByRole('button', { name: 'Start Simulation' }));

    expect(await screen.findByText('+1.0000 kWh')).toBeInTheDocument();
    expect(screen.getByText('Existing Implementation used less modeled energy in this scenario.')).toBeInTheDocument();
    expect(screen.getByText('Energy increase: 40.00%')).toBeInTheDocument();
    expect(screen.getByText('Regression')).toBeInTheDocument();
  });

  it('reports an energy tie without claiming either implementation is better', async () => {
    vi.mocked(comparisonApi.run).mockResolvedValue(comparisonResponse({
      comparison: {
        phase1_energy_kwh: 2.5,
        phase2_energy_kwh: 2.5,
        energy_difference_kwh: 0,
        energy_reduction_pct: 0,
        energy_reduction_defined: true,
        interpretation: 'Both implementations used the same modeled energy in this scenario.',
      },
    }));
    renderApp();
    await openComparison();
    fireEvent.click(screen.getByRole('button', { name: 'Start Simulation' }));

    expect(await screen.findByText('Both implementations used the same modeled energy in this scenario.')).toBeInTheDocument();
    expect(screen.getByText('Energy change: 0.00%')).toBeInTheDocument();
  });

  it('clears results as soon as the submitted scenario changes', async () => {
    vi.mocked(comparisonApi.run).mockResolvedValue(comparisonResponse());
    renderApp();
    await openComparison();
    fireEvent.click(screen.getByRole('button', { name: 'Start Simulation' }));
    await screen.findByText('Simulation completed');

    fireEvent.change(screen.getByLabelText('Servers (Cluster)'), { target: { value: '5' } });
    expect(screen.queryByText('Simulation completed')).not.toBeInTheDocument();
    expect(screen.queryByText('sha256:fixture-fingerprint')).not.toBeInTheDocument();
  });

  it('shows only comparison-backed forecast intervals and non-probability anomaly scores', async () => {
    vi.mocked(comparisonApi.run).mockResolvedValue(comparisonResponse());
    renderApp();
    await openComparison();
    fireEvent.click(screen.getByRole('button', { name: 'Start Simulation' }));
    await screen.findByText('Simulation completed');

    fireEvent.click(within(screen.getByRole('navigation')).getByRole('button', { name: 'Workload Forecast' }));
    expect(await screen.findByText('vm-app-01 · 5 minute horizon')).toBeInTheDocument();
    expect(screen.getByText(/18.10–27.30% CPU \(90% nominal coverage\)/)).toBeInTheDocument();

    fireEvent.click(within(screen.getByRole('navigation')).getByRole('button', { name: 'Anomaly Detection' }));
    expect(await screen.findByText(/Score \(not probability\): -0\.2310/)).toBeInTheDocument();
    expect(screen.getByText(/IsolationForest decision-function score; not a probability/)).toBeInTheDocument();
  });

  it('keeps phase terminology out of the active navigation and research archive', async () => {
    vi.mocked(comparisonApi.run).mockResolvedValue(comparisonResponse());
    renderApp();
    await openComparison();
    fireEvent.click(screen.getByRole('button', { name: 'Start Simulation' }));
    await screen.findByText('Simulation completed');

    const navigation = within(screen.getByRole('navigation'));
    for (const label of [
      'Dashboard',
      'Workload Forecast',
      'Energy Analytics',
      'Anomaly Detection',
      'Server Optimization',
      'Migration & SLA',
      'Experiment History',
      'System Information',
    ]) {
      fireEvent.click(navigation.getByRole('button', { name: label }));
      expect(document.body).not.toHaveTextContent(/Phase\s*[12]/i);
    }

    fireEvent.click(navigation.getByRole('button', { name: 'Experiment History' }));
    fireEvent.click(screen.getByRole('button', { name: 'Open research archive' }));
    expect(await screen.findByRole('heading', { name: 'Research & Benchmark Archives' })).toBeInTheDocument();
    expect(document.body).not.toHaveTextContent(/Phase\s*[12]/i);
  });
});
