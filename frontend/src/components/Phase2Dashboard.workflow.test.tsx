// @vitest-environment jsdom

import type { ReactNode } from 'react';
import '@testing-library/jest-dom/vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { App } from '../App';
import { phase2Api } from '../services/api';
import type {
  Phase2AnomalyResponse,
  Phase2FeatureVector,
  Phase2ForecastResponse,
  Phase2MigrationResponse,
  Phase2OptimizeResponse,
  Phase2SLAResponse,
  Phase2Status,
} from '../types/phase2';
import { Phase2Dashboard } from './Phase2Dashboard';
import { Sidebar, type DashboardPage } from './Sidebar';

vi.mock('recharts', () => {
  const NullPart = () => null;
  const Container = ({ children }: { children: ReactNode }) => <div>{children}</div>;
  return {
    Area: NullPart,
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
  archiveApi: {
    getOptimization: vi.fn(),
    getSummary: vi.fn(),
  },
  consolidationApi: {
    getMetadata: vi.fn(),
    previewAzure: vi.fn(),
    runConsolidation: vi.fn(),
  },
  experimentApi: {
    listDatasets: vi.fn(),
    run: vi.fn().mockResolvedValue({ status: 'completed' }),
    history: vi.fn(),
    get: vi.fn(),
    getReport: vi.fn(),
    research: vi.fn(),
  },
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

const featureVector: Phase2FeatureVector = {
  avg_cpu: 20,
  min_cpu: 17,
  max_cpu: 24,
  avg_cpu_lag_1: 20,
  avg_cpu_lag_2: 19.5,
  avg_cpu_lag_3: 19,
  avg_cpu_roll_min_3: 17,
  avg_cpu_roll_max_3: 24,
  avg_cpu_roll_mean_3: 20,
  avg_cpu_roll_std_3: 1.25,
  avg_cpu_roll_min_6: 16,
  avg_cpu_roll_max_6: 25,
  avg_cpu_roll_mean_6: 19.75,
  avg_cpu_roll_std_6: 1.75,
  cpu_delta_1: 0.5,
  cpu_spread: 7,
  peak_to_avg_ratio: 1.2,
};

const readyStatus: Phase2Status = {
  status: 'ready',
  models_ready: true,
  forecasting_ready: true,
  anomaly_reference_available: true,
  anomaly_detector_fitted: true,
  supported_horizons: [1, 3, 6],
  supported_optimizers: ['static', 'ffd', 'proposed'],
  available_horizons: [1, 3, 6],
  unavailable_horizons: [],
  expected_feature_count: 17,
  expected_feature_cols: Object.keys(featureVector),
  models_dir: 'models',
  anomaly_reference_path: 'reference',
  errors: {},
  anomaly_error: null,
  bundles: {},
};

const forecastResponse = (
  intervals: Phase2ForecastResponse['intervals'],
): Phase2ForecastResponse => ({
  horizon_steps: 3,
  horizon_minutes: 15,
  prediction_target: 'avg_cpu',
  is_model_prediction: true,
  is_measured_future_energy: false,
  point_forecast_cpu_pct: 22.4,
  raw_point_forecast_cpu_pct: 22.4,
  intervals,
  model_info: { selected_point_model_name: 'fixture model' },
  calibration_info: {},
  feature_metadata: {},
  prediction_notice: 'Prediction generated from the submitted features.',
});

const anomalyResponse: Phase2AnomalyResponse = {
  anomaly_score: 0.231,
  anomaly_severity: 0.42,
  threshold: -0.5,
  is_infinite_threshold_fallback: false,
  is_anomaly: false,
  direction: 'normal',
  signed_deviation: 0.1,
  sufficient_history: true,
  score_semantics: 'isolation_forest_decision_function',
  is_probability: false,
  score_explanation: 'IsolationForest decision-function score; not a probability.',
  detector_info: {},
  feature_metadata: {},
  request_context: {},
};

const migrationResponse: Phase2MigrationResponse = {
  simulation_only: true,
  physical_servers_modified: false,
  execution_notice: 'Simulation-only result.',
  step_index: 12,
  safety_mechanisms_enforced: [],
  migration_statistics: {},
  lifecycle_statistics: {},
  migration_events: [],
  lifecycle_events: [],
  energy_accounting: {},
  invariants: {},
  hosts: [],
  vm_placements: [],
};

const optimizationResponse = (
  energy: number | undefined,
  overrides: Partial<Phase2OptimizeResponse> = {},
): Phase2OptimizeResponse => ({
  method: 'proposed',
  optimizer_name: 'Proposed Optimizer',
  simulation_only: true,
  physical_servers_modified: false,
  is_modeled_estimate: true,
  is_measured_energy: false,
  feasibility_summary: {},
  recommendations: {},
  cluster_state: { hosts: [], vm_placements: [] },
  metrics: energy === undefined ? {} : { cumulative_energy_kwh: energy },
  sla_metrics: null,
  forecast_and_anomaly_context: {},
  disclaimers: {},
  ...overrides,
});

const slaResponse: Phase2SLAResponse = {
  is_simulation_evaluation: true,
  formulation: 'fixture',
  steps_recorded: 1,
  measured_simulation_outcomes: { slatah_pct: 12 },
  assumption_dependent_and_derived_metrics: {},
  assumptions: { beta_mig: 0.1, migration_duration_sec: 30, time_step_seconds: 300 },
  provenance: {},
};

function renderDashboard(activePage: DashboardPage) {
  const props = {
    status: readyStatus,
    statusLoading: false,
    statusError: null,
  };
  const rendered = render(<Phase2Dashboard activePage={activePage} {...props} />);
  return {
    ...rendered,
    navigate: (page: DashboardPage) =>
      rendered.rerender(<Phase2Dashboard activePage={page} {...props} />),
  };
}

async function submitOptimization(
  view: ReturnType<typeof renderDashboard>,
  response = optimizationResponse(5.25),
) {
  view.navigate('optimization');
  const expectedCalls = vi.mocked(phase2Api.simulateOptimize).mock.calls.length + 1;
  vi.mocked(phase2Api.simulateOptimize).mockResolvedValueOnce(response);
  fireEvent.click(screen.getByRole('button', { name: 'Run simulation' }));
  await waitFor(() =>
    expect(phase2Api.simulateOptimize).toHaveBeenCalledTimes(expectedCalls),
  );
  await screen.findByText('Returned simulation summary');
}

function changeWorkload(view: ReturnType<typeof renderDashboard>, avgCpu: string, maxCpu?: string) {
  view.navigate('forecast');
  fireEvent.change(screen.getByLabelText('Average CPU'), { target: { value: avgCpu } });
  if (maxCpu !== undefined) {
    fireEvent.change(screen.getByLabelText('Maximum CPU'), { target: { value: maxCpu } });
  }
}

async function submitSLA(response = slaResponse) {
  const expectedCalls = vi.mocked(phase2Api.simulateSLA).mock.calls.length + 1;
  vi.mocked(phase2Api.simulateSLA).mockResolvedValueOnce(response);
  fireEvent.click(screen.getByRole('button', { name: 'Run hypothetical SLA' }));
  await waitFor(() => expect(phase2Api.simulateSLA).toHaveBeenCalledTimes(expectedCalls));
  await screen.findByText(/SLA result for optimization scenario/);
}

beforeEach(() => {
  vi.resetAllMocks();
});

afterEach(() => {
  cleanup();
});

describe('Phase 2 dashboard workflows', () => {
  it('submits the editable 17-feature vector and shows the returned prediction and interval coverage', async () => {
    vi.mocked(phase2Api.forecast).mockResolvedValue(
      forecastResponse({
        cqr_90: {
          method: 'cqr',
          nominal_coverage: 0.9,
          point_cpu_pct: 22.4,
          lower_cpu_pct: 18.1,
          upper_cpu_pct: 27.3,
          width_cpu_pct: 9.2,
          q_hat: 4.6,
          is_infinite_conformal_fallback: false,
          n_calibration_samples: 40,
          n_calibration_timestamps: 40,
          raw_lower_cpu_pct: 18.1,
          raw_upper_cpu_pct: 27.3,
        },
      }),
    );
    renderDashboard('forecast');

    expect(screen.getByText('Editable example feature vector')).toBeInTheDocument();
    expect(screen.getByText(/not live telemetry or measured CPU observations/)).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText('Forecast horizon'), { target: { value: '3' } });
    fireEvent.click(screen.getByRole('button', { name: 'Run selected forecast' }));

    await screen.findByText('Forecast from supplied feature inputs');
    await waitFor(() => expect(phase2Api.forecast).toHaveBeenCalledTimes(1));
    const [submittedHorizon, submittedFeatures] = vi.mocked(phase2Api.forecast).mock.calls[0];
    expect(submittedHorizon).toBe(3);
    expect(Object.keys(submittedFeatures)).toHaveLength(17);
    expect(submittedFeatures).toMatchObject({ avg_cpu: 20, peak_to_avg_ratio: 1.2 });
    expect(screen.getByText('22.40%')).toBeInTheDocument();
    expect(screen.getByText('90%')).toBeInTheDocument();
    expect(screen.getByText('18.10%')).toBeInTheDocument();
    expect(screen.getByText('27.30%')).toBeInTheDocument();
    expect(screen.getByText(/Nominal interval coverage reported by the API: 90%/)).toBeInTheDocument();
  });

  it('shows requested intervals as unavailable instead of substituting an 80 percent interval', async () => {
    vi.mocked(phase2Api.forecast).mockResolvedValue(
      forecastResponse({
        cqr_80: {
          method: 'cqr',
          nominal_coverage: 0.8,
          point_cpu_pct: 22.4,
          lower_cpu_pct: 19,
          upper_cpu_pct: 26,
          width_cpu_pct: 7,
          q_hat: 3.5,
          is_infinite_conformal_fallback: false,
          n_calibration_samples: 40,
          n_calibration_timestamps: 40,
          raw_lower_cpu_pct: 19,
          raw_upper_cpu_pct: 26,
        },
      }),
    );
    renderDashboard('forecast');
    fireEvent.click(screen.getByRole('button', { name: 'Run selected forecast' }));

    expect(await screen.findByText(/requested nominal 90% prediction interval is unavailable/)).toBeInTheDocument();
    expect(screen.getAllByText('Unavailable').length).toBeGreaterThan(0);
    expect(screen.queryByText('80%')).not.toBeInTheDocument();
    expect(screen.getByText('22.40%')).toBeInTheDocument();
  });

  it('validates missing forecast inputs before making an API request', async () => {
    renderDashboard('forecast');
    fireEvent.change(screen.getByLabelText('Average CPU'), { target: { value: '' } });
    fireEvent.click(screen.getByRole('button', { name: 'Run selected forecast' }));

    expect(await screen.findByRole('alert')).toHaveTextContent('Average CPU must be a finite number.');
    expect(phase2Api.forecast).not.toHaveBeenCalled();
  });

  it('clears a successful anomaly result before a later request that fails', async () => {
    vi.mocked(phase2Api.anomaly)
      .mockResolvedValueOnce(anomalyResponse)
      .mockRejectedValueOnce(new Error('Anomaly service unavailable'));
    renderDashboard('anomaly');

    fireEvent.change(screen.getByLabelText('VM identifier (optional)'), { target: { value: 'vm-selected-01' } });
    fireEvent.click(screen.getByRole('button', { name: 'Analyze anomaly' }));
    expect(await screen.findByText('vm-selected-01')).toBeInTheDocument();
    expect(screen.getByText('0.2310')).toBeInTheDocument();
    expect(screen.getByText(/not a probability/)).toBeInTheDocument();
    expect(vi.mocked(phase2Api.anomaly).mock.calls[0][0]).toMatchObject({
      vm_id: 'vm-selected-01',
      features: featureVector,
    });

    fireEvent.change(screen.getByLabelText('VM identifier (optional)'), { target: { value: 'vm-selected-02' } });
    fireEvent.change(screen.getByLabelText('Average CPU'), { target: { value: '31' } });
    fireEvent.click(screen.getByRole('button', { name: 'Analyze anomaly' }));

    expect(await screen.findByRole('alert')).toHaveTextContent('Anomaly service unavailable');
    expect(screen.queryByText('0.2310')).not.toBeInTheDocument();
    expect(screen.getByText('No result is available for the current request.')).toBeInTheDocument();
    expect(screen.queryByText('vm-selected-01')).not.toBeInTheDocument();
  });

  it('does not request hypothetical SLA metrics without a valid optimization energy result', () => {
    renderDashboard('migration');
    const button = screen.getByRole('button', { name: 'Run hypothetical SLA' });
    expect(button).toBeDisabled();
    expect(screen.getByText(/SLA is unavailable until a complete optimization scenario returns a valid modeled energy value/)).toBeInTheDocument();
    expect(phase2Api.simulateSLA).not.toHaveBeenCalled();
  });

  it('keeps canned example migration data on the simulation API only', async () => {
    vi.mocked(phase2Api.simulateMigrate).mockResolvedValue(migrationResponse);
    renderDashboard('migration');
    expect(screen.getByText(/Example simulation data only/)).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /operational migration/i })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Run example migration simulation' }));

    expect(await screen.findByText(/physical servers were not modified/)).toBeInTheDocument();
    expect(phase2Api.simulateMigrate).toHaveBeenCalledTimes(1);
    expect(phase2Api.operationalMigrate).not.toHaveBeenCalled();
  });

  it('keeps the shared-scenario simulation available as a named sidebar action', () => {
    const onChange = vi.fn();
    render(<Sidebar active="overview" compact={false} onChange={onChange} onToggle={vi.fn()} />);
    const comparisonButton = screen.getByRole('button', { name: 'Simulation Setup' });

    expect(comparisonButton).toBeInTheDocument();
    fireEvent.click(comparisonButton);
    expect(onChange).toHaveBeenCalledWith('comparison');
  });

  it('shows an explicit backend connection error instead of a static connected state', async () => {
    vi.mocked(phase2Api.getStatus).mockRejectedValue(new Error('Failed to fetch'));
    render(<App />);

    expect(await screen.findByText('Backend connection error')).toBeInTheDocument();
    expect(screen.queryByText('Backend connected state')).not.toBeInTheDocument();
  });

  it('associates the returned optimization with the exact submitted workload and host scenario', async () => {
    const view = renderDashboard('optimization');
    fireEvent.change(screen.getByLabelText('Server count'), { target: { value: '3' } });
    fireEvent.change(screen.getByLabelText('CPU cores per host'), { target: { value: '72' } });
    fireEvent.change(screen.getByLabelText('RAM GB per host'), { target: { value: '256' } });
    fireEvent.change(screen.getByLabelText('VM count'), { target: { value: '3' } });
    changeWorkload(view, '31', '35');
    view.navigate('optimization');

    await submitOptimization(view, optimizationResponse(5.25));
    const [submittedRequest] = vi.mocked(phase2Api.simulateOptimize).mock.calls[0];
    expect(submittedRequest).toMatchObject({
      method: 'proposed',
      cluster: {
        num_hosts: 3,
        cpu_cores_per_host: 72,
        ram_gb_per_host: 256,
        assumed_standby_watts: 9.5,
        assumed_low_power_watts: 12,
      },
      vms: [
        { vm_id: 'vm-app-01', current_cpu_utilization: 0.31, assigned_host_id: 'host_000' },
        { vm_id: 'vm-app-02', current_cpu_utilization: 0.31, assigned_host_id: 'host_001' },
        { vm_id: 'vm-app-03', current_cpu_utilization: 0.31, assigned_host_id: 'host_002' },
      ],
    });

    view.navigate('migration');
    expect(screen.getByText(/Scenario #1: current, proposed, 3 hosts at 72 CPU cores and 256 GB RAM per host, 3 VMs, average CPU 31%/)).toBeInTheDocument();
    fireEvent.click(screen.getByText('View captured scenario inputs'));
    expect(screen.getByText(/"avg_cpu_roll_std_6": 1.75/)).toBeInTheDocument();
    expect(screen.getByText(/"cpu_cores_per_host": 72/)).toBeInTheDocument();
    expect(screen.getByText(/Energy basis: 5\.2500 kWh from this modeled optimization scenario/)).toBeInTheDocument();
  });

  it('marks optimization and SLA unavailable after a workload feature changes', async () => {
    const view = renderDashboard('optimization');
    await submitOptimization(view);
    changeWorkload(view, '31', '35');
    view.navigate('migration');

    expect(screen.getByText(/Scenario #1: outdated/)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Run hypothetical SLA' })).toBeDisabled();
    expect(screen.getByText(/saved scenario is outdated and cannot be used for SLA/)).toBeInTheDocument();
  });

  it('invalidates optimization when host capacity changes', async () => {
    const view = renderDashboard('optimization');
    await submitOptimization(view);
    fireEvent.change(screen.getByLabelText('CPU cores per host'), { target: { value: '80' } });
    view.navigate('migration');

    expect(screen.getByText(/Scenario #1: outdated/)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Run hypothetical SLA' })).toBeDisabled();
    expect(phase2Api.simulateSLA).not.toHaveBeenCalled();
  });

  it('invalidates optimization when the selected optimizer changes', async () => {
    const view = renderDashboard('optimization');
    await submitOptimization(view);
    fireEvent.change(screen.getByLabelText('Algorithm'), { target: { value: 'static' } });
    view.navigate('migration');

    expect(screen.getByText(/Scenario #1: outdated/)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Run hypothetical SLA' })).toBeDisabled();
  });

  it('does not call SLA with an outdated optimization result', async () => {
    const view = renderDashboard('optimization');
    await submitOptimization(view);
    changeWorkload(view, '29', '35');
    view.navigate('migration');
    const button = screen.getByRole('button', { name: 'Run hypothetical SLA' });

    expect(button).toBeDisabled();
    fireEvent.click(button);
    expect(phase2Api.simulateSLA).not.toHaveBeenCalled();
  });

  it('builds the SLA workload from the saved optimization request and energy', async () => {
    const view = renderDashboard('optimization');
    fireEvent.change(screen.getByLabelText('VM count'), { target: { value: '3' } });
    changeWorkload(view, '34', '40');
    view.navigate('optimization');
    await submitOptimization(view, optimizationResponse(6.75));
    const [optimizationRequest] = vi.mocked(phase2Api.simulateOptimize).mock.calls[0];

    view.navigate('migration');
    await submitSLA();
    const [slaRequest] = vi.mocked(phase2Api.simulateSLA).mock.calls[0];
    expect(slaRequest.total_energy_kwh).toBe(6.75);
    expect(slaRequest.steps[0].step_index).toBe(optimizationRequest.step_index);
    expect(slaRequest.time_step_seconds).toBe(optimizationRequest.time_step_seconds);
    expect(slaRequest.steps[0].vms).toEqual(
      optimizationRequest.vms.map((vm) => ({
        vm_id: vm.vm_id,
        host_id: vm.assigned_host_id,
        requested_cpu: vm.requested_cpu,
        requested_memory: vm.requested_memory,
        realized_cpu_utilization: vm.current_cpu_utilization,
      })),
    );
    expect(slaRequest.steps[0].vms[0].realized_cpu_utilization).toBe(0.34);
  });

  it('uses the saved optimization host count, capacities, profile, and assumptions in SLA', async () => {
    const view = renderDashboard('optimization');
    fireEvent.change(screen.getByLabelText('Server count'), { target: { value: '3' } });
    fireEvent.change(screen.getByLabelText('CPU cores per host'), { target: { value: '72' } });
    fireEvent.change(screen.getByLabelText('RAM GB per host'), { target: { value: '256' } });
    await submitOptimization(view);

    view.navigate('migration');
    await submitSLA();
    const [slaRequest] = vi.mocked(phase2Api.simulateSLA).mock.calls[0];
    expect(slaRequest.steps[0].hosts).toHaveLength(3);
    expect(slaRequest.steps[0].hosts).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          host_id: 'host_000',
          cpu_capacity_cores: 72,
          ram_capacity_gb: 256,
          state: 'ACTIVE',
          cpu_overcommit_ratio: 1.5,
          hardware_profile: 'dell_r640',
          assumed_standby_watts: 9.5,
          assumed_low_power_watts: 12,
        }),
        expect.objectContaining({ host_id: 'host_002', cpu_capacity_cores: 72, ram_capacity_gb: 256 }),
      ]),
    );
  });

  it('clears a successful SLA result when a workload feature changes', async () => {
    const view = renderDashboard('optimization');
    await submitOptimization(view);
    view.navigate('migration');
    await submitSLA();
    expect(screen.getByText('12.00%')).toBeInTheDocument();

    changeWorkload(view, '31', '35');
    view.navigate('migration');
    expect(screen.queryByText('12.00%')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Run hypothetical SLA' })).toBeDisabled();
    expect(screen.getByText(/Scenario #1: outdated/)).toBeInTheDocument();
  });

  it('clears the previous SLA result when a new optimization starts and completes', async () => {
    const view = renderDashboard('optimization');
    await submitOptimization(view, optimizationResponse(5.25));
    view.navigate('migration');
    await submitSLA();
    expect(screen.getByText('12.00%')).toBeInTheDocument();

    view.navigate('optimization');
    await submitOptimization(view, optimizationResponse(7.5));
    view.navigate('migration');
    expect(screen.queryByText('12.00%')).not.toBeInTheDocument();
    expect(screen.getByText(/Scenario #2: current/)).toBeInTheDocument();
    expect(screen.getByText(/No hypothetical SLA evaluation has been run for this scenario/)).toBeInTheDocument();
  });

  it('does not leave an older SLA result visible after a later SLA request fails', async () => {
    const view = renderDashboard('optimization');
    await submitOptimization(view);
    view.navigate('migration');
    vi.mocked(phase2Api.simulateSLA)
      .mockResolvedValueOnce(slaResponse)
      .mockRejectedValueOnce(new Error('SLA service unavailable'));
    fireEvent.click(screen.getByRole('button', { name: 'Run hypothetical SLA' }));
    await screen.findByText('12.00%');

    fireEvent.click(screen.getByRole('button', { name: 'Run hypothetical SLA' }));
    expect(screen.queryByText('12.00%')).not.toBeInTheDocument();
    expect(await screen.findByRole('alert')).toHaveTextContent('SLA service unavailable');
    expect(screen.queryByText(/SLA result for optimization scenario/)).not.toBeInTheDocument();
  });

  it('accepts a legitimate zero-energy modeled optimization and submits zero to SLA', async () => {
    const view = renderDashboard('optimization');
    await submitOptimization(view, optimizationResponse(0));
    view.navigate('migration');

    expect(screen.getByRole('button', { name: 'Run hypothetical SLA' })).toBeEnabled();
    expect(screen.getByText(/Energy basis: 0\.0000 kWh from this modeled optimization scenario/)).toBeInTheDocument();
    await submitSLA();
    const [slaRequest] = vi.mocked(phase2Api.simulateSLA).mock.calls[0];
    expect(slaRequest.total_energy_kwh).toBe(0);
  });

  it.each([
    ['missing', optimizationResponse(undefined)],
    ['NaN', optimizationResponse(Number.NaN)],
    ['positive infinity', optimizationResponse(Number.POSITIVE_INFINITY)],
    ['negative infinity', optimizationResponse(Number.NEGATIVE_INFINITY)],
  ])('keeps SLA unavailable for %s modeled energy', async (_label, response) => {
    const view = renderDashboard('optimization');
    await submitOptimization(view, response);
    view.navigate('migration');

    expect(screen.getByRole('button', { name: 'Run hypothetical SLA' })).toBeDisabled();
    expect(screen.getByText(/missing or invalid modeled energy/)).toBeInTheDocument();
    expect(phase2Api.simulateSLA).not.toHaveBeenCalled();
  });

  it.each([
    ['non-simulation', { simulation_only: false }],
    ['non-modeled', { is_modeled_estimate: false }],
    ['measured', { is_measured_energy: true }],
    ['physically modified', { physical_servers_modified: true }],
  ])('keeps SLA unavailable for %s optimization energy', async (_label, responseFlags) => {
    const view = renderDashboard('optimization');
    await submitOptimization(view, optimizationResponse(5.25, responseFlags));
    expect(screen.getByText('Energy provenance unavailable')).toBeInTheDocument();
    view.navigate('migration');

    expect(screen.getByRole('button', { name: 'Run hypothetical SLA' })).toBeDisabled();
    expect(phase2Api.simulateSLA).not.toHaveBeenCalled();
  });
});
