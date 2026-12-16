import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  BarChart3,
  BrainCircuit,
  CheckCircle2,
  Cloud,
  Cpu,
  Database,
  Gauge,
  Loader2,
  Play,
  RefreshCw,
  Server,
  Sparkles,
  Zap,
} from 'lucide-react';
import {
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { phase2Api } from '../services/api';
import {
  Phase2AnomalyResponse,
  Phase2FeatureVector,
  Phase2ForecastResponse,
  Phase2MigrationRequest,
  Phase2MigrationResponse,
  Phase2OptimizeRequest,
  Phase2OptimizeResponse,
  Phase2HostSpec,
  Phase2Status,
  Phase2SLARequest,
  Phase2SLAResponse,
} from '../types/phase2';
import { DashboardPage } from './Sidebar';

interface Phase2DashboardProps {
  activePage: DashboardPage;
  status: Phase2Status | null;
  statusLoading: boolean;
  statusError: string | null;
}

const DEFAULT_FEATURES: Phase2FeatureVector = {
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

const FEATURE_LABELS: Array<[keyof Phase2FeatureVector, string]> = [
  ['avg_cpu', 'Average CPU'],
  ['min_cpu', 'Minimum CPU'],
  ['max_cpu', 'Maximum CPU'],
  ['avg_cpu_lag_1', 'CPU lag 1'],
  ['avg_cpu_lag_2', 'CPU lag 2'],
  ['avg_cpu_lag_3', 'CPU lag 3'],
  ['avg_cpu_roll_min_3', 'Rolling min 3'],
  ['avg_cpu_roll_max_3', 'Rolling max 3'],
  ['avg_cpu_roll_mean_3', 'Rolling mean 3'],
  ['avg_cpu_roll_std_3', 'Rolling std 3'],
  ['avg_cpu_roll_min_6', 'Rolling min 6'],
  ['avg_cpu_roll_max_6', 'Rolling max 6'],
  ['avg_cpu_roll_mean_6', 'Rolling mean 6'],
  ['avg_cpu_roll_std_6', 'Rolling std 6'],
  ['cpu_delta_1', 'CPU delta'],
  ['cpu_spread', 'CPU spread'],
  ['peak_to_avg_ratio', 'Peak / average'],
];

const NOMINAL_INTERVAL_COVERAGE = 0.9;
const REQUESTED_INTERVAL_KEYS = ['cqr_90', 'split_conformal_90'] as const;

interface OptimizationScenarioSnapshot {
  id: number;
  revision: number;
  features: Phase2FeatureVector;
  request: Phase2OptimizeRequest;
  hosts: Phase2HostSpec[];
}

interface OptimizationRun {
  scenario: OptimizationScenarioSnapshot;
  response: Phase2OptimizeResponse;
}

interface SlaEvaluation {
  scenarioId: number;
  energyKwh: number;
  response: Phase2SLAResponse;
}

export function validateFeatureVector(features: Phase2FeatureVector): string | null {
  for (const [key, label] of FEATURE_LABELS) {
    const value = features[key];
    if (!Number.isFinite(value)) {
      return `${label} must be a finite number.`;
    }

    const min = key === 'cpu_delta_1' ? -100 : 0;
    const max = key === 'peak_to_avg_ratio' ? 1_000_000 : 100;
    if (value < min || value > max) {
      return `${label} must be between ${min} and ${max}.`;
    }
  }

  if (features.min_cpu > features.max_cpu) {
    return 'Minimum CPU cannot exceed maximum CPU.';
  }
  if (features.avg_cpu_roll_min_3 > features.avg_cpu_roll_max_3) {
    return 'Rolling minimum (3) cannot exceed rolling maximum (3).';
  }
  if (features.avg_cpu_roll_min_6 > features.avg_cpu_roll_max_6) {
    return 'Rolling minimum (6) cannot exceed rolling maximum (6).';
  }
  return null;
}

export function getRequestedForecastInterval(
  forecast: Phase2ForecastResponse,
) {
  for (const key of REQUESTED_INTERVAL_KEYS) {
    const interval = forecast.intervals?.[key];
    if (
      interval &&
      Math.abs(interval.nominal_coverage - NOMINAL_INTERVAL_COVERAGE) < 0.000001
    ) {
      return interval;
    }
  }
  return null;
}

export function getOptimizationEnergyKwh(
  optimization: Phase2OptimizeResponse | null,
): number | null {
  if (
    !optimization?.simulation_only ||
    optimization.physical_servers_modified ||
    !optimization.is_modeled_estimate ||
    optimization.is_measured_energy
  ) {
    return null;
  }
  const energy = optimization.metrics?.cumulative_energy_kwh;
  return typeof energy === 'number' && Number.isFinite(energy) && energy >= 0
    ? energy
    : null;
}

function captureOptimizationScenario(
  id: number,
  revision: number,
  features: Phase2FeatureVector,
  request: Phase2OptimizeRequest,
): OptimizationScenarioSnapshot {
  const featureSnapshot = { ...features };
  const requestSnapshot: Phase2OptimizeRequest = {
    ...request,
    cluster: { ...request.cluster },
    hosts: request.hosts?.map((host) => ({ ...host })) ?? request.hosts,
    vms: request.vms.map((vm) => ({ ...vm })),
    workload_steps: request.workload_steps?.map((step) => ({ ...step })) ?? request.workload_steps,
  };
  const hostSnapshot = resolveHostConfiguration(requestSnapshot);

  Object.freeze(featureSnapshot);
  Object.freeze(requestSnapshot.cluster);
  requestSnapshot.hosts?.forEach((host) => Object.freeze(host));
  if (requestSnapshot.hosts) Object.freeze(requestSnapshot.hosts);
  requestSnapshot.vms.forEach((vm) => Object.freeze(vm));
  Object.freeze(requestSnapshot.vms);
  requestSnapshot.workload_steps?.forEach((step) => Object.freeze(step));
  if (requestSnapshot.workload_steps) Object.freeze(requestSnapshot.workload_steps);
  Object.freeze(requestSnapshot);
  hostSnapshot.forEach((host) => Object.freeze(host));
  Object.freeze(hostSnapshot);

  return Object.freeze({
    id,
    revision,
    features: featureSnapshot,
    request: requestSnapshot,
    hosts: hostSnapshot,
  });
}

function resolveHostConfiguration(request: Phase2OptimizeRequest): Phase2HostSpec[] {
  if (request.hosts?.length) {
    return request.hosts.map((host) => ({ ...host }));
  }

  const { cluster } = request;
  return Array.from({ length: cluster.num_hosts }, (_, index) => ({
    host_id: `host_${String(index).padStart(3, '0')}`,
    cpu_capacity_cores: cluster.cpu_cores_per_host,
    ram_capacity_gb: cluster.ram_gb_per_host,
    state: 'ACTIVE',
    cpu_overcommit_ratio: cluster.cpu_overcommit_ratio,
    hardware_profile: cluster.hardware_profile,
    assumed_standby_watts: cluster.assumed_standby_watts,
    assumed_low_power_watts: cluster.assumed_low_power_watts,
  }));
}

function hasCompleteOptimizationScenario(scenario: OptimizationScenarioSnapshot): boolean {
  const { request } = scenario;
  const hosts = scenario.hosts;
  const hostIds = new Set(hosts.map((host) => host.host_id));
  const expectedHostCount = request.hosts?.length || request.cluster.num_hosts;

  return (
    validateFeatureVector(scenario.features) === null &&
    Number.isInteger(expectedHostCount) &&
    expectedHostCount > 0 &&
    hosts.length === expectedHostCount &&
    hostIds.size === hosts.length &&
    hosts.every(
      (host) =>
        Number.isFinite(host.cpu_capacity_cores) &&
        host.cpu_capacity_cores > 0 &&
        Number.isFinite(host.ram_capacity_gb) &&
        host.ram_capacity_gb > 0 &&
        Number.isFinite(host.cpu_overcommit_ratio) &&
        host.cpu_overcommit_ratio >= 1 &&
        Number.isFinite(host.assumed_standby_watts) &&
        host.assumed_standby_watts >= 0 &&
        Number.isFinite(host.assumed_low_power_watts) &&
        host.assumed_low_power_watts >= 0,
    ) &&
    Number.isInteger(request.step_index) &&
    request.step_index >= 0 &&
    Number.isFinite(request.time_step_seconds) &&
    request.time_step_seconds > 0 &&
    request.vms.length > 0 &&
    request.vms.every((vm) => Boolean(vm.assigned_host_id) && hostIds.has(vm.assigned_host_id ?? '')) &&
    request.vms.every(
      (vm) =>
        Number.isFinite(vm.requested_cpu) &&
        vm.requested_cpu > 0 &&
        Number.isFinite(vm.requested_memory) &&
        vm.requested_memory > 0 &&
        Number.isFinite(vm.current_cpu_utilization) &&
        vm.current_cpu_utilization >= 0 &&
        vm.current_cpu_utilization <= 1,
    )
  );
}

function createSlaRequest(
  scenario: OptimizationScenarioSnapshot,
  totalEnergyKwh: number,
): Phase2SLARequest | null {
  const hosts = scenario.hosts.map((host) => ({ ...host }));
  const vms = scenario.request.vms.flatMap((vm) => {
    if (!vm.assigned_host_id) return [];
    return [{
      vm_id: vm.vm_id,
      host_id: vm.assigned_host_id,
      requested_cpu: vm.requested_cpu,
      requested_memory: vm.requested_memory,
      realized_cpu_utilization: vm.current_cpu_utilization,
    }];
  });

  if (vms.length !== scenario.request.vms.length || !hosts.length) return null;

  return {
    steps: [
      {
        step_index: scenario.request.step_index,
        hosts,
        vms,
        migrated_vm_ids: [],
        host_anomaly_flags: {},
      },
    ],
    total_energy_kwh: totalEnergyKwh,
    beta_mig: 0.10,
    migration_duration_sec: 30,
    time_step_seconds: scenario.request.time_step_seconds,
    beta_mig_sensitivity_grid: [0.05, 0.10, 0.15],
    hypothetical: true,
  };
}

export function asNumber(value: unknown, fallback = 0): number {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function formatOptionalNumber(value: unknown, digits = 2, suffix = ''): string {
  return typeof value === 'number' && Number.isFinite(value)
    ? `${value.toFixed(digits)}${suffix}`
    : 'Unavailable';
}

export function featurePatch(
  features: Phase2FeatureVector,
  key: keyof Phase2FeatureVector,
  value: number,
): Phase2FeatureVector {
  return { ...features, [key]: value };
}

function ResultAlert({ error }: { error: string | null }) {
  if (!error) return null;
  return (
    <div className="phase2-alert error" role="alert" aria-live="assertive">
      <AlertTriangle size={16} />
      <span>{error}</span>
    </div>
  );
}

function FeatureForm({
  features,
  onChange,
}: {
  features: Phase2FeatureVector;
  onChange: (features: Phase2FeatureVector) => void;
}) {
  return (
    <div className="feature-grid">
      {FEATURE_LABELS.map(([key, label]) => (
        <label className="phase2-field" key={key}>
          <span>{label}</span>
          <input
            type="number"
            value={Number.isFinite(features[key]) ? features[key] : ''}
            step={key === 'peak_to_avg_ratio' ? 0.01 : 0.1}
            onChange={(event) =>
              onChange(
                featurePatch(
                  features,
                  key,
                  event.target.value === '' ? Number.NaN : Number(event.target.value),
                ),
              )
            }
          />
        </label>
      ))}
    </div>
  );
}

export const Phase2Dashboard: React.FC<Phase2DashboardProps> = ({
  activePage,
  status,
  statusLoading,
  statusError,
}) => {
  const [features, setFeatures] = useState<Phase2FeatureVector>(DEFAULT_FEATURES);

  const [horizon, setHorizon] = useState<1 | 3 | 6>(1);
  const [forecastLoading, setForecastLoading] = useState(false);
  const [forecastError, setForecastError] = useState<string | null>(null);
  const [forecasts, setForecasts] = useState<Phase2ForecastResponse[]>([]);

  const [vmId, setVmId] = useState('');
  const [anomalyLoading, setAnomalyLoading] = useState(false);
  const [anomalyError, setAnomalyError] = useState<string | null>(null);
  const [anomaly, setAnomaly] = useState<Phase2AnomalyResponse | null>(null);
  const [anomalyInput, setAnomalyInput] = useState<{
    vmId: string | null;
    features: Phase2FeatureVector;
  } | null>(null);

  const [method, setMethod] = useState('proposed');
  const [numHosts, setNumHosts] = useState(4);
  const [hostCpu, setHostCpu] = useState(56);
  const [hostRam, setHostRam] = useState(192);
  const [vmCount, setVmCount] = useState(4);
  const [optimizeLoading, setOptimizeLoading] = useState(false);
  const [optimizeError, setOptimizeError] = useState<string | null>(null);
  const [optimizationRun, setOptimizationRun] = useState<OptimizationRun | null>(null);
  const optimizationInputRevision = useRef(0);
  const optimizationScenarioSequence = useRef(0);

  const [migrateLoading, setMigrateLoading] = useState(false);
  const [migrateError, setMigrateError] = useState<string | null>(null);
  const [migration, setMigration] = useState<Phase2MigrationResponse | null>(null);
  const [slaLoading, setSlaLoading] = useState(false);
  const [slaError, setSlaError] = useState<string | null>(null);
  const [slaEvaluation, setSlaEvaluation] = useState<SlaEvaluation | null>(null);
  const slaRequestSequence = useRef(0);

  const invalidateSla = () => {
    slaRequestSequence.current += 1;
    setSlaEvaluation(null);
    setSlaError(null);
    setSlaLoading(false);
  };

  const invalidateOptimizationScenario = () => {
    optimizationInputRevision.current += 1;
    setOptimizeError(null);
    invalidateSla();
  };

  const updateFeatures = (nextFeatures: Phase2FeatureVector) => {
    const changed = FEATURE_LABELS.some(
      ([key]) => !Object.is(features[key], nextFeatures[key]),
    );
    if (changed) invalidateOptimizationScenario();
    setFeatures(nextFeatures);
  };

  const updateOptimizationSetting = <T,>(
    current: T,
    next: T,
    setter: (value: T) => void,
  ) => {
    if (!Object.is(current, next)) invalidateOptimizationScenario();
    setter(next);
  };

  useEffect(() => {
    if (status?.supported_optimizers?.length && !status.supported_optimizers.includes(method)) {
      const nextMethod = status.supported_optimizers.includes('proposed')
        ? 'proposed'
        : status.supported_optimizers[0];
      updateOptimizationSetting(method, nextMethod, setMethod);
    }
  }, [status, method]);

  const availableForecastHorizons = useMemo(
    () =>
      status?.status === 'ready' && status.forecasting_ready
        ? status.available_horizons.filter(
        (value): value is 1 | 3 | 6 => value === 1 || value === 3 || value === 6,
          )
        : [],
    [status],
  );

  useEffect(() => {
    if (availableForecastHorizons.length && !availableForecastHorizons.includes(horizon)) {
      setHorizon(availableForecastHorizons[0]);
    }
  }, [availableForecastHorizons, horizon]);

  const runForecast = async () => {
    setForecasts([]);
    setForecastError(null);
    if (!availableForecastHorizons.length) {
      setForecastError('No forecast horizons are currently available from the backend.');
      return;
    }
    const featureError = validateFeatureVector(features);
    if (featureError) {
      setForecastError(featureError);
      return;
    }
    setForecastLoading(true);
    try {
      const results = await Promise.all(
        availableForecastHorizons.map((item) => phase2Api.forecast(item, features)),
      );
      setForecasts(results);
    } catch (error) {
      setForecastError(error instanceof Error ? error.message : 'Forecast request failed');
    } finally {
      setForecastLoading(false);
    }
  };

  const runForecastForSelected = async () => {
    setForecasts([]);
    setForecastError(null);
    if (!availableForecastHorizons.includes(horizon)) {
      setForecastError('The selected forecast horizon is unavailable.');
      return;
    }
    const featureError = validateFeatureVector(features);
    if (featureError) {
      setForecastError(featureError);
      return;
    }
    setForecastLoading(true);
    try {
      setForecasts([await phase2Api.forecast(horizon, features)]);
    } catch (error) {
      setForecastError(error instanceof Error ? error.message : 'Forecast request failed');
    } finally {
      setForecastLoading(false);
    }
  };

  const runAnomaly = async () => {
    setAnomaly(null);
    setAnomalyInput(null);
    setAnomalyError(null);
    const featureError = validateFeatureVector(features);
    if (featureError) {
      setAnomalyError(featureError);
      return;
    }

    setAnomalyLoading(true);
    const submittedFeatures = { ...features };
    const submittedVmId = vmId.trim() || null;
    try {
      const result = await phase2Api.anomaly({
        features: submittedFeatures,
        vm_id: submittedVmId,
        step_index: 0,
      });
      setAnomaly(result);
      setAnomalyInput({ vmId: submittedVmId, features: submittedFeatures });
    } catch (error) {
      setAnomalyError(error instanceof Error ? error.message : 'Anomaly request failed');
    } finally {
      setAnomalyLoading(false);
    }
  };

  const runOptimization = async () => {
    if (!status?.supported_optimizers.includes(method)) {
      setOptimizeError('Select an optimization algorithm reported by the backend.');
      return;
    }
    const submittedFeatures = { ...features };
    const featureError = validateFeatureVector(submittedFeatures);
    if (featureError) {
      setOptimizeError(featureError);
      return;
    }

    const scenarioId = ++optimizationScenarioSequence.current;
    const inputRevision = optimizationInputRevision.current;
    setOptimizationRun(null);
    invalidateSla();
    setOptimizeLoading(true);
    setOptimizeError(null);
    try {
      const vms = Array.from({ length: vmCount }, (_, index) => ({
        vm_id: `vm-app-${String(index + 1).padStart(2, '0')}`,
        requested_cpu: index % 3 === 0 ? 16 : 8,
        requested_memory: index % 3 === 0 ? 48 : 32,
        current_cpu_utilization: submittedFeatures.avg_cpu / 100,
        assigned_host_id: `host_${String(index % numHosts).padStart(3, '0')}`,
      }));
      const payload: Phase2OptimizeRequest = {
        method,
        step_index: 12,
        time_step_seconds: 300,
        cluster: {
          num_hosts: numHosts,
          cpu_cores_per_host: hostCpu,
          ram_gb_per_host: hostRam,
          cpu_overcommit_ratio: 1.5,
          hardware_profile: 'dell_r640',
          assumed_standby_watts: 9.5,
          assumed_low_power_watts: 12,
        },
        vms,
        use_live_phase2_signals: false,
        cpu_safety_margin: 0.85,
        upper_threshold: 0.80,
        lower_threshold: 0.20,
        safety_parameter: null,
        interval_strategy: 'hybrid_anomaly_cqr',
        predictive_upper_bound_mode: 'calibrated_upper',
        idle_target_state: 'STANDBY',
      };
      const scenario = captureOptimizationScenario(
        scenarioId,
        inputRevision,
        submittedFeatures,
        payload,
      );
      const response = await phase2Api.simulateOptimize(payload);
      if (scenarioId === optimizationScenarioSequence.current) {
        setOptimizationRun({ scenario, response });
      }
    } catch (error) {
      if (scenarioId === optimizationScenarioSequence.current) {
        setOptimizeError(error instanceof Error ? error.message : 'Optimization request failed');
      }
    } finally {
      if (scenarioId === optimizationScenarioSequence.current) setOptimizeLoading(false);
    }
  };

  const runSimulationMigration = async () => {
    setMigration(null);
    setMigrateLoading(true);
    setMigrateError(null);
    try {
      const hosts = [
        { host_id: 'host-0', cpu_capacity_cores: hostCpu, ram_capacity_gb: hostRam, state: 'ACTIVE' as const, cpu_overcommit_ratio: 1.5, hardware_profile: 'dell_r640' as const, assumed_standby_watts: 9.5, assumed_low_power_watts: 12 },
        { host_id: 'host-1', cpu_capacity_cores: hostCpu, ram_capacity_gb: hostRam, state: 'ACTIVE' as const, cpu_overcommit_ratio: 1.5, hardware_profile: 'dell_r640' as const, assumed_standby_watts: 9.5, assumed_low_power_watts: 12 },
      ];
      const payload: Phase2MigrationRequest = {
        step_index: 12,
        time_step_seconds: 300,
        hosts,
        vms: [
          { vm_id: 'vm-app-01', requested_cpu: 8, requested_memory: 32, current_cpu_utilization: features.avg_cpu / 100, assigned_host_id: 'host-0' },
          { vm_id: 'vm-app-02', requested_cpu: 8, requested_memory: 32, current_cpu_utilization: 0.25, assigned_host_id: 'host-1' },
        ],
        migrations: [{ vm_id: 'vm-app-01', source_host_id: 'host-0', target_host_id: 'host-1', reason: 'consolidation' }],
        transitions: [{ host_id: 'host-0', target_state: 'STANDBY', reason: 'evacuated_standby' }],
        idle_target_state: 'STANDBY',
        cpu_safety_margin: 0.85,
        cooldown_steps: 2,
      };
      setMigration(await phase2Api.simulateMigrate(payload));
    } catch (error) {
      setMigrateError(error instanceof Error ? error.message : 'Migration simulation failed');
    } finally {
      setMigrateLoading(false);
    }
  };

  const runSimulationSLA = async () => {
    setSlaEvaluation(null);
    setSlaError(null);
    const run = optimizationRun;
    if (
      !run ||
      run.scenario.id !== optimizationScenarioSequence.current ||
      run.scenario.revision !== optimizationInputRevision.current ||
      !hasCompleteOptimizationScenario(run.scenario)
    ) {
      setSlaError('Run optimization again; the current scenario is outdated or incomplete.');
      return;
    }
    const totalEnergyKwh = getOptimizationEnergyKwh(run.response);
    if (totalEnergyKwh === null) {
      setSlaError('SLA is unavailable because the current optimization has no valid modeled energy value.');
      return;
    }
    const payload = createSlaRequest(run.scenario, totalEnergyKwh);
    if (!payload) {
      setSlaError('SLA is unavailable because the saved optimization scenario is incomplete.');
      return;
    }

    const requestId = ++slaRequestSequence.current;
    setSlaLoading(true);
    try {
      const response = await phase2Api.simulateSLA(payload);
      if (
        requestId === slaRequestSequence.current &&
        run.scenario.id === optimizationScenarioSequence.current &&
        run.scenario.revision === optimizationInputRevision.current
      ) {
        setSlaEvaluation({
          scenarioId: run.scenario.id,
          energyKwh: totalEnergyKwh,
          response,
        });
      }
    } catch (error) {
      if (requestId === slaRequestSequence.current) {
        setSlaError(error instanceof Error ? error.message : 'SLA simulation failed');
      }
    } finally {
      if (requestId === slaRequestSequence.current) setSlaLoading(false);
    }
  };

  const forecastChartData = useMemo(
    () =>
      forecasts.map((forecast) => {
        const interval = getRequestedForecastInterval(forecast);
        return {
          name: `${forecast.horizon_minutes} min`,
          point: forecast.point_forecast_cpu_pct,
          lower: interval?.lower_cpu_pct ?? null,
          upper: interval?.upper_cpu_pct ?? null,
          coverage: interval ? `${(interval.nominal_coverage * 100).toFixed(0)}%` : 'Unavailable',
        };
      }),
    [forecasts],
  );

  const scenarioIsComplete = optimizationRun
    ? hasCompleteOptimizationScenario(optimizationRun.scenario)
    : false;
  const optimizationIsCurrent = Boolean(
    optimizationRun &&
    scenarioIsComplete &&
    optimizationRun.scenario.id === optimizationScenarioSequence.current &&
    optimizationRun.scenario.revision === optimizationInputRevision.current,
  );
  const optimizationIsOutdated = Boolean(optimizationRun && !optimizationIsCurrent);
  const optimization = optimizationIsCurrent ? optimizationRun?.response ?? null : null;
  const savedOptimizationEnergyKwh = getOptimizationEnergyKwh(optimizationRun?.response ?? null);
  const optimizationEnergyKwh = optimizationIsCurrent
    ? getOptimizationEnergyKwh(optimization)
    : null;
  const currentSlaEvaluation =
    slaEvaluation !== null &&
    optimizationRun !== null &&
    slaEvaluation.scenarioId === optimizationRun.scenario.id &&
    optimizationIsCurrent
      ? slaEvaluation
      : null;
  const sla = currentSlaEvaluation
    ? currentSlaEvaluation.response
    : null;

  const activeHosts = optimization
    ? optimization.metrics.active_hosts_after ?? null
    : null;
  const inactiveHosts = optimization
    ? optimization.metrics.inactive_or_transitioning_hosts_after ?? null
    : null;

  const renderOverview = () => (
    <div className="phase2-page-grid">
      {statusLoading ? (
        <div className="phase2-loading"><Loader2 size={18} className="spin" /> Loading backend status...</div>
      ) : (
        <>
          <ResultAlert error={statusError} />
          <div className="phase2-kpi-grid">
            <article className="phase2-kpi-card">
              <div className="phase2-kpi-icon teal"><Cloud size={18} /></div>
              <div>
                <span>Backend status</span>
                <strong>{status?.status === 'ready' ? 'Ready' : 'Unavailable'}</strong>
                <small>{status?.models_ready ? 'Validated AI models' : 'Artifacts or references missing'}</small>
              </div>
            </article>
            <article className="phase2-kpi-card">
              <div className="phase2-kpi-icon blue"><Activity size={18} /></div>
              <div>
                <span>Forecast horizons</span>
                <strong>{status?.supported_horizons?.length ? status.supported_horizons.join(', ') : 'Unavailable'} steps</strong>
                <small>{status?.available_horizons?.length ? 'Available artifact horizons' : 'No horizons currently available'}</small>
              </div>
            </article>
            <article className="phase2-kpi-card">
              <div className="phase2-kpi-icon amber"><AlertTriangle size={18} /></div>
              <div>
                <span>Anomaly detector</span>
                <strong>{status?.anomaly_detector_fitted ? 'Fitted' : 'Unavailable'}</strong>
                <small>{status?.anomaly_reference_available ? 'Reference data available' : 'Reference data unavailable'}</small>
              </div>
            </article>
            <article className="phase2-kpi-card">
              <div className="phase2-kpi-icon navy"><Server size={18} /></div>
              <div>
                <span>Optimization result</span>
                <strong>{activeHosts !== null ? `${activeHosts} active` : optimizationIsOutdated ? 'Outdated' : optimization ? 'Unavailable' : optimizeLoading ? 'Running' : 'Not run'}</strong>
                <small>{inactiveHosts !== null ? `${inactiveHosts} inactive or transitioning` : optimizationIsOutdated ? 'Rerun with current inputs' : optimization ? 'Returned metric unavailable' : 'Run a simulation to populate'}</small>
              </div>
            </article>
          </div>

          <div className="phase2-grid-2">
            <section className="phase2-card">
              <div className="phase2-card-header">
                <div>
                  <span className="phase2-eyebrow">AI Workload Summary</span>
                  <h3>Latest forecast snapshot</h3>
                </div>
              </div>
              {forecasts.length ? (
                <div className="phase2-summary-lines">
                  {forecasts.map((forecast) => (
                    <div className="phase2-summary-line" key={forecast.horizon_steps}>
                      <span>{forecast.horizon_minutes} minutes</span>
                      <strong>{forecast.point_forecast_cpu_pct.toFixed(1)}% CPU</strong>
                    </div>
                  ))}
                </div>
              ) : (
                <div className="phase2-empty">No forecast requested yet. Open Workload Forecast to run an API prediction.</div>
              )}
            </section>

            <section className="phase2-card">
              <div className="phase2-card-header">
                <div>
                  <span className="phase2-eyebrow">Latest anomaly</span>
                  <h3>Anomaly indicator</h3>
                </div>
              </div>
              {anomalyLoading ? (
                <div className="phase2-loading"><Loader2 size={18} className="spin" /> Analyzing the submitted feature vector...</div>
              ) : anomaly ? (
                <div className="phase2-status-row">
                  <div className={`phase2-status-dot ${anomaly.is_anomaly ? 'critical' : 'normal'}`} />
                  <div>
                    <strong>{anomaly.is_anomaly ? 'Anomaly detected' : 'No anomaly detected'}</strong>
                    <span>Score: {anomaly.anomaly_score?.toFixed(4) ?? 'Unavailable'} — indicator, not probability</span>
                  </div>
                </div>
              ) : (
                <div className="phase2-empty">No anomaly request has been run in this session.</div>
              )}
            </section>
          </div>

          <section className="phase2-card explanation-card">
            <div className="explanation-icon"><BrainCircuit size={20} /></div>
            <div>
              <span className="phase2-eyebrow">AI Decision Explanation</span>
              <p>
                {optimization
                  ? `${optimization.optimizer_name} produced a simulation plan with ${asNumber(optimization.metrics?.active_hosts_after)} active hosts and ${asNumber(optimization.metrics?.inactive_or_transitioning_hosts_after)} inactive or transitioning hosts. This explanation is derived only from the returned plan; it is not a universal superiority claim.`
                  : optimizationIsOutdated
                    ? 'The saved optimization scenario is outdated. Rerun optimization before using its result.'
                  : forecasts.length
                    ? `The latest forecast spans ${forecasts.map((item) => `${item.horizon_minutes} minutes`).join(', ')}. Intervals describe model uncertainty and must not be interpreted as guaranteed future values.`
                    : 'Run a forecast or simulation to generate an explanation from actual backend results.'}
              </p>
            </div>
          </section>
        </>
      )}
    </div>
  );

  const renderForecast = () => (
    <div className="phase2-page-grid">
      <section className="phase2-card input-card">
        <div className="phase2-card-header">
          <div>
            <span className="phase2-eyebrow">User-supplied model input</span>
            <h3>Editable example feature vector</h3>
          </div>
          <button type="button" className="phase2-secondary-button" onClick={() => updateFeatures(DEFAULT_FEATURES)}>
            <RefreshCw size={14} /> Reset example
          </button>
        </div>
        <p className="phase2-method-note">
          Predictions use only the 17 values supplied here. These defaults are examples, not live telemetry or measured CPU observations.
        </p>
        <FeatureForm features={features} onChange={updateFeatures} />
        <div className="phase2-action-row">
          <select
            aria-label="Forecast horizon"
            value={availableForecastHorizons.includes(horizon) ? horizon : ''}
            disabled={!availableForecastHorizons.length}
            onChange={(event) => setHorizon(Number(event.target.value) as 1 | 3 | 6)}
          >
            {availableForecastHorizons.length ? (
              availableForecastHorizons.map((steps) => (
                <option key={steps} value={steps}>{steps * 5} minutes</option>
              ))
            ) : (
              <option value="">No available horizons</option>
            )}
          </select>
          <button
            type="button"
            className="phase2-primary-button"
            onClick={runForecastForSelected}
            disabled={forecastLoading || !availableForecastHorizons.includes(horizon)}
          >
            {forecastLoading ? <Loader2 size={16} className="spin" /> : <Play size={16} />}
            Run selected forecast
          </button>
          <button
            type="button"
            className="phase2-secondary-button"
            onClick={runForecast}
            disabled={forecastLoading || !availableForecastHorizons.length}
          >
            All horizons
          </button>
        </div>
        {statusError && <ResultAlert error={statusError} />}
        {status?.status === 'unavailable' && (
          <div className="phase2-empty">Forecast models are unavailable; no forecast request can be made.</div>
        )}
        {forecastError && <ResultAlert error={forecastError} />}
      </section>

      <section className="phase2-card chart-card">
        <div className="phase2-card-header">
          <div>
            <span className="phase2-eyebrow">Model output</span>
            <h3>Forecast from supplied feature inputs</h3>
          </div>
        </div>
        {forecastChartData.length ? (
          <>
            <ResponsiveContainer width="100%" height={320}>
              <ComposedChart data={forecastChartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e6eaf0" />
                <XAxis dataKey="name" />
                <YAxis domain={[0, 100]} unit="%" />
                <Tooltip />
                <Legend />
                <Line type="monotone" dataKey="point" stroke="#0f766e" strokeWidth={3} dot={{ r: 4 }} name="Predicted CPU" />
                <Line type="monotone" dataKey="lower" stroke="#64748b" strokeDasharray="4 4" name="90% interval lower bound" connectNulls={false} />
                <Line type="monotone" dataKey="upper" stroke="#c26b28" strokeDasharray="4 4" name="90% interval upper bound" connectNulls={false} />
              </ComposedChart>
            </ResponsiveContainer>
            <p className="phase2-method-note">
              {forecastChartData.some((item) => item.coverage !== 'Unavailable')
                ? `Nominal interval coverage reported by the API: ${Array.from(new Set(forecastChartData.map((item) => item.coverage).filter((value) => value !== 'Unavailable'))).join(', ')}.`
                : 'The requested nominal 90% prediction interval is unavailable; no bounds are plotted.'}
            </p>
            {forecastChartData.some((item) => item.coverage === 'Unavailable') && (
              <p className="phase2-method-note">Interval bounds are unavailable for one or more returned horizons.</p>
            )}
          </>
        ) : (
          <div className="phase2-empty chart-empty">Run a forecast to view predicted CPU and any API-returned uncertainty interval.</div>
        )}
      </section>

      {forecasts.length > 0 && (
        <section className="phase2-card phase2-span-2">
          <div className="phase2-card-header">
            <div>
              <span className="phase2-eyebrow">Prediction detail</span>
              <h3>Returned forecast and 90% interval</h3>
            </div>
          </div>
          <div className="phase2-table-wrap">
            <table className="phase2-table">
              <thead>
                <tr>
                  <th>Horizon</th>
                  <th>Point forecast</th>
                  <th>Interval method</th>
                  <th>Nominal coverage (API)</th>
                  <th>Lower bound</th>
                  <th>Upper bound</th>
                  <th>Model</th>
                </tr>
              </thead>
              <tbody>
                {forecasts.map((forecast) => {
                  const interval = getRequestedForecastInterval(forecast);
                  return (
                    <tr key={forecast.horizon_steps}>
                      <td>{forecast.horizon_minutes} min</td>
                      <td>{forecast.point_forecast_cpu_pct.toFixed(2)}%</td>
                      <td>{interval?.method ?? 'Unavailable'}</td>
                      <td>{interval ? `${(interval.nominal_coverage * 100).toFixed(0)}%` : 'Unavailable'}</td>
                      <td>{interval ? `${interval.lower_cpu_pct.toFixed(2)}%` : 'Unavailable'}</td>
                      <td>{interval ? `${interval.upper_cpu_pct.toFixed(2)}%` : 'Unavailable'}</td>
                      <td>{String(forecast.model_info?.selected_point_model_name ?? 'Unavailable')}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          {forecasts[0]?.prediction_notice && (
            <p className="phase2-method-note">{forecasts[0].prediction_notice}</p>
          )}
        </section>
      )}
    </div>
  );

  const renderAnomaly = () => (
    <div className="phase2-page-grid">
      <section className="phase2-card input-card">
        <div className="phase2-card-header">
          <div>
            <span className="phase2-eyebrow">Isolation Forest input</span>
            <h3>Editable example feature vector</h3>
          </div>
        </div>
        <p className="phase2-method-note">
          The detector scores only the values supplied here. Defaults are examples, not live telemetry or measured observations.
        </p>
        <FeatureForm features={features} onChange={updateFeatures} />
        <label className="phase2-field">
          <span>VM identifier (optional)</span>
          <input value={vmId} onChange={(event) => setVmId(event.target.value)} />
        </label>
        <button type="button" className="phase2-primary-button" onClick={runAnomaly} disabled={anomalyLoading}>
          {anomalyLoading ? <Loader2 size={16} className="spin" /> : <BrainCircuit size={16} />}
          Analyze anomaly
        </button>
        <ResultAlert error={anomalyError} />
      </section>

      <section className="phase2-card">
        <div className="phase2-card-header">
          <div>
            <span className="phase2-eyebrow">Detector result</span>
            <h3>Anomaly indicator</h3>
          </div>
        </div>
        {anomalyLoading ? (
          <div className="phase2-loading"><Loader2 size={18} className="spin" /> Analyzing the submitted feature vector...</div>
        ) : anomaly ? (
          <div className="anomaly-result">
            <div className={`anomaly-badge ${anomaly.is_anomaly ? 'critical' : 'normal'}`}>
              {anomaly.is_anomaly ? <AlertTriangle size={18} /> : <CheckCircle2 size={18} />}
              {anomaly.is_anomaly ? 'Anomaly detected' : 'No anomaly detected'}
            </div>
            <div className="anomaly-metrics">
              <div><span>Anomaly score</span><strong>{anomaly.anomaly_score?.toFixed(4) ?? 'Unavailable'}</strong></div>
              <div><span>Severity</span><strong>{(anomaly.anomaly_severity * 100).toFixed(1)}%</strong></div>
              <div><span>Direction</span><strong>{anomaly.direction}</strong></div>
            </div>
            <p className="phase2-method-note">
              {anomaly.score_explanation} Scores are anomaly indicators, not calibrated probabilities.
            </p>
          </div>
        ) : (
          <div className="phase2-empty chart-empty">No result is available for the current request.</div>
        )}
        {anomaly && anomalyInput && (
          <div className="phase2-request-context">
            <p><strong>Analyzed VM:</strong> {anomalyInput.vmId ?? 'No VM identifier supplied'}</p>
            <p>
              <strong>Submitted average CPU:</strong> {anomalyInput.features.avg_cpu.toFixed(2)}%
              {' · '}<strong>Minimum:</strong> {anomalyInput.features.min_cpu.toFixed(2)}%
              {' · '}<strong>Maximum:</strong> {anomalyInput.features.max_cpu.toFixed(2)}%
            </p>
            <details>
              <summary>View exact submitted 17-feature vector</summary>
              <dl className="phase2-feature-context">
                {FEATURE_LABELS.map(([key, label]) => (
                  <div key={key}>
                    <dt>{label}</dt>
                    <dd>{anomalyInput.features[key]}</dd>
                  </div>
                ))}
              </dl>
            </details>
          </div>
        )}
      </section>
    </div>
  );

  const renderEnergy = () => (
    <div className="phase2-page-grid">
      <section className="phase2-card phase2-span-2">
        <div className="phase2-card-header">
          <div>
            <span className="phase2-eyebrow">Energy accounting</span>
            <h3>Modeled simulation energy</h3>
          </div>
        </div>
        {optimization ? (
          <div className="energy-layout">
            <div className="phase2-kpi-grid-three">
              <div className="phase2-kpi-card">
                <span>Cumulative energy</span>
                <strong>{formatOptionalNumber(optimization.metrics.cumulative_energy_kwh, 4, ' kWh')}</strong>
                <small>Modeled result</small>
              </div>
              <div className="phase2-kpi-card">
                <span>Migration overhead</span>
                <strong>{formatOptionalNumber(optimization.metrics.migration_energy_kwh, 6, ' kWh')}</strong>
                <small>Assumed parameter</small>
              </div>
              <div className="phase2-kpi-card">
                <span>Transition overhead</span>
                <strong>{formatOptionalNumber(optimization.metrics.transition_energy_kwh, 6, ' kWh')}</strong>
                <small>Assumed parameter</small>
              </div>
            </div>
            <div className="phase2-chart-placeholder">
              <BarChart3 size={20} />
              <span>Baseline comparison unavailable in the current API response</span>
            </div>
          </div>
        ) : (
          <div className="phase2-empty chart-empty">
            {optimizationIsOutdated
              ? 'The saved optimization result is outdated and cannot be presented as current energy. Rerun optimization.'
              : 'Run a server optimization simulation to populate modeled energy values.'}
          </div>
        )}
      </section>
      <section className="phase2-card">
        <div className="phase2-card-header">
          <div><span className="phase2-eyebrow">Scientific integrity</span><h3>Energy provenance</h3></div>
        </div>
        <div className="phase2-provenance">
          <div><CheckCircle2 size={15} /> SPECpower active power is measured benchmark input.</div>
          <div><AlertTriangle size={15} /> Standby, low-power and transition parameters are assumptions.</div>
          <div><AlertTriangle size={15} /> Migration energy is an assumed simulation cost.</div>
          <div><Cloud size={15} /> Azure telemetry represents a trace, not live measured energy.</div>
        </div>
      </section>
    </div>
  );

  const renderOptimization = () => (
    <div className="phase2-page-grid">
      <section className="phase2-card input-card">
        <div className="phase2-card-header">
          <div>
            <span className="phase2-eyebrow">Simulation workspace</span>
            <h3>Optimization configuration</h3>
          </div>
          <span className="phase2-simulation-badge">Simulation only</span>
        </div>
        <div className="phase2-form-grid">
          <label className="phase2-field">
            <span>Algorithm</span>
            <select
              value={method}
              disabled={statusLoading || !status?.supported_optimizers.length}
              onChange={(event) =>
                updateOptimizationSetting(method, event.target.value, setMethod)
              }
            >
              {(status?.supported_optimizers ?? []).map((item) => (
                <option key={item} value={item}>{item}</option>
              ))}
            </select>
          </label>
          <label className="phase2-field"><span>Server count</span><input type="number" min={1} value={numHosts} onChange={(event) => updateOptimizationSetting(numHosts, Number(event.target.value), setNumHosts)} /></label>
          <label className="phase2-field"><span>CPU cores per host</span><input type="number" min={1} value={hostCpu} onChange={(event) => updateOptimizationSetting(hostCpu, Number(event.target.value), setHostCpu)} /></label>
          <label className="phase2-field"><span>RAM GB per host</span><input type="number" min={1} value={hostRam} onChange={(event) => updateOptimizationSetting(hostRam, Number(event.target.value), setHostRam)} /></label>
          <label className="phase2-field"><span>VM count</span><input type="number" min={1} max={500} value={vmCount} onChange={(event) => updateOptimizationSetting(vmCount, Number(event.target.value), setVmCount)} /></label>
        </div>
        {optimizationIsOutdated && (
          <div className="phase2-empty" role="status">
            This optimization result is outdated or incomplete because scenario inputs changed. Rerun the simulation before using its energy in SLA.
          </div>
        )}
        <button
          type="button"
          className="phase2-primary-button"
          onClick={runOptimization}
          disabled={optimizeLoading || statusLoading || !status?.supported_optimizers.includes(method)}
        >
          {optimizeLoading ? <Loader2 size={16} className="spin" /> : <Sparkles size={16} />}
          Run simulation
        </button>
        {statusLoading && <p className="phase2-method-note">Loading the backend's supported optimization algorithms…</p>}
        {!statusLoading && !status?.supported_optimizers.length && (
          <p className="phase2-method-note">Supported algorithms are unavailable until backend status is available.</p>
        )}
        <ResultAlert error={optimizeError} />
      </section>

      <section className="phase2-card chart-card">
        <div className="phase2-card-header">
          <div>
            <span className="phase2-eyebrow">Placement result</span>
            <h3>Host and VM state</h3>
          </div>
        </div>
        {optimization ? (
          <div className="host-list">
            {(optimization.cluster_state?.hosts ?? []).map((host, index) => (
              <div className="host-row" key={String(host.host_id ?? index)}>
                <div className="host-row-title">
                  <Server size={15} />
                  <strong>{String(host.host_id ?? `Host ${index + 1}`)}</strong>
                  <span className={`phase2-state ${String(host.state).toLowerCase()}`}>{String(host.state)}</span>
                </div>
                <div className="resource-line">
                  <span>CPU</span>
                  <div><div style={{ width: `${Math.min(100, asNumber(host.cpu_utilization_ratio) * 100)}%` }} /></div>
                  <strong>{asNumber(host.cpu_utilization_ratio).toFixed(2)} ratio</strong>
                </div>
                <div className="resource-line">
                  <span>RAM</span>
                  <div><div style={{ width: `${Math.min(100, asNumber(host.ram_utilization_ratio) * 100)}%` }} /></div>
                  <strong>{asNumber(host.ram_utilization_ratio).toFixed(2)} ratio</strong>
                </div>
              </div>
            ))}
          </div>
        ) : (
          <div className="phase2-empty chart-empty">
            {optimizeLoading
              ? 'Optimization simulation is running.'
              : optimizationIsOutdated
                ? 'This optimization result is outdated. Rerun with the current scenario inputs.'
                : 'No optimization result yet.'}
          </div>
        )}
      </section>

      {optimization && (
        <section className="phase2-card phase2-span-2">
          <div className="phase2-card-header">
            <div>
              <span className="phase2-eyebrow">Optimization metrics</span>
              <h3>Returned simulation summary</h3>
            </div>
            <span className="phase2-simulation-badge">
              {getOptimizationEnergyKwh(optimization) === null
                ? 'Energy provenance unavailable'
                : 'Modeled result'}
            </span>
          </div>
          <p className="phase2-method-note">
            Result for current optimization scenario #{optimizationRun?.scenario.id}: {optimizationRun?.scenario.request.method},
            {' '}{optimizationRun?.scenario.request.cluster.num_hosts} hosts,
            {' '}{optimizationRun?.scenario.request.vms.length} VMs,
            {' '}average CPU {optimizationRun?.scenario.features.avg_cpu}%.
          </p>
          <div className="phase2-kpi-grid-three">
            <div className="phase2-kpi-card"><span>Active hosts</span><strong>{asNumber(optimization.metrics?.active_hosts_after)}</strong><small>After optimization</small></div>
            <div className="phase2-kpi-card"><span>Inactive hosts</span><strong>{asNumber(optimization.metrics?.inactive_or_transitioning_hosts_after)}</strong><small>Inactive or transitioning</small></div>
            <div className="phase2-kpi-card"><span>Model energy</span><strong>{formatOptionalNumber(optimization.metrics.cumulative_energy_kwh, 4, ' kWh')}</strong><small>Simulation estimate</small></div>
          </div>
          <p className="phase2-method-note">{optimization.disclaimers?.comparative_disclaimer ?? 'This result is not proof of universal superiority.'}</p>
        </section>
      )}
    </div>
  );

  const renderMigration = () => (
    <div className="phase2-page-grid">
      <section className="phase2-card input-card">
        <div className="phase2-card-header">
          <div>
            <span className="phase2-eyebrow">Migration simulation</span>
            <h3>Candidate migration</h3>
          </div>
          <span className="phase2-simulation-badge">Simulation first</span>
        </div>
        <div className="migration-flow">
          <div><span>Example source</span><strong>host-0</strong></div>
          <div className="migration-arrow">→</div>
          <div><span>Example destination</span><strong>host-1</strong></div>
        </div>
        <p className="phase2-method-note">
          Example simulation data only: VM identifiers vm-app-01 and vm-app-02, hosts host-0 and host-1.
          No cluster inventory is connected. The simulation does not move a real VM or change infrastructure.
        </p>
        <div className="phase2-action-row">
          <button type="button" className="phase2-primary-button" onClick={runSimulationMigration} disabled={migrateLoading}>
            {migrateLoading ? <Loader2 size={16} className="spin" /> : <Play size={16} />}
            Run example migration simulation
          </button>
        </div>
        <div className="phase2-empty">
          Operational migration is unavailable in this dashboard because no infrastructure-backed proposal or user-selected target exists.
        </div>
        <ResultAlert error={migrateError} />
      </section>

      <section className="phase2-card">
        <div className="phase2-card-header">
          <div><span className="phase2-eyebrow">Safety result</span><h3>Migration events</h3></div>
        </div>
        {migration ? (
          <>
            <p className="phase2-method-note">
              {migration.execution_notice} {migration.simulation_only && !migration.physical_servers_modified
                ? 'Simulation only; physical servers were not modified.'
                : 'Unexpected execution state; inspect the returned result before proceeding.'}
            </p>
            <div className="phase2-table-wrap">
              <table className="phase2-table">
                <thead><tr><th>VM</th><th>Status</th><th>Reason</th><th>Source</th><th>Destination</th></tr></thead>
                <tbody>
                  {(migration.migration_events ?? []).map((event, index) => (
                    <tr key={index}>
                      <td>{String(event.vm_id ?? 'Unavailable')}</td>
                      <td>{String(event.status ?? 'Unavailable')}</td>
                      <td>{String(event.rejection_reason ?? event.reason ?? 'Validated')}</td>
                      <td>{String(event.source_host_id ?? 'Unavailable')}</td>
                      <td>{String(event.target_host_id ?? 'Unavailable')}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        ) : (
          <div className="phase2-empty">No migration request has been run.</div>
        )}
      </section>

      <section className="phase2-card phase2-span-2">
        <div className="phase2-card-header">
          <div>
            <span className="phase2-eyebrow">SLA evaluation</span>
            <h3>Simulation SLA metrics</h3>
          </div>
          <span className={`phase2-state ${optimizationIsCurrent ? 'ready' : 'standby'}`} role="status">
            {optimizationRun
              ? `Scenario #${optimizationRun.scenario.id} ${optimizationIsCurrent ? 'current' : 'outdated'}`
              : optimizeLoading
                ? 'Optimization running'
                : 'Optimization unavailable'}
          </span>
          <button
            type="button"
            className="phase2-secondary-button"
            onClick={runSimulationSLA}
            disabled={slaLoading || !optimizationIsCurrent || optimizationEnergyKwh === null}
          >
            {slaLoading ? <Loader2 size={15} className="spin" /> : <Gauge size={15} />}
            Run hypothetical SLA
          </button>
        </div>
        <p className="phase2-method-note">
          Hypothetical evaluation only; SLA uses the captured host and VM request from the optimization scenario, not live inventory.
          {optimizationRun && (
            <>
              {' '}Scenario #{optimizationRun.scenario.id}: {optimizationIsCurrent ? 'current' : 'outdated'},
              {' '}{optimizationRun.scenario.request.method},
              {' '}{optimizationRun.scenario.request.cluster.num_hosts} hosts at
              {' '}{optimizationRun.scenario.request.cluster.cpu_cores_per_host} CPU cores and
              {' '}{optimizationRun.scenario.request.cluster.ram_gb_per_host} GB RAM per host,
              {' '}{optimizationRun.scenario.request.vms.length} VMs,
              {' '}average CPU {optimizationRun.scenario.features.avg_cpu}%.
            </>
          )}
          {optimizationIsCurrent && optimizationEnergyKwh !== null
            ? ` Energy basis: ${optimizationEnergyKwh.toFixed(4)} kWh from this modeled optimization scenario.`
            : optimizationIsOutdated
              ? ` The saved scenario is outdated and cannot be used for SLA.${savedOptimizationEnergyKwh === null ? '' : ` Its ${savedOptimizationEnergyKwh.toFixed(4)} kWh energy result is not eligible.`} Rerun optimization.`
              : !optimizationRun
                ? ' SLA is unavailable until a complete optimization scenario returns a valid modeled energy value.'
                : !scenarioIsComplete
                  ? ' SLA is unavailable because the saved scenario snapshot is incomplete.'
                  : ' SLA is unavailable because the optimization returned missing or invalid modeled energy.'}
        </p>
        {optimizationRun && (
          <details className="phase2-method-note">
            <summary>View captured scenario inputs</summary>
            <pre style={{ maxHeight: 240, overflow: 'auto', whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' }}>
              {JSON.stringify(
                {
                  workload_features: optimizationRun.scenario.features,
                  optimization_request: optimizationRun.scenario.request,
                  effective_hosts: optimizationRun.scenario.hosts,
                },
                null,
                2,
              )}
            </pre>
          </details>
        )}
        <ResultAlert error={slaError} />
        {sla ? (
          <>
            <p className="phase2-method-note">
              SLA result for optimization scenario #{currentSlaEvaluation?.scenarioId}; energy basis {currentSlaEvaluation?.energyKwh.toFixed(4) ?? 'Unavailable'} kWh.
            </p>
            <div className="phase2-kpi-grid-three">
              <div className="phase2-kpi-card">
                <span>SLATAH</span>
                <strong>{formatOptionalNumber(sla.measured_simulation_outcomes?.slatah_pct, 2, '%')}</strong>
                <small>Observed within simulation</small>
              </div>
              <div className="phase2-kpi-card">
                <span>PDM</span>
                <strong>{formatOptionalNumber(sla.assumption_dependent_and_derived_metrics?.pdm_pct, 2, '%')}</strong>
                <small>Assumption-dependent</small>
              </div>
              <div className="phase2-kpi-card">
                <span>SLAV</span>
                <strong>{formatOptionalNumber(sla.assumption_dependent_and_derived_metrics?.slav_pct, 2, '%')}</strong>
                <small>Derived metric</small>
              </div>
              <div className="phase2-kpi-card">
                <span>ESV</span>
                <strong>{formatOptionalNumber(sla.assumption_dependent_and_derived_metrics?.esv_kwh, 4, ' kWh')}</strong>
                <small>Assumption-dependent energy value</small>
              </div>
            </div>
            <p className="phase2-method-note">
              Assumptions returned by the API: beta_mig {formatOptionalNumber(sla.assumptions.beta_mig, 3)},
              {' '}migration duration {formatOptionalNumber(sla.assumptions.migration_duration_sec, 0, ' s')},
              {' '}time step {formatOptionalNumber(sla.assumptions.time_step_seconds, 0, ' s')}.
              SLATAH is a simulation outcome; PDM, SLAV and ESV are assumption-dependent or derived, not measured facility results.
            </p>
          </>
        ) : (
          <div className="phase2-empty">
            {optimizationIsOutdated
              ? 'SLA is unavailable because the optimization scenario is outdated. Rerun optimization.'
              : !optimizationRun
                ? 'SLA evaluation is unavailable until a current optimization scenario is available.'
                : !optimizationIsCurrent
                  ? 'SLA is unavailable because the saved optimization scenario is incomplete.'
                  : optimizationEnergyKwh === null
                    ? 'SLA is unavailable because the current optimization has no valid modeled energy value.'
                    : slaLoading
                      ? 'Hypothetical SLA evaluation is running.'
                      : 'No hypothetical SLA evaluation has been run for this scenario.'}
          </div>
        )}
      </section>
    </div>
  );

  const renderSystem = () => (
    <div className="phase2-page-grid">
      <section className="phase2-card phase2-span-2">
        <div className="phase2-card-header">
          <div><span className="phase2-eyebrow">Backend readiness</span><h3>System status</h3></div>
          {statusLoading
            ? <span className="phase2-state standby">Checking</span>
            : status?.status === 'ready'
              ? <span className="phase2-state ready">Ready</span>
              : status
                ? <span className="phase2-state standby">Unavailable</span>
                : <span className="phase2-state standby">Status error</span>}
        </div>
        {statusError && <ResultAlert error={statusError} />}
        {statusLoading && <div className="phase2-loading"><Loader2 size={18} className="spin" /> Checking backend status...</div>}
        {status ? (
          <div className="system-grid">
            <div><span>Forecasting</span><strong>{status.forecasting_ready ? 'Ready' : 'Unavailable'}</strong></div>
            <div><span>Anomaly detector</span><strong>{status.anomaly_detector_fitted ? 'Fitted' : 'Unavailable'}</strong></div>
            <div><span>Models ready</span><strong>{status.models_ready ? 'Yes' : 'No'}</strong></div>
            <div><span>Supported horizons</span><strong>{status.supported_horizons.join(', ')}</strong></div>
            <div><span>Supported optimizers</span><strong>{status.supported_optimizers.join(', ')}</strong></div>
            <div><span>Feature count</span><strong>{status.expected_feature_count}</strong></div>
          </div>
        ) : (
          <div className="phase2-empty">Backend status has not been retrieved.</div>
        )}
      </section>
      <section className="phase2-card">
        <div className="phase2-card-header"><div><span className="phase2-eyebrow">Scientific scope</span><h3>Model provenance</h3></div></div>
        <div className="phase2-provenance">
          <div><Database size={15} /> Azure 2019 workload trace</div>
          <div><Cpu size={15} /> SPECpower server power profiles</div>
          <div><AlertTriangle size={15} /> Dynamic RAM utilization is not measured</div>
          <div><Zap size={15} /> Energy and migration values are modeled</div>
        </div>
      </section>
    </div>
  );

  if (activePage === 'forecast') return renderForecast();
  if (activePage === 'anomaly') return renderAnomaly();
  if (activePage === 'energy') return renderEnergy();
  if (activePage === 'optimization') return renderOptimization();
  if (activePage === 'migration') return renderMigration();
  if (activePage === 'system') return renderSystem();
  return renderOverview();
};