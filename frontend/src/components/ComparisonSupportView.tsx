import { useEffect, useState } from 'react';
import { Archive, ArrowRight, CircleHelp } from 'lucide-react';
import type { Phase2Status } from '../types/phase2';
import type { ConsolidationComparisonResponse } from '../types/comparison';
import type { DashboardPage } from './Sidebar';
import { ResearchArchiveModal } from './ResearchArchiveModal';
import { toProductLanguage } from '../utils/productLanguage';
import { experimentApi } from '../services/api';
import type { DatasetAvailability, ExperimentResult } from '../types/experiments';
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';

interface ResearchBaselineView {
  name?: string;
  title?: string;
  baseline_type?: string;
  authors?: string;
  year?: number;
  doi?: string;
  method?: string;
  provenance?: string;
  comparability?: string;
}

interface ComparisonSupportViewProps {
  page: Exclude<DashboardPage, 'comparison'>;
  comparison: ConsolidationComparisonResponse | null;
  experiment: ExperimentResult | null;
  status: Phase2Status | null;
  statusLoading: boolean;
  statusError: string | null;
  onRunComparison: () => void;
}

const PAGE_COPY: Record<Exclude<DashboardPage, 'comparison'>, { title: string; subtitle: string }> = {
  overview: { title: 'Dashboard', subtitle: 'A transparent view of the latest simulation.' },
  datasets: { title: 'Dataset & Workload Configuration', subtitle: 'Inspect locally available datasets and workload provenance.' },
  benchmark: { title: 'Benchmark Comparison', subtitle: 'Seven-method dataset results, separate from the two-method scenario comparison.' },
  ai: { title: 'AI Insights', subtitle: 'Explanations generated only from measured experiment metrics.' },
  forecast: { title: 'Workload Forecast', subtitle: 'Forecast results are shown only when returned by a simulation.' },
  energy: { title: 'Energy Analytics', subtitle: 'Compare modeled energy from the same submitted workload.' },
  anomaly: { title: 'Anomaly Detection', subtitle: 'No independent example analysis is run from this view.' },
  optimization: { title: 'Server Optimization', subtitle: 'Review Proposed AI Implementation outcomes from the latest simulation.' },
  migration: { title: 'Migration & SLA', subtitle: 'Review migration, overload, and SLA-related simulation metrics.' },
  history: { title: 'Experiment History', subtitle: 'Read-only research archive and benchmark reference.' },
  research: { title: 'Research & Benchmark References', subtitle: 'Implementation provenance and published-reference separation.' },
  reports: { title: 'Reports', subtitle: 'Downloadable structured reports from stored experiments.' },
  system: { title: 'System Information', subtitle: 'Backend readiness and simulation provenance.' },
};

function EmptyState({ onRunComparison }: { onRunComparison: () => void }) {
  return (
    <div className="support-empty-state">
      <CircleHelp size={25} />
      <strong>No simulation results yet</strong>
      <p>Enter a scenario and start a simulation to populate this view. No example optimization or migration is run automatically.</p>
      <button className="action-btn primary" type="button" onClick={onRunComparison}>
        Open Simulation Setup <ArrowRight size={15} />
      </button>
    </div>
  );
}

function MetricCard({ label, value }: { label: string; value: string | number }) {
  return <article className="support-metric-card"><span>{label}</span><strong>{value}</strong></article>;
}

export function ComparisonSupportView({
  page,
  comparison,
  experiment,
  status,
  statusLoading,
  statusError,
  onRunComparison,
}: ComparisonSupportViewProps) {
  const [archiveOpen, setArchiveOpen] = useState(false);
  const [datasets, setDatasets] = useState<DatasetAvailability[]>([]);
  const [history, setHistory] = useState<Array<{
    experiment_id: string; status: string; dataset_name: string; dataset_version: string;
    scenario_label: string | null;
    started_at: string; completed_at: string; algorithm_count: number; seed: number;
  }>>([]);
  const [research, setResearch] = useState<ResearchBaselineView[]>([]);
  const [latestExperiment, setLatestExperiment] = useState<ExperimentResult | null>(null);
  const [researchError, setResearchError] = useState<string | null>(null);

  useEffect(() => {
    const request = experimentApi.listDatasets();
    if (request && typeof request.then === 'function') {
      request.then((response) => setDatasets(response.datasets)).catch(() => setDatasets([]));
    }
  }, []);

  useEffect(() => {
    if (page === 'benchmark' || page === 'ai' || page === 'history' || page === 'reports') {
      const request = experimentApi.history();
      if (request && typeof request.then === 'function') {
        request.then((response) => {
          setHistory(response.experiments);
          if (experiment) {
            setLatestExperiment(experiment);
          } else if (response.experiments[0]) {
            const getRequest = experimentApi.get(response.experiments[0].experiment_id);
            if (getRequest && typeof getRequest.then === 'function') {
              getRequest.then(setLatestExperiment).catch(() => setLatestExperiment(null));
            }
          }
        }).catch(() => setHistory([]));
      }
    }
  }, [page, experiment]);

  useEffect(() => {
    if (page === 'research') {
      const request = experimentApi.research();
      if (request && typeof request.then === 'function') {
        request.then((response) => setResearch(response.baselines)).catch((error) => {
          setResearchError(error instanceof Error ? error.message : 'Unable to load research references');
        });
      }
    }
  }, [page]);
  const copy = PAGE_COPY[page];
  const phase1Metrics = comparison?.phase1.common_metrics;
  const phase2Metrics = comparison?.phase2.common_metrics;
  const signals = comparison?.phase2.result?.forecast_and_anomaly_context;
  const forecastResults = signals?.forecast_results ?? [];
  const anomalyResults = signals?.anomaly_results ?? [];
  const hasComparison = comparison !== null;
  const showEmptyState = !hasComparison
    && ['overview', 'system', 'forecast', 'energy', 'anomaly', 'optimization', 'migration'].includes(page);
  const openStoredExperiment = (experimentId: string) => {
    experimentApi.get(experimentId)
      .then(setLatestExperiment)
      .catch((error: unknown) => {
        setResearchError(error instanceof Error ? error.message : 'Unable to open experiment');
      });
  };
  const activeExperiment = experiment ?? latestExperiment;
  const bestByMetric = (metric: string): string[] => {
    if (!activeExperiment) return [];
    let entries = Object.entries(activeExperiment.algorithms)
      .filter(([, values]) => typeof values[metric] === 'number' && Number.isFinite(values[metric]));
    if (metric === 'total_energy_kwh') {
      entries = entries.filter(([, values]) => Number(values.sla_violation_count) === 0);
    }
    if (!entries.length) return [];
    const lowestValue = Math.min(...entries.map(([, values]) => Number(values[metric])));
    return entries
      .filter(([, values]) => Math.abs(Number(values[metric]) - lowestValue) <= 1e-9)
      .map(([name]) => name);
  };
  const bestLabel = (metric: string, algorithm: string, label: string): string => {
    const leaders = bestByMetric(metric);
    if (!leaders.includes(algorithm)) return '';
    return ` · ${leaders.length > 1 ? 'tied ' : ''}${label}`;
  };
  const formatMeanStd = (
    algorithm: string,
    metric: string,
    multiplier = 1,
    decimalPlaces = 2,
  ): string => {
    if (!activeExperiment) return '—';
    const mean = activeExperiment.aggregate_statistics[algorithm]?.[metric]?.mean;
    const std = activeExperiment.aggregate_statistics[algorithm]?.[metric]?.std;
    if (mean === undefined) return '—';
    return `${(mean * multiplier).toFixed(decimalPlaces)} ± ${((std ?? 0) * multiplier).toFixed(decimalPlaces)}`;
  };
  const originalAlgorithm = 'Predictive Energy-Aware (Original)';
  const proposedAlgorithm = 'Predictive Energy-Aware (Proposed)';
  const originalEnergy = activeExperiment?.aggregate_statistics[originalAlgorithm]?.total_energy_kwh?.mean;
  const proposedEnergy = activeExperiment?.aggregate_statistics[proposedAlgorithm]?.total_energy_kwh?.mean;
  const originalMigrations = activeExperiment?.aggregate_statistics[originalAlgorithm]?.migration_count?.mean;
  const proposedMigrations = activeExperiment?.aggregate_statistics[proposedAlgorithm]?.migration_count?.mean;
  const originalHosts = activeExperiment?.aggregate_statistics[originalAlgorithm]?.active_hosts_mean?.mean;
  const proposedHosts = activeExperiment?.aggregate_statistics[proposedAlgorithm]?.active_hosts_mean?.mean;
  const originalSla = activeExperiment?.aggregate_statistics[originalAlgorithm]?.sla_violation_count?.mean;
  const proposedSla = activeExperiment?.aggregate_statistics[proposedAlgorithm]?.sla_violation_count?.mean;
  const energySavingsPct = originalEnergy !== undefined && proposedEnergy !== undefined && originalEnergy > 0
    ? ((originalEnergy - proposedEnergy) / originalEnergy) * 100
    : null;
  const migrationReductionPct = originalMigrations !== undefined && proposedMigrations !== undefined && originalMigrations > 0
    ? ((originalMigrations - proposedMigrations) / originalMigrations) * 100
    : null;
  const activeHostReductionPct = originalHosts !== undefined && proposedHosts !== undefined && originalHosts > 0
    ? ((originalHosts - proposedHosts) / originalHosts) * 100
    : null;
  const decisionReasons = activeExperiment?.algorithms[proposedAlgorithm]?.metadata?.decision_reason_counts ?? {};
  const predictionAccuracy = activeExperiment?.metadata.prediction_accuracy;
  const formatRelativeChange = (percent: number | null): string => {
    if (percent === null) return 'Not defined (zero or unavailable baseline)';
    return percent >= 0
      ? `${percent.toFixed(2)}% lower`
      : `${Math.abs(percent).toFixed(2)}% higher`;
  };
  const proposedRegressed = (energySavingsPct !== null && energySavingsPct < 0)
    || (proposedSla !== undefined && proposedSla > 0)
    || (originalSla !== undefined && proposedSla !== undefined && proposedSla > originalSla);
  const configuredMigrationPenalty = activeExperiment?.configuration.optimized_migration_penalty_factor;
  const migrationPenaltyLabel = typeof configuredMigrationPenalty === 'number'
    && Number.isFinite(configuredMigrationPenalty)
    ? `${configuredMigrationPenalty.toFixed(2)}×`
    : 'not recorded';
  const configurationValue = (key: string): string => {
    const value = activeExperiment?.configuration[key];
    return value === null || value === undefined ? 'not recorded' : String(value);
  };
  const algorithmMetrics = activeExperiment ? Object.values(activeExperiment.algorithms) : [];
  const slaMetricsAvailable = algorithmMetrics.some(
    (values) => typeof values.sla_violation_count === 'number',
  );
  const zeroSlaMethodCount = algorithmMetrics.filter(
    (values) => Number(values.sla_violation_count) === 0,
  ).length;
  const randomSeeds = activeExperiment?.metadata.random_seeds;
  const telemetryHashes = activeExperiment?.run_results
    .map((run) => run.input_telemetry_sha256 ?? run.workload_sha256)
    .filter((value): value is string => typeof value === 'string') ?? [];
  const vmSampleHashes = activeExperiment?.run_results
    .map((run) => run.vm_sample_sha256)
    .filter((value): value is string => typeof value === 'string') ?? [];

  return (
    <section className="support-view">
      <header className="support-view-heading">
        <div><h2>{copy.title}</h2><p>{copy.subtitle}</p></div>
        {page === 'history' && (
          <button type="button" className="action-btn" onClick={() => setArchiveOpen(true)}>
            <Archive size={16} /> Open research archive
          </button>
        )}
      </header>

      {page === 'datasets' && (
        <div className="comparison-panel">
          <h3>Available datasets</h3>
          {datasets.length === 0 ? <p>Dataset inventory unavailable.</p> : (
            <div className="support-signal-list">
              {datasets.map((dataset) => (
                <article className="support-signal-item" key={dataset.name}>
                  <strong>{dataset.name} · {dataset.kind}</strong>
                  <span>
                    {!dataset.available
                      ? 'Unavailable'
                      : dataset.supported
                        ? 'Available and supported'
                        : 'Present but unsupported for benchmarking'}
                  </span>
                  <span>{dataset.description}</span>
                  <span>{dataset.preprocessing_status}</span>
                  {!dataset.supported && dataset.missing_reason && <span>{dataset.missing_reason}</span>}
                </article>
              ))}
            </div>
          )}
        </div>
      )}

      {page === 'benchmark' && (
        activeExperiment ? (
          <div className="comparison-panel">
          <h3>Latest experiment: {activeExperiment.experiment_id}</h3>
          <p>Status: {activeExperiment.status}. Dataset: {String(activeExperiment.dataset.name ?? 'Unavailable')}.</p>
            <p>
              Scenario: {String(activeExperiment.configuration.scenario_label ?? 'unspecified')}.
              {' '}Split: {String(activeExperiment.configuration.evaluation_split ?? 'unavailable')}.
              {' '}Proposed migration/transition gate: {String(activeExperiment.configuration.optimized_migration_penalty_factor ?? 'unavailable')}.
              {Array.isArray(activeExperiment.dataset.source_partitions)
                ? ` Source partitions: ${activeExperiment.dataset.source_partitions.length}.`
                : ''}
            </p>
            <p>
              Benchmark configuration: {configurationValue('vm_count')} VMs, {configurationValue('cluster_size')} hosts,
              {' '}{configurationValue('simulation_steps')} steps, {configurationValue('host_cpu_capacity')} CPU cores/host,
              {' '}{configurationValue('host_memory_capacity')} GB RAM/host, headroom {configurationValue('sla_target_headroom')}.
            </p>
            <p role="note">
              This seven-method dataset benchmark is separate from the two-method scenario comparison in Simulation.
              Do not treat results from the two panels as a direct algorithm comparison unless their workload inputs match.
            </p>
            <p>
              Values are simulated estimates. Algorithms share an identical workload and constraint set within each seed;
              generated workloads or sampled VM cohorts may vary between seeds. These are not physical data-center measurements.
              {activeExperiment.dataset.preprocessing ? ` Dataset processing: ${String(activeExperiment.dataset.preprocessing)}` : ''}
            </p>
            <p>
              Seeds: {Array.isArray(randomSeeds) ? randomSeeds.join(', ') : 'Unavailable'}.
              {' '}unique input telemetry fingerprints: {new Set(telemetryHashes).size}/{telemetryHashes.length || activeExperiment.run_results.length};
              {' '}unique VM cohorts: {new Set(vmSampleHashes).size}/{vmSampleHashes.length || activeExperiment.run_results.length}.
              {typeof activeExperiment.dataset.sha256 === 'string'
                ? ` Dataset SHA-256: ${activeExperiment.dataset.sha256}.`
                : ''}
            </p>
            {originalEnergy !== undefined && proposedEnergy !== undefined && (
              <>
                <h3>Original vs optimized Proposed AI</h3>
                <div className="support-metric-grid">
                  <MetricCard label="Energy change" value={formatRelativeChange(energySavingsPct)} />
                  <MetricCard
                    label="SLA event change (optimized − original)"
                    value={originalSla !== undefined && proposedSla !== undefined
                      ? `${(proposedSla - originalSla).toFixed(2)} events`
                      : 'Unavailable'}
                  />
                  <MetricCard label="Migration change" value={formatRelativeChange(migrationReductionPct)} />
                  <MetricCard label="Active-host change" value={formatRelativeChange(activeHostReductionPct)} />
                  <MetricCard
                    label="Optimized energy variability (SD)"
                    value={`${(activeExperiment.aggregate_statistics[proposedAlgorithm]?.total_energy_kwh?.std ?? 0).toFixed(4)} kWh`}
                  />
                </div>
                {proposedRegressed && (
                  <p role="alert">
                    Warning: optimized Proposed AI regressed on energy, recorded SLA events, or both.
                    Do not treat an energy reduction as acceptable if the zero-SLA constraint is violated.
                  </p>
                )}
                <p>Energy, migration, and host changes are calculated from the reported seed-level means; the table below shows mean, standard deviation, minimum, and maximum.</p>
              </>
            )}
            {slaMetricsAvailable && zeroSlaMethodCount === 0 && (
              <p role="alert">
                No method met the zero-SLA constraint. Energy figures remain visible for diagnosis,
                but none is an acceptable winner under the experiment objective.
              </p>
            )}
            {!slaMetricsAvailable && (
              <p role="alert">
                SLA metrics are unavailable for this stored experiment, so zero-SLA feasibility and
                an acceptable energy winner cannot be established.
              </p>
            )}
            <div className="comparison-panel" style={{ height: 300, marginBottom: 16 }}>
              <h3>Mean energy across completed runs</h3>
              <ResponsiveContainer width="100%" height="85%">
              <BarChart data={Object.entries(activeExperiment.algorithms).map(([name, metrics]) => ({
                  name,
                  energy: Number(metrics.total_energy_kwh),
                }))}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="name" interval={0} angle={-20} textAnchor="end" height={70} />
                  <YAxis />
                  <Tooltip />
                  <Bar dataKey="energy" fill="#0f766e" name="Mean energy (kWh)" />
                </BarChart>
              </ResponsiveContainer>
            </div>
            <div className="comparison-metrics benchmark-results-table">
              <div className="comparison-metric-row comparison-metric-header">
                <span>Algorithm</span><strong>Energy mean ± SD (kWh)</strong><strong>Energy min / max (kWh)</strong><strong>Reduction mean ± SD</strong><strong>Active hosts mean ± SD</strong><strong>CPU utilization mean ± SD</strong><strong>RAM utilization mean ± SD</strong><strong>Migrations mean ± SD</strong><strong>SLA violations mean ± SD</strong><strong>Execution time mean ± SD (ms)</strong>
              </div>
              {Object.entries(activeExperiment.algorithms).map(([name]) => (
                <div className="comparison-metric-row" key={name}>
                  <span>{name}{bestLabel('total_energy_kwh', name, 'lowest energy')}</span>
                  <span>{formatMeanStd(name, 'total_energy_kwh', 1, 4)}</span>
                  <span>
                    {activeExperiment.aggregate_statistics[name]?.total_energy_kwh?.min?.toFixed(4) ?? '—'}
                    {' / '}
                    {activeExperiment.aggregate_statistics[name]?.total_energy_kwh?.max?.toFixed(4) ?? '—'}
                  </span>
                  <span>{formatMeanStd(name, 'energy_reduction_pct')}%</span>
                  <span>{formatMeanStd(name, 'active_hosts_mean')}</span>
                  <span>{formatMeanStd(name, 'mean_cpu_utilization', 100)}%</span>
                  <span>{formatMeanStd(name, 'mean_ram_utilization', 100)}%</span>
                  <span>{formatMeanStd(name, 'migration_count')}{bestLabel('migration_count', name, 'lowest')}</span>
                  <span>{formatMeanStd(name, 'sla_violation_count')}{bestLabel('sla_violation_count', name, 'lowest')}</span>
                  <span>{formatMeanStd(name, 'total_execution_time_ms')}{bestLabel('total_execution_time_ms', name, 'fastest')}</span>
                </div>
              ))}
            </div>
            {activeExperiment.limitations.length > 0 && (
              <ul>{activeExperiment.limitations.map((item, index) => <li key={index}>{item}</li>)}</ul>
            )}
          </div>
        ) : <div className="comparison-panel"><p>No completed benchmark experiment is stored yet.</p></div>
      )}

      {page === 'ai' && (
        <div className="comparison-panel">
          <h3>Measured insights</h3>
          {activeExperiment?.insights.length ? (
            <ul>{activeExperiment.insights.map((insight, index) => <li key={index}>{insight}</li>)}</ul>
          ) : <p>No experiment insights are available. Run a benchmark experiment first.</p>}
          {activeExperiment?.algorithms && (
            <div className="support-signal-list">
              {Object.entries(activeExperiment.algorithms).map(([name, metrics]) => (
                <article className="support-signal-item" key={name}>
                  <strong>{name}</strong>
                  <span>Mean energy: {Number(metrics.total_energy_kwh).toFixed(4)} kWh</span>
                  <span>Energy reduction versus static: {Number(metrics.energy_reduction_pct ?? 0).toFixed(2)}%</span>
                  <span>Active hosts: {Number(metrics.active_hosts_mean).toFixed(2)} · Migrations: {Number(metrics.migration_count)}</span>
                  <span>CPU overload/SLA events: {Number(metrics.sla_violation_count ?? metrics.cpu_sla_violation_count ?? 0)}</span>
                </article>
              ))}
            </div>
          )}
          {activeExperiment?.algorithms[proposedAlgorithm] && (
            <article className="support-signal-item">
              <strong>Why Proposed AI made these choices</strong>
              <span>
                The configured migration/transition-energy gate is {migrationPenaltyLabel}; migrations must clear it
                and remain within CPU/RAM and SLA constraints. Counts are summed across independent runs.
              </span>
              {Object.keys(decisionReasons).length > 0 ? (
                Object.entries(decisionReasons).sort(([a], [b]) => a.localeCompare(b)).map(([reason, count]) => (
                  <span key={reason}>{reason.replace(/_/g, ' ').replace(':', ': ')}: {count}</span>
                ))
              ) : <span>No migration or host-transition decisions were recorded.</span>}
            </article>
          )}
          {predictionAccuracy && (
            <article className="support-signal-item">
              <strong>Forecast accuracy · {predictionAccuracy.status}</strong>
              {predictionAccuracy.status === 'measured' && predictionAccuracy.p50_mae_percentage_points && predictionAccuracy.p90_empirical_coverage ? (
                <>
                  <span>
                    P50 MAE: {predictionAccuracy.p50_mae_percentage_points.mean.toFixed(2)} percentage points
                    {' '}± {(predictionAccuracy.p50_mae_percentage_points.std ?? 0).toFixed(2)}.
                  </span>
                  <span>
                    Empirical P90 coverage: {(predictionAccuracy.p90_empirical_coverage.mean * 100).toFixed(1)}%
                    {' '}± {((predictionAccuracy.p90_empirical_coverage.std ?? 0) * 100).toFixed(1)}%.
                  </span>
                  <span>Measured against held-out trace values; not a physical infrastructure metric.</span>
                </>
              ) : (
                <span>{predictionAccuracy.reason ?? 'Forecast accuracy was not measured for this workload.'}</span>
              )}
            </article>
          )}
        </div>
      )}

      {page === 'research' && (
        <div className="comparison-panel">
          <h3>Baseline implementation provenance</h3>
          {researchError && <p role="alert">{researchError}</p>}
          {research.length > 0 ? (
            <div className="support-signal-list">
              {research.map((baseline, index) => (
                <article className="support-signal-item" key={String(baseline.name ?? index)}>
                  <strong>{String(baseline.title ?? baseline.name ?? 'Research reference')}</strong>
                  <span>Type: {String(baseline.baseline_type)}</span>
                  {baseline.authors && <span>{`${String(baseline.authors)} · ${String(baseline.year ?? '')}`}</span>}
                  {baseline.doi && <span>DOI: {String(baseline.doi)}</span>}
                  <span>{String(baseline.method ?? '')}</span>
                  <span>{String(baseline.provenance ?? '')}</span>
                  <span>Comparability: {String(baseline.comparability ?? '')}</span>
                </article>
              ))}
            </div>
          ) : <p>No research baseline metadata loaded.</p>}
          <p>Published paper results are not inferred or inserted into this table. Use the archive modal for preserved project reports.</p>
        </div>
      )}

      {page === 'reports' && (
        <div className="comparison-panel">
          <h3>Experiment reports</h3>
          {history.length > 0 ? (
            <div className="support-signal-list">
              {history.map((item) => (
                <article className="support-signal-item" key={item.experiment_id}>
                  <strong>{item.experiment_id}</strong>
                  <span>{item.dataset_name} · {item.status}</span>
                  {item.scenario_label && <span>Scenario: {item.scenario_label}</span>}
                  <a href={`/api/v1/experiments/${encodeURIComponent(item.experiment_id)}/report`} target="_blank" rel="noreferrer" download={`experiment-${item.experiment_id}.json`}>Download JSON report</a>
                </article>
              ))}
            </div>
          ) : <p>No stored experiment reports.</p>}
        </div>
      )}

      {showEmptyState && <EmptyState onRunComparison={onRunComparison} />}

      {hasComparison && (
        <div className="support-view-content">
          {(page === 'overview' || page === 'system') && (
            <>
              <div className="support-metric-grid">
                <MetricCard label="Simulation status" value={comparison.status.replace('_', ' ')} />
                <MetricCard label="Workload" value={comparison.scenario.workload_mode} />
                <MetricCard label="VMs / hosts" value={`${comparison.scenario.vm_count} / ${comparison.scenario.host_count}`} />
                <MetricCard label="Evaluation duration" value={`${comparison.scenario.duration_seconds}s`} />
              </div>
              <div className="comparison-panel support-provenance">
                <span className="eyebrow">Fingerprint</span>
                <code>{comparison.scenario.fingerprint}</code>
                <p>{toProductLanguage(comparison.scenario.workload_provenance)}</p>
                <p>AI forecasts: {comparison.scenario.phase2_ai_signals_used ? 'used' : 'not used'} — {toProductLanguage(comparison.scenario.phase2_signal_note)}</p>
              </div>
            </>
          )}

          {page === 'forecast' && (
            <div className="comparison-panel">
              <h3>Workload forecast context</h3>
              <p>Forecasts below are the calibrated outputs used during this comparison, not measured future CPU telemetry.</p>
              {forecastResults.length > 0 ? (
                <div className="support-signal-list">
                  {forecastResults.map((forecast, index) => (
                    <article className="support-signal-item" key={`${forecast.vm_id}-${forecast.horizon_steps ?? 'n/a'}-${index}`}>
                      <strong>{forecast.vm_id} · {forecast.horizon_minutes ?? '—'} minute horizon</strong>
                      {forecast.status === 'available' ? (
                        <>
                          <span>
                            Point forecast: {forecast.point_forecast_cpu_pct?.toFixed(2) ?? '—'}% CPU
                            {forecast.selected_model ? ` · ${toProductLanguage(forecast.selected_model)}` : ''}
                          </span>
                          {forecast.intervals && Object.entries(forecast.intervals).map(([name, interval]) => (
                            <span key={name}>
                              {name.replace(/_/g, ' ')}: {interval.lower_cpu_pct.toFixed(2)}–{interval.upper_cpu_pct.toFixed(2)}% CPU
                              {' '}({(interval.nominal_coverage * 100).toFixed(0)}% nominal coverage)
                              {interval.is_infinite_conformal_fallback ? ' · infinite conformal fallback' : ''}
                            </span>
                          ))}
                        </>
                      ) : (
                        <span>{toProductLanguage(forecast.reason ?? 'Forecast unavailable; observed-utilization fallback was used.')}</span>
                      )}
                    </article>
                  ))}
                </div>
              ) : (
                <p>No calibrated forecast outputs were returned for this comparison.</p>
              )}
            </div>
          )}

          {page === 'energy' && (
            <div className="support-metric-grid">
              <MetricCard label="Existing Implementation energy" value={comparison.comparison.phase1_energy_kwh === null ? '—' : `${comparison.comparison.phase1_energy_kwh.toFixed(4)} kWh`} />
              <MetricCard label="Proposed AI Implementation energy" value={comparison.comparison.phase2_energy_kwh === null ? '—' : `${comparison.comparison.phase2_energy_kwh.toFixed(4)} kWh`} />
              <MetricCard label="Signed difference (Proposed AI − Existing)" value={comparison.comparison.energy_difference_kwh === null ? '—' : `${comparison.comparison.energy_difference_kwh > 0 ? '+' : ''}${comparison.comparison.energy_difference_kwh.toFixed(4)} kWh`} />
              <MetricCard label="Reduction" value={comparison.comparison.energy_reduction_defined && comparison.comparison.energy_reduction_pct !== null ? `${comparison.comparison.energy_reduction_pct.toFixed(2)}%` : 'Undefined'} />
              <p className="comparison-interpretation">{toProductLanguage(comparison.comparison.interpretation)}</p>
            </div>
          )}

          {page === 'anomaly' && (
            <div className="comparison-panel">
              <h3>Anomaly detector context</h3>
              <p>Detector scores are model scores, not probabilities. Only results returned by this comparison are shown.</p>
              {anomalyResults.length > 0 ? (
                <div className="support-signal-list">
                  {anomalyResults.map((anomaly) => (
                    <article className="support-signal-item" key={anomaly.vm_id}>
                      <strong>{anomaly.vm_id}</strong>
                      {anomaly.status === 'available' ? (
                        <>
                          <span>
                            Score (not probability): {anomaly.anomaly_score == null ? '—' : anomaly.anomaly_score.toFixed(4)}
                            {' · '}Severity: {anomaly.anomaly_severity?.toFixed(3) ?? '—'}
                          </span>
                          <span>
                            {anomaly.is_anomaly ? 'Flagged' : 'Not flagged'} · {anomaly.direction ?? 'direction unavailable'}
                            {anomaly.score_semantics ? ` · ${toProductLanguage(anomaly.score_semantics)}` : ''}
                          </span>
                          {anomaly.score_explanation &&                           <span>{toProductLanguage(anomaly.score_explanation)}</span>}
                        </>
                      ) : (
                        <span>{toProductLanguage(anomaly.reason ?? 'Anomaly result unavailable.')}</span>
                      )}
                    </article>
                  ))}
                </div>
              ) : (
                <p>No anomaly detector results were returned for this comparison.</p>
              )}
              {signals?.anomaly_detector_note && <p role="status">{toProductLanguage(signals.anomaly_detector_note)}</p>}
            </div>
          )}

          {page === 'optimization' && (
            <div className="comparison-panel">
              <h3>Proposed AI Implementation results</h3>
              <p>Method status: {comparison.phase2.status}{comparison.phase2.error ? ` — ${toProductLanguage(comparison.phase2.error)}` : ''}</p>
              <div className="support-metric-grid">
                <MetricCard label="Energy" value={phase2Metrics ? `${phase2Metrics.energy_kwh.toFixed(4)} kWh` : '—'} />
                <MetricCard label="Final active hosts" value={phase2Metrics?.final_active_host_count ?? '—'} />
                <MetricCard label="Peak active hosts" value={phase2Metrics?.peak_active_host_count ?? '—'} />
                <MetricCard label="CPU / RAM utilization" value={phase2Metrics ? `${phase2Metrics.mean_cpu_utilization_pct.toFixed(1)}% / ${phase2Metrics.mean_ram_utilization_pct.toFixed(1)}%` : '—'} />
              </div>
            </div>
          )}

          {page === 'migration' && (
            <div className="comparison-panel">
              <h3>Migration and SLA context</h3>
              <p>Results are limited to metrics returned by the latest shared-scenario comparison.</p>
              <div className="support-metric-grid">
                <MetricCard label="Existing Implementation migrations" value={phase1Metrics?.migration_count ?? '—'} />
                <MetricCard label="Proposed AI Implementation migrations" value={phase2Metrics?.migration_count ?? '—'} />
                <MetricCard label="Proposed migration energy" value={phase2Metrics ? `${phase2Metrics.migration_energy_kwh.toFixed(4)} kWh` : '—'} />
                <MetricCard label="Proposed transition energy" value={phase2Metrics ? `${phase2Metrics.transition_energy_kwh.toFixed(4)} kWh` : '—'} />
                <MetricCard label="CPU / RAM overload host-steps" value={phase2Metrics ? `${phase2Metrics.cpu_overload_host_steps} / ${phase2Metrics.ram_overload_host_steps}` : '—'} />
              </div>
              <p>No independent example migration or SLA action is available from this supporting view.</p>
            </div>
          )}
        </div>
      )}

      {page === 'history' && (
        <>
          <div className="comparison-panel">
            <h3>Experiment history</h3>
            {history.length ? (
              <div className="support-signal-list">
                {history.map((item) => (
                  <article className="support-signal-item" key={item.experiment_id}>
                    <strong>{item.experiment_id}</strong>
                    <span>{item.started_at} · {item.status}</span>
                    <span>{item.dataset_name} ({item.dataset_version}) · {item.algorithm_count} algorithms · seed {item.seed}</span>
                    {item.scenario_label && <span>Scenario: {item.scenario_label}</span>}
                    <button className="action-btn" type="button" onClick={() => openStoredExperiment(item.experiment_id)}>Open results</button>
                  </article>
                ))}
              </div>
            ) : <p>No stored experiments yet.</p>}
          </div>
          <div className="comparison-panel">
            <h3>Research archive</h3>
            <p>Open preserved benchmark and research artifacts.</p>
            <button type="button" className="action-btn" onClick={() => setArchiveOpen(true)}><Archive size={16} /> Open archive</button>
          </div>
        </>
      )}

      {page === 'system' && (
        <div className="support-metric-grid">
          <MetricCard label="Backend status" value={statusLoading ? 'Checking…' : statusError ? 'Connection error' : status?.status ?? 'Unavailable'} />
          <MetricCard label="Models ready" value={status?.models_ready ? 'Yes' : statusLoading ? 'Checking…' : 'No'} />
          <MetricCard label="Forecasting ready" value={status?.forecasting_ready ? 'Yes' : statusLoading ? 'Checking…' : 'No'} />
          <MetricCard label="AI forecasts used" value={comparison?.scenario.phase2_ai_signals_used ? 'Yes' : 'No'} />
          {statusError && <p role="alert">{toProductLanguage(statusError)}</p>}
        </div>
      )}

      <ResearchArchiveModal open={archiveOpen} onClose={() => setArchiveOpen(false)} />
    </section>
  );
}
