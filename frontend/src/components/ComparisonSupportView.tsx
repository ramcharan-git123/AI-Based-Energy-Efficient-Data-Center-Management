import { useState } from 'react';
import { Archive, ArrowRight, CircleHelp } from 'lucide-react';
import type { Phase2Status } from '../types/phase2';
import type { ConsolidationComparisonResponse } from '../types/comparison';
import type { DashboardPage } from './Sidebar';
import { ResearchArchiveModal } from './ResearchArchiveModal';
import { toProductLanguage } from '../utils/productLanguage';

interface ComparisonSupportViewProps {
  page: Exclude<DashboardPage, 'comparison'>;
  comparison: ConsolidationComparisonResponse | null;
  status: Phase2Status | null;
  statusLoading: boolean;
  statusError: string | null;
  onRunComparison: () => void;
}

const PAGE_COPY: Record<Exclude<DashboardPage, 'comparison'>, { title: string; subtitle: string }> = {
  overview: { title: 'Dashboard', subtitle: 'A transparent view of the latest simulation.' },
  forecast: { title: 'Workload Forecast', subtitle: 'Forecast results are shown only when returned by a simulation.' },
  energy: { title: 'Energy Analytics', subtitle: 'Compare modeled energy from the same submitted workload.' },
  anomaly: { title: 'Anomaly Detection', subtitle: 'No independent example analysis is run from this view.' },
  optimization: { title: 'Server Optimization', subtitle: 'Review Proposed AI Implementation outcomes from the latest simulation.' },
  migration: { title: 'Migration & SLA', subtitle: 'Review migration, overload, and SLA-related simulation metrics.' },
  history: { title: 'Experiment History', subtitle: 'Read-only research archive and benchmark reference.' },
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
  status,
  statusLoading,
  statusError,
  onRunComparison,
}: ComparisonSupportViewProps) {
  const [archiveOpen, setArchiveOpen] = useState(false);
  const copy = PAGE_COPY[page];
  const phase1Metrics = comparison?.phase1.common_metrics;
  const phase2Metrics = comparison?.phase2.common_metrics;
  const signals = comparison?.phase2.result?.forecast_and_anomaly_context;
  const forecastResults = signals?.forecast_results ?? [];
  const anomalyResults = signals?.anomaly_results ?? [];
  const hasComparison = comparison !== null;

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

      {!hasComparison && page !== 'history' && <EmptyState onRunComparison={onRunComparison} />}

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
        <div className="comparison-panel">
          <h3>Research and benchmark archive</h3>
          <p>Open the read-only research archive to inspect preserved benchmark artifacts.</p>
          <button type="button" className="action-btn" onClick={() => setArchiveOpen(true)}><Archive size={16} /> Open archive</button>
        </div>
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
