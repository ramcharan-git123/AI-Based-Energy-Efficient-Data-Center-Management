import { AlertTriangle, CheckCircle2, XCircle } from 'lucide-react';
import type {
  ComparisonMethodMetrics,
  ConsolidationComparisonResponse,
} from '../types/comparison';
import { toProductLanguage } from '../utils/productLanguage';

interface ComparisonResultsProps {
  comparison: ConsolidationComparisonResponse;
}

const METRICS: Array<[keyof ComparisonMethodMetrics, string, string?]> = [
  ['energy_kwh', 'Total energy', 'kWh'],
  ['running_energy_kwh', 'Running energy', 'kWh'],
  ['migration_energy_kwh', 'Migration energy', 'kWh'],
  ['transition_energy_kwh', 'Transition energy', 'kWh'],
  ['initial_host_count', 'Initial hosts'],
  ['final_active_host_count', 'Final active hosts'],
  ['peak_active_host_count', 'Peak active hosts'],
  ['mean_cpu_utilization_pct', 'Mean CPU utilization', '%'],
  ['mean_ram_utilization_pct', 'Mean RAM utilization', '%'],
  ['migration_count', 'Migrations'],
  ['cpu_overload_host_steps', 'CPU overload host-steps'],
  ['ram_overload_host_steps', 'RAM over-capacity host-steps'],
  ['cpu_overload_duration_seconds', 'CPU overload duration', 's'],
  ['ram_overload_duration_seconds', 'RAM overload duration', 's'],
  ['empty_hosts_final', 'Empty hosts at end'],
  ['powered_down_hosts_final', 'Powered-down hosts at end'],
  ['execution_time_ms', 'Execution time', 'ms'],
];

const formatMetric = (value: number | null | undefined, unit?: string) =>
  value == null || !Number.isFinite(value)
    ? '—'
    : `${Number.isInteger(value) ? value : value.toFixed(3)}${unit ? ` ${unit}` : ''}`;

function RunStatus({ status, error }: { status: 'completed' | 'failed'; error: string | null }) {
  const Icon = status === 'completed' ? CheckCircle2 : XCircle;
  return (
    <div className={`comparison-method-status ${status}`} role={status === 'failed' ? 'alert' : 'status'}>
      <Icon size={16} />
      <span>{status === 'completed' ? 'Completed' : `Failed${error ? `: ${toProductLanguage(error)}` : ''}`}</span>
    </div>
  );
}

export function ComparisonResults({ comparison }: ComparisonResultsProps) {
  const { phase1, phase2, scenario, comparison: delta } = comparison;
  const energyDelta = delta.energy_difference_kwh;
  const hasDelta = energyDelta !== null && Number.isFinite(energyDelta);
  const deltaIsRegression = hasDelta && energyDelta > 0;
  const existingSummary = phase1.result?.summary;
  const proposedSummary = phase2.result?.metrics;
  const proposedSla = phase2.result?.sla_metrics;
  const proposedSlaValue = (key: string) => {
    const value = proposedSla?.[key];
    return typeof value === 'number' && Number.isFinite(value) ? formatMetric(value) : '—';
  };
  const proposedSlaPercent = (key: string) => {
    const value = proposedSla?.[key];
    return typeof value === 'number' && Number.isFinite(value) ? `${formatMetric(value)} %` : '—';
  };
  const energyVerdict = !hasDelta
    ? toProductLanguage(delta.interpretation)
    : energyDelta < 0
      ? 'Proposed AI Implementation used less modeled energy in this scenario.'
      : energyDelta > 0
        ? 'Existing Implementation used less modeled energy in this scenario.'
        : 'Both implementations used the same modeled energy in this scenario.';
  const energyPercentage = delta.energy_reduction_pct;

  return (
    <section className="comparison-results" aria-label="Simulation results">
      <div className={`comparison-status-banner ${comparison.status}`} role="status" aria-live="polite">
        {comparison.status === 'completed' ? <CheckCircle2 size={19} /> : <AlertTriangle size={19} />}
        <div>
          <strong>
            {comparison.status === 'completed'
              ? 'Simulation completed'
              : comparison.status === 'partial_failure'
                ? 'Simulation partially completed'
                : 'Simulation failed'}
          </strong>
          <span>Run ID: {comparison.comparison_id}</span>
        </div>
      </div>

      <div className="comparison-overview-grid">
        <article className="comparison-panel comparison-delta">
          <span className="eyebrow">Energy difference · Proposed AI − Existing</span>
          <strong className={deltaIsRegression ? 'regression' : hasDelta && energyDelta < 0 ? 'improvement' : undefined}>
            {hasDelta ? `${energyDelta > 0 ? '+' : ''}${energyDelta.toFixed(4)} kWh` : 'Not available'}
          </strong>
          <span>
            {energyVerdict}
          </span>
          {delta.energy_reduction_defined && energyPercentage !== null && (
            <span>
              {energyPercentage > 0
                ? `Energy reduction: ${energyPercentage.toFixed(2)}%`
                : energyPercentage < 0
                  ? `Energy increase: ${Math.abs(energyPercentage).toFixed(2)}%`
                  : 'Energy change: 0.00%'}
            </span>
          )}
          {hasDelta && !delta.energy_reduction_defined && (
            <span>Percentage reduction is undefined because Existing Implementation energy is zero.</span>
          )}
          <span>Energy ranking only; review SLA and resource metrics for trade-offs.</span>
        </article>
        <article className="comparison-panel scenario-card">
          <span className="eyebrow">Scenario fingerprint</span>
          <code>{scenario.fingerprint}</code>
          <span>
            {scenario.workload_mode} · {scenario.vm_count} VMs · {scenario.host_count} hosts ·{' '}
            {scenario.evaluation_steps} steps × {scenario.time_step_seconds}s
          </span>
          <span>Duration: {scenario.duration_seconds}s</span>
        </article>
      </div>

      <div className="comparison-panel">
        <div className="comparison-section-heading">
          <div>
            <h2>Two-method scenario comparison</h2>
            <p>
              Existing and Proposed use the same submitted scenario. This result is separate from
              the seven-method benchmark using the selected dataset.
            </p>
          </div>
        </div>
        <div className="comparison-method-grid">
          <article>
            <h3>Existing Implementation</h3>
            <RunStatus status={phase1.status} error={phase1.error} />
            {existingSummary && (
              <dl className="comparison-summary-list">
                <div><dt>Baseline energy</dt><dd>{formatMetric(existingSummary.baseline_total_energy_kwh, 'kWh')}</dd></div>
                <div><dt>Optimized energy</dt><dd>{formatMetric(existingSummary.optimized_total_energy_kwh, 'kWh')}</dd></div>
                <div><dt>Energy saved</dt><dd>{formatMetric(existingSummary.energy_saved_kwh, 'kWh')}</dd></div>
                <div><dt>Active hosts</dt><dd>{existingSummary.required_active_servers} / {existingSummary.total_servers}</dd></div>
                <div><dt>Migrations</dt><dd>{existingSummary.total_migrations}</dd></div>
                <div><dt>CPU overload SLA events</dt><dd>{existingSummary.optimized_sla_violations}</dd></div>
              </dl>
            )}
            {phase1.execution_time_ms !== null && (
              <p className="comparison-run-time">Run time: {formatMetric(phase1.execution_time_ms, 'ms')}</p>
            )}
          </article>
          <article>
            <h3>Proposed AI Implementation</h3>
            <RunStatus status={phase2.status} error={phase2.error} />
            {proposedSummary && (
              <dl className="comparison-summary-list">
                {Object.entries(proposedSummary)
                  .filter((entry): entry is [string, number] => typeof entry[1] === 'number' && Number.isFinite(entry[1]))
                  .map(([label, value]) => (
                    <div key={label}>
                      <dt>{label.replace(/_/g, ' ')}</dt>
                      <dd>{formatMetric(value, label.includes('kwh') ? 'kWh' : undefined)}</dd>
                    </div>
                  ))}
              </dl>
            )}
            {phase2.execution_time_ms !== null && (
              <p className="comparison-run-time">Run time: {formatMetric(phase2.execution_time_ms, 'ms')}</p>
            )}
          </article>
        </div>
      </div>

      <div className="comparison-panel">
        <div className="comparison-section-heading">
          <div>
            <h2>SLA outcomes</h2>
            <p>Native SLA measures use method-specific definitions; interpret them separately.</p>
          </div>
        </div>
        <div className="comparison-method-grid">
          <article>
            <h3>Existing Implementation</h3>
            <dl className="comparison-summary-list">
              <div><dt>CPU overload SLA events</dt><dd>{existingSummary?.optimized_sla_violations ?? '—'}</dd></div>
              <div><dt>Violation rate</dt><dd>{existingSummary ? `${formatMetric(existingSummary.sla_violation_rate_pct, '%')}` : '—'}</dd></div>
              <div><dt>Definition</dt><dd>Active-host CPU utilization above physical capacity.</dd></div>
            </dl>
          </article>
          <article>
            <h3>Proposed AI Implementation</h3>
            <dl className="comparison-summary-list">
              <div><dt>CPU overload host-steps</dt><dd>{proposedSlaValue('overload_host_steps')}</dd></div>
              <div><dt>SLATAH</dt><dd>{proposedSlaPercent('slatah_pct')}</dd></div>
              <div><dt>SLAV</dt><dd>{proposedSlaPercent('slav_pct')}</dd></div>
              <div><dt>Definition</dt><dd>SLATAH measures overloaded active-host time; SLAV also depends on migration-degradation assumptions.</dd></div>
            </dl>
          </article>
        </div>
      </div>

      <div className="comparison-panel">
        <div className="comparison-section-heading">
          <div>
            <h2>Side-by-side metrics</h2>
            <p>Missing values indicate that a method did not return comparable metrics.</p>
          </div>
        </div>
        <div className="comparison-metrics">
          <div className="comparison-metric-row comparison-metric-header">
            <span>Metric</span><strong>Existing Implementation</strong><strong>Proposed AI Implementation</strong>
          </div>
          {METRICS.map(([key, label, unit]) => {
            const first = phase1.common_metrics?.[key];
            const second = phase2.common_metrics?.[key];
            const regression =
              (key === 'energy_kwh' || key === 'migration_energy_kwh' || key === 'transition_energy_kwh' ||
                key === 'migration_count' || key === 'cpu_overload_host_steps' || key === 'ram_overload_host_steps' ||
                key === 'cpu_overload_duration_seconds' || key === 'ram_overload_duration_seconds') &&
              first !== undefined && second !== undefined && second > first;
            return (
              <div className={`comparison-metric-row ${regression ? 'metric-regression' : ''}`} key={key}>
                <span>{label}{regression && <em>Regression</em>}</span>
                <span>{formatMetric(first, unit)}</span>
                <span>{formatMetric(second, unit)}</span>
              </div>
            );
          })}
        </div>
      </div>

      <div className="comparison-panel provenance-panel">
        <div className="comparison-section-heading">
          <div>
            <h2>Provenance and assumptions</h2>
            <p>{toProductLanguage(scenario.workload_provenance)}</p>
          </div>
          <span className={`signal-badge ${scenario.phase2_ai_signals_used ? 'used' : 'unused'}`}>
            AI forecasts {scenario.phase2_ai_signals_used ? 'used' : 'not used'}
          </span>
        </div>
        <p>{toProductLanguage(scenario.phase2_signal_note)}</p>
        {scenario.assumptions.length > 0 ? (
          <ul>{scenario.assumptions.map((assumption, index) => <li key={`${index}-${assumption}`}>{toProductLanguage(assumption)}</li>)}</ul>
        ) : (
          <p>No assumptions were reported for this comparison.</p>
        )}
      </div>
    </section>
  );
}
