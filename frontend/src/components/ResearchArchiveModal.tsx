import React, { useEffect, useState } from 'react';
import { X } from 'lucide-react';
import { archiveApi } from '../services/api';
import { DashboardSummaryResponse, OptimizationResponse } from '../types/dashboard';
import { toProductLanguage } from '../utils/productLanguage';

interface ResearchArchiveModalProps {
  open: boolean;
  onClose: () => void;
}

export const ResearchArchiveModal: React.FC<ResearchArchiveModalProps> = ({ open, onClose }) => {
  const [summary, setSummary] = useState<DashboardSummaryResponse | null>(null);
  const [optimization, setOptimization] = useState<OptimizationResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!open || summary) return;
    Promise.all([archiveApi.getSummary(), archiveApi.getOptimization()])
      .then(([s, o]) => {
        setSummary(s);
        setOptimization(o);
      })
      .catch((err) => setError(err instanceof Error ? err.message : 'Failed to load archives'));
  }, [open, summary]);

  if (!open) return null;

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <div className="panel-header-row">
          <div>
            <h2 style={{ margin: 0, fontSize: 17, fontWeight: 700 }}>
              Research &amp; Benchmark Archives
            </h2>
            <p style={{ margin: '4px 0 0', fontSize: 12, color: '#737373' }}>
              Read-only reference metrics from Modules 1–9 preserved alongside the operational consolidation system.
            </p>
          </div>
          <button type="button" className="action-btn" onClick={onClose}>
            <X size={15} />
            <span>Close</span>
          </button>
        </div>

        {error && <div className="diagnostic-banner error">{toProductLanguage(error)}</div>}

        {!summary && !error && (
          <div style={{ padding: 24, textAlign: 'center', color: '#737373' }}>
            Loading research artifacts...
          </div>
        )}

        {summary && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
            <div className="fields-3col">
              <div className="form-subbox">
                <div className="form-subbox-title">Forecasting Model</div>
                <div style={{ fontSize: 16, fontWeight: 800 }}>
                  {toProductLanguage(summary.forecasting_model)}
                </div>
                <div style={{ fontSize: 12, color: '#737373' }}>
                  Horizons: {summary.forecasting_horizons_minutes.join(', ')} min ({summary.total_steps} steps)
                </div>
              </div>
              <div className="form-subbox">
                <div className="form-subbox-title">Historical Energy Saved</div>
                <div style={{ fontSize: 18, fontWeight: 800, color: '#16865b' }}>
                  {summary.energy_reduction_pct}%
                </div>
                <div style={{ fontSize: 12, color: '#737373' }}>
                  {summary.simulated_energy_kwh} vs {summary.baseline_energy_kwh} kWh (SLA Violations: {summary.sla_violation_count})
                </div>
              </div>
              <div className="form-subbox">
                <div className="form-subbox-title">Cluster Hardware Profile</div>
                <div style={{ fontSize: 14, fontWeight: 700 }}>
                  {summary.cluster_hardware}
                </div>
                <div style={{ fontSize: 12, color: '#737373' }}>
                  Avg Active: {summary.active_hosts_mean} / {summary.total_hosts} hosts
                </div>
              </div>
            </div>

            {optimization && (
              <div>
                <h3 style={{ fontSize: 13, margin: '4px 0 8px', color: '#222222' }}>
                  Historical 5-Algorithm Benchmark Matrix
                </h3>
                <div style={{ overflowX: 'auto' }}>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Algorithm</th>
                        <th>Energy (kWh)</th>
                        <th>Reduction</th>
                        <th>Active Hosts Avg</th>
                        <th>Migrations</th>
                        <th>SLA Violations</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.values(optimization.algorithms).map((alg) => (
                        <tr key={alg.algorithm_name}>
                          <td>{alg.algorithm_name}</td>
                          <td>{alg.total_energy_kwh.toFixed(2)}</td>
                          <td>{alg.energy_reduction_pct.toFixed(2)}%</td>
                          <td>{alg.active_hosts_mean.toFixed(1)}</td>
                          <td>{alg.migration_count}</td>
                          <td>{alg.sla_violation_count}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
