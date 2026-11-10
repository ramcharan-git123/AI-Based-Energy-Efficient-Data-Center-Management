import React, { useState } from 'react';
import {
  Activity,
  Award,
  Info,
  ShieldAlert,
  TrendingUp,
} from 'lucide-react';
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { ForecastingResponse } from '../types/dashboard';

interface ForecastingViewProps {
  forecasting: ForecastingResponse | null;
}

export const ForecastingView: React.FC<ForecastingViewProps> = ({ forecasting }) => {
  const [selectedHorizon, setSelectedHorizon] = useState<string>('h1_5m');

  if (!forecasting) {
    return <div style={{ padding: '40px', textAlign: 'center', color: '#94a3b8' }}>Loading forecasting telemetry...</div>;
  }

  const horizonData = forecasting.horizons[selectedHorizon];
  const uncertainty = horizonData?.quantile_uncertainty;
  const models = horizonData?.models || {};

  // Format sample trace for area bands: calculate band lower and upper
  const chartData = forecasting.sample_trace.map((pt) => ({
    ...pt,
    p10: pt.quantile_p10 ?? null,
    p50: pt.quantile_p50 ?? null,
    p90: pt.quantile_p90 ?? null,
    uncertainty_band: pt.quantile_p10 && pt.quantile_p90 ? [pt.quantile_p10, pt.quantile_p90] : null,
  }));

  const horizonLabels: Record<string, string> = {
    h1_5m: '5 Minutes (1 Step)',
    h3_15m: '15 Minutes (3 Steps)',
    h6_30m: '30 Minutes (6 Steps)',
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
      {/* Top Controls & Horizon Selector */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '16px' }}>
        <div>
          <h2 style={{ fontSize: '1.25rem', fontWeight: 700, color: '#fff', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <TrendingUp size={22} color="#f59e0b" />
            AI-Based Multi-Horizon Workload Forecasting Engine
          </h2>
          <p style={{ color: '#94a3b8', fontSize: '0.85rem', marginTop: '2px' }}>
            Chronological zero-leakage splits evaluated on Azure 2019 CPU traces (Target VM: <span className="mono" style={{ color: '#60a5fa' }}>{forecasting.selected_vm_id}</span>)
          </p>
        </div>

        <div style={{ display: 'flex', gap: '8px', background: '#111827', padding: '4px', borderRadius: '8px', border: '1px solid #243452' }}>
          {Object.keys(forecasting.horizons).map((key) => (
            <button
              key={key}
              onClick={() => setSelectedHorizon(key)}
              style={{
                background: selectedHorizon === key ? '#1e293b' : 'transparent',
                color: selectedHorizon === key ? '#fff' : '#94a3b8',
                border: selectedHorizon === key ? '1px solid #3b82f6' : '1px solid transparent',
                borderRadius: '6px',
                padding: '6px 14px',
                fontSize: '0.8rem',
                fontWeight: 600,
                cursor: 'pointer',
              }}
            >
              {horizonLabels[key] || key}
            </button>
          ))}
        </div>
      </div>

      {/* Main Interactive Chart: Actual vs Predicted & Uncertainty Band */}
      <div className="card">
        <div className="card-header">
          <div>
            <h3 className="card-title">
              <Activity size={18} color="#3b82f6" />
              Time-Series Workload Forecast vs Ground Truth
            </h3>
            <p className="card-subtitle">
              Displaying Actual CPU Utilization (%), Persistence baseline, XGBoost mean forecast, and P10–P90 safety uncertainty envelope
            </p>
          </div>
          <div style={{ display: 'flex', gap: '8px' }}>
            <span className="badge badge-emerald">
              <Award size={12} />
              Best: XGBoost
            </span>
            <span className="badge badge-amber">80% Prediction Interval</span>
          </div>
        </div>

        <div style={{ height: '360px', width: '100%', marginTop: '16px' }}>
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={chartData} margin={{ top: 10, right: 30, left: 10, bottom: 10 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#243452" vertical={false} />
              <XAxis dataKey="step_index" stroke="#94a3b8" label={{ value: 'Simulation Step Index', position: 'insideBottom', offset: -5, fill: '#94a3b8' }} />
              <YAxis stroke="#94a3b8" label={{ value: 'CPU Utilization (%)', angle: -90, position: 'insideLeft', fill: '#94a3b8' }} domain={[0, 100]} />
              <Tooltip
                contentStyle={{ backgroundColor: '#141e33', borderColor: '#243452', color: '#fff', borderRadius: '8px' }}
                formatter={(val: any) => typeof val === 'number' ? `${val.toFixed(2)}%` : val}
              />
              <Legend verticalAlign="top" height={36} />

              {/* Shaded P10-P90 Area */}
              <Area
                type="monotone"
                dataKey="p90"
                stroke="none"
                fill="#f59e0b"
                fillOpacity={0.15}
                name="P90 Safety Bound (Upper)"
              />
              <Area
                type="monotone"
                dataKey="p10"
                stroke="none"
                fill="#0a0e17"
                fillOpacity={0.9}
                name="P10 Safety Bound (Lower)"
              />

              {/* Baseline & Model Lines */}
              <Line type="monotone" dataKey="persistence" name="Persistence Baseline" stroke="#64748b" strokeDasharray="4 4" dot={false} strokeWidth={1.5} />
              <Line type="monotone" dataKey="linear_regression" name="Linear Regression" stroke="#8b5cf6" dot={false} strokeWidth={1.5} />
              <Line type="monotone" dataKey="xgboost" name="XGBoost (Point)" stroke="#3b82f6" dot={false} strokeWidth={2} />
              <Line type="monotone" dataKey="p50" name="Quantile P50 (Median)" stroke="#10b981" dot={false} strokeWidth={2} />
              <Line type="monotone" dataKey="y_true" name="Actual Utilization (Ground Truth)" stroke="#ffffff" dot={{ r: 3, fill: '#ffffff' }} strokeWidth={2.5} />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Model Benchmark Table & Uncertainty Metrics */}
      <div className="grid-2">
        {/* Model Accuracy Table */}
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">
                <Award size={18} color="#10b981" />
                Comparative Model Accuracy ({horizonLabels[selectedHorizon]})
              </h3>
              <p className="card-subtitle">Chronological test set evaluation across error metrics</p>
            </div>
          </div>

          <div className="table-container">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>MAE (%)</th>
                  <th>RMSE (%)</th>
                  <th>R²</th>
                  <th>sMAPE (%)</th>
                  <th>MAE Δ vs Base</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(models).map(([name, m]) => {
                  const isBest = name.toLowerCase().includes('xgboost');
                  return (
                    <tr key={name} className={isBest ? 'highlight-row' : ''}>
                      <td style={{ fontWeight: 600 }}>
                        {name}
                        {isBest && <span className="badge badge-emerald" style={{ marginLeft: '6px', fontSize: '0.65rem', padding: '2px 6px' }}>Best</span>}
                      </td>
                      <td className="mono">{m.mae.toFixed(4)}</td>
                      <td className="mono">{m.rmse.toFixed(4)}</td>
                      <td className="mono">{m.r2.toFixed(4)}</td>
                      <td className="mono">{m.smape.toFixed(2)}%</td>
                      <td className="mono" style={{ color: (m.mae_reduction_pct ?? 0) > 0 ? '#10b981' : '#94a3b8' }}>
                        {m.mae_reduction_pct != null ? `${m.mae_reduction_pct > 0 ? '-' : ''}${m.mae_reduction_pct.toFixed(2)}%` : 'Baseline'}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>

        {/* Quantile Uncertainty Metrics */}
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">
                <ShieldAlert size={18} color="#f59e0b" />
                Quantile Uncertainty Calibration (P10 / P50 / P90)
              </h3>
              <p className="card-subtitle">Empirical coverage and interval bounds used by proposed optimizer</p>
            </div>
            <span className="badge badge-amber">Safety Bounds</span>
          </div>

          {uncertainty ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '12px', marginTop: '10px' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', padding: '10px 14px', background: 'rgba(255,255,255,0.02)', borderRadius: '8px', border: '1px solid #243452' }}>
                <span style={{ color: '#94a3b8', fontSize: '0.85rem' }}>Prediction Interval Coverage (PICP)</span>
                <span className="mono" style={{ fontWeight: 700, color: '#10b981' }}>{uncertainty.picp_coverage_pct.toFixed(2)}% (Target: 80%)</span>
              </div>

              <div style={{ display: 'flex', justifyContent: 'space-between', padding: '10px 14px', background: 'rgba(255,255,255,0.02)', borderRadius: '8px', border: '1px solid #243452' }}>
                <span style={{ color: '#94a3b8', fontSize: '0.85rem' }}>Mean Prediction Interval Width (MPIW)</span>
                <span className="mono" style={{ fontWeight: 700, color: '#60a5fa' }}>{uncertainty.mpiw_width.toFixed(4)}%</span>
              </div>

              <div style={{ display: 'flex', justifyContent: 'space-between', padding: '10px 14px', background: 'rgba(255,255,255,0.02)', borderRadius: '8px', border: '1px solid #243452' }}>
                <span style={{ color: '#94a3b8', fontSize: '0.85rem' }}>Mean Pinball Loss</span>
                <span className="mono" style={{ fontWeight: 600, color: '#fff' }}>{uncertainty.mean_pinball_loss.toFixed(4)}</span>
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: '10px', marginTop: '6px' }}>
                <div style={{ padding: '8px 10px', background: '#0d1424', borderRadius: '6px', textAlign: 'center', border: '1px solid #243452' }}>
                  <div style={{ fontSize: '0.7rem', color: '#94a3b8' }}>P10 Loss</div>
                  <div className="mono" style={{ fontWeight: 600, color: '#fff', fontSize: '0.9rem' }}>{uncertainty.pinball_loss_p10.toFixed(4)}</div>
                </div>
                <div style={{ padding: '8px 10px', background: '#0d1424', borderRadius: '6px', textAlign: 'center', border: '1px solid #243452' }}>
                  <div style={{ fontSize: '0.7rem', color: '#94a3b8' }}>P50 Loss</div>
                  <div className="mono" style={{ fontWeight: 600, color: '#10b981', fontSize: '0.9rem' }}>{uncertainty.pinball_loss_p50.toFixed(4)}</div>
                </div>
                <div style={{ padding: '8px 10px', background: '#0d1424', borderRadius: '6px', textAlign: 'center', border: '1px solid #243452' }}>
                  <div style={{ fontSize: '0.7rem', color: '#94a3b8' }}>P90 Loss</div>
                  <div className="mono" style={{ fontWeight: 600, color: '#f59e0b', fontSize: '0.9rem' }}>{uncertainty.pinball_loss_p90.toFixed(4)}</div>
                </div>
              </div>

              <div style={{ marginTop: '8px', padding: '8px 12px', background: 'rgba(59, 130, 246, 0.08)', borderRadius: '6px', border: '1px solid rgba(59, 130, 246, 0.2)', fontSize: '0.75rem', color: '#93c5fd', display: 'flex', gap: '8px', alignItems: 'center' }}>
                <Info size={14} style={{ flexShrink: 0 }} />
                <span>The Proposed Optimizer places VMs using forecasted P50 expected load while verifying that total host allocation stays within the P90 safety boundary to avert SLA spikes.</span>
              </div>
            </div>
          ) : (
            <div style={{ padding: '20px', color: '#94a3b8' }}>No uncertainty metrics available for this horizon.</div>
          )}
        </div>
      </div>
    </div>
  );
};
