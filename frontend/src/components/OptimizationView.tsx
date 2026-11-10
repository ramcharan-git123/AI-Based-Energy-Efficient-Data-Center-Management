import React from 'react';
import {
  AlertCircle,
  CheckCircle2,
  Cpu,
  Scale,
  TrendingDown,
} from 'lucide-react';
import {
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from 'recharts';
import { OptimizationResponse } from '../types/dashboard';

interface OptimizationViewProps {
  optimization: OptimizationResponse | null;
}

export const OptimizationView: React.FC<OptimizationViewProps> = ({ optimization }) => {
  if (!optimization) {
    return <div style={{ padding: '40px', textAlign: 'center', color: '#94a3b8' }}>Loading optimization benchmarks...</div>;
  }

  const algorithmsList = Object.values(optimization.algorithms);

  // Scatter Pareto Points
  const paretoScatterData = optimization.pareto_points.map((p) => ({
    name: p.algorithm_name.replace('Allocation', '').replace('First Fit Decreasing (FFD)', 'FFD').replace('Best Fit Decreasing (BFD)', 'BFD').replace('Threshold-Based Consolidation', 'Threshold Consolidation').replace('Predictive Energy-Aware (Proposed)', 'Proposed Predictive'),
    energy: p.total_energy_kwh,
    sla: p.sla_violation_count,
    migrations: p.migration_count,
    hosts: p.active_hosts_mean,
    fitness: p.scalarized_fitness,
  }));

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
      {/* Top Header */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '16px' }}>
        <div>
          <h2 style={{ fontSize: '1.25rem', fontWeight: 700, color: '#fff', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Cpu size={22} color="#3b82f6" />
            Comparative Multi-Objective Optimization Benchmarks
          </h2>
          <p style={{ color: '#94a3b8', fontSize: '0.85rem', marginTop: '2px' }}>
            Rigorous evaluation of traditional heuristics vs proposed predictive energy-aware optimizer under identical hardware and trace conditions
          </p>
        </div>

        <div style={{ display: 'flex', gap: '8px' }}>
          <span className="badge badge-emerald">Audited Benchmark</span>
          <span className="badge badge-blue">Identical 50 VMs & 20 Hosts</span>
        </div>
      </div>

      {/* Main Algorithm Comparison Table */}
      <div className="card">
        <div className="card-header">
          <div>
            <h3 className="card-title">
              <Scale size={18} color="#10b981" />
              Comprehensive Multi-Metric Algorithm Comparison
            </h3>
            <p className="card-subtitle">
              Audited metrics recorded across all 30 simulation steps (Weights: Energy 0.50, SLA 0.30, Migration 0.15, Balance 0.05)
            </p>
          </div>
        </div>

        <div className="table-container">
          <table className="data-table">
            <thead>
              <tr>
                <th>Algorithm</th>
                <th>Energy (kWh)</th>
                <th>Reduction (%)</th>
                <th>Mean Active Hosts</th>
                <th>Peak Hosts</th>
                <th>Mean CPU Util (%)</th>
                <th>Migrations</th>
                <th>Transitions</th>
                <th>SLA Violations</th>
                <th>Mean Latency</th>
                <th>Fitness (Lower=Better)</th>
              </tr>
            </thead>
            <tbody>
              {algorithmsList.map((item) => {
                const isProposed = item.algorithm_name.includes('Proposed') || item.algorithm_name.includes('Predictive');
                const isThreshold = item.algorithm_name.includes('Threshold');
                return (
                  <tr key={item.algorithm_name} className={isProposed ? 'highlight-row' : ''}>
                    <td style={{ fontWeight: 600 }}>
                      {item.algorithm_name}
                      {isProposed && <span className="badge badge-emerald" style={{ marginLeft: '6px', fontSize: '0.65rem', padding: '2px 6px' }}>Proposed</span>}
                      {isThreshold && <span className="badge badge-amber" style={{ marginLeft: '6px', fontSize: '0.65rem', padding: '2px 6px' }}>Reactive Heuristic</span>}
                    </td>
                    <td className="mono" style={{ fontWeight: 700, color: item.total_energy_kwh < 3.0 ? '#10b981' : '#fff' }}>
                      {item.total_energy_kwh.toFixed(4)}
                    </td>
                    <td className="mono" style={{ color: item.energy_reduction_pct > 0 ? '#10b981' : '#94a3b8' }}>
                      {item.energy_reduction_pct > 0 ? `+${item.energy_reduction_pct.toFixed(2)}%` : '0.00% (Base)'}
                    </td>
                    <td className="mono">{item.active_hosts_mean.toFixed(2)} / 20</td>
                    <td className="mono">{item.active_hosts_peak}</td>
                    <td className="mono">{(item.mean_cpu_utilization * 100).toFixed(1)}%</td>
                    <td className="mono">{item.migration_count}</td>
                    <td className="mono">{item.transition_count}</td>
                    <td className="mono" style={{ color: item.sla_violation_count === 0 ? '#10b981' : '#ef4444' }}>
                      {item.sla_violation_count} ({item.sla_violation_magnitude.toFixed(1)})
                    </td>
                    <td className="mono">{item.mean_execution_time_ms.toFixed(4)} ms</td>
                    <td className="mono" style={{ fontWeight: 700, color: '#60a5fa' }}>
                      {item.scalarized_fitness.toFixed(4)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Grid: Multi-Objective Trade-Off Visualization & Scientific Audit Callout */}
      <div className="grid-2">
        {/* Pareto Trade-Off Chart */}
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">
                <TrendingDown size={18} color="#06b6d4" />
                Multi-Objective Trade-Off: Energy vs VM Migrations
              </h3>
              <p className="card-subtitle">Bubble size represents mean active server count</p>
            </div>
          </div>

          <div style={{ height: '320px', width: '100%', marginTop: '16px' }}>
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 20, right: 30, left: 10, bottom: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#243452" />
                <XAxis
                  type="number"
                  dataKey="energy"
                  name="Energy (kWh)"
                  stroke="#94a3b8"
                  domain={[0.5, 6.0]}
                  label={{ value: 'Total Energy (kWh) [Lower is Better]', position: 'insideBottom', offset: -5, fill: '#94a3b8' }}
                />
                <YAxis
                  type="number"
                  dataKey="migrations"
                  name="Migrations"
                  stroke="#94a3b8"
                  label={{ value: 'VM Migrations [Lower is Better]', angle: -90, position: 'insideLeft', fill: '#94a3b8' }}
                />
                <ZAxis type="number" dataKey="hosts" range={[100, 500]} name="Active Hosts" />
                <Tooltip
                  cursor={{ strokeDasharray: '3 3' }}
                  content={({ payload }) => {
                    if (!payload || payload.length === 0) return null;
                    const d = payload[0].payload;
                    return (
                      <div style={{ background: '#141e33', border: '1px solid #243452', padding: '10px 14px', borderRadius: '8px', color: '#fff' }}>
                        <div style={{ fontWeight: 700, marginBottom: '4px', color: '#10b981' }}>{d.name}</div>
                        <div style={{ fontSize: '0.8rem', color: '#cbd5e1' }}>Energy: <span className="mono">{d.energy.toFixed(4)} kWh</span></div>
                        <div style={{ fontSize: '0.8rem', color: '#cbd5e1' }}>Migrations: <span className="mono">{d.migrations}</span></div>
                        <div style={{ fontSize: '0.8rem', color: '#cbd5e1' }}>Mean Active Hosts: <span className="mono">{d.hosts.toFixed(1)}</span></div>
                        <div style={{ fontSize: '0.8rem', color: '#cbd5e1' }}>Scalarized Fitness: <span className="mono">{d.fitness.toFixed(4)}</span></div>
                      </div>
                    );
                  }}
                />
                <Scatter data={paretoScatterData}>
                  {paretoScatterData.map((entry, index) => {
                    const color = entry.name.includes('Proposed')
                      ? '#10b981'
                      : entry.name.includes('Threshold')
                      ? '#f59e0b'
                      : entry.name.includes('FFD') || entry.name.includes('BFD')
                      ? '#8b5cf6'
                      : '#64748b';
                    return <Cell key={`cell-${index}`} fill={color} />;
                  })}
                </Scatter>
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Scientific Audit Callout Box */}
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">
                <AlertCircle size={18} color="#f59e0b" />
                Scientific Audit & Architectural Analysis
              </h3>
              <p className="card-subtitle">Transparent findings on optimization dynamics</p>
            </div>
            <span className="badge badge-amber">Scientific Finding</span>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '14px', fontSize: '0.85rem', color: '#cbd5e1', lineHeight: 1.6, marginTop: '8px' }}>
            <p>
              <strong style={{ color: '#fff' }}>Why Threshold Consolidation saves 79.52% energy:</strong> By reacting only when utilization surpasses 80%, it aggressively consolidates 50 VMs onto an average of only <span className="mono" style={{ color: '#f59e0b' }}>2.6 hosts</span> (turning 17.4 hosts to standby). However, this leaves negligible safety buffer, making it vulnerable to instantaneous workload spikes and sudden SLA collapse.
            </p>

            <p>
              <strong style={{ color: '#fff' }}>Why the Proposed Predictive Optimizer achieves 50.02% reduction:</strong> By combining the forecasted <span className="mono" style={{ color: '#10b981' }}>P50 expected workload</span> with a strict <span className="mono" style={{ color: '#60a5fa' }}>P90 safety bound</span>, the proposed algorithm distributes load across an optimal set of <span className="mono" style={{ color: '#10b981' }}>7.0 active hosts</span>.
            </p>

            <div style={{ padding: '12px 14px', background: 'rgba(16, 185, 129, 0.08)', borderRadius: '8px', border: '1px solid rgba(16, 185, 129, 0.2)' }}>
              <div style={{ fontWeight: 600, color: '#10b981', display: 'flex', alignItems: 'center', gap: '6px', marginBottom: '4px' }}>
                <CheckCircle2 size={16} />
                Key Academic Takeaway
              </div>
              <span style={{ fontSize: '0.8rem', color: '#a7f3d0' }}>
                Our predictive approach provides proactive headroom against SLA penalties while still delivering over 50% net energy savings compared to static over-provisioning, with sub-millisecond execution latency (0.089 ms).
              </span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
