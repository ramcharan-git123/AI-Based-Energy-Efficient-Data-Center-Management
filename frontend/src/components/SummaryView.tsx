import React from 'react';
import {
  ArrowDownRight,
  CheckCircle2,
  RefreshCw,
  Server,
  ShieldCheck,
  TrendingUp,
  Zap,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { DashboardSummaryResponse } from '../types/dashboard';

interface SummaryViewProps {
  summary: DashboardSummaryResponse | null;
  onNavigateTab: (tab: any) => void;
}

export const SummaryView: React.FC<SummaryViewProps> = ({ summary, onNavigateTab }) => {
  if (!summary) {
    return <div style={{ padding: '40px', textAlign: 'center', color: '#94a3b8' }}>Loading summary metrics...</div>;
  }

  const comparisonData = [
    { name: 'Static Baseline', energy: summary.baseline_energy_kwh, hosts: summary.total_hosts, fill: '#64748b' },
    { name: 'Proposed Optimizer', energy: summary.simulated_energy_kwh, hosts: summary.active_hosts_mean, fill: '#10b981' },
  ];

  return (
    <div>
      {/* Top KPI Cards Grid */}
      <div className="grid-kpis">
        <div className="kpi-card">
          <div className="kpi-top">
            <span className="kpi-label">Energy Reduction</span>
            <div className="kpi-icon" style={{ color: '#10b981', background: 'rgba(16, 185, 129, 0.1)' }}>
              <ArrowDownRight size={18} />
            </div>
          </div>
          <div className="kpi-value" style={{ color: '#10b981' }}>
            {summary.energy_reduction_pct.toFixed(2)}%
          </div>
          <div className="kpi-footer">
            <CheckCircle2 size={13} color="#10b981" />
            <span>Audited vs Static Baseline</span>
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-top">
            <span className="kpi-label">Proposed Energy</span>
            <div className="kpi-icon" style={{ color: '#06b6d4', background: 'rgba(6, 182, 212, 0.1)' }}>
              <Zap size={18} />
            </div>
          </div>
          <div className="kpi-value">
            {summary.simulated_energy_kwh.toFixed(4)}
            <span className="kpi-unit">kWh</span>
          </div>
          <div className="kpi-footer">
            <span>Static: {summary.baseline_energy_kwh.toFixed(4)} kWh</span>
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-top">
            <span className="kpi-label">Active Physical Hosts</span>
            <div className="kpi-icon" style={{ color: '#3b82f6', background: 'rgba(59, 130, 246, 0.1)' }}>
              <Server size={18} />
            </div>
          </div>
          <div className="kpi-value">
            {summary.active_hosts_mean.toFixed(1)}
            <span className="kpi-unit">/ {summary.total_hosts}</span>
          </div>
          <div className="kpi-footer">
            <span>Peak: {summary.active_hosts_peak} active servers</span>
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-top">
            <span className="kpi-label">SLA Violations</span>
            <div className="kpi-icon" style={{ color: summary.sla_violation_count === 0 ? '#10b981' : '#ef4444', background: 'rgba(16, 185, 129, 0.1)' }}>
              <ShieldCheck size={18} />
            </div>
          </div>
          <div className="kpi-value" style={{ color: summary.sla_violation_count === 0 ? '#10b981' : '#ef4444' }}>
            {summary.sla_violation_count}
          </div>
          <div className="kpi-footer">
            <span>Magnitude: {summary.sla_violation_magnitude.toFixed(2)}</span>
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-top">
            <span className="kpi-label">VM Migrations</span>
            <div className="kpi-icon" style={{ color: '#8b5cf6', background: 'rgba(139, 92, 246, 0.1)' }}>
              <RefreshCw size={18} />
            </div>
          </div>
          <div className="kpi-value">
            {summary.migration_count}
          </div>
          <div className="kpi-footer">
            <span>Transitions: {summary.transition_count} states</span>
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-top">
            <span className="kpi-label">Forecaster</span>
            <div className="kpi-icon" style={{ color: '#f59e0b', background: 'rgba(245, 158, 11, 0.1)' }}>
              <TrendingUp size={18} />
            </div>
          </div>
          <div className="kpi-value" style={{ fontSize: '1.25rem' }}>
            {summary.forecasting_model}
          </div>
          <div className="kpi-footer">
            <span>Horizons: {summary.forecasting_horizons_minutes.join(', ')} min</span>
          </div>
        </div>
      </div>

      {/* Main Content Grid */}
      <div className="grid-2">
        {/* Left Card: Energy Comparison Chart */}
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">
                <Zap size={18} color="#10b981" />
                Energy Consumption & Server Footprint
              </h2>
              <p className="card-subtitle">
                Proposed predictive energy-aware optimizer vs static over-provisioned baseline
              </p>
            </div>
            <button
              className="badge badge-emerald"
              style={{ cursor: 'pointer', border: 'none' }}
              onClick={() => onNavigateTab('optimization')}
            >
              View Full Benchmark &rarr;
            </button>
          </div>

          <div style={{ height: '300px', width: '100%', marginTop: '16px' }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={comparisonData} margin={{ top: 20, right: 30, left: 10, bottom: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#243452" vertical={false} />
                <XAxis dataKey="name" stroke="#94a3b8" />
                <YAxis
                  yAxisId="left"
                  orientation="left"
                  stroke="#10b981"
                  label={{ value: 'Energy (kWh)', angle: -90, position: 'insideLeft', fill: '#10b981' }}
                />
                <YAxis
                  yAxisId="right"
                  orientation="right"
                  stroke="#3b82f6"
                  label={{ value: 'Active Hosts', angle: 90, position: 'insideRight', fill: '#3b82f6' }}
                />
                <Tooltip
                  contentStyle={{ backgroundColor: '#141e33', borderColor: '#243452', color: '#fff', borderRadius: '8px' }}
                />
                <Legend />
                <Bar yAxisId="left" dataKey="energy" name="Energy (kWh)" radius={[6, 6, 0, 0]}>
                  {comparisonData.map((entry, index) => (
                    <Cell key={`cell-${index}`} fill={entry.fill} />
                  ))}
                </Bar>
                <Bar yAxisId="right" dataKey="hosts" name="Active Hosts" fill="#3b82f6" radius={[6, 6, 0, 0]} opacity={0.6} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Right Card: Simulation & Hardware Specification */}
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">
                <Server size={18} color="#3b82f6" />
                Experimental Setup & Hardware Reference
              </h2>
              <p className="card-subtitle">
                Calibrated against empirical SPECpower benchmark measurements
              </p>
            </div>
            <span className="badge badge-blue">SPECpower Calibrated</span>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '14px', marginTop: '10px' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', padding: '10px 14px', background: 'rgba(255,255,255,0.02)', borderRadius: '8px', border: '1px solid #243452' }}>
              <span style={{ color: '#94a3b8', fontSize: '0.85rem' }}>Hardware System</span>
              <span className="mono" style={{ fontWeight: 600, color: '#fff' }}>{summary.cluster_hardware}</span>
            </div>

            <div style={{ display: 'flex', justifyContent: 'space-between', padding: '10px 14px', background: 'rgba(255,255,255,0.02)', borderRadius: '8px', border: '1px solid #243452' }}>
              <span style={{ color: '#94a3b8', fontSize: '0.85rem' }}>Server Capacity</span>
              <span className="mono" style={{ fontWeight: 600, color: '#fff' }}>20 Physical Hosts (2x Intel Xeon Gold 6140, 36 Cores, 192 GB RAM)</span>
            </div>

            <div style={{ display: 'flex', justifyContent: 'space-between', padding: '10px 14px', background: 'rgba(255,255,255,0.02)', borderRadius: '8px', border: '1px solid #243452' }}>
              <span style={{ color: '#94a3b8', fontSize: '0.85rem' }}>Active Idle / Peak Power</span>
              <span className="mono" style={{ fontWeight: 600, color: '#10b981' }}>55.0 W (Idle) / 205.0 W (100% Load)</span>
            </div>

            <div style={{ display: 'flex', justifyContent: 'space-between', padding: '10px 14px', background: 'rgba(255,255,255,0.02)', borderRadius: '8px', border: '1px solid #243452' }}>
              <span style={{ color: '#94a3b8', fontSize: '0.85rem' }}>Workload Trace Source</span>
              <span className="mono" style={{ fontWeight: 600, color: '#60a5fa' }}>Azure 2019 VM CPU Readings (50 VMs, 30 Steps, 2.5h)</span>
            </div>

            <div style={{ display: 'flex', justifyContent: 'space-between', padding: '10px 14px', background: 'rgba(255,255,255,0.02)', borderRadius: '8px', border: '1px solid #243452' }}>
              <span style={{ color: '#94a3b8', fontSize: '0.85rem' }}>Simulation Duration & Step</span>
              <span className="mono" style={{ fontWeight: 600, color: '#fff' }}>{summary.simulated_duration_hours} Hours ({summary.total_steps} discrete steps of 300s)</span>
            </div>

            <div style={{ display: 'flex', justifyContent: 'space-between', padding: '10px 14px', background: 'rgba(255,255,255,0.02)', borderRadius: '8px', border: '1px solid #243452' }}>
              <span style={{ color: '#94a3b8', fontSize: '0.85rem' }}>Verification State</span>
              <span className="badge badge-emerald">
                <CheckCircle2 size={12} />
                {summary.simulation_status}
              </span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
