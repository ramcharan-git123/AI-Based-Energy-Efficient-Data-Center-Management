import React from 'react';
import {
  BarChart2,
  Layers,
  Sparkles,
  TrendingUp,
  Zap,
} from 'lucide-react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { EnergyProfileResponse } from '../types/dashboard';

interface EnergyViewProps {
  energy: EnergyProfileResponse | null;
}

export const EnergyView: React.FC<EnergyViewProps> = ({ energy }) => {
  if (!energy) {
    return <div style={{ padding: '40px', textAlign: 'center', color: '#94a3b8' }}>Loading SPECpower energy telemetry...</div>;
  }

  // Energy breakdown chart data
  const breakdownData = Object.entries(energy.energy_breakdowns).map(([algo, b]) => ({
    name: algo.replace('Allocation', '').replace('First Fit Decreasing (FFD)', 'FFD').replace('Best Fit Decreasing (BFD)', 'BFD').replace('Threshold-Based Consolidation', 'Threshold').replace('Predictive Energy-Aware (Proposed)', 'Proposed'),
    running: b.active_running_kwh,
    standby: b.standby_kwh,
    transition: b.transition_kwh,
    migration: b.migration_kwh,
    total: b.total_energy_kwh,
  }));

  // Timeline power data
  const timelineData = energy.timeline_steps.map((step, idx) => {
    const row: Record<string, any> = { step };
    Object.keys(energy.timeline).forEach((algoKey) => {
      const shortKey = algoKey.includes('Proposed')
        ? 'Proposed'
        : algoKey.includes('Threshold')
        ? 'Threshold'
        : algoKey.includes('FFD')
        ? 'FFD'
        : algoKey.includes('BFD')
        ? 'BFD'
        : 'Static';
      row[shortKey] = energy.timeline[algoKey][idx];
    });
    return row;
  });

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
      {/* Top Header */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '16px' }}>
        <div>
          <h2 style={{ fontSize: '1.25rem', fontWeight: 700, color: '#fff', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Zap size={22} color="#10b981" />
            Empirical SPECpower Server Energy Modeling & Benchmarks
          </h2>
          <p style={{ color: '#94a3b8', fontSize: '0.85rem', marginTop: '2px' }}>
            Calibrated on official Standard Performance Evaluation Corporation (SPECpower_ssj2008) measurements
          </p>
        </div>

        <div style={{ display: 'flex', gap: '10px' }}>
          <span className="badge badge-secondary mono">Active Idle: {energy.active_idle_watts} W</span>
          <span className="badge badge-emerald mono">100% Load: {energy.max_watts} W</span>
          <span className="badge badge-blue mono">Standby: {energy.standby_watts} W</span>
        </div>
      </div>

      {/* Grid: SPECpower Curve & Performance-per-Watt */}
      <div className="grid-2">
        {/* Load vs Power Curve */}
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">
                <BarChart2 size={18} color="#3b82f6" />
                SPECpower Load vs Power Consumption
              </h3>
              <p className="card-subtitle">{energy.hardware_system} (0% to 100% target load)</p>
            </div>
            <span className="badge badge-blue">Measured Curve</span>
          </div>

          <div style={{ height: '300px', width: '100%', marginTop: '16px' }}>
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={energy.load_curve} margin={{ top: 10, right: 30, left: 10, bottom: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#243452" vertical={false} />
                <XAxis dataKey="load_pct" stroke="#94a3b8" label={{ value: 'Target Server Load (%)', position: 'insideBottom', offset: -5, fill: '#94a3b8' }} />
                <YAxis stroke="#94a3b8" label={{ value: 'Power Draw (Watts)', angle: -90, position: 'insideLeft', fill: '#94a3b8' }} domain={[40, 220]} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#141e33', borderColor: '#243452', color: '#fff', borderRadius: '8px' }}
                  formatter={(val: any) => [`${val} W`, 'Power Draw']}
                  labelFormatter={(lbl) => `Load: ${lbl}%`}
                />
                <Line type="monotone" dataKey="watts" stroke="#3b82f6" strokeWidth={3} dot={{ r: 4, fill: '#3b82f6' }} name="Power (Watts)" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Efficiency: ssj_ops per Watt */}
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">
                <Sparkles size={18} color="#10b981" />
                Energy Efficiency Curve (ssj_ops / Watt)
              </h3>
              <p className="card-subtitle">Peak efficiency sweet-spot observed at 70% dynamic load</p>
            </div>
            <span className="badge badge-emerald">Peak: 70% Load</span>
          </div>

          <div style={{ height: '300px', width: '100%', marginTop: '16px' }}>
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={energy.load_curve} margin={{ top: 10, right: 30, left: 10, bottom: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#243452" vertical={false} />
                <XAxis dataKey="load_pct" stroke="#94a3b8" label={{ value: 'Target Server Load (%)', position: 'insideBottom', offset: -5, fill: '#94a3b8' }} />
                <YAxis stroke="#10b981" label={{ value: 'Operations / Watt', angle: -90, position: 'insideLeft', fill: '#10b981' }} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#141e33', borderColor: '#243452', color: '#fff', borderRadius: '8px' }}
                  formatter={(val: any) => [`${val.toLocaleString()} ssj_ops/W`, 'Efficiency']}
                  labelFormatter={(lbl) => `Load: ${lbl}%`}
                />
                <Area type="monotone" dataKey="ops_per_watt" stroke="#10b981" fill="#10b981" fillOpacity={0.2} strokeWidth={2.5} name="Efficiency" />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Grid: Energy Components Breakdown & Power Timeline */}
      <div className="grid-2">
        {/* Stacked Energy Components */}
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">
                <Layers size={18} color="#8b5cf6" />
                Energy Consumption Breakdown by Operational State
              </h3>
              <p className="card-subtitle">Active running, standby, state transitions, and VM migration overheads</p>
            </div>
            <span className="badge badge-purple">Audited Components</span>
          </div>

          <div style={{ height: '320px', width: '100%', marginTop: '16px' }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={breakdownData} margin={{ top: 20, right: 30, left: 10, bottom: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#243452" vertical={false} />
                <XAxis dataKey="name" stroke="#94a3b8" />
                <YAxis stroke="#94a3b8" label={{ value: 'Energy (kWh)', angle: -90, position: 'insideLeft', fill: '#94a3b8' }} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#141e33', borderColor: '#243452', color: '#fff', borderRadius: '8px' }}
                  formatter={(val: any) => typeof val === 'number' ? `${val.toFixed(4)} kWh` : val}
                />
                <Legend />
                <Bar dataKey="running" name="Active Running" fill="#10b981" stackId="a" />
                <Bar dataKey="standby" name="Standby" fill="#3b82f6" stackId="a" />
                <Bar dataKey="transition" name="Transitions" fill="#f59e0b" stackId="a" />
                <Bar dataKey="migration" name="Migration Overhead" fill="#ef4444" stackId="a" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Timeline Power Profile */}
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">
                <TrendingUp size={18} color="#06b6d4" />
                Cluster Instantaneous Power Profile over Timeline
              </h3>
              <p className="card-subtitle">Watts drawn across the 30-step (2.5-hour) simulation run</p>
            </div>
          </div>

          <div style={{ height: '320px', width: '100%', marginTop: '16px' }}>
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={timelineData} margin={{ top: 10, right: 30, left: 10, bottom: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#243452" vertical={false} />
                <XAxis dataKey="step" stroke="#94a3b8" label={{ value: 'Simulation Step', position: 'insideBottom', offset: -5, fill: '#94a3b8' }} />
                <YAxis stroke="#94a3b8" label={{ value: 'Power (Watts)', angle: -90, position: 'insideLeft', fill: '#94a3b8' }} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#141e33', borderColor: '#243452', color: '#fff', borderRadius: '8px' }}
                  formatter={(val: any) => [`${Math.round(val)} W`, 'Power']}
                />
                <Legend />
                <Line type="monotone" dataKey="Static" stroke="#64748b" strokeWidth={1.5} dot={false} />
                <Line type="monotone" dataKey="FFD" stroke="#a78bfa" strokeWidth={1.5} dot={false} />
                <Line type="monotone" dataKey="Threshold" stroke="#f59e0b" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="Proposed" stroke="#10b981" strokeWidth={2.5} dot={{ r: 3, fill: '#10b981' }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
};
