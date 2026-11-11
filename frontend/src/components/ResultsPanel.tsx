import React from 'react';
import {
  Area,
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  Activity,
  AlertTriangle,
  BrainCircuit,
  CheckCircle2,
  PowerOff,
  Server,
  Zap,
} from 'lucide-react';
import { ConsolidationRunResponse } from '../types/consolidation';

interface ResultsPanelProps {
  result: ConsolidationRunResponse;
}

export const ResultsPanel: React.FC<ResultsPanelProps> = ({ result }) => {
  const { summary, prediction, hardware_profile, servers, vm_placements, timeseries, disclaimer } =
    result;

  const energyCompareData = [
    {
      name: 'Baseline (Unconsolidated)',
      energy_kwh: summary.baseline_total_energy_kwh,
      avg_power_w: summary.baseline_avg_power_watts,
    },
    {
      name: 'AI Consolidated (OFF Empty)',
      energy_kwh: summary.optimized_total_energy_kwh,
      avg_power_w: summary.optimized_avg_power_watts,
    },
  ];

  return (
    <section
      style={{ display: 'flex', flexDirection: 'column', gap: 18 }}
      aria-label="Consolidation Results"
    >
      {/* Prediction Mode & Transparency Diagnostic Banner */}
      <div className={`diagnostic-banner ${prediction.ai_model_used ? 'ai' : 'deterministic'}`}>
        {prediction.ai_model_used ? <BrainCircuit size={20} /> : <AlertTriangle size={20} />}
        <div>
          <div style={{ fontWeight: 700, marginBottom: 2 }}>
            {prediction.ai_model_used
              ? `AI Workload Prediction Active — ${prediction.model_names.join(' + ')} (Horizon: ${prediction.horizon_minutes} min)`
              : 'Deterministic Snapshot Evaluation Active (AI Lag Features Missing)'}
          </div>
          <div>{prediction.diagnostic_message}</div>
        </div>
      </div>

      {/* Primary KPI Summary Strip */}
      <div className="kpi-strip-6">
        <div className="kpi-card">
          <div className="kpi-label">Active Physical Servers Required</div>
          <div className="kpi-value" style={{ color: '#34d399' }}>
            {summary.required_active_servers} <span style={{ fontSize: 15, color: '#94a3b8' }}>/ {summary.total_servers}</span>
          </div>
          <div className="kpi-sub">
            Hosting all {summary.total_vms} VMs (Peak active: {summary.peak_active_servers})
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label" style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <PowerOff size={14} style={{ color: '#38bdf8' }} />
            <span>Servers Switched OFF</span>
          </div>
          <div className="kpi-value" style={{ color: '#38bdf8' }}>
            {summary.servers_switched_off} <span style={{ fontSize: 14, color: '#94a3b8' }}>servers</span>
          </div>
          <div className="kpi-sub">
            OFF Host Power: {summary.off_servers_power_watts.toFixed(1)} W (Standby: {summary.servers_standby})
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label" style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <Zap size={14} style={{ color: '#fbbf24' }} />
            <span>Total Energy (Base -&gt; Opt)</span>
          </div>
          <div className="kpi-value" style={{ fontSize: 21 }}>
            {summary.baseline_total_energy_kwh.toFixed(3)} -&gt;{' '}
            <span style={{ color: '#34d399' }}>{summary.optimized_total_energy_kwh.toFixed(3)} kWh</span>
          </div>
          <div className="kpi-sub">
            Avg Power: {summary.baseline_avg_power_watts.toFixed(0)} W -&gt; {summary.optimized_avg_power_watts.toFixed(0)} W
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">Energy Reduction Achieved</div>
          <div className="kpi-value" style={{ color: '#10b981' }}>
            -{summary.energy_reduction_pct.toFixed(1)}%
          </div>
          <div className="kpi-sub">
            Saved {summary.energy_saved_kwh.toFixed(4)} kWh over {summary.simulation_duration_minutes} min
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">SLA &amp; Capacity Compliance</div>
          <div className="kpi-value" style={{ color: summary.sla_within_limit ? '#34d399' : '#f87171', fontSize: 22 }}>
            {summary.sla_within_limit ? 'PASS' : 'BREACH'}{' '}
            <span style={{ fontSize: 15 }}>({summary.optimized_sla_violations} viol.)</span>
          </div>
          <div className="kpi-sub">
            Oversubscription Rate: {summary.sla_violation_rate_pct}% (Baseline: {summary.baseline_sla_violations})
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">Migrations &amp; Execution</div>
          <div className="kpi-value" style={{ fontSize: 22 }}>
            {summary.total_migrations} <span style={{ fontSize: 13, color: '#94a3b8' }}>mig.</span> /{' '}
            {summary.total_state_transitions} <span style={{ fontSize: 13, color: '#94a3b8' }}>trans.</span>
          </div>
          <div className="kpi-sub">
            Runtime: {summary.execution_time_ms.toFixed(1)} ms | Hardware: {hardware_profile.system_name}
          </div>
        </div>
      </div>

      {/* Physical Server Consolidation Topology Grid */}
      <div className="panel-card">
        <div className="panel-header-row">
          <h3 className="panel-title" style={{ margin: 0 }}>
            <Server size={17} style={{ color: '#34d399' }} />
            <span>Physical Server Consolidation Map (ACTIVE vs OFF Hosts)</span>
          </h3>
          <div style={{ fontSize: 12, color: '#94a3b8' }}>
            {hardware_profile.vendor} {hardware_profile.system_name} ({hardware_profile.configured_cores_per_server} cores, {hardware_profile.configured_ram_gb_per_server} GB RAM | {hardware_profile.active_idle_watts}W–{hardware_profile.max_watts}W)
          </div>
        </div>

        <div className="server-grid">
          {servers.map((host) => {
            const isOff = host.state === 'OFF';
            const isActive = host.state === 'ACTIVE';
            return (
              <div
                key={host.host_id}
                className={`server-node-card ${isActive ? 'state-active' : 'state-off'}`}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <strong style={{ fontFamily: 'JetBrains Mono, monospace', fontSize: 13 }}>
                    {host.host_id}
                  </strong>
                  <span
                    className={`badge ${
                      isActive ? 'badge-success' : isOff ? 'badge-neutral' : 'badge-warning'
                    }`}
                  >
                    {host.state} {isOff ? '(0.0 W)' : `(${host.power_watts} W)`}
                  </span>
                </div>

                <div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, color: '#cbd5e1', marginBottom: 4 }}>
                    <span>CPU Demand ({host.cpu_used_cores.toFixed(1)} / {host.cpu_capacity_cores}c)</span>
                    <span>{host.cpu_utilization_pct.toFixed(1)}%</span>
                  </div>
                  <div className="progress-bar-bg">
                    <div
                      className="progress-bar-fill"
                      style={{
                        width: `${Math.min(100, host.cpu_utilization_pct)}%`,
                        background: host.cpu_utilization_pct > 85 ? '#f59e0b' : '#38bdf8',
                      }}
                    />
                  </div>
                </div>

                <div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, color: '#cbd5e1', marginBottom: 4 }}>
                    <span>RAM Allocated ({host.ram_used_gb.toFixed(0)} / {host.ram_capacity_gb} GB)</span>
                    <span>{host.ram_utilization_pct.toFixed(1)}%</span>
                  </div>
                  <div className="progress-bar-bg">
                    <div
                      className="progress-bar-fill"
                      style={{
                        width: `${Math.min(100, host.ram_utilization_pct)}%`,
                        background: host.ram_utilization_pct > 90 ? '#ef4444' : '#10b981',
                      }}
                    />
                  </div>
                </div>

                <div style={{ fontSize: 11, color: '#94a3b8' }}>
                  {host.allocated_vm_ids.length === 0 ? (
                    <span>No hosted VMs — server powered {host.state}</span>
                  ) : (
                    <div className="vm-chip-wrap">
                      {host.allocated_vm_ids.map((vid) => (
                        <span key={vid} className="vm-chip">
                          {vid}
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Charts: Predicted Workload + Energy Comparison */}
      <div className="charts-2col">
        <div className="panel-card">
          <div className="panel-header-row">
            <h3 className="panel-title" style={{ margin: 0 }}>
              <Activity size={16} style={{ color: '#38bdf8' }} />
              <span>Workload Forecast (Mean CPU % &amp; P10–P90 Band)</span>
            </h3>
          </div>
          <div style={{ width: '100%', height: 280 }}>
            <ResponsiveContainer>
              <ComposedChart data={timeseries}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis dataKey="time_label" stroke="#94a3b8" fontSize={11} />
                <YAxis stroke="#94a3b8" fontSize={11} unit="%" domain={[0, 100]} />
                <Tooltip
                  contentStyle={{ background: '#0f172a', border: '1px solid #334155', fontSize: 12 }}
                />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Area
                  type="monotone"
                  dataKey="p90_cpu_pct"
                  name="P90 Upper Bound"
                  fill="rgba(56, 189, 248, 0.16)"
                  stroke="#38bdf8"
                  strokeDasharray="4 4"
                />
                <Line
                  type="monotone"
                  dataKey="p50_cpu_pct"
                  name="Predicted P50"
                  stroke="#10b981"
                  strokeWidth={2}
                  dot={false}
                />
                <Line
                  type="monotone"
                  dataKey="actual_cpu_pct"
                  name="Realized / Supplied CPU"
                  stroke="#f59e0b"
                  strokeWidth={2}
                  dot={{ r: 2 }}
                />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="panel-card">
          <div className="panel-header-row">
            <h3 className="panel-title" style={{ margin: 0 }}>
              <Zap size={16} style={{ color: '#fbbf24' }} />
              <span>Cluster Power Trajectory (Baseline vs Consolidated Watts)</span>
            </h3>
          </div>
          <div style={{ width: '100%', height: 280 }}>
            <ResponsiveContainer>
              <ComposedChart data={timeseries}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis dataKey="time_label" stroke="#94a3b8" fontSize={11} />
                <YAxis stroke="#94a3b8" fontSize={11} unit="W" />
                <Tooltip
                  contentStyle={{ background: '#0f172a', border: '1px solid #334155', fontSize: 12 }}
                />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line
                  type="monotone"
                  dataKey="baseline_power_watts"
                  name="Baseline All-Active (W)"
                  stroke="#ef4444"
                  strokeWidth={2}
                  dot={false}
                />
                <Line
                  type="monotone"
                  dataKey="optimized_power_watts"
                  name="Consolidated Power (W)"
                  stroke="#10b981"
                  strokeWidth={2.5}
                  dot={{ r: 2 }}
                />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Energy & VM Placement Details */}
      <div className="charts-2col">
        <div className="panel-card">
          <h3 className="panel-title" style={{ marginTop: 0 }}>
            Baseline vs Consolidated Energy Summary (kWh)
          </h3>
          <div style={{ width: '100%', height: 220 }}>
            <ResponsiveContainer>
              <BarChart data={energyCompareData}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis dataKey="name" stroke="#94a3b8" fontSize={11} />
                <YAxis stroke="#94a3b8" fontSize={11} />
                <Tooltip
                  contentStyle={{ background: '#0f172a', border: '1px solid #334155', fontSize: 12 }}
                />
                <Bar dataKey="energy_kwh" name="Total Energy (kWh)" fill="#38bdf8" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div style={{ marginTop: 8, fontSize: 12, color: '#94a3b8' }}>
            Migration Overhead: {summary.migration_energy_kwh.toFixed(6)} kWh | Server Transition Overhead: {summary.transition_energy_kwh.toFixed(6)} kWh
          </div>
        </div>

        <div className="panel-card">
          <div className="panel-header-row">
            <h3 className="panel-title" style={{ margin: 0 }}>
              <CheckCircle2 size={16} style={{ color: '#10b981' }} />
              <span>VM-to-Server Final Allocation ({vm_placements.length} VMs Placed)</span>
            </h3>
          </div>
          <div className="vm-table-scroll" style={{ maxHeight: 230 }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>VM ID</th>
                  <th>Assigned Server</th>
                  <th>vCPU</th>
                  <th>RAM</th>
                  <th>Actual CPU</th>
                  <th>P50</th>
                  <th>P90</th>
                </tr>
              </thead>
              <tbody>
                {vm_placements.map((item) => (
                  <tr key={item.vm_id}>
                    <td style={{ fontFamily: 'JetBrains Mono, monospace' }}>{item.vm_id}</td>
                    <td>
                      <span className="badge badge-success">{item.host_id}</span>
                    </td>
                    <td>{item.vcpu}</td>
                    <td>{item.ram_gb} GB</td>
                    <td>{item.actual_cpu_pct}%</td>
                    <td>{item.predicted_p50_pct}%</td>
                    <td>{item.predicted_p90_pct}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Simulation Methodology Disclaimer */}
      <div
        style={{
          fontSize: 12,
          color: '#94a3b8',
          padding: '10px 14px',
          borderRadius: 8,
          background: 'rgba(15, 23, 42, 0.7)',
          border: '1px solid rgba(148, 163, 184, 0.14)',
        }}
      >
        <strong>Methodology Note:</strong> {disclaimer}
      </div>
    </section>
  );
};
