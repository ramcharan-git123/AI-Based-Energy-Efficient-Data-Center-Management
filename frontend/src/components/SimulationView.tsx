import React, { useState } from 'react';
import {
  ListFilter,
  Radio,
  Server,
} from 'lucide-react';
import { SimulationStateResponse } from '../types/dashboard';

interface SimulationViewProps {
  simulation: SimulationStateResponse | null;
}

export const SimulationView: React.FC<SimulationViewProps> = ({ simulation }) => {
  const [selectedHostId, setSelectedHostId] = useState<string | null>('host-00');
  const [filterState, setFilterState] = useState<string>('ALL');

  if (!simulation) {
    return <div style={{ padding: '40px', textAlign: 'center', color: '#94a3b8' }}>Loading virtual data center topology...</div>;
  }

  const hosts = simulation.hosts.filter((h) => {
    if (filterState === 'ALL') return true;
    return h.state === filterState;
  });

  const selectedHost = simulation.hosts.find((h) => h.host_id === selectedHostId) || simulation.hosts[0];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
      {/* Top Header & Cluster Summary Bar */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '16px' }}>
        <div>
          <h2 style={{ fontSize: '1.25rem', fontWeight: 700, color: '#fff', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Server size={22} color="#10b981" />
            Virtual Data Center Cluster Topology & Host State
          </h2>
          <p style={{ color: '#94a3b8', fontSize: '0.85rem', marginTop: '2px' }}>
            Interactive inspection of 20 physical host servers and 50 allocated virtual machines at Step {simulation.step_index}
          </p>
        </div>

        <div style={{ display: 'flex', gap: '8px', background: '#111827', padding: '4px', borderRadius: '8px', border: '1px solid #243452' }}>
          {['ALL', 'ACTIVE', 'STANDBY'].map((st) => (
            <button
              key={st}
              onClick={() => setFilterState(st)}
              style={{
                background: filterState === st ? '#1e293b' : 'transparent',
                color: filterState === st ? '#fff' : '#94a3b8',
                border: filterState === st ? '1px solid #3b82f6' : '1px solid transparent',
                borderRadius: '6px',
                padding: '6px 12px',
                fontSize: '0.75rem',
                fontWeight: 600,
                cursor: 'pointer',
              }}
            >
              {st === 'ALL' ? 'All Hosts (20)' : st === 'ACTIVE' ? `Active (${simulation.active_hosts})` : `Standby (${simulation.standby_hosts})`}
            </button>
          ))}
        </div>
      </div>

      {/* Cluster Quick Status Bar */}
      <div className="grid-4" style={{ gap: '14px' }}>
        <div style={{ background: '#141e33', padding: '14px 18px', borderRadius: '10px', border: '1px solid #243452' }}>
          <div style={{ fontSize: '0.75rem', color: '#94a3b8', textTransform: 'uppercase', fontWeight: 600 }}>Active Power Draw</div>
          <div className="mono" style={{ fontSize: '1.35rem', fontWeight: 700, color: '#10b981', marginTop: '4px' }}>
            {simulation.total_power_watts.toFixed(1)} W
          </div>
        </div>

        <div style={{ background: '#141e33', padding: '14px 18px', borderRadius: '10px', border: '1px solid #243452' }}>
          <div style={{ fontSize: '0.75rem', color: '#94a3b8', textTransform: 'uppercase', fontWeight: 600 }}>Cumulative Energy</div>
          <div className="mono" style={{ fontSize: '1.35rem', fontWeight: 700, color: '#3b82f6', marginTop: '4px' }}>
            {simulation.cumulative_energy_kwh.toFixed(4)} kWh
          </div>
        </div>

        <div style={{ background: '#141e33', padding: '14px 18px', borderRadius: '10px', border: '1px solid #243452' }}>
          <div style={{ fontSize: '0.75rem', color: '#94a3b8', textTransform: 'uppercase', fontWeight: 600 }}>Mean CPU / RAM Load</div>
          <div className="mono" style={{ fontSize: '1.35rem', fontWeight: 700, color: '#fff', marginTop: '4px' }}>
            {(simulation.mean_cpu_utilization * 100).toFixed(1)}% / {(simulation.mean_memory_utilization * 100).toFixed(1)}%
          </div>
        </div>

        <div style={{ background: '#141e33', padding: '14px 18px', borderRadius: '10px', border: '1px solid #243452' }}>
          <div style={{ fontSize: '0.75rem', color: '#94a3b8', textTransform: 'uppercase', fontWeight: 600 }}>Oversubscribed Hosts</div>
          <div className="mono" style={{ fontSize: '1.35rem', fontWeight: 700, color: simulation.oversubscribed_hosts === 0 ? '#10b981' : '#ef4444', marginTop: '4px' }}>
            {simulation.oversubscribed_hosts} Violations
          </div>
        </div>
      </div>

      {/* Grid: 20 Hosts Topology & Selected Host Inspector */}
      <div style={{ display: 'grid', gridTemplateColumns: '2fr 1fr', gap: '20px' }}>
        {/* Topology Grid */}
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">
                <Radio size={18} color="#3b82f6" />
                Physical Host Topology (Click a host to inspect)
              </h3>
              <p className="card-subtitle">Showing {hosts.length} of 20 hosts</p>
            </div>
          </div>

          <div className="topology-grid">
            {hosts.map((host) => {
              const isSelected = selectedHostId === host.host_id;
              const cpuPct = Math.round(host.current_cpu_utilization * 100);
              const memPct = Math.round(host.current_memory_utilization * 100);
              const isActive = host.state === 'ACTIVE';

              return (
                <div
                  key={host.host_id}
                  className={`host-card ${isSelected ? 'selected' : ''}`}
                  onClick={() => setSelectedHostId(host.host_id)}
                >
                  <div className="host-card-top">
                    <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                      <span className={`state-dot ${isActive ? 'active' : 'standby'}`} />
                      <span className="host-id mono">{host.host_id}</span>
                    </div>
                    <span className={`badge ${isActive ? 'badge-emerald' : 'badge-secondary'}`} style={{ fontSize: '0.65rem' }}>
                      {host.state}
                    </span>
                  </div>

                  <div style={{ display: 'flex', flexDirection: 'column', gap: '8px', fontSize: '0.75rem' }}>
                    <div>
                      <div style={{ display: 'flex', justifyContent: 'space-between', color: '#94a3b8', marginBottom: '3px' }}>
                        <span>CPU Utilization</span>
                        <span className="mono">{cpuPct}%</span>
                      </div>
                      <div className="progress-bar-bg">
                        <div
                          className="progress-bar-fill"
                          style={{
                            width: `${Math.min(cpuPct, 100)}%`,
                            backgroundColor: cpuPct > 80 ? '#ef4444' : cpuPct > 50 ? '#f59e0b' : '#10b981',
                          }}
                        />
                      </div>
                    </div>

                    <div>
                      <div style={{ display: 'flex', justifyContent: 'space-between', color: '#94a3b8', marginBottom: '3px' }}>
                        <span>Memory Utilization</span>
                        <span className="mono">{memPct}%</span>
                      </div>
                      <div className="progress-bar-bg">
                        <div
                          className="progress-bar-fill"
                          style={{
                            width: `${Math.min(memPct, 100)}%`,
                            backgroundColor: '#3b82f6',
                          }}
                        />
                      </div>
                    </div>

                    <div style={{ display: 'flex', justifyContent: 'space-between', marginTop: '6px', paddingTop: '6px', borderTop: '1px solid rgba(255,255,255,0.05)', color: '#94a3b8' }}>
                      <span>Power: <strong style={{ color: isActive ? '#10b981' : '#64748b' }}>{host.instantaneous_power_watts.toFixed(1)} W</strong></span>
                      <span>VMs: <strong style={{ color: '#fff' }}>{host.vm_count}</strong></span>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Selected Host Inspector Panel */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
          {selectedHost && (
            <div className="card">
              <div className="card-header">
                <div>
                  <h3 className="card-title">
                    <Server size={18} color="#10b981" />
                    Host Inspector: {selectedHost.host_id}
                  </h3>
                  <p className="card-subtitle">Detailed allocation telemetry</p>
                </div>
                <span className={`badge ${selectedHost.state === 'ACTIVE' ? 'badge-emerald' : 'badge-secondary'}`}>
                  {selectedHost.state}
                </span>
              </div>

              <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
                <div style={{ padding: '10px 12px', background: '#0d1424', borderRadius: '8px', border: '1px solid #243452', fontSize: '0.8rem' }}>
                  <div style={{ color: '#94a3b8', marginBottom: '4px' }}>Server Hardware Model</div>
                  <div style={{ fontWeight: 600, color: '#fff' }}>Dell PowerEdge R640 (SPECpower Profile)</div>
                </div>

                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '10px' }}>
                  <div style={{ padding: '10px 12px', background: '#0d1424', borderRadius: '8px', border: '1px solid #243452', fontSize: '0.8rem' }}>
                    <div style={{ color: '#94a3b8' }}>Instantaneous Power</div>
                    <div className="mono" style={{ fontSize: '1.1rem', fontWeight: 700, color: '#10b981' }}>
                      {selectedHost.instantaneous_power_watts.toFixed(1)} W
                    </div>
                  </div>
                  <div style={{ padding: '10px 12px', background: '#0d1424', borderRadius: '8px', border: '1px solid #243452', fontSize: '0.8rem' }}>
                    <div style={{ color: '#94a3b8' }}>Assigned VMs</div>
                    <div className="mono" style={{ fontSize: '1.1rem', fontWeight: 700, color: '#3b82f6' }}>
                      {selectedHost.vm_count} Virtual Machines
                    </div>
                  </div>
                </div>

                <div>
                  <div style={{ fontSize: '0.8rem', fontWeight: 600, color: '#fff', marginBottom: '8px' }}>
                    Allocated VM Workloads ({selectedHost.vm_ids.length})
                  </div>
                  <div style={{ maxHeight: '180px', overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: '6px' }}>
                    {selectedHost.vm_ids.length > 0 ? (
                      selectedHost.vm_ids.map((vmid) => {
                        const vmObj = simulation.vms.find((v) => v.vm_id === vmid);
                        return (
                          <div
                            key={vmid}
                            style={{
                              padding: '6px 10px',
                              background: 'rgba(255,255,255,0.02)',
                              borderRadius: '6px',
                              border: '1px solid #243452',
                              fontSize: '0.75rem',
                              display: 'flex',
                              justifyContent: 'space-between',
                              alignItems: 'center',
                            }}
                          >
                            <span className="mono" style={{ color: '#60a5fa' }}>{vmid}</span>
                            <span className="mono" style={{ color: '#94a3b8' }}>
                              Req CPU: {vmObj ? (vmObj.requested_cpu * 100).toFixed(0) : '20'}% | RAM: {vmObj ? (vmObj.requested_memory * 100).toFixed(0) : '20'}%
                            </span>
                          </div>
                        );
                      })
                    ) : (
                      <div style={{ padding: '16px', textAlign: 'center', color: '#64748b', fontSize: '0.8rem' }}>
                        No VMs placed on this host (Server in standby or idle buffer)
                      </div>
                    )}
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* Simulation Event Log */}
          <div className="card" style={{ flex: 1 }}>
            <div className="card-header">
              <div>
                <h3 className="card-title">
                  <ListFilter size={18} color="#f59e0b" />
                  Recent Simulation Events
                </h3>
                <p className="card-subtitle">Real-time migration & power transition history</p>
              </div>
            </div>

            <div style={{ maxHeight: '220px', overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: '8px' }}>
              {simulation.recent_events.map((ev, i) => (
                <div
                  key={i}
                  style={{
                    padding: '8px 10px',
                    background: '#0d1424',
                    borderRadius: '6px',
                    borderLeft: ev.type.includes('MIGRATION') ? '3px solid #8b5cf6' : '3px solid #10b981',
                    fontSize: '0.75rem',
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', color: '#94a3b8', marginBottom: '2px' }}>
                    <span style={{ fontWeight: 600, color: ev.type.includes('MIGRATION') ? '#c4b5fd' : '#86efac' }}>
                      {ev.type}
                    </span>
                    <span className="mono" style={{ fontSize: '0.7rem' }}>Step {ev.step} ({ev.timestamp_sec}s)</span>
                  </div>
                  <div style={{ color: '#cbd5e1' }}>{ev.details}</div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
