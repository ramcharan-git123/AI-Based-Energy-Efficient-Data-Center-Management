import React, { useState } from 'react';
import {
  Activity,
  Database,
  Play,
  Plus,
  Server,
  ShieldCheck,
  Sparkles,
  Trash2,
} from 'lucide-react';
import {
  AzurePreviewResponse,
  ConsolidationMetadataResponse,
  ConsolidationRunRequest,
  VMInputItem,
} from '../types/consolidation';
import { consolidationApi } from '../services/api';
import type { DatasetAvailability } from '../types/experiments';

interface InputConsoleProps {
  metadata: ConsolidationMetadataResponse;
  config: ConsolidationRunRequest;
  onChange: (next: ConsolidationRunRequest) => void;
  onRun: () => void;
  isRunning: boolean;
  errorMessage: string | null;
  datasets: DatasetAvailability[];
  datasetName: DatasetAvailability['name'];
  onDatasetChange: (name: DatasetAvailability['name']) => void;
  runCount: number;
  randomSeed: number;
  onRunCountChange: (count: number) => void;
  onRandomSeedChange: (seed: number) => void;
}

const buildPresetVMs = (preset: 'snapshot12' | 'history12' | 'heavy20'): VMInputItem[] => {
  if (preset === 'snapshot12') {
    return Array.from({ length: 12 }, (_, idx) => ({
      vm_id: `vm-app-${String(idx + 1).padStart(2, '0')}`,
      vcpu: idx % 3 === 0 ? 16 : 8,
      ram_gb: idx % 3 === 0 ? 48 : 32,
      current_cpu_pct: 18 + (idx % 4) * 5,
      current_mem_pct: 55,
      historical_cpu_pct: [],
    }));
  }

  if (preset === 'history12') {
    return Array.from({ length: 12 }, (_, idx) => {
      const base = 18 + (idx % 4) * 6;
      const hist = Array.from({ length: 10 }, (__, step) =>
        Number((base + Math.sin(step * 0.7 + idx) * 4.5).toFixed(1)),
      );
      return {
        vm_id: `vm-ml-${String(idx + 1).padStart(2, '0')}`,
        vcpu: idx % 2 === 0 ? 12 : 8,
        ram_gb: idx % 2 === 0 ? 40 : 28,
        current_cpu_pct: hist[hist.length - 1],
        current_mem_pct: 60,
        historical_cpu_pct: hist,
      };
    });
  }

  // heavy20
  return Array.from({ length: 20 }, (_, idx) => {
    const base = 22 + (idx % 5) * 4;
    const hist = Array.from({ length: 10 }, (__, step) =>
      Number((base + Math.cos(step * 0.5 + idx) * 5).toFixed(1)),
    );
    return {
      vm_id: `vm-batch-${String(idx + 1).padStart(2, '0')}`,
      vcpu: 8,
      ram_gb: 32,
      current_cpu_pct: hist[hist.length - 1],
      current_mem_pct: 58,
      historical_cpu_pct: hist,
    };
  });
};

export const InputConsole: React.FC<InputConsoleProps> = ({
  metadata,
  config,
  onChange,
  onRun,
  isRunning,
  errorMessage,
  datasets,
  datasetName,
  onDatasetChange,
  runCount,
  randomSeed,
  onRunCountChange,
  onRandomSeedChange,
}) => {
  const [preview, setPreview] = useState<AzurePreviewResponse | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewError, setPreviewError] = useState<string | null>(null);

  const selectedProfile = metadata.specpower_profiles.find(
    (p) => p.profile_id === config.specpower_profile_id,
  );

  const handleProfileSelect = (profileId: string) => {
    const found = metadata.specpower_profiles.find((p) => p.profile_id === profileId);
    if (!found) return;
    onChange({
      ...config,
      specpower_profile_id: found.profile_id,
      cpu_cores_per_server: found.total_cores,
      p_idle_watts: found.active_idle_watts,
      p_max_watts: found.max_watts,
    });
  };

  const updateVmRow = (index: number, patch: Partial<VMInputItem>) => {
    const updated = config.vms.map((item, i) => (i === index ? { ...item, ...patch } : item));
    onChange({ ...config, vms: updated });
  };

  const handleHistoryTextChange = (index: number, raw: string) => {
    const parsed = raw
      .split(',')
      .map((token) => Number(token.trim()))
      .filter((num) => Number.isFinite(num) && num >= 0 && num <= 100);
    updateVmRow(index, {
      historical_cpu_pct: parsed,
      current_cpu_pct: parsed.length > 0 ? parsed[parsed.length - 1] : config.vms[index].current_cpu_pct,
    });
  };

  const addVmRow = () => {
    const nextIdx = config.vms.length + 1;
    onChange({
      ...config,
      vms: [
        ...config.vms,
        {
          vm_id: `vm-node-${String(nextIdx).padStart(2, '0')}`,
          vcpu: 8,
          ram_gb: 32,
          current_cpu_pct: 25,
          current_mem_pct: 50,
          historical_cpu_pct: [],
        },
      ],
    });
  };

  const removeVmRow = (index: number) => {
    if (config.vms.length <= 1) return;
    onChange({
      ...config,
      vms: config.vms.filter((_, i) => i !== index),
    });
  };

  const handleAzurePreview = async () => {
    setPreviewLoading(true);
    setPreviewError(null);
    try {
      const res = await consolidationApi.previewAzure({
        partition_file: config.azure_partition_file,
        vm_count: config.azure_vm_count,
        min_steps: config.horizon_steps + config.simulation_steps + 9,
        cpu_cores_per_server: config.cpu_cores_per_server,
        ram_gb_per_server: config.ram_gb_per_server,
      });
      setPreview(res);
    } catch (err) {
      setPreviewError(err instanceof Error ? err.message : 'Preview request failed');
    } finally {
      setPreviewLoading(false);
    }
  };

  const manualHasFullHistory =
    config.vms.length > 0 &&
    config.vms.every(
      (vm) => vm.historical_cpu_pct.length >= metadata.model_status.min_history_readings_required,
    );

  const totalManualVcpu = config.vms.reduce((acc, v) => acc + v.vcpu, 0);
  const totalManualRam = config.vms.reduce((acc, v) => acc + v.ram_gb, 0);

  return (
    <section className="panel-card" aria-label="Consolidation Input Console">
      <div className="panel-header-row">
        <div>
          <h2 className="panel-title" style={{ margin: 0 }}>
            <Sparkles size={18} style={{ color: '#4388dc' }} />
            <span>Workload Input, Hardware Sizing &amp; Optimization Constraints</span>
          </h2>
          <p style={{ margin: '4px 0 0', fontSize: 12, color: '#737373' }}>
            Configure your physical cluster, enter incoming VM demands or stream real Azure 2019 telemetry, and calculate minimum required active servers.
          </p>
        </div>

        <button
          type="button"
          className="action-btn primary"
          onClick={onRun}
          disabled={isRunning}
        >
          <Play size={16} />
          <span>{isRunning ? 'SIMULATION RUNNING…' : 'Run Benchmark Experiment'}</span>
        </button>
      </div>

      {errorMessage && (
        <div className="diagnostic-banner error" style={{ marginBottom: 16 }}>
          <div>
            <strong>Optimization Blocked / Validation Error:</strong> {errorMessage}
          </div>
        </div>
      )}

      <div className="form-subbox" style={{ marginBottom: 16 }}>
        <div className="form-subbox-title"><Database size={14} /><span>Benchmark Dataset</span></div>
        <p role="note">
          The selected dataset, seed, and run count configure the seven-method dataset benchmark.
          The two-method scenario comparison uses the workload mode and VM inputs below; host sizing,
          duration, and headroom settings are shared. Results are separate and are not directly
          comparable unless their workload inputs match.
        </p>
        <label className="field-label">
          <span>Selected dataset</span>
          <select
            className="input-ctrl"
            value={datasetName}
            onChange={(event) => onDatasetChange(event.target.value as DatasetAvailability['name'])}
          >
            {datasets.map((dataset) => (
              <option
                key={dataset.name}
                value={dataset.name}
                disabled={!dataset.available || !dataset.supported}
              >
                {dataset.name} · {dataset.kind}
                {!dataset.available ? ' · unavailable' : !dataset.supported ? ' · unsupported' : ''}
              </option>
            ))}
          </select>
        </label>
        <p>{datasets.find((dataset) => dataset.name === datasetName)?.description}</p>
        <p>{datasets.find((dataset) => dataset.name === datasetName)?.preprocessing_status}</p>
        {datasets.find((dataset) => dataset.name === datasetName)?.missing_reason && (
          <p role="note">{datasets.find((dataset) => dataset.name === datasetName)?.missing_reason}</p>
        )}
        {datasets.filter((dataset) => dataset.available && !dataset.supported).map((dataset) => (
          <p role="note" key={dataset.name}>
            {dataset.name} is present but not benchmarkable: {dataset.missing_reason ?? dataset.preprocessing_status}
          </p>
        ))}
        <div className="fields-3col">
          <label className="field-label">
            <span>Independent runs</span>
            <input type="number" className="input-ctrl" min={1} max={20} value={runCount}
              onChange={(event) => onRunCountChange(Math.min(20, Math.max(1, Number(event.target.value) || 1)))} />
          </label>
          <label className="field-label">
            <span>Starting random seed</span>
            <input type="number" className="input-ctrl" min={0} value={randomSeed}
              onChange={(event) => onRandomSeedChange(Math.max(0, Number(event.target.value) || 0))} />
          </label>
        </div>
      </div>

      <div className="form-sections-grid">
        {/* A. Physical Infrastructure */}
        <div className="form-subbox">
          <div className="form-subbox-title">
            <Server size={14} />
            <span>1. Physical Infrastructure (SPECpower)</span>
          </div>

          <label className="field-label">
            <span>SPECpower Server Hardware Profile</span>
            <select
              className="input-ctrl"
              value={config.specpower_profile_id ?? ''}
              onChange={(e) => handleProfileSelect(e.target.value)}
            >
              {metadata.specpower_profiles.map((p) => (
                <option key={p.profile_id} value={p.profile_id}>
                  {p.vendor} — {p.system_name} ({p.total_cores}c | {p.active_idle_watts}W–{p.max_watts}W)
                </option>
              ))}
            </select>
          </label>

          <div className="fields-3col">
            <label className="field-label">
              <span>Servers (Cluster)</span>
              <input
                type="number"
                className="input-ctrl"
                min={1}
                max={100}
                value={config.num_servers}
                onChange={(e) =>
                  onChange({ ...config, num_servers: Math.max(1, Number(e.target.value) || 1) })
                }
              />
            </label>
            <label className="field-label">
              <span>Cores / Server</span>
              <input
                type="number"
                className="input-ctrl"
                min={1}
                max={512}
                value={config.cpu_cores_per_server}
                onChange={(e) =>
                  onChange({
                    ...config,
                    cpu_cores_per_server: Math.max(1, Number(e.target.value) || 1),
                  })
                }
              />
            </label>
            <label className="field-label">
              <span>RAM / Server (GB)</span>
              <input
                type="number"
                className="input-ctrl"
                min={4}
                max={8192}
                value={config.ram_gb_per_server}
                onChange={(e) =>
                  onChange({
                    ...config,
                    ram_gb_per_server: Math.max(4, Number(e.target.value) || 4),
                  })
                }
              />
            </label>
          </div>

          <div className="fields-2col">
            <label className="field-label">
              <span>Idle Power / Server (W)</span>
              <input
                type="number"
                className="input-ctrl"
                min={0}
                step="0.5"
                value={config.p_idle_watts ?? selectedProfile?.active_idle_watts ?? 55}
                onChange={(e) =>
                  onChange({ ...config, p_idle_watts: Math.max(0, Number(e.target.value) || 0) })
                }
              />
            </label>
            <label className="field-label">
              <span>Peak 100% Power / Server (W)</span>
              <input
                type="number"
                className="input-ctrl"
                min={1}
                step="1"
                value={config.p_max_watts ?? selectedProfile?.max_watts ?? 469}
                onChange={(e) =>
                  onChange({ ...config, p_max_watts: Math.max(1, Number(e.target.value) || 1) })
                }
              />
            </label>
          </div>

          <div style={{ fontSize: 11, color: '#737373' }}>
            Cluster Total: <strong>{config.num_servers * config.cpu_cores_per_server}</strong> physical cores &amp;{' '}
            <strong>{config.num_servers * config.ram_gb_per_server} GB</strong> RAM
          </div>
        </div>

        {/* C. Constraints & Horizon */}
        <div className="form-subbox">
          <div className="form-subbox-title">
            <ShieldCheck size={14} />
            <span>2. Optimization &amp; SLA Constraints</span>
          </div>

          <div className="fields-3col">
            <label className="field-label">
              <span>Max CPU Util (%)</span>
              <input
                type="number"
                className="input-ctrl"
                min={10}
                max={100}
                value={Math.round(config.max_cpu_utilization * 100)}
                onChange={(e) =>
                  onChange({
                    ...config,
                    max_cpu_utilization: Math.min(1, Math.max(0.1, (Number(e.target.value) || 85) / 100)),
                  })
                }
              />
            </label>
            <label className="field-label">
              <span>Max RAM Util (%)</span>
              <input
                type="number"
                className="input-ctrl"
                min={10}
                max={100}
                value={Math.round(config.max_memory_utilization * 100)}
                onChange={(e) =>
                  onChange({
                    ...config,
                    max_memory_utilization: Math.min(1, Math.max(0.1, (Number(e.target.value) || 90) / 100)),
                  })
                }
              />
            </label>
            <label className="field-label">
              <span>P90 Safety Buffer (%)</span>
              <input
                type="number"
                className="input-ctrl"
                min={0}
                max={50}
                value={config.p90_safety_margin_pct}
                onChange={(e) =>
                  onChange({
                    ...config,
                    p90_safety_margin_pct: Math.min(50, Math.max(0, Number(e.target.value) || 0)),
                  })
                }
              />
            </label>
          </div>

          <div className="fields-3col">
            <label className="field-label">
              <span>AI Horizon</span>
              <select
                className="input-ctrl"
                value={config.horizon_steps}
                onChange={(e) =>
                  onChange({ ...config, horizon_steps: Number(e.target.value) as 1 | 3 | 6 })
                }
              >
                <option value={1}>h=1 (5 min)</option>
                <option value={3}>h=3 (15 min)</option>
                <option value={6}>h=6 (30 min)</option>
              </select>
            </label>
            <label className="field-label">
              <span>Duration (Steps)</span>
              <input
                type="number"
                className="input-ctrl"
                min={1}
                max={48}
                value={config.simulation_steps}
                onChange={(e) =>
                  onChange({
                    ...config,
                    simulation_steps: Math.min(48, Math.max(1, Number(e.target.value) || 12)),
                  })
                }
              />
            </label>
            <label className="field-label">
              <span>Max Mig. / Step</span>
              <input
                type="number"
                className="input-ctrl"
                min={0}
                max={200}
                disabled={!config.allow_migration}
                value={config.max_migrations_per_step}
                onChange={(e) =>
                  onChange({
                    ...config,
                    max_migrations_per_step: Math.max(0, Number(e.target.value) || 0),
                  })
                }
              />
            </label>
          </div>

          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 16, paddingTop: 4 }}>
            <label style={{ display: 'inline-flex', alignItems: 'center', gap: 7, fontSize: 12, cursor: 'pointer' }}>
              <input
                type="checkbox"
                checked={config.allow_migration}
                onChange={(e) => onChange({ ...config, allow_migration: e.target.checked })}
              />
              <span>Allow simulated VM migration</span>
            </label>
            <label style={{ display: 'inline-flex', alignItems: 'center', gap: 7, fontSize: 12, cursor: 'pointer' }}>
              <input
                type="checkbox"
                checked={config.shutdown_empty_servers}
                onChange={(e) => onChange({ ...config, shutdown_empty_servers: e.target.checked })}
              />
              <span>Simulate unused-host power-down (0.0 W modeled)</span>
            </label>
          </div>
        </div>
      </div>

      {/* B. VM Workload Mode */}
      <div className="form-subbox" style={{ marginTop: 16 }}>
        <div className="panel-header-row" style={{ marginBottom: 4 }}>
          <div className="form-subbox-title">
            <Activity size={14} />
            <span>3. Incoming VM Workload Source</span>
          </div>

          <div className="toggle-pills">
            <button
              type="button"
              className={`toggle-pill-btn ${config.workload_mode === 'manual' ? 'active' : ''}`}
              onClick={() => onChange({ ...config, workload_mode: 'manual' })}
            >
              Manual VM Workload
            </button>
            <button
              type="button"
              className={`toggle-pill-btn ${config.workload_mode === 'azure_2019' ? 'active' : ''}`}
              onClick={() => onChange({ ...config, workload_mode: 'azure_2019' })}
            >
              Historical Azure 2019 Trace (AI ML)
            </button>
          </div>
        </div>

        {config.workload_mode === 'manual' ? (
          <>
            <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 10 }}>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
                <button
                  type="button"
                  className="action-btn"
                  onClick={() => onChange({ ...config, vms: buildPresetVMs('snapshot12') })}
                >
                  Preset: 12 VMs (Snapshot Only)
                </button>
                <button
                  type="button"
                  className="action-btn"
                  onClick={() => onChange({ ...config, vms: buildPresetVMs('history12') })}
                >
                  Preset: 12 VMs (10-Step History -&gt; AI ML)
                </button>
                <button
                  type="button"
                  className="action-btn"
                  onClick={() => onChange({ ...config, vms: buildPresetVMs('heavy20') })}
                >
                  Preset: 20 VMs (Batch AI ML)
                </button>
                <button type="button" className="action-btn" onClick={addVmRow}>
                  <Plus size={14} />
                  <span>Add VM</span>
                </button>
              </div>

              <div style={{ fontSize: 12, color: manualHasFullHistory ? '#16865b' : '#e9b949' }}>
                VMs: <strong>{config.vms.length}</strong> | vCPUs: <strong>{totalManualVcpu}</strong> | RAM: <strong>{totalManualRam} GB</strong> | Mode:{' '}
                <strong>
                  {manualHasFullHistory
                    ? `AI ML Ready (>=${metadata.model_status.min_history_readings_required} readings)`
                    : 'Deterministic (add >=7 comma-separated readings for XGBoost)'}
                </strong>
              </div>
            </div>

            <div className="vm-table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>VM ID</th>
                    <th>vCPU</th>
                    <th>RAM (GB)</th>
                    <th>Current CPU (%)</th>
                    <th>Historical CPU Series % (Optional, &gt;=7 steps triggers XGBoost)</th>
                    <th>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {config.vms.map((vm, idx) => (
                    <tr key={`${vm.vm_id}-${idx}`}>
                      <td>
                        <input
                          type="text"
                          className="input-ctrl"
                          style={{ minWidth: 110 }}
                          value={vm.vm_id}
                          onChange={(e) => updateVmRow(idx, { vm_id: e.target.value })}
                        />
                      </td>
                      <td>
                        <input
                          type="number"
                          className="input-ctrl"
                          style={{ width: 72 }}
                          min={1}
                          max={256}
                          value={vm.vcpu}
                          onChange={(e) => updateVmRow(idx, { vcpu: Math.max(1, Number(e.target.value) || 1) })}
                        />
                      </td>
                      <td>
                        <input
                          type="number"
                          className="input-ctrl"
                          style={{ width: 82 }}
                          min={1}
                          max={4096}
                          value={vm.ram_gb}
                          onChange={(e) => updateVmRow(idx, { ram_gb: Math.max(1, Number(e.target.value) || 1) })}
                        />
                      </td>
                      <td>
                        <input
                          type="number"
                          className="input-ctrl"
                          style={{ width: 82 }}
                          min={0}
                          max={100}
                          step="0.5"
                          value={vm.current_cpu_pct}
                          onChange={(e) =>
                            updateVmRow(idx, {
                              current_cpu_pct: Math.min(100, Math.max(0, Number(e.target.value) || 0)),
                            })
                          }
                        />
                      </td>
                      <td>
                        <input
                          type="text"
                          className="input-ctrl"
                          placeholder="e.g. 18, 20, 22, 24, 21, 25, 27"
                          defaultValue={vm.historical_cpu_pct.join(', ')}
                          key={`${vm.vm_id}-${vm.historical_cpu_pct.length}-${idx}`}
                          onBlur={(e) => handleHistoryTextChange(idx, e.target.value)}
                        />
                      </td>
                      <td>
                        <button
                          type="button"
                          className="action-btn"
                          onClick={() => removeVmRow(idx)}
                          disabled={config.vms.length <= 1}
                          title="Remove VM"
                        >
                          <Trash2 size={13} />
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
            <div className="fields-3col">
              <label className="field-label">
                <span>Azure 2019 Trace Partition (.csv.gz)</span>
                <select
                  className="input-ctrl"
                  value={config.azure_partition_file ?? ''}
                  onChange={(e) => onChange({ ...config, azure_partition_file: e.target.value })}
                >
                  {metadata.azure_2019_partitions.slice(0, 50).map((f) => (
                    <option key={f} value={f}>
                      {f}
                    </option>
                  ))}
                </select>
              </label>

              <label className="field-label">
                <span>Azure VMs to Stream (Chunked)</span>
                <input
                  type="number"
                  className="input-ctrl"
                  min={1}
                  max={60}
                  value={config.azure_vm_count}
                  onChange={(e) =>
                    onChange({
                      ...config,
                      azure_vm_count: Math.min(60, Math.max(1, Number(e.target.value) || 12)),
                    })
                  }
                />
              </label>

              <div className="field-label" style={{ justifyContent: 'flex-end' }}>
                <span>Bounded Trace Preview</span>
                <button
                  type="button"
                  className="action-btn"
                  onClick={handleAzurePreview}
                  disabled={previewLoading}
                >
                  <Database size={14} />
                  <span>{previewLoading ? 'Streaming...' : 'Preview Sampled Azure VMs'}</span>
                </button>
              </div>
            </div>

            {previewError && <div className="diagnostic-banner error">{previewError}</div>}

            {preview && (
              <div style={{ fontSize: 12, color: '#737373' }}>
                <div style={{ marginBottom: 6, color: '#4388dc' }}>
                  Loaded <strong>{preview.vm_count}</strong> Azure 2019 VMs from <code>{preview.partition_file}</code> ({preview.min_steps_observed}–{preview.max_steps_observed} readings each; VM sizing via {preview.shape_source}).
                </div>
                <div className="vm-chip-wrap">
                  {preview.vms.map((v) => (
                    <span key={v.raw_vm_id} className="vm-chip">
                      {v.vm_id}: {v.vcpu}c/{v.ram_gb}GB | avg {v.mean_cpu_pct}%
                    </span>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </section>
  );
};
