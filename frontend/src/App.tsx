import { useCallback, useEffect, useState } from 'react';
import { Header } from './components/Header';
import { InputConsole } from './components/InputConsole';
import { ResultsPanel } from './components/ResultsPanel';
import { ResearchArchiveModal } from './components/ResearchArchiveModal';
import { consolidationApi } from './services/api';
import {
  ConsolidationMetadataResponse,
  ConsolidationRunRequest,
  ConsolidationRunResponse,
} from './types/consolidation';

const INITIAL_MANUAL_VMS = Array.from({ length: 12 }, (_, idx) => {
  const base = 18 + (idx % 4) * 5;
  const hist = Array.from({ length: 10 }, (__, step) =>
    Number((base + Math.sin(step * 0.7 + idx) * 4.5).toFixed(1)),
  );
  return {
    vm_id: `vm-app-${String(idx + 1).padStart(2, '0')}`,
    vcpu: idx % 3 === 0 ? 16 : 8,
    ram_gb: idx % 3 === 0 ? 48 : 32,
    current_cpu_pct: hist[hist.length - 1],
    current_mem_pct: 55,
    historical_cpu_pct: hist,
  };
});

export function App() {
  const [metadata, setMetadata] = useState<ConsolidationMetadataResponse | null>(null);
  const [config, setConfig] = useState<ConsolidationRunRequest | null>(null);
  const [result, setResult] = useState<ConsolidationRunResponse | null>(null);
  const [initError, setInitError] = useState<string | null>(null);
  const [runError, setRunError] = useState<string | null>(null);
  const [isRunning, setIsRunning] = useState(false);
  const [archiveOpen, setArchiveOpen] = useState(false);

  const executeConsolidation = useCallback(async (payload: ConsolidationRunRequest) => {
    setIsRunning(true);
    setRunError(null);
    try {
      const res = await consolidationApi.runConsolidation(payload);
      setResult(res);
    } catch (err) {
      setRunError(err instanceof Error ? err.message : 'Consolidation failed');
    } finally {
      setIsRunning(false);
    }
  }, []);

  useEffect(() => {
    consolidationApi
      .getMetadata()
      .then((meta) => {
        setMetadata(meta);
        const initialRequest: ConsolidationRunRequest = {
          num_servers: meta.defaults.num_servers,
          cpu_cores_per_server: meta.defaults.cpu_cores_per_server,
          ram_gb_per_server: meta.defaults.ram_gb_per_server,
          specpower_profile_id: meta.defaults.specpower_profile_id,
          p_idle_watts: meta.defaults.p_idle_watts,
          p_max_watts: meta.defaults.p_max_watts,
          workload_mode: 'manual',
          vms: INITIAL_MANUAL_VMS,
          azure_partition_file: meta.azure_2019_partitions[0] ?? null,
          azure_vm_count: 12,
          horizon_steps: meta.defaults.horizon_steps,
          simulation_steps: meta.defaults.simulation_steps,
          time_step_seconds: meta.defaults.time_step_seconds,
          max_cpu_utilization: meta.defaults.max_cpu_utilization,
          max_memory_utilization: meta.defaults.max_memory_utilization,
          p90_safety_margin_pct: meta.defaults.p90_safety_margin_pct,
          sla_max_violation_pct: meta.defaults.sla_max_violation_pct,
          allow_migration: meta.defaults.allow_migration,
          max_migrations_per_step: meta.defaults.max_migrations_per_step,
          shutdown_empty_servers: meta.defaults.shutdown_empty_servers,
        };
        setConfig(initialRequest);
        executeConsolidation(initialRequest);
      })
      .catch((err) => {
        setInitError(err instanceof Error ? err.message : 'Failed to connect to consolidation backend');
      });
  }, [executeConsolidation]);

  return (
    <div className="consolidation-shell">
      <Header
        hasResult={result !== null}
        isRunning={isRunning}
        aiModelUsed={result ? result.prediction.ai_model_used : null}
        onOpenArchive={() => setArchiveOpen(true)}
      />

      <main className="consolidation-main">
        {initError && (
          <div className="diagnostic-banner error">
            <strong>Backend Initialization Error:</strong> {initError}
          </div>
        )}

        {!metadata || !config ? (
          !initError && (
            <div className="panel-card" style={{ textAlign: 'center', padding: 40, color: '#94a3b8' }}>
              Loading SPECpower profiles, Azure trace index, and trained XGBoost models...
            </div>
          )
        ) : (
          <>
            <InputConsole
              metadata={metadata}
              config={config}
              onChange={setConfig}
              onRun={() => executeConsolidation(config)}
              isRunning={isRunning}
              errorMessage={runError}
            />

            {result && <ResultsPanel result={result} />}
          </>
        )}
      </main>

      <ResearchArchiveModal open={archiveOpen} onClose={() => setArchiveOpen(false)} />
    </div>
  );
}

export default App;
