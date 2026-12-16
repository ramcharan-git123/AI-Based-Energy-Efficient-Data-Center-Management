import { useCallback, useEffect, useRef, useState } from 'react';
import { comparisonApi, consolidationApi, experimentApi } from '../services/api';
import {
  ConsolidationMetadataResponse,
  ConsolidationRunRequest,
} from '../types/consolidation';
import { ConsolidationComparisonResponse } from '../types/comparison';
import { Header } from './Header';
import { InputConsole } from './InputConsole';
import { ResearchArchiveModal } from './ResearchArchiveModal';
import { ComparisonResults } from './ComparisonResults';
import { toProductLanguage } from '../utils/productLanguage';
import type { DatasetAvailability, ExperimentResult, ExperimentRunRequest } from '../types/experiments';

const INITIAL_MANUAL_VMS = Array.from({ length: 12 }, (_, idx) => {
  const base = 18 + (idx % 4) * 5;
  const historicalCpuPct = Array.from({ length: 10 }, (__, step) =>
    Number((base + Math.sin(step * 0.7 + idx) * 4.5).toFixed(1)),
  );
  return {
    vm_id: `vm-app-${String(idx + 1).padStart(2, '0')}`,
    vcpu: idx % 3 === 0 ? 16 : 8,
    ram_gb: idx % 3 === 0 ? 48 : 32,
    current_cpu_pct: historicalCpuPct[historicalCpuPct.length - 1],
    current_mem_pct: 55,
    historical_cpu_pct: historicalCpuPct,
  };
});

interface Phase1WorkspaceProps {
  onComparisonChange: (comparison: ConsolidationComparisonResponse | null) => void;
  onExperimentChange: (experiment: ExperimentResult | null) => void;
}

export const Phase1Workspace: React.FC<Phase1WorkspaceProps> = ({
  onComparisonChange,
  onExperimentChange,
}) => {
  const [metadata, setMetadata] = useState<ConsolidationMetadataResponse | null>(null);
  const [config, setConfig] = useState<ConsolidationRunRequest | null>(null);
  const [comparison, setComparison] = useState<ConsolidationComparisonResponse | null>(null);
  const [initError, setInitError] = useState<string | null>(null);
  const [runError, setRunError] = useState<string | null>(null);
  const [isRunning, setIsRunning] = useState(false);
  const [archiveOpen, setArchiveOpen] = useState(false);
  const [datasets, setDatasets] = useState<DatasetAvailability[]>([]);
  const [datasetName, setDatasetName] = useState<DatasetAvailability['name']>('synthetic');
  const [runCount, setRunCount] = useState(5);
  const [randomSeed, setRandomSeed] = useState(42);
  const activeRunId = useRef(0);

  const executeComparison = useCallback(async (scenario: ConsolidationRunRequest) => {
    const runId = ++activeRunId.current;
    setIsRunning(true);
    setRunError(null);
    setComparison(null);
    onComparisonChange(null);
    try {
      const selectedDataset = datasets.find((dataset) => dataset.name === datasetName);
      if (!selectedDataset?.available || !selectedDataset.supported) {
        throw new Error(
          selectedDataset?.missing_reason
          ?? `Selected benchmark dataset '${datasetName}' is unavailable or unsupported.`,
        );
      }
      const benchmarkPayload: ExperimentRunRequest = {
        dataset_name: datasetName,
        dataset_version: datasetName === 'azure_2019_processed'
          ? 'azure-2019-3part-v1'
          : datasetName === 'azure_2019_expanded_cohort_a'
            ? 'azure-2019-10part-cohort-a-v1'
            : datasetName === 'azure_2019_expanded_cohort_b'
              ? 'azure-2019-10part-cohort-b-v1'
          : datasetName === 'azure_2020_available'
            ? 'packing_trace_zone_a_v1'
            : datasetName === 'google_borg'
              ? 'unavailable'
              : 'manual-snapshot-v1',
        cluster_size: scenario.num_servers,
        vm_count: datasetName === 'synthetic' ? scenario.vms.length : scenario.azure_vm_count,
        simulation_steps: scenario.simulation_steps,
        random_seed: randomSeed,
        time_step_seconds: scenario.time_step_seconds,
        host_cpu_capacity: scenario.cpu_cores_per_server,
        host_memory_capacity: scenario.ram_gb_per_server,
        sla_target_headroom: 1.0 - (scenario.p90_safety_margin_pct / 100.0),
        workload_regime: 'nominal',
        algorithms: [
          'StaticAllocation',
          'First Fit Decreasing (FFD)',
          'Best Fit Decreasing (BFD)',
          'Threshold-Based Consolidation',
          'Predictive Energy-Aware (Original)',
          'Predictive Energy-Aware (Proposed)',
          'Predictive Energy-Aware (Legacy)',
        ],
        runs: runCount,
        manual_vms: datasetName === 'synthetic' ? scenario.vms : undefined,
      };
      const benchmarkRun = experimentApi.run(benchmarkPayload);
      const benchmarkPromise =
        benchmarkRun && typeof benchmarkRun.catch === 'function'
          ? benchmarkRun.catch((error: unknown) => {
              setRunError(error instanceof Error ? error.message : 'All-algorithm benchmark failed');
              return null;
            })
          : Promise.resolve(null);

      const [response, benchmark] = await Promise.all([
        comparisonApi.run({ scenario, phase2_method: 'proposed' }),
        benchmarkPromise,
      ]);
      if (runId !== activeRunId.current) return;
      setComparison(response);
      onComparisonChange(response);

      if (benchmark) {
        onExperimentChange(benchmark);
        if (benchmark.status !== 'completed') {
          setRunError(benchmark.limitations.join('; ') || 'Benchmark experiment did not complete.');
        }
      }
    } catch (error) {
      if (runId === activeRunId.current) {
        setRunError(error instanceof Error ? error.message : 'Comparison failed');
      }
    } finally {
      if (runId === activeRunId.current) setIsRunning(false);
    }
  }, [datasetName, datasets, onComparisonChange, onExperimentChange, randomSeed, runCount]);

  const invalidateComparison = () => {
    activeRunId.current += 1;
    setIsRunning(false);
    setComparison(null);
    onComparisonChange(null);
  };

  useEffect(() => {
    experimentApi.listDatasets()
      .then(({ datasets: available }) => {
        setDatasets(available);
        const firstAvailable =
          available.find((dataset) => dataset.name === 'synthetic' && dataset.available && dataset.supported)
          ?? available.find((dataset) => dataset.available && dataset.supported);
        if (firstAvailable) setDatasetName(firstAvailable.name);
      })
      .catch((error: unknown) => {
        setRunError(error instanceof Error ? error.message : 'Dataset inventory unavailable');
      });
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
      })
      .catch((error) => {
        setInitError(error instanceof Error ? error.message : 'Failed to connect to backend');
      });
  }, []);

  return (
    <div className="phase1-workspace">
      <Header
        hasResult={comparison !== null}
        isRunning={isRunning}
        onOpenArchive={() => setArchiveOpen(true)}
      />
      <main className="consolidation-main">
        <div className="phase1-example-notice" role="note">
          Example VM CPU histories are editable scenario inputs, not live cluster telemetry or measured infrastructure observations. No run starts until you choose Run Benchmark Experiment.
        </div>
        {initError && (
          <div className="diagnostic-banner error">
            <strong>Backend initialization error:</strong> {toProductLanguage(initError)}
          </div>
        )}
        {!metadata || !config ? (
          !initError && (
            <div className="panel-card phase1-loading">
              Loading SPECpower profiles, Azure trace index, and trained models...
            </div>
          )
        ) : (
          <>
            <InputConsole
              metadata={metadata}
              config={config}
              onChange={(next) => {
                setConfig(next);
                setRunError(null);
                invalidateComparison();
              }}
              onRun={() => executeComparison(config)}
              isRunning={isRunning}
              errorMessage={runError ? toProductLanguage(runError) : null}
              datasets={datasets}
              datasetName={datasetName}
              onDatasetChange={setDatasetName}
              runCount={runCount}
              randomSeed={randomSeed}
              onRunCountChange={setRunCount}
              onRandomSeedChange={setRandomSeed}
            />
            {comparison && <ComparisonResults comparison={comparison} />}
          </>
        )}
      </main>
      <ResearchArchiveModal open={archiveOpen} onClose={() => setArchiveOpen(false)} />
    </div>
  );
};