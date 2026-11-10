import React, { useEffect, useState } from 'react';
import { AlertCircle, RefreshCw } from 'lucide-react';
import { DatasetsView } from './components/DatasetsView';
import { EnergyView } from './components/EnergyView';
import { ForecastingView } from './components/ForecastingView';
import { Header, TabId } from './components/Header';
import { OptimizationView } from './components/OptimizationView';
import { SimulationView } from './components/SimulationView';
import { SummaryView } from './components/SummaryView';
import { api } from './services/api';
import {
  DashboardSummaryResponse,
  DatasetMetadataResponse,
  EnergyProfileResponse,
  ForecastingResponse,
  OptimizationResponse,
  SimulationStateResponse,
} from './types/dashboard';

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<TabId>('overview');
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const [summary, setSummary] = useState<DashboardSummaryResponse | null>(null);
  const [forecasting, setForecasting] = useState<ForecastingResponse | null>(null);
  const [energy, setEnergy] = useState<EnergyProfileResponse | null>(null);
  const [optimization, setOptimization] = useState<OptimizationResponse | null>(null);
  const [simulation, setSimulation] = useState<SimulationStateResponse | null>(null);
  const [datasets, setDatasets] = useState<DatasetMetadataResponse | null>(null);

  const loadData = async () => {
    setLoading(true);
    setError(null);
    try {
      const [sum, fore, en, opt, sim, dat] = await Promise.all([
        api.getSummary(),
        api.getForecasting(),
        api.getEnergy(),
        api.getOptimization(),
        api.getSimulation(),
        api.getDatasets(),
      ]);
      setSummary(sum);
      setForecasting(fore);
      setEnergy(en);
      setOptimization(opt);
      setSimulation(sim);
      setDatasets(dat);
    } catch (err: any) {
      console.error('Failed to load dashboard data:', err);
      setError(err?.message || 'Failed to connect to backend server. Make sure FastAPI is running on port 8000.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
  }, []);

  return (
    <div className="app-container">
      <Header
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        disclaimer={summary?.disclaimer}
      />

      <main className="main-content">
        {loading && (
          <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', minHeight: '400px', gap: '16px' }}>
            <div style={{ animation: 'spin 1.5s linear infinite', color: '#10b981' }}>
              <RefreshCw size={36} />
            </div>
            <div style={{ color: '#94a3b8', fontSize: '0.95rem', fontWeight: 500 }}>
              Connecting to FastAPI simulation endpoints and loading audited metrics...
            </div>
          </div>
        )}

        {error && !loading && (
          <div className="card" style={{ maxWidth: '600px', margin: '40px auto', borderLeft: '4px solid #ef4444', textAlign: 'center' }}>
            <AlertCircle size={36} color="#ef4444" style={{ margin: '0 auto 12px' }} />
            <h3 style={{ color: '#fff', fontSize: '1.1rem', marginBottom: '8px' }}>Unable to Reach Backend API</h3>
            <p style={{ color: '#94a3b8', fontSize: '0.85rem', marginBottom: '16px' }}>{error}</p>
            <button
              onClick={loadData}
              className="badge badge-blue"
              style={{ padding: '8px 16px', cursor: 'pointer', fontSize: '0.85rem', border: 'none' }}
            >
              <RefreshCw size={14} /> Retry Connection
            </button>
          </div>
        )}

        {!loading && !error && (
          <>
            {activeTab === 'overview' && <SummaryView summary={summary} onNavigateTab={setActiveTab} />}
            {activeTab === 'forecasting' && <ForecastingView forecasting={forecasting} />}
            {activeTab === 'energy' && <EnergyView energy={energy} />}
            {activeTab === 'optimization' && <OptimizationView optimization={optimization} />}
            {activeTab === 'simulation' && <SimulationView simulation={simulation} />}
            {activeTab === 'datasets' && <DatasetsView datasets={datasets} />}
          </>
        )}
      </main>
    </div>
  );
};
