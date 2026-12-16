import { lazy, Suspense, useCallback, useEffect, useState } from 'react';
import { Activity, AlertTriangle, ChevronRight, Loader2 } from 'lucide-react';
import { Sidebar, DashboardPage } from './components/Sidebar';
import { phase2Api } from './services/api';
import { Phase2Status } from './types/phase2';
import { ConsolidationComparisonResponse } from './types/comparison';

type BackendConnectionState = 'loading' | 'ready' | 'unavailable' | 'error';

const Phase1Workspace = lazy(() =>
  import('./components/Phase1Workspace').then((module) => ({ default: module.Phase1Workspace })),
);
const ComparisonSupportView = lazy(() =>
  import('./components/ComparisonSupportView').then((module) => ({ default: module.ComparisonSupportView })),
);

const PAGE_TITLES: Record<DashboardPage, { title: string; subtitle: string }> = {
  overview: { title: 'Dashboard', subtitle: 'A transparent view of the latest simulation results.' },
  comparison: { title: 'Simulation Setup', subtitle: 'Enter one workload and host configuration for both implementations.' },
  forecast: { title: 'Workload Forecast', subtitle: 'Forecast results from the latest comparison, when available.' },
  energy: { title: 'Energy Analytics', subtitle: 'Side-by-side modeled energy and signed differences.' },
  anomaly: { title: 'Anomaly Detection', subtitle: 'Anomaly analysis is not fabricated when no result is available.' },
  optimization: { title: 'Server Optimization', subtitle: 'Proposed-method results from the latest comparison.' },
  migration: { title: 'Migration & SLA', subtitle: 'Migration and overload metrics from the latest comparison.' },
  history: { title: 'Experiment History', subtitle: 'Read-only research archive and benchmark reference.' },
  system: { title: 'System Information', subtitle: 'Backend readiness and scientific provenance.' },
};

export function App() {
  const [activePage, setActivePage] = useState<DashboardPage>('overview');
  const [sidebarCompact, setSidebarCompact] = useState(false);
  const [backendStatus, setBackendStatus] = useState<Phase2Status | null>(null);
  const [backendConnectionState, setBackendConnectionState] =
    useState<BackendConnectionState>('loading');
  const [backendStatusError, setBackendStatusError] = useState<string | null>(null);
  const [latestComparison, setLatestComparison] = useState<ConsolidationComparisonResponse | null>(null);
  const [comparisonWorkspaceLoaded, setComparisonWorkspaceLoaded] = useState(false);
  const pageMeta = PAGE_TITLES[activePage];
  const handleComparisonChange = useCallback((comparison: ConsolidationComparisonResponse | null) => {
    setLatestComparison(comparison);
  }, []);
  const openComparison = () => {
    setComparisonWorkspaceLoaded(true);
    setActivePage('comparison');
  };
  const handleNavigation = (page: DashboardPage) => {
    if (page === 'comparison') setComparisonWorkspaceLoaded(true);
    setActivePage(page);
  };

  useEffect(() => {
    let mounted = true;
    phase2Api
      .getStatus()
      .then((status) => {
        if (!mounted) return;
        setBackendStatus(status);
        setBackendConnectionState(status.status === 'ready' ? 'ready' : 'unavailable');
      })
      .catch((error: unknown) => {
        if (!mounted) return;
        setBackendStatusError(error instanceof Error ? error.message : 'Backend status request failed');
        setBackendConnectionState('error');
      });
    return () => {
      mounted = false;
    };
  }, []);

  return (
    <div className={`app-shell ${sidebarCompact ? 'sidebar-compact' : ''}`}>
      <Sidebar
        active={activePage}
        onChange={handleNavigation}
        compact={sidebarCompact}
        onToggle={() => setSidebarCompact((value) => !value)}
      />
      <main className="app-main">
        <header className="workspace-header">
            <div>
              <div className="workspace-breadcrumb">
                <span>AI-Based Energy-Efficient Data Center Management</span>
                <ChevronRight size={13} />
                <span>{pageMeta.title}</span>
              </div>
              <h1>{pageMeta.title}</h1>
              <p>{pageMeta.subtitle}</p>
            </div>
            <div className={`workspace-live ${backendConnectionState}`} role="status" aria-live="polite">
              {backendConnectionState === 'loading' ? (
                <Loader2 size={14} className="spin" />
              ) : backendConnectionState === 'ready' ? (
                <Activity size={14} />
              ) : (
                <AlertTriangle size={14} />
              )}
              <span>
                {backendConnectionState === 'loading' && 'Checking backend…'}
                {backendConnectionState === 'ready' && 'Backend ready'}
                {backendConnectionState === 'unavailable' && 'Backend reachable; models unavailable'}
                {backendConnectionState === 'error' && 'Backend connection error'}
              </span>
            </div>
        </header>
        <Suspense fallback={<div className="phase2-loading">Loading dashboard workspace…</div>}>
          {comparisonWorkspaceLoaded && (
            <div className="comparison-workspace-slot" hidden={activePage !== 'comparison'}>
              <Phase1Workspace onComparisonChange={handleComparisonChange} />
            </div>
          )}
          {activePage !== 'comparison' && (
            <ComparisonSupportView
              page={activePage}
              comparison={latestComparison}
              status={backendStatus}
              statusLoading={backendConnectionState === 'loading'}
              statusError={backendStatusError}
              onRunComparison={openComparison}
            />
          )}
        </Suspense>
      </main>
    </div>
  );
}

export default App;
