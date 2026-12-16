import React from 'react';
import {
  Activity,
  AlertTriangle,
  Archive,
  BarChart3,
  BrainCircuit,
  Database,
  Gauge,
  Layers3,
  Server,
  Settings,
  ShieldCheck,
  SlidersHorizontal,
} from 'lucide-react';

export type DashboardPage =
  | 'overview'
  | 'datasets'
  | 'comparison'
  | 'benchmark'
  | 'ai'
  | 'forecast'
  | 'energy'
  | 'anomaly'
  | 'optimization'
  | 'migration'
  | 'history'
  | 'research'
  | 'reports'
  | 'system';

interface SidebarProps {
  active: DashboardPage;
  onChange: (page: DashboardPage) => void;
  compact: boolean;
  onToggle: () => void;
}

const primaryItems: Array<{
  id: DashboardPage;
  label: string;
  icon: React.ElementType;
}> = [
  { id: 'overview', label: 'Overview Dashboard', icon: Gauge },
  { id: 'datasets', label: 'Dataset & Workload', icon: Database },
  { id: 'comparison', label: 'Simulation', icon: Layers3 },
  { id: 'benchmark', label: 'Benchmark Comparison', icon: BarChart3 },
  { id: 'ai', label: 'AI Insights', icon: BrainCircuit },
  { id: 'forecast', label: 'Workload Forecast', icon: Activity },
  { id: 'energy', label: 'Energy Analytics', icon: BarChart3 },
  { id: 'anomaly', label: 'Anomaly Detection', icon: AlertTriangle },
  { id: 'optimization', label: 'Server Optimization', icon: Server },
  { id: 'migration', label: 'Migration & SLA', icon: SlidersHorizontal },
  { id: 'history', label: 'Experiment History', icon: Database },
  { id: 'research', label: 'Research References', icon: Archive },
  { id: 'reports', label: 'Reports', icon: ShieldCheck },
  { id: 'system', label: 'System Information', icon: ShieldCheck },
];

export const Sidebar: React.FC<SidebarProps> = ({ active, onChange, compact, onToggle }) => (
  <aside className={`app-sidebar ${compact ? 'compact' : ''}`}>
    <div className="sidebar-brand">
      <div className="sidebar-brand-icon">
        <BrainCircuit size={21} />
      </div>
      {!compact && (
        <div>
          <div className="sidebar-brand-title">Data Center Management</div>
          <div className="sidebar-brand-subtitle">Energy Efficiency System</div>
        </div>
      )}
    </div>

    <nav className="sidebar-nav" aria-label="Dashboard navigation">
      {primaryItems.map((item) => {
        const Icon = item.icon;
        return (
          <button
            key={item.id}
            type="button"
            className={`sidebar-item ${active === item.id ? 'active' : ''}`}
            aria-label={
              item.id === 'comparison'
                ? 'Simulation Setup'
                : item.id === 'overview'
                  ? 'Dashboard'
                  : item.label
            }
            aria-current={active === item.id ? 'page' : undefined}
            onClick={() => onChange(item.id)}
            title={compact ? item.label : undefined}
          >
            <Icon size={18} />
            {!compact && <span>{item.label}</span>}
          </button>
        );
      })}
    </nav>

    <div className="sidebar-bottom">
      <button
        type="button"
        className="sidebar-item"
        onClick={onToggle}
        title={compact ? 'Expand sidebar' : 'Collapse sidebar'}
      >
        <Settings size={18} />
        {!compact && <span>Compact sidebar</span>}
      </button>
    </div>
  </aside>
);