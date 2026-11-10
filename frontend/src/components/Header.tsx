import React from 'react';
import {
  Activity,
  AlertTriangle,
  Cpu,
  Database,
  LayoutDashboard,
  Server,
  TrendingUp,
  Zap,
} from 'lucide-react';

export type TabId = 'overview' | 'forecasting' | 'energy' | 'optimization' | 'simulation' | 'datasets';

interface HeaderProps {
  activeTab: TabId;
  setActiveTab: (tab: TabId) => void;
  disclaimer?: string;
}

export const Header: React.FC<HeaderProps> = ({ activeTab, setActiveTab, disclaimer }) => {
  return (
    <header className="app-header">
      <div className="header-top">
        <div className="brand-section">
          <div className="brand-icon-wrapper">
            <Zap size={24} color="#ffffff" />
          </div>
          <div>
            <h1 className="brand-title">AI-Based Energy-Efficient Data Center Management</h1>
            <p className="brand-subtitle">
              Uncertainty-Aware, Anomaly-Informed Multi-Objective Optimization for Energy-Efficient Cloud Infrastructure
            </p>
          </div>
        </div>

        <div className="header-meta">
          <span className="badge badge-emerald">
            <Activity size={13} />
            Phase 1 Foundation
          </span>
          <span className="badge badge-blue">
            <Cpu size={13} />
            Scientific Audit Verified
          </span>
          <span className="badge badge-purple">
            <Server size={13} />
            20 Hosts / 50 VMs
          </span>
        </div>
      </div>

      <nav className="nav-tabs">
        <button
          className={`tab-btn ${activeTab === 'overview' ? 'active' : ''}`}
          onClick={() => setActiveTab('overview')}
        >
          <LayoutDashboard size={16} />
          Executive Overview
        </button>
        <button
          className={`tab-btn ${activeTab === 'forecasting' ? 'active' : ''}`}
          onClick={() => setActiveTab('forecasting')}
        >
          <TrendingUp size={16} />
          Workload Forecasting
        </button>
        <button
          className={`tab-btn ${activeTab === 'energy' ? 'active' : ''}`}
          onClick={() => setActiveTab('energy')}
        >
          <Zap size={16} />
          SPECpower Energy
        </button>
        <button
          className={`tab-btn ${activeTab === 'optimization' ? 'active' : ''}`}
          onClick={() => setActiveTab('optimization')}
        >
          <Cpu size={16} />
          Optimization Benchmarks
        </button>
        <button
          className={`tab-btn ${activeTab === 'simulation' ? 'active' : ''}`}
          onClick={() => setActiveTab('simulation')}
        >
          <Server size={16} />
          Virtual Data Center
        </button>
        <button
          className={`tab-btn ${activeTab === 'datasets' ? 'active' : ''}`}
          onClick={() => setActiveTab('datasets')}
        >
          <Database size={16} />
          Datasets & Integrity
        </button>
      </nav>

      {disclaimer && (
        <div className="disclaimer-banner" style={{ marginTop: '14px', marginBottom: 0 }}>
          <AlertTriangle size={16} color="#f59e0b" style={{ flexShrink: 0 }} />
          <span>{disclaimer}</span>
        </div>
      )}
    </header>
  );
};
