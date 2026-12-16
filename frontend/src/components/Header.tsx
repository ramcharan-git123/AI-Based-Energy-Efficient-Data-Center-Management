import React from 'react';
import { Archive, CheckCircle2, Cpu, Loader2 } from 'lucide-react';

interface HeaderProps {
  hasResult: boolean;
  isRunning: boolean;
  onOpenArchive: () => void;
}

export const Header: React.FC<HeaderProps> = ({
  hasResult,
  isRunning,
  onOpenArchive,
}) => (
  <header className="comparison-page-header">
    <div className="comparison-page-brand">
      <span className="comparison-brand-icon"><Cpu size={21} /></span>
      <div>
        <h2>Data Center Simulation</h2>
        <p>One workload · Existing Implementation and Proposed AI Implementation · simulation results only</p>
      </div>
    </div>
    <div className="comparison-header-actions">
      <span className={`comparison-run-indicator ${isRunning ? 'running' : hasResult ? 'complete' : ''}`} role="status">
        {isRunning ? <Loader2 className="spin" size={14} /> : hasResult ? <CheckCircle2 size={14} /> : <span className="status-dot" />}
        {isRunning ? 'Simulation running' : hasResult ? 'Latest simulation completed' : 'Ready to simulate'}
      </span>
      <button type="button" className="action-btn" onClick={onOpenArchive} title="Open read-only benchmark archives">
        <Archive size={15} /> Experiment archive
      </button>
    </div>
  </header>
);
