import React from 'react';
import { Archive, ArrowRight, CheckCircle2, Cpu } from 'lucide-react';

interface HeaderProps {
  hasResult: boolean;
  isRunning: boolean;
  aiModelUsed: boolean | null;
  onOpenArchive: () => void;
}

export const Header: React.FC<HeaderProps> = ({
  hasResult,
  isRunning,
  aiModelUsed,
  onOpenArchive,
}) => {
  const steps = [
    { label: '1. Input', done: true, active: !hasResult && !isRunning },
    {
      label: aiModelUsed === false ? '2. Deterministic Eval' : '2. AI Prediction',
      done: hasResult,
      active: isRunning,
    },
    { label: '3. Server Consolidation', done: hasResult, active: isRunning },
    { label: '4. Energy Calculation', done: hasResult, active: isRunning },
    { label: '5. Results & OFF Hosts', done: hasResult, active: false },
  ];

  return (
    <header
      style={{
        background: '#0f172a',
        borderBottom: '1px solid rgba(148, 163, 184, 0.18)',
      }}
    >
      <div
        style={{
          maxWidth: 1440,
          margin: '0 auto',
          padding: '14px 24px',
          display: 'flex',
          flexWrap: 'wrap',
          justifyContent: 'space-between',
          alignItems: 'center',
          gap: 12,
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
          <div
            style={{
              width: 40,
              height: 40,
              borderRadius: 10,
              background: 'linear-gradient(135deg, #0ea5e9, #10b981)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              color: '#04121d',
            }}
          >
            <Cpu size={22} />
          </div>
          <div>
            <h1 style={{ margin: 0, fontSize: 18, fontWeight: 800, color: '#f8fafc' }}>
              AI-Based Energy-Efficient Data Center Management
            </h1>
            <p style={{ margin: 0, fontSize: 12, color: '#94a3b8' }}>
              AI-Based Physical Server Consolidation &amp; Energy Optimization
            </p>
          </div>
        </div>

        <button
          type="button"
          className="action-btn"
          onClick={onOpenArchive}
          title="Inspect Phase 1 benchmark research reports"
        >
          <Archive size={14} />
          <span>Research Archives (Phase 1)</span>
        </button>
      </div>

      <div className="workflow-ribbon">
        <div
          style={{
            maxWidth: 1440,
            width: '100%',
            margin: '0 auto',
            display: 'flex',
            flexWrap: 'wrap',
            alignItems: 'center',
            gap: 8,
          }}
        >
          {steps.map((step, idx) => (
            <React.Fragment key={step.label}>
              <div
                className={`workflow-step ${step.active ? 'active' : step.done ? 'done' : ''}`}
              >
                {step.done && !step.active && <CheckCircle2 size={13} />}
                <span>{step.label}</span>
              </div>
              {idx < steps.length - 1 && (
                <ArrowRight size={13} style={{ color: '#475569' }} />
              )}
            </React.Fragment>
          ))}
        </div>
      </div>
    </header>
  );
};
