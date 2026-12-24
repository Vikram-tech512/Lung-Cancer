import React, { useState } from 'react';
import { BarChart3, Cpu, Database, FlaskConical } from 'lucide-react';
import { BenchmarkPanel } from './BenchmarkPanel';
import { ExperimentsPanel } from './ExperimentsPanel';
import { TrainingPanel } from './TrainingPanel';
import { RegistryPanel } from './RegistryPanel';

type ResearchTab = 'benchmark' | 'experiments' | 'training' | 'registry';

export const ResearchPanel: React.FC = () => {
  const [subTab, setSubTab] = useState<ResearchTab>('benchmark');

  const tabs: { id: ResearchTab; label: string; icon: React.FC<any> }[] = [
    { id: 'benchmark', label: 'Benchmark', icon: BarChart3 },
    { id: 'experiments', label: 'Experiments', icon: FlaskConical },
    { id: 'training', label: 'Training', icon: Cpu },
    { id: 'registry', label: 'Registry', icon: Database },
  ];

  return (
    <div style={{ maxWidth: '1440px', margin: '20px auto', padding: '0 24px', display: 'flex', flexDirection: 'column', gap: '16px' }}>
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '12px' }}>
        <div>
          <h2 style={{ margin: 0, fontSize: '20px' }}>Research & Model Operations</h2>
          <p style={{ margin: '4px 0 0 0', fontSize: '14px', color: 'var(--text-muted)' }}>
            Internal benchmarking, experiment logs, training runs, and model registry.
          </p>
        </div>

        <div className="pill-nav">
          {tabs.map((t) => {
            const Icon = t.icon;
            return (
              <button
                key={t.id}
                type="button"
                className={`pill-tab${subTab === t.id ? ' active' : ''}`}
                onClick={() => setSubTab(t.id)}
              >
                <Icon size={15} />
                {t.label}
              </button>
            );
          })}
        </div>
      </div>

      {subTab === 'benchmark' && <BenchmarkPanel />}
      {subTab === 'experiments' && <ExperimentsPanel />}
      {subTab === 'training' && <TrainingPanel />}
      {subTab === 'registry' && <RegistryPanel />}
    </div>
  );
};
