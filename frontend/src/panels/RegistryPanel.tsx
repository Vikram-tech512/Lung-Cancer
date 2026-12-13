import React, { useEffect, useState } from 'react';
import { Box, CheckCircle2, AlertCircle, HardDrive, Info } from 'lucide-react';
import { ModelRegistryItem } from '../types';
import { API_BASE } from '../services/api';

export const RegistryPanel: React.FC = () => {
  const [registry, setRegistry] = useState<Record<string, ModelRegistryItem[]>>({});
  const [registryError, setRegistryError] = useState<string | null>(null);

  useEffect(() => {
    fetch(`${API_BASE}/registry`)
      .then(res => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json();
      })
      .then(data => {
        setRegistry(data);
        setRegistryError(null);
      })
      .catch(() => {
        setRegistry({});
        setRegistryError('Backend registry unavailable — connect to /api/v2/registry to inspect trained checkpoints.');
      });
  }, []);

  return (
    <div style={{ padding: '24px', maxWidth: '1100px', margin: '0 auto' }}>
      <div style={{ marginBottom: '24px' }}>
        <h1 style={{ fontSize: '24px', fontWeight: '700', letterSpacing: '-0.02em', margin: 0, color: '#f8fafc' }}>
          09 · CENTRAL CLINICAL MODEL REGISTRY
        </h1>
        <p style={{ color: '#94a3b8', fontSize: '14px', marginTop: '6px' }}>
          Production artifacts, input tensor dimensions, operational stages, and validation lineage.
        </p>
        <p style={{ color: '#64748b', fontSize: '12px', marginTop: '4px' }}>
          Source: <code>backend/experiments/models_registry.json</code>
        </p>
      </div>

      {registryError && (
        <div className="glass-panel" style={{ padding: '16px', marginBottom: '20px', color: '#f87171', fontSize: '13px' }}>
          {registryError}
        </div>
      )}

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(340px, 1fr))', gap: '20px' }}>
        {Object.entries(registry).flatMap(([_, versions]) => versions).map((m, idx) => {
          const isStaging = m.stage === 'STAGING';
          const isProduction = m.stage === 'PRODUCTION';
          return (
            <div key={idx} className="glass-panel" style={{ padding: '20px', display: 'flex', flexDirection: 'column', justifyContent: 'space-between' }}>
              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '8px' }}>
                  <span style={{ fontSize: '16px', fontWeight: '700', color: '#f8fafc' }}>{m.model_name}</span>
                  <span style={{
                    fontSize: '10px',
                    fontWeight: '700',
                    padding: '2px 8px',
                    borderRadius: '4px',
                    backgroundColor: isProduction ? 'rgba(16, 185, 129, 0.2)' : (isStaging ? 'rgba(56, 189, 248, 0.2)' : 'rgba(148, 163, 184, 0.12)'),
                    color: isProduction ? '#34d399' : (isStaging ? '#38bdf8' : '#94a3b8'),
                    border: `1px solid ${isProduction ? 'rgba(16, 185, 129, 0.4)' : (isStaging ? 'rgba(56, 189, 248, 0.4)' : 'rgba(148, 163, 184, 0.2)')}`
                  }}>
                    {m.stage}
                  </span>
                </div>

                <div style={{ fontSize: '11px', color: '#64748b', fontFamily: 'JetBrains Mono, monospace', marginBottom: '12px' }}>
                  Version: {m.version} | Created: {m.created_at}
                </div>

                <div style={{ fontSize: '12px', color: '#cbd5e1', marginBottom: '14px', background: '#0b1120', padding: '10px', borderRadius: '6px', border: '1px solid #1e293b' }}>
                  <div style={{ color: '#64748b', fontSize: '10px', textTransform: 'uppercase', marginBottom: '2px' }}>Architecture</div>
                  {m.architecture}
                </div>

                <div style={{ fontSize: '12px', color: '#94a3b8', marginBottom: '12px' }}>
                  Input Tensor: <code style={{ color: '#38bdf8' }}>{m.input_dimension}</code>
                </div>

                <div style={{ fontSize: '12px', color: '#64748b', fontStyle: 'italic', marginBottom: '16px' }}>
                  "{m.notes}"
                </div>
              </div>

              <div style={{ borderTop: '1px solid #1e293b', paddingTop: '12px', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span style={{ fontSize: '11px', color: '#64748b' }}>Validation AUC</span>
                <span style={{ fontSize: '14px', fontWeight: '700', fontFamily: 'JetBrains Mono, monospace', color: m.metrics.auc_roc ? '#34d399' : '#64748b' }}>
                  {m.metrics.auc_roc ? m.metrics.auc_roc.toFixed(3) : 'NOT RUN'}
                </span>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
