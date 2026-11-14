import React, { useState, useEffect } from 'react';
import {
  Upload, Eye, Activity, BrainCircuit, Ruler, FileText,
  Database, Award, GitBranch, Cpu, Box, HardDrive, Shield,
  Settings, Server, Key, RefreshCw, Check, X,
  LucideIcon
} from 'lucide-react';

import { IntakePanel } from './panels/IntakePanel';
import { CTViewerPanel } from './panels/CTViewerPanel';
import { WorkstationPanel } from './panels/WorkstationPanel';
import { AIAnalysisPanel } from './panels/AIAnalysisPanel';
import { MorphometryPanel } from './panels/MorphometryPanel';
import { VerdictPanel } from './panels/VerdictPanel';
import { CaseLogPanel } from './panels/CaseLogPanel';
import { BenchmarkPanel } from './panels/BenchmarkPanel';
import { ExperimentsPanel } from './panels/ExperimentsPanel';
import { TrainingPanel } from './panels/TrainingPanel';
import { RegistryPanel } from './panels/RegistryPanel';
import {
  API_BASE,
  getApiBase,
  getStoredBackendUrl,
  setStoredBackendUrl,
  getStoredApiKey,
  setStoredApiKey,
  getApiHeaders
} from './services/api';

export type PanelId =
  | 'intake'
  | 'viewer'
  | 'workstation'
  | 'verdict'
  | 'morphometry'
  | 'ai-analysis'
  | 'caselog'
  | 'benchmark'
  | 'experiments'
  | 'training'
  | 'registry';

interface NavItem {
  id: PanelId;
  label: string;
  category: 'clinical' | 'research';
  icon: LucideIcon;
}

const NAV_ITEMS: NavItem[] = [
  // Clinical operations
  { id: 'viewer',       label: 'Diagnostic workstation',  category: 'clinical', icon: Eye },
  { id: 'workstation',  label: 'Case archive',            category: 'clinical', icon: Activity },
  { id: 'intake',       label: 'DICOM intake & QC',       category: 'clinical', icon: Upload },
  { id: 'verdict',      label: 'Radiology report',        category: 'clinical', icon: FileText },
  { id: 'morphometry',  label: '3D morphometry',          category: 'clinical', icon: Ruler },
  { id: 'ai-analysis',  label: 'Model inference',         category: 'clinical', icon: BrainCircuit },
  { id: 'caselog',      label: 'Case audit log',          category: 'clinical', icon: Database },

  // Model & research evaluation
  { id: 'benchmark',    label: 'Benchmark cohort',        category: 'research', icon: Award },
  { id: 'experiments',  label: 'Experiment runs',         category: 'research', icon: GitBranch },
  { id: 'training',     label: 'Training & loss',         category: 'research', icon: Cpu },
  { id: 'registry',     label: 'Model registry',          category: 'research', icon: Box },
];

export const App: React.FC = () => {
  const [activePanel, setActivePanel] = useState<PanelId>('viewer');
  const [currentStudyId, setCurrentStudyId] = useState<string>('');
  const [currentNoduleId, setCurrentNoduleId] = useState<string>('Not available');
  const [patientId, setPatientId] = useState<string>('Not available');
  const [studyDate, setStudyDate] = useState<string>('Not available');
  const [isSyntheticStudy, setIsSyntheticStudy] = useState<boolean>(false);
  const [backendReady, setBackendReady] = useState<boolean | null>(null);
  const [backendStatusText, setBackendStatusText] = useState<string>('Connecting…');
  const [showSettings, setShowSettings] = useState<boolean>(false);
  const [customUrlInput, setCustomUrlInput] = useState<string>(getStoredBackendUrl());
  const [apiKeyInput, setApiKeyInput] = useState<string>(getStoredApiKey());
  const [activeEndpointDisplay, setActiveEndpointDisplay] = useState<string>(getApiBase());
  const [modelVersion, setModelVersion] = useState<string>('Not available');

  const checkReady = async () => {
    try {
      const controller = new AbortController();
      const timeoutId = setTimeout(() => {
        try { controller.abort(); } catch {}
      }, 3000);
      const base = getApiBase();
      const headers = getApiHeaders();
      const testUrl = base.endsWith('/api/v2') ? `${base}/health` : `${base}/api/v2/health`;
      const r = await fetch(testUrl, { headers, signal: controller.signal })
        .catch(() => fetch(`${base}/cases`, { headers, signal: controller.signal }));
      clearTimeout(timeoutId);
      if (r && r.ok) {
        setBackendReady(true);
        setBackendStatusText('Connected');
      } else if (r && r.status === 401) {
        setBackendReady(false);
        setBackendStatusText('Auth Failed (401)');
      } else {
        setBackendReady(false);
        setBackendStatusText('Unreachable');
      }
    } catch {
      setBackendReady(false);
      setBackendStatusText('Unreachable');
    }
  };

  const handleSaveSettings = () => {
    setStoredBackendUrl(customUrlInput);
    setStoredApiKey(apiKeyInput);
    setActiveEndpointDisplay(getApiBase());
    setShowSettings(false);
    setBackendReady(null);
    setBackendStatusText('Connecting…');
    checkReady();
    const base = getApiBase();
    fetch(`${base}/cases`, { headers: getApiHeaders() })
      .then(r => r.ok ? r.json() : { cases: [] })
      .then(d => {
        if (d && Array.isArray(d.cases) && d.cases.length > 0) {
          setCurrentStudyId(d.cases[0].study_id);
          setIsSyntheticStudy(!!d.cases[0].is_synthetic);
        }
      })
      .catch(() => {});
  };

  const handleResetSettings = () => {
    setStoredBackendUrl('');
    setStoredApiKey('');
    setCustomUrlInput('');
    setApiKeyInput('');
    setActiveEndpointDisplay(getApiBase());
    setShowSettings(false);
    setBackendReady(null);
    setBackendStatusText('Connecting…');
    checkReady();
  };

  // Poll backend health status
  useEffect(() => {
    let timerId: any = null;
    checkReady();
    timerId = setInterval(checkReady, 15000);

    const base = getApiBase();
    fetch(`${base}/cases`, { headers: getApiHeaders() })
      .then(r => r.ok ? r.json() : { cases: [] })
      .then(d => {
        if (d && Array.isArray(d.cases) && d.cases.length > 0) {
          setCurrentStudyId(d.cases[0].study_id);
          setIsSyntheticStudy(!!d.cases[0].is_synthetic);
        }
      })
      .catch(() => {});
    return () => {
      if (timerId) clearInterval(timerId);
    };
  }, []);

  const handleStudyLoaded = (studyId: string) => {
    setCurrentStudyId(studyId);
    setIsSyntheticStudy(true);
    setPatientId('Not available');
    setStudyDate('Not available');
    setActivePanel('viewer');
  };

  const handleInspectNodule = (noduleId: string) => {
    setCurrentNoduleId(noduleId);
    setActivePanel('verdict');
  };

  return (
    <div
      style={{
        display: 'flex',
        flexDirection: 'column',
        height: '100vh',
        width: '100vw',
        overflow: 'hidden',
        background: 'var(--bg-main)',
        color: 'var(--text-main)',
        fontSize: '13px',
      }}
    >
      {/* Top Bar: Case ID, Patient ID, Study Date, Modality */}
      <header
        style={{
          height: '42px',
          background: 'var(--bg-panel)',
          borderBottom: '1px solid var(--border)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          padding: '0 16px',
          flexShrink: 0,
          zIndex: 20,
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: '16px' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px', fontWeight: 600, letterSpacing: '0.02em' }}>
            <span style={{ color: 'var(--accent)', fontWeight: 700 }}>RESEARCH CT</span>
            <span style={{ color: 'var(--text-muted)' }}>/</span>
            <span>Thoracic CT Workstation</span>
          </div>

          <div style={{ height: '14px', width: '1px', background: 'var(--border)' }} />

          <div style={{ display: 'flex', alignItems: 'center', gap: '12px', fontSize: '12px' }}>
            <div>
              <span style={{ color: 'var(--text-muted)' }}>Patient ID: </span>
              <span style={{ fontFamily: 'var(--font-mono)', fontWeight: 600 }}>{patientId}</span>
            </div>
            <div>
              <span style={{ color: 'var(--text-muted)' }}>Study: </span>
              <span style={{ fontFamily: 'var(--font-mono)' }}>{currentStudyId}</span>
            </div>
            <div>
              <span style={{ color: 'var(--text-muted)' }}>Date: </span>
              <span className="tabular-nums">{studyDate}</span>
            </div>
            <div>
              <span style={{ color: 'var(--text-muted)' }}>Modality: </span>
              <span>Not available</span>
            </div>
          </div>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '10px', fontSize: '11px', position: 'relative' }}>
          <button
            onClick={() => setShowSettings(!showSettings)}
            title="Configure Backend URL & Access Token"
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '6px',
              padding: '4px 8px',
              borderRadius: 'var(--radius)',
              border: '1px solid var(--border)',
              background: 'var(--bg-panel)',
              color: 'var(--text-main)',
              cursor: 'pointer',
              fontSize: '11px'
            }}
          >
            <span
              style={{
                width: '7px',
                height: '7px',
                borderRadius: '50%',
                background: backendReady === true ? 'var(--status-success)' : backendReady === false ? 'var(--status-danger)' : 'var(--status-warning)',
              }}
            />
            <span style={{ fontWeight: 600 }}>
              Backend: {backendReady === true ? 'Connected' : backendReady === false ? 'Unreachable' : 'Connecting…'}
            </span>
            <span style={{ color: 'var(--text-muted)', fontFamily: 'var(--font-mono)', fontSize: '10px', maxWidth: '140px', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
              ({activeEndpointDisplay})
            </span>
            <Settings size={12} color="var(--text-muted)" />
          </button>

          {showSettings && (
            <div style={{
              position: 'absolute',
              top: '32px',
              right: 0,
              width: '330px',
              background: 'var(--bg-panel)',
              border: '1px solid var(--border)',
              borderRadius: 'var(--radius)',
              boxShadow: '0 8px 24px rgba(0,0,0,0.3)',
              padding: '14px',
              zIndex: 1000,
              display: 'flex',
              flexDirection: 'column',
              gap: '10px'
            }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span style={{ fontWeight: 600, fontSize: '12px' }}>Backend Connection Settings</span>
                <button onClick={() => setShowSettings(false)} style={{ background: 'none', border: 'none', cursor: 'pointer', color: 'var(--text-muted)' }}>
                  <X size={14} />
                </button>
              </div>

              <div>
                <label style={{ fontSize: '10px', color: 'var(--text-muted)', display: 'block', marginBottom: '3px' }}>
                  Backend API URL (Precedence: localStorage &gt; VITE_API_BASE_URL &gt; /api/v2)
                </label>
                <input
                  type="text"
                  value={customUrlInput}
                  onChange={(e) => setCustomUrlInput(e.target.value)}
                  placeholder="https://api.yourdomain.com (or relative /api/v2)"
                  style={{
                    width: '100%',
                    padding: '6px 8px',
                    borderRadius: 'var(--radius)',
                    border: '1px solid var(--border)',
                    background: 'var(--bg-main)',
                    color: 'var(--text-main)',
                    fontSize: '11px',
                    fontFamily: 'var(--font-mono)'
                  }}
                />
              </div>

              <div>
                <label style={{ fontSize: '10px', color: 'var(--text-muted)', display: 'block', marginBottom: '3px' }}>
                  API Access Token / X-API-Key (Optional)
                </label>
                <input
                  type="password"
                  value={apiKeyInput}
                  onChange={(e) => setApiKeyInput(e.target.value)}
                  placeholder="Leave empty if auth is disabled"
                  style={{
                    width: '100%',
                    padding: '6px 8px',
                    borderRadius: 'var(--radius)',
                    border: '1px solid var(--border)',
                    background: 'var(--bg-main)',
                    color: 'var(--text-main)',
                    fontSize: '11px',
                    fontFamily: 'var(--font-mono)'
                  }}
                />
              </div>

              <div style={{ display: 'flex', justifyContent: 'space-between', gap: '8px', marginTop: '4px' }}>
                <button
                  onClick={handleResetSettings}
                  style={{
                    padding: '5px 10px',
                    borderRadius: 'var(--radius)',
                    border: '1px solid var(--border)',
                    background: 'transparent',
                    color: 'var(--text-muted)',
                    fontSize: '11px',
                    cursor: 'pointer'
                  }}
                >
                  Reset Default
                </button>
                <button
                  onClick={handleSaveSettings}
                  style={{
                    padding: '5px 12px',
                    borderRadius: 'var(--radius)',
                    border: 'none',
                    background: 'var(--accent)',
                    color: '#ffffff',
                    fontSize: '11px',
                    fontWeight: 600,
                    cursor: 'pointer'
                  }}
                >
                  Save &amp; Connect
                </button>
              </div>
            </div>
          )}
        </div>
      </header>

      {/* Main Body: Left Vertical Navigation + Workspace Viewport */}
      <div style={{ display: 'flex', flex: 1, overflow: 'hidden' }}>
        {/* Left Vertical Navigation */}
        <nav
          style={{
            width: '210px',
            background: 'var(--bg-panel)',
            borderRight: '1px solid var(--border)',
            display: 'flex',
            flexDirection: 'column',
            justifyContent: 'space-between',
            padding: '10px 8px',
            overflowY: 'auto',
            flexShrink: 0,
          }}
        >
          <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
            {/* Clinical Section */}
            <div>
              <div style={{ fontSize: '10px', fontWeight: 600, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em', padding: '0 8px', marginBottom: '6px' }}>
                Clinical Diagnostics
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: '2px' }}>
                {NAV_ITEMS.filter(item => item.category === 'clinical').map(item => {
                  const Icon = item.icon;
                  const isActive = activePanel === item.id;
                  return (
                    <button
                      key={item.id}
                      onClick={() => setActivePanel(item.id)}
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        gap: '8px',
                        padding: '7px 10px',
                        borderRadius: 'var(--radius)',
                        border: 'none',
                        background: isActive ? 'var(--bg-main)' : 'transparent',
                        color: isActive ? 'var(--accent)' : 'var(--text-muted)',
                        fontSize: '12px',
                        fontWeight: isActive ? 600 : 400,
                        cursor: 'pointer',
                        textAlign: 'left',
                        outline: 'none',
                        boxShadow: isActive ? 'inset 2px 0 0 var(--accent)' : 'none',
                      }}
                    >
                      <Icon size={14} color={isActive ? 'var(--accent)' : 'var(--text-muted)'} />
                      <span>{item.label}</span>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Research & Evaluation Section */}
            <div>
              <div style={{ fontSize: '10px', fontWeight: 600, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em', padding: '0 8px', marginBottom: '6px' }}>
                Research &amp; Benchmark
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: '2px' }}>
                {NAV_ITEMS.filter(item => item.category === 'research').map(item => {
                  const Icon = item.icon;
                  const isActive = activePanel === item.id;
                  return (
                    <button
                      key={item.id}
                      onClick={() => setActivePanel(item.id)}
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        gap: '8px',
                        padding: '7px 10px',
                        borderRadius: 'var(--radius)',
                        border: 'none',
                        background: isActive ? 'var(--bg-main)' : 'transparent',
                        color: isActive ? 'var(--accent)' : 'var(--text-muted)',
                        fontSize: '12px',
                        fontWeight: isActive ? 600 : 400,
                        cursor: 'pointer',
                        textAlign: 'left',
                        outline: 'none',
                        boxShadow: isActive ? 'inset 2px 0 0 var(--accent)' : 'none',
                      }}
                    >
                      <Icon size={14} color={isActive ? 'var(--accent)' : 'var(--text-muted)'} />
                      <span>{item.label}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          {/* Quick Target Indicator */}
          <div
            style={{
              padding: '8px 10px',
              background: 'var(--bg-main)',
              border: '1px solid var(--border)',
              borderRadius: 'var(--radius)',
              fontSize: '11px',
            }}
          >
            <div style={{ color: 'var(--text-muted)' }}>Target Candidate</div>
            <div style={{ fontFamily: 'var(--font-mono)', fontWeight: 600, color: 'var(--text-main)', marginTop: '2px' }}>
              {currentNoduleId}
            </div>
          </div>
        </nav>

        {/* Primary Workspace Scroll Area */}
        <main
          style={{
            flex: 1,
            overflowY: activePanel === 'viewer' ? 'hidden' : 'auto',
            padding: activePanel === 'viewer' ? 0 : '16px 20px',
            background: 'var(--bg-main)',
          }}
        >
          {activePanel === 'viewer' && (
            <CTViewerPanel
              studyId={currentStudyId}
              onInspectNodule={handleInspectNodule}
              onSelectStudy={(id) => setCurrentStudyId(id)}
            />
          )}
          {activePanel === 'workstation' && <WorkstationPanel onSelectStudy={handleStudyLoaded} />}
          {activePanel === 'intake' && <IntakePanel onStudyLoaded={handleStudyLoaded} />}
          {activePanel === 'verdict' && <VerdictPanel noduleId={currentNoduleId} studyId={currentStudyId} />}
          {activePanel === 'morphometry' && <MorphometryPanel noduleId={currentNoduleId} studyId={currentStudyId} />}
          {activePanel === 'ai-analysis' && (
            <AIAnalysisPanel
              studyId={currentStudyId}
              noduleId={currentNoduleId}
            />
          )}
          {activePanel === 'caselog' && (
            <CaseLogPanel
              onSelectCase={(caseId) => {
                setCurrentStudyId(caseId);
                setIsSyntheticStudy(true);
                setPatientId('Not available');
                setStudyDate('Not available');
                setActivePanel('viewer');
              }}
            />
          )}
          {activePanel === 'benchmark' && <BenchmarkPanel />}
          {activePanel === 'experiments' && <ExperimentsPanel />}
          {activePanel === 'training' && <TrainingPanel />}
          {activePanel === 'registry' && <RegistryPanel />}
        </main>
      </div>

      {/* Bottom Status Bar */}
      <footer
        style={{
          height: '26px',
          background: 'var(--bg-panel)',
          borderTop: '1px solid var(--border)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          padding: '0 16px',
          fontSize: '11px',
          color: 'var(--text-muted)',
          flexShrink: 0,
          zIndex: 20,
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: '14px' }}>
          <span>
            Model Pipeline: <strong style={{ color: 'var(--text-main)' }}>{modelVersion}</strong>
          </span>
          <span style={{ color: 'var(--border)' }}>|</span>
          <span>
            DICOM Standard: <strong style={{ color: 'var(--text-main)' }}>Part 10 (PS 3.10)</strong>
          </span>
          <span style={{ color: 'var(--border)' }}>|</span>
          <span>
            Radiomics: <strong style={{ color: 'var(--text-main)' }}>Not available</strong>
          </span>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <span style={{ color: 'var(--status-warning)' }}>
            Research use only, not for clinical decisions
          </span>
        </div>
      </footer>
    </div>
  );
};

export default App;
