import React, { useState, useEffect } from 'react';
import {
  Settings, X, Eye, Activity, FileText, Database,
  Award, GitBranch, Cpu, Box, Layers, LucideIcon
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

import { IntakeCard } from './components/IntakeCard';
import { CaseLogCard } from './components/CaseLogCard';
import { MultimodalViewerCard } from './components/MultimodalViewerCard';
import { FindingsListCard } from './components/FindingsListCard';
import { VerdictCard } from './components/VerdictCard';
import { MorphometryCard } from './components/MorphometryCard';

import {
  api,
  ApiTelemetrySnapshot,
  CandidateMorphometry,
  getApiBase,
  getStoredBackendUrl,
  setStoredBackendUrl,
  getStoredApiKey,
  setStoredApiKey,
  checkBackendHealth,
  fetchCasesList,
  StudyCandidate,
  subscribeApiTelemetry,
  ViewerOverlayTab,
} from './services/api';

export type PanelId =
  | 'overview'
  | 'viewer'
  | 'workstation'
  | 'intake'
  | 'verdict'
  | 'morphometry'
  | 'ai-analysis'
  | 'caselog'
  | 'benchmark'
  | 'experiments'
  | 'training'
  | 'registry';

const SECONDARY_VIEWS: Array<{ id: PanelId; label: string; icon: LucideIcon }> = [
  { id: 'overview', label: 'Reference Grid', icon: Layers },
  { id: 'viewer', label: 'Full Viewer', icon: Eye },
  { id: 'workstation', label: 'Worklist', icon: Activity },
  { id: 'verdict', label: 'Report Sign-off', icon: FileText },
  { id: 'caselog', label: 'Audit Table', icon: Database },
  { id: 'benchmark', label: 'Benchmark', icon: Award },
  { id: 'experiments', label: 'Experiments', icon: GitBranch },
  { id: 'training', label: 'Training', icon: Cpu },
  { id: 'registry', label: 'Registry', icon: Box },
];

export const App: React.FC = () => {
  const [activePanel, setActivePanel] = useState<PanelId>('overview');
  const [currentStudyId, setCurrentStudyId] = useState<string>('');
  const [currentNoduleId, setCurrentNoduleId] = useState<string>('');
  const [patientId, setPatientId] = useState<string>('Not available');
  const [studyDate, setStudyDate] = useState<string>('Not available');
  const [isDemoStudy, setIsDemoStudy] = useState<boolean>(false);
  const [backendReady, setBackendReady] = useState<boolean | null>(null);
  const [backendStatusText, setBackendStatusText] = useState<string>('Connecting…');
  const [showSettings, setShowSettings] = useState<boolean>(false);
  const [customUrlInput, setCustomUrlInput] = useState<string>(getStoredBackendUrl());
  const [apiKeyInput, setApiKeyInput] = useState<string>(getStoredApiKey());
  const [activeEndpointDisplay, setActiveEndpointDisplay] = useState<string>(getApiBase());
  const [caseRefreshKey, setCaseRefreshKey] = useState<number>(0);

  // Phase 2 Reference Grid State
  const [candidates, setCandidates] = useState<StudyCandidate[]>([]);
  const [candidatesLoading, setCandidatesLoading] = useState<boolean>(false);
  const [sliceCount, setSliceCount] = useState<number>(184);
  const [sliceThickness, setSliceThickness] = useState<number>(1.25);
  const [pixelSpacing, setPixelSpacing] = useState<[number, number]>([0.703, 0.703]);
  const [sliceIndex, setSliceIndex] = useState<number>(0);
  const [viewerTab, setViewerTab] = useState<ViewerOverlayTab>('SEGMENTATION');
  const [overlayOpacity, setOverlayOpacity] = useState<number>(65);
  const [viewerPlane, setViewerPlane] = useState<'AXIAL' | 'CORONAL' | 'SAGITTAL'>('AXIAL');
  const [liveMorphometry, setLiveMorphometry] = useState<CandidateMorphometry | null>(null);
  const [fullModeRunning, setFullModeRunning] = useState<boolean>(false);
  const [telemetry, setTelemetry] = useState<ApiTelemetrySnapshot>({ latencyMs: null, requestId: null });

  const loadStudyCandidates = React.useCallback(async (studyId: string) => {
    if (!studyId) {
      setCandidates([]);
      setCurrentNoduleId('');
      setLiveMorphometry(null);
      return;
    }
    setCandidatesLoading(true);
    try {
      const data = await api.getNodules(studyId);
      if (data.patient_id) setPatientId(String(data.patient_id));
      if (typeof data.slice_count === 'number' && data.slice_count > 0) setSliceCount(data.slice_count);
      if (typeof data.slice_thickness === 'number' && data.slice_thickness > 0) setSliceThickness(data.slice_thickness);
      if (Array.isArray(data.pixel_spacing) && data.pixel_spacing.length >= 2) {
        setPixelSpacing([Number(data.pixel_spacing[0]) || 0.703, Number(data.pixel_spacing[1]) || 0.703]);
      }
      setIsDemoStudy(Boolean((data as any).is_synthetic) || studyId.includes('DEMO'));

      const list: StudyCandidate[] = Array.isArray(data.nodules) ? data.nodules : [];
      setCandidates(list);
      if (list.length > 0) {
        const chosen = list.find((c) => c.nodule_id === currentNoduleId) || list[0];
        setCurrentNoduleId(chosen.nodule_id);
        if (Array.isArray(chosen.center_zyx) && chosen.center_zyx.length >= 3) {
          setSliceIndex(Math.max(0, Math.round(chosen.center_zyx[0])));
        }
      } else {
        setCurrentNoduleId('');
        setSliceIndex(Math.floor((data.slice_count || 1) / 2));
      }
    } catch {
      setCandidates([]);
      setCurrentNoduleId('');
    } finally {
      setCandidatesLoading(false);
    }
  }, [currentNoduleId]);

  const checkReady = async () => {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => {
      try {
        controller.abort();
      } catch {}
    }, 3000);
    try {
      const result = await checkBackendHealth(fetch, controller.signal);
      setBackendReady(result.ready);
      setBackendStatusText(result.statusText);
    } finally {
      clearTimeout(timeoutId);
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
    setCaseRefreshKey((k) => k + 1);
    fetchCasesList()
      .then(({ cases, ok }) => {
        if (ok && cases.length > 0 && !currentStudyId) {
          setCurrentStudyId(cases[0].study_id);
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
    setCaseRefreshKey((k) => k + 1);
  };

  useEffect(() => {
    const unsub = subscribeApiTelemetry(setTelemetry);
    checkReady();
    const timerId = setInterval(checkReady, 15000);

    fetchCasesList()
      .then(({ cases, ok }) => {
        if (ok && cases.length > 0) {
          setCurrentStudyId((prev) => prev || cases[0].study_id);
          if (cases[0]?.study_date) setStudyDate(String(cases[0].study_date));
        }
      })
      .catch(() => {});

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setShowSettings(false);
    };
    window.addEventListener('keydown', onKeyDown);

    return () => {
      unsub();
      clearInterval(timerId);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, []);

  useEffect(() => {
    if (currentStudyId && backendReady !== false) {
      loadStudyCandidates(currentStudyId);
    } else if (!currentStudyId) {
      setCandidates([]);
      setCurrentNoduleId('');
    }
  }, [currentStudyId, backendReady]);

  // Fetch region-grown morphometry for selected candidate
  useEffect(() => {
    if (!currentStudyId || !currentNoduleId || backendReady === false) {
      setLiveMorphometry(null);
      return;
    }
    let cancelled = false;
    api
      .getMorphometry(currentNoduleId, currentStudyId)
      .then((m) => {
        if (!cancelled && m) setLiveMorphometry(m);
      })
      .catch(() => {
        if (!cancelled) setLiveMorphometry(null);
      });
    return () => {
      cancelled = true;
    };
  }, [currentStudyId, currentNoduleId, backendReady]);

  const handleStudyLoaded = (studyId: string) => {
    setCurrentStudyId(studyId);
    setCurrentNoduleId('');
    setStudyDate('Not available');
    setCaseRefreshKey((k) => k + 1);
  };

  const handleSelectCandidate = (cand: StudyCandidate) => {
    setCurrentNoduleId(cand.nodule_id);
    if (Array.isArray(cand.center_zyx) && cand.center_zyx.length >= 3) {
      const idx =
        viewerPlane === 'AXIAL'
          ? Math.round(cand.center_zyx[0])
          : viewerPlane === 'CORONAL'
          ? Math.round(cand.center_zyx[1])
          : Math.round(cand.center_zyx[2]);
      setSliceIndex(Math.max(0, idx));
    }
  };

  const handlePlaneChange = (plane: 'AXIAL' | 'CORONAL' | 'SAGITTAL') => {
    setViewerPlane(plane);
    const active = candidates.find((c) => c.nodule_id === currentNoduleId) || candidates[0];
    if (active?.center_zyx && active.center_zyx.length >= 3) {
      const idx =
        plane === 'AXIAL'
          ? Math.round(active.center_zyx[0])
          : plane === 'CORONAL'
          ? Math.round(active.center_zyx[1])
          : Math.round(active.center_zyx[2]);
      setSliceIndex(Math.max(0, idx));
    }
  };

  const handleReviewCandidate = async (noduleId: string, action: 'accept' | 'reject') => {
    if (!currentStudyId) return;
    try {
      await api.reviewFinding(noduleId, currentStudyId, action);
      setCandidates((prev) =>
        prev.map((c) => (c.nodule_id === noduleId ? { ...c, review_status: action } : c)),
      );
    } catch {}
  };

  const handleRunFullMode = async () => {
    if (!currentStudyId || fullModeRunning) return;
    setFullModeRunning(true);
    try {
      const job = await api.triggerJob(currentStudyId, 'full');
      const jobId = job?.job_id;
      if (jobId) {
        for (let i = 0; i < 60; i++) {
          await new Promise((r) => setTimeout(r, 500));
          const st = await api.getJobStatus(jobId).catch(() => null);
          if (st?.status === 'FULL_COMPLETED' || st?.status === 'FAILED') {
            break;
          }
        }
      }
      await loadStudyCandidates(currentStudyId);
    } finally {
      setFullModeRunning(false);
    }
  };

  const handleInspectNodule = (noduleId: string) => {
    setCurrentNoduleId(noduleId);
    setActivePanel('overview');
  };

  const selectedCandidateIndex = candidates.findIndex((c) => c.nodule_id === currentNoduleId);
  const selectedCandidate = selectedCandidateIndex >= 0 ? candidates[selectedCandidateIndex] : null;

  return (
    <div className="ref-shell">
      {/* Top Bar */}
      <header className="ref-topbar">
        <div style={{ display: 'flex', alignItems: 'center', gap: '16px', flexWrap: 'wrap' }}>
          <div style={{ display: 'flex', alignItems: 'baseline', gap: '10px' }}>
            <span
              style={{
                fontFamily: 'var(--font-mono)',
                fontSize: '11px',
                letterSpacing: '0.16em',
                textTransform: 'uppercase',
                color: 'var(--accent-cyan)',
                fontWeight: 700,
              }}
            >
              THORACIC CT
            </span>
            <span
              style={{
                fontFamily: 'var(--font-serif)',
                fontSize: '16px',
                fontWeight: 600,
                color: 'var(--text-primary)',
              }}
            >
              Lung Nodule Detection Workstation
            </span>
          </div>

          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '10px',
              fontFamily: 'var(--font-mono)',
              fontSize: '11px',
              color: 'var(--text-muted)',
            }}
          >
            <span>
              STUDY <strong style={{ color: 'var(--text-primary)' }}>{currentStudyId || 'NONE'}</strong>
            </span>
            <span>·</span>
            <span>PATIENT {patientId}</span>
            <span>·</span>
            <span>DATE {studyDate}</span>
          </div>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap', position: 'relative' }}>
          <nav aria-label="Workspace views" style={{ display: 'flex', alignItems: 'center', gap: '4px', flexWrap: 'wrap' }}>
            {SECONDARY_VIEWS.map((view) => {
              const Icon = view.icon;
              const isActive = activePanel === view.id;
              return (
                <button
                  key={view.id}
                  type="button"
                  onClick={() => setActivePanel(view.id)}
                  aria-current={isActive ? 'page' : undefined}
                  style={{
                    display: 'inline-flex',
                    alignItems: 'center',
                    gap: '5px',
                    padding: '5px 9px',
                    borderRadius: '4px',
                    border: `1px solid ${isActive ? 'var(--accent-cyan)' : 'var(--border-card)'}`,
                    backgroundColor: isActive ? 'rgba(34, 211, 238, 0.12)' : 'transparent',
                    color: isActive ? 'var(--accent-cyan)' : 'var(--text-muted)',
                    fontFamily: 'var(--font-mono)',
                    fontSize: '10px',
                    textTransform: 'uppercase',
                    letterSpacing: '0.08em',
                  }}
                >
                  <Icon size={11} />
                  <span>{view.label}</span>
                </button>
              );
            })}
          </nav>

          <button
            type="button"
            onClick={() => setShowSettings(!showSettings)}
            title="Configure Backend URL & Access Token"
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: '6px',
              padding: '5px 10px',
              borderRadius: '4px',
              border: '1px solid var(--border-card)',
              backgroundColor: 'var(--bg-surface)',
              color: 'var(--text-primary)',
              fontFamily: 'var(--font-mono)',
              fontSize: '11px',
            }}
          >
            <span
              style={{
                width: '7px',
                height: '7px',
                borderRadius: '50%',
                background:
                  backendReady === true
                    ? 'var(--accent-green)'
                    : backendReady === false
                    ? 'var(--accent-danger)'
                    : 'var(--accent-amber)',
              }}
            />
            <span>{backendStatusText}</span>
            <span
              style={{
                color: 'var(--text-muted)',
                fontSize: '10px',
                maxWidth: '130px',
                overflow: 'hidden',
                textOverflow: 'ellipsis',
                whiteSpace: 'nowrap',
              }}
            >
              ({activeEndpointDisplay})
            </span>
            <Settings size={12} color="var(--text-muted)" />
          </button>

          {showSettings && (
            <div
              role="dialog"
              aria-label="Backend Connection Settings"
              style={{
                position: 'absolute',
                top: '38px',
                right: 0,
                width: '340px',
                background: 'var(--bg-card)',
                border: '1px solid var(--border-card)',
                borderRadius: 'var(--radius-card)',
                boxShadow: '0 12px 32px rgba(0, 0, 0, 0.55)',
                padding: '16px',
                zIndex: 1000,
                display: 'flex',
                flexDirection: 'column',
                gap: '12px',
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span style={{ fontFamily: 'var(--font-mono)', fontSize: '11px', letterSpacing: '0.14em', textTransform: 'uppercase', color: 'var(--accent-cyan)', fontWeight: 600 }}>
                  Backend Connection
                </span>
                <button
                  type="button"
                  onClick={() => setShowSettings(false)}
                  aria-label="Close backend settings"
                  style={{ color: 'var(--text-muted)' }}
                >
                  <X size={14} />
                </button>
              </div>

              <div>
                <label
                  htmlFor="backend-url-input"
                  style={{ fontSize: '11px', color: 'var(--text-muted)', display: 'block', marginBottom: '4px' }}
                >
                  Backend API URL (localStorage &gt; VITE_API_BASE_URL &gt; /api/v2)
                </label>
                <input
                  id="backend-url-input"
                  type="text"
                  value={customUrlInput}
                  onChange={(e) => setCustomUrlInput(e.target.value)}
                  placeholder="https://api.yourdomain.com (or relative /api/v2)"
                  style={{
                    width: '100%',
                    fontSize: '11px',
                    fontFamily: 'var(--font-mono)',
                  }}
                />
              </div>

              <div>
                <label
                  htmlFor="backend-apikey-input"
                  style={{ fontSize: '11px', color: 'var(--text-muted)', display: 'block', marginBottom: '4px' }}
                >
                  API Access Token / X-API-Key (Optional)
                </label>
                <input
                  id="backend-apikey-input"
                  type="password"
                  value={apiKeyInput}
                  onChange={(e) => setApiKeyInput(e.target.value)}
                  placeholder="Leave empty if auth is disabled"
                  style={{
                    width: '100%',
                    fontSize: '11px',
                    fontFamily: 'var(--font-mono)',
                  }}
                />
              </div>

              <div style={{ display: 'flex', justifyContent: 'space-between', gap: '8px' }}>
                <button type="button" className="ref-btn-ghost" onClick={handleResetSettings}>
                  Reset Default
                </button>
                <button type="button" className="ref-btn-cyan" onClick={handleSaveSettings}>
                  Save &amp; Connect
                </button>
              </div>
            </div>
          )}
        </div>
      </header>

      {/* Main Content */}
      {activePanel === 'overview' ? (
        <main className="ref-grid">
          {/* Left Column (~23%): 01 Intake over 02 Case Log */}
          <div className="ref-col">
            <IntakeCard onStudyLoaded={handleStudyLoaded} />
            <CaseLogCard
              activeStudyId={currentStudyId}
              onSelectStudy={(studyId) => {
                setCurrentNoduleId('');
                setCurrentStudyId(studyId);
              }}
              refreshKey={caseRefreshKey}
            />
          </div>

          {/* Center Column (~50%): 03 Multimodal Viewer over 04 Findings */}
          <div className="ref-col">
            <MultimodalViewerCard
              studyId={currentStudyId}
              isDemoStudy={isDemoStudy}
              backendReady={backendReady}
              backendStatusText={backendStatusText}
              activeEndpointDisplay={activeEndpointDisplay}
              candidates={candidates}
              selectedCandidate={selectedCandidate}
              selectedCandidateIndex={selectedCandidateIndex}
              sliceCount={sliceCount}
              sliceThickness={sliceThickness}
              pixelSpacing={pixelSpacing}
              viewerPlane={viewerPlane}
              onChangePlane={handlePlaneChange}
              viewerTab={viewerTab}
              onChangeTab={setViewerTab}
              overlayOpacity={overlayOpacity}
              onChangeOpacity={setOverlayOpacity}
              sliceIndex={sliceIndex}
              onChangeSliceIndex={setSliceIndex}
              onOpenFullViewer={() => setActivePanel('viewer')}
            />

            <FindingsListCard
              studyId={currentStudyId}
              loading={candidatesLoading}
              backendReady={backendReady}
              candidates={candidates}
              selectedCandidateId={currentNoduleId}
              onSelectCandidate={handleSelectCandidate}
              onReviewCandidate={handleReviewCandidate}
              onOpenReport={() => setActivePanel('verdict')}
            />
          </div>

          {/* Right Column (~27%): 05 Verdict over 06 Morphometry */}
          <div className="ref-col ref-col--right">
            <VerdictCard
              studyId={currentStudyId}
              candidate={selectedCandidate}
              backendReady={backendReady}
              fullModeRunning={fullModeRunning}
              onRunFullMode={handleRunFullMode}
            />

            <MorphometryCard
              candidate={selectedCandidate}
              liveMorphometry={liveMorphometry}
            />
          </div>
        </main>
      ) : (
        <main style={{ flex: 1, padding: activePanel === 'viewer' ? 0 : '18px', overflow: 'auto' }}>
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
          {activePanel === 'ai-analysis' && <AIAnalysisPanel studyId={currentStudyId} noduleId={currentNoduleId} />}
          {activePanel === 'caselog' && (
            <CaseLogPanel
              onSelectCase={(caseId) => {
                setCurrentStudyId(caseId);
                setActivePanel('overview');
              }}
            />
          )}
          {activePanel === 'benchmark' && <BenchmarkPanel />}
          {activePanel === 'experiments' && <ExperimentsPanel />}
          {activePanel === 'training' && <TrainingPanel />}
          {activePanel === 'registry' && <RegistryPanel />}
        </main>
      )}

      {/* Footer */}
      <footer className="ref-footer">
        <div className="tabular-nums">
          <span>
            LATENCY {telemetry.latencyMs !== null ? `${telemetry.latencyMs}ms` : 'N/A'} · REQ{' '}
            {telemetry.requestId || 'N/A'}
          </span>
        </div>
        <div style={{ color: 'var(--accent-amber)' }}>
          Research use only, not for clinical decisions
        </div>
      </footer>
    </div>
  );
};

export default App;
