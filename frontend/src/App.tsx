import React, { useState, useEffect } from 'react';
import {
  Activity,
  Archive,
  BrainCircuit,
  Database,
  FileText,
  FlaskConical,
  LayoutDashboard,
  Microscope,
  ScanLine,
  ShieldAlert,
  Wifi,
  WifiOff,
} from 'lucide-react';
import { API_BASE } from './services/api';
import { ReviewPanel } from './panels/ReviewPanel';
import { CaseLogPanel } from './panels/CaseLogPanel';
import { ReportPanel } from './panels/ReportPanel';
import { ResearchPanel } from './panels/ResearchPanel';
import { TrainingPanel } from './panels/TrainingPanel';
import { ExperimentsPanel } from './panels/ExperimentsPanel';
import { OverviewPanel } from './panels/OverviewPanel';
import { StudyReviewState } from './utils/reviewWorkflow';

type NavTab = 'overview' | 'review' | 'training' | 'ablation' | 'report' | 'cases' | 'research';

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<NavTab>('overview');
  const [apiOnline, setApiOnline] = useState<boolean | null>(null);
  const [study, setStudy] = useState<StudyReviewState | null>(null);

  useEffect(() => {
    const checkHealth = async () => {
      try {
        const r = await fetch(`${API_BASE}/health`, { signal: AbortSignal.timeout(2500) });
        const contentType = r.headers.get('content-type') || '';
        setApiOnline(r.ok && contentType.includes('application/json'));
      } catch {
        setApiOnline(false);
      }
    };
    checkHealth();
    const interval = setInterval(checkHealth, 15_000);
    return () => clearInterval(interval);
  }, []);

  const navItems: { id: NavTab; label: string; icon: React.FC<any> }[] = [
    { id: 'overview', label: 'Overview', icon: LayoutDashboard },
    { id: 'review', label: 'CT Viewer', icon: ScanLine },
    { id: 'training', label: '3D Training', icon: BrainCircuit },
    { id: 'ablation', label: 'Ablation Proof', icon: Microscope },
    { id: 'report', label: 'Report', icon: FileText },
  ];

  const handleSelectCase = async (studyId: string) => {
    if (apiOnline === false) {
      setStudy({
        studyId,
        patientId: studyId,
        isSynthetic: true,
        sliceCount: 196,
        qcStatus: 'UNAVAILABLE',
        qcFindings: ['Backend offline — connect FastAPI server to inspect case details.'],
        findings: [],
        detectionRun: false,
        lungRads: '',
        clinicianName: '',
        clinicianNotes: '',
        signedOff: false,
        signedOffAt: null,
      });
      setActiveTab('review');
      return;
    }

    try {
      const res = await fetch(`${API_BASE}/dicom/${encodeURIComponent(studyId)}/quality`);
      const qcData = res.ok ? await res.json() : null;
      setStudy({
        studyId,
        patientId: studyId,
        isSynthetic: studyId.includes('DEMO') || studyId.includes('SYNTHETIC'),
        sliceCount: qcData?.slice_count || 196,
        qcStatus: qcData?.qc_status || 'PASS',
        qcFindings: qcData?.findings || [],
        findings: [],
        detectionRun: false,
        lungRads: '',
        clinicianName: '',
        clinicianNotes: '',
        signedOff: false,
        signedOffAt: null,
      });
    } catch {
      setStudy({
        studyId,
        patientId: studyId,
        isSynthetic: studyId.includes('DEMO'),
        sliceCount: 196,
        qcStatus: 'UNAVAILABLE',
        qcFindings: [],
        findings: [],
        detectionRun: false,
        lungRads: '',
        clinicianName: '',
        clinicianNotes: '',
        signedOff: false,
        signedOffAt: null,
      });
    }
    setActiveTab('review');
  };

  return (
    <div style={{ minHeight: '100vh', display: 'flex', flexDirection: 'column', backgroundColor: 'var(--bg-main)' }}>
      {/* Top Header */}
      <header
        className="no-print"
        style={{
          background: 'var(--bg-surface)',
          borderBottom: '1px solid var(--border-subtle)',
          padding: '12px 24px',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          flexWrap: 'wrap',
          gap: '12px',
          position: 'sticky',
          top: 0,
          zIndex: 50,
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
          <div
            style={{
              width: '38px',
              height: '38px',
              borderRadius: '12px',
              background: 'linear-gradient(135deg, #0284c7, #06b6d4)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
            }}
          >
            <BrainCircuit size={22} color="#ffffff" />
          </div>
          <div>
            <div style={{ fontSize: '16px', fontWeight: 800, color: 'var(--text-main)' }}>
              ThoraxSegCEL
            </div>
            <div style={{ fontSize: '14px', color: 'var(--text-muted)' }}>
              Research use only · Preliminary, requires clinician review
            </div>
          </div>
        </div>

        {/* Pill Navigation */}
        <nav className="pill-nav" aria-label="Primary navigation">
          {navItems.map((item) => {
            const Icon = item.icon;
            return (
              <button
                key={item.id}
                id={`nav-${item.id}`}
                type="button"
                className={`pill-tab${activeTab === item.id ? ' active' : ''}`}
                onClick={() => setActiveTab(item.id)}
              >
                <Icon size={16} />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <button className="overview-archive-button" type="button" onClick={() => setActiveTab('cases')}><Archive size={15} /> Case archive</button>
        <button className="overview-archive-button" type="button" onClick={() => setActiveTab('research')}><FlaskConical size={15} /> Research</button>

        {/* Backend Status Pill */}
        <div
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: '8px',
            padding: '7px 14px',
            borderRadius: '9999px',
            fontSize: '14px',
            fontWeight: 600,
            background: apiOnline ? 'rgba(16, 185, 129, 0.15)' : 'rgba(244, 63, 94, 0.15)',
            color: apiOnline ? '#34d399' : '#fda4af',
            border: '1px solid rgba(255,255,255,0.08)',
          }}
        >
          {apiOnline ? <Wifi size={15} /> : <WifiOff size={15} />}
          <span>{apiOnline === null ? 'Checking backend...' : apiOnline ? 'Backend online' : 'Backend offline'}</span>
        </div>
      </header>

      {/* Permanent SYNTHETIC SAMPLE Banner */}
      {study?.isSynthetic && (
        <div
          className="no-print"
          style={{
            background: 'rgba(245, 158, 11, 0.18)',
            borderBottom: '1px solid rgba(245, 158, 11, 0.5)',
            padding: '10px 24px',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            gap: '10px',
            fontSize: '14px',
            fontWeight: 700,
            color: '#fde68a',
          }}
        >
          <ShieldAlert size={18} color="#fbbf24" />
          <span>SYNTHETIC SAMPLE ACTIVE — Demonstration CT volume & fallback findings only. Not real patient data.</span>
        </div>
      )}

      {/* Main Content */}
      <main style={{ flex: 1, paddingBottom: '48px' }}>
        {activeTab === 'overview' && <OverviewPanel onOpenViewer={() => setActiveTab('review')} onOpenAblation={() => setActiveTab('ablation')} />}
        {activeTab === 'review' && (
          <ReviewPanel
            study={study}
            apiOnline={apiOnline}
            onStudyChange={setStudy}
            onGoToReport={() => setActiveTab('report')}
          />
        )}

        {activeTab === 'cases' && (
          <div style={{ maxWidth: '1280px', margin: '20px auto', padding: '0 24px' }}>
            <div style={{ marginBottom: '12px' }}>
              <h2 style={{ margin: 0, fontSize: '20px' }}>Case Archive</h2>
              <p style={{ margin: '4px 0 0 0', fontSize: '14px', color: 'var(--text-muted)' }}>
                Select a study from the archive to open it in the Review workspace.
              </p>
            </div>
            <CaseLogPanel onSelectCase={handleSelectCase} />
          </div>
        )}

        {activeTab === 'report' && (
          <ReportPanel
            study={study}
            onStudyChange={setStudy}
            onBackToReview={() => setActiveTab('review')}
          />
        )}

        {activeTab === 'training' && <TrainingPanel />}
        {activeTab === 'ablation' && <ExperimentsPanel />}
        {activeTab === 'research' && <ResearchPanel />}
      </main>
    </div>
  );
};
