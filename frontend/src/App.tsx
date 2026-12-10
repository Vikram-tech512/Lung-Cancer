import React, { useEffect, useRef, useState } from 'react';
import { CTViewerPanel } from './panels/CTViewerPanel';
import { WorkstationPanel } from './panels/WorkstationPanel';
import { IntakePanel } from './panels/IntakePanel';
import { VerdictPanel } from './panels/VerdictPanel';
import { MorphometryPanel } from './panels/MorphometryPanel';
import { AIAnalysisPanel } from './panels/AIAnalysisPanel';
import { CaseLogPanel } from './panels/CaseLogPanel';
import { BenchmarkPanel } from './panels/BenchmarkPanel';
import { ExperimentsPanel } from './panels/ExperimentsPanel';
import { TrainingPanel } from './panels/TrainingPanel';
import { RegistryPanel } from './panels/RegistryPanel';

import { NavPillBar, TopNavSection } from './components/NavPillBar';
import { LibraryScanOption, ScanSelectorStrip } from './components/ScanSelectorStrip';
import { ContentTab, OverlayTab, PlaneTab, WorkstationTabs } from './components/WorkstationTabs';
import { ResultsAndFindingsColumn } from './components/ResultsAndFindingsColumn';
import { ViewerAndSchematicColumn } from './components/ViewerAndSchematicColumn';
import { MetricsAndFindingsColumn } from './components/MetricsAndFindingsColumn';
import { getFindingSlicesAllPlanes, resolveWorkstationShortcut, WorkstationFinding } from './utils/workstationHelpers';

import {
  AllowlistedDicomTags,
  api,
  ApiTelemetrySnapshot,
  checkBackendHealth,
  DemoBundleResponse,
  DemoCaseIndexEntry,
  DemoCaseMeta,
  fetchCasesList,
  fetchDemoBundle,
  fetchStudyDicomTags,
  fetchStudyLungHistograms,
  getApiBase,
  getApiHeaders,
  getStoredApiKey,
  getStoredBackendUrl,
  loadDemoCaseMeta,
  loadDemoCasesIndex,
  LungHuHistogramsResponse,
  parseJsonResponse,
  setStoredApiKey,
  setStoredBackendUrl,
  subscribeApiTelemetry,
  trackedFetch,
  validateBackendUrl,
} from './services/api';

type ExtendedView =
  | 'workstation'
  | 'full-viewer'
  | 'library'
  | 'benchmark'
  | 'reports'
  | 'audit'
  | 'settings';

export const App: React.FC = () => {
  const [activeNav, setActiveNav] = useState<TopNavSection>('workstation');
  const [activeView, setActiveView] = useState<ExtendedView>('workstation');

  const [currentStudyId, setCurrentStudyId] = useState<string>('');
  const [currentNoduleId, setCurrentNoduleId] = useState<string>('');
  const [backendReady, setBackendReady] = useState<boolean | null>(null);
  const [backendStatusText, setBackendStatusText] = useState<string>('Connecting…');
  const [activeEndpointDisplay, setActiveEndpointDisplay] = useState<string>(getApiBase());

  const [showHelp, setShowHelp] = useState<boolean>(false);
  const [showNotifications, setShowNotifications] = useState<boolean>(false);
  const [showBackendSettings, setShowBackendSettings] = useState<boolean>(false);
  const [customUrlInput, setCustomUrlInput] = useState<string>(getStoredBackendUrl());
  const [apiKeyInput, setApiKeyInput] = useState<string>(getStoredApiKey());
  const [backendUrlError, setBackendUrlError] = useState<string | null>(null);

  const [offlineDemoCases, setOfflineDemoCases] = useState<DemoCaseIndexEntry[]>([]);
  const [offlineDemoMeta, setOfflineDemoMeta] = useState<DemoCaseMeta | null>(null);
  const [offlineOperatingThreshold, setOfflineOperatingThreshold] = useState<number | null>(null);

  const [libraryScans, setLibraryScans] = useState<LibraryScanOption[]>([]);
  const [selectedScanIdx, setSelectedScanIdx] = useState<number>(0);
  const [intakeBusy, setIntakeBusy] = useState<boolean>(false);
  const [intakeStatus, setIntakeStatus] = useState<string | null>(null);

  // Phase 1 Workstation Tabs & Shell Controls
  const [plane, setPlane] = useState<PlaneTab>('Axial');
  const [overlay, setOverlay] = useState<OverlayTab>('Segmentation');
  const [opacity, setOpacity] = useState<number>(65);
  const [contentTab, setContentTab] = useState<ContentTab>('All');
  const [lesionMode, setLesionMode] = useState<'lesion' | 'original'>('lesion');

  // Phase 2 Real Study Data State
  const [findings, setFindings] = useState<WorkstationFinding[]>([]);
  const [studyLoading, setStudyLoading] = useState<boolean>(false);
  const [dicomTags, setDicomTags] = useState<AllowlistedDicomTags | null>(null);
  const [lungHistograms, setLungHistograms] = useState<LungHuHistogramsResponse | null>(null);
  const [demoBundle, setDemoBundle] = useState<DemoBundleResponse | null>(null);
  const [volumeShape, setVolumeShape] = useState<[number, number, number]>([184, 512, 512]);
  const [spacingZyx, setSpacingZyx] = useState<[number, number, number] | null>(null);
  const [planeSlices, setPlaneSlices] = useState<Record<PlaneTab, number>>({
    Axial: 0,
    Coronal: 256,
    Sagittal: 256,
  });
  const shortcutRef = useRef<{
    findings: WorkstationFinding[];
    selectedId: string;
    jump: (f: WorkstationFinding) => void;
    review: (noduleId: string, action: 'accept' | 'reject') => void;
  }>({
    findings: [],
    selectedId: '',
    jump: () => {},
    review: () => {},
  });

  const [telemetry, setTelemetry] = useState<ApiTelemetrySnapshot>({
    latencyMs: null,
    requestId: null,
  });

  const checkReady = async () => {
    const controller = new AbortController();
    const timer = setTimeout(() => {
      try {
        controller.abort();
      } catch {}
    }, 3000);
    try {
      const result = await checkBackendHealth(fetch, controller.signal);
      setBackendReady(result.ready);
      setBackendStatusText(result.statusText);
    } finally {
      clearTimeout(timer);
    }
  };

  const refreshLibrary = () => {
    const base = getApiBase();
    trackedFetch(`${base}/examples`, { headers: getApiHeaders() })
      .then((r) => (r.ok ? parseJsonResponse<{ examples?: any[] }>(r) : null))
      .then((data) => {
        if (data && Array.isArray(data.examples) && data.examples.length > 0) {
          setLibraryScans(
            data.examples.map((ex: any) => ({
              filename: ex.filename,
              studyId: ex.seriesuid || ex.filename,
              split: ex.split,
              subset: ex.subset,
            })),
          );
        }
      })
      .catch(() => {});

    fetchCasesList()
      .then(({ cases, ok }) => {
        if (ok && cases.length > 0) {
          setCurrentStudyId((prev) => prev || cases[0].study_id);
        }
      })
      .catch(() => {});
  };

  useEffect(() => {
    const unsub = subscribeApiTelemetry(setTelemetry);
    checkReady();
    refreshLibrary();
    const timerId = setInterval(checkReady, 15000);

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setShowHelp(false);
        setShowNotifications(false);
        setShowBackendSettings(false);
        return;
      }
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const target = e.target as HTMLElement | null;
      const action = resolveWorkstationShortcut(
        e.key,
        target?.tagName,
        Boolean(target?.isContentEditable),
      );
      if (!action) return;
      if (action === 'plane_axial') {
        setPlane('Axial');
      } else if (action === 'plane_coronal') {
        setPlane('Coronal');
      } else if (action === 'plane_sagittal') {
        setPlane('Sagittal');
      } else {
        const { findings: list, selectedId, jump, review } = shortcutRef.current;
        if (!list.length) return;
        const idx = list.findIndex((f) => f.nodule_id === selectedId);
        const curIdx = idx >= 0 ? idx : 0;
        if (action === 'next_finding') {
          const next = list[(curIdx + 1) % list.length];
          if (next) jump(next);
        } else if (action === 'prev_finding') {
          const prev = list[(curIdx - 1 + list.length) % list.length];
          if (prev) jump(prev);
        } else if (action === 'accept_finding') {
          const targetFinding = list[curIdx];
          if (targetFinding) review(targetFinding.nodule_id, 'accept');
        } else if (action === 'reject_finding') {
          const targetFinding = list[curIdx];
          if (targetFinding) review(targetFinding.nodule_id, 'reject');
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);

    return () => {
      unsub();
      clearInterval(timerId);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, []);

  // Load real precomputed demo bundle from results/ when backend is ready
  useEffect(() => {
    if (backendReady !== true) return;
    fetchDemoBundle()
      .then((bundle) => {
        if (bundle) setDemoBundle(bundle);
      })
      .catch(() => {});
  }, [backendReady]);

  // Offline demo fallback when backend is unreachable
  useEffect(() => {
    if (backendReady !== false) return;
    let alive = true;
    loadDemoCasesIndex()
      .then((idx) => {
        if (!alive) return;
        const cases = Array.isArray(idx.cases) ? idx.cases : [];
        setOfflineDemoCases(cases);
        if (typeof idx.operating_threshold === 'number' && Number.isFinite(idx.operating_threshold)) {
          setOfflineOperatingThreshold(idx.operating_threshold);
        }
        if (cases.length > 0) {
          setLibraryScans(
            cases.map((c) => ({
              filename: c.case_id,
              split: 'offline-demo',
              study_id: c.case_id,
            })),
          );
          if (!currentStudyId) {
            setSelectedScanIdx(0);
            setCurrentStudyId(cases[0].case_id);
            setIntakeStatus('Offline demo: precomputed on held-out scans');
          }
        }
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, [backendReady]);

  // Load real study nodules, allowlisted DICOM tags, and lung HU histograms when active study changes
  useEffect(() => {
    let alive = true;
    if (backendReady === false && currentStudyId) {
      const match = offlineDemoCases.find((c) => c.case_id === currentStudyId);
      if (match) {
        setStudyLoading(true);
        loadDemoCaseMeta(match.meta_url)
          .then((meta) => {
            if (!alive) return;
            setOfflineDemoMeta(meta);
            if (typeof meta.operating_threshold === 'number' && Number.isFinite(meta.operating_threshold)) {
              setOfflineOperatingThreshold(meta.operating_threshold);
            }
            const demoFindings: WorkstationFinding[] = (meta.findings || []).map((f: any, idx: number) => ({
              nodule_id: f.nodule_id || f.id || `DEMO-CAND-${idx + 1}`,
              center_zyx: f.center_zyx || f.preview_zyx || [0, 0, 0],
              diameter_mm: f.diameter_mm,
              volume_mm3: f.volume_mm3,
              calibrated_probability: f.calibrated_probability ?? f.probability ?? f.raw_probability,
              raw_probability: f.raw_probability ?? f.probability,
              uncertainty_tier: f.uncertainty_tier,
              mc_std: f.mc_std,
              lobe: f.lobe || 'Unavailable',
              detector_backend: meta.detector_name,
              pipeline_mode: meta.mode || 'fast_triage',
            }));
            setFindings(demoFindings);
            setVolumeShape(meta.preview_shape_zyx);
            setSpacingZyx(meta.preview_spacing_zyx);
            setDicomTags({
              study_id: meta.case_id,
              modality: 'CT',
              series_description: meta.series_uid,
              voxel_spacing: {
                slice_thickness_mm: meta.preview_spacing_zyx[0],
                pixel_spacing_mm: [meta.preview_spacing_zyx[1], meta.preview_spacing_zyx[2]],
              },
            });
            setLungHistograms(null);
            if (demoFindings.length > 0) {
              setCurrentNoduleId(demoFindings[0].nodule_id);
              setPlaneSlices(getFindingSlicesAllPlanes(demoFindings[0].center_zyx));
            } else {
              setCurrentNoduleId('');
              setPlaneSlices({
                Axial: Math.floor(meta.preview_shape_zyx[0] / 2),
                Coronal: Math.floor(meta.preview_shape_zyx[1] / 2),
                Sagittal: Math.floor(meta.preview_shape_zyx[2] / 2),
              });
            }
          })
          .catch(() => {
            if (alive) setOfflineDemoMeta(null);
          })
          .finally(() => {
            if (alive) setStudyLoading(false);
          });
        return () => {
          alive = false;
        };
      }
    }

    setOfflineDemoMeta(null);
    if (!currentStudyId || backendReady !== true) {
      setFindings([]);
      setDicomTags(null);
      setLungHistograms(null);
      setSpacingZyx(null);
      return;
    }

    setStudyLoading(true);
    const base = getApiBase();
    Promise.all([
      trackedFetch(`${base}/nodules/${encodeURIComponent(currentStudyId)}`, { headers: getApiHeaders() })
        .then((r) => (r.ok ? parseJsonResponse<any>(r) : null))
        .catch(() => null),
      fetchStudyDicomTags(currentStudyId).catch(() => null),
      fetchStudyLungHistograms(currentStudyId).catch(() => null),
    ])
      .then(([nodData, tags, hist]) => {
        if (!alive) return;
        if (nodData) {
          const list: WorkstationFinding[] = Array.isArray(nodData.nodules) ? nodData.nodules : [];
          setFindings(list);
          const sc = typeof nodData.slice_count === 'number' && nodData.slice_count > 0 ? nodData.slice_count : 184;
          setVolumeShape([sc, 512, 512]);
          const st = typeof nodData.slice_thickness === 'number' && Number.isFinite(nodData.slice_thickness)
            ? nodData.slice_thickness
            : null;
          const px = Array.isArray(nodData.pixel_spacing) && nodData.pixel_spacing.length >= 2
            ? nodData.pixel_spacing
            : null;
          if (st !== null && px && Number.isFinite(Number(px[0])) && Number.isFinite(Number(px[1]))) {
            setSpacingZyx([st, Number(px[0]), Number(px[1])]);
          } else {
            setSpacingZyx(null);
          }
          if (list.length > 0) {
            setCurrentNoduleId(list[0].nodule_id);
            setPlaneSlices(getFindingSlicesAllPlanes(list[0].center_zyx));
          } else {
            setCurrentNoduleId('');
            setPlaneSlices({ Axial: Math.floor(sc / 2), Coronal: 256, Sagittal: 256 });
          }
        } else {
          setFindings([]);
        }
        setDicomTags(tags);
        setLungHistograms(hist);
      })
      .finally(() => {
        if (alive) setStudyLoading(false);
      });

    return () => {
      alive = false;
    };
  }, [currentStudyId, backendReady]);

  const handleJumpToFinding = (finding: WorkstationFinding) => {
    setCurrentNoduleId(finding.nodule_id);
    setPlaneSlices(getFindingSlicesAllPlanes(finding.center_zyx));
  };

  const handleReviewFinding = async (noduleId: string, action: 'accept' | 'reject') => {
    if (!currentStudyId) return;
    try {
      const base = getApiBase();
      const res = await trackedFetch(`${base}/findings/${encodeURIComponent(noduleId)}/review`, {
        method: 'POST',
        headers: getApiHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({
          action,
          user_id: 'REVIEWER-SLOT-01',
          study_id: currentStudyId,
        }),
      });
      if (res.ok) {
        setFindings((prev) =>
          prev.map((f) => (f.nodule_id === noduleId ? { ...f, review_status: action } : f)),
        );
      }
    } catch {
      // Preserve existing state on transient failure
    }
  };

  shortcutRef.current = {
    findings,
    selectedId: currentNoduleId,
    jump: handleJumpToFinding,
    review: handleReviewFinding,
  };

  const handleSelectNav = (section: TopNavSection) => {
    setActiveNav(section);
    setActiveView(section);
  };

  const handleSaveSettings = () => {
    const check = validateBackendUrl(customUrlInput);
    if (!check.valid) {
      setBackendUrlError(check.error || 'Invalid backend URL.');
      return;
    }
    setBackendUrlError(null);
    const toStore = check.normalized === '/api/v2' ? '' : check.normalized.replace(/\/api\/v2$/, '');
    setStoredBackendUrl(toStore);
    setCustomUrlInput(toStore);
    setStoredApiKey(apiKeyInput);
    setActiveEndpointDisplay(getApiBase());
    setShowBackendSettings(false);
    setBackendReady(null);
    setBackendStatusText('Connecting…');
    checkReady();
    refreshLibrary();
  };

  const handleResetSettings = () => {
    setBackendUrlError(null);
    setStoredBackendUrl('');
    setStoredApiKey('');
    setCustomUrlInput('');
    setApiKeyInput('');
    setActiveEndpointDisplay(getApiBase());
    setShowBackendSettings(false);
    setBackendReady(null);
    setBackendStatusText('Connecting…');
    checkReady();
    refreshLibrary();
  };

  const handleUploadFile = async (input: File | File[]) => {
    const fileList = Array.isArray(input) ? input : [input];
    if (fileList.length === 0) return;
    setIntakeBusy(true);
    setIntakeStatus(
      fileList.length === 1
        ? `Uploading ${fileList[0].name}…`
        : `Uploading ${fileList.length} files…`,
    );
    try {
      const formData = new FormData();
      if (fileList.length === 1) {
        formData.append('file', fileList[0]);
      } else {
        fileList.forEach((f) => formData.append('files', f));
      }
      const base = getApiBase();
      const res = await trackedFetch(`${base}/detect-nodules`, {
        method: 'POST',
        headers: getApiHeaders(),
        body: formData,
      });
      const data = await parseJsonResponse<{ study_id?: string; detail?: string }>(res);
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      if (data.study_id) {
        setCurrentStudyId(data.study_id);
        setIntakeStatus(`Loaded ${data.study_id}`);
      }
      refreshLibrary();
    } catch (err: any) {
      setIntakeStatus(err?.message || 'Upload failed');
    } finally {
      setIntakeBusy(false);
    }
  };

  const handleLoadExampleScan = async () => {
    if (backendReady === false && offlineDemoCases.length > 0) {
      const targetDemo = offlineDemoCases[selectedScanIdx] || offlineDemoCases[0];
      setCurrentStudyId(targetDemo.case_id);
      setIntakeStatus('Offline demo: precomputed on held-out scans');
      return;
    }
    setIntakeBusy(true);
    setIntakeStatus('Loading example scan…');
    try {
      const base = getApiBase();
      let target = libraryScans[selectedScanIdx] || libraryScans[0];
      if (!target) {
        const exRes = await trackedFetch(`${base}/examples`, { headers: getApiHeaders() });
        const exData = await parseJsonResponse<{ examples?: any[]; message?: string }>(exRes);
        if (!exData.examples?.length) {
          throw new Error(exData.message || 'No example scans found.');
        }
        target = { filename: exData.examples[0].filename, split: exData.examples[0].split };
      }
      const postRes = await trackedFetch(`${base}/examples`, {
        method: 'POST',
        headers: getApiHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ filename: target.filename }),
      });
      const postData = await parseJsonResponse<{ study_id?: string; detail?: string }>(postRes);
      if (!postRes.ok) throw new Error(postData.detail || `HTTP ${postRes.status}`);
      if (postData.study_id) {
        setCurrentStudyId(postData.study_id);
        setIntakeStatus(`Loaded ${postData.study_id}`);
      }
    } catch (err: any) {
      setIntakeStatus(err?.message || 'Unable to load example scan');
    } finally {
      setIntakeBusy(false);
    }
  };

  const handleLoadDemoCases = async () => {
    if (backendReady === false && offlineDemoCases.length > 0) {
      const targetDemo = offlineDemoCases[0];
      setSelectedScanIdx(0);
      setCurrentStudyId(targetDemo.case_id);
      setIntakeStatus('Offline demo: precomputed on held-out scans');
      return;
    }
    setIntakeBusy(true);
    setIntakeStatus('Loading demo cases…');
    try {
      const res = await api.seedDemoCases();
      const firstId = res?.study_ids?.[0] || 'CASE-DEMO-LIDC-0087';
      if (res?.demo_bundle) {
        setDemoBundle(res.demo_bundle);
      }
      setCurrentStudyId(firstId);
      setIntakeStatus(`Demo study: ${firstId}`);
      refreshLibrary();
    } catch (err: any) {
      setIntakeStatus(err?.message || 'Unable to seed demo cases');
    } finally {
      setIntakeBusy(false);
    }
  };

  const handleStudyLoaded = (studyId: string) => {
    setCurrentStudyId(studyId);
    setActiveNav('workstation');
    setActiveView('workstation');
  };

  return (
    <div className="ws-page">
      <div className="ws-shell">
        <NavPillBar
          activeSection={activeNav}
          onSelectSection={handleSelectNav}
          backendReady={backendReady}
          backendStatusText={backendStatusText}
          activeEndpointDisplay={activeEndpointDisplay}
          showHelp={showHelp}
          onToggleHelp={() => {
            setShowHelp((v) => !v);
            setShowNotifications(false);
            setShowBackendSettings(false);
          }}
          showNotifications={showNotifications}
          onToggleNotifications={() => {
            setShowNotifications((v) => !v);
            setShowHelp(false);
            setShowBackendSettings(false);
          }}
          showBackendSettings={showBackendSettings}
          onToggleBackendSettings={() => {
            setShowBackendSettings((v) => !v);
            setShowHelp(false);
            setShowNotifications(false);
          }}
          customUrlInput={customUrlInput}
          onChangeCustomUrl={setCustomUrlInput}
          apiKeyInput={apiKeyInput}
          onChangeApiKey={setApiKeyInput}
          onSaveSettings={handleSaveSettings}
          onResetSettings={handleResetSettings}
          backendUrlError={backendUrlError}
        />

        {activeView === 'workstation' ? (
          <>
            <ScanSelectorStrip
              scans={libraryScans}
              selectedIndex={selectedScanIdx}
              onSelectIndex={setSelectedScanIdx}
              onUploadFile={handleUploadFile}
              onLoadExampleScan={handleLoadExampleScan}
              onLoadDemoCases={handleLoadDemoCases}
              busy={intakeBusy}
              statusMessage={intakeStatus}
            />

            <WorkstationTabs
              plane={plane}
              onChangePlane={setPlane}
              overlay={overlay}
              onChangeOverlay={setOverlay}
              opacity={opacity}
              onChangeOpacity={setOpacity}
              contentTab={contentTab}
              onChangeContentTab={(c) => {
                setContentTab(c);
                if (c === 'Report') setActiveView('reports');
                if (c === 'Audit') setActiveView('audit');
              }}
            />

            {contentTab === 'Evidence' && (
              <section className="ws-card" aria-label="Model Status and Evidence Table">
                <div className="ws-card-title-row">
                  <div>
                    <h2 className="ws-card-title">Model Status &amp; Evaluation Evidence</h2>
                    <p className="ws-card-subtitle">Matches README model registry; evaluation does not imply clinical validation</p>
                  </div>
                  <span style={{ fontFamily: 'var(--font-mono)', fontSize: '10px', color: 'var(--text-secondary)' }}>
                    {demoBundle?.source_files?.length ? `${demoBundle.source_files.length} results files loaded` : 'README status'}
                  </span>
                </div>
                <div style={{ overflowX: 'auto' }}>
                  <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '12px', textAlign: 'left' }}>
                    <thead>
                      <tr style={{ borderBottom: '1px solid var(--border-subtle)', color: 'var(--text-muted)' }}>
                        <th style={{ padding: '7px 8px' }}>Component</th>
                        <th style={{ padding: '7px 8px' }}>Trained?</th>
                        <th style={{ padding: '7px 8px' }}>Evaluated?</th>
                        <th style={{ padding: '7px 8px' }}>Evidence (results file)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {[
                        ['ResNet3D-18 Half', 'Yes', 'Yes', 'results/table1_test_metrics.csv, results/exp_01_metrics.json'],
                        ['ResNet3D-50', 'not trained', 'not evaluated', '—'],
                        ['DenseNet3D-121', 'not trained', 'not evaluated', '—'],
                        ['Swin Transformer 3D (Attention)', 'not trained', 'not evaluated', '—'],
                        ['HybridViT placeholder', 'not trained', 'not evaluated', '—'],
                        ['3D U-Net (Segmentation)', 'not trained', 'not evaluated', '—'],
                        ['nnU-Net wrapper', 'not trained', 'not evaluated', '—'],
                        ['Multimodal ensemble', 'not trained', 'not evaluated', '—'],
                        ['Stage 3 heuristic candidate detector', 'No (heuristic)', 'Yes (pipeline-level)', 'results/exp_01_metrics.json'],
                      ].map(([comp, trained, evaluated, evidence]) => (
                        <tr key={comp} style={{ borderBottom: '1px solid var(--border-subtle)' }}>
                          <td style={{ padding: '6px 8px', color: 'var(--text-primary)', fontWeight: 500 }}>{comp}</td>
                          <td style={{ padding: '6px 8px', fontFamily: 'var(--font-mono)', fontSize: '11px', color: trained === 'Yes' ? 'var(--accent-green)' : trained.includes('heuristic') ? 'var(--accent-orange)' : 'var(--text-muted)' }}>{trained}</td>
                          <td style={{ padding: '6px 8px', fontFamily: 'var(--font-mono)', fontSize: '11px', color: 'var(--text-secondary)' }}>{evaluated}</td>
                          <td style={{ padding: '6px 8px', fontFamily: 'var(--font-mono)', fontSize: '11px', color: 'var(--text-secondary)' }}>{evidence}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>
            )}

            <main className="ws-grid">
              <ResultsAndFindingsColumn
                studyId={currentStudyId}
                backendReady={backendReady}
                loading={studyLoading}
                plane={plane}
                lesionMode={lesionMode}
                onToggleLesionMode={setLesionMode}
                operatingThreshold={
                  typeof demoBundle?.operating_threshold === 'number'
                    ? demoBundle.operating_threshold
                    : offlineOperatingThreshold
                }
                findings={findings}
                selectedNoduleId={currentNoduleId}
                onSelectFinding={handleJumpToFinding}
                onReviewFinding={handleReviewFinding}
              />

              <ViewerAndSchematicColumn
                studyId={currentStudyId}
                backendReady={backendReady}
                backendStatusText={backendStatusText}
                activeEndpointDisplay={activeEndpointDisplay}
                plane={plane}
                overlay={overlay}
                opacity={opacity}
                lesionMode={lesionMode}
                sliceIdx={planeSlices[plane]}
                onChangeSliceIdx={(idx) =>
                  setPlaneSlices((prev) => ({
                    ...prev,
                    [plane]: idx,
                  }))
                }
                findings={findings}
                selectedNoduleId={currentNoduleId}
                onJumpToFinding={handleJumpToFinding}
                dicomTags={dicomTags}
                volumeShape={volumeShape}
                spacingZyx={spacingZyx}
                operatingThreshold={
                  typeof demoBundle?.operating_threshold === 'number'
                    ? demoBundle.operating_threshold
                    : offlineOperatingThreshold
                }
                onOpenFullViewer={() => setActiveView('full-viewer')}
                offlineDemoSource={
                  backendReady === false && offlineDemoMeta
                    ? {
                        studyId: offlineDemoMeta.case_id,
                        volumeUrl:
                          offlineDemoCases.find((c) => c.case_id === offlineDemoMeta.case_id)
                            ?.volume_url || '',
                        previewShapeZyx: offlineDemoMeta.preview_shape_zyx,
                      }
                    : null
                }
              />

              <MetricsAndFindingsColumn
                backendReady={backendReady}
                studyId={currentStudyId}
                latencyMs={telemetry.latencyMs}
                findings={findings}
                selectedNoduleId={currentNoduleId}
                operatingThreshold={
                  typeof demoBundle?.operating_threshold === 'number'
                    ? demoBundle.operating_threshold
                    : offlineOperatingThreshold
                }
                onJumpToFinding={handleJumpToFinding}
                histograms={lungHistograms}
              />
            </main>
          </>
        ) : (
          <main style={{ flex: 1, minHeight: 0, overflow: 'auto' }}>
            {activeView === 'full-viewer' && (
              <CTViewerPanel
                studyId={currentStudyId}
                onInspectNodule={(nid) => {
                  setCurrentNoduleId(nid);
                  setActiveView('workstation');
                }}
                onSelectStudy={setCurrentStudyId}
              />
            )}
            {activeView === 'library' && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
                <IntakePanel onStudyLoaded={handleStudyLoaded} />
                <WorkstationPanel onSelectStudy={handleStudyLoaded} />
              </div>
            )}
            {activeView === 'benchmark' && <BenchmarkPanel />}
            {activeView === 'reports' && (
              <VerdictPanel noduleId={currentNoduleId} studyId={currentStudyId} />
            )}
            {activeView === 'audit' && (
              <CaseLogPanel
                onSelectCase={(caseId) => {
                  setCurrentStudyId(caseId);
                  setActiveNav('workstation');
                  setActiveView('workstation');
                }}
              />
            )}
            {activeView === 'settings' && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
                <ExperimentsPanel />
                <TrainingPanel />
                <RegistryPanel />
                <MorphometryPanel noduleId={currentNoduleId} studyId={currentStudyId} />
                <AIAnalysisPanel studyId={currentStudyId} noduleId={currentNoduleId} />
              </div>
            )}
          </main>
        )}

        <footer className="ws-footer">
          <span style={{ color: 'var(--accent-orange)' }}>
            Research use only, not for clinical decisions
          </span>
          <span className="tabular-nums">
            LATENCY {backendReady === true && telemetry.latencyMs !== null ? `${telemetry.latencyMs}ms` : 'N/A'} · REQ{' '}
            {backendReady === true && telemetry.requestId ? telemetry.requestId : 'N/A'}
          </span>
        </footer>
      </div>
    </div>
  );
};

export default App;
