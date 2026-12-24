import React, { useEffect, useRef, useState, useCallback } from 'react';
import {
  Upload,
  FileCheck2,
  ZoomIn,
  ZoomOut,
  Move,
  RotateCcw,
  Crosshair,
  Layers,
  Flame,
  Check,
  X,
  ArrowRight,
  AlertTriangle,
  Scan,
} from 'lucide-react';
import { API_BASE } from '../services/api';
import {
  FindingDecision,
  ReviewFinding,
  SliceStats,
  StudyReviewState,
  ViewPlane,
  WindowPreset,
  computeSliceHistogramAndStats,
  createSyntheticSampleStudy,
  formatConfidence,
  formatMetric,
  getSyntheticSampleFindings,
} from '../utils/reviewWorkflow';

interface ReviewPanelProps {
  study: StudyReviewState | null;
  apiOnline: boolean | null;
  onStudyChange: (updater: (prev: StudyReviewState | null) => StudyReviewState | null) => void;
  onGoToReport: () => void;
}

function renderCTSliceToCanvas(
  canvas: HTMLCanvasElement,
  plane: ViewPlane,
  sliceIndex: number,
  maxSlices: number,
  preset: WindowPreset,
  zoom: number,
  pan: { x: number; y: number },
  findings: ReviewFinding[],
  selectedId: string | null,
  showOverlay: boolean,
  gradCamMatrix: number[][] | null,
  showGradCam: boolean
): Uint8Array {
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) return new Uint8Array(0);

  const w = canvas.width;
  const h = canvas.height;

  const bg =
    preset === 'lung' ? '#070d18' : preset === 'mediastinum' ? '#10141c' : '#05070b';
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  ctx.save();
  ctx.translate(w / 2 + pan.x, h / 2 + pan.y);
  ctx.scale(zoom, zoom);
  ctx.translate(-w / 2, -h / 2);

  const normZ = maxSlices > 1 ? sliceIndex / (maxSlices - 1) : 0.5;
  const bodyScale = 0.72 + Math.sin(normZ * Math.PI) * 0.24;

  // Thoracic contour
  ctx.beginPath();
  if (plane === 'axial') {
    ctx.ellipse(w * 0.5, h * 0.5, w * 0.4 * bodyScale, h * 0.35 * bodyScale, 0, 0, Math.PI * 2);
  } else if (plane === 'coronal') {
    ctx.ellipse(w * 0.5, h * 0.5, w * 0.36 * bodyScale, h * 0.42, 0, 0, Math.PI * 2);
  } else {
    ctx.ellipse(w * 0.5, h * 0.5, w * 0.3 * bodyScale, h * 0.42, 0, 0, Math.PI * 2);
  }
  ctx.fillStyle = preset === 'mediastinum' ? '#2c3545' : '#1b2434';
  ctx.fill();
  ctx.lineWidth = 2;
  ctx.strokeStyle = preset === 'bone' ? '#cbd5e1' : '#334155';
  ctx.stroke();

  // Lung fields
  const lungFill = preset === 'lung' ? '#080e17' : preset === 'mediastinum' ? '#0d1117' : '#04060a';
  if (plane === 'sagittal') {
    ctx.beginPath();
    ctx.ellipse(w * 0.5, h * 0.48, w * 0.18 * bodyScale, h * 0.32, 0, 0, Math.PI * 2);
    ctx.fillStyle = lungFill;
    ctx.fill();
  } else {
    ctx.beginPath();
    ctx.ellipse(w * 0.34, h * 0.49, w * 0.14 * bodyScale, h * 0.27 * bodyScale, 0, 0, Math.PI * 2);
    ctx.fillStyle = lungFill;
    ctx.fill();

    ctx.beginPath();
    ctx.ellipse(w * 0.66, h * 0.49, w * 0.14 * bodyScale, h * 0.27 * bodyScale, 0, 0, Math.PI * 2);
    ctx.fillStyle = lungFill;
    ctx.fill();
  }

  // Spine / bone landmark
  ctx.beginPath();
  ctx.arc(w * 0.5, plane === 'axial' ? h * 0.77 : h * 0.5, 14, 0, Math.PI * 2);
  ctx.fillStyle = preset === 'bone' ? '#f8fafc' : '#64748b';
  ctx.fill();

  // Render candidate nodules near current slice
  for (const f of findings) {
    const [nz, ny, nx] = f.center_zyx;
    const coordOnPlane = plane === 'axial' ? nz : plane === 'coronal' ? ny : nx;
    const dist = Math.abs(sliceIndex - coordOnPlane);
    if (dist > 14) continue;

    const u =
      plane === 'axial'
        ? (nx / 512) * w
        : plane === 'coronal'
          ? (nx / 512) * w
          : (ny / 512) * w;
    const v =
      plane === 'axial'
        ? (ny / 512) * h
        : (1 - nz / Math.max(1, maxSlices)) * h;

    const baseR = Math.max(5, (f.diameter_mm || 10) * 0.9);
    const radius = Math.max(3, baseR * (1 - dist / 18));
    const isSelected = f.nodule_id === selectedId;

    // Nodule opacity
    ctx.beginPath();
    ctx.arc(u, v, radius, 0, Math.PI * 2);
    ctx.fillStyle = preset === 'bone' ? '#94a3b8' : '#e2e8f0';
    ctx.fill();

    if (showGradCam && isSelected && gradCamMatrix && gradCamMatrix.length > 0) {
      const rows = gradCamMatrix.length;
      const cols = gradCamMatrix[0].length;
      const patchSize = radius * 3.2;
      const cellW = patchSize / cols;
      const cellH = patchSize / rows;
      for (let r = 0; r < rows; r += 2) {
        for (let c = 0; c < cols; c += 2) {
          const val = gradCamMatrix[r][c];
          if (val > 0.25) {
            ctx.fillStyle = `rgba(244, 63, 94, ${Math.min(0.65, val * 0.7)})`;
            ctx.fillRect(
              u - patchSize / 2 + c * cellW,
              v - patchSize / 2 + r * cellH,
              cellW * 2,
              cellH * 2
            );
          }
        }
      }
    }

    if (showOverlay) {
      ctx.beginPath();
      ctx.arc(u, v, radius + 5, 0, Math.PI * 2);
      ctx.lineWidth = isSelected ? 2.5 : 1.5;
      ctx.strokeStyle =
        f.decision === 'ACCEPTED'
          ? '#10b981'
          : f.decision === 'REJECTED'
            ? '#64748b'
            : isSelected
              ? '#38bdf8'
              : '#f59e0b';
      ctx.stroke();

      if (isSelected) {
        ctx.strokeStyle = 'rgba(56, 189, 248, 0.75)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(u - 18, v);
        ctx.lineTo(u + 18, v);
        ctx.moveTo(u, v - 18);
        ctx.lineTo(u, v + 18);
        ctx.stroke();
      }
    }
  }

  ctx.restore();

  // Compute grayscale sample from rendered canvas for real histogram & stats
  const img = ctx.getImageData(0, 0, w, h).data;
  const gray = new Uint8Array(Math.floor(img.length / 16)); // stride 4 pixels for fast stats
  let gi = 0;
  for (let i = 0; i < img.length && gi < gray.length; i += 16) {
    gray[gi++] = Math.round(0.299 * img[i] + 0.587 * img[i + 1] + 0.114 * img[i + 2]);
  }
  return gray;
}

export const ReviewPanel: React.FC<ReviewPanelProps> = ({
  study,
  apiOnline,
  onStudyChange,
  onGoToReport,
}) => {
  const [plane, setPlane] = useState<ViewPlane>('axial');
  const [preset, setPreset] = useState<WindowPreset>('lung');
  const [sliceIndex, setSliceIndex] = useState<number>(92);
  const [zoom, setZoom] = useState<number>(1);
  const [panMode, setPanMode] = useState<boolean>(false);
  const [pan, setPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [dragging, setDragging] = useState<boolean>(false);
  const [dragOrigin, setDragOrigin] = useState<{ x: number; y: number }>({ x: 0, y: 0 });

  const [selectedFindingId, setSelectedFindingId] = useState<string | null>(null);
  const [showOverlay, setShowOverlay] = useState<boolean>(true);
  const [showGradCam, setShowGradCam] = useState<boolean>(false);
  const [gradCamMatrix, setGradCamMatrix] = useState<number[][] | null>(null);
  const [gradCamNote, setGradCamNote] = useState<string | null>(null);

  const [uploadError, setUploadError] = useState<string | null>(null);
  const [actionMessage, setActionMessage] = useState<string | null>(null);
  const [isBusy, setIsBusy] = useState<boolean>(false);
  const [sliceStats, setSliceStats] = useState<SliceStats>({
    minIntensity: 0,
    maxIntensity: 0,
    meanIntensity: 0,
    histogram: [],
  });

  const mainCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const thumbRefs = useRef<(HTMLCanvasElement | null)[]>([]);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const maxSlices = study
    ? plane === 'axial'
      ? study.sliceCount
      : 512
    : 196;

  // Render main canvas + real histogram stats
  useEffect(() => {
    const canvas = mainCanvasRef.current;
    if (!canvas || !study) return;
    const gray = renderCTSliceToCanvas(
      canvas,
      plane,
      sliceIndex,
      maxSlices,
      preset,
      zoom,
      pan,
      study.findings,
      selectedFindingId,
      showOverlay,
      gradCamMatrix,
      showGradCam
    );
    setSliceStats(computeSliceHistogramAndStats(gray, 12));
  }, [study, plane, sliceIndex, maxSlices, preset, zoom, pan, selectedFindingId, showOverlay, gradCamMatrix, showGradCam]);

  // Render 7 thumbnail slices around current slice
  const thumbOffsets = [-12, -8, -4, 0, 4, 8, 12];
  useEffect(() => {
    if (!study) return;
    thumbOffsets.forEach((offset, idx) => {
      const c = thumbRefs.current[idx];
      if (!c) return;
      const targetSlice = Math.min(maxSlices - 1, Math.max(0, sliceIndex + offset));
      renderCTSliceToCanvas(
        c,
        plane,
        targetSlice,
        maxSlices,
        preset,
        1,
        { x: 0, y: 0 },
        study.findings,
        selectedFindingId,
        showOverlay,
        null,
        false
      );
    });
  }, [study, plane, sliceIndex, maxSlices, preset, selectedFindingId, showOverlay]);

  const handleLoadSample = () => {
    setUploadError(null);
    setActionMessage('Loaded synthetic sample scan. Run detection to inspect candidate nodules.');
    setGradCamMatrix(null);
    setGradCamNote(null);
    setShowGradCam(false);
    setSelectedFindingId(null);
    setSliceIndex(92);
    setZoom(1);
    setPan({ x: 0, y: 0 });
    onStudyChange(() => createSyntheticSampleStudy());
  };

  const handleUploadDicom = async (file: File) => {
    setUploadError(null);
    setActionMessage(null);
    setIsBusy(true);
    try {
      const form = new FormData();
      form.append('file', file);
      const res = await fetch(`${API_BASE}/dicom/upload`, {
        method: 'POST',
        body: form,
      });
      const contentType = res.headers.get('content-type') || '';
      if (!contentType.includes('application/json')) {
        throw new Error('Backend offline or unreachable — cannot upload DICOM.');
      }
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || `Upload rejected (HTTP ${res.status})`);
      }
      const newStudy: StudyReviewState = {
        studyId: data.study_id,
        patientId: data.study_id,
        isSynthetic: Boolean(data.is_synthetic),
        sliceCount: data.qc?.slice_count || 1,
        qcStatus: data.qc?.status || 'PASS',
        qcFindings: data.qc?.findings || [],
        findings: [],
        detectionRun: false,
        lungRads: '',
        clinicianName: '',
        clinicianNotes: '',
        signedOff: false,
        signedOffAt: null,
      };
      onStudyChange(() => newStudy);
      setSelectedFindingId(null);
      setSliceIndex(Math.floor(newStudy.sliceCount / 2));
      setActionMessage(data.message || 'DICOM study uploaded and QC passed.');
    } catch (err: any) {
      // Never turn a rejected upload into a simulated study
      setUploadError(err?.message || 'Upload failed.');
    } finally {
      setIsBusy(false);
    }
  };

  const handleRunDetection = async () => {
    if (!study) return;
    setUploadError(null);
    setActionMessage(null);

    if (study.isSynthetic) {
      const sampleFindings = getSyntheticSampleFindings();
      onStudyChange((prev) => (prev ? { ...prev, findings: sampleFindings, detectionRun: true } : prev));
      setSelectedFindingId(sampleFindings[0]?.nodule_id || null);
      if (sampleFindings[0]) setSliceIndex(sampleFindings[0].center_zyx[0]);
      setActionMessage('Loaded synthetic sample candidates. Click a finding to review.');
      return;
    }

    if (apiOnline === false) {
      setActionMessage('Backend offline — detection unavailable. Connect the FastAPI backend or load the Synthetic Sample.');
      return;
    }

    setIsBusy(true);
    try {
      const res = await fetch(`${API_BASE}/nodules/${encodeURIComponent(study.studyId)}`);
      const contentType = res.headers.get('content-type') || '';
      if (!contentType.includes('application/json')) {
        throw new Error('Backend offline — detection unavailable.');
      }
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || 'Detection request failed.');
      }
      const mapped: ReviewFinding[] = (data.nodules || []).map((n: any) => ({
        ...n,
        confidence: typeof n.confidence === 'number' ? n.confidence : null,
        decision: 'PENDING',
      }));
      onStudyChange((prev) => (prev ? { ...prev, findings: mapped, detectionRun: true } : prev));
      if (mapped[0]) {
        setSelectedFindingId(mapped[0].nodule_id);
        setSliceIndex(mapped[0].center_zyx[0]);
      }
      setActionMessage(
        mapped.length > 0
          ? `Found ${mapped.length} candidate nodule(s). Review each finding below.`
          : 'No candidate nodules returned for this study.'
      );
    } catch (err: any) {
      setActionMessage(err?.message || 'Backend offline — detection unavailable.');
    } finally {
      setIsBusy(false);
    }
  };

  const handleSelectFinding = (f: ReviewFinding) => {
    setSelectedFindingId(f.nodule_id);
    setGradCamMatrix(null);
    setGradCamNote(null);
    setShowGradCam(false);
    const targetSlice =
      plane === 'axial' ? f.center_zyx[0] : plane === 'coronal' ? f.center_zyx[1] : f.center_zyx[2];
    setSliceIndex(Math.min(maxSlices - 1, Math.max(0, targetSlice)));
  };

  const handleDecision = (noduleId: string, decision: FindingDecision) => {
    onStudyChange((prev) => {
      if (!prev) return prev;
      return {
        ...prev,
        signedOff: false,
        findings: prev.findings.map((f) => (f.nodule_id === noduleId ? { ...f, decision } : f)),
      };
    });
  };

  const handleToggleGradCam = async () => {
    if (!selectedFindingId) return;
    if (showGradCam) {
      setShowGradCam(false);
      return;
    }
    if (apiOnline === false) {
      setGradCamNote('Backend offline — Grad-CAM unavailable.');
      return;
    }
    setIsBusy(true);
    setGradCamNote(null);
    try {
      const res = await fetch(`${API_BASE}/xai/${encodeURIComponent(selectedFindingId)}/gradcam3d`);
      const contentType = res.headers.get('content-type') || '';
      if (!contentType.includes('application/json')) {
        throw new Error('Backend offline — Grad-CAM unavailable.');
      }
      const data = await res.json();
      if (!res.ok || !Array.isArray(data.heatmap_matrix)) {
        throw new Error(data.detail || 'Grad-CAM unavailable for this finding.');
      }
      setGradCamMatrix(data.heatmap_matrix);
      setShowGradCam(true);
      if (data.is_placeholder || study?.isSynthetic) {
        setGradCamNote('Synthetic / placeholder Grad-CAM overlay (research use only).');
      }
    } catch (err: any) {
      setGradCamNote(err?.message || 'Backend offline — Grad-CAM unavailable.');
    } finally {
      setIsBusy(false);
    }
  };

  const handleResetView = useCallback(() => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
    setPanMode(false);
  }, []);

  const selectedFinding = study?.findings.find((f) => f.nodule_id === selectedFindingId) || null;
  const allReviewed =
    Boolean(study) &&
    study!.findings.length > 0 &&
    study!.findings.every((f) => f.decision !== 'PENDING');

  const nextActionText = !study
    ? 'Step 1: Load Sample Scan or Upload DICOM'
    : !study.detectionRun
      ? 'Step 2–3: Inspect slices & Run Detection'
      : !allReviewed
        ? 'Step 4: Accept or Reject every finding'
        : 'Step 5: Proceed to Report & Sign-off';

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '16px', padding: '20px 24px', maxWidth: '1500px', margin: '0 auto' }}>
      {/* Top Toolbar */}
      <div className="clinical-card" style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: '12px', padding: '14px 18px' }}>
        <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: '10px' }}>
          <button type="button" className="clinical-btn clinical-btn-primary" onClick={handleLoadSample} disabled={isBusy}>
            <Scan size={16} />
            Load Sample Scan
          </button>

          <input
            ref={fileInputRef}
            type="file"
            accept=".zip,.dcm"
            style={{ display: 'none' }}
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) handleUploadDicom(f);
              e.target.value = '';
            }}
          />
          <button
            type="button"
            className="clinical-btn"
            onClick={() => fileInputRef.current?.click()}
            disabled={isBusy}
          >
            <Upload size={16} />
            Upload DICOM
          </button>

          <span
            style={{
              padding: '6px 12px',
              borderRadius: '9999px',
              fontSize: '14px',
              fontWeight: 600,
              background: study?.qcStatus === 'PASS' ? 'rgba(16, 185, 129, 0.16)' : 'rgba(148, 163, 184, 0.14)',
              color: study?.qcStatus === 'PASS' ? '#34d399' : '#cbd5e1',
              border: '1px solid rgba(255,255,255,0.1)',
            }}
          >
            QC: {study ? study.qcStatus : 'Not available'}
          </span>
        </div>

        {/* Plane & Window Presets + Zoom/Pan/Reset */}
        <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: '10px' }}>
          <div className="pill-nav">
            {(['axial', 'coronal', 'sagittal'] as ViewPlane[]).map((p) => (
              <button
                key={p}
                type="button"
                className={`pill-tab${plane === p ? ' active' : ''}`}
                style={{ padding: '6px 12px', textTransform: 'capitalize' }}
                onClick={() => {
                  setPlane(p);
                  setSliceIndex(p === 'axial' ? Math.floor((study?.sliceCount || 196) / 2) : 256);
                }}
              >
                {p}
              </button>
            ))}
          </div>

          <div className="pill-nav">
            {(['lung', 'mediastinum', 'bone'] as WindowPreset[]).map((wp) => (
              <button
                key={wp}
                type="button"
                className={`pill-tab${preset === wp ? ' active' : ''}`}
                style={{ padding: '6px 12px', textTransform: 'capitalize' }}
                onClick={() => setPreset(wp)}
              >
                {wp}
              </button>
            ))}
          </div>

          <button type="button" className="clinical-btn" title="Zoom In" onClick={() => setZoom((z) => Math.min(3, +(z + 0.25).toFixed(2)))}>
            <ZoomIn size={16} />
          </button>
          <button type="button" className="clinical-btn" title="Zoom Out" onClick={() => setZoom((z) => Math.max(0.5, +(z - 0.25).toFixed(2)))}>
            <ZoomOut size={16} />
          </button>
          <button
            type="button"
            className={`clinical-btn${panMode ? ' clinical-btn-primary' : ''}`}
            title="Pan"
            onClick={() => setPanMode((p) => !p)}
          >
            <Move size={16} />
            Pan
          </button>
          <button type="button" className="clinical-btn" title="Reset View" onClick={handleResetView}>
            <RotateCcw size={16} />
            Reset
          </button>
        </div>
      </div>

      {/* Next Action Bar & Error/Info Messages */}
      <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: '12px', padding: '10px 16px', borderRadius: '14px', background: 'rgba(2, 132, 199, 0.12)', border: '1px solid rgba(56, 189, 248, 0.3)' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px', fontSize: '14px', fontWeight: 600, color: '#e0f2fe' }}>
          <FileCheck2 size={18} color="#38bdf8" />
          <span>Next Action: {nextActionText}</span>
        </div>
        {allReviewed && (
          <button type="button" className="clinical-btn clinical-btn-primary" onClick={onGoToReport}>
            Go to Report & Sign-off
            <ArrowRight size={16} />
          </button>
        )}
      </div>

      {uploadError && (
        <div style={{ padding: '12px 16px', borderRadius: '14px', background: 'rgba(244, 63, 94, 0.15)', border: '1px solid rgba(244, 63, 94, 0.45)', color: '#fecdd3', display: 'flex', alignItems: 'center', gap: '10px', fontSize: '14px' }}>
          <AlertTriangle size={18} color="#fb7185" />
          <span>Upload rejected: {uploadError}</span>
        </div>
      )}

      {actionMessage && (
        <div style={{ padding: '10px 16px', borderRadius: '12px', background: 'rgba(15, 23, 42, 0.9)', border: '1px solid rgba(148, 163, 184, 0.25)', color: '#e2e8f0', fontSize: '14px' }}>
          {actionMessage}
        </div>
      )}

      {/* 3-Column Working Layout */}
      <div style={{ display: 'grid', gridTemplateColumns: 'minmax(270px, 320px) minmax(420px, 1fr) minmax(270px, 320px)', gap: '16px', alignItems: 'start' }}>
        {/* LEFT COLUMN: Findings */}
        <section className="clinical-card" style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
            <h2 style={{ margin: 0, fontSize: '18px' }}>Findings</h2>
            <span style={{ fontSize: '14px', color: 'var(--text-muted)' }}>
              {study ? `${study.findings.length} total` : 'No scan'}
            </span>
          </div>

          <button
            type="button"
            className="clinical-btn clinical-btn-primary"
            disabled={!study || isBusy}
            onClick={handleRunDetection}
          >
            <Crosshair size={16} />
            Run Detection
          </button>

          {study && study.qcFindings.length > 0 && (
            <div className="clinical-card-compact" style={{ fontSize: '14px' }}>
              <div style={{ fontWeight: 700, marginBottom: '6px', color: '#cbd5e1' }}>Quality Check</div>
              <ul style={{ margin: 0, paddingLeft: '18px', color: '#94a3b8', display: 'flex', flexDirection: 'column', gap: '4px' }}>
                {study.qcFindings.map((item, i) => (
                  <li key={i}>{item}</li>
                ))}
              </ul>
            </div>
          )}

          {!study && (
            <p style={{ margin: 0, color: 'var(--text-muted)', fontSize: '14px' }}>
              Load the synthetic sample scan or upload a DICOM study to begin.
            </p>
          )}

          {study && study.detectionRun && study.findings.length === 0 && (
            <p style={{ margin: 0, color: 'var(--text-muted)', fontSize: '14px' }}>
              No candidate nodules found.
            </p>
          )}

          <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
            {study?.findings.map((f) => {
              const isSelected = f.nodule_id === selectedFindingId;
              return (
                <div
                  key={f.nodule_id}
                  onClick={() => handleSelectFinding(f)}
                  className="clinical-card-compact"
                  style={{
                    cursor: 'pointer',
                    border: isSelected ? '1px solid #38bdf8' : '1px solid var(--border-subtle)',
                    background: isSelected ? 'rgba(2, 132, 199, 0.14)' : 'var(--bg-elevated)',
                    display: 'flex',
                    flexDirection: 'column',
                    gap: '8px',
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <strong style={{ fontSize: '15px' }}>{f.nodule_id}</strong>
                    <span
                      style={{
                        fontSize: '12px',
                        fontWeight: 700,
                        padding: '2px 8px',
                        borderRadius: '9999px',
                        background:
                          f.decision === 'ACCEPTED'
                            ? 'rgba(16, 185, 129, 0.2)'
                            : f.decision === 'REJECTED'
                              ? 'rgba(244, 63, 94, 0.2)'
                              : 'rgba(245, 158, 11, 0.2)',
                        color:
                          f.decision === 'ACCEPTED'
                            ? '#34d399'
                            : f.decision === 'REJECTED'
                              ? '#fb7185'
                              : '#fbbf24',
                      }}
                    >
                      {f.decision}
                    </span>
                  </div>

                  <div style={{ fontSize: '14px', color: '#cbd5e1' }}>
                    {f.lobe || 'Lobe: Not available'}
                  </div>

                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '14px', color: '#94a3b8' }}>
                    <span>Diameter: {formatMetric(f.diameter_mm, 'mm')}</span>
                    <span>Conf: {formatConfidence(f.confidence)}</span>
                  </div>

                  <div style={{ display: 'flex', gap: '8px', marginTop: '4px' }} onClick={(e) => e.stopPropagation()}>
                    <button
                      type="button"
                      className="clinical-btn"
                      style={{
                        flex: 1,
                        padding: '6px 10px',
                        background: f.decision === 'ACCEPTED' ? 'rgba(16, 185, 129, 0.24)' : undefined,
                        borderColor: f.decision === 'ACCEPTED' ? '#10b981' : undefined,
                      }}
                      onClick={() => handleDecision(f.nodule_id, 'ACCEPTED')}
                    >
                      <Check size={15} />
                      Accept
                    </button>
                    <button
                      type="button"
                      className="clinical-btn"
                      style={{
                        flex: 1,
                        padding: '6px 10px',
                        background: f.decision === 'REJECTED' ? 'rgba(244, 63, 94, 0.24)' : undefined,
                        borderColor: f.decision === 'REJECTED' ? '#f43f5e' : undefined,
                      }}
                      onClick={() => handleDecision(f.nodule_id, 'REJECTED')}
                    >
                      <X size={15} />
                      Reject
                    </button>
                  </div>
                </div>
              );
            })}
          </div>

          {/* Overlay & Grad-CAM toggles */}
          <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
            <button
              type="button"
              className={`clinical-btn${showOverlay ? ' clinical-btn-primary' : ''}`}
              style={{ flex: 1 }}
              disabled={!study}
              onClick={() => setShowOverlay((s) => !s)}
            >
              <Layers size={15} />
              Overlay
            </button>
            <button
              type="button"
              className={`clinical-btn${showGradCam ? ' clinical-btn-primary' : ''}`}
              style={{ flex: 1 }}
              disabled={!selectedFindingId || isBusy}
              onClick={handleToggleGradCam}
            >
              <Flame size={15} />
              Grad-CAM
            </button>
          </div>
          {gradCamNote && (
            <div style={{ fontSize: '14px', color: '#fbbf24' }}>{gradCamNote}</div>
          )}
        </section>

        {/* CENTER COLUMN: Slice Thumbnails + Large CT Viewer */}
        <section className="clinical-card" style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <h2 style={{ margin: 0, fontSize: '18px', textTransform: 'capitalize' }}>
              {plane} CT Viewer
            </h2>
            <span style={{ fontSize: '14px', color: 'var(--text-muted)' }}>
              Slice {sliceIndex + 1} / {maxSlices} · Zoom {(zoom * 100).toFixed(0)}%
            </span>
          </div>

          {!study ? (
            <div style={{ height: '440px', display: 'flex', alignItems: 'center', justifyContent: 'center', borderRadius: '14px', background: '#070c16', border: '1px dashed var(--border-strong)', color: 'var(--text-muted)', fontSize: '15px' }}>
              No CT study loaded. Click "Load Sample Scan" or "Upload DICOM" above.
            </div>
          ) : (
            <div style={{ display: 'flex', gap: '12px', alignItems: 'stretch' }}>
              {/* Slice Thumbnails */}
              <div style={{ display: 'flex', flexDirection: 'column', gap: '6px', width: '76px' }}>
                {thumbOffsets.map((offset, idx) => {
                  const targetSlice = Math.min(maxSlices - 1, Math.max(0, sliceIndex + offset));
                  const isCurrent = offset === 0;
                  return (
                    <button
                      key={offset}
                      type="button"
                      onClick={() => setSliceIndex(targetSlice)}
                      style={{
                        padding: '2px',
                        borderRadius: '8px',
                        border: isCurrent ? '2px solid #38bdf8' : '1px solid var(--border-subtle)',
                        background: '#050810',
                        cursor: 'pointer',
                      }}
                    >
                      <canvas
                        ref={(el) => {
                          thumbRefs.current[idx] = el;
                        }}
                        width={64}
                        height={52}
                        style={{ display: 'block', width: '100%', borderRadius: '6px' }}
                      />
                    </button>
                  );
                })}
              </div>

              {/* Large CT Canvas */}
              <div style={{ flex: 1, display: 'flex', flexDirection: 'column', gap: '10px' }}>
                <canvas
                  ref={mainCanvasRef}
                  width={520}
                  height={440}
                  style={{
                    width: '100%',
                    height: 'auto',
                    borderRadius: '14px',
                    border: '1px solid var(--border-strong)',
                    cursor: panMode ? (dragging ? 'grabbing' : 'grab') : 'crosshair',
                    background: '#050810',
                  }}
                  onMouseDown={(e) => {
                    if (!panMode) return;
                    setDragging(true);
                    setDragOrigin({ x: e.clientX - pan.x, y: e.clientY - pan.y });
                  }}
                  onMouseMove={(e) => {
                    if (!panMode || !dragging) return;
                    setPan({ x: e.clientX - dragOrigin.x, y: e.clientY - dragOrigin.y });
                  }}
                  onMouseUp={() => setDragging(false)}
                  onMouseLeave={() => setDragging(false)}
                />

                <input
                  type="range"
                  min={0}
                  max={maxSlices - 1}
                  value={sliceIndex}
                  onChange={(e) => setSliceIndex(Number(e.target.value))}
                  aria-label="Slice selector"
                  style={{ width: '100%' }}
                />
              </div>
            </div>
          )}

          <div style={{ fontSize: '14px', color: '#fbbf24', textAlign: 'center', fontWeight: 600 }}>
            Preliminary, requires clinician review
          </div>
        </section>

        {/* RIGHT COLUMN: Measurements & Histogram */}
        <section className="clinical-card" style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
          <h2 style={{ margin: 0, fontSize: '18px' }}>Measurements</h2>

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '10px' }}>
            <div className="clinical-card-compact">
              <div style={{ fontSize: '14px', color: 'var(--text-muted)' }}>Diameter</div>
              <div className="metric-value" style={{ fontSize: '22px', marginTop: '4px' }}>
                {selectedFinding ? formatMetric(selectedFinding.diameter_mm, 'mm') : 'Not available'}
              </div>
            </div>

            <div className="clinical-card-compact">
              <div style={{ fontSize: '14px', color: 'var(--text-muted)' }}>Volume</div>
              <div className="metric-value" style={{ fontSize: '22px', marginTop: '4px' }}>
                {selectedFinding ? formatMetric(selectedFinding.volume_mm3, 'mm³', 0) : 'Not available'}
              </div>
            </div>

            <div className="clinical-card-compact">
              <div style={{ fontSize: '14px', color: 'var(--text-muted)' }}>Mean HU</div>
              <div className="metric-value" style={{ fontSize: '22px', marginTop: '4px' }}>
                {selectedFinding?.morphometry
                  ? formatMetric(selectedFinding.morphometry.mean_hu, 'HU')
                  : 'Not available'}
              </div>
            </div>

            <div className="clinical-card-compact">
              <div style={{ fontSize: '14px', color: 'var(--text-muted)' }}>Spiculation</div>
              <div className="metric-value" style={{ fontSize: '22px', marginTop: '4px' }}>
                {selectedFinding?.morphometry
                  ? formatMetric(selectedFinding.morphometry.spiculation_index, '', 2)
                  : 'Not available'}
              </div>
            </div>
          </div>

          {/* Real Computed Attenuation Histogram from Active Slice */}
          <div className="clinical-card-compact" style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <strong style={{ fontSize: '15px' }}>Slice Intensity Histogram</strong>
              <span style={{ fontSize: '14px', color: 'var(--text-muted)' }}>
                Mean: {study ? sliceStats.meanIntensity.toFixed(1) : 'Not available'}
              </span>
            </div>

            {!study || sliceStats.histogram.length === 0 ? (
              <div style={{ color: 'var(--text-muted)', fontSize: '14px' }}>Not available</div>
            ) : (
              <>
                <div style={{ display: 'flex', alignItems: 'flex-end', gap: '4px', height: '110px', paddingTop: '8px' }}>
                  {sliceStats.histogram.map((bin, i) => (
                    <div
                      key={i}
                      title={`Bin ${bin.label}: ${bin.count} samples`}
                      style={{
                        flex: 1,
                        height: `${Math.max(4, Math.round(bin.ratio * 100))}%`,
                        background: 'linear-gradient(180deg, #38bdf8 0%, #0284c7 100%)',
                        borderRadius: '4px 4px 0 0',
                      }}
                    />
                  ))}
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '14px', color: 'var(--text-muted)' }}>
                  <span>Min: {sliceStats.minIntensity}</span>
                  <span>Max: {sliceStats.maxIntensity}</span>
                </div>
              </>
            )}
          </div>
        </section>
      </div>
    </div>
  );
};
