import React, { useEffect, useRef, useState } from 'react';
import { Upload, Sparkles, Loader2, FolderOpen, Layers } from 'lucide-react';
import { ReferenceCard, ReferenceStateBlock } from './ui/ReferenceCard';
import { api, getApiBase, getApiHeaders, parseJsonResponse, trackedFetch } from '../services/api';

export interface IntakeExampleItem {
  filename: string;
  seriesuid?: string;
  subset?: string;
  split?: string;
}

export interface IntakeCardProps {
  onStudyLoaded: (studyId: string, filename?: string) => void;
}

export function formatFileSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return '0 B';
  if (bytes < 1024) return `${Math.round(bytes)} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function formatSelectedFileLine(filename: string, bytes: number): string {
  return `→ ${filename} (${formatFileSize(bytes)})`;
}

export const IntakeCard: React.FC<IntakeCardProps> = ({ onStudyLoaded }) => {
  const [file, setFile] = useState<File | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [isDetecting, setIsDetecting] = useState(false);
  const [isExampleLoading, setIsExampleLoading] = useState(false);
  const [isDemoLoading, setIsDemoLoading] = useState(false);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [exampleList, setExampleList] = useState<IntakeExampleItem[]>([]);
  const [selectedExample, setSelectedExample] = useState<string>('');
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    const base = getApiBase();
    fetch(`${base}/examples`, { headers: getApiHeaders() })
      .then((r) => (r.ok ? parseJsonResponse<{ examples?: IntakeExampleItem[] }>(r) : null))
      .then((data) => {
        if (data && Array.isArray(data.examples) && data.examples.length > 0) {
          setExampleList(data.examples);
          setSelectedExample(data.examples[0].filename);
        }
      })
      .catch(() => {});
  }, []);

  const handleFileDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragOver(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      setFile(e.dataTransfer.files[0]);
      setErrorMsg(null);
      setStatusMessage(null);
    }
  };

  const handleFileSelect = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      setFile(e.target.files[0]);
      setErrorMsg(null);
      setStatusMessage(null);
    }
  };

  const handleLoadExample = async () => {
    setIsExampleLoading(true);
    setErrorMsg(null);
    setStatusMessage('Fetching verified research example scans…');
    try {
      const base = getApiBase();
      let list = exampleList;
      if (list.length === 0) {
        const exRes = await trackedFetch(`${base}/examples`, { headers: getApiHeaders() });
        if (!exRes.ok) throw new Error(`Failed to list example scans (HTTP ${exRes.status})`);
        const exData = await parseJsonResponse<{ examples?: IntakeExampleItem[]; message?: string }>(exRes);
        if (!exData.examples || exData.examples.length === 0) {
          throw new Error(exData.message || 'No example scans available under LUNA16_DATA_DIR.');
        }
        list = exData.examples;
        setExampleList(list);
        setSelectedExample(list[0].filename);
      }

      const targetScan = list.find((item) => item.filename === selectedExample) || list[0];
      setStatusMessage(`Loading ${targetScan.filename}…`);
      const postRes = await trackedFetch(`${base}/examples`, {
        method: 'POST',
        headers: getApiHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ filename: targetScan.filename }),
      });
      const postData = await parseJsonResponse<{ study_id?: string; job_id?: string; detail?: string }>(postRes);
      if (!postRes.ok) {
        throw new Error(postData.detail || `Failed to load example scan (HTTP ${postRes.status})`);
      }

      if (postData.job_id) {
        setStatusMessage(`Running triage detection on ${targetScan.filename}…`);
        for (let attempt = 0; attempt < 25; attempt++) {
          await new Promise((r) => setTimeout(r, 400));
          const jobRes = await trackedFetch(`${base}/jobs/${encodeURIComponent(postData.job_id)}`, {
            headers: getApiHeaders(),
          }).catch(() => null);
          if (jobRes && jobRes.ok) {
            const jobData = await parseJsonResponse<{ status?: string }>(jobRes).catch(() => null);
            if (jobData?.status === 'TRIAGE_COMPLETED' || jobData?.status === 'FULL_COMPLETED' || jobData?.status === 'FAILED') {
              break;
            }
          }
        }
      }

      setStatusMessage(`Loaded ${targetScan.filename} (${postData.study_id || 'study ready'})`);
      if (postData.study_id) {
        onStudyLoaded(postData.study_id, targetScan.filename);
      }
    } catch (err: any) {
      setStatusMessage(null);
      setErrorMsg(err?.message || 'Unable to load example scan.');
    } finally {
      setIsExampleLoading(false);
    }
  };

  const handleLoadDemoCases = async () => {
    setIsDemoLoading(true);
    setErrorMsg(null);
    setStatusMessage('Loading synthetic demo studies…');
    try {
      const data = await api.seedDemoCases();
      const firstId = Array.isArray(data?.study_ids) && data.study_ids.length > 0 ? data.study_ids[0] : 'CASE-DEMO-LIDC-0087';
      setStatusMessage(`Loaded demo cohort (${firstId})`);
      onStudyLoaded(firstId, 'SYNTHETIC_DEMO');
    } catch (err: any) {
      setStatusMessage(null);
      setErrorMsg(err?.message || 'Unable to load demo studies.');
    } finally {
      setIsDemoLoading(false);
    }
  };

  const handleUploadStudy = async (endpoint: '/dicom/upload' | '/detect-nodules') => {
    if (!file) return;
    if (endpoint === '/dicom/upload') {
      setIsUploading(true);
      setStatusMessage('Running DICOM intake & 10-point QC gate…');
    } else {
      setIsDetecting(true);
      setStatusMessage('Running intake & volumetric nodule detection…');
    }
    setErrorMsg(null);

    const formData = new FormData();
    formData.append('file', file);

    try {
      const base = getApiBase();
      const response = await trackedFetch(`${base}${endpoint}`, {
        method: 'POST',
        headers: getApiHeaders(),
        body: formData,
      });

      if (!response.ok) {
        if (response.status === 413) {
          throw new Error(
            'Upload limit exceeded (HTTP 413). Quick tunnels limit uploads to 100 MB — use LOAD EXAMPLE SCAN for full CT volumes.'
          );
        }
        const errData = await parseJsonResponse<{ detail?: string }>(response).catch(() => null);
        throw new Error(errData?.detail || `Request failed with HTTP ${response.status}`);
      }

      const data = await parseJsonResponse<{ study_id?: string }>(response);
      setStatusMessage(`Ingested ${file.name}${data.study_id ? ` (${data.study_id})` : ''}`);
      if (data.study_id) {
        onStudyLoaded(data.study_id, file.name);
      }
    } catch (err: any) {
      setStatusMessage(null);
      setErrorMsg(err?.message || 'An error occurred during study upload.');
    } finally {
      setIsUploading(false);
      setIsDetecting(false);
    }
  };

  const busy = isUploading || isDetecting || isExampleLoading || isDemoLoading;

  return (
    <ReferenceCard sectionLabel="01 · INTAKE" heading="Submit Imaging">
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={handleFileDrop}
        onClick={() => !busy && fileInputRef.current?.click()}
        role="button"
        tabIndex={0}
        aria-label="Drop CT study (DICOM zip or MHD+RAW)"
        onKeyDown={(e) => {
          if ((e.key === 'Enter' || e.key === ' ') && !busy) {
            e.preventDefault();
            fileInputRef.current?.click();
          }
        }}
        style={{
          border: `1px dashed ${dragOver ? 'var(--accent-cyan)' : 'var(--border-card)'}`,
          borderRadius: 'var(--radius-sm)',
          backgroundColor: dragOver ? 'var(--bg-hover)' : 'rgba(6, 11, 18, 0.55)',
          padding: '16px 14px',
          textAlign: 'center',
          cursor: busy ? 'not-allowed' : 'pointer',
          transition: 'border-color 140ms ease, background-color 140ms ease',
        }}
      >
        <input
          type="file"
          ref={fileInputRef}
          onChange={handleFileSelect}
          accept=".zip,.dcm,.tar.gz,.mhd,.raw"
          style={{ display: 'none' }}
        />
        <Upload size={20} style={{ color: 'var(--accent-cyan)', margin: '0 auto 8px' }} />
        <div style={{ fontSize: '13px', fontWeight: 500, color: 'var(--text-primary)' }}>
          Drop CT study (DICOM zip or MHD+RAW)
        </div>
        <div
          style={{
            fontFamily: 'var(--font-mono)',
            fontSize: '10px',
            color: 'var(--text-muted)',
            marginTop: '6px',
            letterSpacing: '0.04em',
          }}
        >
          Formats: .zip (DICOM series), .dcm, .mhd+.raw, .tar.gz
        </div>
      </div>

      {file && (
        <div
          style={{
            fontFamily: 'var(--font-mono)',
            fontSize: '11px',
            color: 'var(--accent-cyan)',
            backgroundColor: 'rgba(34, 211, 238, 0.06)',
            border: '1px solid rgba(34, 211, 238, 0.25)',
            borderRadius: 'var(--radius-sm)',
            padding: '7px 10px',
            wordBreak: 'break-word',
          }}
        >
          {formatSelectedFileLine(file.name, file.size)}
        </div>
      )}

      {exampleList.length > 0 && (
        <div>
          <label
            htmlFor="intake-example-select"
            style={{
              display: 'block',
              fontFamily: 'var(--font-mono)',
              fontSize: '10px',
              textTransform: 'uppercase',
              letterSpacing: '0.12em',
              color: 'var(--text-muted)',
              marginBottom: '5px',
            }}
          >
            Verified LUNA16 Scan
          </label>
          <select
            id="intake-example-select"
            value={selectedExample || exampleList[0].filename}
            onChange={(e) => setSelectedExample(e.target.value)}
            disabled={busy}
            style={{
              width: '100%',
              fontFamily: 'var(--font-mono)',
              fontSize: '11px',
            }}
          >
            {exampleList.slice(0, 20).map((ex) => (
              <option key={ex.filename} value={ex.filename}>
                [{(ex.split || 'unknown').toUpperCase()}] {ex.subset ? `${ex.subset}/` : ''}{ex.filename}
              </option>
            ))}
          </select>
        </div>
      )}

      <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
        <button
          type="button"
          className="ref-btn-cyan"
          onClick={() => fileInputRef.current?.click()}
          disabled={busy}
        >
          <FolderOpen size={13} />
          <span>CHOOSE FILE</span>
        </button>

        <button
          type="button"
          className="ref-btn-amber-outline"
          onClick={handleLoadExample}
          disabled={busy}
        >
          {isExampleLoading ? <Loader2 size={13} className="ref-spin" /> : <Sparkles size={13} />}
          <span>{isExampleLoading ? 'LOADING EXAMPLE…' : 'LOAD EXAMPLE SCAN'}</span>
        </button>

        <button
          type="button"
          className="ref-btn-ghost"
          onClick={handleLoadDemoCases}
          disabled={busy}
          style={{ width: '100%', fontSize: '10px' }}
        >
          {isDemoLoading ? <Loader2 size={12} className="ref-spin" /> : <Layers size={12} />}
          <span>{isDemoLoading ? 'LOADING DEMO…' : 'LOAD DEMO MODE CASES'}</span>
        </button>

        {file && (
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '8px', marginTop: '2px' }}>
            <button
              type="button"
              className="ref-btn-ghost"
              onClick={() => handleUploadStudy('/dicom/upload')}
              disabled={busy}
            >
              {isUploading ? 'UPLOADING…' : 'RUN QC GATE'}
            </button>
            <button
              type="button"
              className="ref-btn-ghost"
              onClick={() => handleUploadStudy('/detect-nodules')}
              disabled={busy}
            >
              {isDetecting ? 'ANALYZING…' : 'RUN DETECTION'}
            </button>
          </div>
        )}
      </div>

      {busy && statusMessage && (
        <ReferenceStateBlock variant="loading" message={statusMessage} />
      )}
      {!busy && errorMsg && (
        <ReferenceStateBlock variant="error" message={errorMsg} />
      )}
      {!busy && !errorMsg && statusMessage && (
        <div
          style={{
            fontFamily: 'var(--font-mono)',
            fontSize: '11px',
            color: 'var(--accent-green)',
            padding: '8px 10px',
            borderRadius: 'var(--radius-sm)',
            backgroundColor: 'var(--status-pass-bg)',
            border: '1px solid var(--status-pass-border)',
          }}
        >
          {statusMessage}
        </div>
      )}
    </ReferenceCard>
  );
};
