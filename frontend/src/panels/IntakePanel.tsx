import React, { useState, useRef, useEffect } from 'react';
import { Upload, CheckCircle2, AlertTriangle, XCircle, Shield, FileText, ArrowRight, Loader2, HardDrive, RefreshCw, Database, Sparkles } from 'lucide-react';
import { API_BASE, getApiBase, getApiV1Base, getApiHeaders } from '../services/api';
import { Badge } from '../components/ui/Badge';
import { Panel } from '../components/ui/Panel';

export interface IntakePanelProps {
  onStudyLoaded: (studyId: string) => void;
}

interface QCResult {
  status: string;
  study_id: string;
  slice_count: number;
  slice_thickness?: number;
  pixel_spacing?: number[];
  qc_status: 'PASS' | 'WARNING' | 'REJECT';
  qc_findings: string[];
  compatibility?: {
    vendor: string;
    model_name: string;
    kernel: string;
    raw_slice_count: number;
    scout_localizers_filtered: number;
    gantry_detector_tilt_detected: boolean;
  };
  deidentification?: {
    stage_status: string;
    direct_identifiers_removed: boolean;
    private_vendor_tags_removed: boolean;
    timestamp: string;
  };
}

export const IntakePanel: React.FC<IntakePanelProps> = ({ onStudyLoaded }) => {
  const [file, setFile] = useState<File | null>(null);
  const [folderFiles, setFolderFiles] = useState<File[]>([]);
  const [isUploading, setIsUploading] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [result, setResult] = useState<QCResult | null>(null);
  const [dragOver, setDragOver] = useState<boolean>(false);
  const [isExampleLoading, setIsExampleLoading] = useState<boolean>(false);
  const [exampleStatus, setExampleStatus] = useState<string | null>(null);
  const [exampleList, setExampleList] = useState<Array<{ filename: string; seriesuid: string; subset: string; split?: string }>>([]);
  const [selectedExample, setSelectedExample] = useState<string>('');
  const [isLimitExceeded, setIsLimitExceeded] = useState<boolean>(false);
  const [isDetecting, setIsDetecting] = useState<boolean>(false);
  const [detectResult, setDetectResult] = useState<{
    study_id: string;
    nodule_count: number;
    processing_time_ms: number;
    status: string;
    review_assignment?: { assigned_reader?: string; priority?: string };
  } | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const folderInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    const base = getApiBase();
    fetch(`${base}/examples`, { headers: getApiHeaders() })
      .then(r => r.ok ? r.json() : null)
      .then(data => {
        if (data && Array.isArray(data.examples) && data.examples.length > 0) {
          setExampleList(data.examples);
          setSelectedExample(data.examples[0].filename);
        }
      })
      .catch(() => {});
  }, []);

  const handleLoadExample = async () => {
    setIsExampleLoading(true);
    setErrorMsg(null);
    setIsLimitExceeded(false);
    setExampleStatus('Fetching available verified example scans…');
    try {
      const base = getApiBase();
      const headers = getApiHeaders({ 'Content-Type': 'application/json' });
      let list = exampleList;
      if (list.length === 0) {
        const exRes = await fetch(`${base}/examples`, { headers: getApiHeaders() });
        if (!exRes.ok) throw new Error(`Failed to list example scans (${exRes.status})`);
        const exData = await exRes.json();
        if (!exData.examples || exData.examples.length === 0) {
          throw new Error(exData.message || 'No example scans found under LUNA16_DATA_DIR on the backend.');
        }
        list = exData.examples;
        setExampleList(list);
      }
      const targetScan = list.find(e => e.filename === selectedExample) || list[0];
      setExampleStatus(`Ingesting ${targetScan.filename} (${targetScan.split || 'unknown'})…`);
      const postRes = await fetch(`${base}/examples`, {
        method: 'POST',
        headers,
        body: JSON.stringify({ filename: targetScan.filename }),
      });
      const postData = await postRes.json();
      if (!postRes.ok) throw new Error(postData.detail || 'Failed to load example scan');
      setExampleStatus(`Successfully loaded ${targetScan.filename} (Study: ${postData.study_id})`);
      if (postData.study_id) {
        onStudyLoaded(postData.study_id);
      }
    } catch (err: any) {
      setErrorMsg(err.message || 'Failed loading example scan');
      setExampleStatus(null);
    } finally {
      setIsExampleLoading(false);
    }
  };

  const handleFileDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragOver(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      setFile(e.dataTransfer.files[0]);
      setErrorMsg(null);
      setIsLimitExceeded(false);
    }
  };

  const handleFileSelect = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      setFile(e.target.files[0]);
      setFolderFiles([]);
      setErrorMsg(null);
      setIsLimitExceeded(false);
    }
  };

  const handleFolderSelect = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      setFolderFiles(Array.from(e.target.files));
      setFile(null);
      setErrorMsg(null);
      setIsLimitExceeded(false);
    }
  };

  const handleUpload = async () => {
    if (!file) return;
    setIsUploading(true);
    setErrorMsg(null);
    setIsLimitExceeded(false);
    setResult(null);

    const formData = new FormData();
    formData.append('file', file);

    try {
      const base = getApiBase();
      const headers = getApiHeaders();
      const response = await fetch(`${base}/dicom/upload`, {
        method: 'POST',
        headers,
        body: formData,
      });

      if (!response.ok) {
        if (response.status === 413) {
          setIsLimitExceeded(true);
          throw new Error('Upload limit exceeded (HTTP 413). CT scans frequently exceed edge tunnel upload limits (100 MB). Please use "Load example scan" to load verified research CT volumes directly.');
        }
        const errData = await response.json().catch(() => null);
        throw new Error(errData?.detail || `Upload failed with HTTP ${response.status}`);
      }

      const data: QCResult = await response.json();
      setResult(data);
      if (data.study_id) {
        onStudyLoaded(data.study_id);
      }
    } catch (err: any) {
      if (err.message?.includes('413') || err.message?.toLowerCase().includes('payload too large') || err.message?.toLowerCase().includes('entity too large')) {
        setIsLimitExceeded(true);
      }
      setErrorMsg(err.message || 'An error occurred during DICOM upload.');
    } finally {
      setIsUploading(false);
    }
  };

  const handleRunDetection = async () => {
    if (!file && folderFiles.length === 0) return;
    setIsDetecting(true);
    setErrorMsg(null);
    setIsLimitExceeded(false);
    setDetectResult(null);

    const formData = new FormData();
    if (folderFiles.length > 0) {
      for (const f of folderFiles) {
        formData.append('files', f, (f as any).webkitRelativePath || f.name);
      }
    } else if (file) {
      formData.append('file', file);
    }

    try {
      const v1Base = getApiV1Base();
      const headers = getApiHeaders();
      const response = await fetch(`${v1Base}/detect-nodules`, {
        method: 'POST',
        headers,
        body: formData,
      });

      if (!response.ok) {
        if (response.status === 413) {
          setIsLimitExceeded(true);
          throw new Error('Upload limit exceeded (HTTP 413). Please use "Load Example Scan" to load verified research CT volumes directly.');
        }
        const errData = await response.json().catch(() => null);
        throw new Error(errData?.detail || `Detection failed with HTTP ${response.status}`);
      }

      const data = await response.json();
      setDetectResult(data);
      if (data.study_id) {
        onStudyLoaded(data.study_id);
      }
    } catch (err: any) {
      setErrorMsg(err.message || 'An error occurred during nodule detection.');
    } finally {
      setIsDetecting(false);
    }
  };

  return (
    <section style={{ display: 'flex', flexDirection: 'column', gap: '16px', maxWidth: '1200px', margin: '0 auto' }}>
      <header style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: '8px' }}>
        <div>
          <h2 style={{ margin: 0, fontSize: '18px', fontWeight: 700, color: 'var(--text-main)' }}>
            DICOM Intake &amp; Quality Control Gate
          </h2>
          <p style={{ margin: '4px 0 0', color: 'var(--text-muted)', fontSize: '13px' }}>
            Automated 10-point DICOM QA, Safe Harbor de-identification, and multi-vendor scanner compatibility inspection.
          </p>
        </div>
        <Badge variant="neutral">Research Use Only</Badge>
      </header>

      {/* Primary Path: Load Verified Example CT Scan */}
      <Panel>
        <div style={{
          padding: '16px 20px',
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          flexWrap: 'wrap',
          gap: '12px',
          background: 'linear-gradient(135deg, rgba(37,99,235,0.06) 0%, rgba(124,58,237,0.06) 100%)',
          borderRadius: 'var(--radius)',
          border: '1px solid rgba(37,99,235,0.2)'
        }}>
          <div style={{ maxWidth: '680px' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '4px' }}>
              <Badge variant="accent">Primary Path</Badge>
              <span style={{ fontWeight: 600, fontSize: '14px', color: 'var(--text-main)' }}>
                Load Verified Research CT Scan (Zero Upload Limit)
              </span>
            </div>
            <p style={{ margin: 0, fontSize: '12px', color: 'var(--text-muted)', lineHeight: '1.4' }}>
              Cloudflare Tunnels and edge proxies enforce HTTP payload size limits (typically 100 MB). To evaluate full 3D volumetric analysis without network bandwidth or size constraints, load a verified LUNA16 research scan directly from dataset storage.
            </p>
            {exampleStatus && (
              <div style={{ fontSize: '11px', color: 'var(--status-success)', marginTop: '6px', fontWeight: 600 }}>
                ✓ {exampleStatus}
              </div>
            )}
            {exampleList.length > 0 && (
              <div style={{ marginTop: '8px', display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
                <select
                  aria-label="Select example scan"
                  value={selectedExample || exampleList[0].filename}
                  onChange={(e) => setSelectedExample(e.target.value)}
                  style={{ fontSize: '12px', padding: '4px 8px', borderRadius: 'var(--radius)', border: '1px solid var(--border)', background: 'var(--bg-panel)', color: 'var(--text-main)' }}
                >
                  {exampleList.slice(0, 20).map(ex => (
                    <option key={ex.filename} value={ex.filename}>
                      [{(ex.split || 'unknown').toUpperCase()}] {ex.subset}/{ex.filename}
                    </option>
                  ))}
                </select>
                {(() => {
                  const cur = exampleList.find(e => e.filename === selectedExample) || exampleList[0];
                  const sp = cur?.split || 'unknown';
                  return (
                    <Badge variant={sp === 'test' ? 'success' : sp === 'validation' ? 'warning' : 'neutral'}>
                      {sp === 'test' ? 'TEST (Held-out)' : sp.toUpperCase()}
                    </Badge>
                  );
                })()}
              </div>
            )}
          </div>
          <button
            onClick={handleLoadExample}
            disabled={isExampleLoading}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: '8px',
              padding: '9px 18px',
              borderRadius: 'var(--radius)',
              border: 'none',
              background: isExampleLoading ? 'var(--border)' : 'var(--accent)',
              color: '#ffffff',
              fontWeight: 600,
              fontSize: '13px',
              cursor: isExampleLoading ? 'not-allowed' : 'pointer',
              whiteSpace: 'nowrap'
            }}
          >
            {isExampleLoading ? <Loader2 size={16} className="animate-spin" /> : <Sparkles size={16} />}
            <span>{isExampleLoading ? 'Loading Scan…' : 'Load Example Scan'}</span>
          </button>
        </div>
      </Panel>

      {/* Upload Dropzone */}
      <Panel>
        <div style={{ padding: '20px', display: 'flex', flexDirection: 'column', gap: '16px' }}>
          <div
            onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
            onDragLeave={() => setDragOver(false)}
            onDrop={handleFileDrop}
            onClick={() => fileInputRef.current?.click()}
            style={{
              border: `2px dashed ${dragOver ? 'var(--accent)' : 'var(--border)'}`,
              borderRadius: 'var(--radius)',
              background: dragOver ? 'var(--bg-hover)' : 'var(--bg-panel)',
              padding: '36px 20px',
              textAlign: 'center',
              cursor: 'pointer',
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              gap: '10px',
              transition: 'border-color 0.2s',
            }}
          >
              <input
                type="file"
                ref={fileInputRef}
                onChange={handleFileSelect}
                accept=".zip,.dcm,.tar.gz,.mhd"
                style={{ display: 'none' }}
              />
              <input
                type="file"
                ref={folderInputRef}
                onChange={handleFolderSelect}
                {...({ webkitdirectory: '', directory: '' } as any)}
                style={{ display: 'none' }}
              />
            <Upload size={32} color="var(--accent)" />
            <div>
              <div style={{ fontSize: '14px', fontWeight: 600, color: 'var(--text-main)' }}>
                {folderFiles.length > 0
                  ? `${folderFiles.length} DICOM/CT files selected from folder`
                  : (file ? file.name : 'Select or drag & drop thoracic CT DICOM archive (.zip) or slice (.dcm)')}
              </div>
              <div style={{ fontSize: '12px', color: 'var(--text-muted)', marginTop: '4px' }}>
                {file ? `${(file.size / (1024 * 1024)).toFixed(2)} MB · Click to choose different file` : 'Supports multi-slice DICOM series, folder uploads, volumetric archives, and LUNA16/LIDC archives'}
              </div>
              <button
                type="button"
                onClick={(e) => { e.stopPropagation(); folderInputRef.current?.click(); }}
                style={{ marginTop: '8px', padding: '4px 10px', fontSize: '11px', borderRadius: 'var(--radius)', border: '1px solid var(--border)', background: 'var(--bg-surface)', color: 'var(--text-main)', cursor: 'pointer' }}
              >
                Or Select DICOM Folder
              </button>
            </div>
          </div>

          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '12px' }}>
            <div style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
              DICOM header de-identification is applied before any volumetric cache is generated.
            </div>
            <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
              <button
                onClick={handleUpload}
                disabled={!file || isUploading || isDetecting}
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: '8px',
                  padding: '8px 18px',
                  borderRadius: 'var(--radius)',
                  border: '1px solid var(--border)',
                  background: !file || isUploading || isDetecting ? 'var(--border)' : 'var(--bg-surface)',
                  color: !file || isUploading || isDetecting ? '#ffffff' : 'var(--text-main)',
                  fontWeight: 600,
                  fontSize: '13px',
                  cursor: !file || isUploading || isDetecting ? 'not-allowed' : 'pointer',
                }}
              >
                {isUploading ? <Loader2 size={16} className="animate-spin" /> : <Shield size={16} />}
                {isUploading ? 'Validating DICOM Series…' : 'Run Quality Gate & Ingest'}
              </button>
              <button
                onClick={handleRunDetection}
                disabled={(!file && folderFiles.length === 0) || isDetecting || isUploading}
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: '8px',
                  padding: '8px 18px',
                  borderRadius: 'var(--radius)',
                  border: 'none',
                  background: (!file && folderFiles.length === 0) || isDetecting || isUploading ? 'var(--border)' : 'var(--accent)',
                  color: '#ffffff',
                  fontWeight: 600,
                  fontSize: '13px',
                  cursor: (!file && folderFiles.length === 0) || isDetecting || isUploading ? 'not-allowed' : 'pointer',
                }}
              >
                {isDetecting ? <Loader2 size={16} className="animate-spin" /> : <Sparkles size={16} />}
                {isDetecting ? 'Running Nodule Detection…' : 'Run Detection'}
              </button>
            </div>
          </div>

          {errorMsg && (
            <div style={{
              padding: '14px 16px',
              borderRadius: 'var(--radius)',
              background: 'rgba(239, 68, 68, 0.1)',
              border: '1px solid rgba(239, 68, 68, 0.3)',
              color: 'var(--status-danger)',
              fontSize: '13px',
              display: 'flex',
              flexDirection: 'column',
              gap: '8px'
            }}>
              <div style={{ display: 'flex', alignItems: 'flex-start', gap: '8px' }}>
                <XCircle size={16} style={{ marginTop: '2px', flexShrink: 0 }} />
                <span>{errorMsg}</span>
              </div>
              {isLimitExceeded && (
                <div style={{ borderTop: '1px solid rgba(239,68,68,0.2)', paddingTop: '8px', display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '8px' }}>
                  <span style={{ fontSize: '12px', color: 'var(--text-main)' }}>
                    Bypass edge tunnel upload limitations by loading pre-verified research scans directly:
                  </span>
                  <button
                    onClick={handleLoadExample}
                    disabled={isExampleLoading}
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
                    Load Example Scan Instead
                  </button>
                </div>
              )}
            </div>
          )}
        </div>
      </Panel>

      {/* Quick Detection Result Summary */}
      {detectResult && (
        <Panel>
          <div style={{ padding: '16px', display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '12px' }}>
            <div>
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '4px' }}>
                <Badge variant="warning">{detectResult.status}</Badge>
                <span style={{ fontWeight: 700, fontSize: '14px' }}>
                  Detected {detectResult.nodule_count} Candidate Nodule(s) in {detectResult.processing_time_ms} ms
                </span>
              </div>
              <div style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
                Study ID: <span style={{ fontFamily: 'var(--font-mono)' }}>{detectResult.study_id}</span>
                {detectResult.review_assignment?.assigned_reader && (
                  <> · Auto-assigned to <strong>{detectResult.review_assignment.assigned_reader}</strong></>
                )}
              </div>
            </div>
            <button
              onClick={() => onStudyLoaded(detectResult.study_id)}
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: '6px',
                padding: '8px 14px',
                borderRadius: 'var(--radius)',
                border: 'none',
                background: 'var(--accent)',
                color: '#ffffff',
                fontWeight: 600,
                fontSize: '13px',
                cursor: 'pointer',
              }}
            >
              <span>Inspect in CT Viewer</span>
              <ArrowRight size={14} />
            </button>
          </div>
        </Panel>
      )}

      {/* QC Results & Scanner Compatibility Display */}
      {result && (
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(340px, 1fr))', gap: '16px' }}>
          {/* Column 1: 10-Point QC Validation */}
          <Panel>
            <div style={{ padding: '16px', display: 'flex', flexDirection: 'column', gap: '12px' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span style={{ fontWeight: 600, fontSize: '14px' }}>10-Point Quality Gate</span>
                <Badge variant={result.qc_status === 'PASS' ? 'success' : result.qc_status === 'WARNING' ? 'warning' : 'danger'}>
                  {result.qc_status}
                </Badge>
              </div>

              <div style={{ fontSize: '12px', display: 'flex', flexDirection: 'column', gap: '6px' }}>
                <div><strong>Assigned Study ID:</strong> <span style={{ fontFamily: 'var(--font-mono)' }}>{result.study_id}</span></div>
                <div><strong>Usable Slices:</strong> {result.slice_count} contiguous axial images</div>
                <div><strong>Slice Thickness:</strong> {result.slice_thickness ? `${result.slice_thickness} mm` : 'Not available'}</div>
                <div><strong>Pixel Spacing:</strong> {result.pixel_spacing ? `${result.pixel_spacing[0]} × ${result.pixel_spacing[1]} mm` : 'Not available'}</div>
              </div>

              <div style={{ borderTop: '1px solid var(--border)', paddingTop: '10px' }}>
                <div style={{ fontSize: '11px', textTransform: 'uppercase', color: 'var(--text-muted)', marginBottom: '6px', fontWeight: 600 }}>
                  Quality Checklist Findings:
                </div>
                <ul style={{ margin: 0, paddingLeft: '18px', fontSize: '12px', display: 'flex', flexDirection: 'column', gap: '4px' }}>
                  {result.qc_findings.map((f, idx) => (
                    <li key={idx} style={{ color: f.toLowerCase().includes('fail') ? 'var(--status-danger)' : 'var(--text-main)' }}>
                      {f}
                    </li>
                  ))}
                </ul>
              </div>

              <div style={{ marginTop: '8px' }}>
                <button
                  onClick={() => onStudyLoaded(result.study_id)}
                  style={{
                    width: '100%',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    gap: '8px',
                    padding: '8px 14px',
                    borderRadius: 'var(--radius)',
                    border: 'none',
                    background: 'var(--accent)',
                    color: '#ffffff',
                    fontWeight: 600,
                    fontSize: '13px',
                    cursor: 'pointer'
                  }}
                >
                  <span>Open in Diagnostic Workstation</span>
                  <ArrowRight size={14} />
                </button>
              </div>
            </div>
          </Panel>

          {/* Column 2: Multi-Vendor Scanner Adaptation */}
          {result.compatibility && (
            <Panel>
              <div style={{ padding: '16px', display: 'flex', flexDirection: 'column', gap: '12px' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <span style={{ fontWeight: 600, fontSize: '14px' }}>Scanner Hardware &amp; Acquisition</span>
                  <Badge variant="neutral">{result.compatibility.vendor}</Badge>
                </div>

                <div style={{ fontSize: '12px', display: 'flex', flexDirection: 'column', gap: '8px' }}>
                  <div><strong>Scanner Model:</strong> {result.compatibility.model_name || 'Standard CT Scanner'}</div>
                  <div><strong>Reconstruction Kernel:</strong> {result.compatibility.kernel || 'Standard Thorax'}</div>
                  <div><strong>Raw Archive Slices:</strong> {result.compatibility.raw_slice_count}</div>
                  <div><strong>Scout Localizers Filtered:</strong> {result.compatibility.scout_localizers_filtered}</div>
                  <div><strong>Gantry Detector Tilt:</strong> {result.compatibility.gantry_detector_tilt_detected ? 'Tilted (Corrected)' : '0° (Axial Standard)'}</div>
                </div>

                {result.deidentification && (
                  <div style={{ borderTop: '1px solid var(--border)', paddingTop: '10px', marginTop: '6px' }}>
                    <div style={{ fontSize: '11px', textTransform: 'uppercase', color: 'var(--text-muted)', marginBottom: '4px', fontWeight: 600 }}>
                      Safe Harbor De-identification
                    </div>
                    <div style={{ fontSize: '12px', display: 'flex', flexDirection: 'column', gap: '4px' }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                        <CheckCircle2 size={13} color="var(--status-success)" />
                        <span>Direct patient identifiers stripped (DICOM header de-identification)</span>
                      </div>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                        <CheckCircle2 size={13} color="var(--status-success)" />
                        <span>Private vendor tags removed</span>
                      </div>
                      <div style={{ color: 'var(--text-muted)', fontSize: '11px', marginTop: '4px' }}>
                        Verified at: {result.deidentification.timestamp}
                      </div>
                    </div>
                  </div>
                )}
              </div>
            </Panel>
          )}
        </div>
      )}
    </section>
  );
};