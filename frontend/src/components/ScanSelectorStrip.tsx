import React, { useRef } from 'react';
import { ChevronLeft, ChevronRight, Loader2, Sparkles, Upload } from 'lucide-react';

export interface LibraryScanOption {
  studyId?: string;
  filename: string;
  split?: string;
  subset?: string;
}

export interface ScanSelectorStripProps {
  scans: LibraryScanOption[];
  selectedIndex: number;
  onSelectIndex: (index: number) => void;
  onUploadFile: (fileOrFiles: File | File[]) => void;
  onLoadExampleScan: () => void;
  onLoadDemoCases: () => void;
  busy?: boolean;
  statusMessage?: string | null;
}

export function getSplitBadgeStyle(split?: string): {
  label: string;
  bg: string;
  fg: string;
} {
  const norm = (split || '').trim().toUpperCase();
  if (norm === 'TEST') {
    return { label: 'TEST', bg: 'var(--accent-orange)', fg: 'var(--text-on-accent)' };
  }
  if (norm === 'VAL' || norm === 'VALIDATION') {
    return { label: 'VAL', bg: 'var(--accent-purple)', fg: 'var(--text-on-accent)' };
  }
  if (norm === 'TRAIN') {
    return { label: 'TRAIN', bg: 'var(--accent-teal)', fg: 'var(--text-on-accent)' };
  }
  return { label: norm || 'SCAN', bg: 'var(--bg-surface)', fg: 'var(--text-secondary)' };
}

export const ScanSelectorStrip: React.FC<ScanSelectorStripProps> = ({
  scans,
  selectedIndex,
  onSelectIndex,
  onUploadFile,
  onLoadExampleScan,
  onLoadDemoCases,
  busy = false,
  statusMessage,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const safeIndex = scans.length > 0 ? Math.max(0, Math.min(scans.length - 1, selectedIndex)) : -1;
  const activeScan = safeIndex >= 0 ? scans[safeIndex] : null;
  const splitStyle = getSplitBadgeStyle(activeScan?.split);

  return (
    <section className="ws-header-row" aria-label="Study selection and intake">
      <div>
        <h1>
          <span className="ws-heading-light">Review the</span>
          <span className="ws-heading-bold">Lung CT findings</span>
        </h1>
      </div>

      <div className="ws-scan-strip">
        {/* Library Scan Selector with Prev/Next and Split Badge */}
        <div
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: '6px',
            backgroundColor: 'var(--bg-surface)',
            borderRadius: 'var(--radius-pill)',
            padding: '4px 6px',
            border: '1px solid var(--border-card)',
          }}
        >
          <button
            type="button"
            aria-label="Previous library scan"
            disabled={busy || scans.length <= 1}
            onClick={() => onSelectIndex((safeIndex - 1 + scans.length) % scans.length)}
            style={{
              width: '26px',
              height: '26px',
              borderRadius: '9999px',
              display: 'inline-flex',
              alignItems: 'center',
              justifyContent: 'center',
              color: 'var(--text-secondary)',
            }}
          >
            <ChevronLeft size={14} />
          </button>

          <select
            aria-label="Select CT scan from library"
            disabled={busy || scans.length === 0}
            value={safeIndex >= 0 ? String(safeIndex) : ''}
            onChange={(e) => onSelectIndex(Number(e.target.value))}
            style={{
              backgroundColor: 'transparent',
              border: 'none',
              padding: '2px 4px',
              fontFamily: 'var(--font-mono)',
              fontSize: '11px',
              color: 'var(--text-primary)',
              maxWidth: '210px',
            }}
          >
            {scans.length === 0 ? (
              <option value="">No library scans loaded</option>
            ) : (
              scans.map((s, idx) => (
                <option key={`${s.filename}-${idx}`} value={String(idx)} style={{ backgroundColor: '#1c1d20' }}>
                  {s.studyId || s.filename}
                </option>
              ))
            )}
          </select>

          <span
            style={{
              backgroundColor: splitStyle.bg,
              color: splitStyle.fg,
              fontFamily: 'var(--font-mono)',
              fontSize: '10px',
              fontWeight: 700,
              letterSpacing: '0.06em',
              padding: '2px 8px',
              borderRadius: 'var(--radius-pill)',
            }}
          >
            {splitStyle.label}
          </span>

          <button
            type="button"
            aria-label="Next library scan"
            disabled={busy || scans.length <= 1}
            onClick={() => onSelectIndex((safeIndex + 1) % scans.length)}
            style={{
              width: '26px',
              height: '26px',
              borderRadius: '9999px',
              display: 'inline-flex',
              alignItems: 'center',
              justifyContent: 'center',
              color: 'var(--text-secondary)',
            }}
          >
            <ChevronRight size={14} />
          </button>
        </div>

        {/* Upload DICOM / MHD / Images */}
        <input
          ref={fileInputRef}
          type="file"
          accept=".zip,.dcm,.tar.gz,.mhd,.raw,.png,.jpg,.jpeg,.bmp,.webp,.tif,.tiff"
          multiple
          style={{ display: 'none' }}
          onChange={(e) => {
            const list = e.target.files ? Array.from(e.target.files) : [];
            if (list.length === 1 && list[0]) {
              onUploadFile(list[0]);
            } else if (list.length > 1) {
              onUploadFile(list);
            }
            e.target.value = '';
          }}
        />
        <button
          type="button"
          className="ws-pill-btn ws-pill-btn--blue"
          disabled={busy}
          onClick={() => fileInputRef.current?.click()}
        >
          <Upload size={13} />
          <span>Upload</span>
        </button>

        {/* Load example scan */}
        <button
          type="button"
          className="ws-pill-btn"
          disabled={busy}
          onClick={onLoadExampleScan}
        >
          {busy ? <Loader2 size={13} className="ws-spin" /> : <Sparkles size={13} />}
          <span>Load example scan</span>
        </button>

        {/* Demo mode trigger */}
        <button
          type="button"
          className="ws-pill-btn"
          disabled={busy}
          onClick={onLoadDemoCases}
          style={{ fontSize: '11px', color: 'var(--text-secondary)' }}
        >
          <span>Demo cases</span>
        </button>

        {statusMessage && (
          <span
            role="status"
            style={{
              fontFamily: 'var(--font-mono)',
              fontSize: '11px',
              color: 'var(--accent-teal)',
            }}
          >
            {statusMessage}
          </span>
        )}
      </div>
    </section>
  );
};
