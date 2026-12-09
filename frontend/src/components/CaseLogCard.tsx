import React, { useEffect, useState } from 'react';
import { RefreshCw } from 'lucide-react';
import { ReferenceCard, ReferenceStateBlock } from './ui/ReferenceCard';
import { fetchCasesList } from '../services/api';

export interface CaseSessionRecord {
  study_id: string;
  patient_id?: string;
  slice_count?: number;
  qc_status?: string;
  status?: string;
  timestamp?: string;
  study_date?: string;
  is_demo?: boolean;
  is_synthetic?: boolean;
}

export interface CaseLogCardProps {
  activeStudyId: string;
  onSelectStudy: (studyId: string) => void;
  refreshKey?: number;
}

export function normalizeCaseBadge(record: CaseSessionRecord): {
  label: string;
  tone: 'cyan' | 'amber' | 'danger' | 'green' | 'neutral';
} {
  const qc = (record.qc_status || record.status || '').toUpperCase();
  if (qc === 'REJECT' || qc === 'FAILED') {
    return { label: qc, tone: 'danger' };
  }
  if (qc === 'WARNING' || qc === 'NEEDS REVIEW') {
    return { label: qc, tone: 'amber' };
  }
  if (qc === 'PASS' || qc === 'SIGNED OFF' || qc === 'READY') {
    return { label: qc, tone: 'green' };
  }
  if (record.is_demo) {
    return { label: 'DEMO', tone: 'cyan' };
  }
  return { label: qc || 'LOGGED', tone: 'neutral' };
}

export function formatCaseMeta(record: CaseSessionRecord): string {
  const parts: string[] = [];
  if (record.patient_id) parts.push(record.patient_id);
  if (typeof record.slice_count === 'number') parts.push(`${record.slice_count} slices`);
  if (record.study_date) parts.push(record.study_date);
  return parts.length > 0 ? parts.join(' · ') : 'Metadata awaiting acquisition';
}

export const CaseLogCard: React.FC<CaseLogCardProps> = ({
  activeStudyId,
  onSelectStudy,
  refreshKey = 0,
}) => {
  const [cases, setCases] = useState<CaseSessionRecord[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const loadHistory = async () => {
    setLoading(true);
    setErrorMsg(null);
    const res = await fetchCasesList<CaseSessionRecord>();
    if (!res.ok) {
      setCases([]);
      setErrorMsg(
        res.statusText === 'Auth Failed (401)'
          ? 'Session history requires API authentication (HTTP 401) — set X-API-Key in settings.'
          : 'Session history unavailable — backend unreachable or non-JSON response.'
      );
    } else {
      setCases(res.cases);
    }
    setLoading(false);
  };

  useEffect(() => {
    loadHistory();
  }, [refreshKey]);

  return (
    <ReferenceCard
      sectionLabel="02 · CASE LOG"
      heading="Session History"
      headerRight={
        <button
          type="button"
          className="ref-btn-ghost"
          onClick={loadHistory}
          aria-label="Refresh session history"
          disabled={loading}
          style={{ padding: '4px 8px', fontSize: '10px' }}
        >
          <RefreshCw size={11} className={loading ? 'ref-spin' : ''} />
        </button>
      }
    >
      {loading && (
        <ReferenceStateBlock variant="loading" message="Loading session history…" />
      )}

      {!loading && errorMsg && (
        <ReferenceStateBlock variant="error" message={errorMsg} />
      )}

      {!loading && !errorMsg && cases.length === 0 && (
        <ReferenceStateBlock
          variant="empty"
          message="No studies in session history yet."
          detail="Upload a DICOM zip/MHD+RAW study or load an example scan."
        />
      )}

      {!loading && !errorMsg && cases.length > 0 && (
        <div
          role="list"
          aria-label="Session history studies"
          style={{
            display: 'flex',
            flexDirection: 'column',
            gap: '8px',
            maxHeight: '280px',
            overflowY: 'auto',
          }}
        >
          {cases.map((item, idx) => {
            const isSelected = item.study_id === activeStudyId;
            const badge = normalizeCaseBadge(item);
            const badgeColor =
              badge.tone === 'green'
                ? 'var(--accent-green)'
                : badge.tone === 'amber'
                ? 'var(--accent-amber)'
                : badge.tone === 'danger'
                ? 'var(--accent-danger)'
                : badge.tone === 'cyan'
                ? 'var(--accent-cyan)'
                : 'var(--text-muted)';

            return (
              <button
                key={`${item.study_id}-${idx}`}
                type="button"
                role="listitem"
                onClick={() => onSelectStudy(item.study_id)}
                style={{
                  width: '100%',
                  textAlign: 'left',
                  padding: '10px 12px',
                  borderRadius: 'var(--radius-sm)',
                  border: `1px solid ${isSelected ? 'var(--accent-cyan)' : 'var(--border-card)'}`,
                  backgroundColor: isSelected ? 'var(--bg-active)' : 'rgba(6, 11, 18, 0.45)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  gap: '10px',
                  transition: 'border-color 120ms ease, background-color 120ms ease',
                }}
              >
                <div style={{ minWidth: 0 }}>
                  <div
                    style={{
                      fontFamily: 'var(--font-mono)',
                      fontSize: '12px',
                      fontWeight: 600,
                      color: isSelected ? 'var(--accent-cyan)' : 'var(--text-primary)',
                      overflow: 'hidden',
                      textOverflow: 'ellipsis',
                      whiteSpace: 'nowrap',
                    }}
                  >
                    {item.study_id}
                  </div>
                  <div
                    style={{
                      fontSize: '11px',
                      color: 'var(--text-muted)',
                      marginTop: '2px',
                      overflow: 'hidden',
                      textOverflow: 'ellipsis',
                      whiteSpace: 'nowrap',
                    }}
                  >
                    {formatCaseMeta(item)}
                  </div>
                </div>
                <span
                  style={{
                    fontFamily: 'var(--font-mono)',
                    fontSize: '10px',
                    fontWeight: 600,
                    letterSpacing: '0.08em',
                    color: badgeColor,
                    border: `1px solid ${badgeColor}`,
                    borderRadius: '3px',
                    padding: '2px 6px',
                    flexShrink: 0,
                  }}
                >
                  {badge.label}
                </span>
              </button>
            );
          })}
        </div>
      )}
    </ReferenceCard>
  );
};
