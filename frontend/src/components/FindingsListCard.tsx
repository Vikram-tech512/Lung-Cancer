import React from 'react';
import { Check, X, FileText } from 'lucide-react';
import { ReferenceCard, ReferenceStateBlock } from './ui/ReferenceCard';
import { StudyCandidate } from '../services/api';

export interface FindingsListCardProps {
  studyId: string;
  loading: boolean;
  backendReady: boolean | null;
  candidates: StudyCandidate[];
  selectedCandidateId: string;
  onSelectCandidate: (candidate: StudyCandidate) => void;
  onReviewCandidate: (noduleId: string, action: 'accept' | 'reject') => void;
  onOpenReport: () => void;
}

export const FindingsListCard: React.FC<FindingsListCardProps> = ({
  studyId,
  loading,
  backendReady,
  candidates,
  selectedCandidateId,
  onSelectCandidate,
  onReviewCandidate,
  onOpenReport,
}) => {
  return (
    <ReferenceCard
      sectionLabel="04 · FINDINGS"
      heading="Candidate List"
      headerRight={
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <span
            className="tabular-nums"
            style={{
              fontFamily: 'var(--font-mono)',
              fontSize: '10px',
              letterSpacing: '0.1em',
              color: 'var(--text-muted)',
            }}
          >
            {candidates.length} CANDIDATES
          </span>
          {studyId && (
            <button
              type="button"
              className="ref-btn-ghost"
              onClick={onOpenReport}
              style={{ padding: '4px 8px', fontSize: '10px' }}
            >
              <FileText size={11} />
              <span>REPORT</span>
            </button>
          )}
        </div>
      }
    >
      {backendReady === false ? (
        <ReferenceStateBlock
          variant="error"
          message="Cannot fetch candidate findings while backend is unreachable."
        />
      ) : loading ? (
        <ReferenceStateBlock variant="loading" message="Loading localized nodule candidates…" />
      ) : !studyId ? (
        <ReferenceStateBlock
          variant="empty"
          message="No nodule candidates loaded."
          detail="Submit a study or load a verified LUNA16 scan."
        />
      ) : candidates.length === 0 ? (
        <ReferenceStateBlock
          variant="empty"
          message="No candidates detected. This does not exclude nodules; review the scan manually."
          detail={`Study ${studyId} has 0 localized candidates.`}
        />
      ) : (
        <div
          role="list"
          aria-label="Detected nodule candidates"
          style={{
            display: 'flex',
            flexDirection: 'column',
            gap: '8px',
            maxHeight: '240px',
            overflowY: 'auto',
          }}
        >
          {candidates.map((cand) => {
            const isSelected = cand.nodule_id === selectedCandidateId;
            const prob = cand.calibrated_probability ?? cand.raw_probability ?? cand.confidence_score;
            const probStr = typeof prob === 'number' && Number.isFinite(prob) ? `p=${prob.toFixed(3)}` : 'p=N/A';
            const sliceZ = cand.center_zyx?.[0] !== undefined ? Math.round(cand.center_zyx[0]) + 1 : '?';
            const review = (cand.review_status || 'pending').toLowerCase();

            return (
              <div
                key={cand.nodule_id}
                role="listitem"
                style={{
                  border: `1px solid ${isSelected ? 'var(--accent-cyan)' : 'var(--border-card)'}`,
                  backgroundColor: isSelected ? 'var(--bg-active)' : 'rgba(6, 11, 18, 0.5)',
                  borderRadius: 'var(--radius-sm)',
                  padding: '9px 11px',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  gap: '10px',
                  flexWrap: 'wrap',
                }}
              >
                <button
                  type="button"
                  onClick={() => onSelectCandidate(cand)}
                  style={{
                    flex: 1,
                    minWidth: '180px',
                    textAlign: 'left',
                    display: 'flex',
                    flexDirection: 'column',
                    gap: '2px',
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
                    <span
                      style={{
                        fontFamily: 'var(--font-mono)',
                        fontSize: '12px',
                        fontWeight: 700,
                        color: isSelected ? 'var(--accent-cyan)' : 'var(--text-primary)',
                      }}
                    >
                      {cand.nodule_id}
                    </span>
                    <span
                      className="tabular-nums"
                      style={{
                        fontFamily: 'var(--font-mono)',
                        fontSize: '11px',
                        color: 'var(--text-secondary)',
                      }}
                    >
                      {probStr}
                    </span>
                    <span
                      className="tabular-nums"
                      style={{
                        fontFamily: 'var(--font-mono)',
                        fontSize: '11px',
                        color: 'var(--text-muted)',
                      }}
                    >
                      Ø {(cand.diameter_mm || 0).toFixed(1)} mm · z={sliceZ}
                    </span>
                  </div>
                  <div style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                    {cand.lobe || 'Lobe unavailable'}
                  </div>
                </button>

                <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                  <button
                    type="button"
                    aria-label={`Accept ${cand.nodule_id}`}
                    aria-pressed={review === 'accept' || review === 'accepted'}
                    onClick={() => onReviewCandidate(cand.nodule_id, 'accept')}
                    style={{
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: '4px',
                      padding: '4px 8px',
                      borderRadius: '3px',
                      border: `1px solid ${
                        review === 'accept' || review === 'accepted' ? 'var(--accent-green)' : 'var(--border-card)'
                      }`,
                      backgroundColor:
                        review === 'accept' || review === 'accepted' ? 'var(--status-pass-bg)' : 'var(--bg-surface)',
                      color:
                        review === 'accept' || review === 'accepted' ? 'var(--accent-green)' : 'var(--text-secondary)',
                      fontFamily: 'var(--font-mono)',
                      fontSize: '10px',
                      textTransform: 'uppercase',
                    }}
                  >
                    <Check size={11} />
                    <span>Accept</span>
                  </button>
                  <button
                    type="button"
                    aria-label={`Reject ${cand.nodule_id}`}
                    aria-pressed={review === 'reject' || review === 'rejected'}
                    onClick={() => onReviewCandidate(cand.nodule_id, 'reject')}
                    style={{
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: '4px',
                      padding: '4px 8px',
                      borderRadius: '3px',
                      border: `1px solid ${
                        review === 'reject' || review === 'rejected' ? 'var(--accent-danger)' : 'var(--border-card)'
                      }`,
                      backgroundColor:
                        review === 'reject' || review === 'rejected' ? 'var(--status-fail-bg)' : 'var(--bg-surface)',
                      color:
                        review === 'reject' || review === 'rejected' ? 'var(--accent-danger)' : 'var(--text-secondary)',
                      fontFamily: 'var(--font-mono)',
                      fontSize: '10px',
                      textTransform: 'uppercase',
                    }}
                  >
                    <X size={11} />
                    <span>Reject</span>
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </ReferenceCard>
  );
};
