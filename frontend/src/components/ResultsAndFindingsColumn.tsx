import React from 'react';
import { Check, X } from 'lucide-react';
import { getProbabilityBand, WorkstationStateBlock } from './ui/NotchedCard';
import { PlaneTab } from './WorkstationTabs';
import { formatHonestLobe, getFindingSlicesAllPlanes, WorkstationFinding } from '../utils/workstationHelpers';

export interface ResultsAndFindingsColumnProps {
  studyId: string;
  backendReady: boolean | null;
  loading?: boolean;
  plane: PlaneTab;
  lesionMode: 'lesion' | 'original';
  onToggleLesionMode: (mode: 'lesion' | 'original') => void;
  operatingThreshold: number | null;
  findings: WorkstationFinding[];
  selectedNoduleId: string;
  onSelectFinding: (finding: WorkstationFinding) => void;
  onReviewFinding?: (noduleId: string, action: 'accept' | 'reject') => void;
}

export const ResultsAndFindingsColumn: React.FC<ResultsAndFindingsColumnProps> = ({
  studyId,
  backendReady,
  loading = false,
  plane,
  lesionMode,
  onToggleLesionMode,
  operatingThreshold,
  findings,
  selectedNoduleId,
  onSelectFinding,
  onReviewFinding,
}) => {
  const scoredProbs = findings
    .map((f) => f.calibrated_probability ?? f.raw_probability)
    .filter((p): p is number => typeof p === 'number' && Number.isFinite(p));
  const aboveCount =
    operatingThreshold !== null
      ? scoredProbs.filter((p) => p >= operatingThreshold).length
      : null;
  const topProb = scoredProbs.length > 0 ? Math.max(...scoredProbs) : null;

  const activeFinding =
    findings.find((f) => f.nodule_id === selectedNoduleId) || findings[0] || null;
  const uncertaintyChip = activeFinding?.uncertainty_tier
    ? `UNCERTAINTY ${activeFinding.uncertainty_tier.toUpperCase()}`
    : 'UNCERTAINTY N/A';

  const detectorName = activeFinding?.detector_backend || 'N/A';
  const pipelineModeLabel =
    activeFinding?.pipeline_mode === 'full'
      ? 'Full'
      : activeFinding?.pipeline_mode === 'fast_triage'
      ? 'Fast triage'
      : 'N/A';

  return (
    <div className="ws-col">
      {/* Results Summary Card */}
      <section className="ws-card" aria-label="Detection results summary">
        <div className="ws-card-title-row">
          <div>
            <h2 className="ws-card-title">Results Summary</h2>
            <p className="ws-card-subtitle">Frozen operating threshold</p>
          </div>
          <span
            style={{
              fontFamily: 'var(--font-mono)',
              fontSize: '10px',
              fontWeight: 600,
              padding: '3px 9px',
              borderRadius: 'var(--radius-pill)',
              backgroundColor: 'var(--bg-surface)',
              border: '1px solid var(--border-card)',
              color: 'var(--text-secondary)',
            }}
          >
            {uncertaintyChip}
          </span>
        </div>

        <div
          style={{
            display: 'grid',
            gridTemplateColumns: '1fr 1fr',
            gap: '8px',
          }}
        >
          {[
            { label: 'Above threshold', value: findings.length > 0 && aboveCount !== null ? `${aboveCount} / ${findings.length}` : 'N/A' },
            { label: 'Top calibrated probability', value: topProb !== null ? topProb.toFixed(4) : 'N/A' },
            { label: 'Detector', value: detectorName },
            { label: 'Mode', value: pipelineModeLabel },
            { label: 'Operating point', value: operatingThreshold !== null ? operatingThreshold.toFixed(4) : 'N/A' },
            { label: 'Study', value: studyId || 'N/A' },
          ].map((stat) => (
            <div
              key={stat.label}
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderRadius: 'var(--radius-sm)',
                padding: '9px 10px',
              }}
            >
              <div style={{ fontSize: '10px', color: 'var(--text-muted)', lineHeight: 1.25, whiteSpace: 'normal', overflowWrap: 'anywhere' }}>{stat.label}</div>
              <div
                className="tabular-nums"
                style={{
                  fontFamily: 'var(--font-mono)',
                  fontSize: '12px',
                  fontWeight: 600,
                  color: 'var(--text-primary)',
                  marginTop: '2px',
                  overflow: 'hidden',
                  textOverflow: 'ellipsis',
                  whiteSpace: 'nowrap',
                }}
                title={String(stat.value)}
              >
                {stat.value}
              </div>
            </div>
          ))}
        </div>

        {backendReady === false ? (
          <WorkstationStateBlock
            variant="error"
            message="Backend unreachable"
            detail="Connect backend in settings to populate detection metrics."
          />
        ) : loading ? (
          <WorkstationStateBlock variant="loading" message="Loading study summary…" />
        ) : !studyId ? (
          <WorkstationStateBlock
            variant="empty"
            message="No study selected"
            detail="Select a library scan, upload DICOM/MHD, or load an example scan."
          />
        ) : null}
      </section>

      {/* Findings Table */}
      <section className="ws-card" aria-label="Findings table">
        <div className="ws-card-title-row">
          <div>
            <h2 className="ws-card-title">Findings Table</h2>
            <p className="ws-card-subtitle">Probability band by threshold</p>
          </div>
          <div
            role="group"
            aria-label="Image display toggle"
            style={{
              display: 'inline-flex',
              padding: '3px',
              borderRadius: 'var(--radius-pill)',
              backgroundColor: 'var(--bg-surface)',
              border: '1px solid var(--border-card)',
            }}
          >
            {(['lesion', 'original'] as const).map((mode) => {
              const active = lesionMode === mode;
              return (
                <button
                  key={mode}
                  type="button"
                  aria-pressed={active}
                  onClick={() => onToggleLesionMode(mode)}
                  style={{
                    padding: '4px 10px',
                    borderRadius: 'var(--radius-pill)',
                    fontSize: '11px',
                    fontWeight: 600,
                    backgroundColor: active ? 'var(--accent-blue)' : 'transparent',
                    color: active ? 'var(--text-on-accent)' : 'var(--text-muted)',
                    textTransform: 'capitalize',
                  }}
                >
                  {mode}
                </button>
              );
            })}
          </div>
        </div>

        <div style={{ overflowX: 'auto', maxHeight: '360px', overflowY: 'auto' }}>
          <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '11px', textAlign: 'left' }}>
            <thead style={{ position: 'sticky', top: 0, backgroundColor: 'var(--bg-card)', zIndex: 1 }}>
              <tr style={{ borderBottom: '1px solid var(--border-subtle)', color: 'var(--text-muted)' }}>
                <th style={{ padding: '6px 4px', fontWeight: 500 }}>Band</th>
                <th style={{ padding: '6px 4px', fontWeight: 500 }}>Slice</th>
                <th style={{ padding: '6px 4px', fontWeight: 500 }}>Diam</th>
                <th style={{ padding: '6px 4px', fontWeight: 500 }}>Vol</th>
                {onReviewFinding && <th style={{ padding: '6px 4px', fontWeight: 500, textAlign: 'right' }}>Review</th>}
              </tr>
            </thead>
            <tbody>
              {backendReady === false ? (
                <tr>
                  <td colSpan={onReviewFinding ? 5 : 4} style={{ paddingTop: '10px' }}>
                    <WorkstationStateBlock variant="error" message="Findings table offline" />
                  </td>
                </tr>
              ) : findings.length === 0 ? (
                <tr>
                  <td colSpan={onReviewFinding ? 5 : 4} style={{ paddingTop: '10px' }}>
                    <WorkstationStateBlock
                      variant="empty"
                      message={studyId ? `No candidates for ${studyId}` : 'No candidates loaded'}
                      detail="Run triage/full analysis or load a scan with candidates."
                    />
                  </td>
                </tr>
              ) : (
                findings.map((f) => {
                  const prob = f.calibrated_probability ?? f.raw_probability ?? null;
                  const band = getProbabilityBand(prob, operatingThreshold);
                  const slices = getFindingSlicesAllPlanes(f.center_zyx);
                  const sliceForPlane = slices[plane];
                  const isSelected = f.nodule_id === selectedNoduleId;
                  const lobeInfo = formatHonestLobe(f.lobe);

                  return (
                    <tr
                      key={f.nodule_id}
                      onClick={() => onSelectFinding(f)}
                      style={{
                        borderBottom: '1px solid var(--border-subtle)',
                        backgroundColor: isSelected ? 'rgba(47, 124, 255, 0.14)' : 'transparent',
                        cursor: 'pointer',
                      }}
                      title={`${f.nodule_id} · ${lobeInfo.label}`}
                    >
                      <td style={{ padding: '7px 4px' }}>
                        <span
                          style={{
                            display: 'inline-flex',
                            alignItems: 'center',
                            gap: '5px',
                            backgroundColor: band.bg,
                            color: band.fg,
                            padding: '2px 7px',
                            borderRadius: 'var(--radius-pill)',
                            fontSize: '9px',
                            fontWeight: 700,
                            whiteSpace: 'nowrap',
                          }}
                        >
                          {band.band === 'at_or_above'
                            ? 'At/above'
                            : band.band === 'just_below'
                            ? 'Just below'
                            : band.band === 'lower'
                            ? 'Lower'
                            : 'N/A'}
                        </span>
                      </td>
                      <td className="tabular-nums" style={{ padding: '7px 4px', fontFamily: 'var(--font-mono)', color: 'var(--text-primary)' }}>
                        #{sliceForPlane}
                      </td>
                      <td className="tabular-nums" style={{ padding: '7px 4px', fontFamily: 'var(--font-mono)', color: 'var(--text-secondary)' }}>
                        {typeof f.diameter_mm === 'number' ? `${f.diameter_mm.toFixed(1)}mm` : 'N/A'}
                      </td>
                      <td className="tabular-nums" style={{ padding: '7px 4px', fontFamily: 'var(--font-mono)', color: 'var(--text-secondary)' }}>
                        {typeof f.volume_mm3 === 'number' ? `${Math.round(f.volume_mm3)}` : 'N/A'}
                      </td>
                      {onReviewFinding && (
                        <td
                          style={{ padding: '7px 4px', textAlign: 'right', whiteSpace: 'nowrap' }}
                          onClick={(e) => e.stopPropagation()}
                        >
                          <button
                            type="button"
                            aria-label={`Accept ${f.nodule_id}`}
                            onClick={() => onReviewFinding(f.nodule_id, 'accept')}
                            style={{
                              padding: '2px 5px',
                              borderRadius: '6px',
                              marginRight: '4px',
                              backgroundColor: f.review_status === 'accept' ? 'var(--accent-green)' : 'var(--bg-surface)',
                              color: f.review_status === 'accept' ? '#0b0c0e' : 'var(--text-secondary)',
                            }}
                            title="Accept finding"
                          >
                            <Check size={11} />
                          </button>
                          <button
                            type="button"
                            aria-label={`Reject ${f.nodule_id}`}
                            onClick={() => onReviewFinding(f.nodule_id, 'reject')}
                            style={{
                              padding: '2px 5px',
                              borderRadius: '6px',
                              backgroundColor: f.review_status === 'reject' ? 'var(--accent-pink)' : 'var(--bg-surface)',
                              color: f.review_status === 'reject' ? '#0b0c0e' : 'var(--text-secondary)',
                            }}
                            title="Reject finding"
                          >
                            <X size={11} />
                          </button>
                        </td>
                      )}
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
