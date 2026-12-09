import React from 'react';
import { Loader2, Sparkles } from 'lucide-react';
import { CardStateAccent, ReferenceCard } from './ui/ReferenceCard';
import { StudyCandidate } from '../services/api';

export interface VerdictCardProps {
  studyId: string;
  candidate: StudyCandidate | null;
  backendReady: boolean | null;
  fullModeRunning: boolean;
  onRunFullMode: () => void;
}

export interface VerdictSummary {
  verdictLabel: 'NODULE CANDIDATE' | 'NOT ASSESSED';
  noduleProb: number | null;
  nonNoduleProb: number | null;
  mcSigma: number | null;
  uncertaintyChip: 'LOW' | 'MODERATE' | 'HIGH' | 'UNCERTAINTY N/A';
  chipTone: 'green' | 'amber' | 'danger' | 'neutral';
  cardAccent: CardStateAccent;
  mcProbabilities: number[] | null;
}

export function deriveVerdictSummary(
  candidate: StudyCandidate | null | undefined,
  backendReady: boolean | null,
): VerdictSummary {
  if (backendReady === false) {
    return {
      verdictLabel: 'NOT ASSESSED',
      noduleProb: null,
      nonNoduleProb: null,
      mcSigma: null,
      uncertaintyChip: 'UNCERTAINTY N/A',
      chipTone: 'neutral',
      cardAccent: 'danger',
      mcProbabilities: null,
    };
  }

  if (!candidate) {
    return {
      verdictLabel: 'NOT ASSESSED',
      noduleProb: null,
      nonNoduleProb: null,
      mcSigma: null,
      uncertaintyChip: 'UNCERTAINTY N/A',
      chipTone: 'neutral',
      cardAccent: 'default',
      mcProbabilities: null,
    };
  }

  const rawP = candidate.calibrated_probability ?? candidate.raw_probability ?? candidate.confidence_score;
  const hasProb = typeof rawP === 'number' && Number.isFinite(rawP);
  const noduleProb = hasProb ? Math.max(0, Math.min(1, rawP)) : null;
  const nonNoduleProb = noduleProb !== null ? Math.max(0, Math.min(1, 1 - noduleProb)) : null;

  const mcProbs =
    Array.isArray(candidate.mc_probabilities) && candidate.mc_probabilities.length > 0
      ? candidate.mc_probabilities.filter((v) => typeof v === 'number' && Number.isFinite(v))
      : null;

  const sigma =
    typeof candidate.mc_std === 'number' && Number.isFinite(candidate.mc_std)
      ? candidate.mc_std
      : mcProbs && mcProbs.length > 1
      ? Math.sqrt(
          mcProbs.reduce((acc, p) => {
            const mean = mcProbs.reduce((s, x) => s + x, 0) / mcProbs.length;
            return acc + (p - mean) ** 2;
          }, 0) / mcProbs.length,
        )
      : null;

  let uncertaintyChip: VerdictSummary['uncertaintyChip'] = 'UNCERTAINTY N/A';
  let chipTone: VerdictSummary['chipTone'] = 'neutral';
  if (sigma !== null) {
    if (sigma < 0.05) {
      uncertaintyChip = 'LOW';
      chipTone = 'green';
    } else if (sigma < 0.15) {
      uncertaintyChip = 'MODERATE';
      chipTone = 'amber';
    } else {
      uncertaintyChip = 'HIGH';
      chipTone = 'danger';
    }
  }

  const verdictLabel: VerdictSummary['verdictLabel'] = noduleProb !== null ? 'NODULE CANDIDATE' : 'NOT ASSESSED';

  let cardAccent: CardStateAccent = 'default';
  if (verdictLabel === 'NODULE CANDIDATE') {
    if (uncertaintyChip === 'HIGH' || (noduleProb !== null && noduleProb >= 0.7)) {
      cardAccent = 'danger';
    } else if (uncertaintyChip === 'MODERATE' || (noduleProb !== null && noduleProb >= 0.35)) {
      cardAccent = 'amber';
    } else {
      cardAccent = 'cyan';
    }
  }

  return {
    verdictLabel,
    noduleProb,
    nonNoduleProb,
    mcSigma: sigma,
    uncertaintyChip,
    chipTone,
    cardAccent,
    mcProbabilities: mcProbs && mcProbs.length > 0 ? mcProbs : null,
  };
}

export const VerdictCard: React.FC<VerdictCardProps> = ({
  studyId,
  candidate,
  backendReady,
  fullModeRunning,
  onRunFullMode,
}) => {
  const summary = deriveVerdictSummary(candidate, backendReady);
  const chipColor =
    summary.chipTone === 'green'
      ? 'var(--accent-green)'
      : summary.chipTone === 'amber'
      ? 'var(--accent-amber)'
      : summary.chipTone === 'danger'
      ? 'var(--accent-danger)'
      : 'var(--text-muted)';

  const verdictColor =
    summary.verdictLabel === 'NOT ASSESSED'
      ? 'var(--text-secondary)'
      : summary.cardAccent === 'danger'
      ? 'var(--accent-danger)'
      : summary.cardAccent === 'amber'
      ? 'var(--accent-amber)'
      : 'var(--accent-cyan)';

  const nonNodulePct = summary.nonNoduleProb !== null ? Math.round(summary.nonNoduleProb * 1000) / 10 : null;
  const nodulePct = summary.noduleProb !== null ? Math.round(summary.noduleProb * 1000) / 10 : null;

  return (
    <ReferenceCard
      sectionLabel="05 · VERDICT"
      heading="Classification"
      stateAccent={summary.cardAccent}
      headerRight={
        <span
          style={{
            fontFamily: 'var(--font-mono)',
            fontSize: '10px',
            letterSpacing: '0.12em',
            padding: '3px 7px',
            borderRadius: '3px',
            border: `1px solid ${chipColor}`,
            color: chipColor,
            fontWeight: 600,
          }}
        >
          {summary.uncertaintyChip}
        </span>
      }
    >
      <div>
        <div
          style={{
            fontFamily: 'var(--font-serif)',
            fontSize: '36px',
            fontWeight: 600,
            lineHeight: 1.05,
            letterSpacing: '0.02em',
            textTransform: 'uppercase',
            color: verdictColor,
          }}
        >
          {summary.verdictLabel}
        </div>
        <div
          className="tabular-nums"
          style={{
            fontFamily: 'var(--font-mono)',
            fontSize: '11px',
            color: 'var(--text-muted)',
            marginTop: '6px',
          }}
        >
          p = {summary.noduleProb !== null ? summary.noduleProb.toFixed(3) : 'N/A'} · MC-Dropout σ ={' '}
          {summary.mcSigma !== null ? summary.mcSigma.toFixed(4) : 'N/A'}
        </div>
      </div>

      {/* NON-NODULE / NODULE distribution tracks */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '8px', paddingTop: '6px' }}>
        <div>
          <div
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              fontFamily: 'var(--font-mono)',
              fontSize: '10px',
              letterSpacing: '0.12em',
              color: 'var(--text-muted)',
              marginBottom: '4px',
            }}
          >
            <span>NON-NODULE</span>
            <span className="tabular-nums">{nonNodulePct !== null ? `${nonNodulePct.toFixed(1)}%` : 'N/A'}</span>
          </div>
          <div
            style={{
              height: '6px',
              borderRadius: '3px',
              backgroundColor: 'var(--bg-surface)',
              border: '1px solid var(--border-subtle)',
              overflow: 'hidden',
            }}
          >
            {nonNodulePct !== null && (
              <div
                style={{
                  width: `${nonNodulePct}%`,
                  height: '100%',
                  backgroundColor: 'var(--text-muted)',
                  transition: 'width 180ms ease',
                }}
              />
            )}
          </div>
        </div>

        <div>
          <div
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              fontFamily: 'var(--font-mono)',
              fontSize: '10px',
              letterSpacing: '0.12em',
              color: 'var(--text-muted)',
              marginBottom: '4px',
            }}
          >
            <span>NODULE</span>
            <span className="tabular-nums">{nodulePct !== null ? `${nodulePct.toFixed(1)}%` : 'N/A'}</span>
          </div>
          <div
            style={{
              height: '6px',
              borderRadius: '3px',
              backgroundColor: 'var(--bg-surface)',
              border: '1px solid var(--border-subtle)',
              overflow: 'hidden',
            }}
          >
            {nodulePct !== null && (
              <div
                style={{
                  width: `${nodulePct}%`,
                  height: '100%',
                  backgroundColor:
                    summary.cardAccent === 'danger'
                      ? 'var(--accent-danger)'
                      : summary.cardAccent === 'amber'
                      ? 'var(--accent-amber)'
                      : 'var(--accent-cyan)',
                  transition: 'width 180ms ease',
                }}
              />
            )}
          </div>
        </div>
      </div>

      {/* Confidence Signature Strip */}
      <div style={{ paddingTop: '8px', borderTop: '1px solid var(--border-subtle)' }}>
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            marginBottom: '6px',
            gap: '8px',
          }}
        >
          <span
            style={{
              fontFamily: 'var(--font-mono)',
              fontSize: '10px',
              letterSpacing: '0.14em',
              color: 'var(--accent-cyan)',
              textTransform: 'uppercase',
            }}
          >
            CONFIDENCE SIGNATURE
          </span>
          {summary.mcProbabilities && (
            <span
              className="tabular-nums"
              style={{
                fontFamily: 'var(--font-mono)',
                fontSize: '10px',
                color: 'var(--text-muted)',
              }}
            >
              {summary.mcProbabilities.length} passes
            </span>
          )}
        </div>

        {summary.mcProbabilities ? (
          <div>
            <div
              role="img"
              aria-label={`Confidence signature across ${summary.mcProbabilities.length} MC-dropout passes, mean ${(
                summary.mcProbabilities.reduce((a, b) => a + b, 0) / summary.mcProbabilities.length
              ).toFixed(3)}`}
              style={{
                display: 'grid',
                gridTemplateColumns: `repeat(${summary.mcProbabilities.length}, minmax(0, 1fr))`,
                alignItems: 'end',
                gap: '2px',
                height: '44px',
                padding: '6px',
                borderRadius: '4px',
                border: '1px solid var(--border-card)',
                backgroundColor: 'rgba(6, 11, 18, 0.72)',
              }}
            >
              {summary.mcProbabilities.map((p, idx) => {
                const hPct = Math.max(8, Math.round(p * 100));
                const barColor =
                  p >= 0.7
                    ? 'var(--accent-danger)'
                    : p >= 0.4
                    ? 'var(--accent-amber)'
                    : 'var(--accent-cyan)';
                return (
                  <div
                    key={idx}
                    title={`Pass ${idx + 1}: p = ${p.toFixed(4)}`}
                    style={{
                      height: `${hPct}%`,
                      backgroundColor: barColor,
                      borderRadius: '1px',
                    }}
                  />
                );
              })}
            </div>
          </div>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
            <div
              style={{
                fontFamily: 'var(--font-mono)',
                fontSize: '11px',
                color: 'var(--text-muted)',
                padding: '10px',
                borderRadius: '4px',
                border: '1px dashed var(--border-card)',
                backgroundColor: 'rgba(6, 11, 18, 0.5)',
              }}
            >
              Not computed (full mode only)
            </div>
            {studyId && backendReady !== false && (
              <button
                type="button"
                className="ref-btn-ghost"
                onClick={onRunFullMode}
                disabled={fullModeRunning}
                style={{ width: '100%', fontSize: '10px', padding: '7px 10px' }}
              >
                {fullModeRunning ? (
                  <>
                    <Loader2 size={12} className="ref-spin" />
                    <span>RUNNING FULL MODE (MC-30)…</span>
                  </>
                ) : (
                  <>
                    <Sparkles size={12} />
                    <span>COMPUTE FULL MODE (30 MC PASSES)</span>
                  </>
                )}
              </button>
            )}
          </div>
        )}
      </div>
    </ReferenceCard>
  );
};
