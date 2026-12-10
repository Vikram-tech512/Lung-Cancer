import React from 'react';
import { Activity, ArrowUpRight, Box, Clock, Crosshair, Gauge, Layers } from 'lucide-react';
import { getProbabilityBand, NotchedCard, WorkstationStateBlock } from './ui/NotchedCard';
import { LungHuHistogramsResponse } from '../services/api';
import { formatHonestLobe, WorkstationFinding } from '../utils/workstationHelpers';

export interface MetricsAndFindingsColumnProps {
  backendReady: boolean | null;
  studyId: string;
  latencyMs: number | null;
  findings: WorkstationFinding[];
  selectedNoduleId: string;
  operatingThreshold: number | null;
  onJumpToFinding: (finding: WorkstationFinding) => void;
  histograms: LungHuHistogramsResponse | null;
}

const METRIC_ICON_MAP = {
  candidates: Layers,
  probability: Gauge,
  diameter: Crosshair,
  volume: Box,
  sigma: Activity,
  latency: Clock,
};

const MiniHistogramBars: React.FC<{
  title: string;
  counts: number[];
  meanHu: number | null;
  voxelCount: number;
  accent: string;
}> = ({ title, counts, meanHu, voxelCount, accent }) => {
  const maxCount = Math.max(1, ...counts);
  return (
    <div
      style={{
        backgroundColor: '#121316',
        border: '1px solid var(--border-subtle)',
        borderRadius: 'var(--radius-md)',
        padding: '10px',
        display: 'flex',
        flexDirection: 'column',
        gap: '6px',
      }}
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', gap: '4px' }}>
        <span style={{ fontFamily: 'var(--font-mono)', fontSize: '10px', color: 'var(--text-secondary)' }}>
          {title}
        </span>
        <span className="tabular-nums" style={{ fontFamily: 'var(--font-mono)', fontSize: '9px', color: 'var(--text-muted)' }}>
          {meanHu !== null ? `${meanHu} HU` : 'N/A'}
        </span>
      </div>

      <div
        aria-label={`${title} histogram`}
        style={{
          height: '46px',
          display: 'flex',
          alignItems: 'flex-end',
          gap: '1.5px',
          paddingTop: '4px',
        }}
      >
        {counts.map((c, idx) => {
          const pct = Math.max(3, Math.round((c / maxCount) * 100));
          return (
            <div
              key={idx}
              style={{
                flex: 1,
                height: `${pct}%`,
                backgroundColor: accent,
                opacity: c > 0 ? 0.88 : 0.16,
                borderRadius: '2px 2px 0 0',
              }}
              title={`Bin ${idx}: ${c} voxels`}
            />
          );
        })}
      </div>

      <div className="tabular-nums" style={{ fontFamily: 'var(--font-mono)', fontSize: '9px', color: 'var(--text-muted)' }}>
        {voxelCount.toLocaleString()} mask voxels
      </div>
    </div>
  );
};

export const MetricsAndFindingsColumn: React.FC<MetricsAndFindingsColumnProps> = ({
  backendReady,
  studyId,
  latencyMs,
  findings,
  selectedNoduleId,
  operatingThreshold,
  onJumpToFinding,
  histograms,
}) => {
  const scoredProbs = findings
    .map((f) => f.calibrated_probability ?? f.raw_probability)
    .filter((p): p is number => typeof p === 'number' && Number.isFinite(p));
  const topProb = scoredProbs.length > 0 ? Math.max(...scoredProbs) : null;
  const activeFinding = findings.find((f) => f.nodule_id === selectedNoduleId) || findings[0] || null;
  const sigmaVal = activeFinding?.mc_std ?? activeFinding?.uncertainty_score ?? null;

  const metricCards: Array<{
    key: keyof typeof METRIC_ICON_MAP;
    label: string;
    value: string;
    accentColor: string;
  }> = [
    {
      key: 'candidates',
      label: 'Candidates',
      value: findings.length > 0 ? `${findings.length}` : studyId ? '0' : 'N/A',
      accentColor: 'var(--accent-blue)',
    },
    {
      key: 'probability',
      label: 'Top probability',
      value: topProb !== null ? `${(topProb * 100).toFixed(1)}%` : 'N/A',
      accentColor: 'var(--accent-orange)',
    },
    {
      key: 'diameter',
      label: 'Diameter',
      value: typeof activeFinding?.diameter_mm === 'number' ? `${activeFinding.diameter_mm.toFixed(1)} mm` : 'N/A',
      accentColor: 'var(--accent-purple)',
    },
    {
      key: 'volume',
      label: 'Volume',
      value: typeof activeFinding?.volume_mm3 === 'number' ? `${Math.round(activeFinding.volume_mm3)} mm³` : 'N/A',
      accentColor: 'var(--accent-teal)',
    },
    {
      key: 'sigma',
      label: 'Uncertainty σ',
      value: typeof sigmaVal === 'number' && Number.isFinite(sigmaVal) ? sigmaVal.toFixed(4) : 'N/A',
      accentColor: 'var(--accent-pink)',
    },
    {
      key: 'latency',
      label: 'Latency',
      value: backendReady === true && latencyMs !== null ? `${latencyMs} ms` : 'N/A',
      accentColor: 'var(--accent-green)',
    },
  ];

  const legendBands =
    operatingThreshold !== null
      ? [operatingThreshold, operatingThreshold * 0.75, operatingThreshold * 0.25].map((sampleP) =>
          getProbabilityBand(sampleP, operatingThreshold),
        )
      : [getProbabilityBand(null, null)];

  return (
    <div className="ws-col ws-col--right">
      {/* 2-up Notched Metric Cards */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(2, minmax(0, 1fr))',
          gap: '12px',
        }}
      >
        {metricCards.map((m) => {
          const Icon = METRIC_ICON_MAP[m.key];
          return (
            <NotchedCard
              key={m.key}
              fill="#1c1d20"
              actionBg="#24262b"
              actionColor="#ffffff"
              actionIcon={<Icon size={15} style={{ color: m.accentColor }} />}
              actionAriaLabel={`${m.label} metric`}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <span
                  style={{
                    width: '8px',
                    height: '8px',
                    borderRadius: '9999px',
                    backgroundColor: m.accentColor,
                    flexShrink: 0,
                  }}
                />
                <span style={{ fontSize: '11px', color: 'var(--text-muted)', fontWeight: 500 }}>
                  {m.label}
                </span>
              </div>
              <div
                className="tabular-nums"
                style={{
                  fontSize: '20px',
                  fontWeight: 700,
                  letterSpacing: '-0.02em',
                  color: 'var(--text-primary)',
                  marginTop: '4px',
                }}
              >
                {m.value}
              </div>
            </NotchedCard>
          );
        })}
      </div>

      {/* Coloured Finding Cards Section (Notched) */}
      <section className="ws-card" aria-label="Coloured finding cards">
        <div className="ws-card-title-row">
          <div>
            <h2 className="ws-card-title">Finding Cards</h2>
            <p className="ws-card-subtitle">
              Coloured by frozen threshold ({operatingThreshold !== null ? operatingThreshold.toFixed(4) : 'N/A'})
            </p>
          </div>
          <div style={{ display: 'flex', gap: '4px', flexWrap: 'wrap' }}>
            {legendBands.map((b) => (
              <span
                key={b.band}
                style={{
                  backgroundColor: b.bg,
                  color: b.fg,
                  fontSize: '9px',
                  fontWeight: 700,
                  padding: '2px 7px',
                  borderRadius: 'var(--radius-pill)',
                }}
              >
                {b.band === 'at_or_above'
                  ? `Orange ${b.rangeLabel}`
                  : b.band === 'just_below'
                  ? `Purple ${b.rangeLabel}`
                  : `Teal ${b.rangeLabel}`}
              </span>
            ))}
          </div>
        </div>

        {backendReady === false ? (
          <WorkstationStateBlock variant="error" message="Backend unreachable — finding cards offline" />
        ) : findings.length === 0 ? (
          <NotchedCard
            fill="#16171a"
            actionBg="#24262b"
            actionColor="#8b909c"
            actionIcon={<ArrowUpRight size={16} />}
            actionAriaLabel="No active finding to jump to"
            actionDisabled
          >
            <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
              {studyId ? `Study ${studyId}` : 'No study selected'}
            </span>
            <div style={{ fontSize: '15px', fontWeight: 600, color: 'var(--text-primary)' }}>
              No findings assessed yet
            </div>
            <div style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
              Load a scan or run inference to inspect calibrated finding cards.
            </div>
          </NotchedCard>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '10px', maxHeight: '360px', overflowY: 'auto' }}>
            {findings.map((f) => {
              const prob = f.calibrated_probability ?? f.raw_probability ?? null;
              const band = getProbabilityBand(prob, operatingThreshold);
              const lobeInfo = formatHonestLobe(f.lobe);
              const isSelected = f.nodule_id === selectedNoduleId;
              const mcSamples = Array.isArray(f.mc_probabilities)
                ? f.mc_probabilities.filter((v) => typeof v === 'number' && Number.isFinite(v))
                : [];

              return (
                <NotchedCard
                  key={f.nodule_id}
                  fill={band.bg}
                  textColor={band.fg}
                  stroke={isSelected ? '#ffffff' : 'rgba(255,255,255,0.14)'}
                  actionBg="#0b0c0e"
                  actionColor="#ffffff"
                  actionIcon={<ArrowUpRight size={16} />}
                  actionAriaLabel={`Jump to ${f.nodule_id} across all three planes`}
                  onActionClick={() => onJumpToFinding(f)}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '6px', paddingRight: '38px' }}>
                    <span style={{ fontFamily: 'var(--font-mono)', fontSize: '10px', fontWeight: 700, opacity: 0.88 }}>
                      {f.nodule_id} · {lobeInfo.label}
                    </span>
                    <span
                      style={{
                        backgroundColor: band.subtleBg,
                        color: band.fg,
                        fontSize: '9px',
                        fontWeight: 700,
                        padding: '2px 7px',
                        borderRadius: 'var(--radius-pill)',
                      }}
                    >
                      {band.label}
                    </span>
                  </div>

                  <div style={{ display: 'flex', alignItems: 'baseline', gap: '10px' }}>
                    <span className="tabular-nums" style={{ fontSize: '20px', fontWeight: 700 }}>
                      {prob !== null ? `${(prob * 100).toFixed(1)}%` : 'N/A'}
                    </span>
                    <span className="tabular-nums" style={{ fontSize: '12px', fontWeight: 600, opacity: 0.85 }}>
                      {typeof f.diameter_mm === 'number' ? `${f.diameter_mm.toFixed(1)} mm` : 'N/A'}
                    </span>
                  </div>

                  {/* Real MC-dropout mini strip */}
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '3px', paddingRight: '46px' }}>
                    <div style={{ fontFamily: 'var(--font-mono)', fontSize: '9px', opacity: 0.82 }}>
                      {mcSamples.length > 0 ? `MC-dropout (${mcSamples.length} samples)` : 'No MC samples'}
                    </div>
                    {mcSamples.length > 0 && (
                      <div
                        aria-label={`MC-dropout sample strip for ${f.nodule_id}`}
                        style={{ display: 'flex', alignItems: 'flex-end', gap: '2px', height: '14px' }}
                      >
                        {mcSamples.map((s, idx) => (
                          <div
                            key={idx}
                            style={{
                              flex: 1,
                              height: `${Math.max(15, Math.round(Math.min(1, Math.max(0, s)) * 100))}%`,
                              backgroundColor: band.fg,
                              opacity: 0.78,
                              borderRadius: '1px',
                            }}
                            title={`Pass ${idx + 1}: ${(s * 100).toFixed(1)}%`}
                          />
                        ))}
                      </div>
                    )}
                  </div>
                </NotchedCard>
              );
            })}
          </div>
        )}
      </section>

      {/* Left / Right Lung HU Histograms */}
      <section className="ws-card" aria-label="Lung HU histograms">
        <div className="ws-card-title-row">
          <div>
            <h2 className="ws-card-title">Lung HU Histograms</h2>
            <p className="ws-card-subtitle">
              {histograms?.status === 'AVAILABLE'
                ? `${histograms.hu_range[0]}..${histograms.hu_range[1]} HU (${histograms.bin_width} HU bins)`
                : 'Left & right split at midline'}
            </p>
          </div>
          <span
            style={{
              fontFamily: 'var(--font-mono)',
              fontSize: '10px',
              padding: '3px 9px',
              borderRadius: 'var(--radius-pill)',
              backgroundColor: 'var(--bg-surface)',
              border: '1px solid var(--border-card)',
              color: 'var(--text-secondary)',
            }}
          >
            algorithmic lung mask
          </span>
        </div>

        {histograms?.status === 'AVAILABLE' && histograms.patient_right && histograms.patient_left ? (
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '10px' }}>
            <MiniHistogramBars
              title="Right Lung (img-left)"
              counts={histograms.patient_right.counts}
              meanHu={histograms.patient_right.mean_hu}
              voxelCount={histograms.patient_right.voxel_count}
              accent="var(--accent-blue)"
            />
            <MiniHistogramBars
              title="Left Lung (img-right)"
              counts={histograms.patient_left.counts}
              meanHu={histograms.patient_left.mean_hu}
              voxelCount={histograms.patient_left.voxel_count}
              accent="var(--accent-teal)"
            />
          </div>
        ) : (
          <WorkstationStateBlock
            variant="empty"
            message={histograms?.status === 'UNAVAILABLE' ? 'UNAVAILABLE' : 'Awaiting lung mask'}
            detail={histograms?.reason || 'Load a CT volume with lung parenchyma mask to compute HU histograms.'}
          />
        )}
      </section>
    </div>
  );
};
