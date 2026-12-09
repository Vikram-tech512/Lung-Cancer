import React from 'react';
import { ReferenceCard } from './ui/ReferenceCard';
import { CandidateMorphometry, StudyCandidate } from '../services/api';

export interface MorphometryCardProps {
  candidate: StudyCandidate | null;
  liveMorphometry?: CandidateMorphometry | null;
}

export interface MorphometryRowData {
  label: 'VOLUME' | 'CENTROID' | 'COMPACTNESS' | 'IRREGULARITY';
  hint: string;
  value: string;
}

export function formatMorphometryDescriptors(
  candidate: StudyCandidate | null | undefined,
  liveMorphometry?: CandidateMorphometry | null,
): { rows: MorphometryRowData[]; maskValid: boolean; statusText: string } {
  const morph: CandidateMorphometry | undefined = liveMorphometry || candidate?.morphometry;
  const maskValid =
    Boolean(candidate) &&
    Boolean(morph) &&
    morph?.mask_valid !== false &&
    typeof morph?.sphericity === 'number' &&
    Number.isFinite(morph.sphericity);

  const vol = maskValid && typeof morph?.volume_mm3 === 'number' ? morph.volume_mm3 : null;
  const diam =
    maskValid && typeof morph?.effective_diameter_mm === 'number'
      ? morph.effective_diameter_mm
      : maskValid && typeof candidate?.diameter_mm === 'number'
      ? candidate.diameter_mm
      : null;

  const centVox = morph?.centroid_zyx || candidate?.center_zyx;
  const centMm = morph?.centroid_mm || candidate?.centroid_mm;

  const volumeText =
    vol !== null
      ? `${vol.toFixed(1)} mm³${diam !== null ? ` · Ø ${diam.toFixed(1)} mm` : ''}`
      : 'N/A';

  let centroidText = 'N/A';
  if (
    maskValid &&
    Array.isArray(centMm) &&
    centMm.length >= 3 &&
    Array.isArray(centVox) &&
    centVox.length >= 3
  ) {
    centroidText = `(${centMm[0].toFixed(1)}, ${centMm[1].toFixed(1)}, ${centMm[2].toFixed(1)}) · [${Math.round(
      centVox[0],
    )}, ${Math.round(centVox[1])}, ${Math.round(centVox[2])}]`;
  } else if (maskValid && Array.isArray(centVox) && centVox.length >= 3) {
    centroidText = `[${Math.round(centVox[0])}, ${Math.round(centVox[1])}, ${Math.round(centVox[2])}] vox`;
  }

  const compactnessText =
    maskValid && typeof morph?.sphericity === 'number' ? morph.sphericity.toFixed(3) : 'N/A';

  const irrVal =
    typeof morph?.irregularity === 'number'
      ? morph.irregularity
      : typeof morph?.surface_irregularity === 'number'
      ? morph.surface_irregularity
      : typeof morph?.sphericity === 'number'
      ? Math.max(0, 1 - morph.sphericity)
      : null;

  const irregularityText = maskValid && irrVal !== null ? irrVal.toFixed(3) : 'N/A';

  const statusText = !candidate
    ? 'Select a candidate to inspect region-grown 3D morphometry.'
    : maskValid
    ? 'Computed from the region-grown 3D mask.'
    : `Region-grown 3D mask ${morph?.mask_status ? `(${morph.mask_status})` : 'invalid/unavailable'} — descriptors set to N/A.`;

  return {
    maskValid,
    statusText,
    rows: [
      { label: 'VOLUME', hint: 'mm³ · diameter', value: volumeText },
      { label: 'CENTROID', hint: 'mm · voxel', value: centroidText },
      { label: 'COMPACTNESS', hint: '1.0 = perfect sphere', value: compactnessText },
      { label: 'IRREGULARITY', hint: '0 = smooth', value: irregularityText },
    ],
  };
}

export const MorphometryCard: React.FC<MorphometryCardProps> = ({ candidate, liveMorphometry }) => {
  const { rows, statusText } = formatMorphometryDescriptors(candidate, liveMorphometry);

  return (
    <ReferenceCard sectionLabel="06 · MORPHOMETRY" heading="Lesion Descriptors">
      <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
        {rows.map((row) => (
          <div
            key={row.label}
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'baseline',
              gap: '12px',
              paddingBottom: '8px',
              borderBottom: '1px solid var(--border-subtle)',
            }}
          >
            <div>
              <div
                style={{
                  fontFamily: 'var(--font-mono)',
                  fontSize: '11px',
                  letterSpacing: '0.12em',
                  color: 'var(--text-secondary)',
                }}
              >
                {row.label}
              </div>
              <div style={{ fontSize: '11px', color: 'var(--text-muted)' }}>{row.hint}</div>
            </div>
            <div
              className="tabular-nums"
              style={{
                fontFamily: 'var(--font-mono)',
                fontSize: '12px',
                fontWeight: 600,
                color: row.value === 'N/A' ? 'var(--text-muted)' : 'var(--text-primary)',
                textAlign: 'right',
              }}
            >
              {row.value}
            </div>
          </div>
        ))}
      </div>
      <div style={{ fontSize: '11px', color: 'var(--text-muted)' }}>{statusText}</div>
    </ReferenceCard>
  );
};
