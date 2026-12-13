import { NoduleItem } from '../types';

export type FindingDecision = 'PENDING' | 'ACCEPTED' | 'REJECTED';
export type ViewPlane = 'axial' | 'coronal' | 'sagittal';
export type WindowPreset = 'lung' | 'mediastinum' | 'bone';

export interface ReviewFinding extends NoduleItem {
  confidence: number | null;
  decision: FindingDecision;
  isSynthetic?: boolean;
}

export interface HistogramBin {
  label: string;
  count: number;
  ratio: number;
}

export interface SliceStats {
  minIntensity: number;
  maxIntensity: number;
  meanIntensity: number;
  histogram: HistogramBin[];
}

export interface StudyReviewState {
  studyId: string;
  patientId: string;
  isSynthetic: boolean;
  sliceCount: number;
  qcStatus: 'PASS' | 'WARN' | 'FAIL' | 'UNAVAILABLE';
  qcFindings: string[];
  findings: ReviewFinding[];
  detectionRun: boolean;
  lungRads: string;
  clinicianName: string;
  clinicianNotes: string;
  signedOff: boolean;
  signedOffAt: string | null;
}

export const LUNG_RADS_OPTIONS = [
  { value: '1', label: 'Lung-RADS 1 — Negative (No nodules / benign)' },
  { value: '2', label: 'Lung-RADS 2 — Benign appearance or behavior' },
  { value: '3', label: 'Lung-RADS 3 — Probably benign (6-mo follow-up)' },
  { value: '4A', label: 'Lung-RADS 4A — Suspicious (3-mo LDCT / PET-CT)' },
  { value: '4B', label: 'Lung-RADS 4B — Very suspicious (Tissue sampling)' },
  { value: '4X', label: 'Lung-RADS 4X — Suspicious with additional features' },
  { value: 'S', label: 'Lung-RADS S — Clinically significant incidental finding' },
];

export function formatMetric(value: number | null | undefined, unit = '', decimals = 1): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return 'Not available';
  }
  return unit ? `${value.toFixed(decimals)} ${unit}` : value.toFixed(decimals);
}

export function formatConfidence(confidence: number | null | undefined): string {
  if (confidence === null || confidence === undefined || !Number.isFinite(confidence)) {
    return 'Not available';
  }
  return `${(confidence * 100).toFixed(1)}%`;
}

export function canSignOff(
  findings: Pick<ReviewFinding, 'decision'>[],
  lungRads: string,
  clinicianName: string
): boolean {
  if (findings.length === 0) return false;
  const allReviewed = findings.every((f) => f.decision === 'ACCEPTED' || f.decision === 'REJECTED');
  return allReviewed && lungRads.trim().length > 0 && clinicianName.trim().length > 0;
}

export function canExportPdf(signedOff: boolean): boolean {
  return signedOff === true;
}

export function createSyntheticSampleStudy(): StudyReviewState {
  return {
    studyId: 'CASE-SYNTHETIC-SAMPLE-01',
    patientId: 'SYNTHETIC-SAMPLE-01',
    isSynthetic: true,
    sliceCount: 196,
    qcStatus: 'PASS',
    qcFindings: [
      'SYNTHETIC SAMPLE: Built-in fallback volume for fresh-clone review',
      'Modality: CT Thoracic Axial Series (196 synthetic slices)',
      'Slice thickness: 1.25 mm (synthetic uniform spacing)',
    ],
    findings: [],
    detectionRun: false,
    lungRads: '',
    clinicianName: '',
    clinicianNotes: '',
    signedOff: false,
    signedOffAt: null,
  };
}

export function getSyntheticSampleFindings(): ReviewFinding[] {
  return [
    {
      nodule_id: 'SYNTH-NODULE-01',
      center_zyx: [92, 240, 326],
      diameter_mm: 14.8,
      volume_mm3: 1696.5,
      lobe: 'Right Upper Lobe (RUL)',
      preliminary_risk: 'Preliminary, requires clinician review',
      confidence: null,
      decision: 'PENDING',
      isSynthetic: true,
      morphometry: {
        nodule_id: 'SYNTH-NODULE-01',
        centroid_zyx: [92, 240, 326],
        effective_diameter_mm: 14.8,
        volume_mm3: 1696.5,
        mean_hu: 38.4,
        std_hu: 24.1,
        max_hu: 92.0,
        min_hu: -110.0,
        sphericity: 0.74,
        spiculation_index: 0.42,
        surface_to_volume_ratio: 0.41,
      },
    },
    {
      nodule_id: 'SYNTH-NODULE-02',
      center_zyx: [124, 292, 178],
      diameter_mm: 6.4,
      volume_mm3: 137.3,
      lobe: 'Left Lower Lobe (LLL)',
      preliminary_risk: 'Preliminary, requires clinician review',
      confidence: null,
      decision: 'PENDING',
      isSynthetic: true,
      morphometry: {
        nodule_id: 'SYNTH-NODULE-02',
        centroid_zyx: [124, 292, 178],
        effective_diameter_mm: 6.4,
        volume_mm3: 137.3,
        mean_hu: -42.0,
        std_hu: 18.5,
        max_hu: 24.0,
        min_hu: -180.0,
        sphericity: 0.88,
        spiculation_index: 0.14,
        surface_to_volume_ratio: 0.69,
      },
    },
  ];
}

export function computeSliceHistogramAndStats(
  grayscaleValues: ArrayLike<number>,
  numBins = 12
): SliceStats {
  const len = grayscaleValues.length;
  if (len === 0 || numBins <= 0) {
    return {
      minIntensity: 0,
      maxIntensity: 0,
      meanIntensity: 0,
      histogram: [],
    };
  }

  let minVal = Infinity;
  let maxVal = -Infinity;
  let sum = 0;
  for (let i = 0; i < len; i++) {
    const v = grayscaleValues[i];
    if (v < minVal) minVal = v;
    if (v > maxVal) maxVal = v;
    sum += v;
  }

  const counts = new Array<number>(numBins).fill(0);
  for (let i = 0; i < len; i++) {
    const v = grayscaleValues[i];
    const binIdx = Math.min(numBins - 1, Math.max(0, Math.floor((v / 256) * numBins)));
    counts[binIdx]++;
  }

  const maxCount = Math.max(1, ...counts);
  const binWidth = Math.round(256 / numBins);
  const histogram: HistogramBin[] = counts.map((count, idx) => ({
    label: `${idx * binWidth}`,
    count,
    ratio: count / maxCount,
  }));

  return {
    minIntensity: minVal,
    maxIntensity: maxVal,
    meanIntensity: sum / len,
    histogram,
  };
}
