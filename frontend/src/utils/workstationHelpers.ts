import { OverlayTab, PlaneTab } from '../components/WorkstationTabs';
import { ViewerOverlayTab } from '../services/api';

export interface WorkstationFinding {
  nodule_id: string;
  study_id?: string;
  center_zyx: [number, number, number];
  centroid_mm?: [number, number, number];
  diameter_mm: number | null;
  volume_mm3: number | null;
  lobe?: string | null;
  calibrated_probability?: number | null;
  raw_probability?: number | null;
  uncertainty_tier?: string | null;
  uncertainty_score?: number | null;
  mc_probabilities?: number[] | null;
  mc_std?: number | null;
  mc_mean_prob?: number | null;
  mc_dropout_passes?: number;
  pipeline_mode?: string;
  detector_backend?: string | null;
  review_status?: string;
  is_synthetic?: boolean;
  data_tier?: string;
}

export interface SchematicPinPlacement {
  noduleId: string;
  lobeLabel: string;
  pinPlaced: boolean;
  xSvg: number;
  ySvg: number;
  normalizedCentroid: [number, number, number] | null;
}

/**
 * Maps UI OverlayTab labels ('Segmentation' | 'Attention' | 'Grad-CAM' | 'Saliency')
 * to the backend ViewerOverlayTab keys.
 */
export function mapOverlayTabToApi(tab: OverlayTab): ViewerOverlayTab {
  switch (tab) {
    case 'Segmentation':
      return 'SEGMENTATION';
    case 'Attention':
      return 'ATTENTION';
    case 'Saliency':
      return 'SALIENCY';
    case 'Grad-CAM':
    default:
      return 'GRAD-CAM';
  }
}

/**
 * Maps UI PlaneTab ('Axial' | 'Coronal' | 'Sagittal') to slice index for a 3D [z, y, x] center.
 */
export function getFindingSlicesAllPlanes(
  centerZyx: [number, number, number] | number[] | undefined,
): Record<PlaneTab, number> {
  const cz = Array.isArray(centerZyx) && Number.isFinite(centerZyx[0]) ? Math.round(centerZyx[0]) : 0;
  const cy = Array.isArray(centerZyx) && Number.isFinite(centerZyx[1]) ? Math.round(centerZyx[1]) : 0;
  const cx = Array.isArray(centerZyx) && Number.isFinite(centerZyx[2]) ? Math.round(centerZyx[2]) : 0;
  return {
    Axial: Math.max(0, cz),
    Coronal: Math.max(0, cy),
    Sagittal: Math.max(0, cx),
  };
}

/**
 * Formats an honest anatomical lobe label or returns 'lobe unavailable' when missing/unknown.
 * Never guesses a lobe when API omits or marks it unknown.
 */
export function formatHonestLobe(lobe: string | null | undefined): {
  label: string;
  available: boolean;
} {
  if (!lobe) return { label: 'lobe unavailable', available: false };
  const trimmed = lobe.trim();
  const lower = trimmed.toLowerCase();
  if (!trimmed || lower === 'unknown' || lower === 'n/a' || lower === 'not available' || lower === 'unavailable') {
    return { label: 'lobe unavailable', available: false };
  }
  return { label: trimmed, available: true };
}

/**
 * Places a schematic pin inside the matching lung lobe box in the 180x130 SVG coordinate space,
 * offset smoothly by normalized [z, y, x] centroid. If lobe is missing/unknown, pinPlaced is false
 * and lobeLabel is 'lobe unavailable'.
 */
export function computeSchematicPin(
  noduleId: string,
  lobe: string | null | undefined,
  centerZyx: number[] | undefined,
  volumeShape: [number, number, number] = [184, 512, 512],
): SchematicPinPlacement {
  const honest = formatHonestLobe(lobe);
  let normalized: [number, number, number] | null = null;
  if (Array.isArray(centerZyx) && centerZyx.length >= 3 && centerZyx.every((v) => Number.isFinite(v))) {
    const zN = Math.max(0, Math.min(1, centerZyx[0] / Math.max(1, volumeShape[0] - 1)));
    const yN = Math.max(0, Math.min(1, centerZyx[1] / Math.max(1, volumeShape[1] - 1)));
    const xN = Math.max(0, Math.min(1, centerZyx[2] / Math.max(1, volumeShape[2] - 1)));
    normalized = [zN, yN, xN];
  }

  if (!honest.available) {
    return {
      noduleId,
      lobeLabel: 'lobe unavailable',
      pinPlaced: false,
      xSvg: 0,
      ySvg: 0,
      normalizedCentroid: normalized,
    };
  }

  const upper = honest.label.toUpperCase();
  // Base lobe regions in the 180x130 schematic SVG viewBox
  // Patient Right Lung (image-left): x ~ 32..74; Patient Left Lung (image-right): x ~ 106..148
  let box: { x0: number; x1: number; y0: number; y1: number };
  if (upper.includes('RUL') || (upper.includes('RIGHT') && upper.includes('UPPER'))) {
    box = { x0: 36, x1: 72, y0: 36, y1: 62 };
  } else if (upper.includes('RML') || (upper.includes('RIGHT') && upper.includes('MIDDLE'))) {
    box = { x0: 34, x1: 72, y0: 68, y1: 86 };
  } else if (upper.includes('RLL') || (upper.includes('RIGHT') && upper.includes('LOWER'))) {
    box = { x0: 34, x1: 72, y0: 90, y1: 110 };
  } else if (upper.includes('LUL') || (upper.includes('LEFT') && upper.includes('UPPER'))) {
    box = { x0: 108, x1: 144, y0: 36, y1: 70 };
  } else if (upper.includes('LLL') || (upper.includes('LEFT') && upper.includes('LOWER'))) {
    box = { x0: 108, x1: 146, y0: 82, y1: 110 };
  } else if (upper.includes('RIGHT')) {
    box = { x0: 36, x1: 72, y0: 44, y1: 102 };
  } else if (upper.includes('LEFT')) {
    box = { x0: 108, x1: 144, y0: 44, y1: 102 };
  } else {
    return {
      noduleId,
      lobeLabel: 'lobe unavailable',
      pinPlaced: false,
      xSvg: 0,
      ySvg: 0,
      normalizedCentroid: normalized,
    };
  }

  const nx = normalized ? normalized[2] : 0.5;
  const nz = normalized ? 1 - normalized[0] : 0.5; // superior slices are smaller z -> higher on SVG or vice versa
  const xSvg = Number((box.x0 + nx * (box.x1 - box.x0)).toFixed(1));
  const ySvg = Number((box.y0 + nz * (box.y1 - box.y0)).toFixed(1));

  return {
    noduleId,
    lobeLabel: honest.label,
    pinPlaced: true,
    xSvg,
    ySvg,
    normalizedCentroid: normalized,
  };
}

/**
 * Computes physical distance in millimeters between two normalized [0..1, 0..1] viewport points
 * using API voxel spacing (dz, dy, dx) and volume dimensions [Z, Y, X].
 */
export function computePhysicalDistanceMm(
  p1: { u: number; v: number },
  p2: { u: number; v: number },
  plane: PlaneTab,
  spacingZyX: [number, number, number],
  volumeShape: [number, number, number],
): number {
  const [dz, dy, dx] = spacingZyX;
  const [dimZ, dimY, dimX] = volumeShape;

  let spanUMm = dimX * dx;
  let spanVMm = dimY * dy;
  if (plane === 'Coronal') {
    spanUMm = dimX * dx;
    spanVMm = dimZ * dz;
  } else if (plane === 'Sagittal') {
    spanUMm = dimY * dy;
    spanVMm = dimZ * dz;
  }

  const duMm = (p2.u - p1.u) * spanUMm;
  const dvMm = (p2.v - p1.v) * spanVMm;
  return Number(Math.hypot(duMm, dvMm).toFixed(2));
}

export type WorkstationShortcutAction =
  | 'next_finding'
  | 'prev_finding'
  | 'accept_finding'
  | 'reject_finding'
  | 'plane_axial'
  | 'plane_coronal'
  | 'plane_sagittal'
  | null;

/**
 * Resolves workstation keyboard shortcuts (J/K findings, A accept, R reject, 1/2/3 planes).
 * Returns null while focus is inside form controls or contentEditable elements.
 */
export function resolveWorkstationShortcut(
  key: string,
  targetTagName: string | undefined,
  isContentEditable: boolean = false,
): WorkstationShortcutAction {
  const tag = (targetTagName || '').toUpperCase();
  if (isContentEditable || tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') {
    return null;
  }
  switch (key.toLowerCase()) {
    case 'j':
      return 'next_finding';
    case 'k':
      return 'prev_finding';
    case 'a':
      return 'accept_finding';
    case 'r':
      return 'reject_finding';
    case '1':
      return 'plane_axial';
    case '2':
      return 'plane_coronal';
    case '3':
      return 'plane_sagittal';
    default:
      return null;
  }
}
