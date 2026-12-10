/**
 * frontend/src/services/api.ts
 * =============================
 * Unified API Client for Lung Nodule AI Research Platform.
 * Proxies through Vite / Nginx to FastAPI backend at port 8000.
 */

/**
 * frontend/src/services/api.ts
 * =============================
 * Unified API Client for Lung Nodule AI Research Platform.
 *
 * Backend URL resolution order (Task 1):
 *   1. localStorage ('backend_url' or 'api_base_url')
 *   2. import.meta.env.VITE_API_BASE_URL
 *   3. Relative '/api/v2' (proxied by Vite/server)
 */

import { extractPreviewSliceRGBA, ViewingPlane } from '../utils/coordinateTransforms';

export function getStoredBackendUrl(): string {
  try {
    const val = localStorage.getItem('backend_url') || localStorage.getItem('api_base_url');
    return val ? val.trim() : '';
  } catch {
    return '';
  }
}

export function setStoredBackendUrl(url: string): void {
  try {
    const clean = url.trim();
    if (clean) {
      localStorage.setItem('backend_url', clean);
    } else {
      localStorage.removeItem('backend_url');
      localStorage.removeItem('api_base_url');
    }
    API_BASE = getApiBase();
  } catch {}
}

export function getStoredApiKey(): string {
  try {
    const key = localStorage.getItem('api_access_token') || localStorage.getItem('api_key');
    return key ? key.trim() : '';
  } catch {
    return '';
  }
}

export function setStoredApiKey(key: string): void {
  try {
    const clean = key.trim();
    if (clean) {
      localStorage.setItem('api_access_token', clean);
    } else {
      localStorage.removeItem('api_access_token');
      localStorage.removeItem('api_key');
    }
  } catch {}
}

export function isLocalhostHost(hostname: string): boolean {
  const h = hostname.toLowerCase();
  return h === 'localhost' || h === '127.0.0.1' || h === '::1' || h === '[::1]';
}

export function validateBackendUrl(
  rawUrl: string,
  pageProtocol?: string,
): { valid: boolean; normalized: string; error?: string } {
  const trimmed = rawUrl.trim().replace(/\/+$/, '');
  if (!trimmed) {
    return { valid: true, normalized: '/api/v2' };
  }
  if (trimmed.startsWith('/')) {
    return { valid: true, normalized: '/api/v2' };
  }
  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    return {
      valid: false,
      normalized: '/api/v2',
      error: 'Enter a valid http(s) origin URL (e.g. https://api.example.com) or leave empty for /api/v2.',
    };
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    return {
      valid: false,
      normalized: '/api/v2',
      error: `Unsupported URL scheme "${parsed.protocol}". Only http:// and https:// are supported.`,
    };
  }
  const activeProtocol =
    pageProtocol ?? (typeof window !== 'undefined' ? window.location?.protocol : undefined);
  if (activeProtocol === 'https:' && parsed.protocol !== 'https:' && !isLocalhostHost(parsed.hostname)) {
    return {
      valid: false,
      normalized: '/api/v2',
      error:
        'Non-HTTPS backend URLs are blocked when this page is served over HTTPS. Use an HTTPS tunnel (e.g. Cloudflare Tunnel) or http://localhost (which may trigger a browser "Local Network Access" prompt).',
    };
  }
  return { valid: true, normalized: normalizeBackendUrl(trimmed) };
}

export function normalizeBackendUrl(rawUrl: string): string {
  const trimmed = rawUrl.trim().replace(/\/+$/, '');
  if (!trimmed || trimmed.startsWith('/')) return '/api/v2';
  try {
    const parsed = new URL(trimmed);
    if (isLocalhostHost(parsed.hostname) && parsed.port === '31415') {
      return '/api/v2';
    }
    return `${parsed.origin}/api/v2`;
  } catch {
    // Strip accidental /v1, /api/v1, or /v1/api/v2 suffixes before normalizing to /api/v2
    const stripped = trimmed.replace(/\/(?:v1(?:\/api\/v2)?|api\/v1)$/i, '').replace(/\/+$/, '');
    if (/^https?:\/\/(?:localhost|127\.0\.0\.1):31415(?:\/|$)/i.test(stripped)) {
      return '/api/v2';
    }
    return stripped.endsWith('/api/v2') ? stripped : `${stripped}/api/v2`;
  }
}

export function getApiBase(): string {
  const custom = getStoredBackendUrl();
  if (custom) {
    const check = validateBackendUrl(custom);
    return check.valid ? check.normalized : '/api/v2';
  }
  if (import.meta.env?.VITE_API_BASE_URL) {
    return normalizeBackendUrl(import.meta.env.VITE_API_BASE_URL as string);
  }
  return '/api/v2';
}

export function getApiV1Base(): string {
  return getApiBase().replace(/\/api\/v2$/, '/api/v1');
}

export function getApiHeaders(extra: Record<string, string> = {}): Record<string, string> {
  const apiKey = getStoredApiKey();
  const headers: Record<string, string> = { ...extra };
  if (apiKey) {
    headers['X-API-Key'] = apiKey;
  }
  return headers;
}

export interface ApiTelemetrySnapshot {
  latencyMs: number | null;
  requestId: string | null;
}

let lastTelemetry: ApiTelemetrySnapshot = { latencyMs: null, requestId: null };
const telemetryListeners = new Set<(snap: ApiTelemetrySnapshot) => void>();

export function getLastApiTelemetry(): ApiTelemetrySnapshot {
  return lastTelemetry;
}

export function subscribeApiTelemetry(listener: (snap: ApiTelemetrySnapshot) => void): () => void {
  telemetryListeners.add(listener);
  listener(lastTelemetry);
  return () => {
    telemetryListeners.delete(listener);
  };
}

export function recordApiTelemetry(response: Response | null | undefined, clientElapsedMs: number): void {
  const reqId = response?.headers?.get?.('X-Request-ID') || response?.headers?.get?.('x-request-id') || null;
  const serverMsRaw = response?.headers?.get?.('X-Process-Time-Ms') || response?.headers?.get?.('x-process-time-ms');
  const parsedServerMs = serverMsRaw ? Number(serverMsRaw) : NaN;
  const latencyMs = Number.isFinite(parsedServerMs)
    ? Math.round(parsedServerMs)
    : Number.isFinite(clientElapsedMs)
    ? Math.round(clientElapsedMs)
    : null;

  lastTelemetry = {
    latencyMs,
    requestId: reqId || lastTelemetry.requestId,
  };
  telemetryListeners.forEach((cb) => cb(lastTelemetry));
}

export interface SliceRenderResult {
  imageBitmap?: ImageBitmap;
  rgbaSlice?: { width: number; height: number; rgba: Uint8ClampedArray };
  totalSlices: number;
}

export interface SliceSource {
  readonly isStaticPreview: boolean;
  loadSlice(plane: ViewingPlane, sliceIndex: number): Promise<SliceRenderResult>;
}

export interface DemoCaseIndexEntry {
  case_id: string;
  series_uid: string;
  split: string;
  subset: string;
  finding_count: number;
  below_threshold_count?: number;
  reference_count: number;
  missed_count: number;
  thumbnail: string;
  meta_url: string;
  volume_url: string;
  volume_bytes: number;
}

export interface DemoCaseMeta {
  case_id: string;
  series_uid: string;
  split: string;
  subset: string;
  original_shape_zyx: [number, number, number];
  original_spacing_zyx: [number, number, number];
  origin_xyz: [number, number, number];
  preview_shape_zyx: [number, number, number];
  preview_spacing_zyx: [number, number, number];
  crop_offset_zyx: [number, number, number];
  scale_to_original: [number, number, number];
  detector_name: string;
  classifier_checkpoint: string;
  mode?: string;
  operating_threshold?: number;
  stage_timings_ms: Record<string, number>;
  findings: any[];
  below_threshold_findings?: any[];
  detector_only_candidates?: any[];
  reference_annotations: Array<{
    ref_id: string;
    world_xyz_mm: [number, number, number];
    diameter_mm: number;
    voxel_zyx: [number, number, number];
  }>;
  disclaimer?: string;
}

export class StaticSliceSource implements SliceSource {
  readonly isStaticPreview = true;
  private volumePromise: Promise<Uint8Array> | null = null;

  constructor(
    private volumeUrl: string,
    private previewShapeZyx: [number, number, number],
  ) {}

  private getVolume(): Promise<Uint8Array> {
    if (!this.volumePromise) {
      this.volumePromise = (async () => {
        const res = await fetch(this.volumeUrl);
        if (!res.ok) throw new Error(`Failed to fetch demo volume (${res.status})`);
        if (typeof DecompressionStream !== 'undefined' && res.body) {
          const ds = new DecompressionStream('gzip');
          const decompressed = res.body.pipeThrough(ds);
          const buf = await new Response(decompressed).arrayBuffer();
          return new Uint8Array(buf);
        }
        const buf = await res.arrayBuffer();
        return new Uint8Array(buf);
      })();
    }
    return this.volumePromise;
  }

  async loadSlice(plane: ViewingPlane, sliceIndex: number): Promise<SliceRenderResult> {
    const bytes = await this.getVolume();
    const [D, H, W] = this.previewShapeZyx;
    const totalSlices = plane === 'axial' ? D : plane === 'coronal' ? H : W;
    const rgbaSlice = extractPreviewSliceRGBA(bytes, this.previewShapeZyx, plane, sliceIndex);
    return { rgbaSlice, totalSlices };
  }
}

export async function loadDemoCasesIndex(): Promise<{
  cases: DemoCaseIndexEntry[];
  disclaimer: string;
  operating_threshold?: number;
}> {
  const res = await fetch('/demo/cases.json');
  if (!res.ok) throw new Error(`Failed to load demo index (${res.status})`);
  return res.json();
}

export async function loadDemoCaseMeta(metaUrl: string): Promise<DemoCaseMeta> {
  const res = await fetch(metaUrl);
  if (!res.ok) throw new Error(`Failed to load demo case meta (${res.status})`);
  return res.json();
}

export async function loadDemoMetrics(): Promise<any> {
  const res = await fetch('/demo/metrics.json');
  if (!res.ok) throw new Error(`Failed to load demo metrics (${res.status})`);
  return res.json();
}

export async function trackedFetch(
  url: string,
  options: RequestInit = {},
  fetchFn: typeof fetch = fetch,
): Promise<Response> {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const res = await fetchFn(url, options);
  const dt = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
  recordApiTelemetry(res, dt);
  return res;
}

export async function fetchProtectedSliceBlobUrl(
  url: string,
  fetchFn: typeof fetch = fetch,
): Promise<{ objectUrl: string | null; authRequired: boolean; status: number }> {
  const res = await trackedFetch(url, { headers: getApiHeaders() }, fetchFn);
  if (res.status === 401) {
    return { objectUrl: null, authRequired: true, status: 401 };
  }
  if (!res.ok) {
    return { objectUrl: null, authRequired: false, status: res.status };
  }
  const blob = await res.blob();
  return { objectUrl: URL.createObjectURL(blob), authRequired: false, status: res.status };
}

export async function parseJsonResponse<T = unknown>(response: Response): Promise<T> {
  const contentType = response.headers?.get?.('content-type') || '';
  if (contentType && !contentType.toLowerCase().includes('json')) {
    throw new Error(`Expected JSON response, received ${contentType}`);
  }

  let data: unknown;
  if (typeof response.text === 'function') {
    const rawText = await response.text();
    const trimmed = rawText.trim();
    if (!trimmed || trimmed.startsWith('<')) {
      throw new Error('Expected JSON response, received HTML or empty body');
    }
    data = JSON.parse(trimmed);
  } else if (typeof response.json === 'function') {
    data = await response.json();
  } else {
    throw new Error('Response does not support JSON parsing');
  }

  if (!data || typeof data !== 'object') {
    throw new Error('Expected JSON object response');
  }
  return data as T;
}

export async function checkBackendHealth(
  fetchFn: typeof fetch = fetch,
  signal?: AbortSignal,
): Promise<{ ready: boolean; statusText: string }> {
  try {
    const base = getApiBase();
    const headers = getApiHeaders();
    const testUrl = base.endsWith('/api/v2') ? `${base}/health` : `${base}/api/v2/health`;
    const r = await trackedFetch(testUrl, { headers, signal }, fetchFn);
    if (r && r.status === 401) {
      return { ready: false, statusText: 'Auth Failed (401)' };
    }
    if (!r || !r.ok) {
      return { ready: false, statusText: 'Unreachable' };
    }
    const payload = await parseJsonResponse<{ status?: unknown }>(r);
    if (typeof payload.status !== 'string' || !payload.status.trim()) {
      return { ready: false, statusText: 'Unreachable' };
    }
    return { ready: true, statusText: 'Connected' };
  } catch {
    return { ready: false, statusText: 'Unreachable' };
  }
}

export async function fetchCasesList<T = any>(
  fetchFn: typeof fetch = fetch,
): Promise<{ cases: T[]; ok: boolean; statusText?: string }> {
  try {
    const base = getApiBase();
    const r = await trackedFetch(`${base}/cases`, { headers: getApiHeaders() }, fetchFn);
    if (r && r.status === 401) {
      return { cases: [], ok: false, statusText: 'Auth Failed (401)' };
    }
    if (!r || !r.ok) {
      return { cases: [], ok: false, statusText: 'Unreachable' };
    }
    const payload = await parseJsonResponse<{ cases?: unknown }>(r);
    if (!Array.isArray(payload.cases)) {
      return { cases: [], ok: false, statusText: 'Unreachable' };
    }
    return { cases: payload.cases as T[], ok: true };
  } catch {
    return { cases: [], ok: false, statusText: 'Unreachable' };
  }
}

export let API_BASE: string = getApiBase();

export function updateApiBase(newUrl?: string): string {
  if (newUrl !== undefined) {
    setStoredBackendUrl(newUrl);
  }
  API_BASE = getApiBase();
  return API_BASE;
}

async function request<T>(endpoint: string, options: RequestInit = {}): Promise<T> {
  const base = getApiBase();
  const headers = getApiHeaders({
    'Content-Type': 'application/json',
    ...(options.headers as Record<string, string> || {})
  });

  const response = await trackedFetch(`${base}${endpoint}`, {
    ...options,
    headers
  });

  if (!response.ok) {
    if (response.status === 413) {
      throw new Error('Upload limit exceeded (HTTP 413). CT scans can exceed edge proxy upload limits (100 MB). Please use "Load example scan" to load verified research CT volumes.');
    }
    const errorText = await response.text();
    throw new Error(`HTTP ${response.status}: ${errorText}`);
  }

  return parseJsonResponse<T>(response);
}

export const api = {
  // System Health
  health: () => request<{ status: string; version: string; active_models: string[]; disclaimer: string }>('/health'),

  // Case Management
  listCases: () => request<{ cases: any[] }>('/cases'),
  getNodules: (studyId: string) =>
    request<{
      study_id: string;
      patient_id?: string;
      series_id?: string;
      slice_count?: number;
      slice_thickness?: number;
      pixel_spacing?: number[];
      is_synthetic?: boolean;
      data_tier?: string;
      nodules: any[];
    }>(`/nodules/${studyId}`),

  // DICOM Intake & Quality Gate
  uploadDicom: (formData?: FormData) => {
    const base = getApiBase();
    const headers = getApiHeaders();
    return fetch(`${base}/dicom/upload`, {
      method: 'POST',
      headers,
      body: formData
    }).then(async res => {
      if (!res.ok) {
        if (res.status === 413) {
          throw new Error('Upload limit exceeded (HTTP 413). CT scans can exceed edge proxy upload limits (100 MB). Please use "Load example scan" to load verified research CT volumes.');
        }
        const err = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(err.detail || `Upload failed with status ${res.status}`);
      }
      return res.json();
    });
  },
  getQCReport: (studyId: string) => request<any>(`/dicom/${studyId}/quality`),

  // Classification & Multimodal Ensemble
  classifyNodule: (noduleId: string, studyId?: string) =>
    request<any>(`/classify/${noduleId}${studyId ? `?study_id=${encodeURIComponent(studyId)}` : ''}`, { method: 'POST' }),

  // 3D Morphometry & Radiomics
  getMorphometry: (noduleId: string, studyId?: string) =>
    request<any>(`/morphometry/${noduleId}${studyId ? `?study_id=${encodeURIComponent(studyId)}` : ''}`),

  // Explainable AI (3D Grad-CAM, Integrated Gradients, Attention Rollout)
  getXAI: (noduleId: string, method: 'gradcam3d' | 'integrated_gradients' | 'attention_rollout3d' = 'gradcam3d', studyId?: string) =>
    request<any>(`/xai/${noduleId}/${method}${studyId ? `?study_id=${encodeURIComponent(studyId)}` : ''}`),

  locateNodule: (noduleId: string, studyId?: string) =>
    request<any>(`/xai/${noduleId}/locate${studyId ? `?study_id=${encodeURIComponent(studyId)}` : ''}`),

  // Benchmarking & Robustness
  getBenchmark: () => request<any>('/benchmark'),
  perturbStudy: (studyId: string, perturbationType: string, severity: number) =>
    request<any>(`/robustness/${studyId}/perturb`, {
      method: 'POST',
      body: JSON.stringify({ perturbation_type: perturbationType, severity })
    }),

  // Model Registry & Experiment Tracking
  getRegistry: () => request<{ models: any[] }>('/registry'),
  promoteModel: (modelName: string, version: string, stage: string) =>
    request<any>(`/registry/${modelName}/promote`, {
      method: 'POST',
      body: JSON.stringify({ version, stage })
    }),
  getExperiments: () => request<{ runs: any[] }>('/experiments'),
  startTraining: (modelName: string, epochs: number = 50, batchSize: number = 4, lr: number = 1e-4) => {
    const data = new FormData();
    data.append('model_name', modelName);
    data.append('epochs', epochs.toString());
    data.append('batch_size', batchSize.toString());
    data.append('learning_rate', lr.toString());
    const base = getApiBase();
    const headers = getApiHeaders();
    return fetch(`${base}/training/start`, {
      method: 'POST',
      headers,
      body: data
    }).then(res => res.json());
  },
  getUncertaintyConfig: () => request<any>('/config/uncertainty'),
  getModelMetrics: () => request<any>('/model/metrics'),
  getSegmentation: (noduleId: string, studyId?: string, plane: string = 'axial', sliceIndex?: number) =>
    request<any>(
      `/segmentation/${encodeURIComponent(noduleId)}?plane=${encodeURIComponent(plane)}${
        studyId ? `&study_id=${encodeURIComponent(studyId)}` : ''
      }${typeof sliceIndex === 'number' ? `&slice_index=${sliceIndex}` : ''}`
    ),
  getUncertainty: (noduleId: string, studyId?: string) =>
    request<any>(`/uncertainty/${encodeURIComponent(noduleId)}${studyId ? `?study_id=${encodeURIComponent(studyId)}` : ''}`),
  triggerJob: (studyId: string, mode: 'fast_triage' | 'full' = 'fast_triage') =>
    request<any>('/jobs', {
      method: 'POST',
      body: JSON.stringify({ study_id: studyId, mode }),
    }),
  getJobStatus: (jobId: string) => request<any>(`/jobs/${encodeURIComponent(jobId)}`),
  reviewFinding: (noduleId: string, studyId: string, action: 'accept' | 'reject', notes?: string) =>
    request<any>(`/findings/${encodeURIComponent(noduleId)}/review`, {
      method: 'POST',
      body: JSON.stringify({
        action,
        study_id: studyId,
        user_id: 'REVIEWER-SLOT-01',
        notes: notes || `Marked ${action} in reference workstation`,
      }),
    }),
  seedDemoCases: () => request<any>('/demo/seed', { method: 'POST' }),
};

export type ViewerOverlayTab = 'SEGMENTATION' | 'ATTENTION' | 'GRAD-CAM' | 'SALIENCY';

export interface CandidateMorphometry {
  nodule_id?: string;
  mask_valid?: boolean;
  mask_status?: string;
  volume_mm3?: number | null;
  effective_diameter_mm?: number | null;
  sphericity?: number | null;
  compactness?: number | null;
  irregularity?: number | null;
  surface_irregularity?: number | null;
  surface_area_mm2?: number | null;
  centroid_zyx?: number[] | null;
  centroid_mm?: number[] | null;
  mean_hu?: number | null;
  std_hu?: number | null;
  min_hu?: number | null;
  max_hu?: number | null;
}

export interface StudyCandidate {
  nodule_id: string;
  study_id?: string;
  center_zyx: number[];
  centroid_mm?: number[];
  diameter_mm: number;
  volume_mm3?: number;
  lobe?: string;
  raw_probability?: number | null;
  calibrated_probability?: number | null;
  confidence_score?: number | null;
  uncertainty_tier?: string;
  uncertainty_score?: number | null;
  mc_probabilities?: number[] | null;
  mc_std?: number | null;
  mc_mean_prob?: number | null;
  mc_dropout_passes?: number;
  pipeline_mode?: string;
  detector_backend?: string;
  review_status?: string;
  is_synthetic?: boolean;
  data_tier?: string;
  morphometry?: CandidateMorphometry;
}

export interface OverlayLayerResult {
  tab: ViewerOverlayTab;
  status: 'GENERATED' | 'NO_ATTRIBUTION_SIGNAL' | 'UNAVAILABLE' | 'ERROR';
  modelStatus?: string;
  reason?: string;
  checkpoint?: string | null;
  matrix: number[][] | null;
  cropBboxZyx?: number[][] | null;
  morphometry?: CandidateMorphometry | null;
}

export async function fetchOverlayLayer(
  noduleId: string,
  tab: ViewerOverlayTab,
  studyId: string,
  plane: 'axial' | 'coronal' | 'sagittal',
  sliceIndex?: number,
  fetchFn: typeof fetch = fetch,
): Promise<OverlayLayerResult> {
  const base = getApiBase();
  const qs = `study_id=${encodeURIComponent(studyId)}&plane=${encodeURIComponent(plane)}${
    typeof sliceIndex === 'number' ? `&slice_index=${sliceIndex}` : ''
  }`;
  const endpoint =
    tab === 'SEGMENTATION'
      ? `${base}/segmentation/${encodeURIComponent(noduleId)}?${qs}`
      : tab === 'ATTENTION'
      ? `${base}/xai/${encodeURIComponent(noduleId)}/attention_rollout3d?${qs}`
      : tab === 'SALIENCY'
      ? `${base}/xai/${encodeURIComponent(noduleId)}/integrated_gradients?${qs}`
      : `${base}/xai/${encodeURIComponent(noduleId)}/gradcam3d?${qs}`;

  try {
    const res = await trackedFetch(endpoint, { headers: getApiHeaders() }, fetchFn);
    if (!res.ok) {
      return {
        tab,
        status: 'UNAVAILABLE',
        reason: `HTTP ${res.status} while loading ${tab.toLowerCase()} overlay`,
        matrix: null,
      };
    }
    const data = await parseJsonResponse<any>(res);
    const genStatus = String(data.generation_status || '').toUpperCase();
    const matrix: number[][] | null =
      tab === 'SEGMENTATION'
        ? Array.isArray(data.mask_matrix)
          ? data.mask_matrix
          : null
        : Array.isArray(data.heatmap_matrix) && !data.is_placeholder
        ? data.heatmap_matrix
        : null;

    if (genStatus === 'NO_ATTRIBUTION_SIGNAL') {
      return {
        tab,
        status: 'NO_ATTRIBUTION_SIGNAL',
        reason: data.status_reason || 'Zero or flat gradient attribution signal.',
        checkpoint: data.checkpoint || null,
        matrix: null,
      };
    }

    if (genStatus !== 'GENERATED' || !matrix) {
      return {
        tab,
        status: 'UNAVAILABLE',
        modelStatus: data.model_status || undefined,
        reason: data.status_reason || data.generation_status_detail || `${tab} overlay unavailable`,
        checkpoint: data.checkpoint || null,
        matrix: null,
        morphometry: data.morphometry || null,
      };
    }

    return {
      tab,
      status: 'GENERATED',
      modelStatus: data.model_status || undefined,
      checkpoint: data.checkpoint || data.actual_checkpoint || null,
      matrix,
      cropBboxZyx: Array.isArray(data.crop_bbox_zyx) ? data.crop_bbox_zyx : null,
      morphometry: data.morphometry || null,
    };
  } catch (err: any) {
    return {
      tab,
      status: 'ERROR',
      reason: err?.message || `Failed to fetch ${tab} layer`,
      matrix: null,
    };
  }
}

export interface SliceThumbnailItem {
  slice_index: number;
  has_finding: boolean;
  nodule_ids: string[];
  image_data_url: string;
}

export interface StudyThumbnailsResponse {
  study_id: string;
  series_hash: string;
  plane: string;
  size: number;
  window: string;
  format: string;
  total_slices: number;
  finding_slice_indices: number[];
  thumbnails: SliceThumbnailItem[];
  cached: boolean;
}

export interface LungHistogramSide {
  image_side: 'left' | 'right';
  voxel_count: number;
  mean_hu: number | null;
  counts: number[];
}

export interface LungHuHistogramsResponse {
  status: 'AVAILABLE' | 'UNAVAILABLE';
  study_id: string;
  label: string;
  reason?: string;
  hu_range: [number, number];
  bin_width: number;
  bin_edges?: number[];
  midline_x?: number;
  convention: string;
  patient_right?: LungHistogramSide;
  patient_left?: LungHistogramSide;
  cached?: boolean;
}

export interface AllowlistedDicomTags {
  study_id: string;
  modality: string;
  voxel_spacing: {
    slice_thickness_mm: number;
    pixel_spacing_mm: [number, number];
  } | null;
  series_description: string;
}

export interface DemoBundleResponse {
  status: 'AVAILABLE' | 'UNAVAILABLE';
  source_files: string[];
  operating_threshold?: number;
  benchmark_summary?: Record<string, any>;
  reason?: string;
}

export async function fetchStudyThumbnails(
  studyId: string,
  plane: 'axial' | 'coronal' | 'sagittal',
  windowPreset: 'lung' | 'mediastinum',
  size: number = 64,
  fetchFn: typeof fetch = fetch,
): Promise<StudyThumbnailsResponse | null> {
  if (!studyId) return null;
  const base = getApiBase();
  const url = `${base}/study/${encodeURIComponent(studyId)}/thumbnails?plane=${encodeURIComponent(plane)}&window=${encodeURIComponent(windowPreset)}&size=${size}`;
  const res = await trackedFetch(url, { headers: getApiHeaders() }, fetchFn);
  if (!res.ok) return null;
  return parseJsonResponse<StudyThumbnailsResponse>(res);
}

export async function fetchStudyLungHistograms(
  studyId: string,
  fetchFn: typeof fetch = fetch,
): Promise<LungHuHistogramsResponse | null> {
  if (!studyId) return null;
  const base = getApiBase();
  const url = `${base}/study/${encodeURIComponent(studyId)}/lung-histograms`;
  const res = await trackedFetch(url, { headers: getApiHeaders() }, fetchFn);
  if (!res.ok) return null;
  return parseJsonResponse<LungHuHistogramsResponse>(res);
}

export async function fetchStudyDicomTags(
  studyId: string,
  fetchFn: typeof fetch = fetch,
): Promise<AllowlistedDicomTags | null> {
  if (!studyId) return null;
  const base = getApiBase();
  const url = `${base}/study/${encodeURIComponent(studyId)}/dicom-tags`;
  const res = await trackedFetch(url, { headers: getApiHeaders() }, fetchFn);
  if (!res.ok) return null;
  return parseJsonResponse<AllowlistedDicomTags>(res);
}

export async function fetchDemoBundle(
  fetchFn: typeof fetch = fetch,
): Promise<DemoBundleResponse | null> {
  const base = getApiBase();
  const res = await trackedFetch(`${base}/demo/bundle`, { headers: getApiHeaders() }, fetchFn);
  if (!res.ok) return null;
  return parseJsonResponse<DemoBundleResponse>(res);
}

export async function fetchVoxelHu(
  studyId: string,
  z: number,
  y: number,
  x: number,
  fetchFn: typeof fetch = fetch,
): Promise<number | null> {
  if (!studyId) return null;
  const base = getApiBase();
  const url = `${base}/study/${encodeURIComponent(studyId)}/voxel_hu?z=${Math.round(z)}&y=${Math.round(y)}&x=${Math.round(x)}`;
  const res = await trackedFetch(url, { headers: getApiHeaders() }, fetchFn);
  if (!res.ok) return null;
  const data = await parseJsonResponse<{ hu?: number }>(res);
  return typeof data?.hu === 'number' && Number.isFinite(data.hu) ? data.hu : null;
}
