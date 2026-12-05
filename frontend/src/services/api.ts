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

export function getApiBase(): string {
  const custom = getStoredBackendUrl();
  if (custom) {
    const clean = custom.replace(/\/+$/, '');
    return clean.endsWith('/api/v2') ? clean : `${clean}/api/v2`;
  }
  if (import.meta.env?.VITE_API_BASE_URL) {
    const envBase = (import.meta.env.VITE_API_BASE_URL as string).trim().replace(/\/+$/, '');
    return envBase.endsWith('/api/v2') ? envBase : `${envBase}/api/v2`;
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

export async function fetchProtectedSliceBlobUrl(
  url: string,
  fetchFn: typeof fetch = fetch,
): Promise<{ objectUrl: string | null; authRequired: boolean; status: number }> {
  const res = await fetchFn(url, { headers: getApiHeaders() });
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
    const r = await fetchFn(testUrl, { headers, signal });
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
    const r = await fetchFn(`${base}/cases`, { headers: getApiHeaders() });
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

  const response = await fetch(`${base}${endpoint}`, {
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
  getNodules: (studyId: string) => request<{ study_id: string; series_id?: string; slice_count?: number; slice_thickness?: number; pixel_spacing?: number[]; nodules: any[] }>(`/nodules/${studyId}`),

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
  getModelMetrics: () => request<any>('/model/metrics')
};
