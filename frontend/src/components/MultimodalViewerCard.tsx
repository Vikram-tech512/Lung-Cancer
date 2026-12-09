import React, { useCallback, useEffect, useRef, useState } from 'react';
import { ReferenceCard, ReferenceStateBlock } from './ui/ReferenceCard';
import {
  fetchOverlayLayer,
  fetchProtectedSliceBlobUrl,
  getApiBase,
  getApiHeaders,
  OverlayLayerResult,
  parseJsonResponse,
  StudyCandidate,
  trackedFetch,
  ViewerOverlayTab,
} from '../services/api';
import {
  calculateMultiplanarLocalization,
  ViewingPlane,
  VolumeSpatialMetadata,
} from '../utils/coordinateTransforms';

export const VIEWER_OVERLAY_TABS: readonly ViewerOverlayTab[] = [
  'SEGMENTATION',
  'ATTENTION',
  'GRAD-CAM',
  'SALIENCY',
] as const;

export type WindowPreset = 'lung' | 'mediastinum' | 'bone';

export interface MultimodalViewerCardProps {
  studyId: string;
  isDemoStudy?: boolean;
  backendReady: boolean | null;
  backendStatusText: string;
  activeEndpointDisplay: string;
  candidates: StudyCandidate[];
  selectedCandidate: StudyCandidate | null;
  selectedCandidateIndex: number;
  sliceCount: number;
  sliceThickness: number;
  pixelSpacing: [number, number];
  viewerPlane: 'AXIAL' | 'CORONAL' | 'SAGITTAL';
  onChangePlane: (plane: 'AXIAL' | 'CORONAL' | 'SAGITTAL') => void;
  viewerTab: ViewerOverlayTab;
  onChangeTab: (tab: ViewerOverlayTab) => void;
  overlayOpacity: number;
  onChangeOpacity: (opacity: number) => void;
  sliceIndex: number;
  onChangeSliceIndex: (idx: number) => void;
  onOpenFullViewer: () => void;
}

export function formatViewerTitle(
  studyId: string,
  candidates: StudyCandidate[],
  selectedCandidate: StudyCandidate | null,
  selectedIndex: number,
): string {
  if (selectedCandidate && candidates.length > 0 && selectedIndex >= 0) {
    const p = selectedCandidate.calibrated_probability ?? selectedCandidate.raw_probability ?? selectedCandidate.confidence_score;
    const pText = typeof p === 'number' && Number.isFinite(p) ? p.toFixed(3) : 'N/A';
    return `Candidate ${selectedIndex + 1} of ${candidates.length} · p = ${pText}`;
  }
  if (studyId) {
    return candidates.length === 0 ? `Study ${studyId} · 0 candidates` : `Study ${studyId} · No candidate selected`;
  }
  return 'No candidate selected';
}

export function describeOverlayStatus(
  tab: ViewerOverlayTab,
  layer: OverlayLayerResult | null,
  loading: boolean,
  hasCandidate: boolean,
): { tone: 'cyan' | 'amber' | 'danger' | 'neutral'; text: string } {
  if (!hasCandidate) {
    return { tone: 'neutral', text: `Tab ${tab} ready — select a candidate to compute overlay.` };
  }
  if (loading) {
    return { tone: 'cyan', text: `Computing ${tab} layer…` };
  }
  if (!layer) {
    return { tone: 'neutral', text: `${tab} awaiting data.` };
  }
  if (layer.status === 'GENERATED') {
    if (tab === 'SEGMENTATION') {
      return {
        tone: 'cyan',
        text: layer.modelStatus || 'Region-grown 3D mask (3D U-Net / nnU-Net not trained)',
      };
    }
    return {
      tone: 'cyan',
      text: `${tab} GENERATED${layer.checkpoint ? ` · ${layer.checkpoint}` : ''}`,
    };
  }
  if (layer.status === 'NO_ATTRIBUTION_SIGNAL') {
    return {
      tone: 'amber',
      text: `NO_ATTRIBUTION_SIGNAL — ${layer.reason || 'Zero or flat gradient attribution signal.'}`,
    };
  }
  return {
    tone: layer.modelStatus === 'not trained' ? 'amber' : 'danger',
    text: `UNAVAILABLE${layer.modelStatus ? ` (${layer.modelStatus})` : ''} — ${layer.reason || `${tab} unavailable.`}`,
  };
}

export const MultimodalViewerCard: React.FC<MultimodalViewerCardProps> = ({
  studyId,
  isDemoStudy = false,
  backendReady,
  backendStatusText,
  activeEndpointDisplay,
  candidates,
  selectedCandidate,
  selectedCandidateIndex,
  sliceCount,
  sliceThickness,
  pixelSpacing,
  viewerPlane,
  onChangePlane,
  viewerTab,
  onChangeTab,
  overlayOpacity,
  onChangeOpacity,
  sliceIndex,
  onChangeSliceIndex,
  onOpenFullViewer,
}) => {
  const [windowPreset, setWindowPreset] = useState<WindowPreset>('lung');
  const [totalSlicesForPlane, setTotalSlicesForPlane] = useState<number>(Math.max(1, sliceCount || 1));
  const [sliceLoading, setSliceLoading] = useState<boolean>(false);
  const [sliceAuthRequired, setSliceAuthRequired] = useState<boolean>(false);
  const [sliceUnavailableReason, setSliceUnavailableReason] = useState<string | null>(null);
  const [sliceHash, setSliceHash] = useState<string>('');
  const [crosshairVox, setCrosshairVox] = useState<{ z: number; y: number; x: number } | null>(null);
  const [cursorHU, setCursorHU] = useState<number | null>(null);

  const [overlayLayer, setOverlayLayer] = useState<OverlayLayerResult | null>(null);
  const [overlayLoading, setOverlayLoading] = useState<boolean>(false);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const sliceImageRef = useRef<HTMLImageElement | null>(null);
  const tabRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const huFetchTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const planeLower: ViewingPlane = viewerPlane.toLowerCase() as ViewingPlane;

  // Reset crosshair to selected candidate center when candidate or plane changes
  useEffect(() => {
    if (selectedCandidate?.center_zyx && selectedCandidate.center_zyx.length >= 3) {
      setCrosshairVox({
        z: Math.round(selectedCandidate.center_zyx[0]),
        y: Math.round(selectedCandidate.center_zyx[1]),
        x: Math.round(selectedCandidate.center_zyx[2]),
      });
    } else {
      setCrosshairVox(null);
    }
  }, [selectedCandidate?.nodule_id, studyId]);

  // Fetch genuine slice PNG from backend volume
  useEffect(() => {
    if (!studyId || backendReady === false) {
      sliceImageRef.current = null;
      setSliceLoading(false);
      return;
    }

    let active = true;
    let objectUrl: string | null = null;
    setSliceLoading(true);
    setSliceAuthRequired(false);
    setSliceUnavailableReason(null);

    const base = getApiBase();
    const clampedQuery = Math.max(0, sliceIndex);
    const metaUrl = `${base}/study/${encodeURIComponent(studyId)}/slice/${clampedQuery}?plane=${planeLower}&window=${windowPreset}`;

    trackedFetch(metaUrl, { headers: getApiHeaders() })
      .then(async (res) => {
        if (res.status === 401) {
          if (active) setSliceAuthRequired(true);
          return null;
        }
        if (!res.ok) {
          if (active) setSliceUnavailableReason(`Slice unavailable (HTTP ${res.status})`);
          return null;
        }
        return parseJsonResponse<any>(res);
      })
      .then(async (meta) => {
        if (!active || !meta) {
          if (active) setSliceLoading(false);
          return;
        }
        setSliceHash(meta.slice_hash || '');
        if (typeof meta.total_slices === 'number' && meta.total_slices > 0) {
          setTotalSlicesForPlane(meta.total_slices);
        }

        const resolvedSlice = typeof meta.slice_index === 'number' ? meta.slice_index : clampedQuery;
        const imgUrl = `${base}/study/${encodeURIComponent(studyId)}/slice/${resolvedSlice}/render?plane=${planeLower}&window=${windowPreset}`;
        const sliceRes = await fetchProtectedSliceBlobUrl(imgUrl);
        if (sliceRes.authRequired) {
          if (active) {
            setSliceAuthRequired(true);
            setSliceLoading(false);
          }
          return;
        }
        if (!sliceRes.objectUrl) {
          if (active) {
            setSliceUnavailableReason('CT slice image could not be rendered.');
            setSliceLoading(false);
          }
          return;
        }
        if (!active) {
          URL.revokeObjectURL(sliceRes.objectUrl);
          return;
        }
        objectUrl = sliceRes.objectUrl;
        const img = new Image();
        img.onload = () => {
          if (objectUrl) {
            URL.revokeObjectURL(objectUrl);
            objectUrl = null;
          }
          if (!active) return;
          sliceImageRef.current = img;
          setSliceLoading(false);
        };
        img.onerror = () => {
          if (objectUrl) {
            URL.revokeObjectURL(objectUrl);
            objectUrl = null;
          }
          if (!active) return;
          setSliceUnavailableReason('Failed decoding CT slice image.');
          setSliceLoading(false);
        };
        img.src = objectUrl;
      })
      .catch(() => {
        if (active) {
          setSliceUnavailableReason('Failed connecting to volume slice endpoint.');
          setSliceLoading(false);
        }
      });

    return () => {
      active = false;
      if (objectUrl) {
        URL.revokeObjectURL(objectUrl);
        objectUrl = null;
      }
    };
  }, [studyId, sliceIndex, planeLower, windowPreset, backendReady]);

  // Fetch active multimodal overlay (SEGMENTATION | ATTENTION | GRAD-CAM | SALIENCY)
  useEffect(() => {
    if (!studyId || !selectedCandidate?.nodule_id || backendReady === false) {
      setOverlayLayer(null);
      setOverlayLoading(false);
      return;
    }

    let cancelled = false;
    setOverlayLoading(true);
    fetchOverlayLayer(selectedCandidate.nodule_id, viewerTab, studyId, planeLower, sliceIndex)
      .then((res) => {
        if (!cancelled) setOverlayLayer(res);
      })
      .finally(() => {
        if (!cancelled) setOverlayLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [studyId, selectedCandidate?.nodule_id, viewerTab, planeLower, sliceIndex, backendReady]);

  // Draw canvas whenever slice image, candidates, crosshair, or overlay layer updates
  const drawCanvas = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const W = canvas.width;
    const H = canvas.height;

    ctx.fillStyle = '#03060a';
    ctx.fillRect(0, 0, W, H);

    const img = sliceImageRef.current;
    if (img && img.complete && img.naturalWidth > 0) {
      ctx.drawImage(img, 0, 0, W, H);
    } else {
      ctx.strokeStyle = '#0d1a26';
      ctx.lineWidth = 1;
      for (let x = 0; x < W; x += 32) {
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, H);
        ctx.stroke();
      }
      for (let y = 0; y < H; y += 32) {
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(W, y);
        ctx.stroke();
      }
    }

    const spatial: VolumeSpatialMetadata = {
      matrix_width: 512,
      matrix_height: 512,
      total_slices: Math.max(1, sliceCount || totalSlicesForPlane),
      pixel_spacing_x_mm: pixelSpacing[0] || 0.703,
      pixel_spacing_y_mm: pixelSpacing[1] || 0.703,
      slice_thickness_mm: sliceThickness || 1.25,
    };

    // Draw localized candidates + active overlay matrix
    candidates.forEach((cand) => {
      if (!cand.center_zyx || cand.center_zyx.length < 3) return;
      const loc = calculateMultiplanarLocalization(
        {
          nodule_id: cand.nodule_id,
          center_zyx: cand.center_zyx as [number, number, number],
          diameter_mm: cand.diameter_mm || 8,
        },
        sliceIndex,
        planeLower,
        spatial,
        { width: W, height: H },
        { zoom: 1.0, panX: 0, panY: 0 },
      );

      if (!loc.isValid || !loc.isIntersecting) return;

      const isSelected = selectedCandidate?.nodule_id === cand.nodule_id;
      const radiusPx = Math.max(12, loc.canvasRadius);

      // Draw overlay matrix on selected candidate if generated & opacity > 0
      if (isSelected && overlayLayer?.status === 'GENERATED' && overlayLayer.matrix && overlayOpacity > 0) {
        const mat = overlayLayer.matrix;
        const rows = mat.length;
        const cols = mat[0]?.length || 0;
        if (rows > 0 && cols > 0) {
          const hmCanvas = document.createElement('canvas');
          hmCanvas.width = cols;
          hmCanvas.height = rows;
          const hmCtx = hmCanvas.getContext('2d');
          if (hmCtx) {
            const imgData = hmCtx.createImageData(cols, rows);
            const alphaScale = Math.max(0, Math.min(1, overlayOpacity / 100));
            for (let r = 0; r < rows; r++) {
              for (let c = 0; c < cols; c++) {
                const v = mat[r]?.[c] ?? 0;
                const idx = (r * cols + c) * 4;
                if (viewerTab === 'SEGMENTATION') {
                  if (v > 0.25) {
                    imgData.data[idx] = 34;
                    imgData.data[idx + 1] = 211;
                    imgData.data[idx + 2] = 238;
                    imgData.data[idx + 3] = Math.round(alphaScale * 185);
                  } else {
                    imgData.data[idx + 3] = 0;
                  }
                } else if (v > 0.08) {
                  imgData.data[idx] = Math.round(Math.min(255, v * 255 * 1.45));
                  imgData.data[idx + 1] = Math.round(Math.max(0, (1 - v * 0.85) * 210));
                  imgData.data[idx + 2] = 28;
                  imgData.data[idx + 3] = Math.round(v * alphaScale * 230);
                } else {
                  imgData.data[idx + 3] = 0;
                }
              }
            }
            hmCtx.putImageData(imgData, 0, 0);
            const boxSize = radiusPx * 2.8;
            ctx.drawImage(hmCanvas, loc.canvasX - boxSize / 2, loc.canvasY - boxSize / 2, boxSize, boxSize);
          }
        }
      }

      // Draw candidate bounding box
      ctx.strokeStyle =
        cand.review_status === 'accepted'
          ? '#34d399'
          : cand.review_status === 'rejected'
          ? '#7d8b99'
          : isSelected
          ? '#22d3ee'
          : '#f5a524';
      ctx.lineWidth = isSelected ? 2 : 1.25;
      ctx.strokeRect(loc.canvasX - radiusPx, loc.canvasY - radiusPx, radiusPx * 2, radiusPx * 2);

      // Label chip
      const label = `${cand.nodule_id} · ${(cand.diameter_mm || 0).toFixed(1)}mm`;
      ctx.font = '600 10px "JetBrains Mono", Consolas, monospace';
      const tw = ctx.measureText(label).width;
      ctx.fillStyle = 'rgba(6, 11, 18, 0.85)';
      ctx.fillRect(loc.canvasX - radiusPx, Math.max(2, loc.canvasY - radiusPx - 16), tw + 8, 14);
      ctx.fillStyle = isSelected ? '#22d3ee' : '#f5a524';
      ctx.fillText(label, loc.canvasX - radiusPx + 4, Math.max(12, loc.canvasY - radiusPx - 5));
    });

    // Draw active crosshair (either clicked voxel or selected candidate center)
    if (crosshairVox) {
      let cxPx = W / 2;
      let cyPx = H / 2;
      if (planeLower === 'axial') {
        cxPx = (crosshairVox.x / 512) * W;
        cyPx = (crosshairVox.y / 512) * H;
      } else if (planeLower === 'coronal') {
        cxPx = (crosshairVox.x / 512) * W;
        cyPx = (crosshairVox.z / Math.max(1, sliceCount || totalSlicesForPlane)) * H;
      } else {
        cxPx = (crosshairVox.y / 512) * W;
        cyPx = (crosshairVox.z / Math.max(1, sliceCount || totalSlicesForPlane)) * H;
      }

      ctx.save();
      ctx.strokeStyle = 'rgba(34, 211, 238, 0.72)';
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(0, cyPx);
      ctx.lineTo(W, cyPx);
      ctx.moveTo(cxPx, 0);
      ctx.lineTo(cxPx, H);
      ctx.stroke();
      ctx.restore();
    }
  }, [
    candidates,
    selectedCandidate,
    sliceIndex,
    planeLower,
    sliceCount,
    totalSlicesForPlane,
    pixelSpacing,
    sliceThickness,
    overlayLayer,
    overlayOpacity,
    viewerTab,
    crosshairVox,
    sliceLoading,
  ]);

  useEffect(() => {
    drawCanvas();
  }, [drawCanvas]);

  const queryHuAt = (voxZ: number, voxY: number, voxX: number) => {
    if (!studyId) return;
    if (huFetchTimerRef.current) clearTimeout(huFetchTimerRef.current);
    huFetchTimerRef.current = setTimeout(() => {
      const base = getApiBase();
      fetch(`${base}/study/${encodeURIComponent(studyId)}/voxel_hu?z=${voxZ}&y=${voxY}&x=${voxX}`, {
        headers: getApiHeaders(),
      })
        .then((r) => (r.ok ? r.json() : null))
        .then((data) => {
          if (data && typeof data.hu === 'number') setCursorHU(data.hu);
        })
        .catch(() => {});
    }, 35);
  };

  const mapCanvasCoordsToVoxel = (clientX: number, clientY: number) => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    const nx = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
    const ny = Math.max(0, Math.min(1, (clientY - rect.top) / Math.max(1, rect.height)));
    const maxZ = Math.max(1, sliceCount || totalSlicesForPlane) - 1;

    if (planeLower === 'axial') {
      return {
        z: Math.max(0, Math.min(maxZ, sliceIndex)),
        y: Math.round(ny * 511),
        x: Math.round(nx * 511),
      };
    }
    if (planeLower === 'coronal') {
      return {
        z: Math.round(ny * maxZ),
        y: Math.max(0, Math.min(511, sliceIndex)),
        x: Math.round(nx * 511),
      };
    }
    return {
      z: Math.round(ny * maxZ),
      y: Math.round(nx * 511),
      x: Math.max(0, Math.min(511, sliceIndex)),
    };
  };

  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const vox = mapCanvasCoordsToVoxel(e.clientX, e.clientY);
    if (!vox) return;
    setCrosshairVox(vox);
    queryHuAt(vox.z, vox.y, vox.x);
  };

  const handleCanvasWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    if (!studyId) return;
    e.preventDefault();
    const maxIdx = Math.max(0, totalSlicesForPlane - 1);
    const next = e.deltaY < 0 ? Math.min(maxIdx, sliceIndex + 1) : Math.max(0, sliceIndex - 1);
    onChangeSliceIndex(next);
  };

  const handleTabKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    const idx = VIEWER_OVERLAY_TABS.indexOf(viewerTab);
    if (e.key === 'ArrowRight') {
      e.preventDefault();
      const nextIdx = (idx + 1) % VIEWER_OVERLAY_TABS.length;
      onChangeTab(VIEWER_OVERLAY_TABS[nextIdx]);
      tabRefs.current[nextIdx]?.focus();
    } else if (e.key === 'ArrowLeft') {
      e.preventDefault();
      const prevIdx = (idx - 1 + VIEWER_OVERLAY_TABS.length) % VIEWER_OVERLAY_TABS.length;
      onChangeTab(VIEWER_OVERLAY_TABS[prevIdx]);
      tabRefs.current[prevIdx]?.focus();
    }
  };

  const handleViewportKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (!studyId) return;
    const maxIdx = Math.max(0, totalSlicesForPlane - 1);
    if (e.key === 'ArrowUp' || e.key === 'PageUp') {
      e.preventDefault();
      onChangeSliceIndex(Math.min(maxIdx, sliceIndex + 1));
    } else if (e.key === 'ArrowDown' || e.key === 'PageDown') {
      e.preventDefault();
      onChangeSliceIndex(Math.max(0, sliceIndex - 1));
    }
  };

  const overlayBanner = describeOverlayStatus(viewerTab, overlayLayer, overlayLoading, Boolean(selectedCandidate));
  const heading = formatViewerTitle(studyId, candidates, selectedCandidate, selectedCandidateIndex);

  return (
    <ReferenceCard
      sectionLabel="03 · MULTIMODAL VIEWER"
      heading={heading}
      subtitle={isDemoStudy ? 'SYNTHETIC DEMO VOLUME — research verification only' : undefined}
      headerRight={
        <div style={{ display: 'flex', gap: '5px', flexWrap: 'wrap', alignItems: 'center' }}>
          {(['AXIAL', 'CORONAL', 'SAGITTAL'] as const).map((plane) => {
            const active = viewerPlane === plane;
            return (
              <button
                key={plane}
                type="button"
                aria-pressed={active}
                onClick={() => onChangePlane(plane)}
                style={{
                  padding: '4px 8px',
                  borderRadius: '3px',
                  border: `1px solid ${active ? 'var(--accent-cyan)' : 'var(--border-card)'}`,
                  backgroundColor: active ? 'rgba(34, 211, 238, 0.14)' : 'transparent',
                  color: active ? 'var(--accent-cyan)' : 'var(--text-muted)',
                  fontFamily: 'var(--font-mono)',
                  fontSize: '10px',
                  letterSpacing: '0.1em',
                }}
              >
                {plane}
              </button>
            );
          })}
          <button
            type="button"
            className="ref-btn-ghost"
            onClick={onOpenFullViewer}
            style={{ padding: '4px 8px', fontSize: '10px' }}
          >
            OPEN 3-PLANE
          </button>
        </div>
      }
    >
      {/* Overlay Tabs + Opacity Control */}
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: '10px',
          flexWrap: 'wrap',
          paddingBottom: '10px',
          borderBottom: '1px solid var(--border-subtle)',
        }}
      >
        <div
          role="tablist"
          aria-label="Multimodal overlay mode"
          onKeyDown={handleTabKeyDown}
          style={{ display: 'flex', gap: '6px', flexWrap: 'wrap' }}
        >
          {VIEWER_OVERLAY_TABS.map((tab, i) => {
            const active = viewerTab === tab;
            return (
              <button
                key={tab}
                ref={(el) => {
                  tabRefs.current[i] = el;
                }}
                type="button"
                role="tab"
                aria-selected={active}
                tabIndex={active ? 0 : -1}
                onClick={() => onChangeTab(tab)}
                style={{
                  padding: '5px 10px',
                  borderRadius: '3px',
                  border: `1px solid ${active ? 'var(--accent-cyan)' : 'var(--border-card)'}`,
                  backgroundColor: active ? 'rgba(34, 211, 238, 0.14)' : 'var(--bg-surface)',
                  color: active ? 'var(--accent-cyan)' : 'var(--text-muted)',
                  fontFamily: 'var(--font-mono)',
                  fontSize: '10px',
                  fontWeight: 600,
                  letterSpacing: '0.12em',
                }}
              >
                {tab}
              </button>
            );
          })}
        </div>

        <label
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: '8px',
            fontFamily: 'var(--font-mono)',
            fontSize: '10px',
            letterSpacing: '0.12em',
            color: 'var(--text-muted)',
          }}
        >
          <span>OPACITY</span>
          <input
            type="range"
            className="ref-slider"
            min={0}
            max={100}
            value={overlayOpacity}
            onChange={(e) => onChangeOpacity(Number(e.target.value))}
            aria-label="Overlay opacity percentage"
          />
          <span className="tabular-nums" style={{ color: 'var(--text-primary)', minWidth: '34px', textAlign: 'right' }}>
            {overlayOpacity}%
          </span>
        </label>
      </div>

      {/* Viewport Area */}
      {backendReady === null ? (
        <div style={{ minHeight: '340px', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
          <ReferenceStateBlock
            variant="loading"
            message="Connecting to CT analysis backend…"
            detail={`Plane: ${viewerPlane} · Overlay: ${viewerTab} (${overlayOpacity}%)`}
          />
        </div>
      ) : backendReady === false ? (
        <div style={{ minHeight: '340px', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
          <ReferenceStateBlock
            variant="error"
            message="Backend unreachable — viewer data offline."
            detail={`Active endpoint: ${activeEndpointDisplay} (${backendStatusText})`}
          />
        </div>
      ) : !studyId ? (
        <div style={{ minHeight: '340px', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
          <ReferenceStateBlock
            variant="empty"
            message="No CT volume or nodule candidate loaded yet."
            detail="Upload a DICOM zip / MHD+RAW study or click LOAD EXAMPLE SCAN in 01 · INTAKE."
          />
        </div>
      ) : sliceAuthRequired ? (
        <div style={{ minHeight: '340px', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
          <ReferenceStateBlock
            variant="error"
            message="Slice access requires API authentication (HTTP 401)."
            detail="Open Backend Settings in the top bar and enter X-API-Key."
          />
        </div>
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
          <div
            tabIndex={0}
            onKeyDown={handleViewportKeyDown}
            aria-label={`CT slice viewport (${viewerPlane} plane, slice ${sliceIndex + 1} of ${totalSlicesForPlane}). Click to place crosshair or press Up/Down arrows to scroll slices.`}
            style={{
              position: 'relative',
              borderRadius: '4px',
              border: '1px solid var(--border-card)',
              backgroundColor: '#03060a',
              overflow: 'hidden',
              display: 'flex',
              justifyContent: 'center',
              alignItems: 'center',
            }}
          >
            <canvas
              ref={canvasRef}
              width={512}
              height={512}
              onClick={handleCanvasClick}
              onWheel={handleCanvasWheel}
              style={{
                width: '100%',
                maxWidth: '460px',
                aspectRatio: '1 / 1',
                display: 'block',
                cursor: 'crosshair',
              }}
            />

            {/* Top-left HUD */}
            <div
              style={{
                position: 'absolute',
                top: '8px',
                left: '8px',
                background: 'rgba(6, 11, 18, 0.82)',
                border: '1px solid var(--border-card)',
                borderRadius: '3px',
                padding: '3px 7px',
                fontFamily: 'var(--font-mono)',
                fontSize: '10px',
                color: 'var(--text-primary)',
                pointerEvents: 'none',
              }}
            >
              {viewerPlane} · SLICE {sliceIndex + 1}/{totalSlicesForPlane}
            </div>

            {/* Top-right Window Preset */}
            <div
              style={{
                position: 'absolute',
                top: '8px',
                right: '8px',
                display: 'flex',
                gap: '4px',
              }}
            >
              {(['lung', 'mediastinum', 'bone'] as const).map((wp) => (
                <button
                  key={wp}
                  type="button"
                  onClick={() => setWindowPreset(wp)}
                  style={{
                    padding: '2px 6px',
                    borderRadius: '3px',
                    border: `1px solid ${windowPreset === wp ? 'var(--accent-cyan)' : 'var(--border-card)'}`,
                    backgroundColor: windowPreset === wp ? 'rgba(6, 11, 18, 0.92)' : 'rgba(6, 11, 18, 0.72)',
                    color: windowPreset === wp ? 'var(--accent-cyan)' : 'var(--text-muted)',
                    fontFamily: 'var(--font-mono)',
                    fontSize: '9px',
                    textTransform: 'uppercase',
                  }}
                >
                  {wp}
                </button>
              ))}
            </div>

            {/* Bottom HU & Slice Hash HUD */}
            <div
              style={{
                position: 'absolute',
                bottom: '8px',
                left: '8px',
                right: '8px',
                display: 'flex',
                justifyContent: 'space-between',
                gap: '8px',
                pointerEvents: 'none',
                fontFamily: 'var(--font-mono)',
                fontSize: '10px',
                color: 'var(--text-secondary)',
              }}
            >
              <span
                style={{
                  background: 'rgba(6, 11, 18, 0.82)',
                  padding: '2px 6px',
                  borderRadius: '3px',
                }}
              >
                {crosshairVox
                  ? `VOX [${crosshairVox.z}, ${crosshairVox.y}, ${crosshairVox.x}]${
                      cursorHU !== null ? ` · ${cursorHU.toFixed(1)} HU` : ''
                    }`
                  : 'Click canvas to inspect HU'}
              </span>
              {sliceHash && (
                <span
                  style={{
                    background: 'rgba(6, 11, 18, 0.82)',
                    padding: '2px 6px',
                    borderRadius: '3px',
                    color: 'var(--text-muted)',
                  }}
                >
                  SHA {sliceHash.slice(0, 8)}
                </span>
              )}
            </div>

            {sliceLoading && (
              <div
                style={{
                  position: 'absolute',
                  inset: 0,
                  background: 'rgba(6, 11, 18, 0.35)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  fontFamily: 'var(--font-mono)',
                  fontSize: '11px',
                  color: 'var(--accent-cyan)',
                  pointerEvents: 'none',
                }}
              >
                Rendering slice…
              </div>
            )}
          </div>

          {sliceUnavailableReason && (
            <ReferenceStateBlock variant="error" message={sliceUnavailableReason} />
          )}

          {/* Slice Scroll Slider */}
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
            <label
              htmlFor="ref-slice-slider"
              style={{
                fontFamily: 'var(--font-mono)',
                fontSize: '10px',
                letterSpacing: '0.12em',
                color: 'var(--text-muted)',
                whiteSpace: 'nowrap',
              }}
            >
              SLICE
            </label>
            <input
              id="ref-slice-slider"
              type="range"
              className="ref-slider"
              style={{ flex: 1 }}
              min={0}
              max={Math.max(0, totalSlicesForPlane - 1)}
              value={Math.min(sliceIndex, Math.max(0, totalSlicesForPlane - 1))}
              onChange={(e) => onChangeSliceIndex(Number(e.target.value))}
              aria-label="CT slice index"
            />
            <span
              className="tabular-nums"
              style={{
                fontFamily: 'var(--font-mono)',
                fontSize: '11px',
                color: 'var(--text-primary)',
                minWidth: '64px',
                textAlign: 'right',
              }}
            >
              {sliceIndex + 1} / {totalSlicesForPlane}
            </span>
          </div>

          {/* Honest Overlay Layer Status Strip */}
          <div
            role="status"
            aria-live="polite"
            style={{
              fontFamily: 'var(--font-mono)',
              fontSize: '11px',
              padding: '7px 10px',
              borderRadius: 'var(--radius-sm)',
              border: `1px solid ${
                overlayBanner.tone === 'cyan'
                  ? 'rgba(34, 211, 238, 0.35)'
                  : overlayBanner.tone === 'amber'
                  ? 'var(--status-warning-border)'
                  : overlayBanner.tone === 'danger'
                  ? 'var(--status-fail-border)'
                  : 'var(--border-card)'
              }`,
              backgroundColor:
                overlayBanner.tone === 'amber'
                  ? 'var(--status-warning-bg)'
                  : overlayBanner.tone === 'danger'
                  ? 'var(--status-fail-bg)'
                  : 'rgba(6, 11, 18, 0.6)',
              color:
                overlayBanner.tone === 'cyan'
                  ? 'var(--accent-cyan)'
                  : overlayBanner.tone === 'amber'
                  ? 'var(--accent-amber)'
                  : overlayBanner.tone === 'danger'
                  ? '#fecdd3'
                  : 'var(--text-muted)',
            }}
          >
            {overlayBanner.text}
          </div>
        </div>
      )}
    </ReferenceCard>
  );
};
