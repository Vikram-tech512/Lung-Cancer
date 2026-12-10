import React, { useEffect, useRef, useState } from 'react';
import { Crosshair, Hand, Maximize2, RotateCcw, Ruler, ZoomIn, ZoomOut } from 'lucide-react';
import { getProbabilityBand, WorkstationStateBlock } from './ui/NotchedCard';
import { OverlayTab, PlaneTab } from './WorkstationTabs';
import {
  AllowlistedDicomTags,
  fetchOverlayLayer,
  fetchProtectedSliceBlobUrl,
  fetchStudyThumbnails,
  fetchVoxelHu,
  getApiBase,
  getApiHeaders,
  OverlayLayerResult,
  parseJsonResponse,
  SliceThumbnailItem,
  StaticSliceSource,
  trackedFetch,
} from '../services/api';
import {
  computePhysicalDistanceMm,
  computeSchematicPin,
  getFindingSlicesAllPlanes,
  mapOverlayTabToApi,
  WorkstationFinding,
} from '../utils/workstationHelpers';

export interface ViewerAndSchematicColumnProps {
  studyId: string;
  backendReady: boolean | null;
  backendStatusText: string;
  activeEndpointDisplay: string;
  plane: PlaneTab;
  overlay: OverlayTab;
  opacity: number;
  lesionMode: 'lesion' | 'original';
  sliceIdx: number;
  onChangeSliceIdx: (idx: number) => void;
  findings: WorkstationFinding[];
  selectedNoduleId: string;
  onJumpToFinding: (finding: WorkstationFinding) => void;
  dicomTags: AllowlistedDicomTags | null;
  volumeShape: [number, number, number];
  spacingZyx: [number, number, number] | null;
  operatingThreshold: number | null;
  onOpenFullViewer: () => void;
  offlineDemoSource?: {
    studyId: string;
    volumeUrl: string;
    previewShapeZyx: [number, number, number];
  } | null;
}

export const ViewerAndSchematicColumn: React.FC<ViewerAndSchematicColumnProps> = ({
  studyId,
  backendReady,
  backendStatusText,
  activeEndpointDisplay,
  plane,
  overlay,
  opacity,
  lesionMode,
  sliceIdx,
  onChangeSliceIdx,
  findings,
  selectedNoduleId,
  onJumpToFinding,
  dicomTags,
  volumeShape,
  spacingZyx,
  operatingThreshold,
  onOpenFullViewer,
  offlineDemoSource = null,
}) => {
  const [windowPreset, setWindowPreset] = useState<'Lung' | 'Mediastinum'>('Lung');
  const [activeTool, setActiveTool] = useState<'crosshair' | 'pan' | 'measure'>('crosshair');
  const [zoomPct, setZoomPct] = useState<number>(100);
  const [panOffset, setPanOffset] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [isDragging, setIsDragging] = useState<boolean>(false);
  const dragStartRef = useRef<{ x: number; y: number; panX: number; panY: number }>({
    x: 0,
    y: 0,
    panX: 0,
    panY: 0,
  });

  const [totalSlices, setTotalSlices] = useState<number>(Math.max(1, volumeShape[0] - 1));
  const [sliceImg, setSliceImg] = useState<HTMLImageElement | null>(null);
  const [staticCanvas, setStaticCanvas] = useState<HTMLCanvasElement | null>(null);
  const staticSourceRef = useRef<{ url: string; source: StaticSliceSource } | null>(null);
  const [sliceLoading, setSliceLoading] = useState<boolean>(false);
  const [sliceAuthRequired, setSliceAuthRequired] = useState<boolean>(false);

  const [thumbnails, setThumbnails] = useState<SliceThumbnailItem[]>([]);
  const [findingSlices, setFindingSlices] = useState<number[]>([]);
  const [overlayResult, setOverlayResult] = useState<OverlayLayerResult | null>(null);

  const [crosshairNorm, setCrosshairNorm] = useState<{ u: number; v: number }>({ u: 0.5, v: 0.5 });
  const [probeHu, setProbeHu] = useState<number | null>(null);
  const [measurePts, setMeasurePts] = useState<Array<{ u: number; v: number }>>([]);
  const [measuredMm, setMeasuredMm] = useState<number | null>(null);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const planeLower = plane.toLowerCase() as 'axial' | 'coronal' | 'sagittal';
  const windowLower = windowPreset.toLowerCase() as 'lung' | 'mediastinum';

  const activeFinding = findings.find((f) => f.nodule_id === selectedNoduleId) || findings[0] || null;

  // Fetch vertical slice thumbnails when study / plane / window changes
  useEffect(() => {
    let alive = true;
    if (!studyId || backendReady !== true) {
      setThumbnails([]);
      setFindingSlices([]);
      return;
    }
    fetchStudyThumbnails(studyId, planeLower, windowLower, 64)
      .then((res) => {
        if (!alive || !res) return;
        setThumbnails(res.thumbnails || []);
        setFindingSlices(res.finding_slice_indices || []);
        if (typeof res.total_slices === 'number' && res.total_slices > 0) {
          setTotalSlices(res.total_slices);
        }
      })
      .catch(() => {
        if (alive) {
          setThumbnails([]);
        }
      });
    return () => {
      alive = false;
    };
  }, [studyId, planeLower, windowLower, backendReady]);

  // Fetch active CT slice metadata + PNG blob (or render from StaticSliceSource in offline demo mode)
  useEffect(() => {
    let alive = true;
    let objectUrl: string | null = null;
    const isOfflineDemo =
      backendReady === false &&
      Boolean(offlineDemoSource && offlineDemoSource.studyId === studyId);

    if (isOfflineDemo && offlineDemoSource) {
      setSliceImg(null);
      setSliceLoading(true);
      setSliceAuthRequired(false);
      if (staticSourceRef.current?.url !== offlineDemoSource.volumeUrl) {
        staticSourceRef.current = {
          url: offlineDemoSource.volumeUrl,
          source: new StaticSliceSource(
            offlineDemoSource.volumeUrl,
            offlineDemoSource.previewShapeZyx,
          ),
        };
      }
      staticSourceRef.current.source
        .loadSlice(planeLower, sliceIdx)
        .then((res) => {
          if (!alive) return;
          setTotalSlices(res.totalSlices);
          if (res.rgbaSlice && typeof document !== 'undefined') {
            const off = document.createElement('canvas');
            off.width = res.rgbaSlice.width;
            off.height = res.rgbaSlice.height;
            const octx = off.getContext('2d');
            if (octx) {
              const imgData = octx.createImageData(res.rgbaSlice.width, res.rgbaSlice.height);
              imgData.data.set(res.rgbaSlice.rgba);
              octx.putImageData(imgData, 0, 0);
              setStaticCanvas(off);
            }
          }
          setSliceLoading(false);
        })
        .catch(() => {
          if (alive) setSliceLoading(false);
        });
      return () => {
        alive = false;
      };
    }

    setStaticCanvas(null);
    if (!studyId || backendReady !== true) {
      setSliceImg(null);
      setSliceLoading(false);
      return;
    }

    setSliceLoading(true);
    setSliceAuthRequired(false);
    const base = getApiBase();
    const metaUrl = `${base}/study/${encodeURIComponent(studyId)}/slice/${sliceIdx}?plane=${planeLower}&window=${windowLower}`;

    trackedFetch(metaUrl, { headers: getApiHeaders() })
      .then(async (res) => {
        if (res.status === 401) {
          if (alive) setSliceAuthRequired(true);
          return null;
        }
        return res.ok ? parseJsonResponse<{ total_slices?: number }>(res) : null;
      })
      .then(async (meta) => {
        if (!alive || !meta) {
          if (alive) setSliceLoading(false);
          return;
        }
        if (typeof meta.total_slices === 'number' && meta.total_slices > 0) {
          setTotalSlices(meta.total_slices);
        }
        const imgUrl = `${base}/study/${encodeURIComponent(studyId)}/slice/${sliceIdx}/render?plane=${planeLower}&window=${windowLower}`;
        const sliceRes = await fetchProtectedSliceBlobUrl(imgUrl);
        if (!alive) {
          if (sliceRes.objectUrl) URL.revokeObjectURL(sliceRes.objectUrl);
          return;
        }
        if (sliceRes.authRequired) {
          setSliceAuthRequired(true);
          setSliceLoading(false);
          return;
        }
        if (!sliceRes.objectUrl) {
          setSliceLoading(false);
          return;
        }
        objectUrl = sliceRes.objectUrl;
        const img = new Image();
        img.onload = () => {
          if (alive) {
            setSliceImg(img);
            setSliceLoading(false);
          }
        };
        img.onerror = () => {
          if (alive) setSliceLoading(false);
        };
        img.src = objectUrl;
      })
      .catch(() => {
        if (alive) setSliceLoading(false);
      });

    return () => {
      alive = false;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [studyId, sliceIdx, planeLower, windowLower, backendReady, offlineDemoSource]);

  // Fetch XAI / Segmentation overlay layer for active finding
  useEffect(() => {
    let alive = true;
    if (!studyId || backendReady !== true || !activeFinding) {
      setOverlayResult(null);
      return;
    }
    const apiTab = mapOverlayTabToApi(overlay);
    fetchOverlayLayer(activeFinding.nodule_id, apiTab, studyId, planeLower, sliceIdx)
      .then((res) => {
        if (alive) setOverlayResult(res);
      })
      .catch(() => {
        if (alive) {
          setOverlayResult({
            tab: apiTab,
            status: 'ERROR',
            matrix: null,
            reason: 'Overlay request failed',
          });
        }
      });
    return () => {
      alive = false;
    };
  }, [studyId, activeFinding?.nodule_id, overlay, planeLower, sliceIdx, backendReady]);

  // Draw CT slice, overlay heatmap/mask (only when lesionMode === 'lesion'), crosshair, and measure ruler
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const W = canvas.width;
    const H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = '#090a0c';
    ctx.fillRect(0, 0, W, H);

    const scale = zoomPct / 100;
    const drawW = W * scale;
    const drawH = H * scale;
    const originX = (W - drawW) / 2 + panOffset.x;
    const originY = (H - drawH) / 2 + panOffset.y;

    const activeSliceDrawable: CanvasImageSource | null = sliceImg ?? staticCanvas;
    if (activeSliceDrawable) {
      ctx.drawImage(activeSliceDrawable, originX, originY, drawW, drawH);
    }

    // Draw Lesion overlay & markers only when lesionMode === 'lesion'
    if (lesionMode === 'lesion' && activeSliceDrawable) {
      if (overlayResult?.status === 'GENERATED' && Array.isArray(overlayResult.matrix) && overlayResult.matrix.length > 0) {
        const mat = overlayResult.matrix;
        const rows = mat.length;
        const cols = mat[0]?.length || 0;
        if (rows > 0 && cols > 0) {
          const off = document.createElement('canvas');
          off.width = cols;
          off.height = rows;
          const octx = off.getContext('2d');
          if (octx) {
            const imgData = octx.createImageData(cols, rows);
            const alphaScale = Math.max(0, Math.min(1, opacity / 100));
            for (let r = 0; r < rows; r++) {
              for (let c = 0; c < cols; c++) {
                const v = Math.max(0, Math.min(1, Number(mat[r]?.[c] ?? 0)));
                const idx = (r * cols + c) * 4;
                if (overlay === 'Segmentation') {
                  imgData.data[idx] = 54;
                  imgData.data[idx + 1] = 207;
                  imgData.data[idx + 2] = 201;
                  imgData.data[idx + 3] = v > 0.2 ? Math.round(v * 200 * alphaScale) : 0;
                } else {
                  imgData.data[idx] = 255;
                  imgData.data[idx + 1] = Math.round(90 + (1 - v) * 90);
                  imgData.data[idx + 2] = 42;
                  imgData.data[idx + 3] = v > 0.08 ? Math.round(v * 210 * alphaScale) : 0;
                }
              }
            }
            octx.putImageData(imgData, 0, 0);
            ctx.imageSmoothingEnabled = true;
            ctx.drawImage(off, originX, originY, drawW, drawH);
          }
        }
      }

      // Draw target circles for findings near current slice
      findings.forEach((f) => {
        const allSlices = getFindingSlicesAllPlanes(f.center_zyx);
        const fSlice = allSlices[plane];
        if (Math.abs(fSlice - sliceIdx) > 4) return;
        const [cz, cy, cx] = f.center_zyx;
        let u = 0.5;
        let v = 0.5;
        if (plane === 'Axial') {
          u = cx / Math.max(1, volumeShape[2] - 1);
          v = cy / Math.max(1, volumeShape[1] - 1);
        } else if (plane === 'Coronal') {
          u = cx / Math.max(1, volumeShape[2] - 1);
          v = cz / Math.max(1, volumeShape[0] - 1);
        } else {
          u = cy / Math.max(1, volumeShape[1] - 1);
          v = cz / Math.max(1, volumeShape[0] - 1);
        }
        const px = originX + u * drawW;
        const py = originY + v * drawH;
        const band = getProbabilityBand(f.calibrated_probability ?? f.raw_probability, operatingThreshold);
        const isSelected = f.nodule_id === selectedNoduleId;
        ctx.strokeStyle = band.bg;
        ctx.lineWidth = isSelected ? 2.5 : 1.5;
        ctx.beginPath();
        ctx.arc(px, py, isSelected ? 14 : 10, 0, Math.PI * 2);
        ctx.stroke();
      });
    }

    // Draw crosshair reticle
    if ((sliceImg || staticCanvas) && activeTool === 'crosshair') {
      const cxPx = originX + crosshairNorm.u * drawW;
      const cyPx = originY + crosshairNorm.v * drawH;
      ctx.strokeStyle = 'rgba(47, 124, 255, 0.72)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(cxPx - 10, cyPx);
      ctx.lineTo(cxPx + 10, cyPx);
      ctx.moveTo(cxPx, cyPx - 10);
      ctx.lineTo(cxPx, cyPx + 10);
      ctx.stroke();
    }

    // Draw measure line in mm
    if (measurePts.length > 0) {
      ctx.strokeStyle = '#ff5a2a';
      ctx.fillStyle = '#ff5a2a';
      ctx.lineWidth = 2;
      measurePts.forEach((pt) => {
        const px = originX + pt.u * drawW;
        const py = originY + pt.v * drawH;
        ctx.beginPath();
        ctx.arc(px, py, 3.5, 0, Math.PI * 2);
        ctx.fill();
      });
      if (measurePts.length === 2) {
        const p1 = measurePts[0];
        const p2 = measurePts[1];
        const x1 = originX + p1.u * drawW;
        const y1 = originY + p1.v * drawH;
        const x2 = originX + p2.u * drawW;
        const y2 = originY + p2.v * drawH;
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.stroke();
      }
    }
  }, [
    sliceImg,
    zoomPct,
    panOffset,
    lesionMode,
    overlayResult,
    opacity,
    overlay,
    findings,
    plane,
    sliceIdx,
    volumeShape,
    selectedNoduleId,
    operatingThreshold,
    activeTool,
    crosshairNorm,
    measurePts,
  ]);

  const canvasEventToNorm = (e: React.MouseEvent<HTMLCanvasElement>): { u: number; v: number } => {
    const canvas = canvasRef.current;
    if (!canvas) return { u: 0.5, v: 0.5 };
    const rect = canvas.getBoundingClientRect();
    const scale = zoomPct / 100;
    const relX = ((e.clientX - rect.left) / Math.max(1, rect.width)) * canvas.width;
    const relY = ((e.clientY - rect.top) / Math.max(1, rect.height)) * canvas.height;
    const drawW = canvas.width * scale;
    const drawH = canvas.height * scale;
    const originX = (canvas.width - drawW) / 2 + panOffset.x;
    const originY = (canvas.height - drawH) / 2 + panOffset.y;
    const u = Math.max(0, Math.min(1, (relX - originX) / Math.max(1, drawW)));
    const v = Math.max(0, Math.min(1, (relY - originY) / Math.max(1, drawH)));
    return { u, v };
  };

  const handleCanvasMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (activeTool === 'pan') {
      setIsDragging(true);
      dragStartRef.current = { x: e.clientX, y: e.clientY, panX: panOffset.x, panY: panOffset.y };
      return;
    }

    const pt = canvasEventToNorm(e);
    if (activeTool === 'measure') {
      setMeasurePts((prev) => {
        const next = prev.length >= 2 ? [pt] : [...prev, pt];
        if (next.length === 2 && spacingZyx) {
          setMeasuredMm(computePhysicalDistanceMm(next[0], next[1], plane, spacingZyx, volumeShape));
        } else {
          setMeasuredMm(null);
        }
        return next;
      });
      return;
    }

    // Crosshair + HU probe
    setCrosshairNorm(pt);
    if (studyId && backendReady === true) {
      let z = sliceIdx;
      let y = Math.round(pt.v * (volumeShape[1] - 1));
      let x = Math.round(pt.u * (volumeShape[2] - 1));
      if (plane === 'Coronal') {
        z = Math.round(pt.v * (volumeShape[0] - 1));
        y = sliceIdx;
        x = Math.round(pt.u * (volumeShape[2] - 1));
      } else if (plane === 'Sagittal') {
        z = Math.round(pt.v * (volumeShape[0] - 1));
        y = Math.round(pt.u * (volumeShape[1] - 1));
        x = sliceIdx;
      }
      fetchVoxelHu(studyId, z, y, x)
        .then((hu) => {
          if (hu !== null) setProbeHu(hu);
        })
        .catch(() => {});
    }
  };

  const handleCanvasMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (activeTool === 'pan' && isDragging) {
      setPanOffset({
        x: dragStartRef.current.panX + (e.clientX - dragStartRef.current.x),
        y: dragStartRef.current.panY + (e.clientY - dragStartRef.current.y),
      });
    }
  };

  const handleCanvasMouseUp = () => {
    setIsDragging(false);
  };

  const overlayStatusLabel =
    overlay === 'Attention' && overlayResult?.status !== 'GENERATED'
      ? 'not trained'
      : overlay === 'Segmentation'
      ? !studyId
        ? 'heuristic (3D region growing; U-Net not trained)'
        : overlayResult?.status === 'GENERATED'
        ? 'GENERATED (heuristic 3D region growing; U-Net not trained)'
        : `${overlayResult?.status || 'UNAVAILABLE'} (U-Net not trained)`
      : !studyId
      ? 'UNAVAILABLE (no active study)'
      : overlayResult?.modelStatus === 'not trained'
      ? 'not trained'
      : overlayResult?.status || 'UNAVAILABLE';

  const spacingDisplay = !studyId
    ? 'N/A'
    : dicomTags?.voxel_spacing
    ? `${dicomTags.voxel_spacing.pixel_spacing_mm.join('x')}x${dicomTags.voxel_spacing.slice_thickness_mm}mm`
    : spacingZyx
    ? `${spacingZyx[1].toFixed(2)}x${spacingZyx[2].toFixed(2)}x${spacingZyx[0].toFixed(2)}mm`
    : 'N/A';

  const pins = findings.map((f) => computeSchematicPin(f.nodule_id, f.lobe, f.center_zyx, volumeShape));
  const findingSet = new Set(findingSlices);

  return (
    <div className="ws-col">
      {/* Centre Viewer Card */}
      <section className="ws-card" aria-label="CT Slice Viewer">
        <div className="ws-card-title-row">
          <div>
            <h2 className="ws-card-title">Volumetric CT Viewport</h2>
            <p className="ws-card-subtitle">
              {plane} · {lesionMode === 'original' ? 'Original CT' : `${overlay} (${opacity}%)`}
            </p>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: '6px', flexWrap: 'wrap' }}>
            <div
              role="group"
              aria-label="CT window preset"
              style={{
                display: 'inline-flex',
                padding: '3px',
                borderRadius: 'var(--radius-pill)',
                backgroundColor: 'var(--bg-surface)',
                border: '1px solid var(--border-card)',
              }}
            >
              {(['Lung', 'Mediastinum'] as const).map((wp) => {
                const active = windowPreset === wp;
                return (
                  <button
                    key={wp}
                    type="button"
                    aria-pressed={active}
                    onClick={() => setWindowPreset(wp)}
                    style={{
                      padding: '4px 10px',
                      borderRadius: 'var(--radius-pill)',
                      fontSize: '11px',
                      fontWeight: 600,
                      backgroundColor: active ? 'var(--accent-blue)' : 'transparent',
                      color: active ? 'var(--text-on-accent)' : 'var(--text-muted)',
                    }}
                  >
                    {wp}
                  </button>
                );
              })}
            </div>

            <button
              type="button"
              className="ws-circle-btn"
              style={{
                width: '30px',
                height: '30px',
                backgroundColor: activeTool === 'crosshair' ? 'var(--accent-blue)' : 'var(--bg-surface)',
                color: activeTool === 'crosshair' ? 'var(--text-on-accent)' : 'var(--text-secondary)',
              }}
              aria-label="Crosshair and HU probe tool"
              aria-pressed={activeTool === 'crosshair'}
              onClick={() => setActiveTool('crosshair')}
              title="Crosshair / HU Probe (click viewport)"
            >
              <Crosshair size={13} />
            </button>
            <button
              type="button"
              className="ws-circle-btn"
              style={{
                width: '30px',
                height: '30px',
                backgroundColor: activeTool === 'pan' ? 'var(--accent-blue)' : 'var(--bg-surface)',
                color: activeTool === 'pan' ? 'var(--text-on-accent)' : 'var(--text-secondary)',
              }}
              aria-label="Pan tool"
              aria-pressed={activeTool === 'pan'}
              onClick={() => setActiveTool('pan')}
              title="Pan"
            >
              <Hand size={13} />
            </button>
            <button
              type="button"
              className="ws-circle-btn"
              style={{
                width: '30px',
                height: '30px',
                backgroundColor: activeTool === 'measure' ? 'var(--accent-blue)' : 'var(--bg-surface)',
                color: activeTool === 'measure' ? 'var(--text-on-accent)' : 'var(--text-secondary)',
              }}
              aria-label="Measure tool"
              aria-pressed={activeTool === 'measure'}
              onClick={() => setActiveTool('measure')}
              title="Measure Distance (mm)"
            >
              <Ruler size={13} />
            </button>
            <button
              type="button"
              className="ws-circle-btn"
              style={{ width: '30px', height: '30px', backgroundColor: 'var(--bg-surface)' }}
              aria-label="Zoom in"
              onClick={() => setZoomPct((z) => Math.min(300, z + 25))}
              title="Zoom In"
            >
              <ZoomIn size={13} />
            </button>
            <button
              type="button"
              className="ws-circle-btn"
              style={{ width: '30px', height: '30px', backgroundColor: 'var(--bg-surface)' }}
              aria-label="Zoom out"
              onClick={() => setZoomPct((z) => Math.max(50, z - 25))}
              title="Zoom Out"
            >
              <ZoomOut size={13} />
            </button>
            <button
              type="button"
              className="ws-circle-btn"
              style={{ width: '30px', height: '30px', backgroundColor: 'var(--bg-surface)' }}
              aria-label="Reset view"
              onClick={() => {
                setZoomPct(100);
                setPanOffset({ x: 0, y: 0 });
                setMeasurePts([]);
                setMeasuredMm(null);
                setProbeHu(null);
              }}
              title="Reset View"
            >
              <RotateCcw size={13} />
            </button>
            <button
              type="button"
              className="ws-circle-btn"
              style={{ width: '30px', height: '30px', backgroundColor: 'var(--bg-surface)' }}
              aria-label="Open full 3-plane workstation"
              onClick={onOpenFullViewer}
              title="Open 3-Plane View"
            >
              <Maximize2 size={13} />
            </button>
          </div>
        </div>

        {/* Viewer Split: Vertical Slice-Thumbnail Strip + Main Canvas Frame */}
        <div
          style={{
            display: 'grid',
            gridTemplateColumns: '76px minmax(0, 1fr)',
            gap: '10px',
            minHeight: '340px',
          }}
        >
          {/* Vertical Slice-Thumbnail Strip */}
          <aside
            aria-label="Vertical slice thumbnail strip"
            style={{
              backgroundColor: '#121316',
              border: '1px solid var(--border-subtle)',
              borderRadius: 'var(--radius-md)',
              padding: '8px 6px',
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              gap: '6px',
              maxHeight: '380px',
              overflowY: 'auto',
            }}
          >
            <span
              style={{
                fontFamily: 'var(--font-mono)',
                fontSize: '9px',
                letterSpacing: '0.08em',
                color: 'var(--text-muted)',
                textTransform: 'uppercase',
              }}
            >
              Slices
            </span>
            {thumbnails.length === 0 ? (
              [0, 1, 2, 3, 4].map((slot) => (
                <div
                  key={slot}
                  style={{
                    width: '100%',
                    aspectRatio: '1 / 1',
                    borderRadius: '10px',
                    border: '1px dashed var(--border-card)',
                    backgroundColor: 'rgba(255, 255, 255, 0.02)',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    fontFamily: 'var(--font-mono)',
                    fontSize: '9px',
                    color: 'var(--text-muted)',
                  }}
                >
                  —
                </div>
              ))
            ) : (
              thumbnails.map((thumb) => {
                const isCurrent = thumb.slice_index === sliceIdx;
                const hasFinding = thumb.has_finding || findingSet.has(thumb.slice_index);
                return (
                  <button
                    key={thumb.slice_index}
                    type="button"
                    onClick={() => onChangeSliceIdx(thumb.slice_index)}
                    aria-label={`Jump to ${plane} slice ${thumb.slice_index}${hasFinding ? ' (has finding)' : ''}`}
                    style={{
                      position: 'relative',
                      width: '100%',
                      aspectRatio: '1 / 1',
                      borderRadius: '10px',
                      overflow: 'hidden',
                      border: isCurrent
                        ? '2px solid var(--accent-blue)'
                        : hasFinding
                        ? '2px solid var(--accent-orange)'
                        : '1px solid var(--border-card)',
                      padding: 0,
                      flexShrink: 0,
                    }}
                    title={`Slice ${thumb.slice_index}${hasFinding ? ` · Findings: ${thumb.nodule_ids.join(', ')}` : ''}`}
                  >
                    <img
                      src={thumb.image_data_url}
                      alt={`${plane} slice ${thumb.slice_index}`}
                      style={{ width: '100%', height: '100%', objectFit: 'cover', display: 'block' }}
                    />
                    <span
                      style={{
                        position: 'absolute',
                        bottom: '2px',
                        left: '3px',
                        fontFamily: 'var(--font-mono)',
                        fontSize: '8px',
                        color: '#ffffff',
                        backgroundColor: 'rgba(0,0,0,0.65)',
                        padding: '0 3px',
                        borderRadius: '3px',
                      }}
                    >
                      {thumb.slice_index}
                    </span>
                    {hasFinding && (
                      <span
                        aria-hidden="true"
                        style={{
                          position: 'absolute',
                          top: '3px',
                          right: '3px',
                          width: '7px',
                          height: '7px',
                          borderRadius: '9999px',
                          backgroundColor: 'var(--accent-orange)',
                        }}
                      />
                    )}
                  </button>
                );
              })
            )}
          </aside>

          {/* Main Viewport Canvas Frame with De-Identified DICOM Overlay */}
          <div
            style={{
              position: 'relative',
              backgroundColor: '#090a0c',
              border: '1px solid var(--border-subtle)',
              borderRadius: 'var(--radius-md)',
              display: 'flex',
              flexDirection: 'column',
              justifyContent: 'center',
              alignItems: 'center',
              minHeight: '340px',
              overflow: 'hidden',
            }}
          >
            {/* De-identified Allowlisted DICOM Tag Overlay */}
            <div
              style={{
                position: 'absolute',
                top: '10px',
                left: '12px',
                zIndex: 2,
                fontFamily: 'var(--font-mono)',
                fontSize: '10px',
                lineHeight: 1.4,
                color: 'var(--text-secondary)',
                backgroundColor: 'rgba(11, 12, 14, 0.55)',
                padding: '4px 7px',
                borderRadius: '8px',
                pointerEvents: 'none',
              }}
            >
              <div>STUDY: {dicomTags?.study_id || studyId || 'N/A'}</div>
              <div>MODALITY: {dicomTags?.modality || 'N/A'} · SERIES: {dicomTags?.series_description || 'N/A'}</div>
              <div>SPACING: {spacingDisplay} · PRESET: {windowPreset.toUpperCase()}</div>
              {backendReady === false && offlineDemoSource && offlineDemoSource.studyId === studyId && (
                <div style={{ color: 'var(--accent-orange)', fontWeight: 600 }}>
                  Offline demo: precomputed on held-out scans
                </div>
              )}
            </div>

            {/* Zoom, HU Probe & Measure Readout */}
            <div
              className="tabular-nums"
              style={{
                position: 'absolute',
                top: '10px',
                right: '12px',
                zIndex: 2,
                fontFamily: 'var(--font-mono)',
                fontSize: '10px',
                color: 'var(--text-secondary)',
                backgroundColor: 'rgba(11, 12, 14, 0.55)',
                padding: '4px 7px',
                borderRadius: '8px',
                pointerEvents: 'none',
                textAlign: 'right',
              }}
            >
              <div>ZOOM {zoomPct}% · HU: {probeHu !== null ? probeHu.toFixed(1) : 'N/A'}</div>
              {measuredMm !== null && (
                <div style={{ color: 'var(--accent-orange)', fontWeight: 700 }}>
                  DIST: {measuredMm.toFixed(2)} mm
                </div>
              )}
            </div>

            {backendReady === null ? (
              <WorkstationStateBlock
                variant="loading"
                message="Connecting to CT backend…"
                detail={`Plane ${plane} · Overlay ${overlay}`}
              />
            ) : backendReady === false && !(offlineDemoSource && offlineDemoSource.studyId === studyId) ? (
              <WorkstationStateBlock
                variant="error"
                message="Backend unreachable — viewport offline"
                detail={`${activeEndpointDisplay} (${backendStatusText})`}
              />
            ) : sliceAuthRequired ? (
              <WorkstationStateBlock
                variant="error"
                message="API key required to render slices"
                detail="Enter your X-API-Key in Backend Settings."
              />
            ) : !studyId ? (
              <WorkstationStateBlock
                variant="empty"
                message="No CT study loaded"
                detail="Select a library scan, upload DICOM/MHD, or load a demo case."
              />
            ) : (
              <canvas
                ref={canvasRef}
                width={420}
                height={340}
                tabIndex={0}
                aria-label={`Interactive ${plane} CT viewport for ${studyId || 'no study'}, slice ${sliceIdx + 1} of ${totalSlices}`}
                onMouseDown={handleCanvasMouseDown}
                onMouseMove={handleCanvasMouseMove}
                onMouseUp={handleCanvasMouseUp}
                onMouseLeave={handleCanvasMouseUp}
                style={{
                  width: '100%',
                  height: '340px',
                  objectFit: 'contain',
                  cursor: activeTool === 'pan' ? 'grab' : activeTool === 'measure' ? 'crosshair' : 'crosshair',
                  display: 'block',
                }}
              />
            )}

            {/* Honest Overlay Status Footer Inside Viewport */}
            <div
              style={{
                position: 'absolute',
                bottom: '10px',
                left: '12px',
                right: '12px',
                zIndex: 2,
                display: 'flex',
                justifyContent: 'space-between',
                gap: '8px',
                fontFamily: 'var(--font-mono)',
                fontSize: '10px',
                color: 'var(--text-secondary)',
                pointerEvents: 'none',
              }}
            >
              <span>
                {lesionMode === 'original'
                  ? 'ORIGINAL (overlays hidden)'
                  : `${overlay}: ${overlayStatusLabel}${sliceLoading ? ' · loading slice…' : ''}`}
              </span>
              <span>TOOL: {activeTool.toUpperCase()}</span>
            </div>
          </div>
        </div>

        {/* Slice Scroll Slider */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
          <label
            htmlFor="ws-slice-scroll"
            style={{ fontFamily: 'var(--font-mono)', fontSize: '11px', color: 'var(--text-muted)' }}
          >
            SLICE
          </label>
          <input
            id="ws-slice-scroll"
            type="range"
            className="ws-slider"
            min={0}
            max={Math.max(1, totalSlices - 1)}
            value={Math.min(sliceIdx, Math.max(0, totalSlices - 1))}
            onChange={(e) => onChangeSliceIdx(Number(e.target.value))}
            aria-label="CT slice scroll"
            style={{ flex: 1 }}
          />
          <span
            className="tabular-nums"
            style={{ fontFamily: 'var(--font-mono)', fontSize: '11px', color: 'var(--text-secondary)', minWidth: '64px', textAlign: 'right' }}
          >
            {studyId ? `${sliceIdx + 1}/${totalSlices}` : 'N/A'}
          </span>
        </div>
      </section>

      {/* Self-Authored Schematic Lung Outline SVG Card */}
      <section className="ws-card" aria-label="Schematic lung locator">
        <div className="ws-card-title-row">
          <div>
            <h2 className="ws-card-title">Anatomical Lobe Locator</h2>
            <p className="ws-card-subtitle">Pin positions by lobe and normalised centroid</p>
          </div>
          <span
            style={{
              fontFamily: 'var(--font-mono)',
              fontSize: '10px',
              textTransform: 'uppercase',
              letterSpacing: '0.08em',
              padding: '3px 9px',
              borderRadius: 'var(--radius-pill)',
              backgroundColor: 'var(--bg-surface)',
              border: '1px solid var(--border-card)',
              color: 'var(--text-secondary)',
            }}
          >
            schematic
          </span>
        </div>

        <div
          style={{
            display: 'grid',
            gridTemplateColumns: '160px minmax(0, 1fr)',
            gap: '14px',
            alignItems: 'center',
          }}
        >
          {/* Self-authored SVG schematic lung outline */}
          <svg
            viewBox="0 0 180 130"
            width="160"
            height="116"
            role="img"
            aria-label="Schematic lung outline"
            style={{ display: 'block', margin: '0 auto' }}
          >
            <path
              d="M 90 8 L 90 36 M 90 36 L 68 50 M 90 36 L 112 50"
              fill="none"
              stroke="#8b909c"
              strokeWidth="2.5"
              strokeLinecap="round"
            />
            <path
              d="M 78 28 C 54 24, 30 48, 26 84 C 24 106, 36 116, 56 114 C 70 112, 78 102, 78 86 Z"
              fill="rgba(47, 124, 255, 0.08)"
              stroke="#3a3f4b"
              strokeWidth="1.8"
            />
            <path d="M 32 66 Q 55 68 78 64" fill="none" stroke="#2b2d33" strokeWidth="1.2" strokeDasharray="3 3" />
            <path d="M 30 88 Q 54 84 78 90" fill="none" stroke="#2b2d33" strokeWidth="1.2" strokeDasharray="3 3" />

            <path
              d="M 102 28 C 126 24, 150 48, 154 84 C 156 106, 144 116, 124 114 C 110 112, 102 102, 102 86 Z"
              fill="rgba(54, 207, 201, 0.08)"
              stroke="#3a3f4b"
              strokeWidth="1.8"
            />
            <path d="M 102 72 Q 128 78 152 88" fill="none" stroke="#2b2d33" strokeWidth="1.2" strokeDasharray="3 3" />

            <text x="50" y="54" fill="#8b909c" fontSize="8" fontFamily="monospace" textAnchor="middle">RUL</text>
            <text x="52" y="80" fill="#8b909c" fontSize="8" fontFamily="monospace" textAnchor="middle">RML</text>
            <text x="52" y="104" fill="#8b909c" fontSize="8" fontFamily="monospace" textAnchor="middle">RLL</text>
            <text x="128" y="58" fill="#8b909c" fontSize="8" fontFamily="monospace" textAnchor="middle">LUL</text>
            <text x="128" y="100" fill="#8b909c" fontSize="8" fontFamily="monospace" textAnchor="middle">LLL</text>

            {/* Real finding pins placed by lobe + normalised centroid */}
            {findings.map((f, idx) => {
              const pin = pins[idx];
              if (!pin || !pin.pinPlaced) return null;
              const band = getProbabilityBand(f.calibrated_probability ?? f.raw_probability, operatingThreshold);
              const isSelected = f.nodule_id === selectedNoduleId;
              return (
                <g
                  key={f.nodule_id}
                  onClick={() => onJumpToFinding(f)}
                  style={{ cursor: 'pointer' }}
                >
                  <circle
                    cx={pin.xSvg}
                    cy={pin.ySvg}
                    r={isSelected ? 5.5 : 4}
                    fill={band.bg}
                    stroke="#ffffff"
                    strokeWidth={isSelected ? 1.5 : 0.8}
                  />
                  <title>{`${f.nodule_id} · ${pin.lobeLabel}`}</title>
                </g>
              );
            })}
          </svg>

          {findings.length === 0 ? (
            <WorkstationStateBlock
              variant="empty"
              message="No candidate pins placed"
              detail="Load a study with detected candidates to inspect lobe pin locations."
            />
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '6px', maxHeight: '160px', overflowY: 'auto', paddingRight: '4px' }}>
              {findings.map((f, idx) => {
                const pin = pins[idx];
                const band = getProbabilityBand(f.calibrated_probability ?? f.raw_probability, operatingThreshold);
                const isSelected = f.nodule_id === selectedNoduleId;
                return (
                  <button
                    key={f.nodule_id}
                    type="button"
                    onClick={() => onJumpToFinding(f)}
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      gap: '8px',
                      padding: '6px 9px',
                      borderRadius: 'var(--radius-sm)',
                      backgroundColor: isSelected ? 'rgba(47, 124, 255, 0.16)' : 'var(--bg-surface)',
                      border: isSelected ? '1px solid var(--accent-blue)' : '1px solid var(--border-subtle)',
                      color: 'var(--text-primary)',
                      fontSize: '11px',
                      textAlign: 'left',
                    }}
                  >
                    <span style={{ display: 'inline-flex', alignItems: 'center', gap: '6px' }}>
                      <span
                        style={{
                          width: '8px',
                          height: '8px',
                          borderRadius: '9999px',
                          backgroundColor: band.bg,
                          flexShrink: 0,
                        }}
                      />
                      <span style={{ fontFamily: 'var(--font-mono)', fontWeight: 600 }}>{f.nodule_id}</span>
                    </span>
                    <span style={{ color: pin?.pinPlaced ? 'var(--text-secondary)' : 'var(--accent-orange)', fontSize: '10px' }}>
                      {pin?.lobeLabel || 'lobe unavailable'}
                    </span>
                  </button>
                );
              })}
            </div>
          )}
        </div>
      </section>
    </div>
  );
};
