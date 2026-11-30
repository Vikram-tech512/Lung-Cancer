import React from 'react';
import { Eye, EyeOff } from 'lucide-react';
import {
  calculateMultiplanarLocalization,
  NoduleSpatialTarget,
  VolumeSpatialMetadata,
  ViewingPlane,
} from '../utils/coordinateTransforms';

export interface OverlayNoduleItem extends NoduleSpatialTarget {
  confidence_score?: number;
  calibrated_probability?: number;
  raw_probability?: number;
  slice_index?: number;
  lobe?: string;
}

export interface LungNoduleOverlayProps {
  nodules: OverlayNoduleItem[];
  currentSlice: number;
  plane: ViewingPlane;
  volumeDimensions: VolumeSpatialMetadata;
  canvasSize: { width: number; height: number };
  selectedNoduleId?: string | null;
  showOverlay: boolean;
  onToggleOverlay: (show: boolean) => void;
  confidenceThreshold: number;
  onConfidenceChange: (threshold: number) => void;
  onSelectNodule: (noduleId: string, sliceIndex: number) => void;
}

export const LungNoduleOverlay: React.FC<LungNoduleOverlayProps> = ({
  nodules,
  currentSlice,
  plane,
  volumeDimensions,
  canvasSize,
  selectedNoduleId,
  showOverlay,
  onToggleOverlay,
  confidenceThreshold,
  onConfidenceChange,
  onSelectNodule,
}) => {
  const filteredNodules = nodules.filter((n) => {
    const score = n.confidence_score ?? n.calibrated_probability ?? n.raw_probability ?? 0;
    return score >= confidenceThreshold;
  });

  const localized = filteredNodules
    .map((n) => ({
      nodule: n,
      loc: calculateMultiplanarLocalization(n, currentSlice, plane, volumeDimensions, canvasSize),
    }))
    .filter((item) => item.loc.isValid && item.loc.isIntersecting);

  return (
    <>
      {showOverlay && (
        <svg
          width={canvasSize.width}
          height={canvasSize.height}
          viewBox={`0 0 ${canvasSize.width} ${canvasSize.height}`}
          aria-label="Lung nodule detection overlay"
          style={{
            position: 'absolute',
            inset: 0,
            pointerEvents: 'none',
            zIndex: 4,
          }}
        >
          {localized.map(({ nodule, loc }) => {
            const isSelected = nodule.nodule_id === selectedNoduleId;
            const halfBox = Math.max(12, loc.canvasRadius + 4);
            const x = loc.canvasX - halfBox;
            const y = loc.canvasY - halfBox;
            const size = halfBox * 2;
            const stroke = isSelected ? '#f59e0b' : '#38bdf8';
            const fill = isSelected ? 'rgba(245, 158, 11, 0.16)' : 'rgba(56, 189, 248, 0.12)';
            const score = nodule.confidence_score ?? nodule.calibrated_probability ?? nodule.raw_probability ?? 0;

            return (
              <g key={nodule.nodule_id}>
                <rect
                  x={x}
                  y={y}
                  width={size}
                  height={size}
                  rx={3}
                  fill={fill}
                  stroke={stroke}
                  strokeWidth={isSelected ? 2 : 1.5}
                />
                <line
                  x1={loc.crosshair.startX}
                  y1={loc.canvasY}
                  x2={loc.crosshair.endX}
                  y2={loc.canvasY}
                  stroke={stroke}
                  strokeWidth={1}
                  strokeDasharray="3 2"
                />
                <line
                  x1={loc.canvasX}
                  y1={loc.crosshair.startY}
                  x2={loc.canvasX}
                  y2={loc.crosshair.endY}
                  stroke={stroke}
                  strokeWidth={1}
                  strokeDasharray="3 2"
                />
                <text
                  x={x}
                  y={Math.max(12, y - 4)}
                  fill={stroke}
                  fontSize="10"
                  fontWeight="700"
                >
                  {nodule.nodule_id} ({(score * 100).toFixed(0)}%)
                </text>
              </g>
            );
          })}
        </svg>
      )}

      {/* Overlay Controls & Clickable Nodule List */}
      <div
        style={{
          display: 'flex',
          flexDirection: 'column',
          gap: '8px',
          padding: '8px 10px',
          borderTop: '1px solid var(--border)',
          background: 'var(--bg-panel)',
          fontSize: '12px',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '10px', flexWrap: 'wrap' }}>
          <button
            type="button"
            onClick={() => onToggleOverlay(!showOverlay)}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: '6px',
              padding: '4px 10px',
              borderRadius: 'var(--radius)',
              border: '1px solid var(--border)',
              background: showOverlay ? 'var(--accent)' : 'var(--bg-surface)',
              color: showOverlay ? '#ffffff' : 'var(--text-main)',
              fontSize: '11px',
              fontWeight: 600,
              cursor: 'pointer',
            }}
          >
            {showOverlay ? <Eye size={13} /> : <EyeOff size={13} />}
            <span>{showOverlay ? 'Hide Nodule Overlay' : 'Show Nodule Overlay'}</span>
          </button>

          <label style={{ display: 'inline-flex', alignItems: 'center', gap: '8px', fontSize: '11px', color: 'var(--text-muted)' }}>
            <span>Measured model estimate · Confidence ≥ {(confidenceThreshold * 100).toFixed(0)}%</span>
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={confidenceThreshold}
              onChange={(e) => onConfidenceChange(parseFloat(e.target.value))}
            />
          </label>
        </div>

        {filteredNodules.length > 0 && (
          <div style={{ display: 'flex', gap: '6px', flexWrap: 'wrap' }}>
            {filteredNodules.slice(0, 12).map((n) => {
              const targetSlice =
                plane === 'axial'
                  ? (n.slice_index ?? n.center_zyx?.[0] ?? currentSlice)
                  : plane === 'coronal'
                    ? (n.center_zyx?.[1] ?? currentSlice)
                    : (n.center_zyx?.[2] ?? currentSlice);
              const isSelected = n.nodule_id === selectedNoduleId;
              return (
                <button
                  key={n.nodule_id}
                  type="button"
                  onClick={() => onSelectNodule(n.nodule_id, Math.round(targetSlice))}
                  style={{
                    padding: '3px 8px',
                    borderRadius: 'var(--radius)',
                    border: `1px solid ${isSelected ? 'var(--accent)' : 'var(--border)'}`,
                    background: isSelected ? 'rgba(37, 99, 235, 0.14)' : 'var(--bg-hover)',
                    color: 'var(--text-main)',
                    fontSize: '11px',
                    cursor: 'pointer',
                  }}
                >
                  {n.nodule_id} · z={Math.round(n.slice_index ?? n.center_zyx?.[0] ?? 0)} · {n.diameter_mm}mm
                </button>
              );
            })}
          </div>
        )}
      </div>
    </>
  );
};
