import React, { useEffect, useRef, useState } from 'react';
import { AlertCircle, ArrowUpRight, Info, Loader2 } from 'lucide-react';

export const FROZEN_OPERATING_THRESHOLD = 0.5872;

/**
 * Ratio of FROZEN_OPERATING_THRESHOLD defining the lower bound of the
 * "Just below threshold" (purple) probability band:
 *   - At/above threshold (orange): p >= threshold
 *   - Just below threshold (purple): [0.5 * threshold, threshold) = [0.2936, 0.5872)
 *   - Lower probability (teal): p < 0.5 * threshold
 */
export const JUST_BELOW_LOWER_RATIO = 0.5;
export const JUST_BELOW_THRESHOLD_LOWER = FROZEN_OPERATING_THRESHOLD * JUST_BELOW_LOWER_RATIO;

export type ProbabilityBandKey = 'at_or_above' | 'just_below' | 'lower' | 'unassessed';

export interface ProbabilityBandSpec {
  band: ProbabilityBandKey;
  label: string;
  rangeLabel: string;
  bg: string;
  fg: string;
  subtleBg: string;
}

export function getProbabilityBand(
  probability: number | null | undefined,
  threshold: number = FROZEN_OPERATING_THRESHOLD,
): ProbabilityBandSpec {
  const lowerBound = (threshold * JUST_BELOW_LOWER_RATIO).toFixed(4);
  const thrLabel = threshold.toFixed(4);
  if (typeof probability !== 'number' || !Number.isFinite(probability)) {
    return {
      band: 'unassessed',
      label: 'Not assessed',
      rangeLabel: 'N/A',
      bg: '#1c1d20',
      fg: '#ffffff',
      subtleBg: 'rgba(255, 255, 255, 0.08)',
    };
  }
  if (probability >= threshold) {
    return {
      band: 'at_or_above',
      label: 'At/above threshold',
      rangeLabel: `>= ${thrLabel}`,
      bg: '#ff5a2a',
      fg: '#0b0c0e',
      subtleBg: 'rgba(11, 12, 14, 0.16)',
    };
  }
  if (probability >= threshold * JUST_BELOW_LOWER_RATIO) {
    return {
      band: 'just_below',
      label: 'Just below threshold',
      rangeLabel: `[${lowerBound}, ${thrLabel})`,
      bg: '#8b7bff',
      fg: '#0b0c0e',
      subtleBg: 'rgba(11, 12, 14, 0.16)',
    };
  }
  return {
    band: 'lower',
    label: 'Lower probability',
    rangeLabel: `< ${lowerBound}`,
    bg: '#36cfc9',
    fg: '#0b0c0e',
    subtleBg: 'rgba(11, 12, 14, 0.16)',
  };
}

/**
 * Generates an SVG path for a rounded card with a smooth concave bottom-right notch
 * sized to hold a circular action button.
 */
export function buildNotchedCardPath(
  width: number,
  height: number,
  radius: number = 24,
  notchSize: number = 52,
  fillet: number = 14,
): string {
  const w = Math.max(120, Math.round(width));
  const h = Math.max(96, Math.round(height));
  const r = Math.min(radius, Math.floor(w / 4), Math.floor(h / 4));
  const nw = Math.min(notchSize, Math.floor(w / 2.2));
  const nh = Math.min(notchSize, Math.floor(h / 2.2));
  const f = Math.min(fillet, Math.floor(nw / 2), Math.floor(nh / 2));
  const nr = Math.min(20, Math.floor(nw / 2));

  // Clockwise path starting at top-left corner after radius
  return [
    `M ${r} 0`,
    `L ${w - r} 0`,
    `Q ${w} 0 ${w} ${r}`,
    `L ${w} ${h - nh - f}`,
    `Q ${w} ${h - nh} ${w - f} ${h - nh}`,
    `L ${w - nw + nr} ${h - nh}`,
    `Q ${w - nw} ${h - nh} ${w - nw} ${h - nh + nr}`,
    `L ${w - nw} ${h - f}`,
    `Q ${w - nw} ${h} ${w - nw - f} ${h}`,
    `L ${r} ${h}`,
    `Q 0 ${h} 0 ${h - r}`,
    `L 0 ${r}`,
    `Q 0 0 ${r} 0`,
    'Z',
  ].join(' ');
}

export interface NotchedCardProps {
  fill?: string;
  stroke?: string;
  textColor?: string;
  actionBg?: string;
  actionColor?: string;
  actionIcon?: React.ReactNode;
  actionAriaLabel?: string;
  onActionClick?: () => void;
  actionDisabled?: boolean;
  className?: string;
  style?: React.CSSProperties;
  children: React.ReactNode;
}

export const NotchedCard: React.FC<NotchedCardProps> = ({
  fill = '#1c1d20',
  stroke = 'rgba(255, 255, 255, 0.08)',
  textColor = '#ffffff',
  actionBg = '#24262b',
  actionColor = '#ffffff',
  actionIcon,
  actionAriaLabel = 'Inspect card item',
  onActionClick,
  actionDisabled = false,
  className = '',
  style,
  children,
}) => {
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const [dims, setDims] = useState<{ w: number; h: number }>({ w: 320, h: 124 });

  useEffect(() => {
    const el = wrapRef.current;
    if (!el || typeof ResizeObserver === 'undefined') return;
    const update = () => {
      const rect = el.getBoundingClientRect();
      if (rect.width > 40 && rect.height > 40) {
        setDims({ w: Math.round(rect.width), h: Math.round(rect.height) });
      }
    };
    update();
    const obs = new ResizeObserver(update);
    obs.observe(el);
    return () => obs.disconnect();
  }, []);

  const pathD = buildNotchedCardPath(dims.w, dims.h);

  return (
    <div
      ref={wrapRef}
      className={`ws-notch-card ${className}`.trim()}
      style={{ color: textColor, ...style }}
    >
      <svg
        aria-hidden="true"
        className="ws-notch-svg"
        viewBox={`0 0 ${dims.w} ${dims.h}`}
        preserveAspectRatio="none"
      >
        <path d={pathD} fill={fill} stroke={stroke} strokeWidth={1} />
      </svg>

      <div className="ws-notch-body">{children}</div>

      <button
        type="button"
        className="ws-notch-action"
        aria-label={actionAriaLabel}
        onClick={onActionClick}
        disabled={actionDisabled || !onActionClick}
        style={{
          backgroundColor: actionBg,
          color: actionColor,
          border: '1px solid rgba(255, 255, 255, 0.1)',
          opacity: actionDisabled ? 0.45 : 1,
          cursor: onActionClick && !actionDisabled ? 'pointer' : 'default',
        }}
      >
        {actionIcon ?? <ArrowUpRight size={17} />}
      </button>
    </div>
  );
};

export interface WorkstationStateBlockProps {
  variant: 'empty' | 'loading' | 'error';
  message: string;
  detail?: string;
}

export const WorkstationStateBlock: React.FC<WorkstationStateBlockProps> = ({
  variant,
  message,
  detail,
}) => {
  const cls =
    variant === 'error'
      ? 'ws-state ws-state--error'
      : variant === 'loading'
      ? 'ws-state ws-state--loading'
      : 'ws-state';

  return (
    <div className={cls} role={variant === 'error' ? 'alert' : 'status'}>
      {variant === 'loading' ? (
        <Loader2 size={15} className="ws-spin" style={{ color: 'var(--accent-blue)', flexShrink: 0, marginTop: '1px' }} />
      ) : variant === 'error' ? (
        <AlertCircle size={15} style={{ color: 'var(--accent-pink)', flexShrink: 0, marginTop: '1px' }} />
      ) : (
        <Info size={15} style={{ color: 'var(--text-muted)', flexShrink: 0, marginTop: '1px' }} />
      )}
      <div style={{ minWidth: 0 }}>
        <div style={{ fontWeight: 500, color: variant === 'error' ? '#ffd4e3' : 'var(--text-primary)' }}>
          {message}
        </div>
        {detail && (
          <div style={{ fontSize: '11px', color: variant === 'error' ? '#ffb5ce' : 'var(--text-muted)', marginTop: '3px' }}>
            {detail}
          </div>
        )}
      </div>
    </div>
  );
};
