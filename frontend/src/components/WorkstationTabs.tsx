import React from 'react';

export type PlaneTab = 'Axial' | 'Coronal' | 'Sagittal';
export type OverlayTab = 'Segmentation' | 'Attention' | 'Grad-CAM' | 'Saliency';
export type ContentTab = 'All' | 'Findings' | 'Report' | 'Evidence' | 'Audit';

export const PLANE_TABS: readonly PlaneTab[] = ['Axial', 'Coronal', 'Sagittal'];
export const OVERLAY_TABS: readonly OverlayTab[] = ['Segmentation', 'Attention', 'Grad-CAM', 'Saliency'];
export const CONTENT_TABS: readonly ContentTab[] = ['All', 'Findings', 'Report', 'Evidence', 'Audit'];

export interface WorkstationTabsProps {
  plane: PlaneTab;
  onChangePlane: (p: PlaneTab) => void;
  overlay: OverlayTab;
  onChangeOverlay: (o: OverlayTab) => void;
  opacity: number;
  onChangeOpacity: (v: number) => void;
  contentTab: ContentTab;
  onChangeContentTab: (c: ContentTab) => void;
}

export const WorkstationTabs: React.FC<WorkstationTabsProps> = ({
  plane,
  onChangePlane,
  overlay,
  onChangeOverlay,
  opacity,
  onChangeOpacity,
  contentTab,
  onChangeContentTab,
}) => {
  return (
    <div className="ws-tabs-row">
      {/* View Plane Pill Tabs */}
      <div className="ws-tab-strip" role="tablist" aria-label="Viewing plane">
        {PLANE_TABS.map((p) => {
          const active = plane === p;
          return (
            <button
              key={p}
              type="button"
              role="tab"
              aria-selected={active}
              onClick={() => onChangePlane(p)}
              className={`ws-tab-btn ${active ? 'ws-tab-btn--active-light' : ''}`}
            >
              {p}
            </button>
          );
        })}
      </div>

      {/* Overlay Tabs + Opacity Slider */}
      <div style={{ display: 'flex', alignItems: 'center', gap: '10px', flexWrap: 'wrap' }}>
        <div className="ws-tab-strip" role="tablist" aria-label="Overlay map layer">
          {OVERLAY_TABS.map((o) => {
            const active = overlay === o;
            const statusTag =
              o === 'Segmentation' ? 'heuristic' : o === 'Attention' ? 'not trained' : null;
            return (
              <button
                key={o}
                type="button"
                role="tab"
                aria-selected={active}
                aria-label={statusTag ? `${o} (${statusTag})` : o}
                onClick={() => onChangeOverlay(o)}
                className={`ws-tab-btn ${active ? 'ws-tab-btn--active' : ''}`}
              >
                {o}
                {statusTag && (
                  <span
                    style={{
                      marginLeft: '5px',
                      fontSize: '9px',
                      fontFamily: 'var(--font-mono)',
                      opacity: 0.78,
                    }}
                  >
                    ({statusTag})
                  </span>
                )}
              </button>
            );
          })}
        </div>

        <label
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: '8px',
            backgroundColor: 'var(--bg-card)',
            border: '1px solid var(--border-subtle)',
            borderRadius: 'var(--radius-pill)',
            padding: '7px 12px',
            fontSize: '11px',
            color: 'var(--text-secondary)',
          }}
        >
          <span>Opacity</span>
          <input
            type="range"
            className="ws-slider"
            min={0}
            max={100}
            value={opacity}
            onChange={(e) => onChangeOpacity(Number(e.target.value))}
            aria-label="Overlay opacity percentage"
            style={{ width: '82px' }}
          />
          <span className="tabular-nums" style={{ fontFamily: 'var(--font-mono)', color: 'var(--text-primary)', minWidth: '32px', textAlign: 'right' }}>
            {opacity}%
          </span>
        </label>
      </div>

      {/* Content Filter Pill Tabs */}
      <div className="ws-tab-strip" role="tablist" aria-label="Workstation content sections">
        {CONTENT_TABS.map((c) => {
          const active = contentTab === c;
          return (
            <button
              key={c}
              type="button"
              role="tab"
              aria-selected={active}
              onClick={() => onChangeContentTab(c)}
              className={`ws-tab-btn ${active ? 'ws-tab-btn--active' : ''}`}
            >
              {c}
            </button>
          );
        })}
      </div>
    </div>
  );
};
