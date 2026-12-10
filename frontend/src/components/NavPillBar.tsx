import React from 'react';
import { Award, Bell, BookOpen, FileText, HelpCircle, LayoutGrid, Sliders, X } from 'lucide-react';

export type TopNavSection = 'workstation' | 'library' | 'benchmark' | 'reports' | 'settings';

export const TOP_NAV_ITEMS: ReadonlyArray<{
  id: TopNavSection;
  label: string;
}> = [
  { id: 'workstation', label: 'Workstation' },
  { id: 'library', label: 'Library' },
  { id: 'benchmark', label: 'Benchmark' },
  { id: 'reports', label: 'Reports' },
  { id: 'settings', label: 'Settings' },
];

export interface NavPillBarProps {
  activeSection: TopNavSection;
  onSelectSection: (section: TopNavSection) => void;
  backendReady: boolean | null;
  backendStatusText: string;
  activeEndpointDisplay: string;
  jobNotificationCount?: number;
  showHelp: boolean;
  onToggleHelp: () => void;
  showNotifications: boolean;
  onToggleNotifications: () => void;
  showBackendSettings: boolean;
  onToggleBackendSettings: () => void;
  customUrlInput: string;
  onChangeCustomUrl: (val: string) => void;
  apiKeyInput: string;
  onChangeApiKey: (val: string) => void;
  onSaveSettings: () => void;
  onResetSettings: () => void;
  backendUrlError?: string | null;
}

function getNavIcon(id: TopNavSection) {
  switch (id) {
    case 'workstation':
      return <LayoutGrid size={13} />;
    case 'library':
      return <BookOpen size={13} />;
    case 'benchmark':
      return <Award size={13} />;
    case 'reports':
      return <FileText size={13} />;
    case 'settings':
      return <Sliders size={13} />;
  }
}

export const NavPillBar: React.FC<NavPillBarProps> = ({
  activeSection,
  onSelectSection,
  backendReady,
  backendStatusText,
  activeEndpointDisplay,
  jobNotificationCount = 0,
  showHelp,
  onToggleHelp,
  showNotifications,
  onToggleNotifications,
  showBackendSettings,
  onToggleBackendSettings,
  customUrlInput,
  onChangeCustomUrl,
  apiKeyInput,
  onChangeApiKey,
  onSaveSettings,
  onResetSettings,
  backendUrlError = null,
}) => {
  const statusColor =
    backendReady === true
      ? 'var(--accent-green)'
      : backendReady === false
      ? 'var(--accent-pink)'
      : 'var(--accent-orange)';

  return (
    <header className="ws-topbar">
      {/* Logo-less text-only project name */}
      <div className="ws-brand">
        <span className="ws-brand-title">Lung Nodule AI Research</span>
        <span className="ws-brand-sub">Thoracic CT Workstation</span>
      </div>

      {/* Center rounded nav pill */}
      <nav className="ws-nav-pill" aria-label="Primary navigation">
        {TOP_NAV_ITEMS.map((item) => {
          const isActive = activeSection === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onSelectSection(item.id)}
              aria-current={isActive ? 'page' : undefined}
              className={`ws-nav-item ${isActive ? 'ws-nav-item--active' : ''}`}
            >
              {getNavIcon(item.id)}
              <span>{item.label}</span>
            </button>
          );
        })}
      </nav>

      {/* Right circular icon buttons + status dot */}
      <div className="ws-top-actions">
        <button
          type="button"
          className="ws-circle-btn"
          aria-label="Workstation help and keyboard shortcuts"
          aria-expanded={showHelp}
          onClick={onToggleHelp}
          title="Help & Keyboard Shortcuts"
        >
          <HelpCircle size={16} />
        </button>

        <button
          type="button"
          className="ws-circle-btn"
          aria-label={`Job notifications (${jobNotificationCount})`}
          aria-expanded={showNotifications}
          onClick={onToggleNotifications}
          title="Pipeline Job Notifications"
        >
          <Bell size={16} />
          {jobNotificationCount > 0 && (
            <span
              className="tabular-nums"
              style={{
                position: 'absolute',
                top: '-2px',
                right: '-2px',
                minWidth: '16px',
                height: '16px',
                borderRadius: '9999px',
                backgroundColor: 'var(--accent-orange)',
                color: 'var(--text-on-accent)',
                fontSize: '10px',
                fontWeight: 700,
                display: 'inline-flex',
                alignItems: 'center',
                justifyContent: 'center',
                padding: '0 4px',
              }}
            >
              {jobNotificationCount}
            </span>
          )}
        </button>

        <button
          type="button"
          className="ws-circle-btn ws-circle-btn--primary"
          aria-label="Backend URL and API key settings"
          aria-expanded={showBackendSettings}
          onClick={onToggleBackendSettings}
          title={`Backend: ${backendStatusText} (${activeEndpointDisplay})`}
        >
          <Sliders size={16} />
        </button>

        <div
          role="status"
          aria-label={`Backend status: ${backendStatusText}`}
          title={`${backendStatusText} (${activeEndpointDisplay})`}
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: '6px',
            padding: '7px 12px',
            borderRadius: 'var(--radius-pill)',
            backgroundColor: 'var(--bg-card)',
            border: '1px solid var(--border-subtle)',
            fontFamily: 'var(--font-mono)',
            fontSize: '11px',
            color: 'var(--text-secondary)',
          }}
        >
          <span className="ws-status-dot" style={{ backgroundColor: statusColor }} />
          <span>{backendStatusText}</span>
        </div>

        {/* Help Popover */}
        {showHelp && (
          <div
            role="dialog"
            aria-label="Workstation Help"
            style={{
              position: 'absolute',
              top: '46px',
              right: '96px',
              width: '300px',
              backgroundColor: 'var(--bg-card)',
              border: '1px solid var(--border-card)',
              borderRadius: 'var(--radius-card)',
              padding: '16px',
              zIndex: 60,
              boxShadow: '0 18px 40px rgba(0, 0, 0, 0.65)',
              display: 'flex',
              flexDirection: 'column',
              gap: '8px',
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span style={{ fontWeight: 600, fontSize: '13px' }}>Workstation Guide</span>
              <button type="button" onClick={onToggleHelp} aria-label="Close help">
                <X size={14} />
              </button>
            </div>
            <p style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>
              Select a LUNA16 library scan, upload a DICOM zip / MHD+RAW volume, or trigger example/demo intake.
            </p>
            <div
              aria-label="Keyboard shortcuts"
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderRadius: 'var(--radius-sm)',
                padding: '10px',
                fontSize: '11px',
                display: 'flex',
                flexDirection: 'column',
                gap: '4px',
              }}
            >
              <div style={{ fontWeight: 600, color: 'var(--text-primary)', marginBottom: '2px' }}>
                Keyboard Shortcuts
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between', color: 'var(--text-secondary)' }}>
                <span>Next / previous finding</span>
                <kbd style={{ fontFamily: 'var(--font-mono)', color: 'var(--text-primary)' }}>J / K</kbd>
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between', color: 'var(--text-secondary)' }}>
                <span>Accept / reject finding</span>
                <kbd style={{ fontFamily: 'var(--font-mono)', color: 'var(--text-primary)' }}>A / R</kbd>
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between', color: 'var(--text-secondary)' }}>
                <span>Axial / Coronal / Sagittal</span>
                <kbd style={{ fontFamily: 'var(--font-mono)', color: 'var(--text-primary)' }}>1 / 2 / 3</kbd>
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between', color: 'var(--text-secondary)' }}>
                <span>Close dialogs</span>
                <kbd style={{ fontFamily: 'var(--font-mono)', color: 'var(--text-primary)' }}>Esc</kbd>
              </div>
            </div>
            <div style={{ fontFamily: 'var(--font-mono)', fontSize: '11px', color: 'var(--text-muted)' }}>
              Research use only — not a diagnostic device.
            </div>
          </div>
        )}

        {/* Notifications Popover */}
        {showNotifications && (
          <div
            role="dialog"
            aria-label="Job Notifications"
            style={{
              position: 'absolute',
              top: '46px',
              right: '48px',
              width: '280px',
              backgroundColor: 'var(--bg-card)',
              border: '1px solid var(--border-card)',
              borderRadius: 'var(--radius-card)',
              padding: '16px',
              zIndex: 60,
              boxShadow: '0 18px 40px rgba(0, 0, 0, 0.65)',
              display: 'flex',
              flexDirection: 'column',
              gap: '8px',
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span style={{ fontWeight: 600, fontSize: '13px' }}>Job Notifications</span>
              <button type="button" onClick={onToggleNotifications} aria-label="Close notifications">
                <X size={14} />
              </button>
            </div>
            <p style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
              {jobNotificationCount === 0
                ? 'No background pipeline jobs queued.'
                : `${jobNotificationCount} job update(s) recorded.`}
            </p>
          </div>
        )}

        {/* Backend Settings Popover */}
        {showBackendSettings && (
          <div
            role="dialog"
            aria-label="Backend Connection Settings"
            style={{
              position: 'absolute',
              top: '46px',
              right: 0,
              width: '340px',
              backgroundColor: 'var(--bg-card)',
              border: '1px solid var(--border-card)',
              borderRadius: 'var(--radius-card)',
              padding: '18px',
              zIndex: 70,
              boxShadow: '0 18px 40px rgba(0, 0, 0, 0.72)',
              display: 'flex',
              flexDirection: 'column',
              gap: '12px',
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span style={{ fontWeight: 600, fontSize: '13px' }}>Backend &amp; API Key</span>
              <button type="button" onClick={onToggleBackendSettings} aria-label="Close backend settings">
                <X size={14} />
              </button>
            </div>

            <div>
              <label
                htmlFor="ws-backend-url"
                style={{ fontSize: '11px', color: 'var(--text-muted)', display: 'block', marginBottom: '4px' }}
              >
                Backend API URL (localStorage &gt; VITE_API_BASE_URL &gt; /api/v2)
              </label>
              <input
                id="ws-backend-url"
                type="text"
                value={customUrlInput}
                onChange={(e) => onChangeCustomUrl(e.target.value)}
                placeholder="https://api.yourdomain.com (or /api/v2)"
                style={{ width: '100%', fontFamily: 'var(--font-mono)', fontSize: '11px' }}
              />
            </div>

            <div>
              <label
                htmlFor="ws-backend-apikey"
                style={{ fontSize: '11px', color: 'var(--text-muted)', display: 'block', marginBottom: '4px' }}
              >
                X-API-Key (Optional)
              </label>
              <input
                id="ws-backend-apikey"
                type="password"
                value={apiKeyInput}
                onChange={(e) => onChangeApiKey(e.target.value)}
                placeholder="Leave empty if auth disabled"
                style={{ width: '100%', fontFamily: 'var(--font-mono)', fontSize: '11px' }}
              />
            </div>

            {backendUrlError && (
              <div
                role="alert"
                style={{
                  fontSize: '11px',
                  lineHeight: 1.4,
                  color: '#fecaca',
                  backgroundColor: 'rgba(127, 29, 29, 0.45)',
                  border: '1px solid rgba(248, 113, 113, 0.45)',
                  borderRadius: 'var(--radius-sm)',
                  padding: '8px 10px',
                }}
              >
                {backendUrlError}
              </div>
            )}

            <div style={{ display: 'flex', justifyContent: 'space-between', gap: '8px' }}>
              <button type="button" className="ws-pill-btn" onClick={onResetSettings}>
                Reset default
              </button>
              <button type="button" className="ws-pill-btn ws-pill-btn--blue" onClick={onSaveSettings}>
                Save &amp; Connect
              </button>
            </div>
          </div>
        )}
      </div>
    </header>
  );
};
