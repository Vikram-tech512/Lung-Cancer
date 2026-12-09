import React from 'react';

export interface ErrorBoundaryState {
  hasError: boolean;
  error?: Error;
}

export class RootErrorBoundary extends React.Component<
  { children: React.ReactNode },
  ErrorBoundaryState
> {
  constructor(props: { children: React.ReactNode }) {
    super(props);
    this.state = { hasError: false };
  }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { hasError: true, error };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo) {
    console.error('Workstation caught error:', error, info);
  }

  render() {
    if (this.state.hasError) {
      return (
        <div
          role="alert"
          style={{
            minHeight: '100vh',
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            justifyContent: 'center',
            backgroundColor: 'var(--bg-page, #000000)',
            color: 'var(--text-primary, #ffffff)',
            padding: '24px',
            fontFamily: "var(--font-sans, 'Inter', system-ui, sans-serif)",
          }}
        >
          <div
            style={{
              maxWidth: '460px',
              width: '100%',
              backgroundColor: 'var(--bg-card, #1c1d20)',
              border: '1px solid var(--accent-pink, #ff4d8d)',
              borderRadius: '24px',
              padding: '24px',
              textAlign: 'left',
            }}
          >
            <div
              style={{
                fontFamily: "var(--font-mono, 'JetBrains Mono', monospace)",
                fontSize: '11px',
                letterSpacing: '0.12em',
                textTransform: 'uppercase',
                color: 'var(--accent-pink, #ff4d8d)',
                marginBottom: '6px',
              }}
            >
              WORKSTATION BOUNDARY
            </div>
            <h2
              style={{
                fontSize: '20px',
                fontWeight: 700,
                color: 'var(--text-primary, #ffffff)',
                marginBottom: '8px',
              }}
            >
              Something went wrong
            </h2>
            <p
              style={{
                color: 'var(--text-muted, #8b909c)',
                fontSize: '13px',
                marginBottom: '18px',
                wordBreak: 'break-word',
              }}
            >
              {this.state.error?.message || 'An unexpected rendering error occurred.'}
            </p>
            <button
              type="button"
              onClick={() => window.location.reload()}
              style={{
                background: 'var(--accent-blue, #2f7cff)',
                color: '#0b0c0e',
                border: 'none',
                borderRadius: '9999px',
                padding: '9px 18px',
                fontSize: '12px',
                fontWeight: 700,
                cursor: 'pointer',
              }}
            >
              Reload
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}
