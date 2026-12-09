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
            backgroundColor: 'var(--bg-page, #060b12)',
            color: 'var(--text-primary, #e6edf3)',
            padding: '24px',
            fontFamily: "var(--font-sans, 'Inter', system-ui, sans-serif)",
          }}
        >
          <div
            style={{
              maxWidth: '460px',
              width: '100%',
              backgroundColor: 'var(--bg-card, #0a131c)',
              border: '1px solid var(--accent-danger, #f43f5e)',
              borderRadius: '6px',
              padding: '20px',
              boxShadow: '0 0 24px rgba(244, 63, 94, 0.18)',
              textAlign: 'left',
            }}
          >
            <div
              style={{
                fontFamily: "var(--font-mono, 'JetBrains Mono', monospace)",
                fontSize: '11px',
                letterSpacing: '0.16em',
                textTransform: 'uppercase',
                color: 'var(--accent-danger, #f43f5e)',
                marginBottom: '6px',
              }}
            >
              RUNTIME BOUNDARY
            </div>
            <h2
              style={{
                fontFamily: "var(--font-serif, 'Fraunces', Georgia, serif)",
                fontSize: '22px',
                fontWeight: 600,
                color: 'var(--text-primary, #e6edf3)',
                marginBottom: '8px',
              }}
            >
              Something went wrong
            </h2>
            <p
              style={{
                color: 'var(--text-muted, #7d8b99)',
                fontSize: '13px',
                marginBottom: '16px',
                wordBreak: 'break-word',
              }}
            >
              {this.state.error?.message || 'An unexpected rendering error occurred.'}
            </p>
            <button
              type="button"
              onClick={() => window.location.reload()}
              style={{
                background: 'var(--btn-cyan, #19c3dc)',
                color: '#060b12',
                border: 'none',
                borderRadius: '4px',
                padding: '8px 16px',
                fontFamily: "var(--font-mono, 'JetBrains Mono', monospace)",
                fontSize: '11px',
                fontWeight: 700,
                letterSpacing: '0.12em',
                textTransform: 'uppercase',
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
