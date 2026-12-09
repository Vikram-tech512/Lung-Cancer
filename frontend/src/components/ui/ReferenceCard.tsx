import React from 'react';
import { AlertTriangle, Loader2 } from 'lucide-react';

export type CardStateAccent = 'default' | 'cyan' | 'amber' | 'danger' | 'green';

export interface ReferenceCardProps {
  sectionLabel: string;
  heading: string;
  subtitle?: React.ReactNode;
  headerRight?: React.ReactNode;
  stateAccent?: CardStateAccent;
  children: React.ReactNode;
  className?: string;
  as?: 'section' | 'div' | 'article';
}

export function getCardAccentClass(stateAccent: CardStateAccent = 'default'): string {
  switch (stateAccent) {
    case 'cyan':
      return 'ref-card--cyan';
    case 'amber':
      return 'ref-card--amber';
    case 'danger':
      return 'ref-card--danger';
    case 'green':
      return 'ref-card--green';
    default:
      return '';
  }
}

export function formatCardEyebrow(sectionLabel: string): string {
  return sectionLabel.trim().toUpperCase();
}

export const ReferenceCard: React.FC<ReferenceCardProps> = ({
  sectionLabel,
  heading,
  subtitle,
  headerRight,
  stateAccent = 'default',
  children,
  className = '',
  as = 'section',
}) => {
  const Tag = as;
  const accentClass = getCardAccentClass(stateAccent);

  return (
    <Tag className={`ref-card ${accentClass} ${className}`.trim()}>
      <header className="ref-card-header">
        <div className="ref-card-heading-group">
          <span className="ref-card-bar" aria-hidden="true" />
          <div style={{ minWidth: 0 }}>
            <div className="ref-card-eyebrow">{formatCardEyebrow(sectionLabel)}</div>
            <h2 className="ref-card-title">{heading}</h2>
            {subtitle && <div className="ref-card-subtitle">{subtitle}</div>}
          </div>
        </div>
        {headerRight && <div style={{ flexShrink: 0 }}>{headerRight}</div>}
      </header>
      {children}
    </Tag>
  );
};

export interface ReferenceStateBlockProps {
  variant: 'empty' | 'loading' | 'error';
  message: string;
  detail?: string;
}

export const ReferenceStateBlock: React.FC<ReferenceStateBlockProps> = ({
  variant,
  message,
  detail,
}) => {
  const stateClass =
    variant === 'error'
      ? 'ref-state ref-state--error'
      : variant === 'loading'
      ? 'ref-state ref-state--loading'
      : 'ref-state';

  return (
    <div
      className={stateClass}
      role={variant === 'error' ? 'alert' : 'status'}
      aria-live={variant === 'error' ? 'assertive' : 'polite'}
    >
      {variant === 'loading' && <Loader2 size={15} className="ref-spin" style={{ color: 'var(--accent-cyan)', flexShrink: 0, marginTop: '1px' }} />}
      {variant === 'error' && <AlertTriangle size={15} style={{ color: 'var(--accent-danger)', flexShrink: 0, marginTop: '1px' }} />}
      <div style={{ minWidth: 0 }}>
        <div style={{ fontWeight: 500 }}>{message}</div>
        {detail && (
          <div style={{ marginTop: '3px', fontSize: '11px', opacity: 0.85, fontFamily: 'var(--font-mono)' }}>
            {detail}
          </div>
        )}
      </div>
    </div>
  );
};
