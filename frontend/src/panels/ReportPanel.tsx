import React from 'react';
import { FileCheck2, Printer, ShieldAlert } from 'lucide-react';
import {
  LUNG_RADS_OPTIONS,
  StudyReviewState,
  canExportPdf,
  canSignOff,
  formatConfidence,
  formatMetric,
} from '../utils/reviewWorkflow';

interface ReportPanelProps {
  study: StudyReviewState | null;
  onStudyChange: (updater: (prev: StudyReviewState | null) => StudyReviewState | null) => void;
  onBackToReview: () => void;
}

export const ReportPanel: React.FC<ReportPanelProps> = ({
  study,
  onStudyChange,
  onBackToReview,
}) => {
  if (!study) {
    return (
      <div style={{ maxWidth: '960px', margin: '28px auto', padding: '0 24px' }}>
        <div className="clinical-card" style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
          <h2 style={{ margin: 0, fontSize: '20px' }}>Clinical Report</h2>
          <p style={{ margin: 0, color: 'var(--text-muted)', fontSize: '14px' }}>
            No CT study is currently loaded. Open the Review screen to load a sample scan or upload a DICOM study.
          </p>
          <div>
            <button type="button" className="clinical-btn clinical-btn-primary" onClick={onBackToReview}>
              Go to Review
            </button>
          </div>
        </div>
      </div>
    );
  }

  const signOffAllowed = canSignOff(study.findings, study.lungRads, study.clinicianName);
  const exportAllowed = canExportPdf(study.signedOff);
  const pendingCount = study.findings.filter((f) => f.decision === 'PENDING').length;

  const handleSignOff = () => {
    if (!signOffAllowed) return;
    onStudyChange((prev) =>
      prev
        ? {
            ...prev,
            signedOff: true,
            signedOffAt: new Date().toISOString(),
          }
        : prev
    );
  };

  const handleExportPdf = () => {
    if (!exportAllowed) return;
    window.print();
  };

  return (
    <div style={{ maxWidth: '980px', margin: '24px auto', padding: '0 24px', display: 'flex', flexDirection: 'column', gap: '16px' }}>
      <div className="clinical-card print-only-report" style={{ display: 'flex', flexDirection: 'column', gap: '18px' }}>
        {study.isSynthetic && (
          <div
            style={{
              padding: '12px 16px',
              borderRadius: '12px',
              background: 'rgba(245, 158, 11, 0.18)',
              border: '2px solid #f59e0b',
              color: '#fde68a',
              fontWeight: 800,
              fontSize: '15px',
              display: 'flex',
              alignItems: 'center',
              gap: '10px',
            }}
          >
            <ShieldAlert size={20} color="#fbbf24" />
            <span>SYNTHETIC SAMPLE — DEMONSTRATION DATA ONLY (NOT FOR CLINICAL USE)</span>
          </div>
        )}

        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: '12px' }}>
          <div>
            <h2 style={{ margin: 0, fontSize: '22px' }}>Structured CT Review Report</h2>
            <div style={{ fontSize: '14px', color: 'var(--text-muted)', marginTop: '4px' }}>
              Study ID: {study.studyId} · Research use only · Preliminary, requires clinician review
            </div>
          </div>
          <span
            style={{
              padding: '6px 14px',
              borderRadius: '9999px',
              fontWeight: 700,
              fontSize: '14px',
              background: study.signedOff ? 'rgba(16, 185, 129, 0.2)' : 'rgba(245, 158, 11, 0.2)',
              color: study.signedOff ? '#34d399' : '#fbbf24',
            }}
          >
            {study.signedOff ? 'Signed Off' : 'Pending Sign-off'}
          </span>
        </div>

        {/* Findings Summary Table */}
        <div>
          <h3 style={{ margin: '0 0 10px 0', fontSize: '16px' }}>Reviewed Findings</h3>
          {study.findings.length === 0 ? (
            <p style={{ margin: 0, fontSize: '14px', color: 'var(--text-muted)' }}>
              No candidate findings recorded yet. Run detection on the Review screen first.
            </p>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
              {study.findings.map((f) => (
                <div
                  key={f.nodule_id}
                  className="clinical-card-compact"
                  style={{ display: 'grid', gridTemplateColumns: '1.2fr 1fr 1fr 1fr', gap: '10px', alignItems: 'center', fontSize: '14px' }}
                >
                  <div>
                    <strong>{f.nodule_id}</strong>
                    <div style={{ color: 'var(--text-muted)' }}>{f.lobe || 'Not available'}</div>
                  </div>
                  <div>Diameter: {formatMetric(f.diameter_mm, 'mm')}</div>
                  <div>Confidence: {formatConfidence(f.confidence)}</div>
                  <div style={{ fontWeight: 700, color: f.decision === 'ACCEPTED' ? '#34d399' : f.decision === 'REJECTED' ? '#fb7185' : '#fbbf24' }}>
                    {f.decision}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Lung-RADS & Clinician Sign-off */}
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '14px' }}>
          <label style={{ display: 'flex', flexDirection: 'column', gap: '6px', fontSize: '14px' }}>
            <span>Lung-RADS Category</span>
            <select
              value={study.lungRads}
              disabled={study.signedOff}
              onChange={(e) =>
                onStudyChange((prev) => (prev ? { ...prev, lungRads: e.target.value } : prev))
              }
              style={{
                padding: '10px 12px',
                borderRadius: '10px',
                background: 'var(--bg-input)',
                color: 'var(--text-main)',
                border: '1px solid var(--border-strong)',
                fontSize: '14px',
              }}
            >
              <option value="">Select Lung-RADS category...</option>
              {LUNG_RADS_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          </label>

          <label style={{ display: 'flex', flexDirection: 'column', gap: '6px', fontSize: '14px' }}>
            <span>Reviewing Clinician</span>
            <input
              type="text"
              placeholder="Enter clinician name"
              value={study.clinicianName}
              disabled={study.signedOff}
              onChange={(e) =>
                onStudyChange((prev) => (prev ? { ...prev, clinicianName: e.target.value } : prev))
              }
              style={{
                padding: '10px 12px',
                borderRadius: '10px',
                background: 'var(--bg-input)',
                color: 'var(--text-main)',
                border: '1px solid var(--border-strong)',
                fontSize: '14px',
              }}
            />
          </label>
        </div>

        <label style={{ display: 'flex', flexDirection: 'column', gap: '6px', fontSize: '14px' }}>
          <span>Clinical Notes</span>
          <textarea
            rows={3}
            placeholder="Optional clinician observations..."
            value={study.clinicianNotes}
            disabled={study.signedOff}
            onChange={(e) =>
              onStudyChange((prev) => (prev ? { ...prev, clinicianNotes: e.target.value } : prev))
            }
            style={{
              padding: '10px 12px',
              borderRadius: '10px',
              background: 'var(--bg-input)',
              color: 'var(--text-main)',
              border: '1px solid var(--border-strong)',
              fontSize: '14px',
            }}
          />
        </label>

        {!signOffAllowed && !study.signedOff && (
          <div className="no-print" style={{ fontSize: '14px', color: '#fbbf24' }}>
            {study.findings.length === 0
              ? 'Run detection on the Review screen before signing off.'
              : pendingCount > 0
                ? `${pendingCount} finding(s) still PENDING — accept or reject every finding on the Review screen first.`
                : 'Select a Lung-RADS category and enter the reviewing clinician name to enable sign-off.'}
          </div>
        )}

        {study.signedOff && study.signedOffAt && (
          <div style={{ fontSize: '14px', color: '#34d399', fontWeight: 600 }}>
            Signed off by {study.clinicianName} at {study.signedOffAt}
          </div>
        )}

        <div className="no-print" style={{ display: 'flex', gap: '12px', flexWrap: 'wrap' }}>
          <button
            type="button"
            className="clinical-btn clinical-btn-primary"
            disabled={!signOffAllowed || study.signedOff}
            onClick={handleSignOff}
          >
            <FileCheck2 size={16} />
            Sign Off Report
          </button>

          <button
            type="button"
            className="clinical-btn"
            disabled={!exportAllowed}
            onClick={handleExportPdf}
          >
            <Printer size={16} />
            Export PDF
          </button>
        </div>
      </div>
    </div>
  );
};
