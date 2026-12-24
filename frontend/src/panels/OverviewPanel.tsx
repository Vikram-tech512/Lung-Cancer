import React, { useState } from 'react';
import { Activity, ArrowUpRight, BadgeCheck, BrainCircuit, CircleDot, Database, FileText, Layers3, ScanLine, ShieldAlert } from 'lucide-react';

type OverviewPanelProps = { onOpenViewer: () => void; onOpenAblation: () => void };

const lobes = ['All lobes', 'RUL', 'RML', 'RLL', 'LUL', 'LLL'];

export const OverviewPanel: React.FC<OverviewPanelProps> = ({ onOpenViewer, onOpenAblation }) => {
  const [lobe, setLobe] = useState('All lobes');
  const showDemoFinding = lobe === 'All lobes' || lobe === 'RUL';

  return (
    <div className="overview-page animate-fade-in-up">
      <div className="overview-heading">
        <div>
          <div className="overview-eyebrow"><Activity size={14} /> EARLY-STAGE SCREENING SUMMARY</div>
          <h1>Pulmonary Health Overview</h1>
          <p>Review the selected demonstration case and its imaging summary.</p>
        </div>
        <div className="overview-actions">
          <span className="overview-case-tag"><CircleDot size={14} /> CASE-DEMO-LIDC-0087</span>
          <button className="overview-open-button" onClick={onOpenViewer}><ScanLine size={16} /> Open CT scan</button>
        </div>
      </div>

      <div className="overview-lobe-bar">
        <div><span className="overview-label">Lobe filter</span><span className="overview-muted">Choose a region to focus the map</span></div>
        <div className="overview-lobes" role="group" aria-label="Filter by lung lobe">
          {lobes.map((item) => <button key={item} aria-pressed={lobe === item} className={lobe === item ? 'selected' : ''} onClick={() => setLobe(item)}>{item}</button>)}
        </div>
      </div>

      <section className="overview-main-grid">
        <article className="overview-card overview-map-card">
          <div className="overview-card-heading"><div><span className="overview-label">3D NODULE MAP</span><h2>Thoracic anatomy</h2></div><span className="overview-live"><span /> DEMO DATA</span></div>
          <div className="overview-map-stage" aria-label={`Illustrative lung map, ${lobe} selected`}>
            <div className="overview-map-grid" />
            <div className="overview-lungs">
              <svg viewBox="0 0 360 250" role="img" aria-label="Illustration of lungs with a highlighted right upper lobe nodule">
                <path className="lung-trachea" d="M174 24v61m12-61v61m-12 0-34 24m34-24 34 24" />
                <path className="lung-shape left" d="M169 83c-20-14-44-22-61-10-28 19-38 79-23 118 12 31 42 43 70 28 17-9 18-30 18-56V91z" />
                <path className="lung-shape right" d="M191 83c20-14 44-22 61-10 28 19 38 79 23 118-12 31-42 43-70 28-17-9-18-30-18-56V91z" />
                <path className="lung-lines" d="M175 96l-25 31m25-20 22 23m-48-3-13 29m61-29 16 31m-45-4-13 31m39-27 9 32" />
                {showDemoFinding && <><circle className="overview-nodule-halo" cx="226" cy="112" r="18" /><circle className="overview-nodule" cx="226" cy="112" r="6" /><path className="overview-callout" d="M240 103l47-28h42" /></>}
              </svg>
              {showDemoFinding ? <div className="overview-map-callout"><strong>14.8 mm</strong><span>RUL · Slice 93</span></div> : <div className="overview-map-empty">No demo finding in {lobe}</div>}
            </div>
            <span className="overview-map-axis">ANTERIOR</span><span className="overview-map-foot">Illustrative visualization · demo case</span>
          </div>
          <div className="overview-map-footer"><span><span className="map-dot" /> Highlighted finding</span><span>Coordinates <strong>[92, 170, 180]</strong></span></div>
        </article>

        <article className={`overview-card overview-lesion-card${showDemoFinding ? '' : ' overview-lesion-muted'}`}>
          <div className="overview-card-heading"><div><span className="overview-label">SELECTED FINDING</span><h2>Lesion profile</h2></div><span className="overview-stage">Stage IA1*</span></div>
          <div className="overview-lesion-summary"><div className="overview-lesion-icon"><CircleDot size={22} /></div><div><strong>Solid nodule</strong><span>Right upper lobe</span></div></div>
          {!showDemoFinding && <p className="overview-filter-note">This demo finding is outside the selected {lobe} filter.</p>}
          <div className="overview-detail-list">
            <div><span>Maximum diameter</span><strong>14.8 <small>mm</small></strong></div>
            <div><span>Slice position</span><strong>93</strong></div>
            <div><span>Region</span><strong>RUL</strong></div>
            <div><span>Case status</span><strong className="overview-status"><BadgeCheck size={15} /> Demo review</strong></div>
          </div>
          <button className="overview-link-button" onClick={onOpenViewer}>Open finding in CT viewer <ArrowUpRight size={15} /></button>
          <p className="overview-small-note">*Stage label shown for demonstration only; confirm with a qualified clinician.</p>
        </article>
      </section>

      <section className="overview-metrics-grid" aria-label="Case summary metrics">
        <Metric label="Early GGO burden" value="22.5%" detail="Estimated within demo volume" icon={<Layers3 size={17} />} tone="cyan" />
        <Metric label="Lesion volume" value="2,630" unit="mm³" detail="Illustrative segmentation value" icon={<CircleDot size={17} />} tone="blue" />
        <Metric label="Involved CT slices" value="15" detail="Across the selected finding" icon={<Database size={17} />} tone="violet" />
        <Metric label="Malignancy risk" value="64%" detail="Demo estimate · Lung-RADS 4A" icon={<ShieldAlert size={17} />} tone="amber" />
      </section>

      <section className="overview-bottom-grid">
        <article className="overview-card overview-quality-card">
          <div className="overview-card-heading"><div><span className="overview-label">MODEL QUALITY</span><h2>Segmentation &amp; HU view</h2></div><BrainCircuit size={19} className="overview-card-icon" /></div>
          <div className="overview-quality-stats"><div><strong>0.60</strong><span>Mask alignment · IoU</span></div><div><strong>92%</strong><span>Recall · demo metric</span></div><div><strong>0.972</strong><span>AUC · model summary</span></div></div>
          <div className="overview-quality-foot"><span><span className="quality-dot" /> Metrics are informational</span><span>12 epochs convergence</span></div>
        </article>
        <article className="overview-card overview-proof-card">
          <div className="overview-proof-icon"><FileText size={19} /></div>
          <div className="overview-proof-copy"><span className="overview-label">RESEARCH CONTEXT</span><h2>Ablation proof</h2><p>Compare the model components and reported early GGO recall improvement.</p><div className="overview-proof-metric"><strong>+25%</strong><span>early GGO recall vs. base paper</span></div></div>
          <button className="overview-proof-button" onClick={onOpenAblation} aria-label="Open ablation proof"><ArrowUpRight size={18} /></button>
        </article>
      </section>
      <p className="overview-disclaimer">Research demonstration only. Summary values may be illustrative and are not a diagnosis or treatment recommendation.</p>
    </div>
  );
};

function Metric({ label, value, unit, detail, icon, tone }: { label: string; value: string; unit?: string; detail: string; icon: React.ReactNode; tone: string }) {
  return <article className={`overview-card overview-metric-card tone-${tone}`}><div className="overview-metric-top"><span className="overview-label">{label}</span><span className="overview-metric-icon">{icon}</span></div><div className="overview-metric-value">{value}<small>{unit}</small></div><p>{detail}</p></article>;
}
