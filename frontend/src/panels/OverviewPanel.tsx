import React from 'react';
import { ArrowUpRight, BrainCircuit, CircleDot, FileText, ScanLine, ShieldAlert } from 'lucide-react';

type OverviewPanelProps = { onOpenViewer: () => void; onOpenAblation: () => void };

const studies = [
  { id: 'DEMO-0087', date: 'Example 01', slice: '188', image: '/xai_cases/case1_image.png', annotation: '/xai_cases/case1_label.png', diameter: '7 × 6 mm', volume: '104 mm³', note: 'Illustrative annotated example' },
  { id: 'DEMO-0092', date: 'Example 02', slice: '214', image: '/xai_cases/case2_image.png', annotation: '/xai_cases/case2_label.png', diameter: '7 × 6 mm', volume: '94 mm³', note: 'Separate demonstration case' },
];

export const OverviewPanel: React.FC<OverviewPanelProps> = ({ onOpenViewer, onOpenAblation }) => (
  <div className="analysis-page animate-fade-in-up">
    <header className="analysis-heading">
      <div className="analysis-brand" aria-label="ThoraxSegCEL research workspace">
        <div className="analysis-brand-mark"><span /><span /><span /><span /><span /><span /><span /></div>
        <div><strong>ThoraxSegCEL</strong><small>Clinical imaging research</small></div>
      </div>
      <div className="analysis-title"><span>RESEARCH DEMONSTRATION</span><h1>Nodule Analysis</h1><p>Imaging examples and model generated measurements</p></div>
      <button className="analysis-open-button" onClick={onOpenViewer}><ScanLine size={16} /> Open CT viewer</button>
    </header>

    <section className="analysis-meta-grid" aria-label="Demonstration study details">
      <div><span>Patient ID</span><strong>DEMO-CASE</strong></div>
      <div><span>Accession number</span><strong>DEMO-LIDC-0087</strong></div>
      <div><span>Study date</span><strong>Demonstration dataset</strong></div>
      <div><span>Review status</span><strong className="analysis-status"><i /> Research only</strong></div>
    </section>

    <section className="analysis-measurements">
      <div className="analysis-section-title"><div><span>MEASUREMENTS</span><h2>Example findings</h2></div><span className="analysis-demo-badge"><i /> SAMPLE DATA</span></div>
      <div className="analysis-table-wrap"><table><thead><tr><th>Example</th><th>Slice</th><th>Composition</th><th>Diameter</th><th>Volume</th><th>Review</th></tr></thead><tbody>
        <tr><td><strong>DEMO-0087</strong><small>Illustrative example 01</small></td><td>188</td><td>Solid</td><td>7 × 6 mm</td><td>104 mm³</td><td><span className="analysis-table-state">Sample</span></td></tr>
        <tr><td><strong>DEMO-0092</strong><small>Independent example 02</small></td><td>214</td><td>Solid</td><td>7 × 6 mm</td><td>94 mm³</td><td><span className="analysis-table-state">Sample</span></td></tr>
      </tbody></table></div>
      <p className="analysis-table-note">Examples are from separate demonstration cases. They are not a prior/current study comparison.</p>
    </section>

    <section className="analysis-images-section">
      <div className="analysis-section-title"><div><span>IMAGE REVIEW</span><h2>CT slices and annotations</h2></div><button className="analysis-text-button" onClick={onOpenViewer}>Review in CT viewer <ArrowUpRight size={15} /></button></div>
      <div className="analysis-image-grid">
        <ImageStudy study={studies[0]} />
        <ImageStudy study={studies[1]} />
      </div>
    </section>

    <section className="analysis-footer-grid">
      <article className="analysis-summary-card"><div className="analysis-summary-icon"><CircleDot size={19} /></div><div><span>DEMO FINDING PROFILE</span><h2>Right upper lobe · solid nodule</h2><p>Example measurement: 7 × 6 mm · slice 188. Confirm findings in source imaging.</p></div></article>
      <article className="analysis-summary-card"><div className="analysis-summary-icon research"><BrainCircuit size={19} /></div><div><span>RESEARCH CONTEXT</span><h2>Model evaluation</h2><p>Open the experiment view for the reported model metrics and ablation details.</p></div><button className="analysis-icon-button" onClick={onOpenAblation} aria-label="Open model evaluation"><ArrowUpRight size={17} /></button></article>
    </section>
    <p className="analysis-disclaimer"><ShieldAlert size={14} /> Demonstration interface only. Images and values are samples, not patient data or diagnostic guidance.</p>
  </div>
);

function ImageStudy({ study }: { study: (typeof studies)[number] }) {
  return <article className="analysis-study-card">
    <header><div><span>{study.date}</span><strong>{study.id}</strong></div><span>DEMO</span></header>
    <div className="analysis-study-images">
      <figure><img src={study.image} alt={`Axial CT slice for ${study.id}`} /><figcaption>CT slice · {study.slice}</figcaption></figure>
      <figure><img src={study.annotation} alt={`Illustrative region annotation for ${study.id}`} /><figcaption>ROI annotation</figcaption></figure>
    </div>
    <p>{study.note}</p>
  </article>;
}
