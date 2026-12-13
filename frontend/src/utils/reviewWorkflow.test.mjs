import { describe, test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';

// Evaluate pure JS equivalents or transpile simple TS helpers for Node test runner
const tsPath = path.resolve(import.meta.dirname, 'reviewWorkflow.ts');
const tsSource = fs.readFileSync(tsPath, 'utf-8');

// Minimal strip of TypeScript type annotations for Node ESM unit testing
function loadWorkflowModule() {
  const stripped = tsSource
    .replace(/import\s+\{[^}]*\}\s+from\s+['"][^'"]+['"];\r?\n?/g, '')
    .replace(/export\s+type\s+[^;]+;\r?\n?/g, '')
    .replace(/export\s+interface\s+\w+\s*(?:extends\s+[\w,\s]+)?\{[\s\S]*?\r?\n\}\r?\n?/g, '')
    .replace(/:\s*ArrayLike<number>/g, '')
    .replace(/:\s*Pick<ReviewFinding,\s*'decision'>\[\]/g, '')
    .replace(/:\s*ReviewFinding\[\]/g, '')
    .replace(/:\s*StudyReviewState/g, '')
    .replace(/:\s*HistogramBin\[\]/g, '')
    .replace(/:\s*SliceStats/g, '')
    .replace(/:\s*number\s*\|\s*null\s*\|\s*undefined/g, '')
    .replace(/:\s*string/g, '')
    .replace(/:\s*boolean/g, '')
    .replace(/new Array<number>/g, 'new Array')
    .replace(/export\s+/g, '');

  const exports = {};
  const wrapped = `(function(exports){ ${stripped}\n exports.formatMetric = formatMetric; exports.formatConfidence = formatConfidence; exports.canSignOff = canSignOff; exports.canExportPdf = canExportPdf; exports.createSyntheticSampleStudy = createSyntheticSampleStudy; exports.getSyntheticSampleFindings = getSyntheticSampleFindings; exports.computeSliceHistogramAndStats = computeSliceHistogramAndStats; })`;
  const fn = vm.runInNewContext(wrapped, { Math, Infinity, Number, Array });
  fn(exports);
  return exports;
}

const wf = loadWorkflowModule();

describe('Clinical Review Workflow Rules', () => {
  test('formatMetric and formatConfidence return Not available for missing values', () => {
    assert.equal(wf.formatMetric(null, 'mm'), 'Not available');
    assert.equal(wf.formatMetric(undefined, 'mm'), 'Not available');
    assert.equal(wf.formatMetric(14.8, 'mm'), '14.8 mm');
    assert.equal(wf.formatConfidence(null), 'Not available');
    assert.equal(wf.formatConfidence(0.842), '84.2%');
  });

  test('sign-off is disabled until every finding is reviewed, Lung-RADS chosen, and clinician name entered', () => {
    assert.equal(wf.canSignOff([], '4A', 'Dr. Rao'), false);
    assert.equal(
      wf.canSignOff([{ decision: 'ACCEPTED' }, { decision: 'PENDING' }], '4A', 'Dr. Rao'),
      false
    );
    assert.equal(
      wf.canSignOff([{ decision: 'ACCEPTED' }, { decision: 'REJECTED' }], '', 'Dr. Rao'),
      false
    );
    assert.equal(
      wf.canSignOff([{ decision: 'ACCEPTED' }, { decision: 'REJECTED' }], '4A', '  '),
      false
    );
    assert.equal(
      wf.canSignOff([{ decision: 'ACCEPTED' }, { decision: 'REJECTED' }], '4A', 'Dr. Rao'),
      true
    );
  });

  test('PDF export is enabled only after sign-off', () => {
    assert.equal(wf.canExportPdf(false), false);
    assert.equal(wf.canExportPdf(true), true);
  });

  test('synthetic sample study is clearly marked isSynthetic=true and has no fabricated confidence', () => {
    const sample = wf.createSyntheticSampleStudy();
    assert.equal(sample.isSynthetic, true);
    assert.equal(sample.signedOff, false);
    const findings = wf.getSyntheticSampleFindings();
    assert.ok(findings.length >= 1);
    for (const f of findings) {
      assert.equal(f.isSynthetic, true);
      assert.equal(f.confidence, null);
      assert.equal(f.decision, 'PENDING');
    }
  });

  test('computeSliceHistogramAndStats computes real min, max, mean, and bin counts', () => {
    const pixels = new Uint8Array([0, 64, 128, 255]);
    const stats = wf.computeSliceHistogramAndStats(pixels, 4);
    assert.equal(stats.minIntensity, 0);
    assert.equal(stats.maxIntensity, 255);
    assert.equal(stats.meanIntensity, (0 + 64 + 128 + 255) / 4);
    assert.equal(stats.histogram.length, 4);
    const totalCount = stats.histogram.reduce((acc, b) => acc + b.count, 0);
    assert.equal(totalCount, 4);
  });
});
