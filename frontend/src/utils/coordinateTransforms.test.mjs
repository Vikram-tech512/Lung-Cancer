/**
 * frontend/src/utils/coordinateTransforms.test.mjs
 * =================================================
 * Unit tests validating CT coordinate transformations across 3 distinct synthetic volumes
 * with deliberately different nodule locations.
 *
 * Validates:
 * 1. Each marker appears at the correct transformed location.
 * 2. Changing selected nodule changes the marker location.
 * 3. Changing slices updates marker visibility and position correctly.
 * 4. Multiple nodules can be displayed independently without interference.
 * 5. Missing or invalid coordinates never trigger a fabricated marker.
 * 6. Resizing the canvas maintains anatomical correspondence.
 * 7. Multiplanar orthogonal reconstruction (Axial, Coronal, Sagittal) transforms properly.
 * 8. Physical Patient Coordinates (mm) match Voxel coordinates bidirectionally.
 * 9. Viewport Zoom & Pan preserve anatomical target anchoring.
 */

import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import {
  calculateNoduleSliceLocalization,
  calculateMultiplanarLocalization,
  voxelToPhysicalMm,
  physicalMmToVoxel,
  WORKSTATION_VIEWPORT,
  relativeToWorkstationPixel,
  deriveAnatomicalLobeFromZyx
} from './coordinateTransforms.ts';

describe('Phase 3: Coordinate-Driven CT Localization Validation', () => {

  // Synthetic Volume 1: Standard Siemens Thorax (512x512, 196 slices, RUL lesion)
  const vol1 = {
    matrix_width: 512,
    matrix_height: 512,
    total_slices: 196,
    pixel_spacing_x_mm: 0.703,
    pixel_spacing_y_mm: 0.703,
    slice_thickness_mm: 1.25,
    origin_xyz_mm: [-180.0, -180.0, -245.0],
  };

  // Synthetic Volume 2: GE Apex Large Matrix (512x512, 250 slices, LLL subpleural lesion)
  const vol2 = {
    matrix_width: 512,
    matrix_height: 512,
    total_slices: 250,
    pixel_spacing_x_mm: 0.625,
    pixel_spacing_y_mm: 0.625,
    slice_thickness_mm: 1.0,
    origin_xyz_mm: [-160.0, -160.0, -250.0],
  };

  // Synthetic Volume 3: High-Res Research Volume (768x768, 300 slices, RML lesion)
  const vol3 = {
    matrix_width: 768,
    matrix_height: 768,
    total_slices: 300,
    pixel_spacing_x_mm: 0.50,
    pixel_spacing_y_mm: 0.50,
    slice_thickness_mm: 0.75,
    origin_xyz_mm: [0.0, 0.0, 0.0],
  };

  const noduleA = {
    nodule_id: 'SYNTH-NODULE-A',
    center_zyx: [92, 180, 310], // z=92, y=180, x=310
    diameter_mm: 14.8,
  };

  const noduleB = {
    nodule_id: 'SYNTH-NODULE-B',
    center_zyx: [160, 350, 140], // z=160, y=350, x=140
    diameter_mm: 20.0,
  };

  const noduleC = {
    nodule_id: 'SYNTH-NODULE-C',
    center_zyx: [210, 420, 520], // z=210, y=420, x=520 (on 768x768)
    diameter_mm: 12.0,
  };

  test('Test 1: Correct transformed coordinates at exact center slice', () => {
    const locA = calculateNoduleSliceLocalization(noduleA, 92, vol1, { width: 512, height: 512 });
    assert.equal(locA.isValid, true);
    assert.equal(locA.isIntersecting, true);
    assert.equal(locA.canvasX, 310);
    assert.equal(locA.canvasY, 180);
    assert.ok(locA.canvasRadius > 5);

    // Crosshair centered at (310, 180)
    assert.ok(locA.crosshair.startX < 310);
    assert.ok(locA.crosshair.endX > 310);
    assert.ok(locA.crosshair.startY < 180);
    assert.ok(locA.crosshair.endY > 180);
  });

  test('Test 2: Changing selected nodule changes marker location', () => {
    const locA = calculateNoduleSliceLocalization(noduleA, 92, vol1, { width: 512, height: 512 });
    const locB = calculateNoduleSliceLocalization(noduleB, 160, vol1, { width: 512, height: 512 });

    assert.notEqual(locA.canvasX, locB.canvasX);
    assert.notEqual(locA.canvasY, locB.canvasY);
    assert.equal(locB.canvasX, 140);
    assert.equal(locB.canvasY, 350);
  });

  test('Test 3: Slice visibility and extent updates correctly', () => {
    const sliceExact = calculateNoduleSliceLocalization(noduleA, 92, vol1);
    assert.equal(sliceExact.isIntersecting, true);

    const sliceEdge = calculateNoduleSliceLocalization(noduleA, 96, vol1);
    assert.equal(sliceEdge.isIntersecting, true);
    assert.ok(sliceEdge.canvasRadius < sliceExact.canvasRadius);

    // Slice 120 is far away (> 7.4mm): MUST NOT INTERSECT
    const sliceFar = calculateNoduleSliceLocalization(noduleA, 120, vol1);
    assert.equal(sliceFar.isIntersecting, false);
    assert.equal(sliceFar.canvasRadius, 0);
    assert.ok(sliceFar.statusMessage.includes('not present on axial slice 120'));
  });

  test('Test 4: Multiple nodules displayed independently', () => {
    const studyNodules = [noduleA, noduleB];
    const locsOnSlice92 = studyNodules.map(n => calculateNoduleSliceLocalization(n, 92, vol1));

    assert.equal(locsOnSlice92[0].isIntersecting, true);
    assert.equal(locsOnSlice92[0].canvasX, 310);

    assert.equal(locsOnSlice92[1].isIntersecting, false);

    const locsOnSlice160 = studyNodules.map(n => calculateNoduleSliceLocalization(n, 160, vol1));
    assert.equal(locsOnSlice160[0].isIntersecting, false);
    assert.equal(locsOnSlice160[1].isIntersecting, true);
    assert.equal(locsOnSlice160[1].canvasX, 140);
  });

  test('Test 5: Missing or invalid coordinates never trigger fabricated markers', () => {
    const invalidNodule = { nodule_id: 'INVALID', center_zyx: null, diameter_mm: 10 };
    const loc = calculateNoduleSliceLocalization(invalidNodule, 92, vol1);
    assert.equal(loc.isValid, false);
    assert.equal(loc.isIntersecting, false);
    assert.equal(loc.canvasX, 0);
    assert.equal(loc.canvasY, 0);
    assert.equal(loc.canvasRadius, 0);

    const nanNodule = { nodule_id: 'NAN', center_zyx: [NaN, 100, 200], diameter_mm: 10 };
    const locNaN = calculateNoduleSliceLocalization(nanNodule, 92, vol1);
    assert.equal(locNaN.isValid, false);
    assert.equal(locNaN.isIntersecting, false);
  });

  test('Test 6: Canvas resizing maintains anatomical correspondence', () => {
    const loc512 = calculateNoduleSliceLocalization(noduleA, 92, vol1, { width: 512, height: 512 });
    assert.equal(loc512.canvasX, 310);
    assert.equal(loc512.canvasY, 180);

    const loc256 = calculateNoduleSliceLocalization(noduleA, 92, vol1, { width: 256, height: 256 });
    assert.equal(loc256.canvasX, 155);
    assert.equal(loc256.canvasY, 90);

    const loc1024 = calculateNoduleSliceLocalization(noduleA, 92, vol1, { width: 1024, height: 1024 });
    assert.equal(loc1024.canvasX, 620);
    assert.equal(loc1024.canvasY, 360);

    assert.equal(loc512.canvasX / 512, loc256.canvasX / 256);
    assert.equal(loc512.canvasX / 512, loc1024.canvasX / 1024);
  });

  test('Test 7: Synthetic Volume 3 (768x768) transforms high-res matrix properly', () => {
    const locC = calculateNoduleSliceLocalization(noduleC, 210, vol3, { width: 512, height: 512 });
    assert.equal(locC.isValid, true);
    assert.equal(locC.isIntersecting, true);
    assert.ok(Math.abs(locC.canvasX - (520 * 512 / 768)) < 1e-4);
  });

  test('Test 8: Multiplanar Localization (Coronal and Sagittal views)', () => {
    // Coronal view: slices along Y (noduleA center y=180)
    // In coronal slice 180, noduleA must be intersecting! In-plane: (X=310, Z=92)
    const corExact = calculateMultiplanarLocalization(noduleA, 180, 'coronal', vol1, { width: 512, height: 512 });
    assert.equal(corExact.isValid, true);
    assert.equal(corExact.isIntersecting, true);
    assert.equal(corExact.canvasX, 310);
    // Z coordinate scaled to canvas: 92 * (512 / 196) = 240.326...
    assert.ok(Math.abs(corExact.canvasY - (92 * 512 / 196)) < 1e-3);

    // Coronal slice far away (y=240, > 7.4mm): must NOT intersect
    const corFar = calculateMultiplanarLocalization(noduleA, 240, 'coronal', vol1, { width: 512, height: 512 });
    assert.equal(corFar.isIntersecting, false);

    // Sagittal view: slices along X (noduleA center x=310)
    // In sagittal slice 310, noduleA must be intersecting! In-plane: (Y=180, Z=92)
    const sagExact = calculateMultiplanarLocalization(noduleA, 310, 'sagittal', vol1, { width: 512, height: 512 });
    assert.equal(sagExact.isValid, true);
    assert.equal(sagExact.isIntersecting, true);
    assert.equal(sagExact.canvasX, 180);
    assert.ok(Math.abs(sagExact.canvasY - (92 * 512 / 196)) < 1e-3);
  });

  test('Test 9: Physical Patient Coordinates bidirectional mapping', () => {
    const phys = voxelToPhysicalMm([92, 180, 310], vol1);
    // Origin: [-180, -180, -245]
    // x_mm = -180 + 310 * 0.703 = 37.93 mm
    // y_mm = -180 + 180 * 0.703 = -53.46 mm
    // z_mm = -245 + 92 * 1.25 = -130.0 mm
    assert.ok(Math.abs(phys.x - (-180 + 310 * 0.703)) < 1e-3);
    assert.ok(Math.abs(phys.y - (-180 + 180 * 0.703)) < 1e-3);
    assert.ok(Math.abs(phys.z - (-245 + 92 * 1.25)) < 1e-3);

    const voxBack = physicalMmToVoxel(phys, vol1);
    assert.deepEqual(voxBack, [92, 180, 310]);
  });

  test('Test 10: Viewport Zoom & Pan preserve anatomical target locking', () => {
    // Zoom 2x with pan (+50px, +30px)
    const locZoom = calculateMultiplanarLocalization(
      noduleA, 92, 'axial', vol1,
      { width: 512, height: 512 },
      { zoom: 2.0, panX: 50, panY: 30 }
    );
    // Base: X=310, Y=180 -> With 2x + pan: X = 310 * 2 + 50 = 670, Y = 180 * 2 + 30 = 390
    assert.equal(locZoom.canvasX, 670);
    assert.equal(locZoom.canvasY, 390);
    // Radius scales with zoom
    const locBase = calculateNoduleSliceLocalization(noduleA, 92, vol1, { width: 512, height: 512 });
    assert.ok(Math.abs(locZoom.canvasRadius - locBase.canvasRadius * 2.0) < 1e-3);
  });
});

describe('Phase 4: Workstation Dynamic Coordinates & Anatomical Lobe Derivation', () => {

  test('Test 11: Workstation Canvas Canonical Dimensions (540x460)', () => {
    assert.equal(WORKSTATION_VIEWPORT.width, 540);
    assert.equal(WORKSTATION_VIEWPORT.height, 460);
  });

  test('Test 12: Workstation Relative to Pixel Coordinates mapping consistency', () => {
    // Relative coordinates [cxRel = 0.3515, cyRel = 0.3326] (CASE-DEMO-LIDC-0087)
    const { pixelX, pixelY } = relativeToWorkstationPixel(180 / 512.0, 170 / 512.0);
    assert.equal(pixelX, Math.round((180 / 512.0) * 540));
    assert.equal(pixelY, Math.round((170 / 512.0) * 460));
    assert.equal(pixelX, 190);
    assert.equal(pixelY, 153);
  });

  test('Test 13: Volumetric Lobe Derivation matches radiological axial conventions', () => {
    // Radiological Axial: x < 256 is Patient Right, x >= 256 is Patient Left
    // 1. Superior Right -> RUL
    const resRUL = deriveAnatomicalLobeFromZyx([70, 170, 180], 196);
    assert.equal(resRUL.lobe, 'Right Upper Lobe (RUL)');
    assert.equal(resRUL.confidence, 'CONFIRMED');

    // 2. Middle Right -> RML
    const resRML = deriveAnatomicalLobeFromZyx([110, 240, 160], 196);
    assert.equal(resRML.lobe, 'Right Middle Lobe (RML)');
    assert.equal(resRML.confidence, 'CONFIRMED');

    // 3. Inferior Right -> RLL
    const resRLL = deriveAnatomicalLobeFromZyx([165, 360, 175], 196);
    assert.equal(resRLL.lobe, 'Right Lower Lobe (RLL)');
    assert.equal(resRLL.confidence, 'CONFIRMED');

    // 4. Superior Left -> LUL
    const resLUL = deriveAnatomicalLobeFromZyx([75, 200, 320], 196);
    assert.equal(resLUL.lobe, 'Left Upper Lobe (LUL)');
    assert.equal(resLUL.confidence, 'CONFIRMED');

    // 5. Inferior Left -> LLL
    const resLLL = deriveAnatomicalLobeFromZyx([150, 330, 350], 196);
    assert.equal(resLLL.lobe, 'Left Lower Lobe (LLL)');
    assert.equal(resLLL.confidence, 'CONFIRMED');
  });

  test('Test 14: Non-finite, missing, or 2D coordinates return honest unavailable state', () => {
    assert.equal(deriveAnatomicalLobeFromZyx(null).lobe, 'Lobe localization unavailable');
    assert.equal(deriveAnatomicalLobeFromZyx(undefined).lobe, 'Lobe localization unavailable');
    assert.equal(deriveAnatomicalLobeFromZyx([NaN, 180, 200]).lobe, 'Lobe localization unavailable');
    assert.equal(deriveAnatomicalLobeFromZyx([92, Infinity, 200]).lobe, 'Lobe localization unavailable');
    // 2D slice only (totalSlices <= 1) honestly reports unavailable without guessing 3D lobes
    const res2D = deriveAnatomicalLobeFromZyx([0, 240, 160], 1);
    assert.equal(res2D.lobe, 'Lobe localization unavailable (2D slice only; volumetric series required)');
    assert.equal(res2D.confidence, 'UNAVAILABLE');
  });

  test('Test 15: Multi-nodule case isolation and independent coordinates', () => {
    // Study CASE-DEMO-LIDC-0124 has 2 distinct nodules
    const nodule1 = { nodule_id: 'NODULE-01', center_zyx: [135, 240, 160], diameter_mm: 12.4 };
    const nodule2 = { nodule_id: 'NODULE-02', center_zyx: [65, 340, 380], diameter_mm: 6.8 };

    const lobe1 = deriveAnatomicalLobeFromZyx(nodule1.center_zyx, 196);
    const lobe2 = deriveAnatomicalLobeFromZyx(nodule2.center_zyx, 196);

    const pix1 = relativeToWorkstationPixel(nodule1.center_zyx[2] / 512.0, nodule1.center_zyx[1] / 512.0);
    const pix2 = relativeToWorkstationPixel(nodule2.center_zyx[2] / 512.0, nodule2.center_zyx[1] / 512.0);

    // Completely distinct positions and lobes
    assert.notEqual(pix1.pixelX, pix2.pixelX);
    assert.notEqual(pix1.pixelY, pix2.pixelY);
    assert.notEqual(lobe1.lobe, lobe2.lobe);

    assert.equal(lobe1.lobe, 'Right Middle Lobe (RML)');
    assert.equal(lobe2.lobe, 'Left Lower Lobe (LLL)');

    // Apex lesion at z=20 on patient right correctly assigns RUL, preventing fabricated RML
    const resApex = deriveAnatomicalLobeFromZyx([20, 240, 160], 196);
    assert.equal(resApex.lobe, 'Right Upper Lobe (RUL)');
  });
});

describe('Phase 5: Deployment Configuration & Backend URL Resolution', () => {
  function resolveApiBase(storedUrl, envUrl) {
    if (storedUrl && storedUrl.trim()) {
      const clean = storedUrl.trim().replace(/\/+$/, '');
      return clean.endsWith('/api/v2') ? clean : `${clean}/api/v2`;
    }
    if (envUrl && envUrl.trim()) {
      const clean = envUrl.trim().replace(/\/+$/, '');
      return clean.endsWith('/api/v2') ? clean : `${clean}/api/v2`;
    }
    return '/api/v2';
  }

  test('Test 16: LocalStorage overrides environment variable and default', () => {
    const base = resolveApiBase('https://custom-tunnel.trycloudflare.com', 'https://env.vercel.app');
    assert.equal(base, 'https://custom-tunnel.trycloudflare.com/api/v2');
  });

  test('Test 17: Preserves existing /api/v2 suffix if already provided', () => {
    const base = resolveApiBase('https://custom-tunnel.trycloudflare.com/api/v2', null);
    assert.equal(base, 'https://custom-tunnel.trycloudflare.com/api/v2');
  });

  test('Test 18: Falls back to VITE_API_BASE_URL when localStorage is empty', () => {
    const base = resolveApiBase('', 'https://deployed-api.example.com');
    assert.equal(base, 'https://deployed-api.example.com/api/v2');
  });

  test('Test 19: Falls back to relative /api/v2 when both localStorage and env are empty', () => {
    const base = resolveApiBase('', '');
    assert.equal(base, '/api/v2');
  });
});

describe('Phase 6: Protected Slice Loading with X-API-Key & Blob URLs', () => {
  test('Test 20: fetchProtectedSliceBlobUrl sends X-API-Key, creates blob URL, revokes on cleanup, and handles 401', async () => {
    const store = { api_access_token: 'test-slice-key' };
    globalThis.localStorage = {
      getItem: (k) => store[k] ?? null,
      setItem: (k, v) => { store[k] = String(v); },
      removeItem: (k) => { delete store[k]; },
    };

    const origCreate = URL.createObjectURL;
    const origRevoke = URL.revokeObjectURL;
    const created = [];
    const revoked = [];
    URL.createObjectURL = (blob) => {
      const u = `blob:mock-${created.length}`;
      created.push({ u, blob });
      return u;
    };
    URL.revokeObjectURL = (u) => {
      revoked.push(u);
    };

    try {
      const { fetchProtectedSliceBlobUrl } = await import('../services/api.ts');

      let capturedHeaders = null;
      const mockFetchOk = async (_url, init) => {
        capturedHeaders = init?.headers;
        return {
          status: 200,
          ok: true,
          blob: async () => new Blob(['png-bytes'], { type: 'image/png' }),
        };
      };

      const okRes = await fetchProtectedSliceBlobUrl('/api/v2/study/S1/slice/0/render', mockFetchOk);
      assert.equal(okRes.status, 200);
      assert.equal(okRes.authRequired, false);
      assert.equal(capturedHeaders['X-API-Key'], 'test-slice-key');
      assert.equal(okRes.objectUrl, 'blob:mock-0');

      URL.revokeObjectURL(okRes.objectUrl);
      assert.deepEqual(revoked, ['blob:mock-0']);

      const mockFetch401 = async () => ({ status: 401, ok: false });
      const unauthRes = await fetchProtectedSliceBlobUrl('/api/v2/study/S1/slice/0/render', mockFetch401);
      assert.equal(unauthRes.status, 401);
      assert.equal(unauthRes.authRequired, true);
      assert.equal(unauthRes.objectUrl, null);
    } finally {
      URL.createObjectURL = origCreate;
      URL.revokeObjectURL = origRevoke;
      delete globalThis.localStorage;
    }
  });
});

describe('Phase 7: Backend HTML 200 Fallback Rejection & Root ErrorBoundary', () => {
  test('Test 21: checkBackendHealth and fetchCasesList report Unreachable on mocked HTML 200 responses', async () => {
    const { checkBackendHealth, fetchCasesList } = await import('../services/api.ts');

    const htmlResponse = async () => ({
      ok: true,
      status: 200,
      headers: new Headers({ 'content-type': 'text/html; charset=utf-8' }),
      text: async () => '<!doctype html><html><body><div id="root"></div></body></html>',
      json: async () => {
        throw new SyntaxError("Unexpected token '<'");
      },
    });

    const healthHtml = await checkBackendHealth(htmlResponse);
    assert.equal(healthHtml.ready, false);
    assert.equal(healthHtml.statusText, 'Unreachable');

    const casesHtml = await fetchCasesList(htmlResponse);
    assert.equal(casesHtml.ok, false);
    assert.equal(casesHtml.statusText, 'Unreachable');
    assert.deepEqual(casesHtml.cases, []);

    const missingStatusJson = async () => ({
      ok: true,
      status: 200,
      headers: new Headers({ 'content-type': 'application/json' }),
      text: async () => JSON.stringify({ version: '2.0.0' }),
    });
    const healthMissingStatus = await checkBackendHealth(missingStatusJson);
    assert.equal(healthMissingStatus.ready, false);
    assert.equal(healthMissingStatus.statusText, 'Unreachable');

    const validHealthJson = async () => ({
      ok: true,
      status: 200,
      headers: new Headers({ 'content-type': 'application/json' }),
      text: async () => JSON.stringify({ status: 'ok', version: '2.0.0' }),
    });
    const healthOk = await checkBackendHealth(validHealthJson);
    assert.equal(healthOk.ready, true);
    assert.equal(healthOk.statusText, 'Connected');

    const validCasesJson = async () => ({
      ok: true,
      status: 200,
      headers: new Headers({ 'content-type': 'application/json' }),
      text: async () => JSON.stringify({ cases: [{ study_id: 'STUDY-001' }] }),
    });
    const casesOk = await fetchCasesList(validCasesJson);
    assert.equal(casesOk.ok, true);
    assert.equal(casesOk.cases.length, 1);
    assert.equal(casesOk.cases[0].study_id, 'STUDY-001');
  });

  test('Test 22: RootErrorBoundary renders "Something went wrong", error message, and Reload button', async () => {
    const React = (await import('react')).default;
    const { renderToStaticMarkup } = await import('react-dom/server');
    const { RootErrorBoundary } = await import('../components/ErrorBoundary.tsx');

    const derived = RootErrorBoundary.getDerivedStateFromError(new Error('Simulated workstation crash'));
    assert.equal(derived.hasError, true);
    assert.equal(derived.error?.message, 'Simulated workstation crash');

    const boundary = new RootErrorBoundary({ children: null });
    boundary.state = derived;
    const html = renderToStaticMarkup(boundary.render());

    assert.match(html, /Something went wrong/);
    assert.match(html, /Simulated workstation crash/);
    assert.match(html, />Reload<\/button>/);

    const healthyHtml = renderToStaticMarkup(
      React.createElement(RootErrorBoundary, null, React.createElement('span', null, 'Healthy App')),
    );
    assert.match(healthyHtml, /Healthy App/);
  });
});

describe('Phase 8: Rounded Dark Workstation Phase 1 Tokens, Notched Cards & Shell Logic', () => {
  test('Test 23: NotchedCard generates SVG notch path and probability bands with >=4.5:1 contrast foreground', async () => {
    const React = (await import('react')).default;
    const { renderToStaticMarkup } = await import('react-dom/server');
    const {
      NotchedCard,
      WorkstationStateBlock,
      buildNotchedCardPath,
      getProbabilityBand,
    } = await import('../components/ui/NotchedCard.tsx');

    const testThr = 0.6;
    const path = buildNotchedCardPath(320, 140, 24, 52, 14);
    assert.ok(path.startsWith('M 24 0'));
    assert.ok(path.endsWith('Z'));
    assert.match(path, /Q 320 0 320 24/);

    const high = getProbabilityBand(0.75, testThr);
    assert.equal(high.band, 'at_or_above');
    assert.equal(high.bg, '#ff5a2a');
    assert.equal(high.fg, '#0b0c0e');
    assert.equal(high.label, 'At/above threshold');

    const mid = getProbabilityBand(0.45, testThr);
    assert.equal(mid.band, 'just_below');
    assert.equal(mid.bg, '#8b7bff');
    assert.equal(mid.fg, '#0b0c0e');

    const low = getProbabilityBand(0.15, testThr);
    assert.equal(low.band, 'lower');
    assert.equal(low.bg, '#36cfc9');
    assert.equal(low.fg, '#0b0c0e');

    const none = getProbabilityBand(null, testThr);
    assert.equal(none.band, 'unassessed');
    assert.equal(none.fg, '#ffffff');

    const noThr = getProbabilityBand(0.75, null);
    assert.equal(noThr.band, 'unassessed');
    assert.equal(noThr.rangeLabel, 'N/A');

    const cardHtml = renderToStaticMarkup(
      React.createElement(
        NotchedCard,
        { fill: high.bg, textColor: high.fg, actionAriaLabel: 'Jump to finding' },
        React.createElement('span', null, high.label),
      ),
    );
    assert.match(cardHtml, /ws-notch-card/);
    assert.match(cardHtml, /At\/above threshold/);
    assert.match(cardHtml, /Jump to finding/);

    const errHtml = renderToStaticMarkup(
      React.createElement(WorkstationStateBlock, { variant: 'error', message: 'Offline', detail: 'HTTP 502' }),
    );
    assert.match(errHtml, /ws-state--error/);
    assert.match(errHtml, /Offline/);
  });

  test('Test 24: NavPillBar & ScanSelectorStrip render logo-less brand, nav pills, split badges, and intake triggers', async () => {
    const React = (await import('react')).default;
    const { renderToStaticMarkup } = await import('react-dom/server');
    const { NavPillBar } = await import('../components/NavPillBar.tsx');
    const { ScanSelectorStrip, getSplitBadgeStyle } = await import('../components/ScanSelectorStrip.tsx');

    assert.equal(getSplitBadgeStyle('test').label, 'TEST');
    assert.equal(getSplitBadgeStyle('validation').label, 'VAL');
    assert.equal(getSplitBadgeStyle('train').label, 'TRAIN');

    const navHtml = renderToStaticMarkup(
      React.createElement(NavPillBar, {
        activeSection: 'workstation',
        onSelectSection: () => {},
        backendReady: true,
        backendStatusText: 'Connected',
        activeEndpointDisplay: '/api/v2',
        showHelp: false,
        onToggleHelp: () => {},
        showNotifications: false,
        onToggleNotifications: () => {},
        showBackendSettings: false,
        onToggleBackendSettings: () => {},
        customUrlInput: '',
        onChangeCustomUrl: () => {},
        apiKeyInput: '',
        onChangeApiKey: () => {},
        onSaveSettings: () => {},
        onResetSettings: () => {},
      }),
    );
    assert.match(navHtml, /Lung Nodule AI Research/);
    assert.match(navHtml, /Workstation/);
    assert.match(navHtml, /Library/);
    assert.match(navHtml, /Benchmark/);
    assert.match(navHtml, /Reports/);
    assert.match(navHtml, /Settings/);

    const stripHtml = renderToStaticMarkup(
      React.createElement(ScanSelectorStrip, {
        scans: [{ filename: 'scan_01.mhd', studyId: 'SCAN-01', split: 'test' }],
        selectedIndex: 0,
        onSelectIndex: () => {},
        onUploadFile: () => {},
        onLoadExampleScan: () => {},
        onLoadDemoCases: () => {},
      }),
    );
    assert.match(stripHtml, /Review the/);
    assert.match(stripHtml, /Lung CT findings/);
    assert.match(stripHtml, /TEST/);
    assert.match(stripHtml, /Upload/);
    assert.match(stripHtml, /Load example scan/);
  });

  test('Test 25: WorkstationTabs and 3-column shell cards render honest states, schematic label, and algorithmic lung mask label', async () => {
    const React = (await import('react')).default;
    const { renderToStaticMarkup } = await import('react-dom/server');
    const { WorkstationTabs } = await import('../components/WorkstationTabs.tsx');
    const { ResultsAndFindingsColumn } = await import('../components/ResultsAndFindingsColumn.tsx');
    const { ViewerAndSchematicColumn } = await import('../components/ViewerAndSchematicColumn.tsx');
    const { MetricsAndFindingsColumn } = await import('../components/MetricsAndFindingsColumn.tsx');

    const tabsHtml = renderToStaticMarkup(
      React.createElement(WorkstationTabs, {
        plane: 'Axial',
        onChangePlane: () => {},
        overlay: 'Segmentation',
        onChangeOverlay: () => {},
        opacity: 65,
        onChangeOpacity: () => {},
        contentTab: 'All',
        onChangeContentTab: () => {},
      }),
    );
    assert.match(tabsHtml, /Axial/);
    assert.match(tabsHtml, /Coronal/);
    assert.match(tabsHtml, /Sagittal/);
    assert.match(tabsHtml, /Segmentation/);
    assert.match(tabsHtml, /Attention/);
    assert.match(tabsHtml, /Grad-CAM/);
    assert.match(tabsHtml, /Saliency/);
    assert.match(tabsHtml, /Findings/);
    assert.match(tabsHtml, /Evidence/);
    assert.match(tabsHtml, /Audit/);

    const leftHtml = renderToStaticMarkup(
      React.createElement(ResultsAndFindingsColumn, {
        studyId: '',
        backendReady: true,
        plane: 'Axial',
        lesionMode: 'lesion',
        onToggleLesionMode: () => {},
        operatingThreshold: 0.6,
        findings: [],
        selectedNoduleId: '',
        onSelectFinding: () => {},
      }),
    );
    assert.match(leftHtml, /Results Summary/);
    assert.match(leftHtml, /0\.6000/);
    assert.match(leftHtml, /Findings Table/);

    const centerHtml = renderToStaticMarkup(
      React.createElement(ViewerAndSchematicColumn, {
        studyId: '',
        backendReady: true,
        backendStatusText: 'Connected',
        activeEndpointDisplay: '/api/v2',
        plane: 'Axial',
        overlay: 'Attention',
        opacity: 65,
        lesionMode: 'lesion',
        sliceIdx: 0,
        onChangeSliceIdx: () => {},
        findings: [],
        selectedNoduleId: '',
        onJumpToFinding: () => {},
        dicomTags: null,
        volumeShape: [184, 512, 512],
        spacingZyx: null,
        operatingThreshold: 0.6,
        onOpenFullViewer: () => {},
      }),
    );
    assert.match(centerHtml, /Volumetric CT Viewport/);
    assert.match(centerHtml, /Attention: not trained/);
    assert.match(centerHtml, /schematic/);

    const rightHtml = renderToStaticMarkup(
      React.createElement(MetricsAndFindingsColumn, {
        backendReady: true,
        studyId: '',
        latencyMs: null,
        findings: [],
        selectedNoduleId: '',
        operatingThreshold: 0.6,
        onJumpToFinding: () => {},
        histograms: null,
      }),
    );
    assert.match(rightHtml, /Candidates/);
    assert.match(rightHtml, /Uncertainty/);
    assert.match(rightHtml, /algorithmic lung mask/);
  });

  test('Test 26: API telemetry records X-Request-ID and X-Process-Time-Ms headers', async () => {
    const { recordApiTelemetry, getLastApiTelemetry } = await import('../services/api.ts');
    const fakeRes = new Response('{}', {
      status: 200,
      headers: {
        'X-Request-ID': 'req-abc-123',
        'X-Process-Time-Ms': '42.6',
      },
    });
    recordApiTelemetry(fakeRes, 15);
    const snap = getLastApiTelemetry();
    assert.equal(snap.requestId, 'req-abc-123');
    assert.equal(snap.latencyMs, 43);
  });
});

describe('Phase 9: Workstation Phase 2 Data Helpers, Bands, Locator & Physical Measure', () => {
  test('Test 27: Probability bands enforce [0.5*thr, thr) constant boundaries and text labels', async () => {
    const {
      JUST_BELOW_LOWER_RATIO,
      getProbabilityBand,
    } = await import('../components/ui/NotchedCard.tsx');

    assert.equal(JUST_BELOW_LOWER_RATIO, 0.5);
    const thr = 0.6;
    const lower = thr * JUST_BELOW_LOWER_RATIO;

    assert.equal(getProbabilityBand(thr, thr).band, 'at_or_above');
    assert.equal(getProbabilityBand(thr - 0.0001, thr).band, 'just_below');
    assert.equal(getProbabilityBand(lower, thr).band, 'just_below');
    assert.equal(getProbabilityBand(lower - 0.001, thr).band, 'lower');
  });

  test('Test 28: Three-plane finding jump, schematic lobe unavailable guard, and measure in mm', async () => {
    const {
      getFindingSlicesAllPlanes,
      computeSchematicPin,
      computePhysicalDistanceMm,
      mapOverlayTabToApi,
    } = await import('./workstationHelpers.ts');

    const slices = getFindingSlicesAllPlanes([92.4, 170.2, 180.8]);
    assert.deepEqual(slices, { Axial: 92, Coronal: 170, Sagittal: 181 });

    const validPin = computeSchematicPin('NODULE-01', 'Right Upper Lobe (RUL)', [92, 170, 180], [184, 512, 512]);
    assert.equal(validPin.pinPlaced, true);
    assert.equal(validPin.lobeLabel, 'Right Upper Lobe (RUL)');
    assert.ok(validPin.xSvg >= 36 && validPin.xSvg <= 72);

    const missingLobePin = computeSchematicPin('NODULE-02', '', [92, 170, 180], [184, 512, 512]);
    assert.equal(missingLobePin.pinPlaced, false);
    assert.equal(missingLobePin.lobeLabel, 'lobe unavailable');

    const unknownLobePin = computeSchematicPin('NODULE-03', 'Unknown', [92, 170, 180], [184, 512, 512]);
    assert.equal(unknownLobePin.pinPlaced, false);
    assert.equal(unknownLobePin.lobeLabel, 'lobe unavailable');

    // Spacing [1.25, 0.5, 0.5] mm over [100, 200, 200]: axial span = 100mm x 100mm -> 0.1 delta = 10.0 mm
    const distMm = computePhysicalDistanceMm(
      { u: 0.2, v: 0.5 },
      { u: 0.3, v: 0.5 },
      'Axial',
      [1.25, 0.5, 0.5],
      [100, 200, 200],
    );
    assert.equal(distMm, 10.0);

    assert.equal(mapOverlayTabToApi('Segmentation'), 'SEGMENTATION');
    assert.equal(mapOverlayTabToApi('Attention'), 'ATTENTION');
    assert.equal(mapOverlayTabToApi('Grad-CAM'), 'GRAD-CAM');
    assert.equal(mapOverlayTabToApi('Saliency'), 'SALIENCY');
  });

  test('Test 29: Rendered Findings & Finding Cards display real MC samples and Lesion/Original toggle', async () => {
    const React = (await import('react')).default;
    const { renderToStaticMarkup } = await import('react-dom/server');
    const { MetricsAndFindingsColumn } = await import('../components/MetricsAndFindingsColumn.tsx');

    const finding = {
      nodule_id: 'NODULE-01',
      center_zyx: [92, 170, 180],
      diameter_mm: 14.8,
      volume_mm3: 1696.5,
      lobe: 'Right Upper Lobe (RUL)',
      calibrated_probability: 0.72,
      mc_probabilities: [0.71, 0.73, 0.72],
      mc_std: 0.0082,
    };

    const htmlWithMc = renderToStaticMarkup(
      React.createElement(MetricsAndFindingsColumn, {
        backendReady: true,
        studyId: 'CASE-01',
        latencyMs: 18,
        findings: [finding],
        selectedNoduleId: 'NODULE-01',
        operatingThreshold: 0.6,
        onJumpToFinding: () => {},
        histograms: {
          status: 'UNAVAILABLE',
          study_id: 'CASE-01',
          label: 'algorithmic lung mask',
          reason: 'No lung mask is available for this study.',
          hu_range: [-1200, 200],
          bin_width: 50,
          convention: 'DICOM',
        },
      }),
    );
    assert.match(htmlWithMc, /MC-dropout \(3 samples\)/);
    assert.match(htmlWithMc, /At\/above threshold/);
    assert.match(htmlWithMc, /Orange &gt;= 0\.6000/);
    assert.match(htmlWithMc, /Purple \[0\.3000, 0\.6000\)/);
    assert.match(htmlWithMc, /Teal &lt; 0\.3000/);
    assert.match(htmlWithMc, /UNAVAILABLE/);
  });

  test('Test 30: Keyboard shortcuts resolve J/K/A/R/1/2/3 cleanly, ignore inputs, and Help renders shortcut list', async () => {
    const React = (await import('react')).default;
    const { renderToStaticMarkup } = await import('react-dom/server');
    const { resolveWorkstationShortcut } = await import('./workstationHelpers.ts');
    const { NavPillBar } = await import('../components/NavPillBar.tsx');

    assert.equal(resolveWorkstationShortcut('j', 'DIV', false), 'next_finding');
    assert.equal(resolveWorkstationShortcut('K', 'BODY', false), 'prev_finding');
    assert.equal(resolveWorkstationShortcut('a', 'BUTTON', false), 'accept_finding');
    assert.equal(resolveWorkstationShortcut('r', 'DIV', false), 'reject_finding');
    assert.equal(resolveWorkstationShortcut('1', 'DIV', false), 'plane_axial');
    assert.equal(resolveWorkstationShortcut('2', 'DIV', false), 'plane_coronal');
    assert.equal(resolveWorkstationShortcut('3', 'DIV', false), 'plane_sagittal');

    // Ignored inside inputs/textareas/selects/contentEditable
    assert.equal(resolveWorkstationShortcut('j', 'INPUT', false), null);
    assert.equal(resolveWorkstationShortcut('a', 'TEXTAREA', false), null);
    assert.equal(resolveWorkstationShortcut('1', 'SELECT', false), null);
    assert.equal(resolveWorkstationShortcut('r', 'DIV', true), null);

    const helpHtml = renderToStaticMarkup(
      React.createElement(NavPillBar, {
        activeSection: 'workstation',
        onSelectSection: () => {},
        backendReady: true,
        backendStatusText: 'Connected',
        activeEndpointDisplay: '/api/v2',
        showHelp: true,
        onToggleHelp: () => {},
        showNotifications: false,
        onToggleNotifications: () => {},
        showBackendSettings: false,
        onToggleBackendSettings: () => {},
        customUrlInput: '',
        onChangeCustomUrl: () => {},
        apiKeyInput: '',
        onChangeApiKey: () => {},
        onSaveSettings: () => {},
        onResetSettings: () => {},
      }),
    );
    assert.match(helpHtml, /Keyboard Shortcuts/);
    assert.match(helpHtml, /J \/ K/);
    assert.match(helpHtml, /A \/ R/);
    assert.match(helpHtml, /1 \/ 2 \/ 3/);
  });

  test('Test 31: DICOM spacing N/A without study, Study N/A, un-truncated label, and URL /v1/api/v2 & port 31415 guard', async () => {
    const React = (await import('react')).default;
    const { renderToStaticMarkup } = await import('react-dom/server');
    const { ResultsAndFindingsColumn } = await import('../components/ResultsAndFindingsColumn.tsx');
    const { ViewerAndSchematicColumn } = await import('../components/ViewerAndSchematicColumn.tsx');
    const { normalizeBackendUrl } = await import('../services/api.ts');

    const viewerNoStudy = renderToStaticMarkup(
      React.createElement(ViewerAndSchematicColumn, {
        studyId: '',
        backendReady: true,
        backendStatusText: 'Connected',
        activeEndpointDisplay: '/api/v2',
        plane: 'Axial',
        overlay: 'Segmentation',
        opacity: 65,
        lesionMode: 'lesion',
        sliceIdx: 0,
        onChangeSliceIdx: () => {},
        findings: [],
        selectedNoduleId: '',
        onJumpToFinding: () => {},
        dicomTags: null,
        volumeShape: [184, 512, 512],
        spacingZyx: null,
        operatingThreshold: null,
        onOpenFullViewer: () => {},
      }),
    );
    assert.match(viewerNoStudy, /SPACING: N\/A/);
    assert.match(viewerNoStudy, /MODALITY: N\/A/);
    assert.doesNotMatch(viewerNoStudy, /0\.70x0\.70/);

    const resultsNoStudy = renderToStaticMarkup(
      React.createElement(ResultsAndFindingsColumn, {
        studyId: '',
        backendReady: true,
        plane: 'Axial',
        lesionMode: 'lesion',
        onToggleLesionMode: () => {},
        operatingThreshold: null,
        findings: [],
        selectedNoduleId: '',
        onSelectFinding: () => {},
      }),
    );
    assert.match(resultsNoStudy, /Top calibrated probability/);
    assert.match(resultsNoStudy, />Detector<\/div><div[^>]*>N\/A</);
    assert.match(resultsNoStudy, />Operating point<\/div><div[^>]*>N\/A</);
    assert.doesNotMatch(resultsNoStudy, />Study<\/div><div[^>]*>None</);

    // Backend URL normalization strips any non-origin path and rejects port 31415
    assert.equal(normalizeBackendUrl('https://api.example.com/v1'), 'https://api.example.com/api/v2');
    assert.equal(normalizeBackendUrl('https://api.example.com/v1/api/v2'), 'https://api.example.com/api/v2');
    assert.equal(normalizeBackendUrl('https://api.example.com/api/v1'), 'https://api.example.com/api/v2');
    assert.equal(normalizeBackendUrl('https://api.example.com/custom/path'), 'https://api.example.com/api/v2');
    assert.equal(normalizeBackendUrl('http://localhost:31415'), '/api/v2');
    assert.equal(normalizeBackendUrl('http://127.0.0.1:31415/api/v2'), '/api/v2');
    assert.equal(normalizeBackendUrl('https://custom.trycloudflare.com'), 'https://custom.trycloudflare.com/api/v2');
  });
});

describe('Phase 10: Threshold Guard, HTTPS URL Validation & Offline Demo Bundle', () => {
  test('Test 32: No numeric literal operating threshold appears in frontend/src', async () => {
    const fs = await import('node:fs');
    const path = await import('node:path');
    const srcRoot = path.resolve(process.cwd(), 'src');

    const walk = (dir) => {
      const entries = fs.readdirSync(dir, { withFileTypes: true });
      const files = [];
      for (const e of entries) {
        const full = path.join(dir, e.name);
        if (e.isDirectory()) {
          files.push(...walk(full));
        } else if (/\.(ts|tsx|js|jsx|mjs)$/.test(e.name) && !e.name.endsWith('.test.mjs')) {
          files.push(full);
        }
      }
      return files;
    };

    const forbidden = ['0.5872', '0.5771', '0.2936', 'FROZEN_OPERATING_THRESHOLD'];
    const hits = [];
    for (const file of walk(srcRoot)) {
      const content = fs.readFileSync(file, 'utf8');
      for (const token of forbidden) {
        if (content.includes(token)) {
          hits.push(`${path.relative(srcRoot, file)} contains "${token}"`);
        }
      }
    }
    assert.deepEqual(hits, [], `Hardcoded operating threshold found in frontend/src: ${hits.join(', ')}`);
  });

  test('Test 33: validateBackendUrl rejects non-HTTPS on HTTPS pages unless localhost', async () => {
    const { validateBackendUrl } = await import('../services/api.ts');

    const blocked = validateBackendUrl('http://remote-gpu.example.com:8000/v1', 'https:');
    assert.equal(blocked.valid, false);
    assert.match(blocked.error || '', /tunnel/i);
    assert.match(blocked.error || '', /Local Network Access/);

    const localhostOk = validateBackendUrl('http://localhost:8000/v1', 'https:');
    assert.equal(localhostOk.valid, true);
    assert.equal(localhostOk.normalized, 'http://localhost:8000/api/v2');

    const httpsOk = validateBackendUrl('https://tunnel.trycloudflare.com/v1', 'https:');
    assert.equal(httpsOk.valid, true);
    assert.equal(httpsOk.normalized, 'https://tunnel.trycloudflare.com/api/v2');
  });

  test('Test 34: Offline demo bundle sizes and StaticSliceSource slice extraction', async () => {
    const fs = await import('node:fs');
    const path = await import('node:path');
    const { extractPreviewSliceRGBA } = await import('./coordinateTransforms.ts');
    const demoDir = path.resolve(process.cwd(), 'public', 'demo');
    assert.equal(fs.existsSync(path.join(demoDir, 'cases.json')), true);

    const walk = (dir) => {
      const out = [];
      for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
        const full = path.join(dir, e.name);
        if (e.isDirectory()) out.push(...walk(full));
        else out.push(full);
      }
      return out;
    };
    const MAX_WORKERS_BYTES = 25 * 1024 * 1024;
    const MAX_CASE_BYTES = 4 * 1024 * 1024;
    for (const f of walk(demoDir)) {
      const sz = fs.statSync(f).size;
      assert.ok(sz < MAX_WORKERS_BYTES, `${f} exceeds 25 MiB Workers limit (${sz})`);
      if (f.endsWith('volume.bin.gz')) {
        assert.ok(sz <= MAX_CASE_BYTES, `${f} exceeds 4 MB case limit (${sz})`);
      }
    }

    const bytes = new Uint8Array(2 * 3 * 4);
    bytes.fill(128);
    const ax = extractPreviewSliceRGBA(bytes, [2, 3, 4], 'axial', 1);
    assert.equal(ax.width, 4);
    assert.equal(ax.height, 3);
    assert.equal(ax.rgba[0], 128);
    const cor = extractPreviewSliceRGBA(bytes, [2, 3, 4], 'coronal', 1);
    assert.equal(cor.width, 4);
    assert.equal(cor.height, 2);
    const sag = extractPreviewSliceRGBA(bytes, [2, 3, 4], 'sagittal', 1);
    assert.equal(sag.width, 3);
    assert.equal(sag.height, 2);
  });
});
