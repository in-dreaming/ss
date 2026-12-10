import { mkdir, readFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import path from 'node:path';
import sharp from 'sharp';
import { ROOT, writeJson } from '../cook/util.mjs';
import { openRuntime, captureCanvas, diff } from './feature-probe.mjs';
import {
  computeLinearSmape,
  computeSsim,
  tonemapLinearRgbaToRgb,
} from '../../src/benchmark/metrics.ts';

/**
 * Chapter 11 Full Real-GPU Verification Harness (`docs/todo_features2.md` §11.1 – §11.4).
 *
 * Verifies on real Chrome/WebGPU with signed linear HDR readbacks, raw-canvas
 * per-pixel A/B diffs, zero-cost RenderGraph pruning, hardware GPU timestamps,
 * and Blender 5.2.3 Cycles-OptiX 4096-SPP references:
 *   - §11.1 Stochastic GGX VNDF SSSR (`P08_Specular` 2-MRT + 5-level separable Gaussian
 *           `ReflectionSourceHDR` cone pyramid + 3×3 BRDF-weighted neighbor ray reuse +
 *           `ablation_deterministic_ssr` split-screen + `t01_mirror_sphere` Cycles SMAPE/SSIM)
 *   - §11.2 Bend Studio Wave-Based Screen-Space Shadows (`P04m_BendSSS` 1D shared-memory
 *           scanline Compute + zero-cost pruning when `contact`/`off` + mid/far thin-pillar
 *           occlusion beyond legacy 0.6 m contact shadows on `t05_lighting_lab` Zone 4)
 *   - §11.3 Screen-Space ReSTIR GI (`transport.backend = 'ss_restir'`, `P07j`→`P07k`→`P07l`
 *           Hi-Z candidate + temporal resampling + 4-neighbor spatial Solid-Angle Jacobian +
 *           Pairwise MIS + Hi-Z visibility reconnect + 3-way fair comparison against
 *           `ssilvb` and `radiance_cascades` on Cycles 4096-SPP `t01_color_bounce_box`)
 *   - §11.4 Radiance Cascades Bilinear Fix (cross-thin-wall leak elimination), sub-probe
 *           camera-motion anchor stability (anti-flicker), and RCPG coarse-RC importance
 *           guiding (`transport.rcGuiding`) for `ss_restir`.
 *
 * Usage: `pnpm verify:chapter11`
 */

const OUT_DIR = path.join(ROOT, 'reports', 'v2');
const CAPTURES_DIR = path.join(OUT_DIR, 'captures');
const OUT_FILE = 'reports/v2/chapter11-verification.json';
const REF_DIR = path.join(ROOT, 'reports', 'reference');

const checks = [];
const check = (name, ok, detail = '') => {
  const pass = ok === true;
  checks.push({ name, ok: pass, detail });
  console.log(`${pass ? 'PASS' : 'FAIL'} | ${name}${detail ? ` — ${detail}` : ''}`);
};

const r4 = (v) => Number((Number.isFinite(v) ? v : 0).toFixed(4));
const r6 = (v) => Number((Number.isFinite(v) ? v : 0).toFixed(6));

function resampleRgbaFloat32(src, sw, sh, dw, dh) {
  if (sw === dw && sh === dh) return src;
  const out = new Float32Array(dw * dh * 4);
  for (let y = 0; y < dh; y += 1) {
    const sy = ((y + 0.5) * sh) / dh - 0.5;
    const y0 = Math.max(0, Math.min(sh - 1, Math.floor(sy)));
    const y1 = Math.max(0, Math.min(sh - 1, y0 + 1));
    const fy = Math.max(0, Math.min(1, sy - y0));
    for (let x = 0; x < dw; x += 1) {
      const sx = ((x + 0.5) * sw) / dw - 0.5;
      const x0 = Math.max(0, Math.min(sw - 1, Math.floor(sx)));
      const x1 = Math.max(0, Math.min(sw - 1, x0 + 1));
      const fx = Math.max(0, Math.min(1, sx - x0));
      const i00 = (y0 * sw + x0) * 4;
      const i10 = (y0 * sw + x1) * 4;
      const i01 = (y1 * sw + x0) * 4;
      const i11 = (y1 * sw + x1) * 4;
      const di = (y * dw + x) * 4;
      for (let c = 0; c < 4; c += 1) {
        const top = src[i00 + c] * (1 - fx) + src[i10 + c] * fx;
        const bot = src[i01 + c] * (1 - fx) + src[i11 + c] * fx;
        out[di + c] = top * (1 - fy) + bot * fy;
      }
    }
  }
  return out;
}

function diffFloat32(a, b) {
  const n = Math.min(a.length, b.length);
  let maxAbs = 0;
  let sumAbs = 0;
  let sumSq = 0;
  let nonFinite = 0;
  let meanA = 0;
  let meanB = 0;
  let count = 0;
  for (let i = 0; i < n; i += 4) {
    for (let c = 0; c < 3; c += 1) {
      const va = a[i + c];
      const vb = b[i + c];
      if (!Number.isFinite(va) || !Number.isFinite(vb)) {
        nonFinite += 1;
        continue;
      }
      const d = Math.abs(va - vb);
      if (d > maxAbs) maxAbs = d;
      sumAbs += d;
      sumSq += d * d;
      meanA += va;
      meanB += vb;
      count += 1;
    }
  }
  const denom = Math.max(1, count);
  return {
    maxAbsDiff: r6(maxAbs),
    meanAbsDiff: r6(sumAbs / denom),
    rmse: r6(Math.sqrt(sumSq / denom)),
    meanA: r6(meanA / denom),
    meanB: r6(meanB / denom),
    signedMeanDelta: r6((meanB - meanA) / denom),
    nonFinite,
  };
}

async function roiDiffPng(fileA, fileB, x0f, y0f, x1f, y1f) {
  const [a, b] = await Promise.all([
    sharp(fileA).raw().toBuffer({ resolveWithObject: true }),
    sharp(fileB).raw().toBuffer({ resolveWithObject: true }),
  ]);
  const W = a.info.width;
  const H = a.info.height;
  const C = a.info.channels;
  let sumAbs = 0;
  let changed = 0;
  let n = 0;
  for (let y = Math.floor(H * y0f); y < Math.floor(H * y1f); y += 1) {
    for (let x = Math.floor(W * x0f); x < Math.floor(W * x1f); x += 1) {
      const i = (y * W + x) * C;
      const d = (
        Math.abs(a.data[i] - b.data[i])
        + Math.abs(a.data[i + 1] - b.data[i + 1])
        + Math.abs(a.data[i + 2] - b.data[i + 2])
      ) / 3;
      sumAbs += d;
      if (d > 2.0) changed += 1;
      n += 1;
    }
  }
  return {
    meanAbsDiff: r4(sumAbs / Math.max(1, n)),
    changedFraction: r4(changed / Math.max(1, n)),
  };
}

async function roiMeanPng(file, x0f, y0f, x1f, y1f) {
  const { data, info } = await sharp(file).raw().toBuffer({ resolveWithObject: true });
  const W = info.width;
  const H = info.height;
  const C = info.channels;
  let sum = 0;
  let n = 0;
  for (let y = Math.floor(H * y0f); y < Math.floor(H * y1f); y += 1) {
    for (let x = Math.floor(W * x0f); x < Math.floor(W * x1f); x += 1) {
      const i = (y * W + x) * C;
      sum += (data[i] + data[i + 1] + data[i + 2]) / 3;
      n += 1;
    }
  }
  return r4(sum / Math.max(1, n));
}

async function stepFrames(page, n = 6) {
  await page.evaluate(async (count) => {
    const api = window.__P2_RUNTIME;
    api.setPaused(true);
    for (let i = 0; i < count; i += 1) {
      const st0 = api.status();
      if (st0.phase === 'error') throw new Error(`runtime phase=error: ${st0.error}`);
      const prev = st0.frameIndex;
      api.stepFrame();
      const t0 = performance.now();
      while (api.status().frameIndex === prev) {
        const st = api.status();
        if (st.phase === 'error') throw new Error(`runtime phase=error during step: ${st.error}`);
        if (performance.now() - t0 > 20000) {
          throw new Error(`stepFrames timeout at frameIndex=${prev}, phase=${st.phase}`);
        }
        await new Promise((r) => requestAnimationFrame(r));
      }
    }
  }, n);
}

async function loadScene(page, sceneId) {
  await page.evaluate((id) => window.__P2_RUNTIME.setScene(id), sceneId);
  await page.waitForFunction(
    (id) => window.__P2_RUNTIME.status().sceneId === id && !window.__P2_RUNTIME.status().sceneLoading,
    sceneId,
    { timeout: 60000 },
  );
}

await mkdir(CAPTURES_DIR, { recursive: true });
console.log('[verify:chapter11] Launching Chrome/WebGPU (1280x720)...');
const { browser, page, errors } = await openRuntime({ viewport: { width: 1280, height: 720 } });
const consoleErrors = [];
page.on('console', (m) => {
  if (m.type() === 'error') {
    const txt = m.text();
    if (!/favicon\.ico/.test(txt)) {
      consoleErrors.push(txt);
      console.error('[browser console.error]', txt);
    }
  }
});
page.on('pageerror', (e) => {
  consoleErrors.push(e.message);
  console.error('[browser pageerror]', e.message);
});

const evidence = {
  section11_1: null,
  section11_2: null,
  section11_3: null,
  section11_4: null,
};

try {
  // Load Cycles 4096-SPP offline references
  const manifestPath = path.join(REF_DIR, 'manifest.json');
  if (!existsSync(manifestPath)) {
    throw new Error(`Missing reference manifest at ${manifestPath}`);
  }
  const refManifest = JSON.parse(await readFile(manifestPath, 'utf8'));
  const refByScene = new Map();
  for (const entry of refManifest.scenes) {
    const buf = await readFile(path.resolve(ROOT, entry.f32Path));
    refByScene.set(entry.sceneId, {
      ...entry,
      floats: new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4),
    });
  }

  async function evaluateAgainstCycles(sceneId, refEntry) {
    const hdr = await page.evaluate(() => window.__P2_RUNTIME.captureLinearHDR('FinalHDR'));
    const giStats = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('IndirectDiffuseIrradiance'));
    const ssrStats = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('IndirectSpecularRadiance'));
    const cand = resampleRgbaFloat32(new Float32Array(hdr.floats), hdr.width, hdr.height, refEntry.width, refEntry.height);
    const fullErr = computeLinearSmape(cand, refEntry.floats, { darkRegionEpsilon: 0.01 });
    const ssimRes = computeSsim(
      tonemapLinearRgbaToRgb(cand, refEntry.width, refEntry.height),
      tonemapLinearRgbaToRgb(refEntry.floats, refEntry.width, refEntry.height),
      refEntry.width,
      refEntry.height,
    );
    return {
      sceneId,
      smape: r4(fullErr.smape),
      ssim: r4(ssimRes.ssim),
      rmse: r4(fullErr.rmse),
      giMeanRgb: giStats.mean.slice(0, 3).map(r4),
      ssrMeanRgb: ssrStats.mean.slice(0, 3).map(r4),
      nanCount: giStats.nanCount + ssrStats.nanCount,
    };
  }

  // =========================================================================
  // §11.1 Stochastic GGX VNDF SSSR + 5-Level Gaussian Cone Pyramid + 3x3 Reuse
  // =========================================================================
  console.log('\n=== §11.1 Stochastic GGX VNDF SSSR ===');
  await loadScene(page, 't05_lighting_lab');
  await page.evaluate(async () => {
    const api = window.__P2_RUNTIME;
    api.setPipeline('deferred_screen_space');
    await api.setEnvironmentPreset('constant_1');
    const c = api.getConfig();
    api.setConfig({
      ...c,
      inputMode: 'presentation',
      lighting: {
        ...c.lighting,
        environmentDiffuse: true,
        environmentSpecular: true,
        screenShadowMode: 'bend_sss',
      },
      transport: { ...c.transport, backend: 'ssilvb' },
      reflection: {
        ...c.reflection,
        enabled: true,
        hiZTracing: true,
        tracingMode: 'deterministic',
        roughnessBias: 0.15,
        coneFiltering: true,
        localRayReuse: true,
        fallback: 'environment',
        historyMaxFrames: 8,
      },
      fog: { ...c.fog, mode: 'off' },
      fsss: { ...c.fsss, enabled: false },
    });
    api.applyScientificNeutralPost({ taa: true });
    api.setDynamicScaleOverride(1.0);
    // Grazing view over Zone 1 BRDF roughness ladder (0.05..0.55 metallic/dielectric swatches & spheres)
    api.setCamera({
      position: [3.2, 0.92, -9.8],
      target: [3.2, 0.42, -4.4],
      fovDegrees: 50,
      near: 0.05,
      far: 200,
    });
    api.setDeterministicCapture(false);
  });
  await stepFrames(page, 12);

  // Mode A: Deterministic mirror-ray SSR
  const detSpecHdr = await page.evaluate(async () => {
    const rb = await window.__P2_RUNTIME.captureLinearHDR('IndirectSpecularRadiance');
    const pdf = await window.__P2_RUNTIME.readSignalStats('refl:RayPdf');
    const hit = await window.__P2_RUNTIME.readSignalStats('refl:HitBuffer');
    return { floats: rb.floats, pdf, hit };
  });
  const shotSsrDet = await captureCanvas(page, path.join(CAPTURES_DIR, 'ch11-11_1-ssr-deterministic.png'));

  // Mode B: Stochastic GGX VNDF + Cone Filtering + 3x3 BRDF Reuse
  await page.evaluate(() => {
    const api = window.__P2_RUNTIME;
    const c = api.getConfig();
    api.setConfig({
      ...c,
      reflection: {
        ...c.reflection,
        tracingMode: 'stochastic_vndf',
        coneFiltering: true,
        localRayReuse: true,
      },
    });
  });
  await stepFrames(page, 12);
  const vndfFull = await page.evaluate(async () => {
    const rb = await window.__P2_RUNTIME.captureLinearHDR('IndirectSpecularRadiance');
    const pdf = await window.__P2_RUNTIME.readSignalStats('refl:RayPdf');
    const hit = await window.__P2_RUNTIME.readSignalStats('refl:HitBuffer');
    return { floats: rb.floats, pdf, hit };
  });
  const shotSsrVndf = await captureCanvas(page, path.join(CAPTURES_DIR, 'ch11-11_1-ssr-stochastic-vndf.png'));

  // Mode C: Stochastic VNDF with Cone Filtering OFF (A/B proof of 5-level Gaussian pyramid)
  await page.evaluate(() => {
    const api = window.__P2_RUNTIME;
    const c = api.getConfig();
    api.setConfig({
      ...c,
      reflection: { ...c.reflection, tracingMode: 'stochastic_vndf', coneFiltering: false, localRayReuse: true },
    });
  });
  await stepFrames(page, 12);
  const vndfNoCone = await page.evaluate(async () => {
    const rb = await window.__P2_RUNTIME.captureLinearHDR('IndirectSpecularRadiance');
    return rb.floats;
  });

  // Mode D: Stochastic VNDF with 3x3 Local Ray Reuse OFF (A/B proof of BRDF neighbor reuse)
  await page.evaluate(() => {
    const api = window.__P2_RUNTIME;
    const c = api.getConfig();
    api.setConfig({
      ...c,
      reflection: { ...c.reflection, tracingMode: 'stochastic_vndf', coneFiltering: true, localRayReuse: false },
    });
  });
  await stepFrames(page, 12);
  const vndfNoReuse = await page.evaluate(async () => {
    const rb = await window.__P2_RUNTIME.captureLinearHDR('IndirectSpecularRadiance');
    return rb.floats;
  });

  // Restore full stochastic_vndf and test splitScreen 'ablation_deterministic_ssr' wipe (25% vs 75%)
  // Pin deterministicCapture({ seedFrame: 0 }) + TAA OFF so far-left / far-right regions have ZERO
  // jitter while the center region [30%..70%] cleanly switches deterministic <-> stochastic_vndf!
  await page.evaluate(async () => {
    const api = window.__P2_RUNTIME;
    const c = api.getConfig();
    api.setConfig({
      ...c,
      reflection: {
        ...c.reflection,
        tracingMode: 'stochastic_vndf',
        coneFiltering: true,
        localRayReuse: true,
        historyMaxFrames: 0,
      },
      post: { ...c.post, taa: false },
    });
    api.setDeterministicCapture(true, { seedFrame: 0 });
    await api.setSplitScreen({ enabled: true, rightMode: 'ablation_deterministic_ssr', splitPosition: 0.25 });
  });
  await stepFrames(page, 2);
  const shotSplit25 = await captureCanvas(page, path.join(CAPTURES_DIR, 'ch11-11_1-split-25.png'));
  await page.evaluate(async () => {
    await window.__P2_RUNTIME.setSplitScreen({ enabled: true, rightMode: 'ablation_deterministic_ssr', splitPosition: 0.75 });
  });
  await stepFrames(page, 2);
  const shotSplit75 = await captureCanvas(page, path.join(CAPTURES_DIR, 'ch11-11_1-split-75.png'));
  await page.evaluate(async () => {
    const api = window.__P2_RUNTIME;
    await api.setSplitScreen({ enabled: false, rightMode: 'ablation_deterministic_ssr', splitPosition: 0.5 });
    api.setDeterministicCapture(false);
    const c = api.getConfig();
    api.setConfig({
      ...c,
      reflection: { ...c.reflection, historyMaxFrames: 8 },
      post: { ...c.post, taa: true },
    });
  });

  const detVsVndfHdr = diffFloat32(detSpecHdr.floats, vndfFull.floats);
  const coneAbHdr = diffFloat32(vndfNoCone, vndfFull.floats);
  const reuseAbHdr = diffFloat32(vndfNoReuse, vndfFull.floats);
  const detVsVndfCanvas = await diff(shotSsrDet.file, shotSsrVndf.file);
  const splitWipeDiff = await diff(shotSplit25.file, shotSplit75.file);
  const splitLeftBand = await roiDiffPng(shotSplit25.file, shotSplit75.file, 0.02, 0.45, 0.20, 0.95);
  const splitMidBand = await roiDiffPng(shotSplit25.file, shotSplit75.file, 0.30, 0.45, 0.70, 0.95);
  const splitRightBand = await roiDiffPng(shotSplit25.file, shotSplit75.file, 0.80, 0.45, 0.98, 0.95);

  // Cycles 4096-SPP comparison on t01_mirror_sphere (`deterministic` vs `stochastic_vndf`)
  const mirrorRef = refByScene.get('t01_mirror_sphere');
  await loadScene(page, 't01_color_bounce_box');
  const runMirrorSphere = async (tracingMode, tag) => {
    await page.evaluate(([mode, cam]) => {
      const api = window.__P2_RUNTIME;
      api.setPipeline('deferred_screen_space');
      const c = api.getConfig();
      api.setConfig({
        ...c,
        inputMode: 'strict_screen',
        lighting: { ...c.lighting, environmentDiffuse: false, environmentSpecular: false },
        transport: { ...c.transport, backend: 'ssilvb', missPolicy: 'zero_with_confidence', multiBounce: true },
        reflection: {
          ...c.reflection,
          enabled: true,
          hiZTracing: true,
          tracingMode: mode,
          coneFiltering: true,
          localRayReuse: true,
          fallback: 'none',
          historyMaxFrames: 12,
        },
        fog: { ...c.fog, mode: 'off' },
        fsss: { ...c.fsss, enabled: false },
      });
      api.setDeterministicCapture(false);
      api.setCamera({ position: cam.position, target: cam.target, fovDegrees: cam.fovDegrees, near: 0.05, far: 1000 });
    }, [tracingMode, mirrorRef.camera]);
    await stepFrames(page, 18);
    await captureCanvas(page, path.join(CAPTURES_DIR, `ch11-11_1-mirror-${tag}.png`));
    return evaluateAgainstCycles('t01_mirror_sphere', mirrorRef);
  };
  const mirrorDetCycles = await runMirrorSphere('deterministic', 'det');
  const mirrorVndfCycles = await runMirrorSphere('stochastic_vndf', 'vndf');

  evidence.section11_1 = {
    detVsVndfHdr,
    detVsVndfCanvas,
    coneAbHdr,
    reuseAbHdr,
    splitWipeDiff,
    splitBands: { left: splitLeftBand, mid: splitMidBand, right: splitRightBand },
    rayPdfStatsDet: detSpecHdr.pdf,
    rayPdfStatsVndf: vndfFull.pdf,
    mirrorSphereCycles: { deterministic: mirrorDetCycles, stochastic_vndf: mirrorVndfCycles },
  };

  check(
    '11.1 Stochastic GGX VNDF produces signed IndirectSpecularRadiance & raw-canvas difference vs deterministic',
    detVsVndfHdr.nonFinite === 0 && detVsVndfHdr.maxAbsDiff > 0.01 && detVsVndfCanvas.changedFraction > 0.005,
    `hdrMaxAbs=${detVsVndfHdr.maxAbsDiff} hdrMeanAbs=${detVsVndfHdr.meanAbsDiff} canvasChanged=${detVsVndfCanvas.changedFraction}`,
  );
  check(
    '11.1 P08_Specular 2-MRT refl:RayPdf emits valid positive VNDF ray PDFs (finite, mean.w > 0.1)',
    vndfFull.pdf.nanCount === 0 && vndfFull.pdf.mean[3] > 0.1 && vndfFull.pdf.max[3] > 0.5,
    `pdfMeanW=${r4(vndfFull.pdf.mean[3])} pdfMaxW=${r4(vndfFull.pdf.max[3])}`,
  );
  check(
    '11.1 5-level Separable Gaussian Cone Filtering pyramid produces real HDR difference (coneFiltering ON vs OFF)',
    coneAbHdr.nonFinite === 0 && coneAbHdr.maxAbsDiff > 0.005,
    `coneMaxAbs=${coneAbHdr.maxAbsDiff} coneMeanAbs=${coneAbHdr.meanAbsDiff}`,
  );
  check(
    '11.1 3x3 BRDF-weighted neighbor ray reuse produces real HDR difference (localRayReuse ON vs OFF)',
    reuseAbHdr.nonFinite === 0 && reuseAbHdr.maxAbsDiff > 0.005,
    `reuseMaxAbs=${reuseAbHdr.maxAbsDiff} reuseMeanAbs=${reuseAbHdr.meanAbsDiff}`,
  );
  check(
    '11.1 Split-screen ablation_deterministic_ssr wipe moves cleanly (mid changes, outer bands bit-stable under deterministicCapture)',
    splitWipeDiff.comparable
      && splitMidBand.changedFraction > 0.05
      && splitMidBand.meanAbsDiff > 1.0
      && splitLeftBand.meanAbsDiff < 0.05
      && splitRightBand.meanAbsDiff < 0.05,
    `mid(changed=${splitMidBand.changedFraction},meanAbs=${splitMidBand.meanAbsDiff}) left=${splitLeftBand.meanAbsDiff} right=${splitRightBand.meanAbsDiff}`,
  );
  check(
    '11.1 t01_mirror_sphere Cycles 4096-SPP comparison finite & matches/improves over deterministic (strict_screen)',
    mirrorVndfCycles.nanCount === 0
      && mirrorVndfCycles.ssim > 0.50
      && mirrorVndfCycles.smape <= mirrorDetCycles.smape + 0.03,
    `det(SMAPE=${mirrorDetCycles.smape}, SSIM=${mirrorDetCycles.ssim}) | vndf(SMAPE=${mirrorVndfCycles.smape}, SSIM=${mirrorVndfCycles.ssim})`,
  );

  // =========================================================================
  // §11.2 Bend Studio Wave-Based Screen-Space Shadows (`P04m_BendSSS`)
  // =========================================================================
  console.log('\n=== §11.2 Bend Studio Wave-Based Screen-Space Shadows ===');
  await loadScene(page, 't05_lighting_lab');
  await page.evaluate(() => {
    const api = window.__P2_RUNTIME;
    api.setPipeline('deferred_screen_space');
    const c = api.getConfig();
    api.setConfig({
      ...c,
      inputMode: 'strict_screen',
      lighting: {
        ...c.lighting,
        shadowMaps: true,
        contactShadows: true,
        screenShadowMode: 'bend_sss',
        environmentDiffuse: false,
        environmentSpecular: false,
      },
      transport: { ...c.transport, backend: 'ssilvb', missPolicy: 'zero_with_confidence' },
      reflection: { ...c.reflection, enabled: false, fallback: 'none' },
      fog: { ...c.fog, mode: 'off' },
      fsss: { ...c.fsss, enabled: false },
    });
    api.setDeterministicCapture(true, { seedFrame: 0 });
    // Frame Zone 4: 0.01/0.05/0.20 m thin pillars & stepped occluder staircase
    api.setCamera({
      position: [0.65, 2.15, -1.5],
      target: [-0.75, 0.35, -7.2],
      fovDegrees: 54,
      near: 0.05,
      far: 200,
    });
  });
  await stepFrames(page, 6);

  const bendState = await page.evaluate(async () => {
    const api = window.__P2_RUNTIME;
    const passes = api.status().graph?.passes.map((p) => p.id) ?? [];
    const bendStats = api.readBendSssStats();
    const bendSignal = await api.readSignalStats('shadow:BendSSS');
    const directHdr = await api.captureLinearHDR('DirectDiffuseIrradiance');
    return { passes, bendStats, bendSignal, directFloats: directHdr.floats };
  });
  const shotBend = await captureCanvas(page, path.join(CAPTURES_DIR, 'ch11-11_2-bend-sss.png'));

  // Switch to legacy 'contact' mode (must prune P04m_BendSSS at zero GPU cost!)
  await page.evaluate(() => {
    const api = window.__P2_RUNTIME;
    const c = api.getConfig();
    api.setConfig({
      ...c,
      lighting: { ...c.lighting, contactShadows: true, screenShadowMode: 'contact' },
    });
  });
  await stepFrames(page, 6);
  const contactState = await page.evaluate(async () => {
    const api = window.__P2_RUNTIME;
    const passes = api.status().graph?.passes.map((p) => p.id) ?? [];
    const directHdr = await api.captureLinearHDR('DirectDiffuseIrradiance');
    return { passes, directFloats: directHdr.floats };
  });
  const shotContact = await captureCanvas(page, path.join(CAPTURES_DIR, 'ch11-11_2-contact-legacy.png'));

  // Switch contactShadows = false (both off)
  await page.evaluate(() => {
    const api = window.__P2_RUNTIME;
    const c = api.getConfig();
    api.setConfig({
      ...c,
      lighting: { ...c.lighting, contactShadows: false, screenShadowMode: 'bend_sss' },
    });
  });
  await stepFrames(page, 6);
  const shadowOffState = await page.evaluate(async () => {
    const api = window.__P2_RUNTIME;
    const passes = api.status().graph?.passes.map((p) => p.id) ?? [];
    const directHdr = await api.captureLinearHDR('DirectDiffuseIrradiance');
    return { passes, directFloats: directHdr.floats };
  });
  const shotNoScreenShadow = await captureCanvas(page, path.join(CAPTURES_DIR, 'ch11-11_2-screen-shadow-off.png'));

  const bendVsOffHdr = diffFloat32(shadowOffState.directFloats, bendState.directFloats);
  const bendVsContactHdr = diffFloat32(contactState.directFloats, bendState.directFloats);
  const bendVsContactCanvas = await diff(shotContact.file, shotBend.file);
  const bendVsOffCanvas = await diff(shotNoScreenShadow.file, shotBend.file);

  evidence.section11_2 = {
    bendActivePassesHasP04m: bendState.passes.includes('P04m_BendSSS'),
    contactPrunedP04m: !contactState.passes.includes('P04m_BendSSS'),
    offPrunedP04m: !shadowOffState.passes.includes('P04m_BendSSS'),
    bendStats: bendState.bendStats,
    bendSignal: bendState.bendSignal,
    bendVsOffHdr,
    bendVsContactHdr,
    bendVsOffCanvas,
    bendVsContactCanvas,
  };

  check(
    '11.2 P04m_BendSSS executes in bend_sss mode and prunes to zero GPU cost in contact/off modes',
    bendState.passes.includes('P04m_BendSSS')
      && !contactState.passes.includes('P04m_BendSSS')
      && !shadowOffState.passes.includes('P04m_BendSSS'),
    `bend=${bendState.passes.includes('P04m_BendSSS')} contact=${contactState.passes.includes('P04m_BendSSS')} off=${shadowOffState.passes.includes('P04m_BendSSS')}`,
  );
  check(
    '11.2 BendSSS Compute dispatch uses 128-entry Workgroup Shared Memory, 60 samples/px, >= 8 m range & finite shadow:BendSSS',
    bendState.bendStats !== null
      && bendState.bendStats.activeQuadrants >= 1
      && bendState.bendStats.sharedMemoryEntries === 128
      && bendState.bendStats.sampleCountPerPixel === 60
      && bendState.bendStats.maxRangeMeters >= 8.0
      && bendState.bendSignal.nanCount === 0
      && bendState.bendSignal.min[0] < 0.85
      && bendState.bendSignal.max[0] <= 1.001,
    `quads=${bendState.bendStats?.activeQuadrants} wg=[${bendState.bendStats?.dispatchWorkgroups?.join(',')}] range=${bendState.bendStats?.maxRangeMeters}m minVis=${r4(bendState.bendSignal.min[0])} meanVis=${r4(bendState.bendSignal.mean[0])}`,
  );
  check(
    '11.2 BendSSS produces signed darkening on DirectDiffuseIrradiance & raw canvas vs off (meanB < meanA)',
    bendVsOffHdr.nonFinite === 0 && bendVsOffHdr.signedMeanDelta < -0.0005 && bendVsOffCanvas.changedFraction > 0.003,
    `signedMeanDelta=${bendVsOffHdr.signedMeanDelta} maxAbs=${bendVsOffHdr.maxAbsDiff} canvasChanged=${bendVsOffCanvas.changedFraction}`,
  );
  check(
    '11.2 BendSSS differs measurably from legacy 0.6 m contactShadows (mid/far fine shadow extension)',
    bendVsContactHdr.nonFinite === 0 && bendVsContactHdr.maxAbsDiff > 0.02 && bendVsContactCanvas.changedFraction > 0.003,
    `maxAbs=${bendVsContactHdr.maxAbsDiff} signedDelta=${bendVsContactHdr.signedMeanDelta} canvasChanged=${bendVsContactCanvas.changedFraction}`,
  );

  // =========================================================================
  // §11.3 Screen-Space ReSTIR GI (`transport.backend = 'ss_restir'`) + 3-Way Cycles Fair Benchmark
  // =========================================================================
  console.log('\n=== §11.3 Screen-Space ReSTIR GI + 3-Way Cycles Comparison ===');
  await loadScene(page, 't01_color_bounce_box');
  const boxRef = refByScene.get('t01_color_bounce_box');

  const runTransportBackend = async (backend, modeOpts = {}) => {
    const {
      inputMode = 'strict_screen',
      missPolicy = 'zero_with_confidence',
      rcBilinearFix = true,
      rcGuiding = false,
      historyMaxFrames = 12,
      frames = 20,
      captureTag = null,
    } = modeOpts;

    await page.evaluate(([bk, cam, opts]) => {
      const api = window.__P2_RUNTIME;
      api.setPipeline('deferred_screen_space');
      const c = api.getConfig();
      api.setConfig({
        ...c,
        inputMode: opts.inputMode,
        lighting: {
          ...c.lighting,
          environmentDiffuse: opts.inputMode === 'presentation',
          environmentSpecular: opts.inputMode === 'presentation',
          screenShadowMode: 'bend_sss',
        },
        transport: {
          ...c.transport,
          backend: bk,
          missPolicy: opts.missPolicy,
          multiBounce: true,
          historyMaxFrames: opts.historyMaxFrames,
          rcBilinearFix: opts.rcBilinearFix,
          rcGuiding: opts.rcGuiding,
        },
        reflection: {
          ...c.reflection,
          enabled: true,
          tracingMode: 'stochastic_vndf',
          fallback: opts.inputMode === 'presentation' ? 'probe' : 'none',
        },
        fog: { ...c.fog, mode: 'off' },
        fsss: { ...c.fsss, enabled: false },
      });
      api.setDeterministicCapture(false);
      api.setCamera({ position: cam.position, target: cam.target, fovDegrees: cam.fovDegrees, near: 0.05, far: 1000 });
    }, [backend, boxRef.camera, { inputMode, missPolicy, rcBilinearFix, rcGuiding, historyMaxFrames }]);

    await stepFrames(page, frames);
    if (captureTag) {
      await captureCanvas(page, path.join(CAPTURES_DIR, `ch11-11_3-${captureTag}.png`));
    }
    const cycles = await evaluateAgainstCycles('t01_color_bounce_box', boxRef);
    const meta = await page.evaluate(async () => {
      const api = window.__P2_RUNTIME;
      const passes = api.status().graph?.passes.map((p) => p.id) ?? [];
      const restirStats = await api.readRestirStats();
      return { passes, restirStats };
    });

    // Hardware GPU timing (if timestamp-query supported)
    await page.evaluate(() => window.__P2_RUNTIME.setPaused(false));
    const timing = await page.evaluate(() => window.__P2_RUNTIME.profileGpuLogicGroups(8));
    await page.evaluate(() => window.__P2_RUNTIME.setPaused(true));

    return {
      backend,
      inputMode,
      cycles,
      passes: meta.passes,
      restirStats: meta.restirStats,
      gpuMs: {
        supported: timing?.perPassGpuAvailable ?? false,
        cpuFrameMs: r4(timing?.cpuFrameMsMean ?? 0),
        totalMs: r4(timing?.gpuTotalMsMean ?? 0),
        transportMs: r4(timing?.byLogicGroup?.Transport?.gpuMsMean ?? 0),
        shadowMs: r4(timing?.byLogicGroup?.Shadow?.gpuMsMean ?? 0),
        ssrMs: r4(timing?.byLogicGroup?.SSR?.gpuMsMean ?? 0),
      },
    };
  };

  // 3-Way Fair Comparison on T01 Cornell Box (`strict_screen`, identical GBuffer & Cycles 4096-SPP ref)
  const threeWayStrict = {
    ssilvb: await runTransportBackend('ssilvb', { inputMode: 'strict_screen', captureTag: 'strict-ssilvb' }),
    radiance_cascades: await runTransportBackend('radiance_cascades', { inputMode: 'strict_screen', captureTag: 'strict-rc' }),
    ss_restir: await runTransportBackend('ss_restir', { inputMode: 'strict_screen', captureTag: 'strict-restir' }),
  };

  // Verify temporal accumulation (historyMaxFrames=0 vs 12) changes meanM & stabilizes GI
  const restirNoTemporal = await runTransportBackend('ss_restir', {
    inputMode: 'strict_screen',
    historyMaxFrames: 0,
    frames: 6,
  });

  // Verify strict_screen missPolicy vs presentation environment_fallback on ss_restir
  await page.evaluate(async () => {
    await window.__P2_RUNTIME.setEnvironmentPreset('constant_1');
  });
  const restirPresentation = await runTransportBackend('ss_restir', {
    inputMode: 'presentation',
    missPolicy: 'environment_fallback',
    frames: 12,
    captureTag: 'pres-restir',
  });

  evidence.section11_3 = {
    threeWayStrict,
    restirNoTemporalStats: restirNoTemporal.restirStats,
    restirPresentation: {
      cycles: restirPresentation.cycles,
      restirStats: restirPresentation.restirStats,
    },
  };

  const rStrict = threeWayStrict.ss_restir;
  const sStrict = threeWayStrict.ssilvb;
  const rcStrict = threeWayStrict.radiance_cascades;
  const hasRestirPasses = ['P07j_ReSTIR_Candidates', 'P07k_ReSTIR_Temporal', 'P07l_ReSTIR_Spatial']
    .every((id) => rStrict.passes.includes(id));
  const prunedInSsilvb = ['P07j_ReSTIR_Candidates', 'P07k_ReSTIR_Temporal', 'P07l_ReSTIR_Spatial']
    .every((id) => !sStrict.passes.includes(id));

  check(
    '11.3 ss_restir compiles P07j/P07k/P07l + P07a->P07b and prunes cleanly under ssilvb',
    hasRestirPasses && prunedInSsilvb && rStrict.passes.includes('P04b_HiZ'),
    `restirPasses=${hasRestirPasses} prunedInSsilvb=${prunedInSsilvb}`,
  );
  check(
    '11.3 ReSTIR GPU atomic telemetry reports real screen hits, bounded temporal M growth (<= temporalCapM), and 0 NaN/Inf',
    rStrict.restirStats !== null
      && rStrict.restirStats.nonFiniteCount === 0
      && rStrict.restirStats.validHitFraction > 0.2
      && rStrict.restirStats.meanGiLuma > 0.02
      && rStrict.restirStats.meanM > (restirNoTemporal.restirStats?.meanM ?? 0) + 1.0
      && rStrict.restirStats.meanM <= rStrict.restirStats.temporalCapM + 0.01,
    `hitFrac=${r4(rStrict.restirStats?.validHitFraction)} meanM=${r4(rStrict.restirStats?.meanM)}/${rStrict.restirStats?.temporalCapM} (noHist=${r4(restirNoTemporal.restirStats?.meanM)}) giLuma=${r4(rStrict.restirStats?.meanGiLuma)}`,
  );
  check(
    '11.3 ss_restir honors missPolicy (presentation environment_fallback lifts GI vs strict_screen)',
    restirPresentation.cycles.nanCount === 0
      && (restirPresentation.restirStats?.meanGiLuma ?? 0) > (rStrict.restirStats?.meanGiLuma ?? 0) * 1.05,
    `strictLuma=${r4(rStrict.restirStats?.meanGiLuma)} presLuma=${r4(restirPresentation.restirStats?.meanGiLuma)}`,
  );
  check(
    '11.3 3-Way Cycles 4096-SPP comparison valid & finite across ssilvb / radiance_cascades / ss_restir',
    sStrict.cycles.nanCount === 0
      && rcStrict.cycles.nanCount === 0
      && rStrict.cycles.nanCount === 0
      && rStrict.cycles.ssim > 0.58
      && rStrict.cycles.smape < 0.85,
    `ssilvb(SMAPE=${sStrict.cycles.smape},SSIM=${sStrict.cycles.ssim},${sStrict.gpuMs.transportMs}ms) | rc(SMAPE=${rcStrict.cycles.smape},SSIM=${rcStrict.cycles.ssim},${rcStrict.gpuMs.transportMs}ms) | restir(SMAPE=${rStrict.cycles.smape},SSIM=${rStrict.cycles.ssim},${rStrict.gpuMs.transportMs}ms)`,
  );

  // =========================================================================
  // §11.4 Radiance Cascades Bilinear Fix + Anchor Stability + RCPG Guiding
  // =========================================================================
  console.log('\n=== §11.4 RC Bilinear Fix, Sub-Probe Anchor Stability & RCPG Guiding ===');

  // 11.4a Bilinear Fix A/B on T01 Cornell Box (thin center wall / box corners)
  await page.evaluate(([cam]) => {
    const api = window.__P2_RUNTIME;
    api.setPipeline('deferred_screen_space');
    const c = api.getConfig();
    api.setConfig({
      ...c,
      inputMode: 'strict_screen',
      lighting: { ...c.lighting, environmentDiffuse: false, environmentSpecular: false },
      transport: {
        ...c.transport,
        backend: 'radiance_cascades',
        missPolicy: 'zero_with_confidence',
        multiBounce: true,
        rcBilinearFix: false,
        rcGuiding: false,
      },
      reflection: { ...c.reflection, enabled: false, fallback: 'none' },
      fog: { ...c.fog, mode: 'off' },
      fsss: { ...c.fsss, enabled: false },
    });
    api.setDeterministicCapture(true, { seedFrame: 0 });
    api.setCamera({ position: cam.position, target: cam.target, fovDegrees: cam.fovDegrees, near: 0.05, far: 1000 });
  }, [boxRef.camera]);
  await stepFrames(page, 10);
  const rcNaive = await page.evaluate(async () => {
    const merged = await window.__P2_RUNTIME.captureLinearHDR('rc:Merged');
    const gi = await window.__P2_RUNTIME.captureLinearHDR('IndirectDiffuseIrradiance');
    return { merged: merged.floats, gi: gi.floats };
  });
  const shotRcNaive = await captureCanvas(page, path.join(CAPTURES_DIR, 'ch11-11_4-rc-naive.png'));
  const rcNaiveCycles = await evaluateAgainstCycles('t01_color_bounce_box', boxRef);

  await page.evaluate(() => {
    const api = window.__P2_RUNTIME;
    const c = api.getConfig();
    api.setConfig({ ...c, transport: { ...c.transport, rcBilinearFix: true } });
  });
  await stepFrames(page, 10);
  const rcFixed = await page.evaluate(async () => {
    const merged = await window.__P2_RUNTIME.captureLinearHDR('rc:Merged');
    const gi = await window.__P2_RUNTIME.captureLinearHDR('IndirectDiffuseIrradiance');
    return { merged: merged.floats, gi: gi.floats };
  });
  const shotRcFixed = await captureCanvas(page, path.join(CAPTURES_DIR, 'ch11-11_4-rc-bilinear-fix.png'));
  const rcFixedCycles = await evaluateAgainstCycles('t01_color_bounce_box', boxRef);

  // Close-up thin-wall leak stress check on T01's 0.08 m center divider edge
  const thinWallCam = { position: [0.42, 0.92, 1.38], target: [0.95, 0.72, -0.75], fovDegrees: 50, near: 0.05, far: 1000 };
  await page.evaluate(([cam]) => {
    const api = window.__P2_RUNTIME;
    const c = api.getConfig();
    api.setConfig({ ...c, transport: { ...c.transport, rcBilinearFix: false } });
    api.setCamera(cam);
  }, [thinWallCam]);
  await stepFrames(page, 6);
  const thinWallNaive = await page.evaluate(() => window.__P2_RUNTIME.captureLinearHDR('rc:Merged'));
  const shotThinNaive = await captureCanvas(page, path.join(CAPTURES_DIR, 'ch11-11_4-thinwall-naive.png'));

  await page.evaluate(() => {
    const api = window.__P2_RUNTIME;
    const c = api.getConfig();
    api.setConfig({ ...c, transport: { ...c.transport, rcBilinearFix: true } });
  });
  await stepFrames(page, 6);
  const thinWallFixed = await page.evaluate(() => window.__P2_RUNTIME.captureLinearHDR('rc:Merged'));
  const shotThinFixed = await captureCanvas(page, path.join(CAPTURES_DIR, 'ch11-11_4-thinwall-fix.png'));
  const thinWallMergedDiff = diffFloat32(thinWallNaive.floats, thinWallFixed.floats);
  const thinWallCanvasDiff = await diff(shotThinNaive.file, shotThinFixed.file);

  const rcBilinearMergedDiff = diffFloat32(rcNaive.merged, rcFixed.merged);
  const rcBilinearGiDiff = diffFloat32(rcNaive.gi, rcFixed.gi);
  const rcBilinearCanvasDiff = await diff(shotRcNaive.file, shotRcFixed.file);

  // 11.4b Small camera-translation temporal flicker stability on rc:Merged
  // Disable deterministicCapture & TAA so sub-probe anchor phase genuinely advances
  // with real camera translation (`preserveHistory: true`), and compare OFF vs ON!
  const measureMotionJitter = async (rcBilinearFix) => {
    await page.evaluate(([fix, cam]) => {
      const api = window.__P2_RUNTIME;
      const c = api.getConfig();
      api.setConfig({
        ...c,
        transport: { ...c.transport, backend: 'radiance_cascades', rcBilinearFix: fix, historyMaxFrames: 0 },
        post: { ...c.post, taa: false },
      });
      api.setDeterministicCapture(false);
      api.setCamera({ position: cam.position, target: cam.target, fovDegrees: cam.fovDegrees, near: 0.05, far: 1000 });
    }, [rcBilinearFix, boxRef.camera]);
    await stepFrames(page, 4);
    const lumaSeries = [];
    const phaseXSeries = [];
    for (let s = 1; s <= 6; s += 1) {
      await page.evaluate(([step, cam]) => {
        const api = window.__P2_RUNTIME;
        api.setCamera(
          {
            position: [cam.position[0] + step * 0.015, cam.position[1], cam.position[2]],
            target: [cam.target[0] + step * 0.015, cam.target[1], cam.target[2]],
            fovDegrees: cam.fovDegrees,
            near: 0.05,
            far: 1000,
          },
          { preserveHistory: true },
        );
      }, [s, boxRef.camera]);
      await stepFrames(page, 1);
      const sample = await page.evaluate(async () => {
        const api = window.__P2_RUNTIME;
        const st = await api.readSignalStats('rc:Merged');
        const px = api.readUniform('rcC0AnchorPhaseX') ?? 0;
        const py = api.readUniform('rcC0AnchorPhaseY') ?? 0;
        return { st, px, py };
      });
      const lum = 0.2126 * sample.st.mean[0] + 0.7152 * sample.st.mean[1] + 0.0722 * sample.st.mean[2];
      lumaSeries.push(r6(lum));
      phaseXSeries.push(r4(sample.px));
    }
    let maxStepJump = 0;
    for (let i = 1; i < lumaSeries.length; i += 1) {
      maxStepJump = Math.max(maxStepJump, Math.abs(lumaSeries[i] - lumaSeries[i - 1]));
    }
    const maxAbsPhaseX = Math.max(...phaseXSeries.map((v) => Math.abs(v)));
    return { lumaSeries, phaseXSeries, maxAbsPhaseX: r4(maxAbsPhaseX), maxStepJump: r6(maxStepJump) };
  };
  const rcMotionOff = await measureMotionJitter(false);
  const rcMotionFixed = await measureMotionJitter(true);

  // 11.4c RCPG Coarse-RC Directional Importance Guiding under `ss_restir`
  // Also verify B5 `seedFrame: 0` deterministic repeatability for ReSTIR!
  const runRcGuiding = async (enabled, seedFrame = 0) => {
    await page.evaluate(([on, seed, cam]) => {
      const api = window.__P2_RUNTIME;
      const c = api.getConfig();
      api.setConfig({
        ...c,
        inputMode: 'strict_screen',
        lighting: { ...c.lighting, environmentDiffuse: false, environmentSpecular: false },
        transport: {
          ...c.transport,
          backend: 'ss_restir',
          missPolicy: 'zero_with_confidence',
          multiBounce: false,
          historyMaxFrames: 0,
          rcGuiding: on,
        },
        reflection: { ...c.reflection, enabled: false, fallback: 'none' },
        post: { ...c.post, taa: false },
      });
      api.setDeterministicCapture(true, { seedFrame: seed });
      api.setCamera({ position: cam.position, target: cam.target, fovDegrees: cam.fovDegrees, near: 0.05, far: 1000 });
    }, [enabled, seedFrame, boxRef.camera]);
    await stepFrames(page, 6);
    const out = await page.evaluate(async () => {
      const api = window.__P2_RUNTIME;
      const passes = api.status().graph?.passes.map((p) => p.id) ?? [];
      const dirHdr = await api.captureLinearHDR('DirectionalRadiance');
      const restirStats = await api.readRestirStats();
      return { passes, dirFloats: dirHdr.floats, restirStats };
    });
    return out;
  };
  const guidingOffA = await runRcGuiding(false, 0);
  const guidingOffB = await runRcGuiding(false, 0);
  const restirSeed0Diff = diffFloat32(guidingOffA.dirFloats, guidingOffB.dirFloats);
  const guidingOff = guidingOffA;
  const guidingOn = await runRcGuiding(true, 0);
  const guidingDiff = diffFloat32(guidingOff.dirFloats, guidingOn.dirFloats);

  evidence.section11_4 = {
    rcBilinearMergedDiff,
    rcBilinearGiDiff,
    rcBilinearCanvasDiff,
    thinWallMergedDiff,
    thinWallCanvasDiff,
    rcNaiveCycles,
    rcFixedCycles,
    rcMotionOff,
    rcMotionFixed,
    rcGuidingOffHasP07f: guidingOff.passes.includes('P07f_RC_Cascade0'),
    rcGuidingOnHasP07f: guidingOn.passes.includes('P07f_RC_Cascade0'),
    rcGuidingOffHasP07g: guidingOff.passes.includes('P07g_RC_Cascade1'),
    rcGuidingOnHasP07g: guidingOn.passes.includes('P07g_RC_Cascade1'),
    restirSeed0Diff,
    guidingDiff,
    guidingOffStats: guidingOff.restirStats,
    guidingOnStats: guidingOn.restirStats,
  };

  check(
    '11.4 RC Bilinear Fix produces real signed delta on rc:Merged & IndirectDiffuseIrradiance (full + thin-wall closeup, finite)',
    rcBilinearMergedDiff.nonFinite === 0
      && rcBilinearGiDiff.nonFinite === 0
      && thinWallMergedDiff.nonFinite === 0
      && rcBilinearMergedDiff.maxAbsDiff > 0.005
      && rcBilinearGiDiff.maxAbsDiff > 0.002
      && thinWallMergedDiff.maxAbsDiff > 0.01,
    `fullMergedMaxAbs=${rcBilinearMergedDiff.maxAbsDiff} thinWallMaxAbs=${thinWallMergedDiff.maxAbsDiff} thinWallSigned=${thinWallMergedDiff.signedMeanDelta} naiveSMAPE=${rcNaiveCycles.smape} fixedSMAPE=${rcFixedCycles.smape}`,
  );
  check(
    '11.4 RC sub-probe anchor stabilization actively tracks camera motion (phaseX < 0 moving right, 0 when off) and keeps rc:Merged smooth',
    rcMotionOff.maxAbsPhaseX === 0
      && rcMotionFixed.maxAbsPhaseX > 0.05
      && rcMotionFixed.maxAbsPhaseX < 0.5
      && rcMotionFixed.phaseXSeries[0] < 0
      && rcMotionFixed.maxStepJump < 0.03,
    `offPhaseMax=${rcMotionOff.maxAbsPhaseX} onPhase=[${rcMotionFixed.phaseXSeries.join(',')}] jumpOff=${rcMotionOff.maxStepJump} jumpOn=${rcMotionFixed.maxStepJump}`,
  );
  check(
    '11.4 RCPG rcGuiding activates ONLY P07f_RC_Cascade0 (pruning P07g/h/i), preserves seedFrame=0 determinism & alters ss_restir DirectionalRadiance',
    !guidingOff.passes.includes('P07f_RC_Cascade0')
      && guidingOn.passes.includes('P07f_RC_Cascade0')
      && !guidingOn.passes.includes('P07g_RC_Cascade1')
      && restirSeed0Diff.maxAbsDiff === 0
      && guidingDiff.nonFinite === 0
      && guidingDiff.maxAbsDiff > 0.005,
    `p07f(off=${guidingOff.passes.includes('P07f_RC_Cascade0')},on=${guidingOn.passes.includes('P07f_RC_Cascade0')}) seed0Diff=${restirSeed0Diff.maxAbsDiff} dirMaxAbs=${guidingDiff.maxAbsDiff} meanOff=${guidingDiff.meanA} meanOn=${guidingDiff.meanB}`,
  );

  // =========================================================================
  // Final Zero-Error Gate (WebGPU Validation / Console / Page Errors)
  // =========================================================================
  const allErrors = [...errors, ...consoleErrors];
  check(
    'Chapter 11 zero WebGPU validation / browser console / page errors across all 4 subsystems',
    allErrors.length === 0,
    allErrors.length === 0 ? '0 errors' : `${allErrors.length} errors: ${allErrors.slice(0, 3).join(' | ')}`,
  );

  const summary = {
    generatedAt: new Date().toISOString(),
    passed: checks.filter((c) => c.ok).length,
    total: checks.length,
    allPassed: checks.every((c) => c.ok),
    errors: allErrors,
    checks,
    evidence,
  };
  await writeJson(OUT_FILE, summary);
  console.log(`\n[verify:chapter11] ${summary.passed}/${summary.total} checks passed -> ${OUT_FILE}`);
  if (!summary.allPassed) {
    process.exitCode = 1;
  }
} finally {
  await browser.close();
}
