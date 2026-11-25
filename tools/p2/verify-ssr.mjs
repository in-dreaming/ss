import path from 'node:path';
import sharp from 'sharp';
import { ROOT, writeJson } from '../cook/util.mjs';
import { captureCanvas, openRuntime } from './feature-probe.mjs';

/**
 * Chapter 5 (`docs/todo_features.md` §5.1–§5.3) GPU & raw-canvas evidence harness.
 *
 * Start the Vite dev server first: `pnpm dev` (port 5189).
 *
 * Every assertion pins deterministic frames via `setPaused(true) + stepFrame()`
 * and verifies SIGNED physical directions on real WebGPU render-target readback
 * AND raw-canvas (`renderer.domElement`) pixel regions:
 *   - §5.1 `hiz_ray_marching`:
 *       * 6-level Conservative Min/Max Hi-Z pyramid (`readHiZPyramid()`) odd-dimension
 *         preservation, sky-sentinel isolation (`minZ > 0`), monotone `maxZ` growth,
 *         zero NaN/Inf, plus `ConservativeHiZ` quarter-res contract;
 *       * `refl:HitBuffer` positive 3D `hitDistance` readback (`> 5 m` max);
 *       * Raw-canvas A/B (`hiZTracing: false` legacy 24-step vs `hiZTracing: true`
 *         7-level Hi-Z mip march + binary crossing refinement) proving venetian-blind
 *         horizontal scanline stripe elimination on `t05_lighting_lab` mirror floor.
 *   - §5.2 `specular_temporal_resolve`:
 *       * `P08_Specular -> P09_SpecularResolve -> P10_OpaqueCompose -> P16_HistoryCopy`
 *         active pass execution and `refl:SpecularHistory` GPU readback;
 *       * `reflection.historyMaxFrames` (`0` vs `24`) signed multi-frame step-response
 *         convergence lag (`0` jumps in 1 frame; `24` converges monotonically across frames);
 *       * Virtual hit-point reprojection (`virtualReprojection: true` vs `false`)
 *         reducing sideways-pan mirror parallax error against stationary ground truth.
 *   - §5.3a `parallax_reflection_probes`:
 *       * On-demand `P04e_ReflectionProbe` cubemap + 5-LOD octahedral prefilter bake
 *         (`bakeCount === 1`, zero steady-state re-bakes) with SSR OFF and black sky;
 *       * Both `box` and `sphere` Lagarde 2012 Parallax-Corrected Cubemap probes
 *         producing SIGNED left-RED (`ΔR > +80, ΔR > ΔB + 60`) and right-BLUE
 *         (`ΔB > +80, ΔB > ΔR + 60`) reflections on `lab_mirror_floor`;
 *       * Strict-screen isolation (`strict_screen` suppresses probe fallback).
 *   - §5.3b `planar_reflection`:
 *       * Contract rejection of `planarReflection: true` under `strict_screen`
 *         (`STRICT_SCREEN_PLANAR_REFLECTION`);
 *       * Off-frustum mirror recovery: when camera pitches down so `lab_screen_left/right`
 *         are 100% above the main frustum (`IndirectSpecularRadiance === 0`), enabling
 *         `planarReflection: true` (`planarHeight: 0.04`) clips sub-plane floor geometry
 *         and projects SIGNED left-RED (`ΔR > +60, ΔR > ΔB + 50`) and right-BLUE
 *         (`ΔB > +60, ΔB > ΔR + 50`) onto `lab_mirror_floor`.
 *
 * Output: `reports/p2/ssr-verification.json` + `reports/p2/captures/ssr-*.png`.
 */
const OUT = path.join(ROOT, 'reports', 'p2');
const CAPTURES = path.join(OUT, 'captures');
const checks = [];
const evidence = {};
const check = (name, ok, detail = '') => checks.push({ name, ok: ok === true, detail });
const r5 = (x) => Math.round(x * 100000) / 100000;

async function roiMean(file, x0f, y0f, x1f, y1f) {
  const { data, info } = await sharp(file).raw().toBuffer({ resolveWithObject: true });
  const W = info.width;
  const H = info.height;
  const C = info.channels;
  let r = 0;
  let g = 0;
  let b = 0;
  let n = 0;
  for (let y = Math.floor(H * y0f); y < Math.floor(H * y1f); y += 1) {
    for (let x = Math.floor(W * x0f); x < Math.floor(W * x1f); x += 1) {
      const i = (y * W + x) * C;
      r += data[i];
      g += data[i + 1];
      b += data[i + 2];
      n += 1;
    }
  }
  return [r5(r / n), r5(g / n), r5(b / n)];
}

async function roiError(fileA, fileB, x0f, y0f, x1f, y1f) {
  const a = await sharp(fileA).raw().toBuffer({ resolveWithObject: true });
  const b = await sharp(fileB).raw().toBuffer({ resolveWithObject: true });
  const W = a.info.width;
  const H = a.info.height;
  const C = a.info.channels;
  let sq = 0;
  let l1 = 0;
  let n = 0;
  for (let y = Math.floor(H * y0f); y < Math.floor(H * y1f); y += 1) {
    for (let x = Math.floor(W * x0f); x < Math.floor(W * x1f); x += 1) {
      const i = (y * W + x) * C;
      for (let c = 0; c < 3; c += 1) {
        const d = a.data[i + c] - b.data[i + c];
        sq += d * d;
        l1 += Math.abs(d);
        n += 1;
      }
    }
  }
  return { rmse: r5(Math.sqrt(sq / n)), l1: r5(l1 / n) };
}

async function columnStripeOscillation(file, xf, y0f, y1f, channel = 0) {
  const { data, info } = await sharp(file).raw().toBuffer({ resolveWithObject: true });
  const W = info.width;
  const H = info.height;
  const C = info.channels;
  const x = Math.floor(W * xf);
  let osc = 0;
  let prevDiff = 0;
  let dips = 0;
  for (let y = Math.floor(H * y0f) + 1; y < Math.floor(H * y1f); y += 1) {
    const v0 = data[(y * W + x) * C + channel];
    const v1 = data[((y - 1) * W + x) * C + channel];
    const d = v0 - v1;
    // Ignore 1-LSB smooth Fresnel quantization ticks (`|d| === 1`) after a real
    // silhouette edge; true venetian-blind stripes reverse by >= 2/255.
    if (Math.abs(d) >= 2 && d * prevDiff < -4.0) {
      osc += Math.abs(d - prevDiff);
      dips += 1;
    }
    if (Math.abs(d) >= 2) prevDiff = d;
  }
  return { osc: r5(osc), dips };
}

const { browser, page, errors } = await openRuntime({ viewport: { width: 1280, height: 720 } });

async function stepFrames(count = 1) {
  await page.evaluate(() => window.__P2_RUNTIME.setPaused(true));
  for (let i = 0; i < count; i += 1) {
    const before = await page.evaluate(() => window.__P2_RUNTIME.status().frameIndex);
    await page.evaluate(() => window.__P2_RUNTIME.stepFrame());
    await page.waitForFunction(
      (prev) => window.__P2_RUNTIME.status().frameIndex > prev,
      before,
      { timeout: 60000 },
    );
  }
}

async function loadSceneAndWait(sceneId) {
  await page.evaluate((id) => window.__P2_RUNTIME.setScene(id), sceneId);
  await page.waitForFunction(
    (id) => window.__P2_RUNTIME.status().sceneId === id && !window.__P2_RUNTIME.status().sceneLoading,
    sceneId,
    { timeout: 60000 },
  );
}

try {
  // =========================================================================
  // §5.1 — 6-level Min/Max ConservativeHiZ Pyramid & Hierarchical Mip March
  // =========================================================================
  await loadSceneAndWait('t05_lighting_lab');
  await page.evaluate(() => {
    const api = window.__P2_RUNTIME;
    const c = api.getConfig();
    api.setConfig({
      ...c,
      inputMode: 'strict_screen',
      lighting: {
        ...c.lighting,
        environmentDiffuse: false,
        environmentSpecular: false,
      },
      transport: {
        ...c.transport,
        missPolicy: 'zero_with_confidence',
        deepLayer: false,
        guardBandPixels: 0,
      },
      reflection: {
        ...c.reflection,
        enabled: true,
        scale: 1.0,
        hiZTracing: true,
        virtualReprojection: true,
        historyMaxFrames: 0,
        fallback: 'none',
        planarReflection: false,
      },
    });
    api.setInputMode('replay');
    api.setDebugSignal(null);
  });
  await stepFrames(2);

  const pyramid = await page.evaluate(() => window.__P2_RUNTIME.readHiZPyramid());
  const pooledHiZ = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('ConservativeHiZ'));
  const hitBuffer = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('refl:HitBuffer'));

  const expectedSizes = [
    [640, 360],
    [320, 180],
    [160, 90],
    [80, 45],
    [40, 23],
    [20, 12],
  ];
  const dimsMatch = pyramid.levels.length === 6
    && pyramid.levels.every((l, idx) => l.width === expectedSizes[idx][0] && l.height === expectedSizes[idx][1]);
  const finiteAll = pyramid.levels.every((l) => l.nanCount === 0 && l.infCount === 0);
  const minZPreserved = pyramid.levels.every(
    (l) => l.min[1] > 0.5 && Math.abs(l.min[1] - pyramid.levels[0].min[1]) < 1e-3,
  );
  const maxZMonotone = pyramid.levels.every(
    (l, idx) => idx === 0 || l.mean[2] + 1e-5 >= pyramid.levels[idx - 1].mean[2],
  );

  check(
    '5.1 ConservativeHiZ 6-level GPU readback preserves odd dimensions, excludes sky from minZ and grows maxZ monotonically',
    dimsMatch && finiteAll && minZPreserved && maxZMonotone && pooledHiZ.mean[3] > 0.99,
    JSON.stringify({
      levels: pyramid.levels.map((l) => ({
        mip: l.mipLevel,
        size: `${l.width}x${l.height}`,
        minZ: l.min[1],
        meanMaxZ: l.mean[2],
      })),
      pooledHiZMean: pooledHiZ.mean,
    }),
  );

  check(
    '5.1 P08_Specular refl:HitBuffer GPU readback outputs finite positive 3D hitDistance and confidence',
    hitBuffer.nanCount === 0
      && hitBuffer.infCount === 0
      && hitBuffer.mean[2] > 0.2
      && hitBuffer.max[2] > 5.0
      && hitBuffer.max[3] > 0.7,
    JSON.stringify({ mean: hitBuffer.mean, max: hitBuffer.max }),
  );

  async function captureSsrMarchVariant(hiZFlag, tag) {
    await page.evaluate((flag) => {
      const api = window.__P2_RUNTIME;
      const c = api.getConfig();
      api.setConfig({
        ...c,
        reflection: { ...c.reflection, enabled: true, hiZTracing: flag, historyMaxFrames: 0 },
      });
      api.setDebugSignal('IndirectSpecularRadiance');
    }, hiZFlag);
    await stepFrames(2);
    const specPng = path.join(CAPTURES, `ssr-5_1-spec-${tag}.png`);
    await captureCanvas(page, specPng);

    await page.evaluate(() => window.__P2_RUNTIME.setDebugSignal(null));
    await stepFrames(1);
    const finalPng = path.join(CAPTURES, `ssr-5_1-final-${tag}.png`);
    await captureCanvas(page, finalPng);

    return {
      specMaskOsc: await columnStripeOscillation(specPng, 0.72, 0.660, 0.711, 0),
      finalBlueOsc: await columnStripeOscillation(finalPng, 0.72, 0.660, 0.711, 2),
    };
  }

  const prevTaa = await page.evaluate(() => {
    const api = window.__P2_RUNTIME;
    const c = api.getConfig();
    const prev = c.post.taa;
    // Measure raw SSR march stripes directly without TAA Catmull-Rom ghosting
    // carrying legacy 24-step stripes across moving replay frames into the Hi-Z shot.
    api.setConfig({ ...c, post: { ...c.post, taa: false } });
    api.setDeterministicCapture(true, { seedFrame: 1 });
    return prev;
  });
  const marchLegacy = await captureSsrMarchVariant(false, 'legacy24');
  const marchHiZ = await captureSsrMarchVariant(true, 'hiz7');
  await page.evaluate((restoreTaa) => {
    const api = window.__P2_RUNTIME;
    const c = api.getConfig();
    api.setConfig({ ...c, post: { ...c.post, taa: restoreTaa } });
    api.setDeterministicCapture(false);
  }, prevTaa);
  evidence.hizPyramid = {
    levels: pyramid.levels,
    hitBuffer,
    marchLegacy,
    marchHiZ,
  };

  check(
    '5.1 Hi-Z mip ray marching raw-canvas A/B eliminates venetian-blind scanline stripes vs legacy 24-step march',
    marchLegacy.finalBlueOsc.dips >= 6
      && marchHiZ.finalBlueOsc.dips <= marchLegacy.finalBlueOsc.dips * 0.5
      && marchHiZ.finalBlueOsc.osc < marchLegacy.finalBlueOsc.osc * 0.30
      && marchHiZ.specMaskOsc.dips <= 2,
    JSON.stringify({ legacy: marchLegacy, hiZ: marchHiZ }),
  );

  // §5.1b — Overhanging panel silhouette underpass regression (user debug 2.png):
  // From a high-elevation oblique camera, rays reflected from the floor strip
  // directly beneath the overhanging screen (`y_world < 0.625 m` gap) pass BEHIND
  // the screen (`zRayMin > zScreen + 0.15 m`) and must NOT falsely hit its
  // silhouette back-wall (`hiZTracing: false` leaks grey/red/blue chunks into the
  // gap; `hiZTracing: true` keeps the underpass gap clean while rendering the
  // true lower mirror reflection intact).
  async function captureOverhangUnderpass(hiZFlag, tag) {
    await page.evaluate((flag) => {
      const api = window.__P2_RUNTIME;
      const c = api.getConfig();
      api.setConfig({
        ...c,
        fog: { ...c.fog, mode: 'off' },
        reflection: { ...c.reflection, enabled: true, scale: 1.0, hiZTracing: flag, historyMaxFrames: 0 },
      });
      api.setInputMode('live');
      api.setCamera({ position: [4.25, 4.35, 2.25], target: [3.2, 0.85, -3.2], fovDegrees: 45, near: 0.05, far: 1000 });
      api.setDebugSignal(null);
    }, hiZFlag);
    await stepFrames(2);
    const png = path.join(CAPTURES, `ssr-5_1-overhang-${tag}.png`);
    await captureCanvas(page, png);
    return {
      png,
      underpassGap: await roiMean(png, 0.34, 0.72, 0.62, 0.78),
      trueRedMirror: await roiMean(png, 0.35, 0.87, 0.48, 0.91),
      trueBlueMirror: await roiMean(png, 0.54, 0.89, 0.68, 0.93),
    };
  }

  const overhangLegacy = await captureOverhangUnderpass(false, 'legacy24');
  const overhangHiZ = await captureOverhangUnderpass(true, 'hiz7');
  // Restore default fog for subsequent stages.
  await page.evaluate(() => {
    const api = window.__P2_RUNTIME;
    const c = api.getConfig();
    api.setConfig({ ...c, fog: { ...c.fog, mode: 'froxel' } });
  });
  evidence.hizPyramid.overhangUnderpass = { legacy: overhangLegacy, hiZ: overhangHiZ };

  check(
    '5.1 Hi-Z interval crossing rejects overhanging-panel silhouette back-wall false hits (2.png regression) while preserving true mirror RGB',
    overhangHiZ.underpassGap[0] < 5
      && overhangHiZ.underpassGap[2] < 5
      && Math.abs(overhangHiZ.underpassGap[0] - overhangHiZ.underpassGap[2]) < 0.5
      && overhangLegacy.underpassGap[0] > overhangHiZ.underpassGap[0] * 2.2
      && overhangHiZ.trueRedMirror[0] > 140
      && overhangHiZ.trueBlueMirror[2] > 100,
    JSON.stringify({ legacyGap: overhangLegacy.underpassGap, hiZGap: overhangHiZ.underpassGap, trueRed: overhangHiZ.trueRedMirror, trueBlue: overhangHiZ.trueBlueMirror }),
  );

  // =========================================================================
  // §5.2 — P09_SpecularResolve: refl:SpecularHistory, historyMaxFrames & Virtual Reprojection
  // =========================================================================
  const passIds = await page.evaluate(
    () => (window.__P2_RUNTIME.status().lastTiming?.passes ?? []).map((p) => p.passId),
  );
  const idxP08 = passIds.indexOf('P08_Specular');
  const idxP09 = passIds.indexOf('P09_SpecularResolve');
  const idxP10 = passIds.indexOf('P10_OpaqueCompose');
  const idxP16 = passIds.indexOf('P16_HistoryCopy');

  await page.evaluate(() => {
    const api = window.__P2_RUNTIME;
    const c = api.getConfig();
    api.setConfig({
      ...c,
      reflection: { ...c.reflection, enabled: true, scale: 1.0, historyMaxFrames: 16, virtualReprojection: true },
    });
  });
  await stepFrames(4);
  const specHistStats = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('refl:SpecularHistory'));

  check(
    '5.2 specular temporal resolve executes P08 -> P09 -> P10 -> P16 and populates refl:SpecularHistory GPU signal',
    idxP08 >= 0 && idxP08 < idxP09 && idxP09 < idxP10 && idxP10 < idxP16
      && specHistStats.nanCount === 0
      && specHistStats.infCount === 0
      && specHistStats.mean[3] > 0.03,
    JSON.stringify({ order: [idxP08, idxP09, idxP10, idxP16], specHistoryMean: specHistStats.mean }),
  );

  async function measureHistoryHorizonStep(maxFrames) {
    await page.evaluate((n) => {
      const api = window.__P2_RUNTIME;
      const c = api.getConfig();
      api.setConfig({
        ...c,
        transport: { ...c.transport, backend: 'none' },
        post: { ...c.post, taa: false },
        reflection: { ...c.reflection, enabled: true, scale: 0.72, historyMaxFrames: n },
      });
      api.setInputMode('live');
      api.setCamera({ position: [2.9, 1.35, 2.2], target: [3.4, 0.35, -3.5], fovDegrees: 52, near: 0.05, far: 1000 });
    }, maxFrames);
    await stepFrames(10);
    const base = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('IndirectSpecularRadiance'));

    // Moderate upward step (within Weber + neighborhood box) on a locked camera without history reset.
    await page.evaluate((n) => {
      const api = window.__P2_RUNTIME;
      const c = api.getConfig();
      api.setConfig({
        ...c,
        transport: { ...c.transport, backend: 'none' },
        post: { ...c.post, taa: false },
        reflection: { ...c.reflection, enabled: true, scale: 1.0, historyMaxFrames: n },
      });
    }, maxFrames);
    await stepFrames(1);
    const f1 = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('IndirectSpecularRadiance'));
    await stepFrames(3);
    const f4 = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('IndirectSpecularRadiance'));
    await stepFrames(8);
    const f12 = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('IndirectSpecularRadiance'));
    return {
      base: base.mean[0],
      f1: f1.mean[0],
      f4: f4.mean[0],
      f12: f12.mean[0],
    };
  }

  const horizon0 = await measureHistoryHorizonStep(0);
  const horizon24 = await measureHistoryHorizonStep(24);

  check(
    '5.2 specular temporal resolve historyMaxFrames GPU readback shows instant jump at 0 and multi-frame exponential convergence at 24',
    Math.abs(horizon0.f12 - horizon0.f1) < 2e-4
      && horizon24.f1 > horizon24.base
      && horizon24.f4 > horizon24.f1
      && horizon24.f12 >= horizon24.f4
      && (horizon24.f12 - horizon24.f1) > 0.0003,
    JSON.stringify({ horizon0, horizon24 }),
  );

  // Virtual hit-point reprojection vs surface velocity under smooth sideways camera
  // translation (6 cm/frame over 5 frames = +24 cm pan). On a mirror at ~2.5 m reflecting
  // vertical panels ~3.8 m further away (d_virtual = 6.3 m), surface velocity moves 2.5x
  // too fast per frame (~22 px vs ~9 px), smearing across the narrow 4-px inter-panel bezel
  // where the 3x3 neighborhood carries BOTH red and blue variance, whereas virtual
  // hit-point reprojection tracks the reflected panels accurately!
  await page.evaluate(async () => {
    const api = window.__P2_RUNTIME;
    await api.setEnvironmentPreset('black');
    api.setSceneLights([]);
    const c = api.getConfig();
    api.setConfig({
      ...c,
      transport: { ...c.transport, backend: 'none' },
      post: { ...c.post, taa: false },
      lighting: { ...c.lighting, aoBackend: 'none', environmentDiffuse: false, environmentSpecular: false },
    });
  });

  async function captureSidewaysPan(tag, maxFrames, virtualOn) {
    const basePose = { position: [3.16, 0.82, 1.6], target: [3.16, 0.45, -1.99], fovDegrees: 56, near: 0.05, far: 1000 };
    await page.evaluate(([mf, vOn, pose]) => {
      const api = window.__P2_RUNTIME;
      api.setInputMode('live');
      api.setCamera(pose);
      const c = api.getConfig();
      api.setConfig({
        ...c,
        transport: { ...c.transport, backend: 'none' },
        post: { ...c.post, taa: false },
        reflection: {
          ...c.reflection,
          enabled: true,
          scale: 1.0,
          hiZTracing: true,
          historyMaxFrames: mf,
          virtualReprojection: vOn,
        },
      });
      api.setDebugSignal(null);
    }, [maxFrames, virtualOn, basePose]);
    await stepFrames(2); // settle SpecularHistory at basePose
    for (let k = 1; k <= 5; k += 1) {
      const dx = k * 0.06;
      await page.evaluate(([pose, offset]) => {
        window.__P2_RUNTIME.setCamera(
          {
            ...pose,
            position: [pose.position[0] + offset, pose.position[1], pose.position[2]],
            target: [pose.target[0] + offset, pose.target[1], pose.target[2]],
          },
          { preserveHistory: true },
        );
      }, [basePose, dx]);
      await stepFrames(1);
    }
    const outPng = path.join(CAPTURES, `ssr-5_2-pan-${tag}.png`);
    await captureCanvas(page, outPng);
    return outPng;
  }

  const panGroundTruth = await captureSidewaysPan('gt', 0, true);
  const panVirtualOn = await captureSidewaysPan('virtual-on', 48, true);
  const panSurfaceOnly = await captureSidewaysPan('surface-vel', 48, false);
  const errVirtual = await roiError(panVirtualOn, panGroundTruth, 0.35, 0.72, 0.65, 0.94);
  const errSurface = await roiError(panSurfaceOnly, panGroundTruth, 0.35, 0.72, 0.65, 0.94);

  evidence.specularResolve = {
    specHistStats,
    horizon0,
    horizon24,
    panParallaxError: { virtualOn: errVirtual, surfaceOnly: errSurface },
  };

  check(
    '5.2 virtual hit-point reprojection raw-canvas A/B reduces mirror parallax error under sideways camera translation vs surface velocity',
    errVirtual.l1 < errSurface.l1 && errVirtual.rmse < errSurface.rmse,
    JSON.stringify({ virtualOn: errVirtual, surfaceOnly: errSurface }),
  );

  // =========================================================================
  // §5.3a — Box & Sphere Parallax-Corrected Local Reflection Probes
  // =========================================================================
  await page.evaluate(async () => {
    const api = window.__P2_RUNTIME;
    await api.setEnvironmentPreset('black');
    api.setSceneLights([]);
    const c = api.getConfig();
    api.setConfig({
      ...c,
      inputMode: 'presentation',
      transport: { ...c.transport, backend: 'none' },
      lighting: { ...c.lighting, aoBackend: 'none', environmentDiffuse: false, environmentSpecular: false },
      reflection: {
        ...c.reflection,
        enabled: false,
        fallback: 'none',
        planarReflection: false,
        planarHeight: 0.04,
      },
    });
    api.setInputMode('live');
    api.setCamera({ position: [3.4, 1.45, 1.2], target: [3.4, 0.04, -0.5], fovDegrees: 32, near: 0.05, far: 1000 });
  });
  await stepFrames(2);
  const probeOffClear = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('ClearOpaqueHDR'));
  const probeOffPng = path.join(CAPTURES, 'ssr-5_3-probe-off.png');
  await captureCanvas(page, probeOffPng);
  const baseLeftRoi = await roiMean(probeOffPng, 0.20, 0.25, 0.46, 0.75);
  const baseRightRoi = await roiMean(probeOffPng, 0.54, 0.25, 0.80, 0.75);

  const pccResults = {};
  for (const shape of ['box', 'sphere']) {
    await page.evaluate((sh) => {
      const api = window.__P2_RUNTIME;
      api.setReflectionProbes([
        {
          id: `lab_mirror_${sh}`,
          shape: sh,
          center: [3.4, 1.1, -1.0],
          halfExtents: [1.8, 1.3, 1.0],
          radius: 2.0,
          capturePosition: [3.4, 1.1, -0.7],
          intensity: 3.0,
          blendDistance: 0.25,
        },
      ]);
      const c = api.getConfig();
      api.setConfig({
        ...c,
        inputMode: 'presentation',
        reflection: { ...c.reflection, enabled: false, fallback: 'probe', planarReflection: false },
      });
    }, shape);
    await stepFrames(1);
    const bakeAfter1 = await page.evaluate(() => window.__P2_RUNTIME.readReflectionProbes());
    await stepFrames(3);
    const bakeAfter4 = await page.evaluate(() => window.__P2_RUNTIME.readReflectionProbes());
    const clearOn = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('ClearOpaqueHDR'));
    const outPng = path.join(CAPTURES, `ssr-5_3-probe-${shape}.png`);
    await captureCanvas(page, outPng);
    const onLeft = await roiMean(outPng, 0.20, 0.25, 0.46, 0.75);
    const onRight = await roiMean(outPng, 0.54, 0.25, 0.80, 0.75);
    pccResults[shape] = {
      bakeAfter1: bakeAfter1.bakeCount,
      bakeAfter4: bakeAfter4.bakeCount,
      dirtyAfterBake: bakeAfter4.dirty,
      atlasMean: bakeAfter4.atlas.mean,
      clearMean: clearOn.mean,
      dLeftRGB: onLeft.map((v, idx) => r5(v - baseLeftRoi[idx])),
      dRightRGB: onRight.map((v, idx) => r5(v - baseRightRoi[idx])),
    };
  }

  check(
    '5.3 parallax-corrected probe P04e bakes refl:ProbeAtlas on demand with zero steady-state re-bakes on GPU readback',
    pccResults.box.bakeAfter1 === pccResults.box.bakeAfter4
      && pccResults.sphere.bakeAfter1 === pccResults.sphere.bakeAfter4
      && pccResults.sphere.bakeAfter1 === pccResults.box.bakeAfter1 + 1
      && pccResults.box.dirtyAfterBake === false
      && pccResults.box.atlasMean[0] > 0.001,
    JSON.stringify({
      boxBakes: [pccResults.box.bakeAfter1, pccResults.box.bakeAfter4],
      sphereBakes: [pccResults.sphere.bakeAfter1, pccResults.sphere.bakeAfter4],
      atlasMean: pccResults.box.atlasMean,
    }),
  );

  check(
    '5.3 Box and Sphere parallax-corrected probe raw-canvas A/B adds SIGNED left-RED and right-BLUE mirror reflections with SSR off',
    pccResults.box.dLeftRGB[0] > 80
      && pccResults.box.dLeftRGB[0] > pccResults.box.dLeftRGB[2] + 60
      && pccResults.box.dRightRGB[2] > 80
      && pccResults.box.dRightRGB[2] > pccResults.box.dRightRGB[0] + 60
      && pccResults.sphere.dLeftRGB[0] > 80
      && pccResults.sphere.dLeftRGB[0] > pccResults.sphere.dLeftRGB[2] + 60
      && pccResults.sphere.dRightRGB[2] > 80
      && pccResults.sphere.dRightRGB[2] > pccResults.sphere.dRightRGB[0] + 60
      && pccResults.box.clearMean[0] > probeOffClear.mean[0] + 0.02,
    JSON.stringify({ box: pccResults.box, sphere: pccResults.sphere }),
  );

  // =========================================================================
  // §5.3b — Optional Planar Mirror/Water Reflection (`P07d_PlanarReflection`)
  // =========================================================================
  const strictPlanarRejection = await page.evaluate(() => {
    const api = window.__P2_RUNTIME;
    const c = api.getConfig();
    try {
      api.setConfig({
        ...c,
        inputMode: 'strict_screen',
        lighting: {
          ...c.lighting,
          environmentDiffuse: false,
          environmentSpecular: false,
        },
        transport: {
          ...c.transport,
          missPolicy: 'zero_with_confidence',
          deepLayer: false,
          guardBandPixels: 0,
        },
        reflection: { ...c.reflection, enabled: true, fallback: 'none', planarReflection: true },
      });
      return 'ACCEPTED_UNEXPECTEDLY';
    } catch (err) {
      return String(err?.message ?? err);
    }
  });

  check(
    '5.3 planar reflection enforces STRICT_SCREEN_PLANAR_REFLECTION rejection and binds zero GPU signal when disabled',
    /STRICT_SCREEN_PLANAR_REFLECTION/.test(strictPlanarRejection),
    strictPlanarRejection,
  );

  // Restore presentation + SSR ON + fallback 'none' + planar OFF at the steep down-pitched
  // camera where lab_screen_left/right (y in [0.75, 2.05]) are 100% ABOVE the main frustum!
  await page.evaluate(() => {
    const api = window.__P2_RUNTIME;
    const c = api.getConfig();
    api.setConfig({
      ...c,
      inputMode: 'presentation',
      reflection: {
        ...c.reflection,
        enabled: true,
        fallback: 'none',
        planarReflection: false,
        planarHeight: 0.04,
      },
    });
    api.setInputMode('live');
    api.setCamera({ position: [3.4, 1.45, 1.2], target: [3.4, 0.04, -0.5], fovDegrees: 32, near: 0.05, far: 1000 });
  });
  await stepFrames(2);
  const offFrustumSsr = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('IndirectSpecularRadiance'));
  const planarDisabledRt = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('refl:PlanarReflection'));
  const planarOffClear = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('ClearOpaqueHDR'));
  const planarOffPng = path.join(CAPTURES, 'ssr-5_3-planar-off.png');
  await captureCanvas(page, planarOffPng);

  await page.evaluate(() => {
    const api = window.__P2_RUNTIME;
    const c = api.getConfig();
    api.setConfig({
      ...c,
      inputMode: 'presentation',
      reflection: {
        ...c.reflection,
        enabled: true,
        fallback: 'none',
        planarReflection: true,
        planarHeight: 0.04,
      },
    });
  });
  await stepFrames(2);
  const planarEnabledRt = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('refl:PlanarReflection'));
  const planarOnClear = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('ClearOpaqueHDR'));
  const planarOnPng = path.join(CAPTURES, 'ssr-5_3-planar-on.png');
  await captureCanvas(page, planarOnPng);

  const pOffL = await roiMean(planarOffPng, 0.20, 0.25, 0.46, 0.75);
  const pOnL = await roiMean(planarOnPng, 0.20, 0.25, 0.46, 0.75);
  const pOffR = await roiMean(planarOffPng, 0.54, 0.25, 0.80, 0.75);
  const pOnR = await roiMean(planarOnPng, 0.54, 0.25, 0.80, 0.75);
  const dPlanarLeft = pOnL.map((v, idx) => r5(v - pOffL[idx]));
  const dPlanarRight = pOnR.map((v, idx) => r5(v - pOffR[idx]));

  evidence.probesAndPlanar = {
    pccResults,
    strictPlanarRejection,
    offFrustumSsrMean: offFrustumSsr.mean,
    planarDisabledRtMean: planarDisabledRt.mean,
    planarEnabledRtMean: planarEnabledRt.mean,
    dPlanarLeft,
    dPlanarRight,
  };

  check(
    '5.3 planar reflection P07d raw-canvas A/B recovers SIGNED off-frustum left-RED and right-BLUE mirror reflection when SSR GPU readback is zero',
    offFrustumSsr.max[0] < 1e-4
      && planarDisabledRt.max[3] === 0
      && planarEnabledRt.mean[0] > 0.02
      && planarEnabledRt.mean[2] > 0.02
      && planarEnabledRt.mean[3] > 0.1 && planarEnabledRt.mean[3] < 0.85
      && planarOnClear.mean[0] > planarOffClear.mean[0] * 1.8
      && dPlanarLeft[0] > 60 && dPlanarLeft[0] > dPlanarLeft[2] + 50
      && dPlanarRight[2] > 60 && dPlanarRight[2] > dPlanarRight[0] + 50,
    JSON.stringify({
      offFrustumSsrMean: offFrustumSsr.mean,
      planarDisabledRt: planarDisabledRt.mean,
      planarEnabledRt: planarEnabledRt.mean,
      dPlanarLeft,
      dPlanarRight,
    }),
  );

  check(
    'Chapter-5 SSR browser session emitted zero console or WebGPU validation errors',
    errors.length === 0,
    errors.join('; ') || 'clean',
  );
} finally {
  await browser.close();
}

const ok = errors.length === 0 && checks.length >= 9 && checks.every((c) => c.ok);
const report = {
  checkedAtUTC: new Date().toISOString(),
  ok,
  passed: checks.filter((c) => c.ok).length,
  failed: checks.filter((c) => !c.ok).length,
  total: checks.length,
  errors,
  checks,
  evidence,
};

await writeJson(path.join(OUT, 'ssr-verification.json'), report);
console.log('[verify:ssr]', JSON.stringify({
  ok: report.ok,
  passed: report.passed,
  failed: report.failed,
  total: report.total,
  errors: report.errors,
}, null, 2));
if (!ok) {
  for (const failedCheck of checks.filter((c) => !c.ok)) {
    console.error('  FAIL:', failedCheck.name, '->', failedCheck.detail);
  }
  process.exit(1);
}
