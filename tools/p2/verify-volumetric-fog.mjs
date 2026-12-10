import path from 'node:path';
import sharp from 'sharp';
import { ROOT, writeJson } from '../cook/util.mjs';
import {
  captureCanvas, diff, openRuntime, signedDiff,
} from './feature-probe.mjs';

/**
 * Chapter 4 (`docs/todo_features.md` §4.1-§4.5 & T10-T12) SIGNED WebGPU harness.
 *
 * Start the Vite dev server first: `pnpm dev` (port 5189).
 *
 * Proves every §4 requirement on real Chrome/WebGPU via:
 *  (a) real 3D Storage3DTexture compute GPU readback (`readFroxelStats()`),
 *      RenderTarget readback (`readSignalStats('fog:TransmittanceTauS')`,
 *      `readSignalStats('fsss:TransparentScatter')`, `FogPrefix`, `FoggedHDR`), and
 *  (b) per-pixel SIGNED A/B and ROI chromaticity on raw canvas (`captureImage`).
 *
 * Output: reports/p2/volumetric-fog-verification.json + captures/vol-*.png
 */
const OUT = path.join(ROOT, 'reports', 'p2');
const CAPTURES = path.join(OUT, 'captures');
const checks = [];
const evidence = {};
const check = (name, ok, detail = '') => checks.push({ name, ok: ok === true, detail: String(detail) });
const r4 = (x) => Math.round(x * 10000) / 10000;
const vecLuma = (v) => v[0] * 0.2126 + v[1] * 0.7152 + v[2] * 0.0722;

const { browser, page, errors } = await openRuntime({ viewport: { width: 960, height: 540 } });

async function stepFrames(count = 4) {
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

async function patchConfig(patch) {
  await page.evaluate((p) => {
    const api = window.__P2_RUNTIME;
    const cur = api.getConfig();
    api.setConfig({
      ...cur,
      ...(p.top ?? {}),
      lighting: { ...cur.lighting, ...(p.lighting ?? {}) },
      transport: { ...cur.transport, ...(p.transport ?? {}) },
      reflection: { ...cur.reflection, ...(p.reflection ?? {}) },
      fog: { ...cur.fog, ...(p.fog ?? {}) },
      fsss: { ...cur.fsss, ...(p.fsss ?? {}) },
      transparency: { ...cur.transparency, ...(p.transparency ?? {}) },
      post: { ...cur.post, ...(p.post ?? {}) },
    });
  }, patch);
}

async function setCamera(position, target, fovDegrees = 54) {
  await page.evaluate(({ position: p, target: t, fovDegrees: f }) => {
    window.__P2_RUNTIME.setCamera({
      position: p,
      target: t,
      fovDegrees: f,
      near: 0.05,
      far: 120,
    });
  }, { position, target, fovDegrees });
}

async function roiMean(file, rx0, ry0, rx1, ry1) {
  const { data, info } = await sharp(file).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  const x0 = Math.max(0, Math.floor(info.width * rx0));
  const y0 = Math.max(0, Math.floor(info.height * ry0));
  const x1 = Math.min(info.width, Math.ceil(info.width * rx1));
  const y1 = Math.min(info.height, Math.ceil(info.height * ry1));
  let r = 0; let g = 0; let b = 0; let n = 0;
  for (let y = y0; y < y1; y += 1) {
    for (let x = x0; x < x1; x += 1) {
      const i = (y * info.width + x) * 4;
      r += data[i];
      g += data[i + 1];
      b += data[i + 2];
      n += 1;
    }
  }
  const inv = n > 0 ? 1 / n : 0;
  return {
    r: r4(r * inv),
    g: r4(g * inv),
    b: r4(b * inv),
    luma: r4((r * 0.2126 + g * 0.7152 + b * 0.0722) * inv),
    pixels: n,
  };
}

try {
  // Freeze sub-pixel Halton projection jitter so static volumetric/FSSS raw-canvas
  // A/B comparisons measure pure medium/scattering deltas without sub-pixel edge noise.
  await page.evaluate(() => window.__P2_RUNTIME.setDeterministicCapture(true, { seedFrame: 1 }));
  // ------------------------------------------------------------------------
  // 0. T01 startup verification: local_fog_box voxelized into 3D Froxel
  // ------------------------------------------------------------------------
  await stepFrames(4);
  const t01Stats = await page.evaluate(() => window.__P2_RUNTIME.readFroxelStats());
  evidence.t01Default = t01Stats;
  check(
    '§4.2 T01 local_fog_box voxelized into 3D Froxel volume (no screen-space alpha box)',
    t01Stats.activeLocalVolumes === 1 && t01Stats.nanCount === 0 && t01Stats.gridZ === 24,
    `volumes=${t01Stats.activeLocalVolumes}, grid=${t01Stats.gridX}x${t01Stats.gridY}x${t01Stats.gridZ}, nan=${t01Stats.nanCount}`,
  );

  // ------------------------------------------------------------------------
  // 1. Switch to `t12_volumetric_lab` & capture hero showcase
  // ------------------------------------------------------------------------
  await page.evaluate(() => window.__P2_RUNTIME.setScene('t12_volumetric_lab'));
  await patchConfig({
    top: { inputMode: 'strict_screen' },
    lighting: {
      environmentDiffuse: false,
      environmentSpecular: false,
      shadowMaps: true,
      shadowCascades: 4,
      shadowFilter: 'pcf',
      localShadowBudget: 4,
    },
    transport: {
      missPolicy: 'zero_with_confidence',
    },
    reflection: {
      fallback: 'none',
    },
    fog: {
      mode: 'froxel',
      tilePixels: 8,
      depthSlices: 48,
      historyMaxFrames: 8,
      maxDistanceMeters: 28,
      transmittance: 'rgb',
      scatterOpticalDepth: true,
      lightInscatter: true,
    },
    fsss: {
      enabled: true,
      variant: 'paper_b',
      strength: 0.72,
      spreadScreenFraction: 0.025,
      scale: 0.35,
      mipLevels: 5,
      opticalDepthPower: 1.0,
      transparentSources: true,
    },
    transparency: {
      mode: 'avboit',
      particles: false,
      particlePreset: 'off',
    },
    post: {
      bloom: false,
      autoExposure: false,
    },
  });
  await stepFrames(8);
  const heroPng = path.join(CAPTURES, 'vol-t12-overview.png');
  await captureCanvas(page, heroPng);
  const statsFine = await page.evaluate(() => window.__P2_RUNTIME.readFroxelStats());
  evidence.gridFine = statsFine;

  // ------------------------------------------------------------------------
  // §4.4a Configurable 3D Storage3DTexture dimensions (`tilePixels` & `depthSlices`)
  // ------------------------------------------------------------------------
  await patchConfig({ fog: { tilePixels: 16, depthSlices: 24 } });
  await stepFrames(3);
  const statsCoarse = await page.evaluate(() => window.__P2_RUNTIME.readFroxelStats());
  evidence.gridCoarse = statsCoarse;
  check(
    '§4.4a Real 3D Storage3DTexture dynamically resizes with fog.tilePixels & fog.depthSlices',
    statsFine.gridX === Math.ceil(960 / 8)
      && statsFine.gridY === Math.ceil(540 / 8)
      && statsFine.gridZ === 48
      && statsCoarse.gridX === Math.ceil(960 / 16)
      && statsCoarse.gridY === Math.ceil(540 / 16)
      && statsCoarse.gridZ === 24
      && statsFine.nanCount === 0
      && statsCoarse.nanCount === 0,
    `fine=${statsFine.gridX}x${statsFine.gridY}x${statsFine.gridZ}, coarse=${statsCoarse.gridX}x${statsCoarse.gridY}x${statsCoarse.gridZ}, nan=${statsFine.nanCount}/${statsCoarse.nanCount}`,
  );

  // ------------------------------------------------------------------------
  // §4.1 Volumetric Shadow Sampling (CSM + Local Atlas), Off-screen Spotlight & HG Phase
  // ------------------------------------------------------------------------
  await setCamera([-0.8, 2.0, 2.2], [-3.4, 1.9, -4.4], 54);
  await patchConfig({
    lighting: { shadowMaps: true, shadowCascades: 4, localShadowBudget: 4 },
    fog: {
      mode: 'froxel',
      tilePixels: 8,
      depthSlices: 48,
      historyMaxFrames: 0,
      maxDistanceMeters: 24,
      transmittance: 'rgb',
      lightInscatter: true,
    },
    fsss: { enabled: false, variant: 'off', transparentSources: false },
  });
  await page.evaluate(() => {
    window.__P2_RUNTIME.setGlobalFogMedium({
      density: 0.09,
      albedo: [0.92, 0.92, 0.92],
      phaseG: 0.65,
      sunScatterGain: 0.85,
      ambientScatterGain: 0.12,
    });
  });
  await stepFrames(4);
  const godRaysShadowOnPng = path.join(CAPTURES, 'vol-godrays-shadow-on.png');
  await captureCanvas(page, godRaysShadowOnPng);
  const godRaysOnStats = await page.evaluate(() => window.__P2_RUNTIME.readFroxelStats());

  await patchConfig({ lighting: { shadowMaps: false } });
  await stepFrames(4);
  const godRaysShadowOffPng = path.join(CAPTURES, 'vol-godrays-shadow-off.png');
  await captureCanvas(page, godRaysShadowOffPng);
  const godRaysOffStats = await page.evaluate(() => window.__P2_RUNTIME.readFroxelStats());
  const godRaysShadowDiff = await signedDiff(godRaysShadowOffPng, godRaysShadowOnPng);
  const godRaysShadowMad = await diff(godRaysShadowOffPng, godRaysShadowOnPng);
  evidence.godRaysShadow = {
    on: { qMean: godRaysOnStats.qMean, qSpreadContrast: godRaysOnStats.qSpreadContrast },
    off: { qMean: godRaysOffStats.qMean, qSpreadContrast: godRaysOffStats.qSpreadContrast },
    canvasDiff: godRaysShadowDiff,
    canvasMad: r4(godRaysShadowMad.meanAbsDiff),
  };
  check(
    '§4.1a Volumetric shadow sampling (CSM + local shadow atlas) carves God Ray shafts into 3D Froxel',
    vecLuma(godRaysOnStats.qMean) < vecLuma(godRaysOffStats.qMean) - 0.005
      && godRaysOnStats.qSpreadContrast > godRaysOffStats.qSpreadContrast
      && godRaysShadowDiff.meanSigned < -2.0
      && godRaysShadowMad.meanAbsDiff > 2.0,
    `qLuma on=${r4(vecLuma(godRaysOnStats.qMean))} vs off=${r4(vecLuma(godRaysOffStats.qMean))}, contrast=${r4(godRaysOnStats.qSpreadContrast)} vs ${r4(godRaysOffStats.qSpreadContrast)}, signed=${r4(godRaysShadowDiff.meanSigned)}, mAD=${r4(godRaysShadowMad.meanAbsDiff)}`,
  );

  // Restore shadowMaps=true; test OFF-SCREEN spotlight (`vol_offscreen_spot` at [-6.9, 3.1, -4.4])
  await patchConfig({ lighting: { shadowMaps: true } });
  await stepFrames(3);
  const offscreenSpotOnStats = await page.evaluate(() => window.__P2_RUNTIME.readFroxelStats());
  const offscreenSpotOnPng = path.join(CAPTURES, 'vol-offscreen-spot-on.png');
  await captureCanvas(page, offscreenSpotOnPng);

  await page.evaluate(() => {
    window.__P2_RUNTIME.setSceneLights([]);
  });
  await stepFrames(3);
  const offscreenSpotOffStats = await page.evaluate(() => window.__P2_RUNTIME.readFroxelStats());
  const offscreenSpotOffPng = path.join(CAPTURES, 'vol-offscreen-spot-off.png');
  await captureCanvas(page, offscreenSpotOffPng);
  const offscreenSpotDiff = await signedDiff(offscreenSpotOffPng, offscreenSpotOnPng);
  evidence.offscreenSpot = {
    qLumaOn: r4(vecLuma(offscreenSpotOnStats.qMean)),
    qLumaOff: r4(vecLuma(offscreenSpotOffStats.qMean)),
    canvasSignedMean: offscreenSpotDiff.meanSigned,
    brighterFrac: offscreenSpotDiff.brighter,
  };
  check(
    '§4.1b Off-screen spotlight injects volumetric God Ray beam even when emitter is outside frustum',
    vecLuma(offscreenSpotOnStats.qMean) > vecLuma(offscreenSpotOffStats.qMean) + 0.004
      && offscreenSpotDiff.meanSigned > 0.35,
    `qLuma on=${r4(vecLuma(offscreenSpotOnStats.qMean))} vs off=${r4(vecLuma(offscreenSpotOffStats.qMean))}, signedCanvas=+${r4(offscreenSpotDiff.meanSigned)}`,
  );

  // Restore scene lights; test Henyey-Greenstein phase anisotropy (g=+0.72 vs g=-0.35)
  await page.evaluate(() => {
    window.__P2_RUNTIME.setSceneLights(null);
    window.__P2_RUNTIME.setGlobalFogMedium({
      density: 0.09,
      albedo: [0.92, 0.92, 0.92],
      phaseG: 0.72,
      sunScatterGain: 0.95,
      ambientScatterGain: 0.08,
    });
  });
  await stepFrames(3);
  const hgForward = await page.evaluate(() => window.__P2_RUNTIME.readFroxelStats());
  await page.evaluate(() => {
    window.__P2_RUNTIME.setGlobalFogMedium({
      density: 0.09,
      albedo: [0.92, 0.92, 0.92],
      phaseG: -0.35,
      sunScatterGain: 0.95,
      ambientScatterGain: 0.08,
    });
  });
  await stepFrames(3);
  const hgBack = await page.evaluate(() => window.__P2_RUNTIME.readFroxelStats());
  evidence.hgPhase = {
    forwardQLuma: r4(vecLuma(hgForward.qMean)),
    backQLuma: r4(vecLuma(hgBack.qMean)),
    forwardScatter: r4(vecLuma(hgForward.scatterMean)),
    backScatter: r4(vecLuma(hgBack.scatterMean)),
  };
  check(
    '§4.1c Henyey-Greenstein phase function boosts forward-scattered radiance when looking toward light',
    vecLuma(hgForward.qMean) > vecLuma(hgBack.qMean) * 1.35
      && vecLuma(hgForward.scatterMean) > vecLuma(hgBack.scatterMean) * 1.25,
    `qLuma fwd=${r4(vecLuma(hgForward.qMean))} vs back=${r4(vecLuma(hgBack.qMean))}, scatter fwd=${r4(vecLuma(hgForward.scatterMean))} vs back=${r4(vecLuma(hgBack.scatterMean))}`,
  );

  // ------------------------------------------------------------------------
  // §4.2 Order-Independent Local Fog Volumes (Box + Sphere + 3D Noise Cloud)
  // ------------------------------------------------------------------------
  await setCamera([0.0, 1.85, 5.8], [0.0, 1.35, -3.6], 54);
  await page.evaluate(() => {
    window.__P2_RUNTIME.setGlobalFogMedium({
      density: 0.015,
      albedo: [0.85, 0.85, 0.85],
      phaseG: 0.5,
      sunScatterGain: 0.65,
      ambientScatterGain: 0.45,
    });
  });
  const testVolumes = [
    {
      id: 'v_box',
      kind: 'box',
      center: [-0.4, 1.35, -3.2],
      halfExtents: [1.5, 1.1, 1.8],
      falloff: 0.25,
      sigmaA: [0.02, 0.05, 0.11],
      sigmaS: [0.09, 0.07, 0.04],
      emission: [0.02, 0.01, 0.005],
      phaseG: 0.6,
    },
    {
      id: 'v_sphere',
      kind: 'sphere',
      center: [0.35, 1.4, -3.6],
      halfExtents: [1.4, 1.1, 1.4],
      falloff: 0.3,
      sigmaA: [0.09, 0.03, 0.02],
      sigmaS: [0.05, 0.09, 0.12],
      emission: [0.008, 0.022, 0.032],
      phaseG: 0.35,
    },
    {
      id: 'v_noise',
      kind: 'noise_box',
      center: [0.0, 1.6, -4.0],
      halfExtents: [2.2, 1.2, 2.0],
      falloff: 0.25,
      sigmaA: [0.01, 0.015, 0.02],
      sigmaS: [0.08, 0.085, 0.09],
      phaseG: 0.52,
      noiseScale: 2.0,
      noiseContrast: 0.9,
    },
  ];
  await page.evaluate((vols) => window.__P2_RUNTIME.setLocalFogVolumes(vols), testVolumes);
  await stepFrames(3);
  const volOrderAPng = path.join(CAPTURES, 'vol-local-order-a.png');
  await captureCanvas(page, volOrderAPng);
  const volOrderAStats = await page.evaluate(() => window.__P2_RUNTIME.readFroxelStats());

  await page.evaluate((vols) => window.__P2_RUNTIME.setLocalFogVolumes([...vols].reverse()), testVolumes);
  await stepFrames(3);
  const volOrderBPng = path.join(CAPTURES, 'vol-local-order-b.png');
  await captureCanvas(page, volOrderBPng);
  const volOrderBStats = await page.evaluate(() => window.__P2_RUNTIME.readFroxelStats());
  const volPermDiff = await diff(volOrderAPng, volOrderBPng);

  await page.evaluate(() => window.__P2_RUNTIME.setLocalFogVolumes([]));
  await stepFrames(3);
  const volEmptyPng = path.join(CAPTURES, 'vol-local-empty.png');
  await captureCanvas(page, volEmptyPng);
  const volEmptyStats = await page.evaluate(() => window.__P2_RUNTIME.readFroxelStats());
  const volPresenceDiff = await diff(volEmptyPng, volOrderAPng);

  const sigmaDelta = Math.abs(volOrderAStats.sigmaSMean - volOrderBStats.sigmaSMean);
  const scatterDelta = Math.abs(vecLuma(volOrderAStats.scatterMean) - vecLuma(volOrderBStats.scatterMean));
  evidence.localVolumes = {
    orderA: { sigmaSMean: volOrderAStats.sigmaSMean, sigmaSMax: volOrderAStats.sigmaSMax, scatterLuma: r4(vecLuma(volOrderAStats.scatterMean)) },
    orderB: { sigmaSMean: volOrderBStats.sigmaSMean, sigmaSMax: volOrderBStats.sigmaSMax, scatterLuma: r4(vecLuma(volOrderBStats.scatterMean)) },
    empty: { sigmaSMean: volEmptyStats.sigmaSMean, sigmaSMax: volEmptyStats.sigmaSMax, scatterLuma: r4(vecLuma(volEmptyStats.scatterMean)) },
    permCanvasMad: r4(volPermDiff.meanAbsDiff),
    presenceCanvasMad: r4(volPresenceDiff.meanAbsDiff),
  };
  check(
    '§4.2 Local fog volumes (box/sphere/3D noise) voxelize additively & strictly order-independently',
    volOrderAStats.activeLocalVolumes === 3
      && volOrderAStats.sigmaSMax > volEmptyStats.sigmaSMax * 4.0
      && volOrderAStats.sigmaSMean > volEmptyStats.sigmaSMean * 1.04
      && volPresenceDiff.meanAbsDiff > 1.2
      && sigmaDelta < 1e-4
      && scatterDelta < 1e-4
      && volPermDiff.meanAbsDiff < 0.05,
    `sigmaSMax 3vols=${r4(volOrderAStats.sigmaSMax)} vs 0vols=${r4(volEmptyStats.sigmaSMax)}, presence mAD=${r4(volPresenceDiff.meanAbsDiff)}, perm delta sigma=${r4(sigmaDelta)} canvas mAD=${r4(volPermDiff.meanAbsDiff)}`,
  );

  // ------------------------------------------------------------------------
  // §4.3 3D World-Space Temporal Reprojection + Revision Auto-Reset
  // ------------------------------------------------------------------------
  await page.evaluate((vols) => window.__P2_RUNTIME.setLocalFogVolumes(vols), testVolumes);
  await patchConfig({ fog: { historyMaxFrames: 0 } });
  await stepFrames(3);
  const tempOffStats = await page.evaluate(() => window.__P2_RUNTIME.readFroxelStats());

  await patchConfig({ fog: { historyMaxFrames: 12 } });
  await stepFrames(10);
  const tempOnStats = await page.evaluate(() => window.__P2_RUNTIME.readFroxelStats());
  evidence.temporalReuse = {
    off: { alpha: tempOffStats.historyAlpha, reuse: tempOffStats.temporalReuseMean },
    on: { alpha: tempOnStats.historyAlpha, reuse: tempOnStats.temporalReuseMean },
  };
  check(
    '§4.3a 3D world-space temporal reprojection accumulates history smoothly when historyMaxFrames > 0',
    tempOffStats.historyAlpha === 0
      && tempOffStats.temporalReuseMean === 0
      && tempOnStats.historyAlpha > 0.85
      && tempOnStats.temporalReuseMean > 0.5,
    `off(alpha=${r4(tempOffStats.historyAlpha)}, reuse=${r4(tempOffStats.temporalReuseMean)}) vs on(alpha=${r4(tempOnStats.historyAlpha)}, reuse=${r4(tempOnStats.temporalReuseMean)})`,
  );

  // Auto-reset on lightingRevision: bright burst -> sudden light cut -> 1-frame check!
  const brightLight = [
    {
      id: 'temp_flash',
      kind: 'point',
      enabled: true,
      intensity: 750,
      color: [1.0, 0.85, 0.65],
      position: [0.0, 2.2, -3.5],
      range: 42,
    },
  ];
  await patchConfig({ fog: { historyMaxFrames: 24 } });
  // Arm A: auto-reset ENABLED (production path)
  await page.evaluate((l) => {
    window.__P2_RUNTIME.setFogAutoReset(true);
    window.__P2_RUNTIME.setSceneLights(l);
  }, brightLight);
  await stepFrames(10);
  const beforeCutLightRev = await page.evaluate(() => window.__P2_RUNTIME.status().lightingRevision);
  await page.evaluate(() => window.__P2_RUNTIME.setSceneLights([]));
  await stepFrames(1);
  const afterCutResetOn = await page.evaluate(() => ({
    stats: window.__P2_RUNTIME.readFroxelStats(),
    lightRev: window.__P2_RUNTIME.status().lightingRevision,
  }));
  const resetOnStats = await page.evaluate(() => window.__P2_RUNTIME.readFroxelStats());

  // Arm B: auto-reset DISABLED (signed ghosting control)
  await page.evaluate((l) => {
    window.__P2_RUNTIME.setFogAutoReset(true);
    window.__P2_RUNTIME.setSceneLights(l);
  }, brightLight);
  await stepFrames(10);
  await page.evaluate(() => {
    window.__P2_RUNTIME.setFogAutoReset(false);
    window.__P2_RUNTIME.setSceneLights([]);
  });
  await stepFrames(1);
  const resetOffStats = await page.evaluate(() => window.__P2_RUNTIME.readFroxelStats());
  await page.evaluate(() => {
    window.__P2_RUNTIME.setFogAutoReset(true);
    window.__P2_RUNTIME.setSceneLights(null);
  });

  evidence.temporalLightingReset = {
    beforeCutLightRev,
    afterCutLightRev: afterCutResetOn.lightRev,
    resetOnReason: resetOnStats.lastResetReason,
    resetOnHistLuma: r4(vecLuma(resetOnStats.histMean)),
    resetOnQLuma: r4(vecLuma(resetOnStats.qMean)),
    resetOffHistLuma: r4(vecLuma(resetOffStats.histMean)),
  };
  check(
    '§4.3b lightingRevision change automatically resets Froxel history (eliminating bright-light ghosting)',
    afterCutResetOn.lightRev > beforeCutLightRev
      && resetOnStats.lastResetReason === 'lighting_revision'
      && Math.abs(vecLuma(resetOnStats.histMean) - vecLuma(resetOnStats.qMean)) < 0.005
      && vecLuma(resetOffStats.histMean) > vecLuma(resetOnStats.histMean) + 0.02,
    `rev ${beforeCutLightRev}->${afterCutResetOn.lightRev}, reason=${resetOnStats.lastResetReason}, resetOn hist=${r4(vecLuma(resetOnStats.histMean))} (~q=${r4(vecLuma(resetOnStats.qMean))}) vs ghostingOff hist=${r4(vecLuma(resetOffStats.histMean))}`,
  );

  // Auto-reset on mediumRevision (moving a local fog volume)
  const beforeMedRev = await page.evaluate(() => window.__P2_RUNTIME.status().mediumRevision);
  await page.evaluate((vols) => {
    const moved = vols.map((v, i) => (i === 0 ? { ...v, center: [1.6, 1.35, -3.2] } : v));
    window.__P2_RUNTIME.setLocalFogVolumes(moved);
  }, testVolumes);
  await stepFrames(1);
  const afterMedStats = await page.evaluate(() => window.__P2_RUNTIME.readFroxelStats());
  const afterMedRev = await page.evaluate(() => window.__P2_RUNTIME.status().mediumRevision);
  evidence.temporalMediumReset = {
    beforeMedRev,
    afterMedRev,
    lastResetReason: afterMedStats.lastResetReason,
  };
  check(
    '§4.3c Moving a local fog volume increments mediumRevision and triggers Froxel history reset',
    afterMedRev > beforeMedRev && afterMedStats.lastResetReason === 'medium_revision',
    `mediumRevision ${beforeMedRev}->${afterMedRev}, reason=${afterMedStats.lastResetReason}`,
  );

  // ------------------------------------------------------------------------
  // §4.4b RGB Coloured Absorption Transmittance (`transmittance = 'rgb'` vs `'scalar'`)
  // ------------------------------------------------------------------------
  await setCamera([0.0, 1.25, 3.4], [0.0, 1.0, -5.5], 50);
  await page.evaluate(() => {
    window.__P2_RUNTIME.setGlobalFogMedium({
      density: 0.005,
      albedo: [0.5, 0.5, 0.5],
      phaseG: 0.4,
      sunScatterGain: 0.2,
      ambientScatterGain: 0.15,
    });
    // Strong red-absorbing / blue-transmitting tinted medium box covering Zone 2 white cards
    window.__P2_RUNTIME.setLocalFogVolumes([
      {
        id: 'rgb_absorber',
        kind: 'box',
        center: [0.0, 1.2, -3.8],
        halfExtents: [3.2, 2.2, 3.8],
        falloff: 0.1,
        sigmaA: [0.42, 0.07, 0.01],
        sigmaS: [0.01, 0.01, 0.01],
        phaseG: 0.4,
      },
    ]);
  });
  await patchConfig({
    fog: { mode: 'froxel', transmittance: 'rgb', historyMaxFrames: 0, scatterOpticalDepth: true },
    fsss: { enabled: false, variant: 'off', transparentSources: false },
  });
  await stepFrames(4);
  const rgbPng = path.join(CAPTURES, 'vol-transmittance-rgb.png');
  await captureCanvas(page, rgbPng);
  const rgbFroxelStats = await page.evaluate(() => window.__P2_RUNTIME.readFroxelStats());
  const rgbSigStats = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('fog:TransmittanceTauS'));
  const rgbCardRoi = await roiMean(rgbPng, 0.32, 0.42, 0.68, 0.72);

  await patchConfig({ fog: { transmittance: 'scalar' } });
  await stepFrames(4);
  const scalarPng = path.join(CAPTURES, 'vol-transmittance-scalar.png');
  await captureCanvas(page, scalarPng);
  const scalarFroxelStats = await page.evaluate(() => window.__P2_RUNTIME.readFroxelStats());
  const scalarSigStats = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('fog:TransmittanceTauS'));
  const scalarCardRoi = await roiMean(scalarPng, 0.32, 0.42, 0.68, 0.72);
  const rgbVsScalarDiff = await diff(scalarPng, rgbPng);

  evidence.rgbTransmittance = {
    rgbFroxelT: rgbFroxelStats.transmittanceMean.map(r4),
    scalarFroxelT: scalarFroxelStats.transmittanceMean.map(r4),
    rgbSigT: rgbSigStats.mean.slice(0, 3).map(r4),
    scalarSigT: scalarSigStats.mean.slice(0, 3).map(r4),
    rgbCardRoi,
    scalarCardRoi,
    canvasMad: r4(rgbVsScalarDiff.meanAbsDiff),
  };
  check(
    '§4.4b fog.transmittance="rgb" separates per-channel Beer-Lambert attenuation (tints white cards cyan/blue vs achromatic scalar)',
    rgbFroxelStats.transmittanceMean[2] > rgbFroxelStats.transmittanceMean[0] + 0.04
      && Math.abs(scalarFroxelStats.transmittanceMean[2] - scalarFroxelStats.transmittanceMean[0]) < 1e-3
      && rgbSigStats.mean[2] > rgbSigStats.mean[0] + 0.08
      && (rgbCardRoi.b - rgbCardRoi.r) > (scalarCardRoi.b - scalarCardRoi.r) + 12
      && rgbVsScalarDiff.meanAbsDiff > 0.35,
    `T_rgb=[${rgbSigStats.mean.slice(0, 3).map(r4).join(',')}] vs scalar=[${scalarSigStats.mean.slice(0, 3).map(r4).join(',')}], card (B-R) rgb=${r4(rgbCardRoi.b - rgbCardRoi.r)} vs scalar=${r4(scalarCardRoi.b - scalarCardRoi.r)}, mAD=${r4(rgbVsScalarDiff.meanAbsDiff)}`,
  );

  // ------------------------------------------------------------------------
  // §4.4c Pure Absorption (sigma_s = 0) -> Strictly ZERO FSSS Blur (`scatterOpticalDepth`)
  // ------------------------------------------------------------------------
  await setCamera([2.6, 1.55, 2.2], [2.6, 1.55, -5.8], 46);
  await page.evaluate(() => {
    window.__P2_RUNTIME.setLocalFogVolumes([]);
    window.__P2_RUNTIME.setGlobalFogMedium({
      density: 0.14,
      albedo: [0, 0, 0], // sigma_s === 0! Pure absorption!
      absorptionWeights: [1, 1, 1],
      phaseG: 0.5,
      sunScatterGain: 0.0,
      ambientScatterGain: 0.0,
    });
  });

  // Ground truth: FSSS OFF
  await patchConfig({
    fog: { mode: 'froxel', transmittance: 'scalar', scatterOpticalDepth: true, historyMaxFrames: 0 },
    fsss: { enabled: false, variant: 'off', strength: 0.95, spreadScreenFraction: 0.035, scale: 0.5, transparentSources: false },
  });
  await stepFrames(3);
  const pureAbsOffPng = path.join(CAPTURES, 'vol-pureabs-fsss-off.png');
  await captureCanvas(page, pureAbsOffPng);

  // Test A: paper_b + scatterOpticalDepth = TRUE -> MUST BE STRICTLY ZERO BLUR!
  await patchConfig({
    fog: { scatterOpticalDepth: true },
    fsss: { enabled: true, variant: 'paper_b', strength: 0.95 },
  });
  await stepFrames(3);
  const pureAbsSepPng = path.join(CAPTURES, 'vol-pureabs-fsss-sep.png');
  await captureCanvas(page, pureAbsSepPng);
  const pureAbsFroxelStats = await page.evaluate(() => window.__P2_RUNTIME.readFroxelStats());
  const pureAbsSigStats = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('fog:TransmittanceTauS'));
  const pureAbsZeroDiff = await diff(pureAbsOffPng, pureAbsSepPng);

  // Test B: signed A/B control with scatterOpticalDepth = FALSE -> total extinction causes blur!
  await patchConfig({
    fog: { scatterOpticalDepth: false },
    fsss: { enabled: true, variant: 'paper_b', strength: 0.95 },
  });
  await stepFrames(3);
  const pureAbsTotalPng = path.join(CAPTURES, 'vol-pureabs-fsss-total.png');
  await captureCanvas(page, pureAbsTotalPng);
  const pureAbsTotalDiff = await diff(pureAbsOffPng, pureAbsTotalPng);

  evidence.pureAbsorptionZeroBlur = {
    tauSMaxFroxel: r4(pureAbsFroxelStats.tauSMax),
    tauSMaxSignal: r4(pureAbsSigStats.max[3]),
    scatterOdTrueMad: r4(pureAbsZeroDiff.meanAbsDiff),
    scatterOdFalseMad: r4(pureAbsTotalDiff.meanAbsDiff),
  };
  check(
    '§4.4c Pure absorption (sigma_s=0) yields tau_s===0 and STRICTLY ZERO FSSS blur (vs non-zero blur when scatterOpticalDepth=false)',
    pureAbsFroxelStats.tauSMax === 0
      && pureAbsSigStats.max[3] === 0
      && pureAbsZeroDiff.meanAbsDiff === 0
      && pureAbsTotalDiff.meanAbsDiff > 0.3,
    `tauSMax=${pureAbsFroxelStats.tauSMax}/${pureAbsSigStats.max[3]}, mAD(sep=true)=${r4(pureAbsZeroDiff.meanAbsDiff)} vs mAD(sep=false)=${r4(pureAbsTotalDiff.meanAbsDiff)}`,
  );

  // ------------------------------------------------------------------------
  // §4.5a FSSS-A (`normalized_multiscale_a`) vs Elek et al. 2013 FSSS-B (`paper_b`)
  //       & Foreground Black Pillar Leak Protection (T11)
  // ------------------------------------------------------------------------
  await page.evaluate(() => {
    window.__P2_RUNTIME.setLocalFogVolumes([]);
    window.__P2_RUNTIME.setGlobalFogMedium({
      density: 0.1,
      albedo: [0.92, 0.92, 0.92],
      absorptionWeights: [1, 1, 1],
      phaseG: 0.58,
      sunScatterGain: 0.15,
      ambientScatterGain: 0.1,
    });
  });

  // 1) FSSS OFF baseline
  await patchConfig({
    fog: { mode: 'froxel', transmittance: 'rgb', scatterOpticalDepth: true, historyMaxFrames: 0 },
    fsss: {
      enabled: false,
      variant: 'off',
      strength: 0.88,
      spreadScreenFraction: 0.032,
      scale: 0.45,
      mipLevels: 5,
      opticalDepthPower: 1.0,
      transparentSources: false,
    },
  });
  await stepFrames(3);
  const fsssOffPng = path.join(CAPTURES, 'vol-fsss-off.png');
  await captureCanvas(page, fsssOffPng);
  const pillarOff = await roiMean(fsssOffPng, 0.47, 0.32, 0.53, 0.72);
  // Dark backdrop immediately beside the left amber neon bar (glow halo zone!)
  const haloOff = await roiMean(fsssOffPng, 0.418, 0.36, 0.438, 0.64);

  // 2) FSSS-A (`normalized_multiscale_a`)
  await patchConfig({
    fsss: { enabled: true, variant: 'normalized_multiscale_a' },
  });
  await stepFrames(3);
  const fsssAPng = path.join(CAPTURES, 'vol-fsss-a.png');
  await captureCanvas(page, fsssAPng);
  const pillarA = await roiMean(fsssAPng, 0.47, 0.32, 0.53, 0.72);
  const haloA = await roiMean(fsssAPng, 0.418, 0.36, 0.438, 0.64);

  // 3) FSSS-B (`paper_b`, Elek 2013 APSF)
  await patchConfig({
    fsss: { enabled: true, variant: 'paper_b' },
  });
  await stepFrames(3);
  const fsssBPng = path.join(CAPTURES, 'vol-fsss-b.png');
  await captureCanvas(page, fsssBPng);
  const pillarB = await roiMean(fsssBPng, 0.47, 0.32, 0.53, 0.72);
  const haloB = await roiMean(fsssBPng, 0.418, 0.36, 0.438, 0.64);

  const fsssBVsOff = await diff(fsssOffPng, fsssBPng);
  const fsssBVsA = await diff(fsssAPng, fsssBPng);
  const pillarLeakA = pillarA.luma - pillarOff.luma;
  const pillarLeakB = pillarB.luma - pillarOff.luma;
  const backdropHaloB = haloB.luma - haloOff.luma;

  evidence.fsssAvsB = {
    pillarOff: pillarOff.luma,
    pillarA: pillarA.luma,
    pillarB: pillarB.luma,
    pillarLeakA: r4(pillarLeakA),
    pillarLeakB: r4(pillarLeakB),
    backdropHaloA: r4(haloA.luma - haloOff.luma),
    backdropHaloB: r4(backdropHaloB),
    bVsOffMad: r4(fsssBVsOff.meanAbsDiff),
    bVsAMad: r4(fsssBVsA.meanAbsDiff),
  };
  check(
    '§4.5a Elek 2013 FSSS-B (paper_b) renders distinct physical neon halo AND reduces foreground black-pillar leakage vs FSSS-A',
    fsssBVsOff.meanAbsDiff > 0.3
      && fsssBVsA.meanAbsDiff > 0.2
      && backdropHaloB > 1.0
      && pillarLeakB < pillarLeakA,
    `haloB=+${r4(backdropHaloB)}, pillarLeak B=+${r4(pillarLeakB)} < A=+${r4(pillarLeakA)}, mAD(B vs off)=${r4(fsssBVsOff.meanAbsDiff)}, mAD(B vs A)=${r4(fsssBVsA.meanAbsDiff)}`,
  );

  // ------------------------------------------------------------------------
  // §4.5b Transparent Emissive Sources (`fsss.transparentSources` / `P14e_FsssTransparent`)
  // ------------------------------------------------------------------------
  await setCamera([4.35, 1.55, 2.8], [4.35, 1.5, -2.6], 48);
  await patchConfig({
    fog: { mode: 'froxel', transmittance: 'rgb', scatterOpticalDepth: true, historyMaxFrames: 0 },
    fsss: {
      enabled: true,
      variant: 'paper_b',
      strength: 0.9,
      spreadScreenFraction: 0.038,
      scale: 0.5,
      mipLevels: 5,
      transparentSources: false,
    },
    transparency: {
      mode: 'avboit',
      particles: true,
      particlePreset: 'sparks',
    },
  });
  await stepFrames(4);
  const transOffGraph = await page.evaluate(() =>
    window.__P2_RUNTIME.status().graph?.passes.some((p) => p.id === 'P14e_FsssTransparent') ?? false);
  const transOffSig = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('fsss:TransparentScatter'));
  const transOffPng = path.join(CAPTURES, 'vol-fsss-transparent-off.png');
  await captureCanvas(page, transOffPng);

  await patchConfig({ fsss: { transparentSources: true } });
  await stepFrames(4);
  const transOnGraph = await page.evaluate(() =>
    window.__P2_RUNTIME.status().graph?.passes.some((p) => p.id === 'P14e_FsssTransparent') ?? false);
  const transOnSig = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('fsss:TransparentScatter'));
  const transOnPng = path.join(CAPTURES, 'vol-fsss-transparent-on.png');
  await captureCanvas(page, transOnPng);
  const transDiff = await signedDiff(transOffPng, transOnPng);
  const transMad = await diff(transOffPng, transOnPng);

  evidence.fsssTransparentSources = {
    passActiveOff: transOffGraph,
    passActiveOn: transOnGraph,
    sigMeanOff: r4(vecLuma(transOffSig.mean)),
    sigMeanOn: r4(vecLuma(transOnSig.mean)),
    sigMaxOn: r4(Math.max(transOnSig.max[0], transOnSig.max[1], transOnSig.max[2])),
    canvasSignedMean: transDiff.meanSigned,
    canvasMad: r4(transMad.meanAbsDiff),
  };
  check(
    '§4.5b fsss.transparentSources prunes P14e when OFF and emits multi-scale fog glow around transparent neon & additive sparks when ON',
    transOffGraph === false
      && transOnGraph === true
      && vecLuma(transOffSig.mean) === 0
      && vecLuma(transOnSig.mean) > 0.002
      && transDiff.meanSigned > 0.3,
    `pass off=${transOffGraph} on=${transOnGraph}, sigMean off=${r4(vecLuma(transOffSig.mean))} on=${r4(vecLuma(transOnSig.mean))}, signedCanvas=+${r4(transDiff.meanSigned)}`,
  );

  // ------------------------------------------------------------------------
  // Zero runtime / WebGPU / WGSL console errors
  // ------------------------------------------------------------------------
  check('Zero runtime, console or WebGPU validation errors', errors.length === 0, errors.join(' | '));
} finally {
  await browser.close();
}

const passed = checks.filter((c) => c.ok).length;
const failed = checks.filter((c) => !c.ok).length;
const report = {
  chapter: '§4 Volumetric Fog, God Rays & FSSS-B (T10-T12)',
  timestamp: new Date().toISOString(),
  passed,
  failed,
  total: checks.length,
  checks,
  evidence,
};
await writeJson(path.join(OUT, 'volumetric-fog-verification.json'), report);

for (const c of checks) {
  console.log(`${c.ok ? 'PASS' : 'FAIL'}  ${c.name}${c.detail ? ` — ${c.detail}` : ''}`);
}
console.log(`[verify:fog] ${passed} passed / ${failed} failed (${checks.length} total)`);
if (failed > 0) process.exit(1);
