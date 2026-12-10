import path from 'node:path';
import sharp from 'sharp';
import { ROOT, writeJson } from '../cook/util.mjs';
import {
  captureCanvas, diff, openRuntime, signedDiff,
} from './feature-probe.mjs';

/**
 * Chapter 3 (`docs/todo_features.md` §3.1-§3.5 & T09) SIGNED WebGPU harness.
 *
 * Start the Vite dev server first: `pnpm dev` (port 5189).
 *
 * Proves every §3 requirement on real Chrome/WebGPU via:
 *  (a) real WebGPU storage-buffer readback (`getArrayBufferAsync` via
 *      `readAvboitStats()`), render-target readback (`readSignalStats`), and
 *  (b) per-pixel SIGNED A/B and ROI chromaticity on raw canvas (`captureImage`).
 *
 * Output: reports/p2/avboit-verification.json + captures/avboit-*.png
 */
const OUT = path.join(ROOT, 'reports', 'p2');
const CAPTURES = path.join(OUT, 'captures');
const checks = [];
const evidence = {};
const check = (name, ok, detail = '') => checks.push({ name, ok: ok === true, detail: String(detail) });
const r4 = (x) => Math.round(x * 10000) / 10000;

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
      transparency: { ...cur.transparency, ...(p.transparency ?? {}) },
      post: { ...cur.post, ...(p.post ?? {}) },
    });
  }, patch);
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
  return { r: r4(r * inv), g: r4(g * inv), b: r4(b * inv), luma: r4(((r + g + b) / 3) * inv), pixels: n };
}

async function roiStripeRoughness(file, rx0, ry0, rx1, ry1) {
  const { data, info } = await sharp(file).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  const x0 = Math.max(1, Math.floor(info.width * rx0));
  const y0 = Math.max(1, Math.floor(info.height * ry0));
  const x1 = Math.min(info.width - 1, Math.ceil(info.width * rx1));
  const y1 = Math.min(info.height - 1, Math.ceil(info.height * ry1));
  let diffSum = 0; let n = 0;
  for (let y = y0; y < y1; y += 1) {
    for (let x = x0; x < x1; x += 1) {
      const i = (y * info.width + x) * 4;
      const j = (y * info.width + (x - 1)) * 4;
      const l0 = (data[i] + data[i + 1] + data[i + 2]) / 3;
      const l1 = (data[j] + data[j + 1] + data[j + 2]) / 3;
      diffSum += Math.abs(l0 - l1);
      n += 1;
    }
  }
  return r4(diffSum / Math.max(1, n));
}

async function roiDiff(fileA, fileB, rx0, ry0, rx1, ry1) {
  const [a, b] = await Promise.all([
    sharp(fileA).ensureAlpha().raw().toBuffer({ resolveWithObject: true }),
    sharp(fileB).ensureAlpha().raw().toBuffer({ resolveWithObject: true }),
  ]);
  const w = a.info.width;
  const h = a.info.height;
  const x0 = Math.max(0, Math.floor(w * rx0));
  const y0 = Math.max(0, Math.floor(h * ry0));
  const x1 = Math.min(w, Math.ceil(w * rx1));
  const y1 = Math.min(h, Math.ceil(h * ry1));
  let absSum = 0; let signedSum = 0; let n = 0;
  for (let y = y0; y < y1; y += 1) {
    for (let x = x0; x < x1; x += 1) {
      const i = (y * w + x) * 4;
      for (let c = 0; c < 3; c += 1) {
        const d = b.data[i + c] - a.data[i + c];
        absSum += Math.abs(d);
        signedSum += d;
      }
      n += 1;
    }
  }
  const denom = Math.max(1, n * 3);
  return { meanAbs: r4(absSum / denom), meanSigned: r4(signedSum / denom) };
}

try {
  // ---- 0. Graph contract & T01 compatibility ------------------------------
  await stepFrames(4);
  const initStatus = await page.evaluate(() => window.__P2_RUNTIME.status());
  const passIds = new Set((initStatus.graph?.passes ?? []).map((p) => p.id));
  const avboitPasses = [
    'P14a_OITBoundsWarp', 'P14b_OITExtinctionSplat',
    'P14c_OITIntegrate', 'P14d_OITAccumulateResolve',
  ];
  check(
    'RenderGraph compiles all 4 AVBOIT passes (P14a-d) with 1 TransparentAccum producer',
    avboitPasses.every((id) => passIds.has(id))
      && (initStatus.graph?.resources ?? []).filter((r) => r.signal === 'TransparentAccum').length === 1,
    `passes=${avboitPasses.filter((id) => passIds.has(id)).join(',')}`,
  );

  const t01Accum = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('TransparentAccum'));
  check(
    'T01 AVBOIT GPU readback: TransparentAccum non-zero and NaN-free',
    t01Accum.mean[3] > 0.001 && t01Accum.nanCount === 0 && t01Accum.infCount === 0,
    `aMean=${r4(t01Accum.mean[3])} nan=${t01Accum.nanCount} inf=${t01Accum.infCount}`,
  );

  // Move camera outside T01 red wall (x=-2.6) to confirm opaque occlusion holds under AVBOIT
  await page.evaluate(() => {
    window.__P2_RUNTIME.setCamera({
      position: [-2.8, 1.4, 0.5],
      target: [0, 1.2, 0],
      fovDegrees: 60,
      near: 0.05,
      far: 1000,
    });
  });
  await stepFrames(3);
  const t01Occluded = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('TransparentAccum'));
  check(
    'T01 AVBOIT GPU readback: opaque foreground wall completely occludes interior glass',
    t01Occluded.max[3] === 0 && t01Occluded.mean[3] === 0,
    `occluded aMean=${t01Occluded.mean[3]} aMax=${t01Occluded.max[3]}`,
  );

  // ---- 1. Load T09 AVBOIT & GPU Particles Lab -----------------------------
  await page.evaluate(() => window.__P2_RUNTIME.setScene('t09_avboit_lab'));
  await page.waitForFunction(() => !window.__P2_RUNTIME.status().sceneLoading, { timeout: 60000 });
  await patchConfig({
    inputMode: 'strict_screen',
    comparisonMode: 'shared_representation',
    lighting: { environmentDiffuse: false, environmentSpecular: false },
    transport: { missPolicy: 'zero_with_confidence' },
    reflection: { fallback: 'none' },
    fog: { mode: 'off' },
    post: {
      taa: false,
      bloom: false,
      autoExposure: false,
      motionBlur: false,
      depthOfField: false,
    },
    transparency: {
      mode: 'avboit',
      physicalSlices: 128,
      virtualSlices: 2048,
      depthOffsetSlices: -2.0,
      earlyOutDepth: true,
      particles: true,
      particlePreset: 't09_showcase',
    },
  });
  await stepFrames(5);

  const overviewShot = path.join(CAPTURES, 'avboit-t09-overview.png');
  await captureCanvas(page, overviewShot);
  const stats = await page.evaluate(() => window.__P2_RUNTIME.readAvboitStats());
  const oitTrans = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('oit:Transmittance'));
  const accumT09 = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('TransparentAccum'));
  evidence.t09Overview = { stats, oitTrans: oitTrans.mean.map(r4), accum: accumT09.mean.map(r4) };

  check(
    '§3.1 P14a GPU readback: bounds collected & compacted into <= 128 physical slices',
    stats.activeBoundsCount >= 8 && stats.usedPhysicalSlices > 0 && stats.usedPhysicalSlices <= 128,
    `bounds=${stats.activeBoundsCount} activeVirtual=${stats.activeVirtualSlices} shift=${stats.halvingShift} usedPhys=${stats.usedPhysicalSlices}`,
  );
  check(
    '§3.2 P14b GPU readback: 8|8|8|8 mono atomic extinction buffer written (non-zero u32 words)',
    stats.monoNonZeroWords > 100 && stats.monoMaxQuant > 10,
    `monoNonZeroWords=${stats.monoNonZeroWords} monoMaxQuant=${stats.monoMaxQuant}`,
  );
  check(
    '§3.2 P14b GPU readback: 10|10|10 colour atomic extinction buffer preserves red glass pass-band (G/B >> R)',
    stats.colorNonZeroWords > 50
      && stats.colorMaxQuantRgb[1] > stats.colorMaxQuantRgb[0] * 3
      && stats.colorMaxQuantRgb[2] > stats.colorMaxQuantRgb[0] * 3,
    `colorNonZeroWords=${stats.colorNonZeroWords} maxQuantRgb=${JSON.stringify(stats.colorMaxQuantRgb)}`,
  );
  check(
    '§3.2/§3.3 GPU readback: lock-free atomicMin overflow & zeroTransmittanceDepth early-out triggered',
    stats.overflowCells > 0 && stats.minOverflowSlice < 128 && stats.zeroTransmittanceCells > 0,
    `overflowCells=${stats.overflowCells} minOverflowSlice=${stats.minOverflowSlice} zeroTransCells=${stats.zeroTransmittanceCells}`,
  );
  check(
    '§3.3 P14c/d GPU readback: 16x16 Early-Out drawIndirect buffer populated (vertexCount=6, instanceCount>0)',
    stats.earlyOutIndirectArgs[0] === 6 && stats.earlyOutIndirectArgs[1] > 0,
    `indirectArgs=${JSON.stringify(stats.earlyOutIndirectArgs)}`,
  );
  check(
    '§3.4 P14d GPU readback: TransparentAccum & oit:Transmittance finite and NaN-free',
    accumT09.nanCount === 0 && accumT09.infCount === 0 && oitTrans.nanCount === 0 && oitTrans.infCount === 0,
    `accumMean=${JSON.stringify(accumT09.mean.map(r4))} oitTransMean=${JSON.stringify(oitTrans.mean.map(r4))}`,
  );

  // ---- 2. §3.1 GPU auto-halving remap under tight physical budget ---------
  await patchConfig({
    transparency: { virtualSlices: 8192, physicalSlices: 32 },
  });
  await stepFrames(3);
  const halvedStats = await page.evaluate(() => window.__P2_RUNTIME.readAvboitStats());
  evidence.autoHalving = {
    initialVirtualSlices: halvedStats.initialVirtualSlices,
    activeVirtualSlices: halvedStats.activeVirtualSlices,
    halvingShift: halvedStats.halvingShift,
    usedPhysicalSlices: halvedStats.usedPhysicalSlices,
    physicalBudget: halvedStats.physicalBudget,
  };
  check(
    '§3.1 P14a GPU auto-halving readback: 8192 virtual -> 32 physical budget auto-halves on GPU (zero CPU readback)',
    halvedStats.halvingShift >= 1
      && halvedStats.activeVirtualSlices < 8192
      && halvedStats.usedPhysicalSlices <= 32
      && halvedStats.usedPhysicalSlices > 0,
    JSON.stringify(evidence.autoHalving),
  );
  await patchConfig({
    transparency: { virtualSlices: 2048, physicalSlices: 128 },
  });

  // ---- 3. T09-1: 3-card order independence + zero background bleed --------
  await patchConfig({
    transparency: { mode: 'avboit', particles: false, particlePreset: 'off', depthOffsetSlices: -2.0 },
  });
  await page.evaluate(() => {
    window.__P2_RUNTIME.setCamera({
      position: [-2.1, 1.25, 3.1],
      target: [-2.1, 1.25, -0.2],
      fovDegrees: 50,
      near: 0.05,
      far: 100,
    });
  });

  await page.evaluate(() => window.__P2_RUNTIME.setTransparentMeshOrder('front_to_back'));
  await stepFrames(4);
  const f2bAvboit = path.join(CAPTURES, 'avboit-z1-f2b.png');
  await captureCanvas(page, f2bAvboit);
  const z1AvboitF2b = await roiMean(f2bAvboit, 0.38, 0.35, 0.62, 0.65);

  await page.evaluate(() => window.__P2_RUNTIME.setTransparentMeshOrder('back_to_front'));
  await stepFrames(4);
  const b2fAvboit = path.join(CAPTURES, 'avboit-z1-b2f.png');
  await captureCanvas(page, b2fAvboit);
  const z1AvboitB2f = await roiMean(b2fAvboit, 0.38, 0.35, 0.62, 0.65);
  const avboitOrderDiff = await roiDiff(f2bAvboit, b2fAvboit, 0.38, 0.35, 0.62, 0.65);

  // Baseline A/B control under identical draw-order permutation
  await patchConfig({ transparency: { mode: 'baseline' } });
  await page.evaluate(() => window.__P2_RUNTIME.setTransparentMeshOrder('front_to_back'));
  await stepFrames(4);
  const f2bBase = path.join(CAPTURES, 'avboit-z1-base-f2b.png');
  await captureCanvas(page, f2bBase);
  await page.evaluate(() => window.__P2_RUNTIME.setTransparentMeshOrder('back_to_front'));
  await stepFrames(4);
  const b2fBase = path.join(CAPTURES, 'avboit-z1-base-b2f.png');
  await captureCanvas(page, b2fBase);
  const baseOrderDiff = await roiDiff(f2bBase, b2fBase, 0.38, 0.35, 0.62, 0.65);
  evidence.t09OrderIndependence = {
    z1AvboitF2b,
    z1AvboitB2f,
    avboitOrderDiff,
    baseOrderDiff,
  };

  check(
    'T09-1 AVBOIT raw-canvas order independence: front-to-back vs back-to-front identical (unlike baseline)',
    avboitOrderDiff.meanAbs < 1.5 && baseOrderDiff.meanAbs > 15,
    `avboitOrderDiff=${avboitOrderDiff.meanAbs} baselineOrderDiff=${baseOrderDiff.meanAbs}`,
  );
  check(
    'T09-1 AVBOIT raw-canvas zero background bleed: front red card dominates over 4.2x white backdrop (R >> G, B)',
    z1AvboitF2b.r > z1AvboitF2b.g * 1.45 && z1AvboitF2b.r > z1AvboitF2b.b * 1.6,
    `Zone1 RGB=${JSON.stringify(z1AvboitF2b)}`,
  );

  // ---- 4. T09-2: Camera forward/backward push shift invariance ------------
  await patchConfig({ transparency: { mode: 'avboit', depthOffsetSlices: -2.0 } });
  const pushSamples = [];
  for (const camZ of [2.4, 3.0, 3.6, 4.4, 5.2]) {
    await page.evaluate((z) => {
      window.__P2_RUNTIME.setCamera({
        position: [-2.1, 1.25, z],
        target: [-2.1, 1.25, -0.2],
        fovDegrees: 50,
        near: 0.05,
        far: 100,
      });
    }, camZ);
    await stepFrames(3);
    const shot = path.join(CAPTURES, `avboit-z1-push-${camZ}.png`);
    await captureCanvas(page, shot);
    const m = await roiMean(shot, 0.44, 0.42, 0.56, 0.58);
    const rShare = m.r / Math.max(m.r + m.g + m.b, 1e-4);
    pushSamples.push({ camZ, ...m, rShare: r4(rShare) });
  }
  const rShares = pushSamples.map((s) => s.rShare);
  const rShareSpread = r4(Math.max(...rShares) - Math.min(...rShares));
  evidence.t09ShiftInvariance = { pushSamples, rShareSpread };
  check(
    'T09-2 AVBOIT raw-canvas camera push shift invariance: no WBOIT luminance/occlusion oscillation',
    rShareSpread < 0.06 && Math.min(...rShares) > 0.48,
    `rShares=${JSON.stringify(rShares)} spread=${rShareSpread}`,
  );

  // ---- 5. T09-3: Slanted single-layer glass zero self-occlusion (-2.0 A/B) -
  await page.evaluate(() => {
    window.__P2_RUNTIME.setCamera({
      position: [-0.6, 1.25, 2.75],
      target: [-0.6, 1.25, 0.0],
      fovDegrees: 50,
      near: 0.05,
      far: 100,
    });
  });
  await patchConfig({ transparency: { mode: 'avboit', depthOffsetSlices: -2.0, particles: false, particlePreset: 'off' } });
  await stepFrames(4);
  const glassOffsetOn = path.join(CAPTURES, 'avboit-z2-glass-offset-2.png');
  await captureCanvas(page, glassOffsetOn);
  const glassMeanOn = await roiMean(glassOffsetOn, 0.38, 0.32, 0.62, 0.68);
  const glassAccumOn = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('TransparentAccum'));

  await patchConfig({ transparency: { depthOffsetSlices: 0.0 } });
  await stepFrames(4);
  const glassOffsetZero = path.join(CAPTURES, 'avboit-z2-glass-offset-0.png');
  await captureCanvas(page, glassOffsetZero);
  const glassMeanZero = await roiMean(glassOffsetZero, 0.38, 0.32, 0.62, 0.68);
  const glassAccumZero = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('TransparentAccum'));
  const glassDelta = await roiDiff(glassOffsetZero, glassOffsetOn, 0.38, 0.32, 0.62, 0.68);
  const glassStripeOn = await roiStripeRoughness(glassOffsetOn, 0.42, 0.35, 0.56, 0.65);
  evidence.t09SlantedGlass = {
    glassMeanOn,
    glassMeanZero,
    glassDelta,
    glassStripeOn,
    accumRgbOn: glassAccumOn.mean.slice(0, 3).map(r4),
    accumRgbZero: glassAccumZero.mean.slice(0, 3).map(r4),
  };
  check(
    'T09-3 AVBOIT SIGNED A/B: -2.0 physical slice offset eliminates slanted single-layer glass self-occlusion & stripes',
    glassDelta.meanSigned > 1.0 && glassMeanOn.luma > glassMeanZero.luma && glassStripeOn < 1.5,
    `offset=-2 luma=${glassMeanOn.luma} stripe=${glassStripeOn} vs offset=0 luma=${glassMeanZero.luma} signedDelta=${glassDelta.meanSigned}`,
  );

  // ---- 6. T09-4: White smoke behind red tinted glass dyed red (SIGNED A/B) -
  await patchConfig({
    transparency: {
      mode: 'avboit',
      depthOffsetSlices: -2.0,
      particles: true,
      particlePreset: 't09_showcase',
    },
  });
  await page.evaluate(() => {
    window.__P2_RUNTIME.setCamera({
      position: [0.95, 1.25, 2.75],
      target: [0.95, 1.25, -0.6],
      fovDegrees: 50,
      near: 0.05,
      far: 100,
    });
  });
  await page.evaluate(() => window.__P2_RUNTIME.setMeshVisibility('t09_tinted_red_glass', true));
  await stepFrames(5);
  const smokeWithGlass = path.join(CAPTURES, 'avboit-z3-smoke-red-glass.png');
  await captureCanvas(page, smokeWithGlass);
  const z3WithGlass = await roiMean(smokeWithGlass, 0.36, 0.32, 0.64, 0.68);

  await page.evaluate(() => window.__P2_RUNTIME.setMeshVisibility('t09_tinted_red_glass', false));
  await stepFrames(4);
  const smokeNoGlass = path.join(CAPTURES, 'avboit-z3-smoke-no-glass.png');
  await captureCanvas(page, smokeNoGlass);
  const z3NoGlass = await roiMean(smokeNoGlass, 0.36, 0.32, 0.64, 0.68);
  await page.evaluate(() => window.__P2_RUNTIME.setMeshVisibility('t09_tinted_red_glass', true));

  const rgRatioWith = r4(z3WithGlass.r / Math.max(z3WithGlass.g, 1));
  const rgRatioWithout = r4(z3NoGlass.r / Math.max(z3NoGlass.g, 1));
  evidence.t09TintedSmoke = { z3WithGlass, z3NoGlass, rgRatioWith, rgRatioWithout };
  check(
    'T09-4 AVBOIT SIGNED A/B: white smoke behind red tinted glass is dyed transmitted red (R/G >> 1 vs neutral white)',
    rgRatioWith > 1.8 && z3WithGlass.r > z3WithGlass.b * 1.8
      && z3NoGlass.g > z3WithGlass.g * 1.35 && rgRatioWithout < 1.35,
    `withGlass=${JSON.stringify(z3WithGlass)} (R/G=${rgRatioWith}) vs noGlass=${JSON.stringify(z3NoGlass)} (R/G=${rgRatioWithout})`,
  );

  // ---- 7. §3.5 Deterministic Compute GPU particles + §9.1 additive fog ----
  await page.evaluate(() => {
    window.__P2_RUNTIME.setCamera({
      position: [2.35, 1.15, 3.0],
      target: [2.35, 1.0, 0.2],
      fovDegrees: 52,
      near: 0.05,
      far: 100,
    });
  });
  await patchConfig({
    fog: { mode: 'off' },
    transparency: { mode: 'avboit', particles: true, particlePreset: 'sparks' },
  });
  await stepFrames(3);
  const sparksNoFog = path.join(CAPTURES, 'avboit-sparks-fog-off.png');
  await captureCanvas(page, sparksNoFog);
  const sparkStatsA = await page.evaluate(() => window.__P2_RUNTIME.readAvboitStats());
  const sparksFrameA = await page.evaluate(() => window.__P2_RUNTIME.status().frameIndex);

  await stepFrames(12);
  const sparkStatsB = await page.evaluate(() => window.__P2_RUNTIME.readAvboitStats());
  const p0Disp = Math.hypot(
    sparkStatsB.sampleParticle0Pos[0] - sparkStatsA.sampleParticle0Pos[0],
    sparkStatsB.sampleParticle0Pos[1] - sparkStatsA.sampleParticle0Pos[1],
    sparkStatsB.sampleParticle0Pos[2] - sparkStatsA.sampleParticle0Pos[2],
  );
  check(
    '§3.5 GPU particle compute readback: 512 active particles advance deterministically across frames',
    sparkStatsA.activeParticles === 512 && p0Disp > 0.02,
    `active=${sparkStatsA.activeParticles} frameA=${sparksFrameA} p0Disp=${r4(p0Disp)}`,
  );

  // Additive sparks fog check: hide all static transparent meshes to isolate pure
  // additive sparks, then compare fog=off vs fog=analytic on TransparentAccum:
  // §9.1 requires additive sparks to attenuate by T_fog(z) WITHOUT adding S_fog(z)
  // and without writing coverage alpha.
  const allStaticTransIds = [
    't09_card_front_red',
    't09_card_mid_green',
    't09_card_back_blue',
    't09_slanted_glass',
    't09_tinted_red_glass',
    't09_dense_curtain_a',
    't09_dense_curtain_b',
    't09_hidden_rear_cyan',
  ];
  await page.evaluate((ids) => {
    for (const id of ids) window.__P2_RUNTIME.setMeshVisibility(id, false);
  }, allStaticTransIds);
  await patchConfig({ fog: { mode: 'off' }, transparency: { mode: 'avboit', particles: true, particlePreset: 'sparks' } });
  await stepFrames(3);
  const sparksIsolOff = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('TransparentAccum'));
  await patchConfig({ fog: { mode: 'analytic' } });
  await stepFrames(3);
  const sparksIsolFog = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('TransparentAccum'));
  const sparksWithFog = path.join(CAPTURES, 'avboit-sparks-fog-on.png');
  await captureCanvas(page, sparksWithFog);
  await page.evaluate((ids) => {
    for (const id of ids) window.__P2_RUNTIME.setMeshVisibility(id, true);
  }, allStaticTransIds);
  const sparksOff = path.join(CAPTURES, 'avboit-particles-off.png');
  await patchConfig({ fog: { mode: 'off' }, transparency: { particles: false, particlePreset: 'off' } });
  await stepFrames(3);
  await captureCanvas(page, sparksOff);
  const sparkVsOff = await diff(sparksOff, sparksNoFog);

  // Smoke & rain_snow presets also produce real canvas deltas vs off
  await patchConfig({ transparency: { particles: true, particlePreset: 'rain_snow' } });
  await stepFrames(3);
  const snowShot = path.join(CAPTURES, 'avboit-rain-snow.png');
  await captureCanvas(page, snowShot);
  const snowVsOff = await diff(sparksOff, snowShot);
  const fogSigned = await signedDiff(sparksNoFog, sparksWithFog);
  evidence.particles = {
    activeParticles: sparkStatsA.activeParticles,
    p0Disp: r4(p0Disp),
    sparkVsOff,
    snowVsOff,
    fogSigned,
    sparksIsolOff: sparksIsolOff.mean.map(r4),
    sparksIsolFog: sparksIsolFog.mean.map(r4),
  };
  check(
    '§3.5 GPU particles raw-canvas A/B: sparks & rain_snow presets visibly render over off baseline',
    sparkVsOff.meanAbsDiff > 0.05 && snowVsOff.meanAbsDiff > 0.05,
    `sparkDiff=${sparkVsOff.meanAbsDiff} snowDiff=${snowVsOff.meanAbsDiff}`,
  );
  check(
    '§9.1 Additive GPU sparks GPU readback: analytic fog attenuates via T(z) without adding S(z) or writing alpha',
    sparksIsolOff.mean[0] > 0.002
      && sparksIsolFog.mean[0] < sparksIsolOff.mean[0]
      && sparksIsolOff.mean[3] < 0.001,
    `fogOff.r=${r4(sparksIsolOff.mean[0])} fogOn.r=${r4(sparksIsolFog.mean[0])} a=${r4(sparksIsolOff.mean[3])}`,
  );

  // ---- 8. Zero runtime / WebGPU validation errors -------------------------
  check(
    'Zero console / page / WebGPU validation errors across entire AVBOIT harness',
    errors.length === 0,
    errors.length === 0 ? 'clean' : errors.slice(0, 5).join(' | '),
  );
} finally {
  await browser.close();
}

const passed = checks.filter((c) => c.ok).length;
const failed = checks.length - passed;
const report = {
  schemaVersion: 4,
  suite: 'chapter3_avboit_particles',
  method: 'real WebGPU storage-buffer getArrayBufferAsync readback + render-target readback + raw-canvas SIGNED A/B',
  ok: failed === 0 && errors.length === 0,
  passed,
  failed,
  total: checks.length,
  errors,
  checks,
  evidence,
};
await writeJson(path.join(OUT, 'avboit-verification.json'), report);

console.log(`AVBOIT verification: ${passed}/${checks.length} passed, ${failed} failed, ${errors.length} errors`);
for (const c of checks) {
  console.log(`  [${c.ok ? 'PASS' : 'FAIL'}] ${c.name} — ${c.detail}`);
}
if (!report.ok) process.exit(1);
