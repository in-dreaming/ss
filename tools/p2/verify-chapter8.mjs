import { mkdir } from 'node:fs/promises';
import path from 'node:path';
import { ROOT, writeJson } from '../cook/util.mjs';
import { openRuntime, captureCanvas as capture, diff } from './feature-probe.mjs';

/**
 * Chapter 8 (§8.1 TAA/TAAU, §8.2 Scene-Linear P16_Post, §8.3 3-Tier Resolution
 * & Tangent-Plane JBU, §8.4 Single-Pass 2-MRT P07a & REBLUR-lite)
 * end-to-end real Chrome/WebGPU SIGNED GPU readback + raw-canvas A/B verifier.
 *
 * Run against a live Vite server (`pnpm dev` on port 5189):
 *   pnpm verify:chapter8
 */
const OUT = path.join(ROOT, 'reports', 'p2');
const CAPTURES = path.join(OUT, 'captures');

const checks = [];
const evidence = {};
const check = (name, ok, detail = '') => {
  const pass = ok === true;
  checks.push({ name, ok: pass, detail });
  console.log(`${pass ? 'PASS' : 'FAIL'} | ${name}${detail ? ` — ${detail}` : ''}`);
};

async function waitFrames(page, n = 8) {
  await page.evaluate(async (count) => {
    const api = window.__P2_RUNTIME;
    if (api.status().paused) {
      for (let i = 0; i < count; i += 1) {
        const prev = api.status().frameIndex;
        api.stepFrame();
        while (api.status().frameIndex === prev) {
          await new Promise((r) => requestAnimationFrame(r));
        }
      }
      return;
    }
    const start = api.status().frameIndex;
    while (api.status().frameIndex < start + count) {
      await new Promise((r) => requestAnimationFrame(r));
    }
  }, n);
}

async function stepOne(page) {
  await page.evaluate(async () => {
    const api = window.__P2_RUNTIME;
    const prev = api.status().frameIndex;
    api.stepFrame();
    while (api.status().frameIndex === prev) {
      await new Promise((r) => requestAnimationFrame(r));
    }
  });
}

async function patchConfig(page, patch) {
  await page.evaluate((p) => {
    const api = window.__P2_RUNTIME;
    const cfg = api.getConfig();
    const next = { ...cfg };
    for (const [k, v] of Object.entries(p)) {
      if (v && typeof v === 'object' && !Array.isArray(v) && cfg[k] && typeof cfg[k] === 'object') {
        next[k] = { ...cfg[k], ...v };
      } else {
        next[k] = v;
      }
    }
    api.setConfig(next);
  }, patch);
}

async function setCamera(page, position, target, fovDegrees = 45, preserveHistory = false) {
  await page.evaluate(([pos, tgt, fov, preserve]) => {
    window.__P2_RUNTIME.setCamera(
      { position: pos, target: tgt, fovDegrees: fov, near: 0.05, far: 120 },
      { preserveHistory: preserve },
    );
  }, [position, target, fovDegrees, preserveHistory]);
}

function lumaMean(stats) {
  return 0.2126 * stats.mean[0] + 0.7152 * stats.mean[1] + 0.0722 * stats.mean[2];
}

await mkdir(CAPTURES, { recursive: true });
const { browser, page, errors } = await openRuntime({ viewport: { width: 1280, height: 720 } });

try {
  // -------------------------------------------------------------------------
  // 0. Load t01_cornell_box (stable multi-surface emissive + indirect GI scene)
  // -------------------------------------------------------------------------
  await page.evaluate(() => window.__P2_RUNTIME.setScene('t01_color_bounce_box'));
  await page.waitForFunction(
    () => window.__P2_RUNTIME.status().log.some((l) => l.startsWith('scene ready: t01_color_bounce_box')),
    null,
    { timeout: 30000 },
  );
  await page.evaluate(() => window.__P2_RUNTIME.setPaused(true));
  await patchConfig(page, {
    fog: { mode: 'off' },
    fsss: { enabled: false, variant: 'off' },
    post: {
      taa: true,
      autoExposure: false,
      bloom: false,
      depthOfField: false,
      motionBlur: false,
      exposureEV: 0,
    },
    resolution: { dynamic: false },
    transport: { backend: 'ssilvb', scale: 1.0 },
  });
  await setCamera(page, [0, 1.4, 4.4], [0, 1.35, 0], 45, false);
  await waitFrames(page, 10);

  // =========================================================================
  // §8.4 — Single-Pass 2-MRT P07a_Transport & REBLUR-lite
  // =========================================================================
  const ch8Base = await page.evaluate(async () => {
    const api = window.__P2_RUNTIME;
    const st = api.status();
    const activeIds = (st.graph?.passes ?? []).map((p) => p.id);
    const ch8 = await api.readChapter8Stats();
    const dirRad = await api.readSignalStats('DirectionalRadiance');
    const dirSh = await api.readSignalStats('transport:DirectionalSH');
    const idi = await api.readSignalStats('IndirectDiffuseIrradiance');
    return { activeIds, ch8, dirRad, dirSh, idi };
  });
  evidence.section84 = ch8Base;

  check(
    '§8.4 P07a_Transport fused into single-pass 2-MRT (P07a_SH removed, 2 attachments)',
    ch8Base.activeIds.includes('P07a_Transport')
      && !ch8Base.activeIds.includes('P07a_SH')
      && ch8Base.ch8.p07aMrtAttachments === 2,
    `hasP07a=${ch8Base.activeIds.includes('P07a_Transport')} hasP07a_SH=${ch8Base.activeIds.includes('P07a_SH')} mrtCount=${ch8Base.ch8.p07aMrtAttachments}`,
  );
  check(
    '§8.4 2-MRT attachment #0 (DirectionalRadiance) & #1 (signed transport:DirectionalSH) GPU readback both valid',
    lumaMean(ch8Base.dirRad) > 0.005
      && ch8Base.dirRad.nanCount === 0
      && ch8Base.dirSh.nanCount === 0
      && ch8Base.dirSh.min[0] < -0.01
      && ch8Base.dirSh.max[0] > 0.01,
    `radLuma=${lumaMean(ch8Base.dirRad).toFixed(4)} shX=[${ch8Base.dirSh.min[0].toFixed(3)}, ${ch8Base.dirSh.max[0].toFixed(3)}]`,
  );
  check(
    '§8.4 REBLUR-lite encodes converged temporal age in IndirectDiffuseIrradiance.a',
    ch8Base.idi.nanCount === 0
      && ch8Base.idi.mean[3] > 0.15
      && ch8Base.idi.max[3] <= 1.001,
    `ageMean=${ch8Base.idi.mean[3].toFixed(4)} ageMax=${ch8Base.idi.max[3].toFixed(4)}`,
  );

  // =========================================================================
  // §8.3 — Half-Res AOFilteredDepth + Tangent-Plane JBU + 3-Tier Resolution
  // =========================================================================
  const aoHalfCheck = await page.evaluate(async () => {
    const api = window.__P2_RUNTIME;
    const ao = await api.readSignalStats('AOFilteredDepth');
    const sd = await api.readSignalStats('SceneDepth');
    const ch8 = await api.readChapter8Stats();
    return { ao, sd, res: ch8.resolution };
  });
  check(
    '§8.3 AOFilteredDepth upgraded from 1/4 to 1/2 resolution with valid normalized depth & AO',
    aoHalfCheck.ao.width === Math.ceil(aoHalfCheck.res.renderSize[0] / 2)
      && aoHalfCheck.ao.height === Math.ceil(aoHalfCheck.res.renderSize[1] / 2)
      && aoHalfCheck.ao.nanCount === 0
      && aoHalfCheck.ao.mean[3] > 0.25 && aoHalfCheck.ao.mean[3] < 0.995
      && Math.abs(aoHalfCheck.ao.mean[0] - aoHalfCheck.sd.mean[0]) < 0.08,
    `aoSize=${aoHalfCheck.ao.width}x${aoHalfCheck.ao.height} renderSize=${aoHalfCheck.res.renderSize.join('x')} aoMean=${aoHalfCheck.ao.mean[3].toFixed(4)} aoDepth=${aoHalfCheck.ao.mean[0].toFixed(4)} sdDepth=${aoHalfCheck.sd.mean[0].toFixed(4)}`,
  );

  // Signal-tier decoupling: transport.scale = 0.5 genuinely resizes DirectionalRadiance to half-res
  // while reflection.scale = 1.0 independently keeps refl:HitBuffer at full renderSize!
  await patchConfig(page, { transport: { scale: 0.5 }, reflection: { scale: 1.0 } });
  await waitFrames(page, 6);
  const halfSignal = await page.evaluate(async () => {
    const api = window.__P2_RUNTIME;
    const ch8 = await api.readChapter8Stats();
    const dir = await api.readSignalStats('DirectionalRadiance');
    const idi = await api.readSignalStats('IndirectDiffuseIrradiance');
    const hit = await api.readSignalStats('refl:HitBuffer');
    return { res: ch8.resolution, dir, idi, hit };
  });
  check(
    '§8.3 signalSize (transport.scale=0.5) & reflectionSignalSize (reflection.scale=1.0) decouple cleanly and upsampled back to renderSize via tangent-plane JBU GPU readback',
    halfSignal.dir.width === Math.ceil(halfSignal.res.renderSize[0] * 0.5)
      && halfSignal.hit.width === halfSignal.res.renderSize[0]
      && halfSignal.idi.width === halfSignal.res.renderSize[0]
      && halfSignal.idi.nanCount === 0
      && lumaMean(halfSignal.idi) > 0.005,
    `signal=${halfSignal.dir.width}x${halfSignal.dir.height} reflHit=${halfSignal.hit.width}x${halfSignal.hit.height} idi=${halfSignal.idi.width}x${halfSignal.idi.height} idiLuma=${lumaMean(halfSignal.idi).toFixed(4)}`,
  );
  await patchConfig(page, { transport: { scale: 1.0 }, reflection: { scale: 0.5 } });
  await waitFrames(page, 6);
  const halfRefl = await page.evaluate(async () => {
    const api = window.__P2_RUNTIME;
    const ch8 = await api.readChapter8Stats();
    const dir = await api.readSignalStats('DirectionalRadiance');
    const hit = await api.readSignalStats('refl:HitBuffer');
    const spec = await api.readSignalStats('IndirectSpecularRadiance');
    return { res: ch8.resolution, dir, hit, spec };
  });
  check(
    '§8.3 reflection.scale=0.5 independently resizes refl:HitBuffer with nearest-texel P09 resolve & zero NaNs',
    halfRefl.hit.width === Math.ceil(halfRefl.res.renderSize[0] * 0.5)
      && halfRefl.dir.width === halfRefl.res.renderSize[0]
      && halfRefl.spec.width === halfRefl.res.renderSize[0]
      && halfRefl.spec.nanCount === 0,
    `dir=${halfRefl.dir.width}x${halfRefl.dir.height} reflHit=${halfRefl.hit.width}x${halfRefl.hit.height} spec=${halfRefl.spec.width}x${halfRefl.spec.height}`,
  );
  await patchConfig(page, { transport: { scale: 1.0 }, reflection: { scale: 1.0 } });
  await waitFrames(page, 6);

  // Dynamic resolution + TAAU decoupling: renderSize = 0.75x while displaySize & FinalHDR stay 1280x720
  const fullResPath = path.join(CAPTURES, 'ch8-taa-native-1x.png');
  await capture(page, fullResPath);
  await patchConfig(page, { resolution: { dynamic: true } });
  await page.evaluate(() => window.__P2_RUNTIME.setDynamicScaleOverride(0.75));
  await waitFrames(page, 12);
  const taauState = await page.evaluate(async () => {
    const api = window.__P2_RUNTIME;
    const ch8 = await api.readChapter8Stats();
    const gbuf = await api.readSignalStats('GBuffer#0');
    const finalHdr = await api.readSignalStats('FinalHDR');
    return { res: ch8.resolution, gbuf, finalHdr };
  });
  const taauPath = path.join(CAPTURES, 'ch8-taau-075x.png');
  await capture(page, taauPath);
  const taauVsNative = await diff(fullResPath, taauPath);
  evidence.section83 = { aoHalfCheck, halfSignal, taauState, taauVsNative };

  check(
    '§8.3 Dynamic resolution GPU readback decouples renderSize (0.75x GBuffer) from displaySize (1.0x TAAU FinalHDR)',
    taauState.gbuf.width === taauState.res.renderSize[0]
      && taauState.res.renderSize[0] < taauState.res.displaySize[0]
      && taauState.finalHdr.width === taauState.res.displaySize[0]
      && taauState.finalHdr.nanCount === 0
      && taauVsNative.meanAbsDiff < 12.0,
    `gbuf=${taauState.gbuf.width}x${taauState.gbuf.height} finalHDR=${taauState.finalHdr.width}x${taauState.finalHdr.height} taauVsNativeMAD=${taauVsNative.meanAbsDiff.toFixed(3)}`,
  );
  await page.evaluate(() => window.__P2_RUNTIME.setDynamicScaleOverride(null));
  await patchConfig(page, { resolution: { dynamic: false } });
  await waitFrames(page, 6);

  // =========================================================================
  // §8.1 — Complete TAA / TAAU (Halton Jitter, Zero Fake Velocity, Deterministic Freeze, A/B)
  // =========================================================================
  const jitterSamples = [];
  for (let i = 0; i < 4; i += 1) {
    await stepOne(page);
    const s = await page.evaluate(async () => {
      const api = window.__P2_RUNTIME;
      const ch8 = await api.readChapter8Stats();
      const vel = await api.readSignalStats('VelocityBuffer');
      return { jitterUV: ch8.jitterUV, vel };
    });
    jitterSamples.push(s);
  }
  const uniqueJitters = new Set(jitterSamples.map((s) => `${s.jitterUV[0].toFixed(7)},${s.jitterUV[1].toFixed(7)}`));
  const maxStaticVel = Math.max(...jitterSamples.map((s) => Math.max(
    Math.abs(s.vel.min[0]), Math.abs(s.vel.max[0]),
    Math.abs(s.vel.min[1]), Math.abs(s.vel.max[1]),
  )));
  check(
    '§8.1 Halton(2,3) projection jitter advances across frames with ZERO fake velocity on static geometry',
    uniqueJitters.size === 4 && maxStaticVel < 1e-4,
    `uniquePhases=${uniqueJitters.size}/4 maxStaticVelRG=${maxStaticVel.toExponential(2)}`,
  );

  // Deterministic capture freezes jitterUV=[0,0] and guarantees 0.000000 consecutive frame diff
  await page.evaluate(() => window.__P2_RUNTIME.setDeterministicCapture(true, { seedFrame: 42 }));
  await waitFrames(page, 14);
  const detAPath = path.join(CAPTURES, 'ch8-det-a.png');
  const detBPath = path.join(CAPTURES, 'ch8-det-b.png');
  await capture(page, detAPath);
  const detJitter = await page.evaluate(async () => (await window.__P2_RUNTIME.readChapter8Stats()).jitterUV);
  await stepOne(page);
  await capture(page, detBPath);
  const detDiff = await diff(detAPath, detBPath);
  check(
    '§8.1 deterministicCapture freezes Halton jitterUV=[0,0] with exact 0.000000 consecutive-frame diff',
    detJitter[0] === 0 && detJitter[1] === 0 && detDiff.meanAbsDiff === 0,
    `jitter=[${detJitter[0]}, ${detJitter[1]}] detMAD=${detDiff.meanAbsDiff.toFixed(6)}`,
  );
  await page.evaluate(() => window.__P2_RUNTIME.setDeterministicCapture(false));

  // TAA ON vs OFF raw-canvas A/B
  await patchConfig(page, { post: { taa: false } });
  await waitFrames(page, 4);
  const taaOffPath = path.join(CAPTURES, 'ch8-taa-off.png');
  await capture(page, taaOffPath);
  await patchConfig(page, { post: { taa: true } });
  await waitFrames(page, 12);
  const taaOnPath = path.join(CAPTURES, 'ch8-taa-on.png');
  await capture(page, taaOnPath);
  const taaAb = await diff(taaOffPath, taaOnPath);
  evidence.section81 = { jitterSamples: jitterSamples.map((s) => s.jitterUV), maxStaticVel, detDiff, taaAb };
  check(
    '§8.1 TAA ON vs OFF produces measurable sub-pixel anti-aliasing raw-canvas A/B delta',
    taaAb.changedFraction > 0.002 && taaAb.meanAbsDiff > 0.05 && taaAb.meanAbsDiff < 25,
    `changedFrac=${(taaAb.changedFraction * 100).toFixed(2)}% MAD=${taaAb.meanAbsDiff.toFixed(3)}`,
  );

  // =========================================================================
  // §8.2 — P16_Post Scene-Linear Chain (Zero-Cost Pruning, AutoExposure, Bloom, DOF, MotionBlur)
  // =========================================================================
  // Keep deterministicCapture ON for crisp, noise-free Post A/B comparisons
  await page.evaluate(() => window.__P2_RUNTIME.setDeterministicCapture(true, { seedFrame: 100 }));
  await patchConfig(page, {
    post: { taa: true, autoExposure: false, bloom: false, depthOfField: false, motionBlur: false, exposureEV: 0 },
  });
  await waitFrames(page, 4);

  const postOffSnapshot = await page.evaluate(async () => {
    const api = window.__P2_RUNTIME;
    const ids = (api.status().graph?.passes ?? []).map((p) => p.id);
    const srcRad = await api.readSignalStats('SourceRadiance');
    const finalHdr = await api.readSignalStats('FinalHDR');
    return { ids, srcRad, finalHdr };
  });
  const postOffPath = path.join(CAPTURES, 'ch8-post-off.png');
  await capture(page, postOffPath);
  const prunedAllPost = ['P16a_AutoExposure', 'P16b_MotionBlur', 'P16c_DepthOfField', 'P16d_PostCompose']
    .every((id) => !postOffSnapshot.ids.includes(id));
  check(
    '§8.2 All four P16_Post passes are pruned at zero GPU cost when disabled',
    prunedAllPost,
    `activeP16Post=${postOffSnapshot.ids.filter((id) => id.startsWith('P16') && id !== 'P16_HistoryCopy').join(',') || 'none'}`,
  );

  // --- Bloom A/B + T14 SourceRadiance Isolation -----------------------------
  await patchConfig(page, { post: { bloom: true } });
  await waitFrames(page, 4);
  const bloomSnapshot = await page.evaluate(async () => {
    const api = window.__P2_RUNTIME;
    const srcRad = await api.readSignalStats('SourceRadiance');
    const postHdr = await api.readSignalStats('post:PostHDR');
    return { srcRad, postHdr };
  });
  const bloomPath = path.join(CAPTURES, 'ch8-post-bloom.png');
  await capture(page, bloomPath);
  const bloomDiff = await diff(postOffPath, bloomPath);
  const srcIsolationDelta = Math.abs(lumaMean(bloomSnapshot.srcRad) - lumaMean(postOffSnapshot.srcRad));
  check(
    '§8.2 Bloom (Karis 13-tap + 3×3 Tent) GPU readback lifts post:PostHDR & raw canvas while keeping SourceRadiance strictly isolated (T14)',
    lumaMean(bloomSnapshot.postHdr) > lumaMean(postOffSnapshot.finalHdr) + 0.002
      && bloomDiff.meanAbsDiff > 0.15
      && bloomSnapshot.postHdr.nanCount === 0
      && srcIsolationDelta < 1e-4,
    `baseLuma=${lumaMean(postOffSnapshot.finalHdr).toFixed(4)} bloomLuma=${lumaMean(bloomSnapshot.postHdr).toFixed(4)} canvasMAD=${bloomDiff.meanAbsDiff.toFixed(3)} T14_srcDelta=${srcIsolationDelta.toExponential(2)}`,
  );

  // --- Auto Exposure Compute 64-bin Histogram (True Dark vs Bright Scene + EV Bias Preservation) ---
  // Step 1: Real scene radiance change via dynamic_screen emitter (dark [0.02] vs bright [10.0]) at EV=0
  await page.evaluate(async () => {
    const api = window.__P2_RUNTIME;
    await api.setLightRigPreset('dynamic_screen');
    api.setDynamicScreenSolid(0, [0.02, 0.02, 0.02]);
  });
  await patchConfig(page, {
    post: { bloom: false, autoExposure: true, exposureEV: 0 },
  });
  await waitFrames(page, 16);
  const aeDark = await page.evaluate(async () => (await window.__P2_RUNTIME.readChapter8Stats()).autoExposure);
  const aeDarkPath = path.join(CAPTURES, 'ch8-post-ae-dark.png');
  await capture(page, aeDarkPath);

  await page.evaluate(() => {
    window.__P2_RUNTIME.setDynamicScreenSolid(0, [10.0, 10.0, 10.0]);
  });
  await waitFrames(page, 16);
  const aeBrightSnapshot = await page.evaluate(async () => {
    const api = window.__P2_RUNTIME;
    const ae = (await api.readChapter8Stats()).autoExposure;
    const postHdr = await api.readSignalStats('post:PostHDR');
    return { ae, postHdr };
  });
  const aeBright = aeBrightSnapshot.ae;
  const aeBrightPath = path.join(CAPTURES, 'ch8-post-ae-bright.png');
  await capture(page, aeBrightPath);

  // Step 2: EV Bias (+2 EV) with Auto Exposure ON must brighten output WITHOUT being cancelled out by AE metering!
  await patchConfig(page, { post: { bloom: false, autoExposure: true, exposureEV: 2.0 } });
  await waitFrames(page, 12);
  const aeBiasSnapshot = await page.evaluate(async () => {
    const api = window.__P2_RUNTIME;
    const ae = (await api.readChapter8Stats()).autoExposure;
    const postHdr = await api.readSignalStats('post:PostHDR');
    return { ae, postHdr };
  });
  // Restore scene default light rig before DOF / Motion Blur checks
  await page.evaluate(() => window.__P2_RUNTIME.setLightRigPreset(null));
  const targetDriftRel = Math.abs(aeBiasSnapshot.ae.targetExposure - aeBright.targetExposure) / Math.max(aeBright.targetExposure, 1e-4);

  check(
    '§8.2 Auto Exposure Compute 64-bin atomicAdd GPU readback histogram adapts in SIGNED opposite directions to real scene radiance (dark > bright)',
    aeDark.totalSamples === 128 * 72
      && aeBright.totalSamples === 128 * 72
      && aeDark.nonZeroBins >= 2
      && aeBright.nonZeroBins >= 4
      && aeDark.targetExposure > aeBright.targetExposure * 2.0
      && aeDark.adaptedExposure > aeBright.adaptedExposure * 1.5,
    `samples=${aeDark.totalSamples} bins(dark/bright)=${aeDark.nonZeroBins}/${aeBright.nonZeroBins} targetExp(dark/bright)=${aeDark.targetExposure.toFixed(3)}/${aeBright.targetExposure.toFixed(3)} adapted=${aeDark.adaptedExposure.toFixed(3)}/${aeBright.adaptedExposure.toFixed(3)}`,
  );
  check(
    '§8.2 Auto Exposure preserves manual exposureEV (+2 EV) as true exposure compensation without cancelling it out',
    targetDriftRel < 0.08
      && lumaMean(aeBiasSnapshot.postHdr) > lumaMean(aeBrightSnapshot.postHdr) * 2.5,
    `targetDriftRel=${(targetDriftRel * 100).toFixed(2)}% postLuma(EV0/EV+2)=${lumaMean(aeBrightSnapshot.postHdr).toFixed(4)}/${lumaMean(aeBiasSnapshot.postHdr).toFixed(4)}`,
  );

  // --- Depth of Field (Thin-Lens Layered CoC + Next-Frame Importance Feedback) ---
  await patchConfig(page, { post: { autoExposure: false, bloom: false, exposureEV: 0, depthOfField: false } });
  await setCamera(page, [0, 1.35, 3.2], [0, 1.35, 0], 45, false);
  await waitFrames(page, 4);
  const dofOffPath = path.join(CAPTURES, 'ch8-post-dof-off.png');
  await capture(page, dofOffPath);

  await patchConfig(page, { post: { depthOfField: true } });
  await waitFrames(page, 4);
  const dofStats = await page.evaluate(async () => {
    const api = window.__P2_RUNTIME;
    const dofHdr = await api.readSignalStats('post:DofHDR');
    const imp = await api.readSignalStats('post:ImportanceFeedback');
    return { dofHdr, imp };
  });
  const dofOnPath = path.join(CAPTURES, 'ch8-post-dof-on.png');
  await capture(page, dofOnPath);
  const dofDiff = await diff(dofOffPath, dofOnPath);
  check(
    '§8.2 Depth of Field (layered CoC) produces signed bokeh raw-canvas A/B delta & valid post:ImportanceFeedback [0.35, 1.0]',
    dofStats.dofHdr.nanCount === 0
      && dofDiff.meanAbsDiff > 0.25
      && dofStats.imp.min[0] >= 0.34
      && dofStats.imp.max[0] <= 1.001
      && (dofStats.imp.max[0] - dofStats.imp.min[0]) > 0.05,
    `dofMAD=${dofDiff.meanAbsDiff.toFixed(3)} cocMean=${dofStats.dofHdr.mean[3].toFixed(3)} importance=[${dofStats.imp.min[0].toFixed(3)}, ${dofStats.imp.max[0].toFixed(3)}]`,
  );

  // --- Motion Blur (Jimenez TileMaxVel + NeighborMaxVel + Depth-Aware Reconstruct) ---
  await patchConfig(page, { post: { depthOfField: false, motionBlur: false, taa: false } });
  await setCamera(page, [-0.35, 1.4, 4.4], [0, 1.35, 0], 45, false);
  await stepOne(page);
  await setCamera(page, [0.35, 1.4, 4.4], [0, 1.35, 0], 45, true);
  await stepOne(page);
  const mbOffPath = path.join(CAPTURES, 'ch8-post-mb-off.png');
  await capture(page, mbOffPath);

  await patchConfig(page, { post: { motionBlur: true } });
  await setCamera(page, [-0.35, 1.4, 4.4], [0, 1.35, 0], 45, false);
  await stepOne(page);
  await setCamera(page, [0.35, 1.4, 4.4], [0, 1.35, 0], 45, true);
  await stepOne(page);
  const mbStats = await page.evaluate(async () => {
    const api = window.__P2_RUNTIME;
    const mb = await api.readSignalStats('post:MotionBlurHDR');
    const vel = await api.readSignalStats('VelocityBuffer');
    const imp = await api.readSignalStats('post:ImportanceFeedback');
    return { mb, vel, imp };
  });
  const mbOnPath = path.join(CAPTURES, 'ch8-post-mb-on.png');
  await capture(page, mbOnPath);
  const mbDiff = await diff(mbOffPath, mbOnPath);
  check(
    '§8.2 Motion Blur (Jimenez Tile Dilate + depth-aware blur) blurs moving pixels & writes post:ImportanceFeedback even with DOF off',
    mbStats.mb.nanCount === 0
      && mbStats.mb.max[3] > 0.25
      && mbDiff.meanAbsDiff > 0.3
      && mbStats.imp.min[0] >= 0.34
      && mbStats.imp.min[0] < 0.9,
    `mbSpeedNormMax=${mbStats.mb.max[3].toFixed(3)} mbMAD=${mbDiff.meanAbsDiff.toFixed(3)} impRange=[${mbStats.imp.min[0].toFixed(3)}, ${mbStats.imp.max[0].toFixed(3)}]`,
  );

  evidence.section82 = {
    prunedAllPost,
    bloom: { baseLuma: lumaMean(postOffSnapshot.finalHdr), bloomLuma: lumaMean(bloomSnapshot.postHdr), bloomDiff, srcIsolationDelta },
    autoExposure: {
      dark: { totalSamples: aeDark.totalSamples, nonZeroBins: aeDark.nonZeroBins, targetExposure: aeDark.targetExposure, adaptedExposure: aeDark.adaptedExposure },
      bright: { totalSamples: aeBright.totalSamples, nonZeroBins: aeBright.nonZeroBins, targetExposure: aeBright.targetExposure, adaptedExposure: aeBright.adaptedExposure },
      aeCanvasDiff: await diff(aeDarkPath, aeBrightPath),
    },
    dof: { dofDiff, cocMean: dofStats.dofHdr.mean[3], importanceRange: [dofStats.imp.min[0], dofStats.imp.max[0]] },
    motionBlur: { mbDiff, speedNormMax: mbStats.mb.max[3] },
  };

  check('Zero console / WebGPU validation errors across entire Chapter 8 suite', errors.length === 0, `errors=${errors.length}`);

  const passed = checks.filter((c) => c.ok).length;
  const failed = checks.length - passed;
  const report = {
    schemaVersion: '1.0.0',
    generatedAtUTC: new Date().toISOString(),
    method: 'SIGNED WebGPU GPU readback + raw-canvas A/B verification (Chapter 8: TAA/TAAU, P16_Post, 3-Tier Resolution + JBU, P07a 2-MRT + REBLUR-lite)',
    ok: failed === 0 && errors.length === 0,
    passed,
    failed,
    total: checks.length,
    errors,
    checks,
    evidence,
  };
  await writeJson(path.join(OUT, 'chapter8-verification.json'), report);
  console.log(`\nChapter 8 verification: ${passed}/${checks.length} passed, ${failed} failed, ${errors.length} errors.`);
  if (!report.ok) {
    process.exitCode = 1;
  }
} finally {
  await browser.close();
}
