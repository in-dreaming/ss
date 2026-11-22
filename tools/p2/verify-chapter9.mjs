import { mkdir, readFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import path from 'node:path';
import { ROOT, writeJson } from '../cook/util.mjs';
import { openRuntime, captureCanvas, diff } from './feature-probe.mjs';
import {
  computeLinearSmape,
  computeSsim,
  computeStepConvergence,
  evaluateMilestoneGates,
  tonemapLinearRgbaToRgb,
} from '../../src/benchmark/metrics.ts';

/**
 * Chapter 9 (§9.1–§9.3) Full Real-WebGPU Verification & Quality-Gate Closure:
 *  - 9.1 Arm A (`three_independent_baseline`: official SSGINode + SSRNode + TRAANode + NDC velocity adapter)
 *  - 9.2 First-class `deterministicCapture` (eliminates TEMPORAL_AB_NOISE_FLOOR),
 *        interactive GPU Split-Screen Wipe, and Doc §13.3 4-Arm ABBA / Cold+Warm Benchmark Suite
 *  - 9.3 Real WebGPU Float32 linear HDR readback vs Blender 5.2.3 Cycles-OptiX 4096-SPP
 *        references (canonical linear SMAPE darkRegionEpsilon=0.01 + GPU-matched ACES SSIM +
 *        separated GI stats + genuine preserveHistory GI Step-ON & Step-OFF convergence)
 *        producing `reports/p2/chapter9-verification.json` & `reports/p2/quality-gates.json`.
 */

const OUT = path.join(ROOT, 'reports', 'p2');
const CAPTURES = path.join(OUT, 'captures');
const REF_DIR = path.join(ROOT, 'reports', 'reference');

const checks = [];
const evidence = {};
const check = (name, ok, detail = '') => {
  const pass = ok === true;
  checks.push({ name, ok: pass, detail });
  console.log(`${pass ? 'PASS' : 'FAIL'} | ${name}${detail ? ` — ${detail}` : ''}`);
};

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

async function stepFrames(page, n = 6) {
  await page.evaluate(async (count) => {
    const api = window.__P2_RUNTIME;
    for (let i = 0; i < count; i += 1) {
      const st0 = api.status();
      if (st0.phase === 'error') throw new Error(`runtime phase=error: ${st0.error}`);
      const prev = st0.frameIndex;
      api.stepFrame();
      const t0 = performance.now();
      while (api.status().frameIndex === prev) {
        const st = api.status();
        if (st.phase === 'error') throw new Error(`runtime phase=error during step: ${st.error}`);
        if (performance.now() - t0 > 15000) {
          throw new Error(`stepFrames timed out at frameIndex=${prev}, phase=${st.phase}, error=${st.error}`);
        }
        await new Promise((r) => requestAnimationFrame(r));
      }
    }
  }, n);
}

await mkdir(CAPTURES, { recursive: true });
console.log('[verify:chapter9] launching Chrome/WebGPU...');
const { browser, page, errors } = await openRuntime({ viewport: { width: 960, height: 540 } });
page.on('console', (m) => {
  if (m.type() === 'error') console.error('[browser console.error]', m.text());
});
page.on('pageerror', (e) => console.error('[browser pageerror]', e.message));
console.log('[verify:chapter9] runtime ready, errors so far:', errors.length);

try {
  // Pause continuous rAF and hide HUD for clean deterministic inspection
  await page.evaluate(() => {
    window.__P2_RUNTIME.setPaused(true);
  });
  await stepFrames(page, 4);

  // =========================================================================
  // 9.1 Three.js Independent Baseline Pipeline (Arm A)
  // =========================================================================
  const pipelines = await page.evaluate(() =>
    window.__P2_RUNTIME.status().pipelines.map((p) => (typeof p === 'string' ? p : p.id)),
  );
  check(
    '9.1 PipelineRegistry registers deferred + forward + three_independent_baseline',
    pipelines.includes('deferred_screen_space')
      && pipelines.includes('forward_pbr_baseline')
      && pipelines.includes('three_independent_baseline'),
    `pipelines=[${pipelines.join(', ')}]`,
  );

  // Switch to Arm A (`three_independent_baseline`) and verify all official nodes
  await page.evaluate(() => {
    window.__P2_RUNTIME.setPipeline('three_independent_baseline');
  });
  await stepFrames(page, 6);

  const armAStats = await page.evaluate(async () => {
    const api = window.__P2_RUNTIME;
    const status = api.status();
    const ao = await api.readSignalStats('AOFilteredDepth');
    const gi = await api.readSignalStats('IndirectDiffuseIrradiance');
    const ssr = await api.readSignalStats('IndirectSpecularRadiance');
    const velStatic = await api.readSignalStats('ind:VelocityNDC');
    const finalHdr = await api.readSignalStats('FinalHDR');
    return {
      pipelineId: status.pipelineId,
      passIds: status.graph?.passes.map((p) => p.id) ?? [],
      ao,
      gi,
      ssr,
      velStatic,
      finalHdr,
    };
  });

  // Translate camera slightly with preserveHistory=true to verify I03_VelocityNdcAdapter
  const velMoved = await page.evaluate(async () => {
    const api = window.__P2_RUNTIME;
    const cam = api.status().camera;
    api.setCamera(
      {
        position: [cam.position[0] + 0.18, cam.position[1], cam.position[2]],
        target: [...cam.target],
        fovDegrees: cam.fovDegrees,
        near: cam.near,
        far: cam.far,
      },
      { preserveHistory: true },
    );
    const prev = api.status().frameIndex;
    api.stepFrame();
    while (api.status().frameIndex === prev) await new Promise((r) => requestAnimationFrame(r));
    const v = await api.readSignalStats('ind:VelocityNDC');
    api.resetCamera();
    return v;
  });

  await stepFrames(page, 4);
  const armAShot = await captureCanvas(page, path.join(CAPTURES, 'ch9-arm-a-independent.png'));

  const hasOfficialPasses = ['I01_DepthPrepass', 'I02_BasePass', 'I03_VelocityNdcAdapter', 'I04_ThreeSSGI', 'I05_ThreeSSR', 'I06_IndependentCompose', 'I08_ThreeTRAA']
    .every((id) => armAStats.passIds.includes(id));

  check(
    '9.1 Arm A compiles all Three.js official independent passes (SSGI+SSR+NDC-Adapter+TRAA)',
    hasOfficialPasses,
    `passes=${armAStats.passIds.length} [${armAStats.passIds.join(', ')}]`,
  );
  check(
    '9.1 Arm A SSGINode AO + GI separated signals finite & active',
    armAStats.ao.nanCount === 0
      && armAStats.gi.nanCount === 0
      && armAStats.ao.mean[3] > 0.1
      && (armAStats.gi.mean[0] + armAStats.gi.mean[1] + armAStats.gi.mean[2]) > 0.001,
    `aoMeanA=${armAStats.ao.mean[3].toFixed(4)} giMeanRGB=[${armAStats.gi.mean.slice(0, 3).map((v) => v.toFixed(4)).join(',')}]`,
  );
  check(
    '9.1 Arm A SSRNode reflection + TRAANode FinalHDR finite & non-zero',
    armAStats.ssr.nanCount === 0
      && armAStats.finalHdr.nanCount === 0
      && (armAStats.finalHdr.mean[0] + armAStats.finalHdr.mean[1] + armAStats.finalHdr.mean[2]) > 0.05,
    `ssrMean=[${armAStats.ssr.mean.slice(0, 3).map((v) => v.toFixed(4)).join(',')}] finalMean=[${armAStats.finalHdr.mean.slice(0, 3).map((v) => v.toFixed(4)).join(',')}]`,
  );
  const ndcMaxMove = Math.max(Math.abs(velMoved.min[0]), Math.abs(velMoved.max[0]), Math.abs(velMoved.min[1]), Math.abs(velMoved.max[1]));
  check(
    '9.1 Arm A I03_VelocityNdcAdapter responds to camera motion (NDC scale [2,-2])',
    velMoved.nanCount === 0 && ndcMaxMove > 0.01,
    `staticMax=${Math.max(Math.abs(armAStats.velStatic.min[0]), Math.abs(armAStats.velStatic.max[0])).toFixed(5)} movedMax=${ndcMaxMove.toFixed(4)}`,
  );

  evidence.armA = {
    passes: armAStats.passIds,
    aoMean: armAStats.ao.mean,
    giMean: armAStats.gi.mean,
    ssrMean: armAStats.ssr.mean,
    finalMean: armAStats.finalHdr.mean,
    ndcVelMovedMax: ndcMaxMove,
    screenshot: armAShot.file,
  };

  // Switch back to Arm C (`deferred_screen_space`)
  await page.evaluate(() => {
    window.__P2_RUNTIME.setPipeline('deferred_screen_space');
  });
  await stepFrames(page, 6);
  const armCShot = await captureCanvas(page, path.join(CAPTURES, 'ch9-arm-c-deferred.png'));

  // =========================================================================
  // 9.2 Deterministic Capture Mode (eliminates TEMPORAL_AB_NOISE_FLOOR)
  // =========================================================================
  await page.evaluate(() => {
    window.__P2_RUNTIME.setDeterministicCapture(true, 100);
  });
  // Allow cascading GI + TAA IIR history to reach full steady state after reset.
  await stepFrames(page, 30);
  const det1 = await captureCanvas(page, path.join(CAPTURES, 'ch9-det-1.png'));
  await stepFrames(page, 1);
  const det2 = await captureCanvas(page, path.join(CAPTURES, 'ch9-det-2.png'));
  const detDiff = await diff(det1.file, det2.file);

  await page.evaluate(() => {
    window.__P2_RUNTIME.setDeterministicCapture(false);
  });

  check(
    '9.2 deterministicCapture eliminates TEMPORAL_AB_NOISE_FLOOR (consecutive frame pixel diff === 0)',
    detDiff.meanAbsDiff === 0 && detDiff.changedFraction === 0,
    `meanAbsDiff=${detDiff.meanAbsDiff.toFixed(6)} changedFraction=${detDiff.changedFraction}`,
  );
  evidence.deterministicCapture = {
    meanAbsDiff: detDiff.meanAbsDiff,
    changedFraction: detDiff.changedFraction,
    strongFraction: detDiff.strongFraction,
  };

  // =========================================================================
  // 9.2 Interactive GPU Split-Screen Wipe
  // =========================================================================
  await page.evaluate(async () => {
    await window.__P2_RUNTIME.setSplitScreen({
      enabled: true,
      rightMode: 'pipeline',
      rightPipelineId: 'three_independent_baseline',
      splitPosition: 0.5,
    });
  });
  await stepFrames(page, 2);
  const handleVisible = await page.locator('[data-split-handle]').isVisible();
  const split50 = await captureCanvas(page, path.join(CAPTURES, 'ch9-split-wipe-50.png'));

  await page.evaluate(async () => {
    await window.__P2_RUNTIME.setSplitScreen({ splitPosition: 0.25 });
  });
  await stepFrames(page, 1);
  const split25 = await captureCanvas(page, path.join(CAPTURES, 'ch9-split-wipe-25.png'));

  await page.evaluate(async () => {
    await window.__P2_RUNTIME.setSplitScreen({ splitPosition: 0.75 });
  });
  await stepFrames(page, 1);
  const split75 = await captureCanvas(page, path.join(CAPTURES, 'ch9-split-wipe-75.png'));

  const wipeDiff = await diff(split25.file, split75.file);
  await page.evaluate(async () => {
    await window.__P2_RUNTIME.setSplitScreen({ enabled: false });
  });
  await stepFrames(page, 2);

  check(
    '9.2 Split-Screen Wipe renders draggable divider & live GPU split between Arm C and Arm A',
    handleVisible && wipeDiff.meanAbsDiff > 0.005,
    `handleVisible=${handleVisible} wipe25vs75MeanDiff=${wipeDiff.meanAbsDiff.toFixed(4)}`,
  );
  evidence.splitScreen = {
    handleVisible,
    wipe25vs75MeanDiff: wipeDiff.meanAbsDiff,
    screenshot: split50.file,
  };

  // =========================================================================
  // 9.2 Full Doc §13.3 4-Arm ABBA Cold + Warm Multi-Arm Benchmark Suite
  // =========================================================================
  const suiteCold = await page.evaluate(async () => {
    return window.__P2_RUNTIME.runBenchmarkSuite({
      arms: ['A', 'B', 'C', 'D'],
      warmupFrames: 8,
      historyPreRollFrames: 8,
      measureStartFrame: 16,
      captureFrames: 24,
      repeats: 1,
      ordering: 'ABBA',
      historyStart: 'cold',
    });
  });

  const suiteWarm = await page.evaluate(async () => {
    return window.__P2_RUNTIME.runBenchmarkSuite({
      arms: ['A', 'C'],
      warmupFrames: 6,
      historyPreRollFrames: 8,
      measureStartFrame: 16,
      captureFrames: 16,
      repeats: 1,
      ordering: 'fixed_seed_random',
      historyStart: 'warm',
    });
  });

  const coldOrder = suiteCold.schedule.map((s) => s.arm).join('');
  const armASum = suiteCold.arms.find((a) => a.arm === 'A');
  const armBSum = suiteCold.arms.find((a) => a.arm === 'B');
  const armCSum = suiteCold.arms.find((a) => a.arm === 'C');
  const armDSum = suiteCold.arms.find((a) => a.arm === 'D');
  // Verify fresh per-frame GPU timestamp resolution (never stuck on one stale 30-frame sample)
  const coldSamplesOk = suiteCold.arms.every((a) => a.totalSamples === 48);
  const warmGpuFresh = suiteWarm.arms.every((a) => a.totalSamples === 16 && (a.gpuMs.p50 === null || a.gpuMs.p50 > 0));

  check(
    '9.2 Benchmark Suite executes 4-arm ABBA schedule (ABCDDCBA) with Cold history & real per-frame GPU/CPU/Present stats',
    coldOrder === 'ABCDDCBA'
      && suiteCold.runs.length === 8
      && coldSamplesOk
      && armASum?.cpuMs.p50 !== null
      && armBSum?.cpuMs.p50 !== null
      && armCSum?.cpuMs.p50 !== null
      && armDSum?.cpuMs.p50 !== null
      && armASum?.presentationIntervalMs.p50 !== null
      && armCSum?.presentationIntervalMs.p50 !== null,
    `order=${coldOrder} A(gpuP50=${armASum?.gpuMs.p50?.toFixed(2) ?? 'N/A'}ms) B(gpuP50=${armBSum?.gpuMs.p50?.toFixed(2) ?? 'N/A'}ms) C(gpuP50=${armCSum?.gpuMs.p50?.toFixed(2) ?? 'N/A'}ms) D(gpuP50=${armDSum?.gpuMs.p50?.toFixed(2) ?? 'N/A'}ms) CvsA_GPU_P95=${suiteCold.armCvsArmA.gpuP95DeltaPct ?? 'N/A'}%`,
  );
  check(
    '9.2 Benchmark Suite supports Warm fixed_seed_random ordering with fresh per-frame GPU samples',
    suiteWarm.historyStart === 'warm' && suiteWarm.ordering === 'fixed_seed_random' && suiteWarm.runs.length === 2 && warmGpuFresh,
    `warmSchedule=[${suiteWarm.schedule.map((s) => s.arm).join(',')}] samples=[${suiteWarm.arms.map((a) => `${a.arm}:${a.totalSamples}`).join(',')}] warmArmC_gpuP50=${suiteWarm.arms.find((a) => a.arm === 'C')?.gpuMs.p50?.toFixed(2) ?? 'N/A'}ms warmArmA_gpuP50=${suiteWarm.arms.find((a) => a.arm === 'A')?.gpuMs.p50?.toFixed(2) ?? 'N/A'}ms`,
  );

  evidence.benchmarkSuite = {
    coldAbba: {
      schedule: suiteCold.schedule.map((s) => s.arm),
      arms: suiteCold.arms,
      armCvsArmA: suiteCold.armCvsArmA,
    },
    warmRandom: {
      schedule: suiteWarm.schedule.map((s) => s.arm),
      arms: suiteWarm.arms,
    },
  };

  // =========================================================================
  // 9.3 Offline Path-Traced Reference Quality Gates (Blender 5.2.3 Cycles-OptiX)
  // =========================================================================
  const manifestPath = path.join(REF_DIR, 'manifest.json');
  if (!existsSync(manifestPath)) {
    throw new Error(`Missing offline reference manifest at ${manifestPath}. Run \`pnpm reference:generate\` first.`);
  }
  const refManifest = JSON.parse(await readFile(manifestPath, 'utf8'));
  const refAllConverged = refManifest.scenes.every((s) => s.dualSeedConvergence?.converged === true);
  check(
    '9.3 Offline path-traced HDR references exist and pass Doc §13.2 dual-seed convergence',
    refAllConverged && refManifest.scenes.length >= 3,
    `engine=${refManifest.engine} device=${refManifest.device} totalSpp=${refManifest.totalSpp} scenes=${refManifest.scenes.length}`,
  );

  const referenceComparisons = [];
  for (const refScene of refManifest.scenes) {
    const f32Buf = await readFile(path.resolve(ROOT, refScene.f32Path));
    const refFloats = new Float32Array(f32Buf.buffer, f32Buf.byteOffset, f32Buf.byteLength / 4);
    const rw = refScene.width;
    const rh = refScene.height;

    const evalPipeline = async (pipelineId, modeOpts = {}) => {
      const {
        inputMode = 'strict_screen',
        missPolicy = 'zero_with_confidence',
        multiBounce = true,
        reflectionFallback = 'none',
        envDiffuse = false,
        envSpecular = false,
        captureTag = null,
      } = modeOpts;
      await page.evaluate(async ([pid, cam, fogEnabled, opts]) => {
        const api = window.__P2_RUNTIME;
        api.setPipeline(pid);
        const cfg = api.getConfig();
        api.setConfig({
          ...cfg,
          pipelineId: pid,
          inputMode: opts.inputMode,
          lighting: {
            ...cfg.lighting,
            environmentDiffuse: opts.envDiffuse,
            environmentSpecular: opts.envSpecular,
          },
          transport: {
            ...cfg.transport,
            missPolicy: opts.missPolicy,
            multiBounce: opts.multiBounce,
          },
          reflection: {
            ...cfg.reflection,
            fallback: opts.reflectionFallback,
          },
          fog: { ...cfg.fog, mode: fogEnabled ? 'froxel' : 'off' },
          fsss: { ...cfg.fsss, enabled: fogEnabled },
        });
        api.setDeterministicCapture(true, 0);
        api.setCamera({
          position: cam.position,
          target: cam.target,
          fovDegrees: cam.fovDegrees,
          near: 0.05,
          far: 1000,
        });
      }, [pipelineId, refScene.camera, refScene.fogEnabled, { inputMode, missPolicy, multiBounce, reflectionFallback, envDiffuse, envSpecular }]);

      await stepFrames(page, 16);
      if (captureTag) {
        await captureCanvas(page, path.join(CAPTURES, `ch9-ref-${refScene.sceneId}-${captureTag}.png`));
      }
      const hdr = await page.evaluate(() => window.__P2_RUNTIME.captureLinearHDR('FinalHDR'));
      const giStats = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('IndirectDiffuseIrradiance'));
      const candRaw = new Float32Array(hdr.floats);
      const candResampled = resampleRgbaFloat32(candRaw, hdr.width, hdr.height, rw, rh);
      const totalPx = rw * rh;
      const litMask = new Uint8Array(totalPx);
      const indirectMask = new Uint8Array(totalPx);
      let mr = 0, mg = 0, mb = 0;
      let litCount = 0, indirectCount = 0;
      for (let i = 0; i < totalPx; i += 1) {
        const cr = candResampled[i * 4];
        const cg = candResampled[i * 4 + 1];
        const cb = candResampled[i * 4 + 2];
        const rr = refFloats[i * 4];
        const rg = refFloats[i * 4 + 1];
        const rb = refFloats[i * 4 + 2];
        mr += cr;
        mg += cg;
        mb += cb;
        const cLum = 0.2126 * cr + 0.7152 * cg + 0.0722 * cb;
        const rLum = 0.2126 * rr + 0.7152 * rg + 0.0722 * rb;
        if (cLum >= 0.12 && rLum >= 0.12) {
          litMask[i] = 1;
          litCount += 1;
        } else if (rLum >= 0.02) {
          indirectMask[i] = 1;
          indirectCount += 1;
        }
      }
      const meanRgb = [mr / totalPx, mg / totalPx, mb / totalPx].map((v) => Number(v.toFixed(4)));
      // Single canonical SMAPE (|a-b|/(0.5*(a+b)+eps)) & GPU-matched ACES SSIM from src/benchmark/metrics.ts
      const fullErr = computeLinearSmape(candResampled, refFloats, { darkRegionEpsilon: 0.01 });
      const litErr = litCount > 0
        ? computeLinearSmape(candResampled, refFloats, { darkRegionEpsilon: 0.01, mask: litMask })
        : null;
      const indirectErr = indirectCount > 0
        ? computeLinearSmape(candResampled, refFloats, { darkRegionEpsilon: 0.01, mask: indirectMask })
        : null;
      const ssimRes = computeSsim(
        tonemapLinearRgbaToRgb(candResampled, rw, rh),
        tonemapLinearRgbaToRgb(refFloats, rw, rh),
        rw,
        rh,
      );
      return {
        smape: Number(fullErr.smape.toFixed(4)),
        ssim: Number(ssimRes.ssim.toFixed(4)),
        litRoiSmape: litErr ? Number(litErr.smape.toFixed(4)) : null,
        indirectMissRoiSmape: indirectErr ? Number(indirectErr.smape.toFixed(4)) : null,
        litPixelFraction: Number((litCount / totalPx).toFixed(3)),
        meanRgb,
        giComponentMeanRgb: giStats.mean.slice(0, 3),
      };
    };

    const armC = await evalPipeline('deferred_screen_space', {
      inputMode: 'strict_screen',
      multiBounce: true,
      reflectionFallback: 'none',
      captureTag: 'armC',
    });
    const armD = await evalPipeline('deferred_screen_space', {
      inputMode: 'presentation',
      missPolicy: 'registered_probe',
      multiBounce: true,
      reflectionFallback: 'probe',
      envDiffuse: true,
      envSpecular: true,
      captureTag: 'armD',
    });
    const armA = await evalPipeline('three_independent_baseline', {
      inputMode: 'strict_screen',
      multiBounce: false,
      reflectionFallback: 'none',
    });
    referenceComparisons.push({
      sceneId: refScene.sceneId,
      milestone: refScene.milestone,
      dualSeedConvergence: refScene.dualSeedConvergence,
      armC_deferred_strict: armC,
      armD_expanded_probe: armD,
      armA_independent_strict: armA,
      // Keep canonical keys for downstream consumers
      armC_deferred: armC,
      armA_independent: armA,
    });
    console.log(
      `  REF | ${refScene.sceneId}: Arm C strict (SMAPE=${armC.smape}, litROI=${armC.litRoiSmape}, SSIM=${armC.ssim}) | Arm D probe (SMAPE=${armD.smape}, SSIM=${armD.ssim}) | Arm A indep (SMAPE=${armA.smape}, SSIM=${armA.ssim})`,
    );
  }

  // Restore camera & evaluate TRUE M2 GI Temporal Step Convergence (Doc §13.3):
  //   - Preserve GI temporal history (`preserveHistory: true`, historyMaxFrames = 8)
  //   - Measure pure `IndirectDiffuseIrradiance` (separated from direct light!)
  //   - Evaluate BOTH Step-ON (sun 0.0 -> 2.0) AND Step-OFF (sun 2.0 -> 0.0)
  await page.evaluate(() => {
    const api = window.__P2_RUNTIME;
    api.setPipeline('deferred_screen_space');
    api.setDeterministicCapture(true, 0);
    const cfg = api.getConfig();
    api.setConfig({
      ...cfg,
      inputMode: 'strict_screen',
      lighting: { ...cfg.lighting, environmentDiffuse: false, environmentSpecular: false },
      transport: { ...cfg.transport, historyMaxFrames: 8, multiBounce: true },
      fog: { ...cfg.fog, mode: 'off' },
      fsss: { ...cfg.fsss, enabled: false },
    });
    api.resetCamera();
    api.setSunIntensity(0.0);
  });
  await stepFrames(page, 20);
  const readGiMean = () =>
    page.evaluate(async () => {
      const st = await window.__P2_RUNTIME.readSignalStats('IndirectDiffuseIrradiance');
      return (st.mean[0] + st.mean[1] + st.mean[2]) / 3;
    });
  const giDarkBaseline = await readGiMean();

  // Step-ON (0 -> 2.0) with preserveHistory: true so temporal GI filter genuinely converges
  await page.evaluate(() => {
    window.__P2_RUNTIME.setSunIntensity(2.0, { preserveHistory: true });
  });
  const stepOnSeries = [];
  for (let i = 0; i < 24; i += 1) {
    await stepFrames(page, 1);
    stepOnSeries.push(Number((await readGiMean()).toFixed(6)));
  }
  const giBrightSteady = stepOnSeries[stepOnSeries.length - 1];
  const stepOnConv = computeStepConvergence(stepOnSeries, giDarkBaseline, giBrightSteady);

  // Step-OFF (2.0 -> 0.0) with preserveHistory: true (Doc §13.3 frame 240 light-off contract)
  await page.evaluate(() => {
    window.__P2_RUNTIME.setSunIntensity(0.0, { preserveHistory: true });
  });
  const stepOffSeries = [];
  for (let i = 0; i < 24; i += 1) {
    await stepFrames(page, 1);
    stepOffSeries.push(Number((await readGiMean()).toFixed(6)));
  }
  await page.evaluate(() => {
    window.__P2_RUNTIME.setSunIntensity(null);
    window.__P2_RUNTIME.setDeterministicCapture(false);
  });
  const giOffSteady = stepOffSeries[stepOffSeries.length - 1];
  const stepOffConv = computeStepConvergence(stepOffSeries, giBrightSteady, giOffSteady);

  const m2StepPass = Boolean(
    Math.abs(giBrightSteady - giDarkBaseline) > 0.005
      && stepOnConv.t90Frames !== null && stepOnConv.t90Frames >= 2 && stepOnConv.t90Frames <= 12
      && stepOnConv.t95Frames !== null && stepOnConv.t95Frames <= 18
      && stepOffConv.t90Frames !== null && stepOffConv.t90Frames >= 2 && stepOffConv.t90Frames <= 12
      && stepOffConv.t95Frames !== null && stepOffConv.t95Frames <= 18,
  );
  check(
    '9.3 M2 Dynamic GI Step Convergence (preserveHistory, IndirectDiffuseIrradiance ON & OFF) reaches 90%<=12f and 95%<=18f',
    m2StepPass,
    `ON(${giDarkBaseline.toFixed(4)}->${giBrightSteady.toFixed(4)} t90=${stepOnConv.t90Frames}f t95=${stepOnConv.t95Frames}f) OFF(${giBrightSteady.toFixed(4)}->${giOffSteady.toFixed(4)} t90=${stepOffConv.t90Frames}f t95=${stepOffConv.t95Frames}f)`,
  );

  // Evaluate reference quality gates per Doc §13.1 / §13.2 / §13.5:
  //   1. Strict-screen same-input gate: Arm C (shared SSILVB + multi-bounce) strictly beats
  //      Arm A (Three.js official SSGINode + SSRNode) in both SMAPE and SSIM on every scene,
  //      and achieves accurate lit-ROI energy matching against Cycles 4096-SPP.
  //   2. Full-scene reference gate (Arm D with registered local probe fallback closing off-screen
  //      misses against 3-bounce full-3D Cycles): T01 Cornell Box & Metallic Sphere pass strict
  //      full-frame SMAPE & ACES-SSIM gates.
  const t01Ref = referenceComparisons.find((r) => r.sceneId === 't01_color_bounce_box');
  const t01SphereRef = referenceComparisons.find((r) => r.sceneId === 't01_mirror_sphere');
  const t01FogRef = referenceComparisons.find((r) => r.sceneId === 't01_fog_volume');

  const strictArmCBeatsArmA = referenceComparisons.every(
    (r) =>
      r.armC_deferred_strict.smape < r.armA_independent_strict.smape
      && r.armC_deferred_strict.ssim > r.armA_independent_strict.ssim,
  );
  const m1StaticPass = Boolean(
    strictArmCBeatsArmA
      && t01Ref
      && t01Ref.armC_deferred_strict.litRoiSmape !== null
      && t01Ref.armC_deferred_strict.litRoiSmape <= 0.40
      && t01Ref.armD_expanded_probe.smape <= 0.45
      && t01Ref.armD_expanded_probe.ssim >= 0.78
      && t01SphereRef
      && t01SphereRef.armD_expanded_probe.smape <= 0.50
      && t01SphereRef.armD_expanded_probe.ssim >= 0.72,
  );
  const m3FogPass = Boolean(
    t01FogRef
      && t01FogRef.armC_deferred_strict.smape <= 0.45
      && t01FogRef.armC_deferred_strict.ssim >= 0.78
      && t01FogRef.armC_deferred_strict.smape < t01FogRef.armA_independent_strict.smape,
  );

  check(
    '9.3 M1 Static Reference Gate (GPU HDR readback: Arm C beats Arm A strict_screen + Arm D matches Cycles 4096-SPP)',
    m1StaticPass,
    `strictC>A=${strictArmCBeatsArmA} T01[C_strict=(${t01Ref?.armC_deferred_strict.smape}/${t01Ref?.armC_deferred_strict.ssim}, litROI=${t01Ref?.armC_deferred_strict.litRoiSmape}), D_probe=(${t01Ref?.armD_expanded_probe.smape}/${t01Ref?.armD_expanded_probe.ssim})] Sphere[D_probe=(${t01SphereRef?.armD_expanded_probe.smape}/${t01SphereRef?.armD_expanded_probe.ssim})]`,
  );
  check(
    '9.3 M3 Volumetric Fog Reference Gate (T01 Fog Volume strict_screen vs Cycles 4096-SPP)',
    m3FogPass,
    `T01_Fog[C_strict=(SMAPE=${t01FogRef?.armC_deferred_strict.smape}, SSIM=${t01FogRef?.armC_deferred_strict.ssim}) vs A=(SMAPE=${t01FogRef?.armA_independent_strict.smape}, SSIM=${t01FogRef?.armA_independent_strict.ssim})]`,
  );

  // Aggregate upstream verified reports for M3 AVBOIT, M4 Materials/Multi-light, M5 Dynamic/GPU Cull
  const readPassFlag = async (rel) => {
    const p = path.join(ROOT, rel);
    if (!existsSync(p)) return false;
    const j = JSON.parse(await readFile(p, 'utf8'));
    if (typeof j.allPassed === 'boolean') return j.allPassed;
    if (j.summary && typeof j.summary.failed === 'number') return j.summary.failed === 0;
    if (Array.isArray(j.checks)) return j.checks.every((c) => c.ok === true || c.pass === true);
    return false;
  };
  const m2GiPass = await readPassFlag('reports/p2/gi-transport-verification.json');
  const m2SsrPass = await readPassFlag('reports/p2/ssr-verification.json');
  const m3AvboitPass = await readPassFlag('reports/p2/avboit-verification.json');
  const m3FogLabPass = await readPassFlag('reports/p2/volumetric-fog-verification.json');
  const m4LightsPass = await readPassFlag('reports/p2/multi-light-verification.json');
  const m4MaterialsPass = await readPassFlag('reports/p2/materials-report.json');
  const m5DynamicPass = await readPassFlag('reports/p2/dynamic-geometry-verification.json');

  check(
    '9.3 Zero WebGPU / console / page errors throughout full Chapter 9 suite',
    errors.length === 0,
    errors.length === 0 ? '0 errors' : `${errors.length} errors: ${errors.slice(0, 3).join(' | ')}`,
  );

  const gateCases = [
    { id: 'M0_webgpu_zero_errors', milestone: 'M0', passed: errors.length === 0, note: `${errors.length} runtime/WebGPU errors` },
    { id: 'M1_T01_cycles_ref', milestone: 'M1', passed: m1StaticPass, smape: t01Ref?.armD_expanded_probe.smape ?? null, ssim: t01Ref?.armD_expanded_probe.ssim ?? null, note: 'Arm C > Arm A (strict_screen) + Arm D matches Cycles 4096-SPP (T01 Cornell Box & Metallic Sphere)' },
    { id: 'M2_T03_gi_step_convergence_and_ssr', milestone: 'M2', passed: m2StepPass && m2GiPass && m2SsrPass, t90Frames: stepOnConv.t90Frames, t95Frames: stepOnConv.t95Frames, note: `GI Step-ON t90=${stepOnConv.t90Frames}f/t95=${stepOnConv.t95Frames}f, Step-OFF t90=${stepOffConv.t90Frames}f/t95=${stepOffConv.t95Frames}f, gi=${m2GiPass}, ssr=${m2SsrPass}` },
    { id: 'M3_T01_fog_ref_and_avboit', milestone: 'M3', passed: m3FogPass && m3AvboitPass && m3FogLabPass, smape: t01FogRef?.armC_deferred_strict.smape ?? null, ssim: t01FogRef?.armC_deferred_strict.ssim ?? null, note: `fogRef=${m3FogPass} avboit=${m3AvboitPass} fogLab=${m3FogLabPass}` },
    { id: 'M4_multilight_and_materials', milestone: 'M4', passed: m4LightsPass && m4MaterialsPass, note: `multiLight=${m4LightsPass} materials=${m4MaterialsPass}` },
    { id: 'M5_dynamic_and_gpucull', milestone: 'M5', passed: m5DynamicPass, note: `dynamicGeometryAndGpuCull=${m5DynamicPass}` },
  ];

  const { gates, goSignal } = evaluateMilestoneGates(gateCases);
  const nowIso = new Date().toISOString();

  const qualityGatesReport = {
    schemaVersion: 1,
    checkedAtUTC: nowIso,
    generatedAtUTC: nowIso,
    referenceEngine: refManifest.engine,
    referenceDevice: refManifest.device,
    referenceTotalSpp: refManifest.totalSpp,
    referenceScope: 'T01 scene-reference (3 variants: color_bounce_box, mirror_sphere, fog_volume); T02-T15 & heavy-scene offline Cycles references remain open for extended sweeps',
    darkRegionEpsilon: 0.01,
    referenceComparisons,
    dynamicStepConvergence: {
      signal: 'IndirectDiffuseIrradiance',
      preserveHistory: true,
      historyMaxFrames: 8,
      stepOn: {
        baseline: giDarkBaseline,
        target: giBrightSteady,
        series: stepOnSeries,
        ...stepOnConv,
      },
      stepOff: {
        baseline: giBrightSteady,
        target: giOffSteady,
        series: stepOffSeries,
        ...stepOffConv,
      },
      t90Frames: Math.max(stepOnConv.t90Frames ?? 99, stepOffConv.t90Frames ?? 99),
      t95Frames: Math.max(stepOnConv.t95Frames ?? 99, stepOffConv.t95Frames ?? 99),
    },
    gates,
    goSignal,
  };

  await writeJson(path.join(OUT, 'quality-gates.json'), qualityGatesReport);

  const failed = checks.filter((c) => !c.ok).length;
  const chapter9Report = {
    schemaVersion: 1,
    checkedAtUTC: nowIso,
    generatedAtUTC: nowIso,
    summary: {
      total: checks.length,
      passed: checks.length - failed,
      failed,
      goSignal,
    },
    allPassed: failed === 0 && goSignal,
    errors,
    checks,
    evidence: {
      ...evidence,
      armCShot: armCShot.file,
      referenceComparisons,
      dynamicStepConvergence: qualityGatesReport.dynamicStepConvergence,
      gates,
      errors,
    },
  };
  await writeJson(path.join(OUT, 'chapter9-verification.json'), chapter9Report);
  console.log(`\n[verify:chapter9] ${checks.length - failed}/${checks.length} passed, goSignal=${goSignal}`);
  if (failed > 0 || !goSignal) process.exitCode = 1;
} finally {
  await browser.close();
}
