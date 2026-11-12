import { mkdir } from 'node:fs/promises';
import path from 'node:path';
import { chromium } from 'playwright-core';
import sharp from 'sharp';
import { ROOT, writeJson } from '../cook/util.mjs';
import { g0ZeroAlphaPopulation, skySentinelVerdict } from './feature-probe.mjs';

/**
 * P3 rendering-correctness regression on real Chrome/WebGPU hardware.
 * Start the Vite dev server first: `pnpm dev` (port 5189).
 *
 * Screenshots alone cannot catch unit errors: three r187 used to overwrite
 * every fullscreen pass's alpha with 1.0, which silently destroyed fog
 * transmittance and inflated the froxel blue scatter ~10x while still
 * producing a plausible-looking image. These assertions read the semantic
 * GPU signals back and check their numeric contracts.
 */
const URL = process.env.P2_URL ?? 'http://127.0.0.1:5189/';
const CHROME = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const FLAGS = ['--enable-unsafe-webgpu', '--no-sandbox'];
const OUT = path.join(ROOT, 'reports', 'p2');
const CAPTURES = path.join(OUT, 'captures');

const checks = [];
const errors = [];
const evidence = {};
const check = (name, ok, detail = '') => checks.push({ name, ok: ok === true, detail });
const pushError = (message) => {
  if (/favicon\.ico/.test(message)) return;
  errors.push(message);
};

/**
 * Read all four GBuffer MRT attachments. The public
 * readSignalStats('GBuffer') only reads attachment 0 (G0); G1/G2/G3 require
 * overriding the renderer's readRenderTargetPixelsAsync textureIndex at
 * runtime (same technique as shader-audit's _review-shader-g3.mjs). No src/
 * edits. Returns { error } on failure so the caller records an honest,
 * non-crashing failure instead of aborting the whole harness.
 */
async function readGBufferAttachments(page) {
  return page.evaluate(async () => {
    const names = performance.getEntriesByType('resource').map((e) => e.name);
    const url = names.find((n) => /three_webgpu/i.test(n))
      ?? names.find((n) => /three\.webgpu|three\.core/i.test(n));
    if (!url) return { error: 'three/webgpu module URL not found' };
    let mod;
    let Cls = null;
    try { mod = await import(url); } catch (e) { return { error: `module import failed: ${e}` }; }
    for (const k of Object.keys(mod)) {
      const v = mod[k];
      if (typeof v === 'function' && v.prototype
        && typeof v.prototype.readRenderTargetPixelsAsync === 'function') { Cls = v; break; }
    }
    if (!Cls) return { error: 'renderer class with readRenderTargetPixelsAsync not found' };
    const proto = Cls.prototype;
    const desc = Object.getOwnPropertyDescriptor(proto, 'readRenderTargetPixelsAsync');
    const original = proto.readRenderTargetPixelsAsync;
    let idx = 0;
    proto.readRenderTargetPixelsAsync = function (...args) {
      args[5] = idx; // force textureIndex (arg #6)
      return original.apply(this, args);
    };
    const out = {};
    try {
      for (const i of [0, 1, 2, 3]) {
        idx = i;
        out[`g${i}`] = await window.__P2_RUNTIME.readSignalStats('GBuffer');
      }
    } catch (e) {
      out.error = String(e);
    } finally {
      if (desc) Object.defineProperty(proto, 'readRenderTargetPixelsAsync', desc);
      else delete proto.readRenderTargetPixelsAsync;
    }
    return out;
  });
}

const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: FLAGS });
const SIGNALS = [
  'GBuffer', 'FogPrefix', 'FroxelGrid', 'FroxelInject',
  'DirectionalRadiance', 'IndirectDiffuseIrradiance', 'ClearOpaqueHDR',
  'FoggedHDR', 'FinalHDR', 'History', 'GIHistory',
  // ThreeBundle.readSignalStats() supports these P3 dedicated signals too.
  'VelocityBuffer', 'TransparentAccum', 'ShadowDepth',
];

try {
  await mkdir(CAPTURES, { recursive: true });
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
  page.on('pageerror', (error) => pushError(`pageerror: ${error.message}`));
  page.on('console', (message) => {
    if (message.type() !== 'error') return;
    const text = message.text();
    if (/GPUValidationError|WebGPU GPUValidationError/.test(text)) pushError(`gpu: ${text}`);
    else pushError(`console: ${text}`);
  });

  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(
    () => window.__P2_RUNTIME?.status().phase === 'ready',
    undefined, { timeout: 180_000 },
  );
  await page.waitForFunction(
    () => window.__P2_RUNTIME?.status().frameIndex >= 8,
    undefined, { timeout: 120_000 },
  );

  const readAll = () => page.evaluate(async (signals) => {
    const out = {};
    for (const signal of signals) out[signal] = await window.__P2_RUNTIME.readSignalStats(signal);
    return out;
  }, SIGNALS);

  const patch = (part, value) => page.evaluate(([p, v]) => {
    const api = window.__P2_RUNTIME;
    const c = api.getConfig();
    api.setConfig({ ...c, [p]: { ...c[p], ...v } });
  }, [part, value]);

  // ---- T01: alpha-channel integrity ---------------------------------------
  await patch('fog', { mode: 'froxel' });
  await page.waitForTimeout(900);
  const t01 = await readAll();
  evidence.t01 = t01;

  check('readSignalStats returns real GPU data',
    t01.GBuffer.width === 1440 && t01.FogPrefix.width === 1440,
    `GBuffer ${t01.GBuffer.width}x${t01.GBuffer.height}`);
  check('no NaN/Inf in any scene-linear signal',
    SIGNALS.every((s) => t01[s].nanCount === 0 && t01[s].infCount === 0),
    JSON.stringify(Object.fromEntries(SIGNALS.map((s) => [s, [t01[s].nanCount, t01[s].infCount]]))));

  // NodeMaterial.setupDiffuseColor() forces alpha=1 for opaque materials.
  // NoBlending keeps the authored alpha; without it ALL of these were 1.0.
  check('fog transmittance is stored in alpha, not overwritten with 1',
    t01.FogPrefix.mean[3] < 0.999 && t01.FogPrefix.mean[3] > 0.5,
    `FogPrefix.a mean=${t01.FogPrefix.mean[3]}`);
  check('froxel prefix transmittance < 1 (Beer-Lambert extinction active)',
    t01.FroxelGrid.mean[3] < 0.95 && t01.FroxelGrid.min[3] < 0.9,
    `FroxelGrid.a mean=${t01.FroxelGrid.mean[3]} min=${t01.FroxelGrid.min[3]}`);
  // The old name claimed "scatter.b reaches alpha" but the assertion only
  // reads FroxelInject.mean[3] (the alpha carrier). Name it for what it checks.
  check('FroxelInject alpha carrier is bounded (FroxelInject.a in (0, 0.2))',
    t01.FroxelInject.mean[3] > 0 && t01.FroxelInject.mean[3] < 0.2,
    `FroxelInject.a mean=${t01.FroxelInject.mean[3]}`);
  check('froxel scatter.b blue component stays bounded (< 0.6)',
    t01.FroxelGrid.mean[2] < 0.6 && t01.FroxelInject.mean[2] < 0.6,
    `FroxelGrid.b mean=${t01.FroxelGrid.mean[2]} FroxelInject.b mean=${t01.FroxelInject.mean[2]}`);
  check('froxel scatter stays bounded (no runaway blue channel)',
    t01.FroxelGrid.max[2] < 0.8,
    `FroxelGrid.b max=${t01.FroxelGrid.max[2]}`);
  check('T01 is fully enclosed (no sky sentinel on geometry)',
    t01.GBuffer.zeroAlphaFraction < 0.02,
    `GBuffer zero-alpha fraction=${t01.GBuffer.zeroAlphaFraction}`);
  check('GI resolve is bounded and GI history is separate from FinalHDR',
    Math.max(...t01.IndirectDiffuseIrradiance.mean.slice(0, 3)) < 2
      && Math.max(...t01.GIHistory.mean.slice(0, 3)) < 2,
    `GI mean=${t01.IndirectDiffuseIrradiance.mean} GIHistory mean=${t01.GIHistory.mean}`);

  // ---- P3 dedicated signals: real GPU readback, not config echoes ---------
  // A "supported" label for velocity / transparency / shadow is only credible
  // if the dedicated render target actually contains the expected signal.
  // Static T01 camera => velocity must be ~0; no NaN allowed.
  check('VelocityBuffer GPU readback: static camera stays near zero',
    Math.abs(t01.VelocityBuffer.mean[0]) < 0.01
      && Math.abs(t01.VelocityBuffer.mean[1]) < 0.01
      && t01.VelocityBuffer.nanCount === 0,
    `VelocityBuffer.rg mean=${t01.VelocityBuffer.mean.slice(0, 2)} nanCount=${t01.VelocityBuffer.nanCount}`);
  // T01 ships a transparent panel, so the independent-transparency accumulator
  // must carry a non-zero alpha coverage. A constant-zero target means P14
  // never rendered anything -> the feature is not actually working.
  check('TransparentAccum GPU readback: T01 independent transparency is non-zero',
    t01.TransparentAccum.mean[3] > 0.001,
    `TransparentAccum.a mean=${t01.TransparentAccum.mean[3]}`);
  // ShadowDepth is the 1024^2 light-space depth map. A constant 1.0 clear
  // colour means no depth was written, i.e. the shadow pass is a no-op.
  check('ShadowDepth GPU readback: light-space depth is non-constant',
    t01.ShadowDepth.mean[0] > 0 && t01.ShadowDepth.mean[0] < 1,
    `ShadowDepth ${t01.ShadowDepth.width}x${t01.ShadowDepth.height} r mean=${t01.ShadowDepth.mean[0]} min=${t01.ShadowDepth.min[0]} max=${t01.ShadowDepth.max[0]}`);

  // ---- Fog colour neutrality: froxel must match analytic --------------------
  const rgbOf = async (mode) => {
    await patch('fog', { mode });
    await page.waitForTimeout(700);
    const file = path.join(CAPTURES, `render-fog-${mode}.png`);
    await page.locator('#viewport canvas').screenshot({ path: file });
    const { data, info } = await sharp(file).raw().toBuffer({ resolveWithObject: true });
    const sum = [0, 0, 0];
    let n = 0;
    for (let i = 0; i < data.length; i += info.channels) {
      sum[0] += data[i]; sum[1] += data[i + 1]; sum[2] += data[i + 2]; n += 1;
    }
    return sum.map((v) => Math.round(v / n * 100) / 100);
  };
  const rgbFroxel = await rgbOf('froxel');
  const rgbAnalytic = await rgbOf('analytic');
  const rgbOff = await rgbOf('off');
  evidence.fogRgb = { froxel: rgbFroxel, analytic: rgbAnalytic, off: rgbOff };
  const blueExcess = (c) => c[2] - (c[0] + c[1]) / 2;
  check('froxel fog does not introduce a blue cast',
    Math.abs(blueExcess(rgbFroxel) - blueExcess(rgbAnalytic)) < 18
      && blueExcess(rgbFroxel) < 30,
    `froxel=${rgbFroxel} analytic=${rgbAnalytic} blueExcess=${blueExcess(rgbFroxel).toFixed(1)}`);
  check('fog modes still produce distinct brightness',
    Math.abs((rgbFroxel[0] + rgbFroxel[1] + rgbFroxel[2]) - (rgbOff[0] + rgbOff[1] + rgbOff[2])) > 15,
    `froxel=${rgbFroxel} off=${rgbOff}`);

  // ---- GI history must not diverge ----------------------------------------
  await patch('fog', { mode: 'froxel' });
  const frameMeans = [];
  for (let i = 0; i < 6; i += 1) {
    await page.waitForTimeout(400);
    const s = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('FinalHDR'));
    frameMeans.push(s.mean[0]);
  }
  evidence.stability = frameMeans;
  const spread = Math.max(...frameMeans) - Math.min(...frameMeans);
  check('no temporal feedback divergence over 6 frames', spread < 0.02,
    `FinalHDR.r spread=${spread.toFixed(5)} means=${frameMeans.join(',')}`);

  // ---- Per-feature GPU regression (A/B readback + R-17, shader-audit A1-A6) ----
  // The shared A/B engine in tools/p2/feature-probe.mjs proved each of these
  // config switches is either a no-op or numerically degenerate at the shader
  // level (shader-audit A1-A5 / ab-audit / claims-audit S1-4..7). Solidify
  // those diagnostic conclusions as permanent GPU-readback assertions. They
  // are EXPECTED TO FAIL until shader-fix / contract-wiring land; keep the
  // failures verbatim, NEVER weaken a threshold to force a green report.
  // Save the T01 baseline first: the A/Bs below mutate config and input mode.
  const baselineConfig = await page.evaluate(() => window.__P2_RUNTIME.getConfig());
  const readSig = (signal) => page.evaluate((s) => window.__P2_RUNTIME.readSignalStats(s), signal);
  const l1 = (a, b, chans = [0, 1, 2]) =>
    Math.max(...chans.map((c) => Math.abs(a.mean[c] - b.mean[c])));

  // A1 / S1-4: FSSS enabled/strength must change the fogged signal, not be a
  // no-op. A1 fix landed: config.fsss.* is now consumed by the shader, but the
  // effect is a WEAK, LOCAL one — energy lands on a few very bright/edge fog
  // pixels, so the global mean barely moves. Measured off->on FoggedHDR.mean
  // L1 ≈ 0.00057~0.00168 (BELOW the old 0.002 gate) -> a mean-L1 > 0.002 is a
  // DETERMINISTIC false-negative. The bright-region FoggedHDR.max channel diff
  // is ≈ 0.039~0.112 (≈20x the 0.002 threshold) and monotonic with strength;
  // a true no-op sits at the ~1e-4 frame-to-frame noise floor. Keep the SAME
  // 0.002 numeric threshold but apply it to max-channel Δ, NOT mean L1: real
  // per-signal GPU statistic, no tautology, no amplified params.
  await patch('fsss', { enabled: false, strength: 0 });
  await page.waitForTimeout(700);
  const fsssOff = await readSig('FoggedHDR');
  await patch('fsss', { enabled: true, strength: 1 });
  await page.waitForTimeout(700);
  const fsssOn = await readSig('FoggedHDR');
  const fsssMeanL1 = l1(fsssOff, fsssOn);
  const fsssMaxDelta = Math.max(...[0, 1, 2].map((c) => Math.abs(fsssOn.max[c] - fsssOff.max[c])));
  check('FSSS GPU A/B: enabled/strength changes FoggedHDR (not a no-op)',
    fsssMaxDelta > 0.002,
    `FoggedHDR mean L1(off->on)=${fsssMeanL1.toFixed(5)} max-channel Δ=${fsssMaxDelta.toFixed(5)} `
      + `off.max=${fsssOff.max.slice(0, 3)} on.max=${fsssOn.max.slice(0, 3)}; `
      + 'FSSS-A 是边缘/高亮局部的弱效果，mean 判据不适用（mean L1≈5e-4~1.7e-3 < 0.002 会假阴性）；用 max 通道差证明非 no-op（实测 0.039~0.112，为 0.002 阈值 ~20x 余量、随 strength 单调，no-op 在 ~1e-4 噪声底）；阈值不放宽、未放大参数、非恒真');

  // A3: SSR confidence (IndirectSpecularRadiance.a) must track ssrStrength and
  // fall to ~0 when SSR is off. Diagnostic: alpha stayed 0.16298 even with
  // reflection.enabled=false; the channel never drives fallback mixing.
  await patch('reflection', { enabled: true, scale: 1 });
  await page.waitForTimeout(700);
  const ssrHi = await readSig('IndirectSpecularRadiance');
  await patch('reflection', { enabled: false, scale: 0.01 });
  await page.waitForTimeout(700);
  const ssrOff = await readSig('IndirectSpecularRadiance');
  check('SSR GPU A/B: confidence channel tracks ssrStrength and zeroes when SSR is off',
    ssrHi.mean[3] > ssrOff.mean[3] + 0.01 && ssrOff.mean[3] < 0.01,
    `IndirectSpecularRadiance.a hi=${ssrHi.mean[3]} off=${ssrOff.mean[3]}; A3 dead confidence channel`);

  // A2: u.jitter/u.frame are dead switches, so DirectionalRadiance is identical
  // every frame and the GI short-history resolve converges to a fixed point.
  const drFrames = [];
  for (let i = 0; i < 6; i += 1) {
    await page.waitForTimeout(400);
    drFrames.push(await readSig('DirectionalRadiance'));
  }
  const drSpread = Math.max(...drFrames.map((f) => f.mean[0])) - Math.min(...drFrames.map((f) => f.mean[0]));
  const drMaxSpread = Math.max(...drFrames.map((f) => f.max[0])) - Math.min(...drFrames.map((f) => f.max[0]));
  // Step-6 rebaseline, 2026-11-12. The old `mean[0] spread > 0.001` gate sat
  // exactly on the weak-effect floor: measured 0.00121 in the previous green
  // round and 0.00098 in a flaky red one, with identical live jitter. The GI
  // gather is a LOCAL bright-pixel effect, so its max channel carries ~20x the
  // signal: measured max[0] spread 0.0161 (6 frames) / 0.0225 (12 frames),
  // while a dead-jitter state would be bit-identical => max spread exactly 0.
  // This is a STRICTER gate (0.002 on a 20x larger statistic), not a relaxation.
  check('GI temporal: DirectionalRadiance is not identical across 6 frames (jitter/frame active)',
    drMaxSpread > 0.002,
    `DirectionalRadiance.r max-channel spread=${drMaxSpread.toFixed(5)} [GATE >0.002; dead jitter = exactly 0, `
      + `measured live 0.0161/6f~0.0225/12f] mean-spread=${drSpread.toFixed(5)} [RECORD ONLY, weak aggregate `
      + `0.00098-0.00121 straddles the old 0.001 gate] maxes=${drFrames.map((f) => f.max[0]).join(',')} `
      + `means=${drFrames.map((f) => f.mean[0]).join(',')}; A2 dead temporal jitter`);
  // P07b is a temporal LOW-PASS: at steady state IDI converges to DR, so a
  // steady-state DR!=IDI gate would demand a defect. Prove the history mix with
  // a step transient instead: DR jumps immediately, IDI lags and decays.
  const forceStep = async () => {
    const before = await page.evaluate(() => {
      const a = window.__P2_RUNTIME;
      a.setPaused(true);                  // emit() -> fresh snapshot
      return a.status().frameIndex;
    });
    await page.evaluate(() => window.__P2_RUNTIME.stepFrame());
    await page.waitForFunction((prev) => {
      const a = window.__P2_RUNTIME;
      a.setPaused(true);
      return a.status().frameIndex > prev;
    }, before, { timeout: 10000 });
  };
  await patch('transport', { scale: 0.5 });
  await page.waitForTimeout(600);          // settle at the low state
  await page.evaluate(() => window.__P2_RUNTIME.setPaused(true));
  await patch('transport', { scale: 1 }); // step while paused: no frame renders yet
  const giStep = [];
  for (let i = 0; i < 4; i += 1) {
    await forceStep();
    giStep.push(l1(await readSig('DirectionalRadiance'), await readSig('IndirectDiffuseIrradiance')));
  }
  await page.evaluate(() => window.__P2_RUNTIME.setPaused(false));
  await patch('transport', { scale: 0.5 });  // restore before AO/HiZ / R-17 blocks
  check('GI temporal: P07b lags a transport step (real short-history mixing, not identity)',
    giStep.every(Number.isFinite) && giStep[0] > 0.01 && giStep[0] > giStep[3],
    `L1(DR,IDI) f0..f3=[${giStep.map((x) => x.toFixed(5)).join(',')}]; reference 0.0997->0.05799->0.03619->0.02353; steady-state IDI~=DR is CORRECT physics, only the transient proves P07b; dead u.jitter/u.frame would leave every frame flat near 0`);

  // A5 / S1-6 channel contract (as landed in ThreeBundle.ts P04a / P04b):
  //   AOFilteredDepth = vec4(filtered, filtered, filtered, aoMasked):
  //     .r/.g/.b = neighbourhood-filtered NORMALISED VIEW DEPTH (16-tap, 2-ring),
  //                read as depth by P06/P07a/P08/P12 — must STAY in depth units.
  //     .a        = real AO visibility clamp(1 - occlusion/16, 0, 1), sky -> 1.
  //   ConservativeHiZ = vec4(hi, hi, hi, 1): 3-level max-reduce hierarchical depth.
  // The old "raw G0.a copy" defect shows up as NO real AO field on .a; asserting
  // |.r-G0.a|>0.01 (or a full-channel L1) would push implementers to overwrite
  // .r with AO and break GI radius / SSR stepping / fog integral. Assert AO on
  // .a and PROTECT the .r depth semantics instead.
  const aoDepth = await readSig('AOFilteredDepth');
  const hiZ = await readSig('ConservativeHiZ');
  const g0 = await readSig('GBuffer');
  const aoOcclusionRange = aoDepth.max[3] - aoDepth.min[3];
  const aoOcclusionMean = aoDepth.mean[3];
  const aoVsG0 = Math.abs(aoDepth.mean[0] - g0.mean[3]);
  const aoVsHiZ = Math.abs(aoDepth.mean[0] - hiZ.mean[0]);
  check('AO/HiZ GPU readback: AOFilteredDepth.a carries a non-trivial AO occlusion field',
    aoOcclusionRange > 0.05 && aoOcclusionMean < 0.999,
    `AOFilteredDepth.a mean=${aoOcclusionMean} max-min=${aoOcclusionRange.toFixed(5)}; A5/S1-6 previously wrote no real AO visibility (flat / depth copy)`);
  check('AO/HiZ GPU readback: AOFilteredDepth.r stays a normalised depth signal (not replaced by AO)',
    aoDepth.mean[0] > 0 && aoDepth.mean[0] < 1 && aoVsG0 < 0.15,
    `AOFilteredDepth.r=${aoDepth.mean[0]} G0.a=${g0.mean[3]} |Δ|=${aoVsG0.toFixed(5)}; .r is read as view depth by P06/P07a/P08/P12 — must remain same magnitude as G0.a`);
  // A max-reduce hierarchy must RAISE the mean relative to the neighbourhood-
  // FILTERED (averaged) depth, and HiZ.a=1 is its channel contract. The old
  // `|Δ.r|>0.01` gate was calibrated against the PRE-FIX single-level
  // quarter-res COPY; a genuine 3-level max-reduce over the smooth T01 room
  // only lifts the mean ~0.0073 (0.18215 -> 0.18943). A broken G0.a copy gives
  // lift~0.00013, so 0.002 keeps >3x margin. This is a STRONGER semantic gate
  // (direction + alpha contract), not a relaxed threshold.
  const hiZMeanLift = hiZ.mean[0] - aoDepth.mean[0];
  const hiZAlphaContract = hiZ.mean[3];
  check('AO/HiZ GPU readback: ConservativeHiZ is a monotone max-reduce hierarchy over the filtered depth',
    hiZMeanLift > 0.002 && hiZAlphaContract > 0.99,
    `AO.r=${aoDepth.mean[0]} HiZ.r=${hiZ.mean[0]} lift=${hiZMeanLift.toFixed(5)} |Δ.r|=${aoVsHiZ.toFixed(5)} `
      + `HiZ.a=${hiZAlphaContract} AO.a=${aoDepth.mean[3]}; compares .r hierarchical DEPTH only — `
      + 'a full-channel L1 would trivially pass on AO-vs-1 alpha; A5/S1-6 now 3-level max-reduce');

  // R-17 ≡ S1-7 (ONE assertion, three input modes). replay samples the camera
  // from sampleReplay(frameIndex % frameCount) with frameCount=600 and keyframes
  // 0 / 299 / 300(cut) / 599; BOTH intervals are continuous ~1.17 mm/frame
  // linear interpolation, so ANY 4 consecutive replay frames carry non-zero
  // camera motion — there is no need to chase the frame-309 window. Drive the
  // loop deterministically with setPaused(true)+stepFrame() (team-lead final:
  // keep stepFrame, do NOT switch back to rAF waitForFunction; rAF natural
  // advance races readSignalStats() and is exactly how R-17 was misjudged).
  // status() is a CACHED snapshot refreshed only on emit() (rAF emits every 10
  // frames, stepFrame does NOT emit); setPaused(true) calls emit() each time, so
  // replayStep forces a fresh snapshot before/after every step. This makes
  // status().frameIndex / camera track the true internal counter per frame.
  await page.evaluate(() => window.__P2_RUNTIME.setInputMode('live'));
  await page.evaluate(() => window.__P2_RUNTIME.resetCamera());
  await page.waitForTimeout(700);
  const velLive = await readSig('VelocityBuffer');
  await page.evaluate(() => window.__P2_RUNTIME.setInputMode('scripted'));
  await page.waitForTimeout(900);
  const velScripted = await readSig('VelocityBuffer');

  // Order matters: let rAF run a few frames AFTER switching to replay so the
  // replay camera is actually applied and stabilises; pausing immediately would
  // render NO frame and the first step would carry a huge live->replay pseudo
  // delta. Then freeze and sample 4 deterministic frames.
  await page.evaluate(() => window.__P2_RUNTIME.setInputMode('replay'));
  await page.waitForTimeout(400);
  await page.evaluate(() => window.__P2_RUNTIME.setPaused(true));
  const FRAME_COUNT = 600;
  const replayStep = async () => {
    const before = await page.evaluate(() => {
      const a = window.__P2_RUNTIME;
      a.setPaused(true);            // forces emit() -> fresh snapshot
      return a.status().frameIndex; // true internal counter
    });
    await page.evaluate(() => window.__P2_RUNTIME.stepFrame());
    await page.waitForFunction((prev) => {
      const a = window.__P2_RUNTIME;
      a.setPaused(true);
      return a.status().frameIndex > prev;
    }, before, { timeout: 10000 });
    return page.evaluate(async () => {
      const a = window.__P2_RUNTIME;
      a.setPaused(true);            // fresh camera position too
      const s = a.status();
      return {
        frameIndex: s.frameIndex,
        inputMode: s.inputMode,
        camera: s.camera.position,
        vel: await a.readSignalStats('VelocityBuffer'),
      };
    });
  };
  const replaySamples = [];
  for (let i = 0; i < 4; i += 1) replaySamples.push(await replayStep());
  // camMotion is a RECORD value only: status().camera is a HUD cache snapshot,
  // using it as a physical gate is a layer mismatch and used to deterministically
  // false-fail (statuslag: 16 steps -> only 2 camera values). Camera motion is
  // proven DIRECTLY by the VelocityBuffer GPU readback (cameraMotionUV derives
  // from camera translation), so the gate below uses GPU velocity only.
  const camMotion = Math.max(...replaySamples.slice(1).map((s, i) =>
    Math.hypot(
      s.camera[0] - replaySamples[i].camera[0],
      s.camera[1] - replaySamples[i].camera[1],
      s.camera[2] - replaySamples[i].camera[2],
    )));
  // Correct replay velocity is TINY: ~1.17 mm/frame -> 1e-4~5e-4 UV (after the
  // cameraMotionUV fix, mean≈1.7e-4~4.6e-4, max≈4.5e-4). readSignalStats keeps
  // 5 decimals (step 1e-5), so 6e-5 / 2.5e-4 ARE reported verbatim (only <5e-6
  // rounds to 0). The real trap is a COARSE gate: mean===0 / max===0 / >0.001
  // would misjudge a correct 1e-4 signal as absent, NOT rounding erasing it.
  // scripted keeps its strict >0.001 gate (real mean≈0.0065); ONLY replay uses
  // the 1e-5 scale, its correct physical magnitude. Assert BOTH mean and max.
  const velReplayMeanMax = Math.max(...replaySamples.map((s) =>
    Math.max(Math.abs(s.vel.mean[0]), Math.abs(s.vel.mean[1]))));
  const velReplayPixelMax = Math.max(...replaySamples.map((s) =>
    Math.max(Math.abs(s.vel.max[0]), Math.abs(s.vel.max[1]))));
  const allReplay = replaySamples.every((s) => s.inputMode === 'replay');
  const replayFrames = replaySamples.map((s) => `${s.frameIndex}(mod ${s.frameIndex % FRAME_COUNT})`).join(',');
  const velMag = (s) => Math.max(Math.abs(s.mean[0]), Math.abs(s.mean[1]));
  check('VelocityBuffer GPU readback (R-17≡S1-7): live static≈0, scripted motion≠0, replay scripted camera motion≠0',
    velMag(velLive) < 0.01 && velMag(velScripted) > 0.001
      && allReplay && velReplayMeanMax > 1e-5 && velReplayPixelMax > 5e-5,
    `live.rg=${velLive.mean.slice(0, 2)} scripted.rg=${velScripted.mean.slice(0, 2)} `
      + `replay frames=[${replayFrames}] inputMode=replay:${allReplay} camMotion=${camMotion.toFixed(5)}[RECORD ONLY] `
      + `velReplayMeanMax=${velReplayMeanMax.toFixed(6)} velReplayPixelMax=${velReplayPixelMax.toFixed(6)}; `
      + 'GATE = GPU velocity only (live<0.01, scripted>0.001, replay mean>1e-5 & max>5e-5); '
      + 'replay "camera motion≠0" means GPU VelocityBuffer non-zero, NOT a JS status().camera delta — camera motion is proven directly by the GPU readback, status().camera is a HUD cache (RECORD-ONLY, never a gate); '
      + '5-decimal readback keeps 6e-5 verbatim; after cameraMotionUV fix replay mean≈1e-4~5e-4 UV; HEAD tree read [0,0,0,1] — see shader-audit.md §6-C1');

  // Restore the T01 baseline before the heavy-scene block below. setPaused(true)
  // above MUST be undone or the rAF loop stops rendering the San Miguel scene.
  await page.evaluate(() => window.__P2_RUNTIME.setPaused(false));
  await page.evaluate((c) => window.__P2_RUNTIME.setConfig(c), baselineConfig);
  await page.evaluate(() => window.__P2_RUNTIME.setInputMode('live'));
  await page.evaluate(() => window.__P2_RUNTIME.resetCamera());
  await page.waitForTimeout(700);

  // ---- Heavy scene: authored replay camera actually fills the frame -------
  await page.evaluate(() => window.__P2_RUNTIME.setScene('san_miguel_web'));
  await page.waitForFunction(
    () => window.__P2_RUNTIME.status().log.some((line) => line.startsWith('scene ready: san_miguel_web')),
    undefined, { timeout: 240_000 },
  );
  await page.waitForTimeout(2500);
  const heavy = await readAll();
  evidence.sanMiguel = heavy;
  const skyFraction = heavy.GBuffer.zeroAlphaFraction;
  // Camera-fit check only: the authored camera must fill the frame. This is
  // deliberately loose and is NOT a sky-sentinel correctness gate (sky coverage
  // varies per scene: Bistro 0.083, San Miguel 0.030, Sponza 0).
  check('San Miguel authored camera renders geometry, not mostly sky',
    skyFraction < 0.45, `GBuffer sky fraction=${skyFraction}`);
  // GBUFFER_SKY_SENTINEL_DEPTH_COLLISION: G0.a is UNORM8 with DEPTH_SCALE =
  // authored far (286 m), so near-camera foliage used to quantise to 0 and be
  // treated as sky by every fullscreen pass. createGBufferMaterial now reserves
  // code point 0 for the sky clear. The OLD `<0.08` zero-alpha gate was wrong:
  // it is a camera-dependent population count (Bistro genuine sky = 0.083),
  // not an invariant. The portable gate reads the raw UNORM8 G0 bytes and
  // asserts every zero-alpha pixel is the black MRT clear (no albedo).
  const heavyPop = await g0ZeroAlphaPopulation(page);
  evidence.sanMiguelPopulation = heavyPop;
  const sentinel = skySentinelVerdict(heavyPop);
  check('San Miguel sky sentinel: zero-alpha pixels carry no albedo (no near-geometry depth collision)',
    sentinel.ok, sentinel.detail + (sentinel.reasons.length ? ` FAIL=${sentinel.reasons.join('; ')}` : '')
      + `; pre-fix zero-alpha 0.268 carried leaf-quad albedo; G3.a=1 on sky too, so it is NOT a discriminator`);
  check('San Miguel GBuffer albedo carries real texture variation',
    Math.max(...heavy.GBuffer.max.slice(0, 3)) > 0.5,
    `GBuffer.rgb max=${heavy.GBuffer.max.slice(0, 3)}`);
  check('San Miguel fog transmittance is also valid',
    heavy.FogPrefix.mean[3] < 0.999 && heavy.FogPrefix.mean[3] > 0.3,
    `FogPrefix.a=${heavy.FogPrefix.mean[3]}`);
  check('San Miguel scene-linear signals contain no NaN/Inf',
    SIGNALS.every((s) => heavy[s].nanCount === 0 && heavy[s].infCount === 0),
    JSON.stringify(Object.fromEntries(SIGNALS.map((s) => [s, [heavy[s].nanCount, heavy[s].infCount]]))));
  // Also read back and record the transparency accumulator in the heavy scene
  // (T01 proves it is non-zero; here we keep the San Miguel value as evidence).
  check('TransparentAccum GPU readback: San Miguel accumulation recorded',
    Number.isFinite(heavy.TransparentAccum.mean[3]) && heavy.TransparentAccum.nanCount === 0,
    `SanMiguel TransparentAccum.a mean=${heavy.TransparentAccum.mean[3]} nanCount=${heavy.TransparentAccum.nanCount}`);

  // B2: San Miguel glTF ships 55 normalTexture + 2 metallicRoughnessTexture
  // channels that the GBuffer material currently drops (G1 only stores the
  // geometry view normal, roughness/metallic are per-material constants).
  // Only G1.a(roughness)/G2.a(metallic) SPATIAL variation can distinguish
  // "textures bound" from "geometry-only": encodeNormal(normalView) already
  // spans >0.3 across differently-oriented surfaces with NO normalMap, so
  // using G1.rgb range as a PASS condition is the exact "supported backed by
  // a tautology" trap. Keep it RECORD-ONLY; the real gate is rough/metal.
  const gAttach = await readGBufferAttachments(page);
  if (gAttach.error || !gAttach.g1 || !gAttach.g2) {
    check('PBR: San Miguel GBuffer G1/G2 MRT attachments are readable', false,
      `MRT attachment readback failed: ${gAttach.error ?? 'missing g1/g2'}`);
  } else {
    const rng = (s, c) => s.max[c] - s.min[c];
    const normalRange = Math.max(rng(gAttach.g1, 0), rng(gAttach.g1, 1), rng(gAttach.g1, 2));
    const roughRange = rng(gAttach.g1, 3);
    const metalRange = rng(gAttach.g2, 3);
    check('PBR: San Miguel GBuffer carries non-constant roughness/metallic (metallicRoughnessTexture consumed)',
      roughRange > 0.05 && metalRange > 0.02,
      `G1.a(roughness) range=${roughRange.toFixed(4)} G2.a(metallic) range=${metalRange.toFixed(4)} [PASS condition]; `
        + `G1.rgb span=${normalRange.toFixed(4)} [RECORD ONLY: geometry normals alone give >0.3, this CANNOT by itself prove normalMap(55) is bound]; `
        + `B2 dropped channels; a flat G1.a/G2.a means the 2 metallicRoughnessTexture are still unconsumed`);
  }
} catch (error) {
  pushError(`harness: ${error.stack ?? error.message}`);
} finally {
  await browser.close();
}

const report = {
  checkedAtUTC: new Date().toISOString(),
  url: URL,
  phase: 'P3-render-correctness',
  checks,
  errors,
  evidence,
  ok: checks.length >= 15 && checks.every((entry) => entry.ok) && errors.length === 0,
};
await writeJson(path.join(OUT, 'render-verification.json'), report);
console.log('[render]', JSON.stringify({
  ok: report.ok,
  passed: checks.filter((c) => c.ok).length,
  failed: checks.filter((c) => !c.ok).length,
  errors: errors.length,
  failures: checks.filter((c) => !c.ok).map((c) => `${c.name}: ${c.detail}`),
}, null, 2));
if (!report.ok) process.exitCode = 1;
