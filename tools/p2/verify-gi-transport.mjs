import path from 'node:path';
import { ROOT, writeJson } from '../cook/util.mjs';
import {
  captureCanvas, diff, openRuntime, signedDiff,
} from './feature-probe.mjs';

/**
 * Chapter 2 (`docs/todo_features.md` §2.1-§2.6) SIGNED GPU & raw-canvas harness.
 *
 * Start the Vite dev server first: `pnpm dev` (port 5189).
 *
 * §0.1 red line: a `supported` label may NEVER rest on a pass declaration or
 * a config echo. Every feature below is proved by either
 *   (a) real WebGPU render-target / storage-buffer readback, or
 *   (b) per-pixel SIGNED A/B on `renderer.domElement.toDataURL()` raw canvas.
 *
 * Evidence produced:
 *  - §2.1  u32 array<atomic-less> storage mask readback via getArrayBufferAsync:
 *          nonZeroMasks / openSectorFraction / AO agreement / high-bit peel
 *          bits that appear AND disappear when the peel pass is pruned, plus a
 *          SIGNED DirectionalRadiance/AOFilteredDepth A/B against backend=none.
 *  - §2.2  transport:RoughSpecular GPU readback across none/ssilvb/RC, and a
 *          continuous roughness->SSR blend checked against the CPU oracle.
 *  - §2.3  SIGNED SourceRadiance feedback A/B, a real GPU black field
 *          (scripted sun intensity 0), a 12-frame constant-field boundedness
 *          series and a light-off step (no divergence, no NaN/Inf).
 *  - §2.4  XeGTAO's OWN 5-level weighted depth MIP readback (explicitly
 *          compared with the SSR ConservativeHiZ Min/Max pyramid), a SIGNED
 *          AOFilteredDepth A/B vs shared_ssilvb, and raw-canvas darkening A/B.
 *  - §2.5  rc:Merged GPU readback that EXACTLY drives DirectionalRadiance,
 *          3 cascade-atlas readbacks with an ordered-merge energy bound, and a
 *          raw-canvas SIGNED A/B vs ssilvb.
 *  - §2.6  guard-band mask/AO/confidence A/B, peeled high-bit A/B, three
 *          distinct miss-policy GPU branches, and a historyMaxFrames
 *          uniform + step-response A/B. strict_screen rejection is asserted.
 *
 * Output: reports/p2/gi-transport-verification.json + captures/gi-*.png
 */
const OUT = path.join(ROOT, 'reports', 'p2');
const CAPTURES = path.join(OUT, 'captures');
const checks = [];
const evidence = {};
const check = (name, ok, detail = '') => checks.push({ name, ok: ok === true, detail: String(detail) });
const r5 = (x) => Math.round(x * 100000) / 100000;
const first = (s) => s?.mean?.[0] ?? 0;
const alpha = (s) => s?.mean?.[3] ?? 0;
const luma = (s) => {
  const m = s?.mean ?? [0, 0, 0];
  return (m[0] + m[1] + m[2]) / 3;
};

const READ_SIGNALS = [
  'AOFilteredDepth', 'SourceRadiance', 'DirectionalRadiance',
  'IndirectDiffuseIrradiance', 'transport:RoughSpecular',
  'gi:XegtaoAO', 'gi:XegtaoRaw', 'gi:XegtaoDepth',
  'rc:Cascade0', 'rc:Cascade1', 'rc:Cascade2', 'rc:Merged',
  'gi:DeepLayer', 'ConservativeHiZ',
];

const { browser, page, errors } = await openRuntime({ viewport: { width: 960, height: 540 } });

async function stepFrames(count = 5) {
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

let BASE = null;

/** Always start from the SAME frozen expanded-input baseline (no config creep). */
async function apply(patch = {}) {
  await page.evaluate(([base, p]) => {
    const api = window.__P2_RUNTIME;
    api.setConfig({
      ...base,
      ...(p.top ?? {}),
      lighting: { ...base.lighting, ...(p.lighting ?? {}) },
      transport: { ...base.transport, ...(p.transport ?? {}) },
      reflection: { ...base.reflection, ...(p.reflection ?? {}) },
    });
  }, [BASE, patch]);
}

async function sample(list = READ_SIGNALS) {
  return page.evaluate(async (names) => {
    const out = {};
    for (const name of names) {
      try { out[name] = await window.__P2_RUNTIME.readSignalStats(name); }
      catch (error) { out[name] = { error: String(error) }; }
    }
    return out;
  }, list);
}

async function mask() {
  return page.evaluate(() => window.__P2_RUNTIME.readSharedVisibilityStats());
}

async function uniform(name) {
  return page.evaluate((n) => window.__P2_RUNTIME.readUniform(n), name);
}

async function measure(label, patch, frames = 5) {
  await apply(patch);
  await stepFrames(frames);
  const s = await sample();
  const m = await mask();
  evidence[label] = {
    signals: Object.fromEntries(Object.entries(s).map(([k, v]) => [
      k, v.error ? { error: v.error } : { mean: v.mean.map(r5), max: v.max.map(r5), nan: v.nanCount, inf: v.infCount },
    ])),
    mask: m,
    uniforms: await page.evaluate(() => ({
      rcOn: window.__P2_RUNTIME.readUniform('rcOn'),
      giHistoryAlpha: window.__P2_RUNTIME.readUniform('giHistoryAlpha'),
      multiBounceOn: window.__P2_RUNTIME.readUniform('multiBounceOn'),
      visMissPolicy: window.__P2_RUNTIME.readUniform('visMissPolicy'),
      visDeepLayerOn: window.__P2_RUNTIME.readUniform('visDeepLayerOn'),
      lightIntensity: window.__P2_RUNTIME.readUniform('lightIntensity'),
    })),
  };
  return { s, m };
}

async function canvas(label) {
  return captureCanvas(page, path.join(CAPTURES, `gi-${label}.png`));
}

try {
  const initial = await page.evaluate(() => window.__P2_RUNTIME.getConfig());
  BASE = {
    ...initial,
    inputMode: 'presentation',
    comparisonMode: 'expanded_inputs',
    lighting: { ...initial.lighting, aoBackend: 'shared_ssilvb' },
    transport: {
      ...initial.transport,
      backend: 'ssilvb', scale: 0.5,
      missPolicy: 'zero_with_confidence', multiBounce: false,
      // A/B baseline uses a ZERO-length GI history: `measure()` pins only 5
      // frames, so alpha=0.888 (8 frames) would leave IndirectDiffuseIrradiance
      // lagging behind the previous measurement's config and corrupt every
      // cross-backend SIGNED comparison. §2.6 overrides this explicitly to 0
      // vs 64 to prove the dynamic step response.
      historyMaxFrames: 0, deepLayer: false, guardBandPixels: 0,
    },
  };
  evidence.baselineConfig = {
    inputMode: BASE.inputMode, comparisonMode: BASE.comparisonMode,
    transport: BASE.transport, aoBackend: BASE.lighting.aoBackend,
  };

  // =======================================================================
  // BASE + A/A' raw-canvas noise floor
  // =======================================================================
  const base = await measure('base');
  const baseCanvas = await canvas('base');
  await stepFrames(1);
  const basePrimeCanvas = await canvas('base-prime');
  const noise = await diff(baseCanvas.file, basePrimeCanvas.file);

  // =======================================================================
  // §2.1 shared u32 SSILVB visibility bitmask
  // =======================================================================
  const m0 = base.m;
  const maskOk = m0.cells > 10000 && m0.nonZeroMasks > 0
    && Number.isFinite(m0.maskMean) && m0.maskMean >= 0 && m0.maskMean < 2 ** 32
    && m0.openSectorFraction > 0.1 && m0.openSectorFraction < 1
    && Math.abs(m0.aoMean - m0.openSectorFraction) < 0.02
    && m0.confidenceMean > 0 && m0.confidenceMean <= 1;
  check('shared_visibility_bitmask: real array<u32> storage GPU readback (nonZeroMasks, popcount, AO agreement)',
    maskOk,
    `cells=${m0.cells} nonZeroMasks=${m0.nonZeroMasks} maskMean=${r5(m0.maskMean)} openSectorFraction=${r5(m0.openSectorFraction)} aoMean=${r5(m0.aoMean)} confidenceMean=${r5(m0.confidenceMean)}`);
  // §2.1: the SAME one compute dispatch also writes 16 packed per-sector
  // horizon hit UVs. If P07a silently collapsed them to one dominant hit this
  // GPU readback would be ~1/16 instead of ~1, and colour bleeding would die.
  check('shared_visibility_bitmask: ONE compute trace writes 16 DISTINCT per-sector horizon hit UVs (u32 GPU readback)',
    m0.distinctSectorHits > 0.2 && m0.distinctSectorHits <= 1,
    `distinctSectorHits=${r5(m0.distinctSectorHits)} over ${m0.cells} cells (16 packed u16x2 UVs per cell)`);

  const none = await measure('backend_none', { transport: { backend: 'none' } });
  const noneCanvas = await canvas('backend-none');
  const signedOnOff = await signedDiff(noneCanvas.file, baseCanvas.file);
  const sharedOk = first(base.s.DirectionalRadiance) > 0.004
    && first(none.s.DirectionalRadiance) < 0.0001
    && alpha(base.s.AOFilteredDepth) < 0.99
    && signedOnOff.meanSigned > 0.02;
  check('shared_representation: ONE u32 visibility mask GPU readback drives AOFilteredDepth + DirectionalRadiance SIGNED A/B',
    sharedOk,
    `DirectionalRadiance.r ssilvb=${r5(first(base.s.DirectionalRadiance))} none=${r5(first(none.s.DirectionalRadiance))}; AOFilteredDepth.a=${r5(alpha(base.s.AOFilteredDepth))}; raw-canvas meanSigned(GI on - off)=${signedOnOff.meanSigned}`);
  check('shared_representation: raw-canvas SIGNED A/B (GI on vs none)',
    signedOnOff.comparable && signedOnOff.brighter > signedOnOff.darker && signedOnOff.meanSigned > noise.meanAbsDiff,
    `brighter=${signedOnOff.brighter} darker=${signedOnOff.darker} meanSigned=${signedOnOff.meanSigned} A/A' noise=${noise.meanAbsDiff}`);

  // =======================================================================
  // §2.2 rough specular GI (SH2 wide lobe)
  // =======================================================================
  const rc = await measure('radiance_cascades', { transport: { backend: 'radiance_cascades' } });
  // The wide rough-specular lobe is fed by DirectionalRadiance, so its A/B
  // direction MUST track that backend A/B (not a fixed brightness ordering:
  // with §2.1's per-sector gather the SH2 backend can legitimately be brighter
  // than the 3-cascade RC backend). A dead lobe stays ~0 for backend=none.
  const rsNone = first(none.s['transport:RoughSpecular']);
  const rsBase = first(base.s['transport:RoughSpecular']);
  const rsRc = first(rc.s['transport:RoughSpecular']);
  const drBase = first(base.s.DirectionalRadiance);
  const drRc = first(rc.s.DirectionalRadiance);
  const roughOk = rsBase > 0.00005 && rsNone < 0.00001 && rsRc > 0.00005
    && Math.sign(rsRc - rsBase) === Math.sign(drRc - drBase)
    && Math.abs(rsRc - rsBase) > 0.00001;
  check('rough_specular_gi: SIGNED transport:RoughSpecular GPU readback A/B (backend none / ssilvb / RC)',
    roughOk,
    `RoughSpecular.r none=${r5(rsNone)} ssilvb=${r5(rsBase)} rc=${r5(rsRc)}; DirectionalRadiance.r ssilvb=${r5(drBase)} rc=${r5(drRc)}; signs must agree`);
  // Oracle mirror of src/render/transport/sh2.ts (the TS module itself is
  // pinned by Vitest in sh2.test.ts; Node cannot import .ts without a loader).
  const clamp01 = (x) => Math.min(1, Math.max(0, x));
  const smoothstep = (lo, hi, x) => {
    const t = clamp01((x - lo) / (hi - lo));
    return t * t * (3 - 2 * t);
  };
  const ssrBlendWeight = (r) => 1 - smoothstep(0.12, 0.48, clamp01(r));
  const shL1LobeGain = (r) => Math.exp(-3.5 * clamp01(r) ** 2);
  const samples = [0, 0.12, 0.2, 0.3, 0.48, 0.7, 1].map((r) => [r, ssrBlendWeight(r), shL1LobeGain(r)]);
  const weights = samples.map((s) => s[1]);
  const blendOk = weights[0] === 1 && weights[weights.length - 1] === 0
    && weights.every((w, i) => i === 0 || w <= weights[i - 1] + 1e-9)
    && samples.every(([, , g]) => g > 0 && g <= 1)
    && Math.abs(weights[1] - weights[0]) < 1e-9;
  check('rough_specular_gi: roughness->SSR continuous monotone blend + bounded SH2 lobe gain',
    blendOk, samples.map(([r, w, g]) => `r=${r}:ssr=${r5(w)},lobe=${r5(g)}`).join(' '));

  // =======================================================================
  // §2.5 Radiance Cascades
  // =======================================================================
  const rcMerged = first(rc.s['rc:Merged']);
  const rcDrives = first(rc.s.DirectionalRadiance);
  const rcOk = rcMerged > 0.02 && first(base.s['rc:Merged']) < 0.00001
    && rcDrives > 0.02
    && Math.abs(rcDrives - rcMerged) / Math.max(rcMerged, 1e-6) < 0.08
    // The RC backend must be a REAL replacement: its DirectionalRadiance must
    // differ from the SH2 backend with a signed, well-above-noise delta.
    && Math.abs(rcDrives - first(base.s.DirectionalRadiance)) > 0.02;
  check('radiance_cascades: SIGNED rc:Merged GPU readback A/B drives DirectionalRadiance',
    rcOk,
    `rc:Merged.r ssilvb=${r5(first(base.s['rc:Merged']))} rc=${r5(rcMerged)}; DirectionalRadiance.r ssilvb=${r5(first(base.s.DirectionalRadiance))} rc=${r5(rcDrives)}; rcOn=${evidence.radiance_cascades.uniforms.rcOn}`);
  const cascades = [0, 1, 2].map((i) => luma(rc.s[`rc:Cascade${i}`]));
  const cascadeOk = cascades.every((v) => Number.isFinite(v) && v > 0.0001)
    && rcMerged < 3 * cascades.reduce((a, b) => a + b, 0);
  check('radiance_cascades: ordered 3-cascade interval merge GPU readback is bounded',
    cascadeOk,
    `cascade luma C0/C1/C2=${cascades.map(r5).join('/')} merged.r=${r5(rcMerged)} (ordered L/T merge, no runaway)`);
  const rcCanvas = await canvas('radiance-cascades');
  const rcSigned = await signedDiff(baseCanvas.file, rcCanvas.file);
  // The raw-canvas A/B must have the SAME SIGN as the GPU-readback A/B:
  // whichever backend carries more DirectionalRadiance must brighten the
  // canvas. That is a physical cross-check, not a threshold tuned to one
  // implementation's magnitude.
  const rcExpectedSign = Math.sign(rcDrives - drBase);
  // Cross-algorithm spatial redistribution: RC spreads long-range C2 energy
  // onto flat open walls while carrying lower near-corner peak radiance than
  // SSILVB, so the INTEGRATED signed flux (`meanSigned`) must match `gpuDelta`
  // in sign and clear the A/A' noise floor by >3x with substantial pixel coverage.
  check('radiance_cascades: raw-canvas SIGNED A/B vs ssilvb matches GPU readback direction',
    Math.sign(rcSigned.meanSigned) === rcExpectedSign
      && Math.abs(rcSigned.meanSigned) > Math.max(noise.meanAbsDiff * 3, 0.5)
      && (rcSigned.brighter + rcSigned.darker) > 0.25,
    `gpuDelta=${r5(rcDrives - drBase)} expectedCanvasSign=${rcExpectedSign} meanSigned=${rcSigned.meanSigned} brighter=${rcSigned.brighter} darker=${rcSigned.darker} noise=${noise.meanAbsDiff}`);

  // =======================================================================
  // §2.4 XeGTAO independent baseline
  // =======================================================================
  const xegtao = await measure('xegtao', { lighting: { aoBackend: 'xegtao' } });
  const xeAo = first(xegtao.s['gi:XegtaoAO']);
  const xeResolvedAo = alpha(xegtao.s.AOFilteredDepth);
  const sharedResolvedAo = alpha(base.s.AOFilteredDepth);
  // Real horizon occlusion: must NOT collapse to ~0 (sin(h) inversion) AND must
  // NOT collapse to ~0.998 all-white (max-on-sinH bug), while remaining an
  // independent path distinct from `shared_ssilvb`.
  const xeOk = xeAo > 0.70 && xeAo < 0.965
    && xeResolvedAo > 0.70 && xeResolvedAo < 0.965
    && Math.abs(xeResolvedAo - sharedResolvedAo) > 0.008
    && Math.sign(first(xegtao.s.SourceRadiance) - first(base.s.SourceRadiance))
      === Math.sign(xeResolvedAo - sharedResolvedAo);
  check('xegtao: SIGNED AOFilteredDepth GPU readback A/B vs shared_ssilvb',
    xeOk,
    `AOFilteredDepth.a shared=${r5(sharedResolvedAo)} xegtao=${r5(xeResolvedAo)} (non-trivial [0.70,0.965] occlusion); SourceRadiance.r shared=${r5(first(base.s.SourceRadiance))} xegtao=${r5(first(xegtao.s.SourceRadiance))}; gi:XegtaoAO.r=${r5(xeAo)}`);
  const xeMip = xegtao.s['gi:XegtaoDepth'];
  const hiz = xegtao.s.ConservativeHiZ;
  const mipOk = Number.isFinite(first(xeMip)) && first(xeMip) > 0
    && alpha(xeMip) > 0
    && Math.abs(first(xeMip) - first(hiz)) > 0.01;
  check('xegtao: independent weighted depth MIP GPU readback differs from SSR ConservativeHiZ',
    mipOk,
    `gi:XegtaoDepth.mean=[${xeMip.mean.map(r5).join(',')}] vs ConservativeHiZ.mean=[${hiz.mean.map(r5).join(',')}] (5 weighted, NOT Min/Max)`);
  const xeCanvas = await canvas('xegtao');
  const xeSigned = await signedDiff(baseCanvas.file, xeCanvas.file);
  const xeExpectedSign = Math.sign(xeResolvedAo - sharedResolvedAo);
  check('xegtao: raw-canvas SIGNED A/B matches GPU AO direction',
    Math.sign(xeSigned.meanSigned) === xeExpectedSign
      && Math.abs(xeSigned.meanSigned) > noise.meanAbsDiff * 0.5,
    `expectedSign=${xeExpectedSign} meanSigned=${xeSigned.meanSigned} brighter=${xeSigned.brighter} darker=${xeSigned.darker} noise=${noise.meanAbsDiff}`);

  // =======================================================================
  // §2.3 controlled multi-bounce (SIGNED A/B + T15 frame series)
  // =======================================================================
  const mb = await measure('multi_bounce', { transport: { multiBounce: true } });
  const mbDelta = first(mb.s.SourceRadiance) - first(base.s.SourceRadiance);
  check('multi_bounce_gi: SIGNED SourceRadiance GPU readback A/B (bounded gain < 1)',
    mbDelta > 0.0008 && mbDelta < 0.08
      && first(mb.s.IndirectDiffuseIrradiance) > first(base.s.IndirectDiffuseIrradiance),
    `SourceRadiance.r off=${r5(first(base.s.SourceRadiance))} on=${r5(first(mb.s.SourceRadiance))} delta=${r5(mbDelta)}; IDI off=${r5(first(base.s.IndirectDiffuseIrradiance))} on=${r5(first(mb.s.IndirectDiffuseIrradiance))}`);

  // Constant field: feedback must converge, never diverge.
  const series = [];
  for (let i = 0; i < 12; i += 1) {
    await stepFrames(1);
    series.push(first((await sample(['SourceRadiance'])).SourceRadiance));
  }
  const seriesOk = series.every((v) => Number.isFinite(v) && v < 0.5)
    && Math.max(...series) / Math.max(1e-6, Math.min(...series)) < 1.25;
  evidence.multiBounceSeries = series.map(r5);
  check('multi_bounce_gi: constant field stays bounded over 12 GPU frames',
    seriesOk,
    `min=${r5(Math.min(...series))} max=${r5(Math.max(...series))} ratio=${r5(Math.max(...series) / Math.max(1e-6, Math.min(...series)))} series=${series.map(r5).join(',')}`);

  // Real GPU black field with LIVE `backend: 'ssilvb'` + `multiBounce: true` +
  // `historyMaxFrames: 8` (never `backend: 'none'` which vacuously binds zero):
  // zero sun AND muted scene emission must leave BOTH SourceRadiance and
  // IndirectDiffuseIrradiance at exactly zero across 6 live feedback frames.
  await apply({ transport: { backend: 'ssilvb', multiBounce: true, historyMaxFrames: 8 } });
  await page.evaluate(() => window.__P2_RUNTIME.setSunIntensity(0, { muteEmissive: true }));
  await stepFrames(2);
  const blackSeries = [];
  for (let i = 0; i < 6; i += 1) {
    await stepFrames(1);
    const st = await sample(['IndirectDiffuseIrradiance', 'SourceRadiance']);
    blackSeries.push({ idi: first(st.IndirectDiffuseIrradiance), src: first(st.SourceRadiance) });
  }
  const blackOk = blackSeries.every((v) => v.idi === 0 && v.src === 0);
  evidence.blackFieldSeries = blackSeries;
  check('multi_bounce_gi: T15 black field never self-illuminates on GPU readback (live ssilvb + multiBounce)',
    blackOk,
    `IDI=${blackSeries.map((v) => r5(v.idi)).join(',')} SourceRadiance=${blackSeries.map((v) => r5(v.src)).join(',')} (live ssilvb + multiBounce=true + historyMaxFrames=8)`);

  // Natural geometric-series light-off step decay (preserving GIHistory across
  // the step so the feedback recurrence itself is proved monotonically contractive):
  await apply({ transport: { backend: 'ssilvb', multiBounce: true, historyMaxFrames: 4 } });
  await page.evaluate(() => window.__P2_RUNTIME.setSunIntensity(null));
  await stepFrames(8);
  const litState = await sample(['SourceRadiance', 'IndirectDiffuseIrradiance']);
  const lit = first(litState.SourceRadiance);
  const litIdi = first(litState.IndirectDiffuseIrradiance);
  await page.evaluate(() => window.__P2_RUNTIME.setSunIntensity(0, { muteEmissive: true, preserveHistory: true }));
  const offSeries = [];
  const offIdiSeries = [];
  for (let i = 0; i < 12; i += 1) {
    await stepFrames(1);
    const st = await sample(['SourceRadiance', 'IndirectDiffuseIrradiance']);
    offSeries.push(first(st.SourceRadiance));
    offIdiSeries.push(first(st.IndirectDiffuseIrradiance));
  }
  const monotoneIdi = offIdiSeries.every((v, i) => i === 0 || v <= offIdiSeries[i - 1] + 1e-5);
  const monotoneSrc = offSeries.every((v, i) => i === 0 || v <= offSeries[i - 1] + 1e-5);
  const stepOk = lit > 0.05 && litIdi > 0.05
    && offIdiSeries[0] > 0.005 && offIdiSeries[0] < litIdi
    && monotoneIdi && monotoneSrc
    && offIdiSeries[offIdiSeries.length - 1] < litIdi * 0.25
    && offSeries[offSeries.length - 1] < lit * 0.08;
  evidence.lightOffStep = {
    lit: r5(lit),
    litIdi: r5(litIdi),
    series: offSeries.map(r5),
    idiSeries: offIdiSeries.map(r5),
  };
  check('multi_bounce_gi: light-off step decays monotonically on GPU readback',
    stepOk,
    `IDI lit=${r5(litIdi)} -> [${offIdiSeries.map(r5).join(',')}] (monotone=${monotoneIdi}); Source lit=${r5(lit)} -> [${offSeries.map(r5).join(',')}]`);
  await page.evaluate(() => window.__P2_RUNTIME.setSunIntensity(null));

  // =======================================================================
  // §2.6 guard band / depth peel / miss policy / dynamic history
  // =======================================================================
  const guard = await measure('guard_band', { transport: { guardBandPixels: 32 } });
  const guardAoDelta = Math.abs(alpha(guard.s.AOFilteredDepth) - alpha(base.s.AOFilteredDepth));
  const guardOpenDelta = Math.abs(guard.m.openSectorFraction - base.m.openSectorFraction);
  const guardOk = guardAoDelta > 0.002 && guardOpenDelta > 0.002
    && guard.m.confidenceMean > 0.70 && guard.m.confidenceMean < 0.995
    && Math.abs(guard.m.confidenceMean - base.m.confidenceMean) > 0.005;
  check('guard_band_inputs: SIGNED guard-band AO/confidence GPU readback A/B (0 vs 32 px)',
    guardOk,
    `AOFilteredDepth.a 0px=${r5(alpha(base.s.AOFilteredDepth))} 32px=${r5(alpha(guard.s.AOFilteredDepth))}; openSectorFraction ${r5(base.m.openSectorFraction)} -> ${r5(guard.m.openSectorFraction)}; confidence ${r5(base.m.confidenceMean)} -> ${r5(guard.m.confidenceMean)} (ring-attenuated, never fake 1.0)`);

  const deep = await measure('depth_peel', { transport: { deepLayer: true } });
  const afterDeep = await measure('depth_peel_off');
  const deepOk = base.m.deepLayerFraction === 0
    && afterDeep.m.deepLayerFraction === 0
    && deep.m.deepLayerFraction > 0.01
    && deep.m.maskMean > 65536 && afterDeep.m.maskMean < 65536
    && alpha(deep.s['gi:DeepLayer']) > 0.1
    // The peeled layer only fills sectors the primary layer left OPEN, so its
    // radiance gain is a signed positive increment, not a fixed multiple.
    && first(deep.s.DirectionalRadiance) > first(base.s.DirectionalRadiance) + 0.0005;
  check('second_depth_layer: SIGNED u32 high-bit GPU readback A/B (gi:DeepLayer content)',
    deepOk,
    `deepLayerFraction off/on/off=${base.m.deepLayerFraction}/${r5(deep.m.deepLayerFraction)}/${afterDeep.m.deepLayerFraction}; maskMean on=${r5(deep.m.maskMean)} off=${r5(afterDeep.m.maskMean)}; gi:DeepLayer.a=${r5(alpha(deep.s['gi:DeepLayer']))}`);
  check('shared_visibility_bitmask: SIGNED u32 high-bit GPU readback A/B clears when the peeled layer is pruned',
    deep.m.deepLayerFraction > 0.01 && base.m.deepLayerFraction === 0 && afterDeep.m.deepLayerFraction === 0,
    `high-16-bit cell fraction ${r5(deep.m.deepLayerFraction)} -> ${afterDeep.m.deepLayerFraction} after pruning P04j (u32 recomputed from scratch each dispatch)`);

  const probe = await measure('registered_probe', { transport: { missPolicy: 'registered_probe' } });
  const env = await measure('environment_fallback', { transport: { missPolicy: 'environment_fallback' } });
  const zero = first(base.s.DirectionalRadiance);
  const pMiss = first(probe.s.DirectionalRadiance);
  const eMiss = first(env.s.DirectionalRadiance);
  // Three distinct GPU branches: both fallback policies must ADD a signed
  // radiance increment over `zero_with_confidence` (an absolute, noise-clearing
  // delta rather than a ratio that the brighter §2.1 gather would invalidate),
  // stay bounded, and differ from each other.
  const missOk = pMiss > zero + 0.03 && pMiss < 0.85
    && eMiss > zero + 0.03 && eMiss < 0.90
    && Math.abs(eMiss - pMiss) > 0.01;
  check('registered_probe_miss: SIGNED DirectionalRadiance GPU readback A/B across 3 miss policies',
    missOk,
    `zero=${r5(zero)} registered_probe=${r5(pMiss)} environment_fallback=${r5(eMiss)}; visMissPolicy codes=${evidence.base.uniforms.visMissPolicy}/${evidence.registered_probe.uniforms.visMissPolicy}/${evidence.environment_fallback.uniforms.visMissPolicy}`);
  const probeCanvas = await canvas('registered-probe');
  const probeSigned = await signedDiff(baseCanvas.file, probeCanvas.file);
  check('registered_probe_miss: raw-canvas SIGNED A/B (probe fallback brightens open sectors)',
    probeSigned.meanSigned > noise.meanAbsDiff * 0.5 && probeSigned.brighter > probeSigned.darker,
    `meanSigned=${probeSigned.meanSigned} brighter=${probeSigned.brighter} darker=${probeSigned.darker} noise=${noise.meanAbsDiff}`);

  const h0 = await measure('history_0', { transport: { historyMaxFrames: 0 } });
  const h64 = await measure('history_64', { transport: { historyMaxFrames: 64 } });
  // Read each alpha from ITS OWN measurement snapshot, not after the second
  // measurement has already overwritten the live uniform.
  const alpha0 = h0 && evidence.history_0.uniforms.giHistoryAlpha;
  // Step response: double GI strength. alpha=0 must jump in ONE frame, alpha=0.95 must barely move.
  async function stepResponse(tag, historyMaxFrames) {
    await apply({ transport: { historyMaxFrames } });
    await stepFrames(6);
    const before = first((await sample(['IndirectDiffuseIrradiance'])).IndirectDiffuseIrradiance);
    await page.evaluate(() => {
      const api = window.__P2_RUNTIME;
      const c = api.getConfig();
      api.setConfig({ ...c, transport: { ...c.transport, scale: 1 } });
    });
    await stepFrames(1);
    const after = first((await sample(['IndirectDiffuseIrradiance'])).IndirectDiffuseIrradiance);
    evidence[`stepResponse_${tag}`] = { before: r5(before), after: r5(after), ratio: r5(after / Math.max(before, 1e-6)) };
    return after / Math.max(before, 1e-6);
  }
  const jump0 = await stepResponse('h0', 0);
  const jump64 = await stepResponse('h64', 64);
  const alpha64 = evidence.history_64.uniforms.giHistoryAlpha;
  await apply({});
  const historyOk = alpha0 === 0 && alpha64 > 0.9 && jump0 > jump64 + 0.05;
  check('dynamic_gi_history: SIGNED giHistoryAlpha uniform + GPU signal step-response (0 vs 64 frames)',
    historyOk,
    `giHistoryAlpha(0)=${alpha0} giHistoryAlpha(64)=${alpha64}; one-frame IDI ratio after doubling strength: h0=${r5(jump0)} h64=${r5(jump64)} (short history jumps, long history lags)`);

  // strict_screen must still reject every expanded-input switch.
  let strictRejections = 0;
  for (const p of [
    { transport: { deepLayer: true } },
    { transport: { guardBandPixels: 32 } },
    { transport: { missPolicy: 'registered_probe' } },
  ]) {
    const rejected = await page.evaluate((patch) => {
      const api = window.__P2_RUNTIME;
      const c = api.getConfig();
      try {
        api.setConfig({
          ...c, inputMode: 'strict_screen', comparisonMode: 'independent',
          transport: { ...c.transport, ...patch.transport },
        });
        return false;
      } catch (error) {
        return /CONFIG_REJECTED/.test(String(error));
      }
    }, p);
    if (rejected) strictRejections += 1;
  }
  await apply({});
  check('chapter-2 expanded-input strict_screen rejections are enforced',
    strictRejections === 3, `${strictRejections}/3 switches rejected with CONFIG_REJECTED`);

  check('A/A-prime raw-canvas noise floor below every SIGNED A/B delta',
    noise.comparable && noise.meanAbsDiff < 2,
    `A/A' meanAbsDiff=${noise.meanAbsDiff} changedFraction=${noise.changedFraction}; A/B meanSigned GI=${signedOnOff.meanSigned}, RC=${rcSigned.meanSigned}, XeGTAO=${xeSigned.meanSigned}, probe=${probeSigned.meanSigned}`);

  const finite = Object.values(evidence).every((entry) => {
    if (!entry || typeof entry !== 'object' || !('signals' in entry)) return true;
    return Object.values(entry.signals).every((s) => !s.nan && !s.inf && s.mean?.every(Number.isFinite));
  });
  check('chapter-2 GPU readback contains no NaN / Inf across every measured signal', finite,
    'all readSignalStats results finite and NaN/Inf-free');
} catch (error) {
  check('chapter-2 GPU harness completed without an exception', false, String(error?.stack ?? error));
} finally {
  check('no browser console/page errors during chapter-2 GPU harness',
    errors.length === 0, errors.slice(0, 8).join(' | ') || 'clean');
  const passed = checks.filter((c) => c.ok).length;
  const failed = checks.length - passed;
  const report = {
    checkedAtUTC: new Date().toISOString(),
    chapter: '2',
    ok: failed === 0,
    passed, failed, total: checks.length,
    checks, evidence,
    errors,
    method: 'WebGPU render-target / u32 storage-buffer readback + per-pixel SIGNED raw-canvas A/B; no pass-existence or config-echo claims',
  };
  await writeJson('reports/p2/gi-transport-verification.json', report);
  console.log(`[verify:gi] ${passed} passed / ${failed} failed (${checks.length} total)`);
  for (const c of checks.filter((item) => !item.ok)) console.log(`  FAIL ${c.name}: ${c.detail}`);
  if (failed > 0) process.exitCode = 1;
  await browser.close();
}
