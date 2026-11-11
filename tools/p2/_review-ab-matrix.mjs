import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { chromium } from 'playwright-core';
import sharp from 'sharp';
import { ROOT } from '../cook/util.mjs';

/**
 * ab-matrix: black-box A/B verification of every renderer feature switch on
 * real Chrome / WebGPU. For each switch we capture (a) a per-pixel canvas diff
 * and (b) GPU readback stats of the related FrameSignals, and flag
 * no-effect / degenerate / nan / wrong-signal switches.
 *
 * Start the Vite dev server first: pnpm dev (port 5189).
 */
const URL = process.env.P2_URL ?? 'http://127.0.0.1:5189/';
const CHROME = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const FLAGS = ['--enable-unsafe-webgpu', '--no-sandbox'];
const OUT = path.join(ROOT, 'reports', 'p2', 'reviews');
const CAPTURES = path.join(ROOT, 'reports', 'p2', 'captures');
const SETTLE = 720; // ms >= 600 requirement, let several frames stabilise

const round = (x, n = 5) => Math.round(x * 10 ** n) / 10 ** n;

// ---- Full baseline config (valid strictObject, presentation profile) -------
// Derived from DEFAULT_RENDERER_CONFIG; only inputMode -> presentation (to
// allow IBL flags without strict_screen isolation) and post.taa -> false
// (to keep the temporal noise floor low) differ from the shipped default.
const BASE = {
  schemaVersion: 4,
  backend: 'three-webgpu',
  threeRevision: 'r187',
  pipelineId: 'deferred_screen_space',
  inputMode: 'presentation',
  comparisonMode: 'shared_representation',
  resolution: { internal: [1920, 1080], output: [1920, 1080], devicePixelRatio: 1, dynamic: false },
  coordinates: {
    units: 'meters',
    depth: 'forward_zero_to_one',
    velocity: 'current_minus_previous_uv',
    jitterOwner: 'temporal_output',
  },
  lighting: {
    environmentDiffuse: false,
    environmentSpecular: false,
    shadowMaps: true,
    contactShadows: true,
    aoBackend: 'shared_ssilvb',
    shadowFilter: 'pcf',
  },
  transport: {
    backend: 'ssilvb',
    scale: 0.5,
    missPolicy: 'zero_with_confidence',
    multiBounce: false,
    historyMaxFrames: 8,
    deepLayer: false,
    guardBandPixels: 0,
  },
  reflection: {
    enabled: true,
    scale: 0.5,
    source: 'current_reflection_source_hdr',
    historyMaxFrames: 4,
    fallback: 'none',
  },
  fog: {
    mode: 'froxel',
    tilePixels: 12,
    depthSlices: 48,
    historyMaxFrames: 4,
    maxDistanceMeters: 40,
    transmittance: 'scalar',
    scatterOpticalDepth: true,
  },
  fsss: {
    variant: 'normalized_multiscale_a',
    enabled: false,
    scale: 0.25,
    mipLevels: 5,
    strength: 0.5,
    spreadScreenFraction: 0.02,
    opticalDepthPower: 1,
    historyMaxFrames: 0,
    transparentSources: false,
  },
  post: {
    taa: false,
    bloom: false,
    motionBlur: false,
    depthOfField: false,
    autoExposure: false,
    exposureEV: 0,
    outputTransformCount: 1,
  },
  benchmark: {
    tickRateHz: 60,
    seed: 36449,
    warmupFrames: 120,
    historyPreRollFrames: 120,
    measureStartFrame: 120,
    captureFrames: 600,
    repeats: 3,
    ordering: 'ABBA',
    captureImagesDuringTiming: false,
    historyStart: 'cold',
  },
};

function buildConfig(overrides) {
  const c = JSON.parse(JSON.stringify(BASE));
  for (const [k, v] of Object.entries(overrides)) {
    if (v && typeof v === 'object' && !Array.isArray(v)) c[k] = { ...c[k], ...v };
    else c[k] = v;
  }
  return c;
}

// ---- Test matrix -----------------------------------------------------------
const TESTS = [
  // lighting
  { feature: 'lighting.shadowMaps', kind: 'config', from: { lighting: { shadowMaps: false } }, to: { lighting: { shadowMaps: true } }, fromLabel: 'false', toLabel: 'true', signals: ['ShadowDepth', 'DirectDiffuseIrradiance', 'FinalHDR'] },
  { feature: 'lighting.shadowFilter', kind: 'config', from: { lighting: { shadowMaps: true, shadowFilter: 'hard' } }, to: { lighting: { shadowMaps: true, shadowFilter: 'pcf' } }, fromLabel: 'hard', toLabel: 'pcf', signals: ['ShadowDepth', 'FinalHDR'] },
  { feature: 'lighting.contactShadows', kind: 'config', from: { lighting: { contactShadows: false } }, to: { lighting: { contactShadows: true } }, fromLabel: 'false', toLabel: 'true', signals: ['DirectDiffuseIrradiance', 'FinalHDR'] },
  { feature: 'lighting.aoBackend', kind: 'config', from: { lighting: { aoBackend: 'none' } }, to: { lighting: { aoBackend: 'shared_ssilvb' } }, fromLabel: 'none', toLabel: 'shared_ssilvb', signals: ['AOFilteredDepth', 'IndirectDiffuseIrradiance', 'FinalHDR'] },
  { feature: 'lighting.aoBackend', kind: 'config', from: { lighting: { aoBackend: 'none' } }, to: { lighting: { aoBackend: 'xegtao' } }, fromLabel: 'none', toLabel: 'xegtao', signals: ['AOFilteredDepth', 'IndirectDiffuseIrradiance', 'FinalHDR'] },
  { feature: 'lighting.environmentDiffuse', kind: 'config', from: { lighting: { environmentDiffuse: false } }, to: { lighting: { environmentDiffuse: true } }, fromLabel: 'false', toLabel: 'true', signals: ['IndirectDiffuseIrradiance', 'FinalHDR'] },
  { feature: 'lighting.environmentSpecular', kind: 'config', from: { lighting: { environmentSpecular: false } }, to: { lighting: { environmentSpecular: true } }, fromLabel: 'false', toLabel: 'true', signals: ['IndirectSpecularRadiance', 'FinalHDR'] },
  // transport
  { feature: 'transport.backend', kind: 'config', from: { transport: { backend: 'none' } }, to: { transport: { backend: 'ssilvb' } }, fromLabel: 'none', toLabel: 'ssilvb', signals: ['IndirectDiffuseIrradiance', 'IndirectSpecularRadiance', 'GIHistory', 'FinalHDR'] },
  { feature: 'transport.scale', kind: 'config', from: { transport: { backend: 'ssilvb', scale: 0.25 } }, to: { transport: { backend: 'ssilvb', scale: 1.0 } }, fromLabel: '0.25', toLabel: '1.0', signals: ['IndirectDiffuseIrradiance', 'FinalHDR'] },
  { feature: 'transport.missPolicy', kind: 'config', from: { transport: { missPolicy: 'zero_with_confidence' } }, to: { transport: { missPolicy: 'environment_fallback' } }, fromLabel: 'zero_with_confidence', toLabel: 'environment_fallback', signals: ['IndirectDiffuseIrradiance', 'FinalHDR'] },
  // reflection
  { feature: 'reflection.enabled', kind: 'config', from: { reflection: { enabled: false } }, to: { reflection: { enabled: true } }, fromLabel: 'false', toLabel: 'true', signals: ['IndirectSpecularRadiance', 'FinalHDR'] },
  { feature: 'reflection.scale', kind: 'config', from: { reflection: { enabled: true, scale: 0.25 } }, to: { reflection: { enabled: true, scale: 1.0 } }, fromLabel: '0.25', toLabel: '1.0', signals: ['IndirectSpecularRadiance', 'FinalHDR'] },
  { feature: 'reflection.fallback', kind: 'config', from: { reflection: { enabled: true, fallback: 'none' } }, to: { reflection: { enabled: true, fallback: 'environment' } }, fromLabel: 'none', toLabel: 'environment', signals: ['IndirectSpecularRadiance', 'FinalHDR'] },
  // fog
  { feature: 'fog.mode', kind: 'config', from: { fog: { mode: 'off' } }, to: { fog: { mode: 'froxel' } }, fromLabel: 'off', toLabel: 'froxel', signals: ['FogPrefix', 'FoggedHDR', 'FroxelGrid', 'FinalHDR'] },
  { feature: 'fog.mode', kind: 'config', from: { fog: { mode: 'analytic' } }, to: { fog: { mode: 'froxel' } }, fromLabel: 'analytic', toLabel: 'froxel', signals: ['FogPrefix', 'FoggedHDR', 'FinalHDR'] },
  { feature: 'fog.mode', kind: 'config', from: { fog: { mode: 'off' } }, to: { fog: { mode: 'analytic' } }, fromLabel: 'off', toLabel: 'analytic', signals: ['FogPrefix', 'FoggedHDR', 'FinalHDR'] },
  { feature: 'fog.maxDistanceMeters', kind: 'config', from: { fog: { mode: 'froxel', maxDistanceMeters: 8 } }, to: { fog: { mode: 'froxel', maxDistanceMeters: 120 } }, fromLabel: '8', toLabel: '120', signals: ['FogPrefix', 'FoggedHDR', 'FinalHDR'] },
  // fsss
  { feature: 'fsss.enabled', kind: 'config', from: { fsss: { enabled: false, strength: 0.8 } }, to: { fsss: { enabled: true, strength: 0.8 } }, fromLabel: 'false', toLabel: 'true', signals: ['FoggedHDR', 'FinalHDR'] },
  { feature: 'fsss.strength', kind: 'config', from: { fsss: { enabled: true, strength: 0 } }, to: { fsss: { enabled: true, strength: 1 } }, fromLabel: '0', toLabel: '1', signals: ['FoggedHDR', 'FinalHDR'] },
  // post
  { feature: 'post.taa', kind: 'config', from: { post: { taa: false } }, to: { post: { taa: true } }, fromLabel: 'false', toLabel: 'true', signals: ['History', 'FinalHDR'] },
  { feature: 'post.exposureEV', kind: 'config', from: { post: { exposureEV: -3 } }, to: { post: { exposureEV: 3 } }, fromLabel: '-3', toLabel: '+3', signals: ['FinalHDR'] },
  { feature: 'post.bloom', kind: 'config', from: { post: { bloom: false } }, to: { post: { bloom: true } }, fromLabel: 'false', toLabel: 'true', signals: ['FinalHDR'] },
  // inputMode: composite profile switch (strict_screen contract forbids IBL /
  // env-fallback, so the two profiles necessarily differ in several fields).
  { feature: 'inputMode', kind: 'config',
    from: { inputMode: 'strict_screen', lighting: { environmentDiffuse: false, environmentSpecular: false }, reflection: { fallback: 'none' }, transport: { missPolicy: 'zero_with_confidence' } },
    to: { inputMode: 'presentation', lighting: { environmentDiffuse: true, environmentSpecular: true }, reflection: { fallback: 'environment' }, transport: { missPolicy: 'environment_fallback' } },
    fromLabel: 'strict_screen', toLabel: 'presentation',
    signals: ['IndirectDiffuseIrradiance', 'IndirectSpecularRadiance', 'FinalHDR'],
    note: 'composite quality-profile switch (strict_screen forbids IBL/env-fallback by contract)' },
  // antialiasing (dedicated API)
  { feature: 'antialiasing', kind: 'aa', from: 'off', to: 'msaa4', signals: ['FinalHDR'] },
  { feature: 'antialiasing', kind: 'aa', from: 'off', to: 'fxaa', signals: ['FinalHDR'] },
  { feature: 'antialiasing', kind: 'aa', from: 'off', to: 'msaa4+fxaa', signals: ['FinalHDR'] },
  // environment presets (dedicated API)
  { feature: 'environmentPreset', kind: 'preset', from: 'black', to: 'constant_1', signals: ['IndirectDiffuseIrradiance', 'IndirectSpecularRadiance', 'FinalHDR'] },
  { feature: 'environmentPreset', kind: 'preset', from: 'black', to: 'gradient_sky', signals: ['IndirectDiffuseIrradiance', 'IndirectSpecularRadiance', 'FinalHDR'] },
  { feature: 'environmentPreset', kind: 'preset', from: 'black', to: 'studio_small_09_1k', signals: ['IndirectDiffuseIrradiance', 'IndirectSpecularRadiance', 'FinalHDR'] },
];

const DEBUG_SIGNALS = [
  'GBufferDepth', 'SourceRadiance', 'DirectionalRadiance',
  'IndirectDiffuseIrradiance', 'IndirectSpecularRadiance', 'FogPrefix',
  'FoggedHDR', 'FinalHDR', 'VelocityBuffer', 'ShadowDepth',
  'FroxelGrid', 'TransparentAccum',
];

const ALL_SIGNALS = [
  'DirectDiffuseIrradiance', 'DirectSpecularRadiance', 'SourceRadiance',
  'DirectionalRadiance', 'IndirectDiffuseIrradiance', 'IndirectSpecularRadiance',
  'ReflectionSourceHDR', 'ClearOpaqueHDR', 'FogPrefix', 'FoggedHDR', 'FinalHDR',
  'AOFilteredDepth', 'ConservativeHiZ', 'GBufferDepth', 'ShadowDepth',
  'VelocityBuffer', 'FroxelGrid', 'TransparentAccum',
  'GBuffer', 'FroxelInject', 'History', 'GIHistory',
];

// ---- Image helpers ---------------------------------------------------------
async function analyse(file) {
  const { data, info } = await sharp(file).raw().toBuffer({ resolveWithObject: true });
  const ch = info.channels;
  let sum = 0, sumSq = 0, count = 0, nonBlack = 0;
  for (let i = 0; i < data.length; i += ch) {
    const l = (data[i] + data[i + 1] + data[i + 2]) / 3;
    sum += l; sumSq += l * l;
    if (l > 12) nonBlack += 1;
    count += 1;
  }
  const mean = sum / count;
  return {
    mean: round(mean, 2),
    stddev: round(Math.sqrt(Math.max(0, sumSq / count - mean * mean)), 2),
    nonBlackFraction: round(nonBlack / count, 3),
  };
}

async function diffStats(fileA, fileB) {
  const [a, b] = await Promise.all([
    sharp(fileA).raw().toBuffer({ resolveWithObject: true }),
    sharp(fileB).raw().toBuffer({ resolveWithObject: true }),
  ]);
  if (a.info.width !== b.info.width || a.info.height !== b.info.height || a.info.channels !== b.info.channels) {
    return { comparable: false, meanAbsDiff: 0, changedFraction: 0, strongFraction: 0 };
  }
  const ch = a.info.channels;
  const pixels = a.info.width * a.info.height;
  let sum = 0, changed = 0, strong = 0;
  for (let i = 0; i < pixels; i += 1) {
    const p = i * ch;
    const la = (a.data[p] + a.data[p + 1] + a.data[p + 2]) / 3;
    const lb = (b.data[p] + b.data[p + 1] + b.data[p + 2]) / 3;
    const d = Math.abs(la - lb);
    sum += d;
    if (d > 6) changed += 1;
    if (d > 20) strong += 1;
  }
  return {
    comparable: true,
    meanAbsDiff: round(sum / pixels, 2),
    changedFraction: round(changed / pixels, 3),
    strongFraction: round(strong / pixels, 3),
  };
}

// ---- Browser helpers -------------------------------------------------------
async function applyState(page, test, which) {
  const val = test[which];
  if (test.kind === 'config') {
    await page.evaluate((c) => window.__P2_RUNTIME.setConfig(c), buildConfig(val));
  } else if (test.kind === 'aa') {
    await page.evaluate((c) => window.__P2_RUNTIME.setConfig(c), buildConfig({}));
    await page.evaluate((m) => window.__P2_RUNTIME.setAntialiasing(m), val);
  } else if (test.kind === 'preset') {
    await page.evaluate((c) => window.__P2_RUNTIME.setConfig(c), buildConfig({}));
    await page.evaluate(() => window.__P2_RUNTIME.setAntialiasing('off'));
    await page.evaluate(async (id) => { await window.__P2_RUNTIME.setEnvironmentPreset(id); }, val);
  }
}

async function shot(page, name) {
  const file = path.join(CAPTURES, `_review-ab-${name}.png`);
  await page.locator('#viewport canvas').screenshot({ path: file });
  return file;
}

async function readStats(page, signals) {
  return page.evaluate(async (sigs) => {
    const out = {};
    for (const s of sigs) {
      try { out[s] = await window.__P2_RUNTIME.readSignalStats(s); }
      catch (e) { out[s] = { error: String(e) }; }
    }
    return out;
  }, signals);
}

function collectDelta(fromStats, toStats) {
  const per = {};
  let maxL1 = 0;
  const nanSignals = [];
  const degenerate = [];
  for (const s of Object.keys(toStats)) {
    const A = fromStats[s] || {}, B = toStats[s] || {};
    let l1 = null;
    if (A.mean && B.mean) l1 = round(B.mean.reduce((acc, v, i) => acc + Math.abs(v - A.mean[i]), 0));
    per[s] = {
      meanL1: l1,
      fromMean: A.mean ?? null,
      toMean: B.mean ?? null,
      toMin: B.min ?? null,
      toMax: B.max ?? null,
      nanCount: (A.nanCount || 0) + (B.nanCount || 0),
      infCount: (A.infCount || 0) + (B.infCount || 0),
      error: B.error ?? A.error ?? null,
    };
    if (l1 != null) maxL1 = Math.max(maxL1, l1);
    const bad = (A.nanCount || 0) + (B.nanCount || 0) + (A.infCount || 0) + (B.infCount || 0);
    if (bad > 0) nanSignals.push(`${s}:${bad}`);
    if (B.mean && B.max && B.mean.slice(0, 3).every((v) => v === 0) && B.max.slice(0, 3).every((v) => v === 0)) {
      degenerate.push(s);
    }
  }
  return { per, maxL1: round(maxL1), nanSignals, degenerate };
}

function decide(imageDiff, delta, noise, force) {
  if (force) return force;
  if (delta.nanSignals.length) return 'nan';
  const imgEff = imageDiff.comparable && imageDiff.meanAbsDiff > Math.max(noise * 1.5 + 0.3, 0.5);
  const sigEff = delta.maxL1 > 0.002;
  if (delta.degenerate.length && !imgEff && !sigEff) return 'degenerate';
  return (imgEff || sigEff) ? 'effective' : 'no-effect';
}

// ---- Main ------------------------------------------------------------------
const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: FLAGS });
const results = [];
const defects = [];
const meta = { checkedAtUTC: new Date().toISOString(), url: URL };
const errors = [];
let noise = 0;
let status0 = null;

try {
  await mkdir(OUT, { recursive: true });
  await mkdir(CAPTURES, { recursive: true });
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
  page.on('pageerror', (e) => errors.push(`pageerror: ${e.message}`));
  page.on('console', (m) => { if (m.type() === 'error' && !/favicon/.test(m.text())) errors.push(`console: ${m.text()}`); });

  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().phase === 'ready', undefined, { timeout: 180_000 });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().frameIndex >= 12, undefined, { timeout: 120_000 });
  status0 = await page.evaluate(() => {
    const s = window.__P2_RUNTIME.status();
    return { backend: s.backend, adapter: s.adapter, sceneId: s.sceneId, environmentPresetId: s.environmentPresetId, inputMode: s.inputMode };
  });
  console.log('[ab] ready', JSON.stringify(status0));

  // Reset to a known state before measuring the noise floor.
  await page.evaluate((c) => window.__P2_RUNTIME.setConfig(c), buildConfig({}));
  await page.evaluate(() => window.__P2_RUNTIME.setAntialiasing('off'));
  await page.evaluate(async () => { await window.__P2_RUNTIME.setEnvironmentPreset('studio_small_09_1k'); });
  await page.evaluate(() => window.__P2_RUNTIME.setDebugSignal(null));
  await page.waitForTimeout(1000);

  const baseA = await shot(page, 'control-a');
  const analyseA = await analyse(baseA);
  await page.waitForTimeout(SETTLE);
  const baseB = await shot(page, 'control-b');
  noise = (await diffStats(baseA, baseB)).meanAbsDiff;
  meta.noise = { controlDiff: await diffStats(baseA, baseB), analyseA };
  console.log('[ab] noise floor meanAbsDiff =', noise, 'baseline image', JSON.stringify(analyseA));

  // ---- Config / AA / preset A-B matrix ------------------------------------
  let idx = 0;
  for (const test of TESTS) {
    idx += 1;
    const slug = `${String(idx).padStart(2, '0')}-${test.feature.replace(/\./g, '_')}-${String(test.fromLabel ?? test.from).replace(/[^a-z0-9]+/gi, '_')}-${String(test.toLabel ?? test.to).replace(/[^a-z0-9]+/gi, '_')}`;
    const item = { feature: test.feature, from: test.fromLabel ?? test.from, to: test.toLabel ?? test.to, kind: test.kind };
    if (test.note) item.note = test.note;
    try {
      await applyState(page, test, 'from');
      await page.waitForTimeout(SETTLE);
      const fFile = await shot(page, `${slug}-from`);
      const fStats = await readStats(page, test.signals);

      await applyState(page, test, 'to');
      await page.waitForTimeout(SETTLE);
      const tFile = await shot(page, `${slug}-to`);
      const tStats = await readStats(page, test.signals);

      item.imageDiff = await diffStats(fFile, tFile);
      item.signalDelta = collectDelta(fStats, tStats);
      item.verdict = decide(item.imageDiff, item.signalDelta, noise);
      item.captures = [path.relative(ROOT, fFile), path.relative(ROOT, tFile)];
      console.log(`[ab] ${slug}: diff=${item.imageDiff.meanAbsDiff} sigL1=${item.signalDelta.maxL1} => ${item.verdict}`);
    } catch (e) {
      item.verdict = 'error';
      item.error = String(e.stack ?? e.message);
      console.log(`[ab] ${slug}: ERROR ${e.message}`);
    }
    results.push(item);
  }

  // ---- NaN / Inf full-signal scan on representative configs ---------------
  const nanConfigs = [
    { label: 'base-froxel-ssilvb', ov: {} },
    { label: 'fsss-on', ov: { fsss: { enabled: true, strength: 1 } } },
    { label: 'strict-screen', ov: { inputMode: 'strict_screen', lighting: { environmentDiffuse: false, environmentSpecular: false }, reflection: { fallback: 'none' }, transport: { missPolicy: 'zero_with_confidence' } } },
    { label: 'fog-off-bloom-on', ov: { fog: { mode: 'off' }, post: { bloom: true, taa: true, exposureEV: 2 } } },
  ];
  const nanScan = [];
  for (const cfg of nanConfigs) {
    try {
      await page.evaluate((c) => window.__P2_RUNTIME.setConfig(c), buildConfig(cfg.ov));
      await page.waitForTimeout(SETTLE);
      const st = await readStats(page, ALL_SIGNALS);
      const bad = [];
      for (const [s, r] of Object.entries(st)) {
        if (r.error) { bad.push(`${s}:ERR:${r.error}`); continue; }
        if ((r.nanCount || 0) + (r.infCount || 0) > 0) bad.push(`${s}:nan=${r.nanCount},inf=${r.infCount}`);
      }
      nanScan.push({ config: cfg.label, bad, signalCount: Object.keys(st).length });
      console.log(`[ab] nan-scan ${cfg.label}: ${bad.length} bad signals`);
      // Record each offending signal as a nan defect item.
      for (const b of bad) {
        if (/nan=|inf=/.test(b)) {
          results.push({
            feature: `nan-scan.${cfg.label}.${b.split(':')[0]}`,
            from: cfg.label, to: cfg.label,
            imageDiff: { comparable: false, meanAbsDiff: 0, changedFraction: 0, strongFraction: 0 },
            signalDelta: { maxL1: 0, per: {}, nanSignals: [b], degenerate: [] },
            verdict: 'nan',
          });
        }
      }
    } catch (e) {
      nanScan.push({ config: cfg.label, error: String(e.message) });
    }
  }
  meta.nanScan = nanScan;

  // ---- Debug-view verification --------------------------------------------
  // Reset to BASE, AA off, known preset, then capture one FinalHDR reference
  // and compare every debug view against it.
  await page.evaluate((c) => window.__P2_RUNTIME.setConfig(c), buildConfig({}));
  await page.evaluate(() => window.__P2_RUNTIME.setAntialiasing('off'));
  await page.evaluate(async () => { await window.__P2_RUNTIME.setEnvironmentPreset('studio_small_09_1k'); });
  await page.evaluate(() => window.__P2_RUNTIME.setDebugSignal('FinalHDR'));
  await page.waitForTimeout(1000);
  const finalRef = await shot(page, 'debug-ref-FinalHDR');
  const finalRefAnalyse = await analyse(finalRef);
  meta.debugFinalRef = finalRefAnalyse;

  for (const sig of DEBUG_SIGNALS) {
    const slug = `debug-${sig}`;
    const item = { feature: `debug.${sig}`, from: 'FinalHDR', to: sig, kind: 'debug' };
    try {
      await page.evaluate((s) => window.__P2_RUNTIME.setDebugSignal(s), sig);
      await page.waitForTimeout(SETTLE);
      const file = await shot(page, slug);
      const view = await analyse(file);
      const st = await readStats(page, [sig, 'FinalHDR']);
      item.imageDiff = await diffStats(finalRef, file);
      item.viewAnalyse = view;
      item.signalMean = st[sig]?.mean ?? null;
      item.signalMax = st[sig]?.max ?? null;
      item.finalHDRMean = st.FinalHDR?.mean ?? null;
      const gpuNorm = st[sig]?.mean ? Math.max(...st[sig].mean.slice(0, 3).map(Math.abs)) : null;
      const gpuMax = st[sig]?.max ? Math.max(...st[sig].max.slice(0, 3).map(Math.abs)) : null;
      item.magnitude = { gpuNorm: gpuNorm == null ? null : round(gpuNorm), gpuMax: gpuMax == null ? null : round(gpuMax), viewMean255: view.mean };
      item.captures = [path.relative(ROOT, finalRef), path.relative(ROOT, file)];

      const nanBad = ((st[sig]?.nanCount || 0) + (st[sig]?.infCount || 0)) > 0;
      const identicalToFinal = item.imageDiff.comparable
        && item.imageDiff.meanAbsDiff < 0.15 && item.imageDiff.changedFraction < 0.002;
      const allBlack = view.mean < 2 && view.stddev < 1.5;
      // Magnitude contradiction: signal essentially empty but view shows content.
      const emptySignalButVisible = gpuMax != null && gpuMax < 0.002 && view.mean > 8;
      item.flags = { nanBad, identicalToFinal, allBlack, emptySignalButVisible };

      let verdict = 'effective';
      if (sig === 'FinalHDR') verdict = 'effective'; // reference to itself
      else if (nanBad) verdict = 'nan';
      else if (identicalToFinal) verdict = 'wrong-signal';
      else if (allBlack) verdict = 'degenerate';
      item.verdict = verdict;
      item.signalDelta = { maxL1: 0, per: {}, nanSignals: nanBad ? [sig] : [], degenerate: allBlack ? [sig] : [] };
      console.log(`[ab] debug ${sig}: diffVsFinal=${item.imageDiff.meanAbsDiff} view.mean=${view.mean} => ${verdict} ${JSON.stringify(item.flags)}`);
    } catch (e) {
      item.verdict = 'error';
      item.error = String(e.stack ?? e.message);
      console.log(`[ab] debug ${sig}: ERROR ${e.message}`);
    }
    results.push(item);
  }
  await page.evaluate(() => window.__P2_RUNTIME.setDebugSignal(null));

  // ---- Heavy scene: San Miguel --------------------------------------------
  // Repeat the most depth-sensitive switches where DEPTH_SCALE and geometry
  // coverage differ from the startup scene.
  try {
    await page.evaluate(() => window.__P2_RUNTIME.setScene('san_miguel_web'));
    await page.waitForFunction(
      () => window.__P2_RUNTIME.status().log.some((l) => l.startsWith('scene ready: san_miguel_web')),
      undefined, { timeout: 240_000 },
    );
    await page.evaluate((c) => window.__P2_RUNTIME.setConfig(c), buildConfig({}));
    await page.waitForTimeout(2500);
    const heavy0 = await shot(page, 'sanmiguel-base');
    meta.sanMiguelBase = await analyse(heavy0);
    console.log('[ab] san_miguel base', JSON.stringify(meta.sanMiguelBase));

    const heavyTests = [
      { feature: 'sanmiguel.lighting.shadowMaps', from: { lighting: { shadowMaps: false } }, to: { lighting: { shadowMaps: true } }, fromLabel: 'false', toLabel: 'true', signals: ['ShadowDepth', 'DirectDiffuseIrradiance', 'FinalHDR'] },
      { feature: 'sanmiguel.fog.mode', from: { fog: { mode: 'off' } }, to: { fog: { mode: 'froxel' } }, fromLabel: 'off', toLabel: 'froxel', signals: ['FogPrefix', 'FoggedHDR', 'FinalHDR'] },
      { feature: 'sanmiguel.transport.backend', from: { transport: { backend: 'none' } }, to: { transport: { backend: 'ssilvb' } }, fromLabel: 'none', toLabel: 'ssilvb', signals: ['IndirectDiffuseIrradiance', 'GIHistory', 'FinalHDR'] },
      { feature: 'sanmiguel.fog.maxDistanceMeters', from: { fog: { maxDistanceMeters: 8 } }, to: { fog: { maxDistanceMeters: 120 } }, fromLabel: '8', toLabel: '120', signals: ['FogPrefix', 'FoggedHDR', 'FinalHDR'] },
    ];
    let hIdx = 0;
    for (const t of heavyTests) {
      hIdx += 1;
      const slug = `sanmiguel-${hIdx}-${t.feature.replace(/\./g, '_')}`;
      const item = { feature: t.feature, from: t.fromLabel, to: t.toLabel, kind: 'config' };
      try {
        await page.evaluate((c) => window.__P2_RUNTIME.setConfig(c), buildConfig(t.from));
        await page.waitForTimeout(SETTLE);
        const fFile = await shot(page, `${slug}-from`);
        const fStats = await readStats(page, t.signals);
        await page.evaluate((c) => window.__P2_RUNTIME.setConfig(c), buildConfig(t.to));
        await page.waitForTimeout(SETTLE);
        const tFile = await shot(page, `${slug}-to`);
        const tStats = await readStats(page, t.signals);
        item.imageDiff = await diffStats(fFile, tFile);
        item.signalDelta = collectDelta(fStats, tStats);
        item.verdict = decide(item.imageDiff, item.signalDelta, noise);
        item.captures = [path.relative(ROOT, fFile), path.relative(ROOT, tFile)];
        console.log(`[ab] ${slug}: diff=${item.imageDiff.meanAbsDiff} sigL1=${item.signalDelta.maxL1} => ${item.verdict}`);
      } catch (e) {
        item.verdict = 'error';
        item.error = String(e.message);
      }
      results.push(item);
    }
    // A couple of debug views on the heavy scene.
    for (const sig of ['GBufferDepth', 'FroxelGrid', 'FinalHDR']) {
      const slug = `sanmiguel-debug-${sig}`;
      const item = { feature: `sanmiguel.debug.${sig}`, from: 'FinalHDR', to: sig, kind: 'debug' };
      try {
        await page.evaluate(() => window.__P2_RUNTIME.setDebugSignal('FinalHDR'));
        await page.waitForTimeout(SETTLE);
        const ref = await shot(page, `${slug}-ref`);
        await page.evaluate((s) => window.__P2_RUNTIME.setDebugSignal(s), sig);
        await page.waitForTimeout(SETTLE);
        const file = await shot(page, `${slug}-view`);
        const view = await analyse(file);
        const st = await readStats(page, [sig]);
        item.imageDiff = await diffStats(ref, file);
        item.viewAnalyse = view;
        item.signalMean = st[sig]?.mean ?? null;
        const identical = item.imageDiff.comparable && item.imageDiff.meanAbsDiff < 0.15 && item.imageDiff.changedFraction < 0.002;
        const allBlack = view.mean < 2 && view.stddev < 1.5;
        item.verdict = sig === 'FinalHDR' ? 'effective' : identical ? 'wrong-signal' : allBlack ? 'degenerate' : 'effective';
        item.flags = { identical, allBlack };
      } catch (e) {
        item.verdict = 'error'; item.error = String(e.message);
      }
      results.push(item);
    }
    await page.evaluate(() => window.__P2_RUNTIME.setDebugSignal(null));
  } catch (e) {
    console.log('[ab] san_miguel FAILED', e.message);
    meta.sanMiguelError = String(e.message);
  }
} catch (e) {
  errors.push(`harness: ${e.stack ?? e.message}`);
  console.log('[ab] HARNESS ERROR', e.stack ?? e.message);
} finally {
  await browser.close();
}

// ---- Verdict buckets & defect list ----------------------------------------
for (const r of results) {
  if (['no-effect', 'degenerate', 'nan', 'wrong-signal', 'error'].includes(r.verdict)) defects.push(r);
}
const summary = {};
for (const r of results) summary[r.verdict] = (summary[r.verdict] || 0) + 1;
meta.summary = summary;
meta.errors = errors;

const json = { ...meta, matrix: results, defects };
await writeFile(path.join(OUT, 'ab-matrix.json'), JSON.stringify(json, null, 2), 'utf8');

// ---- Markdown audit --------------------------------------------------------
const lines = [];
lines.push('# ab-matrix 渲染特性 A/B 审计报告');
lines.push('');
lines.push(`- 生成时间(UTC): ${meta.checkedAtUTC}`);
lines.push(`- URL: ${URL}`);
lines.push(`- 基线: presentation profile（DEFAULT 派生，post.taa=false 降噪）`);
lines.push(`- 启动状态: ${JSON.stringify(status0)}`);
lines.push(`- 噪声地板 controlDiff: ${JSON.stringify(meta.noise?.controlDiff)} (同配置连拍两张); 判定阈值 ≈ max(noise*1.5+0.3, 0.5)`);
lines.push(`- 判定汇总: ${JSON.stringify(summary)}`);
lines.push('');
lines.push('方法：每个开关单独 A/B，其它字段固定为基线；切换后等待 720ms 让多帧稳定；采集 canvas 逐像素 diff（meanAbsDiff / changedFraction / strongFraction）与相关 FrameSignal 的 GPU 回读 mean/min/max/nanCount/infCount。debug view 额外与 FinalHDR 参考图做逐像素 diff 并核对信号回读量级。');
lines.push('');
lines.push('## 缺陷清单');
lines.push('');
const groups = { 'no-effect': [], degenerate: [], nan: [], 'wrong-signal': [], error: [] };
for (const d of defects) (groups[d.verdict] || (groups[d.verdict] = [])).push(d);

const title = {
  'no-effect': '### A. 开关无效（no-effect）— 切换后画面与信号均无差异',
  degenerate: '### B. 信号退化（degenerate）— 全黑 / 恒零 / 无变化',
  nan: '### C. NaN / Inf（nan）',
  'wrong-signal': '### D. Debug view 张冠李戴（wrong-signal）— 与 FinalHDR 恒等',
  error: '### E. 测试异常（error）',
};
for (const key of Object.keys(groups)) {
  lines.push(title[key] ?? `### ${key}`);
  lines.push('');
  if (!groups[key].length) { lines.push('（无）'); lines.push(''); continue; }
  lines.push('| feature | from → to | meanAbsDiff | changedFrac | strongFrac | maxSignalL1 | 证据 |');
  lines.push('|---|---|---|---|---|---|---|');
  for (const d of groups[key]) {
    const im = d.imageDiff || {};
    const sd = d.signalDelta || {};
    const ev = [];
    if (d.flags) ev.push(JSON.stringify(d.flags));
    if (d.viewAnalyse) ev.push(`view.mean=${d.viewAnalyse.mean},std=${d.viewAnalyse.stddev}`);
    if (d.signalMean) ev.push(`sig.mean=${JSON.stringify(d.signalMean)}`);
    if (sd.nanSignals?.length) ev.push(`nan:${sd.nanSignals.join(',')}`);
    if (sd.degenerate?.length) ev.push(`zeroSignal:${sd.degenerate.join(',')}`);
    if (d.finalHDRMean) ev.push(`final.mean=${JSON.stringify(d.finalHDRMean)}`);
    if (d.error) ev.push(`ERR ${String(d.error).slice(0, 120)}`);
    lines.push(`| ${d.feature} | ${d.from} → ${d.to} | ${im.meanAbsDiff ?? '-'} | ${im.changedFraction ?? '-'} | ${im.strongFraction ?? '-'} | ${sd.maxL1 ?? '-'} | ${ev.join('; ').replace(/\|/g, '\\|') || '-'} |`);
  }
  lines.push('');
}

lines.push('## 可能根因（假设，需 shader/runtime audit 复核）');
lines.push('');
lines.push('1. `createRuntime.ts:216 applyConfigUniforms()` 只把 `config.inputMode` 写入 `strictMiss` uniform；`shadowFilter/aoBackend/missPolicy/fallback/scale/strength/maxDistanceMeters/exposureEV/bloom/taa` 等数值与枚举字段没有直接接线到任何 shader uniform，只经 `graph.compile(config)` 影响 pass 的 enable/disable gate。若某字段既未 gate 任何 pass、也未作为 uniform 使用，则切换恒等 → no-effect。');
lines.push('2. `createRuntime.ts:200 channelsFor()` 用 `config.inputMode` + `environmentIndex.bindings` 决定 IBL 通道，并不读 `lighting.environmentDiffuse / environmentSpecular`；`reflection.fallback`、`transport.missPolicy` 同理可能只是被契约校验使用，未进入渲染路径。');
lines.push('3. `feature-matrix.ts`: `xegtao`、`pcss`、`radiance_cascades`、`temporal_aa` 明确标记为 unsupported / 仅注册 slot，故 `aoBackend=xegtao`、`post.taa`（仅消融开关）预期无真实 GPU 效果。');
lines.push('4. `ThreeBundle.ts:400 debugTexture()` 对未找到的信号回退到 `gbuffer`；`GBufferDepth` 的资源就是 gbuffer 的 G0(albedo) 附件，故名为 Depth 的视图显示的是 albedo 而非深度。特殊信号（FroxelGrid/ShadowDepth/TransparentAccum/VelocityBuffer）若某帧无 producer 写入则为全零/全黑。');
lines.push('5. 数值型开关若被 `graph.compile` 用于 gate，则 A/B 会体现为 pass 禁用差异；若完全未 gate，则为纯 no-effect。以本报告数值为准。');
lines.push('');
lines.push('## 全信号 NaN / Inf 扫描');
lines.push('');
for (const s of (meta.nanScan || [])) {
  lines.push(`- ${s.config}: ${s.bad?.length ? s.bad.join(', ') : 'clean'}${s.error ? ` (ERR ${s.error})` : ''}`);
}
lines.push('');
lines.push('## 说明');
lines.push('');
lines.push('- `inputMode` 为复合质量档切换：strict_screen 契约（createRuntime.ts:668）强制关闭 IBL / reflection fallback / 非零 GI miss，因此从 strict_screen 到 presentation 必然同时改变多个字段，不能视为单字段 A/B。');
lines.push('- debug view 的「量级一致性」：视图经过 acesGamma（线性→sRGB）与 VelocityBuffer 的 ×16 debugGain，GPU 回读是线性场景单位，二者不能简单数值相等；本报告以「信号近零但视图有内容 / 信号有值但视图全黑」作为矛盾证据，并记录 gpuNorm/gpuMax 与 view.mean 供人工核对。');
lines.push('- `verdict=effective` 表示 A/B 产生了可测差异（画面或信号），不代表该特性在物理上正确；质量正确性由 shader-audit / runtime-audit 负责。');
lines.push('');
lines.push(`截图目录: reports/p2/captures/_review-ab-*.png（共若干张，见 ab-matrix.json 的 captures 字段）。`);
lines.push('');

await writeFile(path.join(OUT, 'ab-audit.md'), lines.join('\n'), 'utf8');

console.log('\n[ab] DONE summary=', JSON.stringify(summary));
console.log('[ab] defects:');
for (const d of defects) {
  console.log(`  ${d.verdict.padEnd(13)} ${d.feature.padEnd(38)} ${d.from}->${d.to} meanAbsDiff=${d.imageDiff?.meanAbsDiff} sigL1=${d.signalDelta?.maxL1}${d.flags ? ' ' + JSON.stringify(d.flags) : ''}`);
}
if (errors.length) console.log('[ab] harness errors:', errors);
