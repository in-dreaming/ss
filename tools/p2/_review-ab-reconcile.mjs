import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { chromium } from 'playwright-core';
import sharp from 'sharp';
import { ROOT } from '../cook/util.mjs';

/**
 * ab-matrix reconciliation (independent verification of runtime-audit /
 * shader-audit challenges). Do NOT assume either teammate is right.
 *  E1: element screenshot vs captureImage() noise floor on the SAME config.
 *  E2: shadowFilter hard/pcf/pcss three-state per-pixel relation (pcss==hard?).
 *  E3: environmentSpecular x reflection.fallback 2x2 coupling + probe vs environment.
 *  E4: paused + stepFrame transient step to settle DirectionalRadiance vs
 *      IndirectDiffuseIrradiance (independent RTs converging, or RT reuse?).
 *  E5: confirm the A/B harness input mode (live vs replay confound).
 * Emits ab-reconcile.json. No src / package edits.
 */
const URL = process.env.P2_URL ?? 'http://127.0.0.1:5189/';
const CHROME = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const FLAGS = ['--enable-unsafe-webgpu', '--no-sandbox'];
const OUT = path.join(ROOT, 'reports', 'p2', 'reviews');
const CAPTURES = path.join(ROOT, 'reports', 'p2', 'captures');
const SETTLE = 720;
const round = (x, n = 5) => Math.round(x * 10 ** n) / 10 ** n;

const BASE = {
  schemaVersion: 4, backend: 'three-webgpu', threeRevision: 'r187',
  pipelineId: 'deferred_screen_space', inputMode: 'presentation',
  comparisonMode: 'shared_representation',
  resolution: { internal: [1920, 1080], output: [1920, 1080], devicePixelRatio: 1, dynamic: false },
  coordinates: { units: 'meters', depth: 'forward_zero_to_one', velocity: 'current_minus_previous_uv', jitterOwner: 'temporal_output' },
  lighting: { environmentDiffuse: false, environmentSpecular: false, shadowMaps: true, contactShadows: true, aoBackend: 'shared_ssilvb', shadowFilter: 'pcf' },
  transport: { backend: 'ssilvb', scale: 0.5, missPolicy: 'zero_with_confidence', multiBounce: false, historyMaxFrames: 8, deepLayer: false, guardBandPixels: 0 },
  reflection: { enabled: true, scale: 0.5, source: 'current_reflection_source_hdr', historyMaxFrames: 4, fallback: 'none' },
  fog: { mode: 'froxel', tilePixels: 12, depthSlices: 48, historyMaxFrames: 4, maxDistanceMeters: 40, transmittance: 'scalar', scatterOpticalDepth: true },
  fsss: { variant: 'normalized_multiscale_a', enabled: false, scale: 0.25, mipLevels: 5, strength: 0.5, spreadScreenFraction: 0.02, opticalDepthPower: 1, historyMaxFrames: 0, transparentSources: false },
  post: { taa: false, bloom: false, motionBlur: false, depthOfField: false, autoExposure: false, exposureEV: 0, outputTransformCount: 1 },
  benchmark: { tickRateHz: 60, seed: 36449, warmupFrames: 120, historyPreRollFrames: 120, measureStartFrame: 120, captureFrames: 600, repeats: 3, ordering: 'ABBA', captureImagesDuringTiming: false, historyStart: 'cold' },
};
function buildConfig(ov) {
  const c = JSON.parse(JSON.stringify(BASE));
  for (const [k, v] of Object.entries(ov)) {
    if (v && typeof v === 'object' && !Array.isArray(v)) c[k] = { ...c[k], ...v };
    else c[k] = v;
  }
  return c;
}

async function analyseFile(file) {
  const { data, info } = await sharp(file).raw().toBuffer({ resolveWithObject: true });
  const ch = info.channels;
  let sum = 0, sumSq = 0, count = 0;
  for (let i = 0; i < data.length; i += ch) {
    const l = (data[i] + data[i + 1] + data[i + 2]) / 3;
    sum += l; sumSq += l * l; count += 1;
  }
  const mean = sum / count;
  return { width: info.width, height: info.height, mean: round(mean, 2), stddev: round(Math.sqrt(Math.max(0, sumSq / count - mean * mean)), 2) };
}
async function diffStats(fileA, fileB) {
  const [a, b] = await Promise.all([
    sharp(fileA).raw().toBuffer({ resolveWithObject: true }),
    sharp(fileB).raw().toBuffer({ resolveWithObject: true }),
  ]);
  if (a.info.width !== b.info.width || a.info.height !== b.info.height || a.info.channels !== b.info.channels) {
    return { comparable: false, sizes: [`${a.info.width}x${a.info.height}x${a.info.channels}`, `${b.info.width}x${b.info.height}x${b.info.channels}`], meanAbsDiff: 0, changedFraction: 0, strongFraction: 0 };
  }
  const ch = a.info.channels, pixels = a.info.width * a.info.height;
  let sum = 0, changed = 0, strong = 0;
  for (let i = 0; i < pixels; i += 1) {
    const p = i * ch;
    const d = Math.abs(((a.data[p] + a.data[p + 1] + a.data[p + 2]) - (b.data[p] + b.data[p + 1] + b.data[p + 2])) / 3);
    sum += d;
    if (d > 6) changed += 1;
    if (d > 20) strong += 1;
  }
  return { comparable: true, meanAbsDiff: round(sum / pixels, 3), changedFraction: round(changed / pixels, 5), strongFraction: round(strong / pixels, 5) };
}
async function capShot(page, name) {
  const dataUrl = await page.evaluate(() => window.__P2_RUNTIME.captureImage());
  const buf = Buffer.from(String(dataUrl).split(',')[1], 'base64');
  const file = path.join(CAPTURES, `_review-ab-reconcile-${name}.png`);
  await writeFile(file, buf);
  return file;
}
async function elemShot(page, name) {
  const file = path.join(CAPTURES, `_review-ab-reconcile-${name}.png`);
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

const result = { checkedAtUTC: new Date().toISOString(), viewport: '960x540', note: 'independent verification; captureImage() = renderer.domElement.toDataURL (pure canvas pixels)' };
const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: FLAGS });
try {
  await mkdir(CAPTURES, { recursive: true });
  const page = await browser.newPage({ viewport: { width: 960, height: 540 }, deviceScaleFactor: 1 });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().phase === 'ready', undefined, { timeout: 180_000 });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().frameIndex >= 20, undefined, { timeout: 120_000 });

  // ---- E5: input-mode baseline (replay confound check) -------------------
  result.inputMode = await page.evaluate(() => ({
    statusInputMode: window.__P2_RUNTIME.status().inputMode,
    configInputMode: window.__P2_RUNTIME.getConfig().inputMode,
    harnessCalledSetInputMode: false, // this script never calls setInputMode
  }));

  await page.evaluate((c) => window.__P2_RUNTIME.setConfig(c), buildConfig({}));
  await page.evaluate(() => { window.__P2_RUNTIME.setAntialiasing('off'); window.__P2_RUNTIME.setDebugSignal(null); });
  await page.evaluate(async () => { await window.__P2_RUNTIME.setEnvironmentPreset('studio_small_09_1k'); });
  await page.waitForTimeout(1000);

  // ---- E1: noise floor, element screenshot vs captureImage ----------------
  const e1 = await elemShot(page, 'noise-elem-1');
  await page.waitForTimeout(SETTLE);
  const e2 = await elemShot(page, 'noise-elem-2');
  const c1 = await capShot(page, 'noise-cap-1');
  await page.waitForTimeout(SETTLE);
  const c2 = await capShot(page, 'noise-cap-2');
  result.E1_noise = {
    elementScreenshot: await diffStats(e1, e2),
    captureImage: await diffStats(c1, c2),
    elementAnalyse: await analyseFile(e1),
    captureImageAnalyse: await analyseFile(c1),
    captureImageValid: (await analyseFile(c1)).stddev > 5,
  };
  console.log('[reconcile] E1 element noise:', JSON.stringify(result.E1_noise.elementScreenshot));
  console.log('[reconcile] E1 captureImage noise:', JSON.stringify(result.E1_noise.captureImage), 'valid=', result.E1_noise.captureImageValid, 'analyse=', JSON.stringify(result.E1_noise.captureImageAnalyse));

  // ---- E2: shadowFilter hard / pcf / pcss ---------------------------------
  const sfFiles = {};
  const sfStats = {};
  for (const label of ['hard', 'pcf', 'pcss']) {
    await page.evaluate((c) => window.__P2_RUNTIME.setConfig(c), buildConfig({ lighting: { shadowMaps: true, shadowFilter: label } }));
    await page.waitForTimeout(SETTLE);
    sfFiles[label] = await capShot(page, `sf-${label}`);
    sfStats[label] = await readStats(page, ['ShadowDepth', 'FinalHDR']);
  }
  result.E2_shadowFilter = {
    hard_vs_pcf: await diffStats(sfFiles.hard, sfFiles.pcf),
    hard_vs_pcss: await diffStats(sfFiles.hard, sfFiles.pcss),
    pcf_vs_pcss: await diffStats(sfFiles.pcf, sfFiles.pcss),
    signalMeans: Object.fromEntries(Object.entries(sfStats).map(([k, v]) => [k, { ShadowDepth: v.ShadowDepth?.mean, FinalHDR: v.FinalHDR?.mean }])),
  };
  console.log('[reconcile] E2 shadowFilter:', JSON.stringify(result.E2_shadowFilter));

  // ---- E3: environmentSpecular x reflection.fallback 2x2 -----------------
  const combos = [
    { label: 'A_off_none', ov: { lighting: { environmentSpecular: false }, reflection: { enabled: true, fallback: 'none' } } },
    { label: 'B_on_none', ov: { lighting: { environmentSpecular: true }, reflection: { enabled: true, fallback: 'none' } } },
    { label: 'C_off_env', ov: { lighting: { environmentSpecular: false }, reflection: { enabled: true, fallback: 'environment' } } },
    { label: 'D_on_env', ov: { lighting: { environmentSpecular: true }, reflection: { enabled: true, fallback: 'environment' } } },
    { label: 'E_on_probe', ov: { lighting: { environmentSpecular: true }, reflection: { enabled: true, fallback: 'probe' } } },
  ];
  const comboFiles = {}, comboStats = {};
  for (const c of combos) {
    await page.evaluate((cfg) => window.__P2_RUNTIME.setConfig(cfg), buildConfig(c.ov));
    await page.waitForTimeout(SETTLE);
    comboFiles[c.label] = await capShot(page, `cpl-${c.label}`);
    comboStats[c.label] = await readStats(page, ['ClearOpaqueHDR', 'IndirectSpecularRadiance', 'FinalHDR']);
  }
  const pairDiff = (a, b) => diffStats(comboFiles[a], comboFiles[b]);
  result.E3_coupling = {
    A_vs_B_singleEnvSpec: await pairDiff('A_off_none', 'B_on_none'),
    A_vs_C_singleFallback: await pairDiff('A_off_none', 'C_off_env'),
    A_vs_D_bothOn: await pairDiff('A_off_none', 'D_on_env'),
    D_vs_E_envVsProbe: await pairDiff('D_on_env', 'E_on_probe'),
    signalMeans: Object.fromEntries(Object.entries(comboStats).map(([k, v]) => [k, {
      ClearOpaqueHDR: v.ClearOpaqueHDR?.mean, ClearOpaqueHDRMax: v.ClearOpaqueHDR?.max,
      IndirectSpecularRadiance: v.IndirectSpecularRadiance?.mean, FinalHDR: v.FinalHDR?.mean,
    }])),
  };
  console.log('[reconcile] E3 coupling A_vs_D:', JSON.stringify(result.E3_coupling.A_vs_D_bothOn));
  console.log('[reconcile] E3 D_vs_E (env vs probe):', JSON.stringify(result.E3_coupling.D_vs_E_envVsProbe));

  // ---- E4: paused + stepFrame transient (settle DR vs IDI) ---------------
  await page.evaluate((c) => window.__P2_RUNTIME.setConfig(c), buildConfig({})); // reset to BASE, scale 0.5
  await page.waitForTimeout(SETTLE);
  await page.evaluate(() => window.__P2_RUNTIME.setPaused(true));
  await page.waitForTimeout(300);
  const step = async () => { await page.evaluate(() => window.__P2_RUNTIME.stepFrame()); await page.waitForTimeout(260); };
  const readPair = () => readStats(page, ['DirectionalRadiance', 'IndirectDiffuseIrradiance', 'GIHistory']);
  const transient = [];
  const pushSample = async (phase, i) => {
    await step();
    const s = await readPair();
    const dr = s.DirectionalRadiance?.mean?.slice(0, 3) || [0, 0, 0];
    const idi = s.IndirectDiffuseIrradiance?.mean?.slice(0, 3) || [0, 0, 0];
    const gh = s.GIHistory?.mean?.slice(0, 3) || [0, 0, 0];
    const l1 = round(dr.reduce((a, v, k) => a + Math.abs(v - idi[k]), 0));
    transient.push({ phase, i, dr, idi, gh, l1 });
  };
  for (let i = 0; i < 3; i += 1) await pushSample('steady', i);
  await page.evaluate(() => {
    const a = window.__P2_RUNTIME, c = a.getConfig();
    a.setConfig({ ...c, transport: { ...c.transport, scale: 1.0 } });
  });
  for (let i = 0; i < 8; i += 1) await pushSample('scale_1.0', i);
  await page.evaluate(() => {
    const a = window.__P2_RUNTIME, c = a.getConfig();
    a.setConfig({ ...c, transport: { ...c.transport, backend: 'none' } });
  });
  for (let i = 0; i < 6; i += 1) await pushSample('backend_none', i);
  await page.evaluate(() => {
    const a = window.__P2_RUNTIME, c = a.getConfig();
    a.setConfig({ ...c, transport: { ...c.transport, backend: 'ssilvb', scale: 0.5 } });
    a.setPaused(false);
  });
  const maxL1 = Math.max(...transient.map((s) => s.l1));
  const diverged = maxL1 > 0.01;
  result.E4_transient = {
    samples: transient, maxL1, divergedDuringStep: diverged,
    interpretation: diverged
      ? 'DR and IDI diverge transiently after a step change -> two INDEPENDENT RTs; steady-state equality is P07b temporal convergence, NOT RT reuse / wrong-signal'
      : 'no transient divergence observed -> steady equality could be shared/aliased content; wrong-signal classification stands',
  };
  console.log('[reconcile] E4 transient maxL1=', maxL1, 'diverged=', diverged);
  console.log('[reconcile] E4 L1 series=', transient.map((s) => s.l1).join(','));

  result.errors = errors;
} catch (e) {
  result.probeError = String(e.stack ?? e.message);
  console.log('[reconcile] ERROR', e.message);
} finally {
  await browser.close();
}

await mkdir(OUT, { recursive: true });
await writeFile(path.join(OUT, 'ab-reconcile.json'), JSON.stringify(result, null, 2), 'utf8');
console.log('[reconcile] DONE');
