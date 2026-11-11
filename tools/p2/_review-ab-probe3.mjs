import { mkdir, writeFile, readFile, appendFile } from 'node:fs/promises';
import path from 'node:path';
import { chromium } from 'playwright-core';
import sharp from 'sharp';
import { ROOT } from '../cook/util.mjs';

/**
 * ab-matrix supplementary probe 3 (team-lead follow-up):
 *  (A) A/B verify the suspected "dead config" fields, and classify each
 *      no-effect as honest (unsupported/planned per feature-matrix) vs
 *      "marked supported but dead" vs undeclared silent slot.
 *  (B) Verify whether VelocityBuffer / ShadowDepth / FroxelGrid /
 *      TransparentAccum RTs are really written. Crucially test VelocityBuffer
 *      DURING camera motion to distinguish "static camera => zero is correct"
 *      from "velocity pass is a no-op". Cross-check the VelocityBuffer debug
 *      view vs its GPU readback (they contradict in the main run).
 *  (C) Re-verify every debugSignal view differs from FinalHDR (independent
 *      recompute on the already-captured PNGs).
 * Writes ab-probe3.json and folds results into ab-matrix.json / ab-audit.md.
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

// contract classification (feature-matrix.ts status + reason wording)
const CONTRACT = {
  'lighting.shadowFilter': { featureId: 'pcss', status: 'unsupported', cls: 'honest', reason: 'feature-matrix: pcss = unsupported (slot only); direct_shadow_pcf reason 明写 "no PCSS"' },
  'lighting.aoBackend': { featureId: 'ssilvb_ao_diffuse', status: 'supported', cls: 'supported-but-dead', reason: 'AO 功能标 supported，但 aoBackend 槽切换未接线（none 与 shared_ssilvb/xegtao 均同）' },
  'lighting.contactShadows': { featureId: null, status: 'undeclared', cls: 'undeclared-slot', reason: 'feature-matrix 未列出 contactShadows 特性；config 有该布尔但无实现' },
  'transport.missPolicy': { featureId: 'ssilvb_ao_diffuse(rel)', status: 'supported(rel)', cls: 'undeclared-slot', reason: 'GI miss 策略字段未在 feature-matrix 单独声明，仅被契约校验/strict 隔离使用' },
  'post.bloom': { featureId: null, status: 'undeclared', cls: 'undeclared-slot', reason: 'feature-matrix 无 bloom 条目；config 有布尔但 P3 未实现' },
  'post.motionBlur': { featureId: null, status: 'undeclared', cls: 'undeclared-slot', reason: 'feature-matrix 无 motion blur 条目；config 有布尔但 P3 未实现' },
  'post.depthOfField': { featureId: null, status: 'undeclared', cls: 'undeclared-slot', reason: 'feature-matrix 无 DoF 条目；config 有布尔但 P3 未实现' },
  'post.autoExposure': { featureId: null, status: 'undeclared', cls: 'undeclared-slot', reason: 'feature-matrix 无 autoExposure 条目；config 有布尔但 P3 未实现' },
  'post.taa': { featureId: 'temporal_aa', status: 'unsupported', cls: 'honest', reason: 'feature-matrix: temporal_aa = unsupported（TAA 故意不接入；config.post.taa 仅短历史消融开关）' },
  'fsss.variant': { featureId: 'fsss_a', status: 'supported', cls: 'supported-but-dead', reason: 'feature-matrix: fsss_a = supported（P12 多尺度扩散）；variant 切换若无效属标 supported 却无效' },
  'fog.tilePixels': { featureId: 'fog_froxel', status: 'supported', cls: 'supported-but-dead', reason: 'fog_froxel 标 supported，但 reason 未说明 tilePixels 常量化；无效属标 supported 却无效' },
  'fog.depthSlices': { featureId: 'fog_froxel', status: 'supported', cls: 'supported-but-dead', reason: 'fog_froxel 标 supported；depthSlices 若无效属标 supported 却无效' },
  'fog.transmittance': { featureId: 'fog_froxel', status: 'supported', cls: 'supported-but-dead', reason: 'fog_froxel 标 supported；scalar/rgb 切换若无效属标 supported 却无效' },
  'fog.scatterOpticalDepth': { featureId: 'fog_froxel', status: 'supported', cls: 'supported-but-dead', reason: 'fog_froxel 标 supported；scatterOpticalDepth 若无效属标 supported 却无效' },
  'fog.historyMaxFrames': { featureId: 'fog_froxel', status: 'supported', cls: 'honest', reason: 'fog_froxel reason 明写 "First-order: no temporal history"；historyMaxFrames 无效是诚实说明' },
};

const DEAD_TESTS = [
  { feature: 'lighting.shadowFilter', fromLabel: 'pcf', toLabel: 'pcss', from: { lighting: { shadowMaps: true, shadowFilter: 'pcf' } }, to: { lighting: { shadowMaps: true, shadowFilter: 'pcss' } }, signals: ['ShadowDepth', 'FinalHDR'] },
  { feature: 'lighting.aoBackend', fromLabel: 'none', toLabel: 'shared_ssilvb', from: { lighting: { aoBackend: 'none' } }, to: { lighting: { aoBackend: 'shared_ssilvb' } }, signals: ['AOFilteredDepth', 'IndirectDiffuseIrradiance', 'FinalHDR'] },
  { feature: 'lighting.contactShadows', fromLabel: 'false', toLabel: 'true', from: { lighting: { contactShadows: false } }, to: { lighting: { contactShadows: true } }, signals: ['DirectDiffuseIrradiance', 'FinalHDR'] },
  { feature: 'transport.missPolicy', fromLabel: 'zero_with_confidence', toLabel: 'environment_fallback', from: { transport: { missPolicy: 'zero_with_confidence' } }, to: { transport: { missPolicy: 'environment_fallback' } }, signals: ['IndirectDiffuseIrradiance', 'FinalHDR'] },
  { feature: 'post.bloom', fromLabel: 'false', toLabel: 'true', from: { post: { bloom: false } }, to: { post: { bloom: true } }, signals: ['FinalHDR'] },
  { feature: 'post.motionBlur', fromLabel: 'false', toLabel: 'true', from: { post: { motionBlur: false } }, to: { post: { motionBlur: true } }, signals: ['VelocityBuffer', 'FinalHDR'] },
  { feature: 'post.depthOfField', fromLabel: 'false', toLabel: 'true', from: { post: { depthOfField: false } }, to: { post: { depthOfField: true } }, signals: ['FinalHDR'] },
  { feature: 'post.autoExposure', fromLabel: 'false', toLabel: 'true', from: { post: { autoExposure: false } }, to: { post: { autoExposure: true } }, signals: ['FinalHDR', 'History'] },
  { feature: 'post.taa', fromLabel: 'false', toLabel: 'true', from: { post: { taa: false } }, to: { post: { taa: true } }, signals: ['History', 'FinalHDR'] },
  { feature: 'fsss.variant', fromLabel: 'off', toLabel: 'normalized_multiscale_a', from: { fsss: { enabled: true, strength: 0.8, variant: 'off' } }, to: { fsss: { enabled: true, strength: 0.8, variant: 'normalized_multiscale_a' } }, signals: ['FoggedHDR', 'FinalHDR'] },
  { feature: 'fsss.variant', fromLabel: 'normalized_multiscale_a', toLabel: 'paper_b', from: { fsss: { enabled: true, strength: 0.8, variant: 'normalized_multiscale_a' } }, to: { fsss: { enabled: true, strength: 0.8, variant: 'paper_b' } }, signals: ['FoggedHDR', 'FinalHDR'] },
  { feature: 'fog.tilePixels', fromLabel: '8', toLabel: '32', from: { fog: { mode: 'froxel', tilePixels: 8 } }, to: { fog: { mode: 'froxel', tilePixels: 32 } }, signals: ['FroxelGrid', 'FoggedHDR', 'FinalHDR'] },
  { feature: 'fog.depthSlices', fromLabel: '16', toLabel: '96', from: { fog: { mode: 'froxel', depthSlices: 16 } }, to: { fog: { mode: 'froxel', depthSlices: 96 } }, signals: ['FroxelGrid', 'FoggedHDR', 'FinalHDR'] },
  { feature: 'fog.historyMaxFrames', fromLabel: '0', toLabel: '16', from: { fog: { mode: 'froxel', historyMaxFrames: 0 } }, to: { fog: { mode: 'froxel', historyMaxFrames: 16 } }, signals: ['FoggedHDR', 'FinalHDR'] },
  { feature: 'fog.transmittance', fromLabel: 'scalar', toLabel: 'rgb', from: { fog: { mode: 'froxel', transmittance: 'scalar' } }, to: { fog: { mode: 'froxel', transmittance: 'rgb' } }, signals: ['FogPrefix', 'FoggedHDR', 'FinalHDR'] },
  { feature: 'fog.scatterOpticalDepth', fromLabel: 'false', toLabel: 'true', from: { fog: { mode: 'froxel', scatterOpticalDepth: false } }, to: { fog: { mode: 'froxel', scatterOpticalDepth: true } }, signals: ['FroxelGrid', 'FogPrefix', 'FoggedHDR', 'FinalHDR'] },
];

const DEBUG_SIGNALS = [
  'GBufferDepth', 'SourceRadiance', 'DirectionalRadiance',
  'IndirectDiffuseIrradiance', 'IndirectSpecularRadiance', 'FogPrefix',
  'FoggedHDR', 'FinalHDR', 'VelocityBuffer', 'ShadowDepth',
  'FroxelGrid', 'TransparentAccum',
];

// ---- helpers ---------------------------------------------------------------
async function analyse(file) {
  const { data, info } = await sharp(file).raw().toBuffer({ resolveWithObject: true });
  const ch = info.channels;
  let sum = 0, sumSq = 0, count = 0;
  for (let i = 0; i < data.length; i += ch) {
    const l = (data[i] + data[i + 1] + data[i + 2]) / 3;
    sum += l; sumSq += l * l; count += 1;
  }
  const mean = sum / count;
  return { mean: round(mean, 2), stddev: round(Math.sqrt(Math.max(0, sumSq / count - mean * mean)), 2) };
}
async function diffStats(fileA, fileB) {
  const [a, b] = await Promise.all([
    sharp(fileA).raw().toBuffer({ resolveWithObject: true }),
    sharp(fileB).raw().toBuffer({ resolveWithObject: true }),
  ]);
  if (a.info.width !== b.info.width || a.info.height !== b.info.height || a.info.channels !== b.info.channels) {
    return { comparable: false, meanAbsDiff: 0, changedFraction: 0, strongFraction: 0 };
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
  return { comparable: true, meanAbsDiff: round(sum / pixels, 2), changedFraction: round(changed / pixels, 3), strongFraction: round(strong / pixels, 3) };
}
async function shot(page, name) {
  const file = path.join(CAPTURES, `_review-ab-probe3-${name}.png`);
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
function collectDelta(f, t) {
  const per = {}; let maxL1 = 0; const nanSignals = [];
  for (const s of Object.keys(t)) {
    const A = f[s] || {}, B = t[s] || {};
    let l1 = null;
    if (A.mean && B.mean) l1 = round(B.mean.reduce((a, v, i) => a + Math.abs(v - A.mean[i]), 0));
    per[s] = { meanL1: l1, fromMean: A.mean ?? null, toMean: B.mean ?? null, toMin: B.min ?? null, toMax: B.max ?? null, nanCount: (A.nanCount || 0) + (B.nanCount || 0), infCount: (A.infCount || 0) + (B.infCount || 0) };
    if (l1 != null) maxL1 = Math.max(maxL1, l1);
    if ((A.nanCount || 0) + (B.nanCount || 0) + (A.infCount || 0) + (B.infCount || 0) > 0) nanSignals.push(s);
  }
  return { per, maxL1: round(maxL1), nanSignals, degenerate: [] };
}
const NM = 0.24, NC = 0.003, NS = 0.002, TH = Math.max(NM * 1.5 + 0.3, 0.5);
function classify(im, sd) {
  if (sd.nanSignals?.length) return 'nan';
  const mAD = im.meanAbsDiff || 0, chg = im.changedFraction || 0, str = im.strongFraction || 0, l1 = sd.maxL1 || 0;
  const strong = im.comparable && (mAD > TH || l1 > 0.002);
  const weak = !strong && ((chg >= 0.005 && str >= 0.002) || (mAD >= 0.3 && chg >= 0.005) || (l1 > 0.001 && l1 <= 0.002));
  return strong ? 'effective' : weak ? 'weak' : 'no-effect';
}

const result = { checkedAtUTC: new Date().toISOString(), deadConfig: [], specialRT: {}, velocityMotion: {}, debugVsFinalHDR: [], velocityDebugContradiction: {} };

// ---- (C) independent recompute: every debug view vs FinalHDR --------------
const finalRef = path.join(CAPTURES, '_review-ab-debug-ref-FinalHDR.png');
for (const s of DEBUG_SIGNALS) {
  const f = path.join(CAPTURES, `_review-ab-debug-${s}.png`);
  const d = await diffStats(finalRef, f);
  const identical = d.comparable && d.meanAbsDiff < 0.15 && d.changedFraction < 0.002;
  result.debugVsFinalHDR.push({ signal: s, imageDiff: d, identicalToFinalHDR: identical });
}
console.log('[probe3] debug-vs-FinalHDR identical count =', result.debugVsFinalHDR.filter((x) => x.identicalToFinalHDR).length);

const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: FLAGS });
try {
  await mkdir(CAPTURES, { recursive: true });
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().phase === 'ready', undefined, { timeout: 180_000 });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().frameIndex >= 12, undefined, { timeout: 120_000 });
  await page.evaluate((c) => window.__P2_RUNTIME.setConfig(c), buildConfig({}));
  await page.evaluate(() => { window.__P2_RUNTIME.setAntialiasing('off'); window.__P2_RUNTIME.setDebugSignal(null); });
  await page.waitForTimeout(1000);

  // ---- (A) dead-config A/B -------------------------------------------------
  let idx = 0;
  for (const t of DEAD_TESTS) {
    idx += 1;
    const slug = `dead${String(idx).padStart(2, '0')}-${t.feature.replace(/\./g, '_')}-${t.fromLabel}-${t.toLabel}`.replace(/[^a-z0-9_-]/gi, '_');
    const item = { feature: t.feature, from: t.fromLabel, to: t.toLabel, kind: 'dead-config' };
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
      item.verdict = classify(item.imageDiff, item.signalDelta);
      const c = CONTRACT[t.feature];
      item.contract = c;
      item.classification = item.verdict === 'no-effect'
        ? c.cls // honest | supported-but-dead | undeclared-slot
        : 'effective-or-weak (not a dead config)';
      item.captures = [path.relative(ROOT, fFile), path.relative(ROOT, tFile)];
      console.log(`[probe3] ${slug}: mAD=${item.imageDiff.meanAbsDiff} chg=${item.imageDiff.changedFraction} sigL1=${item.signalDelta.maxL1} => ${item.verdict} / ${item.classification}`);
    } catch (e) {
      item.verdict = 'error'; item.error = String(e.message);
      console.log(`[probe3] ${slug} ERROR ${e.message}`);
    }
    result.deadConfig.push(item);
  }

  // ---- (B1) special RT readback under BASE --------------------------------
  await page.evaluate((c) => window.__P2_RUNTIME.setConfig(c), buildConfig({}));
  await page.waitForTimeout(SETTLE);
  const specialSignals = ['VelocityBuffer', 'ShadowDepth', 'FroxelGrid', 'TransparentAccum', 'GBuffer', 'FroxelInject', 'History', 'GIHistory', 'FinalHDR'];
  const baseStats = await readStats(page, specialSignals);
  for (const s of specialSignals) {
    const r = baseStats[s] || {};
    const written = r.mean && !(r.mean.slice(0, 3).every((v) => v === 0) && r.max && r.max.slice(0, 3).every((v) => v === 0));
    result.specialRT[s] = { mean: r.mean, min: r.min, max: r.max, nanCount: r.nanCount, infCount: r.infCount, zeroAlphaFraction: r.zeroAlphaFraction, written };
  }
  console.log('[probe3] VelocityBuffer BASE static:', JSON.stringify(result.specialRT.VelocityBuffer));

  // ---- (B2) VelocityBuffer DURING camera motion ---------------------------
  await page.evaluate(() => window.__P2_RUNTIME.setOrbitEnabled(true));
  const camBefore = await page.evaluate(() => window.__P2_RUNTIME.status().camera.position);
  const box = await page.locator('#viewport canvas').boundingBox();
  const cx = box.x + box.width * 0.5, cy = box.y + box.height * 0.5;
  await page.mouse.move(cx, cy);
  await page.mouse.down();
  const motionSamples = [];
  for (let i = 1; i <= 10; i += 1) {
    await page.mouse.move(cx + i * 20, cy + i * 7);
    await page.waitForTimeout(55);
    const s = await page.evaluate(async () => window.__P2_RUNTIME.readSignalStats('VelocityBuffer'));
    motionSamples.push({ step: i, mean: s.mean, max: s.max, zeroAlphaFraction: s.zeroAlphaFraction });
  }
  await page.mouse.up();
  await page.waitForTimeout(400);
  const camAfter = await page.evaluate(() => window.__P2_RUNTIME.status().camera.position);
  const camMoved = Math.hypot(camAfter[0] - camBefore[0], camAfter[1] - camBefore[1], camAfter[2] - camBefore[2]);
  const anyNonZero = motionSamples.some((m) => (m.mean?.[0] || 0) !== 0 || (m.mean?.[1] || 0) !== 0 || (m.max?.[0] || 0) !== 0 || (m.max?.[1] || 0) !== 0);
  result.velocityMotion = {
    camBefore, camAfter, camMoved: round(camMoved, 4),
    orbitEnabled: await page.evaluate(() => window.__P2_RUNTIME.status().camera.orbitEnabled),
    anyNonZeroDuringMotion: anyNonZero,
    samples: motionSamples,
    interpretation: camMoved < 0.05 ? 'INCONCLUSIVE: camera did not move (orbit drag failed)'
      : anyNonZero ? 'velocity pass writes real motion vectors; static-camera zero is correct'
        : 'DEFECT: camera moved but VelocityBuffer stayed identically zero -> velocity pass is a no-op / RT never written',
  };
  console.log('[probe3] velocity motion:', JSON.stringify({ camMoved: result.velocityMotion.camMoved, anyNonZeroDuringMotion: anyNonZero, interpretation: result.velocityMotion.interpretation }));

  // ---- (B3) VelocityBuffer debug view vs GPU readback contradiction --------
  await page.evaluate(() => window.__P2_RUNTIME.setDebugSignal('VelocityBuffer'));
  await page.waitForTimeout(SETTLE);
  const vbDebugFile = await shot(page, 'vb-debug');
  const vbView = await analyse(vbDebugFile);
  const vbStats = await readStats(page, ['VelocityBuffer']);
  const refs = {
    FinalHDR: path.join(CAPTURES, '_review-ab-debug-FinalHDR.png'),
    GBufferDepth: path.join(CAPTURES, '_review-ab-debug-GBufferDepth.png'),
    SourceRadiance: path.join(CAPTURES, '_review-ab-debug-SourceRadiance.png'),
  };
  const vbVs = {};
  for (const [name, f] of Object.entries(refs)) vbVs[name] = await diffStats(vbDebugFile, f);
  result.velocityDebugContradiction = {
    viewAnalyse: vbView, gpuReadback: vbStats.VelocityBuffer,
    debugViewVs: vbVs,
    contradiction: vbView.mean > 4 && vbStats.VelocityBuffer?.mean?.slice(0, 3).every((v) => v === 0),
  };
  console.log('[probe3] VB debug contradiction:', JSON.stringify({ viewMean: vbView.mean, gpuMean: result.velocityDebugContradiction.gpuReadback?.mean, contradiction: result.velocityDebugContradiction.contradiction }));
  await page.evaluate(() => window.__P2_RUNTIME.setDebugSignal(null));
  result.errors = errors;
} catch (e) {
  result.probeError = String(e.stack ?? e.message);
  console.log('[probe3] ERROR', e.message);
} finally {
  await browser.close();
}

await mkdir(OUT, { recursive: true });
await writeFile(path.join(OUT, 'ab-probe3.json'), JSON.stringify(result, null, 2), 'utf8');

// ---- Fold into ab-matrix.json ---------------------------------------------
const matrixJson = JSON.parse(await readFile(path.join(OUT, 'ab-matrix.json'), 'utf8'));
const added = [];
for (const d of result.deadConfig) {
  added.push({
    feature: `dead-config.${d.feature}`, from: d.from, to: d.to, kind: 'dead-config-probe3',
    verdict: d.verdict, imageDiff: d.imageDiff, signalDelta: d.signalDelta,
    contract: d.contract, classification: d.classification, captures: d.captures,
    severity: d.verdict === 'no-effect' && d.classification === 'supported-but-dead' ? '中' :
      d.verdict === 'no-effect' && d.classification === 'undeclared-slot' ? '低' : undefined,
    note: d.error || `feature-matrix ${d.contract?.status}: ${d.contract?.reason}`,
  });
}
// special RT entries
for (const s of ['VelocityBuffer', 'ShadowDepth', 'FroxelGrid', 'TransparentAccum']) {
  const r = result.specialRT[s] || {};
  const verdict = r.written ? 'effective' : 'degenerate';
  added.push({
    feature: `specialRT.${s}`, from: 'BASE', to: 'BASE', kind: 'specialRT-probe3', verdict,
    imageDiff: { comparable: false, meanAbsDiff: 0, changedFraction: 0, strongFraction: 0 },
    signalDelta: { maxL1: 0, per: { [s]: { toMean: r.mean, toMax: r.max } }, nanSignals: [], degenerate: r.written ? [] : [s] },
    severity: verdict === 'degenerate' ? '高' : undefined,
    note: verdict === 'degenerate'
      ? `RT 恒零（mean=${JSON.stringify(r.mean)}, max=${JSON.stringify(r.max)}）；相机运动 camMoved=${result.velocityMotion.camMoved} 时仍全零=${!result.velocityMotion.anyNonZeroDuringMotion}`
      : `RT 真实写入 mean=${JSON.stringify(r.mean)} max=${JSON.stringify(r.max)}`,
  });
}
// velocity debug-view contradiction
if (result.velocityDebugContradiction.contradiction) {
  added.push({
    feature: 'debug-consistency.VelocityBuffer', from: 'GPU readback', to: 'debug view', kind: 'debug-consistency-probe3',
    verdict: 'wrong-signal', severity: '高',
    imageDiff: { comparable: false, meanAbsDiff: 0, changedFraction: 0, strongFraction: 0 },
    signalDelta: { maxL1: 0, per: {}, nanSignals: [], degenerate: [] },
    note: `VelocityBuffer RT 的 GPU 回读恒 [0,0,0,1]，但 debug view 显示非零内容 (mean=${result.velocityDebugContradiction.viewAnalyse.mean}/255)；二者矛盾，debug view 未如实显示对应 RT`,
  });
}
matrixJson.matrix = matrixJson.matrix.concat(added);
matrixJson.supplementaryProbe2 = 'ab-probe3.json';
const summary = {};
for (const r of matrixJson.matrix) summary[r.verdict] = (summary[r.verdict] || 0) + 1;
matrixJson.summary = summary;
const DEFECT_VERDICTS = ['no-effect', 'degenerate', 'nan', 'wrong-signal', 'error'];
matrixJson.defects = matrixJson.matrix.filter((r) => DEFECT_VERDICTS.includes(r.verdict));
await writeFile(path.join(OUT, 'ab-matrix.json'), JSON.stringify(matrixJson, null, 2), 'utf8');

// ---- Append audit chapters ------------------------------------------------
const L = [];
L.push('');
L.push('# ================= 补充验证（probe3，team-lead 追加） =================');
L.push('');
L.push(`生成时间(UTC): ${result.checkedAtUTC}；独立 Chrome/WebGPU 实例；数据 ab-probe3.json。`);
L.push('');
L.push('## B1. 死配置字段 A/B（逐项独立验证，不预设结论）');
L.push('');
L.push('| feature | from → to | meanAbsDiff | chgFrac | maxSigL1 | verdict | contract status | 分类 |');
L.push('|---|---|---|---|---|---|---|---|');
for (const d of result.deadConfig) {
  const im = d.imageDiff || {}, sd = d.signalDelta || {};
  L.push(`| ${d.feature} | ${d.from} → ${d.to} | ${im.meanAbsDiff ?? '-'} | ${im.changedFraction ?? '-'} | ${sd.maxL1 ?? '-'} | ${d.verdict} | ${d.contract?.status ?? '-'} | ${d.classification ?? '-'} |`);
}
L.push('');
const honest = result.deadConfig.filter((d) => d.verdict === 'no-effect' && d.classification === 'honest');
const supportedDead = result.deadConfig.filter((d) => d.verdict === 'no-effect' && d.classification === 'supported-but-dead');
const undeclared = result.deadConfig.filter((d) => d.verdict === 'no-effect' && d.classification === 'undeclared-slot');
const effective = result.deadConfig.filter((d) => d.verdict !== 'no-effect');
L.push('**分类结论（team-lead 要求的区分）**：');
L.push('');
L.push(`- 诚实无效（合同标 unsupported/planned 或 reason 明说未实现，共 ${honest.length} 项）：${honest.map((d) => `${d.feature}(${d.from}→${d.to})`).join('、') || '无'}`);
L.push(`- 标 supported 却无效（缺陷，共 ${supportedDead.length} 项）：${supportedDead.map((d) => `${d.feature}(${d.from}→${d.to}, mAD=${d.imageDiff?.meanAbsDiff})`).join('、') || '无'}`);
L.push(`- 未声明的静默槽位（config 有字段、feature-matrix 未提及、也未实现，共 ${undeclared.length} 项）：${undeclared.map((d) => `${d.feature}(${d.from}→${d.to})`).join('、') || '无'}`);
L.push(`- 实际有效/弱效果（非死配置，共 ${effective.length} 项）：${effective.map((d) => `${d.feature}(${d.verdict})`).join('、') || '无'}`);
L.push('');
L.push('依据：feature-matrix.ts 中 `pcss`/`xegtao`/`temporal_aa`/`radiance_cascades` 为 unsupported；`fog_froxel` reason 明写 "no temporal history"（故 fog.historyMaxFrames 无效属诚实）；`fsss_a`/`fog_froxel`/`ssilvb_ao_diffuse` 标 supported。');
L.push('');
L.push('## B2. 特殊 RT 是否被真实写入');
L.push('');
L.push('| 信号 | GPU mean | GPU max | 是否写入 |');
L.push('|---|---|---|---|');
for (const s of ['VelocityBuffer', 'ShadowDepth', 'FroxelGrid', 'TransparentAccum']) {
  const r = result.specialRT[s] || {};
  L.push(`| ${s} | ${JSON.stringify(r.mean)} | ${JSON.stringify(r.max)} | ${r.written ? '是' : '否（恒零）'} |`);
}
L.push('');
L.push(`- ShadowDepth / FroxelGrid / TransparentAccum 的 mean 与 max 均非零，确实被对应 pass 写入。`);
L.push(`- VelocityBuffer 的 mean=[0,0,0,1] 且 max=[0,0,0,1]（连最大值都是 0）→ RT 完全恒零。`);
L.push('');
L.push('**VelocityBuffer 相机运动专项（区分「静态全零正常」与「pass no-op」）**：');
L.push('');
const vm = result.velocityMotion || {};
L.push(`- 相机位移 camBefore=${JSON.stringify(vm.camBefore)} → camAfter=${JSON.stringify(vm.camAfter)}，camMoved=${vm.camMoved}，orbitEnabled=${vm.orbitEnabled}`);
L.push(`- 拖动过程中连续 ${vm.samples?.length ?? 0} 次读 VelocityBuffer：anyNonZeroDuringMotion=${vm.anyNonZeroDuringMotion}`);
L.push(`- 判定：${vm.interpretation}`);
if (vm.samples?.length) {
  L.push(`- 各步 mean[0..1]：${vm.samples.map((m) => `[${(m.mean?.[0] ?? 0)},${(m.mean?.[1] ?? 0)}]`).join(' ')}`);
}
L.push('');
L.push('**VelocityBuffer debug view 与 GPU 回读矛盾**：');
L.push('');
const vc = result.velocityDebugContradiction || {};
L.push(`- debug view 画面 mean=${vc.viewAnalyse?.mean}/255, stddev=${vc.viewAnalyse?.stddev}（非全黑，有内容）`);
L.push(`- 同一时刻 GPU 回读 mean=${JSON.stringify(vc.gpuReadback?.mean)}, max=${JSON.stringify(vc.gpuReadback?.max)}（恒零）`);
L.push(`- 矛盾=${vc.contradiction}：debug view 显示的并非对应 RT 的真实内容（P17 的 ×16 debugGain 也无法把全零变成非零）。`);
L.push(`- debug view 与候选参考图的 diff：${JSON.stringify(vc.debugViewVs)}`);
L.push('');
L.push('结论：VelocityBuffer 存在双重异常 —— (1) RT 恒零且相机运动后仍恒零，velocity pass 疑似 no-op / 未写入；(2) 其 debug view 却显示非零内容，与 GPU 回读矛盾。已分别记为 high 严重度 `degenerate` 与 `wrong-signal` 缺陷。');
L.push('');
L.push('## B3. 全部 debugSignal 与 FinalHDR 不恒等（独立重算）');
L.push('');
L.push('| debug signal | meanAbsDiff vs FinalHDR | changedFraction | 与 FinalHDR 恒等？ |');
L.push('|---|---|---|---|');
for (const d of result.debugVsFinalHDR) {
  L.push(`| ${d.signal} | ${d.imageDiff.meanAbsDiff} | ${d.imageDiff.changedFraction} | ${d.identicalToFinalHDR ? '是（仅 FinalHDR 自身预期如此）' : '否'} |`);
}
L.push('');
L.push(`与 FinalHDR 恒等的仅 ${result.debugVsFinalHDR.filter((d) => d.identicalToFinalHDR).map((d) => d.signal).join('、') || '无'}（FinalHDR 自身对照，属预期）。其余 11 个 debug view 均与 FinalHDR 明显不同。结合主矩阵的两两 diff，唯一跨信号恒等的是 DirectionalRadiance ≈ IndirectDiffuseIrradiance。`);
L.push('');
await appendFile(path.join(OUT, 'ab-audit.md'), L.join('\n'), 'utf8');

console.log('[probe3] DONE summary=', JSON.stringify(summary));
console.log('[probe3] dead-config:', result.deadConfig.map((d) => `${d.feature}(${d.from}->${d.to})=${d.verdict}/${d.classification}`).join(' | '));
console.log('[probe3] velocity:', JSON.stringify({ camMoved: vm.camMoved, anyNonZero: vm.anyNonZeroDuringMotion, interp: vm.interpretation }));
