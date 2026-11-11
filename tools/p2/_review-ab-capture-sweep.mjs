import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { chromium } from 'playwright-core';
import sharp from 'sharp';
import { ROOT } from '../cook/util.mjs';

/**
 * ab-matrix captureImage() sweep. element screenshot noise (HUD overlay,
 * E1) can fabricate "weak" changedFraction values. Re-run the no-effect /
 * weak / effective groups with captureImage() (pure canvas, bit-exact on a
 * static config) to see which verdicts survive. Emits ab-capture-sweep.json.
 */
const URL = process.env.P2_URL ?? 'http://127.0.0.1:5189/';
const CHROME = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const FLAGS = ['--enable-unsafe-webgpu', '--no-sandbox'];
const OUT = path.join(ROOT, 'reports', 'p2', 'reviews');
const CAPTURES = path.join(ROOT, 'reports', 'p2', 'captures');
const SETTLE = 660;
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
  return { comparable: true, meanAbsDiff: round(sum / pixels, 4), changedFraction: round(changed / pixels, 5), strongFraction: round(strong / pixels, 5) };
}
async function capShot(page, name) {
  const dataUrl = await page.evaluate(() => window.__P2_RUNTIME.captureImage());
  const buf = Buffer.from(String(dataUrl).split(',')[1], 'base64');
  const file = path.join(CAPTURES, `_review-ab-sweep-${name}.png`);
  await writeFile(file, buf);
  return file;
}

// group: expected verdict from the element-screenshot matrix
const TESTS = [
  // no-effect group (expected bit-exact 0 under captureImage)
  { g: 'no-effect', feature: 'lighting.contactShadows', from: { lighting: { contactShadows: false } }, to: { lighting: { contactShadows: true } }, fromLabel: 'false', toLabel: 'true' },
  { g: 'no-effect', feature: 'lighting.aoBackend', from: { lighting: { aoBackend: 'none' } }, to: { lighting: { aoBackend: 'shared_ssilvb' } }, fromLabel: 'none', toLabel: 'shared_ssilvb' },
  { g: 'no-effect', feature: 'lighting.aoBackend', from: { lighting: { aoBackend: 'none' } }, to: { lighting: { aoBackend: 'xegtao' } }, fromLabel: 'none', toLabel: 'xegtao' },
  { g: 'no-effect', feature: 'transport.missPolicy', from: { transport: { missPolicy: 'zero_with_confidence' } }, to: { transport: { missPolicy: 'environment_fallback' } }, fromLabel: 'zero', toLabel: 'env' },
  { g: 'no-effect', feature: 'post.bloom', from: { post: { bloom: false } }, to: { post: { bloom: true } }, fromLabel: 'false', toLabel: 'true' },
  { g: 'no-effect', feature: 'post.motionBlur', from: { post: { motionBlur: false } }, to: { post: { motionBlur: true } }, fromLabel: 'false', toLabel: 'true' },
  { g: 'no-effect', feature: 'post.depthOfField', from: { post: { depthOfField: false } }, to: { post: { depthOfField: true } }, fromLabel: 'false', toLabel: 'true' },
  { g: 'no-effect', feature: 'post.autoExposure', from: { post: { autoExposure: false } }, to: { post: { autoExposure: true } }, fromLabel: 'false', toLabel: 'true' },
  { g: 'no-effect', feature: 'post.taa', from: { post: { taa: false } }, to: { post: { taa: true } }, fromLabel: 'false', toLabel: 'true' },
  { g: 'no-effect', feature: 'fsss.variant', from: { fsss: { enabled: true, strength: 0.8, variant: 'off' } }, to: { fsss: { enabled: true, strength: 0.8, variant: 'normalized_multiscale_a' } }, fromLabel: 'off', toLabel: 'a' },
  { g: 'no-effect', feature: 'fsss.variant', from: { fsss: { enabled: true, strength: 0.8, variant: 'normalized_multiscale_a' } }, to: { fsss: { enabled: true, strength: 0.8, variant: 'paper_b' } }, fromLabel: 'a', toLabel: 'paper_b' },
  { g: 'no-effect', feature: 'fog.tilePixels', from: { fog: { tilePixels: 8 } }, to: { fog: { tilePixels: 32 } }, fromLabel: '8', toLabel: '32' },
  { g: 'no-effect', feature: 'fog.depthSlices', from: { fog: { depthSlices: 16 } }, to: { fog: { depthSlices: 96 } }, fromLabel: '16', toLabel: '96' },
  { g: 'no-effect', feature: 'fog.historyMaxFrames', from: { fog: { historyMaxFrames: 0 } }, to: { fog: { historyMaxFrames: 16 } }, fromLabel: '0', toLabel: '16' },
  { g: 'no-effect', feature: 'fog.transmittance', from: { fog: { transmittance: 'scalar' } }, to: { fog: { transmittance: 'rgb' } }, fromLabel: 'scalar', toLabel: 'rgb' },
  { g: 'no-effect', feature: 'fog.scatterOpticalDepth', from: { fog: { scatterOpticalDepth: false } }, to: { fog: { scatterOpticalDepth: true } }, fromLabel: 'false', toLabel: 'true' },
  { g: 'no-effect', feature: 'lighting.shadowFilter', from: { lighting: { shadowFilter: 'pcf' } }, to: { lighting: { shadowFilter: 'pcss' } }, fromLabel: 'pcf', toLabel: 'pcss' },
  // weak group (element matrix: changedFraction 0.005~0.019)
  { g: 'weak', feature: 'reflection.enabled', from: { reflection: { enabled: false } }, to: { reflection: { enabled: true } }, fromLabel: 'false', toLabel: 'true' },
  { g: 'weak', feature: 'fsss.enabled', from: { fsss: { enabled: false, strength: 0.8 } }, to: { fsss: { enabled: true, strength: 0.8 } }, fromLabel: 'false', toLabel: 'true' },
  { g: 'weak', feature: 'fsss.strength', from: { fsss: { enabled: true, strength: 0 } }, to: { fsss: { enabled: true, strength: 1 } }, fromLabel: '0', toLabel: '1' },
  { g: 'weak', feature: 'antialiasing', from: 'off', to: 'msaa4', fromLabel: 'off', toLabel: 'msaa4', kind: 'aa' },
  { g: 'weak', feature: 'antialiasing', from: 'off', to: 'fxaa', fromLabel: 'off', toLabel: 'fxaa', kind: 'aa' },
  { g: 'weak', feature: 'antialiasing', from: 'off', to: 'msaa4+fxaa', fromLabel: 'off', toLabel: 'msaa4_fxaa', kind: 'aa' },
  // effective control
  { g: 'effective', feature: 'lighting.shadowMaps', from: { lighting: { shadowMaps: false } }, to: { lighting: { shadowMaps: true } }, fromLabel: 'false', toLabel: 'true' },
  { g: 'effective', feature: 'post.exposureEV', from: { post: { exposureEV: -3 } }, to: { post: { exposureEV: 3 } }, fromLabel: '-3', toLabel: '+3' },
  { g: 'effective', feature: 'fog.mode', from: { fog: { mode: 'off' } }, to: { fog: { mode: 'froxel' } }, fromLabel: 'off', toLabel: 'froxel' },
];

const result = { checkedAtUTC: new Date().toISOString(), viewport: '960x540', settleMs: SETTLE, items: [] };
const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: FLAGS });
try {
  await mkdir(CAPTURES, { recursive: true });
  const page = await browser.newPage({ viewport: { width: 960, height: 540 }, deviceScaleFactor: 1 });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().phase === 'ready', undefined, { timeout: 180_000 });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().frameIndex >= 20, undefined, { timeout: 120_000 });
  await page.evaluate((c) => window.__P2_RUNTIME.setConfig(c), buildConfig({}));
  await page.evaluate(() => { window.__P2_RUNTIME.setAntialiasing('off'); window.__P2_RUNTIME.setDebugSignal(null); });
  await page.evaluate(async () => { await window.__P2_RUNTIME.setEnvironmentPreset('studio_small_09_1k'); });
  await page.waitForTimeout(1000);

  let idx = 0;
  for (const t of TESTS) {
    idx += 1;
    const slug = `s${String(idx).padStart(2, '0')}-${t.feature.replace(/\./g, '_')}-${t.fromLabel}-${t.toLabel}`.replace(/[^a-z0-9_-]/gi, '_');
    const item = { feature: t.feature, from: t.fromLabel, to: t.toLabel, group: t.g };
    try {
      if (t.kind === 'aa') {
        await page.evaluate((c) => window.__P2_RUNTIME.setConfig(c), buildConfig({}));
        await page.evaluate((m) => window.__P2_RUNTIME.setAntialiasing(m), t.from);
        await page.waitForTimeout(SETTLE);
      } else {
        await page.evaluate((c) => window.__P2_RUNTIME.setConfig(c), buildConfig(t.from));
        await page.waitForTimeout(SETTLE);
      }
      const f = await capShot(page, `${slug}-from`);
      if (t.kind === 'aa') {
        await page.evaluate((c) => window.__P2_RUNTIME.setConfig(c), buildConfig({}));
        await page.evaluate((m) => window.__P2_RUNTIME.setAntialiasing(m), t.to);
        await page.waitForTimeout(SETTLE);
      } else {
        await page.evaluate((c) => window.__P2_RUNTIME.setConfig(c), buildConfig(t.to));
        await page.waitForTimeout(SETTLE);
      }
      const b = await capShot(page, `${slug}-to`);
      item.imageDiff = await diffStats(f, b);
      // bit-exact zero => genuine no-effect; small but nonzero => weak; large => effective
      item.captureVerdict = item.imageDiff.meanAbsDiff === 0 ? 'no-effect'
        : item.imageDiff.meanAbsDiff < 2 ? 'weak' : 'effective';
      console.log(`[sweep] ${slug}: mAD=${item.imageDiff.meanAbsDiff} chg=${item.imageDiff.changedFraction} => ${item.captureVerdict} (element-group=${t.g})`);
    } catch (e) {
      item.error = String(e.message);
      item.captureVerdict = 'error';
      console.log(`[sweep] ${slug} ERROR ${e.message}`);
    }
    result.items.push(item);
  }
  result.errors = errors;
} catch (e) {
  result.probeError = String(e.stack ?? e.message);
  console.log('[sweep] ERROR', e.message);
} finally {
  await browser.close();
}

const agree = result.items.filter((i) => i.captureVerdict === i.group).length;
result.agreement = { agree, total: result.items.length, mismatches: result.items.filter((i) => i.captureVerdict !== i.group).map((i) => `${i.feature}(${i.from}->${i.to}) element=${i.group} capture=${i.captureVerdict}`) };
await mkdir(OUT, { recursive: true });
await writeFile(path.join(OUT, 'ab-capture-sweep.json'), JSON.stringify(result, null, 2), 'utf8');
console.log('[sweep] DONE agreement=', JSON.stringify(result.agreement));
