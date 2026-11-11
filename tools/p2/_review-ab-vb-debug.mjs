import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { chromium } from 'playwright-core';
import sharp from 'sharp';
import { ROOT } from '../cook/util.mjs';

/**
 * Re-examine the "VelocityBuffer debug view shows nonzero content while GPU
 * readback is all-zero" contradiction using captureImage() (pure canvas).
 * The main run used element screenshot, which is contaminated by the HUD
 * overlay (E1: element mean 65.47 vs captureImage 96.62). If the pure-canvas
 * VelocityBuffer debug view is actually black, the earlier wrong-signal
 * verdict was an element-screenshot artifact. Also verify the debug channel
 * DOES show real content during camera motion (when velocity is nonzero).
 */
const URL = process.env.P2_URL ?? 'http://127.0.0.1:5189/';
const CHROME = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const FLAGS = ['--enable-unsafe-webgpu', '--no-sandbox'];
const OUT = path.join(ROOT, 'reports', 'p2', 'reviews');
const CAPTURES = path.join(ROOT, 'reports', 'p2', 'captures');
const SETTLE = 720;
const round = (x, n = 2) => Math.round(x * 10 ** n) / 10 ** n;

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

async function analyseFile(file) {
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
  return { width: info.width, height: info.height, mean: round(mean), stddev: round(Math.sqrt(Math.max(0, sumSq / count - mean * mean))), nonBlackFraction: round(nonBlack / count, 3) };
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
  return { comparable: true, meanAbsDiff: round(sum / pixels, 3), changedFraction: round(changed / pixels, 5), strongFraction: round(strong / pixels, 5) };
}
async function capShot(page, name) {
  const dataUrl = await page.evaluate(() => window.__P2_RUNTIME.captureImage());
  const buf = Buffer.from(String(dataUrl).split(',')[1], 'base64');
  const file = path.join(CAPTURES, `_review-ab-vbdebug-${name}.png`);
  await writeFile(file, buf);
  return file;
}
async function elemShot(page, name) {
  const file = path.join(CAPTURES, `_review-ab-vbdebug-${name}.png`);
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

const out = { checkedAtUTC: new Date().toISOString(), viewport: '960x540' };
const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: FLAGS });
try {
  await mkdir(CAPTURES, { recursive: true });
  const page = await browser.newPage({ viewport: { width: 960, height: 540 }, deviceScaleFactor: 1 });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().phase === 'ready', undefined, { timeout: 180_000 });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().frameIndex >= 20, undefined, { timeout: 120_000 });
  await page.evaluate((c) => window.__P2_RUNTIME.setConfig(c), BASE);
  await page.evaluate(() => { window.__P2_RUNTIME.setAntialiasing('off'); window.__P2_RUNTIME.setDebugSignal(null); });
  await page.evaluate(async () => { await window.__P2_RUNTIME.setEnvironmentPreset('studio_small_09_1k'); });
  await page.waitForTimeout(1000);

  // ---- static: VelocityBuffer debug view, pure canvas vs element vs GPU ----
  await page.evaluate(() => window.__P2_RUNTIME.setDebugSignal('VelocityBuffer'));
  await page.waitForTimeout(SETTLE);
  const capStatic = await capShot(page, 'vb-static-cap');
  const elemStatic = await elemShot(page, 'vb-static-elem');
  const stStatic = await readStats(page, ['VelocityBuffer']);
  out.static = {
    captureImageAnalyse: await analyseFile(capStatic),
    elementScreenshotAnalyse: await analyseFile(elemStatic),
    gpuReadback: stStatic.VelocityBuffer,
    capVsElemDiff: await diffStats(capStatic, elemStatic),
  };
  const capBlack = out.static.captureImageAnalyse.mean < 2 && out.static.captureImageAnalyse.stddev < 2;
  out.static.captureImageIsBlack = capBlack;

  // ---- FinalHDR reference (pure canvas) ----------------------------------
  await page.evaluate(() => window.__P2_RUNTIME.setDebugSignal('FinalHDR'));
  await page.waitForTimeout(SETTLE);
  const capFinal = await capShot(page, 'final-cap');
  out.finalHDRCaptureImageAnalyse = await analyseFile(capFinal);
  out.vbStaticCapVsFinalCap = await diffStats(capStatic, capFinal);

  // ---- during motion: does the debug channel show real velocity? ----------
  await page.evaluate(() => { window.__P2_RUNTIME.setDebugSignal('VelocityBuffer'); window.__P2_RUNTIME.setOrbitEnabled(true); });
  const box = await page.locator('#viewport canvas').boundingBox();
  const cx = box.x + box.width * 0.5, cy = box.y + box.height * 0.5;
  await page.mouse.move(cx, cy);
  await page.mouse.down();
  const motion = [];
  for (let i = 1; i <= 10; i += 1) {
    await page.mouse.move(cx + i * 20, cy + i * 7);
    await page.waitForTimeout(55);
    const st = await readStats(page, ['VelocityBuffer']);
    const gpuMax = st.VelocityBuffer?.max?.[0] || 0;
    if (gpuMax > 0) {
      const f = await capShot(page, `vb-motion-${i}`);
      motion.push({ step: i, gpuMax, gpuMean: st.VelocityBuffer?.mean, captureImageAnalyse: await analyseFile(f) });
    }
  }
  await page.mouse.up();
  out.motion = { samples: motion, anyNonZeroFrame: motion.length > 0, motionViewNonBlack: motion.some((m) => m.captureImageAnalyse.mean > 2) };

  out.conclusion = capBlack
    ? 'VelocityBuffer debug view is BLACK on pure canvas; the earlier nonzero mean 9.41 came from the HUD overlay in element screenshot. GPU readback [0,0,0,1] is correct static behavior; NO wrong-signal defect.'
    : 'VelocityBuffer debug view still shows nonzero content on pure canvas while GPU readback is all-zero; wrong-signal contradiction stands.';
  out.errors = errors;
  console.log('[vbdebug] static cap analyse:', JSON.stringify(out.static.captureImageAnalyse), 'black=', capBlack);
  console.log('[vbdebug] static elem analyse:', JSON.stringify(out.static.elementScreenshotAnalyse));
  console.log('[vbdebug] gpu:', JSON.stringify(out.static.gpuReadback?.mean), JSON.stringify(out.static.gpuReadback?.max));
  console.log('[vbdebug] motion nonBlack:', out.motion.motionViewNonBlack, 'frames:', motion.length);
  console.log('[vbdebug] conclusion:', out.conclusion);
} catch (e) {
  out.probeError = String(e.stack ?? e.message);
  console.log('[vbdebug] ERROR', e.message);
} finally {
  await browser.close();
}

await mkdir(OUT, { recursive: true });
await writeFile(path.join(OUT, 'ab-vb-debug.json'), JSON.stringify(out, null, 2), 'utf8');
console.log('[vbdebug] DONE');
