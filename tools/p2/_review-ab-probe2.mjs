import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { chromium } from 'playwright-core';
import sharp from 'sharp';
import { ROOT } from '../cook/util.mjs';

/**
 * ab-matrix supplementary probe:
 *  (1) debug-view pairwise diff on already-captured PNGs -> find aliased /
 *      identical debug views (different signal name, same displayed RT).
 *  (2) re-test environmentPreset under a MAXIMISED-IBL baseline to rule out
 *      "the baseline had IBL disabled" as the cause of the no-effect verdict.
 */
const URL = process.env.P2_URL ?? 'http://127.0.0.1:5189/';
const CHROME = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const FLAGS = ['--enable-unsafe-webgpu', '--no-sandbox'];
const OUT = path.join(ROOT, 'reports', 'p2', 'reviews');
const CAPTURES = path.join(ROOT, 'reports', 'p2', 'captures');
const SETTLE = 720;
const round = (x, n = 2) => Math.round(x * 10 ** n) / 10 ** n;

const DEBUG_SIGNALS = [
  'GBufferDepth', 'SourceRadiance', 'DirectionalRadiance',
  'IndirectDiffuseIrradiance', 'IndirectSpecularRadiance', 'FogPrefix',
  'FoggedHDR', 'FinalHDR', 'VelocityBuffer', 'ShadowDepth',
  'FroxelGrid', 'TransparentAccum',
];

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
    meanAbsDiff: round(sum / pixels),
    changedFraction: round(changed / pixels, 3),
    strongFraction: round(strong / pixels, 3),
  };
}

const result = { checkedAtUTC: new Date().toISOString() };

// ---- (1) debug-view pairwise diff (pure sharp, reuse main-run PNGs) -------
const debugFiles = {};
for (const s of DEBUG_SIGNALS) {
  debugFiles[s] = path.join(CAPTURES, `_review-ab-debug-${s}.png`);
}
const similarPairs = [];
const pairDiffs = [];
for (let i = 0; i < DEBUG_SIGNALS.length; i += 1) {
  for (let j = i + 1; j < DEBUG_SIGNALS.length; j += 1) {
    const a = DEBUG_SIGNALS[i], b = DEBUG_SIGNALS[j];
    const d = await diffStats(debugFiles[a], debugFiles[b]);
    pairDiffs.push({ a, b, ...d });
    // "Same displayed buffer": essentially no per-pixel difference.
    if (d.comparable && d.meanAbsDiff < 0.6 && d.changedFraction < 0.02) {
      similarPairs.push({ a, b, ...d });
    }
  }
}
result.debugPairwise = { totalPairs: pairDiffs.length, similarPairs, pairDiffs };
console.log('[probe2] debug similar pairs:', JSON.stringify(similarPairs));

// ---- (2) environmentPreset under maximised-IBL baseline -------------------
const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: FLAGS });
try {
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().phase === 'ready', undefined, { timeout: 180_000 });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().frameIndex >= 12, undefined, { timeout: 120_000 });

  // Maximise every IBL channel so an HDRI change MUST show up if wired.
  await page.evaluate(() => {
    const api = window.__P2_RUNTIME;
    const c = api.getConfig();
    api.setConfig({
      ...c,
      inputMode: 'presentation',
      lighting: { ...c.lighting, environmentDiffuse: true, environmentSpecular: true, shadowMaps: true },
      reflection: { ...c.reflection, enabled: true, fallback: 'environment' },
      transport: { ...c.transport, backend: 'ssilvb', missPolicy: 'environment_fallback' },
      fog: { ...c.fog, mode: 'off' },
      post: { ...c.post, taa: false, exposureEV: 0 },
    });
    api.setAntialiasing('off');
    api.setDebugSignal(null);
  });
  await page.waitForTimeout(1000);

  const shots = {};
  const stats = {};
  const statusLog = {};
  const SIGNALS = ['IndirectDiffuseIrradiance', 'IndirectSpecularRadiance', 'ClearOpaqueHDR', 'FinalHDR'];
  for (const id of ['black', 'constant_1', 'gradient_sky', 'studio_small_09_1k']) {
    await page.evaluate(async (preset) => { await window.__P2_RUNTIME.setEnvironmentPreset(preset); }, id);
    await page.waitForTimeout(SETTLE);
    const file = path.join(CAPTURES, `_review-ab-probe2-preset-${id}.png`);
    await page.locator('#viewport canvas').screenshot({ path: file });
    shots[id] = file;
    statusLog[id] = await page.evaluate(() => {
      const s = window.__P2_RUNTIME.status();
      return {
        environmentPresetId: s.environmentPresetId,
        environmentChannels: s.environmentChannels,
        tailLog: s.log.filter((l) => /environment/.test(l)).slice(-3),
      };
    });
    stats[id] = await page.evaluate(async (sigs) => {
      const out = {};
      for (const s of sigs) out[s] = await window.__P2_RUNTIME.readSignalStats(s);
      return out;
    }, SIGNALS);
    console.log(`[probe2] preset ${id}:`, JSON.stringify(statusLog[id]));
  }

  const pairs = [];
  for (const [a, b] of [['black', 'constant_1'], ['black', 'gradient_sky'], ['black', 'studio_small_09_1k'], ['constant_1', 'gradient_sky']]) {
    const im = await diffStats(shots[a], shots[b]);
    const sig = {};
    for (const s of SIGNALS) {
      sig[s] = round(stats[a][s].mean.reduce((acc, v, i) => acc + Math.abs(v - stats[b][s].mean[i]), 0), 5);
    }
    pairs.push({ from: a, to: b, imageDiff: im, signalMeanL1: sig });
  }
  result.presetMaxIBL = { statusLog, pairs, signals: stats };
  console.log('[probe2] preset max-IBL pairs:', JSON.stringify(pairs));
  result.errors = errors;
} catch (e) {
  result.probeError = String(e.stack ?? e.message);
  console.log('[probe2] ERROR', e.message);
} finally {
  await browser.close();
}

await mkdir(OUT, { recursive: true });
await writeFile(path.join(OUT, 'ab-probe2.json'), JSON.stringify(result, null, 2), 'utf8');
console.log('[probe2] DONE');
