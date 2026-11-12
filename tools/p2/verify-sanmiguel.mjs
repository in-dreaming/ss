import { mkdir } from 'node:fs/promises';
import path from 'node:path';
import { chromium } from 'playwright-core';
import sharp from 'sharp';
import { ROOT, writeJson } from '../cook/util.mjs';
import { g0ZeroAlphaPopulation, skySentinelVerdict } from './feature-probe.mjs';

/**
 * Regression acceptance for the San Miguel 2.0 (san_miguel_web) KTX2 fix.
 *
 * Background: BasisLZ/ETC1S textures transcoded to BC7 require base-level
 * dimensions to be a multiple of 4. Non-aligned KTX2 files produced ~1890
 * GPUValidationError messages and a flat, single-colour frame on real
 * Chrome/WebGPU. After the 4-alignment cook fix this harness asserts zero
 * GPUValidationError messages and a real, non-uniform render.
 *
 * Prerequisite: start the Vite dev server first (`pnpm dev`, port 5189).
 */
const URL = process.env.P2_URL ?? 'http://127.0.0.1:5189/';
const CHROME = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const FLAGS = ['--enable-unsafe-webgpu', '--no-sandbox'];
const OUT = path.join(ROOT, 'reports', 'p2');
const CAPTURES = path.join(OUT, 'captures');
const SHOT = path.join(CAPTURES, 'san-miguel-fixed.png');

const errors = [];
const gpuValidationErrors = [];
const pushError = (message) => {
  if (/favicon\.ico/.test(message)) return;
  errors.push(message);
  if (/GPUValidationError/i.test(message)) gpuValidationErrors.push(message);
};

async function analyse(file) {
  const { data, info } = await sharp(file).raw().toBuffer({ resolveWithObject: true });
  const channels = info.channels;
  let sum = 0;
  let sumSq = 0;
  let count = 0;
  let nonBlack = 0;
  let nearWhite = 0;
  for (let i = 0; i < data.length; i += channels) {
    const r = data[i], g = data[i + 1], b = data[i + 2];
    const l = (r + g + b) / 3;
    sum += l;
    sumSq += l * l;
    if (l > 12) nonBlack += 1;
    // Flat near-white polygons are the signature of near-camera geometry
    // whose UNORM8 G0.a depth quantised to 0 and collided with the sky
    // sentinel: P17 then filled the whole leaf quad with the background.
    if (l > 205 && Math.max(r, g, b) - Math.min(r, g, b) < 18) nearWhite += 1;
    count += 1;
  }
  const mean = sum / count;
  return {
    mean: Math.round(mean * 100) / 100,
    stddev: Math.round(Math.sqrt(Math.max(0, sumSq / count - mean * mean)) * 100) / 100,
    nonBlackFraction: Math.round(nonBlack / count * 1000) / 1000,
    nearWhiteFraction: Math.round(nearWhite / count * 1000) / 1000,
  };
}

const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: FLAGS });
let status = null;
let image = null;
let setSceneOk = false;
let g0ZeroAlphaFraction = null;
let g0Population = null;
let sentinelVerdict = null;
try {
  await mkdir(CAPTURES, { recursive: true });
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
  page.on('pageerror', (error) => pushError(`pageerror: ${error.message}`));
  page.on('console', (message) => {
    if (message.type() === 'error') pushError(`console: ${message.text()}`);
  });

  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(
    () => window.__P2_RUNTIME?.status().phase === 'ready',
    undefined,
    { timeout: 180_000 },
  );

  const result = await page.evaluate(async () => {
    try {
      await window.__P2_RUNTIME.setScene('san_miguel_web');
      return { ok: true };
    } catch (error) {
      return { ok: false, error: String(error?.stack ?? error) };
    }
  });
  setSceneOk = result.ok;
  if (!result.ok) pushError(`setScene: ${result.error}`);

  await page.waitForFunction(
    () => window.__P2_RUNTIME.status().log.some((line) => line.includes('scene san_miguel_web:')),
    undefined,
    { timeout: 180_000 },
  );

  // The default config is strict_screen with every IBL channel off (doc 9.4),
  // so a heavy scene with no emissive lights renders essentially black even
  // when all textures load correctly. That black frame is a lighting policy,
  // not an asset bug. Switch to presentation + IBL (mirroring the diagnostic
  // harness) so the assertion tests a real, lit, textured render. GPU errors
  // are collected for the whole session in both modes, so this does not hide
  // any texture-upload failure.
  await page.evaluate(() => {
    const api = window.__P2_RUNTIME;
    const c = api.getConfig();
    api.setConfig({
      ...c,
      inputMode: 'presentation',
      lighting: { ...c.lighting, environmentDiffuse: true, environmentSpecular: true },
      reflection: { ...c.reflection, fallback: 'environment' },
    });
    // Outdoor heavy scenes use the analytic sky, not the indoor studio HDRI
    // (whose directional softboxes leave near-camera foliage almost black).
    api.setEnvironmentPreset('gradient_sky');
  });
  await page.waitForTimeout(3000);

  await page.locator('#viewport canvas').screenshot({ path: SHOT });
  image = await analyse(SHOT);
  // GPU invariant behind the near-white assertion: code point 0 of G0.a is
  // reserved for sky. The zero-alpha FRACTION is recorded as evidence only —
  // it is a camera-dependent sky-coverage count (Bistro 0.083, San Miguel
  // 0.030, Sponza 0), so an absolute `<0.08` gate would misreport Bistro.
  // The real gate reads raw UNORM8 G0/G3 bytes and checks that every
  // zero-alpha pixel is the black MRT clear (no albedo = no geometry whose
  // depth quantised to 0).
  try {
    const g0 = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('GBuffer'));
    g0ZeroAlphaFraction = g0.zeroAlphaFraction;
    g0Population = await g0ZeroAlphaPopulation(page);
    sentinelVerdict = skySentinelVerdict(g0Population);
  } catch (error) {
    pushError(`GBuffer readback: ${String(error)}`);
  }
  status = await page.evaluate(() => window.__P2_RUNTIME.status());
} catch (error) {
  pushError(`harness: ${error.stack ?? error.message}`);
} finally {
  await browser.close();
}

const meanOk = image !== null && image.mean > 5 && image.mean < 250;
const stddevOk = image !== null && image.stddev > 5;
// Regression for GBUFFER_SKY_SENTINEL_DEPTH_COLLISION: the old render had
// ~23.5% of the frame as flat near-white leaf quads; the fixed render ~0%.
const noWhiteShards = image !== null && image.nearWhiteFraction < 0.05;
// Physical invariant, not a sky-coverage threshold: zero-alpha G0 pixels must
// carry no albedo. See reports/p2/heavy-scenes.json for the cross-scene proof.
const skySentinelClean = sentinelVerdict?.ok === true;
const ok = setSceneOk
  && gpuValidationErrors.length === 0
  && stddevOk
  && meanOk
  && noWhiteShards
  && skySentinelClean;

const report = {
  checkedAtUTC: new Date().toISOString(),
  url: URL,
  scene: 'san_miguel_web',
  capture: path.relative(ROOT, SHOT).replaceAll('\\', '/'),
  counts: {
    gpuValidationErrors: gpuValidationErrors.length,
    totalErrors: errors.length,
  },
  image,
  g0ZeroAlphaFraction,
  g0Population,
  sentinelVerdict,
  environmentPresetId: status?.environmentPresetId ?? null,
  assertions: {
    setSceneOk,
    gpuValidationErrorsZero: gpuValidationErrors.length === 0,
    stddevGreaterThan5: stddevOk,
    meanInRange: meanOk,
    noFlatWhiteShards: noWhiteShards,
    skySentinelNotCollidingWithGeometry: skySentinelClean,
  },
  runtime: status ? {
    phase: status.phase,
    backend: status.backend,
    frameIndex: status.frameIndex,
    deviceLost: status.deviceLost,
    error: status.error ? String(status.error).slice(0, 800) : null,
  } : null,
  errors,
  ok,
};
await writeJson(path.join(OUT, 'san-miguel-check.json'), report);
console.log('[san-miguel-check]', JSON.stringify({
  ok,
  counts: report.counts,
  image,
  assertions: report.assertions,
  errors: errors.slice(0, 10),
}, null, 2));
if (!ok) process.exitCode = 1;
