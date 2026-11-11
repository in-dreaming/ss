/**
 * Shared engine for feature A/B regression on real Chrome/WebGPU.
 *
 * A config switch can look wired (compiles, updates status, changes a uniform)
 * and still have ZERO effect on the rendered image. Screenshot statistics alone
 * cannot tell a no-op from a real effect, so every case records BOTH:
 *   - per-pixel image diff (localised change, not just a mean shift)
 *   - GPU readback of the semantic signal the feature is supposed to own
 *
 * This is a read-only harness: it never writes shared reports. Callers own
 * their own report path and their own screenshot prefix.
 */
import { chromium } from 'playwright-core';
import sharp from 'sharp';
import path from 'node:path';
import { mkdir } from 'node:fs/promises';

export const DEFAULT_URL = process.env.P2_URL ?? 'http://127.0.0.1:5189/';
export const CHROME = process.env.CHROME_PATH
  ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
export const FLAGS = ['--enable-unsafe-webgpu', '--no-sandbox'];

export async function openRuntime({ viewport = { width: 1440, height: 900 } } = {}) {
  const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: FLAGS });
  const page = await browser.newPage({ viewport, deviceScaleFactor: 1 });
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  page.on('console', (message) => {
    if (message.type() !== 'error') return;
    const text = message.text();
    if (/favicon\.ico/.test(text)) return;
    errors.push(text);
  });
  await page.goto(DEFAULT_URL, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(
    () => window.__P2_RUNTIME?.status().phase === 'ready',
    undefined, { timeout: 180_000 },
  );
  await page.waitForFunction(
    () => window.__P2_RUNTIME?.status().frameIndex >= 8,
    undefined, { timeout: 120_000 },
  );
  return { browser, page, errors };
}

/** Replace one config subtree; `null` resets the whole config to `baseline`. */
export async function setPart(page, part, value) {
  await page.evaluate(([p, v]) => {
    const api = window.__P2_RUNTIME;
    const c = api.getConfig();
    api.setConfig({ ...c, [p]: { ...c[p], ...v } });
  }, [part, value]);
}

/** Replace the entire config object (used to restore a fixed baseline). */
export async function setConfig(page, next) {
  await page.evaluate((value) => window.__P2_RUNTIME.setConfig(value), next);
}

export async function getConfig(page) {
  return page.evaluate(() => window.__P2_RUNTIME.getConfig());
}

export async function readSignal(page, signal) {
  return page.evaluate((s) => window.__P2_RUNTIME.readSignalStats(s), signal);
}

export async function readSignals(page, signals) {
  return page.evaluate(async (list) => {
    const out = {};
    for (const s of list) out[s] = await window.__P2_RUNTIME.readSignalStats(s);
    return out;
  }, signals);
}

export async function capture(page, file) {
  await mkdir(path.dirname(file), { recursive: true });
  await page.locator('#viewport canvas').screenshot({ path: file });
  const { data, info } = await sharp(file).raw().toBuffer({ resolveWithObject: true });
  const rgb = [0, 0, 0];
  let sum = 0;
  let sumSq = 0;
  let nonBlack = 0;
  const pixels = info.width * info.height;
  for (let i = 0; i < data.length; i += info.channels) {
    const r = data[i], g = data[i + 1], b = data[i + 2];
    rgb[0] += r; rgb[1] += g; rgb[2] += b;
    const l = (r + g + b) / 3;
    sum += l; sumSq += l * l;
    if (l > 12) nonBlack += 1;
  }
  const mean = sum / pixels;
  return {
    file,
    width: info.width,
    height: info.height,
    rgb: rgb.map((v) => Math.round(v / pixels * 100) / 100),
    mean: Math.round(mean * 100) / 100,
    stddev: Math.round(Math.sqrt(Math.max(0, sumSq / pixels - mean * mean)) * 100) / 100,
    nonBlackFraction: Math.round(nonBlack / pixels * 1000) / 1000,
  };
}

/** Per-pixel A/B diff. A mean shift and a localised effect can share a delta. */
export async function diff(fileA, fileB) {
  const [a, b] = await Promise.all([
    sharp(fileA).raw().toBuffer({ resolveWithObject: true }),
    sharp(fileB).raw().toBuffer({ resolveWithObject: true }),
  ]);
  if (a.info.width !== b.info.width || a.info.height !== b.info.height
    || a.info.channels !== b.info.channels) {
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
  const r = (x) => Math.round(x * 1000) / 1000;
  return {
    comparable: true,
    meanAbsDiff: Math.round(sum / pixels * 100) / 100,
    changedFraction: r(changed / pixels),
    strongFraction: r(strong / pixels),
  };
}

/** Largest absolute channel delta between two readSignalStats results. */
export function signalDelta(before, after) {
  let max = 0;
  for (let c = 0; c < 4; c += 1) {
    max = Math.max(max, Math.abs((before?.mean?.[c] ?? 0) - (after?.mean?.[c] ?? 0)));
  }
  return Math.round(max * 100000) / 100000;
}

/** Verdict for a feature toggle. `no-effect` is the failure mode we hunt. */
export function verdict(imageDiff, delta, { minImageDiff = 0.05, minSignalDelta = 0 } = {}) {
  if (!imageDiff.comparable) return 'not-comparable';
  if (imageDiff.meanAbsDiff < minImageDiff && delta <= minSignalDelta) return 'no-effect';
  if (imageDiff.changedFraction < 0.001 && imageDiff.meanAbsDiff < 0.5) return 'degenerate';
  if (delta > 50) return 'runaway';
  return 'effective';
}
