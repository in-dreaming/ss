/**
 * shader-audit: (1) verify whether P17 debug view rebinds to the requested
 * signal or shows a wrong/stale texture (ab-matrix's VelocityBuffer paradox);
 * (2) A/B pixel diffs for AA modes for claims-audit S1-1. No src edits.
 */
import path from 'node:path';
import { chromium } from 'playwright-core';
import sharp from 'sharp';
import { ROOT } from '../cook/util.mjs';

const URL = process.env.P2_URL ?? 'http://127.0.0.1:5189/';
const CHROME = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const FLAGS = ['--enable-unsafe-webgpu', '--no-sandbox'];
const CAP = path.join(ROOT, 'reports', 'p2', 'captures');
const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: FLAGS });
const out = { url: URL };
try {
  const page = await browser.newPage({ viewport: { width: 960, height: 540 }, deviceScaleFactor: 1 });
  page.on('pageerror', (e) => { (out.pageErrors ??= []).push(String(e.message)); });
  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().phase === 'ready', undefined, { timeout: 180000 });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().frameIndex >= 15, undefined, { timeout: 120000 });
  const wait = (ms) => page.waitForTimeout(ms);

  // ---- Part 1: debug rebind -------------------------------------------------
  const DEBUG = ['normal', 'FinalHDR', 'DirectDiffuseIrradiance', 'FogPrefix',
    'SourceRadiance', 'VelocityBuffer', 'AOFilteredDepth', 'ConservativeHiZ',
    'GBuffer', 'ShadowDepth'];
  const files = {};
  for (const sig of DEBUG) {
    await page.evaluate((s) => window.__P2_RUNTIME.setDebugSignal(s === 'normal' ? null : s), sig);
    await wait(450);
    const f = path.join(CAP, `_review-shader-rebind-${sig}.png`);
    await page.locator('#viewport canvas').screenshot({ path: f });
    files[sig] = f;
  }
  // Confirm the underlying VelocityBuffer really is all-zero at this moment.
  out.velocityStats = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('VelocityBuffer'));
  await page.evaluate(() => window.__P2_RUNTIME.setDebugSignal(null));

  const loadSmall = async (f) => {
    const { data, info } = await sharp(f).resize(160, 90).raw().toBuffer({ resolveWithObject: true });
    return { data, ch: info.channels };
  };
  const imgs = {};
  for (const [k, f] of Object.entries(files)) imgs[k] = await loadSmall(f);
  const meanDiff = (a, b) => {
    let s = 0, n = 0;
    const A = imgs[a].data, B = imgs[b].data, ch = imgs[a].ch;
    for (let i = 0; i < A.length; i += ch) {
      s += Math.abs(A[i] - B[i]) + Math.abs(A[i + 1] - B[i + 1]) + Math.abs(A[i + 2] - B[i + 2]);
      n += 3;
    }
    return Math.round(s / n * 1000) / 1000;
  };
  const avg = (k) => {
    const d = imgs[k].data, ch = imgs[k].ch;
    let r = 0, g = 0, b = 0, n = 0;
    for (let i = 0; i < d.length; i += ch) { r += d[i]; g += d[i + 1]; b += d[i + 2]; n += 1; }
    return [r / n, g / n, b / n].map((v) => Math.round(v * 100) / 100);
  };
  out.debugAvg = Object.fromEntries(DEBUG.map((k) => [k, avg(k)]));
  out.velocityVsOthers = Object.fromEntries(DEBUG.filter((k) => k !== 'VelocityBuffer')
    .map((k) => [k, meanDiff('VelocityBuffer', k)]));
  // compare VelocityBuffer debug to a synthetic all-black image
  const black = { data: Buffer.alloc(imgs.VelocityBuffer.data.length), ch: imgs.VelocityBuffer.ch };
  const vd = imgs.VelocityBuffer.data, ch = imgs.VelocityBuffer.ch;
  let s = 0, n = 0;
  for (let i = 0; i < vd.length; i += ch) { s += vd[i] + vd[i + 1] + vd[i + 2]; n += 3; }
  out.velocityVsBlack = Math.round(s / n * 1000) / 1000;

  // ---- Part 2: AA A/B ------------------------------------------------------
  const MODES = ['off', 'fxaa', 'msaa4', 'msaa4+fxaa'];
  const aaFiles = {};
  out.aaState = {};
  for (const mode of MODES) {
    await page.evaluate((m) => window.__P2_RUNTIME.setAntialiasing(m), mode);
    await wait(700);
    out.aaState[mode] = await page.evaluate(() => window.__P2_RUNTIME.status().antialiasing);
    const f = path.join(CAP, `_review-shader-aa-${mode.replace('+', '_')}.png`);
    await page.locator('#viewport canvas').screenshot({ path: f });
    aaFiles[mode] = f;
    const { data, info } = await sharp(f).resize(160, 90).raw().toBuffer({ resolveWithObject: true });
    imgs['aa_' + mode] = { data, ch: info.channels };
  }
  out.aaDiff = {};
  for (const a of MODES) for (const b of MODES) {
    if (a >= b) continue;
    out.aaDiff[`${a}|${b}`] = meanDiff('aa_' + a, 'aa_' + b);
  }
  await page.evaluate(() => window.__P2_RUNTIME.setAntialiasing('fxaa'));
} catch (e) {
  out.error = String(e.stack ?? e.message);
} finally {
  await browser.close();
}
console.log(JSON.stringify(out, null, 2));
