/**
 * shader-audit: pinpoint the replay-velocity root cause by capturing
 * `previousCameraWorld` (via the invert() call in updateFrameMatrices) and
 * comparing it to the CURRENT camera.matrixWorld on the same frame.
 * If they are equal -> prevVP == projection -> zero cameraMotion.
 * No src edits.
 */
import { chromium } from 'playwright-core';
const URL = process.env.P2_URL ?? 'http://127.0.0.1:5189/';
const CHROME = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const FLAGS = ['--enable-unsafe-webgpu', '--no-sandbox'];
const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: FLAGS });
const out = { url: URL };
try {
  const page = await browser.newPage({ viewport: { width: 960, height: 540 }, deviceScaleFactor: 1 });
  page.on('pageerror', (e) => { (out.pageErrors ??= []).push(String(e.message)); });
  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().phase === 'ready', undefined, { timeout: 180000 });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().frameIndex >= 15, undefined, { timeout: 120000 });

  await page.evaluate(async () => {
    const names = performance.getEntriesByType('resource').map((e) => e.name);
    const url = names.find((n) => /three_webgpu/i.test(n));
    const mod = await import(url);
    const O = mod.Object3D, M = mod.Matrix4;
    window.__cam = null; window.__inv = [];
    const origU = O.prototype.updateMatrixWorld;
    O.prototype.updateMatrixWorld = function (force) {
      const r = origU.call(this, force);
      if (this.isPerspectiveCamera) window.__cam = this;
      return r;
    };
    const origInv = M.prototype.invert;
    M.prototype.invert = function () {
      const before = Array.from(this.elements); // copy of previousCameraWorld
      const cam = window.__cam;
      const camMW = cam ? Array.from(cam.matrixWorld.elements) : null;
      const r = origInv.call(this);
      window.__inv.push({ before, camMW });
      if (window.__inv.length > 400) window.__inv.shift();
      return r;
    };
  });
  const grab = async (label) => page.evaluate((label) => {
    const log = window.__inv.slice();
    // keep only rows that look like a camera world matrix (nonzero translation)
    const rows = log.filter((e) => e.before && e.camMW
      && (Math.abs(e.before[12]) + Math.abs(e.before[13]) + Math.abs(e.before[14])) > 0.01);
    const summary = rows.slice(-16).map((e) => {
      const l1 = e.before.reduce((a, v, i) => a + Math.abs(v - e.camMW[i]), 0);
      return { t14: e.before.slice(12, 15).map((v) => Math.round(v * 10000) / 10000),
        c14: e.camMW.slice(12, 15).map((v) => Math.round(v * 10000) / 10000),
        l1: Math.round(l1 * 100000) / 100000 };
    });
    return { label, total: log.length, cameraLike: rows.length, summary };
  }, label);
  const clear = () => page.evaluate(() => { window.__inv = []; });
  const wait = (ms) => page.waitForTimeout(ms);

  await clear(); await wait(600);
  out.live = await grab('live');
  await page.evaluate(() => window.__P2_RUNTIME.setInputMode('scripted'));
  await clear(); await wait(900);
  out.scripted = await grab('scripted');
  await page.evaluate(() => window.__P2_RUNTIME.setInputMode('replay'));
  await clear(); await wait(1600);
  out.replay = await grab('replay');
} catch (e) {
  out.error = String(e.stack ?? e.message);
} finally {
  await browser.close();
}
console.log(JSON.stringify(out, null, 2));
