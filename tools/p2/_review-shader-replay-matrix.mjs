/**
 * shader-audit: locate WHY replay camera motion yields zero velocity.
 * Patches Object3D.prototype.updateMatrixWorld to log the camera's position,
 * quaternion, matrix and matrixWorld every frame, for live/scripted/replay.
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

  const modInfo = await page.evaluate(async () => {
    const names = performance.getEntriesByType('resource').map((e) => e.name);
    const url = names.find((n) => /three_webgpu/i.test(n));
    const mod = await import(url);
    const O = mod.Object3D;
    window.__camLog = [];
    const orig = O.prototype.updateMatrixWorld;
    O.prototype.updateMatrixWorld = function (force) {
      const r = orig.call(this, force);
      if (this.isCamera) {
        window.__camLog.push({
          t: performance.now(),
          force: !!force,
          auto: this.matrixAutoUpdate,
          pos: [this.position.x, this.position.y, this.position.z],
          q: [this.quaternion.x, this.quaternion.y, this.quaternion.z, this.quaternion.w],
          m: Array.from(this.matrix.elements).slice(12, 15),
          mw: Array.from(this.matrixWorld.elements).slice(12, 15),
        });
        if (window.__camLog.length > 400) window.__camLog.shift();
      }
      return r;
    };
    return { url, hasObject3D: !!O, exported: Object.keys(mod).filter((k) => /Object3D|Matrix4/.test(k)) };
  });
  out.mod = modInfo;

  const clear = () => page.evaluate(() => { window.__camLog = []; });
  const grab = (label) => page.evaluate((label) => {
    const log = window.__camLog.slice();
    // dedupe consecutive identical (same frame double-call)
    const rows = [];
    for (const e of log) {
      const last = rows[rows.length - 1];
      if (last && JSON.stringify(last.pos) === JSON.stringify(e.pos)
          && JSON.stringify(last.mw) === JSON.stringify(e.mw) && last.force === e.force) continue;
      rows.push(e);
    }
    return { label, total: log.length, rows };
  }, label);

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
