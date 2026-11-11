/**
 * shader-audit: does status().camera / status().frameIndex update on EVERY
 * stepFrame(), or only every 10 frames (emit throttle)? verify-render.mjs's
 * R-17 camMotion gate reads status().camera across 4 consecutive stepFrames;
 * if status is throttled, camMotion===0 and the assertion fails. Read-only.
 */
import { chromium } from 'playwright-core';
const URL = process.env.P2_URL ?? 'http://127.0.0.1:5189/';
const CHROME = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const FLAGS = ['--enable-unsafe-webgpu', '--no-sandbox'];
const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: FLAGS });
const out = { url: URL, steps: [] };
try {
  const page = await browser.newPage({ viewport: { width: 960, height: 540 }, deviceScaleFactor: 1 });
  page.on('pageerror', (e) => { (out.pageErrors ??= []).push(String(e.message)); });
  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().phase === 'ready', undefined, { timeout: 180000 });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().frameIndex >= 10, undefined, { timeout: 120000 });

  await page.evaluate(() => window.__P2_RUNTIME.setInputMode('replay'));
  await page.evaluate(() => window.__P2_RUNTIME.setPaused(true));
  await page.waitForTimeout(200);
  for (let i = 0; i < 16; i += 1) {
    await page.evaluate(() => window.__P2_RUNTIME.stepFrame());
    await page.waitForTimeout(90);
    const s = await page.evaluate(() => {
      const st = window.__P2_RUNTIME.status();
      return { fi: st.frameIndex, cam: st.camera.position.map((v) => +v.toFixed(6)), vel: null };
    });
    out.steps.push(s);
  }
  // compute camMotion over a 4-sample window like verify-render.mjs does
  const win = out.steps.slice(-4);
  out.camMotion4 = Math.max(...win.slice(1).map((s, i) =>
    Math.hypot(s.cam[0] - win[i].cam[0], s.cam[1] - win[i].cam[1], s.cam[2] - win[i].cam[2])));
  out.distinctFi = [...new Set(out.steps.map((s) => s.fi))];
  out.distinctCam = [...new Set(out.steps.map((s) => JSON.stringify(s.cam)))];
  // also: readSignalStats velocity in the same window (GPU truth)
  out.vel = await page.evaluate(async () => (await window.__P2_RUNTIME.readSignalStats('VelocityBuffer')).mean);
} catch (e) {
  out.error = String(e.stack ?? e.message);
} finally {
  await browser.close();
}
console.log(JSON.stringify(out, null, 2));
