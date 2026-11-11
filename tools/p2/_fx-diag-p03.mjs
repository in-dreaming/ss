/** shader-fix temp diagnostic: expose P03 raw cameraMotion / geometryMask / valid. */
import { chromium } from 'playwright-core';
const URL = process.env.P2_URL ?? 'http://127.0.0.1:5189/';
const CHROME = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: ['--enable-unsafe-webgpu', '--no-sandbox'] });
const out = { url: URL, modes: {} };
try {
  const page = await browser.newPage({ viewport: { width: 960, height: 540 }, deviceScaleFactor: 1 });
  page.on('pageerror', (e) => { (out.pageErrors ??= []).push(String(e.message)); });
  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().phase === 'ready', undefined, { timeout: 180000 });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().frameIndex >= 12, undefined, { timeout: 120000 });
  await page.evaluate(() => { window.__P2_FX_P03DBG = true; });
  const grab = (label) => page.evaluate(async (label) => ({
    label,
    vel: await window.__P2_RUNTIME.readSignalStats('VelocityBuffer'),
    gb: await window.__P2_RUNTIME.readSignalStats('GBuffer'),
    cam: window.__P2_RUNTIME.status().camera.position,
  }), label);
  const wait = (ms) => page.waitForTimeout(ms);
  await wait(500);
  out.modes.live = await grab('live');
  await page.evaluate(() => window.__P2_RUNTIME.setInputMode('scripted'));
  await wait(700);
  out.modes.scripted = await grab('scripted');
  await page.evaluate(() => window.__P2_RUNTIME.setInputMode('replay'));
  await wait(1000);
  out.modes.replay = await grab('replay');
  const simp = (m) => ({ cam: m.cam.map((v) => Math.round(v * 1e4) / 1e4),
    velMean: m.vel.mean, velMax: m.vel.max, gbMean: m.gb.mean, gbMax: m.gb.max });
  for (const k of Object.keys(out.modes)) out.modes[k] = simp(out.modes[k]);
} catch (e) {
  out.error = String(e.stack ?? e.message);
} finally {
  await browser.close();
}
console.log(JSON.stringify(out, null, 2));
