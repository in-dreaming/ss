/** shader-fix temp diagnostic: compare prevVP rows / camera world across modes. */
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
  const grab = (label) => page.evaluate((label) => {
    const d = window.__P2_FX_DBG;
    const l1 = (a, b) => a.reduce((s, v, i) => s + Math.abs(v - b[i]), 0);
    // prevVP row3 vs projection row3: if prevWorld==curWorld they match (identity reproj)
    const p3 = d.prevRows[3];
    const projRow3 = [d.proj[3], d.proj[7], d.proj[11], d.proj[15]];
    return {
      label,
      camPos: window.__P2_RUNTIME.status().camera.position,
      prevWorldT: d.prevWorld.map((r) => r[3]),
      camWorldT: d.camWorld.map((r) => r[3]),
      worldDeltaL1: l1(d.prevWorld.flat(), d.camWorld.flat()),
      prevRow3: p3.map((v) => Math.round(v * 1e6) / 1e6),
      projRow3: projRow3.map((v) => Math.round(v * 1e6) / 1e6),
      row3DeltaL1: l1(p3, projRow3),
      vel: window.__P2_RUNTIME.readSignalStats ? 'lazy' : '',
    };
  }, label);
  const wait = (ms) => page.waitForTimeout(ms);
  await wait(600);
  out.modes.live = await grab('live');
  await page.evaluate(() => window.__P2_RUNTIME.setInputMode('scripted'));
  await wait(800);
  out.modes.scripted = await grab('scripted');
  await page.evaluate(() => window.__P2_RUNTIME.setInputMode('replay'));
  await wait(1200);
  out.modes.replayA = await grab('replayA');
  await wait(400);
  out.modes.replayB = await grab('replayB');
  const va = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('VelocityBuffer'));
  out.replayVel = va.mean;
} catch (e) {
  out.error = String(e.stack ?? e.message);
} finally {
  await browser.close();
}
console.log(JSON.stringify(out, null, 2));
