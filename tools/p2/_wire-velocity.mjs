/** Focused R-17 probe: replay VelocityBuffer over many stepped frames. */
import { chromium } from 'playwright-core';

const URL = process.env.P2_URL ?? 'http://127.0.0.1:5190/';
const CHROME = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: ['--enable-unsafe-webgpu', '--no-sandbox'] });
const out = { samples: [], errors: [] };
try {
  const page = await browser.newPage({ viewport: { width: 960, height: 540 }, deviceScaleFactor: 1 });
  page.on('pageerror', (e) => out.errors.push(e.message));
  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().phase === 'ready', undefined, { timeout: 180000 });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().frameIndex >= 8, undefined, { timeout: 120000 });
  await page.evaluate(() => window.__P2_RUNTIME.setInputMode('replay'));
  await page.evaluate(() => window.__P2_RUNTIME.setPaused(true));
  await page.waitForTimeout(250);
  for (let i = 0; i < 40; i += 1) {
    await page.evaluate(() => window.__P2_RUNTIME.stepFrame());
    await page.waitForTimeout(70);
    const s = await page.evaluate(async () => {
      const a = window.__P2_RUNTIME;
      return { vel: await a.readSignalStats('VelocityBuffer'), cam: a.status().camera.position };
    });
    out.samples.push({
      i, cam: s.cam,
      mean: [s.vel.mean[0], s.vel.mean[1]],
      max: [s.vel.max[0], s.vel.max[1]],
    });
  }
  await page.evaluate(() => window.__P2_RUNTIME.setPaused(false));
} catch (e) {
  out.errors.push(e instanceof Error ? e.stack ?? e.message : String(e));
} finally {
  await browser.close();
}
const mags = out.samples.map((s) => Math.max(Math.abs(s.mean[0]), Math.abs(s.mean[1])));
out.maxMeanRg = Math.max(...mags);
out.minMeanRg = Math.min(...mags);
out.overThreshold = out.samples.filter((s) => Math.max(Math.abs(s.mean[0]), Math.abs(s.mean[1])) > 0.001).length;
console.log(JSON.stringify(out, null, 2));
