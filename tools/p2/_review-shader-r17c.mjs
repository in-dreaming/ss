/**
 * shader-audit: R-17 part 3. Is the shared geometryMask node zero in replay?
 * Read signals that are multiplied by geometryMask in replay vs scripted.
 * No src edits.
 */
import { chromium } from 'playwright-core';
const URL = process.env.P2_URL ?? 'http://127.0.0.1:5189/';
const CHROME = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const FLAGS = ['--enable-unsafe-webgpu', '--no-sandbox'];
const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: FLAGS });
const out = { url: URL };
const SIGNALS = ['VelocityBuffer', 'DirectDiffuseIrradiance', 'DirectSpecularRadiance',
  'SourceRadiance', 'DirectionalRadiance', 'FinalHDR'];
try {
  const page = await browser.newPage({ viewport: { width: 960, height: 540 }, deviceScaleFactor: 1 });
  page.on('pageerror', (e) => { (out.pageErrors ??= []).push(String(e.message)); });
  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().phase === 'ready', undefined, { timeout: 180000 });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().frameIndex >= 10, undefined, { timeout: 120000 });
  const readAll = (label) => page.evaluate(async ([label, signals]) => {
    const r = {};
    for (const s of signals) r[s] = await window.__P2_RUNTIME.readSignalStats(s);
    return { label, aa: window.__P2_RUNTIME.status().antialiasing, r };
  }, [label, SIGNALS]);
  const mode = (m) => page.evaluate((m) => window.__P2_RUNTIME.setInputMode(m), m);
  const wait = (ms) => page.waitForTimeout(ms);
  await mode('scripted'); await wait(800); out.scripted = await readAll('scripted');
  await mode('replay'); await wait(800); out.replay = await readAll('replay');
  // replay after the authored cut + light on (frame >= 360)
  await wait(7000); out.replayLate = await readAll('replayLate');
} catch (e) {
  out.error = String(e.stack ?? e.message);
} finally {
  await browser.close();
}
console.log(JSON.stringify(out, null, 2));
