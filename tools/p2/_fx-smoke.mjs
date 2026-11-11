/** shader-fix smoke: confirm the runtime still compiles/renders after edits. */
import { chromium } from 'playwright-core';
const URL = process.env.P2_URL ?? 'http://127.0.0.1:5189/';
const CHROME = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: ['--enable-unsafe-webgpu', '--no-sandbox'] });
const out = { url: URL, errors: [], stats: {} };
try {
  const page = await browser.newPage({ viewport: { width: 960, height: 540 }, deviceScaleFactor: 1 });
  page.on('pageerror', (e) => out.errors.push('pageerror: ' + e.message));
  page.on('console', (m) => { if (m.type() === 'error' && !/favicon/.test(m.text())) out.errors.push('console: ' + m.text()); });
  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().phase === 'ready', undefined, { timeout: 180000 });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().frameIndex >= 12, undefined, { timeout: 120000 });
  for (const s of ['FinalHDR', 'DirectionalRadiance', 'IndirectDiffuseIrradiance',
    'AOFilteredDepth', 'ConservativeHiZ', 'IndirectSpecularRadiance', 'FoggedHDR', 'VelocityBuffer']) {
    out.stats[s] = await page.evaluate((sig) => window.__P2_RUNTIME.readSignalStats(sig), s);
  }
  out.frameIndex = await page.evaluate(() => window.__P2_RUNTIME.status().frameIndex);
} catch (e) {
  out.fatal = String(e.stack ?? e.message);
} finally {
  await browser.close();
}
console.log(JSON.stringify(out, null, 2));
