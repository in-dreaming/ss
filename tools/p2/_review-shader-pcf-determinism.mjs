/**
 * shader-audit: emulation of verify-runtime.mjs:353-370 PCF determinism
 * assertion on the CURRENT tree, with the NEW captureCanvas() double-rAF.
 * Checks whether `pcfRepeat.meanAbsDelta === 0 && maxAbsDiff === 0` still holds
 * now that A2 wired per-frame u.jitter/u.frame. Read-only, no verify:*.
 */
import { chromium } from 'playwright-core';
import sharp from 'sharp';
const URL = process.env.P2_URL ?? 'http://127.0.0.1:5189/';
const CHROME = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: ['--enable-unsafe-webgpu', '--no-sandbox'] });
const out = { url: URL };
function canvasDiff(a, b) {
  const ch = a.info.channels;
  const px = a.info.width * a.info.height;
  if (a.info.width !== b.info.width || a.info.height !== b.info.height || a.info.channels !== b.info.channels) {
    return { comparable: false, meanAbsDelta: 0, changedFraction: 0, maxAbsDiff: 0 };
  }
  let sum = 0; let changed = 0; let maxAbs = 0;
  for (let i = 0; i < px; i += 1) {
    const q = i * ch;
    const d = Math.abs((a.data[q] + a.data[q + 1] + a.data[q + 2]) - (b.data[q] + b.data[q + 1] + b.data[q + 2]));
    sum += d;
    if (d > 6) changed += 1;
    if (d > maxAbs) maxAbs = d;
  }
  return { comparable: true, meanAbsDelta: Math.round(sum / px * 1000) / 1000,
    changedFraction: Math.round(changed / px * 100000) / 100000, maxAbsDiff: maxAbs };
}
try {
  const page = await browser.newPage({ viewport: { width: 960, height: 540 }, deviceScaleFactor: 1 });
  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().phase === 'ready', undefined, { timeout: 180000 });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().frameIndex >= 10, undefined, { timeout: 120000 });
  const patch = (part, value) => page.evaluate(([p, v]) => {
    const api = window.__P2_RUNTIME; const c = api.getConfig();
    api.setConfig({ ...c, [p]: { ...c[p], ...v } });
  }, [part, value]);
  const rawCapture = async (doubleRaf) => {
    for (let attempt = 1; attempt <= 5; attempt += 1) {
      if (doubleRaf) await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
      const url = await page.evaluate(() => window.__P2_RUNTIME.captureImage());
      if (typeof url === 'string' && url.startsWith('data:image/png;base64,') && (url.split(',')[1]?.length ?? 0) > 100) {
        return sharp(Buffer.from(url.split(',')[1], 'base64')).raw().toBuffer({ resolveWithObject: true });
      }
    }
    throw new Error('no valid capture');
  };
  const settle = async (filter, doubleRaf) => {
    await patch('lighting', { shadowMaps: true, shadowFilter: filter });
    await page.waitForTimeout(900);
    return rawCapture(doubleRaf);
  };
  for (const doubleRaf of [true, false]) {
    const h1 = await settle('hard', doubleRaf);
    const h2 = await settle('hard', doubleRaf);
    const pcf = await settle('pcf', doubleRaf);
    const repeat = canvasDiff(h1, h2);
    const edge = canvasDiff(h1, pcf);
    out[doubleRaf ? 'withDoubleRaf_landed' : 'withoutDoubleRaf_baseline'] = {
      repeat, edge,
      repeatBitIdentical: repeat.comparable && repeat.meanAbsDelta === 0 && repeat.maxAbsDiff === 0,
      edgeGatePass: edge.comparable && edge.changedFraction > 0.003 && edge.maxAbsDiff > 40,
    };
  }
} catch (e) {
  out.error = String(e.stack ?? e.message);
} finally {
  await browser.close();
}
console.log(JSON.stringify(out, null, 2));
