/**
 * shader-audit: isolate the source of the same-config raw-canvas variation
 * found by _review-shader-pcf-determinism.mjs. Records camera + frameIndex
 * per capture and tests setPaused(true) freeze. Read-only, no verify:*.
 */
import { chromium } from 'playwright-core';
import sharp from 'sharp';
const URL = process.env.P2_URL ?? 'http://127.0.0.1:5189/';
const CHROME = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: ['--enable-unsafe-webgpu', '--no-sandbox'] });
const out = { url: URL };
const diff = (a, b) => {
  const ch = a.info.channels; const px = a.info.width * a.info.height;
  let sum = 0; let changed = 0; let maxAbs = 0;
  for (let i = 0; i < px; i += 1) {
    const q = i * ch;
    const d = Math.abs((a.data[q] + a.data[q + 1] + a.data[q + 2]) - (b.data[q] + b.data[q + 1] + b.data[q + 2]));
    sum += d; if (d > 6) changed += 1; if (d > maxAbs) maxAbs = d;
  }
  return { meanAbsDelta: Math.round(sum / px * 1000) / 1000,
    changedFraction: Math.round(changed / px * 100000) / 100000, maxAbsDiff: maxAbs };
};
try {
  const page = await browser.newPage({ viewport: { width: 960, height: 540 }, deviceScaleFactor: 1 });
  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().phase === 'ready', undefined, { timeout: 180000 });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().frameIndex >= 10, undefined, { timeout: 120000 });
  const patch = (p, v) => page.evaluate(([p, v]) => {
    const a = window.__P2_RUNTIME; const c = a.getConfig(); a.setConfig({ ...c, [p]: { ...c[p], ...v } });
  }, [p, v]);
  const cap = async () => {
    await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
    const url = await page.evaluate(() => window.__P2_RUNTIME.captureImage());
    if (!String(url).startsWith('data:image/png;base64,')) throw new Error('bad dataURL');
    return sharp(Buffer.from(url.split(',')[1], 'base64')).raw().toBuffer({ resolveWithObject: true });
  };
  const state = () => page.evaluate(() => {
    const s = window.__P2_RUNTIME.status();
    return { frameIndex: s.frameIndex, inputMode: s.inputMode, camera: s.camera?.position, paused: s.paused };
  });

  await page.evaluate(() => {
    const a = window.__P2_RUNTIME; const c = a.getConfig();
    a.setConfig({ ...c, inputMode: 'presentation',
      lighting: { ...c.lighting, environmentDiffuse: true, environmentSpecular: true },
      reflection: { ...c.reflection, fallback: 'environment' } });
  });
  await patch('lighting', { shadowMaps: true, shadowFilter: 'hard' });
  await page.waitForTimeout(1200);

  // 4 unpaused captures of the same config
  const free = [];
  for (let i = 0; i < 4; i += 1) {
    await page.waitForTimeout(900);
    const st = await state();
    free.push({ st, buf: await cap() });
  }
  out.unpaused = free.map((f) => f.st);
  out.unpausedDiffs = free.slice(1).map((f, i) => diff(free[i].buf, f.buf));

  // Freeze the frame, then capture twice
  await page.evaluate(() => window.__P2_RUNTIME.setPaused(true));
  await page.waitForTimeout(400);
  const p1 = await cap();
  await page.waitForTimeout(400);
  const p2 = await cap();
  out.pausedRepeat = diff(p1, p2);
  out.pausedState = await state();
  await page.evaluate(() => window.__P2_RUNTIME.setPaused(false));
} catch (e) {
  out.error = String(e.stack ?? e.message);
} finally {
  await browser.close();
}
console.log(JSON.stringify(out, null, 2));
