/**
 * shader-audit: confirm the empty-dataURL phenomenon that motivated the
 * captureCanvas() retry in verify-runtime.mjs, and that a double-rAF wait
 * recovers it. Read-only, no verify:*, no shared report writes.
 */
import { chromium } from 'playwright-core';
const URL = process.env.P2_URL ?? 'http://127.0.0.1:5189/';
const CHROME = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: ['--enable-unsafe-webgpu', '--no-sandbox'] });
const out = { url: URL };
const classify = (u) => {
  if (typeof u !== 'string') return { kind: 'non-string', len: 0 };
  if (!u.startsWith('data:image/png;base64,')) return { kind: 'not-png-prefix', len: u.length, head: u.slice(0, 40) };
  const b64 = u.split(',')[1] ?? '';
  return { kind: b64.length > 100 ? 'valid' : 'empty-or-short', b64Len: b64.length };
};
try {
  const page = await browser.newPage({ viewport: { width: 960, height: 540 }, deviceScaleFactor: 1 });
  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().phase === 'ready', undefined, { timeout: 180000 });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().frameIndex >= 10, undefined, { timeout: 120000 });
  const cap = () => page.evaluate(() => window.__P2_RUNTIME.captureImage());
  const dblRaf = () => page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));

  // A: two consecutive captures with NO wait (the failing pattern).
  const a1 = classify(await cap());
  const a2 = classify(await cap());
  out.noWait = { first: a1, second: a2, secondEmpty: a2.kind !== 'valid' };

  // B: same but with a double-rAF wait before each attempt (the landed fix).
  await dblRaf();
  const b1 = classify(await cap());
  await dblRaf();
  const b2 = classify(await cap());
  out.withDoubleRaf = { first: b1, second: b2, bothValid: b1.kind === 'valid' && b2.kind === 'valid' };

  // C: 6 attempts mimicking the 5-retry loop, count how many attempts needed.
  const attempts = [];
  for (let i = 1; i <= 6; i += 1) {
    await dblRaf();
    attempts.push(classify(await cap()).kind);
  }
  out.retryLoop = attempts;
} catch (e) {
  out.error = String(e.stack ?? e.message);
} finally {
  await browser.close();
}
console.log(JSON.stringify(out, null, 2));
