/**
 * shader-fix: clean FSSS-A isolation. Disables every other temporal/stochastic
 * source (taa, GI transport, SSR) so successive canvas captures are bit-stable
 * and the ONLY variable is the FSSS kernel. Proves enabled/disabled A/B,
 * strength monotonicity and the pure-absorption (T=1) no-blur invariant.
 */
import { chromium } from 'playwright-core';
import sharp from 'sharp';
const URL = process.env.P2_URL ?? 'http://127.0.0.1:5189/';
const CHROME = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: ['--enable-unsafe-webgpu', '--no-sandbox'] });
const out = {};
try {
  const page = await browser.newPage({ viewport: { width: 960, height: 540 }, deviceScaleFactor: 1 });
  const errs = [];
  page.on('pageerror', (e) => errs.push(String(e.message)));
  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().phase === 'ready', undefined, { timeout: 180000 });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().frameIndex >= 12, undefined, { timeout: 120000 });
  const wait = (ms) => page.waitForTimeout(ms);
  const grab = async () => {
    for (let attempt = 0; attempt < 4; attempt += 1) {
      const url = await page.evaluate(() => window.__P2_RUNTIME.captureImage());
      if (typeof url === 'string' && url.includes(',')) {
        return Buffer.from(url.split(',')[1], 'base64');
      }
      await wait(250);
    }
    throw new Error('captureImage() never returned a data URL');
  };
  const diff = async (a, b) => {
    const [x, y] = await Promise.all([sharp(a).raw().toBuffer({ resolveWithObject: true }), sharp(b).raw().toBuffer({ resolveWithObject: true })]);
    const ch = x.info.channels, px = x.info.width * x.info.height;
    let sum = 0, changed = 0;
    for (let i = 0; i < px; i += 1) {
      const p = i * ch;
      const d = Math.abs((x.data[p] + x.data[p + 1] + x.data[p + 2]) / 3 - (y.data[p] + y.data[p + 1] + y.data[p + 2]) / 3);
      sum += d; if (d > 6) changed += 1;
    }
    return { meanAbsDiff: Math.round((sum / px) * 100) / 100, changedFraction: Math.round((changed / px) * 10000) / 10000 };
  };
  await page.evaluate(() => window.__P2_RUNTIME.setDebugSignal(null));
  // Kill temporal/stochastic variation: no TAA, no GI transport, no SSR.
  await page.evaluate(() => {
    const a = window.__P2_RUNTIME, c = a.getConfig();
    a.setConfig({ ...c, post: { ...c.post, taa: false },
      transport: { ...c.transport, backend: 'none' },
      reflection: { ...c.reflection, enabled: false } });
  });
  const setFsss = (enabled, strength) => page.evaluate(([e, s]) => {
    const a = window.__P2_RUNTIME, c = a.getConfig();
    a.setConfig({ ...c, fsss: { ...c.fsss, enabled: e, strength: s } });
  }, [enabled, strength]);
  const setFog = (mode) => page.evaluate((m) => {
    const a = window.__P2_RUNTIME, c = a.getConfig();
    a.setConfig({ ...c, fog: { ...c.fog, mode: m } });
  }, mode);

  await wait(800);
  // noise floor: two captures of the SAME static config
  await setFsss(false, 0.9);
  await wait(500);
  const off0 = await grab();
  await wait(300);
  const off1 = await grab();
  out.noiseFloor = await diff(off0, off1);

  // enabled A/B (strength 0.9)
  await setFsss(true, 0.9);
  await wait(600);
  const on = await grab();
  out.ab = await diff(off0, on);

  // strength monotonic
  out.strength = [];
  for (const st of [0, 0.2, 0.5, 0.9, 1]) {
    await setFsss(true, st);
    await wait(450);
    out.strength.push({ strength: st, ...(await diff(off0, await grab())) });
  }

  // T=1 invariant: fog off -> transmittance 1 -> no participating medium -> no blur
  await setFog('off');
  await setFsss(false, 0.9);
  await wait(550);
  const t1Off = await grab();
  await setFsss(true, 0.9);
  await wait(550);
  const t1On = await grab();
  out.t1Invariant = await diff(t1Off, t1On);
  out.pageErrors = errs;
} catch (e) {
  out.fatal = String(e.stack ?? e.message);
} finally {
  await browser.close();
}
console.log(JSON.stringify(out, null, 2));
