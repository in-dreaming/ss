/**
 * shader-audit: is R-17's fix (u.cameraMotionUV) actually reaching the GPU
 * VelocityBuffer, or is replay velocity still bit-exact zero? Raw f16 readback
 * + capture of Vector2.set() values (cameraMotionUV.value.set) + scripted
 * control. Read-only, no src edits, no verify:*.
 */
import { chromium } from 'playwright-core';
const URL = process.env.P2_URL ?? 'http://127.0.0.1:5189/';
const CHROME = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const FLAGS = ['--enable-unsafe-webgpu', '--no-sandbox'];
const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: FLAGS });
const out = { url: URL };
try {
  const page = await browser.newPage({ viewport: { width: 960, height: 540 }, deviceScaleFactor: 1 });
  page.on('pageerror', (e) => { (out.pageErrors ??= []).push(String(e.message)); });
  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().phase === 'ready', undefined, { timeout: 180000 });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().frameIndex >= 10, undefined, { timeout: 120000 });

  await page.evaluate(async () => {
    const names = performance.getEntriesByType('resource').map((e) => e.name);
    const url = names.find((n) => /three_webgpu/i.test(n)) ?? names.find((n) => /three\.webgpu/i.test(n));
    const mod = await import(url);
    // capture Vector2.set() calls: cameraMotionUV.value.set(dx, dy)
    const V2 = mod.Vector2;
    window.__sets = [];
    const origSet = V2.prototype.set;
    V2.prototype.set = function (x, y) {
      if (Math.abs(x) > 1e-6 || Math.abs(y) > 1e-6) {
        window.__sets.push([+x.toFixed(7), +y.toFixed(7)]);
        if (window.__sets.length > 200) window.__sets.shift();
      }
      return origSet.call(this, x, y);
    };
    // raw f16 readback
    let Cls = null;
    for (const k of Object.keys(mod)) {
      const v = mod[k];
      if (typeof v === 'function' && v.prototype && typeof v.prototype.readRenderTargetPixelsAsync === 'function') { Cls = v; break; }
    }
    const proto = Cls.prototype;
    const origRead = proto.readRenderTargetPixelsAsync;
    window.__rawBuf = null;
    proto.readRenderTargetPixelsAsync = async function (...args) {
      const buf = await origRead.apply(this, args);
      window.__rawBuf = buf;
      return buf;
    };
  });

  const vel = () => page.evaluate(async () => {
    window.__rawBuf = null;
    const stats = await window.__P2_RUNTIME.readSignalStats('VelocityBuffer');
    const buf = window.__rawBuf;
    if (!buf) return { error: 'no buffer', stats };
    const u16 = new Uint16Array(buf.buffer ? buf.buffer : buf, buf.byteOffset || 0, (buf.byteLength || buf.length) / 2);
    const dec = (b) => { const s = (b & 0x8000) ? -1 : 1, ex = (b >> 10) & 0x1f, m = b & 0x3ff;
      if (ex === 0) return s * 2 ** -14 * (m / 1024);
      if (ex === 31) return m ? NaN : s * Infinity;
      return s * 2 ** (ex - 15) * (1 + m / 1024); };
    const pixels = Math.floor(u16.length / 4);
    let nonZero = 0, mx = 0;
    for (let i = 0; i < pixels; i += 1) {
      const r = dec(u16[i * 4]), g = dec(u16[i * 4 + 1]);
      if (r !== 0 || g !== 0) nonZero += 1;
      mx = Math.max(mx, Math.abs(r), Math.abs(g));
    }
    return { pixels, nonZero, maxAbs: mx, mean: stats.mean, max: stats.max };
  });
  const sets = () => page.evaluate(() => window.__sets.slice(-14));
  const mode = (m) => page.evaluate((m) => window.__P2_RUNTIME.setInputMode(m), m);
  const wait = (ms) => page.waitForTimeout(ms);

  await mode('scripted'); await wait(800);
  out.scripted = { vel: await vel(), sets: await sets() };

  await mode('replay'); await wait(800);
  out.replayEarly = { vel: await vel(), sets: await sets() };

  // stepped frames in replay: explicit one-frame advance
  await page.evaluate(() => window.__P2_RUNTIME.setPaused(true));
  await wait(150);
  out.replaySteps = [];
  for (let i = 0; i < 8; i += 1) {
    await page.evaluate(() => window.__P2_RUNTIME.stepFrame());
    await wait(120);
    out.replaySteps.push(await vel());
  }
  out.replaySets = await sets();
  await page.evaluate(() => window.__P2_RUNTIME.setPaused(false));

  // Control: does a config change (setConfig -> compile) kill the fix?
  await page.evaluate(() => {
    const api = window.__P2_RUNTIME;
    const c = api.getConfig();
    api.setConfig({ ...c, fsss: { ...c.fsss, enabled: true, strength: 0.9 } });
  });
  await wait(900);
  out.replayAfterConfig = { vel: await vel(), sets: await sets() };
} catch (e) {
  out.error = String(e.stack ?? e.message);
} finally {
  await browser.close();
}
console.log(JSON.stringify(out, null, 2));
