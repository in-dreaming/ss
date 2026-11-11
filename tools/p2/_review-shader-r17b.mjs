/**
 * shader-audit: R-17 part 2. Step frame-by-frame across the authored camera
 * cut (replay frame 300) and read raw f16 VelocityBuffer after each step;
 * also dump GBuffer G0 alpha coverage in replay vs scripted. No src edits.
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
    const O = mod.Object3D;
    window.__p00 = 0; window.__lastCtx = null;
    const origU = O.prototype.updateMatrixWorld;
    O.prototype.updateMatrixWorld = function (force) {
      const r = origU.call(this, force);
      if (this.isPerspectiveCamera) {
        const st = String((new Error()).stack || '');
        if (/updateFrameMatrices/.test(st)) window.__p00 += 1;
        else if (/frameContext/.test(st)) window.__lastCtx = [this.position.x, this.position.y, this.position.z].map((v) => +v.toFixed(5));
      }
      return r;
    };
    let Cls = null;
    for (const k of Object.keys(mod)) {
      const v = mod[k];
      if (typeof v === 'function' && v.prototype && typeof v.prototype.readRenderTargetPixelsAsync === 'function') { Cls = v; break; }
    }
    const proto = Cls.prototype;
    const origRead = proto.readRenderTargetPixelsAsync;
    window.__rawBuf = null; window.__capIdx = null;
    proto.readRenderTargetPixelsAsync = async function (...args) {
      if (window.__capIdx !== null) args[5] = window.__capIdx;
      const buf = await origRead.apply(this, args);
      window.__rawBuf = buf;
      return buf;
    };
  });

  const raw = (signal, capIdx) => page.evaluate(async ([signal, capIdx]) => {
    window.__capIdx = capIdx; window.__rawBuf = null;
    const stats = await window.__P2_RUNTIME.readSignalStats(signal);
    const buf = window.__rawBuf; window.__capIdx = null;
    if (!buf) return { error: 'no buffer', stats };
    const isU8 = buf.BYTES_PER_ELEMENT === 1;
    const u16 = new Uint16Array(buf.buffer ? buf.buffer : buf, buf.byteOffset || 0, (buf.byteLength || buf.length) / 2);
    const u8 = new Uint8Array(buf.buffer ? buf.buffer : buf, buf.byteOffset || 0, buf.byteLength || buf.length);
    const dec = (b) => { const s = (b & 0x8000) ? -1 : 1, ex = (b >> 10) & 0x1f, m = b & 0x3ff;
      if (ex === 0) return s * 2 ** -14 * (m / 1024);
      if (ex === 31) return m ? NaN : s * Infinity;
      return s * 2 ** (ex - 15) * (1 + m / 1024); };
    const pixels = Math.floor((isU8 ? u8.length : u16.length) / 4);
    let nonZero = 0, mx = 0, alphaNonZero = 0;
    for (let i = 0; i < pixels; i += 1) {
      const k = i * 4;
      const r = isU8 ? u8[k] / 255 : dec(u16[k]);
      const g = isU8 ? u8[k + 1] / 255 : dec(u16[k + 1]);
      const a = isU8 ? u8[k + 3] / 255 : dec(u16[k + 3]);
      if (r !== 0 || g !== 0) nonZero += 1;
      if (a !== 0) alphaNonZero += 1;
      mx = Math.max(mx, Math.abs(r), Math.abs(g));
    }
    return { isU8, pixels, rgNonZero: nonZero, alphaNonZero, maxAbs: mx, stats };
  }, [signal, capIdx]);

  const mode = (m) => page.evaluate((m) => window.__P2_RUNTIME.setInputMode(m), m);
  const p00 = () => page.evaluate(() => window.__p00);
  const fi = () => page.evaluate(() => window.__P2_RUNTIME.status().frameIndex);
  const ctxPos = () => page.evaluate(() => window.__lastCtx);
  const stepOne = async () => {
    const c = await p00();
    await page.evaluate(() => window.__P2_RUNTIME.stepFrame());
    await page.waitForFunction((v) => window.__p00 > v, c, { timeout: 30000 });
  };

  const safeRaw = async (signal, capIdx) => {
    try { return await raw(signal, capIdx); } catch (e) { return { error: String(e.message) }; }
  };

  await mode('scripted');
  await page.waitForTimeout(600);
  out.scripted = { vel: await safeRaw('VelocityBuffer', null), g0: await safeRaw('GBuffer', 0) };

  await mode('replay');
  await page.waitForTimeout(600);
  out.replayEarly = { vel: await safeRaw('VelocityBuffer', null), g0: await safeRaw('GBuffer', 0) };

  // Advance unpaused until just before the cut (x ~ 0.35 at frame 299).
  await page.waitForFunction(() => window.__lastCtx && window.__lastCtx[0] > 0.33 && window.__lastCtx[0] < 0.351,
    undefined, { timeout: 120000 });
  await page.evaluate(() => window.__P2_RUNTIME.setPaused(true));
  await page.waitForTimeout(100);
  out.cutBefore = { frameIndex: await fi(), ctx: await ctxPos() };
  out.cutSteps = [];
  for (let i = 0; i < 12; i += 1) {
    await stepOne();
    out.cutSteps.push({ frameIndex: await fi(), ctx: await ctxPos(), vel: await raw('VelocityBuffer', null) });
  }
} catch (e) {
  out.error = String(e.stack ?? e.message);
} finally {
  await browser.close();
}
console.log(JSON.stringify(out, null, 2));
