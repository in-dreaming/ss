/**
 * shader-audit: dump RAW f16 pixels of VelocityBuffer (static + moving) and
 * GBuffer attachment 3, to settle whether P03's objectMotion (-0.02) ever
 * reaches the buffer. Patches readRenderTargetPixelsAsync to capture the raw
 * buffer; no src edits.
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

  // Install capture patch on the live renderer class.
  const info = await page.evaluate(async () => {
    const names = performance.getEntriesByType('resource').map((e) => e.name);
    const url = names.find((n) => /three_webgpu/i.test(n)) ?? names.find((n) => /three\.webgpu/i.test(n));
    const mod = await import(url);
    let Cls = null;
    for (const k of Object.keys(mod)) {
      const v = mod[k];
      if (typeof v === 'function' && v.prototype && typeof v.prototype.readRenderTargetPixelsAsync === 'function') { Cls = v; break; }
    }
    const proto = Cls.prototype;
    window.__origRead = proto.readRenderTargetPixelsAsync;
    window.__rawBuf = null;
    window.__capIdx = null;
    proto.readRenderTargetPixelsAsync = async function (...args) {
      if (window.__capIdx !== null) args[5] = window.__capIdx;
      const buf = await window.__origRead.apply(this, args);
      window.__rawBuf = buf;
      return buf;
    };
    return { url, cls: Cls.name };
  });
  out.patch = info;

  const dump = (label, signal, capIdx) => page.evaluate(async ([label, signal, capIdx]) => {
    window.__capIdx = capIdx;
    window.__rawBuf = null;
    await window.__P2_RUNTIME.readSignalStats(signal);
    const buf = window.__rawBuf;
    window.__capIdx = null;
    if (!buf) return { label, error: 'no buffer captured' };
    const isU16 = buf.BYTES_PER_ELEMENT === 2 || (buf.buffer && !ArrayBuffer.isView(buf));
    // HalfFloat targets come back as Uint16Array; UNORM8 as Uint8Array.
    const u16 = new Uint16Array(buf.buffer ? buf.buffer : buf, buf.byteOffset || 0,
      (buf.byteLength || buf.length) / 2);
    const u8 = new Uint8Array(buf.buffer ? buf.buffer : buf, buf.byteOffset || 0,
      buf.byteLength || buf.length);
    const half = (buf.BYTES_PER_ELEMENT === 2) || (buf.length && buf.length % 4 === 0 && buf.BYTES_PER_ELEMENT !== 1);
    const dec = (b) => { const s = (b & 0x8000) ? -1 : 1, e = (b >> 10) & 0x1f, m = b & 0x3ff;
      if (e === 0) return s * 2 ** -14 * (m / 1024);
      if (e === 31) return m ? NaN : s * Infinity;
      return s * 2 ** (e - 15) * (1 + m / 1024); };
    // Determine pixel count from known 960x540 render targets (or froxel/gbuffer).
    const pixels = Math.floor((half ? u16.length : u8.length) / 4);
    let nonZero = 0, negative = 0, rLo = Infinity, rHi = -Infinity, gLo = Infinity, gHi = -Infinity;
    const sample = [];
    for (let i = 0; i < pixels; i += 1) {
      const k = i * 4;
      const r = half ? dec(u16[k]) : u8[k] / 255;
      const g = half ? dec(u16[k + 1]) : u8[k + 1] / 255;
      if (r !== 0 || g !== 0) nonZero += 1;
      if (r < 0 || g < 0) negative += 1;
      if (r < rLo) rLo = r; if (r > rHi) rHi = r;
      if (g < gLo) gLo = g; if (g > gHi) gHi = g;
      if (i < 6) sample.push([r, g, half ? dec(u16[k + 2]) : u8[k + 2] / 255, half ? dec(u16[k + 3]) : u8[k + 3] / 255]);
    }
    return { label, signal, capIdx, half, byteLen: buf.byteLength || buf.length,
      pixels, nonZero, negative, rRange: [rLo, rHi], gRange: [gLo, gHi], sample };
  }, [label, signal, capIdx]);

  out.dumps = [];
  out.dumps.push(await dump('static VelocityBuffer', 'VelocityBuffer', null));
  out.dumps.push(await dump('static GBuffer G3 (attachment 3)', 'GBuffer', 3));
  out.dumps.push(await dump('static GBuffer G0 (attachment 0)', 'GBuffer', 0));
  await page.evaluate(() => window.__P2_RUNTIME.setInputMode('scripted'));
  await page.waitForTimeout(900);
  out.dumps.push(await dump('moving VelocityBuffer', 'VelocityBuffer', null));
} catch (e) {
  out.error = String(e.stack ?? e.message);
} finally {
  await browser.close();
}
console.log(JSON.stringify(out, null, 2));
