/**
 * shader-audit: settle why VelocityBuffer is bit-exact zero in REPLAY mode
 * even though the camera moves (runtime-audit R-17). Reads RAW f16 pixels
 * (no 5-decimal rounding) for live / scripted / replay, and records the
 * camera position timeline. No src edits.
 */
import { chromium } from 'playwright-core';
const URL = process.env.P2_URL ?? 'http://127.0.0.1:5189/';
const CHROME = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const FLAGS = ['--enable-unsafe-webgpu', '--no-sandbox'];
const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: FLAGS });
const out = { url: URL, readings: [] };
try {
  const page = await browser.newPage({ viewport: { width: 960, height: 540 }, deviceScaleFactor: 1 });
  page.on('pageerror', (e) => { (out.pageErrors ??= []).push(String(e.message)); });
  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().phase === 'ready', undefined, { timeout: 180000 });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().frameIndex >= 15, undefined, { timeout: 120000 });

  // Capture-patch: stash the raw readback buffer each time readSignalStats runs.
  await page.evaluate(async () => {
    const names = performance.getEntriesByType('resource').map((e) => e.name);
    const url = names.find((n) => /three_webgpu/i.test(n));
    const mod = await import(url);
    let Cls = null;
    for (const k of Object.keys(mod)) {
      const v = mod[k];
      if (typeof v === 'function' && v.prototype && typeof v.prototype.readRenderTargetPixelsAsync === 'function') { Cls = v; break; }
    }
    const proto = Cls.prototype;
    window.__origRead = proto.readRenderTargetPixelsAsync;
    window.__rawBuf = null;
    proto.readRenderTargetPixelsAsync = async function (...args) {
      const buf = await window.__origRead.apply(this, args);
      window.__rawBuf = buf;
      return buf;
    };
  });

  const dec = `(b)=>{const s=(b&0x8000)?-1:1,e=(b>>10)&0x1f,m=b&0x3ff;
    if(e===0)return s*2**-14*(m/1024); if(e===31)return m?NaN:s*Infinity;
    return s*2**(e-15)*(1+m/1024);}`;

  const rawVel = (label) => page.evaluate(async ([label, decSrc]) => {
    const dec = eval(decSrc);
    window.__rawBuf = null;
    await window.__P2_RUNTIME.readSignalStats('VelocityBuffer');
    const buf = window.__rawBuf;
    const u16 = new Uint16Array(buf.buffer, buf.byteOffset, buf.byteLength / 2);
    const pixels = u16.length / 4;
    let nonZero = 0, negative = 0, rLo = Infinity, rHi = -Infinity, gLo = Infinity, gHi = -Infinity;
    let tiny = 0; // |v| in [1e-7, 1e-3]
    let rAbsMax = 0;
    for (let i = 0; i < pixels; i += 1) {
      const k = i * 4, r = dec(u16[k]), g = dec(u16[k + 1]);
      if (r !== 0 || g !== 0) nonZero += 1;
      if (r < 0 || g < 0) negative += 1;
      if (r < rLo) rLo = r; if (r > rHi) rHi = r;
      if (g < gLo) gLo = g; if (g > gHi) gHi = g;
      const a = Math.abs(r); if (a > rAbsMax) rAbsMax = a;
      if ((a > 1e-7 && a < 1e-3) || (Math.abs(g) > 1e-7 && Math.abs(g) < 1e-3)) tiny += 1;
    }
    return { label, pixels, nonZero, negative, tinySubMilli: tiny,
      rRange: [rLo, rHi], gRange: [gLo, gHi], rAbsMax,
      cam: window.__P2_RUNTIME.status().camera.position };
  }, [label, dec]);

  const wait = (ms) => page.waitForTimeout(ms);

  // --- live static ---
  await wait(700);
  out.readings.push(await rawVel('live-static'));

  // --- scripted (1m alternating jumps) ---
  await page.evaluate(() => window.__P2_RUNTIME.setInputMode('scripted'));
  await wait(900);
  out.readings.push(await rawVel('scripted'));

  // --- replay (interpolated ~0.0012 m/frame, cut at replay frame 300) ---
  await page.evaluate(() => window.__P2_RUNTIME.setInputMode('replay'));
  await wait(1200);
  out.readings.push(await rawVel('replay-early'));
  // sample camera position over time to prove it is moving
  out.cameraTimeline = [];
  for (let i = 0; i < 10; i += 1) {
    await wait(180);
    out.cameraTimeline.push(await page.evaluate(() => window.__P2_RUNTIME.status().camera.position));
  }
  out.readings.push(await rawVel('replay-after-timeline'));

  // --- sweep many frames with stepFrame to try to catch the authored cut ---
  await page.evaluate(() => window.__P2_RUNTIME.setPaused(true));
  await wait(200);
  let best = null;
  let nonzeroFrames = 0;
  for (let i = 0; i < 120; i += 1) {
    await page.evaluate(() => window.__P2_RUNTIME.stepFrame());
    await wait(45);
    const s = await page.evaluate(async () => {
      window.__rawBuf = null;
      await window.__P2_RUNTIME.readSignalStats('VelocityBuffer');
      const buf = window.__rawBuf;
      const u16 = new Uint16Array(buf.buffer, buf.byteOffset, buf.byteLength / 2);
      // cheap: count non-zero R/G among a strided sample of 20000 pixels
      let nz = 0, mx = 0;
      const step = Math.max(1, Math.floor((u16.length / 4) / 20000));
      for (let p = 0; p < u16.length / 4; p += step) {
        const k = p * 4;
        const r = u16[k], g = u16[k + 1];
        if (r !== 0 || g !== 0) nz += 1;
        if ((r & 0x7fff) > mx) mx = r & 0x7fff;
      }
      return { nz, mx, cam: window.__P2_RUNTIME.status().camera.position };
    });
    if (s.nz > 0) nonzeroFrames += 1;
    if (!best || s.nz > best.nz) best = { i, ...s };
  }
  out.sweep = { frames: 120, nonzeroFrames, best };
  await page.evaluate(() => window.__P2_RUNTIME.setPaused(false));
} catch (e) {
  out.error = String(e.stack ?? e.message);
} finally {
  await browser.close();
}
console.log(JSON.stringify(out, null, 2));
