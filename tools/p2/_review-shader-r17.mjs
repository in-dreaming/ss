/**
 * shader-audit: R-17 root cause. Capture the actual prevVP rows that
 * updateFrameMatrices() uploads, the camera pose at frameContext vs P00,
 * and the expected centre-pixel cameraMotion, then compare with raw f16
 * VelocityBuffer pixels. Replay vs scripted, plus the authored camera cut
 * at replay frame 300. No src edits.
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

  const patched = await page.evaluate(async () => {
    const names = performance.getEntriesByType('resource').map((e) => e.name);
    const url = names.find((n) => /three_webgpu/i.test(n)) ?? names.find((n) => /three\.webgpu/i.test(n));
    const mod = await import(url);
    const O = mod.Object3D, M = mod.Matrix4;
    window.__M4 = M;
    window.__cam = null;
    window.__log = [];
    const push = (e) => {
      window.__log.push(e);
      if (window.__log.length > 900) window.__log.shift();
    };
    const origU = O.prototype.updateMatrixWorld;
    O.prototype.updateMatrixWorld = function (force) {
      const r = origU.call(this, force);
      if (this.isPerspectiveCamera) {
        window.__cam = this;
        const st = String((new Error()).stack || '');
        const where = /updateFrameMatrices/.test(st) ? 'P00' : /frameContext/.test(st) ? 'ctx' : 'other';
        push({ k: 'cam', where,
          pos: [this.position.x, this.position.y, this.position.z].map((v) => +v.toFixed(5)) });
      }
      return r;
    };
    const origInv = M.prototype.invert;
    window.__origInv = origInv;
    M.prototype.invert = function () {
      const before = Array.from(this.elements);
      const st = String((new Error()).stack || '');
      const p00 = /updateFrameMatrices/.test(st);
      const r = origInv.call(this);
      if (p00 && window.__cam) {
        const cam = window.__cam;
        const cur = cam.matrixWorld.elements, proj = cam.projectionMatrix.elements;
        const l1 = before.reduce((a, v, i) => a + Math.abs(v - cur[i]), 0);
        // prevVP = projection * inverse(before) * cameraWorld ; `this` is inverse(before)
        const prevVP = new M().multiplyMatrices(cam.projectionMatrix, this).multiply(cam.matrixWorld);
        const e = prevVP.elements;
        const l1v = e.reduce((a, v, i) => a + Math.abs(v - proj[i]), 0);
        const motion = (d) => {
          const cx = e[8] * (-d) + e[12], cy = e[9] * (-d) + e[13], cw = e[11] * (-d) + e[15];
          const w = cw === 0 ? 1e-4 : cw;
          return +Math.hypot(0.5 - (cx / w * 0.5 + 0.5), 0.5 - (cy / w * 0.5 + 0.5)).toFixed(7);
        };
        push({ k: 'inv', l1: +l1.toFixed(6), l1v: +l1v.toFixed(6),
          prevT: before.slice(12, 15).map((v) => +v.toFixed(5)),
          curT: Array.from(cur).slice(12, 15).map((v) => +v.toFixed(5)),
          motion: [motion(1), motion(3), motion(10)] });
      }
      return r;
    };

    // raw f16 readback of VelocityBuffer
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
    return { url, cls: Cls.name };
  });
  out.patch = patched;

  const velStats = () => page.evaluate(async () => {
    window.__rawBuf = null;
    await window.__P2_RUNTIME.readSignalStats('VelocityBuffer');
    const buf = window.__rawBuf;
    if (!buf) return { error: 'no buffer' };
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
    return { pixels, nonZero, maxAbs: mx };
  });

  const grabLog = (n) => page.evaluate((n) => {
    const log = window.__log.slice(-n);
    return {
      cams: log.filter((e) => e.k === 'cam' && e.where !== 'other'),
      invs: log.filter((e) => e.k === 'inv'),
    };
  }, n);
  const clearLog = () => page.evaluate(() => { window.__log = []; });
  const mode = (m) => page.evaluate((m) => window.__P2_RUNTIME.setInputMode(m), m);
  const wait = (ms) => page.waitForTimeout(ms);

  await mode('scripted');
  await clearLog(); await wait(700);
  out.scripted = { ...(await grabLog(80)), vel: await velStats() };

  await mode('replay');
  await clearLog(); await wait(700);
  out.replayEarly = { ...(await grabLog(80)), vel: await velStats() };

  // Let replay run until the authored camera cut (frame 300, x ~ -0.8) appears.
  await clearLog();
  await page.waitForFunction(() => window.__log.some((e) => e.k === 'cam' && e.where === 'ctx' && e.pos[0] < -0.5),
    undefined, { timeout: 120000 });
  await wait(200);
  out.replayCut = { ...(await grabLog(160)), vel: await velStats() };
} catch (e) {
  out.error = String(e.stack ?? e.message);
} finally {
  await browser.close();
}
console.log(JSON.stringify(out, null, 2));
