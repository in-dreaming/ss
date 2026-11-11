/**
 * shader-audit: read GBuffer MRT attachments 0..3 directly by patching the
 * renderer's readRenderTargetPixelsAsync textureIndex at runtime (no src edits).
 * Goal: determine what G3 actually contains, whether VelocityBuffer is really
 * written, and whether P15 reprojection is a no-op.
 */
import { chromium } from 'playwright-core';

const URL = process.env.P2_URL ?? 'http://127.0.0.1:5189/';
const CHROME = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const FLAGS = ['--enable-unsafe-webgpu', '--no-sandbox'];

const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: FLAGS });
const out = { url: URL };
try {
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
  page.on('pageerror', (e) => { (out.pageErrors ??= []).push(String(e.message)); });
  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().phase === 'ready', undefined, { timeout: 180000 });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().frameIndex >= 10, undefined, { timeout: 120000 });

  // 1. Locate the ACTUAL loaded three/webgpu module URL and import that exact
  //    instance so prototype patching affects the live renderer.
  const modInfo = await page.evaluate(async () => {
    const names = performance.getEntriesByType('resource').map((e) => e.name);
    const three = names.filter((n) => /three_webgpu|three\.webgpu|three\.core/i.test(n));
    let url = three.find((n) => /three_webgpu/i.test(n)) ?? three[0] ?? null;
    let mod = null, err = null, cls = null, methodOn = null;
    if (url) {
      try {
        mod = await import(url);
        for (const k of Object.keys(mod)) {
          const v = mod[k];
          if (typeof v === 'function' && v.prototype
              && typeof v.prototype.readRenderTargetPixelsAsync === 'function') {
            cls = k;
            methodOn = Object.getOwnPropertyDescriptor(v.prototype, 'readRenderTargetPixelsAsync')
              ? 'own' : 'inherited';
            break;
          }
        }
      } catch (e) { err = String(e); }
    }
    return { threeUrls: three.slice(0, 8), url, exportsHasRenderer: !!mod?.WebGPURenderer,
      cls, methodOn, err, argLength: cls ? mod[cls].prototype.readRenderTargetPixelsAsync.length : null };
  });
  out.module = modInfo;

  // 2. Patch textureIndex -> idx, read GBuffer via readSignalStats (which
  //    decodes UNORM8 as u8/255, correct for all four GBuffer attachments).
  const readAttachments = await page.evaluate(async (info) => {
    const url = info.url;
    const mod = await import(url);
    let Cls = null;
    for (const k of Object.keys(mod)) {
      const v = mod[k];
      if (typeof v === 'function' && v.prototype
          && typeof v.prototype.readRenderTargetPixelsAsync === 'function') { Cls = v; break; }
    }
    if (!Cls) return { error: 'renderer class not found in module' };
    const proto = Cls.prototype;
    const desc = Object.getOwnPropertyDescriptor(proto, 'readRenderTargetPixelsAsync');
    const original = proto.readRenderTargetPixelsAsync;
    window.__patchHits = 0;
    let idx = 0;
    proto.readRenderTargetPixelsAsync = function (...args) {
      window.__patchHits += 1;
      args[5] = idx; // force textureIndex (arg #6)
      return original.apply(this, args);
    };
    const results = {};
    try {
      for (const i of [0, 1, 2, 3]) {
        idx = i;
        results['g' + i] = await window.__P2_RUNTIME.readSignalStats('GBuffer');
      }
    } finally {
      // restore exactly: own -> put descriptor back, inherited -> delete own
      if (desc) Object.defineProperty(proto, 'readRenderTargetPixelsAsync', desc);
      else delete proto.readRenderTargetPixelsAsync;
    }
    return { hits: window.__patchHits, results };
  }, modInfo);
  out.attachments = readAttachments;

  // 3. Sanity: after restore, GBuffer read must go back to attachment 0 (G0).
  out.afterRestore = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('GBuffer'));

  // 4. Velocity / history / fogged in static scene (reprojection check).
  out.static = await page.evaluate(async () => ({
    vel: await window.__P2_RUNTIME.readSignalStats('VelocityBuffer'),
    hist: await window.__P2_RUNTIME.readSignalStats('History'),
    fogged: await window.__P2_RUNTIME.readSignalStats('FoggedHDR'),
    final: await window.__P2_RUNTIME.readSignalStats('FinalHDR'),
  }));

  // 5. Moving camera -> velocity non-zero, history vs fogged diverge?
  await page.evaluate(() => window.__P2_RUNTIME.setInputMode('scripted'));
  await page.waitForTimeout(900);
  out.moving = await page.evaluate(async () => ({
    vel: await window.__P2_RUNTIME.readSignalStats('VelocityBuffer'),
    hist: await window.__P2_RUNTIME.readSignalStats('History'),
    fogged: await window.__P2_RUNTIME.readSignalStats('FoggedHDR'),
    final: await window.__P2_RUNTIME.readSignalStats('FinalHDR'),
  }));
} catch (e) {
  out.error = String(e.stack ?? e.message);
} finally {
  await browser.close();
}
console.log(JSON.stringify(out, null, 2));
