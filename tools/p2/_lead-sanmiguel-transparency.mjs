/**
 * One-off diagnostic (read-only): identify the source of the white angular
 * polygons in the San Miguel presentation render. Captures the raw canvas for
 * Final / TransparentAccum / GBuffer debug views plus GPU signal stats.
 * Run with the Vite dev server on 127.0.0.1:5189.
 */
import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { chromium } from 'playwright-core';
import { ROOT } from '../cook/util.mjs';

const URL = process.env.P2_URL ?? 'http://127.0.0.1:5189/';
const CHROME = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const OUT = path.join(ROOT, 'reports', 'p2', 'captures');

const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: ['--enable-unsafe-webgpu', '--no-sandbox'] });
const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
await mkdir(OUT, { recursive: true });

async function capture(name) {
  let url = '';
  for (let i = 0; i < 5; i += 1) {
    await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
    url = await page.evaluate(() => window.__P2_RUNTIME.captureImage());
    if (typeof url === 'string' && url.startsWith('data:image/png;base64,') && (url.split(',')[1]?.length ?? 0) > 100) break;
  }
  if (!url.startsWith('data:image/png;base64,')) throw new Error(`empty capture for ${name}`);
  const file = path.join(OUT, `_lead-sm-${name}.png`);
  await writeFile(file, Buffer.from(url.split(',')[1], 'base64'));
  return file;
}

try {
  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().phase === 'ready', undefined, { timeout: 180_000 });
  await page.evaluate(async () => { await window.__P2_RUNTIME.setScene('san_miguel_web'); });
  await page.waitForFunction(
    () => window.__P2_RUNTIME.status().log.some((l) => l.includes('scene san_miguel_web:')),
    undefined, { timeout: 180_000 },
  );
  await page.evaluate(() => {
    const api = window.__P2_RUNTIME;
    const c = api.getConfig();
    api.setConfig({
      ...c, inputMode: 'presentation',
      lighting: { ...c.lighting, environmentDiffuse: true, environmentSpecular: true },
      reflection: { ...c.reflection, fallback: 'environment' },
    });
    api.setEnvironmentPreset('studio_small_09_1k');
  });
  await page.waitForTimeout(3000);

  const stats = {};
  for (const signal of ['TransparentAccum', 'GBuffer', 'FoggedHDR']) {
    try { stats[signal] = await page.evaluate((s) => window.__P2_RUNTIME.readSignalStats(s), signal); }
    catch (e) { stats[signal] = { error: String(e) }; }
  }
  const files = {};
  files.final = await capture('final');
  const SIGNALS = [
    'GBuffer', 'ShadowDepth', 'DirectDiffuseIrradiance', 'DirectSpecularRadiance',
    'SourceRadiance', 'IndirectDiffuseIrradiance', 'ReflectionSourceHDR',
    'IndirectSpecularRadiance', 'ClearOpaqueHDR', 'FogPrefix', 'FoggedHDR',
    'FinalHDR', 'TransparentAccum', 'VelocityBuffer',
  ];
  for (const signal of SIGNALS) {
    await page.evaluate((s) => window.__P2_RUNTIME.setDebugSignal(s), signal);
    await page.waitForTimeout(350);
    files[signal] = await capture(signal);
  }
  await page.evaluate(() => window.__P2_RUNTIME.setDebugSignal(null));

  // A/B: outdoor heavy scene should use the analytic sky, not an indoor
  // studio HDRI whose bright light panels become flat white sky shards.
  await page.evaluate(() => window.__P2_RUNTIME.setEnvironmentPreset('gradient_sky'));
  await page.waitForTimeout(2500);
  files.gradientSky = await capture('final-gradient-sky');

  // Read all four MRT attachments: G3.a is 1 for geometry / 0 for clear (sky),
  // so it is a candidate for an unambiguous geometry mask.
  const attachments = await page.evaluate(async () => {
    const names = performance.getEntriesByType('resource').map((e) => e.name);
    const url = names.find((n) => /three_webgpu/i.test(n)) ?? names.find((n) => /three\.webgpu|three\.core/i.test(n));
    if (!url) return { error: 'three/webgpu module URL not found' };
    const mod = await import(url);
    let Cls = null;
    for (const k of Object.keys(mod)) {
      const v = mod[k];
      if (typeof v === 'function' && v.prototype && typeof v.prototype.readRenderTargetPixelsAsync === 'function') { Cls = v; break; }
    }
    if (!Cls) return { error: 'renderer class not found' };
    const proto = Cls.prototype;
    const desc = Object.getOwnPropertyDescriptor(proto, 'readRenderTargetPixelsAsync');
    const original = proto.readRenderTargetPixelsAsync;
    let idx = 0;
    proto.readRenderTargetPixelsAsync = function (...args) { args[5] = idx; return original.apply(this, args); };
    const out = {};
    try {
      for (const i of [0, 1, 2, 3]) { idx = i; out[`g${i}`] = await window.__P2_RUNTIME.readSignalStats('GBuffer'); }
    } catch (e) { out.error = String(e); }
    finally {
      if (desc) Object.defineProperty(proto, 'readRenderTargetPixelsAsync', desc);
      else delete proto.readRenderTargetPixelsAsync;
    }
    return out;
  });

  await writeFile(path.join(ROOT, 'reports', 'p2', 'reviews', '_lead-sm-transparency.json'),
    `${JSON.stringify({ files, stats, attachments, status: await page.evaluate(() => window.__P2_RUNTIME.status().sceneId) }, null, 2)}\n`);
  console.log(JSON.stringify({ attachments, stats }, null, 2));
} finally {
  await browser.close();
}
