/**
 * shader-audit read-only GPU probe. Never mutates src/, never writes shared
 * reports. Prints signal stats for all FrameSignals under a few configs and
 * checks for dead / constant / unit-mismatched signals.
 */
import path from 'node:path';
import { chromium } from 'playwright-core';
import { ROOT } from '../cook/util.mjs';

const URL = process.env.P2_URL ?? 'http://127.0.0.1:5189/';
const CHROME = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const FLAGS = ['--enable-unsafe-webgpu', '--no-sandbox'];

const SIGNALS = [
  'GBuffer', 'FroxelInject', 'FroxelGrid', 'ShadowDepth', 'VelocityBuffer',
  'TransparentAccum', 'AOFilteredDepth', 'ConservativeHiZ',
  'History', 'GIHistory',
  'DirectDiffuseIrradiance', 'DirectSpecularRadiance', 'SourceRadiance',
  'DirectionalRadiance', 'IndirectDiffuseIrradiance', 'IndirectSpecularRadiance',
  'ReflectionSourceHDR', 'ClearOpaqueHDR', 'FogPrefix', 'FoggedHDR', 'FinalHDR',
];

const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: FLAGS });
const out = { url: URL, phases: {} };
try {
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
  page.on('pageerror', (e) => { (out.pageErrors ??= []).push(String(e.message)); });
  page.on('console', (m) => {
    if (m.type() === 'error') (out.consoleErrors ??= []).push(m.text());
  });
  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().phase === 'ready', undefined, { timeout: 180000 });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().frameIndex >= 10, undefined, { timeout: 120000 });

  const readAll = () => page.evaluate(async (signals) => {
    const r = {};
    for (const s of signals) r[s] = await window.__P2_RUNTIME.readSignalStats(s);
    return r;
  }, SIGNALS);

  const patch = (part, value) => page.evaluate(([p, v]) => {
    const api = window.__P2_RUNTIME;
    const c = api.getConfig();
    api.setConfig({ ...c, [p]: { ...c[p], ...v } });
  }, [part, value]);

  const wait = (ms) => page.waitForTimeout(ms);

  // ---- Phase A: default config (strict_screen) --------------------------
  await wait(800);
  out.phases.default = await readAll();

  // ---- Phase B: multi-frame stability + velocity constant offset --------
  const frames = [];
  for (let i = 0; i < 6; i += 1) {
    await wait(350);
    frames.push(await page.evaluate(async () => ({
      v: await window.__P2_RUNTIME.readSignalStats('VelocityBuffer'),
      f: await window.__P2_RUNTIME.readSignalStats('FinalHDR'),
      h: await window.__P2_RUNTIME.readSignalStats('History'),
      gi: await window.__P2_RUNTIME.readSignalStats('IndirectDiffuseIrradiance'),
    })));
  }
  out.phases.stability = frames.map((x) => ({
    velocityMean: x.v.mean, velocityMax: x.v.max,
    finalMean: x.f.mean, historyMean: x.h.mean, giMean: x.gi.mean,
  }));

  // ---- Phase C: presentation + env specular fallback --------------------
  await page.evaluate(() => {
    const api = window.__P2_RUNTIME;
    const c = api.getConfig();
    api.setConfig({
      ...c,
      inputMode: 'presentation',
      lighting: { ...c.lighting, environmentDiffuse: true, environmentSpecular: true },
      reflection: { ...c.reflection, fallback: 'environment' },
      transport: { ...c.transport, missPolicy: 'environment_fallback' },
    });
  });
  await wait(1000);
  out.phases.presentation = await readAll();
  await page.evaluate(() => window.__P2_RUNTIME.setEnvironmentPreset('studio_small_09_1k'));
  await wait(1200);
  out.phases.presentationEnv = await readAll();

  // ---- Phase D: debug views ---------------------------------------------
  const debugSignals = [null, 'FinalHDR', 'DirectDiffuseIrradiance', 'FogPrefix',
    'VelocityBuffer', 'AOFilteredDepth', 'ConservativeHiZ', 'IndirectSpecularRadiance',
    'ShadowDepth', 'FroxelGrid', 'TransparentAccum', 'GBuffer'];
  out.debug = {};
  const CAP = path.join(ROOT, 'reports', 'p2', 'captures');
  for (const sig of debugSignals) {
    await page.evaluate((s) => window.__P2_RUNTIME.setDebugSignal(s), sig);
    await wait(500);
    const file = path.join(CAP, `_review-shader-debug-${sig ?? 'normal'}.png`);
    await page.locator('#viewport canvas').screenshot({ path: file });
    // sharp-free average via canvas readback inside the page
    const avg = await page.evaluate(() => {
      const cv = document.querySelector('#viewport canvas');
      const tmp = document.createElement('canvas');
      tmp.width = 64; tmp.height = 40;
      const g = tmp.getContext('2d');
      g.drawImage(cv, 0, 0, 64, 40);
      const d = g.getImageData(0, 0, 64, 40).data;
      let r = 0, gg = 0, b = 0;
      for (let i = 0; i < d.length; i += 4) { r += d[i]; gg += d[i + 1]; b += d[i + 2]; }
      const n = d.length / 4;
      return [r / n, gg / n, b / n].map((v) => Math.round(v * 100) / 100);
    });
    out.debug[sig ?? 'normal'] = avg;
  }
  await page.evaluate(() => window.__P2_RUNTIME.setDebugSignal(null));
} catch (e) {
  out.error = String(e.stack ?? e.message);
} finally {
  await browser.close();
}

console.log(JSON.stringify(out, null, 2));
