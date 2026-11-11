/**
 * One-off diagnostic: under the PCF isolation config, find WHICH FrameSignal
 * still varies frame-to-frame. Run with P2_URL set and a live dev server.
 * Read-only: writes only reports/p2/reviews/_lead-framevar.json.
 */
import { chromium } from 'playwright-core';
import { ROOT, writeJson } from '../cook/util.mjs';
import path from 'node:path';

const URL = process.env.P2_URL ?? 'http://127.0.0.1:5191/';
const CHROME = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const SIGNALS = [
  'GBuffer', 'AOFilteredDepth', 'ConservativeHiZ', 'ShadowDepth', 'VelocityBuffer',
  'SourceRadiance', 'DirectionalRadiance', 'IndirectDiffuseIrradiance',
  'ReflectionSourceHDR', 'IndirectSpecularRadiance', 'DirectDiffuseIrradiance',
  'DirectSpecularRadiance', 'ClearOpaqueHDR', 'FogPrefix', 'FroxelGrid',
  'FroxelInject', 'FoggedHDR', 'FinalHDR', 'TransparentAccum', 'History', 'GIHistory',
];

const browser = await chromium.launch({
  executablePath: CHROME, headless: true,
  args: ['--enable-unsafe-webgpu', '--no-sandbox'],
});
const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
const errs = [];
page.on('pageerror', (e) => errs.push(String(e.message)));
page.on('console', (m) => { if (m.type() === 'error') errs.push(m.text()); });
await page.goto(URL, { waitUntil: 'domcontentloaded' });
await page.waitForFunction(() => window.__P2_RUNTIME?.status().phase === 'ready', undefined, { timeout: 180000 });
await page.waitForFunction(() => window.__P2_RUNTIME?.status().frameIndex >= 8, undefined, { timeout: 120000 });

const patch = (part, value) => page.evaluate(([p, v]) => {
  const api = window.__P2_RUNTIME;
  const c = api.getConfig();
  api.setConfig({ ...c, [p]: { ...c[p], ...v } });
}, [part, value]);

async function isolation(withBlack) {
  await patch('transport', { backend: 'none' });
  await patch('reflection', { enabled: false });
  await patch('post', { taa: false });
  await patch('fsss', { enabled: false });
  if (withBlack) {
    await page.evaluate(async () => { await window.__P2_RUNTIME.setEnvironmentPreset('black'); });
  }
  await page.waitForTimeout(700);
}

const step = async () => {
  const before = await page.evaluate(() => {
    const a = window.__P2_RUNTIME; a.setPaused(true); return a.status().frameIndex;
  });
  await page.evaluate(() => window.__P2_RUNTIME.stepFrame());
  await page.waitForFunction((prev) => {
    const a = window.__P2_RUNTIME; a.setPaused(true); return a.status().frameIndex > prev;
  }, before, { timeout: 15000 });
};

const readAll = () => page.evaluate(async (list) => {
  const out = {};
  for (const s of list) {
    try { out[s] = await window.__P2_RUNTIME.readSignalStats(s); }
    catch (e) { out[s] = { error: String(e) }; }
  }
  return out;
}, SIGNALS);

const spread = (frames, signal) => {
  const vals = frames.map((f) => f[signal]).filter((v) => v && !v.error);
  if (vals.length < 2) return null;
  const deltas = [0, 1, 2, 3].map((c) => {
    const means = vals.map((v) => v.mean[c]);
    return Math.max(...means) - Math.min(...means);
  });
  return { meanSpread: deltas, maxL1: Math.max(...deltas) };
};

const result = { checkedAtUTC: new Date().toISOString(), url: URL, runs: {}, errors: errs };
for (const mode of ['isolated-no-black', 'isolated-black']) {
  // reset to a known presentation baseline between modes
  await page.evaluate(() => {
    const a = window.__P2_RUNTIME;
    const c = a.getConfig();
    a.setConfig({
      ...c,
      inputMode: 'presentation',
      transport: { ...c.transport, backend: 'ssilvb' },
      reflection: { ...c.reflection, enabled: true, fallback: 'environment' },
      post: { ...c.post, taa: true },
      fsss: { ...c.fsss, enabled: true },
      lighting: { ...c.lighting, environmentDiffuse: true, environmentSpecular: true },
    });
  });
  await page.evaluate(async () => { await window.__P2_RUNTIME.setEnvironmentPreset('gradient_sky'); });
  await page.evaluate(() => window.__P2_RUNTIME.setPaused(false));
  await page.waitForTimeout(700);
  await isolation(mode === 'isolated-black');
  await page.evaluate(() => window.__P2_RUNTIME.setPaused(true));
  const frames = [];
  for (let i = 0; i < 4; i += 1) {
    await step();
    frames.push(await readAll());
  }
  const perSignal = {};
  for (const s of SIGNALS) perSignal[s] = spread(frames, s);
  result.runs[mode] = {
    frameIndices: frames.map((f) => f.GBuffer?.width ?? null),
    perSignal,
    varying: Object.entries(perSignal)
      .filter(([, v]) => v && v.maxL1 > 1e-6)
      .map(([k, v]) => ({ signal: k, maxL1: v.maxL1, meanSpread: v.meanSpread }))
      .sort((a, b) => b.maxL1 - a.maxL1),
  };
}
await page.evaluate(() => window.__P2_RUNTIME.setPaused(false));
await writeJson(path.join(ROOT, 'reports/p2/reviews/_lead-framevar.json'), result);
for (const [mode, r] of Object.entries(result.runs)) {
  console.log(`\n=== ${mode} ===`);
  console.log('varying signals:', JSON.stringify(r.varying.slice(0, 12), null, 1));
}
console.log('errors:', JSON.stringify(errs));
await browser.close();
