import { mkdir } from 'node:fs/promises';
import path from 'node:path';
import { chromium } from 'playwright-core';
import sharp from 'sharp';
import { ROOT, writeJson } from '../cook/util.mjs';

/**
 * P3 rendering-correctness regression on real Chrome/WebGPU hardware.
 * Start the Vite dev server first: `pnpm dev` (port 5189).
 *
 * Screenshots alone cannot catch unit errors: three r187 used to overwrite
 * every fullscreen pass's alpha with 1.0, which silently destroyed fog
 * transmittance and inflated the froxel blue scatter ~10x while still
 * producing a plausible-looking image. These assertions read the semantic
 * GPU signals back and check their numeric contracts.
 */
const URL = process.env.P2_URL ?? 'http://127.0.0.1:5189/';
const CHROME = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const FLAGS = ['--enable-unsafe-webgpu', '--no-sandbox'];
const OUT = path.join(ROOT, 'reports', 'p2');
const CAPTURES = path.join(OUT, 'captures');

const checks = [];
const errors = [];
const evidence = {};
const check = (name, ok, detail = '') => checks.push({ name, ok: ok === true, detail });
const pushError = (message) => {
  if (/favicon\.ico/.test(message)) return;
  errors.push(message);
};

const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: FLAGS });
const SIGNALS = [
  'GBuffer', 'FogPrefix', 'FroxelGrid', 'FroxelInject',
  'DirectionalRadiance', 'IndirectDiffuseIrradiance', 'ClearOpaqueHDR',
  'FoggedHDR', 'FinalHDR', 'History', 'GIHistory',
];

try {
  await mkdir(CAPTURES, { recursive: true });
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
  page.on('pageerror', (error) => pushError(`pageerror: ${error.message}`));
  page.on('console', (message) => {
    if (message.type() !== 'error') return;
    const text = message.text();
    if (/GPUValidationError|WebGPU GPUValidationError/.test(text)) pushError(`gpu: ${text}`);
    else pushError(`console: ${text}`);
  });

  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(
    () => window.__P2_RUNTIME?.status().phase === 'ready',
    undefined, { timeout: 180_000 },
  );
  await page.waitForFunction(
    () => window.__P2_RUNTIME?.status().frameIndex >= 8,
    undefined, { timeout: 120_000 },
  );

  const readAll = () => page.evaluate(async (signals) => {
    const out = {};
    for (const signal of signals) out[signal] = await window.__P2_RUNTIME.readSignalStats(signal);
    return out;
  }, SIGNALS);

  const patch = (part, value) => page.evaluate(([p, v]) => {
    const api = window.__P2_RUNTIME;
    const c = api.getConfig();
    api.setConfig({ ...c, [p]: { ...c[p], ...v } });
  }, [part, value]);

  // ---- T01: alpha-channel integrity ---------------------------------------
  await patch('fog', { mode: 'froxel' });
  await page.waitForTimeout(900);
  const t01 = await readAll();
  evidence.t01 = t01;

  check('readSignalStats returns real GPU data',
    t01.GBuffer.width === 1440 && t01.FogPrefix.width === 1440,
    `GBuffer ${t01.GBuffer.width}x${t01.GBuffer.height}`);
  check('no NaN/Inf in any scene-linear signal',
    SIGNALS.every((s) => t01[s].nanCount === 0 && t01[s].infCount === 0),
    JSON.stringify(Object.fromEntries(SIGNALS.map((s) => [s, [t01[s].nanCount, t01[s].infCount]]))));

  // NodeMaterial.setupDiffuseColor() forces alpha=1 for opaque materials.
  // NoBlending keeps the authored alpha; without it ALL of these were 1.0.
  check('fog transmittance is stored in alpha, not overwritten with 1',
    t01.FogPrefix.mean[3] < 0.999 && t01.FogPrefix.mean[3] > 0.5,
    `FogPrefix.a mean=${t01.FogPrefix.mean[3]}`);
  check('froxel prefix transmittance < 1 (Beer-Lambert extinction active)',
    t01.FroxelGrid.mean[3] < 0.95 && t01.FroxelGrid.min[3] < 0.9,
    `FroxelGrid.a mean=${t01.FroxelGrid.mean[3]} min=${t01.FroxelGrid.min[3]}`);
  check('injection scatter.b reaches alpha (three-channel radiance intact)',
    t01.FroxelInject.mean[3] > 0 && t01.FroxelInject.mean[3] < 0.2,
    `FroxelInject.a mean=${t01.FroxelInject.mean[3]}`);
  check('froxel scatter stays bounded (no runaway blue channel)',
    t01.FroxelGrid.max[2] < 1.5,
    `FroxelGrid.b max=${t01.FroxelGrid.max[2]}`);
  check('T01 is fully enclosed (no sky sentinel on geometry)',
    t01.GBuffer.zeroAlphaFraction < 0.02,
    `GBuffer zero-alpha fraction=${t01.GBuffer.zeroAlphaFraction}`);
  check('GI resolve is bounded and GI history is separate from FinalHDR',
    Math.max(...t01.IndirectDiffuseIrradiance.mean.slice(0, 3)) < 2
      && Math.max(...t01.GIHistory.mean.slice(0, 3)) < 2,
    `GI mean=${t01.IndirectDiffuseIrradiance.mean} GIHistory mean=${t01.GIHistory.mean}`);

  // ---- Fog colour neutrality: froxel must match analytic --------------------
  const rgbOf = async (mode) => {
    await patch('fog', { mode });
    await page.waitForTimeout(700);
    const file = path.join(CAPTURES, `render-fog-${mode}.png`);
    await page.locator('#viewport canvas').screenshot({ path: file });
    const { data, info } = await sharp(file).raw().toBuffer({ resolveWithObject: true });
    const sum = [0, 0, 0];
    let n = 0;
    for (let i = 0; i < data.length; i += info.channels) {
      sum[0] += data[i]; sum[1] += data[i + 1]; sum[2] += data[i + 2]; n += 1;
    }
    return sum.map((v) => Math.round(v / n * 100) / 100);
  };
  const rgbFroxel = await rgbOf('froxel');
  const rgbAnalytic = await rgbOf('analytic');
  const rgbOff = await rgbOf('off');
  evidence.fogRgb = { froxel: rgbFroxel, analytic: rgbAnalytic, off: rgbOff };
  const blueExcess = (c) => c[2] - (c[0] + c[1]) / 2;
  check('froxel fog does not introduce a blue cast',
    Math.abs(blueExcess(rgbFroxel) - blueExcess(rgbAnalytic)) < 18
      && blueExcess(rgbFroxel) < 30,
    `froxel=${rgbFroxel} analytic=${rgbAnalytic} blueExcess=${blueExcess(rgbFroxel).toFixed(1)}`);
  check('fog modes still produce distinct brightness',
    Math.abs((rgbFroxel[0] + rgbFroxel[1] + rgbFroxel[2]) - (rgbOff[0] + rgbOff[1] + rgbOff[2])) > 15,
    `froxel=${rgbFroxel} off=${rgbOff}`);

  // ---- GI history must not diverge ----------------------------------------
  await patch('fog', { mode: 'froxel' });
  const frameMeans = [];
  for (let i = 0; i < 6; i += 1) {
    await page.waitForTimeout(400);
    const s = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('FinalHDR'));
    frameMeans.push(s.mean[0]);
  }
  evidence.stability = frameMeans;
  const spread = Math.max(...frameMeans) - Math.min(...frameMeans);
  check('no temporal feedback divergence over 6 frames', spread < 0.02,
    `FinalHDR.r spread=${spread.toFixed(5)} means=${frameMeans.join(',')}`);

  // ---- Heavy scene: authored replay camera actually fills the frame -------
  await page.evaluate(() => window.__P2_RUNTIME.setScene('san_miguel_web'));
  await page.waitForFunction(
    () => window.__P2_RUNTIME.status().log.some((line) => line.startsWith('scene ready: san_miguel_web')),
    undefined, { timeout: 240_000 },
  );
  await page.waitForTimeout(2500);
  const heavy = await readAll();
  evidence.sanMiguel = heavy;
  const skyFraction = heavy.GBuffer.zeroAlphaFraction;
  check('San Miguel authored camera renders geometry, not mostly sky',
    skyFraction < 0.45, `GBuffer sky fraction=${skyFraction}`);
  check('San Miguel GBuffer albedo carries real texture variation',
    Math.max(...heavy.GBuffer.max.slice(0, 3)) > 0.5,
    `GBuffer.rgb max=${heavy.GBuffer.max.slice(0, 3)}`);
  check('San Miguel fog transmittance is also valid',
    heavy.FogPrefix.mean[3] < 0.999 && heavy.FogPrefix.mean[3] > 0.3,
    `FogPrefix.a=${heavy.FogPrefix.mean[3]}`);
  check('San Miguel scene-linear signals contain no NaN/Inf',
    SIGNALS.every((s) => heavy[s].nanCount === 0 && heavy[s].infCount === 0),
    JSON.stringify(Object.fromEntries(SIGNALS.map((s) => [s, [heavy[s].nanCount, heavy[s].infCount]]))));
} catch (error) {
  pushError(`harness: ${error.stack ?? error.message}`);
} finally {
  await browser.close();
}

const report = {
  checkedAtUTC: new Date().toISOString(),
  url: URL,
  phase: 'P3-render-correctness',
  checks,
  errors,
  evidence,
  ok: checks.length >= 15 && checks.every((entry) => entry.ok) && errors.length === 0,
};
await writeJson(path.join(OUT, 'render-verification.json'), report);
console.log('[render]', JSON.stringify({
  ok: report.ok,
  passed: checks.filter((c) => c.ok).length,
  failed: checks.filter((c) => !c.ok).length,
  errors: errors.length,
  failures: checks.filter((c) => !c.ok).map((c) => `${c.name}: ${c.detail}`),
}, null, 2));
if (!report.ok) process.exitCode = 1;
