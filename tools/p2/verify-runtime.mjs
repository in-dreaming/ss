import { mkdir } from 'node:fs/promises';
import path from 'node:path';
import { chromium } from 'playwright-core';
import sharp from 'sharp';
import { ROOT, writeJson } from '../cook/util.mjs';

/**
 * P2 runtime verification on real Chrome/WebGPU hardware.
 * Start the Vite dev server first: `pnpm dev` (port 5189).
 */
const URL = process.env.P2_URL ?? 'http://127.0.0.1:5189/';
const CHROME = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const FLAGS = ['--enable-unsafe-webgpu', '--no-sandbox'];
const OUT = path.join(ROOT, 'reports', 'p2');
const CAPTURES = path.join(OUT, 'captures');

const errors = [];
const checks = [];
const screenshots = {};
const pushError = (message) => {
  if (/favicon\.ico/.test(message)) return;
  errors.push(message);
};
const check = (name, ok, detail) => checks.push({ name, ok: ok === true, detail });

async function analyse(file) {
  const { data, info } = await sharp(file).raw().toBuffer({ resolveWithObject: true });
  const channels = info.channels;
  let sum = 0;
  let sumSq = 0;
  let count = 0;
  let nonBlack = 0;
  for (let i = 0; i < data.length; i += channels) {
    const l = (data[i] + data[i + 1] + data[i + 2]) / 3;
    sum += l;
    sumSq += l * l;
    if (l > 12) nonBlack += 1;
    count += 1;
  }
  const mean = sum / count;
  return {
    mean: Math.round(mean * 100) / 100,
    stddev: Math.round(Math.sqrt(Math.max(0, sumSq / count - mean * mean)) * 100) / 100,
    nonBlackFraction: Math.round(nonBlack / count * 1000) / 1000,
  };
}

async function shot(page, name) {
  const file = path.join(CAPTURES, `${name}.png`);
  await page.locator('#viewport canvas').screenshot({ path: file });
  screenshots[name] = path.relative(ROOT, file);
  return analyse(file);
}

const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: FLAGS });
let status = null;
try {
  await mkdir(CAPTURES, { recursive: true });
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
  page.on('pageerror', (error) => pushError(`pageerror: ${error.message}`));
  page.on('console', (message) => {
    if (message.type() === 'error') pushError(`console: ${message.text()}`);
  });
  page.on('requestfailed', (request) => {
    const reason = request.failure()?.errorText ?? '';
    if (/ERR_ABORTED/.test(reason)) return;
    pushError(`request: ${request.url()} -> ${reason}`);
  });
  page.on('response', (response) => {
    if (response.status() >= 400) pushError(`http ${response.status()}: ${response.url()}`);
  });

  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(
    () => window.__P2_RUNTIME?.status().phase === 'ready',
    undefined,
    { timeout: 180_000 },
  );
  await page.waitForFunction(
    () => window.__P2_RUNTIME?.status().frameIndex >= 8,
    undefined,
    { timeout: 120_000 },
  );

  // DEFAULT_RENDERER_CONFIG is strict_screen. Presentation requires the IBL
  // switches to be enabled EXPLICITLY in config; the runtime must never couple
  // them implicitly to inputMode (P1.6 three-way separation).
  const setMode = async (mode) => page.evaluate((next) => {
    const api = window.__P2_RUNTIME;
    const c = api.getConfig();
    const presentation = next === 'presentation';
    api.setConfig({
      ...c,
      inputMode: next,
      lighting: { ...c.lighting, environmentDiffuse: presentation, environmentSpecular: presentation },
      reflection: { ...c.reflection, fallback: presentation ? 'environment' : 'none' },
    });
  }, mode);

  await setMode('presentation');
  await page.waitForTimeout(1200);
  status = await page.evaluate(() => window.__P2_RUNTIME.status());
  const panelShot = path.join(CAPTURES, 'p2-panel.png');
  await page.screenshot({ path: panelShot, fullPage: false });
  screenshots['p2-panel'] = path.relative(ROOT, panelShot);

  check('WebGPU backend active', /WebGPU/i.test(status.backend), status.backend);
  check('render graph compiled', (status.graph?.passes?.length ?? 0) >= 15,
    `${status.graph?.passes?.length ?? 0} passes, ${status.graph?.timingGroups?.length ?? 0} timing groups`);
  check('all pass executors timed', (status.lastTiming?.passes?.length ?? 0) === (status.graph?.passes?.length ?? 0),
    `${status.lastTiming?.passes?.length ?? 0} / ${status.graph?.passes?.length ?? 0}`);
  check('no disabled passes in default config', (status.graph?.disabled?.length ?? 1) === 0,
    JSON.stringify(status.graph?.disabled ?? []));
  check('four-MRT GBuffer registered', status.graph?.passes?.some((p) => p.id === 'P02_GBuffer') === true, 'P02_GBuffer present');
  check('AO/HiZ resources are separated',
    status.graph?.resources?.find((r) => r.signal === 'AOFilteredDepth')?.aliasGroup
      !== status.graph?.resources?.find((r) => r.signal === 'ConservativeHiZ')?.aliasGroup,
    'different alias groups');

  // Presentation image must be a real render, not a blank or uniform canvas.
  const presentation = await shot(page, 'p2-presentation');
  check('canvas is not black', presentation.mean > 8, JSON.stringify(presentation));
  check('canvas has real image content', presentation.stddev > 8 && presentation.nonBlackFraction > 0.2,
    JSON.stringify(presentation));

  // strict_screen: IBL channels off, GI miss exactly zero by contract.
  await setMode('strict_screen');
  await page.waitForTimeout(1200);
  const strict = await shot(page, 'p2-strict-screen');
  const strictStatus = await page.evaluate(() => window.__P2_RUNTIME.status());
  check('strict_screen GI miss and IBL channels off',
    strictStatus.environmentChannels?.giMissFallback === false
      && strictStatus.environmentChannels?.diffuseIrradiance === false,
    JSON.stringify(strictStatus.environmentChannels));
  check('strict_view still renders', strict.mean > 8 && strict.stddev > 5, JSON.stringify(strict));
  check('strict and presentation differ (three-way channel separation)',
    Math.abs(strict.mean - presentation.mean) > 0.4 || Math.abs(strict.stddev - presentation.stddev) > 0.4,
    `presentation=${presentation.mean}/${presentation.stddev} strict=${strict.mean}/${strict.stddev}`);

  // Debug view of a mid-pipeline signal must differ from the final image.
  await page.evaluate(() => window.__P2_RUNTIME.setDebugSignal('GBufferDepth'));
  await page.waitForTimeout(900);
  const debug = await shot(page, 'p2-debug-gbuffer');
  check('debug view shows a source buffer', debug.mean > 4 && debug.stddev > 3, JSON.stringify(debug));
  await page.evaluate(() => window.__P2_RUNTIME.setDebugSignal(null));

  // Restore presentation and switch environment preset (real .hdr load).
  await setMode('presentation');
  await page.evaluate(() => window.__P2_RUNTIME.setEnvironmentPreset('gradient_sky'));
  await page.waitForTimeout(1500);
  const gradient = await shot(page, 'p2-gradient-sky');
  check('environment preset switch renders', gradient.mean > 8 && gradient.stddev > 5, JSON.stringify(gradient));

  // Heavy scene: Bistro via KTX2 + meshopt, should not fall back to a blank frame.
  try {
    await page.evaluate(() => window.__P2_RUNTIME.setScene('bistro_web'));
    await page.waitForFunction(
      () => window.__P2_RUNTIME.status().log.some((line) => line.includes('scene bistro_web:')),
      undefined,
      { timeout: 180_000 },
    );
    await page.waitForTimeout(1500);
    const heavy = await shot(page, 'p2-bistro');
    check('heavy scene loads through runtime', heavy.mean > 5, JSON.stringify(heavy));
  } catch (error) {
    check('heavy scene loads through runtime', false, error.message);
  }
} catch (error) {
  pushError(`harness: ${error.stack ?? error.message}`);
} finally {
  await browser.close();
}

const report = {
  checkedAtUTC: new Date().toISOString(),
  url: URL,
  phase: 'P2',
  runtime: status ? {
    backend: status.backend,
    adapter: status.adapter,
    frameIndex: status.frameIndex,
    graphPasses: status.graph?.passes?.length ?? 0,
    timingGroups: status.graph?.timingGroups ?? [],
    disabled: status.graph?.disabled ?? [],
    gateNotes: status.graph?.gateNotes ?? [],
    lastTiming: status.lastTiming,
    blockers: status.blockers?.map((b) => b.code) ?? [],
  } : null,
  checks,
  screenshots,
  errors,
  ok: checks.length >= 10 && checks.every((entry) => entry.ok) && errors.length === 0,
};
await writeJson(path.join(OUT, 'runtime-smoke.json'), report);
console.log('[p2]', JSON.stringify({
  ok: report.ok,
  checks: `${checks.filter((c) => c.ok).length}/${checks.length}`,
  failed: checks.filter((c) => !c.ok),
  errors,
}, null, 2));
if (!report.ok) process.exitCode = 1;
