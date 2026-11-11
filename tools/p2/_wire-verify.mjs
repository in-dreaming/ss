/**
 * contract-wiring temporary GPU probe (NOT an official verify script).
 * Run against P2_PORT=5190 / P2_URL=http://127.0.0.1:5190/ only.
 * Writes nothing into reports/; prints a JSON evidence blob to stdout.
 */
import { chromium } from 'playwright-core';
import sharp from 'sharp';

const URL = process.env.P2_URL ?? 'http://127.0.0.1:5190/';
const CHROME = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const FLAGS = ['--enable-unsafe-webgpu', '--no-sandbox'];

const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: FLAGS });
const R = { url: URL, checks: [], evidence: {}, errors: [] };
const check = (name, ok, detail) => R.checks.push({ name, ok: ok === true, detail });

const canvasMean = async (page) => {
  const dataUrl = await page.evaluate(() => window.__P2_RUNTIME.captureImage());
  const buf = Buffer.from(dataUrl.split(',')[1], 'base64');
  const { data, info } = await sharp(buf).raw().toBuffer({ resolveWithObject: true });
  let sum = 0; let n = 0;
  for (let i = 0; i < data.length; i += info.channels) {
    sum += (data[i] + data[i + 1] + data[i + 2]) / 3;
    n += 1;
  }
  return Math.round(sum / n * 1000) / 1000;
};

const settle = async (page, n = 10) => {
  const start = await page.evaluate(() => window.__P2_RUNTIME.status().frameIndex);
  await page.waitForFunction(
    (x) => window.__P2_RUNTIME.status().frameIndex >= x, start + n, { timeout: 60000 },
  );
};

try {
  const page = await browser.newPage({ viewport: { width: 960, height: 540 }, deviceScaleFactor: 1 });
  page.on('pageerror', (e) => R.errors.push(`pageerror: ${e.message}`));
  page.on('console', (m) => {
    if (m.type() === 'error' && !/favicon/.test(m.text())) R.errors.push(`console: ${m.text()}`);
  });
  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().phase === 'ready', undefined, { timeout: 180000 });
  await settle(page, 12);

  const status = () => page.evaluate(() => {
    const s = window.__P2_RUNTIME.status();
    return {
      phase: s.phase, backend: s.backend, webgpuAvailable: s.webgpuAvailable,
      inputMode: s.inputMode, configInputMode: s.configInputMode, pipelineNote: s.pipelineNote,
      environmentPresetId: s.environmentPresetId, environmentChannels: s.environmentChannels,
      configHash: s.configHash, passCount: s.graph?.passes?.length ?? 0,
    };
  });

  // ---- 1. strict_screen startup must resolve t01_strict -> black -----------
  const s0 = await status();
  R.evidence.startup = s0;
  check('R-08 strict_screen environmentPresetId === black (t01_strict declaration)',
    s0.environmentPresetId === 'black', JSON.stringify(s0.environmentPresetId));
  check('R-08 strict_screen channels are the declared black baseline',
    s0.environmentChannels?.diffuseIrradiance === false
      && s0.environmentChannels?.specularRadiance === false
      && s0.environmentChannels?.giMissFallback === false
      && s0.environmentChannels?.background === true,
    JSON.stringify(s0.environmentChannels));
  check('R-13 status exposes configInputMode (quality profile)',
    s0.configInputMode === 'strict_screen', JSON.stringify(s0.configInputMode));
  check('R-13 status.inputMode remains the InputSourceMode (live)',
    s0.inputMode === 'live', JSON.stringify(s0.inputMode));
  check('21 passes still compiled', s0.passCount === 21, String(s0.passCount));
  check('WebGPU backend active', /WebGPU/i.test(s0.backend), s0.backend);
  R.evidence.strictCanvasMean = await canvasMean(page);

  // ---- 2. setConfig must reject unsupported / illegal values ---------------
  const trySet = async (mutate) => {
    const base = await page.evaluate(() => window.__P2_RUNTIME.getConfig());
    const next = structuredClone(base);
    mutate(next);
    return page.evaluate((cfg) => {
      try { window.__P2_RUNTIME.setConfig(cfg); return { ok: true, error: null }; }
      catch (e) { return { ok: false, error: e instanceof Error ? e.message : String(e) }; }
    }, next);
  };
  const cases = [
    ['pcss unsupported', (c) => { c.lighting.shadowFilter = 'pcss'; }, 'FEATURE_UNSUPPORTED'],
    ['xegtao unsupported', (c) => { c.lighting.aoBackend = 'xegtao'; }, 'FEATURE_UNSUPPORTED'],
    ['radiance_cascades unsupported', (c) => { c.transport.backend = 'radiance_cascades'; }, 'FEATURE_UNSUPPORTED'],
    ['fsss off + enabled', (c) => { c.fsss.enabled = true; c.fsss.variant = 'off'; }, 'FSSS_VARIANT_MISSING'],
    ['fsss paper_b + enabled', (c) => { c.fsss.enabled = true; c.fsss.variant = 'paper_b'; }, 'FSSS_VARIANT_UNSUPPORTED'],
    ['outputTransformCount=3', (c) => { c.post.outputTransformCount = 3; }, 'POST_OUTPUT_TRANSFORM_UNSUPPORTED'],
    ['strict deepLayer', (c) => { c.transport.deepLayer = true; }, 'STRICT_SCREEN_VIOLATION'],
    ['strict guardBandPixels', (c) => { c.transport.guardBandPixels = 16; }, 'STRICT_SCREEN_VIOLATION'],
    ['strict expanded_inputs', (c) => { c.comparisonMode = 'expanded_inputs'; }, 'MISLABELLED_INPUTS'],
    ['strict IBL diffuse', (c) => { c.lighting.environmentDiffuse = true; }, 'STRICT_SCREEN_IBL_CONFIG'],
    ['strict missPolicy', (c) => { c.transport.missPolicy = 'environment_fallback'; }, 'STRICT_SCREEN_MISS_POLICY'],
    ['strict reflection fallback', (c) => { c.reflection.fallback = 'environment'; }, 'STRICT_SCREEN_REFLECTION_FALLBACK'],
  ];
  R.evidence.rejections = [];
  for (const [name, mutate, code] of cases) {
    const res = await trySet(mutate);
    R.evidence.rejections.push({ name, ...res });
    check(`setConfig rejects ${name}`, !res.ok && (res.error ?? '').includes(code), JSON.stringify(res));
  }
  // A legal config must still be accepted (no over-rejection).
  const legal = await trySet((c) => { c.post.exposureEV = 0; c.fog.mode = 'froxel'; });
  check('legal setConfig still accepted', legal.ok, JSON.stringify(legal));
  // config must be unchanged after all the rejections.
  const sAfter = await status();
  check('rejected setConfig did not mutate config', sAfter.configHash === s0.configHash,
    `${s0.configHash} -> ${sAfter.configHash}`);

  // ---- 3. environment binding resolution across modes ---------------------
  const setMode = async (mode) => page.evaluate((next) => {
    const api = window.__P2_RUNTIME;
    const c = structuredClone(api.getConfig());
    const presentation = next === 'presentation';
    c.inputMode = next;
    c.lighting.environmentDiffuse = presentation;
    c.lighting.environmentSpecular = presentation;
    c.reflection.fallback = presentation ? 'environment' : 'none';
    api.setConfig(c);
  }, mode);
  await setMode('presentation');
  await settle(page, 14);
  const sPres = await status();
  R.evidence.presentation = sPres;
  check('presentation resolves t01_presentation -> studio_small_09_1k',
    sPres.environmentPresetId === 'studio_small_09_1k', JSON.stringify(sPres.environmentPresetId));
  check('presentation channels enabled',
    sPres.environmentChannels?.diffuseIrradiance === true && sPres.environmentChannels?.specularRadiance === true,
    JSON.stringify(sPres.environmentChannels));
  check('configInputMode tracks config after setConfig(inputMode)',
    sPres.configInputMode === 'presentation', JSON.stringify(sPres.configInputMode));
  R.evidence.presentationCanvasMean = await canvasMean(page);
  check('strict and presentation backgrounds differ (black vs studio)',
    Math.abs(R.evidence.presentationCanvasMean - R.evidence.strictCanvasMean) > 1,
    `strict=${R.evidence.strictCanvasMean} presentation=${R.evidence.presentationCanvasMean}`);

  // Explicit preset override stays until the mode changes.
  await page.evaluate(() => window.__P2_RUNTIME.setEnvironmentPreset('gradient_sky'));
  await settle(page, 6);
  const sOverride = await status();
  check('setEnvironmentPreset explicit override applied',
    sOverride.environmentPresetId === 'gradient_sky', JSON.stringify(sOverride.environmentPresetId));
  await setMode('strict_screen');
  await settle(page, 14);
  const sBack = await status();
  R.evidence.backToStrict = sBack;
  check('switching back to strict_screen restores declared black baseline',
    sBack.environmentPresetId === 'black', JSON.stringify(sBack.environmentPresetId));

  // ---- 4. R-09: exposureEV + IBL must NOT die in replay mode ---------------
  await setMode('presentation');
  await settle(page, 10);
  // Replay input mode (InputSource), config stays presentation.
  await page.evaluate(() => window.__P2_RUNTIME.setInputMode('replay'));
  await settle(page, 10);
  const sReplay = await status();
  R.evidence.replayStatus = sReplay;
  check('R-09 replay keeps IBL channels (no wholesale replay override)',
    sReplay.environmentChannels?.diffuseIrradiance === true
      && sReplay.environmentChannels?.specularRadiance === true,
    JSON.stringify(sReplay.environmentChannels));
  check('status.inputMode === replay, configInputMode === presentation',
    sReplay.inputMode === 'replay' && sReplay.configInputMode === 'presentation',
    `${sReplay.inputMode} / ${sReplay.configInputMode}`);

  const setExposure = async (ev) => page.evaluate((v) => {
    const api = window.__P2_RUNTIME;
    const c = structuredClone(api.getConfig());
    c.post.exposureEV = v;
    api.setConfig(c);
  }, ev);
  await setExposure(0);
  await settle(page, 12);
  const canvasEV0 = await canvasMean(page);
  await setExposure(3);
  await settle(page, 12);
  const canvasEV3 = await canvasMean(page);
  R.evidence.replayExposure = { ev0: canvasEV0, ev3: canvasEV3, delta: Math.round((canvasEV3 - canvasEV0) * 1000) / 1000 };
  check('R-09 post.exposureEV=3 changes the replay frame (no silent death)',
    Math.abs(canvasEV3 - canvasEV0) > 3, JSON.stringify(R.evidence.replayExposure));

  // For contrast: same A/B in live mode (should also work).
  await page.evaluate(() => window.__P2_RUNTIME.setInputMode('live'));
  await settle(page, 10);
  await setExposure(0);
  await settle(page, 12);
  const liveEV0 = await canvasMean(page);
  await setExposure(3);
  await settle(page, 12);
  const liveEV3 = await canvasMean(page);
  R.evidence.liveExposure = { ev0: liveEV0, ev3: liveEV3, delta: Math.round((liveEV3 - liveEV0) * 1000) / 1000 };
  check('live post.exposureEV still effective',
    Math.abs(liveEV3 - liveEV0) > 3, JSON.stringify(R.evidence.liveExposure));

  // ---- 5. setPipeline honest no-op ----------------------------------------
  const pipeline = await page.evaluate(() => {
    try { window.__P2_RUNTIME.setPipeline('deferred_screen_space'); return { ok: true, error: null }; }
    catch (e) { return { ok: false, error: e instanceof Error ? e.message : String(e) }; }
  });
  R.evidence.setPipeline = pipeline;
  check('setPipeline(same id) is an explicit no-op, not a silent lie', pipeline.ok, JSON.stringify(pipeline));
  const pipelineUnknown = await page.evaluate(() => {
    try { window.__P2_RUNTIME.setPipeline('does_not_exist'); return { ok: true }; }
    catch (e) { return { ok: false, error: e instanceof Error ? e.message : String(e) }; }
  });
  check('setPipeline(unknown) still rejects', !pipelineUnknown.ok, JSON.stringify(pipelineUnknown));

  // ---- 6. R-17 + A4: replay velocity / per-object motion -------------------
  await page.evaluate(() => window.__P2_RUNTIME.setInputMode('replay'));
  await page.evaluate(() => window.__P2_RUNTIME.setPaused(true));
  await page.waitForTimeout(200);
  const velSamples = [];
  for (let i = 0; i < 8; i += 1) {
    await page.evaluate(() => window.__P2_RUNTIME.stepFrame());
    await page.waitForTimeout(80);
    velSamples.push(await page.evaluate(async () => ({
      frameIndex: window.__P2_RUNTIME.status().frameIndex,
      vel: await window.__P2_RUNTIME.readSignalStats('VelocityBuffer'),
    })));
  }
  const velMax = Math.max(...velSamples.map((s) => Math.max(Math.abs(s.vel.mean[0]), Math.abs(s.vel.mean[1]))));
  R.evidence.replayVelocity = {
    maxMeanRg: Math.round(velMax * 1e6) / 1e6,
    samples: velSamples.map((s) => [s.frameIndex, s.vel.mean[0], s.vel.mean[1]]),
  };
  check('replay VelocityBuffer is non-zero (R-17 / A4)', velMax > 1e-4, JSON.stringify(R.evidence.replayVelocity));
  await page.evaluate(() => window.__P2_RUNTIME.setPaused(false));

  R.evidence.finalStatus = await status();
} catch (error) {
  R.errors.push(`fatal: ${error instanceof Error ? error.stack ?? error.message : String(error)}`);
} finally {
  await browser.close();
}

console.log(JSON.stringify(R, null, 2));
const failed = R.checks.filter((c) => !c.ok);
if (failed.length > 0) {
  console.error(`\nFAILED ${failed.length}/${R.checks.length}: ${failed.map((c) => c.name).join(' | ')}`);
  process.exitCode = 1;
} else {
  console.error(`\nALL ${R.checks.length} CHECKS PASSED`);
}
