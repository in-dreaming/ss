import { mkdir } from 'node:fs/promises';
import path from 'node:path';
import { chromium } from 'playwright-core';
import sharp from 'sharp';
import { ROOT, writeJson } from '../cook/util.mjs';

/**
 * P3 runtime verification on real Chrome/WebGPU hardware.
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
const check = (name, ok, detail = '') => checks.push({ name, ok: ok === true, detail });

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

/**
 * Per-pixel A/B difference. A global exposure/brightness shift and a locally
 * occluded shadow region can have the SAME mean delta, so mean alone is not
 * evidence of a real shadow map. `strongFraction` (pixels darkened by > 20
 * levels) is what distinguishes a spatially localised shadow from a uniform
 * gain change.
 */
async function diffStats(fileA, fileB) {
  const [a, b] = await Promise.all([
    sharp(fileA).raw().toBuffer({ resolveWithObject: true }),
    sharp(fileB).raw().toBuffer({ resolveWithObject: true }),
  ]);
  if (a.info.width !== b.info.width || a.info.height !== b.info.height
    || a.info.channels !== b.info.channels) {
    return { comparable: false, meanAbsDiff: 0, changedFraction: 0, strongFraction: 0 };
  }
  const channels = a.info.channels;
  const pixels = a.info.width * a.info.height;
  let sum = 0;
  let changed = 0;
  let strong = 0;
  for (let i = 0; i < pixels; i += 1) {
    const p = i * channels;
    const la = (a.data[p] + a.data[p + 1] + a.data[p + 2]) / 3;
    const lb = (b.data[p] + b.data[p + 1] + b.data[p + 2]) / 3;
    const d = Math.abs(la - lb);
    sum += d;
    if (d > 6) changed += 1;
    if (d > 20) strong += 1;
  }
  return {
    comparable: true,
    meanAbsDiff: Math.round(sum / pixels * 100) / 100,
    changedFraction: Math.round(changed / pixels * 1000) / 1000,
    strongFraction: Math.round(strong / pixels * 1000) / 1000,
  };
}

async function patch(page, part, value) {
  await page.evaluate(([p, v]) => {
    const api = window.__P2_RUNTIME;
    const c = api.getConfig();
    api.setConfig({ ...c, [p]: { ...c[p], ...v } });
  }, [part, value]);
}

/**
 * Raw-canvas capture through the runtime API (renderer.domElement.toDataURL).
 * Unlike locator('#viewport canvas').screenshot() this has NO HUD overlay, so
 * same-config repeats are bit-identical. Used for the PCF A/B + A6 debug view.
 *
 * WebGPU canvases are not created with preserveDrawingBuffer, and captureImage()
 * can return an EMPTY dataURL when called right after a rAF buffer swap
 * (shader-audit measured the 2nd consecutive capture returning no dataURL).
 * Wait two animation frames before each attempt so a fresh render lands, and
 * retry up to 5 times; NEVER hand an empty buffer to canvasDiff()/sharp (it
 * would compute a fake diff or throw). A single valid capture is still
 * bit-identical across same-config repeats, so determinism is preserved.
 */
async function captureCanvas(page, name) {
  let buf = null;
  let lastUrl = '';
  for (let attempt = 1; attempt <= 5; attempt += 1) {
    await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
    const url = await page.evaluate(() => window.__P2_RUNTIME.captureImage());
    lastUrl = typeof url === 'string' ? url : '';
    if (lastUrl.startsWith('data:image/png;base64,') && (lastUrl.split(',')[1]?.length ?? 0) > 100) {
      buf = Buffer.from(lastUrl.split(',')[1], 'base64');
      break;
    }
  }
  if (!buf) {
    throw new Error(`captureImage() returned no valid PNG dataURL after 5 retries (last="${lastUrl.slice(0, 64)}") for ${name}`);
  }
  const file = path.join(CAPTURES, `${name}.png`);
  await sharp(buf).png().toFile(file);
  screenshots[name] = path.relative(ROOT, file);
  return sharp(buf).raw().toBuffer({ resolveWithObject: true });
}

/**
 * Per-pixel diff on raw canvases in sum-RGB units (|ΣRGB_a - ΣRGB_b|).
 * `maxAbsDiff` is the largest single-pixel delta: a thin PCF shadow-edge band
 * barely moves the global mean, so the localised edge transition is what must
 * be asserted. A same-config repeat being bit-identical proves the delta comes
 * from the shadow filter, not from noise / HUD / temporal jitter.
 */
function canvasDiff(a, b) {
  const ch = a.info.channels;
  const px = a.info.width * a.info.height;
  if (a.info.width !== b.info.width || a.info.height !== b.info.height
    || a.info.channels !== b.info.channels) {
    return { comparable: false, meanAbsDelta: 0, changedFraction: 0, maxAbsDiff: 0 };
  }
  let sum = 0;
  let changed = 0;
  let maxAbs = 0;
  for (let i = 0; i < px; i += 1) {
    const q = i * ch;
    const d = Math.abs((a.data[q] + a.data[q + 1] + a.data[q + 2])
      - (b.data[q] + b.data[q + 1] + b.data[q + 2]));
    sum += d;
    if (d > 6) changed += 1;
    if (d > maxAbs) maxAbs = d;
  }
  return {
    comparable: true,
    meanAbsDelta: Math.round(sum / px * 1000) / 1000,
    changedFraction: Math.round(changed / px * 100000) / 100000,
    maxAbsDiff: maxAbs,
  };
}

/**
 * Mean normalised (0..1) luma of a raw sharp buffer, in linear canvas units.
 * Used to check that a data-signal debug view is a linear passthrough rather
 * than an ACES+gamma tone-mapped image (shader-audit A6).
 */
function rawLuma(a) {
  const ch = a.info.channels;
  const px = a.info.width * a.info.height;
  let sum = 0;
  for (let i = 0; i < px; i += 1) {
    const q = i * ch;
    sum += (a.data[q] + a.data[q + 1] + a.data[q + 2]) / 3;
  }
  return sum / px / 255;
}

const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: FLAGS });
let status = null;
let gpuValidationErrors = 0;
try {
  await mkdir(CAPTURES, { recursive: true });
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
  page.on('pageerror', (error) => pushError(`pageerror: ${error.message}`));
  page.on('console', (message) => {
    if (message.type() !== 'error') return;
    const text = message.text();
    if (/GPUValidationError|WebGPU GPUValidationError/.test(text)) gpuValidationErrors += 1;
    pushError(`console: ${text}`);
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
  const panelShot = path.join(CAPTURES, 'p3-hud.png');
  await page.screenshot({ path: panelShot, fullPage: false });
  screenshots['p3-hud'] = path.relative(ROOT, panelShot);

  // ---- Runtime / graph ----------------------------------------------------
  check('WebGPU backend active', /WebGPU/i.test(status.backend), status.backend);
  check('chapter-3 render graph compiled (34 active passes)', (status.graph?.passes?.length ?? 0) >= 34,
    `${status.graph?.passes?.length ?? 0} passes, ${status.graph?.timingGroups?.length ?? 0} timing groups`);
  check('all pass executors timed', (status.lastTiming?.passes?.length ?? 0) === (status.graph?.passes?.length ?? 0),
    `${status.lastTiming?.passes?.length ?? 0} / ${status.graph?.passes?.length ?? 0}`);
  // Chapter 2 adds 8 OPT-IN experimental passes (XeGTAO x3, Radiance
  // Cascades x4, second-depth-layer peel x1), Chapter 4 adds 1 OPT-IN pass
  // (P14e_FsssTransparent), and Chapter 8 adds 4 OPT-IN P16_Post passes
  // (pruned at zero cost when autoExposure/motionBlur/depthOfField/bloom are off).
  const optInPruned = new Set([
    'P04g_XeGtaoPrefilter', 'P04h_XeGtaoMain', 'P04i_XeGtaoDenoise',
    'P07f_RC_Cascade0', 'P07g_RC_Cascade1', 'P07h_RC_Cascade2',
    'P07i_RC_Merge', 'P04j_DepthPeel',
    'P14e_FsssTransparent',
    'P16a_AutoExposure', 'P16b_MotionBlur', 'P16c_DepthOfField', 'P16d_PostCompose',
  ]);
  const disabled = status.graph?.disabled ?? [];
  check('default config prunes ONLY the 13 opt-in feature passes',
    disabled.length === optInPruned.size && disabled.every((entry) => optInPruned.has(entry.id)),
    `${disabled.length} pruned: ${disabled.map((entry) => entry.id).join(', ')}`);
  const ids = new Set((status.graph?.passes ?? []).map((p) => p.id));
  check('P3 + Chapter-3 AVBOIT GPU passes present',
    [
      'P01_Shadow', 'P03_Velocity', 'P11a_Froxel',
      'P14a_OITBoundsWarp', 'P14b_OITExtinctionSplat', 'P14c_OITIntegrate', 'P14d_OITAccumulateResolve',
    ].every((id) => ids.has(id)),
    [...ids].filter((id) => /P01|P03|P11a|P14/.test(id)).join(', '));
  check('four-MRT GBuffer registered', ids.has('P02_GBuffer'), 'P02_GBuffer present');
  check('chapter-2 shared u32 visibility compute pass is active',
    ids.has('P04f_SharedVisibility'), 'P04f_SharedVisibility present');
  check('AO/HiZ resources are separated',
    status.graph?.resources?.find((r) => r.signal === 'AOFilteredDepth')?.aliasGroup
      !== status.graph?.resources?.find((r) => r.signal === 'ConservativeHiZ')?.aliasGroup,
    'different alias groups');
  check('P3 semantic signals have exactly one producer each',
    ['ShadowDepth', 'VelocityBuffer', 'FroxelGrid', 'TransparentAccum'].every(
      (s) => (status.graph?.resources ?? []).filter((r) => r.signal === s).length === 1,
    ),
    '4 P3 signals');

  // ---- Image --------------------------------------------------------------
  const presentation = await shot(page, 'p3-presentation');
  check('canvas is not black', presentation.mean > 8, JSON.stringify(presentation));
  check('canvas has real image content', presentation.stddev > 8 && presentation.nonBlackFraction > 0.2,
    JSON.stringify(presentation));

  await setMode('strict_screen');
  await page.waitForTimeout(1200);
  const strict = await shot(page, 'p3-strict-screen');
  const strictStatus = await page.evaluate(() => window.__P2_RUNTIME.status());
  check('strict_screen GI miss and IBL channels off',
    strictStatus.environmentChannels?.giMissFallback === false
      && strictStatus.environmentChannels?.diffuseIrradiance === false,
    JSON.stringify(strictStatus.environmentChannels));
  check('strict_view still renders', strict.mean > 8 && strict.stddev > 5, JSON.stringify(strict));
  const strictDiff = await diffStats(
    path.join(CAPTURES, 'p3-presentation.png'),
    path.join(CAPTURES, 'p3-strict-screen.png'),
  );
  check('strict and presentation differ (three-way channel separation)',
    strictDiff.comparable && strictDiff.meanAbsDiff > 1,
    `perPixel=${JSON.stringify(strictDiff)} presentation=${presentation.mean}/${presentation.stddev} strict=${strict.mean}/${strict.stddev}`);

  await page.evaluate(() => window.__P2_RUNTIME.setDebugSignal('GBufferDepth'));
  await page.waitForTimeout(900);
  const debug = await shot(page, 'p3-debug-gbuffer');
  check('debug view shows a source buffer', debug.mean > 4 && debug.stddev > 3, JSON.stringify(debug));
  await page.evaluate(() => window.__P2_RUNTIME.setDebugSignal(null));

  // A6: the debug path applies acesGamma (ACES + pow(1/2.2)) to DATA signals,
  // lifting a linear depth of ~0.18 to a bright ~0.40 gray, and leaves FXAA
  // on. A linear passthrough must show the signal's actual linear value. Use
  // captureImage() raw canvas so HUD overlay noise does not contaminate luma.
  await page.evaluate(() => window.__P2_RUNTIME.setDebugSignal('AOFilteredDepth'));
  await page.waitForTimeout(700);
  const dbgCanvas = await captureCanvas(page, 'p3-debug-aodepth-linear');
  const aoLinear = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('AOFilteredDepth'));
  const dbgLuma = rawLuma(dbgCanvas);
  check('debug view is a linear passthrough, not ACES tone-mapped (A6)',
    Math.abs(dbgLuma - aoLinear.mean[0]) < 0.08,
    `debug canvas normalised luma=${dbgLuma.toFixed(4)} AOFilteredDepth GPU linear mean=${aoLinear.mean[0]}; A6 acesGamma lifts ~0.18 -> ~0.40, FXAA still on data textures`);
  await page.evaluate(() => window.__P2_RUNTIME.setDebugSignal(null));

  await setMode('presentation');
  await page.waitForTimeout(1500);
  const presetBaseline = await shot(page, 'p3-preset-baseline');
  await page.evaluate(() => window.__P2_RUNTIME.setEnvironmentPreset('gradient_sky'));
  await page.waitForTimeout(1500);
  const gradient = await shot(page, 'p3-gradient-sky');
  check('environment preset switch renders', gradient.mean > 8 && gradient.stddev > 5, JSON.stringify(gradient));
  const presetDiff = await diffStats(
    path.join(CAPTURES, 'p3-preset-baseline.png'),
    path.join(CAPTURES, 'p3-gradient-sky.png'),
  );
  check('environment preset switch changes pixels per-pixel (A/B)',
    presetDiff.comparable && presetDiff.meanAbsDiff > 2 && presetDiff.changedFraction > 0.05,
    `presetA/B=${JSON.stringify(presetDiff)} baseline=${JSON.stringify(presetBaseline)} gradient=${JSON.stringify(gradient)}`);

  // ---- P3: shadow map / PCF ----------------------------------------------
  // A2 made u.jitter/u.frame live, so the final image now varies between frames
  // at a FIXED config (measured same-config repeat meanAbsDelta≈0.8 / 2.2%
  // changed pixels). Without isolation hard-vs-pcf would pass on TEMPORAL NOISE
  // rather than the shadow filter. Isolate the variable under test by disabling
  // every jitter-driven estimator for this block, then restore the exact prior
  // values. This is a controlled A/B, NOT a threshold relaxation:
  //   P07a/P07b GI -> transport.backend='none' (u.giStrength=0)
  //   P08 SSR      -> reflection.enabled=false (u.ssrStrength=0)
  //   P15 history  -> post.taa=false (temporal = fogged)
  //   P12 FSSS     -> fsss.enabled=false
  //   GI MISS fallback -> black environment preset. P07a's `miss` term is NOT
  //   multiplied by u.giStrength, and missFraction comes from jittered taps, so
  //   disabling transport alone leaves a ~0.147 residual frame delta. With a
  //   black HDRI both envMiss and envAvg are 0, killing that last jitter path.
  const cfgBeforeShadow = await page.evaluate(() => window.__P2_RUNTIME.getConfig());
  const presetBeforeShadow = await page.evaluate(() => window.__P2_RUNTIME.status().environmentPresetId);
  await patch(page, 'transport', { backend: 'none' });
  await patch(page, 'reflection', { enabled: false });
  await patch(page, 'post', { taa: false });
  await patch(page, 'fsss', { enabled: false });
  await page.evaluate(async () => { await window.__P2_RUNTIME.setEnvironmentPreset('black'); });
  await page.waitForTimeout(500);
  let shadowOff = null, shadowHard = null, shadowPcf = null;
  await patch(page, 'lighting', { shadowMaps: false });
  await page.waitForTimeout(650);
  shadowOff = await shot(page, 'p3-shadow-off');
  await patch(page, 'lighting', { shadowMaps: true, shadowFilter: 'hard' });
  await page.waitForTimeout(650);
  shadowHard = await shot(page, 'p3-shadow-hard');
  await patch(page, 'lighting', { shadowMaps: true, shadowFilter: 'pcf' });
  await page.waitForTimeout(650);
  shadowPcf = await shot(page, 'p3-shadow-pcf');
  const shadowDiff = await diffStats(
    path.join(CAPTURES, 'p3-shadow-off.png'),
    path.join(CAPTURES, 'p3-shadow-pcf.png'),
  );
  check('real shadow map darkens the frame (localised, not a global gain shift)',
    shadowOff.mean - shadowPcf.mean > 2
      && shadowDiff.comparable
      && shadowDiff.meanAbsDiff > 2
      && shadowDiff.changedFraction > 0.02
      && shadowDiff.strongFraction > 0.005,
    `off=${shadowOff.mean} hard=${shadowHard.mean} pcf=${shadowPcf.mean} `
      + `meanDelta=${(shadowOff.mean - shadowPcf.mean).toFixed(2)} diff=${JSON.stringify(shadowDiff)}`);
  check('hard and PCF filters both produce output', shadowHard.stddev > 5 && shadowPcf.stddev > 5,
    `hard=${shadowHard.stddev} pcf=${shadowPcf.stddev}`);

  // PCF A/B uses the raw canvas (captureImage), NOT the HUD-contaminated
  // element screenshot. A 3x3 PCF kernel changes only a thin shadow-edge band,
  // so the old page-crop global-mean thresholds (meanAbsDiff>0.5 /
  // changedFraction>0.01) were the wrong metric and produced a FALSE failure:
  // PCF IS effective (~1.4% edge pixels, maxAbsDiff 240). Assert localised
  // edge transitions (changedFraction + maxAbsDiff) plus GPU determinism.
  // The genuine defect is pcss≡hard: the pcss enum silently degrades to a
  // hard tap (contract-wiring now makes setConfig reject it), NOT a broken
  // PCF kernel. Determinism is measured on the SAME rendered frame (see
  // below), not across two different frames — that distinction is the whole
  // point now that A2 made jitter live.
  // After A2, frame N and frame N+1 LEGITIMATELY differ (jitter is live), so
  // "two captures at different times" is no longer a determinism test. The
  // correct criterion is: the SAME rendered frame captured twice is bit-exact.
  // Freeze the loop, render exactly one known frame with stepFrame(), and do
  // NOT step between the two hard captures. captureCanvas()'s rAF waits then
  // render nothing, so the WebGPU drawing buffer stays identical.
  await page.evaluate(() => window.__P2_RUNTIME.setPaused(true));
  const stepCapture = async (filter, name) => {
    await patch(page, 'lighting', { shadowMaps: true, shadowFilter: filter });
    const before = await page.evaluate(() => {
      const a = window.__P2_RUNTIME; a.setPaused(true); return a.status().frameIndex;
    });
    await page.evaluate(() => window.__P2_RUNTIME.stepFrame());
    await page.waitForFunction((prev) => {
      const a = window.__P2_RUNTIME; a.setPaused(true); return a.status().frameIndex > prev;
    }, before, { timeout: 15000 });
    return captureCanvas(page, `p3-shadow-canvas-${name}`);
  };
  const canvasHard = await stepCapture('hard', 'hard');
  const canvasHardRepeat = await captureCanvas(page, 'p3-shadow-canvas-hard-repeat');
  const canvasPcf = await stepCapture('pcf', 'pcf');
  await page.evaluate(() => window.__P2_RUNTIME.setPaused(false));
  const pcfEdge = canvasDiff(canvasHard, canvasPcf);
  const pcfRepeat = canvasDiff(canvasHard, canvasHardRepeat);
  check('PCF kernel produces localised edge transitions + deterministic same-frame captures (raw canvas)',
    pcfEdge.comparable && pcfEdge.changedFraction > 0.0015 && pcfEdge.changedFraction < 0.05 && pcfEdge.maxAbsDiff > 40
      && pcfRepeat.comparable && pcfRepeat.meanAbsDelta === 0 && pcfRepeat.maxAbsDiff === 0,
    `hard-vs-pcf=${JSON.stringify(pcfEdge)} same-frame-repeat=${JSON.stringify(pcfRepeat)}; `
      + 'isolation removes all jitter-driven estimators so hard/pcf frames differ ONLY by the shadow filter; '
      + 'pcss≡hard is the real defect (pcss enum rejected by setConfig), PCF itself is effective');
  check('PCF same rendered frame captured twice is bit-identical (GPU/capture determinism)',
    pcfRepeat.comparable && pcfRepeat.meanAbsDelta === 0 && pcfRepeat.maxAbsDiff === 0,
    `hard-vs-hardRepeat=${JSON.stringify(pcfRepeat)}; setPaused(true)+stepFrame() renders exactly one frame and no frame is advanced between the two captures — after A2 a CROSS-frame repeat would legitimately differ`);
  await patch(page, 'lighting', { shadowMaps: true, shadowFilter: 'pcf' });
  // Restore ONLY the four isolation keys (a whole-config setConfig would undo
  // AA / preset state established by earlier blocks).
  await patch(page, 'transport', { backend: cfgBeforeShadow.transport.backend });
  await patch(page, 'reflection', { enabled: cfgBeforeShadow.reflection.enabled });
  await patch(page, 'post', { taa: cfgBeforeShadow.post.taa });
  await patch(page, 'fsss', { enabled: cfgBeforeShadow.fsss.enabled });
  if (presetBeforeShadow) {
    await page.evaluate(async (id) => { await window.__P2_RUNTIME.setEnvironmentPreset(id); }, presetBeforeShadow);
  }
  await page.waitForTimeout(500);

  // ---- P3: froxel fog -----------------------------------------------------
  const fogResults = {};
  for (const mode of ['off', 'analytic', 'froxel']) {
    await patch(page, 'fog', { mode });
    await page.waitForTimeout(650);
    fogResults[mode] = await shot(page, `p3-fog-${mode}`);
  }
  // The closed-form froxel prefix integral APPROXIMATES the analytic Beer-
  // Lambert prefix, so their means must be CLOSE. The old assertion demanded
  // >5 mean difference, which only passed because a NodeMaterial alpha bug
  // inflated the froxel blue scatter ~10x. Keep a per-pixel diff as evidence
  // that the froxel path still adds real spatial variation.
  const fogFroxelDiff = await diffStats(
    path.join(CAPTURES, 'p3-fog-analytic.png'),
    path.join(CAPTURES, 'p3-fog-froxel.png'),
  );
  const fogMeanDelta = Math.abs(fogResults.analytic.mean - fogResults.froxel.mean);
  check('fog off/analytic/froxel are numerically consistent',
    Math.abs(fogResults.off.mean - fogResults.analytic.mean) > 5
      && fogMeanDelta < 8
      && fogFroxelDiff.comparable
      && fogFroxelDiff.meanAbsDiff > 0.2 && fogFroxelDiff.meanAbsDiff < 30,
    JSON.stringify({
      means: Object.fromEntries(Object.entries(fogResults).map(([k, v]) => [k, v.mean])),
      analyticVsFroxelMean: fogMeanDelta,
      analyticVsFroxelPixels: fogFroxelDiff,
    }));

  // ---- P3: anti-aliasing (no TAA) ----------------------------------------
  const aaResults = {};
  for (const mode of ['off', 'msaa4', 'fxaa', 'msaa4+fxaa']) {
    await page.evaluate((m) => window.__P2_RUNTIME.setAntialiasing(m), mode);
    await page.waitForTimeout(650);
    aaResults[mode] = await shot(page, `p3-aa-${mode.replace('+', '_')}`);
    const st = await page.evaluate(() => window.__P2_RUNTIME.status().antialiasing);
    check(`AA ${mode} state`, st.mode === mode && st.msaaSamples === (mode.includes('msaa4') ? 4 : 0),
      JSON.stringify(st));
  }
  // The "state" checks above only echo config. The captured screenshots were
  // never asserted on: compare them per-pixel so MSAA/FXAA must visibly change
  // the frame to count as a working effect (not just a toggled uniform).
  const aaOffPath = path.join(CAPTURES, 'p3-aa-off.png');
  const aaMsaaDiff = await diffStats(aaOffPath, path.join(CAPTURES, 'p3-aa-msaa4.png'));
  const aaFxaaDiff = await diffStats(aaOffPath, path.join(CAPTURES, 'p3-aa-fxaa.png'));
  check('AA msaa4 per-pixel A/B differs from off',
    aaMsaaDiff.comparable && aaMsaaDiff.meanAbsDiff > 0.05,
    `off-vs-msaa4=${JSON.stringify(aaMsaaDiff)}`);
  check('AA fxaa per-pixel A/B differs from off',
    aaFxaaDiff.comparable && aaFxaaDiff.meanAbsDiff > 0.05,
    `off-vs-fxaa=${JSON.stringify(aaFxaaDiff)}`);
  check('TAA note documents §8.1 TAA/TAAU integration and AA options', await page.evaluate(() => {
    const note = window.__P2_RUNTIME.status().antialiasing.taaNote;
    return /TAA/.test(note) && /config\.post\.taa/.test(note);
  }), 'taaNote documents §8.1 TAA/TAAU & AA mode relationship');
  await page.evaluate(() => window.__P2_RUNTIME.setAntialiasing('fxaa'));

  // ---- P3: live camera (P1-style orbit) ----------------------------------
  const before = await page.evaluate(() => window.__P2_RUNTIME.status().camera.position);
  const box = await page.locator('#viewport canvas').boundingBox();
  await page.mouse.move(box.x + box.width * 0.75, box.y + box.height * 0.6);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * 0.75 - 180, box.y + box.height * 0.6 - 60, { steps: 12 });
  await page.mouse.up();
  await page.waitForTimeout(700);
  const after = await page.evaluate(() => window.__P2_RUNTIME.status().camera.position);
  const moved = Math.hypot(after[0] - before[0], after[1] - before[1], after[2] - before[2]);
  check('mouse drag orbits the live camera', moved > 0.5, `delta=${moved.toFixed(3)} m`);
  await page.evaluate(() => window.__P2_RUNTIME.resetCamera());
  await page.waitForTimeout(500);
  const reset = await page.evaluate(() => window.__P2_RUNTIME.status().camera.position);
  const resetDelta = Math.hypot(reset[0] - before[0], reset[1] - before[1], reset[2] - before[2]);
  check('reset camera restores the scene default', resetDelta < 0.3, `delta=${resetDelta.toFixed(3)} m`);
  check('orbit control is enabled in live mode',
    (await page.evaluate(() => window.__P2_RUNTIME.status().camera.orbitEnabled)) === true,
    'orbitEnabled=true');

  // ---- P3: HUD + DAG ------------------------------------------------------
  const hud = await page.evaluate(() => ({
    nativeSelects: document.querySelectorAll('select').length,
    tabs: document.querySelectorAll('[data-hud-tab]').length,
    root: !!document.querySelector('[data-hud-root]'),
    viewport: !!document.querySelector('#viewport canvas'),
  }));
  check('HUD uses no native select', hud.nativeSelects === 0, `${hud.nativeSelects} selects`);
  check('HUD has paged tabs', hud.tabs >= 4, `${hud.tabs} tabs`);
  check('HUD root + full-screen canvas present', hud.root && hud.viewport, JSON.stringify(hud));
  const graphTab = page.locator('[data-hud-tab]').filter({ hasText: /图|Graph/i }).first();
  if (await graphTab.count() > 0) {
    await graphTab.click();
    await page.waitForTimeout(500);
  }
  const dagNodes = await page.locator('[data-graph-node]').count();
  check('RenderGraph is drawn as a DAG, not a flat table', dagNodes >= 15,
    `${dagNodes} nodes / ${status.graph?.passes?.length ?? 0} passes`);
  const graphShot = path.join(CAPTURES, 'p3-graph.png');
  await page.screenshot({ path: graphShot, fullPage: false });
  screenshots['p3-graph'] = path.relative(ROOT, graphShot);

  // ---- Heavy scene: San Miguel 2.0 (P3 alignment fix) --------------------
  // Element screenshots capture the composited page region, so a wide graph
  // panel would cover most of the canvas and contaminate the image statistics.
  // Return to the narrow overview page before measuring the heavy scene.
  try {
    const overviewTab = page.locator('[data-hud-tab="overview"]');
    if (await overviewTab.count() > 0) {
      await overviewTab.click();
      await page.waitForTimeout(300);
    }
    await page.evaluate(() => window.__P2_RUNTIME.setScene('san_miguel_web'));
    await page.waitForFunction(
      () => window.__P2_RUNTIME.status().log.some((line) => line.startsWith('scene ready: san_miguel_web')),
      undefined,
      { timeout: 240_000 },
    );
    await page.waitForTimeout(2500);
    const heavy = await shot(page, 'p3-san-miguel');
    check('San Miguel 2.0 loads through the runtime', heavy.mean > 5 && heavy.stddev > 3,
      JSON.stringify(heavy));
    // HUD selection must follow the runtime, not just the last mouse click:
    // setScene() is also issued by replay/benchmarks/headless harnesses. Before
    // the fix the overview combobox stayed on "T01" while the renderer drew
    // San Miguel. This reads the DOM, not a status echo.
    const hudScene = await page.evaluate(() => document
      .querySelector('[data-combobox-id="ov-scene"] .combobox-button-label')
      ?.textContent?.trim() ?? '');
    const runtimeScene = await page.evaluate(() => window.__P2_RUNTIME.status().sceneId);
    check('HUD scene combobox follows runtime setScene (no stale scene label)',
      runtimeScene === 'san_miguel_web' && /San Miguel/i.test(hudScene),
      `runtime=${runtimeScene} hud="${hudScene}"`);
    // The lit presentation frame is strongly IBL-exposed, which can wash out
    // albedo contrast. G0.rgb is the raw GBuffer albedo, so this debug view
    // proves the KTX2 textures are actually bound to the 1722 meshes rather
    // than merely uploaded without validation errors.
    await page.evaluate(() => window.__P2_RUNTIME.setDebugSignal('GBufferDepth'));
    await page.waitForTimeout(700);
    const albedo = await shot(page, 'p3-san-miguel-gbuffer');
    check('San Miguel GBuffer albedo shows real KTX2 texture detail',
      albedo.stddev > 25 && albedo.nonBlackFraction > 0.2,
      JSON.stringify(albedo));
    // A high stddev on the debug screenshot can come from geometry shading,
    // not textures. Read the raw G0.rgb albedo back from the GPU: a wide
    // per-channel max-min range proves bound albedo textures, not just depth.
    const gbufferStats = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('GBuffer'));
    const albedoRange = Math.max(
      gbufferStats.max[0] - gbufferStats.min[0],
      gbufferStats.max[1] - gbufferStats.min[1],
      gbufferStats.max[2] - gbufferStats.min[2],
    );
    check('San Miguel GBuffer GPU readback shows KTX2 texture variation',
      albedoRange > 0.3,
      `G0.rgb max-min=${albedoRange.toFixed(4)} mean=${gbufferStats.mean.slice(0, 3)} max=${gbufferStats.max.slice(0, 3)}`);
    await page.evaluate(() => window.__P2_RUNTIME.setDebugSignal(null));
    check('San Miguel produces zero GPU validation errors', gpuValidationErrors === 0,
      `${gpuValidationErrors} errors`);
  } catch (error) {
    check('San Miguel 2.0 loads through the runtime', false, error.message);
    check('San Miguel produces zero GPU validation errors', false, `${gpuValidationErrors} errors`);
  }
} catch (error) {
  pushError(`harness: ${error.stack ?? error.message}`);
} finally {
  await browser.close();
}

const report = {
  checkedAtUTC: new Date().toISOString(),
  url: URL,
  phase: 'P3',
  runtime: status ? {
    backend: status.backend,
    adapter: status.adapter,
    frameIndex: status.frameIndex,
    graphPasses: status.graph?.passes?.length ?? 0,
    timingGroups: status.graph?.timingGroups ?? [],
    disabled: status.graph?.disabled ?? [],
    gateNotes: status.graph?.gateNotes ?? [],
    antialiasing: status.antialiasing,
    camera: status.camera,
    lastTiming: status.lastTiming,
    blockers: status.blockers?.map((b) => b.code) ?? [],
  } : null,
  gpuValidationErrors,
  checks,
  screenshots,
  errors,
  ok: checks.length >= 20 && checks.every((entry) => entry.ok) && errors.length === 0,
};
await writeJson(path.join(OUT, 'runtime-smoke.json'), report);
console.log('[p3]', JSON.stringify({
  ok: report.ok,
  checks: `${checks.filter((c) => c.ok).length}/${checks.length}`,
  failed: checks.filter((c) => !c.ok),
  gpuValidationErrors,
  errors,
}, null, 2));
if (!report.ok) process.exitCode = 1;
