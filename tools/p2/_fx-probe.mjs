/**
 * shader-fix GPU evidence probe (READ-ONLY, never writes shared reports).
 *
 * Uses window.__P2_RUNTIME.readSignalStats() for signal-level numerics and
 * captureImage() (HUD-free WebGPU canvas) for per-pixel A/B diffs. Covers:
 *   - 6-frame temporal stability of DirectionalRadiance / IndirectDiffuseIrradiance
 *   - transport.scale step: DR immediate, IDI lagging convergence
 *   - SSR confidence (IndirectSpecularRadiance.a) scaling with ssrStrength + fallback
 *   - FSSS-A multi-scale A/B (enabled vs disabled, strength monotonic, T=1 invariant)
 *   - AOFilteredDepth vs ConservativeHiZ distribution
 *   - debug view linearity (no ACES/gamma) and alpha visualisation
 *
 * Usage: P2_PORT=5189 pnpm dev  (in another shell)
 *   node tools/p2/_fx-probe.mjs > <your-own-file>.json
 */
import { chromium } from 'playwright-core';
import sharp from 'sharp';

const URL = process.env.P2_URL ?? 'http://127.0.0.1:5189/';
const CHROME = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const FLAGS = ['--enable-unsafe-webgpu', '--no-sandbox'];

const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: FLAGS });
const out = { url: URL, pageErrors: [], consoleErrors: [], phases: {} };
try {
  const page = await browser.newPage({ viewport: { width: 960, height: 540 }, deviceScaleFactor: 1 });
  page.on('pageerror', (e) => out.pageErrors.push(String(e.message)));
  page.on('console', (m) => {
    if (m.type() === 'error' && !/favicon/.test(m.text())) out.consoleErrors.push(m.text());
  });
  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().phase === 'ready', undefined, { timeout: 180000 });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().frameIndex >= 12, undefined, { timeout: 120000 });

  const wait = (ms) => page.waitForTimeout(ms);
  const read = (sig) => page.evaluate((s) => window.__P2_RUNTIME.readSignalStats(s), sig);
  const mean = (r) => r.mean.map((v) => Math.round(v * 100000) / 100000);
  const setPart = (part, value) => page.evaluate(([p, v]) => {
    const a = window.__P2_RUNTIME, c = a.getConfig();
    a.setConfig({ ...c, [p]: { ...c[p], ...v } });
  }, [part, value]);
  const setConfig = (next) => page.evaluate((v) => window.__P2_RUNTIME.setConfig(v), next);
  const getConfig = () => page.evaluate(() => window.__P2_RUNTIME.getConfig());

  async function grabCanvas() {
    const url = await page.evaluate(() => window.__P2_RUNTIME.captureImage());
    return Buffer.from(url.split(',')[1], 'base64');
  }
  async function canvasDiff(bufA, bufB) {
    const [a, b] = await Promise.all([
      sharp(bufA).raw().toBuffer({ resolveWithObject: true }),
      sharp(bufB).raw().toBuffer({ resolveWithObject: true }),
    ]);
    if (a.info.width !== b.info.width || a.info.height !== b.info.height) {
      return { comparable: false };
    }
    const ch = a.info.channels;
    const pixels = a.info.width * a.info.height;
    let sum = 0, changed = 0;
    for (let i = 0; i < pixels; i += 1) {
      const p = i * ch;
      const la = (a.data[p] + a.data[p + 1] + a.data[p + 2]) / 3;
      const lb = (b.data[p] + b.data[p + 1] + b.data[p + 2]) / 3;
      const d = Math.abs(la - lb);
      sum += d;
      if (d > 6) changed += 1;
    }
    return {
      meanAbsDiff: Math.round((sum / pixels) * 100) / 100,
      changedFraction: Math.round((changed / pixels) * 10000) / 10000,
    };
  }
  async function canvasAvg(buf) {
    const { data, info } = await sharp(buf).raw().toBuffer({ resolveWithObject: true });
    const rgb = [0, 0, 0];
    const px = info.width * info.height;
    for (let i = 0; i < data.length; i += info.channels) {
      rgb[0] += data[i]; rgb[1] += data[i + 1]; rgb[2] += data[i + 2];
    }
    return rgb.map((v) => Math.round((v / px) * 100) / 100);
  }

  // ---- Phase 0: baseline (strict_screen) ---------------------------------
  await wait(700);
  const baseline = {};
  for (const s of ['DirectionalRadiance', 'IndirectDiffuseIrradiance', 'GIHistory',
    'AOFilteredDepth', 'ConservativeHiZ', 'IndirectSpecularRadiance',
    'FoggedHDR', 'FinalHDR', 'VelocityBuffer']) baseline[s] = await read(s);
  out.phases.baseline = Object.fromEntries(Object.entries(baseline).map(([k, v]) => [k, {
    mean: mean(v), min: v.min, max: v.max, zeroAlphaFraction: v.zeroAlphaFraction,
    nan: v.nanCount, inf: v.infCount,
  }]));

  // ---- Phase 1: 6-frame temporal stability --------------------------------
  // DR must NOT be bit-identical across frames; IDI (history-smoothed) differs.
  const frames = [];
  for (let i = 0; i < 6; i += 1) {
    await wait(220);
    const dr = await read('DirectionalRadiance');
    const idi = await read('IndirectDiffuseIrradiance');
    const fi = await page.evaluate(() => window.__P2_RUNTIME.status().frameIndex);
    frames.push({ frameIndex: fi, dr: mean(dr), idi: mean(idi) });
  }
  out.phases.temporal = { frames };

  // ---- Phase 2: transport.scale step (DR immediate, IDI lags) -------------
  const base = await getConfig();
  const step = async () => {
    await page.evaluate(() => window.__P2_RUNTIME.stepFrame());
    await wait(230);
  };
  const pair = async () => ({ dr: mean(await read('DirectionalRadiance')), idi: mean(await read('IndirectDiffuseIrradiance')) });
  const settle = async (scale, n) => {
    await setConfig({ ...base, transport: { ...base.transport, scale } });
    for (let i = 0; i < n; i += 1) await step();
  };
  await page.evaluate(() => window.__P2_RUNTIME.setPaused(true));
  await wait(250);
  await settle(0.5, 4);
  const steady = await pair();
  const stepRows = [{ phase: 'steady0.5', ...steady }];
  await setConfig({ ...base, transport: { ...base.transport, scale: 1.0 } });
  for (let i = 0; i < 6; i += 1) {
    await step();
    stepRows.push({ phase: `scale1.0_f${i}`, ...(await pair()) });
  }
  for (const r of stepRows) {
    r.l1 = Math.round(r.dr.reduce((a, v, k) => a + Math.abs(v - r.idi[k]), 0) * 100000) / 100000;
  }
  out.phases.step = stepRows;
  await setConfig(base);
  await page.evaluate(() => window.__P2_RUNTIME.setPaused(false));
  await wait(500);

  // ---- Phase 3: SSR confidence scales with ssrStrength + fallback ---------
  const ssrOn = await read('IndirectSpecularRadiance');
  await setPart('reflection', { enabled: false });
  await wait(650);
  const ssrOff = await read('IndirectSpecularRadiance');
  await setPart('reflection', { enabled: true });
  // presentation + IBL so fallback differences are visible
  await page.evaluate(() => {
    const a = window.__P2_RUNTIME, c = a.getConfig();
    a.setConfig({ ...c, inputMode: 'presentation',
      lighting: { ...c.lighting, environmentDiffuse: true, environmentSpecular: true } });
  });
  await page.evaluate(() => window.__P2_RUNTIME.setEnvironmentPreset('studio_small_09_1k'));
  await wait(900);
  await setPart('reflection', { fallback: 'environment' });
  await wait(650);
  const fbEnv = await read('ClearOpaqueHDR');
  await setPart('reflection', { fallback: 'probe' });
  await wait(650);
  const fbProbe = await read('ClearOpaqueHDR');
  await setPart('reflection', { fallback: 'none' });
  await wait(500);
  const fbNone = await read('ClearOpaqueHDR');
  out.phases.ssr = {
    on: { mean: mean(ssrOn), max: ssrOn.max, zeroAlphaFraction: ssrOn.zeroAlphaFraction },
    off: { mean: mean(ssrOff), max: ssrOff.max, zeroAlphaFraction: ssrOff.zeroAlphaFraction },
    fallbackEnv: mean(fbEnv), fallbackProbe: mean(fbProbe), fallbackNone: mean(fbNone),
    envVsProbeL1: Math.round(mean(fbEnv).reduce((a, v, k) => a + Math.abs(v - mean(fbProbe)[k]), 0) * 100000) / 100000,
  };
  // restore
  await setConfig(base);
  await page.evaluate(() => window.__P2_RUNTIME.setInputMode('live'));
  await wait(700);

  // ---- Phase 4: FSSS-A multi-scale A/B ------------------------------------
  await page.evaluate(() => window.__P2_RUNTIME.setDebugSignal(null));
  await setPart('fsss', { enabled: false, strength: 0.9 });
  await wait(700);
  const fsssOffCanvas = await grabCanvas();
  const fsssOffFog = await read('FoggedHDR');
  const fsssOffFinal = await read('FinalHDR');
  await setPart('fsss', { enabled: true, strength: 0.9 });
  await wait(700);
  const fsssOnCanvas = await grabCanvas();
  const fsssOnFog = await read('FoggedHDR');
  const fsssOnFinal = await read('FinalHDR');
  const abDiff = await canvasDiff(fsssOffCanvas, fsssOnCanvas);
  // strength monotonic: 0 / 0.2 / 0.5 / 0.9 relative to the enabled=false canvas
  const strength = [];
  for (const st of [0, 0.2, 0.5, 0.9]) {
    await setPart('fsss', { enabled: true, strength: st });
    await wait(520);
    const c = await grabCanvas();
    const d = await canvasDiff(fsssOffCanvas, c);
    strength.push({ strength: st, ...d });
  }
  // T=1 invariant: fog off -> no participating medium -> no blur
  await setPart('fog', { mode: 'off' });
  await setPart('fsss', { enabled: false, strength: 0.9 });
  await wait(650);
  const t1Off = await grabCanvas();
  await setPart('fsss', { enabled: true, strength: 0.9 });
  await wait(650);
  const t1On = await grabCanvas();
  const t1Diff = await canvasDiff(t1Off, t1On);
  out.phases.fsss = {
    abDiff,
    fogMeanOff: mean(fsssOffFog), fogMeanOn: mean(fsssOnFog),
    finalMeanOff: mean(fsssOffFinal), finalMeanOn: mean(fsssOnFinal),
    strength, t1InvariantDiff: t1Diff,
  };
  await setConfig(base);
  await wait(600);

  // ---- Phase 5: AO vs HiZ explicit distribution ---------------------------
  const ao = await read('AOFilteredDepth');
  const hiz = await read('ConservativeHiZ');
  out.phases.aoHiz = {
    ao: { mean: mean(ao), min: ao.min, max: ao.max },
    hiz: { mean: mean(hiz), min: hiz.min, max: hiz.max },
    meanL1: Math.round(mean(ao).reduce((a, v, k) => a + Math.abs(v - mean(hiz)[k]), 0) * 100000) / 100000,
  };

  // ---- Phase 6: debug view linearity + alpha ------------------------------
  const debug = {};
  for (const sig of ['AOFilteredDepth', 'ConservativeHiZ', 'FogPrefix', 'VelocityBuffer', 'FinalHDR', null]) {
    await page.evaluate((s) => window.__P2_RUNTIME.setDebugSignal(s), sig);
    await wait(420);
    debug[sig ?? 'normal'] = await canvasAvg(await grabCanvas());
  }
  await page.evaluate(() => window.__P2_RUNTIME.setDebugSignal(null));
  out.phases.debug = debug;

  // ---- NaN/Inf sweep over all readable signals ----------------------------
  const all = ['GBuffer', 'VelocityBuffer', 'TransparentAccum', 'AOFilteredDepth', 'ConservativeHiZ',
    'History', 'GIHistory', 'DirectDiffuseIrradiance', 'DirectSpecularRadiance', 'SourceRadiance',
    'DirectionalRadiance', 'IndirectDiffuseIrradiance', 'IndirectSpecularRadiance', 'ReflectionSourceHDR',
    'ClearOpaqueHDR', 'FogPrefix', 'FoggedHDR', 'FinalHDR'];
  let nan = 0, inf = 0;
  for (const s of all) { const r = await read(s); nan += r.nanCount; inf += r.infCount; }
  out.phases.nanInf = { signals: all.length, nanCount: nan, infCount: inf };
} catch (e) {
  out.fatal = String(e.stack ?? e.message);
} finally {
  await browser.close();
}
console.log(JSON.stringify(out, null, 2));
