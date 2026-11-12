/**
 * Official cross-scene heavy-scene render regression (P3).
 * Start the Vite dev server first: `pnpm dev` (port 5189), then `pnpm verify:heavy`.
 *
 * Why this harness exists: the San Miguel sky-sentinel fix was originally
 * guarded by `G0.a zeroAlphaFraction < 0.08`. That number is a property of the
 * authored camera, not of correctness. A real-Chrome sweep measured genuine
 * sky coverage of 8.3% on Bistro, 3.0% on San Miguel and 0% on Sponza, so the
 * absolute gate flagged a perfectly good Bistro frame as a defect.
 *
 * The portable invariant is physical: G0.a==0 is the black MRT clear. Any
 * zero-alpha pixel carrying albedo is geometry whose UNORM8 depth quantised
 * to 0 (the GBUFFER_SKY_SENTINEL_DEPTH_COLLISION defect). `zeroAlphaFraction`
 * is recorded as evidence only and is NEVER a gate. G3.a is measured too but
 * cannot classify sky: the GBuffer material writes 1 and the clear leaves 1.
 *
 * Rung-1 (raw UNORM8 G0/G3 readback) + rung-2 (raw-canvas image) evidence,
 * per the project-level `webgpu-render-debug` skill.
 */
import path from 'node:path';
import sharp from 'sharp';
import {
  openRuntime, captureCanvas, readGBufferAttachments, readSignals,
  froxelSliceBanding, g0ZeroAlphaPopulation, skySentinelVerdict, SKY_SENTINEL_LIMITS,
} from './feature-probe.mjs';
import { ROOT, writeJson } from '../cook/util.mjs';

const SCENES = ['bistro_web', 'sponza_intel_web', 'san_miguel_web'];
const SIGNALS = [
  'FinalHDR', 'FoggedHDR', 'ClearOpaqueHDR', 'IndirectSpecularRadiance',
  'VelocityBuffer', 'AOFilteredDepth', 'ConservativeHiZ', 'TransparentAccum',
];
const OUT = path.join(ROOT, 'reports', 'p2');
const CAPTURES = path.join(OUT, 'captures');
const LIMITS = {
  nearWhiteFraction: 0.05,
  minStddev: 5,
  ...SKY_SENTINEL_LIMITS,
};

const checks = [];
const check = (name, ok, detail = '') => checks.push({ name, ok: ok === true, detail });

/**
 * P11_Medium froxel-atlas banding metric. The atlas is FROXEL_COLS x
 * FROXEL_ROWS (8x3) cells; sampling it with fract(uv()*(8,3)) tiled the
 * transmittance field 8x3 times over the screen, leaving hard full-width steps
 * at y=H/3 and y=2H/3. `FogPrefix` debug shows the alpha (transmittance)
 * channel, so a row-profile step there is direct GPU evidence.
 *
 * y=H/3 is RECORD ONLY: in Sponza it coincides with the wall/floor geometry
 * edge and stays large even with analytic fog (measured 26.53). y=2H/3 is the
 * clean boundary (pre-fix 8.01 vs analytic 1.29, controls <=1.5).
 */
async function fogPrefixBanding(file) {
  const { data, info } = await sharp(file).raw().toBuffer({ resolveWithObject: true });
  const ch = info.channels, W = info.width, H = info.height;
  const row = new Float64Array(H);
  for (let y = 0; y < H; y += 1) {
    let s = 0;
    for (let x = 0; x < W; x += 1) {
      const p = (y * W + x) * ch;
      s += (data[p] + data[p + 1] + data[p + 2]) / 3;
    }
    row[y] = s / W;
  }
  const avg = (a, b) => {
    let s = 0;
    for (let y = Math.max(0, a); y < Math.min(H, b); y += 1) s += row[y];
    return s / (Math.min(H, b) - Math.max(0, a));
  };
  const step = (y) => Math.abs(avg(y + 2, y + 14) - avg(y - 14, y - 2));
  const r2 = (x) => Math.round(x * 100) / 100;
  const controls = [H / 6, H / 2, 5 * H / 6].map((y) => r2(step(Math.round(y))));
  return {
    atThird: r2(step(Math.round(H / 3))),
    atTwoThirds: r2(step(Math.round(2 * H / 3))),
    controls,
    controlMax: Math.max(...controls),
  };
}

// Step 1 of the debug skill: a tight red loop that does not need a GPU. If the
// predicate cannot reject a pre-fix population (zero-alpha pixels carrying
// albedo), none of the GPU assertions below can ever detect the real defect.
const cleanPopulation = {
  pixels: 100, zeroAlphaCount: 8, zeroAlphaFraction: 0.08,
  amongZeroAlpha: { rgbMean: 0, rgbNonZeroFraction: 0, rgbMax: 0, channelMax: 0, g3AlphaMean: 1 },
  amongGeometry: { count: 92, fraction: 0.92, rgbMean: 48.2 },
  g3ZeroAlphaFraction: 0,
};
const preFixPopulation = {
  ...cleanPopulation,
  amongZeroAlpha: { ...cleanPopulation.amongZeroAlpha, channelMax: 232, rgbMean: 76.4, rgbNonZeroFraction: 0.97 },
};
check('sky-sentinel predicate is falsifiable (synthetic pre-fix albedo-on-zero-alpha turns it red)',
  skySentinelVerdict(preFixPopulation).ok === false && skySentinelVerdict(cleanPopulation).ok === true,
  `preFix=${skySentinelVerdict(preFixPopulation).reasons.join('; ')} clean=ok`);

const { browser, page, errors } = await openRuntime();
const scenes = [];

try {
  for (const scene of SCENES) {
    const entry = { sceneId: scene, error: null };
    const errorsBefore = errors.length;
    try {
      await page.evaluate((id) => window.__P2_RUNTIME.setScene(id), scene);
      await page.waitForFunction(
        (id) => window.__P2_RUNTIME.status().log.some((line) => line.startsWith(`scene ready: ${id}`)),
        scene, { timeout: 240_000 },
      );
      // Same presentation contract for every scene: IBL on, analytic sky.
      // Without it the default strict_screen / black environment deliberately
      // produces a near-black frame that is a lighting policy, not an asset bug.
      await page.evaluate(() => {
        const api = window.__P2_RUNTIME;
        const c = api.getConfig();
        api.setConfig({
          ...c,
          inputMode: 'presentation',
          lighting: { ...c.lighting, environmentDiffuse: true, environmentSpecular: true },
          reflection: { ...c.reflection, fallback: 'environment' },
        });
        api.setEnvironmentPreset('gradient_sky');
      });
      await page.waitForTimeout(3000);

      entry.image = await captureCanvas(page, path.join(CAPTURES, `heavy-${scene}-final.png`));
      entry.gbuffer = await readGBufferAttachments(page);
      entry.population = await g0ZeroAlphaPopulation(page);
      entry.signals = await readSignals(page, SIGNALS);
      entry.status = await page.evaluate(() => {
        const s = window.__P2_RUNTIME.status();
        return {
          sceneId: s.sceneId,
          environmentPresetId: s.environmentPresetId,
          frameIndex: s.frameIndex,
          inputMode: s.inputMode,
        };
      });
      // Debug-view captures make the MRT evidence inspectable by a human.
      await page.evaluate(() => window.__P2_RUNTIME.setDebugSignal('GBuffer'));
      await page.waitForTimeout(400);
      await captureCanvas(page, path.join(CAPTURES, `heavy-${scene}-GBuffer.png`));
      // FogPrefix debug renders the alpha (transmittance) channel. Its row
      // profile is the GPU evidence for the froxel-atlas row banding gate, and
      // comparing froxel vs analytic on smooth pixels catches Z-slice stair-stepping.
      await page.evaluate(() => window.__P2_RUNTIME.setDebugSignal('FogPrefix'));
      await page.waitForTimeout(400);
      const fogFile = path.join(CAPTURES, `heavy-${scene}-FogPrefix.png`);
      await captureCanvas(page, fogFile);
      entry.fogBanding = await fogPrefixBanding(fogFile);
      await page.evaluate(() => {
        const api = window.__P2_RUNTIME;
        const c = api.getConfig();
        api.setConfig({ ...c, fog: { ...c.fog, mode: 'analytic' } });
      });
      await page.waitForTimeout(300);
      const anaFogFile = path.join(CAPTURES, `heavy-${scene}-FogPrefix-analytic.png`);
      await captureCanvas(page, anaFogFile);
      entry.sliceBanding = await froxelSliceBanding(fogFile, anaFogFile);
      await page.evaluate(() => {
        const api = window.__P2_RUNTIME;
        const c = api.getConfig();
        api.setConfig({ ...c, fog: { ...c.fog, mode: 'froxel' } });
        api.setDebugSignal(null);
      });
    } catch (e) {
      entry.error = String(e?.stack ?? e);
    }

    entry.gpuErrors = errors.slice(errorsBefore).filter((e) => /GPUValidationError/i.test(e)).length;
    entry.nanInf = Object.values(entry.signals ?? {}).reduce(
      (n, s) => n + (s?.nanCount ?? 0) + (s?.infCount ?? 0), 0,
    );
    const pop = entry.population;
    const verdict = skySentinelVerdict(pop);
    entry.sentinelVerdict = verdict;
    const g0 = entry.gbuffer?.g0;

    check(`${scene}: loads and renders the requested scene on WebGPU`,
      !entry.error && entry.status?.sceneId === scene,
      entry.error ?? `status=${JSON.stringify(entry.status ?? null)}`);
    check(`${scene}: zero GPU validation errors during load and render`,
      entry.gpuErrors === 0, `gpuErrors=${entry.gpuErrors}`);
    check(`${scene}: raw canvas is a lit, non-flat frame`,
      !!entry.image && entry.image.stddev > LIMITS.minStddev
        && entry.image.mean > 5 && entry.image.mean < 250 && entry.image.nonBlackFraction > 0.5,
      `mean=${entry.image?.mean ?? '—'} stddev=${entry.image?.stddev ?? '—'} `
        + `nonBlackFraction=${entry.image?.nonBlackFraction ?? '—'}`);
    check(`${scene}: no flat near-white shards from sky-filled geometry`,
      !!entry.image && entry.image.nearWhiteFraction < LIMITS.nearWhiteFraction,
      `nearWhiteFraction=${entry.image?.nearWhiteFraction ?? '—'} (pre-fix San Miguel 0.235)`);
    check(`${scene}: GBuffer sky sentinel has no geometry depth collision (physical invariant)`,
      verdict.ok, verdict.detail + (verdict.reasons.length ? ` FAIL=${verdict.reasons.join('; ')}` : ''));
    check(`${scene}: all four GBuffer MRT attachments readable with real albedo variation`,
      !entry.gbuffer?.error && !!entry.gbuffer?.g3 && !!g0
        && Math.max(...g0.max.slice(0, 3)) > 0.5,
      `error=${entry.gbuffer?.error ?? 'none'} G0.rgb max=${g0?.max.slice(0, 3) ?? '—'}`);
    check(`${scene}: semantic signals contain no NaN/Inf`,
      Object.keys(entry.signals ?? {}).length === SIGNALS.length && entry.nanInf === 0,
      `signals=${Object.keys(entry.signals ?? {}).length}/${SIGNALS.length} nanInf=${entry.nanInf}`);
    const fb = entry.fogBanding;
    check(`${scene}: FogPrefix transmittance has no froxel-atlas row banding`,
      !!fb && fb.atTwoThirds < 4,
      `step@2H/3=${fb?.atTwoThirds ?? '—'} [GATE <4; pre-fix 8.01, analytic 1.29] `
        + `step@H/3=${fb?.atThird ?? '—'} [RECORD ONLY: coincides with Sponza wall/floor edge, analytic 26.53] `
        + `controls=${JSON.stringify(fb?.controls ?? [])} controlMax=${fb?.controlMax ?? '—'}`);
    const sb = entry.sliceBanding;
    check(`${scene}: FogPrefix has no froxel depth-slice contour banding on smooth surfaces`,
      !!sb && sb.comparable && sb.contourFraction < 0.0005,
      `contourFraction=${sb?.contourFraction ?? '—'} (${sb?.contourPixels ?? '—'} px) `
        + `maxSmoothStep=${sb?.maxSmoothStep ?? '—'}/255 (pre-fix 0.0021-0.0067 / 2700-8700 px from floor() Z-slice lookup)`);
    if (scene === 'sponza_intel_web') {
      const spTransA = entry.signals?.TransparentAccum?.mean?.[3] ?? 1;
      check('sponza_intel_web: TransparentAccum GPU readback masks blend decals and occludes against opaque depth',
        spTransA > 0 && spTransA < 0.10,
        `TransparentAccum.a mean=${spTransA} (pre-fix 0.26654: dirt_decal ignored texture alpha and rendered X-ray through walls)`);
    }
    if (scene === 'san_miguel_web') {
      const smBlack = entry.population?.amongGeometry?.pitchBlackFraction ?? 1;
      check('san_miguel_web: foliage alpha cutout discards black leaf quad borders on GPU readback',
        smBlack < 0.04,
        `amongGeometry.pitchBlackFraction=${smBlack} (pre-fix 0.149)`);
    }

    scenes.push(entry);
  }
} finally {
  await browser.close();
}

const skyScenes = scenes.filter((s) => (s.population?.zeroAlphaCount ?? 0) > 0);
check('cross-scene: all three heavy scenes were exercised in one browser session',
  scenes.length === SCENES.length && scenes.every((s) => !s.error),
  `scenes=${scenes.map((s) => `${s.sceneId}${s.error ? ':ERROR' : ''}`).join(', ')}`);
check('cross-scene: genuine sky clears exist and still pass (no absolute sky-fraction gate)',
  skyScenes.length > 0 && skyScenes.every((s) => s.sentinelVerdict.ok),
  skyScenes.map((s) => `${s.sceneId}: zeroAlphaFraction=${s.population.zeroAlphaFraction} `
    + `[Bistro 0.083 would fail the old <0.08 gate] channelMax=${s.population.amongZeroAlpha.channelMax}`)
    .join(' | ') || 'no sky pixels in any scene');
// This documents the DISPROVED old argument with this round's GPU bytes. If a
// future change makes the MRT clear G3.a=0 on sky, rebaseline this check per
// the skill's step 6 instead of silently reusing G3.a as a sky flag.
check('cross-scene: raw G3 disproves "G3.a=1 means no sky" (measured on zero-alpha sky pixels)',
  skyScenes.length > 0 && skyScenes.every((s) => s.population.g3ZeroAlphaFraction === 0
    && s.population.amongZeroAlpha.g3AlphaMean > 0.99),
  skyScenes.map((s) => `${s.sceneId}: g3a@zero=${s.population.amongZeroAlpha.g3AlphaMean} `
    + `g3ZeroAlphaFraction=${s.population.g3ZeroAlphaFraction}`).join(' | ') || 'no sky pixels');

const report = {
  checkedAtUTC: new Date().toISOString(),
  phase: 'P3-heavy-scene-cross-check',
  scenes: SCENES,
  limits: LIMITS,
  invariant: 'G0.a==0 pixels must be the black MRT clear; albedo on those pixels is a UNORM8 depth/sentinel collision. zeroAlphaFraction is RECORD ONLY (camera-dependent). G3.a is measured but NOT a sky discriminator.',
  evidence: scenes,
  checks,
  errors,
  ok: checks.every((c) => c.ok) && errors.length === 0 && scenes.length === SCENES.length,
};
await writeJson(path.join(OUT, 'heavy-scenes.json'), report);
console.log('[verify:heavy]', JSON.stringify({
  ok: report.ok,
  passed: checks.filter((c) => c.ok).length,
  total: checks.length,
  skyCoverage: Object.fromEntries(scenes.map((s) => [s.sceneId, s.population?.zeroAlphaFraction ?? null])),
  failures: checks.filter((c) => !c.ok).map((c) => `${c.name}: ${c.detail}`),
  errors: errors.slice(0, 10),
}, null, 2));
if (!report.ok) process.exitCode = 1;
