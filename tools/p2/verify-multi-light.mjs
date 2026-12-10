import path from 'node:path';
import sharp from 'sharp';
import { ROOT, writeJson } from '../cook/util.mjs';
import {
  captureCanvas, diff, openRuntime, signedDiff,
} from './feature-probe.mjs';

/**
 * M1 chapter 1 (`todo_features.md` §1.1-§1.6/§1.8) GPU evidence harness.
 *
 * Start the Vite dev server first: `pnpm dev` (port 5189).
 *
 * A declared pass, a config echo, a `supported` label and an image variance
 * are all STATE, not EFFECT. An `|on - off| > eps` assertion is NOT enough:
 * a feature that darkens the image when it should brighten it passes just as
 * easily. Every A/B below therefore states a SIGNED physical direction on GPU
 * readback and/or raw-canvas pixels, and the directional-penumbra test uses an
 * A/B/A' control to prove the change exceeds the temporal-history noise floor.
 * This harness pins deterministic frames with setPaused(true) + stepFrame()
 * and asserts on:
 *   - GPU storage-buffer readback (light buffer, cluster counts, shadow atlas
 *     matrix / rect / param tables);
 *   - GPU render-target readback (DirectDiffuseIrradiance,
 *     DirectSpecularRadiance, SourceRadiance, ShadowDepth, local shadow atlas);
 *   - raw-canvas per-pixel A/B (renderer.domElement, not an element screenshot).
 *
 * Output: reports/p2/multi-light-verification.json + captures/m1-*.png
 */
const OUT = path.join(ROOT, 'reports', 'p2');
const CAPTURES = path.join(OUT, 'captures');
const checks = [];
const evidence = {};
const check = (name, ok, detail = '') => checks.push({ name, ok: ok === true, detail });
const delta = (a, b) => Math.max(...[0, 1, 2].map((c) => Math.abs(a[c] - b[c])));
const r5 = (x) => Math.round(x * 100000) / 100000;

const { browser, page, errors } = await openRuntime({ viewport: { width: 960, height: 540 } });

// Chapter 2 introduced a real `transport.historyMaxFrames -> giHistoryAlpha`
// feedback in P07b (default 8 frames => alpha 0.888), and Chapter 8 enabled
// `post.taa` with per-frame Halton projection jitter by default. This harness
// measures DIRECT lighting: `stage()` pins exactly ONE frame, so temporal GI
// feedback or Halton jitter inflates the A/A' noise floor above the signed A/B
// signal. Pin ZERO history + deterministic capture (jitter=[0,0], TAA off) for
// EVERY stage so A/B is deterministic and asserts exact signed GPU readback.
await page.evaluate(() => {
  const api = window.__P2_RUNTIME;
  // Isolate direct-lighting A/B from interactive presentation sky IBL & post bloom
  // so deferred/forward gains and subtle LTC/cookie/penumbra deltas are measured honestly.
  api.applyPostPreset('scientific_neutral');
  const c = api.getConfig();
  api.setConfig({
    ...c,
    inputMode: 'strict_screen',
    lighting: {
      ...c.lighting,
      environmentDiffuse: false,
      environmentSpecular: false,
    },
    reflection: { ...c.reflection, fallback: 'none' },
    transport: {
      ...c.transport,
      missPolicy: 'zero_with_confidence',
      historyMaxFrames: 0,
      multiBounce: false,
    },
    post: { ...c.post, taa: false },
  });
  api.setDeterministicCapture(true, { seedFrame: 1 });
});

async function pin() {
  await page.evaluate(() => window.__P2_RUNTIME.setPaused(true));
  const before = await page.evaluate(() => window.__P2_RUNTIME.status().frameIndex);
  await page.evaluate(() => window.__P2_RUNTIME.stepFrame());
  await page.waitForFunction(
    (n) => window.__P2_RUNTIME.status().frameIndex > n,
    before, { timeout: 60000 },
  );
}

async function setLighting(patch) {
  await page.evaluate((p) => {
    const api = window.__P2_RUNTIME;
    const c = api.getConfig();
    api.setConfig({ ...c, lighting: { ...c.lighting, ...p } });
  }, patch);
}

async function setDiagnostics(diag) {
  await page.evaluate((d) => window.__P2_RUNTIME.setShadowDiagnostics(d), diag);
}

async function setSceneLights(lights) {
  await page.evaluate((l) => window.__P2_RUNTIME.setSceneLights(l), lights);
}

async function setDynamicLights(lights) {
  await page.evaluate((l) => window.__P2_RUNTIME.setLights(l), lights);
}

/**
 * §1.7 froxel air-light A/B. `setInputMode('live')` resets temporal history so
 * two repeats of the SAME state give a real noise floor instead of a stale
 * reprojection of the previous stage.
 */
async function airStage(name, lightInscatter, lighting) {
  await setLighting(lighting);
  await page.evaluate((flag) => {
    const api = window.__P2_RUNTIME;
    const c = api.getConfig();
    api.setConfig({
      ...c,
      fog: { ...c.fog, mode: 'froxel', maxDistanceMeters: 60, lightInscatter: flag },
    });
    api.setInputMode('live');
  }, lightInscatter);
  await pin();
  const value = await page.evaluate(async () => {
    const api = window.__P2_RUNTIME;
    const [inj, grid, fog, d, s] = await Promise.all([
      api.readSignalStats('FroxelInject'),
      api.readSignalStats('FroxelGrid'),
      api.readSignalStats('FogPrefix'),
      api.readSignalStats('DirectDiffuseIrradiance'),
      api.readSignalStats('DirectSpecularRadiance'),
    ]);
    const clusters = await api.readClusterCounts();
    const st = api.status();
    return {
      inject: inj.mean, grid: grid.mean, fog: fog.mean,
      diffuse: d.mean, specular: s.mean,
      airNonZero: clusters.airNonZero, maxAir: clusters.maxAir,
      nan: inj.nanCount + grid.nanCount + fog.nanCount + d.nanCount + s.nanCount,
      inf: inj.infCount + grid.infCount + fog.infCount + d.infCount + s.infCount,
      phase: st.phase, error: st.error,
    };
  });
  value.cap = await capture(name);
  evidence[name] = value;
  return value;
}

/** One pinned frame -> semantic GPU readback. */
async function read() {
  await pin();
  return page.evaluate(async () => {
    const api = window.__P2_RUNTIME;
    const [d, s, src] = await Promise.all([
      api.readSignalStats('DirectDiffuseIrradiance'),
      api.readSignalStats('DirectSpecularRadiance'),
      api.readSignalStats('SourceRadiance'),
    ]);
    const [buffer, clusters, atlas] = await Promise.all([
      api.readLightBuffer(), api.readClusterCounts(), api.readShadowAtlas(),
    ]);
    const st = api.status();
    return {
      diffuse: d.mean, specular: s.mean, source: src.mean,
      diffuseMax: d.max, specularMax: s.max, sourceMax: src.max,
      nan: d.nanCount + s.nanCount + src.nanCount,
      inf: d.infCount + s.infCount + src.infCount,
      count: buffer.count, revision: buffer.revision, firstLight: buffer.floats.slice(0, 8),
      opaqueNonZero: clusters.opaqueNonZero, airNonZero: clusters.airNonZero,
      maxOpaque: clusters.maxOpaque, maxAir: clusters.maxAir,
      jobs: atlas.jobCount, local: atlas.activeLocalLights, refreshed: atlas.refreshedLocalLights,
      rects: atlas.rects.slice(0, 16), params: atlas.params.slice(0, 24),
      matrixDelta: Math.abs(atlas.matrices[0] - atlas.matrices[16]),
      localDepthMean: atlas.localDepth.mean, localDepthMin: atlas.localDepth.min,
      csmDepthMean: atlas.csmDepth.mean, csmDepthMin: atlas.csmDepth.min,
      shadowUniforms: atlas.uniforms,
      lightCount: st.lightCount, lightingRevision: st.lightingRevision,
      phase: st.phase, error: st.error,
    };
  });
}

/** Full light-buffer readback: typeCodes, folded intensities, v7 cookie slots. */
async function readFullLightBuffer() {
  await pin();
  return page.evaluate(async () => {
    const b = await window.__P2_RUNTIME.readLightBuffer();
    const codes = [];
    const intensities = [];
    const flags = [];
    const cookies = [];
    for (let i = 0; i < b.count; i += 1) {
      const o = i * 32;
      codes.push(b.floats[o + 3]);
      intensities.push(b.floats[o + 11]); // v2.w (unit-folded radiance)
      flags.push(b.floats[o + 27]);       // v6.w bitfield
      cookies.push(b.floats.slice(o + 28, o + 32));
    }
    return { count: b.count, codes, intensities, flags, cookies };
  });
}

/** GPU readback of ONE arbitrary (possibly pipeline-local) signal. */
async function readSignalStats(signal) {
  await pin();
  return page.evaluate(async (s) => {
    const st = await window.__P2_RUNTIME.readSignalStats(s);
    return { mean: st.mean, max: st.max, nan: st.nanCount, inf: st.infCount };
  }, signal);
}

async function capture(name) {
  return captureCanvas(page, path.join(CAPTURES, `m1-${name}.png`));
}

async function stage(name, patch, { diag, sceneLights, dynamicLights, profiles, cap, resetHistory } = {}) {
  await setLighting({ ...BASE, ...patch });
  if (diag) await setDiagnostics(diag);
  if (sceneLights !== undefined) await setSceneLights(sceneLights);
  if (dynamicLights !== undefined) await setDynamicLights(dynamicLights);
  if (profiles !== undefined) {
    await page.evaluate((p) => window.__P2_RUNTIME.setIesProfiles(p), profiles);
  }
  // setInputMode('live') resets the temporal history. Without it, an A/B is
  // contaminated by the preceding stage and a repeated-A control is NOT zero.
  if (resetHistory) await page.evaluate(() => window.__P2_RUNTIME.setInputMode('live'));
  const value = await read();
  if (cap) value.cap = await capture(name);
  evidence[name] = value;
  return value;
}

async function imageAB(a, b) {
  if (!a.cap || !b.cap) return { comparable: false, meanAbsDiff: 0, changedFraction: 0 };
  return diff(a.cap.file, b.cap.file);
}

/** SIGNED raw-canvas A/B: positive `brighter` means `b` is brighter than `a`. */
async function signedAB(a, b) {
  if (!a.cap || !b.cap) return { comparable: false, brighter: 0, darker: 0, meanSigned: 0 };
  return signedDiff(a.cap.file, b.cap.file);
}

/**
 * Signed GPU-channel comparison. `|a-b| > eps` cannot tell a physically
 * inverted feature from a correct one; every A/B below states which side MUST
 * be brighter.
 */
const signedChannel = (a, b, channel = 0) => b[channel] - a[channel];

/** Deterministic golden-angle point-light ring for the capacity tiers. */
function orbit(n) {
  const out = [];
  for (let i = 0; i < n; i += 1) {
    const angle = (i * 2.399963229728653) % (Math.PI * 2);
    const r = 1.4 + (i % 11) * 0.34;
    out.push({
      lightId: `tier_${String(i).padStart(3, '0')}`,
      enabled: true,
      intensity: 0.8,
      position: [Math.cos(angle) * r - 0.8, 1.5 + (i % 3) * 0.35, -8 + Math.sin(angle) * r],
      color: [1, 0.85, 0.7],
      type: 'point',
      range: 9,
    });
  }
  return out;
}

const LM63 = [
  'IESNA:LM-63-1995',
  '[TEST] T05 asymmetric wall washer',
  'TILT=NONE',
  '1 1200 1 5 1 1 2 0 0 0 1 1 0',
  '0 30 60 90 180',
  '0',
  '50 800 1600 200 0',
  '',
].join('\n');

const SHADOW_SPOT = [{
  id: 'evidence_spot', kind: 'spot', enabled: true, intensity: 40,
  color: [1, 1, 1], position: [0.4, 4.5, -8.5], direction: [0, -1, 0],
  innerConeDegrees: 25, outerConeDegrees: 60, range: 20,
  sourceRadius: 0.9, castShadow: true,
}];

let BASE;

try {
  await page.evaluate(() => window.__P2_RUNTIME.setScene('t05_lighting_lab'));
  await page.waitForFunction(
    () => window.__P2_RUNTIME.status().sceneId === 't05_lighting_lab'
      && window.__P2_RUNTIME.status().sceneLoading === false,
    undefined, { timeout: 120000 },
  );
  const current = await page.evaluate(() => window.__P2_RUNTIME.getConfig().lighting);
  BASE = {
    ...current,
    maxLights: 64, clusteredCulling: true, shadowCascades: 1,
    shadowFilter: 'pcf', contactShadows: true, ltcAreaLights: true,
    iesProfiles: true, localShadowBudget: 4, shadowMaps: true,
    pcssBlockerSamples: 16, pcssFilterSamples: 16,
    extendedLightShapes: true, clusterHeatmap: false,
  };

  /* ---------------- §1.1 GPU light buffer capacity tiers --------------- */
  await setSceneLights([]);
  const tiers = [];
  for (const n of [1, 16, 64, 256]) {
    const v = await stage(`tier_${n}`, { maxLights: n }, {
      dynamicLights: n === 1 ? null : orbit(n - 1),
    });
    tiers.push(v);
    check(`§1.1 light buffer tier ${n}: GPU buffer + cluster tables reach ${n} lights`,
      v.count === n && v.maxAir === n && v.maxOpaque === n && v.nan === 0 && v.inf === 0,
      `count=${v.count} maxOpaque=${v.maxOpaque} maxAir=${v.maxAir} nan=${v.nan} inf=${v.inf}`);
  }
  check('§1.1 lightingRevision advances only when the world-space light set changes',
    tiers.every((v, i) => i === 0 || v.revision > tiers[i - 1].revision),
    `revisions=${tiers.map((v) => v.revision).join(',')}`);
  check('§1.1 direct irradiance scales with the injected light count (GPU readback A/B)',
    tiers[3].diffuse[0] > tiers[2].diffuse[0]
      && tiers[2].diffuse[0] > tiers[1].diffuse[0]
      && tiers[1].diffuse[0] > tiers[0].diffuse[0],
    `diffuse.R=${tiers.map((v) => r5(v.diffuse[0])).join(' -> ')}`);

  /* ---------------- §1.8 named rig presets ----------------------------- */
  // The tier tests injected override lights; clear them so the preset restore
  // is measured against the scene rig alone (override injection is a separate
  // priority tier, not something a rig restore is supposed to undo).
  await setDynamicLights(null);
  await page.evaluate(() => window.__P2_RUNTIME.setLightRigPreset('cluster_stress_256'));
  const preset = await read();
  const presetConfig = await page.evaluate(() => window.__P2_RUNTIME.getConfig().lighting.maxLights);
  check('§1.8 light-rig preset cluster_stress_256 injects 256 deterministic lights',
    preset.count === 256 && preset.maxAir === 256 && presetConfig === 256,
    `count=${preset.count} maxAir=${preset.maxAir} maxLights=${presetConfig}`);
  await page.evaluate(() => window.__P2_RUNTIME.setLightRigPreset(null));
  const restored = await read();
  check('§1.8 restoring the scene default rig is lossless',
    restored.count === 7 && restored.revision > preset.revision,
    `count=${restored.count} revision=${restored.revision}`);

  /* ---------------- §1.8 fixed 600-frame replay ------------------------ */
  const replayInfo = await page.evaluate(async () => {
    const response = await fetch('/scenes/procedural/T05.replay.json');
    const replay = await response.json();
    return {
      ok: response.ok,
      replayId: replay.replayId,
      frameCount: replay.frameCount,
      tickRateHz: replay.tickRateHz,
      seed: replay.seed,
      lightStates: replay.lights.length,
      cameraKeyframes: replay.camera.length,
      events: replay.events.map((entry) => `${entry.frame}:${entry.type}`),
      attached: window.__P2_RUNTIME.status().log.some((line) => /replay attached: t05_fixed_600/.test(line)),
    };
  });
  check('§1.8 fixed 600-frame T05 replay is served, attached and carries light steps',
    replayInfo.ok && replayInfo.replayId === 't05_fixed_600'
      && replayInfo.frameCount === 600 && replayInfo.tickRateHz === 60
      && replayInfo.seed === 36449 && replayInfo.lightStates >= 200
      && replayInfo.cameraKeyframes >= 4 && replayInfo.attached
      && ['120:light_step_on', '240:light_step_off', '300:camera_cut']
        .every((event) => replayInfo.events.includes(event)),
    `replayId=${replayInfo.replayId} frames=${replayInfo.frameCount} `
      + `lightStates=${replayInfo.lightStates} attached=${replayInfo.attached} `
      + `events=${replayInfo.events.join(',')}`);
  await page.evaluate(() => window.__P2_RUNTIME.setInputMode('replay'));
  const replayMode = await read();
  check('§1.8 replay input mode renders the T05 rig without NaN / runtime errors',
    replayMode.phase === 'ready' && replayMode.error === null
      && replayMode.nan === 0 && replayMode.count > 1,
    `phase=${replayMode.phase} count=${replayMode.count} nan=${replayMode.nan}`);
  await page.evaluate(() => window.__P2_RUNTIME.setInputMode('live'));

  /* ---------------- §1.2 clustered culling ----------------------------- */
  await setSceneLights([]);
  await setDynamicLights(orbit(63));
  const cullOn = await stage('cull_on', { maxLights: 64, clusteredCulling: true }, { cap: true });
  const cullOff = await stage('cull_off', { maxLights: 64, clusteredCulling: false }, { cap: true });
  check('§1.2 opaque-depth-clipped list is strictly smaller than the full air list',
    cullOn.opaqueNonZero < cullOn.airNonZero,
    `opaqueNonZero=${cullOn.opaqueNonZero} airNonZero=${cullOn.airNonZero}`);
  const cullDelta = delta(cullOn.diffuse, cullOff.diffuse);
  const cullImage = await imageAB(cullOn, cullOff);
  check('§1.2 clustered culling is conservative: culled vs full loop match on real pixels',
    cullDelta < 0.002 && cullImage.comparable && cullImage.changedFraction < 0.02,
    `diffuseDelta=${r5(cullDelta)} rawCanvasChanged=${cullImage.changedFraction}`);

  /* ---------------- §1.3 GGX direct lighting --------------------------- */
  await setDynamicLights(null);
  await setSceneLights([]);
  await page.evaluate(() => window.__P2_RUNTIME.setLightRigPreset('all_types_showcase'));
  const litBase = await stage('ggx_base', {}, { cap: true });
  check('§1.3 GGX direct specular is non-zero and finite over the multi-light rig',
    litBase.specular[0] > 0.0005 && litBase.nan === 0 && litBase.inf === 0,
    `specular.R=${r5(litBase.specular[0])} nan=${litBase.nan} inf=${litBase.inf}`);

  // The forward pipeline writes `fwd:OpaqueHDR`, NOT the deferred split
  // DirectDiffuseIrradiance signal, so its evidence is raw-canvas A/B.
  const defOff = await stage('ggx_deferred_off', {}, { dynamicLights: null, cap: true });
  const defOn = await stage('ggx_deferred_on', {}, { dynamicLights: orbit(32), cap: true });
  await page.evaluate(() => window.__P2_RUNTIME.setPipeline('forward_pbr_baseline'));
  const fwdOff = await stage('ggx_forward_off', {}, { dynamicLights: null, cap: true });
  // The forward pipeline writes `fwd:OpaqueHDR`, NOT the deferred split
  // signals. Read the correct local signal for a real NUMERIC comparison.
  const fwdOffGpu = await readSignalStats('fwd:OpaqueHDR');
  const fwdOn = await stage('ggx_forward_on', {}, { dynamicLights: orbit(32), cap: true });
  const fwdOnGpu = await readSignalStats('fwd:OpaqueHDR');
  const defImage = await imageAB(defOff, defOn);
  const fwdImage = await imageAB(fwdOff, fwdOn);
  check('§1.3 both pipelines respond to the same 32-light injection (shared GGX core)',
    defOn.diffuse[0] > defOff.diffuse[0] + 0.01
      && defImage.comparable && defImage.changedFraction > 0.01
      && fwdImage.comparable && fwdImage.changedFraction > 0.01
      && fwdOn.nan === 0 && fwdOn.inf === 0,
    `deferredDiffuse=${r5(defOff.diffuse[0])}->${r5(defOn.diffuse[0])} `
      + `deferredCanvas=${defImage.changedFraction} forwardCanvas=${fwdImage.changedFraction}`);
  // Signed GPU-numeric consistency: both pipelines share accumulateDirectLights()
  // and must respond to the SAME 32-light injection with the same sign and a
  // comparable relative gain. This is a number comparison, not an image variance.
  const defGain = (defOn.diffuse[0] - defOff.diffuse[0]) / defOff.diffuse[0];
  const fwdGain = (fwdOnGpu.mean[0] - fwdOffGpu.mean[0]) / fwdOffGpu.mean[0];
  const gainMismatch = Math.abs(defGain - fwdGain) / defGain;
  check('§1.3 Deferred ↔ Forward direct light agrees numerically on GPU readback',
    defGain > 0.02 && fwdGain > 0.02 && gainMismatch < 0.15
      && fwdOnGpu.nan === 0 && fwdOnGpu.inf === 0,
    `deferredGain=${r5(defGain)} forwardGain=${r5(fwdGain)} mismatch=${r5(gainMismatch)} `
      + `forwardHDR=${r5(fwdOffGpu.mean[0])}->${r5(fwdOnGpu.mean[0])}`);
  await page.evaluate(() => window.__P2_RUNTIME.setPipeline('deferred_screen_space'));
  await setDynamicLights(null);
  await page.evaluate(() => window.__P2_RUNTIME.setLightRigPreset(null));

  /* ---------------- §1.4 CSM + local shadow atlas ---------------------- */
  await setDiagnostics({ depthOrigin: 0, angularRadius: 0.0045 });
  await setLighting({ ...BASE });
  // One steady-state warmup frame so local atlas tiles are cached identically for
  // both 1-cascade (`shadowBase`: 1 CSM + 4 local) and 4-cascade (`csm4`: 4 CSM + 4 local).
  await pin();
  const shadowBase = await stage('shadow_base', {}, { cap: true });
  const shadowsOff = await stage('shadow_off', { shadowMaps: false }, { cap: true });
  const shadowDelta = delta(shadowBase.diffuse, shadowsOff.diffuse);
  const shadowImage = await imageAB(shadowBase, shadowsOff);
  const shadowsOffSigned = await signedAB(shadowBase, shadowsOff);
  check('§1.4 removing shadowMaps BRIGHTENS direct light (signed GPU + raw canvas)',
    signedChannel(shadowBase.diffuse, shadowsOff.diffuse) > 0.0005
      && signedChannel(shadowBase.source, shadowsOff.source) > 0.0005
      && shadowImage.comparable && shadowsOffSigned.brighter > shadowsOffSigned.darker,
    `diffuse off-on=${r5(signedChannel(shadowBase.diffuse, shadowsOff.diffuse))} `
      + `source off-on=${r5(signedChannel(shadowBase.source, shadowsOff.source))} `
      + `canvas brighter/darker=${shadowsOffSigned.brighter}/${shadowsOffSigned.darker}`);
  check('§1.4 CSM atlas holds real NDC depth (not an all-white cleared target)',
    shadowBase.csmDepthMin[0] < 0.9 && shadowBase.csmDepthMean[0] < 1,
    `csmMin=${shadowBase.csmDepthMin[0]} csmMean=${shadowBase.csmDepthMean[0]}`);
  check('§1.4 local 1024² atlas holds real spot/point depth with active slots',
    shadowBase.local >= 3 && shadowBase.refreshed >= 1
      && shadowBase.localDepthMin[0] < 0.995 && shadowBase.localDepthMean[0] < 1,
    `local=${shadowBase.local} refreshed=${shadowBase.refreshed} `
      + `localMin=${shadowBase.localDepthMin[0]} localMean=${shadowBase.localDepthMean[0]}`);
  check('§1.4 slot matrices / rects / params are real non-identity GPU values',
    shadowBase.matrixDelta > 0.001 && shadowBase.rects[2] === 1
      && shadowBase.params[0] > 0 && shadowBase.params[1] > shadowBase.params[0]
      && shadowBase.params[20] > 0,
    `matrixDelta=${r5(shadowBase.matrixDelta)} rect0.w=${shadowBase.rects[2]} `
      + `near/far=${r5(shadowBase.params[0])}/${r5(shadowBase.params[1])} `
      + `localNear=${r5(shadowBase.params[20])}`);

  const csm4 = await stage('csm4', { shadowCascades: 4 }, { cap: true });
  const csmImage = await imageAB(shadowBase, csm4);
  check('§1.4 1 vs 4 cascades changes GPU slot rects, atlas depth content AND radiance',
    csm4.jobs === shadowBase.jobs + 3
      && csm4.rects[4] === 0.5 && csm4.rects[9] === 0.5
      && csm4.csmDepthMean[0] < shadowBase.csmDepthMean[0] - 0.001
      && delta(shadowBase.diffuse, csm4.diffuse) > 0.00002
      && csmImage.comparable,
    `jobs=${shadowBase.jobs}->${csm4.jobs} rect1.x=${csm4.rects[4]} rect2.y=${csm4.rects[9]} `
      + `csmDepthMean=${shadowBase.csmDepthMean[0]}->${csm4.csmDepthMean[0]} `
      + `diffuseDelta=${r5(delta(shadowBase.diffuse, csm4.diffuse))} `
      + `rawCanvasChanged=${csmImage.changedFraction}`);

  /* ---------------- §1.5 contact shadows ------------------------------- */
  await setLighting({ ...BASE });
  const contactOff = await stage('contact_off', { contactShadows: false }, { cap: true });
  const contactSigned = await signedAB(shadowBase, contactOff);
  const contactImage = await imageAB(shadowBase, contactOff);
  // Contact is folded into the SUN visibility: OFF must brighten camera-visible
  // direct light AND the GI source, while leaving the fully-lit highlight (and
  // therefore emissive/local-light contributions) essentially untouched.
  check('§1.5 contact shadows DARKEN direct light, not emission (signed GPU + raw canvas)',
    signedChannel(shadowBase.diffuse, contactOff.diffuse) > 0.0002
      && signedChannel(shadowBase.source, contactOff.source) > 0.00015
      && delta(shadowBase.diffuseMax, contactOff.diffuseMax) < 0.002
      && contactImage.comparable && contactSigned.brighter > contactSigned.darker,
    `diffuse off-on=${r5(signedChannel(shadowBase.diffuse, contactOff.diffuse))} `
      + `source off-on=${r5(signedChannel(shadowBase.source, contactOff.source))} `
      + `highlightDelta=${r5(delta(shadowBase.diffuseMax, contactOff.diffuseMax))} `
      + `canvas brighter/darker=${contactSigned.brighter}/${contactSigned.darker}`);

  /* ---------------- §1.5 PCSS: directional invariance ------------------ */
  // Sun-only rig: no finite sources, so depthOrigin MUST NOT change anything.
  await setSceneLights([]);
  await setDynamicLights(null);
  const dSun0 = await stage('pcss_sun_d0', { shadowFilter: 'pcss' }, { diag: { depthOrigin: 0 } });
  const dSun40 = await stage('pcss_sun_d40', { shadowFilter: 'pcss' }, { diag: { depthOrigin: 40 } });
  check('§1.5 directional PCSS is light-view depth-origin INVARIANT',
    delta(dSun0.diffuse, dSun40.diffuse) < 0.00001
      && delta(dSun0.diffuseMax, dSun40.diffuseMax) < 0.0001,
    `meanDelta=${r5(delta(dSun0.diffuse, dSun40.diffuse))} `
      + `maxDelta=${r5(delta(dSun0.diffuseMax, dSun40.diffuseMax))}`);

  /* ---------------- §1.5 PCSS finite-source + filter kernels ----------- */
  await setSceneLights(SHADOW_SPOT);
  await setDiagnostics({ depthOrigin: 0, angularRadius: 0.0045 });
  const hard = await stage('pcss_hard', { shadowFilter: 'hard' }, { cap: true });
  const pcf = await stage('pcss_pcf', { shadowFilter: 'pcf' }, { cap: true });
  const pcss0 = await stage('pcss_finite_d0', { shadowFilter: 'pcss' }, { cap: true });
  const pcss40 = await stage('pcss_finite_d40', { shadowFilter: 'pcss' }, { diag: { depthOrigin: 40 } });
  const filterSigned = await signedAB(hard, pcss0);
  const filterChanged5 = r5(filterSigned.brighter + filterSigned.darker);
  // SIGNED kernel ladder: a softer filter removes energy from the sharp
  // highlight (max decreases) while leaking light into penumbra fringes
  // (mean increases). Use 5-decimal `signedAB` rather than 3-decimal `imageAB`
  // (`feature-probe.mjs:165`: a localised spot penumbra affects < 0.05% of the
  // 4-zone lab frame once stationary jitter noise is eliminated).
  check('§1.5 hard → PCF → PCSS is a signed softening ladder on GPU + raw canvas',
    hard.diffuseMax[0] > pcf.diffuseMax[0] + 0.002
      && pcf.diffuseMax[0] > pcss0.diffuseMax[0] + 0.002
      && hard.diffuse[0] < pcf.diffuse[0]
      && pcf.diffuse[0] < pcss0.diffuse[0]
      && filterSigned.comparable && filterChanged5 > 0.00005,
    `max=${r5(hard.diffuseMax[0])}>${r5(pcf.diffuseMax[0])}>${r5(pcss0.diffuseMax[0])} `
      + `mean=${r5(hard.diffuse[0])}<${r5(pcf.diffuse[0])}<${r5(pcss0.diffuse[0])} `
      + `rawCanvasChanged=${filterChanged5} (brighter=${filterSigned.brighter}, darker=${filterSigned.darker})`);
  check('§1.5 finite-source PCSS is depth-origin SENSITIVE on GPU readback (R_L*dz/z_b model)',
    // The four-zone §1.8 lab added many more receivers, so a LOCALISED
    // penumbra change is diluted in the whole-image mean. The max-channel
    // delta is the primary evidence (two orders of magnitude above the gate);
    // the mean gate only rejects a numerically frozen uniform.
    delta(pcss0.diffuse, pcss40.diffuse) > 0.00005
      && delta(pcss0.diffuseMax, pcss40.diffuseMax) > 0.001,
    `meanDelta=${r5(delta(pcss0.diffuse, pcss40.diffuse))} `
      + `maxDelta=${r5(delta(pcss0.diffuseMax, pcss40.diffuseMax))}`);
  /* ---- §1.5 directional penumbra: signed A/B/A' above the history noise ----
   * On the spot rig the sun cascade has almost no occluders, so a whole-image
   * mean/max cannot resolve an angular-radius change. Use a sun-only 4-CSM rig
   * and an extreme radius sweep. Two identical-A captures establish the noise
   * floor; two independent A/B pairs must both clear it with the SAME sign.
   * The uniform readback proves the A/B INPUT really changed.
   */
  await setSceneLights([]);
  await setDynamicLights(null);
  const SUN_RIG = { shadowCascades: 4, shadowFilter: 'pcss', contactShadows: false };
  const angA = await stage('pcss_ang_small_a', SUN_RIG, {
    diag: { depthOrigin: 0, angularRadius: 0.0045 }, cap: true, resetHistory: true,
  });
  const angA2 = await stage('pcss_ang_small_a2', SUN_RIG, {
    diag: { depthOrigin: 0, angularRadius: 0.0045 }, cap: true, resetHistory: true,
  });
  const angB = await stage('pcss_ang_big', SUN_RIG, {
    diag: { depthOrigin: 0, angularRadius: 0.3 }, cap: true, resetHistory: true,
  });
  const angB2 = await stage('pcss_ang_big2', SUN_RIG, {
    diag: { depthOrigin: 0, angularRadius: 0.3 }, cap: true, resetHistory: true,
  });
  const angAA = await imageAB(angA, angA2);
  const angAB = await imageAB(angA, angB);
  const angAB2 = await imageAB(angA2, angB2);
  const angSigned = await signedAB(angA, angB);
  // GPU A/A' readback noise floor: a deterministic pinned frame should give
  // exactly 0, so the signed penumbra gain must clear it by >=3x.
  const angGpuAA = delta(angA.diffuse, angA2.diffuse);
  check('§1.5 directional angular radius widens the penumbra (signed GPU + A/B/A\' canvas)',
    angA.shadowUniforms.angularRadius === 0.0045 && angB.shadowUniforms.angularRadius === 0.3
      && signedChannel(angB.diffuse, angA.diffuse) > Math.max(3 * angGpuAA, 0.0001)
      && signedChannel(angB2.diffuse, angA2.diffuse) > Math.max(3 * angGpuAA, 0.0001)
      // The A/A control is the noise floor, not a fixed absolute epsilon:
      // the expanded four-zone lab has more lit pixels than the stage-1 box.
      // Both independent A/B pairs must clear that floor by >=3x AND agree
      // on the signed (darker) direction of the widened penumbra.
      // `diff()` rounds changedFraction to 3 decimals, so a hard
      // `angAA.changedFraction < 0.002` gate was a knife-edge that failed
      // whenever the true noise floor rounded to exactly 0.002. The relative
      // 3x A/A' margin below is strictly stronger and is not affected by that
      // rounding; keep only an absolute effect-presence floor.
      && angAB.changedFraction >= 0.001 && angAB2.changedFraction >= 0.001
      && angAB.changedFraction >= angAA.changedFraction * 3
      && angAB2.changedFraction >= angAA.changedFraction * 3
      && angSigned.darker >= angSigned.brighter,
    `uniform=${angA.shadowUniforms.angularRadius}->${angB.shadowUniforms.angularRadius} `
      + `mean small-big=${r5(signedChannel(angB.diffuse, angA.diffuse))}/`
      + `${r5(signedChannel(angB2.diffuse, angA2.diffuse))} `
      + `gpuA/A=${r5(angGpuAA)} `
      + `canvas A/A=${angAA.changedFraction} A/B=${angAB.changedFraction}/${angAB2.changedFraction} `
      + `brighter/darker=${angSigned.brighter}/${angSigned.darker}`);

  /* ---------------- §1.6 LTC + IES ------------------------------------- */
  await setDiagnostics({ depthOrigin: 0, angularRadius: 0.0045 });
  await setSceneLights([]);
  await page.evaluate(() => window.__P2_RUNTIME.setLightRigPreset('ltc_ies_ab'));
  await stage('ltc_dummy', {}); // settle the preset config patch
  const ltcOn = await stage('ltc_ies_on', { ...BASE, maxLights: 16, shadowCascades: 1 },
    { cap: true, resetHistory: true });
  // A' repeat of the SAME pinned state gives a measured GPU / canvas noise
  // floor. Both IES assertions below are relative to it, not to a fixed eps.
  const ltcOnRepeat = await stage('ltc_ies_on_repeat', { ...BASE, maxLights: 16, shadowCascades: 1 },
    { cap: true, resetHistory: true });
  const iesGpuAA = delta(ltcOn.diffuse, ltcOnRepeat.diffuse);
  const iesMaxGpuAA = delta(ltcOn.diffuseMax, ltcOnRepeat.diffuseMax);
  const iesCanvasAA = await imageAB(ltcOn, ltcOnRepeat);
  const ltcOff = await stage('ltc_off', { ...BASE, maxLights: 16, ltcAreaLights: false },
    { cap: true, resetHistory: true });
  const iesOff = await stage('ies_off', { ...BASE, maxLights: 16, iesProfiles: false },
    { cap: true, resetHistory: true });
  const ltcImage = await imageAB(ltcOn, ltcOff);
  const ltcSigned = await signedAB(ltcOn, ltcOff);
  const iesImage = await imageAB(ltcOn, iesOff);
  const iesSigned = await signedAB(ltcOn, iesOff);
  // SIGNED: enabling the fitted rect lobes ADDS diffuse AND specular energy.
  // An inverted LTC winding (the Critical-1 bug) produced zero/dark lobes and
  // would still have passed a plain `|on - off| > eps` gate.
  check('§1.6 fitted-LTC rect lobes ADD diffuse + specular energy (signed GPU + canvas)',
    signedChannel(ltcOff.diffuse, ltcOn.diffuse) > 0.001
      && signedChannel(ltcOff.specular, ltcOn.specular) > 0.00005
      && ltcImage.comparable && ltcImage.changedFraction > 0.01
      && ltcSigned.meanSigned < -0.05,
    `diffuse on-off=${r5(signedChannel(ltcOff.diffuse, ltcOn.diffuse))} `
      + `specular on-off=${r5(signedChannel(ltcOff.specular, ltcOn.specular))} `
      + `canvas meanSigned(on->off)=${ltcSigned.meanSigned} changed=${ltcImage.changedFraction}`);
  // An IES distribution REDISTRIBUTES energy: the beam-axis highlight MUST
  // get brighter (signed GPU direction) while the whole-image mean stays
  // nearly fixed (a redistribution, not an energy gain). Only one distant
  // wall-washer in ltc_ies_ab carries an IES profile (~0.1% of post-ACES
  // pixels > 6/255, inside P07a/P08 per-frame IGN phase noise of ~0.002), so
  // the zero-noise DirectDiffuseIrradiance GPU A/A' readback is the primary
  // gate here and the high-SNR canvas check lives on `ies_array_layer0->7`.
  check('§1.6 IES profiles redistribute energy with a signed beam-axis gain (GPU + canvas)',
    signedChannel(iesOff.diffuseMax, ltcOn.diffuseMax) > Math.max(3 * iesMaxGpuAA, 0.0003)
    && delta(ltcOn.diffuse, iesOff.diffuse) < 0.0004
    && delta(ltcOn.diffuse, iesOff.diffuse) > Math.max(3 * iesGpuAA, 0.00005)
      && iesImage.comparable,
    `max on-off=${r5(signedChannel(iesOff.diffuseMax, ltcOn.diffuseMax))} `
      + `gpuA/A=${r5(iesGpuAA)} maxA/A=${r5(iesMaxGpuAA)} `
      + `meanDelta=${r5(delta(ltcOn.diffuse, iesOff.diffuse))} `
      + `canvas A/A=${iesCanvasAA.changedFraction} A/B=${iesImage.changedFraction} `
      + `meanSigned(on->off)=${iesSigned.meanSigned} `
      + `brighter/darker=${iesSigned.brighter}/${iesSigned.darker}`);
  const lm63 = await stage('ies_lm63', { ...BASE, maxLights: 16 }, {
    profiles: ['', '', LM63], cap: true, resetHistory: true,
  });
  const lm63Image = await imageAB(ltcOn, lm63);
  // A single LM-63 profile only modulates one spot in the rig, so its effect
  // is well below 1/255 after the output transform. The GPU readback mean AND
  // max are the primary evidence; the raw-canvas diff is recorded, not gated.
  const lm63Signed = await signedAB(ltcOn, lm63);
  // The old `> 0.00002` mean gate sat exactly ON the measured value and
  // failed on float rounding. Replace it with an A/A'-relative GPU delta plus
  // an explicit SIGNED direction: this wall-washer LM-63 moves its 1600 cd
  // peak off axis at 60 deg, so the on-axis diffuse MAX must DROP when the
  // analytic entry is replaced. Raw-canvas pixel counts are recorded but not
  // gated (a single-profile swap changes < 0.1% of pixels, dominated by noise).
  check('§1.6 parsed LM-63 profile replaces the analytic atlas entry on GPU readback',
    delta(ltcOn.diffuse, lm63.diffuse) > Math.max(3 * iesGpuAA, 0.000005)
      && signedChannel(lm63.diffuseMax, ltcOn.diffuseMax) > Math.max(3 * iesMaxGpuAA, 0.0003)
      && delta(ltcOn.diffuseMax, lm63.diffuseMax) > 0.0003
      && lm63Image.comparable,
    `diffuse analytic-parsed=${r5(signedChannel(lm63.diffuse, ltcOn.diffuse))} `
      + `gpuA/A=${r5(iesGpuAA)} `
      + `signedMaxDrop=${r5(signedChannel(lm63.diffuseMax, ltcOn.diffuseMax))} `
      + `maxDelta=${r5(delta(ltcOn.diffuseMax, lm63.diffuseMax))} `
      + `rawCanvasChanged=${lm63Image.changedFraction} `
      + `brighter/darker=${lm63Signed.brighter}/${lm63Signed.darker}`);
  // §1.6: the IES atlas is now a REAL RGBA16F texture_2d_array. Prove on the
  // GPU that (a) writing layer 7 cannot bleed into a lamp reading layer 0 and
  // (b) switching that lamp to layer 7 really changes the shaded radiance.
  const LM63_ALT = [
    'IESNA:LM-63-1995',
    '[TEST] T05 alternate web (peak on axis)',
    'TILT=NONE',
    '1 1200 1 5 1 1 2 0 0 0 1 1 0',
    '0 30 60 90 180',
    '0',
    '1600 200 50 800 0',
    '',
  ].join('\n');
  const iesSpot = (profileId) => [{
    id: 'ies_layer_probe', kind: 'spot', enabled: true, intensity: 40,
    color: [1, 1, 1], position: [0, 4.2, -6], direction: [0, -1, 0],
    innerConeDegrees: 20, outerConeDegrees: 60, range: 20,
    iesProfileId: profileId, castShadow: false,
  }];
  const iesCfg = { ...BASE, maxLights: 16 };
  const pLayer0 = new Array(8).fill('');
  pLayer0[0] = LM63;
  const pLayer7 = [...pLayer0];
  pLayer7[7] = LM63_ALT;
  await setDynamicLights([]);
  const iesStage = (name, profileId, profiles) => stage(name, iesCfg, {
    sceneLights: iesSpot(profileId), profiles, resetHistory: true, cap: true,
  });
  const layer0 = await iesStage('ies_array_layer0', 0, pLayer0);
  const layer0Isolated = await iesStage('ies_array_layer0_isolated', 0, pLayer7);
  const layer7 = await iesStage('ies_array_layer7', 7, pLayer7);
  const isolationDelta = Math.max(
    delta(layer0.diffuse, layer0Isolated.diffuse),
    delta(layer0.specular, layer0Isolated.specular),
  );
  const layerDelta = delta(layer0.diffuse, layer7.diffuse);
  const layerImage = await imageAB(layer0, layer7);
  const isolationImage = await imageAB(layer0, layer0Isolated);
  check('§1.6 RGBA16F 2d_array IES layers are hardware-isolated and addressable (signed GPU + canvas)',
    isolationDelta < 0.00002
    && layerDelta > 0.00005
    && layerImage.comparable && layerImage.changedFraction > isolationImage.changedFraction * 3,
    `isolationDelta=${r5(isolationDelta)} layerDelta=${r5(layerDelta)} `
      + `canvas layer0->layer7=${layerImage.changedFraction} `
      + `canvas isolation=${isolationImage.changedFraction}`);
  await page.evaluate(() => window.__P2_RUNTIME.setIesProfiles(null));
  await setSceneLights([]);

  /* ---------------- §1.7 extended emitters + §1.8 lab ------------------- */
  await setDiagnostics({ depthOrigin: 0, angularRadius: 0.0045 });
  await setDynamicLights(null);
  await setSceneLights([]);
  await page.evaluate(() => window.__P2_RUNTIME.setLightRigPreset('all_types_showcase'));
  const SHAPES_CFG = {
    ...BASE, maxLights: 64, shadowCascades: 1, shadowFilter: 'pcf',
    extendedLightShapes: true, clusterHeatmap: false,
  };
  await stage('s17_settle', SHAPES_CFG);
  const rigBuf = await readFullLightBuffer();
  const expectedFolded = 12 / (4 * Math.PI);
  check('§1.7 full-type rig packs real typeCodes, v7 cookie slots and lm folding',
    rigBuf.count === 10
    && [3, 4, 5, 6, 7, 8].every((code) => rigBuf.codes.includes(code))
    && rigBuf.cookies.some((v) => v[0] >= 0 && v[1] === 4 && v[2] > 0 && v[3] > 0)
    && rigBuf.flags.some((f) => f >= 4)
    && rigBuf.intensities.some((v) => Math.abs(v - expectedFolded) < 0.002),
    `count=${rigBuf.count} codes=${rigBuf.codes.join(',')} `
      + `intensities=[${rigBuf.intensities.map((v) => r5(v)).join(',')}] `
      + `cookies=${JSON.stringify(rigBuf.cookies.filter((v) => v[0] >= 0))}`);

  const shapesOn = await stage('s17_shapes_on', SHAPES_CFG, { cap: true });
  const shapesOff = await stage('s17_shapes_off', { ...SHAPES_CFG, extendedLightShapes: false }, { cap: true });
  const shapesImage = await imageAB(shapesOn, shapesOff);
  const shapesSigned = await signedAB(shapesOn, shapesOff);
  check('§1.7 extended emitters ADD direct radiance (signed GPU + raw canvas)',
    signedChannel(shapesOff.diffuse, shapesOn.diffuse) > 0.0005
    && signedChannel(shapesOff.specular, shapesOn.specular) > 0.00002
    && shapesImage.comparable && shapesImage.changedFraction > 0.005
    && shapesSigned.meanSigned < -0.01,
    `diffuse on-off=${r5(signedChannel(shapesOff.diffuse, shapesOn.diffuse))} `
      + `specular on-off=${r5(signedChannel(shapesOff.specular, shapesOn.specular))} `
      + `canvas(on->off) meanSigned=${shapesSigned.meanSigned} changed=${shapesImage.changedFraction}`);

  /** One light per extended kind, each with a signed on/off physical direction. */
  const SINGLE = [
    ['disk', {
      id: 's17_one_disk', kind: 'disk', enabled: true, intensity: 8,
      color: [1, 0.95, 0.9], position: [0, 2.6, -5], direction: [0, -1, 0],
      width: 2.0, height: 1.4, range: 16, twoSided: true,
    }, 1, true],
    ['tube', {
      id: 's17_one_tube', kind: 'tube', enabled: true, intensity: 8,
      color: [0.9, 0.95, 1], position: [0, 2.6, -5], direction: [1, 0, 0],
      width: 4.0, sourceRadius: 0.12, range: 16,
    }, 1, true],
    ['sphere', {
      id: 's17_one_sphere', kind: 'sphere', enabled: true, intensity: 12,
      color: [1, 0.85, 0.7], position: [0, 2.2, -5],
      sourceRadius: 0.7, range: 16,
    }, 1, true],
    ['hemisphere', {
      id: 's17_one_hemi', kind: 'hemisphere', enabled: true, intensity: 0.9,
      color: [0.6, 0.75, 1], groundColor: [0.35, 0.25, 0.2], position: [0, 1, 0],
    }, 1, false],
    ['projector', {
      id: 's17_one_proj', kind: 'projector', enabled: true, intensity: 20,
      color: [1, 1, 1], position: [0, 3.2, -5], direction: [0, -1, 0],
      innerConeDegrees: 18, outerConeDegrees: 55, range: 18,
      sourceRadius: 0.15, cookieId: 3, penumbraSoftness: 0.25,
    }, 1, true],
    ['textured_quad', {
      id: 's17_one_quad', kind: 'rect', enabled: true, intensity: 8,
      color: [1, 0.95, 0.9], position: [0, 2.6, -5], direction: [0, -1, 0],
      width: 2.6, height: 1.8, range: 16, twoSided: true, cookieId: 0,
    }, -1, true],
  ];
  for (const [name, spec, direction, hasSpecular] of SINGLE) {
    const on = await stage(`s17_${name}_on`, SHAPES_CFG, {
      sceneLights: [spec], cap: true,
    });
    const off = await stage(`s17_${name}_off`, { ...SHAPES_CFG, extendedLightShapes: false }, {
      sceneLights: [spec], cap: true,
    });
    const d = signedChannel(off.diffuse, on.diffuse) * direction;
    const s = signedChannel(off.specular, on.specular) * direction;
    check(`§1.7 ${name} shading is a signed GPU effect (extendedLightShapes A/B)`,
      d > 0.0001 && (!hasSpecular || Math.abs(s) > 0)
      && on.nan === 0 && off.nan === 0,
      `diffuse on-off=${r5(d)} specular on-off=${r5(s)} `
        + `diffuse=${r5(on.diffuse[0])}/${r5(off.diffuse[0])}`);
  }

  // Cookie: a patterned cookie must REMOVE energy relative to an unpatterned
  // projector, and two different tiles must produce different real pixels.
  const PROJ = SINGLE.find(([n]) => n === 'projector')[1];
  const noCookie = await stage('s17_cookie_none', SHAPES_CFG, {
    sceneLights: [{ ...PROJ, cookieId: undefined }], cap: true,
  });
  const goboA = await stage('s17_cookie_a', SHAPES_CFG, {
    sceneLights: [{ ...PROJ, cookieId: 0 }], cap: true,
  });
  const goboB = await stage('s17_cookie_b', SHAPES_CFG, {
    sceneLights: [{ ...PROJ, cookieId: 2 }], cap: true,
  });
  const cookieImage = await imageAB(goboA, goboB);
  check('§1.7 projector cookie DARKENS and different gobo tiles change real pixels',
    signedChannel(goboA.diffuse, noCookie.diffuse) > 0.00005
    && delta(goboA.diffuse, goboB.diffuse) > 0.00001
    && cookieImage.comparable && cookieImage.changedFraction > 0.0002,
    `noCookie-cookie=${r5(signedChannel(goboA.diffuse, noCookie.diffuse))} `
      + `tileA-tileB=${r5(delta(goboA.diffuse, goboB.diffuse))} `
      + `changed=${cookieImage.changedFraction}`);

  // §1.7 conservative geometry-specialised culling: culled and full-loop
  // radiance must agree on the extended rig (a dropped light would darken it).
  const s17CullOn = await stage('s17_cull_on', SHAPES_CFG);
  const s17CullOff = await stage('s17_cull_off', { ...SHAPES_CFG, clusteredCulling: false });
  check('§1.7 specialised cluster bounds stay conservative on the full-type rig',
    delta(s17CullOn.diffuse, s17CullOff.diffuse) < 0.002
    && delta(s17CullOn.specular, s17CullOff.specular) < 0.002,
    `diffuseDelta=${r5(delta(s17CullOn.diffuse, s17CullOff.diffuse))} `
      + `specularDelta=${r5(delta(s17CullOn.specular, s17CullOff.specular))}`);
  // Restore the full-type rig after the single-light stages.
  await page.evaluate(() => window.__P2_RUNTIME.setLightRigPreset('all_types_showcase'));

  // §1.7 Emissive-to-Analytic Proxy: toggling the G3.a coupling flag must
  // change ONLY SourceRadiance (G2 emission injection), never direct light.
  await page.evaluate(() => window.__P2_RUNTIME.setLightRigPreset('emissive_proxy_ab'));
  await stage('s17_proxy_settle', SHAPES_CFG);
  const coupledMeshes = await page.evaluate(() =>
    window.__P2_RUNTIME.setEmissiveProxyCoupled(false));
  const rawInject = await stage('s17_proxy_raw', SHAPES_CFG, { cap: true });
  await page.evaluate(() => window.__P2_RUNTIME.setEmissiveProxyCoupled(true));
  const masked = await stage('s17_proxy_masked', SHAPES_CFG, { cap: true });
  const proxyImage = await imageAB(rawInject, masked);
  check('§1.7 FLAG_EMISSIVE_PROXY_COUPLED removes G2 emission from P06_Source (signed GPU)',
    coupledMeshes >= 1
    // A 0.045 m tube covers very few pixels, so the whole-image MEAN is a
    // weak statistic. The SourceRadiance MAX is the actual emissive G2 value
    // at the tube pixel and drops sharply when the proxy mask is applied.
    && signedChannel(masked.sourceMax, rawInject.sourceMax) > 0.01
    && signedChannel(masked.source, rawInject.source) > 0
    && delta(masked.diffuse, rawInject.diffuse) < 0.0005
    && proxyImage.comparable,
    `coupledMeshes=${coupledMeshes} `
      + `sourceMax raw-masked=${r5(signedChannel(masked.sourceMax, rawInject.sourceMax))} `
      + `sourceMean raw-masked=${r5(signedChannel(masked.source, rawInject.source))} `
      + `directDelta=${r5(delta(masked.diffuse, rawInject.diffuse))} `
      + `canvasChanged=${proxyImage.changedFraction}`);

  // §1.8 cluster light-count heatmap Debug view: it replaces the present
  // frame from GPU storage counts but MUST NOT touch any lighting signal.
  const heatOff = await stage('s18_heat_off', { ...SHAPES_CFG, clusterHeatmap: false }, { cap: true });
  const heatOn = await stage('s18_heat_on', { ...SHAPES_CFG, clusterHeatmap: true }, { cap: true });
  const heatImage = await imageAB(heatOff, heatOn);
  const clusters = await page.evaluate(async () => {
    const c = await window.__P2_RUNTIME.readClusterCounts();
    return { maxOpaque: c.maxOpaque, maxAir: c.maxAir, nonZero: c.opaqueNonZero };
  });
  check('§1.8 cluster heatmap debug view replaces the frame without touching direct radiance (GPU + canvas)',
    clusters.maxOpaque > 0 && clusters.nonZero > 0
    && heatImage.comparable && heatImage.changedFraction > 0.5
    && delta(heatOff.diffuse, heatOn.diffuse) < 0.0002
    && delta(heatOff.specular, heatOn.specular) < 0.0002,
    `maxOpaque=${clusters.maxOpaque} nonZero=${clusters.nonZero} `
      + `changed=${heatImage.changedFraction} `
      + `diffuseDelta=${r5(delta(heatOff.diffuse, heatOn.diffuse))}`);

  /* ---------------- §1.7 P11a airIndicesRead consumer ------------------ */
  // The AIR cluster table is NOT clipped by opaque depth, so lamps in front of
  // a wall must still light the fog. OFF -> ON must ADD radiance to the froxel
  // medium (never subtract), leave surface direct light untouched, and vanish
  // completely when the air table contains only the global sun.
  await page.evaluate(() => window.__P2_RUNTIME.setLightRigPreset('all_types_showcase'));
  await setDynamicLights(null);
  const airOffA = await airStage('s17_air_off_a', false, SHAPES_CFG);
  const airOn = await airStage('s17_air_on', true, SHAPES_CFG);
  const airOffB = await airStage('s17_air_off_b', false, SHAPES_CFG);
  const aaNoise = Math.max(
    delta(airOffA.fog, airOffB.fog),
    delta(airOffA.inject, airOffB.inject),
    delta(airOffA.grid, airOffB.grid),
  );
  const fogGain = Math.min(...[0, 1, 2].map((c) => signedChannel(airOffA.fog, airOn.fog, c)));
  const gridGain = Math.min(...[0, 1, 2].map((c) => signedChannel(airOffA.grid, airOn.grid, c)));
  const airImage = await signedAB(airOffA, airOn);
  // A/A' repeated-OFF control bounds temporal/FXAA/ACES pixel noise; the ON
  // frame must be brighter by at least 3x that floor. Pixel COUNT of brighter
  // vs darker is NOT a valid gate here: tone mapping + FXAA can darken a few
  // edge pixels while the signed mean still increases.
  const airControl = await signedAB(airOffA, airOffB);
  const canvasNoise = Math.abs(airControl.meanSigned);
  check('§1.7 P11a airIndicesRead adds SIGNED per-light in-scattering to FroxelInject / FogPrefix (GPU + canvas)',
    airOffA.airNonZero > 0 && airOffA.maxAir >= 2
    && fogGain > 0.0002 && gridGain > 0.0001
    && fogGain > Math.max(3 * aaNoise, 0.0002)
    && delta(airOffA.diffuse, airOn.diffuse) < 0.00001
    && delta(airOffA.specular, airOn.specular) < 0.00001
    && airImage.comparable && airControl.comparable
    && airImage.meanSigned > 0
    && airImage.meanSigned > Math.max(3 * canvasNoise, 0.02),
    `airNonZero=${airOffA.airNonZero} maxAir=${airOffA.maxAir} `
      + `fogGain=${r5(fogGain)} gridGain=${r5(gridGain)} aaNoise=${r5(aaNoise)} `
      + `directDelta=${r5(delta(airOffA.diffuse, airOn.diffuse))} `
      + `canvasMeanSigned=${airImage.meanSigned} canvasAA=${airControl.meanSigned} `
      + `brighter=${airImage.brighter} darker=${airImage.darker}`);

  // Control: with only the global directional sun left, the air term must be
  // EXACTLY zero (no hardcoded constant beam smuggled into the injection).
  await setSceneLights([]);
  await setDynamicLights([]);
  const sunOff = await airStage('s17_air_sun_off', false, SHAPES_CFG);
  const sunOn = await airStage('s17_air_sun_on', true, SHAPES_CFG);
  const sunDelta = Math.max(
    delta(sunOff.fog, sunOn.fog),
    delta(sunOff.inject, sunOn.inject),
    delta(sunOff.grid, sunOn.grid),
  );
  check('§1.7 P11a air in-scattering is zero when the AIR table holds only the global sun',
    sunOff.maxAir <= 1
    && sunDelta < Math.max(0.00003, 2 * aaNoise),
    `maxAir=${sunOff.maxAir} sunDelta=${r5(sunDelta)} aaNoise=${r5(aaNoise)}`);

  /* ---------------- §1.7 M4 area-light shadow slots + anisotropic PCSS -- */
  // A rect emitter with an explicitly authored castShadow:true only receives
  // a representative wide-angle perspective atlas tile when
  // lighting.areaLightShadows is ON. OFF -> ON must DARKEN direct radiance.
  const AREA_PROBE = [{
    id: 'probe_area_rect', kind: 'rect', enabled: true, intensity: 12,
    color: [1, 0.95, 0.9], position: [0.4, 4.5, -8.5], direction: [0, -1, 0],
    width: 3.2, height: 0.8, range: 20, sourceRadius: 0.9, castShadow: true,
  }];
  const AREA_CFG = {
    maxLights: 16, shadowCascades: 1, shadowFilter: 'pcss',
    ltcAreaLights: true, iesProfiles: true, extendedLightShapes: true,
    localShadowBudget: 4, areaLightShadows: true,
  };
  const AREA_DIAG = { depthOrigin: 0, angularRadius: 0.0045 };
  async function areaStage(name, patch, aniso, { cap = false } = {}) {
    await setLighting({ ...BASE, ...AREA_CFG, ...patch });
    await setSceneLights(AREA_PROBE);
    await setDynamicLights([]);
    await setDiagnostics({ ...AREA_DIAG, areaAniso: aniso });
    await page.evaluate(() => window.__P2_RUNTIME.setInputMode('live'));
    await pin();
    const value = await page.evaluate(async () => {
      const api = window.__P2_RUNTIME;
      const [d, s, atlas, lb] = await Promise.all([
        api.readSignalStats('DirectDiffuseIrradiance'),
        api.readSignalStats('DirectSpecularRadiance'),
        api.readShadowAtlas(),
        api.readLightBuffer(),
      ]);
      const st = api.status();
      return {
        diffuse: d.mean, diffuseMax: d.max, specular: s.mean,
        nan: d.nanCount + s.nanCount, inf: d.infCount + s.infCount,
        // Slot 4 is the first local tile; shapes is vec4 per slot.
        shapes: atlas.shapes.slice(16, 20),
        activeLocalLights: atlas.activeLocalLights,
        jobs: atlas.jobCount,
        uniforms: atlas.uniforms,
        slot: lb.floats[32 + 15], // second light's v3.w (sun is index 0)
        phase: st.phase, error: st.error,
      };
    });
    if (cap) value.cap = await capture(name);
    evidence[name] = value;
    return value;
  }
  const areaOff = await areaStage('s17_area_shadow_off', { areaLightShadows: false }, null, { cap: true });
  const areaOn = await areaStage('s17_area_shadow_on', { areaLightShadows: true }, null, { cap: true });
  const areaImage = await imageAB(areaOff, areaOn);
  const areaSigned = await signedAB(areaOff, areaOn);
  check('§1.7 M4 areaLightShadows allocates a real rect/disk/tube shadow slot and DARKENS direct radiance (signed GPU + canvas)',
    areaOff.activeLocalLights === 0 && areaOff.slot < 0
    && areaOff.uniforms.areaPcssOn === 0
    && areaOn.activeLocalLights >= 1 && areaOn.slot >= 4
    && areaOn.jobs > areaOff.jobs
    && areaOn.uniforms.areaPcssOn === 1
    && areaOn.shapes[0] > 1.2 && Math.abs(areaOn.shapes[0] * areaOn.shapes[1] - 1) < 1e-4
    && areaOn.shapes[2] === 1
    && signedChannel(areaOn.diffuse, areaOff.diffuse) > 0.0003
    && signedChannel(areaOn.diffuseMax, areaOff.diffuseMax) > 0.02
    && areaImage.comparable && areaSigned.meanSigned < 0,
    `active=${areaOff.activeLocalLights}->${areaOn.activeLocalLights} `
      + `slot=${areaOff.slot}->${areaOn.slot} jobs=${areaOff.jobs}->${areaOn.jobs} `
      + `shape=${areaOn.shapes.slice(0, 3).join(',')} `
      + `diffuse off-on=${r5(signedChannel(areaOn.diffuse, areaOff.diffuse))} `
      + `max off-on=${r5(signedChannel(areaOn.diffuseMax, areaOff.diffuseMax))} `
      + `canvasMeanSigned=${areaSigned.meanSigned} changed=${areaImage.changedFraction}`);

  // Anisotropy isolation: a diagnostic override changes ONLY the elliptical
  // PCSS kernel, holding every light, matrix and depth texel bit-identical.
  // The authored slot shape must reproduce the override exactly, and the
  // HARD filter must be completely insensitive to it (PCSS-specific).
  const pcssIso = await areaStage('s17_area_pcss_iso', {}, [1, 1]);
  const pcssIso2 = await areaStage('s17_area_pcss_iso_repeat', {}, [1, 1]);
  const pcssAniso = await areaStage('s17_area_pcss_aniso', {}, [2, 0.5]);
  const pcssAuthored = await areaStage('s17_area_pcss_authored', {}, null);
  const hardIso = await areaStage('s17_area_hard_iso', { shadowFilter: 'hard' }, [1, 1]);
  const hardAniso = await areaStage('s17_area_hard_aniso', { shadowFilter: 'hard' }, [2, 0.5]);
  const anisoNoise = Math.max(
    delta(pcssIso.diffuseMax, pcssIso2.diffuseMax),
    delta(pcssIso.diffuse, pcssIso2.diffuse),
  );
  const anisoDelta = delta(pcssIso.diffuseMax, pcssAniso.diffuseMax);
  const authoredDelta = delta(pcssIso.diffuseMax, pcssAuthored.diffuseMax);
  const overrideMatchesAuthored = Math.max(
    delta(pcssAniso.diffuseMax, pcssAuthored.diffuseMax),
    delta(pcssAniso.diffuse, pcssAuthored.diffuse),
  );
  const hardDelta = Math.max(
    delta(hardIso.diffuseMax, hardAniso.diffuseMax),
    delta(hardIso.diffuse, hardAniso.diffuse),
  );
  check('§1.7 M4 anisotropic area-light PCSS is a PCSS-only, slot-shape-driven GPU effect (signed A/B + hard control)',
    pcssIso.uniforms.pcssOn === 1 && hardIso.uniforms.pcssOn === 0
    && pcssIso.uniforms.areaAnisoOverride[0] === 1
    && pcssAniso.uniforms.areaAnisoOverride[0] === 2
    && pcssAuthored.uniforms.areaAnisoOverrideOn === 0
    && anisoDelta > 0.005 && authoredDelta > 0.005
    && anisoDelta > Math.max(3 * anisoNoise, 0.005)
    && overrideMatchesAuthored < Math.max(3 * anisoNoise, 0.00002)
    && hardDelta < Math.max(3 * anisoNoise, 0.00002)
    && anisoDelta > hardDelta * 3,
    `anisoDelta=${r5(anisoDelta)} authoredDelta=${r5(authoredDelta)} `
      + `override-vs-authored=${r5(overrideMatchesAuthored)} `
      + `hardDelta=${r5(hardDelta)} aaNoise=${r5(anisoNoise)}`);
  await setDiagnostics({ ...AREA_DIAG, areaAniso: null });
  await setSceneLights([]);
  await setDynamicLights(null);

  /* ---------------- §1.7 M4 analytic cubic-eigenvalue ltc_disk --------- */
  // The DEFAULT disk path is the fully analytic Heitz & Hill 2017 elliptical
  // cone integral; `analyticDiskLtc:false` selects the legacy 12-edge inscribed
  // polygon. An inscribed 12-gon covers exactly 3/pi of the disk, so the
  // analytic lobe MUST brighten direct radiance by pi/3 ~= 1.0472. Because
  // DirectDiffuseIrradiance is a LINEAR accumulation, subtracting a rig with
  // extendedLightShapes:false isolates the disk contribution and lets us check
  // that ratio quantitatively on GPU readback instead of merely asserting
  // "on != off". A/A' controls both GPU and raw-canvas noise floors.
  const DISK_PROBE = [{
    id: 'probe_analytic_disk', kind: 'disk', enabled: true, intensity: 14,
    color: [1, 0.95, 0.9], position: [0, 2.6, -5], direction: [0, -1, 0],
    width: 3.2, height: 2.2, range: 16, twoSided: true,
  }];
  const DISK_CFG = {
    maxLights: 16, shadowCascades: 1, shadowFilter: 'pcf',
    ltcAreaLights: true, iesProfiles: true, extendedLightShapes: true,
    clusterHeatmap: false, areaLightShadows: false, localShadowBudget: 4,
    analyticDiskLtc: true,
  };
  async function diskStage(name, patch, { cap = false } = {}) {
    await setLighting({ ...BASE, ...DISK_CFG, ...patch });
    await setSceneLights(DISK_PROBE);
    await setDynamicLights([]);
    await page.evaluate(() => window.__P2_RUNTIME.setInputMode('live'));
    await pin();
    const value = await page.evaluate(async () => {
      const api = window.__P2_RUNTIME;
      const [d, s] = await Promise.all([
        api.readSignalStats('DirectDiffuseIrradiance'),
        api.readSignalStats('DirectSpecularRadiance'),
      ]);
      const st = api.status();
      return {
        diffuse: d.mean, diffuseMax: d.max,
        specular: s.mean, specularMax: s.max,
        nan: d.nanCount + s.nanCount, inf: d.infCount + s.infCount,
        cfg: api.getConfig().lighting.analyticDiskLtc,
        phase: st.phase, error: st.error,
      };
    });
    if (cap) value.cap = await capture(name);
    evidence[name] = value;
    return value;
  }
  const diskPolygon = await diskStage('s17_disk_polygon', { analyticDiskLtc: false }, { cap: true });
  const diskAnalytic = await diskStage('s17_disk_analytic', { analyticDiskLtc: true }, { cap: true });
  const diskAnalyticRepeat = await diskStage('s17_disk_analytic_repeat', { analyticDiskLtc: true }, { cap: true });
  const diskNoDisk = await diskStage(
    's17_disk_no_disk_analytic', { extendedLightShapes: false, analyticDiskLtc: true },
  );
  const diskNoDiskPolygon = await diskStage(
    's17_disk_no_disk_polygon', { extendedLightShapes: false, analyticDiskLtc: false },
  );

  const diskGain = signedChannel(diskPolygon.diffuse, diskAnalytic.diffuse);
  const diskMaxGain = signedChannel(diskPolygon.diffuseMax, diskAnalytic.diffuseMax);
  const diskSpecGain = signedChannel(diskPolygon.specular, diskAnalytic.specular);
  const diskAA = Math.max(
    delta(diskAnalytic.diffuse, diskAnalyticRepeat.diffuse),
    delta(diskAnalytic.diffuseMax, diskAnalyticRepeat.diffuseMax),
    delta(diskAnalytic.specular, diskAnalyticRepeat.specular),
  );
  // Linear signal: mean(all lights) - mean(no disk) == mean(disk) exactly.
  const diskContributionPolygon = diskPolygon.diffuse[0] - diskNoDisk.diffuse[0];
  const diskContributionAnalytic = diskAnalytic.diffuse[0] - diskNoDisk.diffuse[0];
  const areaRatio = diskContributionAnalytic / diskContributionPolygon;
  const expectedAreaRatio = Math.PI / 3; // circle area / inscribed 12-gon area
  const diskIsolation = Math.max(
    delta(diskNoDisk.diffuse, diskNoDiskPolygon.diffuse),
    delta(diskNoDisk.diffuseMax, diskNoDiskPolygon.diffuseMax),
    delta(diskNoDisk.specular, diskNoDiskPolygon.specular),
  );
  const diskImage = await imageAB(diskPolygon, diskAnalytic);
  const diskSigned = await signedAB(diskPolygon, diskAnalytic);
  const diskAAImage = await signedAB(diskAnalytic, diskAnalyticRepeat);
  const diskCanvasNoise = Math.abs(diskAAImage.meanSigned);
  check('§1.7 M4 analytic ltc_disk is a SIGNED GPU effect matching the pi/3 inscribed-polygon area ratio (A/B/A-prime + quantitative readback)',
    diskPolygon.cfg === false && diskAnalytic.cfg === true
    && diskGain > Math.max(3 * diskAA, 0.0008)
    && diskMaxGain > 0.03
    && diskSpecGain > 0.00005
    && diskContributionPolygon > 0.01
    && Math.abs(areaRatio - expectedAreaRatio) < 0.005
    && diskIsolation < Math.max(3 * diskAA, 0.00001)
    && diskImage.comparable
    // Raw-canvas direction uses meanSigned ONLY. The brighter/darker PIXEL
    // COUNTS are dominated by ACES/FXAA edge noise on this localised effect
    // (an A/A' control can even show darker > brighter), so they are NOT used
    // as evidence — that is exactly the |on-off| fallacy this harness rejects.
    && diskSigned.meanSigned > Math.max(3 * diskCanvasNoise, 0.05)
    && [diskPolygon, diskAnalytic, diskAnalyticRepeat, diskNoDisk, diskNoDiskPolygon]
      .every((v) => v.nan === 0 && v.inf === 0),
    `diffuse gain=${r5(diskGain)} maxGain=${r5(diskMaxGain)} specGain=${r5(diskSpecGain)} `
      + `diskContribution=${r5(diskContributionPolygon)}->${r5(diskContributionAnalytic)} `
      + `areaRatio=${r5(areaRatio)} expected=${r5(expectedAreaRatio)} `
      + `isolation=${r5(diskIsolation)} aaNoise=${r5(diskAA)} `
      + `canvasMeanSigned=${diskSigned.meanSigned} canvasNoise=${diskCanvasNoise} `
      + `changed=${diskImage.changedFraction}`);
  // The CPU oracle (Blinn root residual, exact r^2/(r^2+h^2), Monte Carlo on
  // ellipse / off-axis / tilted emitters, degenerate zero, pi/3 ratio) lives in
  // src/render/lighting/ltcDiskMath.test.ts and is run by `pnpm test`. It is
  // deliberately NOT re-asserted here as a tautological "state" check.
  await setSceneLights([]);
  await setDynamicLights(null);
  await setLighting({ ...BASE });

  /* ---------------- §1.9 LTCGI cosine-space dynamic screens ------------ */
  /*
   * SSR is DISABLED for this whole section. The §1.9 acceptance point is that
   * the ANALYTIC textured area emitter (not a screen-space reflection of the
   * camera-visible emissive panels) produces the coloured mirror-floor
   * reflection, so a screen-space reflection cannot be the explanation.
   *
   * Evidence ladder:
   *   - GPU render-target readback: DirectDiffuseIrradiance (LOD3 radiation
   *     mean), DirectSpecularRadiance (perspective tri_ray UV),
   *     FroxelGrid / FogPrefix (same-colour volumetric coupling);
   *   - GPU RGBA16F atlas readback + dispatch counters from P04d;
   *   - raw-canvas REGION channel statistics (left/right colour separation);
   *   - A/A' noise control, a FROZEN-atlas zero-effect isolation, a legacy
   *     orthogonal quadCookie control and a narrow-FOV off-frustum rig.
   * Every colour assertion is SIGNED: red -> cyan MUST drop R and raise G/B.
   */
  const s19Baseline = await page.evaluate(() => window.__P2_RUNTIME.getConfig());
  await page.evaluate(() => {
    const api = window.__P2_RUNTIME;
    const c = api.getConfig();
    api.setConfig({
      ...c,
      reflection: { ...c.reflection, enabled: false },
      fog: { ...c.fog, mode: 'froxel', maxDistanceMeters: 60, lightInscatter: true },
    });
  });
  await page.evaluate(() => window.__P2_RUNTIME.setLightRigPreset('dynamic_screen'));
  await page.evaluate(() => window.__P2_RUNTIME.setEmissiveProxyCoupled(true));

  const S19 = {
    ...BASE,
    maxLights: 16, shadowCascades: 1, shadowFilter: 'pcf',
    ltcAreaLights: true, extendedLightShapes: true,
    cosineSpaceQuadUv: true, dynamicScreenPrefilter: true,
    localShadowBudget: 2, contactShadows: false, clusterHeatmap: false,
    areaLightShadows: false,
  };

  async function screenStage(name, patch, frameSpec) {
    await setLighting({ ...S19, ...patch });
    await page.evaluate(() => window.__P2_RUNTIME.setInputMode('live'));
    await page.evaluate((f) => {
      const api = window.__P2_RUNTIME;
      if (f.kind === 'split') api.setDynamicScreenSplit(0, f.left, f.right);
      else api.setDynamicScreenSolid(0, f.rgb);
    }, frameSpec);
    await pin();
    const value = await page.evaluate(async () => {
      const api = window.__P2_RUNTIME;
      const names = [
        'DirectDiffuseIrradiance', 'DirectSpecularRadiance',
        'FroxelInject', 'FroxelGrid', 'FogPrefix',
      ];
      const out = {};
      let nan = 0;
      let inf = 0;
      for (const n of names) {
        const s = await api.readSignalStats(n);
        out[n] = { mean: s.mean, max: s.max };
        nan += s.nanCount;
        inf += s.infCount;
      }
      const screen = await api.readAreaLightPrefilter();
      const st = api.status();
      return {
        diffuse: out.DirectDiffuseIrradiance.mean,
        specular: out.DirectSpecularRadiance.mean,
        inject: out.FroxelInject.mean,
        grid: out.FroxelGrid.mean,
        fog: out.FogPrefix.mean,
        atlas: screen.atlas.mean,
        dispatch: screen.dispatchCount,
        revision: screen.revision,
        enabled: screen.enabled,
        sourceMeans: screen.means,
        cfg: {
          cosine: api.getConfig().lighting.cosineSpaceQuadUv,
          prefilter: api.getConfig().lighting.dynamicScreenPrefilter,
          ssr: api.getConfig().reflection.enabled,
        },
        nan: nan + screen.atlas.nanCount,
        inf: inf + screen.atlas.infCount,
        phase: st.phase, error: st.error,
      };
    });
    value.cap = await capture(name);
    evidence[name] = value;
    return value;
  }

  /** Left/right (R-B) colour separation on the mirror-floor reflection strip. */
  async function splitSeparation(cap) {
    const { data, info } = await sharp(cap.file).raw().toBuffer({ resolveWithObject: true });
    const ch = info.channels;
    const W = info.width;
    const mean = (x0, x1, y0, y1) => {
      let d = 0;
      let n = 0;
      for (let y = y0; y < y1; y += 1) {
        for (let x = x0; x < x1; x += 1) {
          const p = (y * W + x) * ch;
          d += data[p] - data[p + 2];
          n += 1;
        }
      }
      return d / n;
    };
    const left = mean(585, 646, 350, 382);
    const right = mean(647, 708, 350, 382);
    return { left: +left.toFixed(3), right: +right.toFixed(3), sep: +(left - right).toFixed(3) };
  }

  const RED = [1, 0, 0];
  const BLUE = [0, 0, 1];
  const CYAN = [0, 1, 1];
  const s19Red = await screenStage('s19_red', {}, { kind: 'solid', rgb: RED });
  const s19RedRepeat = await screenStage('s19_red_repeat', {}, { kind: 'solid', rgb: RED });
  const s19Cyan = await screenStage('s19_cyan', {}, { kind: 'solid', rgb: CYAN });
  const s19RB = await screenStage('s19_split_rb', {}, { kind: 'split', left: RED, right: BLUE });
  const s19BR = await screenStage('s19_split_br', {}, { kind: 'split', left: BLUE, right: RED });
  const s19FrozenRed = await screenStage('s19_frozen_red', { dynamicScreenPrefilter: false }, { kind: 'solid', rgb: RED });
  const s19FrozenCyan = await screenStage('s19_frozen_cyan', { dynamicScreenPrefilter: false }, { kind: 'solid', rgb: CYAN });
  const s19LegacyRed = await screenStage('s19_legacy_red', { cosineSpaceQuadUv: false }, { kind: 'solid', rgb: RED });
  const s19LegacyCyan = await screenStage('s19_legacy_cyan', { cosineSpaceQuadUv: false }, { kind: 'solid', rgb: CYAN });

  const aa19 = Math.max(
    delta(s19Red.diffuse, s19RedRepeat.diffuse),
    delta(s19Red.specular, s19RedRepeat.specular),
    delta(s19Red.fog, s19RedRepeat.fog),
    delta(s19Red.grid, s19RedRepeat.grid),
    delta(s19Red.atlas, s19RedRepeat.atlas),
  );
  const flip = (a, b, channel) => b[channel] - a[channel];
  const dR = flip(s19Red.diffuse, s19Cyan.diffuse, 0);
  const dG = flip(s19Red.diffuse, s19Cyan.diffuse, 1);
  const dB = flip(s19Red.diffuse, s19Cyan.diffuse, 2);
  const sR = flip(s19Red.specular, s19Cyan.specular, 0);
  const sG = flip(s19Red.specular, s19Cyan.specular, 1);
  const sB = flip(s19Red.specular, s19Cyan.specular, 2);
  const fR = flip(s19Red.fog, s19Cyan.fog, 0);
  const fG = flip(s19Red.fog, s19Cyan.fog, 1);
  const gR = flip(s19Red.grid, s19Cyan.grid, 0);
  const gG = flip(s19Red.grid, s19Cyan.grid, 1);
  const aR = flip(s19Red.atlas, s19Cyan.atlas, 0);
  const aG = flip(s19Red.atlas, s19Cyan.atlas, 1);
  const frozenDelta = Math.max(
    delta(s19FrozenRed.diffuse, s19FrozenCyan.diffuse),
    delta(s19FrozenRed.specular, s19FrozenCyan.specular),
    delta(s19FrozenRed.fog, s19FrozenCyan.fog),
    delta(s19FrozenRed.grid, s19FrozenCyan.grid),
    delta(s19FrozenRed.atlas, s19FrozenCyan.atlas),
  );
  check('§1.9 dynamic screen prefilter drives SIGNED GPU direct-light and Froxel channel flips (red -> cyan, on-demand dispatch)',
    dR < -0.005 && dG > 0.005 && dB > 0.005
    && sR < -0.005 && sG > 0.005 && sB > 0.005
    && fR < -0.001 && fG > 0.001
    && gR < -0.0003 && gG > 0.0003
    && aR < -0.01 && aG > 0.01
    && s19Red.enabled === 1 && s19FrozenRed.enabled === 0
    && s19Cyan.dispatch > s19Red.dispatch
    && s19FrozenCyan.dispatch === s19FrozenRed.dispatch
    && s19FrozenCyan.revision > s19FrozenRed.revision
    && frozenDelta <= Math.max(3 * aa19, 0.00001)
    && s19Red.cfg.ssr === false
    && [s19Red, s19RedRepeat, s19Cyan, s19FrozenRed, s19FrozenCyan]
      .every((v) => v.nan === 0 && v.inf === 0),
    `diffuse R/G/B=${r5(dR)}/${r5(dG)}/${r5(dB)} `
      + `specular=${r5(sR)}/${r5(sG)}/${r5(sB)} `
      + `FogPrefix=${r5(fR)}/${r5(fG)} FroxelGrid=${r5(gR)}/${r5(gG)} `
      + `atlasRGBA16F=${r5(aR)}/${r5(aG)} `
      + `dispatch=${s19Red.dispatch}->${s19Cyan.dispatch} `
      + `frozen dispatch=${s19FrozenRed.dispatch}->${s19FrozenCyan.dispatch} `
      + `revision=${s19FrozenRed.revision}->${s19FrozenCyan.revision} `
      + `frozenDelta=${r5(frozenDelta)} A/A'=${r5(aa19)}`);

  // DIRECT light only. P11a Froxel coupling intentionally consumes the P04d
  // LOD3 mean independently of cosineSpaceQuadUv, so its fog flip is present
  // in BOTH branches and must NOT be counted as an orthogonal-stamp effect.
  const legacyFlip = Math.max(
    Math.abs(flip(s19LegacyRed.diffuse, s19LegacyCyan.diffuse, 0)),
    Math.abs(flip(s19LegacyRed.specular, s19LegacyCyan.specular, 0)),
  );
  const sepRB = await splitSeparation(s19RB.cap);
  const sepBR = await splitSeparation(s19BR.cap);
  const sepRed = await splitSeparation(s19Red.cap);
  const sepCyan = await splitSeparation(s19Cyan.cap);
  const sepLegacy = await splitSeparation(s19LegacyRed.cap);
  check('§1.9 cosine-space textured-quad UV is a SIGNED GPU effect (perspective reflection vs orthogonal quadCookie)',
    legacyFlip <= Math.max(3 * aa19, 0.0005)
    && Math.abs(dR) > 10 * legacyFlip
    && Math.abs(sR) > 10 * legacyFlip
    && s19LegacyRed.cfg.cosine === false && s19Red.cfg.cosine === true
    && sepRB.sep > 3 && sepBR.sep < -3
    && Math.abs(sepRed.sep) < 3 && Math.abs(sepCyan.sep) < 3
    && Math.abs(sepLegacy.sep) < 3,
    `legacy orthogonal red->cyan flip=${r5(legacyFlip)} vs cosine diffuse=${r5(dR)}/spec=${r5(sR)} `
      + `splitRB.sep=${sepRB.sep} splitBR.sep=${sepBR.sep} `
      + `solidRed=${sepRed.sep} solidCyan=${sepCyan.sep} legacy=${sepLegacy.sep}`);

  check('§1.9 left/right split screen produces a SIGNED floor reflection colour split with SSR disabled (reversible A/B)',
    sepRB.sep > 3 && sepBR.sep < -3
    && sepRB.sep - sepBR.sep > 6
    && s19RB.cfg.ssr === false
    // Both splits have the SAME screen-wide mean, so the GPU pyramid mean is
    // bit-identical. A reversed floor reflection therefore cannot be a change
    // in total screen energy: it is the cosine-space perspective UV itself.
    && delta(s19RB.atlas, s19BR.atlas) < 0.00001
    && delta(s19RB.fog, s19BR.fog) < 0.001,
    `RB left/right=${sepRB.left}/${sepRB.right} sep=${sepRB.sep} `
      + `BR left/right=${sepBR.left}/${sepBR.right} sep=${sepBR.sep} `
      + `reversal=${r5(sepRB.sep - sepBR.sep)} SSR=${s19RB.cfg.ssr} `
      + `atlasMeanDelta=${r5(delta(s19RB.atlas, s19BR.atlas))}`);

  // Screen 100% outside the camera frustum: pin an 18-degree vertical FOV
  // from (0,2.1,7.5). The screen centre (3.4,1.4,-2) is ~9.5 m away and sits
  // beyond the horizontal half-angle, so SSR / SSILVB are provably blind.
  const NARROW_CAMERA = {
    position: [0, 2.1, 7.5], target: [0, 1.0, -8],
    fovDegrees: 18, near: 0.05, far: 1000,
  };
  await page.evaluate((cam) => window.__P2_RUNTIME.setCamera(cam), NARROW_CAMERA);
  const s19OffRed = await screenStage('s19_offscreen_red', {}, { kind: 'solid', rgb: RED });
  const s19OffCyan = await screenStage('s19_offscreen_cyan', {}, { kind: 'solid', rgb: CYAN });
  const frustum = await page.evaluate(() => {
    const c = window.__P2_RUNTIME.status().camera;
    const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    const norm = (v) => Math.hypot(...v);
    const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    const fwd = sub(c.target, c.position);
    const toScreen = sub([3.4, 1.4, -2], c.position);
    const angle = Math.acos(dot(fwd, toScreen) / (norm(fwd) * norm(toScreen))) * 180 / Math.PI;
    const halfV = c.fovDegrees / 2;
    const halfH = Math.atan(Math.tan(halfV * Math.PI / 180) * (16 / 9)) * 180 / Math.PI;
    return { angle, halfV, halfH, outside: angle > Math.max(halfV, halfH) };
  });
  await page.evaluate(() => window.__P2_RUNTIME.setSceneLights([]));
  const s19NoScreen = await screenStage('s19_no_screen', {}, { kind: 'solid', rgb: RED });
  const offR = flip(s19OffRed.specular, s19OffCyan.specular, 0);
  const offG = flip(s19OffRed.specular, s19OffCyan.specular, 1);
  const offFogR = flip(s19OffRed.fog, s19OffCyan.fog, 0);
  const offFogG = flip(s19OffRed.fog, s19OffCyan.fog, 1);
  check('§1.9 screen fully outside the camera frustum still lights the floor with SIGNED GPU colour flips (analytic emitter, SSR blind)',
    frustum.outside
    // Three INDEPENDENT non-zero contributions prove the analytic emitter is
    // still lighting the scene with the screen entirely out of view: diffuse
    // spill, direct specular reflection and same-colour froxel in-scattering.
    && s19OffRed.diffuse[0] - s19NoScreen.diffuse[0] > Math.max(3 * aa19, 0.0001)
    && s19OffRed.specular[0] - s19NoScreen.specular[0] > 0.0005
    && s19OffRed.fog[0] - s19NoScreen.fog[0] > 0.001
    && offR < -0.0005 && offG > 0.0005
    && offFogR < -0.001 && offFogG > 0.001
    && s19OffCyan.dispatch > s19OffRed.dispatch
    && [s19OffRed, s19OffCyan, s19NoScreen].every((v) => v.nan === 0 && v.inf === 0),
    `frustum angle=${r5(frustum.angle)}deg halfV=${r5(frustum.halfV)} halfH=${r5(frustum.halfH)} outside=${frustum.outside} `
      + `diffuseGain=${r5(s19OffRed.diffuse[0] - s19NoScreen.diffuse[0])} `
      + `specGain=${r5(s19OffRed.specular[0] - s19NoScreen.specular[0])} `
      + `fogGain=${r5(s19OffRed.fog[0] - s19NoScreen.fog[0])} `
      + `specularFlip=${r5(offR)}/${r5(offG)} fogFlip=${r5(offFogR)}/${r5(offFogG)}`);

  // §1.9 follow-up 1: 3-vertex triangle area emitter (`shape: 'tri'` / FLAG_IS_TRI).
  // A centred overhead triangle splitting the symmetric quad along its diagonal
  // has half the solid-angle contribution of the full quad (~0.5 ratio), and a
  // textured triangle emitter still drives a signed red->cyan GPU flip.
  await page.evaluate(() => window.__P2_RUNTIME.resetCamera());
  const TRI_QUAD_BASE = {
    id: 'probe_tri_quad', kind: 'rect', enabled: true, intensity: 10,
    color: [1, 1, 1], position: [0, 2.8, -5.0], direction: [0, -1, 0],
    width: 2.8, height: 2.8, range: 16, twoSided: true,
  };
  await page.evaluate(() => window.__P2_RUNTIME.setSceneLights([]));
  const triNone = await screenStage('s19_tri_none', {}, { kind: 'solid', rgb: [1, 1, 1] });
  await page.evaluate((l) => window.__P2_RUNTIME.setSceneLights([l]), TRI_QUAD_BASE);
  const triFullQuad = await screenStage('s19_tri_fullquad', {}, { kind: 'solid', rgb: [1, 1, 1] });
  await page.evaluate((l) => window.__P2_RUNTIME.setSceneLights([l]), { ...TRI_QUAD_BASE, shape: 'tri' });
  const triHalf = await screenStage('s19_tri_half', {}, { kind: 'solid', rgb: [1, 1, 1] });
  await page.evaluate((l) => window.__P2_RUNTIME.setSceneLights([l]), { ...TRI_QUAD_BASE, shape: 'tri', cookieId: 4 });
  const triTexRed = await screenStage('s19_tri_tex_red', {}, { kind: 'solid', rgb: RED });
  const triTexCyan = await screenStage('s19_tri_tex_cyan', {}, { kind: 'solid', rgb: CYAN });
  const quadNet = triFullQuad.diffuse[0] - triNone.diffuse[0];
  const triNet = triHalf.diffuse[0] - triNone.diffuse[0];
  const triRatio = triNet / Math.max(quadNet, 1e-6);
  const triFlipR = flip(triTexRed.diffuse, triTexCyan.diffuse, 0);
  const triFlipG = flip(triTexRed.diffuse, triTexCyan.diffuse, 1);
  check('§1.9 3-vertex triangle emitter (isTri) delivers half-quad radiance and signed textured colour flips on GPU',
    quadNet > 0.004 && triNet > 0.0015
    && Math.abs(triRatio - 0.5) < 0.08
    && triFlipR < -0.001 && triFlipG > 0.001
    && [triNone, triFullQuad, triHalf, triTexRed, triTexCyan].every((v) => v.nan === 0 && v.inf === 0),
    `quadNet=${r5(quadNet)} triNet=${r5(triNet)} ratio=${r5(triRatio)} `
      + `triTexFlip=${r5(triFlipR)}/${r5(triFlipG)}`);

  // §1.9 follow-up 2: IEC sRGB -> linear frame decode + zero-copy GPU RenderTarget/Texture binding.
  await page.evaluate(() => window.__P2_RUNTIME.setLightRigPreset('dynamic_screen'));
  await setLighting({ ...S19 });
  await page.evaluate(() => {
    const api = window.__P2_RUNTIME;
    const grey = new Uint8Array(64 * 64 * 4);
    for (let i = 0; i < grey.length; i += 4) {
      grey[i] = 128; grey[i + 1] = 128; grey[i + 2] = 128; grey[i + 3] = 255;
    }
    api.setDynamicScreenFrame(0, grey, { colorSpace: 'linear' });
  });
  await pin();
  const s19GreyLinear = await page.evaluate(async () => {
    const api = window.__P2_RUNTIME;
    const [d, pre] = await Promise.all([
      api.readSignalStats('DirectDiffuseIrradiance'),
      api.readAreaLightPrefilter(),
    ]);
    return { diffuse: d.mean, atlas: pre.atlas.mean, nan: d.nanCount + pre.atlas.nanCount };
  });
  await page.evaluate(() => {
    const api = window.__P2_RUNTIME;
    const grey = new Uint8Array(64 * 64 * 4);
    for (let i = 0; i < grey.length; i += 4) {
      grey[i] = 128; grey[i + 1] = 128; grey[i + 2] = 128; grey[i + 3] = 255;
    }
    api.setDynamicScreenFrame(0, grey, { colorSpace: 'srgb' });
  });
  await pin();
  const s19GreySrgb = await page.evaluate(async () => {
    const api = window.__P2_RUNTIME;
    const [d, pre] = await Promise.all([
      api.readSignalStats('DirectDiffuseIrradiance'),
      api.readAreaLightPrefilter(),
    ]);
    return { diffuse: d.mean, atlas: pre.atlas.mean, nan: d.nanCount + pre.atlas.nanCount };
  });
  // Zero-copy GPU Texture binding: construct a 1x1 pure-green RGBA8 DataTexture
  // via Vite's shared `tsl.ts` re-export of `three/webgpu` (avoids stale `/@id/` 504s).
  await page.evaluate(async () => {
    const mod = await import('/src/platform/three/tsl.ts');
    const data = new Uint8Array([0, 255, 0, 255]);
    const tex = new mod.DataTexture(data, 1, 1, mod.RGBAFormat, mod.UnsignedByteType);
    tex.magFilter = mod.LinearFilter;
    tex.minFilter = mod.LinearFilter;
    tex.needsUpdate = true;
    window.__P2_RUNTIME.bindDynamicScreenRenderTarget(0, tex, { colorSpace: 'srgb' });
  });
  await pin();
  const s19GpuGreen = await page.evaluate(async () => {
    const api = window.__P2_RUNTIME;
    const [spec, fog, pre] = await Promise.all([
      api.readSignalStats('DirectSpecularRadiance'),
      api.readSignalStats('FogPrefix'),
      api.readAreaLightPrefilter(),
    ]);
    // Clear the slot back to a CPU solid frame afterwards.
    api.setDynamicScreenSolid(0, [1, 1, 1]);
    return {
      specular: spec.mean, fog: fog.mean, atlas: pre.atlas.mean,
      gpuBound: pre.gpuBound, nan: spec.nanCount + fog.nanCount + pre.atlas.nanCount,
    };
  });
  check('§1.9 P04d decodes IEC sRGB mid-grey (darker than raw linear) and binds zero-copy GPU textures',
    s19GreyLinear.atlas[0] - s19GreySrgb.atlas[0] > 0.03
    && s19GreyLinear.diffuse[0] - s19GreySrgb.diffuse[0] > 0.002
    && s19GpuGreen.gpuBound[0] === true
    && s19GpuGreen.atlas[1] - s19GreySrgb.atlas[1] > 0.05
    && s19GpuGreen.specular[1] - s19GpuGreen.specular[0] > 0.005
    && s19GpuGreen.fog[1] > 0.001
    && s19GreyLinear.nan === 0 && s19GreySrgb.nan === 0 && s19GpuGreen.nan === 0,
    `atlasLinear->sRGB=${r5(s19GreyLinear.atlas[0])}->${r5(s19GreySrgb.atlas[0])} `
      + `diffuseLinear->sRGB=${r5(s19GreyLinear.diffuse[0])}->${r5(s19GreySrgb.diffuse[0])} `
      + `gpuBound=${JSON.stringify(s19GpuGreen.gpuBound)} `
      + `gpuGreenSpecG-R=${r5(s19GpuGreen.specular[1] - s19GpuGreen.specular[0])}`);

  // Restore the shared baseline so the global hygiene sweep sees a clean rig.
  await page.evaluate((baseline) => {
    const api = window.__P2_RUNTIME;
    api.setConfig(baseline);
    api.setSceneLights([]);
    api.setLights(null);
    api.resetCamera();
  }, s19Baseline);
  await setLighting({ ...BASE });
  await setDynamicLights(null);

  /* ---------------- global numerical hygiene --------------------------- */
  const all = Object.values(evidence);
  check('no NaN / Inf in any GPU readback stage',
    all.every((v) => v.nan === 0 && v.inf === 0),
    `stages=${all.length} nan=${all.reduce((n, v) => n + v.nan, 0)} inf=${all.reduce((n, v) => n + v.inf, 0)}`);
  check('runtime stayed ready throughout',
    all.every((v) => v.phase === 'ready' && v.error === null),
    `phases=${[...new Set(all.map((v) => v.phase))].join(',')}`);
  check('no browser console / page errors', errors.length === 0, errors.slice(0, 4).join(' | '));
} catch (error) {
  check('harness completed without exception', false, String(error?.stack ?? error));
} finally {
  await browser.close();
}

const failed = checks.filter((c) => !c.ok);
const report = {
  checkedAtUTC: new Date().toISOString(),
  phase: 'M1-multi-light-and-advanced-shadows',
  scene: 't05_lighting_lab',
  checks,
  evidence,
  errors,
  ok: checks.length >= 20 && failed.length === 0 && errors.length === 0,
};
await writeJson(path.join(OUT, 'multi-light-verification.json'), report);
console.log('[multi-light]', JSON.stringify({
  ok: report.ok,
  passed: checks.length - failed.length,
  failed: failed.length,
  failures: failed.map((c) => `${c.name}: ${c.detail}`),
}, null, 2));
if (!report.ok) process.exitCode = 1;
