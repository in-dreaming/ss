import { writeFile } from 'node:fs/promises';
import path from 'node:path';
import { chromium } from 'playwright-core';
import sharp from 'sharp';

/**
 * Independent runtime audit probe (runtime-audit).
 * Confirms which RendererConfig fields actually change GPU render targets,
 * using readSignalStats() readback, plus a few runtime-API checks.
 * Does NOT modify src/, package.json, or any shared report.
 */
const URL = process.env.P2_URL ?? 'http://127.0.0.1:5189/';
const CHROME = 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const FLAGS = ['--enable-unsafe-webgpu', '--no-sandbox'];
const OUT = path.resolve('tools/p2/_review-runtime-probe.json');

const SIGNALS = [
  'FinalHDR', 'ClearOpaqueHDR', 'DirectionalRadiance', 'IndirectSpecularRadiance',
  'FogPrefix', 'FoggedHDR', 'ShadowDepth', 'GBuffer',
];

const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: FLAGS });
const results = { errors: [], variants: {}, pairs: {}, api: {}, screenshots: {} };
try {
  const page = await browser.newPage({ viewport: { width: 900, height: 520 }, deviceScaleFactor: 1 });
  page.on('pageerror', (e) => results.errors.push(`pageerror: ${e.message}`));
  page.on('console', (m) => { if (m.type() === 'error' && !/favicon/.test(m.text())) results.errors.push(`console: ${m.text()}`); });

  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().phase === 'ready', undefined, { timeout: 180000 });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().frameIndex >= 8, undefined, { timeout: 120000 });

  let BASE_CONFIG = null;
  const patch = async (mutator) => page.evaluate(([src, bc]) => {
    const api = window.__P2_RUNTIME;
    const c = structuredClone(bc ?? api.getConfig());
    const fn = new Function('c', `return (${src})(c);`);
    api.setConfig(fn(c));
  }, [mutator.toString(), BASE_CONFIG]);

  const settle = async (frames = 8) => {
    const start = await page.evaluate(() => window.__P2_RUNTIME.status().frameIndex);
    await page.waitForFunction((s) => window.__P2_RUNTIME.status().frameIndex >= s, start + frames, { timeout: 60000 });
  };

  const fingerprint = async () => page.evaluate(async (signals) => {
    const api = window.__P2_RUNTIME;
    const out = {};
    for (const s of signals) {
      try { out[s] = await api.readSignalStats(s); }
      catch (e) { out[s] = { error: String(e) }; }
    }
    return out;
  }, SIGNALS);

  const graphShape = async () => page.evaluate(() => {
    const g = window.__P2_RUNTIME.status().graph;
    return { passes: g?.passes?.length ?? null, disabled: g?.disabled ?? [], ids: (g?.passes ?? []).map((p) => p.id) };
  });

  // Compare two fingerprints: max absolute mean delta across all channels/signals.
  const maxDelta = (a, b) => {
    let m = 0; let where = '';
    for (const s of Object.keys(a)) {
      const A = a[s], B = b[s];
      if (!A?.mean || !B?.mean) continue;
      for (let c = 0; c < 4; c += 1) {
        const d = Math.abs(A.mean[c] - B.mean[c]);
        if (d > m) { m = d; where = `${s}[${c}] ${A.mean[c]}->${B.mean[c]}`; }
      }
    }
    return { maxMeanDelta: Math.round(m * 1e6) / 1e6, where };
  };

  // ---- Baseline: presentation mode, most features ON ----
  await patch((c) => ({
    ...c,
    inputMode: 'presentation',
    lighting: { ...c.lighting, environmentDiffuse: true, environmentSpecular: true, shadowMaps: true, shadowFilter: 'pcf', contactShadows: true, aoBackend: 'shared_ssilvb' },
    transport: { ...c.transport, backend: 'ssilvb', scale: 0.5, missPolicy: 'zero_with_confidence', multiBounce: false, deepLayer: false, guardBandPixels: 0, historyMaxFrames: 8 },
    reflection: { ...c.reflection, enabled: true, scale: 0.5, fallback: 'environment', historyMaxFrames: 4 },
    fog: { ...c.fog, mode: 'froxel', tilePixels: 12, depthSlices: 48, maxDistanceMeters: 40, transmittance: 'scalar', scatterOpticalDepth: true, historyMaxFrames: 4 },
    fsss: { ...c.fsss, enabled: true, variant: 'normalized_multiscale_a', strength: 0.5, scale: 0.25, mipLevels: 5, spreadScreenFraction: 0.02, opticalDepthPower: 1, transparentSources: false, historyMaxFrames: 0 },
    post: { ...c.post, taa: true, bloom: false, motionBlur: false, depthOfField: false, autoExposure: false, exposureEV: 0, outputTransformCount: 1 },
  }));
  BASE_CONFIG = await page.evaluate(() => window.__P2_RUNTIME.getConfig());
  await settle(12);
  const base = await fingerprint();
  results.variants['BASE'] = base;
  results.api.baseGraph = await graphShape();

  const variants = [
    ['lighting.contactShadows=false', (c) => ({ ...c, lighting: { ...c.lighting, contactShadows: false } })],
    ['lighting.aoBackend=xegtao', (c) => ({ ...c, lighting: { ...c.lighting, aoBackend: 'xegtao' } })],
    ['lighting.shadowFilter=hard', (c) => ({ ...c, lighting: { ...c.lighting, shadowFilter: 'hard' } })],
    ['lighting.shadowFilter=pcss', (c) => ({ ...c, lighting: { ...c.lighting, shadowFilter: 'pcss' } })],
    ['lighting.shadowMaps=false', (c) => ({ ...c, lighting: { ...c.lighting, shadowMaps: false } })],
    ['transport.backend=radiance_cascades', (c) => ({ ...c, transport: { ...c.transport, backend: 'radiance_cascades' } })],
    ['transport.backend=none', (c) => ({ ...c, transport: { ...c.transport, backend: 'none' } })],
    ['transport.missPolicy=environment_fallback', (c) => ({ ...c, transport: { ...c.transport, missPolicy: 'environment_fallback' } })],
    ['transport.multiBounce=true', (c) => ({ ...c, transport: { ...c.transport, multiBounce: true } })],
    ['transport.deepLayer=true', (c) => ({ ...c, transport: { ...c.transport, deepLayer: true } })],
    ['transport.guardBandPixels=16', (c) => ({ ...c, transport: { ...c.transport, guardBandPixels: 16 } })],
    ['transport.historyMaxFrames=32', (c) => ({ ...c, transport: { ...c.transport, historyMaxFrames: 32 } })],
    ['transport.scale=0.9', (c) => ({ ...c, transport: { ...c.transport, scale: 0.9 } })],
    ['reflection.fallback=probe', (c) => ({ ...c, reflection: { ...c.reflection, fallback: 'probe' } })],
    ['reflection.fallback=none', (c) => ({ ...c, reflection: { ...c.reflection, fallback: 'none' } })],
    ['reflection.enabled=false', (c) => ({ ...c, reflection: { ...c.reflection, enabled: false } })],
    ['reflection.scale=0.9', (c) => ({ ...c, reflection: { ...c.reflection, scale: 0.9 } })],
    ['reflection.historyMaxFrames=32', (c) => ({ ...c, reflection: { ...c.reflection, historyMaxFrames: 32 } })],
    ['fog.transmittance=rgb', (c) => ({ ...c, fog: { ...c.fog, transmittance: 'rgb' } })],
    ['fog.scatterOpticalDepth=false', (c) => ({ ...c, fog: { ...c.fog, scatterOpticalDepth: false } })],
    ['fog.tilePixels=32', (c) => ({ ...c, fog: { ...c.fog, tilePixels: 32 } })],
    ['fog.depthSlices=96', (c) => ({ ...c, fog: { ...c.fog, depthSlices: 96 } })],
    ['fog.historyMaxFrames=32', (c) => ({ ...c, fog: { ...c.fog, historyMaxFrames: 32 } })],
    ['fog.mode=analytic', (c) => ({ ...c, fog: { ...c.fog, mode: 'analytic' } })],
    ['fog.mode=off', (c) => ({ ...c, fog: { ...c.fog, mode: 'off' } })],
    ['fog.maxDistanceMeters=8', (c) => ({ ...c, fog: { ...c.fog, maxDistanceMeters: 8 } })],
    ['fsss.variant=off (enabled=true)', (c) => ({ ...c, fsss: { ...c.fsss, variant: 'off' } })],
    ['fsss.variant=paper_b', (c) => ({ ...c, fsss: { ...c.fsss, variant: 'paper_b' } })],
    ['fsss.spreadScreenFraction=0.5', (c) => ({ ...c, fsss: { ...c.fsss, spreadScreenFraction: 0.5 } })],
    ['fsss.opticalDepthPower=4', (c) => ({ ...c, fsss: { ...c.fsss, opticalDepthPower: 4 } })],
    ['fsss.mipLevels=10', (c) => ({ ...c, fsss: { ...c.fsss, mipLevels: 10 } })],
    ['fsss.transparentSources=true', (c) => ({ ...c, fsss: { ...c.fsss, transparentSources: true } })],
    ['fsss.enabled=false', (c) => ({ ...c, fsss: { ...c.fsss, enabled: false } })],
    ['fsss.strength=1', (c) => ({ ...c, fsss: { ...c.fsss, strength: 1 } })],
    ['post.bloom=true', (c) => ({ ...c, post: { ...c.post, bloom: true } })],
    ['post.motionBlur=true', (c) => ({ ...c, post: { ...c.post, motionBlur: true } })],
    ['post.depthOfField=true', (c) => ({ ...c, post: { ...c.post, depthOfField: true } })],
    ['post.autoExposure=true', (c) => ({ ...c, post: { ...c.post, autoExposure: true } })],
    ['post.outputTransformCount=3', (c) => ({ ...c, post: { ...c.post, outputTransformCount: 3 } })],
    ['post.exposureEV=3', (c) => ({ ...c, post: { ...c.post, exposureEV: 3 } })],
    ['post.taa=false', (c) => ({ ...c, post: { ...c.post, taa: false } })],
  ];

  for (const [label, mutator] of variants) {
    try {
      await patch(mutator);
      await settle(10);
      const fp = await fingerprint();
      results.variants[label] = fp;
      results.variants[label].__deltaFromBase = maxDelta(base, fp);
    } catch (e) {
      results.variants[label] = { error: String(e) };
    }
  }

  // Pairwise identity checks (variants captured above).
  const V = results.variants;
  const pair = (name, a, b) => { results.pairs[name] = maxDelta(V[a], V[b]); };
  pair('hard vs pcss', 'lighting.shadowFilter=hard', 'lighting.shadowFilter=pcss');
  pair('ssilvb vs radiance_cascades', 'BASE', 'transport.backend=radiance_cascades');
  pair('fallback environment vs probe', 'BASE', 'reflection.fallback=probe');
  pair('fsss variant off vs normalized', 'fsss.variant=off (enabled=true)', 'BASE');
  pair('fsss variant paper_b vs normalized', 'fsss.variant=paper_b', 'BASE');

  // ---- compile() never filters passes for "off" configs --------------------
  results.api.graphWhenOff = {};
  for (const [label, mutator] of [
    ['fog=off', (c) => ({ ...c, fog: { ...c.fog, mode: 'off' } })],
    ['reflection.enabled=false', (c) => ({ ...c, reflection: { ...c.reflection, enabled: false } })],
    ['shadowMaps=false', (c) => ({ ...c, lighting: { ...c.lighting, shadowMaps: false } })],
    ['fsss.enabled=false', (c) => ({ ...c, fsss: { ...c.fsss, enabled: false } })],
    ['transport.backend=none', (c) => ({ ...c, transport: { ...c.transport, backend: 'none' } })],
    ['post.bloom=true', (c) => ({ ...c, post: { ...c.post, bloom: true } })],
  ]) {
    await patch(mutator);
    await settle(2);
    results.api.graphWhenOff[label] = await graphShape();
  }

  // ---- Runtime API checks -------------------------------------------------
  // 1. strict_screen isolation guard at setConfig boundary.
  results.api.strictGuard = await page.evaluate(() => {
    const api = window.__P2_RUNTIME;
    const c = api.getConfig();
    try {
      api.setConfig({ ...c, inputMode: 'strict_screen', lighting: { ...c.lighting, environmentDiffuse: true, environmentSpecular: false }, reflection: { ...c.reflection, fallback: 'none' }, transport: { ...c.transport, missPolicy: 'zero_with_confidence' } });
      return { threw: false };
    } catch (e) { return { threw: true, message: String(e) }; }
  });

  // 1b. deepLayer + guardBand are NOT covered by the inline strict guard.
  results.api.strictGuardDeepLayer = await page.evaluate(() => {
    const api = window.__P2_RUNTIME; const c = api.getConfig();
    try {
      api.setConfig({ ...c, inputMode: 'strict_screen', lighting: { ...c.lighting, environmentDiffuse: false, environmentSpecular: false }, reflection: { ...c.reflection, fallback: 'none' }, transport: { ...c.transport, missPolicy: 'zero_with_confidence', deepLayer: true, guardBandPixels: 16 } });
      return { threw: false, note: 'accepted' };
    } catch (e) { return { threw: true, message: String(e) }; }
  });

  // 2. Which preset / channels are active after switching to strict_screen.
  await patch((c) => ({
    ...c, inputMode: 'strict_screen',
    lighting: { ...c.lighting, environmentDiffuse: false, environmentSpecular: false },
    reflection: { ...c.reflection, fallback: 'none' },
    transport: { ...c.transport, missPolicy: 'zero_with_confidence', deepLayer: false, guardBandPixels: 0 },
  }));
  await settle(6);
  results.api.afterStrict = await page.evaluate(() => {
    const s = window.__P2_RUNTIME.status();
    return { inputMode: s.inputMode, environmentPresetId: s.environmentPresetId, environmentChannels: s.environmentChannels, graphDisabled: s.graph?.disabled ?? [] };
  });

  // 3. setEnvironmentPreset: does it change channels or just the texture?
  const beforePreset = await fingerprint();
  await page.evaluate(() => window.__P2_RUNTIME.setEnvironmentPreset('gradient_sky'));
  await settle(8);
  const afterPreset = await fingerprint();
  results.api.presetDelta = maxDelta(beforePreset, afterPreset);
  results.api.afterPreset = await page.evaluate(() => {
    const s = window.__P2_RUNTIME.status();
    return { environmentPresetId: s.environmentPresetId, environmentChannels: s.environmentChannels };
  });

  // 4. setScene does not re-apply the binding preset (cheap procedural scene).
  await page.evaluate(() => window.__P2_RUNTIME.setScene('t01_color_bounce_box'));
  await page.waitForFunction(() => window.__P2_RUNTIME.status().log.some((l) => l.startsWith('scene ready: t01_color_bounce_box')), undefined, { timeout: 120000 });
  await settle(6);
  results.api.afterSetScene = await page.evaluate(() => {
    const s = window.__P2_RUNTIME.status();
    return { sceneId: s.sceneId, environmentPresetId: s.environmentPresetId, environmentChannels: s.environmentChannels };
  });

  // 5. setInputMode live/replay/scripted status + camera.
  results.api.inputModes = {};
  for (const mode of ['live', 'replay', 'scripted', 'live']) {
    await page.evaluate((m) => window.__P2_RUNTIME.setInputMode(m), mode);
    await settle(4);
    results.api.inputModes[mode] = await page.evaluate(() => {
      const s = window.__P2_RUNTIME.status();
      return { statusInputMode: s.inputMode, camera: s.camera.position, orbitEnabled: s.camera.orbitEnabled };
    });
  }
  results.api.replayAttached = await page.evaluate(() => window.__P2_RUNTIME.status().log.some((l) => l.startsWith('replay attached:')));

  // 6. setDebugSignal: canvas screenshots for null / a signal / another signal.
  const shotStats = async (name) => {
    const file = `reports/p2/captures/_review-runtime-${name}.png`;
    await page.locator('#viewport canvas').screenshot({ path: file });
    const { data, info } = await sharp(file).raw().toBuffer({ resolveWithObject: true });
    let sum = 0; let sumSq = 0; let n = 0;
    for (let i = 0; i < data.length; i += info.channels) {
      const l = (data[i] + data[i + 1] + data[i + 2]) / 3;
      sum += l; sumSq += l * l; n += 1;
    }
    const mean = sum / n;
    results.screenshots[name] = { file, mean: Math.round(mean * 100) / 100, stddev: Math.round(Math.sqrt(Math.max(0, sumSq / n - mean * mean)) * 100) / 100 };
    return file;
  };
  await patch((c) => ({ ...c, inputMode: 'presentation', lighting: { ...c.lighting, environmentDiffuse: true, environmentSpecular: true }, reflection: { ...c.reflection, fallback: 'environment' } }));
  await settle(8);
  const dbgFiles = {};
  await page.evaluate(() => window.__P2_RUNTIME.setDebugSignal(null));
  await settle(3); dbgFiles.null = await shotStats('dbg-null');
  await page.evaluate(() => window.__P2_RUNTIME.setDebugSignal('DirectDiffuseIrradiance'));
  await settle(3); dbgFiles.diffuse = await shotStats('dbg-DirectDiffuseIrradiance');
  await page.evaluate(() => window.__P2_RUNTIME.setDebugSignal('VelocityBuffer'));
  await settle(3); dbgFiles.velocity = await shotStats('dbg-VelocityBuffer');
  await page.evaluate(() => window.__P2_RUNTIME.setDebugSignal(null));
  const imgDiff = async (a, b) => {
    const [x, y] = await Promise.all([sharp(a).raw().toBuffer({ resolveWithObject: true }), sharp(b).raw().toBuffer({ resolveWithObject: true })]);
    let changed = 0; const px = x.info.width * x.info.height; const ch = x.info.channels;
    for (let i = 0; i < px; i += 1) {
      const p = i * ch;
      if (Math.abs((x.data[p] + x.data[p + 1] + x.data[p + 2]) - (y.data[p] + y.data[p + 1] + y.data[p + 2])) > 18) changed += 1;
    }
    return Math.round(changed / px * 1000) / 1000;
  };
  results.api.debugSignal = {
    nullVsDiffuseChangedFraction: await imgDiff(dbgFiles.null, dbgFiles.diffuse),
    nullVsVelocityChangedFraction: await imgDiff(dbgFiles.null, dbgFiles.velocity),
    diffuseVsVelocityChangedFraction: await imgDiff(dbgFiles.diffuse, dbgFiles.velocity),
  };

  // 7. setConfig with unsupported features is accepted (no validation call).
  results.api.unsupportedAccepted = await page.evaluate(() => {
    const api = window.__P2_RUNTIME; const c = api.getConfig();
    const tries = [
      ['pcss', { ...c, lighting: { ...c.lighting, shadowFilter: 'pcss' } }],
      ['radiance_cascades', { ...c, transport: { ...c.transport, backend: 'radiance_cascades' } }],
      ['xegtao', { ...c, lighting: { ...c.lighting, aoBackend: 'xegtao' } }],
      ['fsss_off_enabled', { ...c, fsss: { ...c.fsss, variant: 'off', enabled: true } }],
    ];
    const out = {};
    for (const [k, v] of tries) { try { api.setConfig(v); out[k] = 'accepted'; } catch (e) { out[k] = 'rejected: ' + String(e); } }
    return out;
  });
} catch (e) {
  results.errors.push(`harness: ${e.stack ?? e.message}`);
} finally {
  await browser.close();
}

await writeFile(OUT, JSON.stringify(results, null, 2));
// Compact console summary
const summary = {
  errors: results.errors,
  deltas: Object.fromEntries(Object.entries(results.variants).filter(([k]) => k !== 'BASE').map(([k, v]) => [k, v.__deltaFromBase ?? v.error])),
  pairs: results.pairs,
  api: results.api,
  screenshots: results.screenshots,
};
console.log(JSON.stringify(summary, null, 2));
