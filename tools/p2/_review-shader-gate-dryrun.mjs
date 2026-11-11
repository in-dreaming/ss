/**
 * shader-audit: read-only dry-run of the TWO gates that verification-hardening
 * landed in verify-render.mjs (FSSS max-channel Δ>0.02, R-17 replay velocity)
 * on the CURRENT working tree. Does NOT run verify:* and does NOT write any
 * shared report. Purpose: confirm the new gates would pass once verify:* is
 * re-run, and re-check the forced-emit assumption behind replayStep.
 */
import { chromium } from 'playwright-core';
const URL = process.env.P2_URL ?? 'http://127.0.0.1:5189/';
const CHROME = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const FLAGS = ['--enable-unsafe-webgpu', '--no-sandbox'];
const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: FLAGS });
const out = { url: URL, note: 'current working tree, read-only, no verify:*' };
try {
  const page = await browser.newPage({ viewport: { width: 960, height: 540 }, deviceScaleFactor: 1 });
  page.on('pageerror', (e) => { (out.pageErrors ??= []).push(String(e.message)); });
  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().phase === 'ready', undefined, { timeout: 180000 });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().frameIndex >= 10, undefined, { timeout: 120000 });
  const wait = (ms) => page.waitForTimeout(ms);
  const patch = (part, value) => page.evaluate(([p, v]) => {
    const api = window.__P2_RUNTIME;
    const c = api.getConfig();
    api.setConfig({ ...c, [p]: { ...c[p], ...v } });
  }, [part, value]);
  const readSig = (signal) => page.evaluate((s) => window.__P2_RUNTIME.readSignalStats(s), signal);
  const l1 = (a, b) => Math.max(...[0, 1, 2].map((c) => Math.abs(a.mean[c] - b.mean[c])));
  const maxDelta = (a, b) => Math.max(...[0, 1, 2].map((c) => Math.abs(a.max[c] - b.max[c])));

  const baselineConfig = await page.evaluate(() => window.__P2_RUNTIME.getConfig());
  out.hasResetCamera = await page.evaluate(() => typeof window.__P2_RUNTIME.resetCamera === 'function');

  // ---- A1 / S1-4 FSSS gate: verify-render.mjs:242-255 --------------------
  await patch('fsss', { enabled: false, strength: 0 });
  await wait(700);
  const fsssOff = await readSig('FoggedHDR');
  await patch('fsss', { enabled: true, strength: 1 });
  await wait(700);
  const fsssOn = await readSig('FoggedHDR');
  const fsssMeanL1 = l1(fsssOff, fsssOn);
  const fsssMaxDelta = maxDelta(fsssOff, fsssOn);
  out.fsss = {
    gate: 'fsssMaxDelta > 0.02',
    fsssMaxDelta, fsssMeanL1,
    offMax: fsssOff.max.slice(0, 3), onMax: fsssOn.max.slice(0, 3),
    pass: fsssMaxDelta > 0.02,
    oldMeanGateWouldFail: fsssMeanL1 <= 0.002,
  };
  // Repeat the A/B once more: max is a single-pixel statistic, check stability.
  await patch('fsss', { enabled: false, strength: 0 });
  await wait(700);
  const fsssOff2 = await readSig('FoggedHDR');
  await patch('fsss', { enabled: true, strength: 1 });
  await wait(700);
  const fsssOn2 = await readSig('FoggedHDR');
  out.fsss.repeatMaxDelta = maxDelta(fsssOff2, fsssOn2);
  out.fsss.repeatPass = out.fsss.repeatMaxDelta > 0.02;
  await page.evaluate((c) => window.__P2_RUNTIME.setConfig(c), baselineConfig);
  await wait(400);

  // ---- statuslag: forced-emit vs plain stepFrame -------------------------
  // Plain: pause once, step 8 frames WITHOUT re-emitting -> status() stays a
  // stale cached snapshot (this is the S2-8 false-negative mechanism).
  await page.evaluate(() => window.__P2_RUNTIME.setPaused(true));
  const plainSteps = [];
  for (let i = 0; i < 8; i += 1) {
    await page.evaluate(() => window.__P2_RUNTIME.stepFrame());
    await wait(160);
    plainSteps.push(await page.evaluate(() => window.__P2_RUNTIME.status().frameIndex));
  }
  // Forced: setPaused(true) before each read -> emit() refreshes the snapshot.
  const forcedSteps = [];
  for (let i = 0; i < 8; i += 1) {
    const before = await page.evaluate(() => {
      const a = window.__P2_RUNTIME; a.setPaused(true); return a.status().frameIndex;
    });
    await page.evaluate(() => window.__P2_RUNTIME.stepFrame());
    await page.waitForFunction((prev) => {
      const a = window.__P2_RUNTIME; a.setPaused(true); return a.status().frameIndex > prev;
    }, before, { timeout: 10000 });
    forcedSteps.push(await page.evaluate(() => window.__P2_RUNTIME.status().frameIndex));
  }
  out.emit = {
    plainDistinct: new Set(plainSteps).size,
    plainValues: [...new Set(plainSteps)],
    forcedDistinct: new Set(forcedSteps).size,
    forcedFirst4: forcedSteps.slice(0, 4),
    forcedLast2: forcedSteps.slice(-2),
    forcedEmitWorks: new Set(forcedSteps).size >= 7,
  };
  await page.evaluate(() => window.__P2_RUNTIME.setPaused(false));

  // ---- R-17 / S1-7 gate: verify-render.mjs:327-402 -----------------------
  await page.evaluate(() => window.__P2_RUNTIME.setInputMode('live'));
  if (out.hasResetCamera) await page.evaluate(() => window.__P2_RUNTIME.resetCamera());
  await wait(700);
  const velLive = await readSig('VelocityBuffer');
  await page.evaluate(() => window.__P2_RUNTIME.setInputMode('scripted'));
  await wait(900);
  const velScripted = await readSig('VelocityBuffer');
  await page.evaluate(() => window.__P2_RUNTIME.setInputMode('replay'));
  await wait(400);
  await page.evaluate(() => window.__P2_RUNTIME.setPaused(true));
  const replayStep = async () => {
    const before = await page.evaluate(() => {
      const a = window.__P2_RUNTIME;
      a.setPaused(true);
      return a.status().frameIndex;
    });
    await page.evaluate(() => window.__P2_RUNTIME.stepFrame());
    await page.waitForFunction((prev) => {
      const a = window.__P2_RUNTIME;
      a.setPaused(true);
      return a.status().frameIndex > prev;
    }, before, { timeout: 10000 });
    return page.evaluate(async () => {
      const a = window.__P2_RUNTIME;
      a.setPaused(true);
      const s = a.status();
      return {
        frameIndex: s.frameIndex,
        inputMode: s.inputMode,
        camera: s.camera.position,
        vel: await a.readSignalStats('VelocityBuffer'),
      };
    });
  };
  const replaySamples = [];
  for (let i = 0; i < 4; i += 1) replaySamples.push(await replayStep());
  const velMag = (s) => Math.max(Math.abs(s.mean[0]), Math.abs(s.mean[1]));
  const velReplayMeanMax = Math.max(...replaySamples.map((s) =>
    Math.max(Math.abs(s.vel.mean[0]), Math.abs(s.vel.mean[1]))));
  const velReplayPixelMax = Math.max(...replaySamples.map((s) =>
    Math.max(Math.abs(s.vel.max[0]), Math.abs(s.vel.max[1]))));
  const allReplay = replaySamples.every((s) => s.inputMode === 'replay');
  const camMotion = Math.max(...replaySamples.slice(1).map((s, i) =>
    Math.hypot(
      s.camera[0] - replaySamples[i].camera[0],
      s.camera[1] - replaySamples[i].camera[1],
      s.camera[2] - replaySamples[i].camera[2],
    )));
  out.r17 = {
    gate: 'velMag(live)<0.01 && velMag(scripted)>0.001 && allReplay && mean>1e-5 && pixelMax>5e-5',
    liveMeanRg: velLive.mean.slice(0, 2), scriptedMeanRg: velScripted.mean.slice(0, 2),
    velReplayMeanMax, velReplayPixelMax, allReplay,
    camMotionRecordOnly: camMotion,
    replayFrames: replaySamples.map((s) => s.frameIndex),
    replayMeans: replaySamples.map((s) => s.vel.mean.slice(0, 2)),
    replayMaxes: replaySamples.map((s) => s.vel.max.slice(0, 2)),
    pass: velMag(velLive) < 0.01 && velMag(velScripted) > 0.001
      && allReplay && velReplayMeanMax > 1e-5 && velReplayPixelMax > 5e-5,
  };
  await page.evaluate(() => window.__P2_RUNTIME.setPaused(false));

  // ---- cheap current-tree signal snapshot --------------------------------
  out.signals = await page.evaluate(async () => {
    const a = window.__P2_RUNTIME;
    const names = ['DirectDiffuseIrradiance', 'DirectionalRadiance',
      'IndirectDiffuseIrradiance', 'IndirectSpecularRadiance',
      'FoggedHDR', 'FinalHDR', 'VelocityBuffer', 'GBuffer'];
    const o = {};
    for (const n of names) {
      try { const s = await a.readSignalStats(n); o[n] = { mean: s.mean, max: s.max }; }
      catch (e) { o[n] = String(e.message); }
    }
    return o;
  });
} catch (e) {
  out.error = String(e.stack ?? e.message);
} finally {
  await browser.close();
}
console.log(JSON.stringify(out, null, 2));
