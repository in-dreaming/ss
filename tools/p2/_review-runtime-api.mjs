import { writeFile } from 'node:fs/promises';
import path from 'node:path';
import { chromium } from 'playwright-core';

/**
 * Focused follow-up (runtime-audit):
 *  (a) does post.taa ever change a render target (test under scripted camera motion)?
 *  (b) does setEnvironmentPreset reach IBL render targets in presentation mode?
 *  (c) does switching InputSource to replay override config.post.exposureEV / IBL channels?
 */
const URL = process.env.P2_URL ?? 'http://127.0.0.1:5189/';
const CHROME = 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const FLAGS = ['--enable-unsafe-webgpu', '--no-sandbox'];
const OUT = path.resolve('tools/p2/_review-runtime-api.json');
const SIGNALS = ['FinalHDR', 'ClearOpaqueHDR', 'DirectionalRadiance', 'FoggedHDR'];

const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: FLAGS });
const R = { errors: [], out: {} };
try {
  const page = await browser.newPage({ viewport: { width: 900, height: 520 }, deviceScaleFactor: 1 });
  page.on('pageerror', (e) => R.errors.push(`pageerror: ${e.message}`));
  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().phase === 'ready', undefined, { timeout: 180000 });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().frameIndex >= 8, undefined, { timeout: 120000 });

  let BASE = null;
  const patch = (src) => page.evaluate(([s, bc]) => {
    const api = window.__P2_RUNTIME;
    api.setConfig(new Function('c', `return (${s})(c);`)(structuredClone(bc ?? api.getConfig())));
  }, [src.toString(), BASE]);
  const settle = async (n = 8) => {
    const s = await page.evaluate(() => window.__P2_RUNTIME.status().frameIndex);
    await page.waitForFunction((x) => window.__P2_RUNTIME.status().frameIndex >= x, s + n, { timeout: 60000 });
  };
  const fp = () => page.evaluate(async (sig) => {
    const o = {}; for (const s of sig) o[s] = await window.__P2_RUNTIME.readSignalStats(s); return o;
  }, SIGNALS);
  const delta = (a, b) => {
    let m = 0, w = '';
    for (const s of Object.keys(a)) for (const key of ['mean', 'min', 'max']) for (let c = 0; c < 4; c += 1) {
      const d = Math.abs(a[s][key][c] - b[s][key][c]);
      if (d > m) { m = d; w = `${s} ${key}[${c}] ${a[s][key][c]}->${b[s][key][c]}`; }
    }
    return { maxDelta: Math.round(m * 1e5) / 1e5, where: w };
  };

  await patch((c) => ({
    ...c, inputMode: 'presentation',
    lighting: { ...c.lighting, environmentDiffuse: true, environmentSpecular: true, shadowMaps: true, shadowFilter: 'pcf' },
    reflection: { ...c.reflection, enabled: true, fallback: 'environment' },
    post: { ...c.post, taa: true, exposureEV: 0 },
  }));
  BASE = await page.evaluate(() => window.__P2_RUNTIME.getConfig());
  await settle(10);

  // (b) preset texture rebind in presentation mode
  const beforePreset = await fp();
  await page.evaluate(() => window.__P2_RUNTIME.setEnvironmentPreset('gradient_sky'));
  await settle(8);
  R.out.presetInPresentation = delta(beforePreset, await fp());
  R.out.presetChannels = await page.evaluate(() => window.__P2_RUNTIME.status().environmentChannels);
  await page.evaluate(() => window.__P2_RUNTIME.setEnvironmentPreset('studio_small_09_1k'));
  await settle(8);

  // (a) post.taa under scripted camera motion (history always stale)
  await page.evaluate(() => window.__P2_RUNTIME.setInputMode('scripted'));
  await settle(8);
  await patch((c) => ({ ...c, post: { ...c.post, taa: true } }));
  await settle(8);
  const taaOn = await fp();
  await patch((c) => ({ ...c, post: { ...c.post, taa: false } }));
  await settle(8);
  const taaOff = await fp();
  R.out.taaUnderMotion = delta(taaOn, taaOff);
  R.out.taaOnFinalHDRMean = taaOn.FinalHDR.mean;
  R.out.taaOffFinalHDRMean = taaOff.FinalHDR.mean;
  await patch((c) => ({ ...c, post: { ...c.post, taa: true } }));

  // (c) replay mode overrides config.post.exposureEV and IBL channels
  await page.evaluate(() => window.__P2_RUNTIME.setInputMode('live'));
  await settle(6);
  const liveBase = await fp();
  await patch((c) => ({ ...c, post: { ...c.post, exposureEV: 3 } }));
  await settle(8);
  R.out.exposureEVInLive = delta(liveBase, await fp());
  await patch((c) => ({ ...c, post: { ...c.post, exposureEV: 0 } }));
  await settle(8);

  await page.evaluate(() => window.__P2_RUNTIME.setInputMode('replay'));
  await settle(8);
  const replayBase = await fp();
  R.out.replayChannels = await page.evaluate(() => window.__P2_RUNTIME.status().environmentChannels);
  R.out.replayVsLiveIBL = delta(liveBase, replayBase);
  await patch((c) => ({ ...c, post: { ...c.post, exposureEV: 3 } }));
  await settle(8);
  R.out.exposureEVInReplay = delta(replayBase, await fp());
  R.out.replayEnvironmentPresetId = await page.evaluate(() => window.__P2_RUNTIME.status().environmentPresetId);
} catch (e) {
  R.errors.push(`harness: ${e.stack ?? e.message}`);
} finally {
  await browser.close();
}
await writeFile(OUT, JSON.stringify(R, null, 2));
console.log(JSON.stringify(R, null, 2));
