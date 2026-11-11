/**
 * shader-audit: replicate verify-render.mjs:237-246 EXACTLY
 * (fsss enabled:false/strength:0 vs enabled:true/strength:1, FoggedHDR mean
 * 3-channel MAX diff) and check whether the >0.002 gate passes. Also report
 * max-channel diff as an alternative metric. Read-only, no verify:*.
 */
import { chromium } from 'playwright-core';
const URL = process.env.P2_URL ?? 'http://127.0.0.1:5189/';
const CHROME = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const FLAGS = ['--enable-unsafe-webgpu', '--no-sandbox'];
const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: FLAGS });
const out = { url: URL };
try {
  const page = await browser.newPage({ viewport: { width: 960, height: 540 }, deviceScaleFactor: 1 });
  page.on('pageerror', (e) => { (out.pageErrors ??= []).push(String(e.message)); });
  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().phase === 'ready', undefined, { timeout: 180000 });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().frameIndex >= 10, undefined, { timeout: 120000 });
  const patch = (part, v) => page.evaluate(([part, v]) => {
    const api = window.__P2_RUNTIME;
    const c = api.getConfig();
    api.setConfig({ ...c, [part]: { ...c[part], ...v } });
  }, [part, v]);
  const read = () => page.evaluate(async () => ({
    fog: await window.__P2_RUNTIME.readSignalStats('FoggedHDR'),
    final: await window.__P2_RUNTIME.readSignalStats('FinalHDR'),
  }));
  const wait = (ms) => page.waitForTimeout(ms);
  const l1 = (a, b) => Math.max(...[0, 1, 2].map((c) => Math.abs(a.mean[c] - b.mean[c])));

  await patch('fsss', { enabled: false, strength: 0 });
  await wait(700);
  const off = await read();
  await patch('fsss', { enabled: true, strength: 1 });
  await wait(700);
  const on = await read();

  out.off = { fogMean: off.fog.mean, fogMax: off.fog.max, finalMean: off.final.mean };
  out.on = { fogMean: on.fog.mean, fogMax: on.fog.max, finalMean: on.final.mean };
  out.fsssL1_fogMean = l1(off.fog, on.fog);
  out.fsssL1_finalMean = l1(off.final, on.final);
  out.fogMaxChannelDiff = Math.max(...[0, 1, 2].map((c) => Math.abs(off.fog.max[c] - on.fog.max[c])));
  out.gate = { threshold: 0.002, fogMeanPass: out.fsssL1_fogMean > 0.002,
    fogMaxPass: out.fogMaxChannelDiff > 0.002 };

  // Repeat with the aggressive parameter set I used in fixcheck, for comparison.
  await patch('fsss', { enabled: true, strength: 0.9, spreadScreenFraction: 0.06,
    mipLevels: 6, scale: 0.6, opticalDepthPower: 1.5 });
  await wait(700);
  const agg = await read();
  out.aggressiveL1_fogMean = l1(off.fog, agg.fog);
  out.aggressiveFogMaxDiff = Math.max(...[0, 1, 2].map((c) => Math.abs(off.fog.max[c] - agg.fog.max[c])));
} catch (e) {
  out.error = String(e.stack ?? e.message);
} finally {
  await browser.close();
}
console.log(JSON.stringify(out, null, 2));
