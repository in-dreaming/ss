/**
 * shader-audit read-only ablation probe. Toggles each config feature and reads
 * back the signal it is supposed to drive, to determine which "features" are
 * actually wired vs dead. Never mutates src/ or shared reports.
 */
import { chromium } from 'playwright-core';

const URL = process.env.P2_URL ?? 'http://127.0.0.1:5189/';
const CHROME = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const FLAGS = ['--enable-unsafe-webgpu', '--no-sandbox'];

const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: FLAGS });
const out = { url: URL, steps: {} };
try {
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
  page.on('pageerror', (e) => { (out.pageErrors ??= []).push(String(e.message)); });
  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().phase === 'ready', undefined, { timeout: 180000 });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().frameIndex >= 10, undefined, { timeout: 120000 });

  const patch = (mut) => page.evaluate((fn) => {
    const api = window.__P2_RUNTIME;
    const c = api.getConfig();
    api.setConfig(fn(c));
  }, mut.toString());

  // helper executed in page: setConfig via a small DSL of {part:{...}}
  const setParts = (parts) => page.evaluate((ps) => {
    const api = window.__P2_RUNTIME;
    const c = api.getConfig();
    const next = { ...c };
    for (const [k, v] of Object.entries(ps)) next[k] = { ...c[k], ...v };
    api.setConfig(next);
  }, parts);

  const read = (signals) => page.evaluate(async (ss) => {
    const r = {};
    for (const s of ss) r[s] = await window.__P2_RUNTIME.readSignalStats(s);
    return r;
  }, signals);
  const wait = (ms) => page.waitForTimeout(ms);

  const CORE = ['DirectDiffuseIrradiance', 'DirectionalRadiance', 'IndirectDiffuseIrradiance',
    'IndirectSpecularRadiance', 'FoggedHDR', 'FinalHDR', 'VelocityBuffer'];

  await wait(700);
  out.steps.baseline = await read(CORE);

  // B: shadows off
  await setParts({ lighting: { shadowMaps: false } });
  await wait(700);
  out.steps.shadowOff = await read(CORE);

  // B2: hard shadows (PCF off)
  await setParts({ lighting: { shadowMaps: true, shadowFilter: 'hard' } });
  await wait(700);
  out.steps.shadowHard = await read(CORE);
  await setParts({ lighting: { shadowFilter: 'pcf' } });
  await wait(400);

  // C: transport off
  await setParts({ transport: { backend: 'none' } });
  await wait(900);
  out.steps.transportNone = await read(CORE);
  await setParts({ transport: { backend: 'ssilvb' } });
  await wait(500);

  // D: SSR off
  await setParts({ reflection: { enabled: false } });
  await wait(700);
  out.steps.ssrOff = await read(CORE);
  await setParts({ reflection: { enabled: true } });
  await wait(400);

  // E: FSSS on
  await setParts({ fsss: { enabled: true, strength: 0.9 } });
  await wait(700);
  out.steps.fsssOn = await read(CORE);
  await setParts({ fsss: { enabled: false } });
  await wait(400);

  // G: TAA off
  await setParts({ post: { taa: false } });
  await wait(700);
  out.steps.taaOff = await read(CORE);
  await setParts({ post: { taa: true } });
  await wait(400);

  // H: scripted moving camera -> velocity must be non-zero
  await page.evaluate(() => window.__P2_RUNTIME.setInputMode('scripted'));
  await wait(400);
  const moving = [];
  for (let i = 0; i < 6; i += 1) {
    await wait(300);
    moving.push(await page.evaluate(async () => ({
      frame: window.__P2_RUNTIME.status().frameIndex,
      v: await window.__P2_RUNTIME.readSignalStats('VelocityBuffer'),
      f: await window.__P2_RUNTIME.readSignalStats('FinalHDR'),
    })));
  }
  out.steps.moving = moving.map((m) => ({ frame: m.frame, velMean: m.v.mean, velMax: m.v.max,
    velMin: m.v.min, finalMean: m.f.mean, nan: m.v.nanCount, inf: m.v.infCount }));
} catch (e) {
  out.error = String(e.stack ?? e.message);
} finally {
  await browser.close();
}
console.log(JSON.stringify(out, null, 2));
