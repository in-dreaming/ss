/**
 * shader-audit: read-only GPU re-verification of the shader-fix / contract-wiring
 * tree. Does NOT run verify:*, does NOT write shared reports, does NOT edit src.
 * Question: do the new wirings actually change GPU output (A1/A2/A3/A5/A6/R-17),
 * or are they still dead code? Snapshot is against an in-progress #26/#27 tree.
 */
import { chromium } from 'playwright-core';
import sharp from 'sharp';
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
  const capture = () => page.evaluate(() => window.__P2_RUNTIME.captureImage());

  out.config = await page.evaluate(() => {
    const c = window.__P2_RUNTIME.getConfig();
    return { inputMode: c.inputMode, fsss: c.fsss, reflection: c.reflection,
      post: c.post, lighting: c.lighting, transport: c.transport, fog: c.fog };
  });

  const CORE = ['DirectionalRadiance', 'IndirectDiffuseIrradiance', 'IndirectSpecularRadiance',
    'SourceRadiance', 'FoggedHDR', 'FinalHDR'];

  // ---- A2: are u.frame/u.jitter really driving per-frame variation? ----
  // HEAD: 6 consecutive frames were bit-identical. New wiring rotates GI taps.
  await wait(700);
  out.a2_frames = [];
  for (let i = 0; i < 8; i += 1) {
    await wait(150);
    const r = await read(['DirectionalRadiance', 'IndirectDiffuseIrradiance']);
    out.a2_frames.push({ dr: r.DirectionalRadiance.mean, idi: r.IndirectDiffuseIrradiance.mean });
  }

  // ---- A1: FSSS A/B on FoggedHDR / FinalHDR ----
  await setParts({ fsss: { enabled: false } });
  await wait(800);
  out.a1_off = await read(CORE);
  await setParts({ fsss: { enabled: true, strength: 0.9, spreadScreenFraction: 0.06,
    mipLevels: 6, scale: 0.6, opticalDepthPower: 1.5 } });
  await wait(800);
  out.a1_on = await read(CORE);

  // ---- A3: SSR confidence alpha must follow the switch ----
  await setParts({ reflection: { enabled: false } });
  await wait(800);
  out.a3_off = await read(['IndirectSpecularRadiance', 'ClearOpaqueHDR', 'FinalHDR']);
  await setParts({ reflection: { enabled: true, scale: 0.9 } });
  await wait(800);
  out.a3_on = await read(['IndirectSpecularRadiance', 'ClearOpaqueHDR', 'FinalHDR']);

  // ---- A5: AO/HiZ must no longer be a plain depth copy ----
  out.a5 = await read(['AOFilteredDepth', 'ConservativeHiZ', 'GBuffer']);

  // ---- A6: debug path should be LINEAR passthrough (no ACES gamma lift) ----
  await page.evaluate(() => window.__P2_RUNTIME.setDebugSignal('AOFilteredDepth'));
  await wait(600);
  const debugUrl = await capture();
  await page.evaluate(() => window.__P2_RUNTIME.setDebugSignal(null));
  await wait(500);
  const normalUrl = await capture();
  const stat = async (u) => {
    if (!u || !u.startsWith('data:')) return { error: 'no dataURL' };
    const buf = Buffer.from(u.split(',')[1], 'base64');
    const { data, info } = await sharp(buf).raw().toBuffer({ resolveWithObject: true });
    let sum = 0, n = 0, min = 255, max = 0;
    for (let i = 0; i < data.length; i += info.channels) {
      const lum = (data[i] + data[i + 1] + data[i + 2]) / 3;
      sum += lum; n += 1;
      if (lum < min) min = lum;
      if (lum > max) max = lum;
    }
    return { w: info.width, h: info.height, meanLum: +(sum / n).toFixed(2), min: +min.toFixed(2), max: +max.toFixed(2) };
  };
  out.a6 = { debug: await stat(debugUrl), normal: await stat(normalUrl) };

  // ---- R-17: replay VelocityBuffer must be non-zero ----
  await page.evaluate(() => window.__P2_RUNTIME.setInputMode('replay'));
  await wait(900);
  out.r17 = await read(['VelocityBuffer', 'DirectDiffuseIrradiance', 'SourceRadiance']);
} catch (e) {
  out.error = String(e.stack ?? e.message);
} finally {
  await browser.close();
}
console.log(JSON.stringify(out, null, 2));
