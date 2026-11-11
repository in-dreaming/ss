/**
 * shader-audit: settle whether DirectionalRadiance (P07a) and
 * IndirectDiffuseIrradiance (P07b) are the SAME RenderTarget / same content,
 * or two independent RTs whose equality is just P07b's temporal convergence.
 * Method: pause, force a step change in giStrength (transport.scale), then
 * step single frames and watch the two signals diverge transiently.
 * No src edits.
 */
import { chromium } from 'playwright-core';
const URL = process.env.P2_URL ?? 'http://127.0.0.1:5189/';
const CHROME = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const FLAGS = ['--enable-unsafe-webgpu', '--no-sandbox'];
const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: FLAGS });
const out = { url: URL, samples: [] };
try {
  const page = await browser.newPage({ viewport: { width: 960, height: 540 }, deviceScaleFactor: 1 });
  page.on('pageerror', (e) => { (out.pageErrors ??= []).push(String(e.message)); });
  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().phase === 'ready', undefined, { timeout: 180000 });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().frameIndex >= 40, undefined, { timeout: 120000 });
  const api = (fn, arg) => page.evaluate(fn, arg);

  const readPair = () => api(async () => {
    const dr = await window.__P2_RUNTIME.readSignalStats('DirectionalRadiance');
    const idi = await window.__P2_RUNTIME.readSignalStats('IndirectDiffuseIrradiance');
    const gh = await window.__P2_RUNTIME.readSignalStats('GIHistory');
    return { dr: dr.mean.slice(0, 3), idi: idi.mean.slice(0, 3), gh: gh.mean.slice(0, 3) };
  });

  const step = async () => {
    await api(() => window.__P2_RUNTIME.stepFrame());
    await page.waitForTimeout(260);
  };

  // steady state
  await api(() => window.__P2_RUNTIME.setPaused(true));
  await page.waitForTimeout(300);
  for (let i = 0; i < 3; i += 1) {
    await step();
    const p = await readPair();
    out.samples.push({ phase: 'steady', i, ...p });
  }

  // step change: 0.5 -> 1.0 (giStrength 1 -> 2)
  await api(() => {
    const a = window.__P2_RUNTIME, c = a.getConfig();
    a.setConfig({ ...c, transport: { ...c.transport, scale: 1.0 } });
  });
  for (let i = 0; i < 8; i += 1) {
    await step();
    const p = await readPair();
    out.samples.push({ phase: 'scale=1.0', i, ...p });
  }

  // step back down to 0 (backend none)
  await api(() => {
    const a = window.__P2_RUNTIME, c = a.getConfig();
    a.setConfig({ ...c, transport: { ...c.transport, backend: 'none' } });
  });
  for (let i = 0; i < 6; i += 1) {
    await step();
    const p = await readPair();
    out.samples.push({ phase: 'backend=none', i, ...p });
  }
  await api(() => {
    const a = window.__P2_RUNTIME, c = a.getConfig();
    a.setConfig({ ...c, transport: { ...c.transport, backend: 'ssilvb', scale: 0.5 } });
    window.__P2_RUNTIME.setPaused(false);
  });
} catch (e) {
  out.error = String(e.stack ?? e.message);
} finally {
  await browser.close();
}
// derived L1 distance between DR and IDI per sample
for (const s of out.samples) {
  s.l1 = Math.round(s.dr.reduce((acc, v, k) => acc + Math.abs(v - s.idi[k]), 0) * 100000) / 100000;
}
console.log(JSON.stringify(out, null, 2));
