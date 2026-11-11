import { writeFile } from 'node:fs/promises';
import path from 'node:path';
import { chromium } from 'playwright-core';
import sharp from 'sharp';

/** Per-pixel confirmation that shadowFilter 'pcss' is bit-identical to 'hard'. */
const URL = process.env.P2_URL ?? 'http://127.0.0.1:5189/';
const CHROME = 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const FLAGS = ['--enable-unsafe-webgpu', '--no-sandbox'];
const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: FLAGS });
const R = { errors: [], shots: {}, diffs: {} };
try {
  const page = await browser.newPage({ viewport: { width: 900, height: 520 }, deviceScaleFactor: 1 });
  page.on('pageerror', (e) => R.errors.push(`pageerror: ${e.message}`));
  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().phase === 'ready', undefined, { timeout: 180000 });
  await page.waitForFunction(() => window.__P2_RUNTIME?.status().frameIndex >= 8, undefined, { timeout: 120000 });

  const settle = async (n = 8) => {
    const s = await page.evaluate(() => window.__P2_RUNTIME.status().frameIndex);
    await page.waitForFunction((x) => window.__P2_RUNTIME.status().frameIndex >= x, s + n, { timeout: 60000 });
  };
  const files = {};
  for (const mode of ['hard', 'pcf', 'pcss']) {
    await page.evaluate((m) => {
      const api = window.__P2_RUNTIME; const c = api.getConfig();
      api.setConfig({ ...c, inputMode: 'presentation', lighting: { ...c.lighting, shadowMaps: true, shadowFilter: m, environmentDiffuse: false, environmentSpecular: false }, reflection: { ...c.reflection, fallback: 'none' } });
    }, mode);
    await settle(10);
    const file = `reports/p2/captures/_review-runtime-shadow-${mode}.png`;
    await page.locator('#viewport canvas').screenshot({ path: file });
    files[mode] = file;
    const { data, info } = await sharp(file).raw().toBuffer({ resolveWithObject: true });
    let sum = 0; const px = info.width * info.height;
    for (let i = 0; i < data.length; i += info.channels) sum += (data[i] + data[i + 1] + data[i + 2]) / 3;
    R.shots[mode] = { file, mean: Math.round(sum / px * 100) / 100 };
  }
  const diff = async (a, b) => {
    const [x, y] = await Promise.all([sharp(a).raw().toBuffer({ resolveWithObject: true }), sharp(b).raw().toBuffer({ resolveWithObject: true })]);
    const px = x.info.width * x.info.height; const ch = x.info.channels;
    let changed = 0; let sum = 0;
    for (let i = 0; i < px; i += 1) {
      const p = i * ch;
      const d = Math.abs((x.data[p] + x.data[p + 1] + x.data[p + 2]) - (y.data[p] + y.data[p + 1] + y.data[p + 2]));
      sum += d; if (d > 6) changed += 1;
    }
    return { meanAbsDelta: Math.round(sum / px * 1000) / 1000, changedFraction: Math.round(changed / px * 100000) / 100000 };
  };
  R.diffs['hard-vs-pcf'] = await diff(files.hard, files.pcf);
  R.diffs['hard-vs-pcss'] = await diff(files.hard, files.pcss);
  R.diffs['pcf-vs-pcss'] = await diff(files.pcf, files.pcss);
} catch (e) { R.errors.push(`harness: ${e.stack ?? e.message}`); }
finally { await browser.close(); }
await writeFile(path.resolve('tools/p2/_review-runtime-shadow.json'), JSON.stringify(R, null, 2));
console.log(JSON.stringify(R, null, 2));
