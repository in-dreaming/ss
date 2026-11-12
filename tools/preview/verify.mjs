import { mkdir } from 'node:fs/promises';
import path from 'node:path';
import { chromium } from 'playwright-core';
import { REPORTS, ROOT, writeJson } from '../cook/util.mjs';

/**
 * Headless smoke test for preview/index.html + preview/app.js.
 * Opens the real preview server in local Chrome with WebGPU enabled, waits for
 * actual asset loads, and writes screenshots + a machine-readable summary.
 * Start `pnpm preview` first (or point PREVIEW_URL at another instance).
 *
 * P1.6 UI fix: the three dropdowns are DOM listboxes, not native <select>.
 * This script also asserts that opening/switching them never changes the window,
 * viewport or WebGPU canvas dimensions, and never fires a window resize event.
 */
const URL = process.env.PREVIEW_URL ?? 'http://127.0.0.1:5173/';
const CHROME = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const FLAGS = ['--enable-unsafe-webgpu', '--no-sandbox'];
const SCENES = (process.env.PREVIEW_SCENES ?? 't01_color_bounce_box,bistro_web').split(',').filter(Boolean);
const CAPTURES = path.join(REPORTS, 'captures');

const errors = [];
const results = [];
const environment = { ok: false, detail: '', channels: '', radiance: '', screenshot: '' };
const layout = { ok: false, detail: '', before: null, open: null, after: null, resizeEvents: null, screenshot: '' };
const pushError = (message) => {
  if (/favicon\.ico/.test(message)) return;
  errors.push(message);
};

/** Open a custom listbox and click one of its options. */
async function chooseCombobox(page, triggerId, value) {
  const menuId = `${triggerId}Menu`;
  await page.click(`#${triggerId}`);
  await page.waitForFunction(
    (id) => document.getElementById(id)?.hidden === false,
    menuId,
    { timeout: 10_000 },
  );
  await page.locator(`#${menuId} [data-value="${value}"]`).click();
  await page.waitForFunction(
    (id) => document.getElementById(id)?.hidden === true,
    menuId,
    { timeout: 10_000 },
  );
}

/** Geometry that must remain byte-identical while a dropdown is open/used. */
async function layoutSnapshot(page) {
  return page.evaluate(() => {
    const rect = (id) => {
      const box = document.getElementById(id)?.getBoundingClientRect();
      return box ? [box.x, box.y, box.width, box.height].map((n) => Math.round(n * 100) / 100) : null;
    };
    const canvas = document.querySelector('#viewport canvas');
    const canvasRect = canvas?.getBoundingClientRect();
    return {
      inner: [window.innerWidth, window.innerHeight],
      app: rect('app'),
      viewport: rect('viewport'),
      asideClientWidth: document.querySelector('aside')?.clientWidth ?? null,
      canvasCss: canvasRect ? [canvasRect.x, canvasRect.y, canvasRect.width, canvasRect.height].map((n) => Math.round(n * 100) / 100) : null,
      canvasBuffer: canvas ? [canvas.width, canvas.height] : null,
      nativeSelects: document.querySelectorAll('select').length,
      resizeEvents: window.__resizeCount ?? 0,
    };
  });
}

function layoutStable(before, after) {
  const keys = ['inner', 'app', 'viewport', 'asideClientWidth', 'canvasCss', 'canvasBuffer'];
  const diffs = [];
  for (const key of keys) {
    if (JSON.stringify(before[key]) !== JSON.stringify(after[key])) {
      diffs.push(`${key}: ${JSON.stringify(before[key])} -> ${JSON.stringify(after[key])}`);
    }
  }
  return diffs;
}

const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: FLAGS });
try {
  await mkdir(CAPTURES, { recursive: true });
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
  await page.addInitScript(() => {
    window.__resizeCount = 0;
    window.addEventListener('resize', () => { window.__resizeCount += 1; });
  });
  page.on('pageerror', (error) => pushError(`pageerror: ${error.message}`));
  page.on('console', (message) => {
    if (message.type() === 'error') pushError(`console: ${message.text()}`);
  });
  page.on('requestfailed', (request) => {
    const reason = request.failure()?.errorText ?? '';
    // Cancelled in-flight work when switching scenes is expected, not a failure.
    if (/ERR_ABORTED/.test(reason)) return;
    pushError(`request: ${request.url()} -> ${reason}`);
  });
  page.on('response', (response) => {
    if (response.status() >= 400) pushError(`http ${response.status()}: ${response.url()}`);
  });

  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  // Fail fast when PREVIEW_URL points at a foreign dev server. Port 5173 is
  // frequently occupied by another Vite app; without this guard the harness
  // silently burns 120 s waiting for a #log element that will never appear.
  const servedDom = await page.evaluate(() => ({
    title: document.title,
    hasLog: !!document.querySelector('#log'),
    hasScene: !!document.querySelector('#scene'),
    hasViewport: !!document.querySelector('#viewport'),
  }));
  if (!servedDom.hasLog || !servedDom.hasScene || !servedDom.hasViewport) {
    throw new Error(`PREVIEW_URL=${URL} did not serve preview/index.html: ${JSON.stringify(servedDom)}. `
      + 'Start `PREVIEW_PORT=<free port> pnpm preview` and point PREVIEW_URL at that port.');
  }
  await page.waitForFunction(
    () => document.querySelector('#log')?.textContent.includes('ready'),
    undefined,
    { timeout: 120_000 },
  );

  for (let i = 0; i < SCENES.length; i += 1) {
    const sceneId = SCENES[i];
    // main() auto-loads the default startup scene; every later scene is a click.
    if (i > 0) {
      await chooseCombobox(page, 'scene', sceneId);
      await page.click('#load');
    }
    let ok = true;
    let detail = '';
    try {
      await page.waitForFunction(
        (id) => document.querySelector('#log')?.textContent.includes(`loaded ${id}`),
        sceneId,
        { timeout: 300_000 },
      );
      detail = (await page.locator('#overlay').textContent()) ?? '';
    } catch (error) {
      ok = false;
      detail = error.message;
    }
    const stats = await page.evaluate(() => ({
      gpu: document.querySelector('#gpu')?.textContent,
      backend: document.querySelector('#backend')?.textContent,
      adapter: document.querySelector('#adapter')?.textContent,
      readiness: document.querySelector('#readiness')?.textContent,
      encoding: document.querySelector('#encoding')?.textContent,
      log: document.querySelector('#log')?.textContent?.slice(-1200),
    }));
    const shot = path.join(CAPTURES, `preview-${sceneId}.png`);
    await page.screenshot({ path: shot, fullPage: false });
    results.push({ sceneId, ok, detail: detail.trim(), stats, screenshot: path.relative(ROOT, shot) });
    console.log(`[preview] ${sceneId}: ${ok ? 'loaded' : 'FAILED'} ${detail.trim()}`);
    if (!ok) break;
  }

  // P1.6: an environment preset switch must load a real .hdr and rebind the
  // three.js scene without errors, including the strict_screen channel state.
  // The same interaction is used to prove the dropdown no longer drifts.
  environment.ok = false;
  try {
    layout.before = await layoutSnapshot(page);

    // Open the preset listbox and measure while it is expanded.
    await page.click('#envPreset');
    await page.waitForFunction(
      () => document.getElementById('envPresetMenu')?.hidden === false,
      undefined,
      { timeout: 10_000 },
    );
    layout.open = await layoutSnapshot(page);
    const optionCount = await page.locator('#envPresetMenu [data-value]').count();
    if (optionCount < 7) throw new Error(`envPreset listbox only has ${optionCount} options`);
    layout.menuBounds = await page.evaluate(() => {
      const menu = document.getElementById('envPresetMenu').getBoundingClientRect();
      const aside = document.querySelector('aside').getBoundingClientRect();
      const viewport = document.getElementById('viewport').getBoundingClientRect();
      return {
        menu: [menu.left, menu.top, menu.right, menu.bottom].map((n) => Math.round(n * 100) / 100),
        asideRight: Math.round(aside.right * 100) / 100,
        viewportLeft: Math.round(viewport.left * 100) / 100,
      };
    });
    layout.screenshot = path.relative(ROOT, path.join(CAPTURES, 'preview-dropdown-open.png'));
    await page.screenshot({ path: path.join(CAPTURES, 'preview-dropdown-open.png'), fullPage: false });

    // Close it by selecting an actual option (not by clicking away).
    await page.locator('#envPresetMenu [data-value="gradient_sky"]').click();
    await chooseCombobox(page, 'envMode', 'strict_screen');
    await page.waitForFunction(
      () => document.querySelector('#log')?.textContent.includes('environment applied: gradient_sky (strict_screen)'),
      undefined,
      { timeout: 90_000 },
    );
    environment.channels = await page.locator('#envChannels').textContent();
    environment.radiance = await page.locator('#envRadiance').textContent();
    const shot = path.join(CAPTURES, 'preview-environment.png');
    await page.screenshot({ path: shot, fullPage: false });
    environment.screenshot = path.relative(ROOT, shot);
    environment.ok = environment.channels?.includes('GI miss=zero') === true
      && environment.channels.includes('diffuse=off') === true;
    console.log(`[preview] environment switch: ${environment.ok ? 'ok' : 'FAILED'}`);

    layout.after = await layoutSnapshot(page);
    const driftOpen = layoutStable(layout.before, layout.open);
    const driftAfter = layoutStable(layout.before, layout.after);
    const resizeEvents = layout.after.resizeEvents - layout.before.resizeEvents;
    layout.resizeEvents = resizeEvents;
    layout.nativeSelects = layout.after.nativeSelects;
    const problems = [
      ...driftOpen.map((item) => `while open: ${item}`),
      ...driftAfter.map((item) => `after switch: ${item}`),
      ...(resizeEvents !== 0 ? [`resize events fired: ${resizeEvents}`] : []),
      ...(layout.after.nativeSelects !== 0 ? [`native <select> still present: ${layout.after.nativeSelects}`] : []),
      // The DOM menu must stay inside the side panel; an OS-level popup used to
      // overlap the canvas, which was the visible "window drifting" symptom.
      ...(layout.menuBounds.menu[2] > layout.menuBounds.asideRight + 1
        ? [`menu overflows side panel: right=${layout.menuBounds.menu[2]} > ${layout.menuBounds.asideRight}`] : []),
      ...(layout.menuBounds.menu[2] > layout.menuBounds.viewportLeft + 1
        ? [`menu overlaps WebGPU viewport starting at x=${layout.menuBounds.viewportLeft}`] : []),
    ];
    layout.ok = problems.length === 0;
    layout.detail = problems.length === 0
      ? 'window, viewport, panel width and WebGPU canvas are pixel-stable across open/switch; no resize events; no native selects'
      : problems.join(' | ');
    console.log(`[preview] layout stability: ${layout.ok ? 'ok' : `FAILED ${layout.detail}`}`);
  } catch (error) {
    environment.detail = error.message;
    layout.detail = error.message;
    console.log(`[preview] environment switch: FAILED ${error.message}`);
  }
} finally {
  await browser.close();
}

const summary = {
  checkedAtUTC: new Date().toISOString(),
  url: URL,
  scenes: results,
  environment,
  layout,
  errors,
  ok: results.length === SCENES.length && results.every((item) => item.ok)
    && environment.ok && layout.ok && errors.length === 0,
};
await writeJson(path.join(REPORTS, 'preview-smoke.json'), summary);
console.log('[preview]', JSON.stringify({
  ok: summary.ok,
  scenes: results.map((item) => ({ id: item.sceneId, ok: item.ok, backend: item.stats.backend })),
  environment: { ok: environment.ok, channels: environment.channels, radiance: environment.radiance },
  layout: { ok: layout.ok, resizeEvents: layout.resizeEvents, nativeSelects: layout.nativeSelects, detail: layout.detail },
  errors,
}, null, 2));
if (!summary.ok) process.exitCode = 1;
