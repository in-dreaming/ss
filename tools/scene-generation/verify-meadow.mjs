import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { chromium } from 'playwright-core';
import sharp from 'sharp';

// With the ss static server running, use node tools/scene-generation/verify-meadow.mjs [output-dir].
const url = process.env.MEADOW_URL ?? 'http://127.0.0.1:5237/scenes/meadow_dance/index.html?view=flora';
const output = path.resolve(process.argv[2] ?? path.join(os.tmpdir(), 'ss-meadow-verification'));
const browser = await chromium.launch({
  channel: process.env.CHROME_PATH ? undefined : 'chrome',
  executablePath: process.env.CHROME_PATH,
  args: ['--enable-webgl', '--ignore-gpu-blocklist'],
});
const checks = [];
const errors = [];
const measurements = {};
const report = { url, browser: browser.version(), checks, measurements, errors };
function check(name, ok) {
  checks.push({ name, ok });
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}`);
}

// This measures the presented frame, including the backplate under the transparent WebGL canvas.
async function frame(page) {
  await waitFrames(page, 2);
  const png = await page.locator('#viewport').screenshot();
  const { data, info } = await sharp(png).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  return { png, data, width: info.width, height: info.height };
}

function differentPixels(a, b, region = [0, 0, 1, 1]) {
  assert.equal(a.width, b.width);
  assert.equal(a.height, b.height);
  const [x0, y0, x1, y1] = region.map((v, i) => Math.round(v * (i % 2 ? a.height : a.width)));
  let changed = 0;
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const n = (y * a.width + x) * 3;
      if (Math.abs(a.data[n] - b.data[n]) > 6
          || Math.abs(a.data[n + 1] - b.data[n + 1]) > 6
          || Math.abs(a.data[n + 2] - b.data[n + 2]) > 6) changed++;
    }
  }
  const count = (x1 - x0) * (y1 - y0);
  return { changed, count, fraction: changed / count };
}

async function waitFrames(page, n) {
  return page.evaluate(async (count) => {
    const stamps = [];
    for (let i = 0; i < count; i++) {
      stamps.push(await new Promise(requestAnimationFrame));
    }
    return stamps.slice(1).map((v, i) => v - stamps[i]);
  }, n);
}

async function toggle(page, selector, pressed) {
  const button = page.locator(selector);
  if ((await button.getAttribute('aria-pressed')) !== String(pressed)) await button.click();
  assert.equal(await button.getAttribute('aria-pressed'), String(pressed));
}

async function rangeEnd(page, selector, key) {
  const control = page.locator(selector);
  await control.press(key);
  assert.equal(Number(await control.inputValue()), key === 'Home' ? 0 : 100);
}

async function saveFrame(name, snapshot) {
  await sharp(snapshot.png).jpeg({ quality: 92, chromaSubsampling: '4:4:4' }).toFile(path.join(output, name));
}

async function loadPage(viewport) {
  const page = await browser.newPage({ viewport, deviceScaleFactor: 1 });
  page.on('pageerror', (err) => errors.push(err.message));
  page.on('console', (message) => { if (message.type() === 'error') errors.push(message.text()); });
  page.on('response', (response) => {
    if (response.status() >= 400) errors.push(`${response.status()} ${response.url()}`);
  });
  const response = await page.goto(url);
  assert.equal(response?.status(), 200, url);
  await page.locator('html[data-ready="true"]').waitFor({ timeout: 60_000 });
  return page;
}

const turf = [0, 0.76, 1, 1];
await mkdir(output, { recursive: true });
try {
  const page = await loadPage({ width: 1440, height: 960 });
  const desktopSites = Number(await page.locator('html').getAttribute('data-sites'));
  await toggle(page, '#pause', true);
  const rendered = await frame(page);
  await saveFrame('pass-composite.jpg', rendered);
  measurements.viewport = [rendered.width, rendered.height];
  check('Stage keeps the full landscape aspect ratio', Math.abs(rendered.width / rendered.height - 16 / 9) < 0.02);

  await toggle(page, '#compare', true);
  const plate = await frame(page);
  const photographed = await page.locator('#viewport').screenshot({ style: '#viewport canvas { visibility: hidden !important; }' });
  // The browser and GPU downsample the JPEG differently. Check registration and colour
  // after low-pass filtering, so subpixel sampling alone cannot fail the comparison.
  const downsample = (png) => sharp(png).resize(296, 166, { fit: 'fill' }).blur(1.2).removeAlpha().raw().toBuffer();
  const [gpuPhoto, domPhoto] = await Promise.all([downsample(plate.png), downsample(photographed)]);
  let absoluteError = 0;
  for (let i = 0; i < gpuPhoto.length; i++) absoluteError += Math.abs(gpuPhoto[i] - domPhoto[i]);
  measurements.photoMeanAbsoluteErrorRGB8 = absoluteError / gpuPhoto.length;
  check('GPU backplate matches the source photograph within 1% of the RGB range', measurements.photoMeanAbsoluteErrorRGB8 / 255 < 0.01);
  await toggle(page, '#compare', false);
  await page.locator('#flora-enabled').uncheck();
  const ground = await frame(page);
  await page.locator('#flora-enabled').check();
  const crop = { left: 0, top: Math.floor(plate.height * 0.74), width: plate.width };
  crop.height = plate.height - crop.top;
  const strips = await Promise.all([ground, rendered].map((snapshot) => sharp(snapshot.png).extract(crop).png().toBuffer()));
  await sharp({ create: { width: crop.width, height: crop.height * 2 + 2, channels: 3, background: '#ffffff' } })
    .composite(strips.map((input, i) => ({ input, left: 0, top: i * (crop.height + 2) })))
    .jpeg({ quality: 94, chromaSubsampling: '4:4:4' }).toFile(path.join(output, 'ground-before-after.jpg'));
  measurements.defaultVegetation = differentPixels(ground, rendered, turf);
  measurements.distantPeaksAndValley = differentPixels(ground, rendered, [0, 0, 1, 0.65]);
  // Coordinates are normalized to this particular pass image, inside the engraved stones and upper flags.
  measurements.maniStoneFace = differentPixels(ground, rendered, [0.712, 0.735, 0.743, 0.754]);
  measurements.lowerCairn = differentPixels(ground, rendered, [0.715, 0.765, 0.755, 0.86]);
  measurements.upperFlags = differentPixels(ground, rendered, [0.825, 0.50, 0.94, 0.695]);
  check('Near ground visibly changes at the default settings', measurements.defaultVegetation.fraction > 0.002);
  check('Vegetation leaves distant peaks and valley unchanged at the same TOD', measurements.distantPeaksAndValley.changed === 0);
  check('Vegetation leaves the engraved stone face and upper flags unchanged at the same TOD',
    measurements.maniStoneFace.changed === 0 && measurements.upperFlags.changed === 0);
  check('Restoring a paused scene returns the same pixels', differentPixels(rendered, await frame(page)).changed === 0);

  await rangeEnd(page, '#flowers', 'Home');
  await rangeEnd(page, '#density', 'Home');
  const empty = await frame(page);
  check('Zero vegetation settings restore the relit ground', differentPixels(ground, empty).changed === 0);
  await rangeEnd(page, '#density', 'End');
  const grass = await frame(page);
  measurements.grass = differentPixels(empty, grass, turf);
  check('Grass density changes rendered foreground pixels', measurements.grass.fraction > 0.002);
  await rangeEnd(page, '#flowers', 'End');
  const inBloom = await frame(page);
  measurements.flowers = differentPixels(grass, inBloom, turf);
  check('Adding flowers changes rendered foreground pixels', measurements.flowers.changed > 40);

  await rangeEnd(page, '#wind', 'End');
  const frozen = await frame(page);
  await waitFrames(page, 8);
  check('Pausing freezes the wind deformation', differentPixels(frozen, await frame(page)).changed === 0);
  await toggle(page, '#pause', false);
  await waitFrames(page, 30);
  await toggle(page, '#pause', true);
  measurements.motion = differentPixels(frozen, await frame(page), turf);
  check('Wind advances the visible vegetation', measurements.motion.changed > 40);
  await rangeEnd(page, '#wind', 'Home');
  const windless = await frame(page);
  await toggle(page, '#pause', false);
  await waitFrames(page, 18);
  await toggle(page, '#pause', true);
  measurements.windless = differentPixels(windless, await frame(page), turf);
  check('Zero wind holds the vegetation still', measurements.windless.changed === 0);

  // Capture the default workload without screenshot readback or pause transitions during sampling.
  await page.reload();
  await page.locator('html[data-ready="true"]').waitFor();
  await toggle(page, '#pause', false);
  await waitFrames(page, 30);
  const intervals = (await waitFrames(page, 91)).sort((a, b) => a - b);
  measurements.frameIntervalMs = {
    source: 'requestAnimationFrame, 90 intervals, desktop default scene',
    median: intervals[Math.floor(intervals.length * 0.5)],
    p95: intervals[Math.ceil(intervals.length * 0.95) - 1],
    gpu: await page.locator('#viewport canvas').evaluate((canvas) => {
      const gl = canvas.getContext('webgl2');
      const extension = gl?.getExtension('WEBGL_debug_renderer_info');
      return extension ? gl.getParameter(extension.UNMASKED_RENDERER_WEBGL) : 'unknown';
    }),
  };
  await page.close();

  const mobile = await loadPage({ width: 390, height: 844 });
  await toggle(mobile, '#pause', true);
  const compact = await frame(mobile);
  await mobile.screenshot({ path: path.join(output, 'pass-mobile.png'), fullPage: true });
  await mobile.locator('#flora-enabled').uncheck();
  measurements.mobileGround = differentPixels(compact, await frame(mobile), turf);
  const mobileWidth = await mobile.evaluate(() => document.documentElement.scrollWidth);
  const mobileSites = Number(await mobile.locator('html').getAttribute('data-sites'));
  measurements.mobile = { width: compact.width, height: compact.height, documentWidth: mobileWidth };
  measurements.sites = { desktop: desktopSites, mobile: mobileSites };
  check('Root sampling is independent of viewport size', desktopSites > 0 && mobileSites === desktopSites);
  check('Narrow view keeps the full image and controls within the page', mobileWidth <= 391
    && compact.width > 260 && Math.abs(compact.width / compact.height - 16 / 9) < 0.03);
  check('Narrow view renders vegetation', measurements.mobileGround.changed > 30);
  // Capture the actual mobile camera canvas for both ends of the daylight cycle.
  // A native input event is the same entry point as moving the clock slider.
  const mobileLuma = async hours => {
    await mobile.locator('#tod-hour').evaluate((slider,value)=>{
      slider.value=String(value);slider.dispatchEvent(new Event('input',{bubbles:true}));
    },hours);
    const {data}=await frame(mobile);
    let total=0;
    for(let i=0;i<data.length;i+=3)total+=.2126*data[i]+.7152*data[i+1]+.0722*data[i+2];
    return total/(data.length/3);
  };
  measurements.mobile.dayNightMeanRGB8={noon:await mobileLuma(12),midnight:await mobileLuma(0)};
  const {noon,midnight}=measurements.mobile.dayNightMeanRGB8;
  check('Narrow view responds to solar time and retains a visible night scene',midnight>1 && noon>2*midnight);
  check('Browser completed without resource or renderer errors', errors.length === 0);
} catch (error) {
  errors.push(error.stack ?? String(error));
} finally {
  await browser.close();
  await writeFile(path.join(output, 'verification.json'), JSON.stringify(report, null, 2) + '\n');
}
console.log(output);
if (errors.length) console.error(errors.join('\n'));
if (errors.length || checks.some((item) => !item.ok)) process.exitCode = 1;
