import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';
import sharp from 'sharp';

const root = fileURLToPath(new URL('../../', import.meta.url));
const output = path.resolve(process.argv[2] ?? path.join(root, 'reports/meadow-dance/eve-screen-test'));
const origin = process.env.ALPINE_URL ?? 'http://127.0.0.1:5189/';
const clip = JSON.parse(await readFile(path.join(root, 'assets/character/dance/feitian-demo/motion/clip.json'), 'utf8'));
const climate = { hour: 8 + 10 / 60, weather: 0, seconds: 0, flash: 0, snow: false, cloudSea: 0 };
const timeAt = frame => (frame - 1) * clip.frameTime;
const frameAt = seconds => 1 + Math.round(seconds / clip.frameTime);
const firstFrame = frameAt(11.60), lastFrame = frameAt(11.97);
const nativeFrames = Array.from({ length: lastFrame - firstFrame + 1 }, (_, i) => firstFrame + i);
const errors = [];
const evidence = { climate, origin, nativeFrameTime: clip.frameTime, danceFrames: clip.frames, shoots: {}, errors };
evidence.assetSha256 = {};
for (const asset of ['assets/character/body/eve-screen-test/eve-head.glb',
  'assets/character/body/metahuman_hanfu/hanfu-dancer.glb', 'assets/character/dance/feitian-demo/motion/feitian.bin',
  'scenes/meadow_dance/calibration/camera.json', 'scenes/meadow_dance/eve-neck.mjs']) {
  evidence.assetSha256[asset] = createHash('sha256').update(await readFile(path.join(root, asset))).digest('hex');
}

async function openScene(browser, actor, shot, frame) {
  const page = await browser.newPage({ viewport: { width: 1600, height: 920 }, deviceScaleFactor: 1 });
  page.on('pageerror', e => errors.push(String(e)));
  page.on('console', message => {
    if (message.type() === 'error' || /GPUValidationError|Invalid ShaderModule|device (was )?lost/i.test(message.text())) errors.push(message.text());
  });
  const url = new URL(origin);
  url.search = new URLSearchParams({ scene: 'alpine-pass', dancerHead: actor, costume: 'feitian', shot, hair: 'rigid', frame: String(frame),
    hour: String(climate.hour), qa: '1', still: '1' }).toString();
  await page.goto(url.href, { waitUntil: 'domcontentloaded', timeout: 120000 });
  // Integer layout coordinates keep Playwright's clip aligned with the native framebuffer.
  await page.addStyleTag({content: '.ap-page { width: 1461px !important; margin-left: 64px !important; }'});
  await page.waitForFunction(() => ['ready', 'error'].includes(document.documentElement.dataset.alpine), null, { timeout: 150000 });
  assert.equal(await page.locator('html').getAttribute('data-alpine'), 'ready', await page.locator('#ap-status').innerText());
  await page.waitForFunction(() => window.alpineWeatherDemo);
  const d = await page.evaluate(() => window.alpineWeatherDemo.diagnostics);
  assert.equal(d.dancerHead, actor, 'The requested head must actually be mounted');
  assert.equal(d.shot, shot);
  assert.equal(d.danceFrames, clip.frames);
  assert.equal(d.backend, 'WebGPU');
  assert.equal(d.pipeline, 'deferred_screen_space');
  assert.ok(d.passes.includes('P02_GBuffer') && d.passes.includes('P10v_AlpineWeather') && d.passes.includes('P15_TemporalOutput'));
  assert.ok(d.projectionErrorPx < .01);
  evidence.shoots[actor + '-' + shot] = { url: url.href, adapter: d.adapter, pipeline: d.pipeline,
    surfaceReprojectionErrorPx: d.projectionErrorPx, nearTriangles: d.nearTriangles, farTriangles: d.farTriangles };
  return page;
}

async function pose(page, frame, lighting = climate) {
  const seconds = timeAt(frame);
  const d = await page.evaluate(async ({ seconds, climate }) => {
    const demo = window.alpineWeatherDemo;
    await demo.draw({ ...climate, danceSeconds: seconds });
    const { dancerFaceUV, faceYawDegrees, faceForward, cameraFovDegrees, cameraPosition, sunDirection, shot, dancerHead, size } = demo.diagnostics;
    return { dancerFaceUV, faceYawDegrees, faceForward, cameraFovDegrees, cameraPosition, sunDirection, shot, dancerHead, size, state: demo.state };
  }, { seconds, climate: lighting });
  assert.equal(d.state.danceSeconds, seconds);
  for (const [key, value] of Object.entries(lighting)) assert.equal(d.state[key], value);
  assert.ok(Number.isFinite(d.faceYawDegrees));
  assert.ok(d.dancerFaceUV?.every(v => Number.isFinite(v) && v > 0 && v < 1));
  return { frame, seconds, ...d };
}

async function canvasFrame(page, size) {
  const png = await page.locator('#ap-canvas').screenshot();
  const { width, height } = await sharp(png).metadata();
  assert.deepEqual([width, height], size, 'CSS screenshot must match native WebGPU pixels');
  return png;
}

async function turn(page, name) {
  const frames = [], images = [];
  for (const frame of nativeFrames) {
    const d = await pose(page, frame);
    const image = await canvasFrame(page, d.size);
    frames.push({ ...d, pngSha256: createHash('sha256').update(image).digest('hex') });
    images.push(image);
  }
  assert.equal(new Set(frames.map(f => f.pngSha256)).size, nativeFrames.length, 'Every source pose must produce a new image');
  const dest = path.join(output, name + '.mp4');
  execFileSync('ffmpeg', ['-hide_banner', '-loglevel', 'error', '-y', '-framerate', '10', '-f', 'image2pipe',
    '-c:v', 'png', '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-preset', 'medium', '-crf', '16', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', dest],
    {input: Buffer.concat(images)});
  const video = JSON.parse(execFileSync('ffprobe', ['-v', 'error', '-count_frames', '-select_streams', 'v:0',
    '-show_entries', 'stream=width,height,nb_read_frames,r_frame_rate,duration', '-of', 'json', dest])).streams[0];
  assert.equal(Number(video.nb_read_frames), nativeFrames.length);
  assert.equal(video.r_frame_rate, '10/1');
  evidence[name] = { frames, video };
}

function closeVectors(a, b, tolerance, label) {
  assert.equal(a.length, b.length);
  assert.ok(a.every((value, axis) => Math.abs(value - b[axis]) <= tolerance), label);
}

async function portraitPair(older, newer, faceUV, labels, filename) {
  const { width, height } = await sharp(newer).metadata();
  const w = Math.min(height, width);
  const left = Math.min(width - w, Math.max(0, Math.round(faceUV[0] * width - w / 2)));
  const photos = await Promise.all([older, newer].map(image => sharp(image).extract({ left, top: 0, width: w, height }).png().toBuffer()));
  const gap = 4, captionHeight = 44;
  const captions = Buffer.from(`<svg xmlns="http://www.w3.org/2000/svg" width="${2*w+gap}" height="${captionHeight}"><g font-family="Arial,sans-serif" fill="#eee" font-size="22"><text x="15" y="30">${labels[0]}</text><text x="${w+gap+15}" y="30">${labels[1]}</text></g></svg>`);
  await sharp({ create: { width: w * 2 + gap, height: height + captionHeight, channels: 3, background: '#212320' } })
    .composite([{ input: captions, left: 0, top: 0 }, ...photos.map((input, i) => ({ input, left: i * (w + gap), top: captionHeight }))])
    .jpeg({ quality: 95, chromaSubsampling: '4:4:4' }).toFile(path.join(output, filename));
}

await mkdir(output, { recursive: true });
const browser = await chromium.launch({ channel: 'chrome', args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist'] });
try {
  // Selected from the original BVH for a three-quarter view in the calibrated camera.
  const frame = Number(process.env.EVE_PORTRAIT_FRAME ?? 493);
  assert.ok(Number.isInteger(frame) && frame >= 1 && frame <= clip.frames);
  const eve = await openScene(browser, 'eve', 'portrait', frame);
  const portrait = await pose(eve, frame);
  assert.ok(Math.abs(portrait.faceYawDegrees) >= 18 && Math.abs(portrait.faceYawDegrees) <= 55, 'Chosen pose should show a three-quarter face');
  const beauty = await canvasFrame(eve, portrait.size);
  await writeFile(path.join(output, 'eve-portrait.png'), beauty);
  const afternoon = await pose(eve, frame, { ...climate, hour: 15 + 40 / 60 });
  closeVectors(afternoon.cameraPosition, portrait.cameraPosition, 1e-6, 'Fixed camera for solar comparison');
  closeVectors(afternoon.dancerFaceUV, portrait.dancerFaceUV, 1e-6, 'Fixed subject for solar comparison');
  assert.notDeepEqual(afternoon.sunDirection, portrait.sunDirection);
  await portraitPair(beauty, await canvasFrame(eve, afternoon.size), portrait.dancerFaceUV,
    ['EVE / 08:10', 'EVE / 15:40'], 'portrait-light-pair.jpg');
  evidence.afternoon = afternoon;
  await turn(eve, 'portrait-turn');
  await eve.close();

  const aera = await openScene(browser, 'aera', 'portrait', frame);
  const control = await pose(aera, frame);
  closeVectors(control.cameraPosition, portrait.cameraPosition, 1e-6, 'Matched optical origins');
  closeVectors(control.dancerFaceUV, portrait.dancerFaceUV, 1e-6, 'Matched face target');
  closeVectors(control.sunDirection, portrait.sunDirection, 1e-6, 'Matched light');
  assert.equal(control.cameraFovDegrees, portrait.cameraFovDegrees);
  const original = await canvasFrame(aera, control.size);
  assert.ok(!original.equals(beauty), 'Rendered head replacement must change pixels');
  await portraitPair(original, beauty, portrait.dancerFaceUV, ['Aera', 'EVE'], 'portrait-pair.jpg');
  await aera.close();

  const wide = await openScene(browser, 'eve', 'wide', frame);
  const stage = await pose(wide, frame);
  closeVectors(stage.cameraPosition, portrait.cameraPosition, 1e-6, 'Portrait and stage share the calibrated optical origin');
  closeVectors(stage.sunDirection, portrait.sunDirection, 1e-6, 'Portrait and stage share the morning sun');
  assert.ok(stage.cameraFovDegrees > portrait.cameraFovDegrees);
  await writeFile(path.join(output, 'pass-wide.png'), await canvasFrame(wide, stage.size));
  await turn(wide, 'pass-turn');
  evidence.selectedPose = { portrait, control, stage };
  assert.deepEqual(errors, [], 'Browser or WebGPU errors during capture');
  await writeFile(path.join(output, 'verification.json'), JSON.stringify(evidence, null, 2) + '\n');
  console.log(`Saved ${output}; portrait frame ${frame}, yaw ${portrait.faceYawDegrees.toFixed(1)}°, turn frames ${firstFrame}–${lastFrame}.`);
} finally {
  await browser.close();
}
