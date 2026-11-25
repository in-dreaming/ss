import path from 'node:path';
import sharp from 'sharp';
import { openRuntime, captureCanvas, setPart } from '../tools/p2/feature-probe.mjs';

const OUT = path.resolve('tmp_diag');

async function stepFrames(page, n) {
  await page.evaluate(() => window.__P2_RUNTIME.setPaused(true));
  for (let i = 0; i < n; i++) {
    const prev = await page.evaluate(() => window.__P2_RUNTIME.status().frameIndex);
    await page.evaluate(() => window.__P2_RUNTIME.stepFrame());
    await page.waitForFunction(
      (p) => window.__P2_RUNTIME.status().frameIndex > p,
      prev,
      { timeout: 60_000 },
    );
  }
}

async function loadScene(page, id) {
  await page.evaluate((sceneId) => window.__P2_RUNTIME.setScene(sceneId), id);
  await page.waitForFunction(
    (sceneId) => window.__P2_RUNTIME.status().sceneId === sceneId && !window.__P2_RUNTIME.status().sceneLoading,
    id,
    { timeout: 180_000 },
  );
}

async function countPureBlack(file, x0f, y0f, x1f, y1f) {
  const { data, info } = await sharp(file).raw().toBuffer({ resolveWithObject: true });
  const W = info.width, H = info.height, C = info.channels;
  const x0 = Math.floor(W * x0f), x1 = Math.floor(W * x1f);
  const y0 = Math.floor(H * y0f), y1 = Math.floor(H * y1f);
  let black = 0, total = 0;
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const idx = (y * W + x) * C;
      if (data[idx] < 4 && data[idx + 1] < 4 && data[idx + 2] < 4) black++;
      total++;
    }
  }
  return { black, total, pct: +(black * 100 / Math.max(1, total)).toFixed(3) };
}

async function roiDiff(fileA, fileB, x0f = 0, y0f = 0, x1f = 1, y1f = 1) {
  const a = await sharp(fileA).raw().toBuffer({ resolveWithObject: true });
  const b = await sharp(fileB).raw().toBuffer({ resolveWithObject: true });
  const W = a.info.width, H = a.info.height, C = a.info.channels;
  const x0 = Math.floor(W * x0f), x1 = Math.floor(W * x1f);
  const y0 = Math.floor(H * y0f), y1 = Math.floor(H * y1f);
  let bigDiff = 0, blackInAOnly = 0, sumAbs = 0, n = 0;
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const i = (y * W + x) * C;
      const dr = Math.abs(a.data[i] - b.data[i]);
      const dg = Math.abs(a.data[i + 1] - b.data[i + 1]);
      const db = Math.abs(a.data[i + 2] - b.data[i + 2]);
      const d = (dr + dg + db) / 3;
      sumAbs += d;
      if (d > 20) bigDiff++;
      if (a.data[i] < 5 && a.data[i + 1] < 5 && a.data[i + 2] < 5 && (b.data[i] + b.data[i + 1] + b.data[i + 2]) > 45) {
        blackInAOnly++;
      }
      n++;
    }
  }
  return { meanAbs: +(sumAbs / Math.max(1, n)).toFixed(3), bigDiff, blackInAOnly };
}

const { browser, page, errors } = await openRuntime();

try {
  // ---- 1. T05 Fig 1 (sloped receiver + tube reflection strip) & Fig 2 (mirror floor spheres) ----
  await loadScene(page, 't05_lighting_lab');
  await page.evaluate(() => {
    // Fig 1 angle: right beside the corridor looking at sloped receiver + tube reflection strip underneath
    window.__P2_RUNTIME.setCamera({
      position: [-1.4, 1.55, -5.8],
      target: [3.6, 0.35, -9.4],
      fovDegrees: 50,
      near: 0.1,
      far: 150,
    });
  });
  await stepFrames(page, 12);
  await captureCanvas(page, path.join(OUT, 'fix_t05_slope.png'));

  await page.evaluate(() => {
    // Fig 2 angle: low close-up right over mirror floor looking across the spheres row
    window.__P2_RUNTIME.setCamera({
      position: [1.55, 0.72, -0.3],
      target: [3.4, 0.42, -5.2],
      fovDegrees: 46,
      near: 0.08,
      far: 150,
    });
  });
  await stepFrames(page, 12);
  await captureCanvas(page, path.join(OUT, 'fix_t05_spheres.png'));

  // ---- 2. Bistro Web (performance + interior dining table lighting/fog) ----
  await loadScene(page, 'bistro_web');
  await page.evaluate(() => {
    // Interior view looking at dining tables & chairs (matches Fig 3)
    window.__P2_RUNTIME.setCamera({
      position: [5.2, 1.65, 1.6],
      target: [5.6, 1.05, -4.2],
      fovDegrees: 52,
      near: 0.08,
      far: 150,
    });
  });
  await stepFrames(page, 6); // settle initial shadow bake

  // Measure live FPS over 2 seconds
  await page.evaluate(() => window.__P2_RUNTIME.setPaused(false));
  const perf = await page.evaluate(async () => {
    const rt = window.__P2_RUNTIME;
    const t0 = performance.now();
    const f0 = rt.status().frameIndex;
    await new Promise((r) => setTimeout(r, 2000));
    const dt = performance.now() - t0;
    const f1 = rt.status().frameIndex;
    return {
      liveFps: +(((f1 - f0) * 1000) / Math.max(1, dt)).toFixed(1),
      framesDelta: f1 - f0,
      dtMs: +dt.toFixed(1),
    };
  });
  await stepFrames(page, 4);
  const bistroStats = await page.evaluate(async () => {
    const rt = window.__P2_RUNTIME;
    const st = rt.status();
    const rawPasses = st.lastTiming?.passes ?? [];
    const sorted = [...rawPasses].sort((a, b) => (b.cpuDurationMs ?? b.cpuMs ?? b.ms ?? 0) - (a.cpuDurationMs ?? a.cpuMs ?? a.ms ?? 0));
    const fogStats = await rt.readSignalStats('FogPrefix').catch(() => null);
    const hdrStats = await rt.readSignalStats('ClearOpaqueHDR').catch(() => null);
    return {
      lastTimingKeys: Object.keys(st.lastTiming ?? {}),
      passSample: rawPasses[0],
      cpuFrameMs: +(st.lastTiming?.cpuFrameMs ?? 0).toFixed(2),
      gpuFrameMs: +(st.lastTiming?.gpuFrameMs ?? 0).toFixed(2),
      topPasses: sorted.slice(0, 8),
      fogMean: fogStats?.meanRgb,
      fogMax: fogStats?.maxRgb,
      hdrMean: hdrStats?.meanRgb,
      hdrMax: hdrStats?.maxRgb,
    };
  });
  await captureCanvas(page, path.join(OUT, 'fix_bistro_interior.png'));
  console.log('BISTRO_PERF:', JSON.stringify({ ...perf, ...bistroStats }, null, 2));

  // ---- 3. Sponza Web (occlusion culling black-block check) ----
  await loadScene(page, 'sponza_intel_web');

  const sponzaAngles = [
    { name: 'colonnade_a', cam: { position: [-6.8, 2.2, -3.2], target: [4.5, 2.4, -3.8], fovDegrees: 52, near: 0.1, far: 150 } },
    { name: 'colonnade_b', cam: { position: [-3.2, 5.8, -3.6], target: [6.0, 5.2, -4.4], fovDegrees: 52, near: 0.1, far: 150 } },
    { name: 'pillar_close', cam: { position: [-1.4, 2.1, -3.4], target: [5.5, 2.0, -4.1], fovDegrees: 50, near: 0.1, far: 150 } },
  ];

  for (const a of sponzaAngles) {
    await setPart(page, 'culling', { occlusionCulling: true });
    await page.evaluate((cam) => window.__P2_RUNTIME.setCamera(cam), a.cam);
    await stepFrames(page, 8);
    const fOn = path.join(OUT, `fix_sponza_${a.name}_occ_on.png`);
    await captureCanvas(page, fOn);

    await setPart(page, 'culling', { occlusionCulling: false });
    await page.evaluate((cam) => window.__P2_RUNTIME.setCamera(cam), a.cam);
    await stepFrames(page, 8);
    const fOff = path.join(OUT, `fix_sponza_${a.name}_occ_off.png`);
    await captureCanvas(page, fOff);

    const diff = await roiDiff(fOn, fOff);
    const blkOn = await countPureBlack(fOn, 0.05, 0.05, 0.95, 0.95);
    const blkOff = await countPureBlack(fOff, 0.05, 0.05, 0.95, 0.95);
    console.log(`SPONZA_${a.name}:`, JSON.stringify({ diff, blkOn, blkOff }));
  }

  console.log('PAGE_ERRORS:', errors);
} finally {
  await browser.close();
}
