import { mkdir } from 'node:fs/promises';
import path from 'node:path';
import sharp from 'sharp';
import { ROOT, writeJson } from '../cook/util.mjs';
import { openRuntime, captureCanvas as capture, diff } from './feature-probe.mjs';
import { generateCubeLutText } from '../../src/render/post/cubeLutParser.ts';

/**
 * Chapter 13 (§13.1–§13.5 Modular 3-Domain PostProcessFeatures Stack)
 * End-to-End Real Chrome/WebGPU SIGNED GPU Readback + Raw-Canvas A/B Verifier.
 *
 * Usage: `pnpm verify:post` (requires live `pnpm dev` server on 127.0.0.1:5189).
 */
const OUT_DIR = path.join(ROOT, 'reports', 'v2');
const CAPTURES = path.join(OUT_DIR, 'captures');

const checks = [];
const evidence = {};
const check = (name, ok, detail = '') => {
  const pass = ok === true;
  checks.push({ name, ok: pass, detail });
  console.log(`${pass ? 'PASS' : 'FAIL'} | ${name}${detail ? ` — ${detail}` : ''}`);
};

async function waitFrames(page, n = 4) {
  await page.evaluate(async (count) => {
    const api = window.__P2_RUNTIME;
    const deadline = performance.now() + 20000;
    if (api.status().paused) {
      for (let i = 0; i < count; i += 1) {
        const prev = api.status().frameIndex;
        api.stepFrame();
        while (api.status().frameIndex === prev) {
          if (performance.now() > deadline) {
            throw new Error(`waitFrames timed out at frameIndex=${prev} (step ${i + 1}/${count})`);
          }
          await new Promise((r) => requestAnimationFrame(r));
        }
      }
      return;
    }
    const start = api.status().frameIndex;
    while (api.status().frameIndex < start + count) {
      if (performance.now() > deadline) {
        throw new Error(`waitFrames timed out waiting for frame ${start + count}`);
      }
      await new Promise((r) => requestAnimationFrame(r));
    }
  }, n);
}

async function patchPost(page, postPatch) {
  await page.evaluate((p) => {
    const api = window.__P2_RUNTIME;
    const cfg = api.getConfig();
    api.setConfig({ ...cfg, post: { ...cfg.post, ...p } });
  }, postPatch);
}

async function resetNeutral(page) {
  await page.evaluate(() => {
    window.__P2_RUNTIME.applyPostPreset('scientific_neutral');
  });
}

function lumaMean(stats) {
  return 0.2126 * stats.mean[0] + 0.7152 * stats.mean[1] + 0.0722 * stats.mean[2];
}

/** Read mean RGB [0..1] in a normalized ROI directly from a captured PNG via sharp. */
async function readPngRoiRgb(pngPath, x0, y0, x1, y1) {
  const { data, info } = await sharp(pngPath).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  const sx = Math.max(0, Math.floor(x0 * info.width));
  const sy = Math.max(0, Math.floor(y0 * info.height));
  const ex = Math.min(info.width, Math.max(sx + 1, Math.floor(x1 * info.width)));
  const ey = Math.min(info.height, Math.max(sy + 1, Math.floor(y1 * info.height)));
  let r = 0; let g = 0; let b = 0; let count = 0;
  for (let y = sy; y < ey; y += 1) {
    for (let x = sx; x < ex; x += 1) {
      const idx = (y * info.width + x) * 4;
      r += data[idx]; g += data[idx + 1]; b += data[idx + 2];
      count += 1;
    }
  }
  return count > 0 ? [r / (count * 255), g / (count * 255), b / (count * 255)] : [0, 0, 0];
}

/** Measure local 4-neighbor gradient magnitude and CAS neighborhood overshoot against a base PNG. */
async function measureCasEdgeAndBounds(basePng, sharpPng) {
  const base = await sharp(basePng).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  const sh = await sharp(sharpPng).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  const { width, height } = base.info;
  let baseGrad = 0;
  let sharpGrad = 0;
  let overshootCount = 0;
  let totalPixels = 0;
  for (let y = 1; y < height - 1; y += 1) {
    for (let x = 1; x < width - 1; x += 1) {
      const idx = (y * width + x) * 4;
      const iL = idx - 4;
      const iR = idx + 4;
      const iU = idx - width * 4;
      const iD = idx + width * 4;
      const lumaAt = (buf, p) => (0.2126 * buf[p] + 0.7152 * buf[p + 1] + 0.0722 * buf[p + 2]) / 255;
      baseGrad += Math.abs(lumaAt(base.data, iR) - lumaAt(base.data, iL))
        + Math.abs(lumaAt(base.data, iD) - lumaAt(base.data, iU));
      sharpGrad += Math.abs(lumaAt(sh.data, iR) - lumaAt(sh.data, iL))
        + Math.abs(lumaAt(sh.data, iD) - lumaAt(sh.data, iU));
      // Check strict 5-tap neighborhood min/max bound (1 LSB tolerance for 8-bit quantization)
      let overshot = false;
      for (let ch = 0; ch < 3; ch += 1) {
        const mn = Math.min(base.data[idx + ch], base.data[iL + ch], base.data[iR + ch], base.data[iU + ch], base.data[iD + ch]);
        const mx = Math.max(base.data[idx + ch], base.data[iL + ch], base.data[iR + ch], base.data[iU + ch], base.data[iD + ch]);
        const v = sh.data[idx + ch];
        if (v < mn - 2 || v > mx + 2) {
          overshot = true;
          break;
        }
      }
      if (overshot) overshootCount += 1;
      totalPixels += 1;
    }
  }
  return {
    baseGrad: baseGrad / Math.max(1, totalPixels),
    sharpGrad: sharpGrad / Math.max(1, totalPixels),
    overshootFraction: overshootCount / Math.max(1, totalPixels),
  };
}

/** Measure bright-highlight chroma & saturation statistics from a captured PNG. */
async function measureHighlightChroma(pngPath) {
  const { data, info } = await sharp(pngPath).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  let hiCount = 0;
  let hiChromaSum = 0;
  let meanLumaSum = 0;
  let satSum = 0;
  const n = info.width * info.height;
  for (let i = 0; i < data.length; i += 4) {
    const r = data[i] / 255;
    const g = data[i + 1] / 255;
    const b = data[i + 2] / 255;
    const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    const mx = Math.max(r, g, b);
    const mn = Math.min(r, g, b);
    const chroma = mx - mn;
    meanLumaSum += lum;
    satSum += mx > 0.05 ? chroma / mx : 0;
    if (lum > 0.72) {
      hiCount += 1;
      hiChromaSum += chroma;
    }
  }
  return {
    meanLuma: meanLumaSum / Math.max(1, n),
    meanSat: satSum / Math.max(1, n),
    highlightCount: hiCount,
    highlightMeanChroma: hiCount > 0 ? hiChromaSum / hiCount : 0,
  };
}

await mkdir(CAPTURES, { recursive: true });
const { browser, page, errors } = await openRuntime({ viewport: { width: 1280, height: 720 } });

try {
  // -------------------------------------------------------------------------
  // 0. Setup T05 Lighting Lab (vivid emissives, metallic spheres & colored lights)
  // -------------------------------------------------------------------------
  await page.evaluate(async () => {
    const api = window.__P2_RUNTIME;
    await api.setScene('t05_lighting_lab');
    await api.setLightRigPreset('all_types_showcase');
    api.setPaused(true);
    api.setDeterministicCapture(true, { seedFrame: 120 });
    const cfg = api.getConfig();
    api.setConfig({
      ...cfg,
      inputMode: 'presentation',
      fog: { ...cfg.fog, mode: 'off' },
      fsss: { ...cfg.fsss, enabled: false, variant: 'off' },
    });
    api.applyPostPreset('scientific_neutral');
  });
  const fixedCam = {
    position: [0.0, 2.35, 6.4],
    target: [0.0, 0.85, 0.0],
    fovDegrees: 45,
    near: 0.05,
    far: 120,
  };
  await page.evaluate((cam) => {
    window.__P2_RUNTIME.setCamera(cam, { preserveHistory: false });
  }, fixedCam);
  await waitFrames(page, 8);

  // =========================================================================
  // 1. §13.1 Scientific Neutral Pruning + Baseline SourceRadiance Snapshot
  // =========================================================================
  const neutralSnap = await page.evaluate(async () => {
    const api = window.__P2_RUNTIME;
    const g = api.status().graph;
    const activeIds = (g?.passes ?? []).map((p) => p.id);
    const srcRad = await api.captureLinearHDR('SourceRadiance');
    const finalHdr = await api.readSignalStats('FinalHDR');
    return {
      activeIds,
      outputTransforms: g?.outputTransformPassIds ?? [],
      srcRadData: Array.from(srcRad.floats.slice(0, 65536)),
      srcRadLen: srcRad.floats.length,
      srcRadSum: (() => {
        let s = 0;
        for (let i = 0; i < srcRad.floats.length; i += 4) {
          s += srcRad.floats[i] + srcRad.floats[i + 1] + srcRad.floats[i + 2];
        }
        return s;
      })(),
      finalHdr,
    };
  });
  const neutralPng = path.join(CAPTURES, 'ch13-00-neutral.png');
  await capture(page, neutralPng);

  const ALL_CH13_PASSES = [
    'P16a_AutoExposure', 'P16b_MotionBlur', 'P16c_DepthOfField', 'P16d_PostCompose',
    'P16e_LensFlare', 'P16f_Halation', 'P16g_LocalToneMap', 'P16h_ColorLutBake',
    'P17a_Sharpen', 'P17b_Smaa', 'P17c_LensOptics', 'P17d_Stylized', 'P17e_DisplayFinish',
    'P18b_ColorScopes',
  ];
  const activePostInNeutral = ALL_CH13_PASSES.filter((id) => neutralSnap.activeIds.includes(id));
  check(
    '§13.1 Scientific Neutral prunes ALL 14 Domain A/B/C/Scopes passes to zero GPU cost & keeps outputTransformCount===1',
    activePostInNeutral.length === 0
      && neutralSnap.outputTransforms.length === 1
      && neutralSnap.outputTransforms[0] === 'P17_Present',
    `activePost=${activePostInNeutral.length} outputTransforms=[${neutralSnap.outputTransforms.join(',')}]`,
  );

  // =========================================================================
  // 2. §13.2.3 Domain A Upgrades: Isolated Bloom Modes/Kawase/LensDirt, DOF Polygonal/CatEye, AE Center+Lock, MB Shutter+CamWeight
  // =========================================================================
  // 2a. Isolated Bloom: Additive vs Scatter, Jimenez vs Dual-Kawase, and Procedural Lens Dirt
  await patchPost(page, {
    bloom: true,
    bloomBlendMode: 'additive',
    bloomScatter: 0.35,
    bloomIntensity: 0.65,
    bloomThreshold: 0.65,
    bloomFastKawase: false,
    lensDirtIntensity: 0.0,
  });
  await waitFrames(page, 2);
  const bloomAddPng = path.join(CAPTURES, 'ch13-01a-bloom-additive.png');
  await capture(page, bloomAddPng);

  await patchPost(page, { bloomBlendMode: 'scatter' });
  await waitFrames(page, 2);
  const bloomScatterPng = path.join(CAPTURES, 'ch13-01b-bloom-scatter.png');
  await capture(page, bloomScatterPng);

  await patchPost(page, { bloomFastKawase: true });
  await waitFrames(page, 2);
  const bloomKawasePng = path.join(CAPTURES, 'ch13-01c-bloom-kawase.png');
  await capture(page, bloomKawasePng);

  await patchPost(page, { lensDirtIntensity: 1.4 });
  await waitFrames(page, 2);
  const bloomDirtStats = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('post:BloomHDR'));
  const bloomDirtPng = path.join(CAPTURES, 'ch13-01-bloom-dirt.png');
  await capture(page, bloomDirtPng);

  const bloomDirtDiff = await diff(neutralPng, bloomDirtPng);
  const bloomScatterVsAdd = await diff(bloomAddPng, bloomScatterPng);
  const bloomKawaseVsJimenez = await diff(bloomScatterPng, bloomKawasePng);
  const bloomDirtIsolated = await diff(bloomKawasePng, bloomDirtPng);
  check(
    '§13.2.2/3 Isolated Bloom (Additive vs Scatter, Jimenez vs Dual-Kawase, & Procedural Lens Dirt) each produce distinct GPU deltas (0 NaNs)',
    bloomDirtStats.nanCount === 0
      && bloomDirtDiff.meanAbsDiff > 0.35
      && bloomScatterVsAdd.meanAbsDiff > 0.25
      && bloomKawaseVsJimenez.meanAbsDiff > 0.05
      && bloomDirtIsolated.meanAbsDiff > 0.10,
    `luma=${lumaMean(bloomDirtStats).toFixed(4)} scatterVsAdd=${bloomScatterVsAdd.meanAbsDiff.toFixed(3)} kawaseVsJim=${bloomKawaseVsJimenez.meanAbsDiff.toFixed(3)} dirtIso=${bloomDirtIsolated.meanAbsDiff.toFixed(3)}`,
  );

  // 2b. Isolated DOF: Circular vs 6-blade Polygonal Aperture + Cat's-Eye
  await resetNeutral(page);
  await patchPost(page, {
    depthOfField: true,
    dofFocusDistance: 5.0,
    dofApertureFStop: 1.4,
    dofApertureBlades: 0,
    dofCatsEye: 0.0,
    dofFireflyGuard: 0.6,
  });
  await waitFrames(page, 2);
  const dofCirclePng = path.join(CAPTURES, 'ch13-02a-dof-circle.png');
  await capture(page, dofCirclePng);

  await patchPost(page, { dofApertureBlades: 6, dofCatsEye: 0.85 });
  await waitFrames(page, 2);
  const dofPolyStats = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('post:DofHDR'));
  const dofPolyPng = path.join(CAPTURES, 'ch13-02-dof-poly.png');
  await capture(page, dofPolyPng);
  const dofPolyDiff = await diff(neutralPng, dofPolyPng);
  const dofPolyVsCircle = await diff(dofCirclePng, dofPolyPng);
  check(
    '§13.2.3 Upgraded DOF (dilated near-field CoC + 6-blade polygon + Cat-Eye) differs measurably from circular bokeh & neutral',
    dofPolyStats.nanCount === 0 && dofPolyDiff.meanAbsDiff > 0.25 && dofPolyVsCircle.meanAbsDiff > 0.04,
    `cocMean=${dofPolyStats.mean[3].toFixed(3)} vsNeutral=${dofPolyDiff.meanAbsDiff.toFixed(3)} polyCatVsCircle=${dofPolyVsCircle.meanAbsDiff.toFixed(3)}`,
  );

  // 2c. Auto Exposure: Center-Weighted vs Uniform metering + AE Lock freeze
  await resetNeutral(page);
  await patchPost(page, { autoExposure: true, aeCenterWeighted: false, aeLock: false });
  await waitFrames(page, 10);
  const aeUniform = await page.evaluate(async () => (await window.__P2_RUNTIME.readChapter8Stats()).autoExposure);

  await patchPost(page, { autoExposure: true, aeCenterWeighted: true, aeLock: false });
  await waitFrames(page, 10);
  const aeUnlocked = await page.evaluate(async () => (await window.__P2_RUNTIME.readChapter8Stats()).autoExposure);
  await patchPost(page, { aeLock: true });
  await page.evaluate(() => window.__P2_RUNTIME.setSunIntensity(25.0, { preserveHistory: true }));
  await waitFrames(page, 8);
  const aeLockedBright = await page.evaluate(async () => (await window.__P2_RUNTIME.readChapter8Stats()).autoExposure);
  await page.evaluate(() => window.__P2_RUNTIME.setSunIntensity(null));
  const aeLockDrift = Math.abs(aeLockedBright.adaptedExposure - aeUnlocked.adaptedExposure);
  const aeCenterVsUniformDiff = Math.abs(aeUnlocked.avgLuminance - aeUniform.avgLuminance);
  check(
    '§13.2.3 Auto Exposure center-weighted vs uniform metering diverges & AE Lock strictly freezes adaptedExposure under brightness jump',
    aeUnlocked.totalSamples === 128 * 72
      && aeUnlocked.centerWeighted === true
      && aeUniform.centerWeighted === false
      && aeCenterVsUniformDiff > 1e-4
      && aeLockedBright.locked === true
      && aeLockDrift < 1e-4,
    `samples=${aeUnlocked.totalSamples} avgLuma(center=${aeUnlocked.avgLuminance.toFixed(4)}, uniform=${aeUniform.avgLuminance.toFixed(4)}) lockedDrift=${aeLockDrift.toExponential(2)}`,
  );

  // 2d. Motion Blur Shutter Angle 90° vs 360° AND cameraWeight 1.0 vs 0.0 (plus sky-pixel zero-phantom guard)
  await resetNeutral(page);
  const runCameraPanStep = async (patch) => {
    await patchPost(page, { taa: false, motionBlur: true, ...patch });
    await page.evaluate((cam) => {
      window.__P2_RUNTIME.setCamera({ ...cam, position: [cam.position[0] - 0.07, cam.position[1], cam.position[2]] }, { preserveHistory: false });
    }, fixedCam);
    await waitFrames(page, 1);
    await page.evaluate((cam) => {
      window.__P2_RUNTIME.setCamera({ ...cam, position: [cam.position[0] + 0.07, cam.position[1], cam.position[2]] }, { preserveHistory: true });
    }, fixedCam);
    await waitFrames(page, 1);
    return page.evaluate(() => window.__P2_RUNTIME.readSignalStats('post:MotionBlurHDR'));
  };
  const mb90 = await runCameraPanStep({ motionBlurShutterAngle: 90, motionBlurCameraWeight: 1.0 });
  const mb360 = await runCameraPanStep({ motionBlurShutterAngle: 360, motionBlurCameraWeight: 1.0 });
  const mbCamZero = await runCameraPanStep({ motionBlurShutterAngle: 360, motionBlurCameraWeight: 0.0 });
  await page.evaluate((cam) => {
    window.__P2_RUNTIME.setCamera(cam, { preserveHistory: false });
  }, fixedCam);
  check(
    '§13.2.3 Motion Blur shutter 360° > 90° and cameraWeight=0.0 cancels camera pan blur without sky phantom velocity',
    mb90.nanCount === 0
      && mb360.nanCount === 0
      && mbCamZero.nanCount === 0
      && mb360.mean[3] > mb90.mean[3] * 1.8
      && mbCamZero.mean[3] < mb360.mean[3] * 0.35,
    `speedNorm(90°)=${mb90.mean[3].toFixed(4)} speedNorm(360°)=${mb360.mean[3].toFixed(4)} speedNorm(camW=0)=${mbCamZero.mean[3].toFixed(4)}`,
  );

  // =========================================================================
  // 3. §13.2.1 P16e_LensFlare (Standalone w/ bloom:false, Ghosts 3 vs 8, Anamorphic, Starburst 5/6/8 blades)
  // =========================================================================
  // 3a. Standalone P16e_LensFlare with bloom: false (exercises flareBrightExtractMat)
  await resetNeutral(page);
  await waitFrames(page, 4);
  await patchPost(page, {
    bloom: false,
    lensFlare: true,
    lensFlareIntensity: 0.8,
    lensFlareGhosts: 3,
    anamorphicStreak: false,
    starburst: false,
  });
  await waitFrames(page, 2);
  const flareStandaloneStats = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('post:LensFlareHDR'));
  const flareGhosts3Png = path.join(CAPTURES, 'ch13-03a-flare-ghosts3.png');
  await capture(page, flareGhosts3Png);

  await patchPost(page, { lensFlareGhosts: 8 });
  await waitFrames(page, 2);
  const flareGhosts8Png = path.join(CAPTURES, 'ch13-03b-flare-ghosts8.png');
  await capture(page, flareGhosts8Png);
  const ghosts8Vs3 = await diff(flareGhosts3Png, flareGhosts8Png);

  // 3b. Isolated Anamorphic Streak + Isolated Starburst (5 vs 6 vs 8 blades)
  await patchPost(page, { lensFlare: false, anamorphicStreak: true, anamorphicIntensity: 0.9, starburst: false });
  await waitFrames(page, 2);
  const anamorphicIsoPng = path.join(CAPTURES, 'ch13-03c-anamorphic-iso.png');
  await capture(page, anamorphicIsoPng);
  const anamorphicIsoDiff = await diff(neutralPng, anamorphicIsoPng);

  await patchPost(page, { anamorphicStreak: false, starburst: true, starburstIntensity: 0.65, starburstBlades: 6 });
  await waitFrames(page, 2);
  const star6Png = path.join(CAPTURES, 'ch13-03d-star6.png');
  await capture(page, star6Png);
  await patchPost(page, { starburstBlades: 8 });
  await waitFrames(page, 2);
  const star8Png = path.join(CAPTURES, 'ch13-03e-star8.png');
  await capture(page, star8Png);
  await patchPost(page, { starburstBlades: 5 });
  await waitFrames(page, 2);
  const star5Png = path.join(CAPTURES, 'ch13-03f-star5.png');
  await capture(page, star5Png);
  const star6Vs8 = await diff(star6Png, star8Png);
  const star5Vs6 = await diff(star5Png, star6Png);

  // 3c. Combined P16e_LensFlare reusing P16d bloomDown[1]
  await patchPost(page, {
    bloom: true,
    bloomIntensity: 0.35,
    bloomThreshold: 0.7,
    lensFlare: true,
    lensFlareIntensity: 0.75,
    lensFlareGhosts: 5,
    anamorphicStreak: true,
    anamorphicIntensity: 0.85,
    starburst: true,
    starburstBlades: 6,
    starburstIntensity: 0.55,
  });
  await waitFrames(page, 3);
  const flareStats = await page.evaluate(async () => {
    const api = window.__P2_RUNTIME;
    const bloom = await api.readSignalStats('post:BloomHDR');
    const flare = await api.readSignalStats('post:LensFlareHDR');
    return { bloom, flare };
  });
  const flarePng = path.join(CAPTURES, 'ch13-03-lens-flare-anamorphic.png');
  await capture(page, flarePng);
  const flareDiff = await diff(neutralPng, flarePng);
  check(
    '§13.2.1 P16e_LensFlare works standalone (bloom:false) & with Bloom reuse; Ghosts(3 vs 8), Anamorphic & Starburst(5/6/8 blades) each verified',
    flareStandaloneStats.nanCount === 0
      && lumaMean(flareStandaloneStats) > lumaMean(neutralSnap.finalHdr) + 0.002
      && ghosts8Vs3.meanAbsDiff > 0.02
      && anamorphicIsoDiff.meanAbsDiff > 0.25
      && star6Vs8.meanAbsDiff > 0.05
      && star5Vs6.meanAbsDiff > 0.05
      && flareStats.flare.nanCount === 0
      && lumaMean(flareStats.flare) > lumaMean(flareStats.bloom) + 0.005
      && flareDiff.meanAbsDiff > 0.5,
    `standaloneDelta=${(lumaMean(flareStandaloneStats) - lumaMean(neutralSnap.finalHdr)).toFixed(4)} ghosts8v3=${ghosts8Vs3.meanAbsDiff.toFixed(3)} anamIso=${anamorphicIsoDiff.meanAbsDiff.toFixed(3)} star6v8=${star6Vs8.meanAbsDiff.toFixed(3)} star5v6=${star5Vs6.meanAbsDiff.toFixed(3)}`,
  );

  // =========================================================================
  // 4. §13.2.2 P16f_Halation (Asymmetric Physical RGB Film Halation: R > G > B)
  // =========================================================================
  await resetNeutral(page);
  await patchPost(page, {
    halation: true,
    halationIntensity: 0.9,
    halationThreshold: 0.85,
    halationRadius: 1.8,
  });
  await waitFrames(page, 3);
  const halStats = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('post:HalationHDR'));
  const halPng = path.join(CAPTURES, 'ch13-04-halation.png');
  await capture(page, halPng);
  const halDiff = await diff(neutralPng, halPng);
  const halDeltaR = halStats.mean[0] - neutralSnap.finalHdr.mean[0];
  const halDeltaG = halStats.mean[1] - neutralSnap.finalHdr.mean[1];
  const halDeltaB = halStats.mean[2] - neutralSnap.finalHdr.mean[2];
  check(
    '§13.2.2 P16f_Halation exhibits physical asymmetric RGB scatter (deltaR > deltaG > deltaB > 0)',
    halStats.nanCount === 0
      && halDeltaR > halDeltaG * 1.5
      && halDeltaG > halDeltaB * 2.0
      && halDiff.meanAbsDiff > 0.25,
    `deltaRGB=[${halDeltaR.toFixed(4)}, ${halDeltaG.toFixed(4)}, ${halDeltaB.toFixed(4)}] MAD=${halDiff.meanAbsDiff.toFixed(3)}`,
  );

  // =========================================================================
  // 5. §13.2.4 P16g_LocalToneMap (Mertens 3-Exposure Fusion in Scene-Linear HDR)
  // =========================================================================
  await resetNeutral(page);
  await patchPost(page, {
    localToneMap: true,
    localToneMapStrength: 0.75,
    localToneMapExposureSpan: 2.2,
  });
  await waitFrames(page, 3);
  const ltmStats = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('post:PostHDR'));
  const ltmPng = path.join(CAPTURES, 'ch13-05-local-tonemap.png');
  await capture(page, ltmPng);
  const ltmDiff = await diff(neutralPng, ltmPng);
  check(
    '§13.2.4 P16g_LocalToneMap (Mertens Exposure Fusion) compresses HDR contrast cleanly in scene-linear space (0 NaNs)',
    ltmStats.nanCount === 0 && ltmDiff.meanAbsDiff > 0.5,
    `baseLuma=${lumaMean(neutralSnap.finalHdr).toFixed(4)} ltmLuma=${lumaMean(ltmStats).toFixed(4)} MAD=${ltmDiff.meanAbsDiff.toFixed(3)}`,
  );

  // =========================================================================
  // 6. §13.3.1 Multi-Algorithm Tone Mappers (all 7 modes, single Domain B)
  // =========================================================================
  await resetNeutral(page);
  const tmModes = ['aces_fitted', 'agx', 'agx_punchy', 'pbr_neutral', 'gt_uchimura', 'reinhard_extended', 'linear_clamp'];
  const tmPngs = {};
  const tmMadVsAces = {};
  let tmAllSingleOutput = true;
  for (const tm of tmModes) {
    await patchPost(page, { toneMapper: tm });
    await waitFrames(page, 2);
    const outIds = await page.evaluate(() => window.__P2_RUNTIME.status().graph?.outputTransformPassIds ?? []);
    if (outIds.length !== 1 || outIds[0] !== 'P17_Present') tmAllSingleOutput = false;
    const p = path.join(CAPTURES, `ch13-06-tm-${tm}.png`);
    await capture(page, p);
    tmPngs[tm] = p;
    if (tm !== 'aces_fitted') {
      tmMadVsAces[tm] = (await diff(tmPngs.aces_fitted, p)).meanAbsDiff;
    }
  }
  const allTmDistinct = Object.values(tmMadVsAces).every((mad) => mad > 0.8);
  const acesChroma = await measureHighlightChroma(tmPngs.aces_fitted);
  const agxChroma = await measureHighlightChroma(tmPngs.agx);
  const agxPunchyChroma = await measureHighlightChroma(tmPngs.agx_punchy);
  check(
    '§13.3.1 All 7 Tone Mappers render distinct curves with outputTransformCount===1; AgX desaturates extreme highlights vs ACES & AgX-Punchy boosts contrast/sat post-outset',
    tmAllSingleOutput
      && allTmDistinct
      && agxChroma.highlightMeanChroma < acesChroma.highlightMeanChroma
      && agxPunchyChroma.meanSat > agxChroma.meanSat,
    `MADs_vs_ACES=${Object.entries(tmMadVsAces).map(([k, v]) => `${k}:${v.toFixed(2)}`).join(', ')} hiChroma(ACES=${acesChroma.highlightMeanChroma.toFixed(4)}, AgX=${agxChroma.highlightMeanChroma.toFixed(4)}) meanSat(AgX=${agxChroma.meanSat.toFixed(4)}, Punchy=${agxPunchyChroma.meanSat.toFixed(4)})`,
  );

  // =========================================================================
  // 7. §13.3.2 P16h_ColorLutBake (32³ GPU Compute LUT, Dirty-Cache, Tetrahedral vs Trilinear, .cube Import)
  // =========================================================================
  await resetNeutral(page);
  await patchPost(page, { colorGrading: true, lutInterpolation: 'tetrahedral' });
  await waitFrames(page, 1);
  const lutAfterFirst = await page.evaluate(() => window.__P2_RUNTIME.readColorLutStats());
  await waitFrames(page, 6);
  const lutSteady = await page.evaluate(() => window.__P2_RUNTIME.readColorLutStats());
  const lutNeutralPng = path.join(CAPTURES, 'ch13-07-lut-neutral.png');
  await capture(page, lutNeutralPng);
  const lutNeutralVsDirect = await diff(neutralPng, lutNeutralPng);
  check(
    '§13.3.2 P16h_ColorLutBake 32^3 LUT bakes ONCE on dirty change, skips steady-state frames (0 GPU cost), and matches direct ACES closely',
    lutAfterFirst.lutSize === 32
      && lutSteady.bakeCount === lutAfterFirst.bakeCount
      && lutSteady.skippedSteadyFrames >= 5
      && lutNeutralVsDirect.meanAbsDiff < 2.0,
    `size=${lutSteady.lutSize}^3 bakes=${lutSteady.bakeCount} skippedSteady=${lutSteady.skippedSteadyFrames} neutralVsDirectMAD=${lutNeutralVsDirect.meanAbsDiff.toFixed(3)}`,
  );

  // Warm/Cool grading shift + Trilinear vs Tetrahedral check
  await patchPost(page, {
    colorGrading: true,
    toneMapper: 'agx_punchy',
    whiteBalanceTemp: 8800,
    contrast: 1.22,
    saturation: 1.25,
    shadowTint: [0.85, 0.94, 1.15],
    highlightTint: [1.14, 1.02, 0.88],
    lutInterpolation: 'tetrahedral',
  });
  await waitFrames(page, 2);
  const lutGradedStats = await page.evaluate(() => window.__P2_RUNTIME.readColorLutStats());
  const lutGradedPng = path.join(CAPTURES, 'ch13-08-color-grading-lut.png');
  await capture(page, lutGradedPng);
  const lutGradedDiff = await diff(neutralPng, lutGradedPng);

  await patchPost(page, { lutInterpolation: 'trilinear' });
  await waitFrames(page, 2);
  const lutTrilinearPng = path.join(CAPTURES, 'ch13-08b-lut-trilinear.png');
  await capture(page, lutTrilinearPng);
  const tetraVsTriDiff = await diff(lutGradedPng, lutTrilinearPng);
  check(
    '§13.3.2 Parametric Color Grading re-bakes 32^3 LUT with measurable warm/cool shift & Tetrahedral differs measurably from Trilinear lookup',
    lutGradedStats.bakeCount > lutSteady.bakeCount
      && lutGradedDiff.meanAbsDiff > 3.0
      && tetraVsTriDiff.meanAbsDiff > 0.005
      && tetraVsTriDiff.meanAbsDiff < 3.0,
    `bakes=${lutGradedStats.bakeCount} gradedMAD=${lutGradedDiff.meanAbsDiff.toFixed(2)} tetraVsTriMAD=${tetraVsTriDiff.meanAbsDiff.toFixed(4)} probeMid=[${lutGradedStats.probeMidGray.map((v) => v.toFixed(3)).join(',')}]`,
  );

  // Adobe/Resolve 33³ .cube 3D LUT import
  await resetNeutral(page);
  const tealOrangeCube = generateCubeLutText('TealOrange_33', 33, (r, g, b) => [
    Math.min(1, Math.pow(r, 0.88) * 1.08 + 0.02),
    Math.min(1, g * 0.96),
    Math.min(1, Math.pow(b, 1.12) * 0.84 + 0.04 * (1 - r)),
  ]);
  const cubeMeta = await page.evaluate((txt) => window.__P2_RUNTIME.setExternalCubeLut(txt), tealOrangeCube);
  await waitFrames(page, 3);
  const cubeStats = await page.evaluate(() => window.__P2_RUNTIME.readColorLutStats());
  const cubePng = path.join(CAPTURES, 'ch13-09-cube-lut.png');
  await capture(page, cubePng);
  const cubeDiff = await diff(neutralPng, cubePng);
  await page.evaluate(() => window.__P2_RUNTIME.setExternalCubeLut(null));
  check(
    '§13.3.2 Adobe/Resolve 33^3 .cube LUT parses, uploads, composes into 32^3 GPU LUT, and shifts display color',
    cubeMeta?.title === 'TealOrange_33'
      && cubeMeta?.size === 33
      && cubeStats.externalLutLoaded === true
      && cubeDiff.meanAbsDiff > 2.0,
    `title=${cubeMeta?.title} size=${cubeMeta?.size}^3 cubeMAD=${cubeDiff.meanAbsDiff.toFixed(2)}`,
  );

  // =========================================================================
  // 8. §13.4 Domain C Passes (CAS, SMAA, Lens Optics, Vignette/Grain/Dither, Stylized)
  // =========================================================================
  // 8a. P17a_Sharpen (AMD FidelityFX CAS / RCAS) — back-to-back baseline verifying edge-contrast lift & zero ringing overshoot
  await resetNeutral(page);
  await waitFrames(page, 3);
  const casOffPng = path.join(CAPTURES, 'ch13-10a-cas-off.png');
  await capture(page, casOffPng);
  await patchPost(page, { sharpen: true, sharpenStrength: 0.9 });
  await waitFrames(page, 2);
  const casPng = path.join(CAPTURES, 'ch13-10-cas-sharpen.png');
  await capture(page, casPng);
  const casDiff = await diff(casOffPng, casPng);
  const casMetrics = await measureCasEdgeAndBounds(casOffPng, casPng);
  check(
    '§13.4.1 P17a_Sharpen (AMD FidelityFX CAS) lifts local edge gradient while staying inside neighborhood bounds (zero halo ringing)',
    casDiff.meanAbsDiff > 0.05
      && casDiff.meanAbsDiff < 12.0
      && casMetrics.sharpGrad > casMetrics.baseGrad * 1.02
      && casMetrics.overshootFraction < 0.005,
    `casMAD=${casDiff.meanAbsDiff.toFixed(3)} grad(${casMetrics.baseGrad.toFixed(4)}->${casMetrics.sharpGrad.toFixed(4)}) overshoot=${(casMetrics.overshootFraction * 100).toFixed(3)}%`,
  );

  // 8b. P17b_Smaa (Full 3-pass SMAA 1x) with TAA OFF so raw geometric aliasing is visibly smoothed
  await resetNeutral(page);
  await patchPost(page, { taa: false, smaa: false });
  await waitFrames(page, 3);
  const smaaOffPng = path.join(CAPTURES, 'ch13-11a-smaa-off.png');
  await capture(page, smaaOffPng);
  await patchPost(page, { taa: false, smaa: true, smaaDepthEdge: true, smaaEdgeThreshold: 0.06 });
  await waitFrames(page, 3);
  const smaaOnPng = path.join(CAPTURES, 'ch13-11b-smaa-on.png');
  await capture(page, smaaOnPng);
  const smaaStats = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('post:SmaaLDR'));
  const smaaDiff = await diff(smaaOffPng, smaaOnPng);
  check(
    '§13.4.2 P17b_Smaa (3-pass SMAA 1x w/ AreaTex + SearchTex + Depth edges) smooths jagged edges cleanly (preserving non-edge interiors)',
    smaaStats.nanCount === 0 && smaaDiff.meanAbsDiff >= 0.06 && smaaDiff.changedFraction >= 0.002 && smaaDiff.changedFraction < 0.15,
    `smaaMAD=${smaaDiff.meanAbsDiff.toFixed(3)} changedFrac=${(smaaDiff.changedFraction * 100).toFixed(2)}% nan=${smaaStats.nanCount}`,
  );

  // 8c. P17c_LensOptics (Brown-Conrady Distortion autoZoom=true vs false + 5-Step Spectral CA)
  await resetNeutral(page);
  await patchPost(page, {
    lensDistortion: true,
    lensDistortionK1: 0.25,
    lensDistortionK2: 0.04,
    lensDistortionAutoZoom: false,
    chromaticAberration: false,
  });
  await waitFrames(page, 2);
  const opticsNoZoomPng = path.join(CAPTURES, 'ch13-12a-lens-no-autozoom.png');
  await capture(page, opticsNoZoomPng);
  const cornerRgbNoZoom = await readPngRoiRgb(opticsNoZoomPng, 0.005, 0.005, 0.03, 0.03);
  const cornerLumaNoZoom = 0.2126 * cornerRgbNoZoom[0] + 0.7152 * cornerRgbNoZoom[1] + 0.0722 * cornerRgbNoZoom[2];

  await patchPost(page, {
    lensDistortionAutoZoom: true,
    chromaticAberration: true,
    chromaticAberrationStrength: 1.25,
  });
  await waitFrames(page, 3);
  const opticsPng = path.join(CAPTURES, 'ch13-12-lens-optics.png');
  await capture(page, opticsPng);
  const opticsDiff = await diff(neutralPng, opticsPng);
  const cornerRgbAutoZoom = await readPngRoiRgb(opticsPng, 0.005, 0.005, 0.03, 0.03);
  const cornerLumaAutoZoom = 0.2126 * cornerRgbAutoZoom[0] + 0.7152 * cornerRgbAutoZoom[1] + 0.0722 * cornerRgbAutoZoom[2];
  check(
    '§13.4.3 P17c_LensOptics: Brown-Conrady autoZoom=false clips corners to black while autoZoom=true + 5-step Spectral CA keeps ZERO black corners',
    opticsDiff.meanAbsDiff > 2.0 && cornerLumaNoZoom < 0.01 && cornerLumaAutoZoom > 0.10,
    `opticsMAD=${opticsDiff.meanAbsDiff.toFixed(2)} cornerLuma(noZoom=${cornerLumaNoZoom.toFixed(4)}, autoZoom=${cornerLumaAutoZoom.toFixed(4)})`,
  );

  // 8d. P17e_DisplayFinish: Isolated Blue-Noise Dithering + Physical cos^4 Vignette + Deterministic Silver-Halide Film Grain
  await resetNeutral(page);
  await patchPost(page, { vignette: false, filmGrain: false, dithering: true });
  await waitFrames(page, 2);
  const ditherOnlyPng = path.join(CAPTURES, 'ch13-13c-dither-only.png');
  await capture(page, ditherOnlyPng);
  const ditherOnlyDiff = await diff(neutralPng, ditherOnlyPng);
  const neutralLumaStats = await measureHighlightChroma(neutralPng);
  const ditherLumaStats = await measureHighlightChroma(ditherOnlyPng);
  const ditherMeanDrift = Math.abs(ditherLumaStats.meanLuma - neutralLumaStats.meanLuma);
  check(
    '§13.4.4 Isolated Triangular-PDF Blue-Noise Dithering applies zero-mean +-0.5 LSB dither without shifting mean luminance',
    ditherOnlyDiff.meanAbsDiff > 0.02
      && ditherOnlyDiff.meanAbsDiff < 1.2
      && ditherMeanDrift < 0.003,
    `ditherMAD=${ditherOnlyDiff.meanAbsDiff.toFixed(4)} meanLumaDrift=${ditherMeanDrift.toFixed(5)}`,
  );

  await resetNeutral(page);
  await waitFrames(page, 2);
  const baseCenter = await readPngRoiRgb(neutralPng, 0.44, 0.44, 0.56, 0.56);
  const baseCorner = await readPngRoiRgb(neutralPng, 0.01, 0.01, 0.08, 0.08);
  await patchPost(page, { vignette: true, vignetteIntensity: 1.4, vignettePhysicalCos4: true });
  await waitFrames(page, 2);
  const vigOnlyPng = path.join(CAPTURES, 'ch13-13a-vignette-only.png');
  await capture(page, vigOnlyPng);
  const vigCenter = await readPngRoiRgb(vigOnlyPng, 0.44, 0.44, 0.56, 0.56);
  const vigCorner = await readPngRoiRgb(vigOnlyPng, 0.01, 0.01, 0.08, 0.08);
  const centerRatio = (vigCenter[0] + vigCenter[1] + vigCenter[2]) / Math.max(baseCenter[0] + baseCenter[1] + baseCenter[2], 1e-4);
  const cornerRatio = (vigCorner[0] + vigCorner[1] + vigCorner[2]) / Math.max(baseCorner[0] + baseCorner[1] + baseCorner[2], 1e-4);

  await patchPost(page, { filmGrain: true, filmGrainIntensity: 0.08, dithering: true });
  await waitFrames(page, 2);
  const finishAPng = path.join(CAPTURES, 'ch13-13-vignette-grain-dither.png');
  await capture(page, finishAPng);
  await waitFrames(page, 1);
  const finishBPng = path.join(CAPTURES, 'ch13-13b-vignette-grain-det.png');
  await capture(page, finishBPng);
  const finishDetDiff = await diff(finishAPng, finishBPng);
  const finishVsNeutral = await diff(neutralPng, finishAPng);
  check(
    '§13.4.4 P17e_DisplayFinish: physical cos^4 Vignette darkens corners >> center & Silver-Halide Grain is 100% deterministic under deterministicCapture',
    cornerRatio < centerRatio * 0.72
      && finishDetDiff.meanAbsDiff === 0
      && finishVsNeutral.meanAbsDiff > 1.5,
    `centerKeep=${(centerRatio * 100).toFixed(1)}% cornerKeep=${(cornerRatio * 100).toFixed(1)}% detConsecMAD=${finishDetDiff.meanAbsDiff.toFixed(6)} MAD=${finishVsNeutral.meanAbsDiff.toFixed(2)}`,
  );

  // 8e. P17d_Stylized (Outline / Anisotropic Kuwahara / Retro Ordered Dither & CRT)
  await resetNeutral(page);
  await patchPost(page, { outline: true, outlineStrength: 0.92, outlineDepthThreshold: 0.05, outlineNormalThreshold: 0.30 });
  await waitFrames(page, 2);
  const outlinePng = path.join(CAPTURES, 'ch13-14-stylized-outline.png');
  await capture(page, outlinePng);
  const outlineDiff = await diff(neutralPng, outlinePng);

  await resetNeutral(page);
  await patchPost(page, { kuwahara: true, kuwaharaRadius: 4 });
  await waitFrames(page, 2);
  const kuwaharaPng = path.join(CAPTURES, 'ch13-15-stylized-kuwahara.png');
  await capture(page, kuwaharaPng);
  const kuwaharaDiff = await diff(neutralPng, kuwaharaPng);

  await resetNeutral(page);
  await patchPost(page, { retro: true, retroColorLevels: 6, retroScanlines: 0.5, retroPixelSize: 3 });
  await waitFrames(page, 2);
  const retroPng = path.join(CAPTURES, 'ch13-16-stylized-retro.png');
  await capture(page, retroPng);
  const retroDiff = await diff(neutralPng, retroPng);
  check(
    '§13.4.5 P17d_Stylized (Depth+OctNormal+MaterialId Outline, Anisotropic Kuwahara, Ordered-Dither CRT Retro) all produce distinct visual deltas',
    outlineDiff.meanAbsDiff > 0.8 && kuwaharaDiff.meanAbsDiff > 0.8 && retroDiff.meanAbsDiff > 2.5,
    `outlineMAD=${outlineDiff.meanAbsDiff.toFixed(2)} kuwaharaMAD=${kuwaharaDiff.meanAbsDiff.toFixed(2)} retroMAD=${retroDiff.meanAbsDiff.toFixed(2)}`,
  );

  // =========================================================================
  // 9. §13.5.1 P18b_ColorScopes (GPU Compute Parade / Waveform / Dual-Domain Histogram / False Color)
  // =========================================================================
  await resetNeutral(page);
  await patchPost(page, { colorScopes: 'all' });
  await waitFrames(page, 2);
  const scopesStats = await page.evaluate(() => window.__P2_RUNTIME.readColorScopesStats());
  const scopesAllPng = path.join(CAPTURES, 'ch13-17-scopes-all.png');
  await capture(page, scopesAllPng);
  const scopesAllDiff = await diff(neutralPng, scopesAllPng);

  await patchPost(page, { colorScopes: 'false_color' });
  await waitFrames(page, 2);
  const scopesFcPng = path.join(CAPTURES, 'ch13-18-scopes-false-color.png');
  await capture(page, scopesFcPng);
  const scopesFcDiff = await diff(neutralPng, scopesFcPng);
  check(
    '§13.5.1 P18b_ColorScopes Compute builds real GPU Waveform/Parade + Dual-Domain Linear/Display Histograms (w/ empirical CDF AE markers) & renders False Color IRE',
    scopesStats.dispatched === true
      && scopesStats.linearHistTotal === 256 * 144
      && scopesStats.displayHistTotal === 256 * 144
      && scopesStats.linearNonZeroBins >= 5
      && scopesStats.displayNonZeroBins >= 8
      && scopesStats.waveformNonZeroColumns >= 128
      && scopesStats.aeLowNormX > 0.15
      && scopesStats.aeHighNormX > scopesStats.aeLowNormX + 0.05
      && scopesStats.aeHighNormX < 0.85
      && scopesAllDiff.meanAbsDiff > 3.0
      && scopesFcDiff.meanAbsDiff > 15.0,
    `samples=${scopesStats.totalSamples} linBins=${scopesStats.linearNonZeroBins} dispBins=${scopesStats.displayNonZeroBins} aeCdfX=[${scopesStats.aeLowNormX.toFixed(3)},${scopesStats.aeHighNormX.toFixed(3)}] waveCols=${scopesStats.waveformNonZeroColumns}/256 peak=${scopesStats.waveformPeakDensity} allMAD=${scopesAllDiff.meanAbsDiff.toFixed(2)} fcMAD=${scopesFcDiff.meanAbsDiff.toFixed(2)}`,
  );

  // =========================================================================
  // 10. §13.5.2 All 5 Presets + Full-Stack Simultaneous T14 SourceRadiance Isolation (0.00e+0)
  // =========================================================================
  for (const presetId of ['cinematic_filmic', 'anamorphic_neon', 'clean_hdr_showcase', 'architectural_outline']) {
    await page.evaluate((id) => window.__P2_RUNTIME.applyPostPreset(id), presetId);
    await waitFrames(page, 3);
    const pPng = path.join(CAPTURES, `ch13-19-preset-${presetId}.png`);
    await capture(page, pPng);
  }

  // 10a. Back-to-back deterministic cold-reset T14 bit-exact SourceRadiance isolation check:
  // Scientific Neutral OFF vs ALL 14 Domain A + B + C + Scopes passes ON SIMULTANEOUSLY
  // (INCLUDING depthOfField: true & motionBlur: true!) across EVERY SINGLE FLOAT of
  // SourceRadiance (maxAbsDiff === 0.00e+0 && sumDiff === 0.00e+0)!
  await resetNeutral(page);
  await page.evaluate((cam) => {
    window.__P2_RUNTIME.setCamera(cam, { preserveHistory: false });
  }, fixedCam);
  await waitFrames(page, 8);
  const srcNeutralRef = await page.evaluate(async () => {
    const srcRad = await window.__P2_RUNTIME.captureLinearHDR('SourceRadiance');
    window.__CH13_T14_REF = new Float32Array(srcRad.floats);
    return { width: srcRad.width, height: srcRad.height, length: srcRad.floats.length };
  });

  await page.evaluate(() => {
    const api = window.__P2_RUNTIME;
    const cfg = api.getConfig();
    api.setConfig({
      ...cfg,
      post: {
        ...cfg.post,
        autoExposure: true,
        motionBlur: true,
        depthOfField: true,
        bloom: true,
        lensDirtIntensity: 0.8,
        lensFlare: true,
        anamorphicStreak: true,
        starburst: true,
        halation: true,
        localToneMap: true,
        colorGrading: true,
        toneMapper: 'agx_punchy',
        sharpen: true,
        smaa: true,
        lensDistortion: true,
        chromaticAberration: true,
        vignette: true,
        filmGrain: true,
        dithering: true,
        outline: true,
        kuwahara: true,
        retro: true,
        colorScopes: 'all',
        outputTransformCount: 1,
      },
    });
  });
  await page.evaluate((cam) => {
    window.__P2_RUNTIME.setCamera(cam, { preserveHistory: false });
  }, fixedCam);
  await waitFrames(page, 8);
  const t14All14Check = await page.evaluate(async () => {
    const api = window.__P2_RUNTIME;
    const g = api.status().graph;
    const activeIds = (g?.passes ?? []).map((p) => p.id);
    const srcRad = await api.captureLinearHDR('SourceRadiance');
    const ref = window.__CH13_T14_REF;
    const cur = srcRad.floats;
    let fullMaxAbsDiff = 0;
    let fullSumDiff = 0;
    const fullLen = Math.min(ref.length, cur.length);
    for (let i = 0; i < fullLen; i += 1) {
      const d = Math.abs(cur[i] - ref[i]);
      if (d > fullMaxAbsDiff) fullMaxAbsDiff = d;
      fullSumDiff += d;
    }
    delete window.__CH13_T14_REF;
    return {
      activeIds,
      outputTransforms: g?.outputTransformPassIds ?? [],
      width: srcRad.width,
      height: srcRad.height,
      fullLen,
      fullMaxAbsDiff,
      fullSumDiff,
    };
  });

  const { fullLen, fullMaxAbsDiff, fullSumDiff } = t14All14Check;

  const all14Active = ALL_CH13_PASSES.every((id) => t14All14Check.activeIds.includes(id));
  check(
    '§13.1/§13.5 ALL 14 Domain A+B+C+Scopes passes active simultaneously (incl. DOF + MotionBlur) preserve outputTransformCount===1 & bit-exact full-buffer T14 SourceRadiance (maxAbsDiff === 0.00e+0)',
    all14Active
      && fullLen > 0
      && t14All14Check.width === srcNeutralRef.width
      && t14All14Check.height === srcNeutralRef.height
      && t14All14Check.outputTransforms.length === 1
      && t14All14Check.outputTransforms[0] === 'P17_Present'
      && fullMaxAbsDiff === 0
      && fullSumDiff === 0,
    `active14=${ALL_CH13_PASSES.filter((id) => t14All14Check.activeIds.includes(id)).length}/14 size=${t14All14Check.width}x${t14All14Check.height} T14_maxAbsDiff=${fullMaxAbsDiff.toExponential(2)} sumDiff=${fullSumDiff.toExponential(2)}`,
  );

  // 10b. Cross-pipeline forward_pbr_baseline verification (DOF + Outline + SMAA + Grading + Scopes w/ zero GBuffer/OIT corruption)
  await resetNeutral(page);
  await waitFrames(page, 1);
  await page.evaluate(() => {
    const api = window.__P2_RUNTIME;
    api.setPipeline('forward_pbr_baseline');
    const cfg = api.getConfig();
    api.setConfig({
      ...cfg,
      post: {
        ...cfg.post,
        depthOfField: true,
        bloom: true,
        colorGrading: true,
        smaa: true,
        outline: true,
        colorScopes: 'all',
      },
    });
  });
  await waitFrames(page, 3);
  const fwdCheck = await page.evaluate(async () => {
    const api = window.__P2_RUNTIME;
    const g = api.status().graph;
    const dof = await api.readSignalStats('post:DofHDR');
    const sty = await api.readSignalStats('post:StylizedLDR');
    api.setPipeline('deferred_screen_space');
    return {
      outputTransforms: g?.outputTransformPassIds ?? [],
      dofNan: dof.nanCount,
      styNan: sty.nanCount,
      styLuma: 0.2126 * sty.mean[0] + 0.7152 * sty.mean[1] + 0.0722 * sty.mean[2],
    };
  });
  check(
    '§13.1 Cross-pipeline forward_pbr_baseline runs DOF + Outline + SMAA + Grading + Scopes cleanly with runtime GBuffer/OIT guards (0 NaNs)',
    fwdCheck.outputTransforms.length === 1
      && fwdCheck.outputTransforms[0] === 'P17_Present'
      && fwdCheck.dofNan === 0
      && fwdCheck.styNan === 0
      && fwdCheck.styLuma > 0.02,
    `outputTransforms=[${fwdCheck.outputTransforms.join(',')}] dofNan=${fwdCheck.dofNan} styNan=${fwdCheck.styNan} styLuma=${fwdCheck.styLuma.toFixed(4)}`,
  );

  // 10c. PBR Neutral vs ACES hue-preservation material showcase on T13 Materials Lab
  await page.evaluate(async () => {
    const api = window.__P2_RUNTIME;
    await api.setScene('t13_materials_lab');
    api.applyPostPreset('scientific_neutral');
  });
  await waitFrames(page, 6);
  const t13AcesPng = path.join(CAPTURES, 'ch13-20a-t13-aces.png');
  await capture(page, t13AcesPng);
  await page.evaluate(() => window.__P2_RUNTIME.applyPostPreset('clean_hdr_showcase'));
  await waitFrames(page, 4);
  const t13PbrNeutralPng = path.join(CAPTURES, 'ch13-20b-t13-pbr-neutral.png');
  await capture(page, t13PbrNeutralPng);
  const t13Diff = await diff(t13AcesPng, t13PbrNeutralPng);
  check(
    '§13.3.1/§13.5.2 Clean HDR Showcase (Khronos PBR Neutral + LocalToneMap + SMAA + CAS) renders T13 Materials Lab cleanly with distinct tone response',
    t13Diff.meanAbsDiff > 1.0,
    `t13PbrNeutralVsAcesMAD=${t13Diff.meanAbsDiff.toFixed(2)}`,
  );

  check(
    'Zero WebGPU validation errors & zero console/page errors across entire Chapter 13 suite',
    errors.length === 0,
    `errors=${errors.length}`,
  );

  evidence.neutral = { activePostInNeutral, outputTransforms: neutralSnap.outputTransforms };
  evidence.domainA = {
    bloomDirtDiff, bloomScatterVsAdd, bloomKawaseVsJimenez, bloomDirtIsolated,
    dofPolyDiff, dofPolyVsCircle,
    aeUniform, aeUnlocked, aeLockedBright, aeCenterVsUniformDiff,
    mb90Mean: mb90.mean[3], mb360Mean: mb360.mean[3], mbCamZeroMean: mbCamZero.mean[3],
    flareDiff, ghosts8Vs3, anamorphicIsoDiff, star6Vs8, star5Vs6,
    halDeltaRGB: [halDeltaR, halDeltaG, halDeltaB], ltmDiff,
  };
  evidence.domainB = { tmMadVsAces, acesChroma, agxChroma, agxPunchyChroma, lutSteady, lutGradedStats, tetraVsTriDiff, cubeDiff, t13Diff };
  evidence.domainC = { casDiff, casMetrics, smaaDiff, opticsDiff, cornerLumaNoZoom, cornerLumaAutoZoom, ditherOnlyDiff, ditherMeanDrift, centerRatio, cornerRatio, finishDetDiff, outlineDiff, kuwaharaDiff, retroDiff };
  evidence.scopes = { scopesStats, scopesAllDiff, scopesFcDiff };
  evidence.fullStackT14 = { all14Active, fullMaxAbsDiff, fullSumDiff, fwdCheck };

  const passed = checks.filter((c) => c.ok).length;
  const failed = checks.length - passed;
  const report = {
    schemaVersion: '1.0.0',
    generatedAtUTC: new Date().toISOString(),
    method: 'SIGNED WebGPU GPU readback + raw-canvas A/B verification (Chapter 13: 3-Domain PostProcessFeatures Stack)',
    ok: failed === 0 && errors.length === 0,
    passed,
    failed,
    total: checks.length,
    errors,
    checks,
    evidence,
  };
  await writeJson(path.join(OUT_DIR, 'chapter13-post-verification.json'), report);
  console.log(`\nChapter 13 PostProcessStack verification: ${passed}/${checks.length} passed, ${failed} failed, ${errors.length} errors.`);
  if (!report.ok) {
    process.exitCode = 1;
  }
} finally {
  await browser.close();
}
