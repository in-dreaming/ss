import { mkdir } from 'node:fs/promises';
import path from 'node:path';
import sharp from 'sharp';
import { ROOT, writeJson } from '../cook/util.mjs';
import { openRuntime, captureCanvas, diff } from './feature-probe.mjs';

/**
 * Chapter 12 Full Real-GPU Verification Harness (`docs/todo_features2.md` §12.1 – §12.4).
 *
 * Verifies on real Chrome/WebGPU with signed linear HDR Float32 readbacks,
 * raw-canvas per-pixel A/B diffs, zero-cost RenderGraph pruning, and visual captures:
 *   - §12.1 Tangent-plane Newton's method refraction (`P14f_TransmissionWater`) +
 *           Real-time light-space dispersive caustics (`P14g_Caustics`): calm-water
 *           energy conservation (mean ≈ 1.0), wave converging filaments, RGB IOR
 *           chromatic dispersion, and zero-cost pruning when disabled.
 *   - §12.2 Hillaire (EGSR 2020) 4-LUT Compute physical atmosphere (`Transmittance 256×64`,
 *           `MultiScatter 32×32`, `SkyView 192×108`, `AerialPerspective 32³`) +
 *           Dynamic Sky IBL + live TOD sweep (Noon / Sunset / Blue Hour) + Aerial A/B
 *           + zero-cost pruning when disabled.
 *   - §12.3 Screen-Space Weather (`P03b_Wetness`): porous wet linear albedo darkening,
 *           roughness drop, horizontal puddles, top-down rain-occlusion shelter masking,
 *           animated concentric raindrop ripples, zero-cost pruning, and real
 *           `bistro_web` Rainy-Night showcase preset (`Weather + SSSR + AVBOIT rain +
 *           Froxel fog + Blue-Hour TOD`).
 *   - §12.4 Heterogeneous volumetric self-shadowing inside `P11a_Froxel` (`t12_volumetric_lab`)
 *           and reflection-path fog integration along `refl:HitBuffer.b` in `P09_SpecularResolve`
 *           (`t05_lighting_lab` mirror floor).
 *
 * Usage: `pnpm verify:chapter12`
 */

const OUT_DIR = path.join(ROOT, 'reports', 'v2');
const CAPTURES_DIR = path.join(OUT_DIR, 'captures');
const OUT_FILE = 'reports/v2/chapter12-verification.json';

const checks = [];
const check = (name, ok, detail = '') => {
  const pass = ok === true;
  checks.push({ name, ok: pass, detail });
  console.log(`${pass ? 'PASS' : 'FAIL'} | ${name}${detail ? ` — ${detail}` : ''}`);
};

const r4 = (v) => Number((Number.isFinite(v) ? v : 0).toFixed(4));
const r6 = (v) => Number((Number.isFinite(v) ? v : 0).toFixed(6));

function diffFloat32(a, b) {
  const n = Math.min(a.length, b.length);
  let maxAbs = 0;
  let sumAbs = 0;
  let sumSq = 0;
  let nonFinite = 0;
  let meanA = 0;
  let meanB = 0;
  let count = 0;
  for (let i = 0; i < n; i += 4) {
    for (let c = 0; c < 3; c += 1) {
      const va = a[i + c];
      const vb = b[i + c];
      if (!Number.isFinite(va) || !Number.isFinite(vb)) {
        nonFinite += 1;
        continue;
      }
      const d = Math.abs(va - vb);
      if (d > maxAbs) maxAbs = d;
      sumAbs += d;
      sumSq += d * d;
      meanA += va;
      meanB += vb;
      count += 1;
    }
  }
  const denom = Math.max(1, count);
  return {
    maxAbsDiff: r6(maxAbs),
    meanAbsDiff: r6(sumAbs / denom),
    rmse: r6(Math.sqrt(sumSq / denom)),
    meanA: r6(meanA / denom),
    meanB: r6(meanB / denom),
    signedMeanDelta: r6((meanB - meanA) / denom),
    nonFinite,
  };
}

function projectWorldToCausticsUv(wp, lightVP) {
  const [x, y, z] = wp;
  const cx = lightVP[0] * x + lightVP[4] * y + lightVP[8] * z + lightVP[12];
  const cy = lightVP[1] * x + lightVP[5] * y + lightVP[9] * z + lightVP[13];
  const cw = lightVP[3] * x + lightVP[7] * y + lightVP[11] * z + lightVP[15];
  const invW = Math.abs(cw) > 1e-6 ? 1 / cw : 1;
  return [(cx * invW) * 0.5 + 0.5, 0.5 - (cy * invW) * 0.5];
}

function analyzeCausticsFloat32(data, width, height, uvBox = null) {
  const lumas = [];
  let sumR = 0;
  let sumG = 0;
  let sumB = 0;
  let sumDispRB = 0;
  let covered = 0;
  let nonFinite = 0;
  const x0 = uvBox ? Math.max(0, Math.floor(uvBox.uMin * width)) : 0;
  const x1 = uvBox ? Math.min(width, Math.ceil(uvBox.uMax * width)) : width;
  const y0 = uvBox ? Math.max(0, Math.floor(uvBox.vMin * height)) : 0;
  const y1 = uvBox ? Math.min(height, Math.ceil(uvBox.vMax * height)) : height;
  for (let py = y0; py < y1; py += 1) {
    for (let px = x0; px < x1; px += 1) {
      const i = (py * width + px) * 4;
      const r = data[i];
      const g = data[i + 1];
      const b = data[i + 2];
      const a = data[i + 3];
      if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b) || !Number.isFinite(a)) {
        nonFinite += 1;
        continue;
      }
      if (a > 0.01) {
        covered += 1;
        sumR += r;
        sumG += g;
        sumB += b;
        sumDispRB += Math.abs(r - b);
        lumas.push(0.2126 * r + 0.7152 * g + 0.0722 * b);
      }
    }
  }
  lumas.sort((x, y) => x - y);
  const n = Math.max(1, covered);
  const meanR = sumR / n;
  const meanG = sumG / n;
  const meanB = sumB / n;
  const meanLuma = 0.2126 * meanR + 0.7152 * meanG + 0.0722 * meanB;
  const p10 = lumas.length > 0 ? lumas[Math.floor(lumas.length * 0.1)] : 0;
  const p50 = lumas.length > 0 ? lumas[Math.floor(lumas.length * 0.5)] : 0;
  const p95 = lumas.length > 0 ? lumas[Math.floor(lumas.length * 0.95)] : 0;
  const p99 = lumas.length > 0 ? lumas[Math.floor(lumas.length * 0.99)] : 0;
  const maxLuma = lumas.length > 0 ? lumas[lumas.length - 1] : 0;
  return {
    coveredPixels: covered,
    coveredFraction: r6(covered / Math.max(1, (x1 - x0) * (y1 - y0))),
    meanRgb: [r4(meanR), r4(meanG), r4(meanB)],
    meanLuma: r4(meanLuma),
    p10: r4(p10),
    p50: r4(p50),
    p95: r4(p95),
    p99: r4(p99),
    maxLuma: r4(maxLuma),
    meanAbsRB: r6(sumDispRB / n),
    nonFinite,
  };
}

function analyzeWeatherMaskFloat32(data, width, height) {
  let wetSum = 0;
  let puddleSum = 0;
  let exposedSum = 0;
  let rippleSum = 0;
  let rippleMax = 0;
  let exposedCount = 0;
  let shelteredCount = 0;
  let puddleCount = 0;
  let total = width * height;
  for (let i = 0; i < total * 4; i += 4) {
    const wet = data[i];
    const pud = data[i + 1];
    const exp = data[i + 2];
    const rip = data[i + 3];
    wetSum += wet;
    puddleSum += pud;
    exposedSum += exp;
    rippleSum += rip;
    if (rip > rippleMax) rippleMax = rip;
    if (exp > 0.75) exposedCount += 1;
    if (exp < 0.08 && wet < 0.08) shelteredCount += 1;
    if (pud > 0.25) puddleCount += 1;
  }
  return {
    wetMean: r4(wetSum / total),
    puddleMean: r4(puddleSum / total),
    exposedMean: r4(exposedSum / total),
    rippleMean: r6(rippleSum / total),
    rippleMax: r4(rippleMax),
    exposedFraction: r4(exposedCount / total),
    shelteredFraction: r4(shelteredCount / total),
    puddleFraction: r4(puddleCount / total),
  };
}

async function roiMeanPng(filePath, x0f, y0f, x1f, y1f) {
  const img = await sharp(filePath).raw().toBuffer({ resolveWithObject: true });
  const W = img.info.width;
  const H = img.info.height;
  const C = img.info.channels;
  let r = 0; let g = 0; let b = 0; let n = 0;
  for (let y = Math.floor(H * y0f); y < Math.floor(H * y1f); y += 1) {
    for (let x = Math.floor(W * x0f); x < Math.floor(W * x1f); x += 1) {
      const i = (y * W + x) * C;
      r += img.data[i];
      g += img.data[i + 1];
      b += img.data[i + 2];
      n += 1;
    }
  }
  const d = Math.max(1, n * 255);
  return [r4(r / d), r4(g / d), r4(b / d)];
}

async function stepFrames(page, n = 4) {
  await page.evaluate(async (count) => {
    const rt = window.__P2_RUNTIME;
    rt.setPaused(true);
    for (let i = 0; i < count; i += 1) {
      const before = rt.status().frameIndex;
      rt.stepFrame();
      const deadline = performance.now() + 20000;
      while (rt.status().frameIndex <= before && performance.now() < deadline) {
        await new Promise((r) => setTimeout(r, 25));
      }
    }
  }, n);
}

async function readSignalF32(page, signal) {
  const res = await page.evaluate(async (sig) => {
    const rt = window.__P2_RUNTIME;
    return rt.captureLinearHDR(sig);
  }, signal);
  return {
    width: res.width,
    height: res.height,
    data: new Float32Array(res.floats),
  };
}

async function setCfg(page, patchFn) {
  await page.evaluate((fnSrc) => {
    const rt = window.__P2_RUNTIME;
    const cfg = structuredClone(rt.getConfig());
    const fn = eval(`(${fnSrc})`);
    fn(cfg);
    rt.setConfig(cfg);
  }, patchFn.toString());
}

async function getActivePasses(page) {
  return page.evaluate(() => window.__P2_RUNTIME.status().graph?.passes.map((p) => p.id) ?? []);
}

async function main() {
  await mkdir(CAPTURES_DIR, { recursive: true });
  const { browser, page, errors } = await openRuntime();
  const report = {
    schemaVersion: 4,
    capturedAtUTC: new Date().toISOString(),
    section12_1: {},
    section12_2: {},
    section12_3: {},
    section12_4: {},
    checks: [],
    errors: [],
  };

  try {
    // Wait until runtime is ready
    await page.waitForFunction(() => window.__P2_RUNTIME?.status().phase === 'ready', { timeout: 60000 });
    await page.evaluate(() => {
      const rt = window.__P2_RUNTIME;
      rt.setPaused(true);
      rt.setDeterministicCapture(true, { seedFrame: 24 });
    });

    // =========================================================================
    // §12.1 — Tangent-Plane Newton Refraction & Light-Space Dispersive Caustics
    // =========================================================================
    console.log('\n=== §12.1 Newton Refraction & Light-Space Dispersive Caustics ===');
    await page.evaluate(async () => {
      const rt = window.__P2_RUNTIME;
      await rt.setScene('t13_materials_lab');
      rt.setCamera({
        position: [-0.7, 2.35, 1.35],
        target: [-0.55, 0.72, -4.0],
        fovDegrees: 54,
        near: 0.05,
        far: 200,
      });
    });

    // 1. Verify P14g_Caustics zero-cost pruning when caustics=false
    await setCfg(page, (c) => {
      c.fog.mode = 'off';
      c.materials.transmission = true;
      c.materials.water = true;
      c.materials.newtonRefraction = false;
      c.materials.caustics = false;
    });
    await stepFrames(page, 4);
    const passesCaustOff = await getActivePasses(page);
    const caustOffStats = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('mat:CausticsMap'));
    check(
      '12.1_caustics_zero_cost_pruning',
      !passesCaustOff.includes('P14g_Caustics') && caustOffStats.max[0] === 0 && caustOffStats.max[3] === 0,
      `pruned=${!passesCaustOff.includes('P14g_Caustics')}, caustMapMax=${r4(caustOffStats.max[0])}`,
    );

    // 2. A/B Newton refraction OFF vs ON on mat:RefractionHDR + raw canvas
    const capRefractLegacy = path.join(CAPTURES_DIR, 'ch12-1-refraction-legacy.png');
    await captureCanvas(page, capRefractLegacy);
    const hdrRefractLegacy = await readSignalF32(page, 'mat:RefractionHDR');

    await setCfg(page, (c) => {
      c.materials.newtonRefraction = true;
    });
    await stepFrames(page, 4);
    const capRefractNewton = path.join(CAPTURES_DIR, 'ch12-1-refraction-newton.png');
    await captureCanvas(page, capRefractNewton);
    const hdrRefractNewton = await readSignalF32(page, 'mat:RefractionHDR');
    const refractHdrDiff = diffFloat32(hdrRefractLegacy.data, hdrRefractNewton.data);
    const refractCanvasDiff = await diff(capRefractLegacy, capRefractNewton);
    report.section12_1.newtonRefractionAB = { hdrDiff: refractHdrDiff, canvasDiff: refractCanvasDiff };
    check(
      '12.1_newton_refraction_glass_water_ab',
      refractHdrDiff.nonFinite === 0 && refractHdrDiff.maxAbsDiff > 0.05 && refractCanvasDiff.changedFraction > 0.01,
      `hdrMaxDiff=${refractHdrDiff.maxAbsDiff}, hdrMeanAbs=${refractHdrDiff.meanAbsDiff}, canvasChanged=${r4(refractCanvasDiff.changedFraction)}`,
    );

    // 3. Calm flat water caustic energy conservation (mean ≈ 1.0 over water pool ROI)
    await setCfg(page, (c) => {
      c.materials.caustics = true;
      c.materials.causticsDispersion = 0.0;
      c.materials.causticsIntensity = 1.0;
    });
    await page.evaluate(() => window.__P2_RUNTIME.setCausticsWaveScaleOverride(0));
    await stepFrames(page, 4);
    const passesCaustOn = await getActivePasses(page);
    const calmStatsMeta = await page.evaluate(() => window.__P2_RUNTIME.readCausticsStats());
    const calmCaustF32 = await readSignalF32(page, 'mat:CausticsMap');
    // Compute exact light-space UV bounding box of the 3m x 3m water pool seabed ([0.4..3.2, -0.34, -5.4..-2.6])
    const poolCorners = [
      [0.5, -0.1, -5.3],
      [3.1, -0.6, -5.3],
      [0.5, -0.1, -2.7],
      [3.1, -0.6, -2.7],
    ].map((pt) => projectWorldToCausticsUv(pt, calmStatsMeta.lightVP));
    const poolUvBox = {
      uMin: Math.min(...poolCorners.map((p) => p[0])),
      uMax: Math.max(...poolCorners.map((p) => p[0])),
      vMin: Math.min(...poolCorners.map((p) => p[1])),
      vMax: Math.max(...poolCorners.map((p) => p[1])),
    };
    const calmWaterAnalysis = analyzeCausticsFloat32(calmCaustF32.data, calmCaustF32.width, calmCaustF32.height, poolUvBox);
    const calmGlobalAnalysis = analyzeCausticsFloat32(calmCaustF32.data, calmCaustF32.width, calmCaustF32.height);
    report.section12_1.calmWaterEnergy = { waterPool: calmWaterAnalysis, fullMap: calmGlobalAnalysis, poolUvBox };
    check(
      '12.1_caustics_calm_energy_conservation',
      passesCaustOn.includes('P14g_Caustics')
        && calmWaterAnalysis.nonFinite === 0
        && calmWaterAnalysis.coveredPixels > 1000
        && calmWaterAnalysis.meanLuma >= 0.80
        && calmWaterAnalysis.meanLuma <= 1.18,
      `waterCovered=${calmWaterAnalysis.coveredPixels}, waterMean=${calmWaterAnalysis.meanLuma}, waterP50=${calmWaterAnalysis.p50}, waterP95=${calmWaterAnalysis.p95}`,
    );

    // 4. Active waves + glass sphere caustics filaments + RGB chromatic dispersion + DirectDiffuse/canvas A/B
    await page.evaluate(() => window.__P2_RUNTIME.setCausticsWaveScaleOverride(null));
    await setCfg(page, (c) => {
      c.materials.caustics = false;
    });
    await stepFrames(page, 4);
    const capCaustOff = path.join(CAPTURES_DIR, 'ch12-1-caustics-off.png');
    await captureCanvas(page, capCaustOff);
    const hdrDirectCaustOff = await readSignalF32(page, 'DirectDiffuseIrradiance');

    await setCfg(page, (c) => {
      c.materials.caustics = true;
      c.materials.causticsDispersion = 0.035;
      c.materials.causticsIntensity = 1.25;
    });
    await stepFrames(page, 4);
    const capCaustOn = path.join(CAPTURES_DIR, 'ch12-1-caustics-on.png');
    await captureCanvas(page, capCaustOn);
    const hdrDirectCaustOn = await readSignalF32(page, 'DirectDiffuseIrradiance');
    const waveCaustF32 = await readSignalF32(page, 'mat:CausticsMap');
    const waveWaterAnalysis = analyzeCausticsFloat32(waveCaustF32.data, waveCaustF32.width, waveCaustF32.height, poolUvBox);
    const waveGlobalAnalysis = analyzeCausticsFloat32(waveCaustF32.data, waveCaustF32.width, waveCaustF32.height);
    const directCaustDiff = diffFloat32(hdrDirectCaustOff.data, hdrDirectCaustOn.data);
    const canvasCaustDiff = await diff(capCaustOff, capCaustOn);

    // Also capture a closeup framing the water pool seabed
    await page.evaluate(() => {
      window.__P2_RUNTIME.setCamera({
        position: [1.8, 2.25, -0.8],
        target: [1.8, 0.05, -4.1],
        fovDegrees: 48,
        near: 0.05,
        far: 200,
      });
    });
    await stepFrames(page, 4);
    const capCaustCloseup = path.join(CAPTURES_DIR, 'ch12-1-caustics-closeup.png');
    await captureCanvas(page, capCaustCloseup);

    report.section12_1.waveCausticsAndDispersion = {
      waterPool: waveWaterAnalysis,
      fullMap: waveGlobalAnalysis,
      directDiff: directCaustDiff,
      canvasDiff: canvasCaustDiff,
      stats: await page.evaluate(() => window.__P2_RUNTIME.readCausticsStats()),
    };
    check(
      '12.1_caustics_wave_filaments_and_rgb_dispersion',
      waveWaterAnalysis.nonFinite === 0
        && waveWaterAnalysis.p99 > 1.45
        && waveWaterAnalysis.p10 < 0.78
        && waveGlobalAnalysis.meanAbsRB > 0.025
        && directCaustDiff.maxAbsDiff > 0.08
        && canvasCaustDiff.changedFraction > 0.01,
      `waterMean=${waveWaterAnalysis.meanLuma}, waterP10=${waveWaterAnalysis.p10}, waterP99=${waveWaterAnalysis.p99}, waterMax=${waveWaterAnalysis.maxLuma}, dispRB=${waveGlobalAnalysis.meanAbsRB}, directMaxDiff=${directCaustDiff.maxAbsDiff}, canvasChanged=${r4(canvasCaustDiff.changedFraction)}`,
    );

    // =========================================================================
    // §12.2 — Hillaire 2020 Real-Time Physical Atmosphere, Aerial Perspective & TOD
    // =========================================================================
    console.log('\n=== §12.2 Hillaire 2020 Physical Atmosphere & Dynamic TOD ===');
    await page.evaluate(async () => {
      const rt = window.__P2_RUNTIME;
      await rt.setScene('t05_lighting_lab');
      // Open vista looking over the 30m CSM corridor + horizon sky
      rt.setCamera({
        position: [2.2, 2.4, 7.5],
        target: [3.2, 3.6, -24.0],
        fovDegrees: 58,
        near: 0.05,
        far: 300,
      });
    });

    await setCfg(page, (c) => {
      c.inputMode = 'presentation';
      c.comparisonMode = 'expanded_inputs';
      c.materials.caustics = false;
      c.fog.mode = 'off';
      c.atmosphere.enabled = false;
      c.weather.enabled = false;
    });
    await stepFrames(page, 3);
    const passesAtmosOff = await getActivePasses(page);
    check(
      '12.2_atmosphere_zero_cost_pruning',
      !passesAtmosOff.includes('P00d_Atmosphere') && !passesAtmosOff.includes('P11_Medium'),
      `P00d_pruned=${!passesAtmosOff.includes('P00d_Atmosphere')}, P11_pruned=${!passesAtmosOff.includes('P11_Medium')}`,
    );

    // Noon (55 deg): first run with dynamicSkyIbl=false, then enable dynamicSkyIbl=true
    // at the EXACT SAME sun angle to prove independent IBL dirty-cache invalidation (§12.2).
    await setCfg(page, (c) => {
      c.atmosphere.enabled = true;
      c.atmosphere.sunElevationDeg = 55;
      c.atmosphere.sunAzimuthDeg = 225;
      c.atmosphere.aerialPerspective = true;
      c.atmosphere.dynamicSkyIbl = false;
    });
    await stepFrames(page, 3);
    const statsNoonNoIbl = await page.evaluate(() => window.__P2_RUNTIME.readAtmosphereStats());

    await setCfg(page, (c) => {
      c.atmosphere.dynamicSkyIbl = true;
    });
    await stepFrames(page, 4);
    const passesAtmosOn = await getActivePasses(page);
    const statsNoon = await page.evaluate(() => window.__P2_RUNTIME.readAtmosphereStats());
    const capNoon = path.join(CAPTURES_DIR, 'ch12-2-tod-noon.png');
    await captureCanvas(page, capNoon);
    const noonSkyRoi = await roiMeanPng(capNoon, 0.2, 0.05, 0.8, 0.28);

    // Step extra steady frames -> verify static & IBL LUT dirty caching (dispatch counts stay constant!)
    await stepFrames(page, 3);
    const statsNoonSteady = await page.evaluate(() => window.__P2_RUNTIME.readAtmosphereStats());
    check(
      '12.2_atmosphere_four_luts_and_ibl_populated',
      passesAtmosOn.includes('P00d_Atmosphere')
        && statsNoon.nanCount === 0
        && statsNoon.transmittanceMean[0] > 0.1 && statsNoon.transmittanceMean[0] < 1.0
        && statsNoon.multiScatterMean[2] > 0.005
        && statsNoon.skyZenithRgb[2] > statsNoon.skyZenithRgb[0]
        && statsNoon.aerialFarScatterRgb[2] > 0.001
        && statsNoon.aerialFarTransmittance < 0.999
        && statsNoonNoIbl.iblLutDispatchCount === 0
        && statsNoon.iblLutDispatchCount === 1
        && statsNoonSteady.iblLutDispatchCount === 1
        && statsNoon.skyIblDiffuseRgb[2] > 0.01
        && statsNoon.skyIblSpecularRgb[2] > 0.01
        && statsNoonSteady.staticLutDispatchCount === statsNoon.staticLutDispatchCount,
      `T=[${statsNoon.transmittanceMean.map(r4).join(',')}], MS=[${statsNoon.multiScatterMean.map(r4).join(',')}], zenith=[${statsNoon.skyZenithRgb.map(r4).join(',')}], aerialT=${r4(statsNoon.aerialFarTransmittance)}, staticDispatches=${statsNoonSteady.staticLutDispatchCount}, iblDispatches=${statsNoonNoIbl.iblLutDispatchCount}->${statsNoon.iblLutDispatchCount}->${statsNoonSteady.iblLutDispatchCount}`,
    );

    // Sunset (2 deg)
    await setCfg(page, (c) => {
      c.atmosphere.sunElevationDeg = 2.0;
      c.atmosphere.sunAzimuthDeg = 265;
    });
    await stepFrames(page, 4);
    const statsSunset = await page.evaluate(() => window.__P2_RUNTIME.readAtmosphereStats());
    const capSunset = path.join(CAPTURES_DIR, 'ch12-2-tod-sunset.png');
    await captureCanvas(page, capSunset);

    // Blue Hour (-4 deg)
    await setCfg(page, (c) => {
      c.atmosphere.sunElevationDeg = -4.0;
      c.atmosphere.sunAzimuthDeg = 265;
    });
    await stepFrames(page, 4);
    const statsBlueHour = await page.evaluate(() => window.__P2_RUNTIME.readAtmosphereStats());
    const capBlueHour = path.join(CAPTURES_DIR, 'ch12-2-tod-bluehour.png');
    await captureCanvas(page, capBlueHour);

    const noonVsSunsetDiff = await diff(capNoon, capSunset);
    const sunsetVsBlueDiff = await diff(capSunset, capBlueHour);
    const noonHorizRB = statsNoon.skyHorizonRgb[0] / Math.max(statsNoon.skyHorizonRgb[2], 1e-4);
    const sunsetHorizRB = statsSunset.skyHorizonRgb[0] / Math.max(statsSunset.skyHorizonRgb[2], 1e-4);
    report.section12_2.todSweep = {
      noon: statsNoon,
      sunset: statsSunset,
      blueHour: statsBlueHour,
      noonSkyRoi,
      noonVsSunsetDiff,
      sunsetVsBlueDiff,
      noonHorizRB: r4(noonHorizRB),
      sunsetHorizRB: r4(sunsetHorizRB),
    };
    check(
      '12.2_tod_noon_sunset_bluehour_chromatic_shift',
      sunsetHorizRB > noonHorizRB * 1.4
        && statsBlueHour.skyZenithRgb[2] > statsBlueHour.skyZenithRgb[0]
        && statsNoon.sunIntensity > statsSunset.sunIntensity
        && statsSunset.sunIntensity > statsBlueHour.sunIntensity
        && noonVsSunsetDiff.changedFraction > 0.35
        && sunsetVsBlueDiff.changedFraction > 0.35,
      `noonHorizRB=${r4(noonHorizRB)}, sunsetHorizRB=${r4(sunsetHorizRB)}, blueZenith=[${statsBlueHour.skyZenithRgb.map(r4).join(',')}], sunInt=${r4(statsNoon.sunIntensity)}->${r4(statsSunset.sunIntensity)}->${r4(statsBlueHour.sunIntensity)}`,
    );

    // Aerial Perspective 3D LUT A/B with local fog OFF (proves P11_Medium + 32^3 Aerial LUT!)
    await setCfg(page, (c) => {
      c.fog.mode = 'off';
      c.atmosphere.sunElevationDeg = 6.0;
      c.atmosphere.sunAzimuthDeg = 250;
      c.atmosphere.mieScale = 2.0;
      c.atmosphere.aerialPerspective = false;
    });
    await stepFrames(page, 4);
    const passesApOff = await getActivePasses(page);
    const hdrApOff = await readSignalF32(page, 'FinalHDR');
    await setCfg(page, (c) => {
      c.atmosphere.aerialPerspective = true;
    });
    await stepFrames(page, 4);
    const passesApOn = await getActivePasses(page);
    const hdrApOn = await readSignalF32(page, 'FinalHDR');
    const apDiff = diffFloat32(hdrApOff.data, hdrApOn.data);
    report.section12_2.aerialPerspectiveAB = {
      p11PrunedWhenOff: !passesApOff.includes('P11_Medium'),
      p11ActiveWhenOn: passesApOn.includes('P11_Medium'),
      hdrDiff: apDiff,
    };
    check(
      '12.2_aerial_perspective_3d_lut_ab',
      !passesApOff.includes('P11_Medium')
        && passesApOn.includes('P11_Medium')
        && apDiff.nonFinite === 0
        && apDiff.maxAbsDiff > 0.015,
      `P11_off=${passesApOff.includes('P11_Medium')}, P11_on=${passesApOn.includes('P11_Medium')}, maxAbsDiff=${apDiff.maxAbsDiff}, signedDelta=${apDiff.signedMeanDelta}`,
    );

    // Verify Split-Screen Compare against `three_independent_baseline` reads fresh `FinalHDR`
    // (NOT stale `post:PostHDR` from `deferred_screen_space` with bloom=true + atmosphere=true!)
    await setCfg(page, (c) => {
      c.post.bloom = true;
      c.atmosphere.enabled = true;
      c.atmosphere.sunElevationDeg = 25;
      c.atmosphere.dynamicSkyIbl = true;
    });
    await stepFrames(page, 3);
    const capSplitDef = path.join(CAPTURES_DIR, 'ch12-2-split-def.png');
    await captureCanvas(page, capSplitDef);
    await page.evaluate(async () => {
      const rt = window.__P2_RUNTIME;
      await rt.setSplitScreen({
        enabled: true,
        rightMode: 'pipeline',
        rightPipelineId: 'three_independent_baseline',
        splitPosition: 0.5,
      });
    });
    await stepFrames(page, 2);
    const capSplitWipe = path.join(CAPTURES_DIR, 'ch12-2-split-wipe.png');
    await captureCanvas(page, capSplitWipe);
    await page.evaluate(async () => {
      const rt = window.__P2_RUNTIME;
      await rt.setSplitScreen({ enabled: false });
      rt.setPipeline('three_independent_baseline');
    });
    await stepFrames(page, 3);
    const capSplitIndep = path.join(CAPTURES_DIR, 'ch12-2-split-indep.png');
    await captureCanvas(page, capSplitIndep);
    await page.evaluate(() => {
      window.__P2_RUNTIME.setPipeline('deferred_screen_space');
    });
    await setCfg(page, (c) => {
      c.post.bloom = false;
    });
    await stepFrames(page, 2);
    const splitRightVsDef = await roiMeanPng(capSplitWipe, 0.55, 0.1, 0.95, 0.9);
    const defRightRoi = await roiMeanPng(capSplitDef, 0.55, 0.1, 0.95, 0.9);
    const indepRightRoi = await roiMeanPng(capSplitIndep, 0.55, 0.1, 0.95, 0.9);
    const errToIndep = Math.abs(splitRightVsDef[0] - indepRightRoi[0])
      + Math.abs(splitRightVsDef[1] - indepRightRoi[1])
      + Math.abs(splitRightVsDef[2] - indepRightRoi[2]);
    const errToDef = Math.abs(splitRightVsDef[0] - defRightRoi[0])
      + Math.abs(splitRightVsDef[1] - defRightRoi[1])
      + Math.abs(splitRightVsDef[2] - defRightRoi[2]);
    report.section12_2.splitCompareIndependent = {
      splitRightRgb: splitRightVsDef,
      indepRightRgb: indepRightRoi,
      defRightRgb: defRightRoi,
      errToIndep: r4(errToIndep),
      errToDef: r4(errToDef),
    };
    check(
      '12.2_split_compare_independent_baseline_fresh_finalhdr',
      errToIndep < 0.03 && errToDef > 0.06 && errToIndep < errToDef * 0.25,
      `errToIndep=${r4(errToIndep)}, errToDef=${r4(errToDef)}, splitRight=[${splitRightVsDef.join(',')}], indep=[${indepRightRoi.join(',')}], def=[${defRightRoi.join(',')}]`,
    );

    // Verify Dynamic Sky IBL specular (`envReflTexNode`) & diffuse (`envTexNode`) remain
    // distinct unmerged GPU bindings in P10_OpaqueCompose even when P10 compiled with dynamicSkyIbl=false!
    await setCfg(page, (c) => {
      c.fog.mode = 'off';
      c.reflection.enabled = false;
      c.reflection.fallback = 'none';
      c.transport.missPolicy = 'zero_with_confidence';
      c.lighting.environmentDiffuse = false;
      c.lighting.environmentSpecular = false;
      c.atmosphere.enabled = true;
      c.atmosphere.sunElevationDeg = 2.0;
      c.atmosphere.sunAzimuthDeg = 265;
      c.atmosphere.aerialPerspective = false;
      c.atmosphere.dynamicSkyIbl = false;
    });
    await stepFrames(page, 3);
    const clearIblOff = await readSignalF32(page, 'ClearOpaqueHDR');
    await setCfg(page, (c) => {
      c.atmosphere.dynamicSkyIbl = true;
    });
    await stepFrames(page, 3);
    const clearIblOn = await readSignalF32(page, 'ClearOpaqueHDR');
    const statsDynIbl = await page.evaluate(() => window.__P2_RUNTIME.readAtmosphereStats());
    const clearIblDiff = diffFloat32(clearIblOff.data, clearIblOn.data);
    // Restore reflection & missPolicy for downstream §12.3/§12.4 tests
    await setCfg(page, (c) => {
      c.reflection.enabled = true;
      c.transport.missPolicy = 'environment_fallback';
    });
    report.section12_2.dynamicSkyIblP10AB = {
      clearIblDiff,
      skyIblDiffuseRgb: statsDynIbl.skyIblDiffuseRgb,
      skyIblSpecularRgb: statsDynIbl.skyIblSpecularRgb,
    };
    check(
      '12.2_dynamic_ibl_p10_compose_unmerged_ab',
      clearIblDiff.nonFinite === 0
        && clearIblDiff.maxAbsDiff > 0.08
        && clearIblDiff.signedMeanDelta > 0.005
        && statsDynIbl.skyIblSpecularRgb[0] > statsDynIbl.skyIblDiffuseRgb[0],
      `clearMaxDiff=${clearIblDiff.maxAbsDiff}, signedDelta=${clearIblDiff.signedMeanDelta}, specR=${r4(statsDynIbl.skyIblSpecularRgb[0])} > diffR=${r4(statsDynIbl.skyIblDiffuseRgb[0])}`,
    );

    // =========================================================================
    // §12.3 — Screen-Space Weather (P03b_Wetness): Wet Surfaces, Puddles, Shelter & Ripples
    // =========================================================================
    console.log('\n=== §12.3 Screen-Space Weather (P03b_Wetness) ===');
    // T05 Zone 4 has stepped suspended overhead blockers over a flat studio floor!
    await page.evaluate(() => {
      const rt = window.__P2_RUNTIME;
      rt.setCamera({
        position: [4.8, 2.35, 3.8],
        target: [4.8, 0.25, -4.5],
        fovDegrees: 54,
        near: 0.05,
        far: 200,
      });
    });
    await setCfg(page, (c) => {
      c.inputMode = 'strict_screen';
      c.comparisonMode = 'shared_representation';
      c.lighting.environmentDiffuse = false;
      c.lighting.environmentSpecular = false;
      c.transport.missPolicy = 'zero_with_confidence';
      c.reflection.fallback = 'none';
      c.atmosphere.enabled = false;
      c.fog.mode = 'off';
      c.weather.enabled = false;
    });
    await stepFrames(page, 4);
    const passesWeatherOff = await getActivePasses(page);
    const capWeatherDry = path.join(CAPTURES_DIR, 'ch12-3-weather-dry.png');
    await captureCanvas(page, capWeatherDry);
    const g0Dry = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('GBuffer#0'));
    const g1Dry = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('GBuffer#1'));
    check(
      '12.3_weather_zero_cost_pruning',
      !passesWeatherOff.includes('P03b_Wetness'),
      `P03b_Wetness_pruned=${!passesWeatherOff.includes('P03b_Wetness')}`,
    );

    // Enable weather WITH rain occlusion
    await setCfg(page, (c) => {
      c.weather.enabled = true;
      c.weather.wetness = 0.92;
      c.weather.puddleStrength = 0.85;
      c.weather.rippleIntensity = 0.85;
      c.weather.rainOcclusion = true;
    });
    await stepFrames(page, 4);
    const passesWeatherOn = await getActivePasses(page);
    const capWeatherWet = path.join(CAPTURES_DIR, 'ch12-3-weather-wet.png');
    await captureCanvas(page, capWeatherWet);
    const g0Wet = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('GBuffer#0'));
    const g1Wet = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('GBuffer#1'));
    const wetMaskOccF32 = await readSignalF32(page, 'weather:WetnessMask');
    const wetOccAnalysis = analyzeWeatherMaskFloat32(wetMaskOccF32.data, wetMaskOccF32.width, wetMaskOccF32.height);
    const dryVsWetCanvasDiff = await diff(capWeatherDry, capWeatherWet);
    report.section12_3.dryVsWetAB = {
      g0MeanDry: g0Dry.mean.map(r4),
      g0MeanWet: g0Wet.mean.map(r4),
      g1RoughDry: r4(g1Dry.mean[2]),
      g1RoughWet: r4(g1Wet.mean[2]),
      wetMaskOcc: wetOccAnalysis,
      canvasDiff: dryVsWetCanvasDiff,
    };
    check(
      '12.3_wetness_albedo_darkening_roughness_drop_ab',
      passesWeatherOn.includes('P03b_Wetness')
        && g0Wet.mean[0] < g0Dry.mean[0] - 0.01
        && g1Wet.mean[2] < g1Dry.mean[2] - 0.05
        && wetOccAnalysis.puddleFraction > 0.02
        && dryVsWetCanvasDiff.changedFraction > 0.05,
      `albedoR=${r4(g0Dry.mean[0])}->${r4(g0Wet.mean[0])}, rough=${r4(g1Dry.mean[2])}->${r4(g1Wet.mean[2])}, puddleFrac=${wetOccAnalysis.puddleFraction}, canvasChanged=${r4(dryVsWetCanvasDiff.changedFraction)}`,
    );

    // Rain-Occlusion Shelter Mask A/B: turning rainOcclusion OFF wets previously sheltered undersides
    await setCfg(page, (c) => {
      c.weather.rainOcclusion = false;
    });
    await stepFrames(page, 4);
    const wetMaskNoOccF32 = await readSignalF32(page, 'weather:WetnessMask');
    const wetNoOccAnalysis = analyzeWeatherMaskFloat32(wetMaskNoOccF32.data, wetMaskNoOccF32.width, wetMaskNoOccF32.height);
    report.section12_3.rainOcclusionAB = { withOcclusion: wetOccAnalysis, withoutOcclusion: wetNoOccAnalysis };
    check(
      '12.3_rain_occlusion_shelter_mask',
      wetOccAnalysis.wetMean < wetNoOccAnalysis.wetMean - 0.005
        && wetOccAnalysis.exposedFraction > 0.1
        && wetOccAnalysis.shelteredFraction > 0.05,
      `wetMean_occ=${wetOccAnalysis.wetMean} < wetMean_noOcc=${wetNoOccAnalysis.wetMean}, exposed=${wetOccAnalysis.exposedFraction}, sheltered=${wetOccAnalysis.shelteredFraction}`,
    );

    // Deterministic Raindrop Ripples Animation A/B across seedFrame 10 vs 45
    await setCfg(page, (c) => {
      c.weather.rainOcclusion = true;
    });
    await page.evaluate(() => window.__P2_RUNTIME.setDeterministicCapture(true, { seedFrame: 10 }));
    await stepFrames(page, 3);
    const rippleFrameA = await readSignalF32(page, 'weather:WetnessMask');
    await page.evaluate(() => window.__P2_RUNTIME.setDeterministicCapture(true, { seedFrame: 45 }));
    await stepFrames(page, 3);
    const rippleFrameB = await readSignalF32(page, 'weather:WetnessMask');
    let rippleAlphaMaxDiff = 0;
    for (let i = 3; i < rippleFrameA.data.length; i += 4) {
      const d = Math.abs(rippleFrameA.data[i] - rippleFrameB.data[i]);
      if (d > rippleAlphaMaxDiff) rippleAlphaMaxDiff = d;
    }
    report.section12_3.rippleAnimation = {
      rippleMax: wetOccAnalysis.rippleMax,
      rippleAlphaMaxDiff: r6(rippleAlphaMaxDiff),
    };
    check(
      '12.3_raindrop_ripples_temporal_animation',
      wetOccAnalysis.rippleMax > 0.05 && rippleAlphaMaxDiff > 0.05,
      `rippleMax=${wetOccAnalysis.rippleMax}, frame10vs45MaxDiff=${r4(rippleAlphaMaxDiff)}`,
    );

    // Real Outdoor Atrium Rainy-Night Showcase Preset on `sponza_intel_web`
    // (open-sky courtyard gets wet puddles + ripples + SSSR + AVBOIT rain + Froxel fog + Blue-Hour TOD,
    //  while surrounding colonnade arcades stay sheltered & dry via top-down RainDepthMap!)
    console.log('Loading sponza_intel_web for §12.3 Outdoor Rainy-Night showcase preset...');
    await page.evaluate(async () => {
      const rt = window.__P2_RUNTIME;
      await rt.setScene('sponza_intel_web');
      rt.applyRainyNightPreset();
      rt.setDeterministicCapture(true, { seedFrame: 36 });
      rt.setCamera({
        position: [-7.5, 2.2, 0.2],
        target: [3.5, 1.3, 0.0],
        fovDegrees: 56,
        near: 0.05,
        far: 200,
      });
    });
    await stepFrames(page, 6);
    const sponzaPasses = await getActivePasses(page);
    const sponzaWeatherStats = await page.evaluate(() => window.__P2_RUNTIME.readWeatherStats());
    const sponzaMaskF32 = await readSignalF32(page, 'weather:WetnessMask');
    const sponzaMaskAnalysis = analyzeWeatherMaskFloat32(sponzaMaskF32.data, sponzaMaskF32.width, sponzaMaskF32.height);
    const capSponzaRain = path.join(CAPTURES_DIR, 'ch12-3-sponza-rainy-night.png');
    await captureCanvas(page, capSponzaRain);
    report.section12_3.sponzaRainyNight = {
      activePassesCount: sponzaPasses.length,
      hasWeather: sponzaPasses.includes('P03b_Wetness'),
      hasAtmosphere: sponzaPasses.includes('P00d_Atmosphere'),
      hasSsr: sponzaPasses.includes('P08_Specular'),
      hasFroxel: sponzaPasses.includes('P11a_Froxel'),
      hasAvboit: sponzaPasses.includes('P14a_OITBoundsWarp') || sponzaPasses.includes('P14d_OITAccumulateResolve'),
      weatherStats: sponzaWeatherStats,
      wetnessMask: sponzaMaskAnalysis,
    };
    check(
      '12.3_rainy_night_showcase_preset',
      sponzaPasses.includes('P03b_Wetness')
        && sponzaPasses.includes('P00d_Atmosphere')
        && sponzaPasses.includes('P08_Specular')
        && sponzaPasses.includes('P11a_Froxel')
        && sponzaWeatherStats.rainMapCaptures >= 1
        && sponzaMaskAnalysis.wetMean > 0.04
        && sponzaMaskAnalysis.puddleFraction > 0.02
        && sponzaMaskAnalysis.shelteredFraction > 0.15,
      `passes=${sponzaPasses.length}, rainCaptures=${sponzaWeatherStats.rainMapCaptures}, wetMean=${sponzaMaskAnalysis.wetMean}, puddleFrac=${sponzaMaskAnalysis.puddleFraction}, shelteredFrac=${sponzaMaskAnalysis.shelteredFraction}`,
    );

    // Real Outdoor Parisian Street Rainy-Night Showcase on `bistro_exterior`
    console.log('Loading bistro_exterior for §12.3 Parisian Street Rainy-Night showcase...');
    await page.evaluate(async () => {
      const rt = window.__P2_RUNTIME;
      await rt.setScene('bistro_exterior');
      rt.applyRainyNightPreset();
      rt.setDeterministicCapture(true, { seedFrame: 36 });
    });
    await stepFrames(page, 6);
    const bistroExtPasses = await getActivePasses(page);
    const bistroExtWeatherStats = await page.evaluate(() => window.__P2_RUNTIME.readWeatherStats());
    const bistroExtMaskF32 = await readSignalF32(page, 'weather:WetnessMask');
    const bistroExtMaskAnalysis = analyzeWeatherMaskFloat32(
      bistroExtMaskF32.data,
      bistroExtMaskF32.width,
      bistroExtMaskF32.height,
    );
    const capBistroExtRain = path.join(CAPTURES_DIR, 'ch12-3-bistro-rainy-night.png');
    await captureCanvas(page, capBistroExtRain);
    report.section12_3.bistroExteriorRainyNight = {
      activePassesCount: bistroExtPasses.length,
      hasWeather: bistroExtPasses.includes('P03b_Wetness'),
      hasAtmosphere: bistroExtPasses.includes('P00d_Atmosphere'),
      hasSsr: bistroExtPasses.includes('P08_Specular'),
      hasFroxel: bistroExtPasses.includes('P11a_Froxel'),
      weatherStats: bistroExtWeatherStats,
      wetnessMask: bistroExtMaskAnalysis,
    };
    check(
      '12.3_bistro_exterior_rainy_night_showcase',
      bistroExtPasses.includes('P03b_Wetness')
        && bistroExtPasses.includes('P00d_Atmosphere')
        && bistroExtPasses.includes('P08_Specular')
        && bistroExtPasses.includes('P11a_Froxel')
        && bistroExtWeatherStats.rainMapCaptures >= 2
        && bistroExtMaskAnalysis.wetMean > 0.04
        && bistroExtMaskAnalysis.puddleFraction > 0.02
        && bistroExtMaskAnalysis.shelteredFraction > 0.05,
      `passes=${bistroExtPasses.length}, rainCaptures=${bistroExtWeatherStats.rainMapCaptures}, wetMean=${bistroExtMaskAnalysis.wetMean}, puddleFrac=${bistroExtMaskAnalysis.puddleFraction}, shelteredFrac=${bistroExtMaskAnalysis.shelteredFraction}`,
    );

    // =========================================================================
    // §12.4 — Advanced Volumetric Fog: Self-Shadowing & Reflection-Path Fog
    // =========================================================================
    console.log('\n=== §12.4 Volumetric Self-Shadowing & Reflection-Path Fog ===');
    // 1. Volumetric Self-Shadowing A/B on t12_volumetric_lab (dense heterogeneous local clouds!)
    await page.evaluate(async () => {
      const rt = window.__P2_RUNTIME;
      rt.setDeterministicCapture(true, { seedFrame: 24 });
      await rt.setScene('t12_volumetric_lab');
    });
    await setCfg(page, (c) => {
      c.inputMode = 'strict_screen';
      c.comparisonMode = 'shared_representation';
      c.lighting.environmentDiffuse = false;
      c.lighting.environmentSpecular = false;
      c.transport.missPolicy = 'zero_with_confidence';
      c.reflection.fallback = 'none';
      c.atmosphere.enabled = false;
      c.weather.enabled = false;
      c.transparency.particles = false;
      c.transparency.particlePreset = 'off';
      c.fog.mode = 'froxel';
      c.fog.historyMaxFrames = 0;
      c.fog.selfShadowing = false;
    });
    // Inject a dense cloud sphere right in front of the camera so self-shadowing contrast is dramatic
    await page.evaluate(() => {
      const rt = window.__P2_RUNTIME;
      rt.setLocalFogVolumes([
        {
          id: 'ch12_dense_cloud',
          kind: 'sphere',
          center: [0.0, 2.2, -6.5],
          halfExtents: [3.2, 2.4, 3.2],
          falloff: 0.25,
          sigmaA: [0.12, 0.12, 0.12],
          sigmaS: [0.68, 0.68, 0.72],
          phaseG: 0.45,
          densityScale: 1.0,
        },
      ]);
    });
    await stepFrames(page, 4);
    const froxelSsOff = await page.evaluate(() => window.__P2_RUNTIME.readFroxelStats());
    const fogPrefixOff = await readSignalF32(page, 'FogPrefix');
    const capSsOff = path.join(CAPTURES_DIR, 'ch12-4-selfshadow-off.png');
    await captureCanvas(page, capSsOff);

    await setCfg(page, (c) => {
      c.fog.selfShadowing = true;
    });
    await stepFrames(page, 4);
    const froxelSsOn = await page.evaluate(() => window.__P2_RUNTIME.readFroxelStats());
    const fogPrefixOn = await readSignalF32(page, 'FogPrefix');
    const capSsOn = path.join(CAPTURES_DIR, 'ch12-4-selfshadow-on.png');
    await captureCanvas(page, capSsOn);

    const fogPrefixDiff = diffFloat32(fogPrefixOff.data, fogPrefixOn.data);
    const ssCanvasDiff = await diff(capSsOff, capSsOn);
    const qLumaOff = 0.2126 * froxelSsOff.qMean[0] + 0.7152 * froxelSsOff.qMean[1] + 0.0722 * froxelSsOff.qMean[2];
    const qLumaOn = 0.2126 * froxelSsOn.qMean[0] + 0.7152 * froxelSsOn.qMean[1] + 0.0722 * froxelSsOn.qMean[2];
    report.section12_4.volumetricSelfShadowingAB = {
      qLumaOff: r6(qLumaOff),
      qLumaOn: r6(qLumaOn),
      froxelOff: froxelSsOff,
      froxelOn: froxelSsOn,
      fogPrefixDiff,
      canvasDiff: ssCanvasDiff,
    };
    check(
      '12.4_volumetric_self_shadowing_ab',
      froxelSsOn.nanCount === 0
        && qLumaOn < qLumaOff * 0.92
        && fogPrefixDiff.signedMeanDelta < -0.002
        && ssCanvasDiff.changedFraction > 0.05,
      `qLuma=${r4(qLumaOff)}->${r4(qLumaOn)}, fogPrefixDelta=${fogPrefixDiff.signedMeanDelta}, canvasChanged=${r4(ssCanvasDiff.changedFraction)}`,
    );

    // 2. Reflection-Path Fog Integration A/B on t05_lighting_lab mirror floor (x = +4.8) with thick fog
    await page.evaluate(async () => {
      const rt = window.__P2_RUNTIME;
      await rt.setScene('t05_lighting_lab');
      rt.setCamera({
        position: [4.8, 1.9, 3.6],
        target: [4.8, 0.35, -6.5],
        fovDegrees: 54,
        near: 0.05,
        far: 200,
      });
      rt.setGlobalFogMedium({
        density: 0.14,
        ambientColor: [0.35, 0.52, 0.78],
        heightFalloff: 0.04,
      });
    });
    await setCfg(page, (c) => {
      c.fog.mode = 'froxel';
      c.fog.selfShadowing = true;
      c.fog.reflectionFog = false;
      c.reflection.enabled = true;
      c.reflection.tracingMode = 'stochastic_vndf';
      c.reflection.historyMaxFrames = 0;
    });
    await stepFrames(page, 4);
    const specReflFogOff = await readSignalF32(page, 'IndirectSpecularRadiance');
    const capReflFogOff = path.join(CAPTURES_DIR, 'ch12-4-reflfog-off.png');
    await captureCanvas(page, capReflFogOff);

    await setCfg(page, (c) => {
      c.fog.reflectionFog = true;
    });
    await stepFrames(page, 4);
    const specReflFogOn = await readSignalF32(page, 'IndirectSpecularRadiance');
    const capReflFogOn = path.join(CAPTURES_DIR, 'ch12-4-reflfog-on.png');
    await captureCanvas(page, capReflFogOn);

    const reflFogSpecDiff = diffFloat32(specReflFogOff.data, specReflFogOn.data);
    const reflFogCanvasDiff = await diff(capReflFogOff, capReflFogOn);
    report.section12_4.reflectionPathFogAB = {
      specHdrDiff: reflFogSpecDiff,
      canvasDiff: reflFogCanvasDiff,
    };
    check(
      '12.4_reflection_path_fog_ab',
      reflFogSpecDiff.nonFinite === 0
        && reflFogSpecDiff.maxAbsDiff > 0.015
        && reflFogCanvasDiff.changedFraction > 0.01,
      `specMaxDiff=${reflFogSpecDiff.maxAbsDiff}, specMeanAbs=${reflFogSpecDiff.meanAbsDiff}, canvasChanged=${r4(reflFogCanvasDiff.changedFraction)}`,
    );

    // =========================================================================
    // Global WebGPU / Console Error Gate
    // =========================================================================
    if (errors.length > 0) {
      console.log('Captured WebGPU/console errors:', errors.slice(0, 8));
    }
    check('zero_webgpu_and_console_errors', errors.length === 0, `errors=${errors.length}`);
  } finally {
    await browser.close();
  }

  report.checks = checks;
  report.errors = errors;
  report.passed = checks.filter((c) => c.ok).length;
  report.total = checks.length;
  report.allPass = report.passed === report.total;

  await writeJson(OUT_FILE, report);
  console.log(`\nChapter 12 verification summary: ${report.passed}/${report.total} PASS -> ${OUT_FILE}`);
  if (!report.allPass) {
    process.exitCode = 1;
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
