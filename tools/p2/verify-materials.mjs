import { mkdir } from 'node:fs/promises';
import path from 'node:path';
import sharp from 'sharp';
import { ROOT, writeJson } from '../cook/util.mjs';
import { openRuntime, captureCanvas, diff } from './feature-probe.mjs';

/**
 * Chapter 6 (§6.1–§6.5) GBuffer 24 B/sample Precision & M4 Advanced Surface
 * Materials signed GPU readback + raw-canvas A/B acceptance harness.
 *
 * Run against a live Vite server (`pnpm dev` on port 5189):
 *   pnpm verify:materials
 */
const OUT = path.join(ROOT, 'reports', 'p2');
const CAPTURES = path.join(OUT, 'captures');

const checks = [];
const evidence = {};
const check = (name, ok, detail = '') => {
  const pass = ok === true;
  checks.push({ name, ok: pass, detail });
  console.log(`${pass ? 'PASS' : 'FAIL'} | ${name}${detail ? ` — ${detail}` : ''}`);
};

async function waitFrames(page, n = 10) {
  await page.evaluate(async (count) => {
    const start = window.__P2_RUNTIME.status().frameIndex;
    while (window.__P2_RUNTIME.status().frameIndex < start + count) {
      await new Promise((r) => requestAnimationFrame(r));
    }
  }, n);
}

async function setCameraAndWait(page, position, target, fovDegrees = 48) {
  await page.evaluate(([pos, tgt, fov]) => {
    window.__P2_RUNTIME.setCamera({
      position: pos,
      target: tgt,
      fovDegrees: fov,
      near: 0.05,
      far: 120,
    });
  }, [position, target, fovDegrees]);
  await waitFrames(page, 12);
}

async function patchConfig(page, section, patch) {
  await page.evaluate(([sec, p]) => {
    const api = window.__P2_RUNTIME;
    const cfg = api.getConfig();
    api.setConfig({ ...cfg, [sec]: { ...cfg[sec], ...p } });
  }, [section, patch]);
  await waitFrames(page, 12);
}

/** Measure RGB mean + abs diff on a normalized `[x0, y0, x1, y1]` ROI of PNGs. */
async function roiStats(pngPath, box) {
  const { data, info } = await sharp(pngPath).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  const x0 = Math.max(0, Math.floor(info.width * box[0]));
  const y0 = Math.max(0, Math.floor(info.height * box[1]));
  const x1 = Math.min(info.width, Math.ceil(info.width * box[2]));
  const y1 = Math.min(info.height, Math.ceil(info.height * box[3]));
  let r = 0, g = 0, b = 0, count = 0;
  for (let y = y0; y < y1; y += 1) {
    for (let x = x0; x < x1; x += 1) {
      const i = (y * info.width + x) * 4;
      r += data[i];
      g += data[i + 1];
      b += data[i + 2];
      count += 1;
    }
  }
  const inv = 1 / Math.max(1, count);
  return { r: r * inv, g: g * inv, b: b * inv, luma: (0.2126 * r + 0.7152 * g + 0.0722 * b) * inv, count };
}

async function roiDiff(pathA, pathB, box) {
  const a = await sharp(pathA).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  const b = await sharp(pathB).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  const { width, height } = a.info;
  const x0 = Math.max(0, Math.floor(width * box[0]));
  const y0 = Math.max(0, Math.floor(height * box[1]));
  const x1 = Math.min(width, Math.ceil(width * box[2]));
  const y1 = Math.min(height, Math.ceil(height * box[3]));
  let sum = 0, maxD = 0, count = 0;
  for (let y = y0; y < y1; y += 1) {
    for (let x = x0; x < x1; x += 1) {
      const i = (y * width + x) * 4;
      const d = (Math.abs(a.data[i] - b.data[i])
        + Math.abs(a.data[i + 1] - b.data[i + 1])
        + Math.abs(a.data[i + 2] - b.data[i + 2])) / 3;
      sum += d;
      if (d > maxD) maxD = d;
      count += 1;
    }
  }
  return { meanAbs: sum / Math.max(1, count), maxAbs: maxD, count };
}

await mkdir(CAPTURES, { recursive: true });
const { browser, page, errors } = await openRuntime({ viewport: { width: 1280, height: 720 } });

try {
  // Load Chapter 6 procedural lab scene (`t13_materials_lab`)
  await page.evaluate(() => window.__P2_RUNTIME.setScene('t13_materials_lab'));
  await page.waitForFunction(
    () => window.__P2_RUNTIME.status().log.some((l) => l.startsWith('scene ready: t13_materials_lab')),
    undefined,
    { timeout: 60_000 },
  );
  // Pin deterministic lab config (isolated from interactive HUD bloom/sky-flood defaults)
  await page.evaluate(() => {
    const api = window.__P2_RUNTIME;
    const cfg = api.getConfig();
    api.setConfig({
      ...cfg,
      inputMode: 'presentation',
      lighting: { ...cfg.lighting, environmentDiffuse: false, environmentSpecular: false },
      transport: { ...cfg.transport, missPolicy: 'zero_with_confidence' },
      fog: { ...cfg.fog, mode: 'off' },
      post: { ...cfg.post, taa: false, bloom: false, autoExposure: false },
    });
  });
  await waitFrames(page, 14);

  const overviewPng = path.join(CAPTURES, 'm4-overview.png');
  await captureCanvas(page, overviewPng);

  // =========================================================================
  // §6.1: 24 B/sample Heterogeneous GBuffer Precision & Dynamic Range
  // =========================================================================
  const matStats = await page.evaluate(() => window.__P2_RUNTIME.readMaterialsStats());
  evidence.materialsStats = matStats;
  check(
    '§6.1 GBuffer byte budget is exactly 24 B/sample (rgba8unorm + rgba16f + rgba16f + rg16f)',
    matStats.gbufferBytesPerSample === 24
      && matStats.gbufferAttachments.length === 4
      && matStats.gbufferAttachments[0].format === 'rgba8unorm'
      && matStats.gbufferAttachments[1].format === 'rgba16float'
      && matStats.gbufferAttachments[2].format === 'rgba16float'
      && matStats.gbufferAttachments[3].format === 'rg16float',
    JSON.stringify(matStats),
  );

  await setCameraAndWait(page, [-5.8, 1.35, -0.8], [-5.8, 1.2, -4.0], 52);
  const z1Png = path.join(CAPTURES, 'm4-zone1-gbuffer.png');
  await captureCanvas(page, z1Png);
  const z1 = await page.evaluate(async () => ({
    g0: await window.__P2_RUNTIME.readSignalStats('GBuffer#0'),
    g1: await window.__P2_RUNTIME.readSignalStats('GBuffer#1'),
    g2: await window.__P2_RUNTIME.readSignalStats('GBuffer#2'),
    g3: await window.__P2_RUNTIME.readSignalStats('GBuffer#3'),
    depth: await window.__P2_RUNTIME.readSignalStats('SceneDepth'),
    clear: await window.__P2_RUNTIME.readSignalStats('ClearOpaqueHDR'),
    final: await window.__P2_RUNTIME.readSignalStats('FinalHDR'),
  }));
  evidence.zone1 = z1;

  check(
    '§6.1 G1.rg stores signed [-1,1] FP16 octahedral normals with zero NaN/Inf',
    z1.g1.min[0] < -0.1 && z1.g1.max[0] > 0.1 && z1.g1.nanCount === 0 && z1.g1.infCount === 0,
    `G1.rg min=[${z1.g1.min[0].toFixed(3)},${z1.g1.min[1].toFixed(3)}] max=[${z1.g1.max[0].toFixed(3)},${z1.g1.max[1].toFixed(3)}]`,
  );
  check(
    '§6.1 G2.rgb preserves unclamped HDR emissive (> 1.0) and G2.a carries materialAO',
    z1.g2.max[0] > 3.5 && z1.g2.min[3] < 0.5 && z1.g2.max[3] > 0.95 && z1.g2.nanCount === 0,
    `G2.rgb max=${z1.g2.max.slice(0, 3).map((v) => v.toFixed(2))} G2.a=[${z1.g2.min[3].toFixed(2)},${z1.g2.max[3].toFixed(2)}]`,
  );
  check(
    '§6.1 G3.rg stores unclamped signed float UV velocity exceeding legacy ±0.02 clamp',
    z1.g3.max[0] > 0.06 && z1.g3.min[1] < -0.03 && z1.g3.nanCount === 0,
    `G3.rg min=[${z1.g3.min[0].toFixed(4)},${z1.g3.min[1].toFixed(4)}] max=[${z1.g3.max[0].toFixed(4)},${z1.g3.max[1].toFixed(4)}]`,
  );
  check(
    '§6.1 zero NaN/Inf across GBuffer#0..3, SceneDepth, ClearOpaqueHDR, FinalHDR',
    Object.values(z1).every((s) => s.nanCount === 0 && s.infCount === 0),
    Object.entries(z1).map(([k, v]) => `${k}:${v.nanCount}/${v.infCount}`).join(' '),
  );

  // =========================================================================
  // §6.2: Glass Transmission, Snell Refraction, Beer-Lambert Volume & Single Fog
  // =========================================================================
  await setCameraAndWait(page, [-2.15, 1.4, -1.05], [-2.15, 1.35, -3.7], 48);
  const z2OnPng = path.join(CAPTURES, 'm4-zone2-glass-on.png');
  await captureCanvas(page, z2OnPng);
  const z2RefractOn = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('mat:RefractionHDR'));
  const emeraldRoi = await roiStats(z2OnPng, [0.44, 0.36, 0.56, 0.64]);

  // Turn transmission off for signed A/B
  await patchConfig(page, 'materials', { transmission: false });
  const z2OffPng = path.join(CAPTURES, 'm4-zone2-glass-off.png');
  await captureCanvas(page, z2OffPng);
  const z2Diff = await diff(z2OnPng, z2OffPng);
  await patchConfig(page, 'materials', { transmission: true });

  // Single-fog check with froxel fog active
  await patchConfig(page, 'fog', { mode: 'froxel', maxDistanceMeters: 35 });
  await page.evaluate(() => window.__P2_RUNTIME.setGlobalFogMedium({ sigmaS: [0.045, 0.045, 0.045], sigmaA: [0.005, 0.005, 0.005] }));
  await waitFrames(page, 12);
  const z2FogPng = path.join(CAPTURES, 'm4-zone2-glass-fog.png');
  await captureCanvas(page, z2FogPng);
  const z2FogRefract = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('mat:RefractionHDR'));
  const emeraldFogRoi = await roiStats(z2FogPng, [0.44, 0.36, 0.56, 0.64]);
  await page.evaluate(() => window.__P2_RUNTIME.setGlobalFogMedium(null));
  await patchConfig(page, 'fog', { mode: 'off' });

  evidence.zone2 = { z2RefractOn, emeraldRoi, z2Diff, z2FogRefract, emeraldFogRoi };
  check(
    '§6.2 Glass refraction renders non-zero mat:RefractionHDR and changes canvas on A/B toggle',
    z2RefractOn.mean[3] > 0.04 && z2RefractOn.nanCount === 0 && z2Diff.meanAbsDiff > 8,
    `refractA=${z2RefractOn.mean[3].toFixed(3)} diffMeanAbs=${z2Diff.meanAbsDiff.toFixed(2)}`,
  );
  check(
    '§6.2 Emerald thick volume glass shows Beer-Lambert green dominance (G/R > 1.5)',
    emeraldRoi.g > emeraldRoi.r * 1.5 && emeraldRoi.g > 35,
    `emeraldRGB=[${emeraldRoi.r.toFixed(1)},${emeraldRoi.g.toFixed(1)},${emeraldRoi.b.toFixed(1)}]`,
  );
  check(
    '§6.2 Glass under froxel fog stays single-fogged (no double-fog washout / NaN)',
    z2FogRefract.nanCount === 0 && emeraldFogRoi.g > emeraldFogRoi.r * 1.25,
    `fogEmeraldRGB=[${emeraldFogRoi.r.toFixed(1)},${emeraldFogRoi.g.toFixed(1)},${emeraldFogRoi.b.toFixed(1)}]`,
  );

  // =========================================================================
  // §6.3: Water Surface — Beer-Lambert RGB Depth Absorption, Waves & Fresnel
  // =========================================================================
  await setCameraAndWait(page, [1.8, 2.3, -0.8], [1.8, 0.28, -4.1], 50);
  const z3OnPng = path.join(CAPTURES, 'm4-zone3-water-on.png');
  await captureCanvas(page, z3OnPng);
  const waterShallowRoi = await roiStats(z3OnPng, [0.28, 0.44, 0.38, 0.60]);
  const waterDeepRoi = await roiStats(z3OnPng, [0.60, 0.44, 0.72, 0.60]);

  await patchConfig(page, 'materials', { water: false });
  const z3OffPng = path.join(CAPTURES, 'm4-zone3-water-off.png');
  await captureCanvas(page, z3OffPng);
  const z3Diff = await diff(z3OnPng, z3OffPng);
  await patchConfig(page, 'materials', { water: true });

  const redDecayRatio = waterDeepRoi.r / Math.max(1, waterShallowRoi.r);
  const blueDecayRatio = waterDeepRoi.b / Math.max(1, waterShallowRoi.b);
  evidence.zone3 = { waterShallowRoi, waterDeepRoi, redDecayRatio, blueDecayRatio, z3Diff };

  check(
    '§6.3 Water surface A/B toggle visibly affects basin canvas',
    z3Diff.meanAbsDiff > 5,
    `waterDiffMeanAbs=${z3Diff.meanAbsDiff.toFixed(2)}`,
  );
  check(
    '§6.3 Underwater Beer-Lambert RGB absorption attenuates Red faster than Blue with depth',
    redDecayRatio < blueDecayRatio * 0.9,
    `shallowRGB=[${waterShallowRoi.r.toFixed(1)},${waterShallowRoi.g.toFixed(1)},${waterShallowRoi.b.toFixed(1)}] deepRGB=[${waterDeepRoi.r.toFixed(1)},${waterDeepRoi.g.toFixed(1)},${waterDeepRoi.b.toFixed(1)}] Rratio=${redDecayRatio.toFixed(3)} Bratio=${blueDecayRatio.toFixed(3)}`,
  );

  // =========================================================================
  // §6.4: Screen-Space Burley Skin Diffusion + Zero Cross-Boundary Bleeding
  // =========================================================================
  await setCameraAndWait(page, [5.45, 1.42, -1.45], [5.45, 1.38, -3.9], 44);
  const z4OnPng = path.join(CAPTURES, 'm4-zone4-skin-on.png');
  await captureCanvas(page, z4OnPng);
  const skinSigOn = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('mat:SkinDiffusedIrradiance'));

  await patchConfig(page, 'materials', { skinDiffusion: false });
  const z4OffPng = path.join(CAPTURES, 'm4-zone4-skin-off.png');
  await captureCanvas(page, z4OffPng);
  const skinPruned = await page.evaluate(() => {
    const passes = window.__P2_RUNTIME.status().graph?.passes ?? [];
    return !passes.some((p) => p.id === 'P07s_SkinDiffusion');
  });
  await patchConfig(page, 'materials', { skinDiffusion: true });

  // Left/center ROI covers skin head & backlit ear; right ROI covers touching non-skin blue-grey block
  const skinRoiDiff = await roiDiff(z4OnPng, z4OffPng, [0.28, 0.25, 0.56, 0.72]);
  const nonSkinRoiDiff = await roiDiff(z4OnPng, z4OffPng, [0.68, 0.30, 0.84, 0.68]);
  evidence.zone4 = { skinSigOn, skinPruned, skinRoiDiff, nonSkinRoiDiff };

  check(
    '§6.4 Skin diffusion emits red-dominant mat:SkinDiffusedIrradiance and modifies skin pixels',
    skinSigOn.mean[3] > 0.02 && skinSigOn.mean[0] > skinSigOn.mean[2] && skinSigOn.nanCount === 0
      && skinRoiDiff.meanAbs > 0.8,
    `skinSigMean=${skinSigOn.mean.map((v) => v.toFixed(3))} skinRoiDiff=${skinRoiDiff.meanAbs.toFixed(2)}`,
  );
  check(
    '§6.4 Zero subsurface colour bleeding into adjacent non-skin guard block & clean pass pruning',
    nonSkinRoiDiff.meanAbs < 0.35 && skinPruned,
    `nonSkinRoiDiff=${nonSkinRoiDiff.meanAbs.toFixed(3)} pruned=${skinPruned}`,
  );

  // =========================================================================
  // §6.5: Extended PBR (Clearcoat/Sheen/Anisotropy/Iridescence), Hair, Decal, POM
  // =========================================================================
  // 6.5a: Extended PBR spheres & cylinder
  await setCameraAndWait(page, [-1.8, 1.38, 2.25], [-1.8, 0.92, -0.7], 48);
  const extOnPng = path.join(CAPTURES, 'm4-zone5-extpbr-on.png');
  await captureCanvas(page, extOnPng);
  await patchConfig(page, 'materials', { extendedPbr: false });
  const extOffPng = path.join(CAPTURES, 'm4-zone5-extpbr-off.png');
  await captureCanvas(page, extOffPng);
  await patchConfig(page, 'materials', { extendedPbr: true });
  const extDiff = await roiDiff(extOnPng, extOffPng, [0.10, 0.32, 0.90, 0.78]);
  evidence.extPbr = extDiff;
  check(
    '§6.5 Extended PBR (Clearcoat / Sheen / Anisotropy / Iridescence) A/B changes specular & grazing lobes',
    extDiff.meanAbs > 2.0 && extDiff.maxAbs > 18,
    `extDiff meanAbs=${extDiff.meanAbs.toFixed(2)} maxAbs=${extDiff.maxAbs.toFixed(1)}`,
  );

  // 6.5b: Hair Cards Dual-Lobe
  await setCameraAndWait(page, [2.2, 1.25, 1.35], [2.2, 1.05, -0.7], 42);
  const hairOnPng = path.join(CAPTURES, 'm4-zone5-hair-on.png');
  await captureCanvas(page, hairOnPng);
  await patchConfig(page, 'materials', { hair: false });
  const hairOffPng = path.join(CAPTURES, 'm4-zone5-hair-off.png');
  await captureCanvas(page, hairOffPng);
  await patchConfig(page, 'materials', { hair: true });
  const hairDiff = await roiDiff(hairOnPng, hairOffPng, [0.28, 0.22, 0.72, 0.80]);
  evidence.hair = hairDiff;
  check(
    '§6.5 Dual-lobe Hair Cards A/B changes anisotropic strand shading',
    hairDiff.meanAbs > 1.0 && hairDiff.maxAbs > 8,
    `hairDiff meanAbs=${hairDiff.meanAbs.toFixed(2)} maxAbs=${hairDiff.maxAbs.toFixed(1)}`,
  );

  // 6.5c: Depth-Projected OBB Decal + Reactive Mask + Graph Pruning
  await setCameraAndWait(page, [3.85, 1.15, 1.25], [3.85, 0.98, -0.85], 44);
  const decalOnPng = path.join(CAPTURES, 'm4-zone5-decal-on.png');
  await captureCanvas(page, decalOnPng);
  const decalSig = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('mat:DecalReactive'));
  await patchConfig(page, 'materials', { decals: false });
  const decalOffPng = path.join(CAPTURES, 'm4-zone5-decal-off.png');
  await captureCanvas(page, decalOffPng);
  const decalPruned = await page.evaluate(() => {
    const passes = window.__P2_RUNTIME.status().graph?.passes ?? [];
    return !passes.some((p) => p.id === 'P03_Decal');
  });
  await patchConfig(page, 'materials', { decals: true });
  const decalDiff = await roiDiff(decalOnPng, decalOffPng, [0.25, 0.20, 0.75, 0.82]);
  evidence.decal = { decalSig, decalPruned, decalDiff };
  check(
    '§6.5 Depth-Projected Decal modifies GBuffer, writes mat:DecalReactive, and prunes P03_Decal when off',
    decalSig.max[0] > 0.5 && decalSig.mean[0] > 0.01 && decalDiff.meanAbs > 8 && decalPruned,
    `reactiveMax=${decalSig.max[0].toFixed(2)} reactiveMean=${decalSig.mean[0].toFixed(3)} diff=${decalDiff.meanAbs.toFixed(2)} pruned=${decalPruned}`,
  );

  // 6.5d: 12-Layer Steep POM Relief Wall + Grazing Self-Shadowing
  await setCameraAndWait(page, [4.55, 1.18, 0.95], [5.65, 0.95, -0.85], 42);
  const pomOnPng = path.join(CAPTURES, 'm4-zone5-pom-on.png');
  await captureCanvas(page, pomOnPng);
  const pomG2On = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('GBuffer#2'));
  await patchConfig(page, 'materials', { pom: false });
  const pomOffPng = path.join(CAPTURES, 'm4-zone5-pom-off.png');
  await captureCanvas(page, pomOffPng);
  const pomG2Off = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('GBuffer#2'));
  await patchConfig(page, 'materials', { pom: true });
  const pomDiff = await roiDiff(pomOnPng, pomOffPng, [0.24, 0.18, 0.76, 0.84]);
  evidence.pom = { pomDiff, pomAoOn: pomG2On.mean[3], pomAoOff: pomG2Off.mean[3] };
  check(
    '§6.5 POM relief shifts texture/normals at grazing view and applies crevice self-shadow AO',
    pomDiff.meanAbs > 4.0 && pomG2On.mean[3] < pomG2Off.mean[3],
    `pomDiff=${pomDiff.meanAbs.toFixed(2)} G2.a(AO) on=${pomG2On.mean[3].toFixed(4)} off=${pomG2Off.mean[3].toFixed(4)}`,
  );

  check('Zero GPU validation / page / console errors across Chapter 6 verification', errors.length === 0, errors.join('; '));
} finally {
  await browser.close();
}

const passed = checks.filter((c) => c.ok).length;
const report = {
  checkedAtUTC: new Date().toISOString(),
  suite: 'chapter6_materials_m4',
  passed,
  total: checks.length,
  allPassed: passed === checks.length,
  checks,
  errors,
  evidence,
};
await writeJson(path.join(OUT, 'materials-report.json'), report);
console.log(`\nChapter 6 Materials M4 verification: ${passed}/${checks.length} passed`);
if (!report.allPassed) process.exit(1);
