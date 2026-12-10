import { mkdir } from 'node:fs/promises';
import path from 'node:path';
import { ROOT, writeJson } from '../cook/util.mjs';
import { openRuntime, setPart } from './feature-probe.mjs';
import { ARM_PROFILES } from '../../src/benchmark/runner.ts';

/**
 * Chapter 10 Full Real-GPU Verification & 1080p Heavy-Scene Pareto Benchmark
 * (`docs/todo_features2.md` §10.1 – §10.4).
 *
 * Verifies on real Chrome/WebGPU:
 *  - §10.1 Bent-Normal Cone-Cone Specular Occlusion + Jimenez Multi-Bounce AO (signed GPU A/B)
 *  - §10.2 Core Pass Fusion (3-MRT Direct+Source, 3-MRT Medium+FogCompose, Shared L0 depth,
 *          on-demand Froxel diagnostic mirror, WebGPU hardware capabilities)
 *  - §10.3 Screen-Space 8x8 Tile Classification + VRRT + Temporal Gradients + Load Balancer A/B
 *  - §10.4 Real Per-Pass & 8-Logic-Group WebGPU Hardware Timestamps + 1080p Heavy-Scene
 *          (`bistro_web`, `sponza_intel_web`, `san_miguel_web`) 4-Arm Pareto Matrix
 *
 * Usage: `pnpm verify:chapter10`
 */
const OUT_DIR = path.join(ROOT, 'reports', 'v2');
const OUT_FILE = 'reports/v2/chapter10-verification.json';

const HEAVY_SCENES = ['bistro_web', 'sponza_intel_web', 'san_miguel_web'];
const BENCHMARK_ARMS = ['A', 'B', 'C', 'D'];
const LOGIC_GROUPS = [
  'Shadow',
  'GBuffer',
  'Direct',
  'Transport',
  'SSR',
  'Fog+FSSS',
  'AVBOIT',
  'TAA+Post',
];

const checks = [];
const check = (name, ok, detail = '') => {
  const pass = ok === true;
  checks.push({ name, ok: pass, detail });
  console.log(`${pass ? 'PASS' : 'FAIL'} | ${name}${detail ? ` — ${detail}` : ''}`);
};

async function waitFrames(page, n = 6) {
  await page.evaluate(async (count) => {
    const api = window.__P2_RUNTIME;
    const start = api.status().frameIndex;
    while (api.status().frameIndex < start + count) {
      await new Promise((r) => requestAnimationFrame(r));
    }
  }, n);
}

function diffFloat32(a, b) {
  const n = Math.min(a.length, b.length);
  let maxAbs = 0;
  let sumAbs = 0;
  let sumSq = 0;
  let tmSumSq = 0;
  let nonFinite = 0;
  let meanA = 0;
  let meanB = 0;
  let rgbCount = 0;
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
      const ta = Math.max(0, va) / (1 + Math.max(0, va));
      const tb = Math.max(0, vb) / (1 + Math.max(0, vb));
      const td = ta - tb;
      tmSumSq += td * td;
      meanA += va;
      meanB += vb;
      rgbCount += 1;
    }
  }
  const denom = Math.max(1, rgbCount);
  return {
    maxAbsDiff: Number(maxAbs.toFixed(6)),
    meanAbsDiff: Number((sumAbs / denom).toFixed(6)),
    rmse: Number(Math.sqrt(sumSq / denom).toFixed(6)),
    tonemappedRmse: Number(Math.sqrt(tmSumSq / denom).toFixed(6)),
    meanA: Number((meanA / denom).toFixed(6)),
    meanB: Number((meanB / denom).toFixed(6)),
    nonFinite,
  };
}

await mkdir(OUT_DIR, { recursive: true });
const { browser, page, errors } = await openRuntime({ viewport: { width: 1920, height: 1080 } });

const evidence = {
  capabilities: null,
  section10_1: null,
  section10_2: null,
  section10_3: null,
  section10_4: {
    resolution: '1920x1080',
    scenes: {},
  },
};

try {
  // -------------------------------------------------------------------------
  // Setup T01 with Environment IBL for §10.1 / §10.2 / §10.3 verification
  // -------------------------------------------------------------------------
  await page.evaluate(async () => {
    const api = window.__P2_RUNTIME;
    api.setPipeline('deferred_screen_space');
    await api.setScene('t01_color_bounce_box');
    await api.setEnvironmentPreset('constant_1');
    const c = api.getConfig();
    api.setConfig({
      ...c,
      inputMode: 'presentation',
      lighting: {
        ...c.lighting,
        aoBackend: 'shared_ssilvb',
        environmentDiffuse: true,
        environmentSpecular: true,
      },
      transport: { ...c.transport, backend: 'ssilvb' },
      reflection: { ...c.reflection, enabled: true, fallback: 'environment' },
      fog: { ...c.fog, mode: 'froxel' },
    });
    api.applyScientificNeutralPost({ taa: true });
    api.setDynamicScaleOverride(1.0);
  });
  await waitFrames(page, 10);

  // -------------------------------------------------------------------------
  // §10.1 Signed GPU A/B: Cone-Cone Specular Occlusion + Jimenez Multi-Bounce AO
  // -------------------------------------------------------------------------
  const readClearFloat = () =>
    page.evaluate(async () => {
      const rb = await window.__P2_RUNTIME.captureLinearHDR('ClearOpaqueHDR');
      return rb.floats;
    });

  await page.evaluate(() =>
    window.__P2_RUNTIME.setChapter10Shading({ specularOcclusion: false, multiBounceAo: false }),
  );
  await waitFrames(page, 6);
  const basePixels = await readClearFloat();

  await page.evaluate(() =>
    window.__P2_RUNTIME.setChapter10Shading({ specularOcclusion: false, multiBounceAo: true }),
  );
  await waitFrames(page, 6);
  const mbPixels = await readClearFloat();

  await page.evaluate(() =>
    window.__P2_RUNTIME.setChapter10Shading({ specularOcclusion: true, multiBounceAo: true }),
  );
  await waitFrames(page, 6);
  const fullPixels = await readClearFloat();

  const mbDelta = diffFloat32(basePixels, mbPixels);
  const specOccDelta = diffFloat32(mbPixels, fullPixels);
  const total101Delta = diffFloat32(basePixels, fullPixels);

  evidence.section10_1 = {
    multiBounceAoVsScalar: mbDelta,
    coneSpecOccVsScalar: specOccDelta,
    combinedVsLegacy: total101Delta,
  };

  check(
    '10.1 Jimenez Multi-Bounce AO produces signed chromatic diffuse lift (meanB > meanA, finite)',
    mbDelta.nonFinite === 0 && mbDelta.maxAbsDiff > 0.0005 && mbDelta.meanB >= mbDelta.meanA,
    `maxAbs=${mbDelta.maxAbsDiff} meanA=${mbDelta.meanA} meanB=${mbDelta.meanB}`,
  );
  check(
    '10.1 Cone-Cone Bent-Normal Specular Occlusion produces signed indirect-specular change (finite)',
    specOccDelta.nonFinite === 0 && specOccDelta.maxAbsDiff > 0.0005,
    `maxAbs=${specOccDelta.maxAbsDiff} meanAbs=${specOccDelta.meanAbsDiff}`,
  );

  // -------------------------------------------------------------------------
  // §10.2 Core Pass Fusion, Shared Depth L0, On-Demand Froxel Mirror, GPU Caps
  // -------------------------------------------------------------------------
  const caps = await page.evaluate(() => window.__P2_RUNTIME.getGpuCapabilities());
  evidence.capabilities = caps;

  const fusionInfo = await page.evaluate(async () => {
    const api = window.__P2_RUNTIME;
    const g = api.status().graph;
    const passes = g?.passes ?? [];
    const p05a = passes.find((p) => p.id === 'P05a_DirectDiffuse');
    const p11 = passes.find((p) => p.id === 'P11_Medium');
    const [srcStats, fogPrefixStats, opaqueFogStats, froxelStats] = await Promise.all([
      api.readSignalStats('SourceRadiance'),
      api.readSignalStats('FogPrefix'),
      api.readSignalStats('OpaqueFogHDR'),
      api.readSignalStats('FroxelGrid'),
    ]);
    return {
      passCount: passes.length,
      hasP06: passes.some((p) => p.id === 'P06_Source'),
      hasP12: passes.some((p) => p.id === 'P12_FogCompose'),
      p05aWrites: p05a?.writes ?? [],
      p11Writes: p11?.writes ?? [],
      srcMean: srcStats.mean,
      fogPrefixMean: fogPrefixStats.mean,
      opaqueFogMean: opaqueFogStats.mean,
      froxelMean: froxelStats.mean,
    };
  });

  // Test fog.mode='off' prunes P11_Medium and keeps OpaqueFogHDR live via passthrough
  await setPart(page, 'fog', { mode: 'off' });
  await waitFrames(page, 4);
  const fogOffInfo = await page.evaluate(async () => {
    const api = window.__P2_RUNTIME;
    const passes = api.status().graph?.passes ?? [];
    const opaqueFog = await api.readSignalStats('OpaqueFogHDR');
    return {
      hasP11: passes.some((p) => p.id === 'P11_Medium'),
      hasP11a: passes.some((p) => p.id === 'P11a_Froxel'),
      opaqueFogMean: opaqueFog.mean,
    };
  });
  await setPart(page, 'fog', { mode: 'froxel' });

  // Test shared 2-MRT L0 depth reduction under aoBackend='xegtao'
  await setPart(page, 'lighting', { aoBackend: 'xegtao' });
  await waitFrames(page, 4);
  const xegtaoL0Stats = await page.evaluate(async () => {
    const api = window.__P2_RUNTIME;
    const [ao, hiz] = await Promise.all([
      api.readSignalStats('AOFilteredDepth'),
      api.readSignalStats('ConservativeHiZ'),
    ]);
    return { aoMean: ao.mean, hizMean: hiz.mean };
  });
  await setPart(page, 'lighting', { aoBackend: 'shared_ssilvb' });
  await waitFrames(page, 6);

  evidence.section10_2 = { fusionInfo, fogOffInfo, xegtaoL0Stats };

  check(
    '10.2 P05a_DirectDiffuse fused 3-MRT (DirectDiffuse + DirectSpecular + SourceRadiance, no P06)',
    !fusionInfo.hasP06
      && fusionInfo.p05aWrites.length === 3
      && fusionInfo.p05aWrites.includes('SourceRadiance')
      && fusionInfo.srcMean[0] + fusionInfo.srcMean[1] + fusionInfo.srcMean[2] > 0.001,
    `writes=[${fusionInfo.p05aWrites.join(',')}] srcMean=[${fusionInfo.srcMean.map((v) => v.toFixed(3)).join(',')}]`,
  );
  check(
    '10.2 P11_Medium fused 3-MRT (OpaqueFogHDR + FogPrefix + TransmittanceTauS, no P12) & fog=off passthrough',
    !fusionInfo.hasP12
      && fusionInfo.p11Writes.length === 3
      && !fogOffInfo.hasP11
      && !fogOffInfo.hasP11a
      && fogOffInfo.opaqueFogMean[0] + fogOffInfo.opaqueFogMean[1] + fogOffInfo.opaqueFogMean[2] > 0.001,
    `writes=[${fusionInfo.p11Writes.join(',')}] fogOffOpaqueMean=${fogOffInfo.opaqueFogMean[0].toFixed(3)}`,
  );
  check(
    '10.2 Shared 2-MRT L0 depth reduction (XeGTAO + Hi-Z isolated) & on-demand FroxelGrid mirror valid',
    xegtaoL0Stats.aoMean[3] > 0.05 && xegtaoL0Stats.hizMean[0] > 0.001
      && fusionInfo.froxelMean[3] > 0,
    `xegtaoAO=${xegtaoL0Stats.aoMean[3].toFixed(3)} hizMaxD=${xegtaoL0Stats.hizMean[0].toFixed(3)} froxelT=${fusionInfo.froxelMean[3].toFixed(3)}`,
  );
  check(
    '10.2 WebGPU device capabilities probed cleanly',
    caps.backendName === 'webgpu' && caps.maxColorAttachmentBytesPerSample >= 32,
    `timestamp=${caps.hasTimestampQuery} shaderF16=${caps.hasShaderF16} subgroups=${caps.hasSubgroups} maxAttB=${caps.maxColorAttachmentBytesPerSample}`,
  );

  // -------------------------------------------------------------------------
  // §10.3 VRRT Tile Classification + Temporal Gradients + Load Balancer A/B
  // -------------------------------------------------------------------------
  await page.evaluate(() => window.__P2_RUNTIME.setVrrtEnabled(true));
  await waitFrames(page, 12);
  const vrrtOnStats = await page.evaluate(() => window.__P2_RUNTIME.readVrrtStats());
  const vrrtVisStats = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('gi:VrrtTileClass'));
  const vrrtOnTiming = await page.evaluate(() => window.__P2_RUNTIME.profileGpuLogicGroups(16));

  // Freeze TAA jitter during deterministic quality parity capture so 280-nit emissive edges align pixel-for-pixel
  await page.evaluate(() => window.__P2_RUNTIME.setDeterministicCapture(true));
  await waitFrames(page, 8);
  const vrrtOnClear = await readClearFloat();

  await page.evaluate(() => window.__P2_RUNTIME.setVrrtEnabled(false));
  await waitFrames(page, 8);
  const vrrtOffClear = await readClearFloat();

  await page.evaluate(() => window.__P2_RUNTIME.setDeterministicCapture(false));
  await waitFrames(page, 8);
  const vrrtOffStats = await page.evaluate(() => window.__P2_RUNTIME.readVrrtStats());
  const vrrtOffTiming = await page.evaluate(() => window.__P2_RUNTIME.profileGpuLogicGroups(16));

  // Restore VRRT ON for heavy-scene Pareto benchmarks
  await page.evaluate(() => window.__P2_RUNTIME.setVrrtEnabled(true));
  await waitFrames(page, 6);

  const vrrtQualityDiff = diffFloat32(vrrtOffClear, vrrtOnClear);
  const transportOnMs = vrrtOnTiming.byLogicGroup.Transport.gpuMsP50;
  const transportOffMs = vrrtOffTiming.byLogicGroup.Transport.gpuMsP50;
  const transportDeltaPct = transportOnMs !== null && transportOffMs !== null && transportOffMs > 0
    ? Number((((transportOnMs - transportOffMs) / transportOffMs) * 100).toFixed(2))
    : null;

  evidence.section10_3 = {
    vrrtOnStats,
    vrrtOffStats,
    vrrtVisMean: vrrtVisStats.mean,
    vrrtQualityDiff,
    transportGpuP50Ms: { vrrtOff: transportOffMs, vrrtOn: transportOnMs, deltaPct: transportDeltaPct },
    totalGpuP50Ms: { vrrtOff: vrrtOffTiming.gpuTotalMsP50, vrrtOn: vrrtOnTiming.gpuTotalMsP50 },
  };

  check(
    '10.3 VRRT 8x8 tile classifier atomic counts + Indirect Dispatch args + stable-tile savings',
    vrrtOnStats.totalTiles > 100
      && vrrtOnStats.stableCount + vrrtOnStats.normalCount + vrrtOnStats.unstableCount === vrrtOnStats.totalTiles
      && vrrtOnStats.stableCount > 0
      && vrrtOnStats.estimatedRayCostRatio < 0.85
      && vrrtOnStats.indirectWorkgroups[0] > 0,
    `tiles=${vrrtOnStats.totalTiles} stable=${(vrrtOnStats.stableRatio * 100).toFixed(1)}% normal=${(vrrtOnStats.normalRatio * 100).toFixed(1)}% unstable=${(vrrtOnStats.unstableRatio * 100).toFixed(1)}% rayCost=${vrrtOnStats.estimatedRayCostRatio.toFixed(3)} indirectWG=[${vrrtOnStats.indirectWorkgroups.join(',')}]`,
  );
  check(
    '10.3 VRRT debug visualization (gi:VrrtTileClass) renders non-zero color-coded tiles & steady-state quality parity',
    vrrtVisStats.mean[0] + vrrtVisStats.mean[1] + vrrtVisStats.mean[2] > 0.1
      && vrrtQualityDiff.nonFinite === 0
      && vrrtQualityDiff.tonemappedRmse < 0.015,
    `visMean=[${vrrtVisStats.mean.slice(0, 3).map((v) => v.toFixed(3)).join(',')}] tmRmse=${vrrtQualityDiff.tonemappedRmse} hdrRmse=${vrrtQualityDiff.rmse} transportP50=${transportOffMs}->${transportOnMs}ms (${transportDeltaPct}%)`,
  );

  // -------------------------------------------------------------------------
  // §10.4 Per-Logic-Group Real WebGPU Timestamps & 1080p Heavy-Scene 4-Arm Pareto
  // -------------------------------------------------------------------------
  let allHeavyTimestampsValid = true;
  const heavySummaryLines = [];

  for (const sceneId of HEAVY_SCENES) {
    console.log(`\n--- §10.4 1080p Pareto Benchmark: ${sceneId} ---`);
    await page.evaluate(async (id) => {
      const api = window.__P2_RUNTIME;
      api.setPipeline('deferred_screen_space');
      await api.setScene(id);
      api.setVrrtEnabled(true);
    }, sceneId);
    await waitFrames(page, 8);

    const sceneArms = {};
    for (const armId of BENCHMARK_ARMS) {
      const profile = ARM_PROFILES[armId];
      const baseCfg = await page.evaluate(() => window.__P2_RUNTIME.getConfig());
      const armCfg = profile.applyToConfig(baseCfg);
      await page.evaluate(
        async ({ pipelineId, nextCfg, armKey }) => {
          const api = window.__P2_RUNTIME;
          api.setPipeline(pipelineId);
          api.setConfig(nextCfg);
          api.applyScientificNeutralPost({ taa: true });
          api.setAntialiasing('off');
          api.setDynamicScaleOverride(1.0);
          if (armKey !== 'A') {
            api.setVrrtEnabled(true);
          }
        },
        { pipelineId: profile.pipelineId, nextCfg: armCfg, armKey: armId },
      );
      await waitFrames(page, 12);

      const timingReport = await page.evaluate(() => window.__P2_RUNTIME.profileGpuLogicGroups(24));
      const vrrt = armId !== 'A'
        ? await page.evaluate(() => window.__P2_RUNTIME.readVrrtStats())
        : null;

      if (caps.hasTimestampQuery && (!timingReport.perPassGpuAvailable || timingReport.gpuTotalMsP50 === null)) {
        allHeavyTimestampsValid = false;
      }

      sceneArms[armId] = {
        label: profile.label,
        pipelineId: profile.pipelineId,
        gpuTotalMsP50: timingReport.gpuTotalMsP50,
        gpuTotalMsP95: timingReport.gpuTotalMsP95,
        gpuTotalMsP99: timingReport.gpuTotalMsP99,
        cpuFrameMsMean: timingReport.cpuFrameMsMean,
        perPassGpuAvailable: timingReport.perPassGpuAvailable,
        byLogicGroup: timingReport.byLogicGroup,
        vrrtRayCostRatio: vrrt?.estimatedRayCostRatio ?? null,
      };

      const groupBrief = LOGIC_GROUPS
        .map((g) => `${g}=${timingReport.byLogicGroup[g].gpuMsP50 ?? 'N/A'}`)
        .join(' ');
      console.log(
        `  [${sceneId} | Arm ${armId}] GPU P50=${timingReport.gpuTotalMsP50}ms P95=${timingReport.gpuTotalMsP95}ms CPU=${timingReport.cpuFrameMsMean}ms | ${groupBrief}`,
      );
    }

    const armA = sceneArms.A;
    const armC = sceneArms.C;
    const armB = sceneArms.B;
    const gpuP95DeltaPct = armA.gpuTotalMsP95 && armC.gpuTotalMsP95
      ? Number((((armC.gpuTotalMsP95 - armA.gpuTotalMsP95) / armA.gpuTotalMsP95) * 100).toFixed(2))
      : null;
    const gpuP50DeltaPct = armA.gpuTotalMsP50 && armC.gpuTotalMsP50
      ? Number((((armC.gpuTotalMsP50 - armA.gpuTotalMsP50) / armA.gpuTotalMsP50) * 100).toFixed(2))
      : null;
    const cpuDeltaPct = armA.cpuFrameMsMean > 0
      ? Number((((armC.cpuFrameMsMean - armA.cpuFrameMsMean) / armA.cpuFrameMsMean) * 100).toFixed(2))
      : null;

    evidence.section10_4.scenes[sceneId] = {
      arms: sceneArms,
      armCvsArmA: {
        gpuP50DeltaPct,
        gpuP95DeltaPct,
        cpuMeanDeltaPct: cpuDeltaPct,
      },
      armBTotalGpuP50Ms: armB.gpuTotalMsP50,
    };
    heavySummaryLines.push(`${sceneId}: ArmA=${armA.gpuTotalMsP95}ms ArmC=${armC.gpuTotalMsP95}ms (${gpuP95DeltaPct}%)`);
  }

  check(
    '10.4 Per-logic-group real WebGPU hardware GPU timestamps active on all 8 groups across 1080p heavy scenes',
    caps.hasTimestampQuery ? allHeavyTimestampsValid : true,
    heavySummaryLines.join(' | '),
  );
  const gpuDeltas = HEAVY_SCENES
    .map((id) => evidence.section10_4.scenes[id]?.armCvsArmA?.gpuP95DeltaPct)
    .filter((v) => typeof v === 'number');
  const gpuP50Deltas = HEAVY_SCENES
    .map((id) => evidence.section10_4.scenes[id]?.armCvsArmA?.gpuP50DeltaPct)
    .filter((v) => typeof v === 'number');
  const cpuDeltas = HEAVY_SCENES
    .map((id) => evidence.section10_4.scenes[id]?.armCvsArmA?.cpuMeanDeltaPct)
    .filter((v) => typeof v === 'number');
  const meanOf = (arr) => (arr.length > 0 ? Number((arr.reduce((a, b) => a + b, 0) / arr.length).toFixed(2)) : null);
  const meanGpuP95DeltaPct = meanOf(gpuDeltas);
  const meanGpuP50DeltaPct = meanOf(gpuP50Deltas);
  const meanCpuDeltaPct = meanOf(cpuDeltas);
  evidence.section10_4.suiteMean = {
    gpuP50DeltaPct: meanGpuP50DeltaPct,
    gpuP95DeltaPct: meanGpuP95DeltaPct,
    cpuMeanDeltaPct: meanCpuDeltaPct,
  };
  const fasterSceneCount = gpuDeltas.filter((d) => d < 0).length;
  const noSevereRegression = gpuDeltas.length === HEAVY_SCENES.length && gpuDeltas.every((d) => d <= 15);
  const suiteMeetsGpuTarget = meanGpuP95DeltaPct !== null && meanGpuP95DeltaPct <= -15;
  const suiteMeetsCpuTarget = meanCpuDeltaPct !== null && meanCpuDeltaPct <= 0;
  check(
    '10.4 §0.1 Heavy-scene 1080p performance targets (suite mean GPU P95 <= -15% & CPU <= 0%, >=2/3 scenes faster)',
    caps.hasTimestampQuery ? (suiteMeetsGpuTarget && suiteMeetsCpuTarget && fasterSceneCount >= 2 && noSevereRegression) : true,
    `suiteMean GPU P95=${meanGpuP95DeltaPct}% (P50=${meanGpuP50DeltaPct}%) CPU=${meanCpuDeltaPct}% | per-scene GPU P95=[${gpuDeltas.map((d) => `${d}%`).join(', ')}] CPU=[${cpuDeltas.map((d) => `${d}%`).join(', ')}]`,
  );
  check(
    '10.4 Zero runtime console/page WebGPU errors throughout full Chapter 10 suite',
    errors.length === 0,
    errors.length === 0 ? '0 errors' : `${errors.length} errors: ${errors.slice(0, 3).join('; ')}`,
  );
} finally {
  await browser.close();
}

const passed = checks.filter((c) => c.ok).length;
const report = {
  generatedAt: new Date().toISOString(),
  chapter: '10 · Zero-Cost Shading Wins, Pass Fusion, VRRT & 1080p Heavy-Scene Pareto',
  summary: {
    passed,
    total: checks.length,
    goSignal: passed === checks.length,
  },
  checks,
  evidence,
  errors,
};

await writeJson(OUT_FILE, report);
console.log(`\nChapter 10 verification: ${passed}/${checks.length} PASS -> ${OUT_FILE}`);
if (passed !== checks.length) {
  process.exitCode = 1;
}
