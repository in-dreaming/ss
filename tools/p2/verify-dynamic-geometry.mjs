import { mkdir } from 'node:fs/promises';
import path from 'node:path';
import { ROOT, writeJson } from '../cook/util.mjs';
import { openRuntime, captureCanvas, diff } from './feature-probe.mjs';

/**
 * Chapter 7 (§7.1 & §7.2) Dynamic Geometry Motion Contract & GPU-Driven
 * Culling / Prev-Frame Hi-Z Occlusion / 3-Tier LOD Indirect Draw acceptance harness.
 *
 * Run against a live Vite server (`pnpm dev` on port 5189):
 *   pnpm verify:dynamic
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
    const api = window.__P2_RUNTIME;
    if (api.status().paused) {
      for (let i = 0; i < count; i += 1) {
        const prev = api.status().frameIndex;
        api.stepFrame();
        while (api.status().frameIndex === prev) {
          await new Promise((r) => requestAnimationFrame(r));
        }
      }
      return;
    }
    const start = api.status().frameIndex;
    while (api.status().frameIndex < start + count) {
      await new Promise((r) => requestAnimationFrame(r));
    }
  }, n);
}

async function stepOne(page) {
  await page.evaluate(async () => {
    const api = window.__P2_RUNTIME;
    const prev = api.status().frameIndex;
    api.stepFrame();
    while (api.status().frameIndex === prev) {
      await new Promise((r) => requestAnimationFrame(r));
    }
  });
}

async function setCamera(page, position, target, fovDegrees = 45, preserveHistory = false) {
  await page.evaluate(([pos, tgt, fov, preserve]) => {
    window.__P2_RUNTIME.setCamera(
      { position: pos, target: tgt, fovDegrees: fov, near: 0.05, far: 120 },
      { preserveHistory: preserve },
    );
  }, [position, target, fovDegrees, preserveHistory]);
}

async function patchConfig(page, section, patch) {
  await page.evaluate(([sec, p]) => {
    const api = window.__P2_RUNTIME;
    const cfg = api.getConfig();
    api.setConfig({ ...cfg, [sec]: { ...cfg[sec], ...p } });
  }, [section, patch]);
}

function maxAbsRG(stats) {
  return Math.max(
    Math.abs(stats.min[0]),
    Math.abs(stats.max[0]),
    Math.abs(stats.min[1]),
    Math.abs(stats.max[1]),
  );
}

await mkdir(CAPTURES, { recursive: true });
const { browser, page, errors } = await openRuntime({ viewport: { width: 1280, height: 720 } });

try {
  // -------------------------------------------------------------------------
  // 0. Load `t07_dynamic_geometry_lab` and capture full overview
  // -------------------------------------------------------------------------
  await page.evaluate(() => window.__P2_RUNTIME.setScene('t07_dynamic_geometry_lab'));
  await page.waitForFunction(
    () => window.__P2_RUNTIME.status().log.some((l) => l.startsWith('scene ready: t07_dynamic_geometry_lab')),
    undefined,
    { timeout: 60_000 },
  );
  await waitFrames(page, 18);

  const overviewPng = path.join(CAPTURES, 't07_overview.png');
  await captureCanvas(page, overviewPng);

  const initMotionStats = await page.evaluate(() => window.__P2_RUNTIME.readDynamicMotionStats());
  const initDemoState = await page.evaluate(() => window.__P2_RUNTIME.getDynamicDemoState());
  const initFinal = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('FinalHDR'));
  const initVel = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('VelocityBuffer'));
  evidence.initMotionStats = initMotionStats;
  evidence.initDemoState = initDemoState;
  evidence.initFinal = initFinal;
  evidence.initVel = initVel;

  check(
    '§7.1 scene registers Skinned + Morph + Instanced + Batched meshes',
    initMotionStats.skinnedCount >= 2
      && initMotionStats.morphCount >= 1
      && initMotionStats.instancedCount >= 1
      && initMotionStats.batchedCount >= 1,
    `skinned=${initMotionStats.skinnedCount} morph=${initMotionStats.morphCount} instanced=${initMotionStats.instancedCount} batched=${initMotionStats.batchedCount}`,
  );
  check(
    '§7.1.1 dual SkinnedMesh Foxes share the exact same material instance',
    initDemoState?.foxSharedMaterial === true,
    `foxSharedMaterial=${String(initDemoState?.foxSharedMaterial)}`,
  );
  check(
    '§7 overview FinalHDR & VelocityBuffer NaN/Inf-free',
    initFinal.nanCount === 0 && initFinal.infCount === 0 && initVel.nanCount === 0 && initVel.infCount === 0,
    `finalNaN=${initFinal.nanCount} velNaN=${initVel.nanCount} velMaxAbs=${maxAbsRG(initVel).toFixed(5)}`,
  );

  // Capture VelocityBuffer debug view for visual inspection
  await page.evaluate(() => window.__P2_RUNTIME.setDebugSignal('VelocityBuffer'));
  await waitFrames(page, 4);
  const velDebugPng = path.join(CAPTURES, 't07_velocity_debug.png');
  await captureCanvas(page, velDebugPng);
  await page.evaluate(() => window.__P2_RUNTIME.setDebugSignal(null));
  await waitFrames(page, 4);

  // -------------------------------------------------------------------------
  // 1. §7.1.1 Dual Shared-Material SkinnedMesh Foxes: Zero Cross-Talk & Pause
  // -------------------------------------------------------------------------
  await page.evaluate(() => window.__P2_RUNTIME.setPaused(true));
  await page.evaluate(() => window.__P2_RUNTIME.setDynamicDemoState({
    foxAPaused: false,
    foxBPaused: true,
    morphPaused: true,
    instancedPaused: true,
    batchedPaused: true,
  }));

  // Tight close-up on Fox A ONLY (moving; camera straight-on narrow FOV=18 so Fox B is 100% outside frame)
  await setCamera(page, [-2.95, 0.85, 2.55], [-2.95, 0.72, 1.0], 18);
  await stepOne(page);
  await stepOne(page);
  await stepOne(page);
  const foxAMovingG3 = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('GBuffer#3'));
  const foxAMovingVel = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('VelocityBuffer'));

  // Tight close-up on Fox B ONLY (paused, SHARING Fox A's material; narrow FOV=18 so Fox A is 100% outside frame)
  await setCamera(page, [-1.55, 0.85, 2.55], [-1.55, 0.72, 1.0], 18);
  await stepOne(page);
  await stepOne(page);
  await stepOne(page);
  const foxBPausedG3 = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('GBuffer#3'));
  const foxBPausedVel = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('VelocityBuffer'));

  // Flip roles: pause Fox A, resume Fox B!
  await page.evaluate(() => window.__P2_RUNTIME.setDynamicDemoState({
    foxAPaused: true,
    foxBPaused: false,
  }));
  await stepOne(page);
  await stepOne(page);
  const foxBMovingG3 = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('GBuffer#3'));

  await setCamera(page, [-2.95, 0.85, 2.55], [-2.95, 0.72, 1.0], 18);
  await stepOne(page);
  await stepOne(page);
  const foxAPausedG3 = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('GBuffer#3'));

  evidence.foxCrossTalk = {
    foxAMovingG3Max: maxAbsRG(foxAMovingG3),
    foxAMovingVelMax: maxAbsRG(foxAMovingVel),
    foxBPausedG3Max: maxAbsRG(foxBPausedG3),
    foxBPausedVelMax: maxAbsRG(foxBPausedVel),
    foxBMovingG3Max: maxAbsRG(foxBMovingG3),
    foxAPausedG3Max: maxAbsRG(foxAPausedG3),
  };

  check(
    '§7.1.1 SkinnedMesh Fox A emits strong signed bone motion in G3 & VelocityBuffer',
    maxAbsRG(foxAMovingG3) > 0.002 && maxAbsRG(foxAMovingVel) > 0.002,
    `foxA G3max=${maxAbsRG(foxAMovingG3).toFixed(5)} Velmax=${maxAbsRG(foxAMovingVel).toFixed(5)}`,
  );
  check(
    '§7.1.1 Shared-material SkinnedMesh Fox B (paused) has ZERO velocity cross-talk from moving Fox A',
    maxAbsRG(foxBPausedG3) < 1e-4 && maxAbsRG(foxBPausedVel) < 1e-4,
    `foxB(paused) G3max=${maxAbsRG(foxBPausedG3).toFixed(6)} Velmax=${maxAbsRG(foxBPausedVel).toFixed(6)}`,
  );
  check(
    '§7.1.1 Pausing Fox A zeroes its velocity while resuming Fox B activates Fox B motion',
    maxAbsRG(foxAPausedG3) < 1e-4 && maxAbsRG(foxBMovingG3) > 0.002,
    `foxA(paused)=${maxAbsRG(foxAPausedG3).toFixed(6)} foxB(moving)=${maxAbsRG(foxBMovingG3).toFixed(5)}`,
  );

  // -------------------------------------------------------------------------
  // 2. §7.1.2 8-Target Morph Mesh (`MorphStressTest` equivalent)
  // -------------------------------------------------------------------------
  await page.evaluate(() => window.__P2_RUNTIME.setDynamicDemoState({
    foxAPaused: true,
    foxBPaused: true,
    morphPaused: false,
    instancedPaused: true,
    batchedPaused: true,
  }));
  await setCamera(page, [0.0, 1.15, 2.55], [0.0, 1.08, 1.0], 42);
  await stepOne(page);
  await stepOne(page);
  await stepOne(page);
  const morphMovingG3 = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('GBuffer#3'));
  const morphMovingVel = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('VelocityBuffer'));

  await page.evaluate(() => window.__P2_RUNTIME.setDynamicDemoState({ morphPaused: true }));
  await stepOne(page);
  await stepOne(page);
  const morphPausedG3 = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('GBuffer#3'));

  evidence.morphMotion = {
    movingG3Min: morphMovingG3.min.slice(0, 2),
    movingG3Max: morphMovingG3.max.slice(0, 2),
    movingVelMax: maxAbsRG(morphMovingVel),
    pausedG3Max: maxAbsRG(morphPausedG3),
  };

  check(
    '§7.1.2 8-target Morph mesh produces non-zero signed per-vertex UV motion',
    maxAbsRG(morphMovingG3) > 0.0015 && maxAbsRG(morphMovingVel) > 0.0015 && morphMovingG3.nanCount === 0,
    `G3 range=[${morphMovingG3.min[0].toFixed(4)}..${morphMovingG3.max[0].toFixed(4)}, ${morphMovingG3.min[1].toFixed(4)}..${morphMovingG3.max[1].toFixed(4)}]`,
  );
  check(
    '§7.1.2 Pausing Morph weights zeroes per-pixel velocity',
    maxAbsRG(morphPausedG3) < 1e-4,
    `paused G3max=${maxAbsRG(morphPausedG3).toFixed(6)}`,
  );

  // -------------------------------------------------------------------------
  // 3. §7.1.3 InstancedMesh & BatchedMesh: Stable EntityId + Reactive Reset
  // -------------------------------------------------------------------------
  await page.evaluate(() => window.__P2_RUNTIME.setDynamicDemoState({
    morphPaused: true,
    instancedPaused: false,
    batchedPaused: true,
  }));
  await setCamera(page, [2.0, 1.0, 2.9], [2.0, 0.9, 0.92], 42);
  await stepOne(page);
  await stepOne(page);
  await stepOne(page);
  const instNormalG3 = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('GBuffer#3'));
  const instNormalVel = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('VelocityBuffer'));

  // Trigger mid-array deletion + compaction + brand-new entityId spawn
  await page.evaluate(() => window.__P2_RUNTIME.setDynamicDemoState({ triggerInstancedCompaction: true }));
  await stepOne(page);
  const instCompactedStats = await page.evaluate(() => window.__P2_RUNTIME.readDynamicMotionStats());
  const instCompactedVel = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('VelocityBuffer'));

  // Next frame after compaction should clear Reactive bit automatically
  await stepOne(page);
  const instAfterVel = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('VelocityBuffer'));

  evidence.instancedMotion = {
    normalG3Max: maxAbsRG(instNormalG3),
    normalReactiveMax: instNormalVel.max[2],
    compactedReactiveCount: instCompactedStats.reactiveInstanceCount,
    compactedReactiveMax: instCompactedVel.max[2],
    compactedVelMaxRG: maxAbsRG(instCompactedVel),
    afterReactiveMax: instAfterVel.max[2],
  };

  check(
    '§7.1.3 InstancedMesh emits accurate per-instance UV velocity (non-reactive during smooth motion)',
    maxAbsRG(instNormalG3) > 0.002 && instNormalVel.max[2] < 0.1,
    `G3max=${maxAbsRG(instNormalG3).toFixed(5)} reactiveMax=${instNormalVel.max[2].toFixed(3)}`,
  );
  check(
    '§7.1.3 InstancedMesh compaction + new entityId spawn triggers Reactive reset (VelocityBuffer.b >= 0.85) without spike',
    instCompactedStats.reactiveInstanceCount >= 1
      && instCompactedVel.max[2] >= 0.85
      && maxAbsRG(instCompactedVel) < 0.15
      && instAfterVel.max[2] < 0.1,
    `reactiveCount=${instCompactedStats.reactiveInstanceCount} velB(spawn)=${instCompactedVel.max[2].toFixed(3)} velB(next)=${instAfterVel.max[2].toFixed(3)} velRGMax=${maxAbsRG(instCompactedVel).toFixed(4)}`,
  );

  // BatchedMesh close-up
  await page.evaluate(() => window.__P2_RUNTIME.setDynamicDemoState({
    instancedPaused: true,
    batchedPaused: false,
  }));
  await setCamera(page, [3.43, 1.05, 2.8], [3.43, 1.02, 0.92], 42);
  await stepOne(page);
  await stepOne(page);
  await stepOne(page);
  const batchNormalG3 = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('GBuffer#3'));
  const batchNormalVel = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('VelocityBuffer'));

  await page.evaluate(() => window.__P2_RUNTIME.setDynamicDemoState({ triggerBatchedRespawn: true }));
  await stepOne(page);
  const batchRespawnStats = await page.evaluate(() => window.__P2_RUNTIME.readDynamicMotionStats());
  const batchRespawnVel = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('VelocityBuffer'));

  evidence.batchedMotion = {
    normalG3Max: maxAbsRG(batchNormalG3),
    normalReactiveMax: batchNormalVel.max[2],
    respawnReactiveCount: batchRespawnStats.reactiveInstanceCount,
    respawnReactiveMax: batchRespawnVel.max[2],
  };

  check(
    '§7.1.3 BatchedMesh emits per-instance velocity and triggers Reactive reset on entity respawn',
    maxAbsRG(batchNormalG3) > 0.002
      && batchNormalVel.max[2] < 0.1
      && batchRespawnStats.reactiveInstanceCount >= 1
      && batchRespawnVel.max[2] >= 0.85,
    `G3max=${maxAbsRG(batchNormalG3).toFixed(5)} respawnReactiveCount=${batchRespawnStats.reactiveInstanceCount} velB=${batchRespawnVel.max[2].toFixed(3)}`,
  );

  // -------------------------------------------------------------------------
  // 4. §7.1 Simultaneous Camera + Dynamic Object Motion (No Double-Counting)
  // -------------------------------------------------------------------------
  await page.evaluate(() => window.__P2_RUNTIME.setDynamicDemoState({
    foxAPaused: false,
    foxBPaused: false,
    morphPaused: false,
    instancedPaused: false,
    batchedPaused: false,
  }));
  await setCamera(page, [0.0, 2.55, 7.6], [0.0, 1.2, -3.2], 54, false);
  await stepOne(page);
  await stepOne(page);
  // Pan camera smoothly (preserveHistory=true) while all dynamic objects move simultaneously
  await setCamera(page, [0.16, 2.55, 7.6], [0.16, 1.2, -3.2], 54, true);
  await stepOne(page);
  const simCamVel = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('VelocityBuffer'));
  evidence.simultaneousCamAndObjVel = simCamVel;
  check(
    '§7.1 Simultaneous camera + dynamic object motion stays finite and coherent (0 NaN, bounded signed UV)',
    simCamVel.nanCount === 0 && simCamVel.infCount === 0 && maxAbsRG(simCamVel) > 0.005 && maxAbsRG(simCamVel) < 0.5,
    `velMean=(${simCamVel.mean[0].toFixed(4)}, ${simCamVel.mean[1].toFixed(4)}) maxAbs=${maxAbsRG(simCamVel).toFixed(4)}`,
  );

  // -------------------------------------------------------------------------
  // 5. §7.2 GPU Compute Frustum + Prev-Frame Hi-Z Occlusion + 3-Tier LOD
  // -------------------------------------------------------------------------
  await page.evaluate(() => window.__P2_RUNTIME.setPaused(false));
  await setCamera(page, [0.0, 2.55, 7.6], [0.0, 1.2, -3.2], 54, false);
  // Pause animations during A/B culling screenshot diff so pixel diff reflects ONLY culling!
  await page.evaluate(() => window.__P2_RUNTIME.setDynamicDemoState({
    foxAPaused: true,
    foxBPaused: true,
    morphPaused: true,
    instancedPaused: true,
    batchedPaused: true,
  }));
  await patchConfig(page, 'culling', {
    enabled: true,
    frustumCulling: true,
    occlusionCulling: true,
    lodEnabled: true,
    lodBias: 1.0,
  });
  await waitFrames(page, 18);

  const cullFull = await page.evaluate(() => window.__P2_RUNTIME.readGpuCullingStats());
  const cullOccOnPng = path.join(CAPTURES, 't07_cull_occ_on.png');
  await captureCanvas(page, cullOccOnPng);

  // Turn OFF occlusionCulling -> hidden objects behind stone wall are drawn, but pixel output MUST match!
  await patchConfig(page, 'culling', { occlusionCulling: false });
  await waitFrames(page, 16);
  const cullNoOcc = await page.evaluate(() => window.__P2_RUNTIME.readGpuCullingStats());
  const cullOccOffPng = path.join(CAPTURES, 't07_cull_occ_off.png');
  await captureCanvas(page, cullOccOffPng);
  const occDiff = await diff(cullOccOnPng, cullOccOffPng);

  // Re-enable occlusion, sweep lodBias=2.0 (coarser) vs lodEnabled=false (all LOD0)
  await patchConfig(page, 'culling', { occlusionCulling: true, lodEnabled: true, lodBias: 2.0 });
  await waitFrames(page, 16);
  const cullBiasHigh = await page.evaluate(() => window.__P2_RUNTIME.readGpuCullingStats());

  await patchConfig(page, 'culling', { lodEnabled: false, lodBias: 1.0 });
  await waitFrames(page, 16);
  const cullLodOff = await page.evaluate(() => window.__P2_RUNTIME.readGpuCullingStats());

  // Disable culling completely -> P01c_GpuCull must be pruned from CompiledGraph!
  await patchConfig(page, 'culling', { enabled: false, lodEnabled: true });
  await waitFrames(page, 12);
  const graphCullOff = await page.evaluate(() => window.__P2_RUNTIME.status().graph?.passes.map((p) => p.id) ?? []);
  const cullDisabledPng = path.join(CAPTURES, 't07_cull_disabled.png');
  await captureCanvas(page, cullDisabledPng);

  // Re-enable default culling
  await patchConfig(page, 'culling', { enabled: true, frustumCulling: true, occlusionCulling: true, lodEnabled: true, lodBias: 1.0 });
  await waitFrames(page, 12);

  evidence.gpuCullingLab = {
    cullFull,
    cullNoOcc,
    occDiffMeanAbs: occDiff.meanAbsDiff,
    cullBiasHigh,
    cullLodOff,
    prunedP01cWhenDisabled: !graphCullOff.includes('P01c_GpuCull'),
  };

  check(
    '§7.2 GPU compute culling runs with 6-plane frustum + prev-frame ConservativeHiZ occlusion on scene meshes & crowd',
    cullFull.dispatchCount > 0
      && cullFull.hizValid === true
      && cullFull.meshTotal >= 25
      && cullFull.meshCulledFrustum >= 6
      && cullFull.meshCulledOcclusion >= 8
      && cullFull.crowdTotal === 72
      && cullFull.crowdCulledFrustum === 8
      && cullFull.crowdCulledOcclusion >= 10,
    `meshes=${cullFull.meshVisible}/${cullFull.meshTotal} (frust=${cullFull.meshCulledFrustum}, occ=${cullFull.meshCulledOcclusion}); crowd=${cullFull.crowdVisible}/${cullFull.crowdTotal} (frust=${cullFull.crowdCulledFrustum}, occ=${cullFull.crowdCulledOcclusion})`,
  );
  check(
    '§7.2 Prev-frame Hi-Z occlusion culling is strictly conservative (occ ON vs OFF raw canvas diff < 0.5/255)',
    cullNoOcc.meshCulledOcclusion === 0 && cullNoOcc.crowdCulledOcclusion === 0 && occDiff.meanAbsDiff < 0.5,
    `occOff=(mesh:${cullNoOcc.meshCulledOcclusion}, crowd:${cullNoOcc.crowdCulledOcclusion}) meanAbsDiff=${occDiff.meanAbsDiff.toFixed(4)}`,
  );
  check(
    '§7.2 3-tier LOD drawIndexedIndirect args match GPU atomic counts and respond monotonically to lodBias & lodEnabled',
    cullFull.lod0Count > 0
      && cullFull.lod1Count > 0
      && cullFull.lod2Count > 0
      && cullFull.lodIndirectArgs[0][1] === cullFull.lod0Count
      && cullFull.lodIndirectArgs[1][1] === cullFull.lod1Count
      && cullFull.lodIndirectArgs[2][1] === cullFull.lod2Count
      && cullBiasHigh.lod2Count > cullFull.lod2Count
      && cullLodOff.lod1Count === 0
      && cullLodOff.lod2Count === 0
      && cullLodOff.lod0Count === cullLodOff.crowdVisible,
    `default LOD=(${cullFull.lod0Count}/${cullFull.lod1Count}/${cullFull.lod2Count}) bias2.0=(${cullBiasHigh.lod0Count}/${cullBiasHigh.lod1Count}/${cullBiasHigh.lod2Count}) lodOff=(${cullLodOff.lod0Count}/${cullLodOff.lod1Count}/${cullLodOff.lod2Count})`,
  );
  check(
    '§7.2 Disabling culling.enabled prunes P01c_GpuCull cleanly from RenderGraph',
    !graphCullOff.includes('P01c_GpuCull'),
    `P01c_GpuCull active when disabled=${graphCullOff.includes('P01c_GpuCull')}`,
  );

  // -------------------------------------------------------------------------
  // 6. §7.2 Heavy Real-World Scene (`bistro_web`) GPU Indirect Culling Proof
  // -------------------------------------------------------------------------
  await page.evaluate(() => window.__P2_RUNTIME.setScene('bistro_web'));
  await page.waitForFunction(
    () => window.__P2_RUNTIME.status().log.some((l) => l.startsWith('scene ready: bistro_web')),
    undefined,
    { timeout: 120_000 },
  );
  await waitFrames(page, 20);

  const bistroCullOn = await page.evaluate(() => window.__P2_RUNTIME.readGpuCullingStats());
  const bistroFinal = await page.evaluate(() => window.__P2_RUNTIME.readSignalStats('FinalHDR'));
  const bistroOnPng = path.join(CAPTURES, 't07_bistro_cull_on.png');
  await captureCanvas(page, bistroOnPng);

  await patchConfig(page, 'culling', { enabled: false });
  await waitFrames(page, 14);
  const bistroOffPng = path.join(CAPTURES, 't07_bistro_cull_off.png');
  await captureCanvas(page, bistroOffPng);
  const bistroDiff = await diff(bistroOnPng, bistroOffPng);

  evidence.bistroGpuCull = {
    stats: bistroCullOn,
    finalNaN: bistroFinal.nanCount,
    cullOnVsOffMeanAbs: bistroDiff.meanAbsDiff,
  };

  check(
    '§7.2 Heavy scene (bistro_web) executes GPU compute frustum + Hi-Z occlusion culling via drawIndexedIndirect',
    bistroCullOn.meshTotal >= 100
      && bistroCullOn.meshVisible > 0
      && bistroCullOn.meshCulledFrustum > 0
      && bistroCullOn.meshCulledOcclusion > 0
      && bistroFinal.nanCount === 0,
    `bistro meshes=${bistroCullOn.meshVisible}/${bistroCullOn.meshTotal} (frust=${bistroCullOn.meshCulledFrustum}, occ=${bistroCullOn.meshCulledOcclusion}) NaN=${bistroFinal.nanCount}`,
  );
  check(
    '§7.2 Heavy scene (bistro_web) GPU culling matches unculled reference (raw canvas diff < 1.5/255)',
    bistroDiff.meanAbsDiff < 1.5,
    `bistro cull ON vs OFF meanAbsDiff=${bistroDiff.meanAbsDiff.toFixed(4)}`,
  );

  check(
    '§7 zero browser console / WebGPU validation / uncaught errors',
    errors.length === 0,
    errors.length === 0 ? '0 errors' : errors.join(' | '),
  );
} finally {
  await browser.close();
}

const passed = checks.filter((c) => c.ok).length;
const failed = checks.length - passed;
const report = {
  chapter: '7',
  timestamp: new Date().toISOString(),
  summary: { total: checks.length, passed, failed, ok: failed === 0 },
  checks,
  evidence,
};
await writeJson(path.join(OUT, 'dynamic-geometry-verification.json'), report);
console.log(`\nSUMMARY: ${passed}/${checks.length} passed (${failed} failed)`);
if (failed > 0) process.exit(1);
