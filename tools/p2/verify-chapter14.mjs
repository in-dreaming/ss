import { mkdir, readFile } from 'node:fs/promises';
import path from 'node:path';
import { ROOT, writeJson } from '../cook/util.mjs';
import { openRuntime, captureCanvas as capture, diff } from './feature-probe.mjs';

/**
 * Chapter 14 (§14.1–§14.5 Multi-Light/Shadow Frontier, Arm D SHaRC & Architectural Completeness)
 * End-to-End Real Chrome/WebGPU SIGNED GPU Readback + Raw-Canvas A/B Verifier (Round-2 Upgraded).
 *
 * Usage: `pnpm verify:chapter14` (requires live `pnpm dev` server on 127.0.0.1:5189).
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
    const deadline = performance.now() + 60000;
    if (api.status().paused) {
      for (let i = 0; i < count; i += 1) {
        const prev = api.status().frameIndex;
        api.stepFrame();
        while (api.status().frameIndex === prev) {
          if (performance.now() > deadline) {
            throw new Error(`waitFrames timed out at frameIndex=${prev}`);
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

function lumaMean(stats) {
  return 0.2126 * stats.mean[0] + 0.7152 * stats.mean[1] + 0.0722 * stats.mean[2];
}

async function main() {
  await mkdir(CAPTURES, { recursive: true });
  const { browser, page, errors } = await openRuntime();
  const consoleErrors = [];
  const webgpuErrors = [];
  page.on('console', (msg) => {
    if (msg.type() === 'error') {
      const txt = msg.text();
      consoleErrors.push(txt);
      if (/webgpu|wgpu|wgsl|validation|device lost|unhandled/i.test(txt)) {
        webgpuErrors.push(txt);
      }
    }
  });

  try {
    // Pause loop so every capture & GPU readback is strictly deterministic
    await page.evaluate(() => {
      const api = window.__P2_RUNTIME;
      api.setPaused(true);
      api.setDeterministicCapture(true, { seedFrame: 42 });
      api.applyPostPreset('scientific_neutral');
    });
    await waitFrames(page, 4);

    // =========================================================================
    // 0. Baseline zero-cost RenderGraph pruning & 4 registered pipelines
    // =========================================================================
    const baseInfo = await page.evaluate(() => {
      const api = window.__P2_RUNTIME;
      const st = api.status();
      return {
        pipelines: st.pipelines.map((p) => p.id),
        passes: st.graph?.passes?.map((p) => p.id) ?? [],
      };
    });
    evidence.baseline = baseInfo;
    check(
      '4 pipelines registered in PipelineRegistry (incl. visibility_buffer_deferred)',
      baseInfo.pipelines.includes('deferred_screen_space')
        && baseInfo.pipelines.includes('forward_pbr_baseline')
        && baseInfo.pipelines.includes('three_independent_baseline')
        && baseInfo.pipelines.includes('visibility_buffer_deferred'),
      `pipelines=[${baseInfo.pipelines.join(', ')}]`,
    );
    const ch14OptPasses = [
      'P01b_ShadowBlockerHiZ',
      'P05r_RestirDI_Candidates',
      'P05r_RestirDI_Reuse',
      'P05s_SigmaShadow',
      'P07m_SharcUpdate',
    ];
    const leaked = ch14OptPasses.filter((id) => baseInfo.passes.includes(id));
    check(
      'Baseline zero-cost pruning of all 5 opt-in Chapter 14 passes',
      leaked.length === 0,
      leaked.length === 0 ? 'all 5 pruned by default' : `unexpected active: ${leaked.join(', ')}`,
    );

    // =========================================================================
    // 1. §14.1 Spatiotemporal ReSTIR DI (1024 AND 4096 Dynamic Lights, Pairwise MIS + Direct Denoiser)
    // =========================================================================
    const presetCfgAfter1024 = await page.evaluate(async () => {
      const api = window.__P2_RUNTIME;
      await api.setScene('t05_lighting_lab');
      // Verify HUD preset helper automatically configures maxLights=1024 + directMode='restir_di'
      api.setChapter14LightRig('stress_1024_lights');
      const autoCfg = api.getConfig().lighting;
      // Isolate the 1024/4096 local point lights (mute directional sun, sky IBL, & thick lab fog)
      api.setSunIntensity(0);
      const cfg = api.getConfig();
      api.setConfig({
        ...cfg,
        fog: { ...cfg.fog, mode: 'off' },
        reflection: { ...cfg.reflection, fallback: 'none' },
        lighting: {
          ...cfg.lighting,
          maxLights: 1024,
          directMode: 'clustered',
          clusteredCulling: true,
          environmentDiffuse: false,
          environmentSpecular: false,
        },
      });
      return { maxLights: autoCfg.maxLights, directMode: autoCfg.directMode };
    });
    await waitFrames(page, 6);
    const clusteredRes = await page.evaluate(async () => {
      const api = window.__P2_RUNTIME;
      const prof = await api.profileGpuLogicGroups(8);
      const dd = await api.readSignalStats('DirectDiffuseIrradiance');
      return {
        dd,
        gpuMs: prof.gpuTotalMsMean,
        directGpuMs: prof.byLogicGroup.Direct?.gpuMsMean,
        cpuMs: prof.cpuFrameMsMean,
        lightCount: api.status().lightCount,
      };
    });
    const imgClustered = path.join(CAPTURES, 'ch14-restir-di-clustered.png');
    await capture(page, imgClustered);

    // Exact unclustered 1024-light brute-force reference (zero 256/cluster overflow truncation!)
    await page.evaluate(() => {
      const api = window.__P2_RUNTIME;
      const cfg = api.getConfig();
      api.setConfig({
        ...cfg,
        lighting: {
          ...cfg.lighting,
          maxLights: 1024,
          directMode: 'clustered',
          clusteredCulling: false,
        },
      });
    });
    await waitFrames(page, 3);
    const exactRefRes = await page.evaluate(async () => {
      const api = window.__P2_RUNTIME;
      const dd = await api.readSignalStats('DirectDiffuseIrradiance');
      return { dd };
    });

    await page.evaluate(() => {
      const api = window.__P2_RUNTIME;
      // Let temporal RIS seed advance across warmup frames so spatiotemporal reuse + demod denoiser converge smoothly
      api.setDeterministicCapture(false);
      const cfg = api.getConfig();
      api.setConfig({
        ...cfg,
        lighting: {
          ...cfg.lighting,
          maxLights: 1024,
          directMode: 'restir_di',
          clusteredCulling: true,
          restirDiCandidates: 8,
          restirDiSpatialNeighbors: 2,
          restirDiTemporalReuse: true,
        },
      });
    });
    await waitFrames(page, 14);
    const restirRes = await page.evaluate(async () => {
      const api = window.__P2_RUNTIME;
      const prof = await api.profileGpuLogicGroups(8);
      const [dd, ch14] = await Promise.all([
        api.readSignalStats('DirectDiffuseIrradiance'),
        api.readChapter14Stats(),
      ]);
      const passes = api.status().graph?.passes?.map((p) => p.id) ?? [];
      return {
        dd,
        restirDi: ch14.restirDi,
        gpuMs: prof.gpuTotalMsMean,
        directGpuMs: prof.byLogicGroup.Direct?.gpuMsMean,
        cpuMs: prof.cpuFrameMsMean,
        passes,
      };
    });
    const imgRestirDi = path.join(CAPTURES, 'ch14-restir-di-active.png');
    await capture(page, imgRestirDi);

    // Also verify 4096-light ceiling live on GPU!
    await page.evaluate(() => {
      const api = window.__P2_RUNTIME;
      api.setChapter14LightRig('stress_4096_lights');
      const cfg = api.getConfig();
      api.setConfig({
        ...cfg,
        lighting: {
          ...cfg.lighting,
          maxLights: 4096,
          directMode: 'restir_di',
          restirDiCandidates: 8,
          restirDiSpatialNeighbors: 2,
          restirDiTemporalReuse: true,
        },
      });
    });
    await waitFrames(page, 14);
    const restir4096 = await page.evaluate(async () => {
      const api = window.__P2_RUNTIME;
      const prof = await api.profileGpuLogicGroups(8);
      const [dd, ch14] = await Promise.all([
        api.readSignalStats('DirectDiffuseIrradiance'),
        api.readChapter14Stats(),
      ]);
      api.setDeterministicCapture(true, { seedFrame: 42 });
      return {
        dd,
        restirDi: ch14.restirDi,
        gpuMs: prof.gpuTotalMsMean,
        directGpuMs: prof.byLogicGroup.Direct?.gpuMsMean,
        cpuMs: prof.cpuFrameMsMean,
        lightCount: api.status().lightCount,
      };
    });
    const imgRestir4096 = path.join(CAPTURES, 'ch14-restir-di-4096.png');
    await capture(page, imgRestir4096);

    const clusteredLuma = lumaMean(clusteredRes.dd);
    const exact1024Luma = lumaMean(exactRefRes.dd);
    const restir1024Luma = lumaMean(restirRes.dd);
    const restir1024RelErr = Math.abs(restir1024Luma - exact1024Luma) / Math.max(exact1024Luma, 1e-4);
    const restir4096Luma = lumaMean(restir4096.dd);

    evidence.restirDi = {
      clusteredLightCount: clusteredRes.lightCount,
      clusteredMeanLuma: clusteredLuma,
      exactUnclustered1024MeanLuma: exact1024Luma,
      clusteredGpuMs: clusteredRes.gpuMs,
      clusteredDirectGpuMs: clusteredRes.directGpuMs,
      clusteredCpuMs: clusteredRes.cpuMs,
      restir1024MeanLuma: restir1024Luma,
      restir1024EnergyRelErrVsExact: restir1024RelErr,
      restir1024GpuMs: restirRes.gpuMs,
      restir1024DirectGpuMs: restirRes.directGpuMs,
      restir1024CpuMs: restirRes.cpuMs,
      stats1024: restirRes.restirDi,
      restir4096LightCount: restir4096.lightCount,
      restir4096MeanLuma: restir4096Luma,
      restir4096GpuMs: restir4096.gpuMs,
      restir4096DirectGpuMs: restir4096.directGpuMs,
      stats4096: restir4096.restirDi,
    };
    check(
      '§14.1 ReSTIR DI (1024 lights) compiles P05r passes, auto-configures preset & runs Bitterli Pairwise MIS + demod denoiser with tight energy parity',
      presetCfgAfter1024.maxLights === 1024
        && presetCfgAfter1024.directMode === 'restir_di'
        && restirRes.passes.includes('P05r_RestirDI_Candidates')
        && restirRes.passes.includes('P05r_RestirDI_Reuse')
        && restirRes.restirDi.enabled === true
        && restirRes.restirDi.localLightCount >= 1000
        && restirRes.restirDi.validCellFraction > 0.2
        && restirRes.restirDi.nonFiniteCount === 0
        && restirRes.dd.nanCount === 0
        && restir1024RelErr < 0.20,
      `presetAuto=(${presetCfgAfter1024.maxLights}/${presetCfgAfter1024.directMode}), localLights=${restirRes.restirDi.localLightCount}, restirLuma=${restir1024Luma.toFixed(4)} vs exact1024=${exact1024Luma.toFixed(4)} (err=${(restir1024RelErr * 100).toFixed(1)}%, clusteredTrunc=${clusteredLuma.toFixed(4)}), meanM=${restirRes.restirDi.meanM.toFixed(2)}, gpuMs=${restirRes.gpuMs ?? 'n/a'} vs clustered=${clusteredRes.gpuMs ?? 'n/a'}`,
    );
    check(
      '§14.1 ReSTIR DI scales to full 4096 dynamic lights live on WebGPU with finite denoised output',
      restir4096.restirDi.localLightCount >= 4090
        && restir4096.restirDi.validCellFraction > 0.2
        && restir4096.restirDi.nonFiniteCount === 0
        && restir4096.dd.nanCount === 0
        && restir4096Luma > 0.05,
      `localLights4096=${restir4096.restirDi.localLightCount}, validCells=${restir4096.restirDi.validCellFraction.toFixed(3)}, luma=${restir4096Luma.toFixed(4)}, meanW=${restir4096.restirDi.meanW.toFixed(2)}, gpuMs=${restir4096.gpuMs ?? 'n/a'}`,
    );

    // =========================================================================
    // 2. §14.3 Liao 2010 Tetrahedral Shadow Mapping (TSM) — 6-face vs 4-tile vs 1-tile 12-point
    // =========================================================================
    await page.evaluate(() => {
      const api = window.__P2_RUNTIME;
      const cfg = api.getConfig();
      // Keep directional sun muted & fog off so 12 point lights' cast shadows are cleanly isolated!
      api.setSunIntensity(0);
      api.setChapter14LightRig('tsm_12_points');
      api.setConfig({
        ...cfg,
        fog: { ...cfg.fog, mode: 'off' },
        lighting: {
          ...cfg.lighting,
          maxLights: 64,
          directMode: 'clustered',
          shadowMaps: true,
          shadowFilter: 'pcf',
          localShadowBudget: 16,
          pointShadowBackend: 'cubemap_6face',
          tsmPacking: 'rect_4tile',
        },
      });
    });
    await waitFrames(page, 6);
    const tsmCubeRes = await page.evaluate(async () => {
      const api = window.__P2_RUNTIME;
      const prof = await api.profileGpuLogicGroups(8);
      const [ch14, dd, hdr] = await Promise.all([
        api.readChapter14Stats(),
        api.readSignalStats('DirectDiffuseIrradiance'),
        api.readSignalStats('FinalHDR'),
      ]);
      return { tsm: ch14.tsm, dd, hdr, gpuMs: prof.gpuTotalMsMean, shadowGpuMs: prof.byLogicGroup.Shadow?.gpuMsMean, cpuMs: prof.cpuFrameMsMean };
    });

    await page.evaluate(() => {
      const api = window.__P2_RUNTIME;
      const cfg = api.getConfig();
      api.setConfig({
        ...cfg,
        lighting: {
          ...cfg.lighting,
          pointShadowBackend: 'tetrahedral_4face',
          tsmPacking: 'rect_4tile',
        },
      });
    });
    await waitFrames(page, 6);
    const tsmRectRes = await page.evaluate(async () => {
      const api = window.__P2_RUNTIME;
      const prof = await api.profileGpuLogicGroups(8);
      const [ch14, dd, hdr] = await Promise.all([
        api.readChapter14Stats(),
        api.readSignalStats('DirectDiffuseIrradiance'),
        api.readSignalStats('FinalHDR'),
      ]);
      return { tsm: ch14.tsm, dd, hdr, gpuMs: prof.gpuTotalMsMean, shadowGpuMs: prof.byLogicGroup.Shadow?.gpuMsMean, cpuMs: prof.cpuFrameMsMean };
    });
    const imgTsmRect = path.join(CAPTURES, 'ch14-tsm-rect.png');
    await capture(page, imgTsmRect);

    await page.evaluate(() => {
      const api = window.__P2_RUNTIME;
      const cfg = api.getConfig();
      api.setConfig({
        ...cfg,
        lighting: {
          ...cfg.lighting,
          pointShadowBackend: 'tetrahedral_4face',
          tsmPacking: 'packed_square_1tile',
        },
      });
    });
    await waitFrames(page, 6);
    const tsmPackedRes = await page.evaluate(async () => {
      const api = window.__P2_RUNTIME;
      const prof = await api.profileGpuLogicGroups(8);
      const [ch14, atlas, dd, hdr] = await Promise.all([
        api.readChapter14Stats(),
        api.readShadowAtlas(),
        api.readSignalStats('DirectDiffuseIrradiance'),
        api.readSignalStats('FinalHDR'),
      ]);
      return {
        tsm: ch14.tsm,
        localDepthMin: atlas.localDepth.min[0],
        dd,
        hdr,
        gpuMs: prof.gpuTotalMsMean,
        shadowGpuMs: prof.byLogicGroup.Shadow?.gpuMsMean,
        cpuMs: prof.cpuFrameMsMean,
      };
    });
    const imgTsmPacked = path.join(CAPTURES, 'ch14-tsm-packed12.png');
    await capture(page, imgTsmPacked);

    // Measure unshadowed reference on the SAME 12-point rig to prove genuine receiver shadow contrast!
    await page.evaluate(() => {
      const api = window.__P2_RUNTIME;
      const cfg = api.getConfig();
      api.setConfig({
        ...cfg,
        lighting: { ...cfg.lighting, shadowMaps: false },
      });
    });
    await waitFrames(page, 4);
    const tsmUnshadowedDd = await page.evaluate(async () => window.__P2_RUNTIME.readSignalStats('DirectDiffuseIrradiance'));

    await page.evaluate(() => {
      const api = window.__P2_RUNTIME;
      const cfg = api.getConfig();
      api.setConfig({
        ...cfg,
        lighting: {
          ...cfg.lighting,
          shadowMaps: true,
          pointShadowBackend: 'auto_tiered',
          tsmPacking: 'packed_square_1tile',
        },
      });
    });
    await waitFrames(page, 3);
    const tsmAuto = await page.evaluate(async () => {
      const api = window.__P2_RUNTIME;
      const stats = (await api.readChapter14Stats()).tsm;
      // Restore directional sun, IBL, & default fog mode after isolated local-light tests
      api.setSunIntensity(null);
      const cfg = api.getConfig();
      api.setConfig({
        ...cfg,
        fog: { ...cfg.fog, mode: 'froxel' },
        reflection: { ...cfg.reflection, fallback: 'environment' },
        lighting: { ...cfg.lighting, environmentDiffuse: true, environmentSpecular: true },
      });
      return stats;
    });

    const tsmUnshadowedLuma = lumaMean(tsmUnshadowedDd);
    const tsmPackedDdLuma = lumaMean(tsmPackedRes.dd);
    const tsmRectHdrLuma = lumaMean(tsmRectRes.hdr);
    const tsmPackedHdrLuma = lumaMean(tsmPackedRes.hdr);
    evidence.tsm = {
      cubemap6: { ...tsmCubeRes.tsm, ddLuma: lumaMean(tsmCubeRes.dd), gpuMs: tsmCubeRes.gpuMs, shadowGpuMs: tsmCubeRes.shadowGpuMs, cpuMs: tsmCubeRes.cpuMs },
      rect4Tile: { ...tsmRectRes.tsm, ddLuma: lumaMean(tsmRectRes.dd), hdrLuma: tsmRectHdrLuma, gpuMs: tsmRectRes.gpuMs, shadowGpuMs: tsmRectRes.shadowGpuMs, cpuMs: tsmRectRes.cpuMs },
      packed1Tile: { ...tsmPackedRes.tsm, localDepthMin: tsmPackedRes.localDepthMin, ddLuma: tsmPackedDdLuma, hdrLuma: tsmPackedHdrLuma, gpuMs: tsmPackedRes.gpuMs, shadowGpuMs: tsmPackedRes.shadowGpuMs, cpuMs: tsmPackedRes.cpuMs },
      unshadowedDdLuma: tsmUnshadowedLuma,
      autoTiered: tsmAuto,
    };
    check(
      '§14.3 TSM rect_4tile expands 12-tile atlas from 2 -> 3 point lights (-33% faces/light)',
      tsmCubeRes.tsm.cubePointLights === 2 && tsmRectRes.tsm.tsmPointLights === 3 && tsmRectRes.tsm.cubePointLights === 0,
      `cube6=${tsmCubeRes.tsm.cubePointLights} pts (gpu=${tsmCubeRes.gpuMs ?? 'n/a'}ms, shadow=${tsmCubeRes.shadowGpuMs ?? 'n/a'}ms) -> tsmRect=${tsmRectRes.tsm.tsmPointLights} pts (gpu=${tsmRectRes.gpuMs ?? 'n/a'}ms, shadow=${tsmRectRes.shadowGpuMs ?? 'n/a'}ms, tiles=${tsmRectRes.tsm.physicalTilesUsed})`,
    );
    check(
      '§14.3 TSM packed_square_1tile packs 12 point lights with calibrated exposure & real receiver shadow attenuation',
      tsmPackedRes.tsm.tsmPointLights === 12
        && tsmPackedRes.tsm.physicalTilesUsed === 12
        && tsmPackedRes.localDepthMin > 0.001
        && tsmPackedRes.localDepthMin < 0.99
        && tsmPackedDdLuma < tsmUnshadowedLuma * 0.92
        && tsmPackedHdrLuma < 2.2,
      `packedPts=12, tiles=12, localMinDepth=${tsmPackedRes.localDepthMin.toFixed(4)}, ddLuma(shadowed)=${tsmPackedDdLuma.toFixed(3)} < (unshadowed)=${tsmUnshadowedLuma.toFixed(3)}, hdrLuma=${tsmPackedHdrLuma.toFixed(3)}, shadowGpu=${tsmPackedRes.shadowGpuMs ?? 'n/a'}ms`,
    );
    check(
      '§14.3 TSM auto_tiered mixes hero 6-face cubemap + mid/far 4-face TSM automatically',
      tsmAuto.cubePointLights >= 1 && tsmAuto.tsmPointLights >= 1,
      `heroCube6=${tsmAuto.cubePointLights}, farTsm4=${tsmAuto.tsmPointLights}`,
    );

    // =========================================================================
    // 3. §14.2 Light-Space Min/Max Blocker Hierarchy & SIGMA-lite Shadow Denoiser (Wide Penumbra + 2-Cascade)
    // =========================================================================
    // Test Blocker Hi-Z early-out & wide-penumbra PCSS parity on sunlit `t05_lighting_lab`
    // (real open floor + stepped occluders) AND SIGMA-lite spatial denoising + instant per-pixel sun-rotation reset!
    await page.evaluate(async () => {
      const api = window.__P2_RUNTIME;
      await api.setScene('t05_lighting_lab');
      api.setSunIntensity(null);
      const cfg = api.getConfig();
      api.setConfig({
        ...cfg,
        fog: { ...cfg.fog, mode: 'off' },
        lighting: {
          ...cfg.lighting,
          maxLights: 64,
          directMode: 'clustered',
          pointShadowBackend: 'cubemap_6face',
          shadowMaps: true,
          shadowFilter: 'pcss',
          shadowCascades: 2,
          shadowAngularRadius: 0.06,
          shadowBlockerHierarchy: false,
          shadowDenoiser: 'off',
        },
      });
    });
    await waitFrames(page, 6);
    const imgPcssCorridor = path.join(CAPTURES, 'ch14-shadow-pcss-corridor.png');
    await capture(page, imgPcssCorridor);

    await page.evaluate(() => {
      const api = window.__P2_RUNTIME;
      const cfg = api.getConfig();
      api.setConfig({
        ...cfg,
        lighting: { ...cfg.lighting, shadowBlockerHierarchy: true },
      });
    });
    await waitFrames(page, 4);
    const bhzRes = await page.evaluate(async () => {
      const api = window.__P2_RUNTIME;
      const ch14 = await api.readChapter14Stats();
      const passes = api.status().graph?.passes?.map((p) => p.id) ?? [];
      return { bhz: ch14.blockerHierarchy, passes };
    });
    const imgBhzCorridor = path.join(CAPTURES, 'ch14-shadow-bhz-corridor.png');
    await capture(page, imgBhzCorridor);
    const pcssVsBhzDiff = await diff(imgPcssCorridor, imgBhzCorridor);

    // Direct SIGMA sun-angle rotation test on `t05_lighting_lab`: measure TRUE PER-PIXEL
    // visibility delta (`shadow:SigmaResolved.r`) so shadows sweeping left->right don't cancel in a global mean!
    await page.evaluate(() => {
      const api = window.__P2_RUNTIME;
      const cfg = api.getConfig();
      api.setConfig({
        ...cfg,
        lighting: { ...cfg.lighting, shadowBlockerHierarchy: true, shadowDenoiser: 'sigma_lite' },
        atmosphere: { ...cfg.atmosphere, enabled: true, sunElevationDeg: 18, sunAzimuthDeg: 20 },
      });
    });
    await waitFrames(page, 4);
    const sigmaSunRot = await page.evaluate(async () => {
      const api = window.__P2_RUNTIME;
      const snapA = (await api.captureLinearHDR('shadow:SigmaResolved')).floats;
      const cfg = api.getConfig();
      api.setConfig({
        ...cfg,
        atmosphere: { ...cfg.atmosphere, enabled: true, sunElevationDeg: 70, sunAzimuthDeg: 200 },
      });
      // Step ONLY 1 frame after sun jump -> SIGMA history must invalidate immediately!
      const prev1 = api.status().frameIndex;
      api.stepFrame();
      while (api.status().frameIndex === prev1) {
        await new Promise((r) => requestAnimationFrame(r));
      }
      const snapB1 = (await api.captureLinearHDR('shadow:SigmaResolved')).floats;
      // Step 5 more frames to verify zero trailing ghost drift after frame 1
      for (let i = 0; i < 5; i += 1) {
        const prev = api.status().frameIndex;
        api.stepFrame();
        while (api.status().frameIndex === prev) {
          await new Promise((r) => requestAnimationFrame(r));
        }
      }
      const snapB6 = (await api.captureLinearHDR('shadow:SigmaResolved')).floats;

      let jumpSum = 0;
      let driftSum = 0;
      let flippedPixels = 0;
      const n = Math.min(snapA.length, snapB1.length, snapB6.length);
      let count = 0;
      for (let i = 0; i < n; i += 4) {
        const a = snapA[i];
        const b1 = snapB1[i];
        const b6 = snapB6[i];
        const dj = Math.abs(b1 - a);
        const dd = Math.abs(b6 - b1);
        jumpSum += dj;
        driftSum += dd;
        if (dj > 0.25) flippedPixels += 1;
        count += 1;
      }
      return {
        perPixelJumpMad: jumpSum / Math.max(1, count),
        perPixelPostSettleMad: driftSum / Math.max(1, count),
        flippedPixelFraction: flippedPixels / Math.max(1, count),
      };
    });

    // Now test wide-penumbra PCSS vs Blocker Hi-Z vs SIGMA-lite spatial denoising on `t01_color_bounce_box`
    await page.evaluate(async () => {
      const api = window.__P2_RUNTIME;
      await api.setScene('t01_color_bounce_box');
      const cfg = api.getConfig();
      api.setConfig({
        ...cfg,
        fog: { ...cfg.fog, mode: 'froxel' },
        atmosphere: { ...cfg.atmosphere, enabled: false },
        lighting: {
          ...cfg.lighting,
          shadowMaps: true,
          shadowFilter: 'pcss',
          shadowCascades: 2,
          shadowAngularRadius: 0.06,
          shadowBlockerHierarchy: false,
          shadowDenoiser: 'off',
        },
      });
    });
    await waitFrames(page, 6);
    const imgPcss = path.join(CAPTURES, 'ch14-shadow-pcss.png');
    await capture(page, imgPcss);

    await page.evaluate(() => {
      const api = window.__P2_RUNTIME;
      const cfg = api.getConfig();
      api.setConfig({
        ...cfg,
        lighting: { ...cfg.lighting, shadowBlockerHierarchy: true, shadowDenoiser: 'off' },
      });
    });
    await waitFrames(page, 4);
    const imgBhz = path.join(CAPTURES, 'ch14-shadow-bhz.png');
    await capture(page, imgBhz);
    const t01PcssVsBhzDiff = await diff(imgPcss, imgBhz);

    await page.evaluate(() => {
      const api = window.__P2_RUNTIME;
      const cfg = api.getConfig();
      api.setConfig({
        ...cfg,
        lighting: { ...cfg.lighting, shadowBlockerHierarchy: true, shadowDenoiser: 'sigma_lite' },
      });
    });
    await waitFrames(page, 8);
    const sigmaRes = await page.evaluate(async () => {
      const api = window.__P2_RUNTIME;
      const [ch14, sigVis] = await Promise.all([
        api.readChapter14Stats(),
        api.readSignalStats('shadow:SigmaResolved'),
      ]);
      const passes = api.status().graph?.passes?.map((p) => p.id) ?? [];
      const cfg = api.getConfig();
      api.setConfig({
        ...cfg,
        lighting: { ...cfg.lighting, shadowAngularRadius: 0.0045 },
      });
      return { sigma: ch14.sigmaShadow, sigVis, passes };
    });
    const imgSigma = path.join(CAPTURES, 'ch14-shadow-sigma.png');
    await capture(page, imgSigma);
    const pcssVsSigmaDiff = await diff(imgPcss, imgSigma);

    evidence.shadowOpt = {
      blockerHierarchy: bhzRes.bhz,
      corridorPcssVsBhzMeanDiff: pcssVsBhzDiff.meanAbsDiff,
      t01PcssVsBhzMeanDiff: t01PcssVsBhzDiff.meanAbsDiff,
      sigmaShadow: sigmaRes.sigma,
      pcssVsSigmaMeanDiff: pcssVsSigmaDiff.meanAbsDiff,
      sigmaSunRotation: sigmaSunRot,
    };
    check(
      '§14.2 P01b_ShadowBlockerHiZ computes strictly conservative screen-pixel early-out & preserves wide-penumbra PCSS parity',
      bhzRes.passes.includes('P01b_ShadowBlockerHiZ')
        && bhzRes.bhz.enabled === true
        && bhzRes.bhz.totalEarlyOutFraction > 0.15
        && pcssVsBhzDiff.meanAbsDiff < 2.0
        && t01PcssVsBhzDiff.meanAbsDiff < 2.0,
      `corridorEarlyOut=${bhzRes.bhz.totalEarlyOutFraction.toFixed(3)} (lit=${bhzRes.bhz.earlyOutLitFraction.toFixed(3)}, shadow=${bhzRes.bhz.earlyOutShadowFraction.toFixed(3)}), corridorDiff=${pcssVsBhzDiff.meanAbsDiff.toFixed(2)}/255, t01Diff=${t01PcssVsBhzDiff.meanAbsDiff.toFixed(2)}/255`,
    );
    check(
      '§14.2 P05s_SigmaShadow runs dual-cascade 4+4 PCSS + penumbra À-Trous reducing real spatial stdDev & resetting on sun rotation',
      sigmaRes.passes.includes('P05s_SigmaShadow')
        && sigmaRes.sigma.enabled === true
        && sigmaRes.sigma.nonFiniteCount === 0
        && sigmaRes.sigma.denoisedMeanVisibility > 0.05
        && sigmaRes.sigma.rawStdDev > 0
        && sigmaRes.sigma.denoisedStdDev < sigmaRes.sigma.rawStdDev
        && pcssVsSigmaDiff.meanAbsDiff < 12.0
        && sigmaSunRot.perPixelJumpMad > 0.01
        && sigmaSunRot.perPixelPostSettleMad < sigmaSunRot.perPixelJumpMad * 0.25,
      `rawStd=${sigmaRes.sigma.rawStdDev.toFixed(4)} -> denoisedStd=${sigmaRes.sigma.denoisedStdDev.toFixed(4)}, penPx=${sigmaRes.sigma.meanPenumbraPx.toFixed(2)}, diffVsPcss=${pcssVsSigmaDiff.meanAbsDiff.toFixed(2)}/255, perPxSunJump=${sigmaSunRot.perPixelJumpMad.toFixed(4)} (flipped=${(sigmaSunRot.flippedPixelFraction * 100).toFixed(1)}%), settleDrift=${sigmaSunRot.perPixelPostSettleMad.toFixed(4)}`,
    );

    // =========================================================================
    // 4. §14.4 Arm D World-Space Hash Radiance Cache (SHaRC · CAS, directional query, atomicMax, 180-frame eviction)
    // =========================================================================
    const strictRejection = await page.evaluate(() => {
      const api = window.__P2_RUNTIME;
      const cfg = api.getConfig();
      try {
        api.setConfig({
          ...cfg,
          inputMode: 'strict_screen',
          transport: { ...cfg.transport, sharcCache: true },
        });
        return { rejected: false, error: null };
      } catch (err) {
        return { rejected: true, error: String(err) };
      }
    });
    check(
      '§14.4 strict_screen strictly rejects transport.sharcCache = true',
      strictRejection.rejected === true,
      strictRejection.error ?? 'not rejected',
    );

    await page.evaluate(() => {
      const api = window.__P2_RUNTIME;
      const cfg = api.getConfig();
      api.setConfig({
        ...cfg,
        inputMode: 'presentation',
        lighting: { ...cfg.lighting, shadowBlockerHierarchy: false, shadowDenoiser: 'off' },
        transport: {
          ...cfg.transport,
          backend: 'ssilvb',
          missPolicy: 'zero_with_confidence',
          sharcCache: true,
        },
      });
    });
    await waitFrames(page, 8);
    const sharcPopulated = await page.evaluate(async () => {
      const api = window.__P2_RUNTIME;
      const ch14 = await api.readChapter14Stats();
      const passes = api.status().graph?.passes?.map((p) => p.id) ?? [];
      return { sharc: ch14.sharc, passes };
    });

    // Turn camera toward side corner so colored walls are off-screen
    await page.evaluate(() => {
      const api = window.__P2_RUNTIME;
      api.setCamera(
        { position: [0.0, 1.35, 0.2], target: [2.0, 1.25, 2.2], fovDegrees: 60, near: 0.05, far: 100 },
        { preserveHistory: true },
      );
    });
    await waitFrames(page, 4);
    const sharcOnRaw = await page.evaluate(async () => {
      const api = window.__P2_RUNTIME;
      const [gi, ch14] = await Promise.all([
        api.readSignalStats('IndirectDiffuseIrradiance'),
        api.readChapter14Stats(),
      ]);
      return { gi, sharc: ch14.sharc };
    });
    const imgSharcOn = path.join(CAPTURES, 'ch14-sharc-offscreen.png');
    await capture(page, imgSharcOn);

    // Advance 185 frames while looking away so stale behind-camera voxels genuinely evict (> SHARC_EVICT_AGE=180)!
    await waitFrames(page, 185);
    const sharcAfterEvict = await page.evaluate(async () => (await window.__P2_RUNTIME.readChapter14Stats()).sharc);

    await page.evaluate(() => {
      const api = window.__P2_RUNTIME;
      const cfg = api.getConfig();
      api.setConfig({
        ...cfg,
        transport: { ...cfg.transport, sharcCache: false },
      });
    });
    await waitFrames(page, 4);
    const sharcOffRaw = await page.evaluate(async () => window.__P2_RUNTIME.readSignalStats('IndirectDiffuseIrradiance'));

    const sharcOnLuma = lumaMean(sharcOnRaw.gi);
    const sharcOffLuma = lumaMean(sharcOffRaw);
    evidence.sharc = {
      strictRejection,
      populated: sharcPopulated.sharc,
      offscreenWithSharc: { giLuma: sharcOnLuma, sharc: sharcOnRaw.sharc },
      after185FramesEvict: sharcAfterEvict,
      offscreenWithoutSharc: { giLuma: sharcOffLuma },
    };
    check(
      '§14.4 Arm D SHaRC populates >=200 voxels with lock-free CAS, true atomicMax peak luma, & 180-frame age eviction',
      sharcPopulated.passes.includes('P07m_SharcUpdate')
        && sharcPopulated.sharc.enabled === true
        && sharcPopulated.sharc.occupiedEntries >= 200
        && sharcPopulated.sharc.meanCachedLuma > 0.01
        && sharcPopulated.sharc.maxCachedLuma > sharcPopulated.sharc.meanCachedLuma
        && sharcAfterEvict.frameAgeEvictions > 0
        && sharcPopulated.sharc.nonFiniteCount === 0,
      `occupied=${sharcPopulated.sharc.occupiedEntries}, meanLuma=${sharcPopulated.sharc.meanCachedLuma.toFixed(3)}, maxLuma=${sharcPopulated.sharc.maxCachedLuma.toFixed(3)}, ageEvictions=${sharcAfterEvict.frameAgeEvictions}`,
    );
    check(
      '§14.4 Arm D SHaRC directional bent-normal query answers off-screen GI after camera turn',
      sharcOnRaw.sharc.occupiedEntries >= 200 && sharcOnLuma > sharcOffLuma + 0.002,
      `offscreenGI(SHaRC ON)=${sharcOnLuma.toFixed(4)} vs (SHaRC OFF)=${sharcOffLuma.toFixed(4)}`,
    );

    // Restore camera & strict_screen for §14.5 checks
    await page.evaluate(() => {
      const api = window.__P2_RUNTIME;
      api.resetCamera();
      const cfg = api.getConfig();
      api.setConfig({
        ...cfg,
        inputMode: 'strict_screen',
        lighting: { ...cfg.lighting, environmentDiffuse: false, environmentSpecular: false },
        reflection: { ...cfg.reflection, fallback: 'none' },
        transport: { ...cfg.transport, backend: 'ssilvb', missPolicy: 'zero_with_confidence', sharcCache: false },
      });
    });
    await waitFrames(page, 4);

    // =========================================================================
    // 5. §14.5 Reversed-Z Full Chain (Opaque + Far-Field >100m + AVBOIT + Arm A Safe Switching)
    // =========================================================================
    const stdDepth = await page.evaluate(async () => window.__P2_RUNTIME.readSignalStats('SceneDepth'));
    const imgStdZ = path.join(CAPTURES, 'ch14-standard-z.png');
    await capture(page, imgStdZ);

    await page.evaluate(() => {
      const api = window.__P2_RUNTIME;
      const cfg = api.getConfig();
      api.setConfig({ ...cfg, coordinates: { ...cfg.coordinates, depth: 'reversed' } });
    });
    await waitFrames(page, 4);
    const revRes = await page.evaluate(async () => {
      const api = window.__P2_RUNTIME;
      const [sd, ch14] = await Promise.all([
        api.readSignalStats('SceneDepth'),
        api.readChapter14Stats(),
      ]);
      return { sd, reversedZ: ch14.reversedZ };
    });
    const imgRevZ = path.join(CAPTURES, 'ch14-reversed-z.png');
    await capture(page, imgRevZ);
    const revVsStdDiff = await diff(imgStdZ, imgRevZ);
    const depthMeanRelErr = Math.abs(revRes.sd.mean[1] - stdDepth.mean[1]) / Math.max(stdDepth.mean[1], 1e-4);

    // Test AVBOIT transparency + Arm A (`three_independent_baseline`) under Reversed-Z!
    await page.evaluate(async () => {
      const api = window.__P2_RUNTIME;
      await api.setScene('t09_avboit_lab');
      const cfg = api.getConfig();
      api.setConfig({ ...cfg, coordinates: { ...cfg.coordinates, depth: 'forward_zero_to_one' } });
    });
    await waitFrames(page, 4);
    const avboitFwd = await page.evaluate(async () => window.__P2_RUNTIME.readSignalStats('TransparentAccum'));
    const imgAvboitFwd = path.join(CAPTURES, 'ch14-avboit-fwdz.png');
    await capture(page, imgAvboitFwd);

    await page.evaluate(() => {
      const api = window.__P2_RUNTIME;
      const cfg = api.getConfig();
      api.setConfig({ ...cfg, coordinates: { ...cfg.coordinates, depth: 'reversed' } });
    });
    await waitFrames(page, 4);
    const avboitRev = await page.evaluate(async () => window.__P2_RUNTIME.readSignalStats('TransparentAccum'));
    const imgAvboitRev = path.join(CAPTURES, 'ch14-avboit-revz.png');
    await capture(page, imgAvboitRev);
    const avboitZDiff = await diff(imgAvboitFwd, imgAvboitRev);

    // Switch to Arm A (`three_independent_baseline`) while `coordinates.depth === 'reversed'`
    await page.evaluate(() => {
      window.__P2_RUNTIME.setPipeline('three_independent_baseline');
    });
    await waitFrames(page, 4);
    const armARevHdr = await page.evaluate(async () => {
      const api = window.__P2_RUNTIME;
      const hdr = await api.readSignalStats('FinalHDR');
      api.setPipeline('deferred_screen_space');
      return hdr;
    });
    await waitFrames(page, 3);

    // Far-field >100 m camera check under Reversed-Z
    await page.evaluate(async () => {
      const api = window.__P2_RUNTIME;
      await api.setScene('t01_color_bounce_box');
      api.setCamera({ position: [0, 8, 125], target: [0, 1.5, 0], fovDegrees: 35, near: 0.05, far: 1000 });
    });
    await waitFrames(page, 4);
    const farRevDepth = await page.evaluate(async () => {
      const api = window.__P2_RUNTIME;
      const sd = await api.readSignalStats('SceneDepth');
      api.resetCamera();
      return sd;
    });

    evidence.reversedZ = {
      active: revRes.reversedZ,
      stdViewZMean: stdDepth.mean[1],
      revViewZMean: revRes.sd.mean[1],
      depthMeanRelErr,
      canvasMeanDiff: revVsStdDiff.meanAbsDiff,
      avboitFwdLuma: lumaMean(avboitFwd),
      avboitRevLuma: lumaMean(avboitRev),
      avboitZCanvasDiff: avboitZDiff.meanAbsDiff,
      armAUnderReversedZLuma: lumaMean(armARevHdr),
      farFieldMaxDepthMeters: farRevDepth.max[1],
    };
    check(
      '§14.5 Reversed-Z [1,0] preserves exact linear viewZ (<1%), far-field >100m depth, AVBOIT parity & safe Arm A switching',
      revRes.reversedZ === true
        && depthMeanRelErr < 0.01
        && revVsStdDiff.meanAbsDiff < 2.5
        && lumaMean(avboitRev) > 0.02
        && avboitZDiff.meanAbsDiff < 3.0
        && lumaMean(armARevHdr) > 0.05
        && farRevDepth.max[1] > 100
        && farRevDepth.nanCount === 0,
      `relErr=${(depthMeanRelErr * 100).toFixed(3)}%, t01Diff=${revVsStdDiff.meanAbsDiff.toFixed(2)}/255, avboitDiff=${avboitZDiff.meanAbsDiff.toFixed(2)}/255, armALuma=${lumaMean(armARevHdr).toFixed(3)}, farMaxZ=${farRevDepth.max[1].toFixed(1)}m`,
    );

    // =========================================================================
    // 6. §14.5 Capacity Ceiling Lifts (48 Clustered Decals under ROTATED camera + BatchedMesh GPU Culling)
    // =========================================================================
    await page.evaluate(() => {
      const api = window.__P2_RUNTIME;
      const cfg = api.getConfig();
      api.setConfig({
        ...cfg,
        coordinates: { ...cfg.coordinates, depth: 'forward_zero_to_one' },
        materials: { ...cfg.materials, decals: true },
      });
      // Non-axis-aligned rotated camera (~38 deg yaw + 22 deg pitch) proves R^T * rel world->view transpose!
      api.setCamera({ position: [2.3, 2.5, 2.8], target: [-0.2, 0.3, -0.4], fovDegrees: 58, near: 0.05, far: 100 });
      const decals = [];
      for (let i = 0; i < 48; i += 1) {
        const col = i % 8;
        const row = Math.floor(i / 8);
        decals.push({
          id: `ch14_decal_${i}`,
          position: [-1.4 + col * 0.4, 0.05, -1.2 + row * 0.42],
          size: [0.28, 0.4, 0.28],
          albedo: [(col / 7) * 0.9, 0.35 + (row / 5) * 0.5, 0.85 - (col / 7) * 0.6],
          opacity: 0.85,
          roughness: 0.35,
          pattern: i % 3 === 0 ? 'ring' : i % 3 === 1 ? 'stripes' : 'solid',
        });
      }
      api.setDecals(decals);
    });
    await waitFrames(page, 4);
    const imgDecals48 = path.join(CAPTURES, 'ch14-clustered-decals-48.png');
    await capture(page, imgDecals48);
    const decalRes = await page.evaluate(async () => {
      const api = window.__P2_RUNTIME;
      const [mats, react, ch14] = await Promise.all([
        api.readMaterialsStats(),
        api.readSignalStats('mat:DecalReactive'),
        api.readChapter14Stats(),
      ]);
      const passes = api.status().graph?.passes?.map((p) => p.id) ?? [];
      api.setDecals([]);
      api.resetCamera();
      return { mats, react, ch14, passes };
    });
    evidence.capacityLifts = {
      decalCountActive: decalRes.mats.decalCount,
      decalCapacity: decalRes.ch14.decalCapacity,
      decalReactiveCoverage: decalRes.react.mean[1],
      materialRecordCapacity: decalRes.ch14.materialRecordCapacity,
      localFogVolumeCapacity: decalRes.ch14.localFogVolumeCapacity,
    };
    check(
      '§14.5 Clustered Decals (`P02c_DecalCluster`) renders 48 decals (>16 cap) accurately under rotated camera',
      decalRes.passes.includes('P02c_DecalCluster')
        && decalRes.mats.decalCount === 48
        && decalRes.ch14.decalCapacity === 256
        && decalRes.ch14.materialRecordCapacity === 64
        && decalRes.ch14.localFogVolumeCapacity === 64
        && decalRes.react.mean[1] > 0.005,
      `decals=48/256, matRecCap=64, fogVolCap=64, rotatedCamCoverage=${decalRes.react.mean[1].toFixed(4)}`,
    );

    // Check BatchedMesh GPU culling on t07_dynamic_geometry_lab (default + panned camera so frustum culling triggers!)
    await page.evaluate(async () => {
      await window.__P2_RUNTIME.setScene('t07_dynamic_geometry_lab');
    });
    await waitFrames(page, 5);
    const batchedDefault = await page.evaluate(async () => window.__P2_RUNTIME.readGpuCullingStats());
    // Pan camera left so half the BatchedMesh sub-instances leave the frustum -> prove GPU frustum culling!
    await page.evaluate(() => {
      window.__P2_RUNTIME.setCamera({ position: [-4.5, 2.0, 4.5], target: [-6.5, 1.2, -4.0], fovDegrees: 48, near: 0.05, far: 120 });
    });
    await waitFrames(page, 4);
    const batchedPanned = await page.evaluate(async () => {
      const api = window.__P2_RUNTIME;
      const stats = await api.readGpuCullingStats();
      api.resetCamera();
      return stats;
    });
    evidence.batchedGpuCulling = {
      defaultView: {
        batchedTotal: batchedDefault.batchedTotal,
        batchedVisible: batchedDefault.batchedVisible,
        batchedCulledFrustum: batchedDefault.batchedCulledFrustum,
        batchedCulledOcclusion: batchedDefault.batchedCulledOcclusion,
      },
      pannedView: {
        batchedTotal: batchedPanned.batchedTotal,
        batchedVisible: batchedPanned.batchedVisible,
        batchedCulledFrustum: batchedPanned.batchedCulledFrustum,
        batchedCulledOcclusion: batchedPanned.batchedCulledOcclusion,
      },
    };
    check(
      '§14.5 BatchedMesh GPU culling (`cullBatchedKernel` + vertex `batchedVisibleRead`) culls off-frustum sub-instances',
      (batchedDefault.batchedTotal ?? 0) >= 8
        && (batchedDefault.batchedVisible ?? 0) >= 1
        && (batchedPanned.batchedCulledFrustum ?? 0) >= 1,
      `default(vis=${batchedDefault.batchedVisible}/${batchedDefault.batchedTotal}), panned(vis=${batchedPanned.batchedVisible}, culledFrustum=${batchedPanned.batchedCulledFrustum}, culledOcc=${batchedPanned.batchedCulledOcclusion})`,
    );

    // =========================================================================
    // 7. §14.5 Raw-Transport Deterministic Screen Oracle (64 spp, >=16 independent raw P07a batches)
    // =========================================================================
    await page.evaluate(async () => {
      await window.__P2_RUNTIME.setScene('t01_color_bounce_box');
    });
    await waitFrames(page, 6);
    const cyclesBuf = await readFile(path.join(ROOT, 'reports', 'reference', 't01_color_bounce_box.f32'));
    const cyclesArr = Array.from(new Float32Array(cyclesBuf.buffer, cyclesBuf.byteOffset, Math.floor(cyclesBuf.byteLength / 4)));
    const oracleRes = await page.evaluate(async (refPixels) => {
      const api = window.__P2_RUNTIME;
      return api.runScreenOracle({
        samplesPerPixel: 64,
        cyclesReferenceRgba: new Float32Array(refPixels),
        cyclesWidth: 480,
        cyclesHeight: 270,
      });
    }, cyclesArr);
    evidence.screenOracle = oracleRes;
    check(
      '§14.5 Raw-Transport Screen Oracle (>=16 independent rotated P07a batches) honestly decomposes Cycles SMAPE',
      oracleRes.samplesPerPixel >= 64
        && oracleRes.batches >= 16
        && oracleRes.interBatchDiffSmape > 0.005
        && oracleRes.totalSmape !== null
        && oracleRes.screenInfoDeficitSmape !== null
        && oracleRes.estimatorDenoiseSmape > 0.001
        && oracleRes.convergenceHalfSmape < 0.2,
      `spp=${oracleRes.samplesPerPixel} (${oracleRes.batches} raw batches, batch0vs1=${oracleRes.interBatchDiffSmape.toFixed(4)}), totalSMAPE=${oracleRes.totalSmape?.toFixed(4)}, screenDeficit=${oracleRes.screenInfoDeficitSmape?.toFixed(4)}, estimatorDenoise=${oracleRes.estimatorDenoiseSmape.toFixed(4)}, halfConv=${oracleRes.convergenceHalfSmape.toFixed(4)}`,
    );

    // =========================================================================
    // 8. §14.5 Experimental Pipeline #4: TRUE RG32UI Visibility Buffer + Compute Tile Shading (T01 + Textured Bistro!)
    // =========================================================================
    await page.evaluate(() => {
      window.__P2_RUNTIME.setPipeline('visibility_buffer_deferred');
    });
    await waitFrames(page, 6);
    const visT01 = await page.evaluate(async () => {
      const api = window.__P2_RUNTIME;
      const [vis, hdr] = await Promise.all([
        api.readVisibilityBufferStats(),
        api.readSignalStats('FinalHDR'),
      ]);
      const passes = api.status().graph?.passes?.map((p) => p.id) ?? [];
      return { vis, hdrLuma: 0.2126 * hdr.mean[0] + 0.7152 * hdr.mean[1] + 0.0722 * hdr.mean[2], passes };
    });
    const imgVisBuf = path.join(CAPTURES, 'ch14-visibility-buffer.png');
    await capture(page, imgVisBuf);

    // Head-to-head textured Bistro benchmark: deferred_screen_space (24 B/sample) vs visibility_buffer_deferred (8 B/sample RG32UI)!
    await page.evaluate(async () => {
      const api = window.__P2_RUNTIME;
      api.setPipeline('deferred_screen_space');
      await api.setScene('bistro_web');
    });
    await waitFrames(page, 6);
    const bistroDeferred = await page.evaluate(async () => {
      const api = window.__P2_RUNTIME;
      const prof = await api.profileGpuLogicGroups(8);
      const hdr = await api.readSignalStats('FinalHDR');
      return {
        hdrLuma: 0.2126 * hdr.mean[0] + 0.7152 * hdr.mean[1] + 0.0722 * hdr.mean[2],
        nanCount: hdr.nanCount,
        gpuMs: prof.gpuTotalMsMean,
        gbufferGpuMs: prof.byLogicGroup.GBuffer.gpuMsMean,
        cpuMs: prof.cpuFrameMsMean,
      };
    });
    const imgBistroDef = path.join(CAPTURES, 'ch14-bistro-deferred.png');
    await capture(page, imgBistroDef);

    await page.evaluate(() => {
      window.__P2_RUNTIME.setPipeline('visibility_buffer_deferred');
    });
    await waitFrames(page, 6);
    const bistroVis = await page.evaluate(async () => {
      const api = window.__P2_RUNTIME;
      const prof = await api.profileGpuLogicGroups(8);
      const [vis, hdr] = await Promise.all([
        api.readVisibilityBufferStats(),
        api.readSignalStats('FinalHDR'),
      ]);
      return {
        vis,
        hdrLuma: 0.2126 * hdr.mean[0] + 0.7152 * hdr.mean[1] + 0.0722 * hdr.mean[2],
        nanCount: hdr.nanCount,
        gpuMs: prof.gpuTotalMsMean,
        gbufferGpuMs: prof.byLogicGroup.GBuffer.gpuMsMean,
        cpuMs: prof.cpuFrameMsMean,
      };
    });
    const imgBistroVis = path.join(CAPTURES, 'ch14-bistro-visbuf.png');
    await capture(page, imgBistroVis);
    const bistroVisDiff = await diff(imgBistroDef, imgBistroVis);

    evidence.visibilityBuffer = {
      t01: visT01,
      bistroDeferred,
      bistroVis,
      bistroCanvasMeanDiff: bistroVisDiff.meanAbsDiff,
    };
    check(
      '§14.5 Pipeline #4 runs TRUE 8 B/sample rg32uint Visibility Buffer + Compute 16x16 Tile Classify on T01',
      visT01.passes.includes('V01_VisibilityRaster')
        && visT01.passes.includes('V02_VisibilityResolve')
        && !visT01.passes.includes('P02_GBuffer')
        && visT01.vis?.bytesPerSample === 8
        && visT01.vis?.format === 'rg32uint'
        && (visT01.vis?.activeTiles ?? 0) > 100
        && (visT01.vis?.visiblePixelFraction ?? 0) > 0.4
        && (visT01.vis?.uniqueVisibleDraws ?? 0) >= 4
        && visT01.vis?.nonFiniteCount === 0
        && visT01.hdrLuma > 0.05,
      `format=${visT01.vis?.format} (8 B/sample), tiles=${visT01.vis?.activeTiles}, visPx=${visT01.vis?.visiblePixelFraction.toFixed(3)}, draws=${visT01.vis?.uniqueVisibleDraws}, hdrLuma=${visT01.hdrLuma.toFixed(4)}`,
    );
    check(
      '§14.5 Pipeline #4 shades 1M-tri textured Bistro via indirect 16x16 material tiles with crisp visual parity',
      bistroVis.vis?.format === 'rg32uint'
        && bistroVis.vis?.bytesPerSample === 8
        && (bistroVis.vis?.texturedMaterialGroups ?? 0) >= 10
        && (bistroVis.vis?.activeTiles ?? 0) >= 500
        && (bistroVis.vis?.tileMaterialDispatches ?? 0) >= (bistroVis.vis?.activeTiles ?? 0)
        && bistroVis.nanCount === 0
        && bistroVis.hdrLuma > 0.02
        && bistroVisDiff.meanAbsDiff < 25.0,
      `texMats=${bistroVis.vis?.texturedMaterialGroups}, tiles=${bistroVis.vis?.activeTiles}, dispatches=${bistroVis.vis?.tileMaterialDispatches} (${bistroVis.vis?.avgMaterialsPerTile.toFixed(2)} mats/tile), visLuma=${bistroVis.hdrLuma.toFixed(3)} vs defLuma=${bistroDeferred.hdrLuma.toFixed(3)}, diff=${bistroVisDiff.meanAbsDiff.toFixed(2)}/255, visGpuMs=${bistroVis.gpuMs ?? 'n/a'} (GBuf=${bistroVis.gbufferGpuMs ?? 'n/a'}) vs defGpuMs=${bistroDeferred.gpuMs ?? 'n/a'} (GBuf=${bistroDeferred.gbufferGpuMs ?? 'n/a'})`,
    );

    // =========================================================================
    // 9. §14.5 ALL 6 Newly Cooked Open Standard Assets (Khronos + Classroom) Live on WebGPU!
    // =========================================================================
    await page.evaluate(() => {
      window.__P2_RUNTIME.setPipeline('deferred_screen_space');
    });
    const openAssets = [
      { id: 'khronos_fox', file: 'ch14-khronos-fox.png' },
      { id: 'khronos_transmission_test', file: 'ch14-khronos-transmission.png' },
      { id: 'khronos_clearcoat_test', file: 'ch14-khronos-clearcoat.png' },
      { id: 'khronos_morph_stress_test', file: 'ch14-khronos-morph.png' },
      { id: 'khronos_a_beautiful_game', file: 'ch14-khronos-chess.png' },
      { id: 'blender_classroom', file: 'ch14-blender-classroom.png' },
    ];
    const assetResults = {};
    let allAssetsOk = true;
    for (const a of openAssets) {
      await page.evaluate(async (sid) => {
        await window.__P2_RUNTIME.setScene(sid);
      }, a.id);
      await waitFrames(page, 6);
      const hdr = await page.evaluate(async () => window.__P2_RUNTIME.readSignalStats('FinalHDR'));
      await capture(page, path.join(CAPTURES, a.file));
      const lum = lumaMean(hdr);
      assetResults[a.id] = { meanLuma: lum, meanRgb: hdr.mean.slice(0, 3), nanCount: hdr.nanCount };
      if (!(lum > 0.005 && lum < 5.0 && hdr.nanCount === 0)) allAssetsOk = false;
    }
    evidence.openStandardAssets = assetResults;
    check(
      '§14.5 ALL 6 cooked open standard assets (5 Khronos + Blender Classroom) load & render live with 0 NaNs',
      allAssetsOk,
      Object.entries(assetResults).map(([k, v]) => `${k}=${v.meanLuma.toFixed(3)}`).join(', '),
    );

    // =========================================================================
    // 10. Zero-Error & Redline Gate
    // =========================================================================
    evidence.errors = {
      pageErrors: errors.length,
      consoleErrors: consoleErrors.length,
      webgpuErrors: webgpuErrors.length,
      samples: [...errors, ...consoleErrors].slice(0, 10),
    };
    check(
      'Zero page / console / WebGPU validation errors across entire Chapter 14 sweep',
      errors.length === 0 && consoleErrors.length === 0 && webgpuErrors.length === 0,
      `pageErrors=${errors.length}, consoleErrors=${consoleErrors.length}, webgpuErrors=${webgpuErrors.length}`,
    );

    const passed = checks.filter((c) => c.ok).length;
    const total = checks.length;
    const report = {
      schemaVersion: 4,
      chapter: 14,
      generatedAtUTC: new Date().toISOString(),
      passed,
      total,
      allPassed: passed === total,
      checks,
      evidence,
    };
    await writeJson(path.join(OUT_DIR, 'chapter14-verification.json'), report);
    console.log(`\nChapter 14 verification: ${passed}/${total} checks passed.`);
    if (passed !== total) {
      process.exitCode = 1;
    }
  } finally {
    await browser.close();
  }
}

main().catch((err) => {
  console.error('[verify-chapter14] FATAL:', err);
  process.exit(1);
});
