import { describe, expect, it } from 'vitest';
import { DEFAULT_RENDERER_CONFIG } from '../../contracts/index.js';
import { RenderGraph } from '../graph/RenderGraph.js';
import {
  GPU_LOGIC_GROUPS,
  aggregateLogicGroupTimings,
  classifyPassToLogicGroup,
} from '../graph/gpuTimestamps.js';
import type { FrameTiming } from '../graph/types.js';
import { DEFERRED_PASSES } from '../pipelines/passSpecs.js';
import {
  DEFERRED_LOCAL_SIGNALS,
  DEFERRED_SIGNAL_FALLBACKS,
} from '../pipelines/deferredScreenSpace.js';
import {
  coneConeSpecularOcclusionCpu,
  jimenezMultiBounceAoCpu,
} from './specularOcclusion.js';
import {
  VRRT_CLASS_NORMAL,
  VRRT_CLASS_STABLE,
  VRRT_CLASS_UNSTABLE,
  VrrtBudgetController,
  classifyTileCpu,
  computeVrrtRayCostRatio,
} from './vrrtTileClassifier.js';

describe('Chapter 10 · Zero-Cost Shading Wins, Pass Fusion, VRRT & Per-Group GPU Timestamps', () => {
  describe('§10.1 Bent-Normal Cone-Cone Specular Occlusion & Jimenez Multi-Bounce AO', () => {
    it('satisfies white-furnace (ao=1 -> 1) and black (ao=0 -> 0) boundaries with chromatic multi-bounce lift', () => {
      const whiteOpen = jimenezMultiBounceAoCpu(1, [0.85, 0.25, 0.15]);
      expect(whiteOpen[0]).toBeCloseTo(1, 5);
      expect(whiteOpen[1]).toBeCloseTo(1, 5);
      expect(whiteOpen[2]).toBeCloseTo(1, 5);

      const blackClosed = jimenezMultiBounceAoCpu(0, [0.9, 0.9, 0.9]);
      expect(blackClosed).toEqual([0, 0, 0]);

      // Mid-AO on a red wall: chromatic bounce must brighten red > green > blue and stay >= scalar AO
      const ao = 0.45;
      const redWall = jimenezMultiBounceAoCpu(ao, [0.85, 0.2, 0.1]);
      expect(redWall[0]).toBeGreaterThan(ao);
      expect(redWall[0]).toBeGreaterThan(redWall[1]);
      expect(redWall[1]).toBeGreaterThan(redWall[2]);
      expect(redWall[2]).toBeGreaterThanOrEqual(ao);
      expect(redWall[0]).toBeLessThanOrEqual(1);
    });

    it('preserves open flat planes at strictly 1.0 across all roughnesses and suppresses crevice specular leaks', () => {
      const N: [number, number, number] = [0, 0, 1];
      const Bopen: [number, number, number] = [0, 0, 1];
      const refls: Array<[number, number, number]> = [
        [0, 0, 1],
        [0.5, 0, 0.8660254],
        [0.8660254, 0, 0.5],
        [0.98, 0, 0.199],
      ];
      for (const rough of [0.04, 0.2, 0.5, 0.95]) {
        for (const R of refls) {
          const occ = coneConeSpecularOcclusionCpu(1.0, rough, N, Bopen, R);
          expect(occ).toBeCloseTo(1.0, 4);
        }
      }

      // Inside an occluded corner: bent normal tilts right (+X), reflection points into occluded left (-X)
      const Bcorner: [number, number, number] = [0.6, 0, 0.8];
      const Rmisaligned: [number, number, number] = [-0.7, 0, 0.71414];
      const Raligned: [number, number, number] = [0.6, 0, 0.8];

      const occLeak = coneConeSpecularOcclusionCpu(0.35, 0.12, N, Bcorner, Rmisaligned);
      const occOpenDir = coneConeSpecularOcclusionCpu(0.35, 0.12, N, Bcorner, Raligned);
      expect(occLeak).toBeLessThan(0.15);
      expect(occOpenDir).toBeGreaterThan(occLeak * 2);
      expect(occOpenDir).toBeLessThanOrEqual(1.0);
    });
  });

  describe('§10.2 Core Pass Fusion (3-MRT Direct+Source, 3-MRT Medium+FogCompose)', () => {
    const makeGraph = () =>
      new RenderGraph('ch10_deferred', DEFERRED_PASSES, {
        localSignals: [...DEFERRED_LOCAL_SIGNALS],
        signalFallbacks: DEFERRED_SIGNAL_FALLBACKS,
      });

    it('fuses DirectDiffuse + DirectSpecular + SourceRadiance into single 3-MRT P05a_DirectDiffuse', () => {
      const g = makeGraph();
      expect(g.validate()).toEqual([]);
      const plan = g.compile(DEFAULT_RENDERER_CONFIG);
      const p05a = plan.passes.find((p) => p.id === 'P05a_DirectDiffuse');
      expect(p05a).toBeDefined();
      expect(p05a!.writes).toEqual([
        'DirectDiffuseIrradiance',
        'DirectSpecularRadiance',
        'SourceRadiance',
      ]);
      expect(plan.passes.some((p) => p.id === 'P06_Source')).toBe(false);
    });

    it('fuses Medium + FogCompose into single 3-MRT P11_Medium and prunes completely when fog.mode=off', () => {
      const g = makeGraph();
      const froxelPlan = g.compile(DEFAULT_RENDERER_CONFIG);
      const p11 = froxelPlan.passes.find((p) => p.id === 'P11_Medium');
      expect(p11).toBeDefined();
      expect(p11!.writes).toEqual(['OpaqueFogHDR', 'FogPrefix', 'fog:TransmittanceTauS']);
      expect(froxelPlan.passes.some((p) => p.id === 'P12_FogCompose')).toBe(false);

      const offPlan = g.compile({
        ...DEFAULT_RENDERER_CONFIG,
        fog: { ...DEFAULT_RENDERER_CONFIG.fog, mode: 'off' },
      });
      expect(offPlan.passes.some((p) => p.id === 'P11_Medium')).toBe(false);
      expect(offPlan.passes.some((p) => p.id === 'P11a_Froxel')).toBe(false);
      expect(offPlan.fallbacks).toContainEqual({
        signal: 'OpaqueFogHDR',
        policy: { passthrough: 'ClearOpaqueHDR' },
      });
    });
  });

  describe('§10.3 Screen-Space Tile Classification, VRRT & Closed-Loop Load Balancer', () => {
    it('classifies stable, normal, and unstable tiles accurately and accelerates alpha on lighting steps', () => {
      const stable = classifyTileCpu({
        temporalGrad: 0.02,
        motionPx: 0.1,
        depthNormalDisc: 0.03,
        historyValid: 1.0,
        lightingStep: false,
        roughness: 0.8,
      });
      expect(stable.tileClass).toBe(VRRT_CLASS_STABLE);
      expect(stable.rayCostFactor).toBeLessThan(0.5);

      const normal = classifyTileCpu({
        temporalGrad: 0.25,
        motionPx: 2.5,
        depthNormalDisc: 0.3,
        historyValid: 1.0,
        lightingStep: false,
        roughness: 0.5,
      });
      expect(normal.tileClass).toBe(VRRT_CLASS_NORMAL);

      const stepBurst = classifyTileCpu({
        temporalGrad: 0.65,
        motionPx: 8.0,
        depthNormalDisc: 0.5,
        historyValid: 0.2,
        lightingStep: true,
        roughness: 0.2,
      });
      expect(stepBurst.tileClass).toBe(VRRT_CLASS_UNSTABLE);
      expect(stepBurst.temporalAlphaBoost).toBeGreaterThanOrEqual(0.7);

      // VRRT off forces Normal class & uniform 1.0 ray cost for exact A/B
      const disabled = classifyTileCpu(
        {
          temporalGrad: 0.01,
          motionPx: 0,
          depthNormalDisc: 0,
          historyValid: 1,
          lightingStep: false,
          roughness: 0.9,
        },
        undefined,
        false,
      );
      expect(disabled.tileClass).toBe(VRRT_CLASS_NORMAL);
      expect(disabled.rayCostFactor).toBe(1.0);
    });

    it('adapts thresholds smoothly under overload/underload to preserve constant ray budget', () => {
      const ctrl = new VrrtBudgetController(0.72);
      const init = ctrl.getThresholds();

      // Heavy burst: 85% unstable -> controller raises thresholds to shed work
      for (let i = 0; i < 12; i += 1) {
        ctrl.update(50, 100, 850);
      }
      const overloaded = ctrl.getThresholds();
      expect(overloaded.stableThreshold).toBeGreaterThan(init.stableThreshold);
      expect(overloaded.unstableThreshold).toBeGreaterThan(init.unstableThreshold);
      expect(overloaded.unstableThreshold - overloaded.stableThreshold).toBeGreaterThanOrEqual(0.14 - 1e-6);

      // Quiet scene: 90% stable -> controller lowers thresholds to restore quality
      for (let i = 0; i < 20; i += 1) {
        ctrl.update(900, 80, 20);
      }
      const relaxed = ctrl.getThresholds();
      expect(relaxed.stableThreshold).toBeLessThan(overloaded.stableThreshold);
      expect(computeVrrtRayCostRatio(900, 80, 20)).toBeLessThan(0.45);
    });

    it('orders P04k_TemporalGradients -> P04l_TileClassify -> P04f_SharedVisibility -> P07b_DiffuseResolve', () => {
      const g = new RenderGraph('ch10_vrrt_order', DEFERRED_PASSES, {
        localSignals: [...DEFERRED_LOCAL_SIGNALS],
        signalFallbacks: DEFERRED_SIGNAL_FALLBACKS,
      });
      const plan = g.compile(DEFAULT_RENDERER_CONFIG);
      const orderOf = (id: string) => plan.passes.find((p) => p.id === id)!.order;
      expect(orderOf('P04k_TemporalGradients')).toBeLessThan(orderOf('P04l_TileClassify'));
      expect(orderOf('P04l_TileClassify')).toBeLessThan(orderOf('P04f_SharedVisibility'));
      expect(orderOf('P04f_SharedVisibility')).toBeLessThan(orderOf('P07b_DiffuseResolve'));
    });
  });

  describe('§10.4 Per-Logic-Group Real WebGPU Timestamp Attribution', () => {
    it('maps every canonical pass into the 8 §10.4 logic groups and computes real GPU P50/P95/P99', () => {
      expect(classifyPassToLogicGroup('P01_Shadow', 'shadow')).toBe('Shadow');
      expect(classifyPassToLogicGroup('P02_GBuffer', 'gbuffer')).toBe('GBuffer');
      expect(classifyPassToLogicGroup('P05a_DirectDiffuse', 'direct')).toBe('Direct');
      expect(classifyPassToLogicGroup('P04f_SharedVisibility', 'shared_visibility')).toBe('Transport');
      expect(classifyPassToLogicGroup('P04l_TileClassify', 'vrrt')).toBe('Transport');
      expect(classifyPassToLogicGroup('P08_Specular', 'reflection')).toBe('SSR');
      expect(classifyPassToLogicGroup('P11_Medium', 'fog')).toBe('Fog+FSSS');
      expect(classifyPassToLogicGroup('P14d_OITAccumulateResolve', 'avboit')).toBe('AVBOIT');
      expect(classifyPassToLogicGroup('P15_TemporalOutput', 'temporal')).toBe('TAA+Post');

      const frames: FrameTiming[] = [1, 2, 3, 4, 5].map((i) => ({
        frameIndex: i,
        cpuFrameMs: 4 + i * 0.2,
        gpuTotalMs: 5 + i * 0.5,
        passes: [
          { passId: 'P01_Shadow', timingGroup: 'shadow', cpuSubmitMs: 0.3, gpuMs: 0.4 * i },
          { passId: 'P02_GBuffer', timingGroup: 'gbuffer', cpuSubmitMs: 0.5, gpuMs: 0.6 },
          { passId: 'P05a_DirectDiffuse', timingGroup: 'direct', cpuSubmitMs: 0.4, gpuMs: 0.9 },
          { passId: 'P04f_SharedVisibility', timingGroup: 'shared_visibility', cpuSubmitMs: 0.2, gpuMs: 1.2 },
          { passId: 'P08_Specular', timingGroup: 'reflection', cpuSubmitMs: 0.2, gpuMs: 0.8 },
          { passId: 'P11_Medium', timingGroup: 'fog', cpuSubmitMs: 0.1, gpuMs: 0.5 },
          { passId: 'P14d_OITAccumulateResolve', timingGroup: 'avboit', cpuSubmitMs: 0.1, gpuMs: 0.3 },
          { passId: 'P15_TemporalOutput', timingGroup: 'temporal', cpuSubmitMs: 0.2, gpuMs: 0.4 },
        ],
      }));

      const report = aggregateLogicGroupTimings(frames);
      expect(report.perPassGpuAvailable).toBe(true);
      expect(report.gpuSampleFrames).toBe(5);
      for (const group of GPU_LOGIC_GROUPS) {
        expect(report.byLogicGroup[group].gpuMsMean).not.toBeNull();
        expect(report.byLogicGroup[group].gpuMsP50).not.toBeNull();
        expect(report.byLogicGroup[group].gpuMsP95).not.toBeNull();
      }
      expect(report.byLogicGroup.Shadow.gpuMsP50).toBeCloseTo(1.2, 3);
      expect(report.byLogicGroup.Shadow.gpuMsP99).toBeCloseTo(2.0, 3);

      // Honesty check: when hardware timestamps are unavailable (null), NEVER fabricate values
      const noGpuFrames: FrameTiming[] = frames.map((f) => ({
        ...f,
        gpuTotalMs: null,
        passes: f.passes.map((p) => ({ ...p, gpuMs: null })),
      }));
      const noGpuReport = aggregateLogicGroupTimings(noGpuFrames);
      expect(noGpuReport.perPassGpuAvailable).toBe(false);
      expect(noGpuReport.gpuTotalMsMean).toBeNull();
      expect(noGpuReport.byLogicGroup.Transport.gpuMsMean).toBeNull();
    });
  });
});
