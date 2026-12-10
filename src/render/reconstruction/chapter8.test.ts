/**
 * Chapter 8 CPU Oracle & Declarative RenderGraph Unit Tests:
 *  - §8.1 TAA / TAAU (Halton jitter, Catmull-Rom 5-tap, ΔV disocclusion, reactive/hair mask);
 *  - §8.2 P16_Post (Auto Exposure 64-bin histogram, Karis Bloom, thin-lens CoC DOF, Motion Blur, zero-cost pruning & T14 isolation);
 *  - §8.3 Tangent-Plane JBU, 2×2 Nearest-Depth Representative, 3-Tier Resolution Decoupling & DynamicResolutionController;
 *  - §8.4 Single-Pass 2-MRT P07a_Transport & REBLUR-lite (dual fast/slow anti-lag, age-relaxed À-Trous, hit-distance filter scaling).
 */
import { describe, expect, it } from 'vitest';
import {
  DEFAULT_RENDERER_CONFIG,
  FEATURE_MATRIX_P1,
  validateFeatureSupport,
} from '../../contracts/index.js';
import { RenderGraph } from '../graph/RenderGraph.js';
import { DEFERRED_PASSES } from '../pipelines/passSpecs.js';
import {
  DEFERRED_LOCAL_SIGNALS,
  DEFERRED_SIGNAL_FALLBACKS,
} from '../pipelines/deferredScreenSpace.js';
import {
  POST_DOF_SIGNAL,
  POST_HDR_SIGNAL,
  POST_MOTION_BLUR_SIGNAL,
} from '../features/postProcessFeature.js';
import {
  DynamicResolutionController,
  computeResolutionTiers,
  jointBilateralUpsample2x2Cpu,
  selectNearestDepth2x2Cpu,
  tangentPlaneDistanceCpu,
} from './jointBilateralUpsample.js';
import {
  hitDistanceFilterRadiusCpu,
  reblurAgeRelaxedLumaPhiCpu,
  reblurAntiLagWeightCpu,
} from './reblurLite.js';
import {
  catmullRomWeights1DCpu,
  haltonJitterUvCpu,
  karisTonemapCpu,
  karisUntonemapCpu,
  resolveTaaPixelCpu,
  velocityDisocclusionCpu,
} from './taa.js';
import {
  AUTO_EXPOSURE_BINS,
  adaptExposureCpu,
  evaluateAutoExposureHistogramCpu,
  karisBloomPrefilterCpu,
  luminanceToHistogramBinCpu,
  postImportanceFeedbackCpu,
  softDepthCompareCpu,
  thinLensSignedCocPxCpu,
} from '../post/postMath.js';

describe('§8.1 TAA / TAAU CPU oracles', () => {
  it('generates bounded low-discrepancy Halton(2,3) jitter and freezes to [0,0] when disabled or deterministic', () => {
    expect(haltonJitterUvCpu(5, 1280, 720, false, false)).toEqual([0, 0]);
    expect(haltonJitterUvCpu(5, 1280, 720, true, true)).toEqual([0, 0]);
    const seen = new Set<string>();
    for (let f = 0; f < 16; f += 1) {
      const [jx, jy] = haltonJitterUvCpu(f, 1280, 720, true, false);
      expect(Math.abs(jx * 1280)).toBeLessThanOrEqual(0.5);
      expect(Math.abs(jy * 720)).toBeLessThanOrEqual(0.5);
      seen.add(`${jx.toFixed(8)},${jy.toFixed(8)}`);
    }
    expect(seen.size).toBe(16);
  });

  it('maintains partition of unity and sharpening negative lobes in 5-tap Catmull-Rom', () => {
    for (const f of [0, 0.25, 0.5, 0.75, 1.0]) {
      const w = catmullRomWeights1DCpu(f);
      expect(w.w0 + w.w12 + w.w3).toBeCloseTo(1.0, 6);
      if (f > 0 && f < 1) {
        expect(w.w0).toBeLessThan(0);
        expect(w.w3).toBeLessThan(0);
      }
    }
  });

  it('detects disocclusion via ΔV = ||V_i - Π(V_{i-1})|| and protects moving hair strands', () => {
    const smooth = velocityDisocclusionCpu({
      currVelUv: [0.004, 0.002],
      prevVelReprojUv: [0.004, 0.002],
      width: 1280,
      height: 720,
    });
    expect(smooth.deltaPx).toBeCloseTo(0, 6);
    expect(smooth.disocclusionFactor).toBe(0);

    const disocc = velocityDisocclusionCpu({
      currVelUv: [0.006, 0.0],
      prevVelReprojUv: [0.0, 0.0],
      width: 1280,
      height: 720,
    });
    expect(disocc.deltaPx).toBeGreaterThan(5);
    expect(disocc.disocclusionFactor).toBe(1);

    const neigh: Array<readonly [number, number, number]> = new Array(9).fill([0.5, 0.5, 0.5]);
    const staticPixel = resolveTaaPixelCpu({
      currentRgb: [0.5, 0.5, 0.5],
      historyRgb: [0.52, 0.52, 0.52],
      neighborhood3x3: neigh,
      velocityDeltaPx: 0,
      velocityReactive: 0,
      decalReactive: 0,
      transparentAlpha: 0,
      refractAlpha: 0,
      isHairStrand: false,
      speedPx: 0,
      renderScale: 1.0,
      historyValid: true,
      inBounds: true,
    });
    const disoccPixel = resolveTaaPixelCpu({
      currentRgb: [0.5, 0.5, 0.5],
      historyRgb: [2.0, 0.0, 0.0],
      neighborhood3x3: neigh,
      velocityDeltaPx: 4.5,
      velocityReactive: 0,
      decalReactive: 0,
      transparentAlpha: 0,
      refractAlpha: 0,
      isHairStrand: false,
      speedPx: 3,
      renderScale: 1.0,
      historyValid: true,
      inBounds: true,
    });
    const movingHair = resolveTaaPixelCpu({
      currentRgb: [0.5, 0.5, 0.5],
      historyRgb: [0.52, 0.52, 0.52],
      neighborhood3x3: neigh,
      velocityDeltaPx: 0,
      velocityReactive: 0,
      decalReactive: 0,
      transparentAlpha: 0,
      refractAlpha: 0,
      isHairStrand: true,
      speedPx: 2.0,
      renderScale: 1.0,
      historyValid: true,
      inBounds: true,
    });
    expect(staticPixel.blendWeight).toBeGreaterThan(0.8);
    expect(disoccPixel.blendWeight).toBeLessThan(0.2);
    expect(movingHair.blendWeight).toBeLessThan(staticPixel.blendWeight * 0.35);

    // Karis tonemap round-trip
    const hdr: readonly [number, number, number] = [3.2, 1.4, 0.6];
    const rt = karisUntonemapCpu(karisTonemapCpu(hdr));
    expect(rt[0]).toBeCloseTo(hdr[0], 3);
    expect(rt[1]).toBeCloseTo(hdr[1], 3);
    expect(rt[2]).toBeCloseTo(hdr[2], 3);
  });
});

describe('§8.2 P16_Post scene-linear physics & zero-cost graph pruning', () => {
  it('computes signed auto-exposure direction (bright scene -> lower exposure, dark -> higher)', () => {
    const darkBins = new Array<number>(AUTO_EXPOSURE_BINS).fill(0);
    const brightBins = new Array<number>(AUTO_EXPOSURE_BINS).fill(0);
    darkBins[luminanceToHistogramBinCpu(0.05)] = 4000;
    brightBins[luminanceToHistogramBinCpu(4.0)] = 4000;

    const darkRes = evaluateAutoExposureHistogramCpu({
      bins: darkBins,
      prevExposure: 1.0,
      dtSeconds: 0.5,
    });
    const brightRes = evaluateAutoExposureHistogramCpu({
      bins: brightBins,
      prevExposure: 1.0,
      dtSeconds: 0.5,
    });

    expect(darkRes.targetExposure).toBeGreaterThan(1.5);
    expect(brightRes.targetExposure).toBeLessThan(0.5);
    expect(darkRes.adaptedExposure).toBeGreaterThan(1.0);
    expect(brightRes.adaptedExposure).toBeLessThan(1.0);
    // Asymmetric eye adaptation: bright adaptation reacts faster than dark adaptation
    const fastBrightStep = Math.abs(adaptExposureCpu(1.0, 0.2, 0.1) - 1.0) / 0.8;
    const slowDarkStep = Math.abs(adaptExposureCpu(1.0, 1.8, 0.1) - 1.0) / 0.8;
    expect(fastBrightStep).toBeGreaterThan(slowDarkStep);
  });

  it('suppresses single-pixel fireflies in Karis Bloom prefilter and computes physical signed CoC', () => {
    const clean = karisBloomPrefilterCpu([
      [0.3, 0.3, 0.3], [0.3, 0.3, 0.3], [0.3, 0.3, 0.3], [0.3, 0.3, 0.3],
    ], 1.0, 0.5);
    expect(clean[0]).toBeCloseTo(0, 6);

    // One 100-nit glint among three 0-nit dark pixels: naive average would be ~24.8,
    // while Karis weighting bounds it near < 1.0!
    const withGlint = karisBloomPrefilterCpu([
      [100, 100, 100], [0, 0, 0], [0, 0, 0], [0, 0, 0],
    ], 1.0, 0.5);
    expect(withGlint[0]).toBeGreaterThan(0.05);
    expect(withGlint[0]).toBeLessThan(1.0);

    // Thin-lens signed CoC: near < 0, focus == 0, far > 0
    const nearCoc = thinLensSignedCocPxCpu({ depthMeters: 1.5, focusDistanceMeters: 3.5, viewportHeightPx: 720 });
    const focusCoc = thinLensSignedCocPxCpu({ depthMeters: 3.5, focusDistanceMeters: 3.5, viewportHeightPx: 720 });
    const farCoc = thinLensSignedCocPxCpu({ depthMeters: 9.0, focusDistanceMeters: 3.5, viewportHeightPx: 720 });
    expect(nearCoc).toBeLessThan(-2);
    expect(focusCoc).toBeCloseTo(0, 5);
    expect(farCoc).toBeGreaterThan(2);

    // Soft depth comparison & importance feedback
    expect(softDepthCompareCpu(2.0, 3.0)).toBe(1);
    expect(softDepthCompareCpu(3.5, 2.0)).toBe(0);
    expect(postImportanceFeedbackCpu(0, 0)).toBeCloseTo(1.0, 5);
    expect(postImportanceFeedbackCpu(18, 0)).toBeCloseTo(0.35, 5);
  });

  it('prunes all P16 post passes at zero GPU cost when off and activates cleanly with T14 isolation', () => {
    const g = new RenderGraph('deferred_screen_space', DEFERRED_PASSES, {
      localSignals: [...DEFERRED_LOCAL_SIGNALS],
      signalFallbacks: DEFERRED_SIGNAL_FALLBACKS,
    });
    expect(g.validate()).toEqual([]);

    // Default config: all Domain A/B/C post passes pruned & post:PostHDR transitively aliases FinalHDR
    const offPlan = g.compile(DEFAULT_RENDERER_CONFIG, { matrix: FEATURE_MATRIX_P1 });
    for (const id of ['P16a_AutoExposure', 'P16b_MotionBlur', 'P16c_DepthOfField', 'P16d_PostCompose']) {
      expect(offPlan.passes.some((p) => p.id === id)).toBe(false);
    }
    const fbMap = new Map(offPlan.fallbacks.map((f) => [f.signal, f.policy]));
    let cur: string = POST_HDR_SIGNAL;
    for (let hops = 0; hops < 12; hops += 1) {
      const pol = fbMap.get(cur as never);
      if (pol && typeof pol === 'object' && 'passthrough' in pol) {
        cur = pol.passthrough;
      } else {
        break;
      }
    }
    expect(cur).toBe('FinalHDR');

    // Enable all post toggles: ordered strictly after P15_TemporalOutput & before P17_Present,
    // and NEVER read by P06_Source (T14 isolation invariant).
    const allPostCfg = {
      ...DEFAULT_RENDERER_CONFIG,
      post: {
        ...DEFAULT_RENDERER_CONFIG.post,
        autoExposure: true,
        bloom: true,
        depthOfField: true,
        motionBlur: true,
      },
    };
    expect(validateFeatureSupport(allPostCfg, FEATURE_MATRIX_P1).filter((i) => i.severity === 'error')).toEqual([]);
    const onPlan = g.compile(allPostCfg, { matrix: FEATURE_MATRIX_P1 });
    const order = (id: string) => onPlan.passes.find((p) => p.id === id)!.order;
    expect(order('P15_TemporalOutput')).toBeLessThan(order('P16a_AutoExposure'));
    expect(order('P15_TemporalOutput')).toBeLessThan(order('P16b_MotionBlur'));
    expect(order('P16b_MotionBlur')).toBeLessThan(order('P16c_DepthOfField'));
    expect(order('P16c_DepthOfField')).toBeLessThan(order('P16d_PostCompose'));
    expect(order('P16d_PostCompose')).toBeLessThan(order('P17_Present'));

    // Bloom-only keeps MotionBlur & DOF pruned with chained passthroughs
    const bloomOnly = g.compile({
      ...DEFAULT_RENDERER_CONFIG,
      post: { ...DEFAULT_RENDERER_CONFIG.post, bloom: true },
    }, { matrix: FEATURE_MATRIX_P1 });
    expect(bloomOnly.passes.some((p) => p.id === 'P16d_PostCompose')).toBe(true);
    expect(bloomOnly.passes.some((p) => p.id === 'P16b_MotionBlur')).toBe(false);
    expect(bloomOnly.passes.some((p) => p.id === 'P16c_DepthOfField')).toBe(false);
    expect(bloomOnly.fallbacks).toContainEqual({
      signal: POST_MOTION_BLUR_SIGNAL,
      policy: { passthrough: 'FinalHDR' },
    });
    expect(bloomOnly.fallbacks).toContainEqual({
      signal: POST_DOF_SIGNAL,
      policy: { passthrough: 'FinalHDR' },
    });
  });
});

describe('§8.3 Tangent-Plane JBU, 2×2 Nearest Depth, and 3-Tier Resolution', () => {
  it('picks nearest valid geometry texel per 2×2 block without averaging across silhouettes', () => {
    const rep = selectNearestDepth2x2Cpu([
      { z: 100, geom: 0, ox: 0, oy: 0 },
      { z: 8.5, geom: 1, ox: 1, oy: 0 },
      { z: 2.1, geom: 1, ox: 0, oy: 1 },
      { z: 8.4, geom: 1, ox: 1, oy: 1 },
    ]);
    expect(rep.z).toBeCloseTo(2.1, 6);
    expect(rep.ox).toBe(0);
    expect(rep.oy).toBe(1);
  });

  it('preserves slanted coplanar neighbours via tangent-plane distance and never outputs black seams on full rejection', () => {
    // Slanted wall at 45° (`N = [0.7071, 0, 0.7071]`): tap has large Δz = 0.5m
    // yet lies strictly on the SAME plane -> tangent-plane distance == 0!
    const n: readonly [number, number, number] = [Math.SQRT1_2, 0, Math.SQRT1_2];
    const centerPos: readonly [number, number, number] = [0, 0, -4];
    const coplanarTap: readonly [number, number, number] = [0.5, 0, -4.5];
    expect(tangentPlaneDistanceCpu(centerPos, n, coplanarTap)).toBeCloseTo(0, 6);

    const foregroundRes = jointBilateralUpsample2x2Cpu({
      centerPos,
      centerNormal: n,
      centerZ: 4.0,
      taps: [
        { value: [0.9, 0.1, 0.1, 0.8], pos: coplanarTap, normal: n, geom: 1, bilinearWeight: 0.25 },
        { value: [0.0, 0.9, 0.0, 0.2], pos: [0, 0, -9.0], normal: n, geom: 1, bilinearWeight: 0.25 },
        { value: [0.0, 0.9, 0.0, 0.2], pos: [0, 0, -9.0], normal: n, geom: 1, bilinearWeight: 0.25 },
        { value: [0.0, 0.9, 0.0, 0.2], pos: [0, 0, -9.0], normal: n, geom: 1, bilinearWeight: 0.25 },
      ],
    });
    expect(foregroundRes.usedFallback).toBe(false);
    expect(foregroundRes.value[0]).toBeGreaterThan(0.89); // zero bleed from background green!

    // All 4 taps far away -> fallback to closest matching tap (NEVER black 0!)
    const fallbackRes = jointBilateralUpsample2x2Cpu({
      centerPos,
      centerNormal: [0, 0, 1],
      centerZ: 4.0,
      taps: [
        { value: [0.8, 0.8, 0.8, 0.7], pos: [0, 0, -7.5], geom: 1, bilinearWeight: 0.25 },
        { value: [0.2, 0.2, 0.2, 0.3], pos: [0, 0, -15.0], geom: 1, bilinearWeight: 0.25 },
        { value: [0.2, 0.2, 0.2, 0.3], pos: [0, 0, -16.0], geom: 1, bilinearWeight: 0.25 },
        { value: [0.2, 0.2, 0.2, 0.3], pos: [0, 0, -17.0], geom: 1, bilinearWeight: 0.25 },
      ],
    });
    expect(fallbackRes.usedFallback).toBe(true);
    expect(fallbackRes.value[0]).toBeCloseTo(0.8, 5);
  });

  it('decouples displaySize / renderSize / signalSize and steps smoothly under DynamicResolutionController', () => {
    const tiers = computeResolutionTiers(1280, 720, {
      resolution: { internal: [960, 540], output: [1920, 1080], devicePixelRatio: 1.5, dynamic: true },
      transport: { ...DEFAULT_RENDERER_CONFIG.transport, scale: 0.5 },
      reflection: { ...DEFAULT_RENDERER_CONFIG.reflection, scale: 1.0 },
    }, 0.8);
    expect(tiers.displaySize).toEqual([1280, 720]);
    expect(tiers.physicalDisplaySize).toEqual([1920, 1080]);
    expect(tiers.devicePixelRatio).toBeCloseTo(1.5, 5);
    expect(tiers.renderSize[0]).toBeLessThan(tiers.displaySize[0]);
    expect(tiers.signalSize[0]).toBe(Math.ceil(tiers.renderSize[0] * 0.5));
    // §8.3: reflectionSignalSize is strictly decoupled from transport.scale
    expect(tiers.reflectionSignalSize[0]).toBe(tiers.renderSize[0]);
    expect(tiers.reflectionSignalScale).toBeCloseTo(1.0, 5);

    // Absolute `internal` ceiling: oversized hosts must not silently render above
    // the authored internal resolution (interactive 2.5K windows / Bistro FPS cliff).
    const capped = computeResolutionTiers(2552, 1261, {
      resolution: { internal: [1920, 1080], output: [1920, 1080], devicePixelRatio: 1, dynamic: false },
      transport: { ...DEFAULT_RENDERER_CONFIG.transport, scale: 0.5 },
      reflection: { ...DEFAULT_RENDERER_CONFIG.reflection, scale: 1.0 },
    });
    expect(capped.displaySize).toEqual([2552, 1261]);
    expect(capped.renderSize[0]).toBeLessThanOrEqual(1920);
    expect(capped.renderSize[1]).toBeLessThanOrEqual(1080);
    expect(capped.renderSize[0]).toBe(1920);
    expect(capped.renderSize[1]).toBe(1080);

    // §8.1 / §8.2 honest RenderGraph declarations:
    // P15 reads GBufferDepth & writes temporal:ResolvedOpaque, P16d writes post:ImportanceFeedback
    // (even when only MotionBlur is enabled without DOF), P07b tracks transport:GIFastHistory.
    const p15 = DEFERRED_PASSES.find((p) => p.id === 'P15_TemporalOutput')!;
    const p16d = DEFERRED_PASSES.find((p) => p.id === 'P16d_PostCompose')!;
    const p07b = DEFERRED_PASSES.find((p) => p.id === 'P07b_DiffuseResolve')!;
    expect(p15.reads).toContain('GBufferDepth');
    expect(p15.writes).toContain('temporal:ResolvedOpaque');
    expect(p16d.writes).toContain('post:ImportanceFeedback');
    expect(p07b.historyReads).toContain('transport:GIFastHistory');

    const ctrl = new DynamicResolutionController(60);
    let dropped = false;
    for (let i = 0; i < 30; i += 1) {
      if (ctrl.recordFrameMs(28, true)) dropped = true;
    }
    expect(dropped).toBe(true);
    expect(ctrl.currentScale).toBeLessThan(1.0);
    expect(ctrl.currentScale).toBeGreaterThanOrEqual(0.5);
  });
});

describe('§8.4 Single-Pass 2-MRT P07a & REBLUR-lite', () => {
  it('fuses P07a_Transport + P07a_SH into a single pass writing both signals', () => {
    const p07a = DEFERRED_PASSES.find((p) => p.id === 'P07a_Transport')!;
    expect(p07a.writes).toContain('DirectionalRadiance');
    expect(p07a.writes).toContain('transport:DirectionalSH');
    expect(DEFERRED_PASSES.some((p) => p.id === 'P07a_SH')).toBe(false);
  });

  it('implements REBLUR-lite dual fast/slow anti-lag, age-relaxed À-Trous phi, and hit-distance filter scaling', () => {
    const steady = reblurAntiLagWeightCpu({
      currentLuma: 0.52,
      slowHistoryLuma: 0.50,
      baseAlpha: 0.85,
    });
    const lightStep = reblurAntiLagWeightCpu({
      currentLuma: 2.50,
      slowHistoryLuma: 0.10,
      baseAlpha: 0.85,
    });
    expect(steady.lagFactor).toBe(0);
    expect(steady.effectiveAlpha).toBeCloseTo(0.85, 5);
    expect(lightStep.lagFactor).toBeGreaterThan(0.8);
    expect(lightStep.effectiveAlpha).toBeLessThan(0.35);

    const freshPhi = reblurAgeRelaxedLumaPhiCpu(0.0, 0.4);
    const maturePhi = reblurAgeRelaxedLumaPhiCpu(1.0, 0.4);
    expect(freshPhi).toBeCloseTo(1.2, 5);
    expect(maturePhi).toBeCloseTo(0.4, 5);

    const contactRadius = hitDistanceFilterRadiusCpu(0.02, 0.45);
    const farRadius = hitDistanceFilterRadiusCpu(3.0, 0.45);
    expect(contactRadius).toBeLessThan(farRadius * 0.35);
  });
});
