/**
 * Chapter 2 (docs/todo_features.md §2.1-§2.6) CPU oracle invariants.
 *
 * These modules are the executable contract that the WebGPU kernels mirror.
 * The GPU-side SIGNED A/B evidence lives in tools/p2/verify-gi-transport.mjs;
 * this file pins the pure-math semantics so a shader that drifts from the
 * oracle (e.g. the XeGTAO sin(h) inversion or a divergent feedback gain) is
 * caught in `pnpm test` before it ever reaches a render target.
 */
import { describe, expect, it } from 'vitest';
import {
  DEEP_LAYER_BIT_OFFSET,
  VISIBILITY_BINS,
  VISIBILITY_MASK_BITS,
  aoFromMask,
  bentNormalFromMask,
  binDirection,
  bytesToMask,
  combineLayerMasks,
  computeSharedVisibility,
  coneSpreadFromAo,
  deepMask,
  mergeVisibilityMasks,
  packMaskToBytes,
  popcount32,
  primaryMask,
  queryBit,
  sectorWeight,
  setBit,
  type SsilvbSectorSample,
} from './visibilityBitmask.js';
import {
  blendSpecularRadiance,
  diffuseIrradiance,
  evalCompactSh2,
  projectCompactSh2,
  roughSpecularRadiance,
  shBasis,
  shL1LobeGain,
  ssrBlendWeight,
  type RadianceSample,
  type Vec3,
} from './sh2.js';
import {
  MULTI_BOUNCE_MAX_GAIN,
  confidenceFromVisibility,
  feedbackGain,
  feedbackGainRgb,
  isBlackFieldStable,
  isMonotoneDecay,
  multiBounceSource,
  simulateMultiBounce,
  steadyStateBound,
} from './multiBounce.js';
import {
  XEGTAO_MIP_LEVELS,
  bentNormalFromSlices,
  computeXeGtaoMipDimensions,
  denoiseWeight,
  gtaoArcIntegral,
  gtaoInnerIntegral,
  gtaoThicknessFalloff,
  gtaoVisibility,
  weightedDepthMip,
} from './xegtao.js';
import {
  RC_CASCADES,
  atlasTexelToTiledProbe,
  cascadeAtlasLayout,
  cascadeAtlasSize,
  cascadeInterval,
  cascadeLodBias,
  directionFromBin,
  intervalMerge,
  mergeCascadeIntervals,
  ownershipWeight,
  probeGrid,
  type IntervalSample,
} from './radianceCascades.js';
import {
  MAX_HISTORY_FRAMES,
  composeMissTerm,
  guardBandConfidence,
  guardBandScale,
  guardBandUv,
  historyAlphaFromMaxFrames,
  missRadiance,
  registeredProbeWeight,
  selectDeepLayer,
  type DeepLayerSample,
} from './incrementalInputs.js';

const sector = (bin: number, occluded: boolean, radiance: Vec3 = [1, 1, 1]): SsilvbSectorSample => {
  const [x, y] = binDirection(bin);
  return { dir: [x, y, 0.5], radiance, weight: 1, occluded };
};

describe('§2.1 shared u32 visibility bitmask', () => {
  it('packs and unpacks every byte of a full 32-bit mask exactly', () => {
    for (const mask of [0, 1, 0xff, 0x0100, 0x8000, 0x12345678, 0xffffffff]) {
      expect(bytesToMask(packMaskToBytes(mask))).toBe(mask >>> 0);
    }
    expect(packMaskToBytes(0xdeadbeef)).toEqual([0xef, 0xbe, 0xad, 0xde]);
  });

  it('setBit / queryBit respect the 0..31 domain and stay unsigned', () => {
    const m = setBit(0, 31);
    expect(m).toBe(0x80000000);
    expect(m > 0).toBe(true);
    expect(queryBit(m, 31)).toBe(true);
    expect(queryBit(m, 30)).toBe(false);
    expect(setBit(0, -1)).toBe(0);
    expect(setBit(0, VISIBILITY_MASK_BITS)).toBe(0);
    expect(queryBit(0xffffffff, -1)).toBe(false);
  });

  it('popcount32 matches a reference bit count', () => {
    for (const mask of [0, 1, 0xff, 0x55555555, 0xaaaaaaaa, 0xffffffff, 0x9368a5c3]) {
      let expected = 0;
      for (let i = 0; i < 32; i += 1) expected += (mask >>> i) & 1;
      expect(popcount32(mask)).toBe(expected);
    }
  });

  it('splits low 16 primary bits from high 16 peeled bits', () => {
    const mask = combineLayerMasks(0b1010_1010_1010_1010, 0b0000_0000_1111_1111);
    expect(primaryMask(mask)).toBe(0b1010_1010_1010_1010);
    expect(deepMask(mask)).toBe(0b0000_0000_1111_1111);
    expect(DEEP_LAYER_BIT_OFFSET).toBe(16);
    expect(mergeVisibilityMasks(0xffff0000, 0x0000ffff)).toBe(0);
    expect(mergeVisibilityMasks(0xffffffff, 0xffffffff)).toBe(0xffffffff);
  });

  it('AO is the cosine-weighted OPEN-sector fraction and falls monotonically', () => {
    expect(aoFromMask(0)).toBe(1);
    expect(aoFromMask(0xffff)).toBe(0);
    // Setting peeled-layer bits must not change primary-layer AO.
    expect(aoFromMask(0xffff0000)).toBe(1);
    const aos: number[] = [];
    let mask = 0;
    for (let i = 0; i < VISIBILITY_BINS; i += 1) {
      aos.push(aoFromMask(mask, VISIBILITY_BINS));
      mask = setBit(mask, i);
    }
    aos.push(aoFromMask(mask, VISIBILITY_BINS));
    for (let i = 1; i < aos.length; i += 1) expect(aos[i]!).toBeLessThanOrEqual(aos[i - 1]! + 1e-9);
    expect(aos[0]).toBe(1);
    expect(aos[aos.length - 1]).toBe(0);
    expect(coneSpreadFromAo(1)).toBeCloseTo(0, 6);
    expect(coneSpreadFromAo(0)).toBeCloseTo(Math.PI / 2, 6);
  });

  it('bent normal is azimuthally unbiased on an open surface, tilts into open sectors, and falls back on full occlusion', () => {
    const t: Vec3 = [1, 0, 0];
    const b: Vec3 = [0, 1, 0];
    const n: Vec3 = [0, 0, 1];
    // Opposite sectors must carry identical cosine weights (no half-plane bias).
    for (let i = 0; i < VISIBILITY_BINS / 2; i += 1) {
      expect(sectorWeight(i, VISIBILITY_BINS)).toBeCloseTo(
        sectorWeight(i + VISIBILITY_BINS / 2, VISIBILITY_BINS),
        12,
      );
    }
    const open = bentNormalFromMask(0, t, b, n);
    expect(Math.hypot(...open)).toBeCloseTo(1, 6);
    expect(open[0]).toBeCloseTo(0, 6);
    expect(open[1]).toBeCloseTo(0, 6);
    expect(open[2]).toBeCloseTo(1, 6);

    const halfOpen = bentNormalFromMask(0x0000ff00, t, b, n);
    expect(Math.hypot(...halfOpen)).toBeCloseTo(1, 6);
    expect(halfOpen[1]).toBeGreaterThan(0.4);
    expect(halfOpen[2]).toBeGreaterThan(0);
    expect(bentNormalFromMask(0xffff, t, b, n)).toEqual(n);
    expect(Math.abs(open[0] - halfOpen[0]) + Math.abs(open[1] - halfOpen[1])).toBeGreaterThan(0.4);
  });

  it('computeSharedVisibility derives mask, AO, SH2 and confidence from the SAME sectors', () => {
    const sectors = Array.from({ length: VISIBILITY_BINS }, (_, i) => sector(i, i < 4, [i / 15, 0.5, 1]));
    const result = computeSharedVisibility(sectors);
    expect(popcount32(result.mask)).toBe(4);
    expect(result.ao).toBe(aoFromMask(result.mask));
    expect(result.ao).toBeLessThan(1);
    expect(result.ao).toBeGreaterThan(0);
    expect(result.confidence).toBeGreaterThan(0);
    expect(result.confidence).toBeLessThanOrEqual(1);
    expect(result.coneSpread).toBeGreaterThan(0);
    // L0 is the weighted mean radiance of the same 16 sector samples.
    const mean = projectCompactSh2(sectors).l0;
    expect(result.sh0).toEqual(mean);
    expect(result.sh1.every(Number.isFinite)).toBe(true);
    expect(result.bentNormal.every(Number.isFinite)).toBe(true);
  });
});

describe('§2.2 compact SH2 / L1 rough specular and SSR hand-off', () => {
  const isotropic: RadianceSample[] = [
    { dir: [1, 0, 0], radiance: [0.5, 0.5, 0.5], weight: 1 },
    { dir: [-1, 0, 0], radiance: [0.5, 0.5, 0.5], weight: 1 },
    { dir: [0, 1, 0], radiance: [0.5, 0.5, 0.5], weight: 1 },
    { dir: [0, -1, 0], radiance: [0.5, 0.5, 0.5], weight: 1 },
  ];
  const anisotropic: RadianceSample[] = [
    { dir: [1, 0, 0], radiance: [1, 1, 1], weight: 1 },
    { dir: [-1, 0, 0], radiance: [0.1, 0.1, 0.1], weight: 1 },
  ];

  it('projects an isotropic field to zero L1 and an anisotropic field to the bright direction', () => {
    expect(projectCompactSh2([]).l0).toEqual([0, 0, 0]);
    const flat = projectCompactSh2(isotropic);
    expect(flat.l0).toEqual([0.5, 0.5, 0.5]);
    expect(Math.hypot(...flat.l1)).toBeLessThan(1e-6);
    const directional = projectCompactSh2(anisotropic);
    expect(directional.l1[0]).toBeGreaterThan(0.5);
    expect(Math.abs(directional.l1[1])).toBeLessThan(1e-9);
    expect(directional.lobeWidth).toBeGreaterThan(0);
    expect(directional.lobeWidth).toBeLessThanOrEqual(Math.PI / 2);
    expect(shBasis([0, 1, 0])).toHaveLength(4);
  });

  it('SH evaluation / diffuse / rough-specular stay non-negative and directional', () => {
    const f = projectCompactSh2(anisotropic);
    const bright = evalCompactSh2(f, [1, 0, 0]);
    const dark = evalCompactSh2(f, [-1, 0, 0]);
    expect(bright[0]).toBeGreaterThan(dark[0]);
    expect(evalCompactSh2(f, [0, 0, 1])[0]).toBeGreaterThan(0);
    expect(diffuseIrradiance(f, [1, 0, 0])[0]).toBeGreaterThan(diffuseIrradiance(f, [-1, 0, 0])[0]);
    expect(roughSpecularRadiance(f, [1, 0, 0], 0.05, [1, 1, 1])[0])
      .toBeGreaterThan(roughSpecularRadiance(f, [-1, 0, 0], 0.05, [1, 1, 1])[0]);
    for (const v of [bright, dark, diffuseIrradiance(f, [0, 0, 1])]) {
      expect(v.every((c) => Number.isFinite(c) && c >= 0)).toBe(true);
    }
  });

  it('L1 lobe gain and SSR weight are continuous and monotone in roughness', () => {
    expect(shL1LobeGain(0)).toBeCloseTo(1, 9);
    expect(shL1LobeGain(1)).toBeLessThan(0.05);
    expect(ssrBlendWeight(0)).toBe(1);
    expect(ssrBlendWeight(0.48)).toBe(0);
    expect(ssrBlendWeight(1)).toBe(0);
    let previousGain = Infinity;
    let previousSsr = Infinity;
    for (let r = 0; r <= 1.0001; r += 0.05) {
      const gain = shL1LobeGain(r);
      const ssr = ssrBlendWeight(r);
      expect(gain).toBeGreaterThanOrEqual(0);
      expect(gain).toBeLessThanOrEqual(1);
      expect(gain).toBeLessThanOrEqual(previousGain + 1e-9);
      expect(ssr).toBeGreaterThanOrEqual(0);
      expect(ssr).toBeLessThanOrEqual(1);
      expect(ssr).toBeLessThanOrEqual(previousSsr + 1e-9);
      previousGain = gain;
      previousSsr = ssr;
    }
    // No threshold hard cut: neighbouring samples are close.
    for (let r = 0.1; r < 0.5; r += 0.02) {
      expect(Math.abs(ssrBlendWeight(r) - ssrBlendWeight(r + 0.01))).toBeLessThan(0.15);
    }
  });

  it('blendSpecularRadiance hits the sharp / wide endpoints exactly', () => {
    const sharp: Vec3 = [2, 0, 0];
    const wide: Vec3 = [0, 0, 3];
    expect(blendSpecularRadiance(sharp, wide, 0)).toEqual(sharp);
    expect(blendSpecularRadiance(sharp, wide, 0.48)).toEqual(wide);
    const mid = blendSpecularRadiance(sharp, wide, 0.3);
    expect(mid[0]).toBeGreaterThan(0);
    expect(mid[0]).toBeLessThan(2);
    expect(mid[2]).toBeGreaterThan(0);
    expect(mid[2]).toBeLessThan(3);
  });
});

describe('§2.3 controlled multi-bounce energy invariants (T15)', () => {
  it('feedback gain is strictly below 1, chromatic-preserving, metallic-gated and disabled-aware', () => {
    expect(MULTI_BOUNCE_MAX_GAIN).toBeLessThan(1);
    expect(feedbackGain(0.92, 0.75)).toBeCloseTo(MULTI_BOUNCE_MAX_GAIN, 12);
    expect(feedbackGain(10, 10)).toBeCloseTo(MULTI_BOUNCE_MAX_GAIN, 12);
    expect(feedbackGain(1, 1, false)).toBe(0);
    expect(feedbackGain(0, 1)).toBe(0);
    expect(feedbackGain(0.4, 0.5)).toBeLessThan(feedbackGain(0.8, 0.5));
    expect(multiBounceSource([1, 1, 1], [0, 0, 0], [1, 1, 1], -3)).toEqual([1, 1, 1]);
    // Pure red diffuse wall absorbs green/blue on secondary bounces; pure metal has zero diffuse bounce.
    const redGain = feedbackGainRgb([0.9, 0, 0], 0, 0.75);
    expect(redGain[0]).toBeGreaterThan(0.2);
    expect(redGain[0]).toBeLessThanOrEqual(MULTI_BOUNCE_MAX_GAIN);
    expect(redGain[1]).toBe(0);
    expect(redGain[2]).toBe(0);
    expect(feedbackGainRgb([0.9, 0.9, 0.9], 1, 0.75)).toEqual([0, 0, 0]);
  });

  it('lighting revision or an invalid history kills the confidence term', () => {
    expect(confidenceFromVisibility(1, 1, 1, true)).toBe(0);
    expect(confidenceFromVisibility(1, 1, 0)).toBe(0);
    expect(confidenceFromVisibility(1, 1, 1)).toBeCloseTo(1, 9);
    expect(confidenceFromVisibility(0, 1, 1)).toBeLessThan(confidenceFromVisibility(1, 1, 1));
    expect(steadyStateBound([1, 1, 1], 1)[0]).toBe(Number.POSITIVE_INFINITY);
  });

  it('a black field never self-illuminates', () => {
    const series = simulateMultiBounce(Array.from({ length: 24 }, () => [0, 0, 0] as Vec3), 0.2, 0.9);
    expect(isBlackFieldStable(series)).toBe(true);
    expect(series).toHaveLength(24);
  });

  it('a constant field converges under the analytic geometric-series bound', () => {
    for (const alpha of [0, 0.5, 0.95]) {
      const direct = Array.from({ length: 200 }, () => [1, 0.5, 0.25] as Vec3);
      const series = simulateMultiBounce(direct, 0.2, alpha);
      const bound = steadyStateBound([1, 0.5, 0.25], 0.2);
      for (const frame of series) {
        for (let c = 0; c < 3; c += 1) {
          expect(frame[c]).toBeGreaterThanOrEqual(0);
          expect(frame[c]).toBeLessThanOrEqual(bound[c]! + 1e-9);
        }
      }
      expect(series[199]![0]).toBeGreaterThan(series[0]![0]);
      expect(series[199]![0]).toBeLessThanOrEqual(bound[0]);
      expect(series[199]![0]).toBeGreaterThan(bound[0] * 0.9);
    }
  });

  it('a light-off step decays monotonically without a hard clamp', () => {
    const lit = Array.from({ length: 20 }, () => [1, 1, 1] as Vec3);
    const dark = Array.from({ length: 16 }, () => [0, 0, 0] as Vec3);
    const series = simulateMultiBounce([...lit, ...dark], 0.2, 0.35);
    const step = series.slice(20);
    expect(isMonotoneDecay(step)).toBe(true);
    expect(step[step.length - 1]![0]).toBeLessThan(step[0]![0]);
    expect(step.every((v) => v.every((c) => Number.isFinite(c) && c >= 0))).toBe(true);
    expect(isMonotoneDecay([[1, 1, 1] as Vec3, [2, 2, 2] as Vec3])).toBe(false);
  });
});

describe('§2.4 XeGTAO independent baseline math', () => {
  it('weighted depth mip ignores sky texels and never invents a surface', () => {
    const samples = [
      { depth: 2, geom: 1, weight: 1 },
      { depth: 4, geom: 1, weight: 1 },
      { depth: 100, geom: 0, weight: 1 }, // sky sentinel
    ];
    const mip = weightedDepthMip(samples, 2, 10);
    expect(mip).toBeGreaterThanOrEqual(2);
    expect(mip).toBeLessThanOrEqual(4);
    expect(weightedDepthMip([{ depth: 100, geom: 0, weight: 1 }], 2, 10)).toBe(2);
  });

  it('the analytic horizon integral is 0 for a closed and 1 for an open hemisphere', () => {
    // This pins the sin(h) direction bug: an open horizon must be FULLY lit.
    expect(gtaoArcIntegral(0, 0)).toBeCloseTo(0, 9);
    expect(gtaoInnerIntegral(0, 0, 0)).toBeCloseTo(0, 9);
    expect(gtaoInnerIntegral(Math.PI / 2, Math.PI / 2, 0)).toBeCloseTo(1, 9);
    expect(gtaoInnerIntegral(Math.PI / 4, Math.PI / 4, 0)).toBeGreaterThan(0);
    expect(gtaoInnerIntegral(Math.PI / 4, Math.PI / 4, 0)).toBeLessThan(1);
    expect(gtaoVisibility([])).toBe(1);
    expect(gtaoVisibility([1, 1, 1])).toBe(1);
    expect(gtaoVisibility([0, 0, 0])).toBe(0);
    expect(gtaoThicknessFalloff(0, 1.2, 0.35)).toBe(1);
    expect(gtaoThicknessFalloff(1.2, 1.2, 0.35)).toBeLessThan(0.4);
  });

  it('bent normal and bilateral denoise reject silhouettes', () => {
    const bent = bentNormalFromSlices([
      { dir: [1, 0], visibility: 1 },
      { dir: [0, 0], visibility: 0 },
    ]);
    expect(Math.hypot(...bent)).toBeCloseTo(1, 6);
    expect(bent[0]).toBeGreaterThan(0);
    expect(denoiseWeight(0, 0)).toBeCloseTo(1, 9);
    expect(denoiseWeight(10, 0)).toBeLessThan(1e-6);
    expect(denoiseWeight(0, 0.9)).toBeLessThan(1e-3);
  });

  it('builds an odd-dimension-safe 5-level mip ladder', () => {
    const dims = computeXeGtaoMipDimensions(5, 3);
    expect(dims).toHaveLength(XEGTAO_MIP_LEVELS);
    for (let i = 0; i < dims.length; i += 1) {
      expect(dims[i]!.level).toBe(i);
      expect(dims[i]!.width).toBeGreaterThanOrEqual(1);
      expect(dims[i]!.height).toBeGreaterThanOrEqual(1);
      if (i > 0) {
        expect(dims[i]!.width).toBeLessThanOrEqual(dims[i - 1]!.width);
        expect(dims[i]!.height).toBeLessThanOrEqual(dims[i - 1]!.height);
      }
    }
  });
});

describe('§2.5 Radiance Cascades ordered interval transport', () => {
  it('merges intervals with ordered transmittance, not a plain colour sum', () => {
    const a: IntervalSample = { radiance: [1, 0, 0], transmittance: 0.5, confidence: 0.8 };
    const b: IntervalSample = { radiance: [0, 2, 0], transmittance: 0.25, confidence: 0.5 };
    const merged = intervalMerge(a, b);
    expect(merged.radiance).toEqual([1, 1, 0]);
    expect(merged.transmittance).toBeCloseTo(0.125, 12);
    expect(merged.confidence).toBeCloseTo(0.4, 12);
    expect(intervalMerge(b, a).radiance).not.toEqual(merged.radiance);
    // Transmittance must stay a probability-like [0,1] quantity.
    expect(intervalMerge(
      { radiance: [0, 0, 0], transmittance: 2, confidence: 1 },
      { radiance: [0, 0, 0], transmittance: -1, confidence: 1 },
    ).transmittance).toBe(0);
  });

  it('folds all three cascades from near to far associatively', () => {
    const levels = RC_CASCADES.map((level) => ({
      radiance: [level.index + 1, 0, 0] as Vec3,
      transmittance: 0.8 - level.index * 0.2,
      confidence: 0.9,
    }));
    const folded = mergeCascadeIntervals(levels);
    const manual = intervalMerge(intervalMerge(levels[0]!, levels[1]!), levels[2]!);
    expect(folded.radiance).toEqual(manual.radiance);
    expect(folded.transmittance).toBeCloseTo(manual.transmittance, 12);
    expect(folded.transmittance).toBeGreaterThanOrEqual(0);
    expect(folded.transmittance).toBeLessThanOrEqual(1);
    expect(mergeCascadeIntervals([]).transmittance).toBe(1);
    expect(RC_CASCADES.map((l) => l.stride)).toEqual([8, 16, 32]);
    expect(RC_CASCADES.map((l) => l.directions)).toEqual([16, 64, 256]);
    for (let i = 1; i < RC_CASCADES.length; i += 1) {
      expect(RC_CASCADES[i]!.near).toBe(RC_CASCADES[i - 1]!.far);
      expect(cascadeLodBias(i)).toBeGreaterThan(cascadeLodBias(i - 1));
    }
    expect(cascadeInterval(RC_CASCADES[0]!, 0)).toEqual([0.05, 1.5]);
    expect(directionFromBin(0, 16)).toEqual([1, 0]);
  });

  it('ownership rejects cross-silhouette and back-facing probes', () => {
    expect(ownershipWeight(2, 100, [0, 0, 1], [0, 0, 1], 0.5)).toBeCloseTo(0, 9);
    expect(ownershipWeight(2, 2, [0, 0, 1], [0, 0, -1], 0.5)).toBeCloseTo(0, 9);
    expect(ownershipWeight(0, 2, [0, 0, 1], [0, 0, 1], 0.5)).toBe(0);
    expect(ownershipWeight(2, 2.02, [0, 0, 1], [0, 0, 1], 0.5)).toBeGreaterThan(0.9);
  });

  it('tiled atlas keeps both dimensions bounded and inverts texel -> probe', () => {
    expect(probeGrid(960, 540, 8)).toEqual({ width: 120, height: 68 });
    expect(cascadeAtlasSize(960, 540, RC_CASCADES[2]!).height).toBeGreaterThan(2048);
    const layout = cascadeAtlasLayout(1920, 1080, RC_CASCADES[2]!, 2048);
    expect(layout.atlasWidth).toBeLessThanOrEqual(2048);
    expect(layout.atlasHeight).toBeLessThanOrEqual(2048);
    expect(layout.tileCols * layout.tileRows).toBeGreaterThanOrEqual(layout.directions);
    const hit = atlasTexelToTiledProbe(3 * layout.tileCols + 5, 7 * layout.tileRows + 9, layout);
    expect(hit.probeX).toBe(3);
    expect(hit.probeY).toBe(7);
    expect(hit.bin).toBe(9 * layout.tileCols + 5);
    expect(hit.bin).toBeLessThan(layout.directions);
    expect(hit.valid).toBe(true);
    expect(atlasTexelToTiledProbe(layout.atlasWidth, 0, layout).valid).toBe(false);
  });
});

describe('§2.6 guard band, depth peel, miss policy and dynamic history', () => {
  it('historyMaxFrames maps monotonically into a bounded alpha', () => {
    expect(historyAlphaFromMaxFrames(0)).toBe(0);
    expect(historyAlphaFromMaxFrames(1)).toBeCloseTo(0.5, 9);
    expect(historyAlphaFromMaxFrames(MAX_HISTORY_FRAMES)).toBeCloseTo(0.95, 9);
    expect(historyAlphaFromMaxFrames(1000)).toBeCloseTo(0.95, 9);
    let previous = -1;
    for (let n = 0; n <= 64; n += 1) {
      const alpha = historyAlphaFromMaxFrames(n);
      expect(alpha).toBeGreaterThanOrEqual(previous);
      expect(alpha).toBeLessThan(1);
      previous = alpha;
    }
  });

  it('guard band insets the viewport and attenuates taps outside it', () => {
    expect(guardBandScale(960, 540, 0)).toEqual([1, 1]);
    const scale = guardBandScale(960, 540, 32);
    expect(scale[0]).toBeLessThan(1);
    expect(scale[1]).toBeLessThan(scale[0]);
    expect(scale.every((s) => s >= 0.5 && s <= 1)).toBe(true);
    expect(guardBandUv(0.5, 0.5, scale)).toEqual([0.5, 0.5]);
    const inset = guardBandUv(0, 0, scale);
    expect(inset[0]).toBeGreaterThan(0);
    expect(inset[1]).toBeGreaterThan(0);
    expect(guardBandConfidence(0.5, 0.5, scale)).toBe(1);
    const midBandX = (1 - scale[0]) / 4;
    expect(guardBandConfidence(midBandX, 0.5, scale)).toBeCloseTo(0.5, 6);
    expect(guardBandConfidence(0, 0.5, scale)).toBe(0);
    expect(guardBandConfidence(-0.05, 0.5, [1, 1])).toBe(0);
    expect(guardBandConfidence(0.5, 0.5, [1, 1])).toBe(1);
  });

  it('three miss policies are distinct and strict_screen forces the zero policy', () => {
    const env: Vec3 = [1, 1, 1];
    const probe: Vec3 = [2, 2, 2];
    expect(missRadiance('zero_with_confidence', env, probe, 1, false)).toEqual([0, 0, 0]);
    expect(missRadiance('environment_fallback', env, probe, 1, false)).toEqual(env);
    expect(missRadiance('registered_probe', env, probe, 1, false)).toEqual(probe);
    expect(missRadiance('registered_probe', env, probe, 0.5, false)).toEqual([1, 1, 1]);
    for (const policy of ['zero_with_confidence', 'environment_fallback', 'registered_probe'] as const) {
      expect(missRadiance(policy, env, probe, 1, true)).toEqual([0, 0, 0]);
    }
    expect(registeredProbeWeight(0.5, 0.5)).toBeCloseTo(0.25, 9);
  });

  it('depth peel accepts behind-occluder parallel/angled walls and rejects in-front or opposing shells', () => {
    const primary: DeepLayerSample = { depth: 1, normal: [0, 0, 1], radiance: [0, 0, 0], valid: 1 };
    const parallelBehind: DeepLayerSample = { depth: 2, normal: [0, 0, 1], radiance: [3, 3, 3], valid: 1 };
    expect(selectDeepLayer(primary, parallelBehind)).toEqual({ weight: 1, radiance: [3, 3, 3] });
    const angledBehind: DeepLayerSample = { depth: 2, normal: [1, 0, 0], radiance: [3, 3, 3], valid: 1 };
    expect(selectDeepLayer(primary, angledBehind).weight).toBeGreaterThan(0.3);
    expect(selectDeepLayer(primary, { ...parallelBehind, depth: 0.5 }).weight).toBe(0);
    expect(selectDeepLayer(primary, { ...parallelBehind, normal: [0, 0, -1] }).weight).toBe(0);
    expect(selectDeepLayer(primary, { ...parallelBehind, valid: 0 }).weight).toBe(0);
    expect(composeMissTerm(
      'registered_probe', [1, 1, 1], [2, 2, 2], 0.5,
      { weight: 1, radiance: [3, 3, 3] }, false,
    )).toEqual([4, 4, 4]);
    expect(composeMissTerm(
      'registered_probe', [1, 1, 1], [2, 2, 2], 0.5,
      { weight: 1, radiance: [3, 3, 3] }, true,
    )).toEqual([0, 0, 0]);
  });
});
