import { describe, expect, it } from 'vitest';
import {
  DEFAULT_GLOBAL_FOG_MEDIUM,
  accumulateMediumCpu,
  computeFroxelDimensions,
  elek2013AngularSigma,
  elek2013LevelWeights,
  evaluateElekFsssBCpu,
  evaluateLocalVolumeWeightCpu,
  fogHistoryAlpha,
  froxelDistToNormU,
  froxelSliceDist,
  froxelSliceSegment,
  hashMediumRevision,
  henyeyGreensteinGain,
  henyeyGreensteinPhase,
  integrateFroxelRayCpu,
  reprojectWorldToPrevFroxelUvw,
  type LocalFogVolumeSpec,
} from './froxelMath.js';

describe('§4 Froxel Volumetric Fog & FSSS-B math oracle', () => {
  it('§4.1 Henyey-Greenstein phase integrates to 1 over the sphere and peaks forward for g > 0', () => {
    // Numerical spherical integral: 2*pi * integral_{-1}^{1} p_g(u) du === 1
    for (const g of [-0.6, 0, 0.35, 0.65, 0.85]) {
      const steps = 4096;
      const du = 2 / steps;
      let sum = 0;
      for (let i = 0; i < steps; i += 1) {
        const u = -1 + (i + 0.5) * du;
        sum += henyeyGreensteinPhase(u, g) * du;
      }
      expect(sum * 2 * Math.PI).toBeCloseTo(1.0, 3);
    }
    expect(henyeyGreensteinGain(0.5, 0)).toBeCloseTo(1.0, 6);
    expect(henyeyGreensteinPhase(1, 0.65)).toBeGreaterThan(henyeyGreensteinPhase(0, 0.65) * 10);
    expect(henyeyGreensteinPhase(1, 0.65)).toBeGreaterThan(henyeyGreensteinPhase(-1, 0.65) * 30);
  });

  it('§4.4 configurable 3D Froxel grid dimensions honour tilePixels and depthSlices cleanly', () => {
    const d1280 = computeFroxelDimensions(1280, 720, 8, 48);
    expect([d1280.gridX, d1280.gridY, d1280.gridZ]).toEqual([160, 90, 48]);
    expect(d1280.totalVoxels).toBe(160 * 90 * 48);

    const dCoarse = computeFroxelDimensions(1280, 720, 16, 24);
    expect([dCoarse.gridX, dCoarse.gridY, dCoarse.gridZ]).toEqual([80, 45, 24]);

    // Slice distance bijection round-trip
    for (const u of [0, 0.1, 0.35, 0.72, 1.0]) {
      const d = froxelSliceDist(u, 40);
      expect(froxelDistToNormU(d, 40)).toBeCloseTo(u, 6);
    }
    const seg = froxelSliceSegment(10, 48, 40);
    expect(seg.segmentLengthMeters).toBeGreaterThan(0);
    expect(seg.dMid).toBeGreaterThan(seg.d0);
    expect(seg.dMid).toBeLessThan(seg.d1);
  });

  it('§4.2 local fog volume voxelization is strictly order-independent under arbitrary permutations', () => {
    const volumes: LocalFogVolumeSpec[] = [
      {
        id: 'box_a',
        kind: 'box',
        center: [0, 1.2, -3],
        halfExtents: [2, 1.5, 2],
        falloff: 0.25,
        sigmaA: [0.02, 0.06, 0.12],
        sigmaS: [0.08, 0.05, 0.02],
        emission: [0.04, 0.02, 0.01],
        phaseG: 0.65,
      },
      {
        id: 'sphere_b',
        kind: 'sphere',
        center: [0.4, 1.4, -3.2],
        halfExtents: [1.6, 1.3, 1.6],
        falloff: 0.3,
        sigmaA: [0.09, 0.03, 0.01],
        sigmaS: [0.03, 0.09, 0.11],
        emission: [0.01, 0.03, 0.05],
        phaseG: 0.3,
      },
      {
        id: 'noise_c',
        kind: 'noise_box',
        center: [-0.2, 1.1, -2.8],
        halfExtents: [2.2, 1.4, 2.2],
        falloff: 0.2,
        sigmaA: [0.01, 0.02, 0.03],
        sigmaS: [0.05, 0.06, 0.07],
        phaseG: 0.5,
      },
    ];

    const point: readonly [number, number, number] = [0.15, 1.3, -3.05];
    const orderABC = accumulateMediumCpu(point, DEFAULT_GLOBAL_FOG_MEDIUM, volumes);
    const orderCBA = accumulateMediumCpu(point, DEFAULT_GLOBAL_FOG_MEDIUM, [volumes[2]!, volumes[1]!, volumes[0]!]);
    const orderBCA = accumulateMediumCpu(point, DEFAULT_GLOBAL_FOG_MEDIUM, [volumes[1]!, volumes[2]!, volumes[0]!]);

    for (let c = 0; c < 3; c += 1) {
      expect(orderABC.sigmaA[c]).toBeCloseTo(orderCBA.sigmaA[c]!, 10);
      expect(orderABC.sigmaS[c]).toBeCloseTo(orderBCA.sigmaS[c]!, 10);
      expect(orderABC.sigmaT[c]).toBeCloseTo(orderCBA.sigmaT[c]!, 10);
      expect(orderABC.emission[c]).toBeCloseTo(orderBCA.emission[c]!, 10);
    }
    expect(orderABC.phaseG).toBeCloseTo(orderCBA.phaseG, 10);
    expect(orderABC.phaseG).toBeCloseTo(orderBCA.phaseG, 10);

    // Outside volume bounds -> strictly 0 weight
    expect(evaluateLocalVolumeWeightCpu([10, 10, 10], volumes[0]!)).toBe(0);
    // Inside sphere center -> 1, outside radius -> 0
    expect(evaluateLocalVolumeWeightCpu([0.4, 1.4, -3.2], volumes[1]!)).toBe(1);
    expect(evaluateLocalVolumeWeightCpu([0.4 + 1.65, 1.4, -3.2], volumes[1]!)).toBe(0);

    // Medium revision hash changes when a local volume moves
    const moved = volumes.map((v, i) => (i === 0 ? { ...v, center: [1.5, 1.2, -3] as const } : v));
    expect(hashMediumRevision(DEFAULT_GLOBAL_FOG_MEDIUM, volumes))
      .not.toBe(hashMediumRevision(DEFAULT_GLOBAL_FOG_MEDIUM, moved));
  });

  it('§4.3 3D world-space temporal reprojection maps stationary voxels accurately and rejects out-of-frustum points', () => {
    expect(fogHistoryAlpha(0)).toBe(0);
    expect(fogHistoryAlpha(8)).toBeCloseTo(8 / 9, 6);
    expect(fogHistoryAlpha(16)).toBeGreaterThan(fogHistoryAlpha(8));

    // Identity camera at origin looking -Z (prevViewRows = identity)
    const idRows: readonly [
      readonly [number, number, number, number],
      readonly [number, number, number, number],
      readonly [number, number, number, number],
    ] = [
      [1, 0, 0, 0],
      [0, 1, 0, 0],
      [0, 0, 1, 0],
    ];
    const tanHalfFov = Math.tan((60 * Math.PI) / 360);
    const hit = reprojectWorldToPrevFroxelUvw([0, 0, -10], idRows, tanHalfFov, 16 / 9, 40);
    expect(hit.inBounds).toBe(true);
    expect(hit.uvw[0]).toBeCloseTo(0.5, 5);
    expect(hit.uvw[1]).toBeCloseTo(0.5, 5);
    expect(hit.uvw[2]).toBeCloseTo(froxelDistToNormU(10, 40), 5);

    // Behind previous camera -> out of bounds
    const behind = reprojectWorldToPrevFroxelUvw([0, 0, +2], idRows, tanHalfFov, 16 / 9, 40);
    expect(behind.inBounds).toBe(false);
  });

  it('§4.4 RGB transmittance separates channel attenuation AND pure absorption yields tau_s === 0', () => {
    // Pure absorption medium: sigmaA = [0.2, 0.05, 0.01], sigmaS = [0, 0, 0]
    const slices = Array.from({ length: 16 }, () => ({
      q: [0, 0, 0] as const,
      sigmaT: [0.2, 0.05, 0.01] as const,
      sigmaSLuma: 0,
      segmentLengthMeters: 0.5,
    }));
    const rgbResult = integrateFroxelRayCpu(slices, 'rgb');
    expect(rgbResult.tauS).toBe(0);
    // Exact Beer-Lambert per channel: exp(-0.2*8) < exp(-0.05*8) < exp(-0.01*8)
    expect(rgbResult.transmittance[0]).toBeCloseTo(Math.exp(-1.6), 5);
    expect(rgbResult.transmittance[1]).toBeCloseTo(Math.exp(-0.4), 5);
    expect(rgbResult.transmittance[2]).toBeCloseTo(Math.exp(-0.08), 5);
    expect(rgbResult.transmittance[2]).toBeGreaterThan(rgbResult.transmittance[0] * 3);

    // Scalar mode collapses all 3 channels to equal luminance transmittance
    const scalarResult = integrateFroxelRayCpu(slices, 'scalar');
    expect(scalarResult.transmittance[0]).toBeCloseTo(scalarResult.transmittance[1], 6);
    expect(scalarResult.transmittance[1]).toBeCloseTo(scalarResult.transmittance[2], 6);
    expect(scalarResult.tauS).toBe(0);
  });

  it('§4.5 Elek 2013 FSSS-B produces strictly zero blur at tau_s = 0 and blocks background bleed onto foreground occluders', () => {
    // Zero scattering optical depth -> zero angular sigma and identity output
    expect(elek2013AngularSigma(0, 0.6)).toBe(0);
    expect(elek2013AngularSigma(0.6, 0.2)).toBeGreaterThan(elek2013AngularSigma(0.6, 0.8));

    const weights = elek2013LevelWeights(0.8, 0.5, 5);
    expect(weights).toHaveLength(5);
    expect(weights.reduce((a, b) => a + b, 0)).toBeCloseTo(1.0, 6);

    // Pure-absorption check: tau_s === 0 -> output equals center radiance bit-for-bit
    const zeroScat = evaluateElekFsssBCpu(
      { color: 0.05, depth: 2.0, tauS: 0 },
      [{ sample: { color: 15.0, depth: 2.0, tauS: 0 }, scaleIndex: 0 }],
      { strength: 1.0, phaseG: 0.5, tauT: 1.2, mipLevels: 5, opticalDepthPower: 1 },
    );
    expect(zeroScat).toBe(0.05);

    // Foreground pillar protection: dark foreground pillar (depth=2.0) in front
    // of a bright background neon (depth=6.0) must suffer dramatically less bleed
    // than a dark background wall at the same depth (depth=6.0) beside the neon!
    const pillarFront = evaluateElekFsssBCpu(
      { color: 0.02, depth: 2.0, tauS: 0.45 },
      [
        { sample: { color: 0.02, depth: 2.0, tauS: 0.45 }, scaleIndex: 0 },
        { sample: { color: 12.0, depth: 6.0, tauS: 0.45 }, scaleIndex: 0 },
      ],
      { strength: 0.85, phaseG: 0.55, tauT: 0.55, mipLevels: 5, opticalDepthPower: 1 },
    );
    const wallBesideNeon = evaluateElekFsssBCpu(
      { color: 0.02, depth: 6.0, tauS: 0.45 },
      [
        { sample: { color: 0.02, depth: 6.0, tauS: 0.45 }, scaleIndex: 0 },
        { sample: { color: 12.0, depth: 6.0, tauS: 0.45 }, scaleIndex: 0 },
      ],
      { strength: 0.85, phaseG: 0.55, tauT: 0.55, mipLevels: 5, opticalDepthPower: 1 },
    );
    expect(wallBesideNeon).toBeGreaterThan(1.0);
    expect(pillarFront).toBeLessThan(0.04);
    expect(wallBesideNeon / Math.max(pillarFront, 1e-6)).toBeGreaterThan(25);
  });
});
