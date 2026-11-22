import { describe, expect, it } from 'vitest';
import {
  AVBOIT_DEFAULT_DEPTH_OFFSET,
  AVBOIT_MAX_PHYSICAL_SLICES,
  AVBOIT_SPAN_EMPTY,
  AVBOIT_SPAN_END,
  AVBOIT_SPAN_MID,
  AVBOIT_SPAN_SINGLE,
  AVBOIT_SPAN_START,
  alphaToMonoTau,
  buildDepthWarpLutCpu,
  checkColorOverflow,
  checkMonoOverflow,
  packColorExtinction10,
  packMonoExtinction8,
  quantizeColorExtinction10,
  quantizeMonoExtinction8,
  sampleDepthWarpCpu,
  simulateAvboitRayCpu,
  tintedGlassToColorTau,
  unpackColorExtinction10,
  unpackMonoExtinction8,
  viewZToVirtualSlice,
  virtualSliceToViewZ,
  type AvboitFragmentSample,
} from './avboitMath.js';
import {
  AVBOIT_PARTICLE_COUNT,
  evaluateParticleCpu,
  particleEmitterBounds,
  presetToCode,
} from './particles.js';

describe('§3 AVBOIT adaptive depth warp, packed atomics, T09 invariants & particles', () => {
  it('virtual log-depth mapping is monotonic and invertible', () => {
    const near = 0.05;
    const far = 100;
    const vSlices = 2048;
    let prev = -1;
    for (const z of [0.05, 0.25, 1.0, 3.5, 12.0, 45.0, 100.0]) {
      const s = viewZToVirtualSlice(z, near, far, vSlices);
      expect(s).toBeGreaterThan(prev);
      prev = s;
      expect(virtualSliceToViewZ(s, near, far, vSlices)).toBeCloseTo(z, 4);
    }
  });

  it('auto-halves virtual resolution when occupied slices exceed physical budget (128)', () => {
    // Full frustum span at 2048 virtual slices requires 2048 > 128 physical slices;
    // GPU-mirrored halving must converge to <= 128 without any CPU readback.
    const lut = buildDepthWarpLutCpu([{ zMin: 0.05, zMax: 100 }], 0.05, 100, 2048, 128);
    expect(lut.halvingShift).toBeGreaterThanOrEqual(4);
    expect(lut.activeVirtualSlices).toBeLessThanOrEqual(128);
    expect(lut.usedPhysicalSlices).toBeLessThanOrEqual(AVBOIT_MAX_PHYSICAL_SLICES);
    expect(lut.usedPhysicalSlices).toBeGreaterThan(0);
  });

  it('marks START / MID / END / SINGLE / EMPTY span flags and forbids cross-gap interpolation', () => {
    const lut = buildDepthWarpLutCpu(
      [
        { zMin: 1.5, zMax: 1.501 }, // single thin card
        { zMin: 4.0, zMax: 5.5 },   // continuous volume span
      ],
      0.05,
      100,
      2048,
      128,
    );
    const flags = new Set(lut.entries.map((e) => e.spanFlag));
    expect(flags.has(AVBOIT_SPAN_EMPTY)).toBe(true);
    expect(flags.has(AVBOIT_SPAN_START)).toBe(true);
    expect(flags.has(AVBOIT_SPAN_MID)).toBe(true);
    expect(flags.has(AVBOIT_SPAN_END)).toBe(true);
    for (const entry of lut.entries) {
      if (
        entry.spanFlag === AVBOIT_SPAN_EMPTY
        || entry.spanFlag === AVBOIT_SPAN_END
        || entry.spanFlag === AVBOIT_SPAN_SINGLE
      ) {
        expect(entry.allowInterpNext).toBe(0);
      }
    }
    const cardSample = sampleDepthWarpCpu(lut, 1.5);
    const volSample = sampleDepthWarpCpu(lut, 4.0);
    // Disconnected spans must be separated by at least the 2-slice guard gap
    expect(volSample.slice0 - cardSample.slice0).toBeGreaterThanOrEqual(3);
  });

  it('packs/unpacks 8|8|8|8 mono and 10|10|10 colour extinction and detects lock-free overflow', () => {
    const q = [0.2, 0.5, 0.8, 0.92].map((a) => quantizeMonoExtinction8(alphaToMonoTau(a)));
    const packedMono = packMonoExtinction8(q[0]!, q[1]!, q[2]!, q[3]!);
    for (let lane = 0; lane < 4; lane += 1) {
      const recovered = unpackMonoExtinction8(packedMono, lane);
      expect(Math.abs(recovered - alphaToMonoTau([0.2, 0.5, 0.8, 0.92][lane]!))).toBeLessThan(0.06);
    }
    expect(checkMonoOverflow(packMonoExtinction8(100, 0, 0, 0), 0, 40)).toBe(true);
    expect(checkMonoOverflow(packMonoExtinction8(20, 0, 0, 0), 0, 15)).toBe(false);

    const redTau = tintedGlassToColorTau(0.85, [0.95, 0.08, 0.08]);
    expect(redTau[0]).toBeLessThan(0.1);
    expect(redTau[1]).toBeGreaterThan(1.4);
    expect(redTau[2]).toBeGreaterThan(1.4);

    const [qR, qG, qB] = quantizeColorExtinction10(redTau);
    const packedColor = packColorExtinction10(qR, qG, qB);
    const [uR, uG, uB] = unpackColorExtinction10(packedColor);
    expect(Math.abs(uR - redTau[0])).toBeLessThan(0.03);
    expect(Math.abs(uG - redTau[1])).toBeLessThan(0.03);
    expect(Math.abs(uB - redTau[2])).toBeLessThan(0.03);

    // Pure red glass strongly absorbs G/B but transmits R: must NOT trigger early-out overflow
    // until either ALL 3 channels saturate or carry-guard (896) is reached.
    expect(checkColorOverflow(packColorExtinction10(10, 260, 260), 0, 10, 10)).toBe(false);
    expect(checkColorOverflow(packColorExtinction10(0, 500, 0), 0, 20, 0)).toBe(false);
    expect(checkColorOverflow(packColorExtinction10(250, 250, 250), 20, 20, 20)).toBe(true);
    expect(checkColorOverflow(packColorExtinction10(0, 880, 0), 0, 20, 0)).toBe(true);
  });

  it('T09-1: 3+ near-opaque overlapping cards are order-independent with zero background bleed', () => {
    const cards: AvboitFragmentSample[] = [
      { viewZ: 2.0, alpha: 0.85, color: [0.95, 0.12, 0.12] },
      { viewZ: 2.35, alpha: 0.85, color: [0.12, 0.92, 0.18] },
      { viewZ: 2.7, alpha: 0.85, color: [0.15, 0.35, 0.95] },
    ];
    const bounds = cards.map((c) => ({ zMin: c.viewZ - 0.002, zMax: c.viewZ + 0.002 }));

    const frontToBack = simulateAvboitRayCpu(cards, bounds, { background: [10, 10, 10] });
    const backToFront = simulateAvboitRayCpu([...cards].reverse(), bounds, { background: [10, 10, 10] });
    const scrambled = simulateAvboitRayCpu([cards[1]!, cards[2]!, cards[0]!], bounds, { background: [10, 10, 10] });

    // Order-independence: every permutation yields identical output
    for (let c = 0; c < 3; c += 1) {
      expect(frontToBack.composited[c]).toBeCloseTo(backToFront.composited[c]!, 5);
      expect(frontToBack.composited[c]).toBeCloseTo(scrambled.composited[c]!, 5);
    }
    // Zero background bleed: total transmittance = (1 - 0.85)^3 = 0.003375
    expect(frontToBack.totalTransmittance[0]).toBeCloseTo(0.15 ** 3, 4);
    // Front red card dominates over middle green and rear blue
    expect(frontToBack.resolvedPremul[0]).toBeGreaterThan(0.75);
    expect(frontToBack.resolvedPremul[1]).toBeLessThan(0.3);
    expect(frontToBack.resolvedPremul[2]).toBeLessThan(0.2);
  });

  it('T09-2: shift-invariant under camera forward/backward push (no WBOIT oscillation)', () => {
    const baseZ = [1.8, 2.15, 2.5];
    const results: number[] = [];
    for (const shift of [-0.4, 0.0, 0.6, 1.5, 3.0, 5.5]) {
      const cards: AvboitFragmentSample[] = [
        { viewZ: baseZ[0]! + shift, alpha: 0.85, color: [0.95, 0.15, 0.12] },
        { viewZ: baseZ[1]! + shift, alpha: 0.85, color: [0.15, 0.9, 0.2] },
        { viewZ: baseZ[2]! + shift, alpha: 0.85, color: [0.15, 0.3, 0.95] },
      ];
      const bounds = cards.map((c) => ({ zMin: c.viewZ - 0.002, zMax: c.viewZ + 0.002 }));
      const r = simulateAvboitRayCpu(cards, bounds, { background: [0.2, 0.2, 0.2] });
      results.push(r.composited[0]);
    }
    const spread = Math.max(...results) - Math.min(...results);
    expect(spread).toBeLessThan(0.015);
  });

  it('T09-3: slanted single-layer glass has zero self-occlusion with -2.0 physical slice offset', () => {
    const glass: AvboitFragmentSample = { viewZ: 3.0, alpha: 0.5, color: [0.6, 0.75, 0.95] };
    // Slanted glass spans a continuous depth range [2.4, 3.6]
    const bounds = [{ zMin: 2.4, zMax: 3.6 }];
    const withOffset = simulateAvboitRayCpu([glass], bounds, {
      background: [0.1, 0.1, 0.1],
      depthOffsetSlices: AVBOIT_DEFAULT_DEPTH_OFFSET,
    });
    // Exact analytic single-layer alpha blend: 0.5 * color + 0.5 * bg
    expect(withOffset.composited[0]).toBeCloseTo(0.5 * 0.6 + 0.5 * 0.1, 3);
    expect(withOffset.composited[1]).toBeCloseTo(0.5 * 0.75 + 0.5 * 0.1, 3);
    expect(withOffset.composited[2]).toBeCloseTo(0.5 * 0.95 + 0.5 * 0.1, 3);
  });

  it('T09-4: white smoke behind red tinted glass is dyed with the transmitted red filter colour', () => {
    const redGlass: AvboitFragmentSample = {
      viewZ: 2.2,
      alpha: 0.85,
      color: [0.25, 0.02, 0.02],
      transmissionTint: [0.95, 0.08, 0.08],
    };
    const whiteSmoke: AvboitFragmentSample = {
      viewZ: 3.0,
      alpha: 0.8,
      color: [1.0, 1.0, 1.0],
    };
    const bounds = [
      { zMin: 2.19, zMax: 2.21 },
      { zMin: 2.8, zMax: 3.2 },
    ];
    const res = simulateAvboitRayCpu([whiteSmoke, redGlass], bounds, { background: [0, 0, 0] });
    // White smoke transmitted through red glass must strongly favour R over G/B
    expect(res.resolvedPremul[0]).toBeGreaterThan(0.7);
    expect(res.resolvedPremul[0] / Math.max(res.resolvedPremul[1], 1e-4)).toBeGreaterThan(3.0);
    expect(res.resolvedPremul[0] / Math.max(res.resolvedPremul[2], 1e-4)).toBeGreaterThan(3.0);
  });

  it('§9.1 additive particles multiply only by T_fog(z) without adding S_fog(z)', () => {
    const spark: AvboitFragmentSample = {
      viewZ: 4.0,
      alpha: 0.9,
      color: [2.0, 1.0, 0.2],
      additive: true,
    };
    const bounds = [{ zMin: 3.5, zMax: 4.5 }];
    const noFog = simulateAvboitRayCpu([spark], bounds, { background: [0, 0, 0], fogDensity: 0 });
    const withFog = simulateAvboitRayCpu([spark], bounds, {
      background: [0, 0, 0],
      fogDensity: 0.1,
      fogColor: [5.0, 5.0, 5.0],
    });
    const tFog = Math.exp(-0.4);
    expect(withFog.resolvedPremul[0]).toBeCloseTo(noFog.resolvedPremul[0] * tFog, 4);
    expect(withFog.totalTransmittance).toEqual([1, 1, 1]);
  });

  it('§3.5 GPU particle oracle is deterministic per frame and emits finite trajectories', () => {
    expect(presetToCode('off')).toBe(0);
    expect(presetToCode('t09_showcase')).toBe(4);
    expect(particleEmitterBounds('t09_showcase', 't09_avboit_lab').length).toBeGreaterThanOrEqual(4);

    for (const preset of ['smoke', 'sparks', 'rain_snow', 't09_showcase'] as const) {
      const a = evaluateParticleCpu(preset, 17, 42);
      const b = evaluateParticleCpu(preset, 17, 42);
      const next = evaluateParticleCpu(preset, 17, 48);
      expect(a).toEqual(b);
      expect(a.position).not.toEqual(next.position);
      for (const v of [...a.position, a.size, a.alpha, ...a.color]) {
        expect(Number.isFinite(v)).toBe(true);
      }
    }
    expect(AVBOIT_PARTICLE_COUNT).toBeGreaterThanOrEqual(256);
  });
});
