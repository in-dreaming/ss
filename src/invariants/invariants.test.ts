import { describe, expect, it } from 'vitest';
import {
  boxFilterConstant,
  compositeOpaque,
  compositeTransparent,
  fsssSpread,
  pathTransmittance,
  rayLengthMeters,
  t10Passes,
  transmittance,
} from './fog.js';
import {
  assertFiniteNonNegative,
  combineGIWithDetailAO,
  constantField,
  diffuseReflectance,
  noFeedbackGain,
  singleBounceTint,
} from './energy.js';

describe('T10 analytic fog', () => {
  it('T is in [0,1] and monotone non-increasing along a non-negative medium path', () => {
    expect(transmittance(0, 12)).toBe(1);
    expect(transmittance(0.1, 0)).toBe(1);
    expect(transmittance(0.1, 10)).toBeGreaterThan(0);
    expect(transmittance(0.1, 10)).toBeLessThan(1);
    const segments = [
      { sigmaT: 0.02, lengthMeters: 2 },
      { sigmaT: 0.05, lengthMeters: 3 },
      { sigmaT: 0.01, lengthMeters: 5 },
    ];
    let previous = 1;
    for (let i = 1; i <= segments.length; i += 1) {
      const T = pathTransmittance(segments.slice(0, i));
      expect(T).toBeLessThanOrEqual(previous);
      expect(T).toBeGreaterThanOrEqual(0);
      previous = T;
    }
  });

  it('zero fog is the identity for opaque and transparent composites', () => {
    expect(compositeOpaque(0.73, 1, 0)).toBeCloseTo(0.73, 12);
    const out = compositeTransparent({ background: 0.73, surface: 0.2, T: 1, S: 0, alpha: 0, foregroundInscatter: 0 });
    expect(out).toBeCloseTo(0.73, 12);
  });

  it('alpha endpoints: 0 keeps background, 1 matches opaque when no foreground inscatter', () => {
    const T = transmittance(0.08, 7);
    const S = 0.05;
    const background = 0.3;
    const surface = 0.9;
    expect(compositeTransparent({ background, surface, T, S, alpha: 0, foregroundInscatter: 0 }))
      .toBeCloseTo(compositeOpaque(background, T, S), 12);
    expect(compositeTransparent({ background, surface, T, S, alpha: 1, foregroundInscatter: 0 }))
      .toBeCloseTo(compositeOpaque(surface, T, S), 12);
  });

  it('uses real ray length, not a depth difference', () => {
    const camera = [0, 0, 0];
    const point = [3, 4, 0];
    expect(rayLengthMeters(camera, point)).toBe(5);
    expect(rayLengthMeters(camera, point)).toBeGreaterThan(Math.abs(point[2]! - camera[2]!));
    expect(transmittance(0.1, rayLengthMeters(camera, point)))
      .toBeLessThan(transmittance(0.1, 0));
  });

  it('Beer-Lambert reference meets the T10 candidate threshold', () => {
    for (const sigmaT of [0, 0.005, 0.02, 0.1, 0.4]) {
      for (const distance of [0.5, 2, 8, 25]) {
        const reference = transmittance(sigmaT, distance);
        const measured = pathTransmittance([{ sigmaT, lengthMeters: distance }]);
        expect(t10Passes(reference, measured)).toBe(true);
      }
    }
    expect(t10Passes(1, 1.011)).toBe(false);
    expect(t10Passes(0.01, 0.0105)).toBe(true);
    expect(t10Passes(0.01, 0.02)).toBe(false);
  });

  it('pure absorption does not blur and a constant field survives filtering', () => {
    const source = [0, 0, 1, 0, 0];
    expect(fsssSpread(source, 0)).toEqual(source);
    expect(fsssSpread(source, 0.5)[2]).toBeLessThan(1);
    const field = constantField(64, 0.375);
    expect(field.every((value) => Math.abs(boxFilterConstant(value, 2, field.length) - value) < 1e-12)).toBe(true);
  });
});

describe('T15 constant field and energy', () => {
  it('rejects NaN, Inf and negative energy', () => {
    expect(() => assertFiniteNonNegative([{ value: 0.5, label: 'ok' }])).not.toThrow();
    expect(() => assertFiniteNonNegative([{ value: Number.NaN, label: 'nan' }])).toThrow(/non-finite/);
    expect(() => assertFiniteNonNegative([{ value: Number.POSITIVE_INFINITY, label: 'inf' }])).toThrow(/non-finite/);
    expect(() => assertFiniteNonNegative([{ value: -0.001, label: 'negative' }])).toThrow(/negative/);
  });

  it('pure metal has no Lambert diffuse; legal reflectance stays finite', () => {
    expect(diffuseReflectance([0.8, 0.2, 0.1], 1)).toEqual([0, 0, 0]);
    expect(diffuseReflectance([0.8, 0.2, 0.1], 0)).toEqual([0.8, 0.2, 0.1]);
    for (let metallic = 0; metallic <= 1; metallic += 0.1) {
      assertFiniteNonNegative(
        diffuseReflectance([1, 1, 1], metallic).map((value, i) => ({ value, label: `channel${i}` })),
      );
    }
  });

  it('lights-off decay and no feedback gain in a black field', () => {
    const black = constantField(8, 0);
    expect(noFeedbackGain(black, black)).toBe(true);
    expect(noFeedbackGain([0.4, 0.3], [0.2, 0.25])).toBe(true);
    expect(noFeedbackGain([0.4, 0.3], [0.45, 0.3])).toBe(false);
  });

  it('GI is not multiplied by AO twice; a red wall tints a white floor red', () => {
    expect(combineGIWithDetailAO(0.6, 0.5, false)).toBe(0.6);
    expect(combineGIWithDetailAO(0.6, 0.5, true)).toBeCloseTo(0.3, 12);
    const tint = singleBounceTint([0.9, 0.1, 0.1], 1, 1);
    expect(tint[0]).toBeGreaterThan(tint[1]!);
    expect(tint[0]).toBeGreaterThan(tint[2]!);
  });
});
