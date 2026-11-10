import { describe, expect, it } from 'vitest';
import type { EnvironmentChannels } from '../contracts/environment.js';
import {
  STRICT_SCREEN_MISS_RADIANCE,
  assertFiniteNonNegativeRadiance,
  blackField,
  channelsAreIndependent,
  constantField,
  cosineWeightedIrradiance,
  hemisphereDirections,
  hemisphereIrradiance,
  meanRadiance,
  rotateYaw,
  scaleRadiance,
  splitEnvironmentChannels,
  strictMissIsolation,
  whiteFurnaceConserved,
} from './environment.js';

const directions = hemisphereDirections(4096);
const off = (overrides: Partial<EnvironmentChannels> = {}): EnvironmentChannels => ({
  background: false,
  diffuseIrradiance: false,
  specularRadiance: false,
  giMissFallback: false,
  ...overrides,
});

describe('environment numerical invariants (doc 12 T15 / doc 9.4)', () => {
  it('analytic Lambertian irradiance is pi * L', () => {
    expect(hemisphereIrradiance(1)).toBeCloseTo(Math.PI, 12);
    expect(hemisphereIrradiance(0)).toBe(0);
    expect(hemisphereIrradiance(2)).toBeCloseTo(2 * Math.PI, 12);
  });

  it('numeric cosine-weighted integration matches pi * L for a constant HDR field', () => {
    const field = constantField(directions, 1);
    expect(cosineWeightedIrradiance(field)).toBeCloseTo(Math.PI, 9);
    expect(cosineWeightedIrradiance(constantField(directions, 2.5))).toBeCloseTo(Math.PI * 2.5, 9);
  });

  it('a black environment contributes exactly zero radiance and irradiance', () => {
    const field = blackField(directions);
    expect(meanRadiance(field)).toBe(0);
    expect(cosineWeightedIrradiance(field)).toBe(0);
    expect(hemisphereIrradiance(0)).toBe(0);
  });

  it('rotating a constant field by any yaw leaves it unchanged', () => {
    const field = constantField(directions, 1.25);
    for (const yaw of [0, 0.3, Math.PI / 2, Math.PI, 5.7]) {
      const rotated = rotateYaw(field, yaw);
      expect(meanRadiance(rotated)).toBeCloseTo(meanRadiance(field), 12);
      expect(cosineWeightedIrradiance(rotated)).toBeCloseTo(Math.PI * 1.25, 9);
    }
  });

  it('radiance scaling is linear and introduces no negative energy', () => {
    const field = constantField(directions, 1);
    const scaled = scaleRadiance(field, 3);
    expect(meanRadiance(scaled)).toBeCloseTo(3, 12);
    expect(cosineWeightedIrradiance(scaled)).toBeCloseTo(3 * Math.PI, 9);
    expect(() => assertFiniteNonNegativeRadiance(scaled)).not.toThrow();
  });

  it('rejects NaN, Infinity and negative radiance', () => {
    const bad = [
      [{ direction: [0, 1, 0] as const, radiance: [Number.NaN, 0, 0] as const }],
      [{ direction: [0, 1, 0] as const, radiance: [Infinity, 0, 0] as const }],
      [{ direction: [0, 1, 0] as const, radiance: [-0.1, 0, 0] as const }],
    ];
    for (const samples of bad) {
      expect(() => assertFiniteNonNegativeRadiance(samples)).toThrow(/finite and non-negative/);
    }
  });

  it('white furnace does not amplify a unit-albedo surface beyond the environment', () => {
    const E = hemisphereIrradiance(1);
    expect(whiteFurnaceConserved(1, E, 1)).toBe(true);
    expect(whiteFurnaceConserved(0.5, E, 0.5)).toBe(true);
    expect(whiteFurnaceConserved(1, E, 1.2)).toBe(false);
    expect(whiteFurnaceConserved(1, E, 0.8)).toBe(false);
  });

  it('background, diffuse and specular are independent channels', () => {
    const channels = off({ background: true, specularRadiance: true });
    expect(splitEnvironmentChannels(channels, 2)).toEqual({ background: 2, diffuse: 0, specular: 2 });
    expect(channelsAreIndependent(channels, 2)).toBe(true);
    expect(channelsAreIndependent(off(), 2)).toBe(true);
  });

  it('strict_screen never mixes GI miss fallback or IBL into the result', () => {
    expect(STRICT_SCREEN_MISS_RADIANCE).toBe(0);
    expect(strictMissIsolation(off({ background: true }))).toBe(true);
    expect(strictMissIsolation(off({ giMissFallback: true }))).toBe(false);
    expect(strictMissIsolation(off({ diffuseIrradiance: true }))).toBe(false);
    expect(strictMissIsolation(off({ specularRadiance: true }))).toBe(false);
  });
});
