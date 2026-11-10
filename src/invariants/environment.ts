import type { EnvironmentChannels } from '../contracts/environment.js';

/**
 * Environment-layer numerical invariants (doc 12 T15 "恒定场与能量",
 * doc 9.4 three-way environment separation, doc 4.4 SourceRadiance).
 *
 * These are reference maths for the preparation layer. They do not render
 * anything; they define what a correct environment input must satisfy.
 */
export type Radiance = readonly [number, number, number];

export interface RadianceSample {
  direction: Radiance;
  radiance: Radiance;
}

/** Doc 9.4: strict_screen GI ray misses must contribute exactly zero. */
export const STRICT_SCREEN_MISS_RADIANCE = 0;

export function constantField(directions: readonly Radiance[], value: number): RadianceSample[] {
  return directions.map((direction) => ({ direction, radiance: [value, value, value] as Radiance }));
}

export function blackField(directions: readonly Radiance[]): RadianceSample[] {
  return constantField(directions, 0);
}

/** Equal-solid-angle upper-hemisphere directions. Deterministic golden-angle azimuth. */
export function hemisphereDirections(count: number): Radiance[] {
  const directions: Radiance[] = [];
  for (let i = 0; i < count; i += 1) {
    const cosTheta = (i + 0.5) / count;
    const sinTheta = Math.sqrt(Math.max(0, 1 - cosTheta * cosTheta));
    const phi = 2 * Math.PI * ((i * 0.6180339887498949) % 1);
    directions.push([sinTheta * Math.cos(phi), cosTheta, sinTheta * Math.sin(phi)]);
  }
  return directions;
}

export function assertFiniteNonNegativeRadiance(samples: readonly RadianceSample[]): void {
  for (const sample of samples) {
    for (const value of sample.radiance) {
      if (!Number.isFinite(value) || value < 0) {
        throw new Error(`invalid radiance ${value}: environments must be finite and non-negative`);
      }
    }
  }
}

export function meanRadiance(samples: readonly RadianceSample[]): number {
  if (samples.length === 0) return 0;
  let sum = 0;
  for (const sample of samples) {
    sum += (sample.radiance[0] + sample.radiance[1] + sample.radiance[2]) / 3;
  }
  return sum / samples.length;
}

/** Analytic Lambertian irradiance under a uniform environment: integral of cos(theta) over the hemisphere = pi. */
export function hemisphereIrradiance(radiance: number): number {
  return Math.PI * radiance;
}

/** Numeric counterpart, used to catch a wrong solid-angle weighting in a loader/prefilter. */
export function cosineWeightedIrradiance(samples: readonly RadianceSample[]): number {
  if (samples.length === 0) return 0;
  const deltaOmega = (2 * Math.PI) / samples.length;
  let sum = 0;
  for (const sample of samples) {
    const cosine = Math.max(0, sample.direction[1]);
    sum += meanRadiance([sample]) * cosine * deltaOmega;
  }
  return sum;
}

export function rotateYaw(samples: readonly RadianceSample[], yawRadians: number): RadianceSample[] {
  const c = Math.cos(yawRadians);
  const s = Math.sin(yawRadians);
  return samples.map((sample) => ({
    direction: [
      c * sample.direction[0] + s * sample.direction[2],
      sample.direction[1],
      -s * sample.direction[0] + c * sample.direction[2],
    ] as Radiance,
    radiance: [sample.radiance[0], sample.radiance[1], sample.radiance[2]] as Radiance,
  }));
}

export function scaleRadiance(samples: readonly RadianceSample[], factor: number): RadianceSample[] {
  return samples.map((sample) => ({
    direction: sample.direction,
    radiance: [sample.radiance[0] * factor, sample.radiance[1] * factor, sample.radiance[2] * factor] as Radiance,
  }));
}

/** White-furnace: a unit-albedo Lambertian surface in a constant L=1 environment must not exceed 1. */
export function whiteFurnaceConserved(albedo: number, irradiance: number, outgoing: number, tolerance = 1e-6): boolean {
  const expected = (albedo * irradiance) / Math.PI;
  return outgoing <= 1 + tolerance && Math.abs(outgoing - expected) <= tolerance;
}

export interface SplitEnvironment {
  background: number;
  diffuse: number;
  specular: number;
}

/** Doc 9.4: visible sky, diffuse IBL and specular IBL are three independent contributions. */
export function splitEnvironmentChannels(channels: EnvironmentChannels, radiance: number): SplitEnvironment {
  return {
    background: channels.background ? radiance : 0,
    diffuse: channels.diffuseIrradiance ? radiance : 0,
    specular: channels.specularRadiance ? radiance : 0,
  };
}

/** Flipping one channel must never change the other two. Guards against a single coupled "env intensity" switch. */
export function channelsAreIndependent(channels: EnvironmentChannels, radiance: number): boolean {
  const base = splitEnvironmentChannels(channels, radiance);
  const pairs = [
    ['background', 'background'],
    ['diffuseIrradiance', 'diffuse'],
    ['specularRadiance', 'specular'],
  ] as const;
  for (const [channelKey, outputKey] of pairs) {
    const flipped = { ...channels, [channelKey]: !channels[channelKey] };
    const after = splitEnvironmentChannels(flipped, radiance);
    for (const other of ['background', 'diffuse', 'specular'] as const) {
      if (other === outputKey) continue;
      if (after[other] !== base[other]) return false;
    }
  }
  return true;
}

/** strict_screen never uses environment radiance for GI misses or IBL. */
export function strictMissIsolation(channels: EnvironmentChannels): boolean {
  return !channels.giMissFallback && !channels.diffuseIrradiance && !channels.specularRadiance;
}
