/**
 * §3.5 Deterministic Compute GPU Particle System (`transparent_particles`).
 *
 * All particle motion (smoke, sparks, rain/snow, T09 showcase) is driven purely
 * by `(frameIndex, particleIndex)` via deterministic closed-form / hash
 * equations — zero `Math.random()`, zero CPU sorting. Particles flow directly
 * through AVBOIT's `P14b` monochrome extinction splat (smoke / rain-snow) and
 * `P14d` unordered accumulation (with additive sparks multiplying only by
 * `T_before * T_fog(z)`, never adding `S_fog(z)`).
 */

export type ParticlePreset = 'off' | 'smoke' | 'sparks' | 'rain_snow' | 't09_showcase';

export const AVBOIT_PARTICLE_COUNT = 512;
export const AVBOIT_PARTICLE_WORKGROUP = 64;

export interface ParticleEmitterBound {
  readonly center: readonly [number, number, number];
  readonly halfExtents: readonly [number, number, number];
}

export interface CpuParticleSample {
  readonly position: readonly [number, number, number];
  readonly size: number;
  readonly color: readonly [number, number, number];
  readonly alpha: number;
  readonly additive: boolean;
}

/** Deterministic uint32 hash mirroring the WGSL particle compute shader. */
export function particleHashU32(seed: number): number {
  let x = (seed >>> 0) ^ 0x9e3779b9;
  x = Math.imul(x ^ (x >>> 16), 0x85ebca6b) >>> 0;
  x = Math.imul(x ^ (x >>> 13), 0xc2b2ae35) >>> 0;
  return (x ^ (x >>> 16)) >>> 0;
}

export function particleHash01(seed: number): number {
  return (particleHashU32(seed) & 0x00ffffff) / 16777216.0;
}

export function presetToCode(preset: ParticlePreset): number {
  switch (preset) {
    case 'smoke': return 1;
    case 'sparks': return 2;
    case 'rain_snow': return 3;
    case 't09_showcase': return 4;
    case 'off':
    default: return 0;
  }
}

/**
 * World-space conservative AABBs of the active particle emitters, fed directly
 * into `P14a_OITBoundsWarp` so virtual depth slices cover every live particle
 * cloud without any CPU particle readback.
 */
export function particleEmitterBounds(
  preset: ParticlePreset,
  sceneId: string,
): readonly ParticleEmitterBound[] {
  if (preset === 'off') return [];
  if (preset === 't09_showcase') {
    return [
      // White smoke column directly behind the red tinted glass in Zone 3
      { center: [0.95, 1.35, -0.95], halfExtents: [0.55, 0.95, 0.45] },
      // Dense smoke wall in Zone 4 (triggers overflow/zero-transmittance Early-Out)
      { center: [2.35, 1.25, -0.35], halfExtents: [0.6, 0.85, 0.55] },
      // Additive golden sparks fountain in Zone 4 foreground
      { center: [2.35, 0.85, 0.55], halfExtents: [0.65, 0.9, 0.65] },
      // Gentle falling snow across upper chamber
      { center: [0.4, 1.75, -0.3], halfExtents: [3.2, 1.3, 1.8] },
    ];
  }
  if (sceneId === 't01_color_bounce_box') {
    if (preset === 'smoke') {
      return [{ center: [0.35, 1.15, -0.45], halfExtents: [0.7, 1.0, 0.7] }];
    }
    if (preset === 'sparks') {
      return [{ center: [-0.35, 0.95, 0.15], halfExtents: [0.85, 0.9, 0.85] }];
    }
    return [{ center: [0, 1.5, 0], halfExtents: [1.85, 1.45, 1.85] }];
  }
  if (preset === 'smoke') {
    return [{ center: [0.95, 1.35, -0.95], halfExtents: [0.75, 1.05, 0.75] }];
  }
  if (preset === 'sparks') {
    return [{ center: [2.35, 0.95, 0.55], halfExtents: [0.8, 0.95, 0.8] }];
  }
  return [{ center: [0.4, 1.75, -0.3], halfExtents: [3.2, 1.35, 1.9] }];
}

/**
 * Pure CPU mirror of the deterministic particle compute kernel (used by unit
 * tests to verify exact frame-number determinism, zero drift and non-NaN
 * trajectories across smoke / sparks / rain_snow / t09_showcase).
 */
export function evaluateParticleCpu(
  preset: ParticlePreset,
  index: number,
  frameIndex: number,
): CpuParticleSample {
  if (preset === 'off') {
    return { position: [0, -100, 0], size: 0, color: [0, 0, 0], alpha: 0, additive: false };
  }
  const r0 = particleHash01(index * 4 + 1);
  const r1 = particleHash01(index * 4 + 2);
  const r2 = particleHash01(index * 4 + 3);
  const r3 = particleHash01(index * 4 + 4);
  const t = Math.max(0, frameIndex) / 60.0;

  if (preset === 'smoke') {
    const life = (t * (0.22 + 0.14 * r0) + r1) % 1.0;
    const angle = r2 * 6.2831853 + life * 2.1;
    const rad = (0.08 + 0.34 * life) * (0.4 + 0.6 * r3);
    const x = 0.35 + Math.cos(angle) * rad;
    const y = 0.25 + life * 1.85;
    const z = -0.45 + Math.sin(angle) * rad;
    const fade = Math.sin(life * Math.PI);
    return {
      position: [x, y, z],
      size: 0.24 + 0.34 * life,
      color: [0.92, 0.93, 0.95],
      alpha: 0.58 * fade,
      additive: false,
    };
  }

  if (preset === 'sparks') {
    const life = (t * (0.65 + 0.45 * r0) + r1) % 1.0;
    const angle = r2 * 6.2831853;
    const speed = 0.45 + 0.75 * r3;
    const vx = Math.cos(angle) * speed * 0.55;
    const vz = Math.sin(angle) * speed * 0.55;
    const vy = 1.6 + 1.4 * r0;
    const x = -0.35 + vx * life;
    const y = Math.max(0.08, 0.2 + vy * life - 1.9 * life * life);
    const z = 0.15 + vz * life;
    const fade = Math.pow(1 - life, 1.3);
    return {
      position: [x, y, z],
      size: 0.045 + 0.03 * (1 - life),
      color: [3.2 * fade, 1.65 * fade, 0.35 * fade],
      alpha: 0.9 * fade,
      additive: true,
    };
  }

  if (preset === 'rain_snow') {
    const life = (t * (0.35 + 0.25 * r0) + r1) % 1.0;
    const x = (r2 * 2 - 1) * 1.7 + Math.sin(t * 1.4 + r3 * 6.2831853) * 0.12;
    const y = 2.85 - life * 2.75;
    const z = (r3 * 2 - 1) * 1.65;
    const fade = Math.min(1, life * 6) * Math.min(1, (1 - life) * 6);
    return {
      position: [x, y, z],
      size: 0.055 + 0.03 * r0,
      color: [0.9, 0.95, 1.0],
      alpha: 0.48 * fade,
      additive: false,
    };
  }

  // t09_showcase: 4 deterministic sub-emitters partitioned by index
  if (index < 200) {
    // Sub-emitter A: bright white smoke column behind Zone 3 red tinted glass
    const life = (t * (0.18 + 0.12 * r0) + r1) % 1.0;
    const angle = r2 * 6.2831853 + life * 1.6;
    const rad = (0.04 + 0.24 * r3) * (0.65 + 0.55 * life);
    const x = 0.95 + Math.cos(angle) * rad;
    const y = 0.55 + life * 1.55;
    const z = -0.95 + Math.sin(angle) * rad * 0.65;
    const fade = 0.35 + 0.65 * Math.sin(life * Math.PI);
    return {
      position: [x, y, z],
      size: 0.26 + 0.2 * life,
      color: [1.0, 1.0, 1.0],
      alpha: 0.65 * fade,
      additive: false,
    };
  }
  if (index < 360) {
    // Sub-emitter B: dense opaque-saturating smoke wall in Zone 4 (triggers Early-Out)
    const life = (t * (0.14 + 0.08 * r0) + r1) % 1.0;
    const x = 2.35 + (r2 * 2 - 1) * 0.42;
    const y = 0.48 + life * 1.48;
    const z = -0.35 + (r3 * 2 - 1) * 0.32;
    const fade = 0.55 + 0.45 * Math.sin(life * Math.PI);
    return {
      position: [x, y, z],
      size: 0.34 + 0.14 * r0,
      color: [0.78, 0.8, 0.84],
      alpha: 0.78 * fade,
      additive: false,
    };
  }
  if (index < 448) {
    // Sub-emitter C: additive golden sparks in Zone 4 foreground
    const life = (t * (0.62 + 0.38 * r0) + r1) % 1.0;
    const angle = r2 * 6.2831853;
    const rad = 0.08 + 0.42 * r3;
    const x = 2.35 + Math.cos(angle) * rad * life;
    const y = Math.max(0.15, 0.28 + (1.75 + 0.85 * r0) * life - 1.85 * life * life);
    const z = 0.55 + Math.sin(angle) * rad * life;
    const fade = Math.pow(1 - life, 1.2);
    return {
      position: [x, y, z],
      size: 0.065 + 0.03 * (1 - life),
      color: [3.6 * fade, 1.8 * fade, 0.38 * fade],
      alpha: 0.92 * fade,
      additive: true,
    };
  }
  // Sub-emitter D: gentle falling snow across upper chamber
  const life = (t * (0.28 + 0.18 * r0) + r1) % 1.0;
  const x = 0.4 + (r2 * 2 - 1) * 2.9 + Math.sin(t + r3 * 6.2831853) * 0.12;
  const y = 2.85 - life * 2.4;
  const z = -0.3 + (r3 * 2 - 1) * 1.4;
  const fade = Math.min(1, life * 5) * Math.min(1, (1 - life) * 5);
  return {
    position: [x, y, z],
    size: 0.048 + 0.024 * r0,
    color: [0.92, 0.96, 1.0],
    alpha: 0.42 * fade,
    additive: false,
  };
}
