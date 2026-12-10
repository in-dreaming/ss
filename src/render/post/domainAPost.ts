/**
 * §13.2 — Domain A Optical Post-Processing Helpers, Procedural Lens Dirt & CPU Oracles.
 *
 * Covers:
 *  - Deterministic procedural dust/fingerprint/bokeh Lens Dirt `DataTexture` (`256×256`);
 *  - CPU reference oracles for:
 *    * Center-weighted Gaussian Auto Exposure metering;
 *    * Polygonal aperture N-gon bokeh modulation & Cat's-Eye optical vignetting;
 *    * Energy-conserving Scatter Bloom (`lerp(base, bloom, scatter)`);
 *    * Asymmetric physical RGB Film Halation kernel weights (wide R, mid G, minimal B);
 *    * Mertens 3-exposure local contrast fusion weights (well-exposedness × contrast × sat).
 */
import {
  DataTexture,
  LinearFilter,
  RGBAFormat,
  RepeatWrapping,
  UnsignedByteType,
} from 'three/webgpu';
import { clampNum, luminanceLinearCpu, type Vec3 } from './postMath.js';

/**
 * Deterministic procedural `256×256` dust/speck/smudge Lens Dirt texture
 * (seeded Mulberry32 PRNG — zero external assets, 100% reproducible across runs).
 */
export function createProceduralLensDirtTexture(size = 256): DataTexture {
  const data = new Uint8Array(size * size * 4);
  const accum = new Float32Array(size * size);

  let seed = 0x51a7c3d9;
  const rand = (): number => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };

  // Layer 1: soft organic lens smudge blotches
  const smudgeCount = 26;
  for (let i = 0; i < smudgeCount; i += 1) {
    const cx = rand() * size;
    const cy = rand() * size;
    const rad = size * (0.06 + rand() * 0.14);
    const amp = 0.08 + rand() * 0.14;
    const invR2 = 1 / (rad * rad);
    const minY = Math.floor(cy - rad * 1.5);
    const maxY = Math.ceil(cy + rad * 1.5);
    const minX = Math.floor(cx - rad * 1.5);
    const maxX = Math.ceil(cx + rad * 1.5);
    for (let y = minY; y <= maxY; y += 1) {
      const wy = ((y % size) + size) % size;
      const dy = y - cy;
      for (let x = minX; x <= maxX; x += 1) {
        const wx = ((x % size) + size) % size;
        const dx = x - cx;
        const d2 = (dx * dx + dy * dy) * invR2;
        if (d2 < 2.25) {
          accum[wy * size + wx] = (accum[wy * size + wx] ?? 0) + amp * Math.exp(-d2 * 1.6);
        }
      }
    }
  }

  // Layer 2: sharp out-of-focus hexagonal / circular lens dust specks with bright rim
  const speckCount = 110;
  for (let i = 0; i < speckCount; i += 1) {
    const cx = rand() * size;
    const cy = rand() * size;
    const rad = size * (0.008 + rand() * 0.032);
    const amp = 0.25 + rand() * 0.65;
    const minY = Math.floor(cy - rad - 1);
    const maxY = Math.ceil(cy + rad + 1);
    const minX = Math.floor(cx - rad - 1);
    const maxX = Math.ceil(cx + rad + 1);
    for (let y = minY; y <= maxY; y += 1) {
      const wy = ((y % size) + size) % size;
      const dy = y - cy;
      for (let x = minX; x <= maxX; x += 1) {
        const wx = ((x % size) + size) % size;
        const dx = x - cx;
        const d = Math.hypot(dx, dy) / rad;
        if (d < 1.0) {
          // Subtle bright diffraction ring around outer rim of bokeh dust disk
          const rim = 0.55 + 0.45 * Math.pow(d, 3);
          const edge = Math.min(1, (1 - d) * 4.5);
          accum[wy * size + wx] = (accum[wy * size + wx] ?? 0) + amp * rim * edge;
        }
      }
    }
  }

  for (let i = 0; i < size * size; i += 1) {
    const v = clampNum(accum[i] ?? 0, 0, 1);
    const byte = Math.round(v * 255);
    data[i * 4] = byte;
    data[i * 4 + 1] = Math.round(Math.min(1, v * 0.96) * 255);
    data[i * 4 + 2] = Math.round(Math.min(1, v * 0.88) * 255);
    data[i * 4 + 3] = 255;
  }

  const tex = new DataTexture(data, size, size, RGBAFormat, UnsignedByteType);
  tex.minFilter = LinearFilter;
  tex.magFilter = LinearFilter;
  tex.wrapS = RepeatWrapping;
  tex.wrapT = RepeatWrapping;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  tex.name = 'P16d_ProceduralLensDirt256';
  return tex;
}

/**
 * §13.2.3 Center-weighted Gaussian metering weight for `P16a_AutoExposure`.
 * Center pixels receive ~5× higher metering importance than extreme corners.
 */
export function autoExposureCenterWeightCpu(u: number, v: number, centerWeighted: boolean): number {
  if (!centerWeighted) return 1;
  const dx = u - 0.5;
  const dy = v - 0.5;
  const r2 = dx * dx + dy * dy;
  return 1 + 4 * Math.exp(-r2 / 0.14);
}

/**
 * §13.2.3 Polygonal N-gon aperture radius multiplier at angle `theta` (`blades in {0, 6, 7, 8}`).
 * Returns `1` for circular aperture (`blades < 3`); returns `cos(pi/N) / cos(sectorAngle)` in `[cos(pi/N), 1]`.
 */
export function polygonalApertureScaleCpu(theta: number, blades: number): number {
  if (blades < 3) return 1;
  const sector = (2 * Math.PI) / blades;
  const half = sector * 0.5;
  const wrapped = ((((theta % sector) + sector) % sector) - half);
  return Math.cos(half) / Math.max(Math.cos(wrapped), 0.2);
}

/**
 * §13.2.3 Energy-conserving Scatter Bloom combine (`lerp(base, bloom, scatter)`).
 * Guarantees that if `base === bloom`, total energy is strictly invariant.
 */
export function scatterBloomCombineCpu(base: Vec3, bloom: Vec3, scatter: number): Vec3 {
  const s = clampNum(scatter, 0, 1);
  return [
    base[0] + (bloom[0] - base[0]) * s,
    base[1] + (bloom[1] - base[1]) * s,
    base[2] + (bloom[2] - base[2]) * s,
  ];
}

/**
 * §13.2.2 Asymmetric physical RGB Film Halation channel spread radii & tint.
 * Red penetrates deepest to the film base & reflects widest; Green is medium; Blue is near-zero.
 */
export const HALATION_CHANNEL_RADIUS_SCALE = [1.0, 0.45, 0.08] as const;
export const HALATION_CHANNEL_TINT = [1.0, 0.34, 0.04] as const;

export function halationPrefilterCpu(rgb: Vec3, threshold: number): Vec3 {
  const luma = luminanceLinearCpu(rgb);
  const excess = Math.max(0, luma - threshold);
  if (excess <= 0 || luma <= 1e-6) return [0, 0, 0];
  const scale = excess / luma;
  return [
    rgb[0] * scale * HALATION_CHANNEL_TINT[0],
    rgb[1] * scale * HALATION_CHANNEL_TINT[1],
    rgb[2] * scale * HALATION_CHANNEL_TINT[2],
  ];
}

/**
 * §13.2.4 Mertens Exposure Fusion quality weight for a virtual exposure `rgb * 2^evShift`.
 * Combines well-exposedness around 0.5 (post-Reinhard compression), local contrast, and chroma.
 */
export function mertensExposureWeightCpu(
  rgb: Vec3,
  evShift: number,
  localContrast = 0.1,
): number {
  const gain = Math.pow(2, evShift);
  const er = (rgb[0] * gain) / (1 + rgb[0] * gain);
  const eg = (rgb[1] * gain) / (1 + rgb[1] * gain);
  const eb = (rgb[2] * gain) / (1 + rgb[2] * gain);
  const sigma2 = 2 * 0.22 * 0.22;
  const wellExp = Math.exp(-((er - 0.5) ** 2 + (eg - 0.5) ** 2 + (eb - 0.5) ** 2) / (3 * sigma2));
  const mean = (er + eg + eb) / 3;
  const sat = Math.sqrt(((er - mean) ** 2 + (eg - mean) ** 2 + (eb - mean) ** 2) / 3);
  return Math.max(1e-4, wellExp * (0.25 + Math.abs(localContrast)) * (0.25 + sat));
}

/**
 * Compute fused scene-linear exposure multiplier from 3 virtual exposures `[-span, 0, +span] EV`.
 * Dark pixels pull toward `+span EV`; overly bright highlights pull toward `-span EV`.
 */
export function mertensLocalGainCpu(
  rgb: Vec3,
  exposureSpanEv: number,
  strength: number,
): number {
  const span = Math.max(0.25, exposureSpanEv);
  const wNeg = mertensExposureWeightCpu(rgb, -span);
  const wMid = mertensExposureWeightCpu(rgb, 0);
  const wPos = mertensExposureWeightCpu(rgb, span);
  const wSum = wNeg + wMid + wPos;
  const evWeighted = (-span * wNeg + span * wPos) / Math.max(wSum, 1e-6);
  const targetGain = Math.pow(2, evWeighted);
  return 1 + (targetGain - 1) * clampNum(strength, 0, 1);
}
