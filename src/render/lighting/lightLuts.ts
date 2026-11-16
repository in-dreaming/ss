import {
  ClampToEdgeWrapping,
  DataArrayTexture,
  DataTexture,
  DataUtils,
  HalfFloatType,
  LinearFilter,
  NoColorSpace,
  RGBAFormat,
  RepeatWrapping,
} from 'three/webgpu';
import { RectAreaLightTexturesLib } from 'three/addons/lights/RectAreaLightTexturesLib.js';

/**
 * M1 §1.6 (tightened): standard fitted LTC lookup + LM-63 IES infrastructure.
 *
 * - ltc_1 / ltc_2 are the 64x64 RGBA16F pre-fitted Heitz et al. 2016 matrices
 *   shipped inside three r187 (`RectAreaLightTexturesLib`). We no longer use a
 *   hand-rolled diagonal GGX approximation: the fitted inverse matrix and the
 *   Stephen Hill Fresnel terms are what make rect lights produce a stretched
 *   SPECULAR highlight instead of a pin-point dot.
 * - IES profiles are parsed from ANSI/IES LM-63 text into a REAL
 *   `texture_2d_array<f32>` of 256(polar) x 128(azimuth) x N RGBA16F layers.
 *   Polar is clamped by wrapS, azimuth repeats by wrapT, and profile isolation
 *   is enforced by the hardware layer index (no stacked-atlas seam, no
 *   cross-profile bleed). HalfFloat removes the UNORM8 quantisation of narrow
 *   beams; `iesScale` still restores the physical candela / lumen scale.
 *   Two photometric modes are supported: `unmasked` (raw candela) and `masked`
 *   (sphere-integral power-conserving lumens, spherical mean gain = 1).
 */
export const LTC_LUT_SIZE = 64;
export const IES_PROFILE_COUNT = 8;
export const IES_POLAR_SAMPLES = 256;
export const IES_AZIMUTH_SAMPLES = 128;
export const IES_ATLAS_WIDTH = IES_POLAR_SAMPLES;
/** Per-layer height (NOT the old stacked 128*N height). */
export const IES_ATLAS_HEIGHT = IES_AZIMUTH_SAMPLES;
export const IES_ATLAS_LAYERS = IES_PROFILE_COUNT;

export type IesMode = 'unmasked' | 'masked';

export interface LtcLutPair {
  /** ltc_1: (a, b, c, d) inverse-LTC matrix parameters. */
  readonly mat: DataTexture;
  /** ltc_2: GGX norm / Fresnel / sphere-cap clipping terms. */
  readonly amp: DataTexture;
}

export interface IesProfile {
  /** Polar-major, azimuth-minor grid: polar[p * AZ + a], raw candela. */
  readonly polar: Float32Array;
  /** Dimensionless gain normalised to [0,1]; stored verbatim in UNORM8. */
  readonly gain: Float32Array;
  /**
   * Restoring multiplier written into the light buffer's v6.y (iesScale):
   * peakGain x photometric scale. Without this, a narrow-beam profile whose
   * directivity exceeds 2 would be hard-clipped by the 8-bit atlas.
   */
  readonly scale: number;
  readonly peakGain: number;
  readonly mode: IesMode;
  readonly peakCandela: number;
  readonly declaredLumens: number;
  readonly sphericalFlux: number;
  /** LM-63 photometric type: 1 = C, 2 = B, 3 = A. */
  readonly photometricType: number;
  readonly absolutePhotometry: boolean;
}

/** Analytic fallback profiles are authored in [0,1] and scaled back to [0,2]. */
export const ANALYTIC_IES_SCALE = 2;

const clamp01 = (x: number): number => Math.min(1, Math.max(0, x));
const lerp = (a: number, b: number, t: number): number => a + (b - a) * t;

function sampleAngleGrid(
  angles: readonly number[],
  values: readonly number[],
  angle: number,
): number {
  if (angles.length === 0) return 0;
  if (angle <= angles[0]!) return values[0]!;
  const last = angles.length - 1;
  if (angle >= angles[last]!) return values[last]!;
  let lo = 0;
  while (lo < last && angles[lo + 1]! < angle) lo += 1;
  const hi = Math.min(last, lo + 1);
  const span = Math.max(1e-6, angles[hi]! - angles[lo]!);
  return lerp(values[lo]!, values[hi]!, clamp01((angle - angles[lo]!) / span));
}

/**
 * LM-63 horizontal symmetry: 0 = fully symmetric, 90 = quadrant, 180 = half,
 * 360 = full. Returns the plane angle that should be sampled for `azimuthDeg`.
 */
function symmetricPlane(azimuthDeg: number, maxHorizontal: number): number {
  const a = ((azimuthDeg % 360) + 360) % 360;
  if (maxHorizontal <= 0.001) return 0;
  if (maxHorizontal <= 90.001) {
    const q = a <= 180 ? a : 360 - a;
    return q <= 90 ? q : 180 - q;
  }
  if (maxHorizontal <= 180.001) return a <= 180 ? a : 360 - a;
  return a <= maxHorizontal ? a : maxHorizontal;
}

interface Lm63Data {
  readonly lampCount: number;
  /** -1 means absolute photometry (no lumen normalisation). */
  readonly lumens: number;
  readonly multiplier: number;
  readonly verticalAngles: number[];
  readonly horizontalAngles: number[];
  /** [planeIndex][verticalIndex] candela values. */
  readonly candela: number[][];
  readonly ballastFactor: number;
  readonly photometricType: number;
  readonly tiltFactor: number;
}

/** Minimal but strict ANSI/IES LM-63-1986/1995/2002 photometric data reader. */
export function parseLm63(text: string): Lm63Data | null {
  const lines = text.split(/\r?\n/);
  let start = 0;
  let tiltInclude = false;
  for (let i = 0; i < lines.length; i += 1) {
    const upper = lines[i]!.trim().toUpperCase();
    if (!upper.startsWith('TILT=')) continue;
    tiltInclude = upper.includes('INCLUDE');
    start = i + 1;
    break;
  }

  const tokens: number[] = [];
  for (let i = start; i < lines.length; i += 1) {
    const line = lines[i]!.split(/[<>]/)[0] ?? '';
    for (const token of line.trim().split(/[\s,;]+/)) {
      if (!token) continue;
      const value = Number(token);
      if (Number.isFinite(value)) tokens.push(value);
    }
  }
  if (tokens.length < 13) return null;

  // TILT=INCLUDE prepends [geometryCode, nPairs, angles..., factors...] before
  // the normal 13-token header. We consume the block and apply the UNTILTED
  // (0 degree) factor; a genuinely tilted luminaire needs its own tilt angle,
  // which LM-63 does not encode in the photometric web itself.
  let offset = 0;
  let tiltFactor = 1;
  if (tiltInclude) {
    const nTilt = Math.round(tokens[1] ?? 0);
    if (nTilt < 1 || tokens.length < 2 + 2 * nTilt + 13) return null;
    const angles = tokens.slice(2, 2 + nTilt);
    const factors = tokens.slice(2 + nTilt, 2 + 2 * nTilt);
    tiltFactor = Math.max(0, sampleAngleGrid(angles, factors, 0)) || 1;
    offset = 2 + 2 * nTilt;
  }
  if (tokens.length < offset + 13) return null;

  const lampCount = Math.max(1, Math.round(tokens[offset]!));
  const lumens = tokens[offset + 1]!;
  const multiplier = Math.max(0, tokens[offset + 2]!);
  const nV = Math.round(tokens[offset + 3]!);
  const nH = Math.round(tokens[offset + 4]!);
  if (nV < 2 || nH < 1 || nV > 512 || nH > 512) return null;
  const photometricType = Math.round(tokens[offset + 5] ?? 1);
  const ballastFactor = Math.max(0, tokens[offset + 10]! ?? 1) || 1;
  let cursor = offset + 13;
  const verticalAngles = tokens.slice(cursor, cursor + nV);
  cursor += nV;
  const horizontalAngles = tokens.slice(cursor, cursor + nH);
  cursor += nH;
  const flat = tokens.slice(cursor, cursor + nV * nH);
  if (verticalAngles.length !== nV || horizontalAngles.length !== nH
    || flat.length !== nV * nH) return null;

  const candela: number[][] = [];
  for (let h = 0; h < nH; h += 1) {
    const plane: number[] = [];
    for (let v = 0; v < nV; v += 1) {
      plane.push(Math.max(0,
        flat[h * nV + v]! * multiplier * ballastFactor * tiltFactor));
    }
    candela.push(plane);
  }
  return {
    lampCount, lumens, multiplier, verticalAngles, horizontalAngles, candela,
    ballastFactor, photometricType, tiltFactor,
  };
}

/** Resample an LM-63 photometric web into a polar x azimuth gain grid. */
export function parseIesProfile(text: string, mode: IesMode = 'masked'): IesProfile | null {
  const lm = parseLm63(text);
  if (!lm) return null;
  const maxH = lm.horizontalAngles[lm.horizontalAngles.length - 1] ?? 360;
  const grid = new Float32Array(IES_POLAR_SAMPLES * IES_AZIMUTH_SAMPLES);
  let peak = 0;
  let weighted = 0;
  let solidAngle = 0;
  const dTheta = Math.PI / IES_POLAR_SAMPLES;
  const dPhi = (2 * Math.PI) / IES_AZIMUTH_SAMPLES;

  const planeAt = (azimuthDeg: number): number[] => {
    const target = symmetricPlane(azimuthDeg, maxH);
    if (maxH <= 0.001) return lm.candela[0]!;
    let hi = 0;
    while (hi < lm.horizontalAngles.length - 1 && lm.horizontalAngles[hi + 1]! < target) hi += 1;
    const lo = Math.max(0, hi - 1);
    if (hi === 0) return lm.candela[0]!;
    const span = Math.max(1e-6, lm.horizontalAngles[hi]! - lm.horizontalAngles[lo]!);
    const t = clamp01((target - lm.horizontalAngles[lo]!) / span);
    const a = lm.candela[lo]!;
    const b = lm.candela[hi]!;
    return a.map((value, i) => lerp(value, b[i]!, t));
  };

  for (let a = 0; a < IES_AZIMUTH_SAMPLES; a += 1) {
    const azimuthDeg = ((a + 0.5) / IES_AZIMUTH_SAMPLES) * 360;
    const plane = planeAt(azimuthDeg);
    for (let p = 0; p < IES_POLAR_SAMPLES; p += 1) {
      const polarDeg = ((p + 0.5) / IES_POLAR_SAMPLES) * 180;
      const value = sampleAngleGrid(lm.verticalAngles, plane, polarDeg);
      grid[p * IES_AZIMUTH_SAMPLES + a] = value;
      peak = Math.max(peak, value);
      const sinTheta = Math.sin(((p + 0.5) / IES_POLAR_SAMPLES) * Math.PI);
      weighted += value * sinTheta * dTheta * dPhi;
      solidAngle += sinTheta * dTheta * dPhi;
    }
  }
  const sphericalFlux = weighted;
  const meanCandela = solidAngle > 0 ? weighted / solidAngle : Math.max(peak, 1e-6);
  const absolutePhotometry = lm.lumens < 0;
  // LM-63 `lumens = -1` declares ABSOLUTE photometry: the candela table is
  // already absolute, so normalising by a bogus -1-lumen reference would
  // explode `unmasked` scale to the clamp. Use the spherical mean instead,
  // which yields the physically meaningful peak/mean directivity ratio.
  const referenceCandela = absolutePhotometry
    ? Math.max(meanCandela, 1e-6)
    : Math.max(1e-6, (lm.lumens * lm.lampCount) / (4 * Math.PI));
  // masked: gain normalised to unit spherical mean (power conserving).
  // unmasked: gain normalised to peak, iesScale carries raw candela.
  const denominator = mode === 'masked' ? Math.max(meanCandela, 1e-6) : Math.max(peak, 1e-6);
  const raw = new Float32Array(grid.length);
  let peakGain = 0;
  for (let i = 0; i < grid.length; i += 1) {
    raw[i] = grid[i]! / denominator;
    peakGain = Math.max(peakGain, raw[i]!);
  }
  peakGain = Math.max(peakGain, 1e-6);
  const gain = new Float32Array(grid.length);
  for (let i = 0; i < grid.length; i += 1) gain[i] = clamp01(raw[i]! / peakGain);
  const photometricScale = mode === 'masked' ? 1 : peak / referenceCandela;
  // NOTE: LM-63 Type B/A goniometer angle conventions are detected but not
  // re-projected into Type C here. `photometricType` is exposed so a caller
  // can reject a Type B web instead of silently shading it as Type C.
  return {
    polar: grid,
    gain,
    scale: Math.min(64, Math.max(0.01, peakGain * photometricScale)),
    peakGain,
    mode,
    peakCandela: peak,
    declaredLumens: lm.lumens * lm.lampCount,
    sphericalFlux,
    photometricType: lm.photometricType,
    absolutePhotometry,
  };
}

/** Eight deterministic analytic profiles used when no LM-63 file is supplied. */
function analyticProfile(index: number): Float32Array {
  const gauss = (x: number, mu: number, sigma: number): number =>
    Math.exp(-(((x - mu) / sigma) ** 2));
  const grid = new Float32Array(IES_POLAR_SAMPLES * IES_AZIMUTH_SAMPLES);
  for (let p = 0; p < IES_POLAR_SAMPLES; p += 1) {
    const polar = ((p + 0.5) / IES_POLAR_SAMPLES) * Math.PI;
    for (let a = 0; a < IES_AZIMUTH_SAMPLES; a += 1) {
      const azimuth = ((a + 0.5) / IES_AZIMUTH_SAMPLES) * 2 * Math.PI;
      let v: number;
      switch (index) {
        case 0: v = 0.5; break;
        case 1: v = gauss(polar, 0.25, 0.22); break;
        case 2: v = gauss(polar, 0.7, 0.28); break;
        case 3: v = 0.35 + 0.5 * Math.cos(polar * 0.8); break;
        case 4: v = gauss(polar, 0.55, 0.35) * (0.65 + 0.35 * Math.cos(2 * azimuth)); break;
        case 5: v = gauss(polar, 1.05, 0.3); break;
        case 6: v = gauss(polar, 0.35, 0.18) * (0.75 + 0.25 * Math.cos(4 * azimuth)); break;
        default: v = 0.5 * (0.25 + 0.75 * Math.cos(polar * 0.6)); break;
      }
      grid[p * IES_AZIMUTH_SAMPLES + a] = clamp01(v);
    }
  }
  return grid;
}

/** RGBA16F 2d_array: one layer per IES profile. */
function makeIesArrayTexture(data: Uint16Array): DataArrayTexture {
  const tex = new DataArrayTexture(
    data, IES_ATLAS_WIDTH, IES_ATLAS_HEIGHT, IES_ATLAS_LAYERS,
  );
  tex.format = RGBAFormat;
  tex.type = HalfFloatType;
  tex.magFilter = LinearFilter;
  tex.minFilter = LinearFilter;
  // Polar is CLAMPED, azimuth REPEATS: with a real 2d_array the sampler does
  // the wrap inside the layer, so the old stacked-atlas seam hack is gone.
  tex.wrapS = ClampToEdgeWrapping;
  tex.wrapT = RepeatWrapping;
  tex.colorSpace = NoColorSpace;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  return tex;
}

/** Fill all N array layers from parsed LM-63 profiles (HalfFloat texels). */
export function fillIesAtlas(
  data: Uint16Array,
  profiles: readonly (IesProfile | null)[] | null,
): void {
  data.fill(0);
  const one = DataUtils.toHalfFloat(1);
  const layerStride = IES_ATLAS_WIDTH * IES_ATLAS_HEIGHT * 4;
  for (let profile = 0; profile < IES_ATLAS_LAYERS; profile += 1) {
    const parsed = profiles?.[profile] ?? null;
    const source = parsed?.gain ?? analyticProfile(profile);
    for (let p = 0; p < IES_POLAR_SAMPLES; p += 1) {
      for (let a = 0; a < IES_AZIMUTH_SAMPLES; a += 1) {
        const gain = clamp01(source[p * IES_AZIMUTH_SAMPLES + a]!);
        const o = profile * layerStride + (a * IES_ATLAS_WIDTH + p) * 4;
        const half = DataUtils.toHalfFloat(gain);
        data[o] = half;
        data[o + 1] = half;
        data[o + 2] = half;
        data[o + 3] = one;
      }
    }
  }
}

export function buildIesAtlas(
  profiles: readonly (IesProfile | null)[] | null = null,
): DataArrayTexture {
  const data = new Uint16Array(
    IES_ATLAS_WIDTH * IES_ATLAS_HEIGHT * IES_ATLAS_LAYERS * 4,
  );
  fillIesAtlas(data, profiles);
  return makeIesArrayTexture(data);
}

/**
 * Mutate an existing array texture in place. The TSL texture node keeps the
 * same DataArrayTexture identity, so the running shader sees new LM-63
 * profiles without a material rebuild or a pipeline switch.
 */
export function updateIesAtlas(
  tex: DataArrayTexture,
  profiles: readonly (IesProfile | null)[] | null,
): void {
  const image = tex.image as unknown as { data: Uint16Array } | undefined;
  if (!image?.data) return;
  fillIesAtlas(image.data, profiles);
  tex.needsUpdate = true;
}

/** three r187 fitted Heitz 2016 matrices (RGBA16F), used by brdf.ts. */
export function buildLtcLutPair(): LtcLutPair {
  const lib = RectAreaLightTexturesLib.init();
  return {
    mat: lib.LTC_HALF_1 as unknown as DataTexture,
    amp: lib.LTC_HALF_2 as unknown as DataTexture,
  };
}
