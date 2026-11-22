/**
 * §2.1 — SSILVB shared visibility bitmask (CPU truth / GPU contract).
 *
 * The GPU compute kernel in `src/render/transport/sharedVisibility.ts` writes
 * ONE `u32` per half-resolution cell into a WebGPU storage buffer. Bits
 * `0..15` describe the primary-layer angular sectors; bits `16..31` describe
 * the second (peeled) depth layer. A set bit means "this hemisphere sector is
 * OCCLUDED by real geometry" (so its incoming radiance must be gathered from
 * the hit surface instead of the sky / miss policy).
 *
 * Everything downstream — scalar AO, bent normal / direction cone, single
 * diffuse bounce and the wide rough-specular lobe — reads THIS mask. Neither
 * `P04a_AODepth` nor `P07a_Transport` performs its own horizon search any
 * more; that is the whole point of `shared_representation`.
 *
 * The packing helpers below are the exact inverse of the TSL packing used by
 * the compute kernel (`float(mask & 0xff)` etc. stored into an RGBA16F RT for
 * debug readback), and are used by the CPU oracles in the unit tests.
 */
import { projectCompactSh2, type Vec3 } from './sh2.js';

export const VISIBILITY_BINS = 16;
export const VISIBILITY_STEPS = 4;
/** The hemisphere is analysed in 16 angular sectors x 2 elevation slices. */
export const VISIBILITY_SLICES = 2;
export const VISIBILITY_MASK_BITS = 32;
export const DEEP_LAYER_BIT_OFFSET = 16;
export const VISIBILITY_MASK_BYTE_SCALE = [1, 256, 65536, 16777216] as const;

export type Vec2 = readonly [number, number];

export interface SsilvbSectorSample {
  /** World/view-space unit direction of the sector (tangent basis + normal). */
  readonly dir: Vec3;
  /** Incoming radiance gathered at the horizon hit (or the miss policy term). */
  readonly radiance: Vec3;
  /** True when this sector is blocked by geometry. */
  readonly occluded: boolean;
  /** Cosine / range weight of the sector (already clamped to [0, 1]). */
  readonly weight: number;
}

export interface SharedVisibilityResult {
  /** 32-bit bitmask: low 16 bits primary, high 16 bits peeled layer. */
  readonly mask: number;
  readonly ao: number;
  readonly bentNormal: Vec3;
  readonly coneSpread: number;
  /** Compact SH2 field derived from exactly the same sectors as the mask. */
  readonly sh0: Vec3;
  readonly sh1: Vec3;
  readonly confidence: number;
}

const clamp01 = (x: number): number => Math.min(1, Math.max(0, x));

/** Azimuth of sector centre, with a per-frame rotation for temporal jitter. */
export function binDirection(
  bin: number,
  bins = VISIBILITY_BINS,
  rotation = 0,
): Vec2 {
  const a = (2 * Math.PI * (bin + 0.5)) / bins + rotation;
  return [Math.cos(a), Math.sin(a)];
}

/** `u32` -> four exact bytes (0..255). Used by the debug RGBA16F readback path. */
export function packMaskToBytes(mask: number): readonly [number, number, number, number] {
  const m = mask >>> 0;
  return [m & 0xff, (m >>> 8) & 0xff, (m >>> 16) & 0xff, (m >>> 24) & 0xff];
}

/** Exact inverse of `packMaskToBytes` (GPU stores each byte verbatim in fp16). */
export function bytesToMask(bytes: readonly number[]): number {
  let out = 0;
  for (let i = 0; i < 4; i += 1) {
    out += Math.round(bytes[i] ?? 0) * (VISIBILITY_MASK_BYTE_SCALE[i] ?? 0);
  }
  return out >>> 0;
}

export function queryBit(mask: number, bit: number): boolean {
  if (bit < 0 || bit >= VISIBILITY_MASK_BITS) return false;
  return ((mask >>> bit) & 1) === 1;
}

export function setBit(mask: number, bit: number): number {
  if (bit < 0 || bit >= VISIBILITY_MASK_BITS) return mask >>> 0;
  return ((mask >>> 0) | (1 << bit)) >>> 0;
}

export function popcount32(mask: number): number {
  let v = (mask >>> 0) - (((mask >>> 1) & 0x55555555) >>> 0);
  v = (v & 0x33333333) + ((v >>> 2) & 0x33333333);
  return (((v + (v >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24;
}

/** Primary-layer 16-bit mask (bits 0..15). */
export function primaryMask(mask: number): number {
  return (mask >>> 0) & 0xffff;
}

/** Peeled second-layer 16-bit mask (bits 16..31), shifted down. */
export function deepMask(mask: number): number {
  return (mask >>> DEEP_LAYER_BIT_OFFSET) & 0xffff;
}

export function combineLayerMasks(primary: number, deep: number): number {
  return ((primary & 0xffff) | ((deep & 0xffff) << DEEP_LAYER_BIT_OFFSET)) >>> 0;
}

/** Intersection of two openness fields (used when a peeled layer occludes too). */
export function mergeVisibilityMasks(a: number, b: number): number {
  return (a & b) >>> 0;
}

/**
 * Per-sector cosine weight: even/odd bins alternate between an inner
 * high-elevation ring and an outer lower-elevation ring. Because `bin` and its
 * opposite sector `(bin + bins / 2) % bins` share the same parity (for any
 * multiple-of-4 `bins`), opposite directions carry IDENTICAL weights — there
 * is zero azimuthal half-plane bias on an unoccluded flat surface.
 */
export function sectorElevation(bin: number): number {
  const slice = ((bin % VISIBILITY_SLICES) + VISIBILITY_SLICES) % VISIBILITY_SLICES;
  return (slice + 0.5) * (Math.PI / 2 / VISIBILITY_SLICES);
}

export function sectorWeight(bin: number, _bins = VISIBILITY_BINS): number {
  return clamp01(Math.cos(sectorElevation(bin)));
}

/** Scalar accessibility = cosine-weighted fraction of OPEN sectors. */
export function aoFromMask(mask: number, bins = VISIBILITY_BINS): number {
  let open = 0;
  let total = 0;
  for (let i = 0; i < bins; i += 1) {
    const w = sectorWeight(i, bins);
    total += w;
    if (!queryBit(mask, i)) open += w;
  }
  return total > 0 ? clamp01(open / total) : 1;
}

/** Cone half-angle (radians) implied by the scalar visibility. */
export function coneSpreadFromAo(ao: number): number {
  return Math.acos(clamp01(ao));
}

/** Open-direction weighted bent normal in the local tangent frame. */
export function bentNormalFromMask(
  mask: number,
  tangent: Vec3,
  bitangent: Vec3,
  normal: Vec3,
  bins = VISIBILITY_BINS,
): Vec3 {
  let bx = 0;
  let by = 0;
  let bz = 0;
  let wsum = 0;
  for (let i = 0; i < bins; i += 1) {
    if (queryBit(mask, i)) continue;
    const w = sectorWeight(i, bins);
    const [dx, dy] = binDirection(i, bins);
    const zenith = sectorElevation(i);
    const sinZ = Math.sin(zenith);
    const cosZ = Math.cos(zenith);
    bx += (tangent[0] * dx * sinZ + bitangent[0] * dy * sinZ + normal[0] * cosZ) * w;
    by += (tangent[1] * dx * sinZ + bitangent[1] * dy * sinZ + normal[1] * cosZ) * w;
    bz += (tangent[2] * dx * sinZ + bitangent[2] * dy * sinZ + normal[2] * cosZ) * w;
    wsum += w;
  }
  if (wsum <= 1e-6) return normal;
  const len = Math.hypot(bx, by, bz) || 1;
  return [bx / len, by / len, bz / len];
}

/**
 * CPU oracle: one geometry trace produces mask + AO + bent normal + compact
 * SH2 from the SAME sector samples. The GPU kernel mirrors this structure;
 * the unit tests pin the invariants (bit<->AO monotonicity, energy bound).
 */
export function computeSharedVisibility(
  sectors: readonly SsilvbSectorSample[],
  options: { readonly tangent?: Vec3; readonly bitangent?: Vec3; readonly normal?: Vec3 } = {},
): SharedVisibilityResult {
  const bins = Math.min(sectors.length, VISIBILITY_BINS);
  let mask = 0;
  for (let i = 0; i < bins; i += 1) {
    if (sectors[i]?.occluded === true) mask = setBit(mask, i);
  }
  const ao = aoFromMask(mask, bins);
  const normal: Vec3 = options.normal ?? [0, 0, 1];
  const bentNormal = bentNormalFromMask(
    mask,
    options.tangent ?? [1, 0, 0],
    options.bitangent ?? [0, 1, 0],
    normal,
    bins,
  );
  const field = projectCompactSh2(sectors);
  let confidence = 0;
  for (let i = 0; i < bins; i += 1) confidence += sectors[i]?.weight ?? 0;
  return {
    mask,
    ao,
    bentNormal,
    coneSpread: coneSpreadFromAo(ao),
    sh0: field.l0,
    sh1: field.l1,
    confidence: clamp01(confidence / Math.max(1, bins)),
  };
}
