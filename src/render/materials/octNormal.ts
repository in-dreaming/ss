/**
 * §6.1 Octahedral Unit-Vector Normal Encoding (JCGT 2014 / Stubbe fast decode)
 * and §4.3 24 B/sample GBuffer Layout Contract.
 *
 * Physical MRT layout (`session.gbuffer`, 4 attachments, 24 B/sample color):
 *  - G0 (`rgba8unorm`,   4 B): linear BaseColor.rgb + Metallic.a
 *  - G1 (`rgba16float`,  8 B): Octahedral viewNormal.rg + Roughness.b + PackedMeta.a
 *  - G2 (`rgba16float`,  8 B): Unclamped linear HDR Emissive.rgb + MaterialAO.a
 *  - G3 (`rg16float`,    4 B): Unclamped signed float UV object velocity.rg
 *
 * Critical pitfall avoided (`docs/features/pipeline.OctNormalEncoding.md` §7):
 *  - Never use WGSL `sign(0)` (which returns `0` and collapses the `-Z` pole
 *    into the centre). Always use `signNotZero(v) = select(-1, +1, v >= 0)`.
 *  - All GBuffer attachments use `NearestFilter` (linearly interpolating
 *    folded octahedral coordinates across seam boundaries corrupts normals).
 */
import {
  abs,
  clamp,
  float,
  floor,
  max,
  mod,
  normalize,
  select,
  step,
  vec2,
  vec3,
  type TslNode,
} from '../../platform/three/tsl.js';

export const GBUFFER_ATTACHMENT_FORMATS = [
  { index: 0, name: 'output', format: 'rgba8unorm', bytesPerSample: 4 },
  { index: 1, name: 'g1', format: 'rgba16float', bytesPerSample: 8 },
  { index: 2, name: 'g2', format: 'rgba16float', bytesPerSample: 8 },
  { index: 3, name: 'g3', format: 'rg16float', bytesPerSample: 4 },
] as const;

export const GBUFFER_TOTAL_COLOR_BYTES = 24;

// ---------------------------------------------------------------------------
// Packed G1.a metadata bitfield (12 exact integer bits in IEEE 754 binary16:
//  - Bank 0 (`materialId 0..31`):  non-negative integers `[0 .. +2047]`
//  - Bank 1 (`materialId 32..63`): negative integers `[-2048 .. -1]` via sign bit
// Every integer in `[-2048 .. +2047]` is 100% lossless in IEEE 754 binary16,
// doubling MaterialRecord capacity `32 -> 64` at ZERO extra GBuffer bytes!).
// ---------------------------------------------------------------------------
export const G1_MATERIAL_ID_MASK = 31;           // bits 0..4: low 5 bits of MaterialRecord slot
export const G1_MATERIAL_ID_MAX = 63;            // §14.5: 6-bit lossless capacity (0..63 via sign bit)
export const FLAG_EMISSIVE_PROXY_COUPLED = 32;   // bit 5: mask G2 emission from P06_Source
export const FLAG_DYNAMIC_OBJECT = 64;           // bit 6: moving object velocity active
export const FLAG_SKIN_SUBSURFACE = 128;         // bit 7: profile-based SkinDiffusion
export const FLAG_REACTIVE_DECAL = 256;          // bit 8: P03_Decal reactive temporal mask
export const FLAG_HAIR_STRAND = 512;             // bit 9: dual-lobe Kajiya-Kay / Marschner hair
export const FLAG_EXTENDED_BRDF = 1024;          // bit 10: clearcoat / sheen / anisotropy / iridescence
export const G1_META_MAX = 2047;

export interface G1MetaFields {
  readonly materialId: number;
  readonly emissiveProxyCoupled: boolean;
  readonly dynamicObject: boolean;
  readonly skinSubsurface: boolean;
  readonly reactiveDecal: boolean;
  readonly hairStrand: boolean;
  readonly extendedBrdf: boolean;
}

/** Pack material slot (0..63) + 6 boolean flags into an exact FP16 signed integer `[-2048..+2047]`. */
export function packG1Meta(fields: Partial<G1MetaFields>): number {
  const matId = Math.max(0, Math.min(G1_MATERIAL_ID_MAX, Math.round(fields.materialId ?? 0)));
  let v = matId & G1_MATERIAL_ID_MASK;
  if (fields.emissiveProxyCoupled) v |= FLAG_EMISSIVE_PROXY_COUPLED;
  if (fields.dynamicObject) v |= FLAG_DYNAMIC_OBJECT;
  if (fields.skinSubsurface) v |= FLAG_SKIN_SUBSURFACE;
  if (fields.reactiveDecal) v |= FLAG_REACTIVE_DECAL;
  if (fields.hairStrand) v |= FLAG_HAIR_STRAND;
  if (fields.extendedBrdf) v |= FLAG_EXTENDED_BRDF;
  return matId >= 32 ? -(v + 1) : v;
}

/** CPU reference decoder for G1.a packed signed FP16 metadata (`materialId 0..63`). */
export function unpackG1Meta(raw: number): G1MetaFields {
  const isHighBank = raw <= -0.5;
  const mag = isHighBank ? -raw - 1 : raw;
  const bits = Math.max(0, Math.min(G1_META_MAX, Math.round(mag)));
  return {
    materialId: (bits & G1_MATERIAL_ID_MASK) + (isHighBank ? 32 : 0),
    emissiveProxyCoupled: (bits & FLAG_EMISSIVE_PROXY_COUPLED) !== 0,
    dynamicObject: (bits & FLAG_DYNAMIC_OBJECT) !== 0,
    skinSubsurface: (bits & FLAG_SKIN_SUBSURFACE) !== 0,
    reactiveDecal: (bits & FLAG_REACTIVE_DECAL) !== 0,
    hairStrand: (bits & FLAG_HAIR_STRAND) !== 0,
    extendedBrdf: (bits & FLAG_EXTENDED_BRDF) !== 0,
  };
}

export interface G1MetaTsl {
  /** Exact integer low-bank metadata rounded from FP16 (`0..2047`). */
  readonly packed: TslNode;
  /** MaterialRecord slot index (`0..63`). */
  readonly materialId: TslNode;
  /** 1 if FLAG_EMISSIVE_PROXY_COUPLED is set, else 0. */
  readonly isProxyCoupled: TslNode;
  /** 1 if FLAG_DYNAMIC_OBJECT is set, else 0. */
  readonly isDynamic: TslNode;
  /** 1 if FLAG_SKIN_SUBSURFACE is set, else 0. */
  readonly isSkin: TslNode;
  /** 1 if FLAG_REACTIVE_DECAL is set, else 0. */
  readonly isReactiveDecal: TslNode;
  /** 1 if FLAG_HAIR_STRAND is set, else 0. */
  readonly isHair: TslNode;
  /** 1 if FLAG_EXTENDED_BRDF is set, else 0. */
  readonly isExtendedBrdf: TslNode;
}

/**
 * Pure floating-point bit extraction for FP16 signed exact integers `[-2048..+2047]`.
 * Bank 0 (`[0..2047]`) decodes `materialId 0..31`; Bank 1 (`[-2048..-1]`) decodes
 * `materialId 32..63` while preserving all 6 boolean flags with zero quantization error.
 */
export function unpackG1MetaTsl(g1Alpha: TslNode): G1MetaTsl {
  const isHighBank = step(g1Alpha, float(-0.5));
  const rawMag = select(isHighBank.greaterThan(0.5), g1Alpha.negate().sub(1), g1Alpha);
  const packed = floor(clamp(rawMag, float(0), float(G1_META_MAX)).add(0.5));
  const testBit = (bitVal: number): TslNode =>
    step(float(0.5), mod(floor(packed.div(bitVal)), float(2)));
  return {
    packed,
    materialId: mod(packed, float(32)).add(isHighBank.mul(32)),
    isProxyCoupled: testBit(FLAG_EMISSIVE_PROXY_COUPLED),
    isDynamic: testBit(FLAG_DYNAMIC_OBJECT),
    isSkin: testBit(FLAG_SKIN_SUBSURFACE),
    isReactiveDecal: testBit(FLAG_REACTIVE_DECAL),
    isHair: testBit(FLAG_HAIR_STRAND),
    isExtendedBrdf: testBit(FLAG_EXTENDED_BRDF),
  };
}

// ---------------------------------------------------------------------------
// TSL GPU Octahedral Normal Encode / Decode (WGSL-safe signNotZero)
// ---------------------------------------------------------------------------

function signNotZeroTsl(v: TslNode): TslNode {
  return vec2(
    select(v.x.greaterThanEqual(0), float(1), float(-1)),
    select(v.y.greaterThanEqual(0), float(1), float(-1)),
  );
}

/**
 * Encode any non-zero 3D normal into octahedral `vec2` in `[-1, 1]`.
 * Matches `docs/features/pipeline.OctNormalEncoding.md` §8 verbatim.
 */
export function octEncode(n: TslNode): TslNode {
  const l1 = max(abs(n.x).add(abs(n.y)).add(abs(n.z)), float(1e-6));
  const p = n.xy.div(l1);
  const folded = vec2(float(1).sub(abs(p.y)), float(1).sub(abs(p.x))).mul(signNotZeroTsl(p));
  const isNegZ = n.z.lessThan(0);
  return vec2(
    select(isNegZ, folded.x, p.x),
    select(isNegZ, folded.y, p.y),
  );
}

/**
 * Decode octahedral `vec2` in `[-1, 1]` back to a unit 3D normal
 * (Rune Stubbe branch-free fold unfold).
 */
export function octDecode(e: TslNode): TslNode {
  const nz = float(1).sub(abs(e.x)).sub(abs(e.y));
  const t = max(nz.negate(), float(0));
  const nx = e.x.add(select(e.x.greaterThanEqual(0), t.negate(), t));
  const ny = e.y.add(select(e.y.greaterThanEqual(0), t.negate(), t));
  return normalize(vec3(nx, ny, nz));
}

// ---------------------------------------------------------------------------
// CPU Reference Oracles (for Vitest accuracy / pole / FP16 quantization tests)
// ---------------------------------------------------------------------------

export function signNotZeroCpu(v: number): number {
  return v >= 0 ? 1 : -1;
}

export function octEncodeCpu(nx: number, ny: number, nz: number): [number, number] {
  const l1 = Math.max(Math.abs(nx) + Math.abs(ny) + Math.abs(nz), 1e-12);
  const px = nx / l1;
  const py = ny / l1;
  if (nz < 0) {
    return [
      (1 - Math.abs(py)) * signNotZeroCpu(px),
      (1 - Math.abs(px)) * signNotZeroCpu(py),
    ];
  }
  return [px, py];
}

export function octDecodeCpu(ex: number, ey: number): [number, number, number] {
  const nz = 1 - Math.abs(ex) - Math.abs(ey);
  const t = Math.max(-nz, 0);
  const nx = ex + (ex >= 0 ? -t : t);
  const ny = ey + (ey >= 0 ? -t : t);
  const invLen = 1 / Math.max(Math.hypot(nx, ny, nz), 1e-12);
  return [nx * invLen, ny * invLen, nz * invLen];
}

/** Round an IEEE 754 float64 to binary16 precision (matches GPU `rgba16float`). */
export function quantizeF16(v: number): number {
  const f32 = new Float32Array(1);
  const u32 = new Uint32Array(f32.buffer);
  f32[0] = v;
  const x = u32[0]!;
  const sign = (x >>> 31) ? -1 : 1;
  const exp = ((x >>> 23) & 0xff) - 127;
  const frac = x & 0x7fffff;
  if (exp > 15) return sign * 65504;
  if (exp < -24) return 0;
  if (exp < -14) {
    // Subnormal binary16
    const shift = -14 - exp;
    const mant = Math.round(((1 << 23) | frac) / (1 << (13 + shift)));
    return sign * mant * 2 ** -24;
  }
  const mant = Math.round(frac / (1 << 13));
  if (mant === 1024) return sign * 2 ** (exp + 1);
  return sign * (1 + mant / 1024) * 2 ** exp;
}

/** Small-angle numerically stable angular error in degrees via `atan2(|a x b|, a . b)`. */
export function normalAngleErrorDeg(
  a: readonly [number, number, number],
  b: readonly [number, number, number],
): number {
  const cx = a[1] * b[2] - a[2] * b[1];
  const cy = a[2] * b[0] - a[0] * b[2];
  const cz = a[0] * b[1] - a[1] * b[0];
  const sinT = Math.hypot(cx, cy, cz);
  const cosT = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  return (Math.atan2(sinT, cosT) * 180) / Math.PI;
}
