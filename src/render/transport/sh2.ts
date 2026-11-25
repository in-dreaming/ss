/**
 * §2.2 — Compact SH2 / L1 directional radiance field.
 *
 * A full per-channel L1 SH field costs 12 floats (4 coefficients x RGB). The
 * shared visibility representation stores a bandwidth-saving but still
 * directional form: RGB L0 (mean incoming radiance) plus ONE luminance-weighted
 * L1 vector (3 floats). Colour is carried by L0, direction by L1. This is a
 * documented approximation, not a claim of arbitrary directional colour, and
 * it is only ever used for WIDE lobes (diffuse + rough specular). Narrow lobes
 * are handed to SSR with a continuous roughness weight.
 */
export type Vec3 = readonly [number, number, number];

export const SH_Y0 = 0.28209479177387814;
export const SH_Y1 = 0.4886025119029199;

export interface RadianceSample {
  readonly dir: Vec3;
  readonly radiance: Vec3;
  readonly weight: number;
}

export interface Sh2Compact {
  /** Mean incoming radiance, RGB (scene-linear). */
  readonly l0: Vec3;
  /** Luminance-weighted first-order direction coefficients. */
  readonly l1: Vec3;
  /** Half-angle (radians) of the retained wide lobe. */
  readonly lobeWidth: number;
}

const clamp01 = (x: number): number => Math.min(1, Math.max(0, x));
const luma = (c: Vec3): number => 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
const scale3 = (c: Vec3, s: number): Vec3 => [c[0] * s, c[1] * s, c[2] * s];
const add3 = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];

/** Real SH basis y0..y3 for a unit direction (three.js convention: y up). */
export function shBasis(dir: Vec3): readonly [number, number, number, number] {
  return [
    SH_Y0,
    SH_Y1 * dir[1],
    SH_Y1 * dir[2],
    SH_Y1 * dir[0],
  ];
}

export function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp01((x - edge0) / (edge1 - edge0 || 1e-6));
  return t * t * (3 - 2 * t);
}

/** Weighted least-squares projection into the compact L0 + luminance L1 field. */
export function projectCompactSh2(samples: readonly RadianceSample[]): Sh2Compact {
  let wsum = 0;
  let r = 0;
  let g = 0;
  let b = 0;
  let dx = 0;
  let dy = 0;
  let dz = 0;
  for (const s of samples) {
    const w = Math.max(0, s.weight);
    if (w <= 0) continue;
    wsum += w;
    r += s.radiance[0] * w;
    g += s.radiance[1] * w;
    b += s.radiance[2] * w;
    const y = luma(s.radiance) * w;
    dx += s.dir[0] * y;
    dy += s.dir[1] * y;
    dz += s.dir[2] * y;
  }
  const inv = wsum > 0 ? 1 / wsum : 0;
  const l0: Vec3 = [r * inv, g * inv, b * inv];
  const norm = Math.hypot(dx, dy, dz);
  // The L1 magnitude is normalised by mean luminance so `l1` is a unit-ish
  // direction scaled by anisotropy, not an unbounded radiance sum.
  const meanLuma = Math.max(1e-5, luma(l0));
  const aniso = clamp01(norm / (meanLuma * Math.max(1, wsum)));
  const l1: Vec3 = norm > 1e-8
    ? [(dx / norm) * aniso, (dy / norm) * aniso, (dz / norm) * aniso]
    : [0, 0, 0];
  return { l0, l1, lobeWidth: Math.acos(clamp01(1 - aniso)) };
}

/** Evaluate the compact field in direction `dir` (unit, view or world space). */
export function evalCompactSh2(field: Sh2Compact, dir: Vec3): Vec3 {
  const y1 = SH_Y1;
  const k = field.l1[0] * dir[0] + field.l1[1] * dir[1] + field.l1[2] * dir[2];
  const gain = 1 + (y1 / SH_Y0) * k;
  return scale3(field.l0, Math.max(0, gain));
}

/**
 * Cosine-convolved irradiance: A0 = pi, A1 = 2pi/3 (Ramamoorthi 2001).
 * `normal` must be unit. This is the diffuse term consumed by `P07a`.
 */
export function diffuseIrradiance(field: Sh2Compact, normal: Vec3): Vec3 {
  const k = field.l1[0] * normal[0] + field.l1[1] * normal[1] + field.l1[2] * normal[2];
  const a1 = (2 * Math.PI) / 3;
  const a0 = Math.PI;
  // Normalise by `SH_Y0` consistently with `evalCompactSh2` (`gain = 1 + (A1/A0)*(Y1/Y0)*k`).
  const gain = a0 + (a1 * (SH_Y1 / Math.max(SH_Y0, 1e-6))) * k;
  return scale3(field.l0, Math.max(0, gain / Math.PI));
}

/**
 * Wide-lobe specular convolution. `lobeGain` decays with roughness: a mirror
 * keeps the full anisotropic L1 term; a fully rough surface collapses to the
 * isotropic L0 term. Fresnel is applied by the caller (material-dependent).
 */
export function shL1LobeGain(roughness: number): number {
  const a = clamp01(roughness);
  return Math.exp(-3.5 * a * a);
}

export function roughSpecularRadiance(
  field: Sh2Compact,
  reflectDir: Vec3,
  roughness: number,
  fresnel: Vec3,
): Vec3 {
  const k = field.l1[0] * reflectDir[0]
    + field.l1[1] * reflectDir[1]
    + field.l1[2] * reflectDir[2];
  // Matches GPU `P07e_RoughSpecular`: `1 + dot(l1, r) * lobeGain * (SH_Y1 / SH_Y0)`.
  const directionalGain = 1 + (SH_Y1 / Math.max(SH_Y0, 1e-6)) * shL1LobeGain(roughness) * k;
  const base = scale3(field.l0, Math.max(0, directionalGain) / Math.PI);
  return [base[0] * fresnel[0], base[1] * fresnel[1], base[2] * fresnel[2]];
}

/**
 * Continuous SSR hand-off: sharp surfaces trust the traced SSR, rough surfaces
 * trust the SH wide lobe, and the transition is C1-continuous with no threshold
 * hard cut. `w` is the SSR weight (1 = fully sharp).
 */
export function ssrBlendWeight(roughness: number, lo = 0.12, hi = 0.48): number {
  return 1 - smoothstep(lo, hi, clamp01(roughness));
}

/** Blend two radiances with the roughness-driven SSR weight. */
export function blendSpecularRadiance(
  ssr: Vec3,
  wide: Vec3,
  roughness: number,
): Vec3 {
  const w = ssrBlendWeight(roughness);
  return add3(scale3(ssr, w), scale3(wide, 1 - w));
}
