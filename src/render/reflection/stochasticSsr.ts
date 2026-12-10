/**
 * §11.1 — Stochastic GGX VNDF Screen-Space Reflections (SSSR) Core Math,
 * Blue-Noise/R2 Sampling, 5-Level Separable Gaussian Cone-Filtering Pyramid,
 * and BRDF-Weighted Neighbor Ray Reuse Oracles.
 *
 * References:
 *  - Eric Heitz (2018), "Sampling the GGX Distribution of Visible Normals", JCGT
 *  - Tomasz Stachowiak (2015), "Stochastic Screen-Space Reflections", SIGGRAPH
 *  - AMD FidelityFX SSSR (2020)
 */
import {
  ClampToEdgeWrapping,
  DataTexture,
  HalfFloatType,
  LinearFilter,
  NearestFilter,
  NoColorSpace,
  RepeatWrapping,
  RGBAFormat,
  RenderTarget,
  UnsignedByteType,
  Vector2,
  type WebGPURenderer,
} from 'three/webgpu';
import {
  Fn,
  If,
  abs,
  clamp,
  cos,
  cross,
  dot,
  float,
  floor,
  fract,
  log2,
  makeFullscreenMaterial,
  max,
  min,
  mix,
  normalize,
  reflect,
  select,
  sin,
  sqrt,
  step,
  texture,
  textureLevel,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
  type TslNode,
  type TslTextureNode,
  type TslUniform,
} from '../../platform/three/tsl.js';

export const BLUE_NOISE_SIZE = 64;
export const REFLECTION_CONE_MIP_LEVELS = 5;

/** Plastic-constant R2 quasi-random temporal offset (Roberts 2018). */
export const R2_ALPHA_X = 0.7548776662466927;
export const R2_ALPHA_Y = 0.5698402909980532;

/** 5-tap separable Gaussian kernel (sigma ~ 1.0, sum = 1.0 exactly). */
const GAUSSIAN_5_TAPS: ReadonlyArray<readonly [number, number]> = [
  [-2, 0.06136],
  [-1, 0.24477],
  [0, 0.38774],
  [1, 0.24477],
  [2, 0.06136],
];

export type Vec3Tuple = readonly [number, number, number];

export interface VndfSampleCpu {
  readonly halfVector: Vec3Tuple;
  readonly rayDir: Vec3Tuple;
  readonly pdfL: number;
  readonly valid: boolean;
}

function dot3(a: Vec3Tuple, b: Vec3Tuple): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function cross3(a: Vec3Tuple, b: Vec3Tuple): Vec3Tuple {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function normalize3(v: Vec3Tuple): Vec3Tuple {
  const len = Math.hypot(v[0], v[1], v[2]);
  if (len <= 1e-8) return [0, 0, 1];
  return [v[0] / len, v[1] / len, v[2] / len];
}

function clampNum(x: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, x));
}

function smoothstepCpu(edge0: number, edge1: number, x: number): number {
  const t = clampNum((x - edge0) / Math.max(edge1 - edge0, 1e-6), 0, 1);
  return t * t * (3 - 2 * t);
}

/** Effective GGX alpha used by SSSR (AMD SSSR mirror-threshold snap below r=0.07, full r^2 above 0.13). */
export function effectiveSssrAlphaCpu(roughness: number): number {
  const r = clampNum(roughness, 0.02, 1.0);
  const mirrorBlend = smoothstepCpu(0.07, 0.13, r);
  return Math.max(0.0004, r * r * mirrorBlend);
}

/** Isotropic GGX normal distribution D_GGX(NdotH, alpha). */
export function ggxD_Cpu(NdotH: number, alpha: number): number {
  const a2 = Math.max(alpha * alpha, 1e-7);
  const nh = clampNum(NdotH, 0, 1);
  const denom = nh * nh * (a2 - 1) + 1;
  return a2 / (Math.PI * Math.max(denom * denom, 1e-10));
}

/** Smith masking function G1_GGX(NdotV, alpha). */
export function ggxG1_Cpu(NdotV: number, alpha: number): number {
  const nv = Math.max(NdotV, 1e-4);
  const a2 = Math.max(alpha * alpha, 1e-7);
  return (2 * nv) / (nv + Math.sqrt(a2 + (1 - a2) * nv * nv));
}

/** Maximum finite VNDF ray PDF stored in RGBA16F `refl:RayPdf` (prevents FP16 +Inf overflow on mirrors). */
export const MAX_VNDF_PDF = 8192.0;

/**
 * Exact solid-angle PDF of a reflected direction `L` under Heitz 2018 GGX VNDF:
 *   pdf_L(V, L) = G1(NdotV) * D_GGX(NdotH) / (4 * NdotV)
 * (the `VdotH` term cancels cleanly with the `1 / (4 * VdotH)` reflection Jacobian).
 */
export function evalGgxVndfPdfCpu(
  V: Vec3Tuple,
  N: Vec3Tuple,
  L: Vec3Tuple,
  roughness: number,
  bias = 0,
): number {
  const nv = dot3(N, V);
  const nl = dot3(N, L);
  if (nv <= 1e-4 || nl <= 1e-4) return 0;
  const H = normalize3([V[0] + L[0], V[1] + L[1], V[2] + L[2]]);
  const nh = Math.max(dot3(N, H), 0);
  const alpha = effectiveSssrAlphaCpu(roughness);
  const truncNorm = 1 / Math.max(1 - clampNum(bias, 0, 0.5), 0.1);
  return clampNum((ggxG1_Cpu(nv, alpha) * ggxD_Cpu(nh, alpha) / (4 * nv)) * truncNorm, 0, MAX_VNDF_PDF);
}

/**
 * Pure CPU oracle of Heitz 2018 GGX VNDF importance sampling with Stachowiak/AMD
 * roughness bias truncation (`u1' = u1 * (1 - bias)`).
 * `V` points FROM surface TO camera; `N` is the surface normal (`dot(N, V) > 0`).
 */
export function sampleGgxVndfCpu(
  V: Vec3Tuple,
  N: Vec3Tuple,
  roughness: number,
  u1: number,
  u2: number,
  bias = 0.15,
): VndfSampleCpu {
  const n = normalize3(N);
  const v = normalize3(V);
  // AMD SSSR exact mirror snap (`roughness <= 0.07`): zero stochastic perturbation on true mirrors!
  if (roughness <= 0.07) {
    const nv = dot3(v, n);
    const mirrorL = normalize3([
      2 * nv * n[0] - v[0],
      2 * nv * n[1] - v[1],
      2 * nv * n[2] - v[2],
    ]);
    return { halfVector: n, rayDir: mirrorL, pdfL: MAX_VNDF_PDF, valid: dot3(mirrorL, n) > 0.005 };
  }
  const ref: Vec3Tuple = Math.abs(n[1]) > 0.95 ? [1, 0, 0] : [0, 1, 0];
  const T = normalize3(cross3(ref, n));
  const B = cross3(n, T);

  const alpha = effectiveSssrAlphaCpu(roughness);
  const bClamped = clampNum(bias, 0, 0.5);
  const u1Trunc = clampNum(u1, 0, 0.9999) * (1 - bClamped);
  const u2Clamped = clampNum(u2, 0, 0.9999);

  // Transform V into tangent space where N = (0, 0, 1)
  const Ve: Vec3Tuple = [dot3(v, T), dot3(v, B), Math.max(dot3(v, n), 1e-4)];
  // Stretch view vector to unit hemisphere
  const Vh = normalize3([alpha * Ve[0], alpha * Ve[1], Ve[2]]);

  // Orthonormal basis (T1, T2) around Vh
  const lensq = Vh[0] * Vh[0] + Vh[1] * Vh[1];
  const T1: Vec3Tuple = lensq > 1e-7
    ? [-Vh[1] / Math.sqrt(lensq), Vh[0] / Math.sqrt(lensq), 0]
    : [1, 0, 0];
  const T2 = cross3(Vh, T1);

  // Sample projected disk area
  const r = Math.sqrt(u1Trunc);
  const phi = 2 * Math.PI * u2Clamped;
  const t1 = r * Math.cos(phi);
  let t2 = r * Math.sin(phi);
  const s = 0.5 * (1 + Vh[2]);
  t2 = (1 - s) * Math.sqrt(Math.max(0, 1 - t1 * t1)) + s * t2;

  const nhZ = Math.sqrt(Math.max(0, 1 - t1 * t1 - t2 * t2));
  const Nh: Vec3Tuple = [
    t1 * T1[0] + t2 * T2[0] + nhZ * Vh[0],
    t1 * T1[1] + t2 * T2[1] + nhZ * Vh[1],
    t1 * T1[2] + t2 * T2[2] + nhZ * Vh[2],
  ];

  // Unstretch ellipsoid microfacet normal and transform back to shading space
  const Ne = normalize3([alpha * Nh[0], alpha * Nh[1], Math.max(0, Nh[2])]);
  const H = normalize3([
    T[0] * Ne[0] + B[0] * Ne[1] + n[0] * Ne[2],
    T[1] * Ne[0] + B[1] * Ne[1] + n[1] * Ne[2],
    T[2] * Ne[0] + B[2] * Ne[1] + n[2] * Ne[2],
  ]);

  const vDotH = dot3(v, H);
  let L = normalize3([
    2 * vDotH * H[0] - v[0],
    2 * vDotH * H[1] - v[1],
    2 * vDotH * H[2] - v[2],
  ]);

  let valid = dot3(L, n) > 0.005;
  if (!valid) {
    // Lift grazing sub-horizon sample cleanly above the tangent plane so rays never dive into floor
    const ndl = dot3(L, n);
    L = normalize3([
      L[0] + (0.02 - ndl) * n[0],
      L[1] + (0.02 - ndl) * n[1],
      L[2] + (0.02 - ndl) * n[2],
    ]);
    valid = dot3(L, n) > 0.005;
  }

  const pdfL = evalGgxVndfPdfCpu(v, n, L, roughness, bClamped);
  return { halfVector: H, rayDir: L, pdfL, valid };
}

/**
 * Stochastic sub-cone / Gaussian-FWHM footprint divisor:
 * each level `k` of the 5-tap separable Gaussian pyramid has FWHM `≈ 2.35 * 2^k`
 * pixels and stochastic VNDF + 3×3 spatial reuse already spans part of the GGX
 * lobe, so mapping `coneRadiusPx * 0.35` onto `log2(...)` avoids double-blurring
 * mid-roughness (`0.25–0.40`) reflections while preserving smooth far-hit filtering.
 */
const STOCHASTIC_CONE_FOOTPRINT_SCALE = 0.35;

/**
 * Pure CPU oracle of GGX cone-angle prefilter mip LOD selection:
 * maps `(hitDistance, hitZ, roughness)` to a continuous LOD in `[0, REFLECTION_CONE_MIP_LEVELS]`.
 */
export function computeSsrConeLodCpu(
  hitDistance: number,
  hitZ: number,
  roughness: number,
  tanHalfFov: number,
  viewportHeight: number,
): number {
  const alpha = effectiveSssrAlphaCpu(roughness);
  // Half-maximum GGX lobe opening: tan(theta_half) = alpha * sqrt(sqrt(2) - 1) ≈ 0.6436 * alpha
  const tanHalfAngle = clampNum(alpha * 0.6436, 0, 1.5);
  const coneRadiusWorld = Math.max(0, hitDistance) * tanHalfAngle;
  const screenHeightMeters = Math.max(2 * hitZ * tanHalfFov, 1e-4);
  const coneRadiusPx = (coneRadiusWorld / screenHeightMeters) * Math.max(1, viewportHeight);
  const footprintPx = coneRadiusPx * STOCHASTIC_CONE_FOOTPRINT_SCALE;
  return clampNum(Math.log2(Math.max(footprintPx, 1)), 0, REFLECTION_CONE_MIP_LEVELS);
}

/**
 * Pure CPU oracle for BRDF-weighted neighbor ray reuse weight (Stachowiak 2015):
 * evaluates `centerPdf(L_neighbor) / neighborPdf` capped to prevent firefly spikes.
 */
export function computeBrdfReuseWeightCpu(
  centerV: Vec3Tuple,
  centerN: Vec3Tuple,
  centerRoughness: number,
  neighborRayDir: Vec3Tuple,
  neighborPdf: number,
  maxWeight = 6.0,
): number {
  if (neighborPdf <= 1e-5) return 0;
  const centerPdf = evalGgxVndfPdfCpu(centerV, centerN, neighborRayDir, centerRoughness, 0);
  if (centerPdf <= 0) return 0;
  return clampNum(centerPdf / Math.max(neighborPdf, 1e-4), 0, maxWeight);
}

/**
 * Generate a deterministic tileable 64×64 2-channel blue-noise data table in
 * `[0, 1)^2` combining a 4×4 Bayer lattice with orthogonal Jimenez Interleaved
 * Gradient Noise (IGN) high-pass dithering so immediate 3×3 neighbors maximize
 * phase separation on `[0, 1)^2` (strictly deterministic, <1ms build).
 */
export function generateBlueNoise64Table(): Uint8Array {
  const N = BLUE_NOISE_SIZE;
  const total = N * N;
  const data = new Uint8Array(total * 4);

  // Two independent interleaved R2 / Jimenez IGN blue-noise channels with
  // orthogonal spatial high-pass dithering so immediate 3×3 neighbors maximize
  // phase separation on `[0, 1)^2`.
  const ign = (x: number, y: number): number => {
    const t = (x * 0.06711056 + y * 0.00583715) % 1;
    return (52.9829189 * t) % 1;
  };
  const bayer4 = [
    0, 8, 2, 10,
    12, 4, 14, 6,
    3, 11, 1, 9,
    15, 7, 13, 5,
  ];

  for (let y = 0; y < N; y += 1) {
    for (let x = 0; x < N; x += 1) {
      const b0 = bayer4[((y & 3) << 2) | (x & 3)]! / 16;
      const b1 = bayer4[(((y + 2) & 3) << 2) | ((x + 1) & 3)]! / 16;
      const u1 = (b0 + ign(x + 17, y + 31) / 16) % 1;
      const u2 = (b1 + ign(y + 43, x + 7) / 16) % 1;
      const u3 = (ign(x * 3 + 5, y * 5 + 11)) % 1;
      const idx = (y * N + x) * 4;
      data[idx] = Math.min(255, Math.max(0, Math.floor(u1 * 256)));
      data[idx + 1] = Math.min(255, Math.max(0, Math.floor(u2 * 256)));
      data[idx + 2] = Math.min(255, Math.max(0, Math.floor(u3 * 256)));
      data[idx + 3] = 255;
    }
  }
  return data;
}

/** Create the tileable 64×64 Blue-Noise DataTexture for GPU SSSR & ReSTIR. */
export function createBlueNoise64Texture(): DataTexture {
  const bytes = generateBlueNoise64Table();
  const tex = new DataTexture(bytes, BLUE_NOISE_SIZE, BLUE_NOISE_SIZE, RGBAFormat, UnsignedByteType);
  tex.name = 'Enjin_BlueNoise64';
  tex.minFilter = NearestFilter;
  tex.magFilter = NearestFilter;
  tex.wrapS = RepeatWrapping;
  tex.wrapT = RepeatWrapping;
  tex.colorSpace = NoColorSpace;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  return tex;
}

/** TSL helper: sample tileable 64×64 Blue-Noise + R2 temporal Cranley-Patterson shift. */
export function sampleBlueNoiseR2Tsl(
  blueNoiseTex: DataTexture,
  pixelCoord: TslNode,
  frameNode: TslNode,
): TslNode {
  const bnUV = pixelCoord.add(vec2(0.5, 0.5)).div(float(BLUE_NOISE_SIZE));
  const raw = textureLevel(blueNoiseTex, bnUV, 0);
  const shift = vec2(float(R2_ALPHA_X), float(R2_ALPHA_Y)).mul(frameNode);
  return fract(raw.rg.add(shift));
}

/** TSL helper: effective GGX alpha matching `effectiveSssrAlphaCpu`. */
export function effectiveSssrAlphaTsl(roughness: TslNode): TslNode {
  const r = clamp(roughness, 0.02, 1.0);
  const t = clamp(r.sub(0.07).div(0.06), 0, 1);
  const mirrorBlend = t.mul(t).mul(float(3).sub(t.mul(2)));
  return max(r.mul(r).mul(mirrorBlend), float(0.0004));
}

/** TSL helper: exact GGX VNDF reflected-ray PDF `G1(NdotV) * D_GGX(NdotH) / (4 * NdotV)`, clamped to FP16-safe `MAX_VNDF_PDF`. */
export function evalGgxVndfPdfTsl(
  V: TslNode,
  N: TslNode,
  L: TslNode,
  roughness: TslNode,
  bias: TslNode,
): TslNode {
  const nv = max(dot(N, V), float(1e-4));
  const nl = dot(N, L);
  const halfRaw = V.add(L);
  const halfLen = max(halfRaw.length(), float(1e-4));
  const H = halfRaw.div(halfLen);
  const nh = clamp(dot(N, H), float(0), float(1));
  const alpha = effectiveSssrAlphaTsl(roughness);
  const a2 = max(alpha.mul(alpha), float(1e-7));
  const dDenom = nh.mul(nh).mul(a2.sub(1)).add(1);
  const D = a2.div(max(dDenom.mul(dDenom).mul(Math.PI), float(1e-8)));
  const G1 = nv.mul(2).div(nv.add(sqrt(max(a2.add(float(1).sub(a2).mul(nv).mul(nv)), float(1e-7)))));
  const truncNorm = float(1).div(max(float(1).sub(clamp(bias, 0, 0.5)), float(0.1)));
  const rawPdf = G1.mul(D).div(nv.mul(4)).mul(truncNorm).mul(step(float(1e-4), nl));
  return clamp(rawPdf, float(0), float(MAX_VNDF_PDF));
}

/**
 * TSL Heitz 2018 GGX VNDF importance sampler with Stachowiak/AMD bias truncation.
 * Returns `{ rayDir, pdfL }` in view space (`V` points toward camera, `N` is surface normal).
 */
export function sampleGgxVndfTsl(
  V: TslNode,
  N: TslNode,
  roughness: TslNode,
  xi: TslNode,
  bias: TslNode,
): { readonly rayDir: TslNode; readonly pdfL: TslNode } {
  const ref = mix(vec3(0, 1, 0), vec3(1, 0, 0), step(float(0.95), abs(N.y)));
  const T = normalize(cross(ref, N));
  const B = cross(N, T);

  const alpha = effectiveSssrAlphaTsl(roughness);
  const bClamped = clamp(bias, float(0), float(0.5));
  const u1Trunc = clamp(xi.x, float(0.0001), float(0.9999)).mul(float(1).sub(bClamped));
  const u2 = clamp(xi.y, float(0.0001), float(0.9999));

  const Ve = vec3(dot(V, T), dot(V, B), max(dot(V, N), float(1e-4)));
  const Vh = normalize(vec3(Ve.x.mul(alpha), Ve.y.mul(alpha), Ve.z));

  const lensq = Vh.x.mul(Vh.x).add(Vh.y.mul(Vh.y));
  const safeLen = sqrt(max(lensq, float(1e-7)));
  const T1 = select(
    lensq.greaterThan(1e-7),
    vec3(Vh.y.negate().div(safeLen), Vh.x.div(safeLen), float(0)),
    vec3(1, 0, 0),
  );
  const T2 = cross(Vh, T1);

  const r = sqrt(u1Trunc);
  const phi = u2.mul(Math.PI * 2);
  const t1 = r.mul(cos(phi));
  const t2Raw = r.mul(sin(phi));
  const s = float(0.5).mul(float(1).add(Vh.z));
  const t2 = float(1).sub(s).mul(sqrt(max(float(1).sub(t1.mul(t1)), float(0)))).add(s.mul(t2Raw));

  const nhZ = sqrt(max(float(1).sub(t1.mul(t1)).sub(t2.mul(t2)), float(0)));
  const Nh = T1.mul(t1).add(T2.mul(t2)).add(Vh.mul(nhZ));
  const Ne = normalize(vec3(Nh.x.mul(alpha), Nh.y.mul(alpha), max(Nh.z, float(0))));
  const H = normalize(T.mul(Ne.x).add(B.mul(Ne.y)).add(N.mul(Ne.z)));

  const rawL = normalize(reflect(V.negate(), H));
  const ndl = dot(rawL, N);
  const liftedL = normalize(rawL.add(N.mul(float(0.025).sub(ndl))));
  const stochRayDir = select(ndl.greaterThan(0.005), rawL, liftedL);
  const stochPdfL = evalGgxVndfPdfTsl(V, N, stochRayDir, roughness, bClamped);
  // AMD SSSR exact mirror snap (`roughness <= 0.07`): zero blue-noise perturbation on true mirrors!
  const isMirror = roughness.lessThanEqual(float(0.07));
  const mirrorL = normalize(reflect(V.negate(), N));
  const rayDir = select(isMirror, mirrorL, stochRayDir);
  const pdfL = select(isMirror, float(MAX_VNDF_PDF), stochPdfL);
  return { rayDir, pdfL };
}

/** TSL helper matching `computeSsrConeLodCpu`. */
export function computeSsrConeLodTsl(
  hitDistance: TslNode,
  hitZ: TslNode,
  roughness: TslNode,
  tanHalfFov: TslNode,
  viewportHeight: TslNode,
): TslNode {
  const alpha = effectiveSssrAlphaTsl(roughness);
  const tanHalfAngle = clamp(alpha.mul(0.6436), float(0), float(1.5));
  const coneRadiusWorld = max(hitDistance, float(0)).mul(tanHalfAngle);
  const screenHeightMeters = max(hitZ.mul(tanHalfFov).mul(2), float(1e-4));
  const coneRadiusPx = coneRadiusWorld.div(screenHeightMeters).mul(max(viewportHeight, float(1)));
  const footprintPx = coneRadiusPx.mul(STOCHASTIC_CONE_FOOTPRINT_SCALE);
  return clamp(log2(max(footprintPx, float(1))), float(0), float(REFLECTION_CONE_MIP_LEVELS));
}

function makeLinearMipTarget(width: number, height: number, name: string): RenderTarget {
  const rt = new RenderTarget(Math.max(1, width), Math.max(1, height), {
    count: 1,
    depthBuffer: false,
    format: RGBAFormat,
    type: HalfFloatType,
    minFilter: LinearFilter,
    magFilter: LinearFilter,
    generateMipmaps: false,
  });
  const tex = rt.textures[0];
  if (tex) {
    tex.name = name;
    tex.wrapS = ClampToEdgeWrapping;
    tex.wrapT = ClampToEdgeWrapping;
    tex.colorSpace = NoColorSpace;
  }
  return rt;
}

function computeConeMipSizes(baseW: number, baseH: number): Array<{ width: number; height: number }> {
  const out: Array<{ width: number; height: number }> = [];
  let w = baseW;
  let h = baseH;
  for (let i = 0; i < REFLECTION_CONE_MIP_LEVELS; i += 1) {
    w = Math.max(1, Math.ceil(w / 2));
    h = Math.max(1, Math.ceil(h / 2));
    out.push({ width: w, height: h });
  }
  return out;
}

/**
 * §11.1 — 5-level Separable Gaussian Prefiltered Mip Chain for `ReflectionSourceHDR`
 * (`1/2, 1/4, 1/8, 1/16, 1/32`).
 *
 * Each level executes a true two-pass separable 5-tap Gaussian filter (H then V)
 * over the previous level so cone-filtered glossy SSR sampling suppresses
 * stochastic high-frequency flicker without box-filter ringing.
 */
export class ReflectionSourcePyramid {
  readonly mipTargets: readonly RenderTarget[];
  private readonly tempTargets: readonly RenderTarget[];
  private readonly horizTexelSizes: TslUniform<Vector2>[];
  private readonly vertTexelSizes: TslUniform<Vector2>[];
  private readonly level0InputNodes: TslTextureNode[];
  private readonly horizMaterials: ReturnType<typeof makeFullscreenMaterial>[];
  private readonly vertMaterials: ReturnType<typeof makeFullscreenMaterial>[];
  private readonly sampleConeLodFn: ReturnType<typeof Fn>;

  constructor(baseWidth: number, baseHeight: number, initialSourceTarget: RenderTarget) {
    const dims = computeConeMipSizes(baseWidth, baseHeight);
    this.tempTargets = dims.map((d, i) =>
      makeLinearMipTarget(d.width, d.height, `ReflectionSource_GaussTemp${i}`),
    );
    this.mipTargets = dims.map((d, i) =>
      makeLinearMipTarget(d.width, d.height, `ReflectionSource_GaussMip${i}`),
    );
    this.horizTexelSizes = [];
    this.vertTexelSizes = [];
    this.level0InputNodes = [];
    this.horizMaterials = [];
    this.vertMaterials = [];

    const baseTex = initialSourceTarget.textures[0]!;
    for (let level = 0; level < REFLECTION_CONE_MIP_LEVELS; level += 1) {
      const srcW = level === 0 ? baseWidth : dims[level - 1]!.width;
      const srcH = level === 0 ? baseHeight : dims[level - 1]!.height;
      const dstW = dims[level]!.width;
      const dstH = dims[level]!.height;

      const hTexel = uniform(new Vector2(1 / Math.max(1, srcW), 0));
      const vTexel = uniform(new Vector2(0, 1 / Math.max(1, dstH)));
      this.horizTexelSizes.push(hTexel);
      this.vertTexelSizes.push(vTexel);

      const srcTex = level === 0 ? baseTex : this.mipTargets[level - 1]!.textures[0]!;
      const tempTex = this.tempTargets[level]!.textures[0]!;
      const fromBase = level === 0;
      const levelNodes: TslTextureNode[] = [];

      // Pass H: horizontal 5-tap separable Gaussian downsample into `tempTargets[level]`
      this.horizMaterials.push(makeFullscreenMaterial(() => {
        let sum = vec3(0, 0, 0);
        for (const [ox, w] of GAUSSIAN_5_TAPS) {
          const p = clamp(uv().add(hTexel.mul(float(ox))), vec2(0.002), vec2(0.998));
          const node = texture(srcTex, p);
          if (fromBase) levelNodes.push(node);
          sum = sum.add(node.rgb.mul(float(w)));
        }
        return vec4(max(sum, vec3(0)), float(1));
      }));

      // Pass V: vertical 5-tap separable Gaussian blur into `mipTargets[level]`
      this.vertMaterials.push(makeFullscreenMaterial(() => {
        let sum = vec3(0, 0, 0);
        for (const [oy, w] of GAUSSIAN_5_TAPS) {
          const p = clamp(uv().add(vTexel.mul(float(oy))), vec2(0.002), vec2(0.998));
          sum = sum.add(texture(tempTex, p).rgb.mul(float(w)));
        }
        return vec4(max(sum, vec3(0)), float(1));
      }));

      if (fromBase) this.level0InputNodes.push(...levelNodes);
      void dstW;
    }

    // Single reusable WGSL function for trilinear cone sampling across LOD 0 (base)
    // and Mip 0..4 (LOD 1..5). Compiles once per shader instead of inlining per tap.
    const m0 = this.mipTargets[0]!.textures[0]!;
    const m1 = this.mipTargets[1]!.textures[0]!;
    const m2 = this.mipTargets[2]!.textures[0]!;
    const m3 = this.mipTargets[3]!.textures[0]!;
    const m4 = this.mipTargets[4]!.textures[0]!;
    this.sampleConeLodFn = Fn(([baseSample, sampleUV, lodNode]: readonly TslNode[]) => {
      const clampedUV = clamp(sampleUV!, vec2(0.004), vec2(0.996));
      const lod = clamp(lodNode!, float(0), float(REFLECTION_CONE_MIP_LEVELS));
      const out = vec3(baseSample!).toVar('reflConeOut');
      If(lod.greaterThan(0.001), () => {
        If(lod.lessThan(1.0), () => {
          out.assign(mix(baseSample!, textureLevel(m0, clampedUV, 0).rgb, lod));
        }).Else(() => {
          If(lod.lessThan(2.0), () => {
            out.assign(mix(
              textureLevel(m0, clampedUV, 0).rgb,
              textureLevel(m1, clampedUV, 0).rgb,
              lod.sub(1.0),
            ));
          }).Else(() => {
            If(lod.lessThan(3.0), () => {
              out.assign(mix(
                textureLevel(m1, clampedUV, 0).rgb,
                textureLevel(m2, clampedUV, 0).rgb,
                lod.sub(2.0),
              ));
            }).Else(() => {
              If(lod.lessThan(4.0), () => {
                out.assign(mix(
                  textureLevel(m2, clampedUV, 0).rgb,
                  textureLevel(m3, clampedUV, 0).rgb,
                  lod.sub(3.0),
                ));
              }).Else(() => {
                out.assign(mix(
                  textureLevel(m3, clampedUV, 0).rgb,
                  textureLevel(m4, clampedUV, 0).rgb,
                  clamp(lod.sub(4.0), float(0), float(1)),
                ));
              });
            });
          });
        });
      });
      return out;
    });
  }

  /** Rebuild all 5 separable Gaussian mip levels from the current `ReflectionSourceHDR`. */
  build(
    renderer: WebGPURenderer,
    quad: { material: unknown; render(r: WebGPURenderer): void },
    sourceTarget: RenderTarget,
  ): void {
    const srcTex = sourceTarget.textures[0];
    for (const node of this.level0InputNodes) {
      node.value = srcTex;
    }
    for (let level = 0; level < REFLECTION_CONE_MIP_LEVELS; level += 1) {
      quad.material = this.horizMaterials[level]!;
      renderer.setRenderTarget(this.tempTargets[level]!);
      quad.render(renderer);

      quad.material = this.vertMaterials[level]!;
      renderer.setRenderTarget(this.mipTargets[level]!);
      quad.render(renderer);
    }
    renderer.setRenderTarget(null);
  }

  /**
   * Trilinear cone sample across `LOD 0 (base)` and `Mip 0..4 (LOD 1..5)`.
   * Uses explicit-LOD `textureLevel(..., 0)` inside a shared WGSL helper function.
   */
  sampleConeLod(baseSample: TslNode, sampleUV: TslNode, lodNode: TslNode): TslNode {
    return this.sampleConeLodFn(baseSample, sampleUV, lodNode);
  }

  resize(baseWidth: number, baseHeight: number): void {
    const dims = computeConeMipSizes(baseWidth, baseHeight);
    for (let i = 0; i < REFLECTION_CONE_MIP_LEVELS; i += 1) {
      const srcW = i === 0 ? baseWidth : dims[i - 1]!.width;
      const dstW = dims[i]!.width;
      const dstH = dims[i]!.height;
      this.horizTexelSizes[i]!.value.set(1 / Math.max(1, srcW), 0);
      this.vertTexelSizes[i]!.value.set(0, 1 / Math.max(1, dstH));
      this.tempTargets[i]!.setSize(dstW, dstH);
      this.mipTargets[i]!.setSize(dstW, dstH);
    }
  }

  dispose(): void {
    for (const rt of this.tempTargets) rt.dispose();
    for (const rt of this.mipTargets) rt.dispose();
    for (const m of this.horizMaterials) m.dispose();
    for (const m of this.vertMaterials) m.dispose();
  }
}
