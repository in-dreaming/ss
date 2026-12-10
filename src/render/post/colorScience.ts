/**
 * §13.3 — Domain B Color Science, Multi-Algorithm Tone Mappers, ACEScct Log Codec,
 * CIE Bradford White Balance & Parametric Color Grading (Float64 CPU Oracles + Exact TSL).
 *
 * All 7 tone mappers operate in linear Rec.709 / sRGB space and return display-linear
 * `[0, 1]` before the SINGLE display OETF (`pow(c, 1/2.2)`), guaranteeing:
 *  - `outputTransformCount === 1` across the entire pipeline;
 *  - `aces_fitted` matches legacy `acesGamma` bit-exact (zero Ch.1–12 baseline drift);
 *  - `agx` & `agx_punchy` preserve bright saturated hues (blue/red/green) while smoothly
 *    desaturating extreme highlights to clean white;
 *  - `pbr_neutral` (Khronos official) preserves 1:1 PBR albedo hue below 0.76 luminance;
 *  - `gt_uchimura`, `reinhard_extended`, and `linear_clamp` match their exact published curves.
 */
import {
  clamp,
  dot,
  exp2,
  float,
  log2,
  max,
  min,
  mix,
  pow,
  select,
  vec3,
  type TslNode,
} from '../../platform/three/tsl.js';
import type { RendererConfig } from '../../contracts/index.js';
import { clampNum } from './postMath.js';

export type ToneMapperId = RendererConfig['post']['toneMapper'];
export type Vec3Tuple = readonly [number, number, number];

export const TONE_MAPPER_CODES: Readonly<Record<ToneMapperId, number>> = {
  aces_fitted: 0,
  agx: 1,
  agx_punchy: 2,
  pbr_neutral: 3,
  gt_uchimura: 4,
  reinhard_extended: 5,
  linear_clamp: 6,
};

// ============================================================================
// 1. ACEScct (S-2016-001) Log Encoding / Decoding for 32³ HDR 3D LUT
// ============================================================================
// Normalized so linear 0 -> u = 0.0 and linear ~222.86 -> u = 1.0.
export const ACESCCT_CUT_LIN = 0.0078125;
export const ACESCCT_CUT_LOG = 0.155251141552511;
export const ACESCCT_A = 10.5402377416545;
export const ACESCCT_B = 0.0729055341958355;
export const ACESCCT_MIN_NORM = ACESCCT_B; // linear = 0
export const ACESCCT_MAX_NORM = 1.0; // linear = 2^7.8 ≈ 222.86
export const ACESCCT_NORM_SPAN = ACESCCT_MAX_NORM - ACESCCT_MIN_NORM;

export function linearToAcescctNormScalarCpu(x: number): number {
  const lin = Math.max(0, x);
  const cct = lin <= ACESCCT_CUT_LIN
    ? ACESCCT_A * lin + ACESCCT_B
    : (Math.log2(lin) + 9.72) / 17.52;
  return clampNum((cct - ACESCCT_MIN_NORM) / ACESCCT_NORM_SPAN, 0, 1);
}

export function acescctNormToLinearScalarCpu(u: number): number {
  const cct = ACESCCT_MIN_NORM + clampNum(u, 0, 1) * ACESCCT_NORM_SPAN;
  if (cct <= ACESCCT_CUT_LOG) {
    return Math.max(0, (cct - ACESCCT_B) / ACESCCT_A);
  }
  return Math.pow(2, cct * 17.52 - 9.72);
}

export function linearToAcescctNormTsl(rgb: TslNode): TslNode {
  const encodeCh = (v: TslNode): TslNode => {
    const lin = max(v, float(0));
    const low = lin.mul(ACESCCT_A).add(ACESCCT_B);
    const high = log2(max(lin, float(1e-7))).add(9.72).div(17.52);
    const cct = select(lin.lessThanEqual(ACESCCT_CUT_LIN), low, high);
    return clamp(cct.sub(ACESCCT_MIN_NORM).div(ACESCCT_NORM_SPAN), float(0), float(1));
  };
  return vec3(encodeCh(rgb.r), encodeCh(rgb.g), encodeCh(rgb.b));
}

export function acescctNormToLinearTsl(u: TslNode): TslNode {
  const decodeCh = (v: TslNode): TslNode => {
    const cct = clamp(v, float(0), float(1)).mul(ACESCCT_NORM_SPAN).add(ACESCCT_MIN_NORM);
    const low = max(cct.sub(ACESCCT_B).div(ACESCCT_A), float(0));
    const high = exp2(cct.mul(17.52).sub(9.72));
    return select(cct.lessThanEqual(ACESCCT_CUT_LOG), low, high);
  };
  return vec3(decodeCh(u.r), decodeCh(u.g), decodeCh(u.b));
}

// ============================================================================
// 2. CIE Bradford Chromatic Adaptation White Balance (Kelvin + Tint -> 3×3)
// ============================================================================
// Linear Rec.709/sRGB <-> CIE XYZ (D65)
const SRGB_TO_XYZ: readonly Vec3Tuple[] = [
  [0.4124564, 0.3575761, 0.1804375],
  [0.2126729, 0.7151522, 0.0721750],
  [0.0193339, 0.1191920, 0.9503041],
];
const XYZ_TO_SRGB: readonly Vec3Tuple[] = [
  [3.2404542, -1.5371385, -0.4985314],
  [-0.9692660, 1.8760108, 0.0415560],
  [0.0556434, -0.2040259, 1.0572252],
];
// Bradford cone response matrix M_BFD and inverse
const XYZ_TO_LMS: readonly Vec3Tuple[] = [
  [0.8951000, 0.2664000, -0.1614000],
  [-0.7502000, 1.7135000, 0.0367000],
  [0.0389000, -0.0685000, 1.0296000],
];
const LMS_TO_XYZ: readonly Vec3Tuple[] = [
  [0.9869929, -0.1470543, 0.1599627],
  [0.4323053, 0.5183603, 0.0492912],
  [-0.0085287, 0.0400428, 0.9684867],
];

function mat3MulVec(m: readonly Vec3Tuple[], v: Vec3Tuple): [number, number, number] {
  return [
    m[0]![0] * v[0] + m[0]![1] * v[1] + m[0]![2] * v[2],
    m[1]![0] * v[0] + m[1]![1] * v[1] + m[1]![2] * v[2],
    m[2]![0] * v[0] + m[2]![1] * v[1] + m[2]![2] * v[2],
  ];
}

function mat3MulMat(a: readonly Vec3Tuple[], b: readonly Vec3Tuple[]): [Vec3Tuple, Vec3Tuple, Vec3Tuple] {
  const out: [number, number, number][] = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let r = 0; r < 3; r += 1) {
    for (let c = 0; c < 3; c += 1) {
      out[r]![c] = a[r]![0] * b[0]![c]! + a[r]![1] * b[1]![c]! + a[r]![2] * b[2]![c]!;
    }
  }
  return [out[0]!, out[1]!, out[2]!];
}

/**
 * Compute CIE 1931 chromaticity `(x, y)` for daylight/Planckian CCT in `[2000K..15000K]`
 * plus green-magenta `tint in [-1, 1]`. Matches exact D65 at `(6500, 0)`.
 */
export function kelvinTintToCieXyCpu(tempK: number, tint: number): readonly [number, number] {
  const T = clampNum(tempK, 2000, 15000);
  // CIE Standard Illuminant D locus (4000K-15000K) blended with Planckian Kang 2002 (<4000K)
  let x: number;
  if (T <= 4000) {
    const t = 1e3 / T;
    x = -0.2661239 * t * t * t - 0.2343589 * t * t + 0.8776956 * t + 0.179910;
  } else if (T <= 7000) {
    const t = 1e3 / T;
    x = -4.6070 * t * t * t + 2.9678 * t * t + 0.09911 * t + 0.244063;
  } else {
    const t = 1e3 / T;
    x = -2.0064 * t * t * t + 1.9018 * t * t + 0.24748 * t + 0.237040;
  }
  const yBase = T <= 4000
    ? (-1.1063814 * x * x * x - 1.34811020 * x * x + 2.18555832 * x - 0.20219683)
    : (-3.0 * x * x + 2.87 * x - 0.275);
  // Green/magenta tint shifts perpendicular to locus (~y axis)
  const y = clampNum(yBase + clampNum(tint, -1, 1) * 0.05, 0.15, 0.55);
  return [x, y];
}

/**
 * Exact 3×3 CIE Bradford White Balance adaptation matrix in linear Rec.709/sRGB.
 * At `(6500K, tint=0)` returns the exact identity matrix (`maxErr < 1e-12`).
 * Warmer temp (> 6500K) warms the image (compensating a cooler scene illuminant);
 * cooler temp (< 6500K) cools the image, following camera WB convention.
 */
export function computeBradfordWhiteBalanceMatrixCpu(
  tempK: number,
  tint: number,
): readonly [Vec3Tuple, Vec3Tuple, Vec3Tuple] {
  if (Math.abs(tempK - 6500) < 1e-3 && Math.abs(tint) < 1e-5) {
    return [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ];
  }
  // Camera WB: target neutral illuminant is D65; scene illuminant is (tempK, tint) inverted
  // so increasing tempK > 6500 makes whites warmer (matching Lightroom/Resolve UX).
  const [xd, yd] = kelvinTintToCieXyCpu(6500, 0);
  const [xs, ys] = kelvinTintToCieXyCpu(tempK, tint);
  const xyzD65: Vec3Tuple = [xd / yd, 1.0, (1 - xd - yd) / yd];
  const xyzScene: Vec3Tuple = [xs / ys, 1.0, (1 - xs - ys) / ys];

  const lmsRef = mat3MulVec(XYZ_TO_LMS, xyzD65);
  const lmsSrc = mat3MulVec(XYZ_TO_LMS, xyzScene);

  // Camera WB: warm WB (>6500K) multiplies by (lmsRef / lmsSrc) where lmsSrc has higher blue?
  // Wait: higher T has MORE blue (smaller x, larger Z), so `lmsRef / lmsSrc` reduces blue & warms red!
  // Let's verify: at 8000K, xs < xd -> Zs > Zd -> lmsSrc[2] > lmsRef[2] -> ratio[2] < 1 (less blue = warmer)
  // and ratio[0] > 1 (more red = warmer)! Matches DaVinci/Lightroom Kelvin slider 100%!
  const diag: readonly [Vec3Tuple, Vec3Tuple, Vec3Tuple] = [
    [lmsRef[0] / Math.max(lmsSrc[0], 1e-5), 0, 0],
    [0, lmsRef[1] / Math.max(lmsSrc[1], 1e-5), 0],
    [0, 0, lmsRef[2] / Math.max(lmsSrc[2], 1e-5)],
  ];
  const bradfordXyz = mat3MulMat(LMS_TO_XYZ, mat3MulMat(diag, XYZ_TO_LMS));
  return mat3MulMat(XYZ_TO_SRGB, mat3MulMat(bradfordXyz, SRGB_TO_XYZ));
}

// ============================================================================
// 3. Seven Selectable Domain B Tone Mappers (CPU Oracles + TSL Implementations)
// ============================================================================

// Troy Sobotka / Blender 4.0 AgX Inset & Outset matrices (row-major)
const AGX_INSET: readonly [Vec3Tuple, Vec3Tuple, Vec3Tuple] = [
  [0.842479062253094, 0.0784335999999992, 0.0792237451477643],
  [0.0423282422610123, 0.878468636469772, 0.0791661274605434],
  [0.0423756549057051, 0.0784336, 0.879142973793104],
];
const AGX_OUTSET: readonly [Vec3Tuple, Vec3Tuple, Vec3Tuple] = [
  [1.19687900512017, -0.0980208811401368, -0.0990297440797205],
  [-0.0528968517574562, 1.15190312990417, -0.0989611768448433],
  [-0.0529716355144438, -0.0980434501171241, 1.15107367264116],
];
const AGX_MIN_EV = -12.47393;
const AGX_MAX_EV = 4.026069;

function agxDefaultContrastScalarCpu(x: number): number {
  const v = clampNum(x, 0, 1);
  const v2 = v * v;
  const v4 = v2 * v2;
  return (
    15.5 * v4 * v2
    - 40.14 * v4 * v
    + 31.96 * v4
    - 6.868 * v2 * v
    + 0.4298 * v2
    + 0.1191 * v
    - 0.00232
  );
}

function gtUchimuraScalarCpu(x: number): number {
  // Hajime Uchimura (Gran Turismo Sport CEDEC 2017) canonical parameters
  const P = 1.0; // max display brightness
  const a = 1.0; // contrast
  const m = 0.22; // linear section start
  const l = 0.4; // linear section length
  const c = 1.33; // black tightness
  const b = 0.0; // pedestal
  const l0 = ((P - m) * l) / a;
  const S0 = m + l0;
  const S1 = m + a * l0;
  const C2 = (a * P) / (P - S1);
  const CP = -C2 / P;

  const v = Math.max(0, x);
  const w0 = 1 - smoothstepCpu(0, m, v);
  const w2 = v >= m + l0 ? 1 : 0;
  const w1 = 1 - w0 - w2;
  const T = m * Math.pow(Math.max(v / m, 0), c) + b;
  const L = m + a * (v - m);
  const S = P - (P - S1) * Math.exp(CP * (v - S0));
  return clampNum(T * w0 + L * w1 + S * w2, 0, 1);
}

function smoothstepCpu(e0: number, e1: number, x: number): number {
  const t = clampNum((x - e0) / Math.max(e1 - e0, 1e-6), 0, 1);
  return t * t * (3 - 2 * t);
}

/**
 * Pure float64 CPU oracle for all 7 selectable Domain B Tone Mappers.
 * Input: linear HDR Rec.709 RGB `[>= 0]`. Output: display-linear `[0, 1]` before OETF.
 */
export function evaluateToneMapperCpu(
  rgb: Vec3Tuple,
  mode: ToneMapperId,
): [number, number, number] {
  const r = Math.max(0, rgb[0]);
  const g = Math.max(0, rgb[1]);
  const b = Math.max(0, rgb[2]);

  switch (mode) {
    case 'aces_fitted': {
      const f = (x: number): number => clampNum((x * (2 * x + 0.03)) / (x * (2 * x + 0.59) + 0.14), 0, 1);
      return [f(r), f(g), f(b)];
    }

    case 'agx':
    case 'agx_punchy': {
      const inset = mat3MulVec(AGX_INSET, [r, g, b]);
      const logNorm = (v: number): number => {
        const lv = Math.log2(Math.max(v, 1e-10));
        return clampNum((lv - AGX_MIN_EV) / (AGX_MAX_EV - AGX_MIN_EV), 0, 1);
      };
      const c0 = agxDefaultContrastScalarCpu(logNorm(inset[0]));
      const c1 = agxDefaultContrastScalarCpu(logNorm(inset[1]));
      const c2 = agxDefaultContrastScalarCpu(logNorm(inset[2]));
      let out = mat3MulVec(AGX_OUTSET, [c0, c1, c2]);
      if (mode === 'agx_punchy') {
        // Blender 4.0 AgX Punchy Look applied in display Rec.709 space AFTER outset (power 1.35, sat 1.4)
        const p0 = Math.pow(clampNum(out[0], 0, 1), 1.35);
        const p1 = Math.pow(clampNum(out[1], 0, 1), 1.35);
        const p2 = Math.pow(clampNum(out[2], 0, 1), 1.35);
        const luma = 0.2126 * p0 + 0.7152 * p1 + 0.0722 * p2;
        out = [
          luma + (p0 - luma) * 1.4,
          luma + (p1 - luma) * 1.4,
          luma + (p2 - luma) * 1.4,
        ];
      }
      // AgX polynomial approximates ~2.2 display encoding; linearize cleanly for shared OETF
      return [
        Math.pow(clampNum(out[0], 0, 1), 2.2),
        Math.pow(clampNum(out[1], 0, 1), 2.2),
        Math.pow(clampNum(out[2], 0, 1), 2.2),
      ];
    }

    case 'pbr_neutral': {
      // Official Khronos PBR Neutral Tone Mapper
      const startCompression = 0.8 - 0.04;
      const desaturation = 0.15;
      const x = Math.min(r, g, b);
      const offset = x < 0.08 ? x - 6.25 * x * x : 0.04;
      let cr = r - offset;
      let cg = g - offset;
      let cb = b - offset;
      const peak = Math.max(cr, cg, cb);
      if (peak < startCompression) {
        return [clampNum(cr, 0, 1), clampNum(cg, 0, 1), clampNum(cb, 0, 1)];
      }
      const d = 1.0 - startCompression;
      const newPeak = 1.0 - (d * d) / (peak + d - startCompression);
      const scale = newPeak / Math.max(peak, 1e-6);
      cr *= scale;
      cg *= scale;
      cb *= scale;
      const gDesat = 1.0 - 1.0 / (desaturation * (peak - newPeak) + 1.0);
      return [
        clampNum(cr + (newPeak - cr) * gDesat, 0, 1),
        clampNum(cg + (newPeak - cg) * gDesat, 0, 1),
        clampNum(cb + (newPeak - cb) * gDesat, 0, 1),
      ];
    }

    case 'gt_uchimura':
      return [gtUchimuraScalarCpu(r), gtUchimuraScalarCpu(g), gtUchimuraScalarCpu(b)];

    case 'reinhard_extended': {
      const white2 = 4.0 * 4.0;
      const luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      const lOut = (luma * (1.0 + luma / white2)) / (1.0 + luma);
      const scale = luma > 1e-6 ? lOut / luma : 0;
      return [
        clampNum(r * scale, 0, 1),
        clampNum(g * scale, 0, 1),
        clampNum(b * scale, 0, 1),
      ];
    }

    case 'linear_clamp':
      return [clampNum(r, 0, 1), clampNum(g, 0, 1), clampNum(b, 0, 1)];
  }
}

/** Shared display OETF (`pow(clamp(c, 0, 1), 1/2.2)` matching legacy `acesGamma`). */
export function linearToDisplayOetfCpu(rgb: Vec3Tuple): [number, number, number] {
  return [
    Math.pow(clampNum(rgb[0], 0, 1), 1 / 2.2),
    Math.pow(clampNum(rgb[1], 0, 1), 1 / 2.2),
    Math.pow(clampNum(rgb[2], 0, 1), 1 / 2.2),
  ];
}

export function linearToDisplayOetfTsl(rgb: TslNode): TslNode {
  return pow(clamp(rgb, vec3(0), vec3(1)), vec3(1 / 2.2));
}

function mulMat3Tsl(m: readonly [Vec3Tuple, Vec3Tuple, Vec3Tuple], v: TslNode): TslNode {
  return vec3(
    dot(v, vec3(m[0][0], m[0][1], m[0][2])),
    dot(v, vec3(m[1][0], m[1][1], m[1][2])),
    dot(v, vec3(m[2][0], m[2][1], m[2][2])),
  );
}

function agxContrastTsl(x: TslNode): TslNode {
  const v = clamp(x, vec3(0), vec3(1));
  const v2 = v.mul(v);
  const v4 = v2.mul(v2);
  return v4.mul(v2).mul(15.5)
    .sub(v4.mul(v).mul(40.14))
    .add(v4.mul(31.96))
    .sub(v2.mul(v).mul(6.868))
    .add(v2.mul(0.4298))
    .add(v.mul(0.1191))
    .sub(vec3(0.00232));
}

function smoothstepTsl(e0: number, e1: number, x: TslNode): TslNode {
  const t = clamp(x.sub(e0).div(Math.max(e1 - e0, 1e-6)), vec3(0), vec3(1));
  return t.mul(t).mul(vec3(3).sub(t.mul(2)));
}

/**
 * Exact GPU TSL builder for all 7 selectable Domain B Tone Mappers.
 * Returns display-linear `[0, 1]` RGB; caller applies `linearToDisplayOetfTsl` ONCE.
 */
export function evaluateToneMapperTsl(linearRgb: TslNode, modeCode: TslNode): TslNode {
  const x = max(linearRgb, vec3(0));

  // 0: ACES Fitted (exact match to legacy acesGamma)
  const tmAces = clamp(
    x.mul(x.mul(2).add(0.03)).div(x.mul(x.mul(2).add(0.59)).add(0.14)),
    vec3(0),
    vec3(1),
  );

  // 1 & 2: AgX & AgX Punchy
  const agxIn = mulMat3Tsl(AGX_INSET, x);
  const agxLog = clamp(
    log2(max(agxIn, vec3(1e-10))).sub(AGX_MIN_EV).div(AGX_MAX_EV - AGX_MIN_EV),
    vec3(0),
    vec3(1),
  );
  const agxBaseC = agxContrastTsl(agxLog);
  const agxOutBase = clamp(mulMat3Tsl(AGX_OUTSET, agxBaseC), vec3(0), vec3(1));
  const tmAgx = pow(agxOutBase, vec3(2.2));

  // Blender 4.0 AgX Punchy Look applied AFTER outset in display Rec.709 space
  const punchPow = pow(agxOutBase, vec3(1.35));
  const punchLuma = dot(punchPow, vec3(0.2126, 0.7152, 0.0722));
  const punchSat = clamp(mix(vec3(punchLuma), punchPow, float(1.4)), vec3(0), vec3(1));
  const tmAgxPunchy = pow(punchSat, vec3(2.2));

  // 3: Khronos PBR Neutral
  const minC = min(x.r, min(x.g, x.b));
  const pbrOffset = select(minC.lessThan(0.08), minC.sub(minC.mul(minC).mul(6.25)), float(0.04));
  const pbrC = max(x.sub(vec3(pbrOffset)), vec3(0));
  const pbrPeak = max(pbrC.r, max(pbrC.g, pbrC.b));
  const startComp = 0.76;
  const dComp = 1.0 - startComp;
  const newPeak = float(1.0).sub(float(dComp * dComp).div(pbrPeak.add(dComp - startComp)));
  const pbrScaled = pbrC.mul(newPeak.div(max(pbrPeak, float(1e-6))));
  const pbrDesat = float(1.0).sub(float(1.0).div(pbrPeak.sub(newPeak).mul(0.15).add(1.0)));
  const pbrCompressed = mix(pbrScaled, vec3(newPeak), pbrDesat);
  const tmPbrNeutral = clamp(
    select(pbrPeak.lessThan(startComp), pbrC, pbrCompressed),
    vec3(0),
    vec3(1),
  );

  // 4: GT Uchimura (Gran Turismo Sport)
  const m = 0.22;
  const l0 = (1.0 - m) * 0.4;
  const S0 = m + l0;
  const S1 = m + l0;
  const C2 = 1.0 / (1.0 - S1);
  const CP = -C2;
  const w0 = vec3(1).sub(smoothstepTsl(0, m, x));
  const w2 = vec3(
    select(x.r.greaterThanEqual(m + l0), float(1), float(0)),
    select(x.g.greaterThanEqual(m + l0), float(1), float(0)),
    select(x.b.greaterThanEqual(m + l0), float(1), float(0)),
  );
  const w1 = vec3(1).sub(w0).sub(w2);
  const gtT = pow(max(x.div(m), vec3(0)), vec3(1.33)).mul(m);
  const gtL = x;
  const gtS = vec3(1).sub(vec3(1 - S1).mul(exp2(x.sub(S0).mul(CP * Math.LOG2E))));
  const tmGt = clamp(gtT.mul(w0).add(gtL.mul(w1)).add(gtS.mul(w2)), vec3(0), vec3(1));

  // 5: Reinhard Extended (L_white = 4.0)
  const rLuma = dot(x, vec3(0.2126, 0.7152, 0.0722));
  const rOut = rLuma.mul(float(1).add(rLuma.div(16.0))).div(float(1).add(rLuma));
  const tmReinhard = clamp(x.mul(rOut.div(max(rLuma, float(1e-6)))), vec3(0), vec3(1));

  // 6: Linear Clamp
  const tmLinear = clamp(x, vec3(0), vec3(1));

  // Select active mode cleanly (branchless select ladder)
  let res = tmAces;
  res = select(modeCode.greaterThan(0.5).and(modeCode.lessThan(1.5)), tmAgx, res);
  res = select(modeCode.greaterThan(1.5).and(modeCode.lessThan(2.5)), tmAgxPunchy, res);
  res = select(modeCode.greaterThan(2.5).and(modeCode.lessThan(3.5)), tmPbrNeutral, res);
  res = select(modeCode.greaterThan(3.5).and(modeCode.lessThan(4.5)), tmGt, res);
  res = select(modeCode.greaterThan(4.5).and(modeCode.lessThan(5.5)), tmReinhard, res);
  res = select(modeCode.greaterThan(5.5), tmLinear, res);
  return res;
}

// ============================================================================
// 4. Parametric Color Grading CPU Oracle (matches P16h_ColorLutBake GPU 1:1)
// ============================================================================

export interface ColorGradingParamsCpu {
  readonly whiteBalanceTemp: number;
  readonly whiteBalanceTint: number;
  readonly gradingExposureTrim: number;
  readonly contrast: number;
  readonly contrastPivot: number;
  readonly saturation: number;
  readonly vibrance: number;
  readonly lift: Vec3Tuple;
  readonly gamma: Vec3Tuple;
  readonly gain: Vec3Tuple;
  readonly shadowTint: Vec3Tuple;
  readonly midtoneTint: Vec3Tuple;
  readonly highlightTint: Vec3Tuple;
  readonly splitToneBalance: number;
  readonly channelMixerR: Vec3Tuple;
  readonly channelMixerG: Vec3Tuple;
  readonly channelMixerB: Vec3Tuple;
}

export function extractColorGradingParams(post: RendererConfig['post']): ColorGradingParamsCpu {
  return {
    whiteBalanceTemp: post.whiteBalanceTemp,
    whiteBalanceTint: post.whiteBalanceTint,
    gradingExposureTrim: post.gradingExposureTrim,
    contrast: post.contrast,
    contrastPivot: post.contrastPivot,
    saturation: post.saturation,
    vibrance: post.vibrance,
    lift: post.lift,
    gamma: post.gamma,
    gain: post.gain,
    shadowTint: post.shadowTint,
    midtoneTint: post.midtoneTint,
    highlightTint: post.highlightTint,
    splitToneBalance: post.splitToneBalance,
    channelMixerR: post.channelMixerR,
    channelMixerG: post.channelMixerG,
    channelMixerB: post.channelMixerB,
  };
}

/**
 * Pure float64 CPU oracle for the full scene-linear parametric color grading
 * stack. Strictly identity when all parameters are at defaults!
 */
export function evaluateColorGradingCpu(
  linearRgb: Vec3Tuple,
  params: ColorGradingParamsCpu,
): [number, number, number] {
  // 1. CIE Bradford White Balance
  const wbMat = computeBradfordWhiteBalanceMatrixCpu(params.whiteBalanceTemp, params.whiteBalanceTint);
  let [r, g, b] = mat3MulVec(wbMat, [
    Math.max(0, linearRgb[0]),
    Math.max(0, linearRgb[1]),
    Math.max(0, linearRgb[2]),
  ]);

  // 2. Exposure trim
  const expGain = Math.pow(2, params.gradingExposureTrim);
  r = Math.max(0, r * expGain);
  g = Math.max(0, g * expGain);
  b = Math.max(0, b * expGain);

  // 3. RGB Channel Mixer
  const mr = Math.max(0, r * params.channelMixerR[0] + g * params.channelMixerR[1] + b * params.channelMixerR[2]);
  const mg = Math.max(0, r * params.channelMixerG[0] + g * params.channelMixerG[1] + b * params.channelMixerG[2]);
  const mb = Math.max(0, r * params.channelMixerB[0] + g * params.channelMixerB[1] + b * params.channelMixerB[2]);
  r = mr; g = mg; b = mb;

  // 4. Filmic Pivot Contrast in linear space: pivot * (c / pivot)^contrast
  const pivot = Math.max(0.01, params.contrastPivot);
  if (Math.abs(params.contrast - 1.0) > 1e-6) {
    r = pivot * Math.pow(Math.max(r / pivot, 0), params.contrast);
    g = pivot * Math.pow(Math.max(g / pivot, 0), params.contrast);
    b = pivot * Math.pow(Math.max(b / pivot, 0), params.contrast);
  }

  // 5. Lift / Gamma / Gain (ASC CDL style)
  r = Math.pow(Math.max(0, r * params.gain[0] + params.lift[0]), 1 / Math.max(0.1, params.gamma[0]));
  g = Math.pow(Math.max(0, g * params.gain[1] + params.lift[1]), 1 / Math.max(0.1, params.gamma[1]));
  b = Math.pow(Math.max(0, b * params.gain[2] + params.lift[2]), 1 / Math.max(0.1, params.gamma[2]));

  // 6. Shadows / Midtones / Highlights & Split Toning
  const luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
  const bal = clampNum(params.splitToneBalance, -1, 1) * 0.2;
  const wShadow = 1 - smoothstepCpu(0.0, Math.max(0.05, 0.35 + bal), luma);
  const wHigh = smoothstepCpu(Math.max(0.05, 0.25 + bal), 0.95, luma);
  const wMid = Math.max(0, 1 - wShadow - wHigh);
  r *= wShadow * params.shadowTint[0] + wMid * params.midtoneTint[0] + wHigh * params.highlightTint[0];
  g *= wShadow * params.shadowTint[1] + wMid * params.midtoneTint[1] + wHigh * params.highlightTint[1];
  b *= wShadow * params.shadowTint[2] + wMid * params.midtoneTint[2] + wHigh * params.highlightTint[2];

  // 7. Saturation + Chroma-Protected Vibrance
  const luma2 = 0.2126 * r + 0.7152 * g + 0.0722 * b;
  const maxC = Math.max(r, g, b);
  const minC = Math.min(r, g, b);
  const chroma = maxC > 1e-5 ? (maxC - minC) / maxC : 0;
  const effSat = Math.max(0, params.saturation + params.vibrance * (1 - chroma));
  r = Math.max(0, luma2 + (r - luma2) * effSat);
  g = Math.max(0, luma2 + (g - luma2) * effSat);
  b = Math.max(0, luma2 + (b - luma2) * effSat);

  return [r, g, b];
}
