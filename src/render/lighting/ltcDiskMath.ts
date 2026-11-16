/**
 * CPU reference for the ANALYTIC LTC disk / ellipse integral (§1.7 M4).
 *
 * Source: Heitz & Hill, "Real-Time Line- and Disk-Light Shading with Linearly
 * Transformed Cosines" (SIGGRAPH 2017 Courses), official WebGL reference
 * `selfshadow/ltc_code/webgl/shaders/ltc/ltc_disk.fs`.
 *
 * A disk seen from a shading point becomes an arbitrary ellipse after the
 * cosine-space rotation R^T and the fitted LTC inverse matrix M^-1. Instead of
 * approximating that ellipse with a 12-edge polygon, we build the elliptical
 * cone quadric through the origin, solve its characteristic cubic for the three
 * real eigenvalues, and evaluate the closed-form cosine form factor
 *
 *     F_ellipse = L1 * L2 / sqrt((1 + L1^2) (1 + L2^2))
 *     L1 = sqrt(-e2/e3),  L2 = sqrt(-e2/e1)
 *
 * where e2 is the single NEGATIVE root (the shader's SolveCubic deliberately
 * puts the smallest root in y) and e1/e3 are the two positive roots. NOTE the
 * research note in docs/features/light.补充_场景光源类型方案调研.md §3.2 states
 * "e1 <= e2 < 0 < e3"; the actual reference polynomial has signature
 * (e2 < 0 < e1, e3) — ltcDiskMath.test.ts pins the real convention against
 * the characteristic polynomial and Monte Carlo. Getting this wrong produces
 * NaN and silently kills the whole disk lobe.
 *
 * The horizon clipping then uses Stephen Hill's clipped-sphere closed form on
 * the main-energy direction, exactly like the polygon path in brdf.ts:
 *
 *     F = formFactor * averageDirection
 *     E = max((|F|^2 + F.z) / (|F| + 1), 0)
 *
 * `brdf.ts` contains the TSL mirror of these functions. These CPU functions
 * exist so the cubic rooter / eigenvalue algebra can be verified numerically
 * against cosine-weighted solid-angle Monte Carlo WITHOUT a GPU.
 */
export type Vec3 = readonly [number, number, number];

const EPS = 1e-7;
const CUBIC_EPS = 1e-12;
const TWO_PI_OVER_THREE = (2 * Math.PI) / 3;

const dot = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: Vec3, b: Vec3): Vec3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const scale = (a: Vec3, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
const add3 = (a: Vec3, b: Vec3): Vec3 => [
  a[0] + b[0], a[1] + b[1], a[2] + b[2],
];

/** Division that keeps the denominator's sign but never divides by ~0. */
function safeDiv(n: number, d: number): number {
  const s = d >= 0 ? 1 : -1;
  return n / (s * Math.max(Math.abs(d), CUBIC_EPS));
}

function normalise(a: Vec3): Vec3 {
  const l = Math.max(Math.hypot(a[0], a[1], a[2]), CUBIC_EPS);
  return [a[0] / l, a[1] / l, a[2] / l];
}

/**
 * Blinn's numerically robust cubic solver ("How to solve a cubic equation,
 * revisited"), ported verbatim from the reference shader. Coefficients are
 * ASCENDING powers: c3*x^3 + c2*x^2 + c1*x + c0 = 0.
 *
 * Returns roots ordered so that `roots[1]` is the SMALLEST root: this is the
 * negative eigenvalue e2 required by the L1/L2 formulas above.
 */
export function solveCubicBlinn(
  c0: number,
  c1: number,
  c2: number,
  c3: number,
): readonly [number, number, number] {
  const inv = safeDiv(1, c3);
  const D = c0 * inv;
  const C = (c1 * inv) / 3;
  const B = (c2 * inv) / 3;

  const deltaX = C - B * B;
  const deltaY = D - C * B;
  const deltaZ = B * D - C * C;
  const discriminant = Math.max(4 * deltaX * deltaZ - deltaY * deltaY, 0);
  const sqrtDisc = Math.sqrt(discriminant);

  // Algorithm A (large root). The reference uses atan(y, -D_a) with
  // D_a = -2*B*Delta.x + Delta.y, i.e. atan2(sqrtDisc, 2*B*Delta.x-Delta.y).
  const thetaA = Math.atan2(sqrtDisc, 2 * B * deltaX - deltaY) / 3;
  const qa = 2 * Math.sqrt(Math.max(-deltaX, CUBIC_EPS));
  const x1a = qa * Math.cos(thetaA);
  const x3a = qa * Math.cos(thetaA + TWO_PI_OVER_THREE);
  const xlcX = (x1a + x3a > 2 * B ? x1a : x3a) - B;

  // Algorithm D (small root).
  const Dd = -D * deltaY + 2 * C * deltaZ;
  const thetaD = Math.atan2(D * sqrtDisc, -Dd) / 3;
  const qd = 2 * Math.sqrt(Math.max(-deltaZ, CUBIC_EPS));
  const x1d = qd * Math.cos(thetaD);
  const x3d = qd * Math.cos(thetaD + TWO_PI_OVER_THREE);
  const xscY = (x1d + x3d < 2 * C ? x1d : x3d) + C;
  const xscX = -D;

  const E = xscY;            // xlc.y === 1
  const F = -xlcX * xscY - xscX;
  const G = xlcX * xscX;
  const xmcX = C * F - B * G;
  const xmcY = -B * F + C * E;

  let r1 = safeDiv(xscX, xscY);
  let r2 = safeDiv(xmcX, xmcY);
  let r3 = xlcX;             // xlc.y === 1
  if (r1 < r2 && r1 < r3) {
    const t = r1; r1 = r2; r2 = t;              // Root.yxz
  } else if (r3 < r1 && r3 < r2) {
    const t = r2; r2 = r3; r3 = t;              // Root.xzy
  }
  return [r1, r2, r3];
}

export interface AnalyticDiskForm {
  /** Unclipped cosine-weighted form factor of the elliptical cone. */
  readonly formFactor: number;
  /** Hill horizon-clipped form factor (what the shader actually uses). */
  readonly clippedFormFactor: number;
  /** Unit main-energy direction in cosine space. */
  readonly averageDirection: Vec3;
  /** Physical semi-axis lengths of the transformed ellipse. */
  readonly semiAxis1: number;
  readonly semiAxis2: number;
  /** False when the receiver lies in the emitter plane or an axis collapses. */
  readonly valid: boolean;
}

const ZERO_FORM: AnalyticDiskForm = {
  formFactor: 0,
  clippedFormFactor: 0,
  averageDirection: [0, 0, 1],
  semiAxis1: 0,
  semiAxis2: 0,
  valid: false,
};

/** Hill's clipped-sphere closed form, CPU twin of brdf.ts. */
export function clippedSphereFormFactor(formFactor: number, averageDirection: Vec3): number {
  const f = formFactor * averageDirection[2];
  return Math.max((formFactor * formFactor + f) / (formFactor + 1), 0);
}

/**
 * Analytic cosine form factor of a disk/ellipse in LTC cosine space.
 *
 * @param centre  transformed disk centre relative to the shading point
 * @param axisU   transformed first conjugate half-axis
 * @param axisW   transformed second conjugate half-axis
 */
export function analyticDiskFormFactor(
  centre: Vec3,
  axisU: Vec3,
  axisW: Vec3,
): AnalyticDiskForm {
  const d11 = dot(axisU, axisU);
  const d22 = dot(axisW, axisW);
  const d12 = dot(axisU, axisW);
  if (Math.min(d11, d22) < CUBIC_EPS) return ZERO_FORM;

  const sheared = Math.abs(d12) / Math.sqrt(d11 * d22) > 1e-4;
  let V1: Vec3;
  let V2: Vec3;
  let a: number;
  let b: number;

  if (sheared) {
    // 2x2 Gram eigen decomposition -> orthonormal principal axes.
    const tr = d11 + d22;
    const det = Math.sqrt(Math.max(d11 * d22 - d12 * d12, 0));
    const u = 0.5 * Math.sqrt(Math.max(tr - 2 * det, 0));
    const v = 0.5 * Math.sqrt(Math.max(tr + 2 * det, 0));
    const eMax = (u + v) ** 2;
    const eMin = (u - v) ** 2;
    if (d11 > d22) {
      V1 = add3(scale(axisU, d12), scale(axisW, eMax - d11));
      V2 = add3(scale(axisU, d12), scale(axisW, eMin - d11));
    } else {
      V1 = add3(scale(axisW, d12), scale(axisU, eMax - d22));
      V2 = add3(scale(axisW, d12), scale(axisU, eMin - d22));
    }
    a = safeDiv(1, Math.max(eMax, CUBIC_EPS));
    b = safeDiv(1, Math.max(eMin, CUBIC_EPS));
    V1 = normalise(V1);
    V2 = normalise(V2);
  } else {
    a = safeDiv(1, Math.max(d11, CUBIC_EPS));
    b = safeDiv(1, Math.max(d22, CUBIC_EPS));
    V1 = scale(axisU, Math.sqrt(a));
    V2 = scale(axisW, Math.sqrt(b));
  }

  // Orient the plane normal so L = <V3, C> > 0 (cone opens toward the disk).
  let V3 = cross(V1, V2);
  if (dot(centre, V3) < 0) V3 = scale(V3, -1);
  const L = dot(V3, centre);
  if (L < EPS) return ZERO_FORM;
  const x0 = dot(V1, centre) / L;
  const y0 = dot(V2, centre) / L;
  const semiAxis1 = 1 / Math.sqrt(Math.max(a, CUBIC_EPS));
  const semiAxis2 = 1 / Math.sqrt(Math.max(b, CUBIC_EPS));
  const aa = a * L * L;
  const bb = b * L * L;

  const c0 = aa * bb;
  const c1 = aa * bb * (1 + x0 * x0 + y0 * y0) - aa - bb;
  const c2 = 1 - aa * (1 + x0 * x0) - bb * (1 + y0 * y0);
  const [e1, e2, e3] = solveCubicBlinn(c0, c1, c2, 1);

  // A valid cone has exactly one negative root (e2). Guard everything else so
  // a numerically degenerate cubit can never leak NaN into the framebuffer.
  if (!Number.isFinite(e1 + e2 + e3) || e2 >= 0 || e1 <= 0 || e3 <= 0) {
    return { ...ZERO_FORM, semiAxis1, semiAxis2 };
  }
  const L1 = Math.sqrt(Math.max(safeDiv(-e2, e3), 0));
  const L2 = Math.sqrt(Math.max(safeDiv(-e2, e1), 0));
  const formFactor = safeDiv(
    L1 * L2,
    Math.sqrt(Math.max((1 + L1 * L1) * (1 + L2 * L2), CUBIC_EPS)),
  );
  const avgLocal: Vec3 = [
    safeDiv(aa * x0, aa - e2),
    safeDiv(bb * y0, bb - e2),
    1,
  ];
  const averageDirection = normalise(add3(add3(
    scale(V1, avgLocal[0]), scale(V2, avgLocal[1]),
  ), V3));

  if (!Number.isFinite(formFactor) || formFactor <= 0) {
    return { ...ZERO_FORM, semiAxis1, semiAxis2 };
  }
  return {
    formFactor,
    clippedFormFactor: clippedSphereFormFactor(formFactor, averageDirection),
    averageDirection,
    semiAxis1,
    semiAxis2,
    valid: true,
  };
}

/**
 * Deterministic cosine-weighted solid-angle Monte Carlo ground truth.
 *
 * For a planar ellipse p(u,v) = C + U*u + W*v, (u,v) inside the unit disk:
 *   dOmega = |n.p| / |p|^3 du dv      (n = U x W)
 *   F      = 1/pi * integral (p_z/|p|) dOmega
 * Sampling the unit disk with a golden-angle sequence makes the result fully
 * deterministic, so it can be used as a unit-test oracle.
 */
export function cosineWeightedMonteCarlo(
  centre: Vec3,
  axisU: Vec3,
  axisW: Vec3,
  samples = 200_000,
): number {
  const n = cross(axisU, axisW);
  let sum = 0;
  for (let i = 0; i < samples; i += 1) {
    const radius = Math.sqrt((i + 0.5) / samples);
    const phi = i * 2.399963229728653;
    const u = radius * Math.cos(phi);
    const v = radius * Math.sin(phi);
    const p: Vec3 = [
      centre[0] + axisU[0] * u + axisW[0] * v,
      centre[1] + axisU[1] * u + axisW[1] * v,
      centre[2] + axisU[2] * u + axisW[2] * v,
    ];
    const d2 = dot(p, p);
    // (1/pi) * (pi/N) * sum(f) = sum(f)/N, f = p_z * |n.p| / |p|^4
    if (p[2] > 0) sum += (p[2] * Math.abs(dot(n, p))) / (d2 * d2);
  }
  return sum / samples;
}
