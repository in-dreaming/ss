/**
 * §1.9 — LTC cosine-space perspective UV + exact horizon clipping.
 *
 * The GPU kernels below are a TSL mirror of the CPU oracles in this file. They
 * follow the mechanism of `PiMaker/ltcgi` (`LTCGI_calculateUV`,
 * `LTCGI_tri_ray`, `LTCGI_ClipQuadToHorizon`, `LTCGI_inset_uv`), checked against
 * the v1.7.4 one-hand source, with THREE deliberate corrections for this repo:
 *
 *  1. The UV is derived on the UNCLIPPED cosine-space quad (before the z=0
 *     horizon clip), because clipping changes the polygon and therefore the
 *     barycentric parametrisation. This is exactly why LTCGI computes UV first.
 *  2. The blur metric is the DIMENSIONLESS `d_tilde = |RN.L0|/(RN.RN)^(3/4)`,
 *     not LTCGI's `|RN.L0|/(RN.RN)` (which is proportional to 1/lambda and
 *     forces the empirical constant `LTCGI_UV_BLUR_DISTANCE = 333`).
 *  3. Keep the standard `three` r187 `sqrt(1-NdotV)` 64x64 RGBA16F fitted
 *     LUTs; LTCGI's legacy `acos(theta)/(pi/2)` LUT coordinates are NOT used.
 *
 * `ClipQuadToHorizon` is implemented as a branchless Sutherland-Hodgman pass
 * with prefix-sum compaction. It is mathematically identical to LTCGI's 16-case
 * `[forcecase]` switch (all 16 config words are pinned by the CPU oracle in
 * ltcCosineUv.test.ts) but avoids a WGSL `switch` inside non-uniform control
 * flow and still produces exactly 0 or 3..5 vertices.
 *
 * Licensing note: the clipped-polygon integration is adapted from
 * `selfshadow/ltc_code` (Heitz, Dupuy, Hill, Neubelt, ACM SIGGRAPH 2016,
 * BSD-3-Clause) and the tri_ray / inset-UV mechanism from `PiMaker/ltcgi`
 * (_pi_, MIT). See docs/features/light.LTCGI_动态纹理面光源调研.md §六.
 */
import {
  abs,
  clamp,
  cross,
  dot,
  float,
  log2,
  max,
  min,
  mix,
  pow,
  select,
  step,
  vec2,
  vec3,
  type TslNode,
} from '../../platform/three/tsl.js';

export type V3 = readonly [number, number, number];

const EPS = 1e-9;

// ---------------------------------------------------------------------------
// CPU oracles (unit-test truth, no GPU involved)
// ---------------------------------------------------------------------------

const sub3 = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add3 = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul3 = (a: V3, s: number): V3 => [a[0] * s, a[1] * s, a[2] * s];
const dot3 = (a: V3, b: V3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross3 = (a: V3, b: V3): V3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const len3 = (a: V3): number => Math.sqrt(dot3(a, a));
const norm3 = (a: V3): V3 => {
  const l = Math.max(len3(a), EPS);
  return mul3(a, 1 / l);
};

/**
 * Möller–Trumbore barycentric ray/triangle intersection. `u` is v1's weight,
 * `v` is v2's weight, so v0's weight is `1-u-v`. No distance clipping, no
 * `sqrt`, no `normalize`: RN's magnitude cancels in the division.
 */
export function triRayBaryCpu(
  orig: V3, dir: V3, v0: V3, v1: V3, v2: V3,
): { readonly u: number; readonly v: number; readonly det: number } {
  const e1 = sub3(v1, v0);
  const e2 = sub3(v2, v0);
  const pvec = cross3(dir, e2);
  const det = dot3(e1, pvec);
  const invDet = Math.abs(det) < EPS ? 0 : 1 / det;
  const tvec = sub3(orig, v0);
  const qvec = cross3(tvec, e1);
  return {
    u: dot3(tvec, pvec) * invDet,
    v: dot3(dir, qvec) * invDet,
    det,
  };
}

/**
 * UV of the cosine-lobe peak on a quad (or a 3-vertex triangle when `isTri` is
 * true or `L[2]` collapses onto `L[1]`).
 *
 * Quad corners are wound CCW from the emission side and map to C0=(0,0),
 * C1=(1,0), C2=(1,1), C3=(0,1). Triangle A is (L0,L1,L2), triangle B is
 * (L0,L2,L3); the ray is cast from the origin along `RN = (L1-L0) x (L3-L0)`.
 *
 * Diagonal half-plane rule (`PiMaker/ltcgi` `LTCGI_tri_ray`): on the infinite
 * diagonal line L0 -> L2, Triangle A's barycentric weight for L1 is `a.u === 0`
 * (`a.u >= 0` on the L1 half-plane, `a.u < 0` on the L3 half-plane), and both
 * triangles agree along the whole line (`uvA = uvB = (t, t)`). Selecting by
 * `a.u >= 0` alone — instead of `a.u >= 0 && a.v >= 0 && a.u + a.v <= 1` —
 * preserves C0 continuity across the 12.5% outside-screen inset band even on
 * non-parallel / trapezoidal quads.
 *
 * For a 3-vertex triangle (`isTri`, encoded with `L[2] = L[1]`), Triangle B is
 * `(V0, V1, V2)` with simplex UVs `(0,0), (1,0), (0,1)` -> `(b.u, b.v)`.
 */
export function cosineQuadUvCpu(
  L: readonly [V3, V3, V3, V3],
  isTri = false,
): readonly [number, number] {
  const e1 = sub3(L[1], L[0]);
  const e2 = sub3(L[3], L[0]);
  const RN = cross3(e1, e2);
  const d12 = sub3(L[2], L[1]);
  const collapsed = isTri || dot3(d12, d12) < 1e-12;
  const b = triRayBaryCpu([0, 0, 0], RN, L[0], L[2], L[3]);
  if (collapsed) return [b.u, b.v];
  const a = triRayBaryCpu([0, 0, 0], RN, L[0], L[1], L[2]);
  if (a.u >= 0) return [a.u + a.v, a.v];
  return [b.u, b.u + b.v];
}

/** Dimensionless blur metric `d_tilde = |RN.L0| / (RN.RN)^(3/4)`. */
export function dimensionlessLtcDistanceCpu(RN: V3, L0: V3): number {
  const rr = Math.max(dot3(RN, RN), EPS);
  return Math.abs(dot3(RN, L0)) / Math.pow(rr, 0.75);
}

/** LTCGI_inset_uv: 12.5% transparent border padding around the source. */
export function insetUvCpu(uv: readonly [number, number]): readonly [number, number] {
  return [uv[0] * 0.75 + 0.125, uv[1] * 0.75 + 0.125];
}

/** 4-bit horizon config word used by LTCGI's 16-case switch. */
export function horizonConfigCpu(L: readonly [V3, V3, V3, V3]): number {
  let c = 0;
  for (let i = 0; i < 4; i += 1) if (L[i]![2] > 0) c += 1 << i;
  return c;
}

/**
 * Generic Sutherland-Hodgman z=0 clip. Exactly reproduces the 16 LTCGI cases
 * (including the two "impossible" configs 5 and 10 which yield n=0 here) while
 * remaining the CPU truth for the branchless TSL prefix-sum implementation.
 */
export function clipQuadToHorizonCpu(
  L: readonly [V3, V3, V3, V3],
): { readonly verts: readonly V3[]; readonly count: number; readonly config: number } {
  const config = horizonConfigCpu(L);
  const out: V3[] = [];
  for (let i = 0; i < 4; i += 1) {
    const a = L[i]!;
    const b = L[(i + 1) % 4]!;
    const ina = a[2] > 0;
    const inb = b[2] > 0;
    if (ina) out.push(a);
    if (ina !== inb) {
      // a.z * b - b.z * a lies exactly on z = 0.
      out.push(sub3(mul3(b, a[2]), mul3(a, b[2])));
    }
  }
  // LTCGI's switch explicitly declares configs 5 and 10 impossible (both are
  // non-convex "checkerboard" patterns and produce a degenerate polygon).
  const count = config === 5 || config === 10 ? 0 : out.length;
  return { verts: out.slice(0, 5), count, config };
}

/** Heitz edge integral, CPU twin of brdf.ts `edgeVectorFormFactor`. */
export function edgeFormFactorCpu(v1: V3, v2: V3): number {
  const x = dot3(v1, v2);
  const y = Math.abs(x);
  const a = 0.8543985 + (0.4965155 + 0.0145206 * y) * y;
  const b = 3.4175940 + (4.1616724 + y) * y;
  const v = a / b;
  const t = x > 0 ? v : 0.5 / Math.sqrt(Math.max(1 - x * x, 1e-7)) - v;
  return cross3(v1, v2)[2] * t;
}

/** Exact clipped cosine form factor = |sum of edge integrals over the z=0 clip|. */
export function exactHorizonFormFactorCpu(L: readonly [V3, V3, V3, V3]): number {
  const { verts, count } = clipQuadToHorizonCpu(L);
  if (count < 3) return 0;
  let sum = 0;
  for (let i = 0; i < count; i += 1) {
    sum += edgeFormFactorCpu(norm3(verts[i]!), norm3(verts[(i + 1) % count]!));
  }
  return Math.min(Math.abs(sum), 1);
}

// ---------------------------------------------------------------------------
// TSL mirrors
// ---------------------------------------------------------------------------

export type QuadVerts = readonly [TslNode, TslNode, TslNode, TslNode];

/** `v / max(|v|, eps)` — normalization that cannot produce NaN on zero slots. */
export function safeNormalizeTsl(v: TslNode): TslNode {
  return v.div(max(v.length(), float(1e-6)));
}

export interface ClippedQuadTsl {
  /** Five fixed slots; unused slots are exactly zero. */
  readonly verts: readonly [TslNode, TslNode, TslNode, TslNode, TslNode];
  /** 0 or 3..5, as a float node. */
  readonly count: TslNode;
}

/**
 * Branchless Sutherland-Hodgman z=0 horizon clip.
 *
 * Eight ordered candidates (`a_i`, `x_i`) are compacted into five slots using
 * a prefix sum of their validity flags. All 16 config words produce the same
 * vertex set as LTCGI's `[forcecase]` switch, but there is no dynamic indexing
 * and no `switch` — safe in WGSL non-uniform control flow.
 */
export function clipQuadToHorizonTsl(L: QuadVerts): ClippedQuadTsl {
  const z = L.map((p) => p.z);
  const inside = z.map((zz) => select(zz.greaterThan(0), float(1), float(0)));
  const candidates: TslNode[] = [];
  const valid: TslNode[] = [];
  for (let i = 0; i < 4; i += 1) {
    const a = L[i]!;
    const b = L[(i + 1) % 4]!;
    const ia = inside[i]!;
    const ib = inside[(i + 1) % 4]!;
    // a.z * b - b.z * a, the LTCGI intersection (zero z component).
    const intersection = b.mul(z[i]!).sub(a.mul(z[(i + 1) % 4]!));
    candidates.push(a, intersection);
    valid.push(ia, select(ia.notEqual(ib), float(1), float(0)));
  }

  let running = float(0);
  const before: TslNode[] = [];
  for (let k = 0; k < candidates.length; k += 1) {
    before.push(running);
    running = running.add(valid[k]!);
  }
  const count = running;
  const slots: TslNode[] = [];
  for (let j = 0; j < 5; j += 1) {
    let acc = vec3(0);
    for (let k = 0; k < candidates.length; k += 1) {
      const take = before[k]!.equal(float(j)).and(valid[k]!.greaterThan(0.5));
      acc = acc.add(select(take, candidates[k]!, vec3(0)));
    }
    slots.push(acc);
  }
  // LTCGI declares configs 5 and 10 impossible; a checkerboard z pattern can
  // only arise from a numerically degenerate emitter, which must contribute 0.
  const config = inside.reduce<TslNode>(
    (acc, bit, i) => acc.add(bit.mul(float(2 ** i))), float(0),
  );
  const impossible = max(
    select(config.equal(5), float(1), float(0)),
    select(config.equal(10), float(1), float(0)),
  );
  return {
    verts: [slots[0]!, slots[1]!, slots[2]!, slots[3]!, slots[4]!],
    count: count.mul(float(1).sub(impossible)),
  };
}

/**
 * Exact clipped cosine form factor from the five clipped slots. Unused slots
 * are zero, so `safeNormalizeTsl` keeps every edge integral finite and the
 * active mask removes their (zero) contribution.
 */
export function exactHorizonFormFactorTsl(
  clipped: ClippedQuadTsl,
  edgeIntegral: (a: TslNode, b: TslNode) => TslNode,
): TslNode {
  const s = clipped.verts;
  const n = clipped.count;
  const edge = (a: TslNode, b: TslNode): TslNode =>
    edgeIntegral(safeNormalizeTsl(a), safeNormalizeTsl(b));
  let sum = float(0);
  // n == 3 : 0->1, 1->2, 2->0
  // n == 4 : 0->1, 1->2, 2->3, 3->0
  // n == 5 : 0->1, 1->2, 2->3, 3->4, 4->0
  sum = sum.add(edge(s[0], s[1]));
  sum = sum.add(edge(s[1], s[2]));
  sum = sum.add(edge(s[2], select(n.lessThan(3.5), s[0], s[3])).mul(step(2.5, n)));
  sum = sum.add(edge(s[3], select(n.lessThan(4.5), s[0], s[4])).mul(step(3.5, n)));
  sum = sum.add(edge(s[4], s[0]).mul(step(4.5, n)));
  return min(abs(sum), float(1));
}

/** RN = (L1 - L0) x (L3 - L0), the cosine-space plane normal / peak ray. */
export function cosinePlaneNormalTsl(L: QuadVerts): TslNode {
  return cross(L[1].sub(L[0]), L[3].sub(L[0]));
}

/**
 * Two-triangle barycentric UV, no sqrt/normalize.
 *
 * Uses the diagonal half-plane sign `a.u >= 0` (`LTCGI_tri_ray`) so outside-
 * screen UVs in the 12.5% inset band extrapolate continuously across the
 * diagonal even on non-parallel quads. When `isTri` is set (or `L[2]`
 * collapses onto `L[1]`), Triangle B `(V0, V1, V2)` yields simplex UV
 * `(b.u, b.v)`.
 */
export function cosineQuadUvTsl(L: QuadVerts, isTri: TslNode = float(0)): TslNode {
  const RN = cosinePlaneNormalTsl(L);
  const triRay = (v1: TslNode, v2: TslNode): { readonly u: TslNode; readonly v: TslNode } => {
    const e1 = v1.sub(L[0]);
    const e2 = v2.sub(L[0]);
    const pvec = cross(RN, e2);
    const det = dot(e1, pvec);
    const invDet = float(1).div(
      select(det.greaterThanEqual(0), max(det, float(1e-7)), min(det, float(-1e-7))),
    );
    const tvec = L[0].negate(); // orig = 0
    const qvec = cross(tvec, e1);
    return {
      u: dot(tvec, pvec).mul(invDet),
      v: dot(RN, qvec).mul(invDet),
    };
  };
  const edge12 = L[2].sub(L[1]);
  const triFlag = max(step(float(0.5), isTri), step(dot(edge12, edge12), float(1e-12)));
  const a = triRay(L[1], L[2]);
  const b = triRay(L[2], L[3]);
  const uvA = vec2(a.u.add(a.v), a.v);
  const uvB = vec2(b.u, b.u.add(b.v));
  const uvTri = vec2(b.u, b.v);
  const quadUv = select(a.u.greaterThanEqual(0), uvA, uvB);
  return select(triFlag.greaterThan(0.5), uvTri, quadUv);
}

/** `d_tilde = |RN.L0| / (RN.RN)^(3/4)`, strictly scale invariant. */
export function dimensionlessLtcDistanceTsl(RN: TslNode, L0: TslNode): TslNode {
  const rr = max(dot(RN, RN), float(1e-12));
  return abs(dot(RN, L0)).div(pow(rr, 0.75));
}

/**
 * LOD in [0, maxLod] from `log_3(d_tilde * K)` with a roughness lower bound so
 * a rough surface can never display an unfiltered LOD0 reflection. `K` is a
 * unitless calibration constant (LTCGI needed the dimensional 333).
 */
export function cosineLodTsl(
  RN: TslNode,
  L0: TslNode,
  roughness: TslNode,
  maxLod: TslNode,
  blurScale = 1.7,
): TslNode {
  const dTilde = dimensionlessLtcDistanceTsl(RN, L0);
  const raw = log2(max(dTilde.mul(blurScale), float(1e-6))).div(log2(float(3)));
  // LTCGI clamps the LOD to `saturate(roughness * 5.75)` measured in LOD
  // units; rescaled here to an arbitrary maxLod so the same physical ramp
  // works for both the 4-level static and 3-level dynamic pyramids.
  const lod = max(raw, clamp(roughness, float(0), float(1)).mul(maxLod).mul(5.75 / 3));
  return clamp(lod, float(0), maxLod);
}

/** LTCGI_inset_uv. */
export function insetUvTsl(uv: TslNode): TslNode {
  return uv.mul(0.75).add(0.125);
}

/** 1 when the primary ray UV leaves the [0,1] quad (or simplex triangle). */
export function outsideScreenTsl(uv: TslNode, isTri: TslNode = float(0)): TslNode {
  const quadOut = max(abs(uv.x.sub(0.5)), abs(uv.y.sub(0.5))).sub(0.5);
  const triOut = max(max(uv.x.negate(), uv.y.negate()), uv.x.add(uv.y).sub(1));
  const d = mix(quadOut, triOut, clamp(isTri, float(0), float(1)));
  return step(float(1e-4), d);
}

/** Smooth (no `step`) analytic border falloff for the legacy static cookie atlas. */
export function smoothBorderTsl(uv: TslNode, isTri: TslNode = float(0)): TslNode {
  const quadInside = float(0.5).sub(max(abs(uv.x.sub(0.5)), abs(uv.y.sub(0.5))));
  const triInside = max(max(uv.x.negate(), uv.y.negate()), uv.x.add(uv.y).sub(1)).negate();
  const signedInside = mix(quadInside, triInside, clamp(isTri, float(0), float(1)));
  const t = clamp(signedInside.div(0.12), float(0), float(1));
  return t.mul(t).mul(float(3).sub(t.mul(2)));
}

export { add3, sub3, mul3, dot3, cross3, norm3 };
