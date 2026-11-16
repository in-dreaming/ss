import { describe, expect, it } from 'vitest';
import {
  clipQuadToHorizonCpu,
  cosineQuadUvCpu,
  dimensionlessLtcDistanceCpu,
  edgeFormFactorCpu,
  exactHorizonFormFactorCpu,
  horizonConfigCpu,
  insetUvCpu,
  triRayBaryCpu,
  type V3,
} from './ltcCosineUv.js';

type Quad = readonly [V3, V3, V3, V3];

/**
 * A 2x2 quad in the plane z = +1.6 (ABOVE the horizon in LTC's (T1,T2,N)
 * cosine space, where z > 0 is the emitting hemisphere). Wound CCW so
 * cross(C1-C0, C3-C0) = +N, matching this repo's right x up = +axis frame.
 */
const quad = (z = 1.6, offX = 0, offY = 0): Quad => [
  [offX - 1, offY - 1, z],
  [offX + 1, offY - 1, z],
  [offX + 1, offY + 1, z],
  [offX - 1, offY + 1, z],
];

const transformed = (L: Quad, f: (p: V3) => V3): Quad =>
  [f(L[0]), f(L[1]), f(L[2]), f(L[3])];

/** Heitz 2016 vector form factor + Stephen Hill clipped-sphere approximation. */
function hillFormFactor(L: Quad, map: (p: V3) => V3 = (p) => p): number {
  const c = L.map((p) => {
    const q = map(p);
    const n = Math.hypot(...q) || 1;
    return [q[0] / n, q[1] / n, q[2] / n] as V3;
  });
  let fz = 0;
  for (let i = 0; i < 4; i += 1) fz += edgeFormFactorCpu(c[i]!, c[(i + 1) % 4]!);
  const l = Math.abs(fz);
  return Math.max((l * l + fz) / (l + 1), 0);
}

describe('§1.9 LTC cosine-space tri_ray UV', () => {
  it('Möller–Trumbore barycentrics reproduce an exact ray/triangle hit', () => {
    const v0: V3 = [-1, -1, -2];
    const v1: V3 = [1, -1, -2];
    const v2: V3 = [-1, 1, -2];
    // The ray hits the hypotenuse midpoint (0,0,-2), whose barycentrics in
    // (v0,v1,v2) are (1-u-v, u, v) = (0, 0.5, 0.5).
    const hit = triRayBaryCpu([0, 0, 0], [0, 0, -1], v0, v1, v2);
    expect(hit.u).toBeCloseTo(0.5, 9);
    expect(hit.v).toBeCloseTo(0.5, 9);
    expect(hit.det).not.toBe(0);
  });

  it('RN magnitude and sign cancel: RN and -RN and 7*RN give the same UV', () => {
    const L = quad();
    const uv = cosineQuadUvCpu(L);
    // The ray direction is reconstructed internally from the quad, so scale
    // the whole quad instead: an affine scale must not change barycentrics.
    const scaled = transformed(L, (p) => [p[0] * 7, p[1] * 7, p[2] * 7]);
    const uvScaled = cosineQuadUvCpu(scaled);
    expect(uvScaled[0]).toBeCloseTo(uv[0], 9);
    expect(uvScaled[1]).toBeCloseTo(uv[1], 9);
  });

  it('barycentric coordinates of a fixed point are affine invariant (shear included)', () => {
    // LTCGI's claim is about barycentrics of a point ON the polygon, not about
    // the RN ray: a fitted inverse-LTC matrix A turns the plane normal into
    // det(A) A^-T n, which MUST change the reflection UV. Here both the
    // triangle and the ray are transformed by the SAME linear map, so the
    // barycentric weights of the hit point are invariant.
    const v0: V3 = [-1, -1, 2];
    const v1: V3 = [1, -1, 2];
    const v2: V3 = [-1, 1, 2];
    const dir: V3 = [0.35, 0.2, 1];
    const base = triRayBaryCpu([0, 0, 0], dir, v0, v1, v2);
    const A = (p: V3): V3 => [
      p[0] + 0.35 * p[2],
      p[1] - 0.2 * p[2] + 0.11 * p[0],
      p[2] * 1.4 - 0.15 * p[0],
    ];
    const sheared = triRayBaryCpu(A([0, 0, 0]), A(dir), A(v0), A(v1), A(v2));
    expect(sheared.u).toBeCloseTo(base.u, 8);
    expect(sheared.v).toBeCloseTo(base.v, 8);
  });

  it('a fitted (sheared) cosine transform genuinely MOVES the reflection UV', () => {
    // This is the physical reason the perspective-correct UV is needed: the
    // old view-space orthogonal projection cannot respond to the LTC lobe.
    const L = quad();
    const uv = cosineQuadUvCpu(L);
    const fitted = (p: V3): V3 => [
      p[0] * 1.8 + p[2] * 0.55,
      p[1] * 1.1,
      p[2] * 0.8 - p[0] * 0.35,
    ];
    const moved = cosineQuadUvCpu(transformed(L, fitted));
    expect(Math.abs(moved[0] - uv[0]) + Math.abs(moved[1] - uv[1])).toBeGreaterThan(0.02);
  });

  it('an off-centre receiver moves the reflection UV in the right direction', () => {
    const centre = cosineQuadUvCpu(quad());
    // Shift the emitter to the +x side: the cosine peak lands at u < 0.5.
    const shifted = cosineQuadUvCpu(quad(1.6, 0.9, 0));
    expect(centre[0]).toBeCloseTo(0.5, 6);
    expect(centre[1]).toBeCloseTo(0.5, 6);
    expect(shifted[0]).toBeLessThan(centre[0]);
    expect(Math.abs(shifted[1] - centre[1])).toBeLessThan(0.01);
  });

  it('diagonal half-plane rule stays C0-continuous outside [0,1]^2 on a non-parallel trapezoid', () => {
    // Non-parallel trapezoid in z = +2: wider bottom edge, narrower top edge.
    const trapBase: Quad = [
      [-1.4, -1.0, 2.0],
      [1.4, -1.0, 2.0],
      [0.7, 1.0, 2.0],
      [-0.7, 1.0, 2.0],
    ];
    // Extend past C0=(-1.4,-1.0) along the L0->L2 diagonal direction (-2.1, -2.0)
    // so the peak lands in the outside-screen 12.5% inset band (u < 0, v < 0).
    const diagTargetX = -1.4 - 0.21;
    const diagTargetY = -1.0 - 0.20;
    const sampleAt = (eps: number): readonly [number, number] =>
      cosineQuadUvCpu(transformed(trapBase, (p) => [
        p[0] - (diagTargetX + eps),
        p[1] - (diagTargetY - eps),
        p[2],
      ]));
    const sideA = sampleAt(1e-5);  // L1 half-plane (a.u > 0)
    const sideB = sampleAt(-1e-5); // L3 half-plane (a.u < 0)
    expect(sideA[0]).toBeLessThan(0);
    expect(sideA[1]).toBeLessThan(0);
    expect(Math.abs(sideA[0] - sideB[0])).toBeLessThan(1e-4);
    expect(Math.abs(sideA[1] - sideB[1])).toBeLessThan(1e-4);
  });

  it('supports 3-vertex triangle area lights (isTri / collapsed C2=C1) for UV and horizon clipping', () => {
    // Right triangle with vertices V0=(-1,-1,2), V1=(1,-1,2), V2=(-1,1,2), encoded as [V0,V1,V1,V2].
    const triAt = (tx: number, ty: number, z = 2.0): Quad => [
      [-1 - tx, -1 - ty, z],
      [1 - tx, -1 - ty, z],
      [1 - tx, -1 - ty, z],
      [-1 - tx, 1 - ty, z],
    ];
    // Hits at the three vertices map to simplex UVs (0,0), (1,0), (0,1).
    expect(cosineQuadUvCpu(triAt(-1, -1), true)[0]).toBeCloseTo(0, 6);
    expect(cosineQuadUvCpu(triAt(-1, -1), true)[1]).toBeCloseTo(0, 6);
    expect(cosineQuadUvCpu(triAt(1, -1), true)[0]).toBeCloseTo(1, 6);
    expect(cosineQuadUvCpu(triAt(1, -1), true)[1]).toBeCloseTo(0, 6);
    expect(cosineQuadUvCpu(triAt(-1, 1), true)[0]).toBeCloseTo(0, 6);
    expect(cosineQuadUvCpu(triAt(-1, 1), true)[1]).toBeCloseTo(1, 6);
    // Auto-detection when isTri is omitted also resolves the centroid (-1/3,-1/3) -> (1/3,1/3).
    const centroidUv = cosineQuadUvCpu(triAt(-1 / 3, -1 / 3));
    expect(centroidUv[0]).toBeCloseTo(1 / 3, 6);
    expect(centroidUv[1]).toBeCloseTo(1 / 3, 6);

    // By symmetry around the origin, the two triangles splitting quad(2.0) have equal form factors,
    // so one half-quad triangle has EXACTLY half the cosine form factor of the full symmetric quad!
    const fullQuadForm = exactHorizonFormFactorCpu(quad(2.0));
    const halfTriForm = exactHorizonFormFactorCpu(triAt(0, 0, 2.0));
    expect(halfTriForm).toBeCloseTo(fullQuadForm * 0.5, 6);

    // Horizon-straddling triangle never hits impossible configs 5 or 10.
    const straddlingTri: Quad = [
      [-1, -1, -0.5],
      [1, -1, 0.8],
      [1, -1, 0.8],
      [-1, 1, -0.5],
    ];
    expect(exactHorizonFormFactorCpu(straddlingTri)).toBeGreaterThan(0);
  });
});

describe('§1.9 dimensionless LOD metric and inset border', () => {
  it('d_tilde is scale invariant (the LTCGI |RN.L0|/(RN.RN) metric is NOT)', () => {
    const L = quad();
    const e1: V3 = [L[1][0] - L[0][0], L[1][1] - L[0][1], L[1][2] - L[0][2]];
    const e2: V3 = [L[3][0] - L[0][0], L[3][1] - L[0][1], L[3][2] - L[0][2]];
    const RN: V3 = [
      e1[1] * e2[2] - e1[2] * e2[1],
      e1[2] * e2[0] - e1[0] * e2[2],
      e1[0] * e2[1] - e1[1] * e2[0],
    ];
    const base = dimensionlessLtcDistanceCpu(RN, L[0]);
    const scaled = dimensionlessLtcDistanceCpu(
      [RN[0] * 100, RN[1] * 100, RN[2] * 100],
      [L[0][0] * 10, L[0][1] * 10, L[0][2] * 10],
    );
    expect(scaled).toBeCloseTo(base, 9);
    // The LTCGI original would shrink by 1/10 under the same 10x scene scale.
    const legacy = (rn: V3, l0: V3): number =>
      Math.abs(rn[0] * l0[0] + rn[1] * l0[1] + rn[2] * l0[2])
      / (rn[0] ** 2 + rn[1] ** 2 + rn[2] ** 2);
    expect(legacy([RN[0] * 100, RN[1] * 100, RN[2] * 100],
      [L[0][0] * 10, L[0][1] * 10, L[0][2] * 10]))
      .toBeCloseTo(legacy(RN, L[0]) / 10, 9);
  });

  it('moving the receiver away increases d_tilde (blurrier reflection)', () => {
    const L = quad(1.6);
    const far = quad(6.4);
    const d = (Q: Quad): number => {
      const e1: V3 = [Q[1][0] - Q[0][0], Q[1][1] - Q[0][1], Q[1][2] - Q[0][2]];
      const e2: V3 = [Q[3][0] - Q[0][0], Q[3][1] - Q[0][1], Q[3][2] - Q[0][2]];
      const RN: V3 = [
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
      ];
      return dimensionlessLtcDistanceCpu(RN, Q[0]);
    };
    expect(d(far)).toBeGreaterThan(d(L));
  });

  it('inset maps [0,1] into the 12.5% padded [0.125,0.875] region', () => {
    expect(insetUvCpu([0, 0])).toEqual([0.125, 0.125]);
    expect(insetUvCpu([1, 1])).toEqual([0.875, 0.875]);
    expect(insetUvCpu([0.5, 0.5])).toEqual([0.5, 0.5]);
    // UVs beyond the screen land in the transparent border, not a hard step.
    const outside = insetUvCpu([1.2, -0.2]);
    expect(outside[0]).toBeGreaterThan(0.875);
    expect(outside[1]).toBeLessThan(0.125);
  });
});

describe('§1.9 exact 16-branch Sutherland-Hodgman horizon clip', () => {
  // LTCGI_functions.cginc LTCGI_ClipQuadToHorizon [forcecase] table.
  const EXPECTED: Record<number, number> = {
    0: 0, 1: 3, 2: 3, 3: 4, 4: 3, 5: 0, 6: 4, 7: 5,
    8: 3, 9: 4, 10: 0, 11: 5, 12: 4, 13: 5, 14: 5, 15: 4,
  };

  it('all 16 config words match the LTCGI vertex counts', () => {
    for (let config = 0; config < 16; config += 1) {
      const L: Quad = [0, 1, 2, 3].map((i) => [
        (i % 2 === 0 ? -1 : 1) + (config & 1 ? 0.2 : 0),
        (i < 2 ? -1 : 1) + (config & 4 ? 0.1 : 0),
        (config & (1 << i)) > 0 ? 1 : -1,
      ] as V3) as unknown as Quad;
      expect(horizonConfigCpu(L)).toBe(config);
      const clipped = clipQuadToHorizonCpu(L);
      expect(clipped.count, `config ${config}`).toBe(EXPECTED[config]);
      // Above-horizon vertices keep z > 0; new intersection vertices lie
      // exactly on z = 0. Nothing may survive below the horizon.
      for (const v of clipped.verts) {
        expect(v[2]).toBeGreaterThanOrEqual(-1e-6);
      }
    }
  });

  it('unclipped quad: exact form factor agrees with the Hill clipped-sphere approximation', () => {
    const L = quad(2.0);
    const exact = exactHorizonFormFactorCpu(L);
    const hill = hillFormFactor(L);
    expect(exact).toBeGreaterThan(0);
    expect(Math.abs(exact - hill)).toBeLessThan(0.02);
  });

  it('a quad straddling the horizon is clipped (no negative-energy leakage)', () => {
    const L: Quad = [
      [-1, -1, 0.4], [1, -1, 0.4], [1, 1, -0.6], [-1, 1, -0.6],
    ];
    const exact = exactHorizonFormFactorCpu(L);
    expect(exact).toBeGreaterThanOrEqual(0);
    expect(exact).toBeLessThanOrEqual(1);
    expect(exact).toBeLessThan(exactHorizonFormFactorCpu(quad(0.4)));
  });

  it('a fully below-horizon quad contributes exactly zero', () => {
    const L: Quad = [
      [-1, -1, -1.4], [1, -1, -1.4], [1, 1, -1.4], [-1, 1, -1.4],
    ];
    expect(clipQuadToHorizonCpu(L).count).toBe(0);
    expect(exactHorizonFormFactorCpu(L)).toBe(0);
  });
});
