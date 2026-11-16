import { describe, expect, it } from 'vitest';
import {
  analyticDiskFormFactor,
  clippedSphereFormFactor,
  cosineWeightedMonteCarlo,
  solveCubicBlinn,
  type Vec3,
} from './ltcDiskMath.js';

const polynomial = (
  c: readonly [number, number, number, number],
  x: number,
): number => c[3] * x ** 3 + c[2] * x ** 2 + c[1] * x + c[0];

describe('§1.7 M4 analytic ltc_disk: Blinn cubic rooter', () => {
  it('returns three real roots that satisfy the characteristic polynomial', () => {
    const cases: ReadonlyArray<readonly [number, number, number, number]> = [
      [16, 8, -7, 1],          // r=0.5, h=1
      [1, -1, -1, 1],          // r=1, h=1
      [0.0625, -0.4375, 0.5, 1], // r=2, h=1
      [66.6389, 50.3124, -15.3265, 1], // r=0.7, h=2 (off-scale)
      [4, -2.32, -3, 1],       // off-axis disk
    ];
    for (const c of cases) {
      const roots = solveCubicBlinn(c[0], c[1], c[2], c[3]);
      expect(roots).toHaveLength(3);
      const scale = Math.max(1, Math.abs(c[0]) + Math.abs(c[1]) + Math.abs(c[2]));
      for (const root of roots) {
        expect(Number.isFinite(root)).toBe(true);
        // Coefficients above are written with limited precision, so scale the
        // residual by both the cubic term and the coefficient magnitude.
        expect(Math.abs(polynomial(c, root)))
          .toBeLessThan(1e-5 * Math.max(scale, Math.abs(root) ** 3));
      }
      // The reference solver deliberately places the SMALLEST root in slot 1.
      expect(roots[1]).toBeLessThan(roots[0]);
      expect(roots[1]).toBeLessThan(roots[2]);
    }
  });

  it('recovers the exact eigenvalues (-1, a, b) of a centred disk cone', () => {
    // For a centred disk of radius r at distance h, a = b = h^2/r^2.
    const r = 0.5;
    const h = 1;
    const a = (h * h) / (r * r);
    const roots = solveCubicBlinn(a * a, a * a - 2 * a, 1 - 2 * a, 1);
    const sorted = [...roots].sort((x, y) => x - y);
    expect(sorted[0]).toBeCloseTo(-1, 6);
    expect(sorted[1]).toBeCloseTo(a, 5);
    expect(sorted[2]).toBeCloseTo(a, 5);
  });
});

describe('§1.7 M4 analytic ltc_disk: cosine form factor vs. Monte Carlo', () => {
  /** Exact clipped result for a centred disk fully above the horizon. */
  const exactCentredDisk = (r: number, h: number): number => (r * r) / (r * r + h * h);

  it('matches the exact r^2/(r^2+h^2) law for centred circular disks', () => {
    for (const [r, h] of [[0.5, 1], [1, 1], [2, 1], [0.7, 2], [3, 4]] as const) {
      const form = analyticDiskFormFactor([0, 0, h], [r, 0, 0], [0, r, 0]);
      expect(form.valid).toBe(true);
      expect(form.formFactor).toBeCloseTo(exactCentredDisk(r, h), 5);
      expect(form.clippedFormFactor).toBeCloseTo(exactCentredDisk(r, h), 5);
      expect(form.averageDirection[2]).toBeCloseTo(1, 5);
    }
  });

  it('matches cosine-weighted solid-angle Monte Carlo for an ellipse and an off-axis disk', () => {
    const cases: ReadonlyArray<readonly [string, Vec3, Vec3, Vec3]> = [
      ['ellipse 2:1', [0, 0, 1], [1, 0, 0], [0, 0.5, 0]],
      ['off-axis x0=0.6', [0.6, 0, 1], [0.5, 0, 0], [0, 0.5, 0]],
      ['off-axis x0=1.2,y0=0.4', [1.2, 0.4, 1], [0.5, 0, 0], [0, 0.5, 0]],
      ['sheared / tilted', [0.2, 0.1, 1.4], [0.8, 0.2, 0.15], [0.1, 0.5, -0.1]],
      ['rotated ellipse', [0.3, -0.2, 1.2], [0.7, 0.35, 0], [-0.2, 0.4, 0.1]],
    ];
    for (const [name, centre, u, w] of cases) {
      const form = analyticDiskFormFactor(centre, u, w);
      const reference = cosineWeightedMonteCarlo(centre, u, w);
      expect(form.valid, name).toBe(true);
      expect(Number.isFinite(form.clippedFormFactor), name).toBe(true);
      // Hill's closed-form horizon clip is an approximation; 5% is the
      // documented error band for off-horizon ellipses.
      expect(Math.abs(form.clippedFormFactor / reference - 1), name).toBeLessThan(0.05);
      // Clipping must never ADD energy relative to the unclipped cone.
      expect(form.clippedFormFactor, name).toBeLessThanOrEqual(form.formFactor + 1e-9);
    }
  });

  it('degrades to exactly zero on collapsed axes and in-plane receivers (no NaN)', () => {
    const collapsed = analyticDiskFormFactor([0, 0, 1], [0, 0, 0], [0, 0.5, 0]);
    expect(collapsed.valid).toBe(false);
    expect(collapsed.formFactor).toBe(0);
    expect(collapsed.clippedFormFactor).toBe(0);

    const inPlane = analyticDiskFormFactor([1, 0, 0], [0.5, 0, 0], [0, 0.5, 0]);
    expect(inPlane.valid).toBe(false);
    expect(inPlane.clippedFormFactor).toBe(0);
    expect(inPlane.averageDirection.every(Number.isFinite)).toBe(true);
  });

  it('Hill clipping is the identity for a fully above-horizon cone and bounded otherwise', () => {
    expect(clippedSphereFormFactor(0.5, [0, 0, 1])).toBeCloseTo(0.5, 12);
    expect(clippedSphereFormFactor(0.5, [0.5, 0, Math.sqrt(0.75)])).toBeLessThan(0.5);
    expect(clippedSphereFormFactor(0.5, [0, 0, -1])).toBe(0);
  });

  it('documents why the analytic disk MUST be brighter than the 12-edge polygon', () => {
    // An inscribed regular 12-gon covers 3*r^2 of the pi*r^2 disk. The polygon
    // path therefore underestimates the emitter area by ~4.51%, so switching
    // to the analytic integral has a strictly positive signed GPU direction.
    const polygonArea = (12 / 2) * Math.sin((2 * Math.PI) / 12);
    const circleArea = Math.PI;
    expect(polygonArea).toBeCloseTo(3, 10);
    expect(circleArea / polygonArea - 1).toBeGreaterThan(0.04);
    expect(circleArea / polygonArea - 1).toBeLessThan(0.06);
  });
});
