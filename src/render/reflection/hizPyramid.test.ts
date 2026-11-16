import { describe, expect, it } from 'vitest';
import {
  HIZ_EMPTY_MIN_Z,
  HIZ_MIP_LEVELS,
  buildHiZPyramidCpu,
  computeHiZMipDimensions,
  type SourceDepthSample,
} from './hizPyramid.js';

describe('§5.1 ConservativeHiZ multi-level Min/Max pyramid', () => {
  it('maintains 2 * dst >= src across all 6 levels on odd and non-power-of-two resolutions', () => {
    const resolutions: readonly (readonly [number, number])[] = [
      [960, 540],
      [1440, 900],
      [2344, 1319],
      [135, 77],
      [3, 5],
    ];
    for (const [w, h] of resolutions) {
      const dims = computeHiZMipDimensions(w, h, HIZ_MIP_LEVELS);
      expect(dims).toHaveLength(HIZ_MIP_LEVELS);
      let prevW = w;
      let prevH = h;
      for (const d of dims) {
        expect(d.width * 2).toBeGreaterThanOrEqual(prevW);
        expect(d.height * 2).toBeGreaterThanOrEqual(prevH);
        expect(d.width).toBeGreaterThanOrEqual(1);
        expect(d.height).toBeGreaterThanOrEqual(1);
        prevW = d.width;
        prevH = d.height;
      }
    }
  });

  it('excludes empty sky from minZ while preserving a 1-px thin silhouette on the odd rightmost column', () => {
    // Odd 65x33 base grid: mostly sky (geom=0), a far wall at z=28m on the left,
    // and a single 1-px thin foreground rod at the very last odd coordinate (64, 32) at z=2.25m.
    const W = 65;
    const H = 33;
    const base: SourceDepthSample[] = Array.from({ length: W * H }, (_, idx) => {
      const x = idx % W;
      if (x < 16) return { normDepth: 28 / 60, viewZ: 28, geom: 1 };
      return { normDepth: 0, viewZ: 0, geom: 0 };
    });
    // Place 1-pixel thin rod on the odd right-bottom corner!
    base[(H - 1) * W + (W - 1)] = { normDepth: 2.25 / 60, viewZ: 2.25, geom: 1 };

    const { dims, mips } = buildHiZPyramidCpu(base, W, H);
    for (let level = 0; level < dims.length; level += 1) {
      const cells = mips[level]!;
      const geomCells = cells.filter((c) => c.hasGeometry > 0.5);
      const skyCells = cells.filter((c) => c.hasGeometry < 0.5);

      // The 1-px odd-corner rod MUST survive in every mip level (global minZ == 2.25, never dropped and never 0!).
      const globalMinZ = Math.min(...geomCells.map((c) => c.minZ));
      const globalMaxZ = Math.max(...geomCells.map((c) => c.maxZ));
      expect(globalMinZ, `level ${level} minZ`).toBeCloseTo(2.25, 6);
      expect(globalMaxZ, `level ${level} maxZ`).toBeCloseTo(28, 6);

      // Pure-sky cells carry the empty sentinel, never 0 minZ.
      for (const sky of skyCells) {
        expect(sky.minZ).toBe(HIZ_EMPTY_MIN_Z);
        expect(sky.maxZ).toBe(0);
      }
    }
  });

  it('produces monotonically widening [minZ, maxZ] intervals from fine to coarse mips', () => {
    const W = 64;
    const H = 64;
    const base: SourceDepthSample[] = Array.from({ length: W * H }, (_, idx) => {
      const x = idx % W;
      const y = Math.floor(idx / W);
      const z = 2.0 + x * 0.25 + y * 0.15;
      return { normDepth: z / 50, viewZ: z, geom: 1 };
    });

    const { mips } = buildHiZPyramidCpu(base, W, H);
    let prevMeanSpan = -1;
    for (let level = 0; level < mips.length; level += 1) {
      const cells = mips[level]!;
      const meanSpan = cells.reduce((s, c) => s + (c.maxZ - c.minZ), 0) / cells.length;
      expect(meanSpan).toBeGreaterThan(prevMeanSpan);
      prevMeanSpan = meanSpan;
    }
  });
});
