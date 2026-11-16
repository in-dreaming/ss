import { describe, expect, it } from 'vitest';
import { CLUSTER_SLICES, CLUSTER_TILE_PX, clusterTileSteps } from './lightClusters.js';

describe('M1 §1.2 clustered grid resize (Medium 10)', () => {
  it('starts at one tile per CLUSTER_TILE_PX block', () => {
    const tilesX = Math.ceil(960 / CLUSTER_TILE_PX);
    const tilesY = Math.ceil(540 / CLUSTER_TILE_PX);
    expect(clusterTileSteps(960, 540, tilesX, tilesY)).toEqual([32, 32]);
    expect(CLUSTER_SLICES).toBe(16);
  });

  it('is REVERSIBLE: shrink then restore returns the exact original layout', () => {
    const tilesX = Math.ceil(960 / CLUSTER_TILE_PX);
    const tilesY = Math.ceil(540 / CLUSTER_TILE_PX);
    const before = clusterTileSteps(960, 540, tilesX, tilesY);
    const shrunk = clusterTileSteps(640, 360, tilesX, tilesY);
    expect(shrunk[0]).toBeLessThan(before[0]);
    expect(clusterTileSteps(960, 540, tilesX, tilesY)).toEqual(before);
  });

  it('growing beyond startup resolution stretches tiles instead of clamping', () => {
    const tilesX = Math.ceil(960 / CLUSTER_TILE_PX);
    const tilesY = Math.ceil(540 / CLUSTER_TILE_PX);
    const sizes: readonly (readonly [number, number])[] = [
      [1280, 720], [1920, 1080], [3840, 2160],
    ];
    for (const [w, h] of sizes) {
      const [sx, sy] = clusterTileSteps(w, h, tilesX, tilesY);
      // The fixed grid must still cover every pixel: no right/bottom dead zone.
      expect(tilesX * sx).toBeGreaterThanOrEqual(w);
      expect(tilesY * sy).toBeGreaterThanOrEqual(h);
    }
  });

  it('never produces a zero-sized tile on degenerate canvases', () => {
    expect(clusterTileSteps(1, 1, 30, 17)).toEqual([1, 1]);
    expect(clusterTileSteps(0, 0, 30, 17)).toEqual([1, 1]);
  });
});
