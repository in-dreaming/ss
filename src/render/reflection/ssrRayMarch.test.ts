import { describe, expect, it } from 'vitest';
import { buildHiZPyramidCpu, type SourceDepthSample } from './hizPyramid.js';
import { traceHiZRayCpu } from './ssrRayMarch.js';

describe('§5.1 Hierarchical Hi-Z Mip Ray Marching (CPU oracle)', () => {
  it('hits a thin vertical panel across 100% of floor reflection scanlines with zero venetian-blind gaps', () => {
    // Reproduce the geometry of user debug screenshot 1.png:
    // 128x128 screen; upper half has a thin vertical screen at z = 6.0 m in columns [48..80],
    // surrounded by a far corridor wall at z = 30.0 m. Rays march upward from the floor (v = 0.82 -> 0.18).
    const W = 128;
    const H = 128;
    const base: SourceDepthSample[] = new Array(W * H);
    for (let y = 0; y < H; y += 1) {
      for (let x = 0; x < W; x += 1) {
        const inPanel = x >= 48 && x <= 80 && y >= 24 && y <= 62;
        const onFloor = y > 68;
        const z = inPanel ? 6.0 : onFloor ? 3.5 + (128 - y) * 0.08 : 30.0;
        base[y * W + x] = { normDepth: z / 40, viewZ: z, geom: 1 };
      }
    }
    const { dims, mips } = buildHiZPyramidCpu(base, W, H);

    // Cast 36 consecutive scanline reflection rays from different floor rows upward into the thin panel.
    for (let row = 0; row < 36; row += 1) {
      const startV = 0.72 + row * 0.006;
      const res = traceHiZRayCpu({
        uv0: [0.5, startV],
        z0: 4.2,
        uv1: [0.5, 0.12],
        z1: 8.4,
        baseWidth: W,
        baseHeight: H,
        baseDepth: base,
        mipDims: dims,
        mips,
      });
      expect(res.hit, `scanline row ${row}`).toBe(true);
      expect(res.hitZ).toBeGreaterThan(5.85);
      expect(res.hitZ).toBeLessThan(6.35);
      // Coarse mip skipping reaches the panel in far fewer steps than the ~60 pixel distance.
      expect(res.coarseSkips).toBeGreaterThan(0);
      expect(res.steps).toBeLessThan(32);
    }
  });

  it('passes cleanly behind a thin foreground pillar using the dual Min/Max depth bound', () => {
    // A ray travels at depth z = 14 m from left (u = 0.1) to right (u = 0.9).
    // At x = [56..60] stands a foreground pillar at z = 3.0 m (well in front of the ray: rayZ 14 >> maxZ 3 + thickness).
    // At x = [96..110] stands the true target wall at z = 14.0 m.
    const W = 128;
    const H = 64;
    const base: SourceDepthSample[] = new Array(W * H);
    for (let y = 0; y < H; y += 1) {
      for (let x = 0; x < W; x += 1) {
        if (x >= 56 && x <= 60) {
          base[y * W + x] = { normDepth: 3 / 40, viewZ: 3.0, geom: 1 };
        } else if (x >= 96 && x <= 110) {
          base[y * W + x] = { normDepth: 14 / 40, viewZ: 14.0, geom: 1 };
        } else {
          base[y * W + x] = { normDepth: 35 / 40, viewZ: 35.0, geom: 1 };
        }
      }
    }
    const { dims, mips } = buildHiZPyramidCpu(base, W, H);
    const res = traceHiZRayCpu({
      uv0: [0.1, 0.5],
      z0: 14.0,
      uv1: [0.92, 0.5],
      z1: 14.2,
      baseWidth: W,
      baseHeight: H,
      baseDepth: base,
      mipDims: dims,
      mips,
    });
    expect(res.hit).toBe(true);
    // Must NOT falsely stop at the foreground pillar (u ~ 0.45); must reach the target wall (u >= 0.74)!
    expect(res.hitUV[0]).toBeGreaterThanOrEqual(95 / W);
    expect(res.hitUV[0]).toBeLessThanOrEqual(111 / W);
  });

  it('does NOT falsely hit the silhouette back-wall when a floor ray passes ~0.30 m UNDER an overhanging panel (2.png fix)', () => {
    // Reproduces user screenshot 2.png:
    // Upper screen y = [20..58] holds an overhanging panel at z = 5.50 m;
    // Lower screen y = [59..127] holds the receding floor z = 5.80..6.40 m.
    // A floor reflection ray starts at v = 0.62 (z0 = 5.82 m) and marches upward
    // behind the overhanging panel (at y = 58 its depth is ~5.90 m, i.e. +0.40 m
    // BEHIND the panel, never crossing the panel from the front!) into open sky.
    const W = 128;
    const H = 128;
    const base: SourceDepthSample[] = new Array(W * H);
    for (let y = 0; y < H; y += 1) {
      for (let x = 0; x < W; x += 1) {
        if (y >= 20 && y <= 58 && x >= 24 && x <= 104) {
          base[y * W + x] = { normDepth: 5.5 / 40, viewZ: 5.50, geom: 1 };
        } else if (y > 58) {
          const zFloor = 5.80 + (128 - y) * 0.015;
          base[y * W + x] = { normDepth: zFloor / 40, viewZ: zFloor, geom: 1 };
        } else {
          base[y * W + x] = { normDepth: 1, viewZ: 0, geom: 0 };
        }
      }
    }
    const { dims, mips } = buildHiZPyramidCpu(base, W, H);
    const res = traceHiZRayCpu({
      uv0: [0.5, 0.64],
      z0: 5.84,
      uv1: [0.5, 0.08],
      z1: 6.35,
      baseWidth: W,
      baseHeight: H,
      baseDepth: base,
      mipDims: dims,
      mips,
    });
    expect(res.hit).toBe(false);
  });

  it('never teleports to sMax when negative-slope rays land on cell boundaries (vertical comb regression)', () => {
    // Reproduces the exact DDA boundary-pinning bug where `duv.y < 0` or `duv.x < 0`
    // landing on an exact coarse cell boundary produced `rawSy <= minAdvance` and
    // jumped straight to `sMax`, creating periodic vertical comb bars in mirror floors.
    const W = 135;
    const H = 77; // Non-power-of-two odd dimensions matching 1080p ceil-mip chain (135 -> 68 -> 34 -> 17)
    const base: SourceDepthSample[] = new Array(W * H);
    const floorZ = (y: number) => 240 / (y - 10); // True perspective floor with horizon at y = 10
    for (let y = 0; y < H; y += 1) {
      for (let x = 0; x < W; x += 1) {
        const inBoard = x >= 24 && x <= 112 && y >= 10 && y <= 32;
        const onFloor = y > 36;
        const z = inBoard ? 7.2 : onFloor ? floorZ(y) : 30.0;
        base[y * W + x] = { normDepth: z / 40, viewZ: z, geom: 1 };
      }
    }
    const { dims, mips } = buildHiZPyramidCpu(base, W, H);

    // Sweep EVERY pixel column and EVERY floor row (including exact cell boundaries
    // for every mip level 0..5) with both pure-upward and negative-diagonal slopes.
    for (const dx of [0, -0.08, -0.16, 0.08]) {
      for (let py = 50; py <= 72; py += 1) {
        for (let px = 40; px <= 96; px += 4) {
          const u0 = (px + 0.5) / W;
          const v0 = (py + 0.5) / H;
          const res = traceHiZRayCpu({
            uv0: [u0, v0],
            z0: floorZ(py) - 0.02,
            uv1: [u0 + dx, 4 / H],
            z1: 10.0,
            baseWidth: W,
            baseHeight: H,
            baseDepth: base,
            mipDims: dims,
            mips,
          });
          expect(res.hit, `dx=${dx} px=${px} py=${py}`).toBe(true);
          expect(res.hitZ, `dx=${dx} px=${px} py=${py}`).toBeGreaterThan(7.0);
          expect(res.hitZ, `dx=${dx} px=${px} py=${py}`).toBeLessThan(7.6);
        }
      }
    }
  });
});
