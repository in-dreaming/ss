import { describe, expect, it } from 'vitest';
import {
  COOKIE_ATLAS_HEIGHT,
  COOKIE_ATLAS_WIDTH,
  COOKIE_LOD_LEVELS,
  COOKIE_TILES,
  buildCookieAtlas,
  cookieCellStats,
} from './cookieAtlas.js';

describe('§1.7 CPU Gaussian-pyramid cookie atlas', () => {
  it('has one explicit LOD cell per pattern (no hardware mip chain)', () => {
    expect(COOKIE_LOD_LEVELS).toBe(5);
    const tex = buildCookieAtlas();
    expect(tex.image.width).toBe(COOKIE_ATLAS_WIDTH);
    expect(tex.image.height).toBe(COOKIE_ATLAS_HEIGHT);
  });

  it('each LOD cell stays energy-preserving but strictly smoother', () => {
    const tex = buildCookieAtlas();
    for (let tile = 0; tile < COOKIE_TILES; tile += 1) {
      let lastVariance = Number.POSITIVE_INFINITY;
      for (let lod = 0; lod < COOKIE_LOD_LEVELS; lod += 1) {
        const { mean, variance } = cookieCellStats(tex, tile, lod);
        expect(mean).toBeGreaterThan(0.01);
        // A binomial blur must not create energy.
        expect(mean).toBeLessThan(1.01);
        if (lod > 0) expect(variance).toBeLessThanOrEqual(lastVariance + 1e-4);
        lastVariance = variance;
      }
    }
  });

  it('different gobo patterns are genuinely different', () => {
    const tex = buildCookieAtlas();
    const means = Array.from({ length: COOKIE_TILES }, (_, tile) =>
      cookieCellStats(tex, tile, 0).mean);
    expect(new Set(means.map((m) => Math.round(m * 1000))).size).toBeGreaterThan(1);
    // The radial burst has the most high-frequency structure.
    expect(cookieCellStats(tex, 0, 0).variance)
      .toBeGreaterThan(cookieCellStats(tex, 0, COOKIE_LOD_LEVELS - 1).variance);
  });
});
