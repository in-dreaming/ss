import { describe, expect, it } from 'vitest';
import {
  AreaLightPrefilter,
  SCREEN_LOD_RESOLUTIONS,
  SCREEN_SOURCE_SIZE,
  prefilterSampleCpu,
  srgbToLinearChannel,
  type ScreenTexel,
} from './areaLightPrefilter.js';
import { makeRenderTarget, type ThreePlatformContext } from '../../platform/three/createPlatform.js';

const solidWhite = (): ScreenTexel => ({ r: 1, g: 1, b: 1, a: 1 });
const split = (u: number, _v: number): ScreenTexel => {
  // A bilinear texture sample exactly ON the split returns the 50/50 blend.
  if (Math.abs(u - 0.5) < 1e-9) return { r: 0.5, g: 0, b: 0.5, a: 1 };
  return u < 0.5 ? { r: 1, g: 0, b: 0, a: 1 } : { r: 0, g: 0, b: 1, a: 1 };
};
const stripes = (u: number, _v: number): ScreenTexel => {
  const v = Math.floor(u * 16) % 2 === 0 ? 1 : 0;
  return { r: v, g: v, b: v, a: 1 };
};

describe('§1.9 P04d dynamic-screen GPU pyramid (CPU oracle)', () => {
  it('LOD resolutions form a 4x chain whose last level is the whole-screen mean', () => {
    expect(SCREEN_LOD_RESOLUTIONS).toEqual([64, 16, 4, 1]);
    expect(SCREEN_LOD_RESOLUTIONS[3]).toBe(1);
  });

  it('LOD3 is spatially uniform, so P11a can read one texel as the mean radiance', () => {
    const samples = [[0.1, 0.1], [0.5, 0.5], [0.9, 0.85], [0.03, 0.97]]
      .map(([u, v]) => prefilterSampleCpu(split, 3, u!, v!));
    for (const s of samples) {
      expect(s.r).toBeCloseTo(samples[0]!.r, 12);
      expect(s.b).toBeCloseTo(samples[0]!.b, 12);
      expect(s.a).toBeCloseTo(samples[0]!.a, 12);
    }
    // A left-red / right-blue screen averages to magenta-ish, not to either side.
    expect(samples[0]!.r).toBeGreaterThan(0.35);
    expect(samples[0]!.b).toBeGreaterThan(0.35);
    expect(Math.abs(samples[0]!.r - samples[0]!.b)).toBeLessThan(0.12);
  });

  it('diffuse LOD3 is the spatial MEAN (uv-independent) while LOD0 keeps perspective detail', () => {
    // §1.9 ltcTexturedQuad.ts samples the diffuse term at the LOD3 CELL CENTRE,
    // never at the tri_ray perspective UV. Switching left-red/right-blue to its
    // mirror therefore CANNOT change the diffuse / froxel radiation mean — the
    // GPU harness uses exactly this invariant to prove the floor colour split
    // comes from the perspective specular UV and not from a change in energy.
    const reversed = (u: number, v: number): ScreenTexel => split(1 - u, v);
    const mean = (src: typeof split): ScreenTexel =>
      prefilterSampleCpu(src, SCREEN_LOD_RESOLUTIONS.length - 1, 0.5, 0.5);
    const a = mean(split);
    const b = mean(reversed);
    expect(a.r).toBeCloseTo(b.r, 12);
    expect(a.g).toBeCloseTo(b.g, 12);
    expect(a.b).toBeCloseTo(b.b, 12);
    expect(a.a).toBeCloseTo(b.a, 12);
    // The same two screens are clearly different at LOD0, which is what the
    // specular tri_ray reflection resolves.
    const sharpA = prefilterSampleCpu(split, 0, 0.25, 0.5);
    const sharpB = prefilterSampleCpu(reversed, 0, 0.25, 0.5);
    expect(Math.abs(sharpA.r - sharpB.r)).toBeGreaterThan(0.5);
    expect(Math.abs(sharpA.b - sharpB.b)).toBeGreaterThan(0.5);
  });

  it('the 12.5% inset border fades out instead of a hard step or a streak', () => {
    const at = (u: number): number => prefilterSampleCpu(solidWhite, 1, u, 0.5).a;
    const centre = at(0.5);
    expect(centre).toBeGreaterThan(0.9);
    // Inside the padded region premultiplied alpha is 1; crossing the inset
    // edge it decays over several Gaussian taps. The dynamic-screen shader
    // relies on THIS premultiplied-alpha pyramid (no second analytic border,
    // which would double-gate grazing reflections); only the legacy 8-bit
    // static cookie atlas applies an extra smoothstep falloff.
    const insideEdge = at(0.16);
    const crossing = at(0.10);
    const outside = at(0.02);
    expect(insideEdge).toBeGreaterThan(0.85);
    expect(crossing).toBeLessThan(insideEdge);
    expect(crossing).toBeLessThan(0.25);
    expect(outside).toBeLessThan(crossing);
    expect(outside).toBeLessThan(0.1);
    // No ClampToEdge streak: the very outside is dark, not full white.
    expect(prefilterSampleCpu(solidWhite, 1, 0.0, 0.5).r).toBeLessThan(0.1);
  });

  it('higher LODs remove high-frequency energy without brightening (energy bound)', () => {
    const variance = (lod: number): number => {
      const values: number[] = [];
      for (let i = 0; i < 32; i += 1) {
        const u = 0.125 + (0.75 * i) / 31;
        values.push(prefilterSampleCpu(stripes, lod, u, 0.5).r);
      }
      const mean = values.reduce((s, v) => s + v, 0) / values.length;
      return values.reduce((s, v) => s + (v - mean) ** 2, 0) / values.length;
    };
    expect(variance(3)).toBeLessThan(variance(0) * 0.25);
    for (let lod = 0; lod < 4; lod += 1) {
      for (let i = 0; i < 16; i += 1) {
        const s = prefilterSampleCpu(stripes, lod, 0.125 + (0.75 * i) / 15, 0.5);
        expect(s.r).toBeLessThanOrEqual(1.000001);
        expect(s.r).toBeGreaterThanOrEqual(0);
      }
    }
  });
});

describe('§1.9 dynamic screen source API', () => {
  // The constructor only allocates three.js CPU-side objects and TSL nodes;
  // no WebGPU device is needed for these source-side assertions.
  const platform = {
    renderer: { setRenderTarget() {} },
    quad: { material: null, render() {} },
  } as unknown as ThreePlatformContext;
  const prefilter = new AreaLightPrefilter(platform);

  it('setSolid / setSplit produce the expected CPU mean radiance', () => {
    prefilter.setSolid(0, [1, 0, 0]);
    expect(prefilter.cpuMean(0)).toEqual([1, 0, 0]);
    prefilter.setSplit(1, [1, 0, 0], [0, 0, 1]);
    expect(prefilter.cpuMean(1)[0]).toBeCloseTo(0.5, 6);
    expect(prefilter.cpuMean(1)[2]).toBeCloseTo(0.5, 6);
  });

  it('each content change bumps the revision and requests exactly one dispatch', () => {
    const before = prefilter.state();
    prefilter.setSolid(2, [0, 1, 1]);
    const after = prefilter.state();
    expect(after.revision).toBe(before.revision + 1);
    expect(after.dirty).toBe(true);
    expect(after.dispatchCount).toBe(before.dispatchCount);
  });

  it('disabling the prefilter freezes the atlas (no new GPU dispatch on updates)', () => {
    // Force the "already built" state by running the executor once with the
    // stub renderer, then disable and prove content updates no longer dirty it.
    prefilter.run();
    const built = prefilter.state();
    expect(built.dispatchCount).toBe(1);
    expect(built.dirty).toBe(false);
    prefilter.setPrefilterEnabled(false);
    prefilter.setSolid(3, [0, 1, 0]);
    expect(prefilter.state().dirty).toBe(false);
    prefilter.setPrefilterEnabled(true);
    prefilter.setSolid(3, [1, 0, 1]);
    expect(prefilter.state().dirty).toBe(true);
  });

  it('a malformed frame is rejected instead of silently corrupting the atlas', () => {
    expect(() => prefilter.setFrame(0, new Uint8Array(4))).toThrow();
    expect(SCREEN_SOURCE_SIZE * SCREEN_SOURCE_SIZE * 4).toBe(16384);
  });

  it('decodes IEC 61966-2-1 sRGB frames into HalfFloat linear without 8-bit shadow crush', () => {
    expect(srgbToLinearChannel(0)).toBe(0);
    expect(srgbToLinearChannel(1)).toBeCloseTo(1, 12);
    // Piecewise continuity at the 0.04045 knee.
    expect(srgbToLinearChannel(0.04044)).toBeCloseTo(srgbToLinearChannel(0.04046), 5);

    const midGreyFrame = new Uint8Array(SCREEN_SOURCE_SIZE * SCREEN_SOURCE_SIZE * 4);
    const darkToeFrame = new Uint8Array(SCREEN_SOURCE_SIZE * SCREEN_SOURCE_SIZE * 4);
    for (let p = 0; p < midGreyFrame.length; p += 4) {
      midGreyFrame[p] = 128; midGreyFrame[p + 1] = 128; midGreyFrame[p + 2] = 128; midGreyFrame[p + 3] = 255;
      darkToeFrame[p] = 1; darkToeFrame[p + 1] = 1; darkToeFrame[p + 2] = 1; darkToeFrame[p + 3] = 255;
    }
    prefilter.setFrame(0, midGreyFrame, { colorSpace: 'srgb' });
    // sRGB 128/255 (~0.502) must decode to ~0.21586 scene-linear, NOT ~0.502.
    expect(prefilter.cpuMean(0)[0]).toBeCloseTo(srgbToLinearChannel(128 / 255), 6);
    expect(prefilter.cpuMean(0)[0]).toBeLessThan(0.23);

    // 1/255 sRGB is ~0.0003035 linear — an 8-bit linear buffer would round it to 0,
    // whereas the HalfFloat source preserves it cleanly.
    prefilter.setFrame(0, darkToeFrame, { colorSpace: 'srgb' });
    expect(prefilter.cpuMean(0)[0]).toBeCloseTo((1 / 255) / 12.92, 7);
    expect(prefilter.cpuMean(0)[0]).toBeGreaterThan(0.00025);
  });

  it('supports zero-copy GPU RenderTarget / Texture bindings and rejects self-loops', () => {
    const externalRt = makeRenderTarget(32, 32, { hdr: true });
    prefilter.bindRenderTarget(1, externalRt, { auto: true });
    expect(prefilter.state().gpuBound).toEqual([false, true, false, false]);
    expect(prefilter.state().dirty).toBe(true);

    // First run consumes dirty; with auto=true the next run re-dirties automatically.
    prefilter.run();
    const firstCount = prefilter.state().dispatchCount;
    prefilter.run();
    expect(prefilter.state().dispatchCount).toBe(firstCount + 1);

    // Self-binding P04d's own targets must throw to prevent a WebGPU read/write hazard.
    expect(() => prefilter.bindRenderTarget(1, prefilter.atlasTarget)).toThrow(/internal target/);
    expect(() => prefilter.bindRenderTarget(1, prefilter.horizontalTarget)).toThrow(/internal target/);

    // unbindSource clears the GPU slot cleanly.
    prefilter.unbindSource(1);
    expect(prefilter.state().gpuBound[1]).toBe(false);
    externalRt.dispose();
  });

  it('dispose() releases every GPU resource without throwing', () => {
    expect(() => prefilter.dispose()).not.toThrow();
  });
});
