/**
 * §2.4 — Intel XeGTAO independent control baseline (CPU truth / GPU contract).
 *
 * Four steps: weighted 5-level depth prefilter -> multi-slice horizon search
 * with the GTAO analytic inner integral + bent normal -> edge-preserving
 * spatial denoise -> P04a resolve. This module owns the scalars the GPU TSL
 * kernel mirrors; `xegtaoDepthPyramid.ts` owns the mip chain.
 *
 * NOTE: XeGTAO's depth mip is a WEIGHTED AVERAGE, not the Conservative Min/Max
 * Hi-Z used by SSR (`docs/补充.md` §2). The two chains are deliberately separate.
 */
import type { Vec3 } from './sh2.js';

export const XEGTAO_MIP_LEVELS = 5;
export const XEGTAO_SLICES = 3;
export const XEGTAO_STEPS = 8;
export const XEGTAO_RADIUS_METRES = 1.2;
export const XEGTAO_THICKNESS = 0.35;

const clamp01 = (x: number): number => Math.min(1, Math.max(0, x));

/** XeGTAO depth prefilter: depth-similarity weighted 2x2 reduction. */
export function depthPrefilterWeight(depth: number, centerDepth: number, radius: number): number {
  const r = Math.max(1e-4, radius);
  return clamp01(1 - Math.abs(depth - centerDepth) / r) ** 2;
}

export interface DepthMipSample {
  readonly depth: number;
  readonly geom: number;
  readonly weight: number;
}

/** Weighted average that never invents a surface between foreground/background. */
export function weightedDepthMip(samples: readonly DepthMipSample[], centerDepth: number, radius: number): number {
  let sum = 0;
  let wsum = 0;
  for (const s of samples) {
    if (s.geom <= 0.5) continue;
    const w = s.weight * depthPrefilterWeight(s.depth, centerDepth, radius);
    sum += s.depth * w;
    wsum += w;
  }
  return wsum > 0 ? sum / wsum : centerDepth;
}

/**
 * Jimenez 2016 analytic inner integral for one side of a horizon slice.
 * `h` = horizon angle in radians, `gamma` = angle between the surface normal
 * and the slice plane. h=0 -> 0 (fully occluded), h=pi/2 -> full arc.
 */
export function gtaoArcIntegral(h: number, gamma: number): number {
  const hh = Math.min(Math.PI / 2, Math.max(-Math.PI / 2, h));
  return 0.25 * (-Math.cos(2 * hh - gamma) + Math.cos(gamma) + 2 * hh * Math.sin(gamma));
}

/** Normalised visibility of a two-sided horizon pair, in [0, 1]. */
export function gtaoInnerIntegral(h1: number, h2: number, gamma: number): number {
  const full = gtaoArcIntegral(Math.PI / 2, gamma) * 2;
  if (Math.abs(full) < 1e-8) return 0;
  return clamp01((gtaoArcIntegral(h1, gamma) + gtaoArcIntegral(h2, gamma)) / full);
}

/** Power-conserving thickness falloff for distant occluders. */
export function gtaoThicknessFalloff(distance: number, radius: number, thickness: number): number {
  return clamp01(1 - (distance / Math.max(1e-4, radius)) * (1 - clamp01(thickness)));
}

export function gtaoVisibility(sliceVisibilities: readonly number[]): number {
  if (sliceVisibilities.length === 0) return 1;
  let sum = 0;
  for (const v of sliceVisibilities) sum += clamp01(v);
  return clamp01(sum / sliceVisibilities.length);
}

export interface SliceVisibility {
  readonly dir: readonly [number, number];
  readonly visibility: number;
}

/** Direction cone / bent normal from the per-slice visibility distribution. */
export function bentNormalFromSlices(slices: readonly SliceVisibility[]): Vec3 {
  let x = 0;
  let y = 0;
  let wsum = 0;
  for (const s of slices) {
    const w = clamp01(s.visibility);
    x += s.dir[0] * w;
    y += s.dir[1] * w;
    wsum += w;
  }
  if (wsum <= 1e-6) return [0, 0, 1];
  const bx = x / wsum;
  const by = y / wsum;
  const bz = Math.sqrt(Math.max(0.04, 1 - bx * bx - by * by));
  const len = Math.hypot(bx, by, bz) || 1;
  return [bx / len, by / len, bz / len];
}

/** Bilateral denoise weight; a depth edge or a normal flip kills the tap. */
export function denoiseWeight(depthDelta: number, normalDelta: number, sigmaDepth = 0.08): number {
  const depth = Math.exp(-Math.abs(depthDelta) / Math.max(1e-4, sigmaDepth));
  const normal = clamp01(1 - normalDelta) ** 4;
  return depth * normal;
}

/** Exact odd-dimension-safe mip ladder, mirroring the SSR Hi-Z helper. */
export function computeXeGtaoMipDimensions(
  baseWidth: number,
  baseHeight: number,
  levels = XEGTAO_MIP_LEVELS,
): Array<{ readonly level: number; readonly width: number; readonly height: number }> {
  const dims: Array<{ level: number; width: number; height: number }> = [];
  let w = baseWidth;
  let h = baseHeight;
  for (let level = 0; level < levels; level += 1) {
    w = Math.max(1, Math.ceil(w / 2));
    h = Math.max(1, Math.ceil(h / 2));
    dims.push({ level, width: w, height: h });
  }
  return dims;
}
