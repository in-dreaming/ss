/**
 * §2.5 — Screen-space Radiance Cascades experimental backend.
 *
 * Three cascades of on-screen probes with increasing stride, angular
 * resolution and distance interval. Intervals are composed with ORDERED
 * transport semantics (not a plain colour sum):
 *
 *   L = near.L + near.T * far.L
 *   T = near.T * far.T
 *
 * Cross-probe interpolation is guarded by a depth / normal ownership test so
 * a probe belonging to a foreground silhouette is never blended into a
 * background pixel. This is a screen-depth interpolation rule, documented
 * separately from the original RC paper (which uses world-space probes).
 */
import type { Vec3 } from './sh2.js';

export interface CascadeLevel {
  readonly index: number;
  /** Probe spacing in full-resolution pixels. */
  readonly stride: number;
  /** Number of angular bins per probe. */
  readonly directions: number;
  /** Near / far interval bounds in metres. */
  readonly near: number;
  readonly far: number;
  /** Ray-march steps inside this interval. */
  readonly steps: number;
}

export const RC_CASCADES: readonly CascadeLevel[] = [
  { index: 0, stride: 8, directions: 16, near: 0.05, far: 1.5, steps: 4 },
  { index: 1, stride: 16, directions: 64, near: 1.5, far: 6.0, steps: 4 },
  { index: 2, stride: 32, directions: 256, near: 6.0, far: 24.0, steps: 4 },
] as const;

export interface IntervalSample {
  /** Radiance accumulated inside the interval (RGB, scene-linear). */
  readonly radiance: Vec3;
  /** Transmittance through the interval, in [0, 1]. */
  readonly transmittance: number;
  /** Ownership/confidence of this interval's probe, in [0, 1]. */
  readonly confidence: number;
}

const clamp01 = (x: number): number => Math.min(1, Math.max(0, x));
const scale3 = (c: Vec3, s: number): Vec3 => [c[0] * s, c[1] * s, c[2] * s];
const add3 = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];

/** Ordered interval merge. `near` MUST be the interval closer to the surface. */
export function intervalMerge(near: IntervalSample, far: IntervalSample): IntervalSample {
  const t = clamp01(near.transmittance) * clamp01(far.transmittance);
  const composed = clamp01(near.confidence) * clamp01(far.confidence);
  return {
    radiance: add3(near.radiance, scale3(far.radiance, clamp01(near.transmittance))),
    transmittance: t,
    confidence: composed,
  };
}

/** Fold all cascades from near to far. */
export function mergeCascadeIntervals(intervals: readonly IntervalSample[]): IntervalSample {
  if (intervals.length === 0) {
    return { radiance: [0, 0, 0], transmittance: 1, confidence: 0 };
  }
  let acc = intervals[0]!;
  for (let i = 1; i < intervals.length; i += 1) acc = intervalMerge(acc, intervals[i]!);
  return acc;
}

export interface ProbeGrid {
  readonly width: number;
  readonly height: number;
}

/** Fixed probe grid; a probe covers ceil(canvas / grid) source pixels. */
export function probeGrid(renderWidth: number, renderHeight: number, stride: number): ProbeGrid {
  const s = Math.max(1, stride);
  return { width: Math.max(1, Math.ceil(renderWidth / s)), height: Math.max(1, Math.ceil(renderHeight / s)) };
}

/** Atlas layout: one row-group per probe row, `directions` rows per group. */
export function cascadeAtlasSize(renderWidth: number, renderHeight: number, level: CascadeLevel): ProbeGrid {
  const grid = probeGrid(renderWidth, renderHeight, level.stride);
  return { width: grid.width, height: grid.height * level.directions };
}

export interface CascadeAtlasLayout {
  readonly atlasWidth: number;
  readonly atlasHeight: number;
  readonly probeWidth: number;
  readonly probeHeight: number;
  readonly tileCols: number;
  readonly tileRows: number;
  readonly directions: number;
  readonly stride: number;
}

/**
 * 2D-tiled atlas layout. Angular bins are laid out in a `tileCols x tileRows`
 * tile per probe, which keeps BOTH atlas dimensions bounded (a naive
 * `gridH * directions` layout exceeds WebGPU's maxTextureDimension2D for
 * cascade 2 on 1080p viewports).
 */
export function cascadeAtlasLayout(
  renderWidth: number,
  renderHeight: number,
  level: CascadeLevel,
  maxAtlasDimension = 2048,
): CascadeAtlasLayout {
  const tileCols = Math.max(1, Math.ceil(Math.sqrt(level.directions)));
  const tileRows = Math.max(1, Math.ceil(level.directions / tileCols));
  const wanted = probeGrid(renderWidth, renderHeight, level.stride);
  const capW = Math.max(1, Math.floor(maxAtlasDimension / tileCols));
  const capH = Math.max(1, Math.floor(maxAtlasDimension / tileRows));
  const probeWidth = Math.max(1, Math.min(wanted.width, capW));
  const probeHeight = Math.max(1, Math.min(wanted.height, capH));
  return {
    atlasWidth: probeWidth * tileCols,
    atlasHeight: probeHeight * tileRows,
    probeWidth,
    probeHeight,
    tileCols,
    tileRows,
    directions: level.directions,
    stride: level.stride,
  };
}

/** Inverse of `cascadeAtlasLayout`: atlas texel -> probe cell + angular bin. */
export function atlasTexelToTiledProbe(
  x: number,
  y: number,
  layout: CascadeAtlasLayout,
): { readonly probeX: number; readonly probeY: number; readonly bin: number; readonly valid: boolean } {
  const probeX = Math.floor(x / layout.tileCols);
  const probeY = Math.floor(y / layout.tileRows);
  const tx = ((x % layout.tileCols) + layout.tileCols) % layout.tileCols;
  const ty = ((y % layout.tileRows) + layout.tileRows) % layout.tileRows;
  const bin = ty * layout.tileCols + tx;
  return {
    probeX,
    probeY,
    bin,
    valid: bin < layout.directions
      && probeX < layout.probeWidth
      && probeY < layout.probeHeight,
  };
}

/** Map an atlas texel to (probeX, probeY, angularBin). */
export function atlasTexelToProbe(
  x: number,
  y: number,
  level: CascadeLevel,
): { readonly probeX: number; readonly probeY: number; readonly bin: number } {
  return {
    probeX: x,
    probeY: Math.floor(y / level.directions),
    bin: ((y % level.directions) + level.directions) % level.directions,
  };
}

/** Common (view-space tangent) direction basis; never a per-probe local frame. */
export function directionFromBin(
  bin: number,
  directions: number,
  rotation = 0,
): readonly [number, number] {
  const a = (2 * Math.PI * bin) / Math.max(1, directions) + rotation;
  return [Math.cos(a), Math.sin(a)];
}

/** Distance interval of a cascade; cascades tile [near, far] without overlap. */
export function cascadeInterval(level: CascadeLevel, cascadeIndex: number): readonly [number, number] {
  const offset = cascadeIndex * (level.far - level.near) * 0.02;
  return [level.near + offset, level.far + offset];
}

/**
 * Cross-probe ownership: rejects probes whose depth is on the other side of a
 * silhouette or whose normal faces away. `weight` is applied BEFORE the
 * ordered merge, so a rejected probe cannot leak radiance through T.
 */
export function ownershipWeight(
  surfaceDepth: number,
  probeDepth: number,
  surfaceNormal: Vec3,
  probeNormal: Vec3,
  radius: number,
): number {
  if (surfaceDepth <= 0 || probeDepth <= 0) return 0;
  const rel = Math.abs(surfaceDepth - probeDepth) / Math.max(1e-4, Math.max(surfaceDepth, probeDepth));
  const depth = clamp01(1 - rel / Math.max(1e-3, radius));
  const nd = surfaceNormal[0] * probeNormal[0]
    + surfaceNormal[1] * probeNormal[1]
    + surfaceNormal[2] * probeNormal[2];
  return depth * clamp01(nd + 0.25);
}

/** LOD bias applied to a coarse cascade to suppress angular aliasing. */
export function cascadeLodBias(cascadeIndex: number): number {
  return Math.min(4, cascadeIndex * 1.25);
}

export interface BilinearFixCornerCpu {
  /** Bilinear × ownership weight of this corner probe. */
  readonly weight: number;
  /** Connecting interval traced specifically from shading point -> this corner probe. */
  readonly connecting: IntervalSample;
  /** Coarse cascade radiance/transmittance stored at this corner probe. */
  readonly coarse: IntervalSample;
}

/**
 * §11.4 — Radiance Cascades Bilinear Fix (CPU Oracle):
 * merges each corner's connecting interval with its coarse cascade interval
 * BEFORE bilinearly averaging the 4 corners, completely preventing thin-wall
 * light leaking when a wall separates the shading point from a bright corner.
 */
export function bilinearFixMergeCpu(corners: readonly BilinearFixCornerCpu[]): IntervalSample {
  let sumR = 0;
  let sumG = 0;
  let sumB = 0;
  let sumT = 0;
  let sumW = 0;
  for (const c of corners) {
    const w = Math.max(0, c.weight);
    if (w <= 0) continue;
    const merged = intervalMerge(c.connecting, c.coarse);
    sumR += merged.radiance[0] * w;
    sumG += merged.radiance[1] * w;
    sumB += merged.radiance[2] * w;
    sumT += merged.transmittance * w;
    sumW += w;
  }
  if (sumW <= 1e-6) {
    return { radiance: [0, 0, 0], transmittance: 1, confidence: 0 };
  }
  return {
    radiance: [sumR / sumW, sumG / sumW, sumB / sumW],
    transmittance: clamp01(sumT / sumW),
    confidence: clamp01(sumW),
  };
}

/**
 * Legacy pre-11.4 merge (single near interval merged against pre-averaged coarse
 * corners), kept as CPU Oracle A/B control to prove thin-wall leak suppression.
 */
export function naiveBilinearMergeCpu(
  singleNear: IntervalSample,
  corners: ReadonlyArray<{ readonly weight: number; readonly coarse: IntervalSample }>,
): IntervalSample {
  let sumR = 0;
  let sumG = 0;
  let sumB = 0;
  let sumT = 0;
  let sumW = 0;
  for (const c of corners) {
    const w = Math.max(0, c.weight);
    if (w <= 0) continue;
    sumR += c.coarse.radiance[0] * w;
    sumG += c.coarse.radiance[1] * w;
    sumB += c.coarse.radiance[2] * w;
    sumT += c.coarse.transmittance * w;
    sumW += w;
  }
  const avgCoarse: IntervalSample = sumW > 1e-6
    ? {
        radiance: [sumR / sumW, sumG / sumW, sumB / sumW],
        transmittance: clamp01(sumT / sumW),
        confidence: clamp01(sumW),
      }
    : { radiance: [0, 0, 0], transmittance: 1, confidence: 0 };
  return intervalMerge(singleNear, avgCoarse);
}

/**
 * §11.4 — Camera-motion sub-probe phase anchor update (`[-0.5, 0.5)` cell units).
 * `cameraMotionUv` is the exact screen-UV displacement `(dU, dV)` of world points
 * across frames (e.g., moving camera right shifts scene left => `dU < 0`).
 * Adding `+cameraMotionUv * probeGrid` moves `probeUV = (i + 0.5 + phase) / N`
 * WITH the projected world geometry so screen-space probes stay world-locked.
 */
export function advanceProbeAnchorPhaseCpu(
  prevPhase: readonly [number, number],
  cameraMotionUv: readonly [number, number],
  probeGridWidth: number,
  probeGridHeight: number,
  reset: boolean,
): readonly [number, number] {
  if (reset) return [0, 0];
  const wrapHalf = (v: number): number => {
    const m = ((v + 0.5) % 1 + 1) % 1;
    return m - 0.5;
  };
  const nextX = wrapHalf(prevPhase[0] + cameraMotionUv[0] * Math.max(1, probeGridWidth));
  const nextY = wrapHalf(prevPhase[1] + cameraMotionUv[1] * Math.max(1, probeGridHeight));
  return [nextX, nextY];
}

/**
 * §11.4 — 4-tap median-closest probe depth selector: rejects sky outliers and
 * single-pixel thin silhouettes when a probe slides sub-pixel across an edge.
 */
export function selectStableProbeDepthCpu(
  samples: readonly (readonly [number, number])[], // [viewZ, geomMask]
): number {
  const valid: number[] = [];
  for (const [z, g] of samples) {
    if (g > 0.5 && z > 0) valid.push(z);
  }
  if (valid.length === 0) return 0;
  valid.sort((a, b) => a - b);
  return valid[Math.floor(valid.length / 2)]!;
}
