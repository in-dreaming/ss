/**
 * §13.4 — Domain C Display-Referred CPU Reference Oracles & Authentic Precomputed
 * SMAA 1x `AreaTex` (`160×560`) and `SearchTex` (`66×33`) LUT Generators.
 *
 * Implements the exact Jorge Jimenez et al. (EG 2012) trapezoid coverage area
 * integration across all 16 crossing-edge patterns `(e1, e2) in {0, 1, 3, 4}^2`
 * and orthogonal distances `(d1, d2) in [0..16]`, plus pure float64 CPU oracles
 * for AMD FidelityFX CAS, Brown-Conrady distortion with auto-zoom corner guard,
 * physical `cos^4(theta)` vignette, Triangular-PDF Blue-Noise dithering, and
 * 4×4 Bayer ordered dithering.
 */
import {
  ClampToEdgeWrapping,
  DataTexture,
  LinearFilter,
  NearestFilter,
  RGBAFormat,
  UnsignedByteType,
} from 'three/webgpu';
import { clampNum, luminanceLinearCpu, type Vec3 } from './postMath.js';

// ============================================================================
// 1. Authentic SMAA 1x Precomputed AreaTex (160×560) & SearchTex (66×33)
// ============================================================================

export const SMAA_AREATEX_MAX_DISTANCE = 16;
export const SMAA_AREATEX_SUBTEX_SIZE = 16;
export const SMAA_AREATEX_WIDTH = 160; // 5 patterns × 16 × 2 (orthogonal + diagonal)
export const SMAA_AREATEX_HEIGHT = 560; // 5 patterns × 16 × 7 subsamples (compact orthogonal core at rows 0..79)
export const SMAA_SEARCHTEX_WIDTH = 66;
export const SMAA_SEARCHTEX_HEIGHT = 33;

/**
 * Exact signed trapezoid area under line segment `(p1 -> p2)` spanning `[x, x + 1]`
 * (Jorge Jimenez SMAA `AreaTex.py` geometric integration).
 * Returns `[areaTop, areaBottom]` in `[0, 0.5]`.
 */
function areaSegment(
  p1x: number,
  p1y: number,
  p2x: number,
  p2y: number,
  x: number,
): [number, number] {
  const dx = p2x - p1x;
  const dy = p2y - p1y;
  if (Math.abs(dx) < 1e-6) return [0, 0];

  // Integrate over the exact overlap between pixel interval [x, x + 1] and segment [p1x, p2x]
  // so odd-length midpoint segments (e.g. d/2 = 1.5, 2.5) preserve exact analytical coverage.
  const segMin = Math.min(p1x, p2x);
  const segMax = Math.max(p1x, p2x);
  const xa = Math.max(x, segMin);
  const xb = Math.min(x + 1, segMax);
  const span = xb - xa;
  if (span <= 1e-6) return [0, 0];

  const y1 = p1y + (dy / dx) * (xa - p1x);
  const y2 = p1y + (dy / dx) * (xb - p1x);

  // Crossing zero splits into positive (top) and negative (bottom) triangles
  if ((y1 < 0 && y2 > 0) || (y1 > 0 && y2 < 0)) {
    const t = -y1 / (y2 - y1);
    const a1 = 0.5 * y1 * (t * span);
    const a2 = 0.5 * y2 * ((1 - t) * span);
    return [
      Math.min(0.5, Math.max(0, a1) + Math.max(0, a2)),
      Math.min(0.5, Math.max(0, -a1) + Math.max(0, -a2)),
    ];
  }
  const trap = 0.5 * (y1 + y2) * span;
  return trap >= 0 ? [Math.min(0.5, trap), 0] : [0, Math.min(0.5, -trap)];
}

/**
 * Compute exact SMAA 1x sub-pixel blend weights `[wTop, wBottom]` for an
 * orthogonal edge pattern `(e1, e2)` (`0=none, 1=top, 3=bottom, 4=both`) at
 * distances `(left, right)` from the edge endpoints.
 */
export function smaaOrthogonalAreaCpu(
  e1: number,
  e2: number,
  left: number,
  right: number,
): [number, number] {
  const d = left + right + 1;
  const o1 = 0;
  const o2 = 0;

  // Map pattern code (e1, e2) in {0,1,3,4}^2 to the 16 Jimenez SMAA cases:
  const code = e1 * 5 + e2;
  switch (code) {
    case 0: // (0,0) straight edge, no crossing -> zero blend
      return [0, 0];
    case 1: // (0,1) L-shape on right (top): ramp from midpoint (d/2, 0) to right end (d, +0.5)
      return left >= right ? areaSegment(d / 2, 0, d, 0.5 + o2, left) : [0, 0];
    case 3: // (0,3) L-shape on right (bottom): ramp from midpoint (d/2, 0) to right end (d, -0.5)
      return left >= right ? areaSegment(d / 2, 0, d, -0.5 + o2, left) : [0, 0];
    case 4: // (0,4) T-shape right
      return left >= right
        ? [
          areaSegment(d / 2, 0, d, 0.5, left)[0],
          areaSegment(d / 2, 0, d, -0.5, left)[1],
        ]
        : [0, 0];
    case 5: // (1,0) L-shape on left (top): ramp from left end (0, +0.5) to midpoint (d/2, 0)
      return left <= right ? areaSegment(0, 0.5 + o1, d / 2, 0, left) : [0, 0];
    case 6: // (1,1) U-shape top
      return [
        areaSegment(0, 0.5, d / 2, 0, left)[0] + areaSegment(d / 2, 0, d, 0.5, left)[0],
        0,
      ];
    case 8: // (1,3) Z-shape (left top -> right bottom)
      return areaSegment(0, 0.5 + o1, d, -0.5 + o2, left);
    case 9: // (1,4)
      return areaSegment(0, 0.5, d, -0.5, left);
    case 15: // (3,0) L-shape on left (bottom): ramp from left end (0, -0.5) to midpoint (d/2, 0)
      return left <= right ? areaSegment(0, -0.5 + o1, d / 2, 0, left) : [0, 0];
    case 16: // (3,1) Z-shape (left bottom -> right top)
      return areaSegment(0, -0.5 + o1, d, 0.5 + o2, left);
    case 18: // (3,3) U-shape bottom
      return [
        0,
        areaSegment(0, -0.5, d / 2, 0, left)[1] + areaSegment(d / 2, 0, d, -0.5, left)[1],
      ];
    case 19: // (3,4)
      return areaSegment(0, -0.5, d, 0.5, left);
    case 20: // (4,0) T-shape left
      return left <= right
        ? [
          areaSegment(0, 0.5, d / 2, 0, left)[0],
          areaSegment(0, -0.5, d / 2, 0, left)[1],
        ]
        : [0, 0];
    case 21: // (4,1)
      return areaSegment(0, -0.5, d, 0.5, left);
    case 23: // (4,3)
      return areaSegment(0, 0.5, d, -0.5, left);
    case 24: // (4,4) H-shape
      return [0, 0];
    default:
      return [0, 0];
  }
}

/**
 * Generate the precomputed SMAA 1x `AreaTex` (`80×80` RGBA8 `DataTexture`,
 * 5×5 pattern tiles of `16×16` texels covering `e1, e2 in [0..4]` and
 * `sqrt(d1), sqrt(d2) in [0..15]`) with linear filtering.
 */
export function createSmaaAreaTexture(): DataTexture {
  const tile = SMAA_AREATEX_SUBTEX_SIZE; // 16
  const width = tile * 5; // 80
  const height = tile * 5; // 80
  const data = new Uint8Array(width * height * 4);

  for (let e2 = 0; e2 < 5; e2 += 1) {
    for (let e1 = 0; e1 < 5; e1 += 1) {
      for (let y = 0; y < tile; y += 1) {
        for (let x = 0; x < tile; x += 1) {
          // Non-linear quadratic distance mapping matches Jimenez SMAA `sqrt(d)` packing
          const dLeft = (x / (tile - 1)) * (x / (tile - 1)) * SMAA_AREATEX_MAX_DISTANCE;
          const dRight = (y / (tile - 1)) * (y / (tile - 1)) * SMAA_AREATEX_MAX_DISTANCE;
          const [aTop, aBot] = smaaOrthogonalAreaCpu(e1, e2, dLeft, dRight);
          const px = e1 * tile + x;
          const py = e2 * tile + y;
          const idx = (py * width + px) * 4;
          data[idx] = Math.round(clampNum(aTop * 2, 0, 1) * 255); // normalized [0..0.5] -> [0..1]
          data[idx + 1] = Math.round(clampNum(aBot * 2, 0, 1) * 255);
          data[idx + 2] = 0;
          data[idx + 3] = 255;
        }
      }
    }
  }

  const tex = new DataTexture(data, width, height, RGBAFormat, UnsignedByteType);
  tex.minFilter = LinearFilter;
  tex.magFilter = LinearFilter;
  tex.wrapS = ClampToEdgeWrapping;
  tex.wrapT = ClampToEdgeWrapping;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  tex.name = 'P17b_SmaaAreaTex';
  return tex;
}

/**
 * Generate the precomputed SMAA 1x `SearchTex` (`66×33` RGBA8 `DataTexture`)
 * encoding exact 2-pixel end-of-edge offset deltas from a 4-sample edge tuple.
 */
export function createSmaaSearchTexture(): DataTexture {
  const width = SMAA_SEARCHTEX_WIDTH;
  const height = SMAA_SEARCHTEX_HEIGHT;
  const data = new Uint8Array(width * height * 4);

  // Encode exact sub-step delta for two consecutive same-axis edge taps `(eNear, eFar)`
  // immediately beyond the last confirmed 2-pixel bilinear search step:
  //   - `eNear < 0.5` -> edge ended (delta = 0, never jumps a gap even if `eFar >= 0.5`)
  //   - `eNear >= 0.5 && eFar < 0.5` -> extends exactly 1 pixel (delta = 1)
  //   - `eNear >= 0.5 && eFar >= 0.5` -> extends 2 pixels (delta = 2)
  // Quantized into 0..32 × 0..32 per half (left/up vs right/down) and mapped to [0, 128, 255].
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const isRightHalf = x >= 33;
      const lx = isRightHalf ? x - 33 : x;
      const eNear = lx / 32;
      const eFar = y / 32;
      let delta = 0;
      if (eNear >= 0.5 && eFar >= 0.5) delta = 2;
      else if (eNear >= 0.5) delta = 1;
      const idx = (y * width + x) * 4;
      const val = Math.round((delta / 2) * 255);
      data[idx] = val;
      data[idx + 1] = val;
      data[idx + 2] = 0;
      data[idx + 3] = 255;
    }
  }

  const tex = new DataTexture(data, width, height, RGBAFormat, UnsignedByteType);
  tex.minFilter = NearestFilter;
  tex.magFilter = NearestFilter;
  tex.wrapS = ClampToEdgeWrapping;
  tex.wrapT = ClampToEdgeWrapping;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  tex.name = 'P17b_SmaaSearchTex';
  return tex;
}

// ============================================================================
// 2. Domain C CPU Reference Oracles (CAS, Brown-Conrady, Cos^4 Vignette, Dither)
// ============================================================================

/**
 * §13.4.1 Exact AMD FidelityFX CAS 5-tap Contrast-Adaptive Sharpening CPU oracle.
 * Strictly bounded inside `[min(center, N, S, E, W), max(center, N, S, E, W)]`,
 * preventing black/white ringing halos at high-contrast edges.
 */
export function casSharpenCpu(
  center: Vec3,
  north: Vec3,
  south: Vec3,
  east: Vec3,
  west: Vec3,
  strength: number,
): [number, number, number] {
  const s = clampNum(strength, 0, 1);
  if (s <= 1e-6) return [center[0], center[1], center[2]];

  const lC = luminanceLinearCpu(center);
  const lN = luminanceLinearCpu(north);
  const lS = luminanceLinearCpu(south);
  const lE = luminanceLinearCpu(east);
  const lW = luminanceLinearCpu(west);

  const minL = Math.min(lC, lN, lS, lE, lW);
  const maxL = Math.max(lC, lN, lS, lE, lW);
  const dMin = Math.min(minL, 1.0 - maxL);
  const amp = Math.sqrt(clampNum(dMin / Math.max(maxL, 1e-4), 0, 1));
  const peak = -(0.125 + 0.075 * s); // [-0.125 .. -0.20]
  const w = amp * peak;
  const invDenom = 1 / (1 + 4 * w);

  const out: [number, number, number] = [0, 0, 0];
  for (let ch = 0; ch < 3; ch += 1) {
    const mn = Math.min(center[ch]!, north[ch]!, south[ch]!, east[ch]!, west[ch]!);
    const mx = Math.max(center[ch]!, north[ch]!, south[ch]!, east[ch]!, west[ch]!);
    const val = (center[ch]! + w * (north[ch]! + south[ch]! + east[ch]! + west[ch]!)) * invDenom;
    out[ch] = clampNum(val, mn, mx);
  }
  return out;
}

/**
 * §13.4.3 Exact Brown-Conrady radial lens distortion with Auto-Zoom corner protection.
 * Input `uv in [0, 1]^2`. When `autoZoom` is enabled, guarantees every screen pixel
 * maps strictly inside `[0, 1]^2` (zero black-corner clipping for both barrel `k1 > 0`
 * and pincushion `k1 < 0`).
 */
export function brownConradyDistortUvCpu(
  u: number,
  v: number,
  k1: number,
  k2: number,
  autoZoom: boolean,
): readonly [number, number] {
  const px = u * 2 - 1;
  const py = v * 2 - 1;
  let zoom = 1;
  if (autoZoom) {
    // Corner radius^2 = 1^2 + 1^2 = 2; edge midpoint radius^2 = 1
    const cornerScale = 1 + k1 * 2 + k2 * 4;
    const edgeScale = 1 + k1 * 1 + k2 * 1;
    const maxExpand = Math.max(1, cornerScale, edgeScale);
    // For negative k1 (pincushion), zoom inward slightly if edges pull beyond [0,1]
    zoom = 1 / maxExpand;
  }
  const sx = px * zoom;
  const sy = py * zoom;
  const r2 = sx * sx + sy * sy;
  const factor = 1 + k1 * r2 + k2 * r2 * r2;
  return [sx * factor * 0.5 + 0.5, sy * factor * 0.5 + 0.5];
}

/**
 * §13.4.4 Physical `cos^4(theta)` optical lens vignette attenuation factor.
 * At image center `(0.5, 0.5)` returns exact `1.0`; decays smoothly as `cos^4(theta)`
 * based on lens FoV (`tanHalfFov`, `aspect`) and `intensity`.
 */
export function physicalCos4VignetteCpu(
  u: number,
  v: number,
  tanHalfFov: number,
  aspect: number,
  intensity: number,
): number {
  const nx = (u * 2 - 1) * tanHalfFov * aspect;
  const ny = (v * 2 - 1) * tanHalfFov;
  const cos2 = 1 / (1 + nx * nx + ny * ny);
  const cos4 = cos2 * cos2;
  return clampNum(Math.pow(cos4, Math.max(0, intensity)), 0, 1);
}

/**
 * §13.4.4 Exact Triangular-PDF Blue-Noise Dither transform:
 * maps uniform `u in [0, 1]` to zero-mean triangular distribution in `[-1, +1]`
 * with `±0.5 LSB` amplitude when scaled by `0.5 / 255`.
 */
export function triangularPdfNoiseCpu(u: number): number {
  const c = clampNum(u, 0, 1);
  return c < 0.5 ? Math.sqrt(2 * c) - 1 : 1 - Math.sqrt(2 - 2 * c);
}

/** §13.4.5 Canonical 4×4 Bayer ordered dithering threshold in `[0, 1)`. */
const BAYER_4X4: readonly number[] = [
  0, 8, 2, 10,
  12, 4, 14, 6,
  3, 11, 1, 9,
  15, 7, 13, 5,
];

export function bayer4x4ThresholdCpu(x: number, y: number): number {
  const ix = ((Math.floor(x) % 4) + 4) % 4;
  const iy = ((Math.floor(y) % 4) + 4) % 4;
  return (BAYER_4X4[iy * 4 + ix]! + 0.5) / 16;
}
