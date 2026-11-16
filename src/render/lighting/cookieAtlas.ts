import {
  ClampToEdgeWrapping,
  DataTexture,
  LinearFilter,
  NoColorSpace,
  RGBAFormat,
  UnsignedByteType,
} from 'three/webgpu';
import { COOKIE_MAX_LOD } from './lightTypes.js';

/**
 * §1.7 Projector / Cookie / Gobo + textured-area-light atlas.
 *
 * Instead of relying on a hardware mip chain (which would bleed neighbouring
 * tiles at coarse levels, and requires a 2d_array for per-cookie selection),
 * we bake a CPU Gaussian pyramid into an explicit LOD-cell atlas:
 *
 *   x axis: COOKIE_TILES pattern tiles  (128 px each)
 *   y axis: COOKIE_LOD_LEVELS prefiltered cells (128 px each)
 *
 * The shader selects a cell with `(tile + u)/TILES, (lod + v)/LODS` and an
 * explicit `textureLevel(..., 0)`. This is a real, per-cookie prefiltered LOD
 * chain (no cross-tile bleeding), deterministic across devices, and works on
 * standard WebGPU without non-uniform `textureSample`.
 *
 * Patterns (zero external assets):
 *   0 radial gobo burst        1 four-blade barn door
 *   2 window blinds / grid     3 soft textured softbox gradient
 */
export const COOKIE_TILE_SIZE = 128;
export const COOKIE_TILES = 4;
export const COOKIE_LOD_LEVELS = COOKIE_MAX_LOD + 1;
export const COOKIE_ATLAS_WIDTH = COOKIE_TILE_SIZE * COOKIE_TILES;
export const COOKIE_ATLAS_HEIGHT = COOKIE_TILE_SIZE * COOKIE_LOD_LEVELS;

const TAU = Math.PI * 2;
const clamp01 = (x: number): number => Math.min(1, Math.max(0, x));
const smooth = (a: number, b: number, x: number): number => {
  const t = clamp01((x - a) / Math.max(1e-6, b - a));
  return t * t * (3 - 2 * t);
};

function pattern(tile: number, u: number, v: number): number {
  const x = u * 2 - 1;
  const y = v * 2 - 1;
  const r = Math.hypot(x, y);
  const angle = Math.atan2(y, x);
  switch (tile) {
    case 0: {
      // Radial gobo: 8 spokes + concentric rings.
      const spokes = 0.5 + 0.5 * Math.cos(angle * 8);
      const rings = 0.5 + 0.5 * Math.cos(r * 18);
      return clamp01((0.25 + 0.55 * spokes * rings) * (1 - smooth(0.72, 1.02, r)));
    }
    case 1: {
      // Four-blade barn door: a soft square window with a diagonal cut.
      const box = (1 - smooth(0.58, 0.72, Math.abs(x))) * (1 - smooth(0.58, 0.72, Math.abs(y)));
      const blade = 1 - 0.45 * smooth(0.25, 0.85, Math.abs(x + y) * 0.7);
      return clamp01(box * blade);
    }
    case 2: {
      // Window blinds: horizontal slats + a bright centre band.
      const slats = 0.55 + 0.45 * Math.cos(y * 7 * Math.PI);
      const frame = (1 - smooth(0.8, 0.95, Math.abs(x))) * (1 - smooth(0.8, 0.95, Math.abs(y)));
      const centre = 0.35 + 0.65 * (1 - smooth(0.0, 0.55, Math.abs(x)));
      return clamp01(frame * slats * centre);
    }
    default: {
      // Softbox: a smooth elliptical emitter with a faint fabric texture.
      const falloff = 1 - smooth(0.55, 1.0, r * 0.92);
      const fabric = 0.94 + 0.06 * Math.cos(u * TAU * 12) * Math.cos(v * TAU * 12);
      return clamp01(falloff * fabric);
    }
  }
}

/** Separable 5-tap binomial blur + 2x downsample on a square float grid. */
function downsample(src: Float32Array, size: number): Float32Array {
  const half = size / 2;
  const out = new Float32Array(half * half);
  const weights = [1, 4, 6, 4, 1];
  const at = (x: number, y: number): number =>
    src[Math.min(size - 1, Math.max(0, y)) * size + Math.min(size - 1, Math.max(0, x))] ?? 0;
  for (let y = 0; y < half; y += 1) {
    for (let x = 0; x < half; x += 1) {
      let sum = 0;
      for (let j = -2; j <= 2; j += 1) {
        for (let i = -2; i <= 2; i += 1) {
          sum += weights[i + 2]! * weights[j + 2]! * at(x * 2 + i, y * 2 + j);
        }
      }
      out[y * half + x] = sum / 256;
    }
  }
  return out;
}

/** Nearest-neighbour upsample of a blurred small grid back to the cell size. */
function expand(src: Float32Array, small: number, target: number, out: Float32Array): void {
  for (let y = 0; y < target; y += 1) {
    const sy = Math.min(small - 1, Math.floor((y / target) * small));
    for (let x = 0; x < target; x += 1) {
      const sx = Math.min(small - 1, Math.floor((x / target) * small));
      out[y * target + x] = src[sy * small + sx] ?? 0;
    }
  }
}

function gaussianPyramid(tile: number): Float32Array[] {
  const size = COOKIE_TILE_SIZE;
  const level0 = new Float32Array(size * size);
  for (let y = 0; y < size; y += 1) {
    for (let x = 0; x < size; x += 1) {
      level0[y * size + x] = pattern(tile, (x + 0.5) / size, (y + 0.5) / size);
    }
  }
  const levels: Float32Array[] = [level0];
  let current = level0;
  let currentSize = size;
  for (let lod = 1; lod < COOKIE_LOD_LEVELS; lod += 1) {
    const small = downsample(current, currentSize);
    // Store each LOD in the SAME 128x128 cell footprint so the shader only
    // needs one affine UV transform; the prefilter is baked in the pixel data.
    const expanded = new Float32Array(size * size);
    expand(small, currentSize / 2, size, expanded);
    levels.push(expanded);
    current = expanded;
    currentSize = size;
  }
  return levels;
}

export function buildCookieAtlas(): DataTexture {
  const data = new Uint8Array(COOKIE_ATLAS_WIDTH * COOKIE_ATLAS_HEIGHT * 4);
  for (let tile = 0; tile < COOKIE_TILES; tile += 1) {
    const levels = gaussianPyramid(tile);
    for (let lod = 0; lod < COOKIE_LOD_LEVELS; lod += 1) {
      const grid = levels[lod]!;
      for (let y = 0; y < COOKIE_TILE_SIZE; y += 1) {
        for (let x = 0; x < COOKIE_TILE_SIZE; x += 1) {
          const px = tile * COOKIE_TILE_SIZE + x;
          const py = lod * COOKIE_TILE_SIZE + y;
          const o = (py * COOKIE_ATLAS_WIDTH + px) * 4;
          const v = Math.round(clamp01(grid[y * COOKIE_TILE_SIZE + x] ?? 0) * 255);
          data[o] = v;
          data[o + 1] = v;
          data[o + 2] = v;
          data[o + 3] = 255;
        }
      }
    }
  }
  const tex = new DataTexture(
    data, COOKIE_ATLAS_WIDTH, COOKIE_ATLAS_HEIGHT, RGBAFormat, UnsignedByteType,
  );
  tex.magFilter = LinearFilter;
  tex.minFilter = LinearFilter;
  tex.wrapS = ClampToEdgeWrapping;
  tex.wrapT = ClampToEdgeWrapping;
  tex.colorSpace = NoColorSpace;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  tex.name = 'cookie-prefiltered-atlas';
  return tex;
}

/**
 * CPU-side mean of one LOD cell. Public so unit tests can prove the pyramid is
 * energy-preserving (blur must not brighten) and monotone (higher LOD has less
 * high-frequency variance).
 */
export function cookieCellStats(tex: DataTexture, tile: number, lod: number): {
  readonly mean: number;
  readonly variance: number;
} {
  const image = tex.image as unknown as { data: Uint8Array } | undefined;
  const data = image?.data;
  if (!data) return { mean: 0, variance: 0 };
  let sum = 0;
  let sumSq = 0;
  let n = 0;
  for (let y = 0; y < COOKIE_TILE_SIZE; y += 1) {
    for (let x = 0; x < COOKIE_TILE_SIZE; x += 1) {
      const px = tile * COOKIE_TILE_SIZE + x;
      const py = lod * COOKIE_TILE_SIZE + y;
      const v = data[(py * COOKIE_ATLAS_WIDTH + px) * 4]! / 255;
      sum += v;
      sumSq += v * v;
      n += 1;
    }
  }
  const mean = sum / Math.max(1, n);
  return { mean, variance: Math.max(0, sumSq / Math.max(1, n) - mean * mean) };
}
