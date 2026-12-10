/**
 * §11.2 — Bend Studio Wave-Based Screen-Space Shadows (`P04m_BendSSS`).
 *
 * Authentic WebGPU Compute implementation inspired by Bend Studio's
 * "Screen-Space Shadows" (Days Gone / SIGGRAPH 2023):
 *  1. Projects the primary directional light vector into screen space (handling
 *     finite front-of-camera epipoles, behind-camera anti-epipoles, and parallel
 *     lights at infinity seamlessly) and partitions the viewport into 1–4 wave-
 *     aligned X-major / Y-major scanline quadrants with guaranteed 100% pixel
 *     coverage (spacing <= 1.0 px everywhere, zero cracks).
 *  2. Dispatches a SINGLE 3D WebGPU Compute kernel `[maxWaves, maxLines, numQuads]`
 *     with `@workgroup_size(64, 1, 1)` where each 64-thread workgroup owns a
 *     contiguous 64-pixel segment along ONE 1D light scanline.
 *  3. Each thread cooperatively caches just TWO `1x sceneDepth` + caster-mask
 *     samples into 128-entry Workgroup Shared Memory (`workgroupArray`), executes
 *     an unconditional `workgroupBarrier()`, and marches `BEND_SAMPLE_COUNT = 60`
 *     steps exclusively in L1 shared memory using exact 3D projective ray-depth
 *     evaluation (`maxRange = 8.0 m`, 13× farther than legacy `0.6 m` contact shadows).
 *  4. Writes `(visibility, occluderDistNorm, edgeFade, active)` to a 2D
 *     `RGBA16F` `StorageTexture` (consuming ZERO fragment storage-buffer slots
 *     in `P05a_DirectDiffuse`) with smooth screen-edge fade and penumbra-aware
 *     PCSS blending.
 */
import {
  ClampToEdgeWrapping,
  HalfFloatType,
  LinearFilter,
  NoColorSpace,
  RGBAFormat,
  Vector2,
  Vector3,
  type WebGPURenderer,
} from 'three/webgpu';
import {
  Fn,
  If,
  Loop,
  StorageBufferAttribute,
  StorageTexture,
  abs,
  asComputeRenderer,
  clamp,
  disposeStorageAttributes,
  dot,
  float,
  floor,
  localId,
  max,
  min,
  mix,
  normalize,
  select,
  step,
  storage,
  storageTexture,
  textureLevel,
  uint,
  uniform,
  uvec2,
  vec2,
  vec3,
  vec4,
  workgroupArray,
  workgroupBarrier,
  workgroupId,
  type TslNode,
  type TslStorageAttribute,
  type TslUniform,
} from '../../platform/three/tsl.js';
import type { LocalSignal } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';

export const BEND_SSS_SIGNAL: LocalSignal = 'shadow:BendSSS';

export const BEND_WAVE_SIZE = 64;
export const BEND_SAMPLE_COUNT = 60;
export const BEND_SHARED_LEN = BEND_WAVE_SIZE * 2; // 128 >= 64 + 60
export const BEND_MAX_QUADRANTS = 4;
export const BEND_DEFAULT_MAX_RANGE_METERS = 8.0;

export interface BendSssQuadrantDispatch {
  readonly xMin: number;
  readonly yMin: number;
  readonly xMax: number;
  readonly yMax: number;
  readonly majorAxisIsY: 0 | 1;
  readonly stepSign: -1 | 1;
  readonly startMajor: number;
  readonly farEdgeCoord: number;
  readonly anchorStart: number;
  readonly epipoleX: number;
  readonly epipoleY: number;
  readonly isParallel: 0 | 1;
  readonly parallelSlope: number;
  readonly wavesPerLine: number;
  readonly numLines: number;
}

export interface BendSssDispatchPlan {
  readonly quadrants: readonly BendSssQuadrantDispatch[];
  readonly maxWavesPerLine: number;
  readonly maxLines: number;
  readonly epipolePx: readonly [number, number];
  readonly isParallel: boolean;
  readonly towardEpipole: -1 | 1;
}

export interface BendSssStats {
  readonly enabled: boolean;
  readonly width: number;
  readonly height: number;
  readonly activeQuadrants: number;
  readonly dispatchWorkgroups: readonly [number, number, number];
  readonly totalWaves: number;
  readonly maxRangeMeters: number;
  readonly sampleCountPerPixel: number;
  readonly sharedMemoryEntries: number;
}

/**
 * Pure CPU planner building 1–4 Bend wave-aligned scanline quadrants covering
 * 100% of `[0..W-1] × [0..H-1]` with scanline spacing `<= 1.0 px` everywhere.
 *
 * `lightDirView` is a unit vector pointing FROM surface TOWARD the directional sun
 * in right-handed view space (`-Z` forward, `+Y` up, `+X` right).
 */
export function buildBendSssDispatchPlanCpu(
  width: number,
  height: number,
  lightDirView: readonly [number, number, number],
  tanHalfFov: number,
  aspect: number,
): BendSssDispatchPlan {
  const W = Math.max(1, Math.floor(width));
  const H = Math.max(1, Math.floor(height));
  const len = Math.hypot(lightDirView[0], lightDirView[1], lightDirView[2]) || 1;
  const lx = lightDirView[0] / len;
  const ly = lightDirView[1] / len;
  const lz = lightDirView[2] / len;

  const scaleX = Math.max(tanHalfFov * aspect, 1e-4);
  const scaleY = Math.max(tanHalfFov, 1e-4);

  // Screen-space tangent direction of `+L` at screen center (WebGPU top-left origin: +Y -> -py).
  const dirPxX = (lx / scaleX) * (W * 0.5);
  const dirPxY = (-ly / scaleY) * (H * 0.5);

  const absLz = Math.abs(lz);
  let isParallel = absLz < 1e-4;
  let epipoleX = W * 0.5;
  let epipoleY = H * 0.5;
  const towardEpipole: -1 | 1 = lz <= 0 ? 1 : -1;

  if (!isParallel) {
    // Project homogeneous directional point `(lx, ly, lz, 0)` where clipW = -lz.
    const ndcX = lx / (-lz * scaleX);
    const ndcY = ly / (-lz * scaleY);
    epipoleX = (ndcX * 0.5 + 0.5) * W;
    epipoleY = (0.5 - ndcY * 0.5) * H;
    // Snap epipoles within 1e-5 px of viewport borders to exact border integer so
    // `farDist === 0` hands the border cleanly to the orthogonal wedge with zero gap,
    // while any `farDist > 1e-5` stays well-conditioned for division in `denomX/denomY`.
    if (Math.abs(epipoleX) < 1e-5) epipoleX = 0;
    else if (Math.abs(epipoleX - (W - 1)) < 1e-5) epipoleX = W - 1;
    if (Math.abs(epipoleY) < 1e-5) epipoleY = 0;
    else if (Math.abs(epipoleY - (H - 1)) < 1e-5) epipoleY = H - 1;
    // When the epipole lies very far off-screen (> 8× viewport), switch to exact
    // parallel scanlines to keep floating-point line coordinates rock-solid.
    if (Math.abs(epipoleX - W * 0.5) > W * 8 || Math.abs(epipoleY - H * 0.5) > H * 8) {
      isParallel = true;
    }
  }

  const quadrants: BendSssQuadrantDispatch[] = [];

  if (isParallel) {
    const absX = Math.abs(dirPxX);
    const absY = Math.abs(dirPxY);
    if (absX >= absY) {
      const stepSign: -1 | 1 = dirPxX >= 0 ? 1 : -1;
      const slope = absX > 1e-6 ? dirPxY / absX : 0;
      const startMajor = stepSign > 0 ? 0 : W - 1;
      // Cover every line that intersects `[0..W-1] × [0..H-1]`:
      // `py(step) = anchor + slope * step` for `step in [0..W-1]`.
      const yAnchorMin = Math.floor(Math.min(0, -(W - 1) * slope)) - 1;
      const yAnchorMax = Math.ceil(Math.max(H - 1, H - 1 - (W - 1) * slope)) + 1;
      const numLines = Math.max(1, yAnchorMax - yAnchorMin + 1);
      const wavesPerLine = Math.max(1, Math.ceil(W / BEND_WAVE_SIZE));
      quadrants.push({
        xMin: 0,
        yMin: 0,
        xMax: W - 1,
        yMax: H - 1,
        majorAxisIsY: 0,
        stepSign,
        startMajor,
        farEdgeCoord: startMajor,
        anchorStart: yAnchorMin,
        epipoleX: 0,
        epipoleY: 0,
        isParallel: 1,
        parallelSlope: slope,
        wavesPerLine,
        numLines,
      });
    } else {
      const stepSign: -1 | 1 = dirPxY >= 0 ? 1 : -1;
      const slope = absY > 1e-6 ? dirPxX / absY : 0;
      const startMajor = stepSign > 0 ? 0 : H - 1;
      const xAnchorMin = Math.floor(Math.min(0, -(H - 1) * slope)) - 1;
      const xAnchorMax = Math.ceil(Math.max(W - 1, W - 1 - (H - 1) * slope)) + 1;
      const numLines = Math.max(1, xAnchorMax - xAnchorMin + 1);
      const wavesPerLine = Math.max(1, Math.ceil(H / BEND_WAVE_SIZE));
      quadrants.push({
        xMin: 0,
        yMin: 0,
        xMax: W - 1,
        yMax: H - 1,
        majorAxisIsY: 1,
        stepSign,
        startMajor,
        farEdgeCoord: startMajor,
        anchorStart: xAnchorMin,
        epipoleX: 0,
        epipoleY: 0,
        isParallel: 1,
        parallelSlope: slope,
        wavesPerLine,
        numLines,
      });
    }
  } else {
    // Helper to add an X-major radial quadrant `[xMin..xMax] × [0..H-1]` anchored at `xFar`.
    const addXQuadrant = (xMin: number, xMax: number, xFar: number, stepSign: -1 | 1): void => {
      if (xMin > xMax) return;
      const farDist = Math.abs(xFar - epipoleX);
      if (farDist < 1e-6) return;
      // Project the X-major wedge (`|y - ey| <= |x - ex| + 1`) inside `[xMin..xMax] × [0..H-1]`
      // onto `x = xFar`: every valid line has `|yAnchor - ey| <= farDist + 2`.
      // Tighten further when `xNear` is well away from `epipoleX`.
      const nearDist = Math.min(Math.abs(xMin - epipoleX), Math.abs(xMax - epipoleX));
      let anchorLo = epipoleY - farDist - 2;
      let anchorHi = epipoleY + farDist + 2;
      if (nearDist > 1.0) {
        const ratio = farDist / nearDist;
        const c0 = epipoleY + (0 - epipoleY) * ratio;
        const c1 = epipoleY + (H - 1 - epipoleY) * ratio;
        const c2 = 0;
        const c3 = H - 1;
        anchorLo = Math.max(anchorLo, Math.min(c0, c1, c2, c3) - 2);
        anchorHi = Math.min(anchorHi, Math.max(c0, c1, c2, c3) + 2);
      }
      const aMin = Math.floor(anchorLo);
      const aMax = Math.ceil(anchorHi);
      if (aMin > aMax) return;
      const span = xMax - xMin + 1;
      const startMajor = stepSign > 0 ? xMin : xMax;
      quadrants.push({
        xMin,
        yMin: 0,
        xMax,
        yMax: H - 1,
        majorAxisIsY: 0,
        stepSign,
        startMajor,
        farEdgeCoord: xFar,
        anchorStart: aMin,
        epipoleX,
        epipoleY,
        isParallel: 0,
        parallelSlope: 0,
        wavesPerLine: Math.max(1, Math.ceil(span / BEND_WAVE_SIZE)),
        numLines: Math.max(1, aMax - aMin + 1),
      });
    };

    const addYQuadrant = (yMin: number, yMax: number, yFar: number, stepSign: -1 | 1): void => {
      if (yMin > yMax) return;
      const farDist = Math.abs(yFar - epipoleY);
      if (farDist < 1e-6) return;
      const nearDist = Math.min(Math.abs(yMin - epipoleY), Math.abs(yMax - epipoleY));
      let anchorLo = epipoleX - farDist - 2;
      let anchorHi = epipoleX + farDist + 2;
      if (nearDist > 1.0) {
        const ratio = farDist / nearDist;
        const c0 = epipoleX + (0 - epipoleX) * ratio;
        const c1 = epipoleX + (W - 1 - epipoleX) * ratio;
        const c2 = 0;
        const c3 = W - 1;
        anchorLo = Math.max(anchorLo, Math.min(c0, c1, c2, c3) - 2);
        anchorHi = Math.min(anchorHi, Math.max(c0, c1, c2, c3) + 2);
      }
      const aMin = Math.floor(anchorLo);
      const aMax = Math.ceil(anchorHi);
      if (aMin > aMax) return;
      const span = yMax - yMin + 1;
      const startMajor = stepSign > 0 ? yMin : yMax;
      quadrants.push({
        xMin: 0,
        yMin,
        xMax: W - 1,
        yMax,
        majorAxisIsY: 1,
        stepSign,
        startMajor,
        farEdgeCoord: yFar,
        anchorStart: aMin,
        epipoleX,
        epipoleY,
        isParallel: 0,
        parallelSlope: 0,
        wavesPerLine: Math.max(1, Math.ceil(span / BEND_WAVE_SIZE)),
        numLines: Math.max(1, aMax - aMin + 1),
      });
    };

    // Q0: Left of epipole (X-major, x <= floor(epipoleX))
    const leftXMax = Math.min(W - 1, Math.floor(epipoleX));
    if (leftXMax >= 0) {
      addXQuadrant(0, leftXMax, 0, towardEpipole > 0 ? 1 : -1);
    }
    // Q1: Right of epipole (X-major, x >= ceil(epipoleX))
    const rightXMin = Math.max(0, Math.floor(epipoleX) + 1);
    if (rightXMin <= W - 1) {
      addXQuadrant(rightXMin, W - 1, W - 1, towardEpipole > 0 ? -1 : 1);
    }
    // Q2: Above epipole (Y-major, y <= floor(epipoleY))
    const topYMax = Math.min(H - 1, Math.floor(epipoleY));
    if (topYMax >= 0) {
      addYQuadrant(0, topYMax, 0, towardEpipole > 0 ? 1 : -1);
    }
    // Q3: Below epipole (Y-major, y >= ceil(epipoleY))
    const botYMin = Math.max(0, Math.floor(epipoleY) + 1);
    if (botYMin <= H - 1) {
      addYQuadrant(botYMin, H - 1, H - 1, towardEpipole > 0 ? -1 : 1);
    }
  }

  let maxWavesPerLine = 1;
  let maxLines = 1;
  for (const q of quadrants) {
    if (q.wavesPerLine > maxWavesPerLine) maxWavesPerLine = q.wavesPerLine;
    if (q.numLines > maxLines) maxLines = q.numLines;
  }

  return {
    quadrants,
    maxWavesPerLine,
    maxLines,
    epipolePx: [epipoleX, epipoleY],
    isParallel,
    towardEpipole,
  };
}

/**
 * Pure CPU pixel coordinate evaluation along a Bend scanline wave, exact twin
 * of the GPU compute kernel's `coordAtStep`.
 */
export function bendScanlinePixelCpu(
  q: BendSssQuadrantDispatch,
  lineIdx: number,
  stepIdx: number,
): readonly [number, number] {
  const major = q.startMajor + q.stepSign * stepIdx;
  const anchor = q.anchorStart + lineIdx;
  if (q.majorAxisIsY === 0) {
    const py = q.isParallel === 1
      ? Math.floor(anchor + q.parallelSlope * stepIdx + 0.5)
      : Math.floor(
          q.epipoleY + (anchor - q.epipoleY) * ((major - q.epipoleX) / (q.farEdgeCoord - q.epipoleX)) + 0.5,
        );
    return [major, py];
  }
  const px = q.isParallel === 1
    ? Math.floor(anchor + q.parallelSlope * stepIdx + 0.5)
    : Math.floor(
        q.epipoleX + (anchor - q.epipoleX) * ((major - q.epipoleY) / (q.farEdgeCoord - q.epipoleY)) + 0.5,
      );
  return [px, major];
}

/**
 * Pure CPU exact single-owner predicate matching the GPU `scanlineCompute`
 * zero-race deduplication guard: guarantees every pixel in `[0..W-1]×[0..H-1]`
 * is written by EXACTLY ONE thread across all quadrants and converging radial
 * scanlines (0 gaps AND 0 concurrent workgroup write races -> bit-exact T14).
 */
export function bendScanlineOwnsPixelCpu(
  q: BendSssQuadrantDispatch,
  lineIdx: number,
  stepIdx: number,
): boolean {
  const [px, py] = bendScanlinePixelCpu(q, lineIdx, stepIdx);
  if (px < q.xMin || px > q.xMax || py < q.yMin || py > q.yMax) return false;
  if (q.isParallel === 1) return true;

  // Strictly disjoint 45-degree wedge partition:
  // Y-major owns `|x - ex| <= |y - ey|`; X-major owns `|y - ey| < |x - ex|`.
  const dx = Math.abs(px - q.epipoleX);
  const dy = Math.abs(py - q.epipoleY);
  if (q.majorAxisIsY === 1 ? dx > dy : dy >= dx) return false;

  // Monotone converging-line deduplication: among all dispatched lines in the
  // quadrant that map to the same minor pixel at this major coordinate, ONLY
  // the unique first dispatched line (`lineIdx === 0 || minor(a) != minor(a - 1)`)
  // writes the pixel. Automatically handles `t === 0` (exact epipole) and clipped
  // diagonal runs with 0 gaps and 0 duplicate-write races.
  if (lineIdx === 0) return true;
  const [prevPx, prevPy] = bendScanlinePixelCpu(q, lineIdx - 1, stepIdx);
  const curMinor = q.majorAxisIsY === 1 ? px : py;
  const prevMinor = q.majorAxisIsY === 1 ? prevPx : prevPy;
  return curMinor !== prevMinor;
}

/**
 * Pure CPU exact 3D projective ray parameter `s` (metres along `+L_view`) and
 * ray depth `zRay` when marching from pixel `(px0, py0, z0)` to scanline sample
 * pixel `(pxK, pyK)` along directional light `L_view`.
 */
export function bendProjectiveRayDepthCpu(
  px0: number,
  py0: number,
  z0: number,
  pxK: number,
  pyK: number,
  width: number,
  height: number,
  lightDirView: readonly [number, number, number],
  tanHalfFov: number,
  aspect: number,
  majorAxisIsY: 0 | 1,
): { readonly s: number; readonly zRay: number } {
  const u0 = (px0 + 0.5) / width;
  const v0 = (py0 + 0.5) / height;
  const ndcX0 = u0 * 2 - 1;
  const ndcY0 = 1 - v0 * 2;
  const scaleX = tanHalfFov * aspect;
  const scaleY = tanHalfFov;
  const X0 = ndcX0 * scaleX * z0;
  const Y0 = ndcY0 * scaleY * z0;

  const uK = (pxK + 0.5) / width;
  const vK = (pyK + 0.5) / height;
  const ndcXK = uK * 2 - 1;
  const ndcYK = 1 - vK * 2;

  const lx = lightDirView[0];
  const ly = lightDirView[1];
  const lz = lightDirView[2];

  let s = 0;
  if (majorAxisIsY === 0) {
    const aK = ndcXK * scaleX;
    const denom = lx + aK * lz;
    s = Math.abs(denom) > 1e-5 ? (aK * z0 - X0) / denom : 0;
  } else {
    const bK = ndcYK * scaleY;
    const denom = ly + bK * lz;
    s = Math.abs(denom) > 1e-5 ? (bK * z0 - Y0) / denom : 0;
  }
  const zRay = z0 - s * lz;
  return { s, zRay };
}

/**
 * Pure CPU oracle for soft BendSSS + PCSS penumbra combination:
 * strictly monotonic (`out <= shadowVis`), preserves razor contact shadows near
 * `occluderDist -> 0`, and gently relaxes hardness inside wide PCSS penumbrae
 * (`0 < shadowVis < 1`) at mid-to-far occluder distances so no hard seam appears.
 */
export function blendBendSssWithPcssCpu(
  shadowVis: number,
  bendVis: number,
  occluderDistNorm: number,
  edgeFade: number,
): number {
  const sv = Math.min(1, Math.max(0, shadowVis));
  const bv = Math.min(1, Math.max(0, bendVis));
  const ef = Math.min(1, Math.max(0, edgeFade));
  const distT = Math.min(1, Math.max(0, (occluderDistNorm - 0.12) / 0.45));
  const smoothDist = distT * distT * (3 - 2 * distT);
  // Peaks at 1.0 in mid-penumbra (`sv = 0.5`), 0.0 in fully lit or fully shadowed areas
  const inPenumbra = 1 - Math.abs(sv * 2 - 1);
  const penumbraCompat = 1 - 0.38 * smoothDist * inPenumbra;
  const effectiveBend = 1 - (1 - bv) * ef * penumbraCompat;
  return sv * effectiveBend;
}

/** TSL twin of `blendBendSssWithPcssCpu` used inside `shadowSampling.ts`. */
export function blendBendSssWithPcssTsl(
  shadowVis: TslNode,
  bendSample: TslNode,
): TslNode {
  const sv = clamp(shadowVis, float(0), float(1));
  const bv = clamp(bendSample.r, float(0), float(1));
  const occDistNorm = clamp(bendSample.g, float(0), float(1));
  const ef = clamp(bendSample.b, float(0), float(1));
  const distT = clamp(occDistNorm.sub(0.12).div(0.45), float(0), float(1));
  const smoothDist = distT.mul(distT).mul(float(3).sub(distT.mul(2)));
  const inPenumbra = float(1).sub(abs(sv.mul(2).sub(1)));
  const penumbraCompat = float(1).sub(smoothDist.mul(inPenumbra).mul(0.38));
  const effectiveBend = float(1).sub(float(1).sub(bv).mul(ef).mul(penumbraCompat));
  return sv.mul(effectiveBend);
}

/**
 * GPU owner of `P04m_BendSSS`: 4-quadrant dispatch descriptor storage buffer,
 * 2D `RGBA16F` `StorageTexture` output (`outputTexture`), and the single-dispatch
 * 64-thread Workgroup Shared Memory 1D scanline compute kernel.
 */
export class BendSssSystem {
  readonly outputTexture: InstanceType<typeof StorageTexture>;
  readonly uniforms: {
    readonly enabled: TslUniform<number>;
    readonly resolution: TslUniform<Vector2>;
    readonly lightDirView: TslUniform<Vector3>;
    readonly maxRange: TslUniform<number>;
    readonly quadrantCount: TslUniform<number>;
  };

  private readonly session: RenderSession;
  private readonly quadrantAttr: TslStorageAttribute;
  private readonly clearCompute: TslNode;
  private readonly scanlineCompute: TslNode;
  private lastDispatch: [number, number, number] = [1, 1, 1];
  private lastActiveQuadrants = 0;
  private width: number;
  private height: number;

  constructor(session: RenderSession) {
    this.session = session;
    this.width = Math.max(2, session.sceneDepth.width);
    this.height = Math.max(2, session.sceneDepth.height);

    const tex = new StorageTexture(this.width, this.height);
    tex.name = 'BendSSS_Visibility';
    tex.format = RGBAFormat;
    tex.type = HalfFloatType;
    tex.minFilter = LinearFilter;
    tex.magFilter = LinearFilter;
    tex.wrapS = ClampToEdgeWrapping;
    tex.wrapT = ClampToEdgeWrapping;
    tex.colorSpace = NoColorSpace;
    tex.generateMipmaps = false;
    this.outputTexture = tex;

    this.uniforms = {
      enabled: uniform(0),
      resolution: uniform(new Vector2(this.width, this.height)),
      lightDirView: uniform(new Vector3(0.4, 0.8, 0.3).normalize()),
      maxRange: uniform(BEND_DEFAULT_MAX_RANGE_METERS),
      quadrantCount: uniform(1),
    };

    session.registerUniforms({
      bendSssEnabled: this.uniforms.enabled,
      bendSssMaxRange: this.uniforms.maxRange,
    });

    // 4 quadrants × 4 vec4 (64 floats = 256 bytes):
    //   [q*4 + 0] = (xMin, yMin, xMax, yMax)
    //   [q*4 + 1] = (majorAxisIsY, stepSign, startMajor, farEdgeCoord)
    //   [q*4 + 2] = (anchorStart, epipoleX, epipoleY, isParallel)
    //   [q*4 + 3] = (parallelSlope, wavesPerLine, numLines, 0)
    this.quadrantAttr = new StorageBufferAttribute(new Float32Array(BEND_MAX_QUADRANTS * 16), 4);
    const quadRead = storage(this.quadrantAttr, 'vec4', BEND_MAX_QUADRANTS * 4).toReadOnly();
    const outTexWrite = storageTexture(this.outputTexture).toWriteOnly();

    const sceneDepthTex = session.sceneDepth.textures[0]!;
    const f = session.frameUniforms;
    const u = this.uniforms;

    // Clear kernel (`[ceil(W/8), ceil(H/8), 1]`): initializes output texture to white (lit = 1)
    // so sky / back-facing / uncovered edge pixels are guaranteed unshadowed.
    this.clearCompute = Fn(() => {
      const gx = workgroupId.x.mul(uint(8)).add(localId.x);
      const gy = workgroupId.y.mul(uint(8)).add(localId.y);
      const wU = uint(u.resolution.x);
      const hU = uint(u.resolution.y);
      If(gx.lessThan(wU).and(gy.lessThan(hU)), () => {
        outTexWrite.store(uvec2(gx, gy), vec4(1, 0, 1, 0));
      });
    })().computeKernel([8, 8, 1]);

    // Bend Studio wave-based 1D scanline Compute kernel (`@workgroup_size(64, 1, 1)`):
    // Dispatched as `[maxWavesPerLine, maxLines, activeQuadrants]`.
    const sharedDepth = workgroupArray('float', BEND_SHARED_LEN).setName('bendSharedDepth');
    const sharedCaster = workgroupArray('float', BEND_SHARED_LEN).setName('bendSharedCaster');

    this.scanlineCompute = Fn(() => {
      const waveIdx = float(workgroupId.x);
      const lineIdx = float(workgroupId.y);
      const quadIdx = workgroupId.z;
      const lane = localId.x; // 0..63
      const laneF = float(lane);

      const base = quadIdx.mul(uint(4));
      const q0 = quadRead.element(base);
      const q1 = quadRead.element(base.add(uint(1)));
      const q2 = quadRead.element(base.add(uint(2)));
      const q3 = quadRead.element(base.add(uint(3)));

      const xMin = q0.x;
      const yMin = q0.y;
      const xMax = q0.z;
      const yMax = q0.w;

      const majorAxisIsY = q1.x;
      const stepSign = q1.y;
      const startMajor = q1.z;
      const farEdgeCoord = q1.w;

      const anchorStart = q2.x;
      const epipoleX = q2.y;
      const epipoleY = q2.z;
      const isParallel = q2.w;

      const parallelSlope = q3.x;
      const wavesPerLine = q3.y;
      const numLines = q3.z;

      const res = max(u.resolution, vec2(1, 1));
      const anchor = anchorStart.add(lineIdx);
      const isYMajor = majorAxisIsY.greaterThan(0.5);
      const isPar = isParallel.greaterThan(0.5);

      const denomX = select(
        abs(farEdgeCoord.sub(epipoleX)).greaterThan(1e-6),
        farEdgeCoord.sub(epipoleX),
        float(1),
      );
      const denomY = select(
        abs(farEdgeCoord.sub(epipoleY)).greaterThan(1e-6),
        farEdgeCoord.sub(epipoleY),
        float(1),
      );

      const coordAtStepForAnchor = (stepF: TslNode, anchorVal: TslNode): TslNode => {
        const major = startMajor.add(stepSign.mul(stepF));
        const minorPar = floor(anchorVal.add(parallelSlope.mul(stepF)).add(0.5));
        const minorRadX = floor(
          epipoleY.add(anchorVal.sub(epipoleY).mul(major.sub(epipoleX).div(denomX))).add(0.5),
        );
        const minorRadY = floor(
          epipoleX.add(anchorVal.sub(epipoleX).mul(major.sub(epipoleY).div(denomY))).add(0.5),
        );
        const pxX = major;
        const pyX = select(isPar, minorPar, minorRadX);
        const pxY = select(isPar, minorPar, minorRadY);
        const pyY = major;
        return select(isYMajor, vec2(pxY, pyY), vec2(pxX, pyX));
      };
      const coordAtStep = (stepF: TslNode): TslNode => coordAtStepForAnchor(stepF, anchor);

      // Cooperative load: 2 global depth samples per lane into 128-entry Workgroup Shared Memory.
      const step0 = waveIdx.mul(float(BEND_WAVE_SIZE)).add(laneF);
      const step1 = step0.add(float(BEND_WAVE_SIZE));

      const loadSample = (stF: TslNode, slotIdx: TslNode): void => {
        const p = coordAtStep(stF);
        const inScreen = p.x.greaterThanEqual(0)
          .and(p.x.lessThan(res.x))
          .and(p.y.greaterThanEqual(0))
          .and(p.y.lessThan(res.y));
        const clampedP = clamp(p, vec2(0, 0), res.sub(vec2(1, 1)));
        const fetchUV = clampedP.add(vec2(0.5, 0.5)).div(res);
        const sd = textureLevel(sceneDepthTex, fetchUV, 0);
        const isGeom = step(float(0.5), sd.a);
        const isCaster = isGeom.mul(step(float(0.5), sd.b));
        sharedDepth.element(slotIdx).assign(select(inScreen, sd.g.mul(isGeom), float(0)));
        sharedCaster.element(slotIdx).assign(select(inScreen, isCaster, float(0)));
      };

      loadSample(step0, lane);
      loadSample(step1, lane.add(uint(BEND_WAVE_SIZE)));

      // Unconditional workgroup barrier in uniform control flow (100% WGSL compliant).
      workgroupBarrier();

      const waveValid = waveIdx.lessThan(wavesPerLine).and(lineIdx.lessThan(numLines));
      const p0 = coordAtStep(step0);
      const inQuad = p0.x.greaterThanEqual(xMin)
        .and(p0.x.lessThanEqual(xMax))
        .and(p0.y.greaterThanEqual(yMin))
        .and(p0.y.lessThanEqual(yMax));
      // Strictly disjoint 45-degree wedge partition: Y-major owns `|x - ex| <= |y - ey|`,
      // X-major owns `|y - ey| < |x - ex|` (zero seam overlap, zero gaps).
      const absDx0 = abs(p0.x.sub(epipoleX));
      const absDy0 = abs(p0.y.sub(epipoleY));
      const inWedge = select(
        isPar,
        float(1),
        select(
          isYMajor,
          select(absDx0.lessThanEqual(absDy0), float(1), float(0)),
          select(absDy0.lessThan(absDx0), float(1), float(0)),
        ),
      );
      // Monotone converging-scanline deduplication: among all dispatched lines in
      // this quadrant that map to `(p0.x, p0.y)`, ONLY the unique first dispatched
      // line (`lineIdx == 0 || curMinor != prevMinor`) writes the pixel — 100%
      // gap-free AND 0 concurrent workgroup write races (bit-exact T14 isolation).
      const prevP0 = coordAtStepForAnchor(step0, anchor.sub(1));
      const curMinor0 = select(isYMajor, p0.x, p0.y);
      const prevMinor0 = select(isYMajor, prevP0.x, prevP0.y);
      const isUniqueOwner = select(
        isPar.or(lineIdx.lessThan(0.5)).or(abs(curMinor0.sub(prevMinor0)).greaterThan(0.5)),
        float(1),
        float(0),
      );
      const z0 = sharedDepth.element(lane);
      const activeThread = waveValid
        .and(inQuad)
        .and(inWedge.greaterThan(0.5))
        .and(isUniqueOwner.greaterThan(0.5))
        .and(z0.greaterThan(0.001));

      If(activeThread, () => {
        const uv0 = p0.add(vec2(0.5, 0.5)).div(res);
        const nView = session.decodeGBufferNormalLevel(uv0, 0);
        const L = normalize(u.lightDirView);
        const facing = step(float(0.03), dot(nView, L));

        const scaleX = max(f.camTanHalfFov.mul(f.camAspect), float(1e-4));
        const scaleY = max(f.camTanHalfFov, float(1e-4));
        const ndcX0 = uv0.x.mul(2).sub(1);
        const ndcY0 = float(1).sub(uv0.y.mul(2));
        const X0 = ndcX0.mul(scaleX).mul(z0);
        const Y0 = ndcY0.mul(scaleY).mul(z0);
        const maxR = max(u.maxRange, float(0.5));

        const trans = float(1).toVar('bendTrans');
        const minOccDist = maxR.toVar('bendMinOccDist');
        const minOccEdge = float(1).toVar('bendMinOccEdge');

        If(facing.greaterThan(0.5), () => {
          Loop(
            { start: uint(1), end: uint(BEND_SAMPLE_COUNT + 1), type: 'uint', condition: '<', name: 'si' },
            ({ si }) => {
              const sIdx = lane.add(si);
              const sDepth = sharedDepth.element(sIdx);
              const sCaster = sharedCaster.element(sIdx);

              If(sCaster.greaterThan(0.5).and(sDepth.greaterThan(0.001)), () => {
                const stK = step0.add(float(si));
                const pK = coordAtStep(stK);
                const uvK = pK.add(vec2(0.5, 0.5)).div(res);
                const ndcXK = uvK.x.mul(2).sub(1);
                const ndcYK = float(1).sub(uvK.y.mul(2));
                const aK = ndcXK.mul(scaleX);
                const bK = ndcYK.mul(scaleY);

                const denomXRay = L.x.add(aK.mul(L.z));
                const denomYRay = L.y.add(bK.mul(L.z));
                const sX = select(
                  abs(denomXRay).greaterThan(1e-5),
                  aK.mul(z0).sub(X0).div(denomXRay),
                  float(-1),
                );
                const sY = select(
                  abs(denomYRay).greaterThan(1e-5),
                  bK.mul(z0).sub(Y0).div(denomYRay),
                  float(-1),
                );
                const s = select(isYMajor, sY, sX);
                const zRay = z0.sub(s.mul(L.z));

                If(s.greaterThan(0.015).and(s.lessThan(maxR)).and(zRay.greaterThan(0.02)), () => {
                  const gap = zRay.sub(sDepth);
                  // Adaptive surface bias & thickness: crisp on close/thin mullions,
                  // leaves, and railings while avoiding thick far-wall false halos.
                  const minGap = max(float(0.014), zRay.mul(0.0032).add(s.mul(0.0025)));
                  const maxGap = clamp(
                    float(0.055).add(zRay.mul(0.018)).add(s.mul(0.028)),
                    float(0.055),
                    float(0.52),
                  );
                  const enterW = clamp(gap.sub(minGap).div(max(minGap, float(0.014))), float(0), float(1));
                  const exitW = clamp(
                    float(1).sub(gap.sub(maxGap.mul(0.45)).div(max(maxGap.mul(0.55), float(0.03)))),
                    float(0),
                    float(1),
                  );
                  // Smooth distance fade over the outer 25% of `maxRange`.
                  const distT = clamp(s.div(maxR).sub(0.72).div(0.28), float(0), float(1));
                  const distFade = float(1).sub(distT.mul(distT).mul(float(3).sub(distT.mul(2))));
                  // Screen-edge smooth fade so occluders exiting the viewport never hard-pop.
                  const edgeDist = min(min(uvK.x, float(1).sub(uvK.x)), min(uvK.y, float(1).sub(uvK.y)));
                  const edgeFade = clamp(edgeDist.div(0.045), float(0), float(1));
                  const stepOcc = enterW.mul(exitW).mul(distFade).mul(edgeFade).mul(0.84);
                  trans.assign(trans.mul(float(1).sub(stepOcc)));
                  If(stepOcc.greaterThan(0.15), () => {
                    minOccDist.assign(min(minOccDist, s));
                    minOccEdge.assign(min(minOccEdge, edgeFade));
                  });
                });
              });
            },
          );
        });

        const vis = clamp(float(1).sub(float(1).sub(trans).mul(0.95)), float(0), float(1));
        const occDistNorm = clamp(minOccDist.div(maxR), float(0), float(1));
        // Also apply smooth receiver-pixel border fade so the outer 2% viewport rim is seamless.
        const recvEdge = clamp(
          min(min(uv0.x, float(1).sub(uv0.x)), min(uv0.y, float(1).sub(uv0.y))).div(0.025),
          float(0),
          float(1),
        );
        outTexWrite.store(uvec2(uint(p0.x), uint(p0.y)), vec4(vis, occDistNorm, min(minOccEdge, recvEdge), 1));
      });
    })().computeKernel([BEND_WAVE_SIZE, 1, 1]);
  }

  /** Execute `P04m_BendSSS` wave-aligned 1D scanline compute dispatch for this frame. */
  dispatch(lightDirView: Vector3, maxRangeMeters = BEND_DEFAULT_MAX_RANGE_METERS): void {
    this.uniforms.lightDirView.value.copy(lightDirView).normalize();
    this.uniforms.maxRange.value = Math.max(0.5, maxRangeMeters);

    const f = this.session.frameUniforms;
    const plan = buildBendSssDispatchPlanCpu(
      this.width,
      this.height,
      [
        this.uniforms.lightDirView.value.x,
        this.uniforms.lightDirView.value.y,
        this.uniforms.lightDirView.value.z,
      ],
      f.camTanHalfFov.value,
      f.camAspect.value,
    );

    const arr = this.quadrantAttr.array as Float32Array;
    arr.fill(0);
    const activeCount = Math.min(BEND_MAX_QUADRANTS, plan.quadrants.length);
    for (let i = 0; i < activeCount; i += 1) {
      const q = plan.quadrants[i]!;
      const o = i * 16;
      arr[o + 0] = q.xMin;
      arr[o + 1] = q.yMin;
      arr[o + 2] = q.xMax;
      arr[o + 3] = q.yMax;
      arr[o + 4] = q.majorAxisIsY;
      arr[o + 5] = q.stepSign;
      arr[o + 6] = q.startMajor;
      arr[o + 7] = q.farEdgeCoord;
      arr[o + 8] = q.anchorStart;
      arr[o + 9] = q.epipoleX;
      arr[o + 10] = q.epipoleY;
      arr[o + 11] = q.isParallel;
      arr[o + 12] = q.parallelSlope;
      arr[o + 13] = q.wavesPerLine;
      arr[o + 14] = q.numLines;
      arr[o + 15] = 0;
    }
    this.quadrantAttr.needsUpdate = true;
    this.uniforms.quadrantCount.value = activeCount;
    this.lastActiveQuadrants = activeCount;
    this.lastDispatch = [
      Math.max(1, plan.maxWavesPerLine),
      Math.max(1, plan.maxLines),
      Math.max(1, activeCount),
    ];

    const renderer = asComputeRenderer(this.session.platform.renderer);
    const clearX = Math.max(1, Math.ceil(this.width / 8));
    const clearY = Math.max(1, Math.ceil(this.height / 8));
    renderer.compute(this.clearCompute, [clearX, clearY, 1]);
    if (activeCount > 0) {
      renderer.compute(this.scanlineCompute, this.lastDispatch);
    }
  }

  getStats(): BendSssStats {
    const [wx, wy, wz] = this.lastDispatch;
    return {
      enabled: this.uniforms.enabled.value > 0.5,
      width: this.width,
      height: this.height,
      activeQuadrants: this.lastActiveQuadrants,
      dispatchWorkgroups: [wx, wy, wz],
      totalWaves: wx * wy * wz,
      maxRangeMeters: this.uniforms.maxRange.value,
      sampleCountPerPixel: BEND_SAMPLE_COUNT,
      sharedMemoryEntries: BEND_SHARED_LEN,
    };
  }

  resize(width: number, height: number): void {
    const w = Math.max(2, Math.floor(width));
    const h = Math.max(2, Math.floor(height));
    if (w === this.width && h === this.height) return;
    this.width = w;
    this.height = h;
    this.uniforms.resolution.value.set(w, h);
    this.outputTexture.setSize(w, h, 1);
  }

  dispose(renderer?: WebGPURenderer): void {
    this.outputTexture.dispose();
    disposeStorageAttributes(renderer ?? this.session.platform.renderer, [this.quadrantAttr]);
  }
}
