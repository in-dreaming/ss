/**
 * §8.3 — Tangent-Plane-Aware Joint Bilateral Upsampling (JBU), Shared 2×2
 * Nearest-Depth Representative Guide, and 3-Tier Resolution Decoupling.
 *
 * Synthesises:
 *  - `mrdoob/three.js#35602` (JointBilateralUpsample: pre-reading all low-res
 *    guide depths before value fetches to satisfy WGSL texture-sampling rules,
 *    and matching the exact guide depth produced by the low-res effect);
 *  - `mrdoob/three.js#35641` (DepthAwareDownsample: picking the nearest valid
 *    geometry texel per 2×2 cell and sampling its co-located normal instead of
 *    blending foreground/background depths across silhouettes);
 *  - `wrong-nebula/Fast-SDF-AO` (view-space tangent-plane distance
 *    `|dot(P_tap - P_center, N_center)|` replacing scalar `|Δz|/z` so slanted
 *    walls & grazing floors never reject coplanar neighbours, plus best-match
 *    neighbour fallback when `weightSum <= 1e-4` to eliminate silhouette
 *    hairline black seams).
 */
import {
  Fn,
  If,
  abs,
  clamp,
  dot,
  exp,
  float,
  floor,
  fract,
  max,
  min,
  mix,
  pow,
  select,
  step,
  struct,
  textureLevel,
  vec2,
  vec3,
  vec4,
  type TslNode,
  type TslUniform,
} from '../../platform/three/tsl.js';
import type { RendererConfig } from '../../contracts/index.js';
import { viewPositionFromLinearZ } from '../transport/sharedVisibility.js';

export type Vec3 = readonly [number, number, number];
export type Vec4 = readonly [number, number, number, number];

export interface DepthSample2x2 {
  readonly z: number;
  readonly geom: number;
  readonly ox: number;
  readonly oy: number;
}

/**
 * CPU oracle for `selectNearestDepth2x2Tsl` (`three.js#35641`):
 * chooses the nearest valid geometry texel in a 2×2 full-res block so a
 * half-resolution cell never averages foreground and background surfaces.
 */
export function selectNearestDepth2x2Cpu(
  samples: readonly [DepthSample2x2, DepthSample2x2, DepthSample2x2, DepthSample2x2],
): DepthSample2x2 {
  let best = samples[0];
  let bestKey = best.geom > 0.5 ? best.z : 1e9;
  for (let i = 1; i < 4; i += 1) {
    const s = samples[i]!;
    const key = s.geom > 0.5 ? s.z : 1e9;
    if (key < bestKey) {
      best = s;
      bestKey = key;
    }
  }
  return best;
}

/**
 * View-space tangent-plane distance `|dot(P_tap - P_center, N_center)|`.
 * Coplanar neighbours on slanted walls or grazing floors have distance ≈ 0
 * even when scalar `|z_tap - z_center|` is large.
 */
export function tangentPlaneDistanceCpu(
  centerPos: Vec3,
  centerNormal: Vec3,
  tapPos: Vec3,
): number {
  const dx = tapPos[0] - centerPos[0];
  const dy = tapPos[1] - centerPos[1];
  const dz = tapPos[2] - centerPos[2];
  return Math.abs(dx * centerNormal[0] + dy * centerNormal[1] + dz * centerNormal[2]);
}

export interface JbuTapCpu {
  readonly value: Vec4;
  readonly pos: Vec3;
  readonly normal?: Vec3;
  readonly geom: number;
  readonly bilinearWeight: number;
}

export interface JbuCpuResult {
  readonly value: Vec4;
  readonly weightSum: number;
  readonly usedFallback: boolean;
}

/**
 * CPU oracle for 2×2 tangent-plane-aware Joint Bilateral Upsampling.
 * Guarantees:
 *  - Coplanar neighbours preserve bilinear smoothness;
 *  - Depth/plane discontinuities across silhouettes reject cross-surface bleed;
 *  - When all 4 taps fail the geometric threshold (`weightSum <= 1e-4`), falls
 *    back to the single best-matching low-res neighbour (never zeroes out to a
 *    black silhouette seam).
 */
export function jointBilateralUpsample2x2Cpu(args: {
  readonly centerPos: Vec3;
  readonly centerNormal: Vec3;
  readonly centerZ: number;
  readonly taps: readonly [JbuTapCpu, JbuTapCpu, JbuTapCpu, JbuTapCpu];
  readonly planeSigma?: number;
  readonly normalPower?: number;
}): JbuCpuResult {
  const sigma = Math.max(args.centerZ * (args.planeSigma ?? 0.035), 0.015);
  const nPow = args.normalPower ?? 8;

  let sumR = 0;
  let sumG = 0;
  let sumB = 0;
  let sumA = 0;
  let wSum = 0;

  let bestErr = Number.POSITIVE_INFINITY;
  let bestVal: Vec4 = args.taps[0].value;

  for (const tap of args.taps) {
    const planeDist = tangentPlaneDistanceCpu(args.centerPos, args.centerNormal, tap.pos);
    const rel = planeDist / sigma;
    let geomW = Math.exp(-(rel * rel));
    if (tap.normal) {
      const nd = Math.max(
        0,
        args.centerNormal[0] * tap.normal[0]
          + args.centerNormal[1] * tap.normal[1]
          + args.centerNormal[2] * tap.normal[2],
      );
      geomW *= Math.pow(nd, nPow);
    }
    const valid = tap.geom > 0.5 ? 1 : 0;
    const w = tap.bilinearWeight * geomW * valid;
    sumR += tap.value[0] * w;
    sumG += tap.value[1] * w;
    sumB += tap.value[2] * w;
    sumA += tap.value[3] * w;
    wSum += w;

    const err = valid > 0 ? planeDist : planeDist + 1e4;
    if (err < bestErr) {
      bestErr = err;
      bestVal = tap.value;
    }
  }

  if (wSum > 1e-4) {
    const inv = 1 / wSum;
    return {
      value: [sumR * inv, sumG * inv, sumB * inv, sumA * inv],
      weightSum: wSum,
      usedFallback: false,
    };
  }
  return {
    value: bestVal,
    weightSum: wSum,
    usedFallback: true,
  };
}

/**
 * TSL helper: select the nearest valid geometry texel in the 2×2 full-res
 * footprint corresponding to a half-resolution cell `(gx, gy)`.
 */
export function selectNearestDepth2x2Tsl(
  sceneDepthTex: unknown,
  gx: TslNode,
  gy: TslNode,
  fullRes: TslNode,
): {
  readonly uv: TslNode;
  readonly linearZ: TslNode;
  readonly normDepth: TslNode;
  readonly geom: TslNode;
} {
  const basePx = vec2(gx.mul(2), gy.mul(2));
  const maxPx = max(fullRes.sub(vec2(1)), vec2(0));
  const uv00 = min(basePx.add(vec2(0, 0)), maxPx).add(vec2(0.5)).div(fullRes);
  const uv10 = min(basePx.add(vec2(1, 0)), maxPx).add(vec2(0.5)).div(fullRes);
  const uv01 = min(basePx.add(vec2(0, 1)), maxPx).add(vec2(0.5)).div(fullRes);
  const uv11 = min(basePx.add(vec2(1, 1)), maxPx).add(vec2(0.5)).div(fullRes);

  const s00 = textureLevel(sceneDepthTex as never, uv00, 0);
  const s10 = textureLevel(sceneDepthTex as never, uv10, 0);
  const s01 = textureLevel(sceneDepthTex as never, uv01, 0);
  const s11 = textureLevel(sceneDepthTex as never, uv11, 0);

  const k00 = select(s00.a.greaterThan(0.5), s00.g, float(1e6));
  const k10 = select(s10.a.greaterThan(0.5), s10.g, float(1e6));
  const k01 = select(s01.a.greaterThan(0.5), s01.g, float(1e6));
  const k11 = select(s11.a.greaterThan(0.5), s11.g, float(1e6));

  // Branchless 4-way min selection works both inside and outside a TSL Fn() stack.
  const pick10 = k10.lessThan(k00);
  const kA = select(pick10, k10, k00);
  const uvA = select(pick10, uv10, uv00);
  const sdA = select(pick10, s10, s00);

  const pick01 = k01.lessThan(kA);
  const kB = select(pick01, k01, kA);
  const uvB = select(pick01, uv01, uvA);
  const sdB = select(pick01, s01, sdA);

  const pick11 = k11.lessThan(kB);
  const bestUv = select(pick11, uv11, uvB);
  const bestSd = select(pick11, s11, sdB);

  return {
    uv: bestUv,
    linearZ: max(bestSd.g, float(0.02)),
    normDepth: bestSd.r,
    geom: step(0.5, bestSd.a),
  };
}

/**
 * TSL helper: single-pass 2×2 tangent-plane-aware Joint Bilateral Upsample.
 *
 * Pre-reads all 4 low-resolution guide depths BEFORE reading signal values
 * (WGSL uniform/sampling safety per `three.js#35602`), weights by view-space
 * tangent-plane distance `|dot(P_tap - P_center, N_center)|`, and falls back
 * to the closest matching neighbour if all 4 taps are rejected.
 */
export function jointBilateralUpsampleTsl(args: {
  readonly coordinate: TslNode;
  readonly lowSize: TslNode;
  readonly centerPos: TslNode;
  readonly centerNormal: TslNode;
  readonly centerZ: TslNode;
  readonly tanHalfFov: TslUniform<number>;
  readonly aspect: TslUniform<number>;
  readonly jitterUV?: TslNode;
  readonly sampleLowGuideZ?: (tapUV: TslNode) => { readonly z: TslNode; readonly geom: TslNode };
  readonly sampleLowNormal?: (tapUV: TslNode) => TslNode;
  readonly sampleLowValue?: (tapUV: TslNode) => TslNode;
  /** Single-fetch fast path for packed textures (e.g. AOFilteredDepth) that carry guide depth + value together. */
  readonly sampleLowGuideAndValue?: (tapUV: TslNode) => {
    readonly z: TslNode;
    readonly geom: TslNode;
    readonly value: TslNode;
    readonly normal?: TslNode;
  };
  readonly planeSigma?: number;
  readonly normalPower?: number;
}): TslNode {
  const planeSigma = args.planeSigma ?? 0.035;
  const normalPower = args.normalPower ?? 8;
  return Fn(() => {
    const pixel = args.coordinate.mul(args.lowSize).sub(0.5);
    const base = floor(pixel);
    const frac = fract(pixel);
    const minUv = vec2(0.5).div(args.lowSize);
    const maxUv = vec2(1).sub(minUv);

    const offsets = [
      [0, 0],
      [1, 0],
      [0, 1],
      [1, 1],
    ] as const;

    const tapUVs = offsets.map(([ox, oy]) =>
      clamp(base.add(vec2(ox, oy)).add(0.5).div(args.lowSize), minUv, maxUv),
    );

    // Phase 1: pre-read all 4 low-res guide depths (and co-located normals /
    // packed values when combined) BEFORE evaluating signal weights (WGSL rule).
    const packed = args.sampleLowGuideAndValue
      ? tapUVs.map((tapUV) => args.sampleLowGuideAndValue!(tapUV))
      : null;
    const guides = packed
      ? packed.map((p) => ({ z: p.z, geom: p.geom }))
      : tapUVs.map((tapUV) => args.sampleLowGuideZ!(tapUV));
    const tapNormals = packed
      ? packed.map((p, idx) => p.normal ?? (args.sampleLowNormal ? args.sampleLowNormal(tapUVs[idx]!) : null))
      : (args.sampleLowNormal ? tapUVs.map((tapUV) => args.sampleLowNormal!(tapUV)) : null);

    // Phase 2: evaluate tangent-plane Gaussian × normal consistency weights.
    const sigma = max(args.centerZ.mul(planeSigma), float(0.015));
    const sum = vec4(0).toVar('jbuSum');
    const totalW = float(0).toVar('jbuTotalW');
    const bestErr = float(1e9).toVar('jbuBestErr');
    const bestVal = vec4(0).toVar('jbuBestVal');

    for (let i = 0; i < 4; i += 1) {
      const [ox, oy] = offsets[i]!;
      const tapUV = tapUVs[i]!;
      const guide = guides[i]!;
      // Undo sub-pixel projection jitter consistently with `viewPositionAt` so
      // `tapPos` and `centerPos` share the exact unjittered view-space frame.
      const unjitteredTapUV = args.jitterUV ? tapUV.sub(args.jitterUV) : tapUV;
      const tapPos = viewPositionFromLinearZ(unjitteredTapUV, max(guide.z, float(0.02)), args.tanHalfFov, args.aspect);
      const planeDist = abs(dot(tapPos.sub(args.centerPos), args.centerNormal));
      const rel = planeDist.div(sigma);
      const planeW = exp(rel.mul(rel).negate());
      const tapN = tapNormals ? tapNormals[i]! : null;
      const normalW = tapN ? pow(max(dot(args.centerNormal, tapN), float(0)), normalPower) : float(1);
      const wx = ox === 0 ? float(1).sub(frac.x) : frac.x;
      const wy = oy === 0 ? float(1).sub(frac.y) : frac.y;
      const valid = step(0.5, guide.geom);
      const w = wx.mul(wy).mul(planeW).mul(normalW).mul(valid);
      const val = packed ? packed[i]!.value : args.sampleLowValue!(tapUV);

      sum.addAssign(val.mul(w));
      totalW.addAssign(w);

      // Rank fallback neighbour by combined plane error + normal disagreement so
      // thin silhouettes pick the coplanar face rather than an opposite wall.
      const normalPenalty = tapN ? float(1).sub(max(dot(args.centerNormal, tapN), float(0))).mul(sigma.mul(4)) : float(0);
      const err = mix(planeDist.add(normalPenalty).add(float(1e4)), planeDist.add(normalPenalty), valid);
      If(err.lessThan(bestErr), () => {
        bestErr.assign(err);
        bestVal.assign(val);
      });
    }

    return select(totalW.greaterThan(0.01), sum.div(max(totalW, float(1e-4))), bestVal);
  })();
}

/**
 * Dual-value tangent-plane-aware 2×2 Joint Bilateral Upsampling.
 * Evaluates the 4-tap `AOFilteredDepth` guide and tangent-plane/normal weights
 * ONCE to upsample two co-located signals (e.g. `DirectionalRadiance` L0 and
 * `transport:DirectionalSH` L1 in `P07e_RoughSpecular`), halving guide bandwidth.
 */
export function jointBilateralUpsampleDualTsl(args: {
  readonly coordinate: TslNode;
  readonly lowSize: TslNode;
  readonly centerPos: TslNode;
  readonly centerNormal: TslNode;
  readonly centerZ: TslNode;
  readonly tanHalfFov: TslUniform<number>;
  readonly aspect: TslUniform<number>;
  readonly jitterUV?: TslNode;
  readonly sampleLowGuideAndDualValues: (tapUV: TslNode) => {
    readonly z: TslNode;
    readonly geom: TslNode;
    readonly normal?: TslNode;
    readonly valueA: TslNode;
    readonly valueB: TslNode;
  };
  readonly planeSigma?: number;
  readonly normalPower?: number;
}): { readonly valueA: TslNode; readonly valueB: TslNode } {
  const planeSigma = args.planeSigma ?? 0.035;
  const normalPower = args.normalPower ?? 8;
  const DualJbuStruct = struct({ a: 'vec4', b: 'vec4' }, 'DualJbuResult');
  const res = Fn(() => {
    const pixel = args.coordinate.mul(args.lowSize).sub(0.5);
    const base = floor(pixel);
    const frac = fract(pixel);
    const minUv = vec2(0.5).div(args.lowSize);
    const maxUv = vec2(1).sub(minUv);

    const offsets = [
      [0, 0],
      [1, 0],
      [0, 1],
      [1, 1],
    ] as const;

    const tapUVs = offsets.map(([ox, oy]) =>
      clamp(base.add(vec2(ox, oy)).add(0.5).div(args.lowSize), minUv, maxUv),
    );
    const packed = tapUVs.map((tapUV) => args.sampleLowGuideAndDualValues(tapUV));

    const sigma = max(args.centerZ.mul(planeSigma), float(0.015));
    const sumA = vec4(0).toVar('jbuDualSumA');
    const sumB = vec4(0).toVar('jbuDualSumB');
    const totalW = float(0).toVar('jbuDualTotalW');
    const bestErr = float(1e9).toVar('jbuDualBestErr');
    const bestA = vec4(0).toVar('jbuDualBestA');
    const bestB = vec4(0).toVar('jbuDualBestB');

    for (let i = 0; i < 4; i += 1) {
      const [ox, oy] = offsets[i]!;
      const tapUV = tapUVs[i]!;
      const p = packed[i]!;
      const unjitteredTapUV = args.jitterUV ? tapUV.sub(args.jitterUV) : tapUV;
      const tapPos = viewPositionFromLinearZ(unjitteredTapUV, max(p.z, float(0.02)), args.tanHalfFov, args.aspect);
      const planeDist = abs(dot(tapPos.sub(args.centerPos), args.centerNormal));
      const rel = planeDist.div(sigma);
      const planeW = exp(rel.mul(rel).negate());
      const tapN = p.normal ?? null;
      const normalW = tapN ? pow(max(dot(args.centerNormal, tapN), float(0)), normalPower) : float(1);
      const wx = ox === 0 ? float(1).sub(frac.x) : frac.x;
      const wy = oy === 0 ? float(1).sub(frac.y) : frac.y;
      const valid = step(0.5, p.geom);
      const w = wx.mul(wy).mul(planeW).mul(normalW).mul(valid);

      sumA.addAssign(p.valueA.mul(w));
      sumB.addAssign(p.valueB.mul(w));
      totalW.addAssign(w);

      const normalPenalty = tapN ? float(1).sub(max(dot(args.centerNormal, tapN), float(0))).mul(sigma.mul(4)) : float(0);
      const err = mix(planeDist.add(normalPenalty).add(float(1e4)), planeDist.add(normalPenalty), valid);
      If(err.lessThan(bestErr), () => {
        bestErr.assign(err);
        bestA.assign(p.valueA);
        bestB.assign(p.valueB);
      });
    }

    const invW = float(1).div(max(totalW, float(1e-4)));
    const outA = select(totalW.greaterThan(0.01), sumA.mul(invW), bestA);
    const outB = select(totalW.greaterThan(0.01), sumB.mul(invW), bestB);
    return DualJbuStruct(outA, outB);
  })().toVar('dualJbuRes');
  return {
    valueA: res.get('a'),
    valueB: res.get('b'),
  };
}

// ---------------------------------------------------------------------------
// §8.3 Three-Tier Resolution Decoupling & Dynamic Resolution Scaling
// ---------------------------------------------------------------------------

export interface ResolutionTiers {
  /** Logical CSS host dimensions (passed to `platform.resize(w, h)`). */
  readonly displaySize: readonly [number, number];
  /** Physical swapchain pixel dimensions (`round(displaySize * devicePixelRatio)`). */
  readonly physicalDisplaySize: readonly [number, number];
  readonly renderSize: readonly [number, number];
  /** Transport (`P07a_Transport`) signal grid size driven by `transport.scale`. */
  readonly signalSize: readonly [number, number];
  /** Reflection (`P08_SSR`) signal grid size independently driven by `reflection.scale`. */
  readonly reflectionSignalSize: readonly [number, number];
  readonly renderScale: number;
  readonly signalScale: number;
  readonly reflectionSignalScale: number;
  readonly dynamicScale: number;
  readonly devicePixelRatio: number;
}

export const MIN_DYNAMIC_SCALE = 0.5;
export const MAX_DYNAMIC_SCALE = 1.0;

/**
 * Compute the 3 decoupled resolution tiers from the host canvas size, frozen
 * `config.resolution`, independent `transport.scale` / `reflection.scale`, and
 * active dynamic scale.
 *
 * Backwards-compatibility invariant: when `internal` equals `output` (default
 * `[1920, 1080] === [1920, 1080]`) and `dynamic === false`, `renderSize`
 * tracks `displaySize` 1:1 up to the absolute `internal` ceiling, so harnesses
 * on `960×540` / `1280×720` keep pixel parity while oversized interactive
 * windows cannot silently exceed the authored internal resolution.
 */
export function computeResolutionTiers(
  hostWidth: number,
  hostHeight: number,
  config: Pick<RendererConfig, 'resolution' | 'transport' | 'reflection'>,
  dynamicScale = 1.0,
): ResolutionTiers {
  const dpr = Math.max(0.5, Math.min(4, config.resolution.devicePixelRatio));
  const dispW = Math.max(2, Math.round(hostWidth));
  const dispH = Math.max(2, Math.round(hostHeight));
  const physDispW = Math.max(2, Math.round(dispW * dpr));
  const physDispH = Math.max(2, Math.round(dispH * dpr));

  const cfgOutW = Math.max(2, config.resolution.output[0]);
  const cfgOutH = Math.max(2, config.resolution.output[1]);
  const cfgIntW = Math.max(2, config.resolution.internal[0]);
  const cfgIntH = Math.max(2, config.resolution.internal[1]);

  const staticScaleX = cfgIntW === cfgOutW ? 1.0 : clampNum(cfgIntW / cfgOutW, 0.25, 1.0);
  const staticScaleY = cfgIntH === cfgOutH ? 1.0 : clampNum(cfgIntH / cfgOutH, 0.25, 1.0);
  const dyn = config.resolution.dynamic
    ? clampNum(dynamicScale, MIN_DYNAMIC_SCALE, MAX_DYNAMIC_SCALE)
    : 1.0;

  // Host-sized 1:1 tracking (internal===output) must still honour `internal` as an
  // absolute ceiling — otherwise a 2550px-wide browser window silently renders at
  // ~2.5K and tanks heavy scenes (Bistro) to ~10 FPS / 20+ ms GPU.
  const maxRenderW = Math.max(2, Math.round((cfgIntW * dyn) / 2) * 2);
  const maxRenderH = Math.max(2, Math.round((cfgIntH * dyn) / 2) * 2);
  const renderW = Math.min(
    maxRenderW,
    Math.max(2, Math.round((dispW * staticScaleX * dyn) / 2) * 2),
  );
  const renderH = Math.min(
    maxRenderH,
    Math.max(2, Math.round((dispH * staticScaleY * dyn) / 2) * 2),
  );
  const renderScale = clampNum(renderW / dispW, 0.25, 1.0);

  // §8.3: Decouple transport (`P07a`) and reflection (`P08`) signal grids so
  // `transport.scale` and `reflection.scale` each run at their own resolution.
  const signalScale = clampNum(config.transport.scale, 0.25, 1.0);
  const sigW = Math.max(2, Math.ceil(renderW * signalScale));
  const sigH = Math.max(2, Math.ceil(renderH * signalScale));

  const reflectionSignalScale = clampNum(config.reflection.scale, 0.25, 1.0);
  const reflSigW = Math.max(2, Math.ceil(renderW * reflectionSignalScale));
  const reflSigH = Math.max(2, Math.ceil(renderH * reflectionSignalScale));

  return {
    displaySize: [dispW, dispH],
    physicalDisplaySize: [physDispW, physDispH],
    renderSize: [renderW, renderH],
    signalSize: [sigW, sigH],
    reflectionSignalSize: [reflSigW, reflSigH],
    renderScale,
    signalScale,
    reflectionSignalScale,
    dynamicScale: dyn,
    devicePixelRatio: dpr,
  };
}

export interface DynamicResolutionStats {
  readonly enabled: boolean;
  readonly currentScale: number;
  readonly emaFrameMs: number;
  readonly targetFrameMs: number;
  readonly scaleChanges: number;
  readonly renderSize: readonly [number, number];
  readonly signalSize: readonly [number, number];
  readonly displaySize: readonly [number, number];
}

/**
 * Closed-loop dynamic resolution controller with hysteresis deadband.
 * Drops internal render scale in 0.05 increments when smoothed frame time
 * exceeds `targetFrameMs * 1.12`, recovers gradually when below `targetFrameMs * 0.80`,
 * and supports deterministic test overrides for GPU verification.
 */
export class DynamicResolutionController {
  private scale = 1.0;
  private emaMs = 10.0;
  private cooldownFrames = 0;
  private changes = 0;
  private manualOverride: number | null = null;
  readonly targetFrameMs: number;

  constructor(targetFps = 60) {
    this.targetFrameMs = 1000 / Math.max(15, targetFps);
  }

  get currentScale(): number {
    return this.manualOverride ?? this.scale;
  }

  get emaFrameMs(): number {
    return this.emaMs;
  }

  get scaleChanges(): number {
    return this.changes;
  }

  /** Explicit test/debug override (pass `null` to resume automatic feedback). */
  setManualScale(scale: number | null): boolean {
    const prev = this.currentScale;
    this.manualOverride = scale === null
      ? null
      : Math.round(clampNum(scale, MIN_DYNAMIC_SCALE, MAX_DYNAMIC_SCALE) * 20) / 20;
    if (Math.abs(this.currentScale - prev) > 1e-4) {
      this.changes += 1;
      return true;
    }
    return false;
  }

  reset(): void {
    this.scale = 1.0;
    this.emaMs = this.targetFrameMs * 0.6;
    this.cooldownFrames = 0;
    this.manualOverride = null;
  }

  /**
   * Feed one frame's measured GPU/CPU time (ms). Returns true if the active
   * dynamic resolution scale stepped and render targets should resize.
   */
  recordFrameMs(frameMs: number, enabled: boolean): boolean {
    if (!Number.isFinite(frameMs) || frameMs <= 0) return false;
    this.emaMs = this.emaMs * 0.85 + frameMs * 0.15;
    if (!enabled || this.manualOverride !== null) return false;
    if (this.cooldownFrames > 0) {
      this.cooldownFrames -= 1;
      return false;
    }

    const highThreshold = this.targetFrameMs * 1.12;
    const lowThreshold = this.targetFrameMs * 0.80;
    let next = this.scale;
    if (this.emaMs > highThreshold && this.scale > MIN_DYNAMIC_SCALE) {
      next = Math.max(MIN_DYNAMIC_SCALE, Math.round((this.scale - 0.05) * 20) / 20);
    } else if (this.emaMs < lowThreshold && this.scale < MAX_DYNAMIC_SCALE) {
      next = Math.min(MAX_DYNAMIC_SCALE, Math.round((this.scale + 0.05) * 20) / 20);
    }
    if (Math.abs(next - this.scale) > 1e-4) {
      this.scale = next;
      this.changes += 1;
      this.cooldownFrames = 8;
      return true;
    }
    return false;
  }
}

export function clampNum(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

export function lumaRec709Cpu(r: number, g: number, b: number): number {
  return Math.max(0, 0.2126 * r + 0.7152 * g + 0.0722 * b);
}
