/**
 * §8.1 — Production Temporal Anti-Aliasing & Temporal Upsampling (TAA / TAAU).
 *
 * Implements:
 *  - Halton(2, 3) 16-phase sub-pixel projection jitter (single owner
 *    `temporal_output`; frozen to `[0, 0]` when TAA is disabled or
 *    `deterministicCapture === true`);
 *  - 5-tap Catmull-Rom sharpening history filter (Jimenez / Filmic SMAA) to
 *    eliminate bilinear history blur across frames;
 *  - Salvi 2016 3×3 YCoCg variance clipping with Karis luminance-weighted
 *    tonemap compression (suppressing HDR fireflies before blending);
 *  - Reprojected motion-vector difference `ΔV_i = ||V_i - Π(V_{i-1})||`
 *    disocclusion & acceleration detector (informed by NeuralHairGAA);
 *  - Unified reactive mask combining `VelocityBuffer.b`, `mat:DecalReactive`,
 *    `TransparentAccum.a`, `mat:RefractionHDR.a`, and `FLAG_HAIR_STRAND`
 *    thin-strand motion protection;
 *  - True TAAU sub-pixel accumulation when `renderSize < displaySize`.
 */
import {
  Fn,
  abs,
  clamp,
  dot,
  float,
  floor,
  length,
  max,
  min,
  mix,
  sqrt,
  step,
  vec2,
  vec3,
  vec4,
  type TslNode,
} from '../../platform/three/tsl.js';
import type { LocalSignal } from '../graph/types.js';
import { clampNum, lumaRec709Cpu } from './jointBilateralUpsample.js';
import {
  rgbToYCoCgCpu,
  varianceClipYCoCgCpu,
  ycocgToRgbCpu,
  type Vec3Tuple,
} from '../reflection/specularResolve.js';

export const PREV_VELOCITY_SIGNAL: LocalSignal = 'temporal:PrevVelocity';
export const RESOLVED_OPAQUE_SIGNAL: LocalSignal = 'temporal:ResolvedOpaque';

/** Van der Corput / Halton radical inverse in the given prime base. */
export function haltonSample(index: number, base: number): number {
  let result = 0;
  let f = 1 / base;
  let i = Math.max(1, Math.floor(index));
  while (i > 0) {
    result += f * (i % base);
    i = Math.floor(i / base);
    f /= base;
  }
  return result;
}

/**
 * §8.1 Single-owner Halton(2, 3) sub-pixel jitter in UV coordinates.
 * Returns `[0, 0]` when TAA is disabled or `deterministicCapture` is active so
 * deterministic A/B captures retain exact `0.000000` consecutive-frame diff.
 */
export function haltonJitterUvCpu(
  frameIndex: number,
  renderWidth: number,
  renderHeight: number,
  taaEnabled: boolean,
  deterministicCapture = false,
  sequenceLength = 16,
): readonly [number, number] {
  if (!taaEnabled || deterministicCapture) return [0, 0];
  const phase = (Math.max(0, Math.floor(frameIndex)) % sequenceLength) + 1;
  const jx = haltonSample(phase, 2) - 0.5;
  const jy = haltonSample(phase, 3) - 0.5;
  return [jx / Math.max(1, renderWidth), jy / Math.max(1, renderHeight)];
}

/** Karis 2014 reversible luminance-based HDR pre-filter weight (`1 / (1 + luma)`). */
export function karisTonemapCpu(rgb: Vec3Tuple): Vec3Tuple {
  const l = lumaRec709Cpu(rgb[0], rgb[1], rgb[2]);
  const inv = 1 / (1 + l);
  return [rgb[0] * inv, rgb[1] * inv, rgb[2] * inv];
}

export function karisUntonemapCpu(rgb: Vec3Tuple): Vec3Tuple {
  const l = Math.min(0.995, lumaRec709Cpu(rgb[0], rgb[1], rgb[2]));
  const inv = 1 / Math.max(1 - l, 1e-4);
  return [rgb[0] * inv, rgb[1] * inv, rgb[2] * inv];
}

/**
 * CPU oracle for 5-tap Catmull-Rom weights at fractional texel offset `f in [0, 1]`.
 * Guarantees partition of unity (`w0 + w12 + w3 === 1`) and negative lobes at
 * `w0, w3` for sub-pixel sharpening.
 */
export function catmullRomWeights1DCpu(f: number): {
  readonly w0: number;
  readonly w12: number;
  readonly w3: number;
  readonly offset12: number;
} {
  const f2 = f * f;
  const f3 = f2 * f;
  const w0 = f2 - 0.5 * (f3 + f);
  const w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
  const w3 = 0.5 * (f3 - f2);
  const w2 = 1.0 - w0 - w1 - w3;
  const w12 = w1 + w2;
  const offset12 = w2 / Math.max(w12, 1e-5);
  return { w0, w12, w3, offset12 };
}

/**
 * CPU oracle for reprojected motion-vector difference disocclusion detection:
 * `ΔV_i = ||(V_i - Π(V_{i-1})) * resolution||_2` (in pixels).
 * Static / smoothly panning pixels yield `0`; disocclusion boundaries and sharp
 * motion reversals exceed `thresholdPx` and smoothly suppress stale history.
 */
export function velocityDisocclusionCpu(args: {
  readonly currVelUv: readonly [number, number];
  readonly prevVelReprojUv: readonly [number, number];
  readonly width: number;
  readonly height: number;
  readonly thresholdPx?: number;
  readonly spanPx?: number;
}): { readonly deltaPx: number; readonly disocclusionFactor: number } {
  const dx = (args.currVelUv[0] - args.prevVelReprojUv[0]) * args.width;
  const dy = (args.currVelUv[1] - args.prevVelReprojUv[1]) * args.height;
  const deltaPx = Math.hypot(dx, dy);
  const threshold = args.thresholdPx ?? 0.75;
  const span = args.spanPx ?? 2.25;
  const disocclusionFactor = clampNum((deltaPx - threshold) / Math.max(span, 1e-4), 0, 1);
  return { deltaPx, disocclusionFactor };
}

export interface TaaBlendInputsCpu {
  readonly currentRgb: Vec3Tuple;
  readonly historyRgb: Vec3Tuple;
  readonly neighborhood3x3: readonly Vec3Tuple[];
  readonly velocityDeltaPx: number;
  readonly velocityReactive: number;
  readonly decalReactive: number;
  readonly transparentAlpha: number;
  readonly refractAlpha: number;
  readonly isHairStrand: boolean;
  readonly speedPx: number;
  readonly renderScale: number;
  readonly historyValid: boolean;
  readonly inBounds: boolean;
  /** Whether projection Halton jitter is active on this frame (defaults to `true`, matching GPU `hasJitter`). */
  readonly hasJitter?: boolean;
}

export interface TaaBlendResultCpu {
  readonly rgb: Vec3Tuple;
  readonly blendWeight: number;
  readonly reactiveMask: number;
  readonly disocclusionFactor: number;
}

/**
 * Full CPU reference oracle for `P15_TemporalOutput` TAA/TAAU resolve.
 * Mirrors the exact GPU blend equation, YCoCg variance clipping, ΔV disocclusion
 * rejection, hair-strand motion protection, and TAAU sub-pixel accumulation.
 */
export function resolveTaaPixelCpu(input: TaaBlendInputsCpu): TaaBlendResultCpu {
  const disocclusionFactor = clampNum((input.velocityDeltaPx - 0.75) / 2.25, 0, 1);
  // Thin hair strands keep sub-pixel AA when static (`speedPx < 0.25`) but
  // rapidly shed history under motion to avoid wispy hair trails.
  const hairReactive = input.isHairStrand
    ? clampNum((input.speedPx - 0.15) * 0.55, 0, 0.85)
    : 0;
  const reactiveMask = clampNum(
    Math.max(
      input.velocityReactive,
      input.decalReactive,
      input.transparentAlpha * 2.5,
      input.refractAlpha * 2.5,
      hairReactive,
    ),
    0,
    1,
  );

  // Tighten variance box under fast motion or ΔV disocclusion; relax slightly
  // on static TAAU pixels so multi-frame Halton samples reconstruct detail.
  const motionTighten = clampNum(input.speedPx * 0.08 + disocclusionFactor * 0.65, 0, 1);
  const gamma = 1.35 - 0.50 * motionTighten;

  const currentTone = karisTonemapCpu(input.currentRgb);
  const historyTone = karisTonemapCpu(input.historyRgb);
  const neighTone = input.neighborhood3x3.map(karisTonemapCpu);
  const clippedTone = varianceClipYCoCgCpu(historyTone, neighTone, gamma);

  // Base history weight: ~0.86 under motion, ~0.91 during TAAU, ramping smoothly
  // up to 0.95 on strictly stationary non-disoccluded pixels to suppress 60 Hz
  // sub-pixel Halton edge shimmer without adding motion ghosting.
  const motionBaseWeight = input.renderScale < 0.99 ? 0.91 : 0.86;
  const hasJitter = input.hasJitter !== false ? 1 : 0;
  const stationaryFactor = clampNum(1 - input.speedPx * 4.0, 0, 1) * (1 - disocclusionFactor) * hasJitter;
  const baseWeight = motionBaseWeight + (0.95 - motionBaseWeight) * stationaryFactor;
  const disoccAtten = 1 - disocclusionFactor * 0.85;
  const reactiveAtten = 1 - reactiveMask * 0.95;
  const speedAtten = clampNum(1 - input.speedPx * 0.015, 0.55, 1);

  const blendWeight = input.historyValid && input.inBounds
    ? clampNum(baseWeight * disoccAtten * reactiveAtten * speedAtten, 0, 0.95)
    : 0;

  const blendedTone: Vec3Tuple = [
    currentTone[0] * (1 - blendWeight) + clippedTone[0] * blendWeight,
    currentTone[1] * (1 - blendWeight) + clippedTone[1] * blendWeight,
    currentTone[2] * (1 - blendWeight) + clippedTone[2] * blendWeight,
  ];
  const rgb = karisUntonemapCpu(blendedTone);
  return { rgb, blendWeight, reactiveMask, disocclusionFactor };
}

// ---------------------------------------------------------------------------
// GPU TSL Helpers
// ---------------------------------------------------------------------------

export function karisTonemapTsl(rgb: TslNode): TslNode {
  const l = max(dot(rgb, vec3(0.2126, 0.7152, 0.0722)), float(0));
  return rgb.div(float(1).add(l));
}

export function karisUntonemapTsl(rgb: TslNode): TslNode {
  const l = clamp(dot(rgb, vec3(0.2126, 0.7152, 0.0722)), float(0), float(0.995));
  return max(rgb.div(max(float(1).sub(l), float(1e-4))), vec3(0));
}

export function rgbToYCoCgTsl(rgb: TslNode): TslNode {
  const y = rgb.r.mul(0.25).add(rgb.g.mul(0.5)).add(rgb.b.mul(0.25));
  const co = rgb.r.sub(rgb.b).mul(0.5);
  const cg = rgb.g.mul(0.5).sub(rgb.r.add(rgb.b).mul(0.25));
  return vec3(y, co, cg);
}

export function ycocgToRgbTsl(ycocg: TslNode): TslNode {
  const tmp = ycocg.x.sub(ycocg.z);
  return vec3(tmp.add(ycocg.y), ycocg.x.add(ycocg.z), tmp.sub(ycocg.y));
}

/**
 * 5-tap Catmull-Rom sharpening filter (Jimenez / Filmic SMAA) for sampling
 * `TemporalHistory` without accumulating bilinear blur.
 */
export function sampleCatmullRom5TapTsl(
  sampleFn: (coord: TslNode) => TslNode,
  coord: TslNode,
  texSize: TslNode,
): TslNode {
  return Fn(() => {
    const invSize = vec2(1, 1).div(max(texSize, vec2(1, 1)));
    const samplePos = coord.mul(texSize);
    const tc1 = floor(samplePos.sub(0.5)).add(0.5);
    const f = samplePos.sub(tc1);
    const f2 = f.mul(f);
    const f3 = f2.mul(f);

    const w0 = f2.sub(f3.add(f).mul(0.5));
    const w1 = f3.mul(1.5).sub(f2.mul(2.5)).add(1.0);
    const w3 = f3.sub(f2).mul(0.5);
    const w2 = vec2(1.0, 1.0).sub(w0).sub(w1).sub(w3);

    const w12 = w1.add(w2);
    const offset12 = w2.div(max(w12, vec2(1e-5, 1e-5)));

    const uv0 = clamp(tc1.sub(1.0).mul(invSize), vec2(0.0005), vec2(0.9995));
    const uv3 = clamp(tc1.add(2.0).mul(invSize), vec2(0.0005), vec2(0.9995));
    const uv12 = clamp(tc1.add(offset12).mul(invSize), vec2(0.0005), vec2(0.9995));

    const cTop = sampleFn(vec2(uv12.x, uv0.y)).rgb;
    const cLeft = sampleFn(vec2(uv0.x, uv12.y)).rgb;
    const cCenter = sampleFn(vec2(uv12.x, uv12.y)).rgb;
    const cRight = sampleFn(vec2(uv3.x, uv12.y)).rgb;
    const cBottom = sampleFn(vec2(uv12.x, uv3.y)).rgb;

    const wTop = w12.x.mul(w0.y);
    const wLeft = w0.x.mul(w12.y);
    const wCenter = w12.x.mul(w12.y);
    const wRight = w3.x.mul(w12.y);
    const wBottom = w12.x.mul(w3.y);

    const sumW = max(wTop.add(wLeft).add(wCenter).add(wRight).add(wBottom), float(1e-4));
    const result = cTop.mul(wTop)
      .add(cLeft.mul(wLeft))
      .add(cCenter.mul(wCenter))
      .add(cRight.mul(wRight))
      .add(cBottom.mul(wBottom))
      .div(sumW);
    return max(result, vec3(0));
  })();
}

/**
 * TSL Salvi 2016 YCoCg ray-towards-mean variance box clip.
 */
export function clipYCoCgVarianceTsl(
  historyToneRgb: TslNode,
  m1: TslNode,
  m2: TslNode,
  gamma: TslNode,
): TslNode {
  const mu = m1.mul(1 / 9);
  const rawSigma = sqrt(max(m2.mul(1 / 9).sub(mu.mul(mu)), vec3(1e-8)));
  const weberFloor = vec3(
    abs(mu.x).mul(0.04).add(0.002),
    abs(mu.y).mul(0.04).add(0.001),
    abs(mu.z).mul(0.04).add(0.001),
  );
  const sigma = max(rawSigma, weberFloor);
  const ext = max(sigma.mul(gamma), vec3(1e-5));
  const histY = rgbToYCoCgTsl(historyToneRgb);
  const delta = histY.sub(mu);
  const units = abs(delta).div(ext);
  const maxUnit = max(max(units.x, units.y), max(units.z, float(1)));
  const clippedY = mu.add(delta.div(maxUnit));
  return max(ycocgToRgbTsl(clippedY), vec3(0));
}

/**
 * TSL twin of `velocityDisocclusionCpu`: measures pixel-space motion delta
 * `||V_i - Π(V_{i-1})||` and maps it to `[0, 1]` disocclusion rejection.
 */
export function velocityDisocclusionTsl(
  currVelUv: TslNode,
  prevVelReprojUv: TslNode,
  resolution: TslNode,
): TslNode {
  const deltaPx = length(currVelUv.sub(prevVelReprojUv).mul(resolution));
  return clamp(deltaPx.sub(0.75).div(2.25), 0, 1);
}

export { rgbToYCoCgCpu, ycocgToRgbCpu };
