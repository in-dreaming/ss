import type { Milestone } from '../contracts/index.js';

/**
 * §9.3 / Doc §13.5 Image Quality Metrics & Milestone Gate Engine.
 *
 * Pure, deterministic CPU reference implementation shared between unit tests,
 * runtime benchmark exports and the offline path-traced reference gate harness.
 */

/** Exact CPU twin of `acesGamma` in `src/platform/three/tsl.ts`. */
export function acesGammaScalar(linear: number): number {
  const x = Math.max(0, Number.isFinite(linear) ? linear : 0);
  const aces = Math.max(0, Math.min(1, (x * (2 * x + 0.03)) / (x * (2 * x + 0.59) + 0.14)));
  return aces ** (1 / 2.2);
}

/**
 * Apply the fixed ACES+gamma output transform to packed RGBA Float32 linear HDR
 * data, returning packed RGB float values in `[0, 1]` (length = width * height * 3).
 */
export function tonemapLinearRgbaToRgb(
  rgba: Float32Array,
  width: number,
  height: number,
  exposureScale = 1,
): Float32Array {
  const count = width * height;
  const out = new Float32Array(count * 3);
  for (let i = 0; i < count; i += 1) {
    const src = i * 4;
    const dst = i * 3;
    out[dst] = acesGammaScalar((rgba[src] ?? 0) * exposureScale);
    out[dst + 1] = acesGammaScalar((rgba[src + 1] ?? 0) * exposureScale);
    out[dst + 2] = acesGammaScalar((rgba[src + 2] ?? 0) * exposureScale);
  }
  return out;
}

export interface LinearErrorMetrics {
  readonly smape: number;
  readonly relativeError: number;
  readonly mae: number;
  readonly rmse: number;
  readonly pixelCount: number;
  readonly darkRegionEpsilon: number;
}

export interface MetricOptions {
  /**
   * Explicit dark-region epsilon (Doc §13.5: "任一相对误差指标都写明 dark-region
   * epsilon，避免黑场比值失真"). Default = 0.01 linear radiance units.
   */
  readonly darkRegionEpsilon?: number | undefined;
  /** Optional binary pixel mask (1 = include, 0 = exclude); length = width * height. */
  readonly mask?: Uint8Array | undefined;
  /** Channel stride of input arrays: 4 for RGBA, 3 for RGB. Default = 4. */
  readonly stride?: 3 | 4 | undefined;
}

/**
 * Compute linear-HDR SMAPE, relative error, MAE and RMSE between two linear buffers.
 *   SMAPE(A, B; eps) = mean( |A - B| / (0.5 * (|A| + |B|) + eps) )  in [0, 2]
 * Using `0.5 * (|A| + |B|) + eps` ensures `darkRegionEpsilon` has exact linear
 * radiance units matching the offline Blender Cycles validator.
 */
export function computeLinearSmape(
  rendered: Float32Array,
  reference: Float32Array,
  options: MetricOptions = {},
): LinearErrorMetrics {
  const eps = options.darkRegionEpsilon ?? 0.01;
  const stride = options.stride ?? 4;
  const totalPixels = Math.min(
    Math.floor(rendered.length / stride),
    Math.floor(reference.length / stride),
  );
  const mask = options.mask;

  let smapeSum = 0;
  let relSum = 0;
  let maeSum = 0;
  let mseSum = 0;
  let count = 0;

  for (let i = 0; i < totalPixels; i += 1) {
    if (mask && (mask[i] ?? 0) === 0) continue;
    const base = i * stride;
    let pSmape = 0;
    let pRel = 0;
    let pMae = 0;
    let pMse = 0;
    for (let c = 0; c < 3; c += 1) {
      const a = Math.max(0, Number.isFinite(rendered[base + c]!) ? rendered[base + c]! : 0);
      const b = Math.max(0, Number.isFinite(reference[base + c]!) ? reference[base + c]! : 0);
      const diff = Math.abs(a - b);
      pSmape += diff / (0.5 * (a + b) + eps);
      pRel += diff / (b + eps);
      pMae += diff;
      pMse += diff * diff;
    }
    smapeSum += pSmape / 3;
    relSum += pRel / 3;
    maeSum += pMae / 3;
    mseSum += pMse / 3;
    count += 1;
  }

  const denom = Math.max(1, count);
  return {
    smape: smapeSum / denom,
    relativeError: relSum / denom,
    mae: maeSum / denom,
    rmse: Math.sqrt(mseSum / denom),
    pixelCount: count,
    darkRegionEpsilon: eps,
  };
}

export interface SsimMetrics {
  readonly ssim: number;
  readonly ssimR: number;
  readonly ssimG: number;
  readonly ssimB: number;
  readonly validWindows: number;
}

/**
 * Windowed SSIM (Wang et al. 2004) over tone-mapped `[0, 1]` RGB images
 * (stride = 3). Evaluates non-overlapping/strided 8x8 windows for fast,
 * deterministic exactness on both full-frame and problem-ROI masks.
 */
export function computeSsim(
  rgbA: Float32Array,
  rgbB: Float32Array,
  width: number,
  height: number,
  options: { readonly windowSize?: number | undefined; readonly mask?: Uint8Array | undefined } = {},
): SsimMetrics {
  const win = Math.max(2, options.windowSize ?? 8);
  const step = Math.max(2, Math.floor(win / 2));
  const mask = options.mask;
  const C1 = 0.01 * 0.01;
  const C2 = 0.03 * 0.03;

  let sumLuma = 0;
  let sumR = 0;
  let sumG = 0;
  let sumB = 0;
  let validWindows = 0;

  const channelSsim = (
    a: Float32Array,
    b: Float32Array,
    x0: number,
    y0: number,
    channel: number | 'luma',
  ): number => {
    let muA = 0;
    let muB = 0;
    let n = 0;
    for (let dy = 0; dy < win; dy += 1) {
      const y = y0 + dy;
      if (y >= height) continue;
      for (let dx = 0; dx < win; dx += 1) {
        const x = x0 + dx;
        if (x >= width) continue;
        const idx = y * width + x;
        if (mask && (mask[idx] ?? 0) === 0) continue;
        const k = idx * 3;
        const va = channel === 'luma'
          ? 0.2126 * a[k]! + 0.7152 * a[k + 1]! + 0.0722 * a[k + 2]!
          : a[k + channel]!;
        const vb = channel === 'luma'
          ? 0.2126 * b[k]! + 0.7152 * b[k + 1]! + 0.0722 * b[k + 2]!
          : b[k + channel]!;
        muA += va;
        muB += vb;
        n += 1;
      }
    }
    if (n === 0) return Number.NaN;
    muA /= n;
    muB /= n;

    let varA = 0;
    let varB = 0;
    let covAB = 0;
    for (let dy = 0; dy < win; dy += 1) {
      const y = y0 + dy;
      if (y >= height) continue;
      for (let dx = 0; dx < win; dx += 1) {
        const x = x0 + dx;
        if (x >= width) continue;
        const idx = y * width + x;
        if (mask && (mask[idx] ?? 0) === 0) continue;
        const k = idx * 3;
        const va = channel === 'luma'
          ? 0.2126 * a[k]! + 0.7152 * a[k + 1]! + 0.0722 * a[k + 2]!
          : a[k + channel]!;
        const vb = channel === 'luma'
          ? 0.2126 * b[k]! + 0.7152 * b[k + 1]! + 0.0722 * b[k + 2]!
          : b[k + channel]!;
        const da = va - muA;
        const db = vb - muB;
        varA += da * da;
        varB += db * db;
        covAB += da * db;
      }
    }
    const denom = Math.max(1, n - 1);
    varA /= denom;
    varB /= denom;
    covAB /= denom;
    return ((2 * muA * muB + C1) * (2 * covAB + C2))
      / ((muA * muA + muB * muB + C1) * (varA + varB + C2));
  };

  for (let y0 = 0; y0 + win <= height; y0 += step) {
    for (let x0 = 0; x0 + win <= width; x0 += step) {
      const sL = channelSsim(rgbA, rgbB, x0, y0, 'luma');
      if (Number.isNaN(sL)) continue;
      sumLuma += sL;
      sumR += channelSsim(rgbA, rgbB, x0, y0, 0);
      sumG += channelSsim(rgbA, rgbB, x0, y0, 1);
      sumB += channelSsim(rgbA, rgbB, x0, y0, 2);
      validWindows += 1;
    }
  }

  const denom = Math.max(1, validWindows);
  return {
    ssim: sumLuma / denom,
    ssimR: sumR / denom,
    ssimG: sumG / denom,
    ssimB: sumB / denom,
    validWindows,
  };
}

export interface StepConvergenceMetrics {
  /** Number of frames after step to reach and STAY within 10% of the step delta (90% settled). */
  readonly t90Frames: number | null;
  /** Number of frames after step to reach and STAY within 5% of the step delta (95% settled). */
  readonly t95Frames: number | null;
  /** Final relative error vs target steady state. */
  readonly finalResidual: number;
  /** True if the step response moves monotonically toward target within `tolerance`. */
  readonly monotonic: boolean;
}

/**
 * Doc §13.5 dynamic response metric: compute 90% and 95% convergence frame counts
 * for a step from `baseline` to `target` over a per-frame ROI measurement series.
 * Frame `series[0]` is the first frame AFTER the step trigger (offset 0).
 */
export function computeStepConvergence(
  series: readonly number[],
  baseline: number,
  target: number,
  monotonicTolerance = 1e-4,
): StepConvergenceMetrics {
  const delta = target - baseline;
  const absDelta = Math.abs(delta);
  if (series.length === 0 || absDelta < 1e-7) {
    return { t90Frames: 0, t95Frames: 0, finalResidual: 0, monotonic: true };
  }
  const sign = delta > 0 ? 1 : -1;
  let monotonic = true;
  for (let i = 1; i < series.length; i += 1) {
    const stepMove = (series[i]! - series[i - 1]!) * sign;
    if (stepMove < -monotonicTolerance) {
      monotonic = false;
      break;
    }
  }

  const findSettledFrame = (thresholdFrac: number): number | null => {
    const limit = absDelta * (1 - thresholdFrac);
    for (let i = 0; i < series.length; i += 1) {
      let allWithin = true;
      for (let j = i; j < series.length; j += 1) {
        if (Math.abs(series[j]! - target) > limit + 1e-9) {
          allWithin = false;
          break;
        }
      }
      if (allWithin) return i + 1;
    }
    return null;
  };

  const finalVal = series[series.length - 1]!;
  return {
    t90Frames: findSettledFrame(0.9),
    t95Frames: findSettledFrame(0.95),
    finalResidual: Math.abs(finalVal - target) / absDelta,
    monotonic,
  };
}

export interface QualityGateCaseResult {
  readonly id: string;
  readonly milestone: Milestone;
  readonly passed: boolean;
  readonly smape?: number | null | undefined;
  readonly ssim?: number | null | undefined;
  readonly t90Frames?: number | null | undefined;
  readonly t95Frames?: number | null | undefined;
  readonly note: string;
}

export interface MilestoneGateVerdict {
  readonly milestone: Milestone;
  readonly status: 'passed' | 'failed' | 'partial';
  readonly passedCases: number;
  readonly totalCases: number;
  readonly note: string;
}

export interface GateEvaluationSummary {
  readonly gates: Record<Milestone, MilestoneGateVerdict>;
  readonly goSignal: boolean;
}

/**
 * Evaluate Doc §15.3 M0–M5 milestone quality gates from measured case verdicts.
 * `goSignal` becomes `true` ONLY when every milestone M0–M5 has >= 1 case AND
 * every case across M0–M5 passes.
 */
export function evaluateMilestoneGates(
  cases: readonly QualityGateCaseResult[],
): GateEvaluationSummary {
  const milestones: readonly Milestone[] = ['M0', 'M1', 'M2', 'M3', 'M4', 'M5'];
  const gates = {} as Record<Milestone, MilestoneGateVerdict>;
  let allPassed = true;

  for (const m of milestones) {
    const list = cases.filter((c) => c.milestone === m);
    const passedCases = list.filter((c) => c.passed).length;
    const totalCases = list.length;
    const status: 'passed' | 'failed' | 'partial' =
      totalCases === 0 ? 'partial' : passedCases === totalCases ? 'passed' : 'failed';
    if (status !== 'passed') allPassed = false;
    gates[m] = {
      milestone: m,
      status,
      passedCases,
      totalCases,
      note: totalCases === 0
        ? `no evaluated cases for ${m}`
        : `${passedCases}/${totalCases} cases passed (${list.map((c) => `${c.id}:${c.passed ? 'PASS' : 'FAIL'}`).join(', ')})`,
    };
  }

  return { gates, goSignal: allPassed };
}
