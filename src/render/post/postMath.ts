/**
 * §8.2 — Scene-Linear HDR Post-Processing CPU Physics & Reference Oracles.
 *
 * Covers:
 *  - Auto Exposure: 64-bin log2-luminance histogram + trimmed percentile
 *    average + asymmetric eye adaptation (fast bright adapt, slower dark adapt);
 *  - Bloom: Karis 2014 anti-firefly luminance weight + soft-knee prefilter +
 *    Jimenez 13-tap downsample & 3×3 Tent upsample energy bounds;
 *  - Depth of Field: thin-lens physical signed Circle-of-Confusion (CoC) with
 *    foreground/background layer separation & optical-depth transmittance modulation;
 *  - Motion Blur: Jimenez tile max-velocity dilation + McGuire soft depth
 *    comparison + next-frame sampling importance feedback.
 */

import { clampNum, lumaRec709Cpu } from '../reconstruction/jointBilateralUpsample.js';

export const AUTO_EXPOSURE_BINS = 64;
export const AUTO_EXPOSURE_MIN_LOG2 = -8.0;
export const AUTO_EXPOSURE_MAX_LOG2 = 8.0;
export const AUTO_EXPOSURE_LOG2_RANGE = AUTO_EXPOSURE_MAX_LOG2 - AUTO_EXPOSURE_MIN_LOG2;

export type Vec3 = readonly [number, number, number];

export function luminanceLinearCpu(rgb: Vec3): number {
  return lumaRec709Cpu(rgb[0], rgb[1], rgb[2]);
}

/** Map linear scene luminance into `[0, AUTO_EXPOSURE_BINS - 1]` (bin 0 = dark/sky). */
export function luminanceToHistogramBinCpu(luma: number): number {
  if (!Number.isFinite(luma) || luma < 1e-4) return 0;
  const logL = Math.log2(luma);
  const norm = clampNum((logL - AUTO_EXPOSURE_MIN_LOG2) / AUTO_EXPOSURE_LOG2_RANGE, 0, 1);
  return Math.min(AUTO_EXPOSURE_BINS - 1, Math.max(1, Math.floor(norm * (AUTO_EXPOSURE_BINS - 2) + 1)));
}

export interface AutoExposureOracleResult {
  readonly avgLuminance: number;
  readonly targetExposure: number;
  readonly adaptedExposure: number;
  readonly activePixels: number;
}

/**
 * CPU oracle matching the GPU `P16a_AutoExposure` 64-bin histogram reduction.
 * Trims bottom `lowPct` and top `highPct` outliers, computes weighted geometric
 * mean luminance, derives `targetExposure = clamp(keyValue / avgLuma, minExp, maxExp)`,
 * and applies asymmetric temporal eye adaptation.
 */
export function evaluateAutoExposureHistogramCpu(args: {
  readonly bins: readonly number[];
  readonly prevExposure: number;
  readonly dtSeconds: number;
  readonly keyValue?: number;
  readonly minExposure?: number;
  readonly maxExposure?: number;
  readonly lowPercentile?: number;
  readonly highPercentile?: number;
}): AutoExposureOracleResult {
  const keyValue = args.keyValue ?? 0.18;
  const minExp = args.minExposure ?? 0.15;
  const maxExp = args.maxExposure ?? 6.0;
  const lowPct = args.lowPercentile ?? 0.10;
  const highPct = args.highPercentile ?? 0.95;

  let activePixels = 0;
  for (let i = 1; i < AUTO_EXPOSURE_BINS; i += 1) {
    activePixels += Math.max(0, args.bins[i] ?? 0);
  }
  if (activePixels <= 0) {
    const target = 1.0;
    const adapted = adaptExposureCpu(args.prevExposure, target, args.dtSeconds);
    return { avgLuminance: keyValue, targetExposure: target, adaptedExposure: adapted, activePixels: 0 };
  }

  const lowCount = activePixels * lowPct;
  const highCount = activePixels * highPct;
  let running = 0;
  let weightedLogSum = 0;
  let weightedCount = 0;

  for (let i = 1; i < AUTO_EXPOSURE_BINS; i += 1) {
    const c = Math.max(0, args.bins[i] ?? 0);
    const binStart = running;
    const binEnd = running + c;
    running = binEnd;
    const lo = Math.max(binStart, lowCount);
    const hi = Math.min(binEnd, highCount);
    const keep = Math.max(0, hi - lo);
    if (keep > 0) {
      // Bin `i in [1, BINS-2]` spans `[(i-1)/(BINS-2), i/(BINS-2))` and bin `BINS-1`
      // saturates at `norm = 1.0`, matching `luminanceToHistogramBinCpu`.
      const norm = Math.min(1, (i - 0.5) / (AUTO_EXPOSURE_BINS - 2));
      const binLog2 = AUTO_EXPOSURE_MIN_LOG2 + norm * AUTO_EXPOSURE_LOG2_RANGE;
      weightedLogSum += binLog2 * keep;
      weightedCount += keep;
    }
  }

  const avgLog2 = weightedCount > 0 ? weightedLogSum / weightedCount : Math.log2(keyValue);
  const avgLuminance = Math.pow(2, avgLog2);
  const targetExposure = clampNum(keyValue / Math.max(avgLuminance, 1e-3), minExp, maxExp);
  const adaptedExposure = adaptExposureCpu(args.prevExposure, targetExposure, args.dtSeconds);
  return { avgLuminance, targetExposure, adaptedExposure, activePixels };
}

/** Asymmetric human eye adaptation: bright adaptation is faster than dark adaptation. */
export function adaptExposureCpu(
  prevExposure: number,
  targetExposure: number,
  dtSeconds: number,
  speedUp = 3.0,
  speedDown = 1.2,
): number {
  const rate = targetExposure < prevExposure ? speedUp : speedDown;
  const factor = 1 - Math.exp(-Math.max(0, dtSeconds) * rate);
  return prevExposure + (targetExposure - prevExposure) * factor;
}

/**
 * Karis 2014 anti-firefly soft-knee Bloom prefilter (CPU oracle).
 * Single-pixel specular spikes receive reduced Karis weight `1 / (1 + luma)`
 * so bright sub-pixel glints cannot explode into unstable flickering halos.
 */
export function karisBloomPrefilterCpu(
  samples: readonly Vec3[],
  threshold = 1.0,
  knee = 0.5,
): Vec3 {
  let r = 0;
  let g = 0;
  let b = 0;
  let wSum = 0;
  for (const s of samples) {
    const br = Math.max(s[0], s[1], s[2]);
    const soft = clampNum(br - threshold + knee, 0, 2 * knee);
    const softContrib = (soft * soft) / Math.max(4 * knee, 1e-5);
    const contrib = Math.max(softContrib, br - threshold) / Math.max(br, 1e-5);
    const filtered: Vec3 = [
      Math.max(0, s[0] * contrib),
      Math.max(0, s[1] * contrib),
      Math.max(0, s[2] * contrib),
    ];
    const karisW = 1 / (1 + luminanceLinearCpu(filtered));
    r += filtered[0] * karisW;
    g += filtered[1] * karisW;
    b += filtered[2] * karisW;
    wSum += karisW;
  }
  if (wSum <= 1e-6) return [0, 0, 0];
  return [r / wSum, g / wSum, b / wSum];
}

/**
 * Physical thin-lens signed Circle-of-Confusion (CoC) radius in pixels.
 *  - `signedCoc < 0`: near foreground (`depth < focusDistance`);
 *  - `signedCoc == 0`: exact focus plane (`depth == focusDistance`);
 *  - `signedCoc > 0`: far background (`depth > focusDistance`).
 * Optical transmittance (`transmittance < 1`) modulates effective CoC to reflect
 * transparent media optical depth.
 */
export function thinLensSignedCocPxCpu(args: {
  readonly depthMeters: number;
  readonly focusDistanceMeters: number;
  readonly focalLengthMeters?: number;
  readonly apertureFStop?: number;
  readonly sensorHeightMeters?: number;
  readonly viewportHeightPx: number;
  readonly maxCocPx?: number;
  readonly opticalTransmittance?: number;
}): number {
  const z = Math.max(0.05, args.depthMeters);
  const s1 = Math.max(0.2, args.focusDistanceMeters);
  const f = args.focalLengthMeters ?? 0.050; // 50mm standard lens
  const n = Math.max(1.0, args.apertureFStop ?? 2.8);
  const sensorH = args.sensorHeightMeters ?? 0.024; // 35mm full-frame height
  const maxCoc = args.maxCocPx ?? 18;
  const opticalMod = 0.85 + 0.15 * clampNum(args.opticalTransmittance ?? 1, 0, 1);

  const cocMeters = ((f * f) / (n * Math.max(s1 - f, 0.05))) * ((z - s1) / z);
  const cocPx = (cocMeters / sensorH) * args.viewportHeightPx * opticalMod;
  return clampNum(cocPx, -maxCoc, maxCoc);
}

/**
 * McGuire / Jimenez soft depth comparison for depth-aware Motion Blur & DOF:
 * returns `1` when `za` is safely in front of `zb`, smoothly ramping over `extent`.
 */
export function softDepthCompareCpu(za: number, zb: number, extent = 0.08): number {
  return clampNum(1 - (za - zb) / Math.max(extent, 1e-4), 0, 1);
}

/**
 * Next-frame importance feedback derived from DOF CoC + Motion Blur speed:
 * sharp in-focus static pixels keep `1.0` full sampling priority; heavily
 * defocused or fast-blurred regions smoothly reduce secondary ray priority
 * down to `minImportance` (`0.35`).
 */
export function postImportanceFeedbackCpu(
  absCocPx: number,
  motionSpeedPx: number,
  maxCocPx = 18,
  maxBlurPx = 24,
  minImportance = 0.35,
): number {
  const dofBlur = clampNum(absCocPx / Math.max(maxCocPx, 1e-4), 0, 1);
  const motBlur = clampNum(motionSpeedPx / Math.max(maxBlurPx, 1e-4), 0, 1);
  const blurLevel = Math.max(dofBlur, motBlur);
  return clampNum(1 - blurLevel * (1 - minImportance), minImportance, 1);
}

export { clampNum };
