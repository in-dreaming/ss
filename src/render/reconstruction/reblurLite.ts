/**
 * §8.4 — REBLUR-Lite Temporal-Spatial Denoising Primitives (CPU Oracle + TSL).
 *
 * Implements the four high-ROI mechanisms distilled from NVIDIA NRD REBLUR:
 *  1. **Dual fast/slow anti-lag luminance history**: compares fast-reacting
 *     current signal against slow-accumulated history with a deadzone so
 *     static IGN noise keeps full history weight while sudden light steps /
 *     disocclusions drop lag rapidly.
 *  2. **History-age-aware À-Trous luminance edge-stopping relaxation**: newly
 *     disoccluded pixels (`age ≈ 0`) widen `phi_luma` by up to `3.0×` to blur
 *     out raw Monte Carlo variance immediately, tightening back to `1.0×` as
 *     temporal confidence matures (`age → 1`).
 *  3. **Hit-distance-guided specular spatial filter radius**: keeps mirror
 *     contact reflections (`hitDistance → 0`) razor sharp even at moderate
 *     roughness while scaling the spatial reuse lobe smoothly with both
 *     `roughness` and `hitDistance`.
 *  4. **Geometry/lighting history decoupling**: pure geometric AO / bent normal
 *     stays immune to `lightingRevision` resets while radiance history responds
 *     immediately to light-step changes.
 */
import { clampNum } from './jointBilateralUpsample.js';
import {
  abs,
  clamp,
  float,
  max,
  mix,
  type TslNode,
} from '../../platform/three/tsl.js';

export interface ReblurAntiLagResult {
  readonly effectiveAlpha: number;
  readonly lagFactor: number;
  readonly fastHistoryLuma: number;
}

/**
 * CPU oracle for REBLUR-lite dual fast/slow anti-lag attenuation.
 *
 * `fastLuma` tracks a short horizon (~2–3 frames) while `slowLuma` is the
 * reprojected long-horizon history. When the relative discrepancy exceeds
 * `deadzone`, `lagFactor` rises smoothly to attenuate `baseAlpha`, cutting
 * trailing ghosts during moving lights or sudden step transitions without
 * destabilising static scenes.
 */
export function reblurAntiLagWeightCpu(args: {
  readonly currentLuma: number;
  readonly slowHistoryLuma: number;
  readonly baseAlpha: number;
  readonly deadzone?: number;
  readonly sensitivity?: number;
  readonly fastAlpha?: number;
}): ReblurAntiLagResult {
  const deadzone = args.deadzone ?? 0.08;
  const sensitivity = args.sensitivity ?? 0.28;
  const fastAlpha = clampNum(args.fastAlpha ?? 0.35, 0, 0.8);
  const fastHistoryLuma = args.currentLuma * (1 - fastAlpha) + args.slowHistoryLuma * fastAlpha;
  const denom = Math.max(fastHistoryLuma, args.slowHistoryLuma, 0.015);
  const relDelta = Math.abs(fastHistoryLuma - args.slowHistoryLuma) / denom;
  const lagFactor = clampNum((relDelta - deadzone) / Math.max(sensitivity, 1e-4), 0, 1);
  // Attenuate up to 75% of history weight on strong real lighting changes.
  const effectiveAlpha = clampNum(args.baseAlpha * (1 - lagFactor * 0.75), 0, 0.96);
  return { effectiveAlpha, lagFactor, fastHistoryLuma };
}

/**
 * CPU oracle for history-age-aware À-Trous luminance edge-stopping relaxation.
 * `ageNorm` in `[0, 1]`: `0` = brand-new disoccluded pixel, `1` = converged.
 */
export function reblurAgeRelaxedLumaPhiCpu(ageNorm: number, basePhi = 0.35): number {
  const age = clampNum(ageNorm, 0, 1);
  // Fresh pixels relax luminance edge-stopping 3× so spatial passes kill noise
  // immediately; converged pixels tighten to 1× to preserve crisp lighting edges.
  const relax = 1 + (1 - age) * 2.0;
  return basePhi * relax;
}

/**
 * CPU oracle for hit-distance-guided specular filter kernel radius (`px`).
 * Mirrors NVIDIA REBLUR: contact reflections (`hitDistance → 0`) collapse the
 * spatial reuse radius toward `0` so reflected contact bases stay crisp.
 */
export function hitDistanceFilterRadiusCpu(
  hitDistance: number,
  roughness: number,
  maxSpreadPx = 2.5,
): number {
  const r = clampNum(roughness, 0, 1);
  const roughSpread = clampNum((r - 0.06) * 3.2, 0, maxSpreadPx);
  const distScale = smoothstepCpu(0.05, 1.8, Math.max(0, hitDistance));
  // Keep a small minimum floor (`0.22`) on very rough surfaces so noise never
  // locks up completely when hit distance is unavailable.
  const floorScale = r > 0.35 ? 0.22 : 0.08;
  return roughSpread * (floorScale + (1 - floorScale) * distScale);
}

/**
 * TSL twin of `reblurAntiLagWeightCpu`: computes anti-lag attenuation factor
 * in `[0, 1]` from current denoised luminance, reprojected slow history
 * luminance, and (when provided) the true cross-frame 2–3 frame fast history
 * luminance (`transport:GIFastHistory`).
 */
export function reblurDualHistoryTsl(
  currentLuma: TslNode,
  slowHistoryLuma: TslNode,
  prevFastHistoryLuma: TslNode,
  historyValid: TslNode,
  deadzone = 0.08,
  sensitivity = 0.28,
): { readonly antiLag: TslNode; readonly nextFastLuma: TslNode } {
  // True cross-frame short-horizon EMA (~2.5 frames): filters out 1-frame IGN
  // spikes while tracking genuine lighting steps far faster than the slow
  // 16–32 frame GI history.
  const nextFastLuma = mix(
    currentLuma,
    mix(currentLuma, prevFastHistoryLuma, float(0.55)),
    historyValid,
  );
  const denom = max(max(nextFastLuma, slowHistoryLuma), float(0.015));
  const relDelta = abs(nextFastLuma.sub(slowHistoryLuma)).div(denom);
  const antiLag = clamp(relDelta.sub(deadzone).div(sensitivity), 0, 1).mul(historyValid);
  return { antiLag, nextFastLuma };
}

/**
 * Convenience single-call anti-lag helper (used when no separate fast-history
 * buffer exists, e.g. specular resolve).
 */
export function reblurAntiLagFactorTsl(
  currentLuma: TslNode,
  slowHistoryLuma: TslNode,
  deadzone = 0.08,
  sensitivity = 0.28,
): TslNode {
  const denom = max(max(currentLuma, slowHistoryLuma), float(0.015));
  const relDelta = abs(currentLuma.sub(slowHistoryLuma)).div(denom);
  return clamp(relDelta.sub(deadzone).div(sensitivity), 0, 1);
}

/**
 * TSL twin of `reblurAgeRelaxedLumaPhiCpu`: widens luminance edge-stopping
 * tolerance when `ageNorm` (normalized temporal confidence in `[0, 1]`) is low.
 */
export function reblurAgeRelaxedLumaPhiTsl(ageNorm: TslNode, basePhi = 0.35): TslNode {
  const age = clamp(ageNorm, 0, 1);
  return float(basePhi).mul(float(1).add(float(1).sub(age).mul(2.0)));
}

/**
 * TSL twin of `hitDistanceFilterRadiusCpu`: scales specular spatial reuse
 * spread by roughness AND hit distance so contact reflections remain sharp.
 */
export function hitDistanceFilterRadiusTsl(
  hitDistance: TslNode,
  roughness: TslNode,
  maxSpreadPx = 2.5,
): TslNode {
  const roughSpread = clamp(roughness.sub(0.06).mul(3.2), 0, maxSpreadPx);
  const t = clamp(max(hitDistance, float(0)).sub(0.05).div(1.75), 0, 1);
  const distScale = t.mul(t).mul(float(3).sub(t.mul(2)));
  const floorScale = mix(float(0.08), float(0.22), clamp(roughness.sub(0.25).mul(4), 0, 1));
  return roughSpread.mul(mix(floorScale, float(1), distScale));
}

export { clampNum };

function smoothstepCpu(edge0: number, edge1: number, x: number): number {
  const t = clampNum((x - edge0) / Math.max(edge1 - edge0, 1e-6), 0, 1);
  return t * t * (3 - 2 * t);
}
