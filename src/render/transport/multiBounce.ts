/**
 * §2.3 — Controlled multi-bounce diffuse feedback.
 *
 * `L_source = L_e + rho/pi * (E_direct + w_valid * E_indirect,t-1)`.
 *
 * The GPU path (`P06_Source`) uses exactly `feedbackGain()` below. The gain is
 * bounded strictly below 1/pi * maxAlbedo * maxConfidence, so the geometric
 * series converges for ANY constant input, a black field stays exactly black,
 * and a light-off step decays monotonically. No per-frame hard clamp is used
 * to hide a divergent recurrence.
 */
import type { Vec3 } from './sh2.js';

export const MULTI_BOUNCE_MAX_ALBEDO = 0.92;
export const MULTI_BOUNCE_MAX_CONFIDENCE = 0.75;
export const MULTI_BOUNCE_MAX_GAIN =
  (MULTI_BOUNCE_MAX_ALBEDO * MULTI_BOUNCE_MAX_CONFIDENCE) / Math.PI;

const clamp01 = (x: number): number => Math.min(1, Math.max(0, x));
const scale3 = (c: Vec3, s: number): Vec3 => [c[0] * s, c[1] * s, c[2] * s];
const add3 = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];

/** Geometric-series gain of one feedback bounce. Never reaches 1. */
export function feedbackGain(
  albedo: number,
  confidence: number,
  enabled = true,
): number {
  if (!enabled) return 0;
  const rho = Math.min(MULTI_BOUNCE_MAX_ALBEDO, Math.max(0, albedo));
  const w = Math.min(MULTI_BOUNCE_MAX_CONFIDENCE, Math.max(0, confidence));
  return Math.min(MULTI_BOUNCE_MAX_GAIN, (rho * w) / Math.PI);
}

/**
 * Per-channel chromatic diffuse feedback gain (`kD = albedo * (1 - metallic)`).
 * Preserves surface colour absorption across bounces (a pure red wall only
 * re-emits red) and zeroes metallic surfaces, while keeping every channel
 * strictly bounded below `MULTI_BOUNCE_MAX_GAIN < 1`.
 */
export function feedbackGainRgb(
  albedo: Vec3,
  metallic: number,
  confidence: number,
  enabled = true,
): Vec3 {
  const kdScale = 1 - clamp01(metallic);
  return [
    feedbackGain(albedo[0] * kdScale, confidence, enabled),
    feedbackGain(albedo[1] * kdScale, confidence, enabled),
    feedbackGain(albedo[2] * kdScale, confidence, enabled),
  ];
}

/** Confidence from shared visibility + history validity + lighting revision. */
export function confidenceFromVisibility(
  ao: number,
  validity: number,
  historyValid: number,
  lightingRevisionChanged = false,
): number {
  if (lightingRevisionChanged || historyValid <= 0) return 0;
  // A heavily occluded surface has less reliable indirect history.
  return clamp01(validity) * clamp01(0.35 + 0.65 * clamp01(ao));
}

export function multiBounceSource(
  directIrradiance: Vec3,
  emission: Vec3,
  previousIndirect: Vec3,
  gain: number,
): Vec3 {
  return add3(add3(directIrradiance, emission), scale3(previousIndirect, Math.max(0, gain)));
}

/** Analytic upper bound of the converged field (used by the T15 gate). */
export function steadyStateBound(directIrradiance: Vec3, gain: number): Vec3 {
  if (gain >= 1) return [Number.POSITIVE_INFINITY, Number.POSITIVE_INFINITY, Number.POSITIVE_INFINITY];
  return scale3(directIrradiance, 1 / (1 - gain));
}

/**
 * CPU recurrence oracle including the short-history filter used by `P07b`.
 * `historyAlpha` is derived from `transport.historyMaxFrames`.
 */
export function simulateMultiBounce(
  directSequence: readonly Vec3[],
  gain: number,
  historyAlpha: number,
  initial: Vec3 = [0, 0, 0],
): Vec3[] {
  let history = initial;
  const out: Vec3[] = [];
  for (const direct of directSequence) {
    const source = multiBounceSource(direct, [0, 0, 0], history, gain);
    // P07b: exponential blend between the noisy current sample and history.
    history = add3(scale3(source, 1 - clamp01(historyAlpha)), scale3(history, clamp01(historyAlpha)));
    out.push(history);
  }
  return out;
}

/** True when a light-off step produces a strictly non-increasing, converging series. */
export function isMonotoneDecay(series: readonly Vec3[], tolerance = 1e-6): boolean {
  if (series.length < 2) return false;
  const channel = (v: Vec3): number => v[0] + v[1] + v[2];
  for (let i = 1; i < series.length; i += 1) {
    if (channel(series[i]!) > channel(series[i - 1]!) + tolerance) return false;
  }
  return channel(series[series.length - 1]!) <= channel(series[0]!) + tolerance;
}

/** Energy invariant: a black input field must never self-illuminate. */
export function isBlackFieldStable(series: readonly Vec3[]): boolean {
  return series.every((v) => v.every((c) => Math.abs(c) < 1e-9));
}
