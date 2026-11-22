/**
 * §2.6 — Finite incremental screen inputs and dynamic history control.
 *
 * Guard band, second depth layer, registered-probe miss policy and
 * `transport.historyMaxFrames` all fold into ONE confidence/`miss` interface
 * consumed by the shared visibility kernel and `P07a_Transport`. Keeping them
 * here (pure, unit-tested) prevents the GPU code from growing four independent
 * ad-hoc approximations that disagree about confidence.
 */
import type { Vec3 } from './sh2.js';

export const MAX_GUARD_BAND_PIXELS = 64;
export const MAX_HISTORY_FRAMES = 64;

const clamp01 = (x: number): number => Math.min(1, Math.max(0, x));
const scale3 = (c: Vec3, s: number): Vec3 => [c[0] * s, c[1] * s, c[2] * s];
const add3 = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];

/** `transport.historyMaxFrames` -> exponential history weight (0 => no history). */
export function historyAlphaFromMaxFrames(historyMaxFrames: number): number {
  const n = Math.max(0, Math.min(MAX_HISTORY_FRAMES, Math.floor(historyMaxFrames)));
  if (n <= 0) return 0;
  return Math.min(0.95, 1 - 1 / (n + 1));
}

/**
 * Guard band: the visible viewport is inset inside a virtual extended one.
 * `scale < 1` means taps can travel into the outer ring of the signal textures
 * without hitting the clamp, and the extra ring is weighted by confidence.
 */
export function guardBandScale(
  renderWidth: number,
  renderHeight: number,
  guardPixels: number,
): readonly [number, number] {
  const g = Math.max(0, Math.min(MAX_GUARD_BAND_PIXELS, Math.floor(guardPixels)));
  if (g === 0) return [1, 1];
  return [
    Math.max(0.5, 1 - (2 * g) / Math.max(1, renderWidth)),
    Math.max(0.5, 1 - (2 * g) / Math.max(1, renderHeight)),
  ];
}

/** Map a [0,1] viewport UV into the inset virtual viewport. */
export function guardBandUv(
  u: number,
  v: number,
  scale: readonly [number, number],
): readonly [number, number] {
  return [
    0.5 + (u - 0.5) * scale[0],
    0.5 + (v - 0.5) * scale[1],
  ];
}

/** Confidence for a tap, decaying smoothly once it leaves the strict viewport. */
export function guardBandConfidence(
  u: number,
  v: number,
  scale: readonly [number, number],
): number {
  if (u < 0 || u > 1 || v < 0 || v > 1) return 0;
  if (scale[0] >= 1 && scale[1] >= 1) return 1;
  const edgeX = (1 - scale[0]) / 2;
  const edgeY = (1 - scale[1]) / 2;
  const inX = edgeX > 1e-5 ? clamp01(Math.min(u, 1 - u) / edgeX) : 1;
  const inY = edgeY > 1e-5 ? clamp01(Math.min(v, 1 - v) / edgeY) : 1;
  return clamp01(Math.min(inX, inY));
}

export type MissPolicy = 'zero_with_confidence' | 'environment_fallback' | 'registered_probe';

/** Miss radiance per policy. `strict_screen` only permits the zero policy. */
export function missRadiance(
  policy: MissPolicy,
  environment: Vec3,
  probe: Vec3,
  confidence: number,
  strictScreen: boolean,
): Vec3 {
  const w = clamp01(confidence);
  if (policy === 'environment_fallback' && !strictScreen) return scale3(environment, w);
  if (policy === 'registered_probe' && !strictScreen) return scale3(probe, w);
  return [0, 0, 0];
}

export function registeredProbeWeight(missConfidence: number, probeAvailable: number): number {
  return clamp01(missConfidence) * clamp01(probeAvailable);
}

export interface DeepLayerSample {
  readonly depth: number;
  readonly normal: Vec3;
  readonly radiance: Vec3;
  readonly valid: number;
}

/**
 * Choose the second-layer sample for a high-risk off-screen miss. The peeled
 * sample must lie strictly BEHIND the primary surface and face into the
 * visible scene hemisphere (not an opposing back-facing shell); parallel front
 * walls behind foreground occluders (`nd ≈ 1`) carry full weight.
 */
export function selectDeepLayer(
  primary: DeepLayerSample,
  peeled: DeepLayerSample,
  depthThreshold = 0.04,
): { readonly weight: number; readonly radiance: Vec3 } {
  if (peeled.valid <= 0 || primary.depth <= 0 || peeled.depth <= primary.depth + depthThreshold) {
    return { weight: 0, radiance: [0, 0, 0] };
  }
  const nd = primary.normal[0] * peeled.normal[0]
    + primary.normal[1] * peeled.normal[1]
    + primary.normal[2] * peeled.normal[2];
  // Reject opposing back-shells (`nd <= -0.25`), accept parallel/angled walls behind occluders.
  if (nd <= -0.25) {
    return { weight: 0, radiance: [0, 0, 0] };
  }
  const w = clamp01(peeled.valid) * clamp01((nd + 0.25) / 0.75);
  return { weight: w, radiance: peeled.radiance };
}

/** Final miss term: policy + registered probe + optional peeled radiance. */
export function composeMissTerm(
  policy: MissPolicy,
  environment: Vec3,
  probe: Vec3,
  probeWeight: number,
  peeled: { readonly weight: number; readonly radiance: Vec3 },
  strictScreen: boolean,
): Vec3 {
  const base = missRadiance(policy, environment, probe, probeWeight, strictScreen);
  if (strictScreen) return base;
  return add3(base, scale3(peeled.radiance, clamp01(peeled.weight)));
}
