import { z } from 'zod';
import { nonNegativeInt, schemaVersion, vec2, vec3 } from './common.js';
import { environmentState, type EnvironmentChannels } from './environment.js';

/**
 * Fixed replay (doc 13.3). Camera / lights / animation are driven ONLY by
 * frameIndex, never by a real rAF interval. Replay frame 120 is the measure
 * start; light step on at 120, off at 240 (measurement frames).
 */
export const cameraKeyframe = z.strictObject({
  frame: nonNegativeInt,
  position: vec3,
  target: vec3,
  fovDegrees: z.number().gt(0).lt(180),
  near: z.number().gt(0),
  far: z.number().gt(0),
  cut: z.boolean(),
});

/**
 * M1 §1.1: the original six fields stay mandatory (all frozen replays keep
 * parsing unchanged). The optional fields extend a light to point / spot /
 * rect with physical falloff, PCSS source size, LTC dimensions and IES profile.
 * A light with no `type` is the legacy single directional sun.
 */
export const lightState = z.strictObject({
  frame: nonNegativeInt,
  lightId: z.string().min(1),
  enabled: z.boolean(),
  intensity: z.number().min(0),
  position: vec3,
  color: vec3,
  type: z.enum([
    'directional', 'point', 'spot', 'rect',
    // §1.7 extended emitters. Adding kinds here keeps every frozen replay
    // parseable: the field stays optional and the legacy four are unchanged.
    'disk', 'tube', 'sphere', 'hemisphere', 'projector',
  ]).optional(),
  direction: vec3.optional(),
  range: z.number().gt(0).optional(),
  innerConeDegrees: z.number().gt(0).lt(90).optional(),
  outerConeDegrees: z.number().gt(0).lt(90).optional(),
  sourceRadius: z.number().gt(0).optional(),
  angularRadius: z.number().gt(0).lt(0.4).optional(),
  width: z.number().gt(0).optional(),
  height: z.number().gt(0).optional(),
  iesProfileId: z.number().int().min(-1).max(7).optional(),
  /** M1 §1.6: raw-candela scale override for a parsed LM-63 profile. */
  iesScale: z.number().gt(0).max(64).optional(),
  /** M1 §1.6: two-sided rect area light (skip the single-plane back-face test). */
  twoSided: z.boolean().optional(),
  castShadow: z.boolean().optional(),
  // --- §1.7 / §1.9 extended emitter / photometric fields -----------------
  shape: z.enum(['rect', 'tri', 'disk', 'tube', 'sphere', 'hemisphere', 'projector']).optional(),
  extent: z.number().gt(0).optional(),
  cookieId: z.number().int().min(-1).max(7).optional(),
  cookieOrtho: z.boolean().optional(),
  penumbraSoftness: z.number().min(0).max(1).optional(),
  /** Photometric unit of `intensity`; folded on the CPU by LightDatabase. */
  unit: z.enum(['unitless', 'lm', 'cd', 'lx', 'nt']).optional(),
  /** Emissive-to-analytic proxy coupling flag (§1.7 double-billing guard). */
  emissiveProxyCoupled: z.boolean().optional(),
  /** Hemisphere fill ground irradiance colour (sky uses `color`). */
  groundColor: vec3.optional(),
});

export type LightState = z.infer<typeof lightState>;

export const animationState = z.strictObject({
  frame: nonNegativeInt,
  objectId: z.string().min(1),
  clip: z.string().min(1),
  phase: z.number().min(0).max(1),
  paused: z.boolean(),
});

export const replayEventType = z.enum([
  'light_step_on',
  'light_step_off',
  'camera_cut',
  'resize',
  'render_scale_change',
  'experiment_switch',
  'history_reset',
  'device_lost',
  'environment_switch',
]);

export const replayEvent = z.strictObject({
  frame: nonNegativeInt,
  type: replayEventType,
  description: z.string().min(1),
});

const isOrdered = (entries: readonly { frame: number }[]) =>
  entries.every((entry, index) => index === 0 || entries[index - 1]!.frame <= entry.frame);

/**
 * P1.5: sorting and (frame, id) uniqueness are contract-level invariants.
 * sampleReplay folds states with Map.set, so an out-of-order file would let an
 * older state overwrite a newer one and silently break benchmark determinism.
 */
const replayShape = z.strictObject({
  schemaVersion,
  replayId: z.string().regex(/^[a-z0-9_]+$/),
  tickRateHz: z.number().int().positive(),
  seed: nonNegativeInt,
  frameCount: z.number().int().positive(),
  historyStart: z.enum(['cold', 'warm']),
  /** Provenance / quality caveat. Null means a reviewed, visually validated replay. */
  notes: z.string().nullable(),
  jitter: z.strictObject({
    algorithm: z.enum(['halton_2_3', 'fixed_seed_random']),
    seed: nonNegativeInt,
  }),
  exposure: z.strictObject({
    mode: z.enum(['fixed', 'auto']),
    exposureEV: z.number(),
  }),
  camera: z.array(cameraKeyframe).min(1),
  lights: z.array(lightState),
  animations: z.array(animationState),
  /** P1.6: frame-driven environment state; [] means no environment contribution at all. */
  environment: z.array(environmentState),
  events: z.array(replayEvent),
});

export const replay = replayShape.superRefine((spec, ctx) => {
  const groups: Array<[string, readonly { frame: number }[]]> = [
    ['camera', spec.camera], ['lights', spec.lights], ['animations', spec.animations],
    ['environment', spec.environment], ['events', spec.events],
  ];
  for (const [name, entries] of groups) {
    if (!isOrdered(entries)) {
      ctx.addIssue({ code: 'custom', path: [name], message: `${name} must be sorted by non-decreasing frame` });
    }
    for (const entry of entries) {
      if (entry.frame >= spec.frameCount) {
        ctx.addIssue({ code: 'custom', path: [name], message: `${name} frame ${entry.frame} is outside replay [0, ${spec.frameCount})` });
        break;
      }
    }
  }
  const uniqueness: Array<[string, readonly Record<string, unknown>[], (entry: Record<string, unknown>) => string]> = [
    ['camera', spec.camera, (e) => `${e['frame']}`],
    ['lights', spec.lights, (e) => `${e['frame']}:${e['lightId']}`],
    ['animations', spec.animations, (e) => `${e['frame']}:${e['objectId']}`],
    ['environment', spec.environment, (e) => `${e['frame']}`],
    ['events', spec.events, (e) => `${e['frame']}:${e['type']}`],
  ];
  for (const [name, entries, keyOf] of uniqueness) {
    const seen = new Set<string>();
    for (const entry of entries) {
      const key = keyOf(entry);
      if (seen.has(key)) {
        ctx.addIssue({ code: 'custom', path: [name], message: `duplicate ${name} key ${key}` });
        break;
      }
      seen.add(key);
    }
  }
});

export type Replay = z.infer<typeof replay>;
export type ReplayEventType = z.infer<typeof replayEventType>;

/** Per-frame light state, including optional M1 multi-light extension fields. */
export type ReplayFrameLight = Omit<LightState, 'frame'>;

export interface ReplayFrame {
  frameIndex: number;
  simulationTime: number;
  camera: {
    position: [number, number, number];
    target: [number, number, number];
    fovDegrees: number;
    near: number;
    far: number;
  };
  lights: ReplayFrameLight[];
  animations: Array<{ objectId: string; clip: string; phase: number; paused: boolean }>;
  /** P1.6: null means no environment contribution on this frame. */
  environment: {
    presetId: string;
    rotationRadians: number;
    intensity: number;
    exposureEV: number;
    channels: EnvironmentChannels;
  } | null;
  /** Bumped on every environment state change; consumed as lightingRevision. */
  environmentRevision: number;
  jitterUV: [number, number];
  exposureEV: number;
  events: ReplayEventType[];
  historyReset: boolean;
  resetReason: string | null;
}

function halton(index: number, base: number): number {
  let result = 0;
  let fraction = 1 / base;
  let i = index;
  while (i > 0) {
    result += fraction * (i % base);
    i = Math.floor(i / base);
    fraction /= base;
  }
  return result;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function lerp3(a: readonly number[], b: readonly number[], t: number): [number, number, number] {
  return [lerp(a[0]!, b[0]!, t), lerp(a[1]!, b[1]!, t), lerp(a[2]!, b[2]!, t)];
}

/** Fold state arrays into latest-per-id. Sorting here is defensive: callers may bypass parseReplay. */
function foldLatest<T extends { frame: number }>(entries: readonly T[], frame: number, keyOf: (entry: T) => string): Map<string, T> {
  const map = new Map<string, T>();
  for (const entry of [...entries].sort((a, b) => a.frame - b.frame)) {
    if (entry.frame <= frame) map.set(keyOf(entry), entry);
  }
  return map;
}

/** Deterministic replay sampling. No wall-clock input is accepted. */
export function sampleReplay(spec: Replay, frameIndex: number): ReplayFrame {
  if (!Number.isInteger(frameIndex) || frameIndex < 0 || frameIndex >= spec.frameCount) {
    throw new RangeError(`frameIndex ${frameIndex} outside replay [0, ${spec.frameCount})`);
  }
  const sorted = [...spec.camera].sort((a, b) => a.frame - b.frame);
  let lower = sorted[0]!;
  let upper = lower;
  for (const key of sorted) {
    if (key.frame <= frameIndex) lower = key;
    if (key.frame > frameIndex) {
      upper = key;
      break;
    }
    upper = key;
  }
  const span = upper.frame - lower.frame;
  const cutAtOrBefore = upper.cut && upper.frame > frameIndex;
  const t = span <= 0 || cutAtOrBefore ? 0 : (frameIndex - lower.frame) / span;
  const camera = {
    position: lerp3(lower.position, upper.position, t),
    target: lerp3(lower.target, upper.target, t),
    fovDegrees: lerp(lower.fovDegrees, upper.fovDegrees, t),
    near: t === 0 ? lower.near : lerp(lower.near, upper.near, t),
    far: t === 0 ? lower.far : lerp(lower.far, upper.far, t),
  };

  const lightMap = foldLatest(spec.lights, frameIndex, (state) => state.lightId);
  const animationMap = foldLatest(spec.animations, frameIndex, (state) => state.objectId);

  const events = [...spec.events]
    .sort((a, b) => a.frame - b.frame || a.type.localeCompare(b.type))
    .filter((event) => event.frame === frameIndex)
    .map((event) => event.type);
  const resetEvents = events.filter(
    (type) => type === 'camera_cut' || type === 'resize' || type === 'render_scale_change'
      || type === 'experiment_switch' || type === 'history_reset' || type === 'device_lost'
      || type === 'environment_switch',
  );
  const historyReset = frameIndex === 0 || resetEvents.length > 0;
  const resetReason = frameIndex === 0 ? 'first_frame' : (resetEvents[0] ?? null);

  // P1.6: a single frame-driven environment state, folded defensively.
  const envMap = foldLatest(spec.environment, frameIndex, () => 'environment');
  const env = envMap.get('environment') ?? null;
  const environmentRevision = spec.environment.filter((state) => state.frame <= frameIndex).length;

  const jitterUV: [number, number] = spec.jitter.algorithm === 'halton_2_3'
    ? [halton(frameIndex + 1, 2) - 0.5, halton(frameIndex + 1, 3) - 0.5] as [number, number]
    : [0, 0] as [number, number];

  return {
    frameIndex,
    simulationTime: frameIndex / spec.tickRateHz,
    camera,
    lights: [...lightMap.values()].map((state) => {
      const { frame: _frame, ...rest } = state;
      void _frame;
      return {
        ...rest,
        position: [...rest.position] as [number, number, number],
        color: [...rest.color] as [number, number, number],
      };
    }),
    animations: [...animationMap.values()].map((state) => ({
      objectId: state.objectId,
      clip: state.clip,
      phase: state.phase,
      paused: state.paused,
    })),
    environment: env ? {
      presetId: env.presetId,
      rotationRadians: env.rotationRadians,
      intensity: env.intensity,
      exposureEV: env.exposureEV,
      channels: { ...env.channels },
    } : null,
    environmentRevision,
    jitterUV,
    exposureEV: spec.exposure.exposureEV,
    events,
    historyReset,
    resetReason,
  };
}
