import { z } from 'zod';
import {
  backend,
  comparisonMode,
  inputMode,
  nonNegativeInt,
  positiveInt,
  positiveUnitInterval,
  schemaVersion,
  size2,
  unitInterval,
} from './common.js';

/**
 * Frozen renderer config (doc 16.1). Every object is strict: unknown keys,
 * out-of-range values and incompatible capabilities must be refused.
 * P1 additions (documented, not silent):
 *   - backend 'native-webgpu' (dual-backend decision), pipelineId (multi-pipeline registry)
 *   - lighting.aoBackend / lighting.shadowFilter (pluggable slots from the XeGTAO/PCSS supplement)
 *   - transport 'none', fog 'off'/'analytic', fsss 'off' (explicit ablation states)
 *
 * P2 wiring honesty (R-01 / R-04 / R-10): a field may be a valid contract
 * member yet have NO GPU consumer this round. Such fields are kept (the frozen
 * schemaVersion 4 shape is used by replays/results) but are marked INERT below,
 * disabled in the HUD with an "unsupported" tooltip, and — where a value would
 * silently change nothing — rejected by validateImplementedValues()/setConfig.
 * Inert groups: post.{bloom,motionBlur,depthOfField,autoExposure} (post.taa is
 * read dynamically by P15 as a short-history ablation switch, NOT a full TAA
 * scheme), lighting.contactShadows (lighting.aoBackend switches none vs
 * shared_ssilvb in P04a), transport.{missPolicy,multiBounce,historyMaxFrames,deepLayer,guardBandPixels},
 * reflection.{source,historyMaxFrames}, fog.{tilePixels,depthSlices(>24 only
 * declarative),historyMaxFrames,transmittance,scatterOpticalDepth},
 * fsss.{historyMaxFrames,transparentSources},
 * resolution.*, coordinates.* (incl. jitterOwner), benchmark.* (except historyStart).
 *
 * Post-audit fix round: P12 now consumes the whole fsss control surface via
 * ctx.config — variant, enabled, strength, spreadScreenFraction, scale,
 * mipLevels, opticalDepthPower — and P00 feeds u.jitter/u.frame from
 * InputSource.jitterUV / frameIndex into P07a, P07b, P08 and P15. Those fields
 * are therefore NOT inert; the HUD exposes them again. u.jitter/u.frame are
 * sampled, but coordinates.jitterOwner still names no independent
 * temporal-output pass, so 'none' remains the honest default.
 */
export const rendererConfig = z.strictObject({
  schemaVersion,
  backend,
  threeRevision: z.string().regex(/^r\d+$/),
  pipelineId: z.string().min(1),
  inputMode,
  comparisonMode,
  resolution: z.strictObject({
    internal: size2,
    output: size2,
    devicePixelRatio: z.number().gt(0),
    dynamic: z.boolean(),
  }),
  coordinates: z.strictObject({
    units: z.literal('meters'),
    depth: z.enum(['forward_zero_to_one', 'reversed']),
    velocity: z.literal('current_minus_previous_uv'),
    /**
     * R-11 / post-audit fix: u.jitter and u.frame ARE now sampled by P07a,
     * P07b, P08 and P15; jitterUV comes from InputSource (replay halton_2_3 /
     * live halton) and frameIndex from the frame counter, not from this field.
     * No independent temporal-output PASS owns the jitter, so 'none' remains
     * the truthful default; 'temporal_output' is kept only so frozen
     * replay/result fixtures that still carry it keep parsing.
     */
    jitterOwner: z.enum(['none', 'temporal_output']),
  }),
  lighting: z.strictObject({
    environmentDiffuse: z.boolean(),
    environmentSpecular: z.boolean(),
    shadowMaps: z.boolean(),
    contactShadows: z.boolean(),
    aoBackend: z.enum(['none', 'xegtao', 'shared_ssilvb']),
    shadowFilter: z.enum(['hard', 'pcf', 'pcss']),
  }),
  transport: z.strictObject({
    backend: z.enum(['none', 'ssilvb', 'radiance_cascades']),
    scale: positiveUnitInterval,
    missPolicy: z.enum(['zero_with_confidence', 'environment_fallback', 'registered_probe']),
    multiBounce: z.boolean(),
    historyMaxFrames: z.number().int().min(0).max(64),
    deepLayer: z.boolean(),
    guardBandPixels: z.number().int().min(0).max(64),
  }),
  reflection: z.strictObject({
    enabled: z.boolean(),
    scale: positiveUnitInterval,
    source: z.literal('current_reflection_source_hdr'),
    historyMaxFrames: z.number().int().min(0).max(64),
    fallback: z.enum(['none', 'environment', 'probe']),
  }),
  fog: z.strictObject({
    mode: z.enum(['off', 'analytic', 'froxel']),
    tilePixels: z.number().int().min(4).max(64),
    /** Froxel atlas is a fixed 8x3 = 24 slice grid; 24 is the only real value. */
    depthSlices: z.number().int().min(8).max(128),
    historyMaxFrames: z.number().int().min(0).max(64),
    maxDistanceMeters: z.number().gt(0),
    transmittance: z.enum(['scalar', 'rgb']),
    scatterOpticalDepth: z.boolean(),
  }),
  fsss: z.strictObject({
    variant: z.enum(['off', 'normalized_multiscale_a', 'paper_b']),
    enabled: z.boolean(),
    scale: positiveUnitInterval,
    mipLevels: z.number().int().min(1).max(12),
    strength: unitInterval,
    spreadScreenFraction: unitInterval,
    opticalDepthPower: z.number().gt(0).max(8),
    historyMaxFrames: z.number().int().min(0).max(64),
    transparentSources: z.boolean(),
  }),
  post: z.strictObject({
    taa: z.boolean(),
    bloom: z.boolean(),
    motionBlur: z.boolean(),
    depthOfField: z.boolean(),
    autoExposure: z.boolean(),
    exposureEV: z.number().min(-24).max(24),
    outputTransformCount: z.number().int().min(0).max(4),
  }),
  benchmark: z.strictObject({
    tickRateHz: z.number().int().min(1).max(1000),
    seed: nonNegativeInt,
    warmupFrames: nonNegativeInt,
    historyPreRollFrames: nonNegativeInt,
    measureStartFrame: nonNegativeInt,
    captureFrames: positiveInt,
    repeats: z.number().int().min(1).max(16),
    ordering: z.enum(['ABBA', 'fixed_seed_random']),
    captureImagesDuringTiming: z.boolean(),
    historyStart: z.enum(['cold', 'warm']),
  }),
});

export type RendererConfig = z.infer<typeof rendererConfig>;

/** Complete expanded defaults. Never export a partial config as a result. */
export const DEFAULT_RENDERER_CONFIG: RendererConfig = {
  schemaVersion: 4,
  backend: 'three-webgpu',
  threeRevision: 'r187',
  pipelineId: 'deferred_screen_space',
  inputMode: 'strict_screen',
  comparisonMode: 'shared_representation',
  resolution: { internal: [1920, 1080], output: [1920, 1080], devicePixelRatio: 1, dynamic: false },
  coordinates: {
    units: 'meters',
    depth: 'forward_zero_to_one',
    velocity: 'current_minus_previous_uv',
    jitterOwner: 'none',
  },
  lighting: {
    environmentDiffuse: false,
    environmentSpecular: false,
    shadowMaps: true,
    contactShadows: true,
    aoBackend: 'shared_ssilvb',
    shadowFilter: 'pcf',
  },
  transport: {
    backend: 'ssilvb',
    scale: 0.5,
    missPolicy: 'zero_with_confidence',
    multiBounce: false,
    historyMaxFrames: 8,
    deepLayer: false,
    guardBandPixels: 0,
  },
  reflection: {
    enabled: true,
    scale: 0.5,
    source: 'current_reflection_source_hdr',
    historyMaxFrames: 4,
    fallback: 'none',
  },
  fog: {
    mode: 'froxel',
    tilePixels: 12,
    depthSlices: 24,
    historyMaxFrames: 4,
    maxDistanceMeters: 40,
    transmittance: 'scalar',
    scatterOpticalDepth: true,
  },
  fsss: {
    variant: 'normalized_multiscale_a',
    enabled: false,
    scale: 0.25,
    mipLevels: 5,
    strength: 0.5,
    spreadScreenFraction: 0.02,
    opticalDepthPower: 1,
    historyMaxFrames: 0,
    transparentSources: false,
  },
  post: {
    taa: true,
    bloom: false,
    motionBlur: false,
    depthOfField: false,
    autoExposure: false,
    exposureEV: 0,
    outputTransformCount: 1,
  },
  benchmark: {
    tickRateHz: 60,
    seed: 36449,
    warmupFrames: 120,
    historyPreRollFrames: 120,
    measureStartFrame: 120,
    captureFrames: 600,
    repeats: 3,
    ordering: 'ABBA',
    captureImagesDuringTiming: false,
    historyStart: 'cold',
  },
};
