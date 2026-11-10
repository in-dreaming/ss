import { z } from 'zod';
import { nonNegativeInt, positiveInt, schemaVersion, sha256, uri } from './common.js';

/**
 * P1.6 environment layer (doc 9.4 "天空 环境与天气", doc 4.2 motion contract,
 * doc 12 T15 "恒定场与能量", doc 11 asset provenance).
 *
 * The three environment contributions are deliberately separate:
 *   - background: what the camera sees on a miss
 *   - diffuseIrradiance: IBL diffuse / GI miss fallback
 *   - specularRadiance: IBL specular / SSR fallback
 * A single "environment intensity" switch would silently couple them and make
 * strict_screen GI measurements incomparable with presentation shots.
 */
export const environmentKind = z.enum(['procedural', 'hdri']);
export const environmentStatus = z.enum(['available', 'unavailable']);
export const environmentEncoding = z.enum(['radiance_rgbe']);
export const environmentProjection = z.literal('equirectangular');
export const environmentColorSpace = z.literal('linear_scene_referred');
export const radianceUnits = z.literal('relative_scene_linear');

export const environmentChannels = z.strictObject({
  /** Visible sky background, reprojected with camera rotation only (doc 4.2). */
  background: z.boolean(),
  /** Diffuse IBL / irradiance. Separately switchable from specular. */
  diffuseIrradiance: z.boolean(),
  /** Specular IBL / reflection fallback. */
  specularRadiance: z.boolean(),
  /** Whether GI ray misses may fall back to this environment (doc 9.4). */
  giMissFallback: z.boolean(),
});

export const environmentAsset = z.strictObject({
  id: z.string().regex(/^[a-z0-9_]+$/),
  kind: environmentKind,
  status: environmentStatus,
  uri: uri.nullable(),
  sha256: sha256.nullable(),
  bytes: nonNegativeInt.nullable(),
  width: positiveInt.nullable(),
  height: positiveInt.nullable(),
  encoding: environmentEncoding,
  projection: environmentProjection,
  colorSpace: environmentColorSpace,
  radianceUnits,
  /** Numeric summary of the decoded equirectangular radiance field. */
  meanRadiance: z.number().min(0).nullable(),
  maxRadiance: z.number().min(0).nullable(),
  source: z.strictObject({
    url: uri.nullable(),
    assetVersionOrCommit: z.string().nullable(),
    archiveSha256: sha256.nullable(),
    retrievedAtUTC: z.string().datetime().nullable(),
    authors: z.array(z.string().min(1)),
    generator: z.string().nullable(),
    generatorVersion: z.string().nullable(),
    /** For procedural assets: the exact parameters that reproduce the file. */
    parameters: z.record(z.string(), z.union([z.number(), z.string(), z.boolean()])),
  }),
  license: z.strictObject({
    spdxExpression: z.string().min(1),
    licenseUrl: uri,
    localNoticePath: uri.nullable(),
    modifications: z.string().min(1),
    citation: z.string().nullable(),
  }),
  description: z.string().min(1),
  notes: z.string().nullable(),
});

/** A per-scene / per-mode binding. `inputMode` is explicit so IBL can never be mixed into strict results. */
export const environmentBinding = z.strictObject({
  id: z.string().regex(/^[a-z0-9_]+$/),
  sceneId: z.string().regex(/^[a-z0-9_]+$/).nullable(),
  inputMode: z.enum(['strict_screen', 'presentation']),
  presetId: z.string().regex(/^[a-z0-9_]+$/),
  channels: environmentChannels,
  rotationRadians: z.number(),
  intensity: z.number().gt(0),
  exposureEV: z.number(),
  /** Doc 4.2: background sky uses its own camera-rotation reprojection. */
  skyMotionReprojection: z.boolean(),
});

/** Frame-driven environment state inside a fixed replay. */
export const environmentState = z.strictObject({
  frame: nonNegativeInt,
  presetId: z.string().regex(/^[a-z0-9_]+$/),
  rotationRadians: z.number(),
  intensity: z.number().gt(0),
  exposureEV: z.number(),
  channels: environmentChannels,
});

export const environmentIndex = z.strictObject({
  schemaVersion,
  defaultPresetId: z.string().regex(/^[a-z0-9_]+$/),
  /** Frozen boundary conditions from doc 9.4, not a runtime toggle. */
  strictScreenPolicy: z.strictObject({
    giMissRadiance: z.literal('zero'),
    allowEnvironmentFallback: z.literal(false),
    allowIblInStrictResult: z.literal(false),
  }),
  assets: z.array(environmentAsset),
  bindings: z.array(environmentBinding),
});

export type EnvironmentAsset = z.infer<typeof environmentAsset>;
export type EnvironmentBinding = z.infer<typeof environmentBinding>;
export type EnvironmentState = z.infer<typeof environmentState>;
export type EnvironmentChannels = z.infer<typeof environmentChannels>;
export type EnvironmentIndex = z.infer<typeof environmentIndex>;
