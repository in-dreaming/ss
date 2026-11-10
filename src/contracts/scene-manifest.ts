import { z } from 'zod';
import { nonNegativeInt, schemaVersion, sha256, uri } from './common.js';

const nullableSha = sha256.nullable();
const nullableUri = uri.nullable();

export const sceneStatus = z.enum(['planned_not_cooked', 'downloaded', 'cooking', 'cooked', 'verified']);
export const sceneTier = z.enum(['light', 'medium', 'heavy']);
export const sceneKind = z.enum(['procedural', 'downloaded']);

/**
 * P1.5: `status` only says "a primary variant exists". `readiness` says whether
 * the whole scene may be used as a benchmark input. A cooked scene can still be
 * `degraded` (missing profile, over budget, licence pending) or `unavailable`.
 */
export const sceneReadiness = z.enum(['ready', 'degraded', 'unavailable']);
export const profileStatus = z.enum(['available', 'degraded', 'unavailable']);

/**
 * Frozen scene manifest (doc 16.2 + P1 cooking additions).
 * null means "not produced / not measured", never zero cost.
 */
export const sceneManifest = z.strictObject({
  schemaVersion,
  sceneId: z.string().regex(/^[a-z0-9_]+$/),
  status: sceneStatus,
  readiness: sceneReadiness,
  kind: sceneKind,
  tier: sceneTier,
  featureTags: z.array(z.string().min(1)),
  source: z.strictObject({
    url: uri,
    assetVersionOrCommit: z.string().nullable(),
    archiveSha256: nullableSha,
    archiveBytes: nonNegativeInt.nullable(),
    archiveFilename: z.string().nullable(),
    retrievedAtUTC: z.string().datetime().nullable(),
    authors: z.array(z.string().min(1)),
  }),
  license: z.strictObject({
    spdxExpression: z.string().min(1),
    licenseUrl: uri,
    localNoticePath: nullableUri,
    modifications: z.string().min(1),
    citation: z.string().nullable(),
  }),
  cooked: z.strictObject({
    uri: nullableUri,
    sha256: nullableSha,
    converterVersion: z.string().nullable(),
    optionsHash: nullableSha,
    unitScale: z.number().gt(0),
    upAxis: z.enum(['Y', 'Z']),
    triangleCount: nonNegativeInt.nullable(),
    materialCount: nonNegativeInt.nullable(),
    textureBytes: nonNegativeInt.nullable(),
    geometryBytes: nonNegativeInt.nullable(),
    transferBytes: nonNegativeInt.nullable(),
  }),
  variants: z.array(
    z.strictObject({
      id: z.string().regex(/^[a-z0-9_]+$/),
      uri: nullableUri,
      sha256: nullableSha,
      /** Hash of the whole loadable set (glTF + every external .bin/image), not just the JSON. */
      transferSetSha256: nullableSha,
      transferSetFileCount: nonNegativeInt.nullable(),
      maxTextureSize: z.number().int().positive().nullable(),
      triangleTarget: nonNegativeInt.nullable(),
      transferBytes: nonNegativeInt.nullable(),
      encoderVersions: z.strictObject({
        geometry: z.string().nullable(),
        texture: z.string().nullable(),
      }),
      notes: z.string().nullable(),
    }),
  ),
  profiles: z.array(
    z.strictObject({
      id: z.string().regex(/^[a-z0-9_]+$/),
      description: z.string().min(1),
      status: profileStatus,
      reason: z.string().nullable(),
      cameraReplayId: z.string().nullable(),
    }),
  ),
  replay: z.strictObject({
    uri: nullableUri,
    sha256: nullableSha,
    tickRateHz: z.number().int().positive(),
    seed: nonNegativeInt,
    historyStart: z.enum(['cold', 'warm']),
  }),
  reference: z.strictObject({
    rendererVersion: z.string().nullable(),
    sceneHash: nullableSha,
    cameraHash: nullableSha,
    convergenceCriterion: z.string().nullable(),
  }),
});

export const sceneIndex = z.strictObject({
  schemaVersion,
  defaultStartupSceneId: z.string().regex(/^[a-z0-9_]+$/),
  defaultHeavySceneId: z.string().regex(/^[a-z0-9_]+$/),
  scenes: z.array(
    z.strictObject({
      sceneId: z.string().regex(/^[a-z0-9_]+$/),
      manifestPath: uri,
      displayName: z.string().min(1),
      tier: sceneTier,
      loadPolicy: z.enum(['immediate', 'on_demand_with_size_prompt']),
      enabled: z.boolean(),
    }),
  ),
});

export type SceneManifest = z.infer<typeof sceneManifest>;
export type SceneIndex = z.infer<typeof sceneIndex>;
