import { z } from 'zod';
import { nonNegativeInt, schemaVersion, sha256, size2 } from './common.js';

/** Doc 16.3: minimum fields of a benchmark run. Missing capability => null, never 0. */
const percentiles = z.strictObject({
  p50: z.number().min(0).nullable(),
  p95: z.number().min(0).nullable(),
  p99: z.number().min(0).nullable(),
});

export const resultRecord = z.strictObject({
  schemaVersion,
  runId: z.string().min(1),
  timestampUTC: z.string().datetime(),
  configHash: sha256,
  sceneHash: sha256,
  replayHash: sha256,
  gitCommit: z.string().nullable(),
  browser: z.string().min(1),
  OS: z.string().min(1),
  GPU: z.string().nullable(),
  threeRevision: z.string().regex(/^r\d+$/),
  actualBackend: z.enum(['three-webgpu', 'native-webgpu', 'webgl2-fallback']),
  enabledFeatures: z.array(z.string().min(1)),
  limits: z.record(z.string(), z.union([z.number(), z.string(), z.boolean()])),
  sizes: z.strictObject({ internal: size2, signal: size2, display: size2 }),
  validSampleCount: nonNegativeInt,
  cpuMs: percentiles,
  gpuMs: percentiles,
  presentationIntervalMs: percentiles,
  passGroups: z.array(
    z.strictObject({
      name: z.string().min(1),
      cpuMs: percentiles,
      gpuMs: percentiles,
      validSampleCount: nonNegativeInt,
    }),
  ),
  memoryEstimates: z.strictObject({
    textureBytes: nonNegativeInt,
    geometryBytes: nonNegativeInt,
    renderTargetBytes: nonNegativeInt,
    totalBytes: nonNegativeInt,
  }),
  qualityMetrics: z.record(z.string(), z.number().nullable()),
  historyStart: z.enum(['cold', 'warm']),
  exclusions: z.array(
    z.strictObject({ frameRange: z.string().min(1), reason: z.string().min(1) }),
  ),
  notes: z.string().nullable(),
});

export type ResultRecord = z.infer<typeof resultRecord>;
