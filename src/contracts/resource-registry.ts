import { z } from 'zod';
import {
  domain,
  frameSignal,
  milestone,
  nonNegativeInt,
  schemaVersion,
  size2,
  sizeClass,
} from './common.js';

/**
 * RenderGraph declarations (doc 15.2 / 15.1). Pipe semantics follow native
 * WebGPU: reads/writes/extent/usage/timingGroup/qualityProfile. The three
 * adapter must map these, never the other way around.
 */
export const passDeclaration = z.strictObject({
  id: z.string().regex(/^[a-z0-9_]+$/),
  milestone,
  kind: z.enum(['raster', 'compute', 'copy']),
  reads: z.array(frameSignal),
  writes: z.array(frameSignal),
  extent: z.strictObject({
    sizeClass,
    scale: z.number().gt(0).max(1).nullable(),
  }),
  usage: z.array(z.enum(['color_attachment', 'depth_attachment', 'storage_write', 'sampled_read'])),
  timingGroup: z.string().min(1),
  qualityProfile: z.enum(['quality', 'web', 'both']),
  enabled: z.boolean(),
});

export const resourceDescriptor = z.strictObject({
  id: z.string().regex(/^[a-z0-9_]+$/),
  signal: frameSignal,
  domain,
  format: z.string().min(1),
  size: size2,
  depthSlices: z.number().int().positive().nullable(),
  bytes: nonNegativeInt,
  transient: z.boolean(),
  pingPong: z.boolean(),
  ownerRenderer: z.enum(['three-webgpu', 'native-webgpu']),
});

export const resourceRegistry = z.strictObject({
  schemaVersion,
  renderSize: size2,
  signalSize: size2,
  displaySize: size2,
  resources: z.array(resourceDescriptor),
  passGroups: z.array(z.string().min(1)),
  memoryEstimates: z.strictObject({
    textureBytes: nonNegativeInt,
    geometryBytes: nonNegativeInt,
    renderTargetBytes: nonNegativeInt,
    totalBytes: nonNegativeInt,
  }),
  gbufferByteCostPerSample: z.number().int().positive(),
});

export type PassDeclaration = z.infer<typeof passDeclaration>;
export type ResourceDescriptor = z.infer<typeof resourceDescriptor>;
export type ResourceRegistry = z.infer<typeof resourceRegistry>;

/**
 * Doc 4.3 MRT baseline. These two numbers answer different questions and must
 * never be substituted for one another:
 *  - 24 B/sample is the sum of the four COLOUR attachments actually used by the
 *    M0 probe (rgba8unorm 4 + rgba16float 8 + rgba16float 8 + rg16float 4).
 *    WebGPU's `maxColorAttachmentBytesPerSample` counts colour attachments only,
 *    so this is the value to compare against that limit.
 *  - 28 B/sample additionally bills ~4 B of depth. It is a bandwidth/memory
 *    accounting figure, NOT a WebGPU color-attachment limit.
 */
export const GBUFFER_COLOR_BYTES_PER_SAMPLE = 24;
export const GBUFFER_BYTE_COST_PER_SAMPLE = 28;

/** Supplement 2.3: these two depth hierarchies are different signals and must never alias. */
const SEPARATED_DEPTH_SIGNALS = ['AOFilteredDepth', 'ConservativeHiZ'] as const;

export interface RegistryIssue {
  severity: 'error' | 'warning';
  code: string;
  message: string;
}

export function validateRegistry(registry: ResourceRegistry): RegistryIssue[] {
  const issues: RegistryIssue[] = [];
  const alias = new Map<string, string>();
  for (const resource of registry.resources) {
    for (const key of SEPARATED_DEPTH_SIGNALS) {
      if (resource.signal !== key) continue;
      const previous = alias.get(resource.id);
      if (previous && previous !== key) {
        issues.push({
          severity: 'error',
          code: 'DEPTH_HIERARCHY_ALIAS',
          message: `${resource.id} cannot serve both ${previous} and ${key}`,
        });
      }
      alias.set(resource.id, key);
    }
  }
  if (registry.gbufferByteCostPerSample > 32) {
    issues.push({
      severity: 'warning',
      code: 'MRT_BYTE_COST',
      message: `GBuffer ${registry.gbufferByteCostPerSample} B/sample exceeds the WebGPU default limit of 32`,
    });
  }
  const owners = new Set(registry.resources.map((resource) => resource.ownerRenderer));
  if (owners.size > 1) {
    issues.push({
      severity: 'error',
      code: 'MULTIPLE_RESOURCE_OWNERS',
      message: 'all frame resources must be owned by exactly one renderer',
    });
  }
  return issues;
}
