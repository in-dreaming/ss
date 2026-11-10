import { z } from 'zod';
import { deepMerge } from './canonical.js';
import { schemaVersion } from './common.js';
import { environmentIndex, type EnvironmentBinding, type EnvironmentChannels, type EnvironmentIndex } from './environment.js';
import { featureMatrix, type FeatureMatrix } from './feature-matrix.js';
import { DEFAULT_RENDERER_CONFIG, rendererConfig, type RendererConfig } from './renderer-config.js';
import { replay, type Replay } from './replay.js';
import { resourceRegistry, type ResourceRegistry } from './resource-registry.js';
import { resultRecord, type ResultRecord } from './result-record.js';
import { sceneIndex, sceneManifest, type SceneIndex, type SceneManifest } from './scene-manifest.js';
import { proceduralScene, type ProceduralScene } from './procedural-scene.js';
import { GBUFFER_BYTE_COST_PER_SAMPLE, GBUFFER_COLOR_BYTES_PER_SAMPLE } from './resource-registry.js';

function strictParse<S extends z.ZodType>(schema: S, value: unknown, label: string): z.output<S> {
  const result = schema.safeParse(value);
  if (!result.success) {
    const detail = result.error.issues
      .map((issue) => `${issue.path.join('.') || '<root>'}: ${issue.message}`)
      .join('; ');
    throw new Error(`${label} rejected: ${detail}`);
  }
  return result.data;
}

export function parseConfig(value: unknown): RendererConfig {
  return strictParse(rendererConfig, value, 'RendererConfig');
}
export function parseManifest(value: unknown): SceneManifest {
  return strictParse(sceneManifest, value, 'SceneManifest');
}
export function parseSceneIndex(value: unknown): SceneIndex {
  return strictParse(sceneIndex, value, 'SceneIndex');
}
export function parseReplay(value: unknown): Replay {
  return strictParse(replay, value, 'Replay');
}
export function parseRegistry(value: unknown): ResourceRegistry {
  return strictParse(resourceRegistry, value, 'ResourceRegistry');
}
export function parseResultRecord(value: unknown): ResultRecord {
  return strictParse(resultRecord, value, 'ResultRecord');
}
export function parseFeatureMatrix(value: unknown): FeatureMatrix {
  return strictParse(featureMatrix, value, 'FeatureMatrix');
}
export function parseProceduralScene(value: unknown): ProceduralScene {
  return strictParse(proceduralScene, value, 'ProceduralScene');
}
export function parseEnvironmentIndex(value: unknown): EnvironmentIndex {
  return strictParse(environmentIndex, value, 'EnvironmentIndex');
}

/** Merge a partial config into frozen defaults, then validate. Return complete expanded values. */
export function expandConfig(partial: unknown = {}): RendererConfig {
  return parseConfig(deepMerge(DEFAULT_RENDERER_CONFIG, partial));
}

export const deviceCaps = z.strictObject({
  schemaVersion,
  capturedAtUTC: z.string().datetime(),
  browser: z.string().min(1),
  userAgent: z.string().min(1),
  OS: z.string().min(1),
  webgpuAvailable: z.boolean(),
  adapterInfo: z.strictObject({
    vendor: z.string(),
    architecture: z.string(),
    device: z.string(),
    description: z.string(),
  }).nullable(),
  features: z.array(z.string()),
  limits: z.record(z.string(), z.union([z.number(), z.string(), z.boolean()])),
  maxColorAttachments: z.number().int().min(0),
  maxColorAttachmentBytesPerSample: z.number().int().min(0),
  maxStorageTexturesPerShaderStage: z.number().int().min(0),
  timestampQuery: z.boolean(),
  timestampQueryValid: z.boolean().default(false),
  shaderF16: z.boolean(),
  float32Filterable: z.boolean(),
  mrt4PipelineCreated: z.boolean(),
  mrt4ColorBytesPerSample: z.number().int().min(0).default(0),
  mrt4ReadbackOk: z.boolean().default(false),
  computeStorageTextureOk: z.boolean(),
  computeReadbackOk: z.boolean().default(false),
  mipStorageViewOk: z.boolean().default(false),
  preferredCanvasFormat: z.string().default(''),
  /** P1.5: the flags that actually produced this probe result are probe-only and must not be reused for benchmarks. */
  launchFlags: z.array(z.string()).default([]),
  launchFlagsScope: z.enum(['probe_only', 'benchmark']).default('probe_only'),
  benchmarkLaunchFlags: z.array(z.string()).default([]),
  benchmarkLaunchFlagsVerified: z.boolean().default(false),
  launchAttempts: z.array(z.strictObject({
    flags: z.array(z.string()),
    webgpuAvailable: z.boolean(),
    error: z.string().nullable(),
    purpose: z.enum(['capability_probe', 'benchmark_validation']).default('capability_probe'),
  })).default([]),
  errors: z.array(z.string()),
});

export type DeviceCaps = z.infer<typeof deviceCaps>;

export interface CapabilityIssue {
  severity: 'error' | 'warning' | 'na';
  code: string;
  message: string;
}

/** Reject incompatible capabilities; never fake GPU timings when unavailable. */
export function validateCapabilities(config: RendererConfig, caps: DeviceCaps): CapabilityIssue[] {
  const issues: CapabilityIssue[] = [];
  if (!caps.webgpuAvailable) {
    issues.push({ severity: 'error', code: 'NO_WEBGPU', message: 'WebGPU is unavailable; WebGL2 results must be separately labelled' });
  }
  if (caps.maxColorAttachments < 4) {
    issues.push({ severity: 'error', code: 'MRT4_UNSUPPORTED', message: `maxColorAttachments=${caps.maxColorAttachments} < 4` });
  }
  // Compare COLOUR bytes only. maxColorAttachmentBytesPerSample excludes depth;
  // the 28 B/sample bandwidth figure is kept separately for resource accounting.
  if (GBUFFER_COLOR_BYTES_PER_SAMPLE > caps.maxColorAttachmentBytesPerSample) {
    issues.push({
      severity: 'error',
      code: 'MRT_BYTE_COST',
      message: `GBuffer colour ${GBUFFER_COLOR_BYTES_PER_SAMPLE} B/sample > maxColorAttachmentBytesPerSample ${caps.maxColorAttachmentBytesPerSample} (billed total incl. depth: ${GBUFFER_BYTE_COST_PER_SAMPLE} B/sample)`,
    });
  }
  if (caps.mrt4ColorBytesPerSample > 0 && caps.mrt4ColorBytesPerSample !== GBUFFER_COLOR_BYTES_PER_SAMPLE) {
    issues.push({
      severity: 'warning',
      code: 'MRT_FORMAT_DRIFT',
      message: `probe MRT formats occupy ${caps.mrt4ColorBytesPerSample} B/sample but the contract assumes ${GBUFFER_COLOR_BYTES_PER_SAMPLE}`,
    });
  }
  if (!caps.mrt4PipelineCreated) {
    issues.push({ severity: 'error', code: 'MRT4_PIPELINE_FAILED', message: '4-attachment G-buffer pipeline could not be created' });
  }
  if (config.fog.mode === 'froxel' && caps.maxStorageTexturesPerShaderStage < 4) {
    issues.push({ severity: 'error', code: 'FROXEL_STORAGE', message: 'froxel fog needs >= 4 storage textures per shader stage' });
  }
  if (!caps.timestampQuery) {
    issues.push({ severity: 'na', code: 'GPU_TIMING_NA', message: 'GPU ms is N/A; report CPU, presentation and quality only' });
  }
  if (config.inputMode === 'strict_screen' && (config.transport.deepLayer || config.transport.guardBandPixels > 0)) {
    issues.push({
      severity: 'error',
      code: 'STRICT_SCREEN_VIOLATION',
      message: 'deep layer / guard band cannot be used for indirect light queries in strict_screen',
    });
  }
  if (config.comparisonMode === 'expanded_inputs' && config.inputMode === 'strict_screen') {
    issues.push({
      severity: 'error',
      code: 'MISLABELLED_INPUTS',
      message: 'expanded_inputs cannot be recorded as a strict_screen result',
    });
  }
  if (config.fsss.enabled && config.fsss.variant === 'off') {
    issues.push({ severity: 'error', code: 'FSSS_VARIANT_MISSING', message: 'fsss.enabled requires an explicit variant' });
  }
  if (config.post.outputTransformCount > 1) {
    issues.push({ severity: 'warning', code: 'MULTIPLE_OUTPUT_TRANSFORMS', message: 'more than one output transform is being applied' });
  }
  return issues;
}

/** Maps config switches onto FeatureMatrix ids. Any enabled switch must exist in the truth table. */
const FEATURE_BINDINGS: ReadonlyArray<{ id: string; enabled: (config: RendererConfig) => boolean }> = [
  { id: 'xegtao', enabled: (c) => c.lighting.aoBackend === 'xegtao' },
  { id: 'pcss', enabled: (c) => c.lighting.shadowFilter === 'pcss' },
  { id: 'radiance_cascades', enabled: (c) => c.transport.backend === 'radiance_cascades' },
  { id: 'fsss_a', enabled: (c) => c.fsss.enabled && c.fsss.variant === 'normalized_multiscale_a' },
  { id: 'fog_froxel', enabled: (c) => c.fog.mode === 'froxel' },
  { id: 'fog_analytic', enabled: (c) => c.fog.mode === 'analytic' },
  { id: 'ssilvb_ao_diffuse', enabled: (c) => c.transport.backend === 'ssilvb' },
  { id: 'screen_space_reflection', enabled: (c) => c.reflection.enabled },
  { id: 'shared_representation', enabled: (c) => c.comparisonMode === 'shared_representation' },
  { id: 'direct_shadow_pcf', enabled: (c) => c.lighting.shadowMaps && c.lighting.shadowFilter === 'pcf' },
];

/**
 * P1.5: a valid RendererConfig may still select a feature the backend declares
 * unsupported. Capability validation alone cannot catch that, so the frozen
 * FeatureMatrix is cross-checked here. `planned` is reported as `na` (not an
 * error) because those switches describe the target pipeline, not a shipped one.
 */
export function validateFeatureSupport(config: RendererConfig, matrix: FeatureMatrix): CapabilityIssue[] {
  const issues: CapabilityIssue[] = [];
  if (config.backend !== matrix.backend) {
    issues.push({
      severity: 'error', code: 'FEATURE_MATRIX_BACKEND_MISMATCH',
      message: `config backend ${config.backend} does not match feature matrix ${matrix.backend}`,
    });
  }
  if (config.threeRevision !== matrix.threeRevision) {
    issues.push({
      severity: 'error', code: 'FEATURE_MATRIX_REVISION_MISMATCH',
      message: `config threeRevision ${config.threeRevision} does not match feature matrix ${matrix.threeRevision}`,
    });
  }
  for (const binding of FEATURE_BINDINGS) {
    if (!binding.enabled(config)) continue;
    const entry = matrix.features.find((feature) => feature.id === binding.id);
    if (!entry) {
      issues.push({
        severity: 'error', code: 'FEATURE_NOT_DECLARED',
        message: `${binding.id} is enabled in config but missing from the feature matrix`,
      });
      continue;
    }
    if (entry.status === 'unsupported' || entry.status === 'unavailable') {
      issues.push({
        severity: 'error', code: 'FEATURE_UNSUPPORTED',
        message: `${binding.id} is ${entry.status} on ${matrix.backend}: ${entry.reason ?? 'no reason given'}`,
      });
    } else if (entry.status === 'planned') {
      issues.push({
        severity: 'na', code: 'FEATURE_UNIMPLEMENTED',
        message: `${binding.id} is enabled but not implemented yet (${entry.milestone})`,
      });
    }
  }
  return issues;
}

export interface EnvironmentFrameLike {
  presetId: string;
  channels: EnvironmentChannels;
}

/**
 * P1.6 / doc 9.4: strict_screen GI misses must stay zero. Presentation IBL and
 * probe fallbacks are legitimate, but they may never be reported together with
 * strict screen-space results. This is the guard that makes the boundary
 * executable instead of a comment in a design doc.
 */
export function validateEnvironment(
  config: RendererConfig,
  index: EnvironmentIndex,
  binding: EnvironmentBinding,
  frame: EnvironmentFrameLike | null = null,
): CapabilityIssue[] {
  const issues: CapabilityIssue[] = [];
  const asset = index.assets.find((entry) => entry.id === binding.presetId);
  if (!asset) {
    issues.push({
      severity: 'error', code: 'ENV_PRESET_UNKNOWN',
      message: `binding ${binding.id} references unregistered preset ${binding.presetId}`,
    });
  } else if (asset.status !== 'available' || !asset.uri || !asset.sha256) {
    issues.push({
      severity: 'error', code: 'ENV_ASSET_UNAVAILABLE',
      message: `preset ${asset.id} is ${asset.status}; no cooked environment may be used as a benchmark input`,
    });
  }
  if (binding.inputMode !== config.inputMode) {
    issues.push({
      severity: 'error', code: 'ENV_BINDING_MODE_MISMATCH',
      message: `binding is ${binding.inputMode} but config is ${config.inputMode}`,
    });
  }
  const channels = binding.channels;
  if (channels.diffuseIrradiance !== config.lighting.environmentDiffuse) {
    issues.push({
      severity: 'error', code: 'ENV_DIFFUSE_CHANNEL_MISMATCH',
      message: 'binding diffuseIrradiance disagrees with lighting.environmentDiffuse',
    });
  }
  if (channels.specularRadiance !== config.lighting.environmentSpecular) {
    issues.push({
      severity: 'error', code: 'ENV_SPECULAR_CHANNEL_MISMATCH',
      message: 'binding specularRadiance disagrees with lighting.environmentSpecular',
    });
  }
  if (config.reflection.fallback === 'environment' && !channels.specularRadiance) {
    issues.push({
      severity: 'error', code: 'ENV_REFLECTION_FALLBACK_NO_SPECULAR',
      message: 'reflection fallback=environment requires specularRadiance to be enabled',
    });
  }
  if (binding.skyMotionReprojection && !channels.background) {
    issues.push({
      severity: 'warning', code: 'ENV_SKY_REPROJECTION_NO_BACKGROUND',
      message: 'background sky reprojection is enabled but no visible background is bound',
    });
  }

  const strict = config.inputMode === 'strict_screen';
  if (strict) {
    if (channels.giMissFallback || (frame?.channels.giMissFallback ?? false)) {
      issues.push({
        severity: 'error', code: 'STRICT_SCREEN_ENV_FALLBACK',
        message: 'strict_screen GI misses must stay zero; environment fallback is not allowed (doc 9.4)',
      });
    }
    for (const [name, enabled] of [
      ['diffuse', channels.diffuseIrradiance || (frame?.channels.diffuseIrradiance ?? false)],
      ['specular', channels.specularRadiance || (frame?.channels.specularRadiance ?? false)],
    ] as const) {
      if (enabled) {
        issues.push({
          severity: 'error', code: 'STRICT_SCREEN_IBL_MIXED',
          message: `${name} IBL is enabled in strict_screen; presentation IBL must not be mixed into strict results (doc 9.4)`,
        });
      }
    }
    if (config.transport.missPolicy !== 'zero_with_confidence') {
      issues.push({
        severity: 'error', code: 'STRICT_SCREEN_MISS_POLICY',
        message: `transport.missPolicy=${config.transport.missPolicy} must be zero_with_confidence in strict_screen`,
      });
    }
    if (config.reflection.fallback !== 'none') {
      issues.push({
        severity: 'error', code: 'STRICT_SCREEN_REFLECTION_FALLBACK',
        message: `reflection.fallback=${config.reflection.fallback} is disabled by default in strict_screen (doc feature table)`,
      });
    }
    if (config.lighting.environmentDiffuse || config.lighting.environmentSpecular) {
      issues.push({
        severity: 'error', code: 'STRICT_SCREEN_IBL_CONFIG',
        message: 'lighting.environmentDiffuse/Specular must both be false in strict_screen',
      });
    }
  }
  if (frame && frame.presetId !== binding.presetId) {
    // Environment A/B scans intentionally switch presets; only a mismatch with
    // no declared switch is suspicious. Callers pass frame=null for scan replays.
    issues.push({
      severity: 'warning', code: 'ENV_REPLAY_PRESET_DRIFT',
      message: `replay frame uses ${frame.presetId} but binding declares ${binding.presetId}`,
    });
  }
  return issues;
}
