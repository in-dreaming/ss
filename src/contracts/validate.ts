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

/**
 * Single source of truth for the strict_screen CONFIG-level isolation rules
 * (doc 9.4). Both `validateEnvironment` and the runtime `setConfig` boundary
 * call this, so the inline runtime guard and the contract validator can never
 * drift apart again (R-07). Channel/frame-level strict rules stay in
 * `validateEnvironment`; this helper only owns config switches.
 */
export function strictScreenConfigIssues(config: RendererConfig): CapabilityIssue[] {
  if (config.inputMode !== 'strict_screen') return [];
  const issues: CapabilityIssue[] = [];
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
  if (config.reflection.planarReflection) {
    issues.push({
      severity: 'error', code: 'STRICT_SCREEN_PLANAR_REFLECTION',
      message: 'reflection.planarReflection renders an extra mirrored view and is forbidden in strict_screen',
    });
  }
  if (config.lighting.environmentDiffuse || config.lighting.environmentSpecular) {
    issues.push({
      severity: 'error', code: 'STRICT_SCREEN_IBL_CONFIG',
      message: 'lighting.environmentDiffuse/Specular must both be false in strict_screen',
    });
  }
  if (config.atmosphere.enabled && config.atmosphere.dynamicSkyIbl) {
    issues.push({
      severity: 'error', code: 'STRICT_SCREEN_ATMOSPHERE_IBL',
      message: 'atmosphere.dynamicSkyIbl injects external sky IBL and must be false in strict_screen',
    });
  }
  if (config.transport.sharcCache) {
    issues.push({
      severity: 'error', code: 'STRICT_SCREEN_SHARC_CACHE',
      message: 'transport.sharcCache persists off-screen world-space radiance (Arm D expanded_inputs only) and is forbidden in strict_screen',
    });
  }
  return issues;
}

/**
 * R-01 / R-04 / R-10: a handful of enum/count values are declared in the
 * frozen config but have no GPU consumer this round. The contract-level
 * `validateCapabilities` only emits a warning for them; the runtime boundary
 * must refuse values the renderer would silently ignore instead of pretending
 * to honour them. Dead *scalar* fields (zero GPU read) are documented and
 * disabled in the HUD rather than rejected, because their legal value range
 * is still meaningful as contract metadata.
 */
export function validateImplementedValues(config: RendererConfig): CapabilityIssue[] {
  const issues: CapabilityIssue[] = [];
  if (config.post.outputTransformCount !== 1) {
    issues.push({
      severity: 'error', code: 'POST_OUTPUT_TRANSFORM_UNSUPPORTED',
      message: `post.outputTransformCount=${config.post.outputTransformCount}: P17 applies strictly one Domain B output transform (ToneMapper / 32^3 LUT + OETF); other counts are forbidden`,
    });
  }
  return issues;
}

/** Maps config switches onto FeatureMatrix ids. Any enabled switch must exist in the truth table. */
const FEATURE_BINDINGS: ReadonlyArray<{ id: string; enabled: (config: RendererConfig) => boolean }> = [
  { id: 'xegtao', enabled: (c) => c.lighting.aoBackend === 'xegtao' },
  { id: 'pcss', enabled: (c) => c.lighting.shadowFilter === 'pcss' },
  { id: 'radiance_cascades', enabled: (c) => c.transport.backend === 'radiance_cascades' },
  { id: 'fsss_a', enabled: (c) => c.fsss.enabled && c.fsss.variant === 'normalized_multiscale_a' },
  { id: 'fsss_b', enabled: (c) => c.fsss.enabled && c.fsss.variant === 'paper_b' },
  {
    id: 'fsss_transparent_sources',
    enabled: (c) => c.fsss.enabled && c.fsss.transparentSources && c.fsss.variant !== 'off',
  },
  { id: 'fog_froxel', enabled: (c) => c.fog.mode === 'froxel' },
  { id: 'fog_temporal', enabled: (c) => c.fog.mode === 'froxel' && c.fog.historyMaxFrames > 0 },
  { id: 'fog_rgb_transmittance', enabled: (c) => c.fog.mode !== 'off' && c.fog.transmittance === 'rgb' },
  { id: 'fog_analytic', enabled: (c) => c.fog.mode === 'analytic' },
  { id: 'ssilvb_ao_diffuse', enabled: (c) => c.transport.backend === 'ssilvb' },
  { id: 'screen_space_reflection', enabled: (c) => c.reflection.enabled },
  { id: 'shared_representation', enabled: (c) => c.comparisonMode === 'shared_representation' },
  // §2 chapter-2 wiring: every switch below now owns a real GPU consumer and
  // a matching SIGNED assertion in tools/p2/verify-gi-transport.mjs. Keeping
  // them in the binding table is what stops a future status flip from silently
  // advertising an unimplemented backend.
  {
    id: 'shared_visibility_bitmask',
    enabled: (c) => c.lighting.aoBackend === 'shared_ssilvb' || c.lighting.aoBackend === 'xegtao'
      || c.transport.backend === 'ssilvb' || c.transport.backend === 'radiance_cascades',
  },
  { id: 'rough_specular_gi', enabled: (c) => c.transport.backend !== 'none' },
  { id: 'multi_bounce_gi', enabled: (c) => c.transport.multiBounce },
  { id: 'guard_band_inputs', enabled: (c) => c.transport.guardBandPixels > 0 },
  { id: 'second_depth_layer', enabled: (c) => c.transport.deepLayer },
  { id: 'registered_probe_miss', enabled: (c) => c.transport.missPolicy === 'registered_probe' },
  { id: 'dynamic_gi_history', enabled: (c) => c.transport.backend !== 'none' },
  { id: 'direct_shadow_pcf', enabled: (c) => c.lighting.shadowMaps && c.lighting.shadowFilter === 'pcf' },
  // M1 §1.1-§1.6: every new lighting switch must be cross-checked against the
  // frozen matrix, otherwise a config could enable a feature the backend
  // declares `unsupported`/`planned` with no diagnostic.
  { id: 'multi_light_buffer', enabled: (c) => c.lighting.maxLights > 1 },
  { id: 'clustered_light_culling', enabled: (c) => c.lighting.clusteredCulling },
  { id: 'csm_shadow_atlas', enabled: (c) => c.lighting.shadowCascades > 1 },
  { id: 'contact_shadows', enabled: (c) => c.lighting.contactShadows },
  { id: 'ltc_area_lights', enabled: (c) => c.lighting.ltcAreaLights },
  { id: 'ies_profiles', enabled: (c) => c.lighting.iesProfiles },
  // §1.7 extended emitters must be backed by a declared matrix status.
  { id: 'extended_light_shapes', enabled: (c) => c.lighting.extendedLightShapes },
  // §1.7 M4: area-emitter shadow slots + anisotropic PCSS.
  { id: 'area_light_shadows', enabled: (c) => c.lighting.areaLightShadows },
  // §1.7 M4: analytic cubic-eigenvalue ltc_disk (true by default).
  { id: 'analytic_disk_ltc', enabled: (c) => c.lighting.analyticDiskLtc },
  // §1.9: cosine-space texture UV / on-demand dynamic-screen GPU pyramid.
  { id: 'cosine_space_quad_uv', enabled: (c) => c.lighting.cosineSpaceQuadUv },
  { id: 'dynamic_screen_prefilter', enabled: (c) => c.lighting.dynamicScreenPrefilter },
  // §5.1-§5.3: hierarchical Hi-Z SSR, P09 specular resolve, PCC probes & planar reflection.
  { id: 'hiz_ray_marching', enabled: (c) => c.reflection.enabled && c.reflection.hiZTracing },
  { id: 'specular_temporal_resolve', enabled: (c) => c.reflection.enabled && c.reflection.historyMaxFrames > 0 },
  { id: 'parallax_reflection_probes', enabled: (c) => c.reflection.fallback === 'probe' },
  { id: 'planar_reflection', enabled: (c) => c.reflection.planarReflection },
  // §3: AVBOIT adaptive voxel OIT & deterministic Compute GPU particles.
  { id: 'avboit_transparency', enabled: (c) => c.transparency.mode === 'avboit' },
  { id: 'transparent_particles', enabled: (c) => c.transparency.particles && c.transparency.particlePreset !== 'off' },
  // §6: 24 B/sample GBuffer precision & M4–M5 advanced surface materials.
  { id: 'gbuffer_precision_24b', enabled: () => true },
  { id: 'transmission_refraction', enabled: (c) => c.materials.transmission },
  { id: 'water_surface', enabled: (c) => c.materials.water },
  { id: 'skin_diffusion', enabled: (c) => c.materials.skinDiffusion },
  { id: 'extended_pbr_lobes', enabled: (c) => c.materials.extendedPbr },
  { id: 'hair_cards', enabled: (c) => c.materials.hair },
  { id: 'depth_decals', enabled: (c) => c.materials.decals },
  { id: 'parallax_occlusion_mapping', enabled: (c) => c.materials.pom },
  // §7: Complete dynamic geometry motion contract & GPU-driven culling / LOD / drawIndirect.
  { id: 'motion_contract', enabled: () => true },
  { id: 'gpu_culling_lod', enabled: (c) => c.culling.enabled },
  // §8: Full TAA/TAAU, Scene-Linear P16_Post, 3-tier Resolution + JBU, and P07a 2-MRT + REBLUR-lite.
  { id: 'temporal_aa', enabled: (c) => c.post.taa },
  { id: 'post_auto_exposure', enabled: (c) => c.post.autoExposure },
  { id: 'post_bloom', enabled: (c) => c.post.bloom },
  { id: 'post_dof', enabled: (c) => c.post.depthOfField },
  { id: 'post_motion_blur', enabled: (c) => c.post.motionBlur },
  { id: 'jbu_upsampling', enabled: () => true },
  { id: 'dynamic_resolution', enabled: (c) => c.resolution.dynamic },
  { id: 'reblur_mrt_transport', enabled: (c) => c.transport.backend !== 'none' },
  // §11: 2nd-generation screen-space breakthroughs (SSSR, BendSSS, SS-ReSTIR GI, RC Bilinear Fix & Guiding).
  { id: 'stochastic_vndf_ssr', enabled: (c) => c.reflection.enabled && c.reflection.tracingMode === 'stochastic_vndf' },
  { id: 'bend_screen_space_shadows', enabled: (c) => c.lighting.contactShadows && c.lighting.screenShadowMode === 'bend_sss' },
  { id: 'ss_restir_gi', enabled: (c) => c.transport.backend === 'ss_restir' },
  { id: 'rc_bilinear_fix', enabled: (c) => c.transport.backend === 'radiance_cascades' && c.transport.rcBilinearFix },
  { id: 'rc_importance_guiding', enabled: (c) => c.transport.backend === 'ss_restir' && c.transport.rcGuiding },
  // §12: Newton-method refraction & light-space caustics, Hillaire 2020 atmosphere/TOD, screen-space weather, advanced volumetric fog.
  { id: 'newton_refraction', enabled: (c) => c.materials.newtonRefraction && (c.materials.transmission || c.materials.water) },
  { id: 'light_space_caustics', enabled: (c) => c.materials.caustics && (c.materials.transmission || c.materials.water) },
  { id: 'physical_atmosphere_tod', enabled: (c) => c.atmosphere.enabled },
  { id: 'screen_space_weather', enabled: (c) => c.weather.enabled },
  { id: 'volumetric_self_shadowing', enabled: (c) => c.fog.mode === 'froxel' && c.fog.selfShadowing },
  { id: 'reflection_path_fog', enabled: (c) => c.fog.mode !== 'off' && c.fog.reflectionFog && c.reflection.enabled },
  // §13: Modular 3-Domain PostProcessFeatures stack (Domain A optical, Domain B ToneMappers & 32^3 LUT, Domain C imaging & Scopes).
  { id: 'post_lens_flare_glare', enabled: (c) => c.post.lensFlare || c.post.anamorphicStreak || c.post.starburst },
  { id: 'post_halation_lens_dirt', enabled: (c) => c.post.halation || (c.post.bloom && c.post.lensDirtIntensity > 0) },
  { id: 'post_local_tonemap', enabled: (c) => c.post.localToneMap },
  { id: 'post_tonemapper_suite', enabled: (c) => c.post.toneMapper !== 'aces_fitted' },
  { id: 'post_color_grading_3dlut', enabled: (c) => c.post.colorGrading },
  { id: 'post_cas_sharpen', enabled: (c) => c.post.sharpen },
  { id: 'post_smaa_1x', enabled: (c) => c.post.smaa },
  { id: 'post_lens_optics_film', enabled: (c) => c.post.lensDistortion || c.post.chromaticAberration || c.post.vignette || c.post.filmGrain || c.post.dithering },
  { id: 'post_stylized_filters', enabled: (c) => c.post.outline || c.post.kuwahara || c.post.retro },
  { id: 'post_gpu_color_scopes', enabled: (c) => c.post.colorScopes !== 'off' },
  // §14: ReSTIR DI, Blocker Hierarchy + SIGMA-lite, Tetrahedral TSM, Arm D SHaRC, Reversed-Z, Clustered Decals & Visibility Buffer.
  { id: 'restir_di', enabled: (c) => c.lighting.directMode === 'restir_di' },
  { id: 'shadow_blocker_hierarchy', enabled: (c) => c.lighting.shadowMaps && c.lighting.shadowBlockerHierarchy },
  { id: 'sigma_lite_shadow_denoiser', enabled: (c) => c.lighting.shadowMaps && c.lighting.shadowDenoiser === 'sigma_lite' },
  { id: 'tetrahedral_shadow_mapping', enabled: (c) => c.lighting.shadowMaps && c.lighting.pointShadowBackend !== 'cubemap_6face' },
  { id: 'sharc_world_radiance_cache', enabled: (c) => c.transport.sharcCache },
  { id: 'reversed_z_depth', enabled: (c) => c.coordinates.depth === 'reversed' },
  { id: 'clustered_decals', enabled: (c) => c.materials.decals },
  { id: 'visibility_buffer_deferred', enabled: (c) => c.pipelineId === 'visibility_buffer_deferred' },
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
    // Config-level strict rules live in one place (strictScreenConfigIssues),
    // shared with the runtime setConfig boundary. Only binding/frame-level
    // channel rules remain below.
    issues.push(...strictScreenConfigIssues(config));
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
