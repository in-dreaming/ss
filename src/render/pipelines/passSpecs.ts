import type { RenderPassSpec } from '../graph/types.js';
import { DECAL_PASS_SPECS } from '../features/decalFeature.js';
import { DIRECT_LIGHTING_PASS_SPECS } from '../features/directLightingFeature.js';
import { FROXEL_FOG_PASS_SPECS } from '../features/froxelFogFeature.js';
import { FSSS_PASS_SPECS } from '../features/fsssFeature.js';
import { GBUFFER_PASS_SPECS } from '../features/gbufferFeature.js';
import { GPU_CULL_PASS_SPEC } from '../features/gpuCullingFeature.js';
import { HIERARCHY_PASS_SPECS } from '../features/hierarchyFeature.js';
import { AREA_LIGHT_PREFILTER_PASS_SPEC } from '../features/areaLightPrefilterFeature.js';
import { LIGHT_CULL_PASS_SPEC } from '../features/lightClusterFeature.js';
import { PRESENT_PASS_SPECS } from '../features/presentFeature.js';
import { DISPLAY_POST_PASS_SPECS } from '../features/displayPostFeature.js';
import { REFLECTION_COMPOSE_PASS_SPECS } from '../features/reflectionComposeFeature.js';
import {
  CAUSTICS_PASS_SPEC,
  REFRACTION_WATER_PASS_SPECS,
} from '../features/refractionWaterFeature.js';
import { SHADOW_PASS_SPEC } from '../features/shadowFeature.js';
import { SKIN_DIFFUSION_PASS_SPECS } from '../features/skinDiffusionFeature.js';
import { CLASS_UPDATE_PASS_SPEC } from './featurePipeline.js';
import { TRANSPORT_PASS_SPECS } from '../features/ssilvbTransportFeature.js';
import { TEMPORAL_PASS_SPECS } from '../features/temporalFeature.js';
import { POST_PROCESS_PASS_SPECS } from '../features/postProcessFeature.js';
import { AVBOIT_PASS_SPECS } from '../features/avboitTransparencyFeature.js';
import { SHARED_VISIBILITY_PASS_SPECS } from '../features/sharedVisibilityFeature.js';
import { VRRT_PASS_SPECS } from '../features/vrrtFeature.js';
import { XEGTAO_PASS_SPECS } from '../features/xegtaoFeature.js';
import { RADIANCE_CASCADES_PASS_SPECS } from '../features/radianceCascadesFeature.js';
import { BEND_SSS_PASS_SPECS } from '../features/bendSssFeature.js';
import { SS_RESTIR_PASS_SPECS } from '../features/ssRestirFeature.js';
import { ATMOSPHERE_PASS_SPECS } from '../features/atmosphereFeature.js';
import { WEATHER_PASS_SPECS } from '../features/weatherWetnessFeature.js';
import { RESTIR_DI_PASS_SPECS } from '../features/restirDiFeature.js';
import { SHADOW_DENOISE_PASS_SPECS } from '../features/sigmaShadowFeature.js';
import { SHARC_PASS_SPECS } from '../features/sharcFeature.js';

/**
 * Declarative pass table for the deferred + unified screen-space pipeline
 * (doc 5.1 P00–P18), assembled directly from cohesive feature modules.
 *
 * Architectural guarantees after refactoring:
 *  - Every signal read in WGSL is honestly declared in `reads` (strictly required),
 *    `optionalReads` (backed by a semantic fallback texture when producer is skipped),
 *    or `historyReads` (explicit cross-frame t-1 dependency).
 *  - §2: `P04f_SharedVisibility` is ONE compute trace writing a real `u32`
 *    visibility bitmask storage buffer; `P04a`, `P06`, `P07a`, `P07a_SH` and
 *    `P07e` all consume it (no duplicate horizon search). `P04g-i` are the
 *    independent XeGTAO baseline, `P07f-i` the replaceable RC backend.
 *  - Declarative `PassCondition`s genuinely prune GPU passes and bind semantic
 *    fallback RenderTargets via `ResourcePool`.
 */
export const DEFERRED_PASSES: readonly RenderPassSpec[] = [
  CLASS_UPDATE_PASS_SPEC,
  ...ATMOSPHERE_PASS_SPECS,
  GPU_CULL_PASS_SPEC,
  SHADOW_PASS_SPEC,
  ...SHADOW_DENOISE_PASS_SPECS,
  CAUSTICS_PASS_SPEC,
  ...GBUFFER_PASS_SPECS,
  ...DECAL_PASS_SPECS,
  ...WEATHER_PASS_SPECS,
  ...VRRT_PASS_SPECS,
  ...SHARED_VISIBILITY_PASS_SPECS,
  ...XEGTAO_PASS_SPECS,
  ...HIERARCHY_PASS_SPECS,
  ...BEND_SSS_PASS_SPECS,
  LIGHT_CULL_PASS_SPEC,
  ...RESTIR_DI_PASS_SPECS,
  AREA_LIGHT_PREFILTER_PASS_SPEC,
  ...DIRECT_LIGHTING_PASS_SPECS,
  ...SHARC_PASS_SPECS,
  ...RADIANCE_CASCADES_PASS_SPECS,
  ...SS_RESTIR_PASS_SPECS,
  ...TRANSPORT_PASS_SPECS,
  ...SKIN_DIFFUSION_PASS_SPECS,
  ...REFLECTION_COMPOSE_PASS_SPECS,
  ...FROXEL_FOG_PASS_SPECS,
  ...FSSS_PASS_SPECS,
  ...REFRACTION_WATER_PASS_SPECS,
  ...AVBOIT_PASS_SPECS,
  ...TEMPORAL_PASS_SPECS,
  ...POST_PROCESS_PASS_SPECS,
  ...PRESENT_PASS_SPECS,
  ...DISPLAY_POST_PASS_SPECS,
];
