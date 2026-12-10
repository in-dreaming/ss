import type { PbrSurfaceDesc } from '../../platform/three/createPlatform.js';
import { AREA_LIGHT_PREFILTER_SIGNAL } from '../features/areaLightPrefilterFeature.js';
import { LIGHT_CULL_SIGNAL } from '../features/lightClusterFeature.js';
import { REFLECTION_LOCAL_SIGNALS } from '../features/reflectionComposeFeature.js';
import { LOCAL_SHADOW_ATLAS_SIGNAL } from '../lighting/shadowAtlas.js';
import type { PipelineDefinition } from '../graph/types.js';
import type { ThreeBundle } from '../three/ThreeBundle.js';
import { DEFERRED_PASSES } from './passSpecs.js';
import { SHARED_VISIBILITY_LOCAL_SIGNALS } from '../features/sharedVisibilityFeature.js';
import { VRRT_LOCAL_SIGNALS } from '../features/vrrtFeature.js';
import { XEGTAO_LOCAL_SIGNALS } from '../features/xegtaoFeature.js';
import { RC_LOCAL_SIGNALS } from '../features/radianceCascadesFeature.js';
import { BEND_SSS_LOCAL_SIGNALS } from '../features/bendSssFeature.js';
import { RESTIR_LOCAL_SIGNALS } from '../features/ssRestirFeature.js';
import { TRANSPORT_LOCAL_SIGNALS } from '../features/ssilvbTransportFeature.js';
import {
  AVBOIT_LOCAL_SIGNALS,
  OIT_TRANSMITTANCE_SIGNAL,
} from '../features/avboitTransparencyFeature.js';
import {
  FOG_LOCAL_SIGNALS,
  FOG_TRANSMITTANCE_TAUS_SIGNAL,
} from '../features/froxelFogFeature.js';
import { FSSS_LOCAL_SIGNALS } from '../features/fsssFeature.js';
import { DECAL_LOCAL_SIGNALS } from '../features/decalFeature.js';
import { SKIN_DIFFUSION_LOCAL_SIGNALS } from '../features/skinDiffusionFeature.js';
import { REFRACTION_WATER_LOCAL_SIGNALS } from '../features/refractionWaterFeature.js';
import { GPU_CULL_LOCAL_SIGNALS } from '../features/gpuCullingFeature.js';
import { TEMPORAL_LOCAL_SIGNALS } from '../features/temporalFeature.js';
import { POST_LOCAL_SIGNALS, POST_SIGNAL_FALLBACKS } from '../features/postProcessFeature.js';
import {
  DISPLAY_POST_LOCAL_SIGNALS,
  DISPLAY_POST_SIGNAL_FALLBACKS,
} from '../features/displayPostFeature.js';
import { ATMOSPHERE_LOCAL_SIGNALS } from '../features/atmosphereFeature.js';
import { WEATHER_LOCAL_SIGNALS } from '../features/weatherWetnessFeature.js';
import { RESTIR_DI_LOCAL_SIGNALS } from '../lighting/restirDi.js';
import { SHADOW_BLOCKER_LOCAL_SIGNALS } from '../lighting/shadowBlockerHierarchy.js';
import { SIGMA_SHADOW_LOCAL_SIGNALS, SIGMA_SHADOW_SIGNAL } from '../lighting/sigmaShadow.js';
import { SHARC_LOCAL_SIGNALS } from '../transport/sharcCache.js';

/** All pipeline-private semantic signals used by chapter-2/3/4/5/6/7/8/11/12 features. */
export const DEFERRED_LOCAL_SIGNALS = [
  LIGHT_CULL_SIGNAL,
  LOCAL_SHADOW_ATLAS_SIGNAL,
  AREA_LIGHT_PREFILTER_SIGNAL,
  ...ATMOSPHERE_LOCAL_SIGNALS,
  ...WEATHER_LOCAL_SIGNALS,
  ...SHADOW_BLOCKER_LOCAL_SIGNALS,
  ...SIGMA_SHADOW_LOCAL_SIGNALS,
  ...RESTIR_DI_LOCAL_SIGNALS,
  ...SHARC_LOCAL_SIGNALS,
  ...GPU_CULL_LOCAL_SIGNALS,
  ...REFLECTION_LOCAL_SIGNALS,
  ...VRRT_LOCAL_SIGNALS,
  ...SHARED_VISIBILITY_LOCAL_SIGNALS,
  ...XEGTAO_LOCAL_SIGNALS,
  ...BEND_SSS_LOCAL_SIGNALS,
  ...RC_LOCAL_SIGNALS,
  ...RESTIR_LOCAL_SIGNALS,
  ...TRANSPORT_LOCAL_SIGNALS,
  ...FOG_LOCAL_SIGNALS,
  ...FSSS_LOCAL_SIGNALS,
  ...AVBOIT_LOCAL_SIGNALS,
  ...DECAL_LOCAL_SIGNALS,
  ...SKIN_DIFFUSION_LOCAL_SIGNALS,
  ...REFRACTION_WATER_LOCAL_SIGNALS,
  ...TEMPORAL_LOCAL_SIGNALS,
  ...POST_LOCAL_SIGNALS,
  ...DISPLAY_POST_LOCAL_SIGNALS,
] as const;

/** Semantic fallbacks for every conditionally-produced local signal. */
export const DEFERRED_SIGNAL_FALLBACKS = {
  [LIGHT_CULL_SIGNAL]: 'zero',
  [LOCAL_SHADOW_ATLAS_SIGNAL]: 'white',
  [AREA_LIGHT_PREFILTER_SIGNAL]: 'zero',
  ...Object.fromEntries(ATMOSPHERE_LOCAL_SIGNALS.map((s) => [s, 'zero' as const])),
  ...Object.fromEntries(WEATHER_LOCAL_SIGNALS.map((s) => [s, 'zero' as const])),
  ...Object.fromEntries(SHADOW_BLOCKER_LOCAL_SIGNALS.map((s) => [s, 'zero' as const])),
  ...Object.fromEntries(SIGMA_SHADOW_LOCAL_SIGNALS.map((s) => [
    s,
    s === SIGMA_SHADOW_SIGNAL ? ('white' as const) : ('zero' as const),
  ])),
  ...Object.fromEntries(RESTIR_DI_LOCAL_SIGNALS.map((s) => [s, 'zero' as const])),
  ...Object.fromEntries(SHARC_LOCAL_SIGNALS.map((s) => [s, 'zero' as const])),
  ...Object.fromEntries(GPU_CULL_LOCAL_SIGNALS.map((s) => [s, 'zero' as const])),
  ...Object.fromEntries(REFLECTION_LOCAL_SIGNALS.map((s) => [s, 'zero' as const])),
  ...Object.fromEntries(VRRT_LOCAL_SIGNALS.map((s) => [s, 'zero' as const])),
  ...Object.fromEntries(SHARED_VISIBILITY_LOCAL_SIGNALS.map((s) => [s, 'zero' as const])),
  ...Object.fromEntries(XEGTAO_LOCAL_SIGNALS.map((s) => [s, 'zero' as const])),
  ...Object.fromEntries(BEND_SSS_LOCAL_SIGNALS.map((s) => [s, 'white' as const])),
  ...Object.fromEntries(RC_LOCAL_SIGNALS.map((s) => [s, 'zero' as const])),
  ...Object.fromEntries(RESTIR_LOCAL_SIGNALS.map((s) => [s, 'zero' as const])),
  ...Object.fromEntries(TRANSPORT_LOCAL_SIGNALS.map((s) => [s, 'zero' as const])),
  [FOG_TRANSMITTANCE_TAUS_SIGNAL]: 'white',
  ...Object.fromEntries(FSSS_LOCAL_SIGNALS.map((s) => [s, 'zero' as const])),
  ...Object.fromEntries(AVBOIT_LOCAL_SIGNALS.map((s) => [
    s,
    s === OIT_TRANSMITTANCE_SIGNAL ? ('white' as const) : ('zero' as const),
  ])),
  ...Object.fromEntries(DECAL_LOCAL_SIGNALS.map((s) => [s, 'zero' as const])),
  ...Object.fromEntries(SKIN_DIFFUSION_LOCAL_SIGNALS.map((s) => [s, 'zero' as const])),
  ...Object.fromEntries(REFRACTION_WATER_LOCAL_SIGNALS.map((s) => [s, 'zero' as const])),
  ...Object.fromEntries(TEMPORAL_LOCAL_SIGNALS.map((s) => [s, 'zero' as const])),
  ...POST_SIGNAL_FALLBACKS,
  ...DISPLAY_POST_SIGNAL_FALLBACKS,
} as const;

export function createDeferredPipeline(
  bundle: ThreeBundle,
): PipelineDefinition<ThreeBundle, PbrSurfaceDesc> {
  return {
    localSignals: [...DEFERRED_LOCAL_SIGNALS],
    signalFallbacks: DEFERRED_SIGNAL_FALLBACKS,
    id: 'deferred_screen_space',
    label: 'Deferred + unified screen-space',
    description:
      'Doc 5.1 P00–P18, M0–M5. Modular 4-MRT GBuffer + MSAA, clustered light + shadows, shared u32 SSILVB visibility bitmask, XeGTAO baseline, radiance cascades, SH2 rough-spec GI, controlled multi-bounce, SSR, froxel fog, FSSS-A, transparency and FXAA.',
    milestones: ['M0', 'M1', 'M2', 'M3', 'M4', 'M5'],
    passes: DEFERRED_PASSES,
    materialAdapter: bundle.deferredMaterialAdapter,
    executors: () => bundle.deferredExecutors,
    activate() {
      bundle.session.setMsaaSamples(bundle.msaaSamples);
    },
  };
}
