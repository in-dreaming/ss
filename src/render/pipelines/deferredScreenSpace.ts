import type { PbrSurfaceDesc } from '../../platform/three/createPlatform.js';
import { AREA_LIGHT_PREFILTER_SIGNAL } from '../features/areaLightPrefilterFeature.js';
import { LIGHT_CULL_SIGNAL } from '../features/lightClusterFeature.js';
import { REFLECTION_LOCAL_SIGNALS } from '../features/reflectionComposeFeature.js';
import { LOCAL_SHADOW_ATLAS_SIGNAL } from '../lighting/shadowAtlas.js';
import type { PipelineDefinition } from '../graph/types.js';
import type { ThreeBundle } from '../three/ThreeBundle.js';
import { DEFERRED_PASSES } from './passSpecs.js';

export function createDeferredPipeline(
  bundle: ThreeBundle,
): PipelineDefinition<ThreeBundle, PbrSurfaceDesc> {
  return {
    localSignals: [
      LIGHT_CULL_SIGNAL,
      LOCAL_SHADOW_ATLAS_SIGNAL,
      AREA_LIGHT_PREFILTER_SIGNAL,
      ...REFLECTION_LOCAL_SIGNALS,
    ],
    signalFallbacks: {
      [LIGHT_CULL_SIGNAL]: 'zero',
      [LOCAL_SHADOW_ATLAS_SIGNAL]: 'white',
      [AREA_LIGHT_PREFILTER_SIGNAL]: 'zero',
      ...Object.fromEntries(REFLECTION_LOCAL_SIGNALS.map((s) => [s, 'zero' as const])),
    },
    id: 'deferred_screen_space',
    label: 'Deferred + unified screen-space',
    description:
      'Doc 5.1 P00–P18, M0–M3. Modular 4-MRT GBuffer + MSAA, light-space shadow PCF, velocity reprojection, SSILVB transport, SSR, froxel fog, decoupled FSSS-A, independent transparency and FXAA.',
    milestones: ['M0', 'M1', 'M2', 'M3'],
    passes: DEFERRED_PASSES,
    materialAdapter: bundle.deferredMaterialAdapter,
    executors: () => bundle.deferredExecutors,
    activate() {
      bundle.session.setMsaaSamples(bundle.msaaSamples);
    },
  };
}
