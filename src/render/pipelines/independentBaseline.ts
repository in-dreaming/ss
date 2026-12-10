import type { PbrSurfaceDesc } from '../../platform/three/createPlatform.js';
import {
  AREA_LIGHT_PREFILTER_SIGNAL,
  createAreaLightPrefilterFeature,
} from '../features/areaLightPrefilterFeature.js';
import {
  FOG_LOCAL_SIGNALS,
  FOG_TRANSMITTANCE_TAUS_SIGNAL,
  createFroxelFogFeature,
} from '../features/froxelFogFeature.js';
import {
  LIGHT_CULL_SIGNAL,
  createLightClusterFeature,
} from '../features/lightClusterFeature.js';
import { createPresentFeature } from '../features/presentFeature.js';
import {
  INDEPENDENT_LOCAL_SIGNALS,
  createIndependentMaterialAdapter,
  createThreeIndependentFeature,
} from '../features/threeIndependentFeature.js';
import { createTransparencyFeature } from '../features/transparencyFeature.js';
import type { FrameContext, PipelineDefinition } from '../graph/types.js';
import { LOCAL_SHADOW_ATLAS_SIGNAL } from '../lighting/shadowAtlas.js';
import type { RenderSession } from '../session/RenderSession.js';
import type { ThreeBundle } from '../three/ThreeBundle.js';
import { assembleFeaturePipeline } from './featurePipeline.js';

/**
 * §9.1 Arm A (`independent`) — Three.js Official Independent Baseline Pipeline.
 *
 * Registered in `PipelineRegistry` as `'three_independent_baseline'` alongside
 * `'deferred_screen_space'` (Arm B/C/D) and `'forward_pbr_baseline'`.
 *
 * Shares the EXACT SAME scene assets, lights, shadow maps, clustered culling,
 * froxel fog, transparency and single-ACES present pass, while replacing the
 * unified screen-space transport/reflection/temporal stack with Three.js r187's
 * official independent `SSGINode`, `SSRNode` and `TRAANode` (connected via the
 * dedicated Doc §4.2 UV→NDC velocity adapter `I03_VelocityNdcAdapter`).
 */
export function createIndependentBaselinePipeline(
  bundle: ThreeBundle,
): PipelineDefinition<ThreeBundle, PbrSurfaceDesc> {
  const { session, shadowFeature, directLightingFeature } = bundle;

  const independentFeature = createThreeIndependentFeature(
    session,
    shadowFeature,
    directLightingFeature,
  );
  const lightClusterFeature = createLightClusterFeature(session);
  const areaLightPrefilterFeature = createAreaLightPrefilterFeature(session);
  const fogFeature = createFroxelFogFeature(
    session,
    directLightingFeature.uniforms.lightDirection,
    'froxel',
    40,
    'ClearOpaqueHDR',
    false,
  );
  const transparencyFeature = createTransparencyFeature(session);
  // Let presentFeature use its default guard-band-aware `displayUV` 1x sceneDepth mask.
  const presentFeature = createPresentFeature(session, undefined, false, false);

  const materialAdapter = createIndependentMaterialAdapter(session);

  const lightSyncFeature = {
    id: 'independent_light_sync',
    passes: [] as const,
    update(ctx: FrameContext<RenderSession>): void {
      directLightingFeature.update(ctx, false);
    },
    createExecutors: () => new Map(),
  };

  return assembleFeaturePipeline<ThreeBundle>({
    id: 'three_independent_baseline',
    label: 'Arm A · Three.js Independent (SSGINode + SSRNode + TRAANode)',
    description:
      'Doc §13.1 Arm A independent baseline built on Three.js official SSGINode, SSRNode and TRAANode (with dedicated UV->NDC velocity adapter), sharing identical assets, lighting, shadows, fog and output transform with deferred_screen_space.',
    milestones: ['M0', 'M1', 'M2', 'M3'],
    session,
    resourcesHandle: bundle,
    features: [
      shadowFeature,
      lightSyncFeature,
      lightClusterFeature,
      areaLightPrefilterFeature,
      independentFeature,
      fogFeature,
      transparencyFeature,
      presentFeature,
    ],
    worldLightDirection: directLightingFeature.uniforms.lightDirection,
    materialAdapter,
    localSignals: [
      ...INDEPENDENT_LOCAL_SIGNALS,
      LIGHT_CULL_SIGNAL,
      LOCAL_SHADOW_ATLAS_SIGNAL,
      AREA_LIGHT_PREFILTER_SIGNAL,
      ...FOG_LOCAL_SIGNALS,
    ],
    signalFallbacks: {
      [LIGHT_CULL_SIGNAL]: 'zero',
      [LOCAL_SHADOW_ATLAS_SIGNAL]: 'white',
      [AREA_LIGHT_PREFILTER_SIGNAL]: 'zero',
      [FOG_TRANSMITTANCE_TAUS_SIGNAL]: 'white',
    },
    onActivate() {
      session.bendSss.uniforms.enabled.value = 0;
      // Three.js TRAANode explicitly requires MSAA disabled.
      session.setMsaaSamples(0);
    },
  });
}
