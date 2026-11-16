import type { PbrSurfaceDesc } from '../../platform/three/createPlatform.js';
import { clamp, texture, uv } from '../../platform/three/tsl.js';
import { createAreaLightPrefilterFeature, AREA_LIGHT_PREFILTER_SIGNAL } from '../features/areaLightPrefilterFeature.js';
import {
  createForwardMaterialAdapter,
  createForwardShadingFeature,
  FORWARD_OPAQUE_SIGNAL,
} from '../features/forwardShadingFeature.js';
import { createFroxelFogFeature } from '../features/froxelFogFeature.js';
import { createLightClusterFeature, LIGHT_CULL_SIGNAL } from '../features/lightClusterFeature.js';
import { LOCAL_SHADOW_ATLAS_SIGNAL } from '../lighting/shadowAtlas.js';
import { createPresentFeature } from '../features/presentFeature.js';
import { createTemporalFeature } from '../features/temporalFeature.js';
import { createTransparencyFeature } from '../features/transparencyFeature.js';
import type { FrameContext, PipelineDefinition } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import type { ThreeBundle } from '../three/ThreeBundle.js';
import { assembleFeaturePipeline } from './featurePipeline.js';

/**
 * Second registered pipeline (`forward_pbr_baseline`): single-pass Forward PBR
 * + shared Shadow PCF + shared Froxel/Analytic Fog + Independent Transparency
 * + Temporal Reprojection + ACES/FXAA Present.
 *
 * Demonstrates real multi-pipeline extensibility:
 *  - Uses its own `ForwardMaterialAdapter` (no 4-MRT GBuffer attachments);
 *  - Uses pipeline-local transient signal `'fwd:OpaqueHDR'` without modifying
 *    the global `FRAME_SIGNALS` contract;
 *  - Reuses `shadow`, `froxel_fog`, `transparency`, `temporal` and `present`
 *    feature modules directly without code duplication.
 */
export function createForwardBaselinePipeline(
  bundle: ThreeBundle,
): PipelineDefinition<ThreeBundle, PbrSurfaceDesc> {
  const { session, shadowFeature, directLightingFeature } = bundle;

  const forwardShading = createForwardShadingFeature(session);
  const lightClusterFeature = createLightClusterFeature(session);
  const areaLightPrefilterFeature = createAreaLightPrefilterFeature(session);
  const fogFeature = createFroxelFogFeature(
    session,
    directLightingFeature.uniforms.lightDirection,
    'froxel',
    40,
    FORWARD_OPAQUE_SIGNAL,
  );
  const transparencyFeature = createTransparencyFeature(session);
  const temporalFeature = createTemporalFeature(session, true, false);
  const forwardGeomMask = clamp(texture(session.sceneDepth.textures[0]!, uv()).a, 0, 1);
  const presentFeature = createPresentFeature(session, forwardGeomMask);

  // Sync FXAA toggle with bundle's present state when activated.
  const materialAdapter = createForwardMaterialAdapter(
    session,
    shadowFeature,
    directLightingFeature,
  );

  // Forward pipeline reuses `directLightingFeature.update` for light state,
  // while executing `forwardShading`'s F01/P03/F02/F03 passes instead of P05a/P05b/P06.
  const lightSyncFeature = {
    id: 'forward_light_sync',
    passes: [] as const,
    update(ctx: FrameContext<RenderSession>): void {
      directLightingFeature.update(ctx);
    },
    createExecutors: () => new Map(),
  };

  return assembleFeaturePipeline<ThreeBundle>({
    id: 'forward_pbr_baseline',
    label: 'Forward PBR baseline (direct + fog)',
    description:
      'Heterogeneous comparison pipeline: depth prepass + single-target Forward PBR shading (no 4-MRT GBuffer, no screen-space GI/SSR), sharing shadow PCF, froxel fog, transparency and present modules.',
    milestones: ['M0', 'M1', 'M3'],
    session,
    resourcesHandle: bundle,
    features: [
      shadowFeature,
      lightSyncFeature,
      forwardShading,
      lightClusterFeature,
      areaLightPrefilterFeature,
      fogFeature,
      transparencyFeature,
      temporalFeature,
      presentFeature,
    ],
    worldLightDirection: directLightingFeature.uniforms.lightDirection,
    materialAdapter,
    localSignals: [
      FORWARD_OPAQUE_SIGNAL, LIGHT_CULL_SIGNAL,
      LOCAL_SHADOW_ATLAS_SIGNAL, AREA_LIGHT_PREFILTER_SIGNAL,
    ],
    signalFallbacks: {
      [FORWARD_OPAQUE_SIGNAL]: 'zero',
      [LIGHT_CULL_SIGNAL]: 'zero',
      [LOCAL_SHADOW_ATLAS_SIGNAL]: 'white',
      [AREA_LIGHT_PREFILTER_SIGNAL]: 'zero',
    },
    onActivate() {
      session.setMsaaSamples(0);
    },
  });
}
