/**
 * §14.5 — Experimental Pipeline #4: `visibility_buffer_deferred`.
 *
 * Registered alongside `deferred_screen_space`, `forward_pbr_baseline`, and
 * `three_independent_baseline` in `PipelineRegistry`. Replaces the 24 B/sample
 * 4-MRT `P02_GBuffer` raster pass with an 8 B/sample `rg32uint` Visibility
 * Buffer (`V01_VisibilityRaster`) + zero-overdraw Compute `16×16` indirect tile
 * material shading (`V02_VisibilityResolve`), then shares the ENTIRE downstream lighting,
 * ReSTIR DI, Blocker Hi-Z, SIGMA-lite, SHaRC, SSILVB/RC/ReSTIR GI, Froxel Fog,
 * AVBOIT, Temporal, and PostProcess graph!
 */
import type { PbrSurfaceDesc } from '../../platform/three/createPlatform.js';
import type { PassExecutor, PipelineDefinition, RenderPassSpec } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import type { ThreeBundle } from '../three/ThreeBundle.js';
import {
  VISIBILITY_BUFFER_PASS_SPECS,
  VISIBILITY_BUFFER_SIGNAL,
  VISIBILITY_LOCAL_SIGNALS,
  createVisibilityBufferFeature,
  createVisibilityDrawTable,
  createVisibilityMaterialAdapter,
  type VisibilityBufferFeature,
} from '../features/visibilityBufferFeature.js';
import { DEFERRED_LOCAL_SIGNALS, DEFERRED_SIGNAL_FALLBACKS } from './deferredScreenSpace.js';
import { DEFERRED_PASSES } from './passSpecs.js';

export interface VisibilityBufferPipelineHandle {
  readonly definition: PipelineDefinition<ThreeBundle, PbrSurfaceDesc>;
  readonly feature: VisibilityBufferFeature;
}

export function createVisibilityBufferPipeline(
  bundle: ThreeBundle,
): VisibilityBufferPipelineHandle {
  const { session } = bundle;
  const table = createVisibilityDrawTable();
  const feature = createVisibilityBufferFeature(session, table);
  const materialAdapter = createVisibilityMaterialAdapter(session, table);

  // Replace P02_GBuffer + P03_Velocity in DEFERRED_PASSES with V01 + V02 + P03_Velocity
  const passes: RenderPassSpec[] = [];
  for (const spec of DEFERRED_PASSES) {
    if (spec.id === 'P02_GBuffer') {
      passes.push(...VISIBILITY_BUFFER_PASS_SPECS);
      continue;
    }
    if (spec.id === 'P03_Velocity') continue;
    passes.push(spec);
  }

  let cachedExecutors: Map<string, PassExecutor<ThreeBundle>> | null = null;
  const getExecutors = (): Map<string, PassExecutor<ThreeBundle>> => {
    if (cachedExecutors) return cachedExecutors;
    const map = new Map<string, PassExecutor<ThreeBundle>>(bundle.deferredExecutors);
    for (const [id, exec] of feature.createExecutors()) {
      map.set(id, (outerCtx) => {
        const innerCtx = { ...outerCtx, resources: session };
        if (id === 'V01_VisibilityRaster') {
          feature.update?.(innerCtx);
        }
        exec(innerCtx);
      });
    }
    cachedExecutors = map;
    return map;
  };

  const definition: PipelineDefinition<ThreeBundle, PbrSurfaceDesc> = {
    id: 'visibility_buffer_deferred',
    label: 'Visibility Buffer Deferred (8 B/sample RG32UI · Experimental #4)',
    description:
      '§14.5 Experimental Pipeline #4: ultra-thin 8 B/sample integer RG32UI Visibility Buffer raster (V01) + [8,8,1] Compute 16×16 tile classification + zero-overdraw indirect per-material tile shading (V02) feeding the full unified screen-space lighting/GI/fog/post stack.',
    milestones: ['M0', 'M1', 'M2', 'M3', 'M4', 'M5'],
    localSignals: [...DEFERRED_LOCAL_SIGNALS, ...VISIBILITY_LOCAL_SIGNALS],
    signalFallbacks: {
      ...DEFERRED_SIGNAL_FALLBACKS,
      [VISIBILITY_BUFFER_SIGNAL]: 'zero',
    },
    passes,
    materialAdapter,
    executors: getExecutors,
    activate() {
      table.reset();
      session.setMsaaSamples(0);
    },
  };

  return { definition, feature };
}
