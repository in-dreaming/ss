import type { PassExecutor, PipelineDefinition } from '../graph/types.js';
import { createDeferredExecutors, type ThreeBundle } from '../three/ThreeBundle.js';
import { DEFERRED_PASSES } from './passSpecs.js';

export function createDeferredPipeline(bundle: ThreeBundle): PipelineDefinition<ThreeBundle> {
  const executors: Map<string, PassExecutor<ThreeBundle>> = createDeferredExecutors(bundle);
  return {
    id: 'deferred_screen_space',
    label: 'Deferred + unified screen-space',
    description: 'Doc 5.1 P00–P18, M0–M3 (P3). Four-MRT GBuffer + MSAA, light-space shadow map with PCF, velocity reprojection, shared screen transport, SSR, froxel fog prefix, independent transparency pass and FXAA.',
    milestones: ['M0', 'M1', 'M2', 'M3'],
    passes: DEFERRED_PASSES,
    executors: () => executors,
  };
}
