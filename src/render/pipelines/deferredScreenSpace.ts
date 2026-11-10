import type { PassExecutor, PipelineDefinition } from '../graph/types.js';
import { createDeferredExecutors, type ThreeBundle } from '../three/ThreeBundle.js';
import { DEFERRED_PASSES } from './passSpecs.js';

export function createDeferredPipeline(bundle: ThreeBundle): PipelineDefinition<ThreeBundle> {
  const executors: Map<string, PassExecutor<ThreeBundle>> = createDeferredExecutors(bundle);
  return {
    id: 'deferred_screen_space',
    label: 'Deferred + unified screen-space',
    description: 'Doc 5.1 P00–P18, M0–M3. Four-MRT GBuffer, deferred direct light, shared screen transport, SSR, analytic fog and FSSS-A.',
    milestones: ['M0', 'M1', 'M2', 'M3'],
    passes: DEFERRED_PASSES,
    executors: () => executors,
  };
}
