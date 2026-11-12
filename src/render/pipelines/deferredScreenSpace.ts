import type { PbrSurfaceDesc } from '../../platform/three/createPlatform.js';
import type { PipelineDefinition } from '../graph/types.js';
import type { ThreeBundle } from '../three/ThreeBundle.js';
import { DEFERRED_PASSES } from './passSpecs.js';

export function createDeferredPipeline(
  bundle: ThreeBundle,
): PipelineDefinition<ThreeBundle, PbrSurfaceDesc> {
  return {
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
