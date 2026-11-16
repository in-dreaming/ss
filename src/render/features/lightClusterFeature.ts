import type { FrameContext, LocalSignal, PassExecutor, RenderPassSpec } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import { makePassSpec, type RenderFeature } from './types.js';

/** Ordering-only semantic signal. The compute pass writes a storage buffer, not an RT. */
export const LIGHT_CULL_SIGNAL: LocalSignal = 'light:ClusterTable';

export const LIGHT_CULL_PASS_SPEC: RenderPassSpec = makePassSpec(
  'P04c_LightCull',
  'P04c ClusteredLightCull · 32px tile x 16 log-depth slices (opaque + air tables)',
  'cull',
  'M1',
  ['GBufferDepth'],
  [LIGHT_CULL_SIGNAL],
  'cull',
  {
    condition: { kind: 'flag', path: 'lighting.clusteredCulling', equals: true },
    extent: 'render',
    usage: 'storage',
  },
);

export function createLightClusterFeature(session: RenderSession): RenderFeature {
  return {
    id: 'clustered_light_cull',
    passes: [LIGHT_CULL_PASS_SPEC],
    update(ctx: FrameContext<RenderSession>): void {
      session.clusters.uniforms.enabled.value = ctx.config.lighting.clusteredCulling ? 1 : 0;
    },
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();
      executors.set('P04c_LightCull', () => session.clusters.run());
      return executors;
    },
  };
}
