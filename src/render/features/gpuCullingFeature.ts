/**
 * §7.2 GPU Culling, Prev-Frame Reprojected ConservativeHiZ Occlusion & LOD Feature (`P01c_GpuCull`).
 */
import type { FrameContext, LocalSignal, PassExecutor, RenderPassSpec } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import { makePassSpec, type RenderFeature } from './types.js';

export const GPU_CULL_SIGNAL: LocalSignal = 'geom:GpuCullIndirect';

export const GPU_CULL_LOCAL_SIGNALS: readonly LocalSignal[] = [GPU_CULL_SIGNAL];

export const GPU_CULL_PASS_SPEC: RenderPassSpec = makePassSpec(
  'P01c_GpuCull',
  'P01c GpuCull · compute 6-plane frustum + prev-frame ConservativeHiZ occlusion + 3-tier LOD drawIndirect',
  'prepass',
  'M5',
  [],
  [GPU_CULL_SIGNAL],
  'cull',
  {
    usage: 'storage',
    historyReads: ['ConservativeHiZ'],
    usesHistory: true,
    condition: { kind: 'flag', path: 'culling.enabled', equals: true },
    requiresFeatures: ['gpu_culling_lod'],
  },
);

export function createGpuCullingFeature(session: RenderSession): RenderFeature {
  return {
    id: 'gpu_culling',
    passes: [GPU_CULL_PASS_SPEC],
    update(ctx: FrameContext<RenderSession>): void {
      session.gpuCulling.syncConfig(ctx.config.culling);
    },
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();
      executors.set('P01c_GpuCull', (ctx) => {
        session.gpuCulling.syncConfig(ctx.config.culling);
        session.gpuCulling.dispatch();
      });
      return executors;
    },
  };
}
