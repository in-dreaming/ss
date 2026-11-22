import type { FrameContext, LocalSignal, PassExecutor, RenderPassSpec } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import { makePassSpec, type RenderFeature } from './types.js';

/**
 * §1.9 `P04d_AreaLightPrefilter`. Ordering-only semantic signal: the pass
 * writes an EXTERNAL RGBA16F atlas owned by `AreaLightPrefilter`, not a pooled
 * `RenderTarget`, exactly like `P04c_LightCull` writes a storage buffer.
 * Declaring it explicitly in the graph is what keeps the prefilter ordered
 * before `P05a/P05b` / `F02` without any global `SceneColor` access.
 */
export const AREA_LIGHT_PREFILTER_SIGNAL: LocalSignal = 'light:AreaLightPrefilter';

export const AREA_LIGHT_PREFILTER_PASS_SPEC: RenderPassSpec = makePassSpec(
  'P04d_AreaLightPrefilter',
  'P04d AreaLightPrefilter · on-demand separable RGBA16F Gaussian LOD0..3 for dynamic screens',
  'cull',
  'M4',
  [],
  [AREA_LIGHT_PREFILTER_SIGNAL],
  'area-prefilter',
  {
    usage: 'storage',
    extent: 'render',
  },
);

export function createAreaLightPrefilterFeature(session: RenderSession): RenderFeature {
  const prefilter = session.areaLightPrefilter;
  return {
    id: 'dynamic_screen_prefilter',
    passes: [AREA_LIGHT_PREFILTER_PASS_SPEC],
    update(ctx: FrameContext<RenderSession>): void {
      // The pass itself is intentionally ALWAYS declared. `run()` is the
      // on-demand gate: no bound video/canvas frame and no setFrame() since
      // the last dispatch means ZERO GPU work this frame. Disabling the flag
      // freezes the atlas so the signed GPU A/B has a genuine effect.
      prefilter.setPrefilterEnabled(ctx.config.lighting.dynamicScreenPrefilter);
    },
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();
      executors.set('P04d_AreaLightPrefilter', () => {
        const before = prefilter.state().dispatchCount;
        prefilter.run();
        if (prefilter.state().dispatchCount !== before) {
          // §4.3: dynamic screen radiance changed — invalidate 3D Froxel
          // temporal history so fog colour flips immediately without ghosting.
          session.froxelVolume.invalidateHistory('lighting_revision');
        }
      });
      return executors;
    },
  };
}
