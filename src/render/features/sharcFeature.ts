/**
 * §14.4 — RenderFeature for Arm D World-Space Hash Radiance Cache (`P07m_SharcUpdate`).
 *
 * Conditionally compiled ONLY when `transport.sharcCache === true` (and strictly
 * forbidden in `strict_screen` by `STRICT_SCREEN_SHARC_CACHE` in `validate.ts`).
 * When disabled, the pass is completely pruned from the RenderGraph with zero GPU cost.
 */
import { Vector3 } from 'three/webgpu';
import type { FrameContext, PassExecutor, RenderPassSpec } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import { SHARC_CACHE_SIGNAL } from '../transport/sharcCache.js';
import { makePassSpec, type RenderFeature } from './types.js';

export const SHARC_PASS_SPECS: readonly RenderPassSpec[] = [
  makePassSpec(
    'P07m_SharcUpdate',
    'P07m SHaRC World-Space Hash Radiance Cache Update (§14.4 · Arm D)',
    'transport',
    'M4',
    ['GBufferDepth', 'SourceRadiance'],
    [SHARC_CACHE_SIGNAL],
    'transport',
    {
      historyReads: ['GIHistory'],
      usesHistory: true,
      requiresFeatures: ['sharc_world_radiance_cache'],
      condition: { kind: 'flag', path: 'transport.sharcCache', equals: true },
    },
  ),
];

export function createSharcFeature(session: RenderSession): RenderFeature {
  const camWorld = new Vector3();
  let active = false;
  let frameIdx = 0;
  let multiBounceValid = false;

  return {
    id: 'sharc_radiance_cache',
    passes: SHARC_PASS_SPECS,
    update(ctx: FrameContext<RenderSession>): void {
      const strict = ctx.config.inputMode === 'strict_screen';
      active = Boolean(ctx.config.transport.sharcCache) && !strict;
      session.sharc.uniforms.enabled.value = active ? 1 : 0;
      frameIdx = ctx.frameIndex;
      multiBounceValid = ctx.config.transport.multiBounce && ctx.history.resetReason === null;
      camWorld.setFromMatrixPosition(session.platform.camera.matrixWorld);
      if (ctx.history.resetReason === 'scene_change') {
        session.sharc.resetCache();
      }
    },
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();
      executors.set('P07m_SharcUpdate', () => {
        if (!active) return;
        session.sharc.syncAndRun(
          true,
          camWorld,
          session.lights.currentRevision,
          multiBounceValid,
          frameIdx,
        );
      });
      return executors;
    },
  };
}
