/**
 * §11.2 — Bend Studio Wave-Based Screen-Space Shadows RenderFeature (`P04m_BendSSS`).
 *
 * Pruned at ZERO GPU cost by `RenderGraph` whenever `lighting.shadowMaps === false`,
 * `lighting.contactShadows === false`, or `lighting.screenShadowMode !== 'bend_sss'`.
 * When pruned, `shadow:BendSSS` binds its explicit `'white'` fallback (visibility = 1).
 */
import { Vector3 } from 'three/webgpu';
import {
  makeFullscreenMaterial,
  textureLevel,
  uv,
} from '../../platform/three/tsl.js';
import type { FrameContext, LocalSignal, PassExecutor, RenderPassSpec } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import {
  BEND_DEFAULT_MAX_RANGE_METERS,
  BEND_SSS_SIGNAL,
} from '../lighting/bendSss.js';
import { makePassSpec, type RenderFeature } from './types.js';

export const BEND_SSS_LOCAL_SIGNALS: readonly LocalSignal[] = [BEND_SSS_SIGNAL];

export const BEND_SSS_CONDITION: RenderPassSpec['condition'] = {
  kind: 'allOf',
  conditions: [
    { kind: 'flag', path: 'lighting.shadowMaps', equals: true },
    { kind: 'flag', path: 'lighting.contactShadows', equals: true },
    { kind: 'flag', path: 'lighting.screenShadowMode', equals: 'bend_sss' },
  ],
};

export const BEND_SSS_PASS_SPECS: readonly RenderPassSpec[] = [
  makePassSpec(
    'P04m_BendSSS',
    'P04m BendSSS · wave-based 1D scanline Compute screen-space shadows (Workgroup Shared Memory)',
    'hierarchy',
    'M2',
    ['GBufferDepth'],
    [BEND_SSS_SIGNAL],
    'bend_sss',
    {
      usage: 'storage',
      extent: 'render',
      requiresFeatures: ['bend_screen_space_shadows'],
      condition: BEND_SSS_CONDITION,
    },
  ),
];

export function createBendSssFeature(session: RenderSession): RenderFeature {
  session.ensureLocalSignalTarget(BEND_SSS_SIGNAL, 'render', { hdr: true });
  const bend = session.bendSss;
  const fallbackLightDirView = new Vector3(0.4, 0.8, 0.3).normalize();

  return {
    id: 'bend_sss',
    passes: BEND_SSS_PASS_SPECS,
    update(ctx: FrameContext<RenderSession>): void {
      const active = ctx.config.lighting.shadowMaps
        && ctx.config.lighting.contactShadows
        && ctx.config.lighting.screenShadowMode === 'bend_sss';
      bend.uniforms.enabled.value = active ? 1 : 0;
    },
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();

      // On-demand blit from the Compute `StorageTexture` into the pooled
      // `shadow:BendSSS` RenderTarget for Debug View / `readSignalStats('shadow:BendSSS')`.
      // Zero fullscreen overhead in steady-state frames!
      const diagnosticBlitMat = makeFullscreenMaterial(() =>
        textureLevel(bend.outputTexture, uv(), 0),
      );
      const refreshBendSssDiagnostic = (): void => {
        const target = session.pool.current(BEND_SSS_SIGNAL);
        session.platform.quad.material = diagnosticBlitMat;
        session.platform.renderer.setRenderTarget(target);
        session.platform.quad.render(session.platform.renderer);
        session.platform.renderer.setRenderTarget(null);
      };
      session.bendSssDiagnosticRefresh = refreshBendSssDiagnostic;

      session.onDispose(() => {
        if (session.bendSssDiagnosticRefresh === refreshBendSssDiagnostic) {
          session.bendSssDiagnosticRefresh = null;
        }
        diagnosticBlitMat.dispose();
      });

      executors.set('P04m_BendSSS', (ctx) => {
        session.clearSignalOverride(BEND_SSS_SIGNAL);
        const dirView = (session.allUniforms['lightDirectionView']?.value as Vector3 | undefined)
          ?? fallbackLightDirView;
        // Scale mid-to-far range gracefully from contactShadowDistance (`0.6 -> 8.0 m` default, up to `16 m`)
        const rangeMeters = Math.max(
          BEND_DEFAULT_MAX_RANGE_METERS,
          ctx.config.lighting.contactShadowDistance * 13.0,
        );
        bend.dispatch(dirView, rangeMeters);
        if (session.activeDebugSignal === BEND_SSS_SIGNAL) {
          refreshBendSssDiagnostic();
        }
      });

      return executors;
    },
  };
}
