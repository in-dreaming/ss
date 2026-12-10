/**
 * §14.2 — Light-Space Blocker Hierarchy (`P01b_ShadowBlockerHiZ`) &
 * SIGMA-lite Screen-Space Shadow Denoiser (`P05s_SigmaShadow`) RenderFeature.
 *
 * Both passes are independently pruned to ZERO GPU cost when their config
 * flags (`lighting.shadowBlockerHierarchy` / `lighting.shadowDenoiser`) are off.
 */
import type { FrameContext, PassExecutor, RenderPassSpec } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import { BEND_SSS_SIGNAL } from '../lighting/bendSss.js';
import { LOCAL_SHADOW_ATLAS_SIGNAL } from '../lighting/shadowAtlas.js';
import {
  SHADOW_BLOCKER_HIZ_SIGNAL,
  SHADOW_BLOCKER_LOCAL_SIGNALS,
} from '../lighting/shadowBlockerHierarchy.js';
import {
  SIGMA_SHADOW_HISTORY_SIGNAL,
  SIGMA_SHADOW_LOCAL_SIGNALS,
  SIGMA_SHADOW_SIGNAL,
} from '../lighting/sigmaShadow.js';
import { makePassSpec, type RenderFeature } from './types.js';

export {
  SHADOW_BLOCKER_HIZ_SIGNAL,
  SHADOW_BLOCKER_LOCAL_SIGNALS,
  SIGMA_SHADOW_HISTORY_SIGNAL,
  SIGMA_SHADOW_LOCAL_SIGNALS,
  SIGMA_SHADOW_SIGNAL,
};

export const SHADOW_DENOISE_LOCAL_SIGNALS = [
  ...SHADOW_BLOCKER_LOCAL_SIGNALS,
  ...SIGMA_SHADOW_LOCAL_SIGNALS,
] as const;

export const SHADOW_DENOISE_PASS_SPECS: readonly RenderPassSpec[] = [
  makePassSpec(
    'P01b_ShadowBlockerHiZ',
    'P01b ShadowBlockerHiZ · Light-space Min/Max depth hierarchy (CSM 64² + Local 64²) for PCSS Early-Out',
    'shadow',
    'M5',
    ['ShadowDepth', LOCAL_SHADOW_ATLAS_SIGNAL],
    [SHADOW_BLOCKER_HIZ_SIGNAL],
    'shadow',
    {
      usage: 'storage',
      extent: 'render',
      requiresFeatures: ['shadow_blocker_hierarchy'],
      condition: {
        kind: 'allOf',
        conditions: [
          { kind: 'flag', path: 'lighting.shadowMaps', equals: true },
          { kind: 'flag', path: 'lighting.shadowBlockerHierarchy', equals: true },
        ],
      },
    },
  ),
  makePassSpec(
    'P05s_SigmaShadow',
    'P05s SIGMA-lite · 4+4 rotated Vogel PCSS + penumbra-width-guided spatiotemporal À-Trous shadow denoiser',
    'direct',
    'M5',
    ['GBufferDepth', 'ShadowDepth', 'VelocityBuffer'],
    [SIGMA_SHADOW_SIGNAL, SIGMA_SHADOW_HISTORY_SIGNAL],
    'shadow',
    {
      extent: 'render',
      optionalReads: [SHADOW_BLOCKER_HIZ_SIGNAL, BEND_SSS_SIGNAL],
      historyReads: [SIGMA_SHADOW_HISTORY_SIGNAL],
      usesHistory: true,
      requiresFeatures: ['sigma_lite_shadow_denoiser'],
      condition: {
        kind: 'allOf',
        conditions: [
          { kind: 'flag', path: 'lighting.shadowMaps', equals: true },
          { kind: 'flag', path: 'lighting.shadowDenoiser', equals: 'sigma_lite' },
        ],
      },
    },
  ),
];

export function createSigmaShadowFeature(session: RenderSession): RenderFeature {
  return {
    id: 'shadow_blocker_sigma',
    passes: SHADOW_DENOISE_PASS_SPECS,
    update(ctx: FrameContext<RenderSession>): void {
      const l = ctx.config.lighting;
      const bhzActive = l.shadowMaps && l.shadowBlockerHierarchy;
      session.shadowBlockerHiZ.uniforms.enabled.value = bhzActive ? 1 : 0;

      const sigmaActive = l.shadowMaps && l.shadowDenoiser === 'sigma_lite';
      const sunView = session.transparencyContext.lightDirectionView.value;
      const sunWorld = (session.allUniforms.lightDirection?.value as typeof sunView | undefined) ?? sunView;
      session.shadowBlockerHiZ.uniforms.sunDirView.value.copy(sunView);
      const historyCut = ctx.history.resetReason !== null;
      const effectiveLightingRevision = session.lightingRevision + ctx.history.lightingRevision;
      session.sigmaShadow.syncState(
        sigmaActive,
        sunView,
        sunWorld,
        effectiveLightingRevision,
        historyCut,
      );
    },
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();
      executors.set('P01b_ShadowBlockerHiZ', () => {
        session.shadowBlockerHiZ.run();
      });
      executors.set('P05s_SigmaShadow', () => {
        session.sigmaShadow.run();
      });
      return executors;
    },
  };
}
