/**
 * §14.1 — ReSTIR DI RenderFeature (`P05r_RestirDI_Candidates` + `P05r_RestirDI_Reuse`).
 *
 * Conditionally compiled ONLY when `config.lighting.directMode === 'restir_di'`
 * (zero GPU cost when `directMode === 'clustered'`), writing `light:RestirDI`
 * before `P05a_DirectDiffuse`.
 */
import type { FrameContext, PassExecutor, RenderPassSpec } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import {
  RESTIR_DI_CANDIDATES_SIGNAL,
  RESTIR_DI_LOCAL_SIGNALS,
  RESTIR_DI_SIGNAL,
} from '../lighting/restirDi.js';
import { LIGHT_CULL_SIGNAL } from './lightClusterFeature.js';
import { makePassSpec, type RenderFeature } from './types.js';

export { RESTIR_DI_CANDIDATES_SIGNAL, RESTIR_DI_LOCAL_SIGNALS, RESTIR_DI_SIGNAL };

const RESTIR_DI_CONDITION: RenderPassSpec['condition'] = {
  kind: 'flag',
  path: 'lighting.directMode',
  equals: 'restir_di',
};

export const RESTIR_DI_PASS_SPECS: readonly RenderPassSpec[] = [
  makePassSpec(
    'P05r_RestirDI_Candidates',
    'P05r ReSTIR DI Candidates · O(1) Walker-Vose Alias Table RIS over up to 4096 dynamic lights',
    'direct',
    'M5',
    ['GBufferDepth'],
    [RESTIR_DI_CANDIDATES_SIGNAL],
    'direct',
    {
      usage: 'storage',
      extent: 'render',
      optionalReads: [LIGHT_CULL_SIGNAL],
      requiresFeatures: ['restir_di'],
      condition: RESTIR_DI_CONDITION,
    },
  ),
  makePassSpec(
    'P05r_RestirDI_Reuse',
    'P05r ReSTIR DI Reuse · Spatiotemporal reservoir reprojection + spatial MIS selecting 1-2 winning lights/px',
    'direct',
    'M5',
    ['GBufferDepth', 'VelocityBuffer', RESTIR_DI_CANDIDATES_SIGNAL],
    [RESTIR_DI_SIGNAL],
    'direct',
    {
      usage: 'storage',
      extent: 'render',
      optionalReads: [LIGHT_CULL_SIGNAL],
      requiresFeatures: ['restir_di'],
      condition: RESTIR_DI_CONDITION,
    },
  ),
];

export function createRestirDiFeature(session: RenderSession): RenderFeature {
  return {
    id: 'restir_di',
    passes: RESTIR_DI_PASS_SPECS,
    update(ctx: FrameContext<RenderSession>): void {
      const l = ctx.config.lighting;
      const enabled = l.directMode === 'restir_di';
      const historyCut = ctx.history.resetReason !== null;
      session.restirDi.syncAliasTable(
        enabled,
        l.restirDiCandidates,
        l.restirDiSpatialNeighbors,
        l.restirDiTemporalReuse,
        historyCut,
        ctx.history.frameId,
      );
    },
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();
      executors.set('P05r_RestirDI_Candidates', () => {
        session.restirDi.runCandidates();
      });
      executors.set('P05r_RestirDI_Reuse', () => {
        session.restirDi.runReuse();
      });
      return executors;
    },
  };
}
