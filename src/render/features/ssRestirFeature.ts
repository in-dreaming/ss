/**
 * §11.3 — Screen-Space ReSTIR GI RenderFeature (`P07j`–`P07l`).
 *
 * Pruned at ZERO GPU cost by `RenderGraph` whenever `transport.backend !== 'ss_restir'`.
 */
import {
  makeFullscreenMaterial,
  textureLevel,
  uv,
} from '../../platform/three/tsl.js';
import type { FrameContext, PassExecutor, RenderPassSpec } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import { REFLECTION_PROBE_ATLAS_SIGNAL } from '../reflection/reflectionProbes.js';
import { RC_CASCADE_SIGNALS } from './radianceCascadesFeature.js';
import { SHARC_CACHE_SIGNAL } from '../transport/sharcCache.js';
import {
  RESTIR_CANDIDATES_SIGNAL,
  RESTIR_LOCAL_SIGNALS,
  RESTIR_SPATIAL_SIGNAL,
  RESTIR_TEMPORAL_SIGNAL,
} from '../transport/ssRestir.js';
import { makePassSpec, type RenderFeature } from './types.js';

export { RESTIR_LOCAL_SIGNALS, RESTIR_SPATIAL_SIGNAL };

export const RESTIR_CONDITION: RenderPassSpec['condition'] = {
  kind: 'flag',
  path: 'transport.backend',
  equals: 'ss_restir',
};

export const SS_RESTIR_PASS_SPECS: readonly RenderPassSpec[] = [
  makePassSpec(
    'P07j_ReSTIR_Candidates',
    'P07j ReSTIR GI Candidates · 7-level Hi-Z cosine/RC-guided candidate trace (Compute)',
    'transport',
    'M5',
    ['SourceRadiance', 'ConservativeHiZ', 'GBufferDepth'],
    [RESTIR_CANDIDATES_SIGNAL],
    'ss_restir',
    {
      usage: 'storage',
      extent: 'half',
      requiresFeatures: ['ss_restir_gi'],
      optionalReads: [REFLECTION_PROBE_ATLAS_SIGNAL, RC_CASCADE_SIGNALS[0]!, SHARC_CACHE_SIGNAL],
      condition: RESTIR_CONDITION,
    },
  ),
  makePassSpec(
    'P07k_ReSTIR_Temporal',
    'P07k ReSTIR GI Temporal · VelocityBuffer reprojection + Pairwise MIS + lighting invalidation (Compute)',
    'transport',
    'M5',
    [RESTIR_CANDIDATES_SIGNAL, 'VelocityBuffer', 'GBufferDepth'],
    [RESTIR_TEMPORAL_SIGNAL],
    'ss_restir',
    {
      usage: 'storage',
      extent: 'half',
      requiresFeatures: ['ss_restir_gi'],
      historyReads: [RESTIR_TEMPORAL_SIGNAL],
      usesHistory: true,
      condition: RESTIR_CONDITION,
    },
  ),
  makePassSpec(
    'P07l_ReSTIR_Spatial',
    'P07l ReSTIR GI Spatial · 4-neighbor Solid-Angle Jacobian + Pairwise MIS + Hi-Z visibility reconnect (Compute)',
    'transport',
    'M5',
    [RESTIR_TEMPORAL_SIGNAL, 'ConservativeHiZ', 'GBufferDepth'],
    [RESTIR_SPATIAL_SIGNAL],
    'ss_restir',
    {
      usage: 'storage',
      extent: 'half',
      requiresFeatures: ['ss_restir_gi'],
      condition: RESTIR_CONDITION,
    },
  ),
];

const MISS_POLICY_MAP = {
  zero_with_confidence: 0,
  environment_fallback: 1,
  registered_probe: 2,
} as const;

export function createSsRestirFeature(session: RenderSession): RenderFeature {
  session.ensureLocalSignalTarget(RESTIR_CANDIDATES_SIGNAL, 'half', { hdr: true });
  session.ensureLocalSignalTarget(RESTIR_TEMPORAL_SIGNAL, 'half', { hdr: true });
  session.ensureLocalSignalTarget(RESTIR_SPATIAL_SIGNAL, 'half', { hdr: true });

  const restir = session.ssRestir;

  return {
    id: 'ss_restir_gi',
    passes: SS_RESTIR_PASS_SPECS,
    update(ctx: FrameContext<RenderSession>): void {
      const cfg = ctx.config;
      const active = cfg.transport.backend === 'ss_restir';
      restir.uniforms.enabled.value = active ? 1 : 0;
      const strict = cfg.inputMode === 'strict_screen';
      const missCode = strict ? 0 : (MISS_POLICY_MAP[cfg.transport.missPolicy] ?? 0);
      const probeOn = !strict && cfg.transport.missPolicy === 'registered_probe';
      restir.syncFrame(
        ctx.frameIndex,
        ctx.history.resetReason !== null,
        cfg.transport.historyMaxFrames,
        missCode,
        strict,
        probeOn,
        active && cfg.transport.rcGuiding,
      );
    },
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();

      const diagnosticBlitMat = makeFullscreenMaterial(() =>
        textureLevel(restir.resolvedGiTexture, uv(), 0),
      );
      const refreshRestirDiagnostic = (): void => {
        const target = session.pool.current(RESTIR_SPATIAL_SIGNAL);
        session.platform.quad.material = diagnosticBlitMat;
        session.platform.renderer.setRenderTarget(target);
        session.platform.quad.render(session.platform.renderer);
        session.platform.renderer.setRenderTarget(null);
      };
      session.restirDiagnosticRefresh = refreshRestirDiagnostic;

      session.onDispose(() => {
        if (session.restirDiagnosticRefresh === refreshRestirDiagnostic) {
          session.restirDiagnosticRefresh = null;
        }
        diagnosticBlitMat.dispose();
      });

      executors.set('P07j_ReSTIR_Candidates', () => {
        session.clearSignalOverride(RESTIR_CANDIDATES_SIGNAL);
        restir.dispatchCandidates();
      });

      executors.set('P07k_ReSTIR_Temporal', () => {
        session.clearSignalOverride(RESTIR_TEMPORAL_SIGNAL);
        restir.dispatchTemporal();
      });

      executors.set('P07l_ReSTIR_Spatial', () => {
        session.clearSignalOverride(RESTIR_SPATIAL_SIGNAL);
        restir.dispatchSpatial();
        if (session.activeDebugSignal === RESTIR_SPATIAL_SIGNAL) {
          refreshRestirDiagnostic();
        }
      });

      return executors;
    },
  };
}
