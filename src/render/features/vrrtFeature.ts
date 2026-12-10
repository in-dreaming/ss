/**
 * §10.3 — VRRT Screen-Space Tile Classification & Temporal Gradients Feature.
 *
 * Declares:
 *  - `P04k_TemporalGradients` (Compute): estimates per-8x8-tile temporal
 *    gradient, motion magnitude, depth/normal discontinuity, and local
 *    temporal convergence `alphaBoost`.
 *  - `P04l_TileClassify` (Compute + optional debug visualization): classifies
 *    tiles into Stable / Normal / Unstable with `atomic<u32>` counters and
 *    Indirect Dispatch args, and emits the color-coded `gi:VrrtTileClass`
 *    visualization buffer when inspected (Blue=Stable, Green=Normal, Red=Unstable).
 */
import {
  float,
  makeFullscreenMaterial,
  mix,
  select,
  uv,
  vec3,
  vec4,
} from '../../platform/three/tsl.js';
import type { FrameContext, LocalSignal, PassExecutor, RenderPassSpec } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import {
  VRRT_CLASS_STABLE,
  VRRT_CLASS_UNSTABLE,
} from '../transport/vrrtTileClassifier.js';
import { makePassSpec, type RenderFeature } from './types.js';

export const VRRT_GRADIENT_SIGNAL: LocalSignal = 'gi:VrrtGradients';
export const VRRT_TILE_CLASS_SIGNAL: LocalSignal = 'gi:VrrtTileClass';

export const VRRT_LOCAL_SIGNALS: readonly LocalSignal[] = [
  VRRT_GRADIENT_SIGNAL,
  VRRT_TILE_CLASS_SIGNAL,
];

const VRRT_CONDITION: RenderPassSpec['condition'] = {
  kind: 'anyOf',
  conditions: [
    { kind: 'flag', path: 'lighting.aoBackend', equals: 'shared_ssilvb' },
    { kind: 'flag', path: 'transport.backend', equals: 'ssilvb' },
    { kind: 'flag', path: 'transport.backend', equals: 'radiance_cascades' },
  ],
};

export const VRRT_PASS_SPECS: readonly RenderPassSpec[] = [
  makePassSpec(
    'P04k_TemporalGradients',
    'P04k TemporalGradients · 8x8 tile temporal/motion/discontinuity gradients + alphaBoost (Compute)',
    'hierarchy',
    'M2',
    ['GBufferDepth', 'VelocityBuffer'],
    [VRRT_GRADIENT_SIGNAL],
    'vrrt',
    {
      extent: 'half',
      historyReads: ['GIHistory'],
      usesHistory: true,
      condition: VRRT_CONDITION,
    },
  ),
  makePassSpec(
    'P04l_TileClassify',
    'P04l TileClassify · 3-tier VRRT atomic classification + Indirect Dispatch args (Compute)',
    'hierarchy',
    'M2',
    [VRRT_GRADIENT_SIGNAL],
    [VRRT_TILE_CLASS_SIGNAL],
    'vrrt',
    {
      extent: 'half',
      condition: VRRT_CONDITION,
    },
  ),
];

export function createVrrtFeature(session: RenderSession): RenderFeature {
  session.ensureLocalSignalTarget(VRRT_GRADIENT_SIGNAL, 'half', { hdr: true });
  session.ensureLocalSignalTarget(VRRT_TILE_CLASS_SIGNAL, 'half', { hdr: true });

  const vrrt = session.vrrt;

  return {
    id: 'vrrt_tile_classifier',
    passes: VRRT_PASS_SPECS,
    update(ctx: FrameContext<RenderSession>): void {
      vrrt.syncFrame(ctx.frameIndex, ctx.history.resetReason !== null);
    },
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();

      // Color-coded tile visualization rendered ONLY on demand (when viewing `gi:VrrtTileClass`
      // or during diagnostic readback) so steady-state frames pay ZERO fullscreen overhead.
      const debugVisMaterial = makeFullscreenMaterial(() => {
        const cls = float(vrrt.readTileClassAtUv(uv()));
        const grad = vrrt.readTileGradAtUv(uv());
        const stableColor = vec3(0.12, 0.42, 0.92);    // Blue  = Stable / Low-Rate (0)
        const normalColor = vec3(0.18, 0.78, 0.36);    // Green = Normal (1)
        const unstableColor = vec3(0.96, 0.24, 0.14);  // Red   = Unstable / High-Rate (2)
        const baseColor = select(
          cls.greaterThan(float(VRRT_CLASS_UNSTABLE - 0.5)),
          unstableColor,
          select(cls.lessThan(float(VRRT_CLASS_STABLE + 0.5)), stableColor, normalColor),
        );
        // Subtle brightness modulation by temporal gradient so hot spots stand out
        const vis = mix(baseColor.mul(0.75), baseColor, grad.r);
        return vec4(vis, float(1));
      });

      const refreshVrrtVisualization = (): void => {
        const target = session.pool.current(VRRT_TILE_CLASS_SIGNAL);
        session.platform.quad.material = debugVisMaterial;
        session.platform.renderer.setRenderTarget(target);
        session.platform.quad.render(session.platform.renderer);
        session.platform.renderer.setRenderTarget(null);
      };
      session.vrrtDiagnosticRefresh = refreshVrrtVisualization;

      session.onDispose(() => {
        if (session.vrrtDiagnosticRefresh === refreshVrrtVisualization) {
          session.vrrtDiagnosticRefresh = null;
        }
        debugVisMaterial.dispose();
      });

      executors.set('P04k_TemporalGradients', () => {
        session.clearSignalOverride(VRRT_GRADIENT_SIGNAL);
        vrrt.dispatchGradients();
      });

      executors.set('P04l_TileClassify', () => {
        session.clearSignalOverride(VRRT_TILE_CLASS_SIGNAL);
        vrrt.dispatchClassify();
        if (session.activeDebugSignal === VRRT_TILE_CLASS_SIGNAL) {
          refreshVrrtVisualization();
        }
      });

      return executors;
    },
  };
}
