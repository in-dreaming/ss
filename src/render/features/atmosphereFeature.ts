/**
 * §12.2 — Hillaire 2020 Real-Time Physical Atmosphere, Aerial Perspective &
 * Dynamic TOD Feature (`P00d_Atmosphere`).
 *
 * Pruned at ZERO GPU cost when `config.atmosphere.enabled === false` (semantic
 * fallback `'zero'`). When active:
 *  - Dispatches dirty-cached Transmittance (`256×64`) + Multi-Scattering (`32×32`)
 *    Compute LUTs, horizon-concentrated Sky-View LUT (`192×108`), 3D Aerial
 *    Perspective Froxel LUT (`32×32×32`), and Dynamic Sky IBL (`64×32` diffuse /
 *    `128×64` specular).
 *  - Drives primary sun direction/color/shadow frustum and ambient fog tint from
 *    live TOD elevation & azimuth angles.
 */
import type { FrameContext, LocalSignal, PassExecutor, RenderPassSpec } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import { makePassSpec, type RenderFeature } from './types.js';

/** Semantic token signal for the 4-LUT physical atmosphere compute bundle. */
export const ATMOSPHERE_LUTS_SIGNAL: LocalSignal = 'atmos:PhysicalLUTs';
export const ATMOSPHERE_LOCAL_SIGNALS: readonly LocalSignal[] = [ATMOSPHERE_LUTS_SIGNAL];

export const ATMOSPHERE_PASS_SPECS: readonly RenderPassSpec[] = [
  makePassSpec(
    'P00d_Atmosphere',
    'P00d Hillaire 2020 Physical Atmosphere · Transmittance / MultiScatter / SkyView / Aerial 3D / Dynamic Sky IBL',
    'cull',
    'M5',
    [],
    [ATMOSPHERE_LUTS_SIGNAL],
    'atmosphere',
    {
      usage: 'storage',
      extent: 'froxel',
      requiresFeatures: ['physical_atmosphere_tod'],
      condition: { kind: 'flag', path: 'atmosphere.enabled', equals: true },
    },
  ),
];

export function createAtmosphereFeature(session: RenderSession): RenderFeature {
  session.ensureFixedLocalSignalTarget(ATMOSPHERE_LUTS_SIGNAL, 4, 4, { hdr: true });

  return {
    id: 'physical_atmosphere',
    passes: ATMOSPHERE_PASS_SPECS,
    update(ctx: FrameContext<RenderSession>): void {
      session.atmosphere.syncConfig(ctx.config);
      // Zero-extra-texture-slot Dynamic Sky IBL binding: swap `envTexNode` /
      // `envReflTexNode` directly to the re-filtered Hillaire Sky IBL textures
      // (keeping P10_OpaqueCompose strictly at <= 16 WebGPU baseline textures!),
      // and restore the static HDRI texture cleanly whenever dynamic Sky IBL is off.
      const useDynIbl = ctx.config.atmosphere.enabled
        && ctx.config.atmosphere.dynamicSkyIbl
        && ctx.config.inputMode !== 'strict_screen';
      const fallbackTex = session.envState.textureRef.value;
      session.envState.envTexNode.value = useDynIbl
        ? session.atmosphere.skyIblDiffuseTex
        : fallbackTex;
      session.envState.envReflTexNode.value = useDynIbl
        ? session.atmosphere.skyIblSpecularTex
        : fallbackTex;
      // Lock Dynamic Sky IBL to world sun azimuth (zero HDRI rotation offset).
      session.envState.envRotationMask.value = useDynIbl ? 0 : 1;
    },
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();

      executors.set('P00d_Atmosphere', (ctx) => {
        session.clearSignalOverride(ATMOSPHERE_LUTS_SIGNAL);
        session.atmosphere.dispatch(ctx.config);
      });

      return executors;
    },
  };
}
