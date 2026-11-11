import type { FrameSignal } from '../../contracts/index.js';
import type { RenderPassSpec } from '../graph/types.js';

/**
 * Pass table for the deferred + unified screen-space pipeline (doc 5.1 P00–P18).
 * Passes are fused where a separate GPU target would add no semantic value;
 * timing groups remain separable and every declared signal keeps exactly one
 * producer, so the compiled graph is auditable and JSON-serialisable.
 *
 * P3 additions (all real GPU passes, all with exactly one producer):
 *  - P01_Shadow      -> ShadowDepth        (light-space depth map, consumed by PCF in P05a/P05b)
 *  - P03_Velocity    -> VelocityBuffer    (camera reprojection + object motion, consumed by P15)
 *  - P11a_Froxel     -> FroxelGrid        (froxel injection + prefix integration, consumed by P11_Medium)
 *  - P14_Transparency-> TransparentAccum  (independent alpha pass, consumed by P15)
 *
 * These four signals are graph vocabulary only; no persisted document shape
 * changed, so the frozen data contract remains at schemaVersion 4.
 *
 * P2 known architecture debt (R-05 / R-06 / R-11 — deliberately NOT rewritten
 * this round; see reports/p2/reviews/wiring-fix.md):
 *  - Conditional compilation is ineffective: disabling a feature only zeroes
 *    its strength uniform in P00; every one of the 21 passes is still executed
 *    each frame. Rewriting `condition` here would break the frozen 21-pass
 *    graph and could read uninitialised render targets.
 *  - ResourcePool.current/previous/swap are never called: the executors render
 *    into stable targets directly. `pool.advance()` in the runtime is the only
 *    remaining call and does not move any GPU resource.
 *  - `coordinates.jitterOwner` claimed 'temporal_output', but no independent
 *    temporal-output pass owns the jitter: u.jitter/u.frame are now sampled by
 *    P07a/P07b/P08/P15 and injected by InputSource.jitterUV + frameIndex.
 *    The contract default stays 'none' as an honest description of ownership.
 * The ID set below and its 1:1 executor mapping are intentionally unchanged.
 */
const pass = (
  id: string,
  label: string,
  stage: RenderPassSpec['stage'],
  milestone: RenderPassSpec['milestone'],
  reads: readonly FrameSignal[],
  writes: readonly FrameSignal[],
  timingGroup: string,
  extra: Partial<RenderPassSpec> = {},
): RenderPassSpec => ({
  id,
  label,
  stage,
  milestone,
  reads,
  writes,
  extent: 'render',
  usage: 'color',
  timingGroup,
  qualityProfile: 'both',
  ...extra,
});

export const DEFERRED_PASSES: readonly RenderPassSpec[] = [
  pass('P00_Update', 'P00 Update · replay-driven state + frame matrices', 'update', 'M0', [], [], 'update'),
  pass('P01_Shadow', 'P01 ShadowDepth · light-space depth map', 'shadow', 'M1', [], ['ShadowDepth'], 'shadow'),
  pass('P02_GBuffer', 'P02 GBuffer · unlit 4-MRT + motion', 'gbuffer', 'M0', [], ['GBufferDepth'], 'gbuffer'),
  pass('P03_Velocity', 'P03 VelocityBuffer · camera reprojection + object motion', 'velocity', 'M1',
    ['GBufferDepth'], ['VelocityBuffer'], 'velocity'),
  pass('P04a_AODepth', 'P04a AOFilteredDepth', 'hierarchy', 'M2', ['GBufferDepth'], ['AOFilteredDepth'], 'hierarchy', {
    extent: 'quarter',
  }),
  pass('P04b_HiZ', 'P04b ConservativeHiZ', 'hierarchy', 'M2', ['GBufferDepth'], ['ConservativeHiZ'], 'hierarchy', {
    extent: 'quarter',
  }),
  pass('P05a_DirectDiffuse', 'P05a Direct diffuse irradiance + 3x3 shadow PCF', 'direct', 'M1',
    ['GBufferDepth', 'AOFilteredDepth', 'ShadowDepth'], ['DirectDiffuseIrradiance'], 'direct'),
  pass('P05b_DirectSpecular', 'P05b Direct specular radiance + 3x3 shadow PCF', 'direct', 'M1',
    ['GBufferDepth', 'ShadowDepth'], ['DirectSpecularRadiance'], 'direct'),
  pass('P06_Source', 'P06 SourceRadiance (contact before GI)', 'source', 'M2',
    ['DirectDiffuseIrradiance', 'AOFilteredDepth', 'GBufferDepth'], ['SourceRadiance'], 'source'),
  pass('P07a_Transport', 'P07a Shared screen transport (SSILVB)', 'transport', 'M2',
    ['SourceRadiance', 'GBufferDepth', 'AOFilteredDepth'], ['DirectionalRadiance'], 'transport', {
      requiresFeatures: ['ssilvb_ao_diffuse'],
    }),
  pass('P07b_DiffuseResolve', 'P07b Diffuse resolve / short history', 'diffuse', 'M2',
    ['DirectionalRadiance', 'IndirectDiffuseIrradiance'], ['IndirectDiffuseIrradiance'], 'reconstruction', {
      usesHistory: true,
    }),
  pass('P07c_ReflectionSource', 'P07c ReflectionSourceHDR (no SSR feedback)', 'reflection', 'M2',
    ['DirectDiffuseIrradiance', 'DirectSpecularRadiance', 'IndirectDiffuseIrradiance', 'GBufferDepth'],
    ['ReflectionSourceHDR'], 'reflection_source'),
  pass('P08_Specular', 'P08 SSR + specular resolve', 'specular', 'M2',
    ['ReflectionSourceHDR', 'ConservativeHiZ', 'AOFilteredDepth', 'GBufferDepth'],
    ['IndirectSpecularRadiance'], 'specular', {
      requiresFeatures: ['screen_space_reflection'],
    }),
  pass('P10_OpaqueCompose', 'P10 ClearOpaqueHDR', 'compose', 'M2',
    ['DirectDiffuseIrradiance', 'DirectSpecularRadiance', 'IndirectDiffuseIrradiance',
      'IndirectSpecularRadiance', 'GBufferDepth'],
    ['ClearOpaqueHDR'], 'compose'),
  pass('P11a_Froxel', 'P11a FroxelGrid · injection + depth prefix integration', 'medium', 'M3',
    ['GBufferDepth'], ['FroxelGrid'], 'froxel', { extent: 'froxel' }),
  pass('P11_Medium', 'P11 Medium / FogPrefix(S,T) from FroxelGrid', 'medium', 'M3',
    ['AOFilteredDepth', 'FroxelGrid'], ['FogPrefix'], 'medium'),
  pass('P12_FogCompose', 'P12 FogCompose + fused P13 FSSS-A', 'fog', 'M3',
    ['ClearOpaqueHDR', 'FogPrefix'], ['FoggedHDR'], 'fog'),
  pass('P14_Transparency', 'P14 TransparentAccum · independent alpha pass', 'transparency', 'M3',
    ['GBufferDepth', 'FoggedHDR'], ['TransparentAccum'], 'transparency'),
  pass('P15_TemporalOutput', 'P15 TemporalOutput + velocity reprojection + transparency composite', 'temporal', 'M1',
    ['FoggedHDR', 'FinalHDR', 'VelocityBuffer', 'TransparentAccum'], ['FinalHDR'], 'temporal', { usesHistory: true }),
  pass('P17_Present', 'P17 Present · one output transform + optional FXAA', 'present', 'M1',
    ['FinalHDR'], [], 'present'),
  pass('P18_Metrics', 'P18 Metrics · history + timing', 'metrics', 'M0',
    ['FinalHDR'], [], 'metrics'),
];
