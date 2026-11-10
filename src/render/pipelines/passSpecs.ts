import type { FrameSignal } from '../../contracts/index.js';
import type { RenderPassSpec } from '../graph/types.js';

/**
 * Pass table for the deferred + unified screen-space pipeline (doc 5.1 P00–P18).
 * Passes are fused where a separate GPU target would add no semantic value;
 * timing groups remain separable and every declared signal keeps exactly one
 * producer, so the compiled graph is auditable and JSON-serialisable.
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
  pass('P00_Update', 'P00 Update · replay-driven state', 'update', 'M0', [], [], 'update'),
  pass('P02_GBuffer', 'P02 GBuffer · unlit 4-MRT + motion', 'gbuffer', 'M0', [], ['GBufferDepth'], 'gbuffer'),
  pass('P04a_AODepth', 'P04a AOFilteredDepth', 'hierarchy', 'M2', ['GBufferDepth'], ['AOFilteredDepth'], 'hierarchy', {
    extent: 'quarter',
  }),
  pass('P04b_HiZ', 'P04b ConservativeHiZ', 'hierarchy', 'M2', ['GBufferDepth'], ['ConservativeHiZ'], 'hierarchy', {
    extent: 'quarter',
  }),
  pass('P05a_DirectDiffuse', 'P05a Direct diffuse irradiance', 'direct', 'M1',
    ['GBufferDepth', 'AOFilteredDepth'], ['DirectDiffuseIrradiance'], 'direct'),
  pass('P05b_DirectSpecular', 'P05b Direct specular radiance', 'direct', 'M1',
    ['GBufferDepth'], ['DirectSpecularRadiance'], 'direct'),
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
  pass('P11_Medium', 'P11 Medium / FogPrefix(S,T)', 'medium', 'M3',
    ['AOFilteredDepth'], ['FogPrefix'], 'medium'),
  pass('P12_FogCompose', 'P12 FogCompose + fused P13 FSSS-A', 'fog', 'M3',
    ['ClearOpaqueHDR', 'FogPrefix'], ['FoggedHDR'], 'fog'),
  pass('P15_TemporalOutput', 'P15 TemporalOutput + fused P16 Post', 'temporal', 'M1',
    ['FoggedHDR', 'FinalHDR'], ['FinalHDR'], 'temporal', { usesHistory: true }),
  pass('P17_Present', 'P17 Present · one output transform', 'present', 'M1',
    ['FinalHDR'], [], 'present'),
  pass('P18_Metrics', 'P18 Metrics · history + timing', 'metrics', 'M0',
    ['FinalHDR'], [], 'metrics'),
];

