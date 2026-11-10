import { z } from 'zod';
import { featureStatus, milestone, schemaVersion } from './common.js';

export const featureEntry = z.strictObject({
  id: z.string().regex(/^[a-z0-9_]+$/),
  milestone,
  status: featureStatus,
  reason: z.string().nullable(),
});

export const featureMatrix = z.strictObject({
  schemaVersion,
  threeRevision: z.string().regex(/^r\d+$/),
  backend: z.enum(['three-webgpu', 'native-webgpu']),
  features: z.array(featureEntry),
});

export type FeatureMatrix = z.infer<typeof featureMatrix>;
export type FeatureEntry = z.infer<typeof featureEntry>;

/**
 * P2 truth table. Statuses are derived from what the runtime ACTUALLY does,
 * never from the roadmap. `supported` means a real GPU pass exists and is
 * exercised by tools/p2/verify-runtime.mjs; `planned` means the slot is wired
 * but the effect is not implemented; `unsupported` means deliberately absent.
 *
 * M0 go/no-go evidence: reports/p1/m0-spike.json (GO_THREE_WEBGPU) proved
 * four-MRT, compute ping-pong, storage->render pass and timestamp query on
 * three r187 public API before any pipeline was committed to that backend.
 */
export const FEATURE_MATRIX_P1: FeatureMatrix = {
  schemaVersion: 4,
  threeRevision: 'r187',
  backend: 'three-webgpu',
  features: [
    { id: 'four_mrt_gbuffer', milestone: 'M0', status: 'supported', reason: 'P02_GBuffer writes G0-G3 + normalised view depth; pixel-verified in the M0 spike' },
    { id: 'compute_mip_pingpong', milestone: 'M0', status: 'supported', reason: 'M0 spike proved compute storage A->B->A and compute->render pass without CPU readback' },
    { id: 'gpu_timestamp_query', milestone: 'M0', status: 'supported', reason: 'aggregate resolveTimestampsAsync(render) works; per-pass GPU attribution is NOT public API and stays null' },
    { id: 'motion_contract', milestone: 'M0', status: 'planned', reason: 'schema frozen and G3 carries replay-driven motion; full previous-transform velocity/skinning not implemented' },
    { id: 'opaque_pbr', milestone: 'M1', status: 'supported', reason: 'GBuffer metallic-roughness + analytic Lambert/Blinn deferred lighting; simplified BRDF, not a full GGX reference' },
    { id: 'alpha_mask', milestone: 'M1', status: 'planned', reason: 'alphaTestNode is wired on GBuffer materials but no alpha-mask asset is exercised by T01' },
    { id: 'direct_shadow_pcf', milestone: 'M1', status: 'planned', reason: 'shadow map / PCF pass not implemented; only a lightweight depth occlusion approximation is applied' },
    { id: 'environment_hdri_baseline', milestone: 'M1', status: 'supported', reason: 'P1.6 CC0 HDRI + procedural presets load via RGBELoader and rebind the equirectangular nodes' },
    { id: 'environment_channel_separation', milestone: 'M2', status: 'supported', reason: 'background / diffuse / specular / GI-miss are four independent gated channels (doc 9.4)' },
    { id: 'ssilvb_ao_diffuse', milestone: 'M2', status: 'supported', reason: 'P07a deterministic 8-tap screen-space gather + P07b short-history resolve; approximate, not a validated SSILVB reference' },
    { id: 'screen_space_reflection', milestone: 'M2', status: 'supported', reason: 'P08 fixed-step screen-space march against ConservativeHiZ; approximate hit validation, no roughness cone tracing' },
    { id: 'shared_representation', milestone: 'M2', status: 'planned', reason: 'transport and SSR share the GBuffer/Hi-Z infrastructure but there is no shared directional radiance field yet' },
    { id: 'fog_analytic', milestone: 'M3', status: 'supported', reason: 'P11 analytic Beer-Lambert prefix (S,T); T10 numerical invariants remain the reference' },
    { id: 'fog_froxel', milestone: 'M3', status: 'planned', reason: 'froxel injection / prefix integration not implemented; only the analytic height approximation ships' },
    { id: 'fsss_a', milestone: 'M3', status: 'supported', reason: 'P12 fused optical-depth-guided 5-tap multiscale spread; pure absorption (T=1) does not blur' },
    { id: 'transparent_particles', milestone: 'M3', status: 'planned', reason: 'no independent transparency/particle pass; coverage flags exist but alpha compositing is fused' },
    { id: 'xegtao', milestone: 'M2', status: 'unsupported', reason: 'slot registered only; implementation deferred per P1 decision' },
    { id: 'pcss', milestone: 'M1', status: 'unsupported', reason: 'slot registered only; implementation deferred per P1 decision' },
    { id: 'radiance_cascades', milestone: 'M5', status: 'unsupported', reason: 'experimental backend excluded from first demo' },
    { id: 'skin_diffusion', milestone: 'M4', status: 'unsupported', reason: 'outside first demo scope' },
    { id: 'gpu_culling_lod', milestone: 'M5', status: 'unsupported', reason: 'CPU baseline first' },
  ],
};

/** P2 alias: the same live truth table, named for the phase that owns it. */
export const FEATURE_MATRIX_P2 = FEATURE_MATRIX_P1;

/** Explicitly recorded gate gaps. Never report these as passed. */
export const P2_GATE_NOTES: readonly string[] = [
  'M1: direct shadow maps / PCF are not implemented; only depth-based occlusion approximation. Full motion vectors (previous transforms, skinning, morph) are not implemented.',
  'M2: SSILVB and SSR are first-order approximations; T01-T08 numerical/visual gate tests are not run against an offline reference, so M2 is NOT declared passed.',
  'M3: froxel volume injection, independent transparency/particle pass and T09-T12/T15 reference comparisons are not implemented; only analytic fog + fused FSSS-A ship.',
  'M0: four-MRT / compute ping-pong / timestamp query passed on real hardware; per-pass GPU attribution is unavailable on three r187 public API and reported as null.',
  'React panel, InputSource, RenderGraph runtime, backend abstraction, deterministic replay, debug views and A/B/C/D export are implemented and exercised.',
];
