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
 * P3 truth table. Statuses are derived from what the runtime ACTUALLY does,
 * never from the roadmap. `supported` means a real GPU pass exists and is
 * exercised by the browser verification harness; `planned` means the slot is
 * wired but the effect is not implemented; `unsupported` means deliberately
 * absent.
 *
 * M0 go/no-go evidence: reports/p1/m0-spike.json (GO_THREE_WEBGPU) proved
 * four-MRT, compute ping-pong, storage->render pass and timestamp query on
 * three r187 public API before any pipeline was committed to that backend.
 *
 * P3 additions are graph vocabulary only (ShadowDepth, VelocityBuffer,
 * FroxelGrid, TransparentAccum); no persisted document shape changed, so the
 * frozen data contract stays at schemaVersion 4.
 */
export const FEATURE_MATRIX_P1: FeatureMatrix = {
  schemaVersion: 4,
  threeRevision: 'r187',
  backend: 'three-webgpu',
  features: [
    { id: 'four_mrt_gbuffer', milestone: 'M0', status: 'supported', reason: 'P02_GBuffer writes G0-G3 + normalised view depth; pixel-verified in the M0 spike. P3 adds optional 4x MSAA on this target.' },
    { id: 'compute_mip_pingpong', milestone: 'M0', status: 'supported', reason: 'M0 spike proved compute storage A->B->A and compute->render pass without CPU readback' },
    { id: 'gpu_timestamp_query', milestone: 'M0', status: 'supported', reason: 'aggregate resolveTimestampsAsync(render) works; per-pass GPU attribution is NOT public API and stays null' },
    { id: 'motion_contract', milestone: 'M0', status: 'planned', reason: 'P03 velocity buffer + P15 reprojection now implemented; previous transforms for skinning / morph / instanced meshes are still not derived' },
    { id: 'velocity_reprojection', milestone: 'M1', status: 'supported', reason: 'P03 reconstructs view position from G0.a and reprojects with previous-frame matrices; P15 samples history at uv - velocity' },
    { id: 'opaque_pbr', milestone: 'M1', status: 'supported', reason: 'GBuffer metallic-roughness + analytic Lambert/Blinn deferred lighting; simplified BRDF, not a full GGX reference' },
    { id: 'alpha_mask', milestone: 'M1', status: 'supported', reason: 'alphaTestNode wired on both GBuffer and P14 transparency materials; exercised by San Miguel alpha foliage' },
    { id: 'direct_shadow_pcf', milestone: 'M1', status: 'supported', reason: 'P01 renders a real 1024^2 light-space depth map; P05a/P05b apply a 3x3 PCF kernel with a hard-tap fallback. Orthographic frustum, no cascades / PCSS.' },
    { id: 'msaa4', milestone: 'M1', status: 'supported', reason: 'WebGPURenderer applies 4 samples to the GBuffer MRT target; three r187 clamps sample counts to 1 or 4, so 2x is not offered' },
    { id: 'fxaa', milestone: 'M1', status: 'supported', reason: 'P17 contrast-guided 5-tap edge blur after the single output transform; can be combined with MSAA' },
    { id: 'temporal_aa', milestone: 'M1', status: 'unsupported', reason: 'TAA deliberately NOT wired in P3 (large change, needs full motion vectors and stable history). config.post.taa is only an existing short-history ablation switch.' },
    { id: 'environment_hdri_baseline', milestone: 'M1', status: 'supported', reason: 'P1.6 CC0 HDRI + procedural presets load via RGBELoader and rebind the equirectangular nodes' },
    { id: 'environment_channel_separation', milestone: 'M2', status: 'supported', reason: 'background / diffuse / specular / GI-miss are four independent gated channels (doc 9.4)' },
    { id: 'ssilvb_ao_diffuse', milestone: 'M2', status: 'supported', reason: 'P07a deterministic 8-tap screen-space gather + P07b short-history resolve; approximate, not a validated SSILVB reference' },
    { id: 'screen_space_reflection', milestone: 'M2', status: 'supported', reason: 'P08 fixed-step screen-space march against ConservativeHiZ; approximate hit validation, no roughness cone tracing' },
    { id: 'shared_representation', milestone: 'M2', status: 'planned', reason: 'transport and SSR share the GBuffer/Hi-Z infrastructure but there is no shared directional radiance field yet' },
    { id: 'fog_analytic', milestone: 'M3', status: 'supported', reason: 'P11 analytic Beer-Lambert prefix (S,T); T10 numerical invariants remain the reference' },
    { id: 'fog_froxel', milestone: 'M3', status: 'supported', reason: 'P11a injects a 80x45x24 froxel atlas and integrates optical depth along slices; P11 blends it with the analytic prefix. First-order: no temporal history, no phase function.' },
    { id: 'fsss_a', milestone: 'M3', status: 'supported', reason: 'P12 fused optical-depth-guided 5-tap multiscale spread; pure absorption (T=1) does not blur' },
    { id: 'independent_transparency', milestone: 'M3', status: 'supported', reason: 'P14 renders layer-1 transparent meshes into TransparentAccum with premultiplied-alpha blending; P15 composites over opaque' },
    { id: 'transparent_particles', milestone: 'M3', status: 'planned', reason: 'independent transparency pass exists, but there is no particle system / sorted translucent volume' },
    { id: 'xegtao', milestone: 'M2', status: 'unsupported', reason: 'slot registered only; implementation deferred per P1 decision' },
    { id: 'pcss', milestone: 'M1', status: 'unsupported', reason: 'slot registered only; shadow pass implements hard / 3x3 PCF, not contact-hardening PCSS' },
    { id: 'radiance_cascades', milestone: 'M5', status: 'unsupported', reason: 'experimental backend excluded from first demo' },
    { id: 'skin_diffusion', milestone: 'M4', status: 'unsupported', reason: 'outside first demo scope' },
    { id: 'gpu_culling_lod', milestone: 'M5', status: 'unsupported', reason: 'CPU baseline first' },
  ],
};

/** Backwards-compatible alias: the same live truth table. */
export const FEATURE_MATRIX_P2 = FEATURE_MATRIX_P1;
/** P3 alias. There is one truth table, not one per phase. */
export const FEATURE_MATRIX_P3 = FEATURE_MATRIX_P1;

/** Explicitly recorded gate gaps. Never report these as passed. */
export const P2_GATE_NOTES: readonly string[] = [
  'M0: four-MRT / compute ping-pong / timestamp query passed on real hardware; per-pass GPU attribution is unavailable on three r187 public API and reported as null.',
  'P3 closed the code-side M1/M3 blockers: real shadow map + 3x3 PCF, velocity reprojection, froxel injection/prefix integration, independent transparency pass, MSAA4 and FXAA.',
  'M2: SSILVB and SSR remain first-order approximations; T01-T08 numerical/visual gate tests are not run against an offline reference, so M2 is NOT declared passed.',
  'M3: froxel volume and transparency are implemented, but froxel temporal history, particle systems and T09-T12/T15 reference comparisons are missing.',
  'M1: previous transforms for skinning, morph targets and instanced meshes are still not derived; the velocity buffer covers camera + per-object rigid motion.',
  'TAA is deliberately not wired in P3; config.post.taa is an ablation switch, not an AA scheme.',
  'An offline PBRT/Mitsuba reference HDR and convergence criteria are still required before any quality claim; goSignal remains false.',
  'React HUD, InputSource (live/replay/scripted), RenderGraph runtime, backend abstraction, deterministic replay, debug views and A/B/C/D export are implemented and exercised.',
];
