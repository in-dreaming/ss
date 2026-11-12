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
 *
 * Post-P3 audit/fix round: independent shader / runtime / A-B / claims audits
 * found that several `supported` labels rested on pass declarations rather than
 * per-feature GPU effect evidence (FSSS-A no-op, dead temporal jitter, dead SSR
 * confidence, pseudo-AO/HiZ, debug-view tone mapping, lost glTF PBR channels,
 * replay velocity folding to zero). Those defects are fixed in ThreeBundle.ts
 * and the reasons below now describe the CURRENT implementation, not the old
 * broken state. `supported` is only claimed where verify-render.mjs /
 * verify-runtime.mjs carry a matching per-feature GPU readback or raw-canvas
 * A/B assertion; where the effect is physically weak the assertion measures
 * max / changed-fraction instead of a whole-image mean. Go/no-go is still
 * governed by reports/p2/readiness.json (goSignal=false); this table is not a
 * quality-gate claim.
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
    { id: 'velocity_reprojection', milestone: 'M1', status: 'supported', reason: 'P03 reconstructs exact view position from 1x fp16 sceneDepth (WebGPU top-left UV) and reprojects with previous-frame matrices via fragmentNode so signed +/- UV velocities are preserved without NodeMaterial .max(0) clamping; combines depth-scaled camera motion with per-object G3.rg motion; P15 samples history with dynamic u.taaOn, historyValid reset gating and transparent coverage suppression. verify-render.mjs asserts signed +/- velocity plus live/scripted/replay modes on GPU readback. Skinning / morph / instanced previous transforms still not derived.' },
    { id: 'opaque_pbr', milestone: 'M1', status: 'supported', reason: 'GBuffer metallic-roughness + TBN normalMap + analytic Lambert/Blinn deferred lighting with true per-pixel view vector; simplified BRDF, not a full GGX reference' },
    { id: 'alpha_mask', milestone: 'M1', status: 'supported', reason: 'Material alpha supplied via colorNode/opacityNode against scalar alphaTest threshold across P02 GBuffer, P02 fp16 sceneDepth and P01 ShadowDepth (fixing three r187 alphaTestNode threshold inversion); implicit cutout detection enabled for 79 RGBA foliage textures in San Miguel; verified by GPU readback pitchBlackFraction=0' },
    { id: 'direct_shadow_pcf', milestone: 'M1', status: 'supported', reason: 'P01 renders a 2048^2 WebGPU-coordinate light-space depth map with alpha-cutout support and view-focused frustum fitting; P05a/P05b apply a 3x3 PCF kernel with view-space normal offset bias and WebGPU top-left shadow UV. Orthographic frustum, no cascades / PCSS.' },
    { id: 'msaa4', milestone: 'M1', status: 'supported', reason: 'WebGPURenderer applies 4 samples to the GBuffer MRT target while keeping a 1x fp16 sceneDepth target so MSAA4 never binds a multisampled depth texture to a 1x sampler; three r187 clamps sample counts to 1 or 4, so 2x is not offered' },
    { id: 'fxaa', milestone: 'M1', status: 'supported', reason: 'P17 contrast-guided 5-tap edge blur after the single output transform; can be combined with MSAA' },
    { id: 'temporal_aa', milestone: 'M1', status: 'unsupported', reason: 'TAA deliberately NOT wired in P3 (large change, needs full motion vectors and stable history). config.post.taa is dynamically wired to P15 u.taaOn as a short-history ablation switch (verified by GPU A/B), not a full TAA scheme.' },
    { id: 'environment_hdri_baseline', milestone: 'M1', status: 'supported', reason: 'P1.6 CC0 HDRI + procedural presets load via RGBELoader and rebind world-normal diffuse, world-reflection specular and camera-ray sky equirectangular nodes with WebGPU flipY-aligned V coordinates (verified by hemisphere_split floor/ceiling A/B)' },
    { id: 'environment_channel_separation', milestone: 'M2', status: 'supported', reason: 'background / diffuse / specular / GI-miss are four independent gated channels (doc 9.4)' },
    { id: 'ssilvb_ao_diffuse', milestone: 'M2', status: 'supported', reason: 'P04a computes 16-tap view-space horizon AO over fp16 sceneDepth (zero planar self-occlusion, gated by lighting.aoBackend none vs shared_ssilvb); P07a computes 12-tap IGN-jittered radiosity cosine-transfer screen GI (producing directional Cornell Box wall-to-floor colour bleeding); P07b applies edge-stopping spatial + velocity-reprojected short-history filtering. First-order only, not a validated SSILVB reference.' },
    { id: 'screen_space_reflection', milestone: 'M2', status: 'supported', reason: 'P08 24-step 3D view-space reflection ray march over 1x fp16 sceneDepth with smooth slab intersection and Schlick Fresnel; writes hit confidence to alpha scaled by ssrStrength; P10 blends SSR against world-space reflect(-V,N) specular IBL + reflection.fallback without double energy. First-order, no roughness cone tracing.' },
    { id: 'shared_representation', milestone: 'M2', status: 'planned', reason: 'transport and SSR share the GBuffer/Hi-Z infrastructure but there is no shared directional radiance field yet' },
    { id: 'fog_analytic', milestone: 'M3', status: 'supported', reason: 'P11 analytic Beer-Lambert prefix (S,T); T10 numerical invariants remain the reference' },
    { id: 'fog_froxel', milestone: 'M3', status: 'supported', reason: 'P11a injects a 80x45x24 non-linear (u^1.5) froxel atlas using true 3D world-space exponential height density + light phase modulation and integrates optical depth along world rays; P11 evaluates full-res 1x fp16 3D ray length with exact inter-slice trilinear interpolation (0->slice0->...->slice23) plus analytic far-fog continuation beyond fogMaxDistance (doc 8.4). Verified 0 slice-contour banding pixels across T01, Bistro, Sponza and San Miguel. First-order: no temporal history.' },
    { id: 'fsss_a', milestone: 'M3', status: 'supported', reason: 'P12 applies depth-guided bilateral optical-depth multi-scale neighbourhood diffusion to the fogged colour: radius = spreadScreenFraction * odFactor * (0.5 + scale), level count from fsss.mipLevels, opticalDepthPower in the exponent, variant=off disables it, strength decoupled from spread, bilateral depth weight suppresses foreground edge bleeding. Not a validated FSSS-A reference.' },
    { id: 'independent_transparency', milestone: 'M3', status: 'supported', reason: 'P14 renders layer-1 transparent meshes into a depth-buffered TransparentAccum target with texture-alpha masking, opaque fp16 sceneDepth occlusion, direct/ambient shading and §9.1 premultiplied Beer-Lambert fog; P15 suppresses opaque temporal history on covered pixels and composites over opaque' },
    { id: 'transparent_particles', milestone: 'M3', status: 'planned', reason: 'independent transparency pass exists; GPU particle system and AVBOIT (Adaptive Voxel-Based OIT, Drobot SIGGRAPH 2025) are planned — WOIT is excluded' },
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
  'P3 实现了对应 pass、关闭代码侧 blocker；§15.3 质量 gate 未过。Implemented the M1/M3 GPU passes (real shadow map + 3x3 PCF, velocity reprojection, froxel injection/prefix integration, independent transparency pass, MSAA4, FXAA) and closed the code-side blockers, but these are code-side implementations, NOT quality-gate passes: §15.3 milestone gates and offline reference comparisons remain unmet.',
  'M2: SSILVB and SSR remain first-order approximations; T01-T08 numerical/visual gate tests are not run against an offline reference, so M2 is NOT declared passed.',
  'M3: froxel volume and transparency are implemented, but froxel temporal history, particle systems and T09-T12/T15 reference comparisons are missing.',
  'M1: previous transforms for skinning, morph targets and instanced meshes are still not derived; the velocity buffer covers camera + per-object rigid motion.',
  'TAA is deliberately not wired in P3; config.post.taa is an ablation switch, not an AA scheme.',
  'An offline PBRT/Mitsuba reference HDR and convergence criteria are still required before any quality claim; goSignal remains false.',
  'React HUD, InputSource (live/replay/scripted), RenderGraph runtime, backend abstraction, deterministic replay, debug views and A/B/C/D export are implemented and exercised.',
];
