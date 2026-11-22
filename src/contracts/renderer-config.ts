import { z } from 'zod';
import {
  backend,
  comparisonMode,
  inputMode,
  nonNegativeInt,
  positiveInt,
  positiveUnitInterval,
  schemaVersion,
  size2,
  unitInterval,
} from './common.js';

/**
 * Frozen renderer config (doc 16.1). Every object is strict: unknown keys,
 * out-of-range values and incompatible capabilities must be refused.
 * P1 additions (documented, not silent):
 *   - backend 'native-webgpu' (dual-backend decision), pipelineId (multi-pipeline registry)
 *   - lighting.aoBackend / lighting.shadowFilter (pluggable slots from the XeGTAO/PCSS supplement)
 *   - transport 'none', fog 'off'/'analytic', fsss 'off' (explicit ablation states)
 *
 * P2 wiring honesty (R-01 / R-04 / R-10): a field may be a valid contract
 * member yet have NO GPU consumer this round. Such fields are kept (the frozen
 * schemaVersion 4 shape is used by replays/results) but are marked INERT below,
 * disabled in the HUD with an "unsupported" tooltip, and — where a value would
 * silently change nothing — rejected by validateImplementedValues()/setConfig.
 * Inert groups: post.{bloom,motionBlur,depthOfField,autoExposure} (post.taa is
 * read dynamically by P15 as a short-history ablation switch, NOT a full TAA
 * scheme); reflection.{source}, fog.{tilePixels,depthSlices(>24 only
 * declarative),historyMaxFrames,transmittance,scatterOpticalDepth},
 * fsss.{historyMaxFrames,transparentSources},
 * resolution.*, coordinates.* (incl. jitterOwner), benchmark.* (except historyStart).
 *
 * Chapter 5 SSR upgrade: reflection.historyMaxFrames is NO LONGER inert
 * (consumed by P09_SpecularResolve along with virtualReprojection);
 * reflection.hiZTracing gates 7-level Min/Max ConservativeHiZ mip ray marching;
 * reflection.fallback='probe' evaluates Box/Sphere Parallax-Corrected Probes;
 * reflection.planarReflection / planarHeight drive P07d_PlanarReflection.
 *
 * M1 fix round: lighting.contactShadows is NO LONGER inert. The screen-space
 * march is folded into the primary sun visibility in shadowSampling.ts, so it
 * gates deferred P05a/P05b, the GI source and forward F02 in one place.
 *
 * Post-audit fix round: P12 now consumes the whole fsss control surface via
 * ctx.config — variant, enabled, strength, spreadScreenFraction, scale,
 * mipLevels, opticalDepthPower — and P00 feeds u.jitter/u.frame from
 * InputSource.jitterUV / frameIndex into P07a, P07b, P08 and P15. Those fields
 * are therefore NOT inert; the HUD exposes them again. §1.7 adds
 * fog.lightInscatter, which is also NOT inert: P11a reads the clustered air
 * light table through it. §1.7 M4 adds lighting.analyticDiskLtc, also NOT
 * inert: the shared direct-light loop branches on the analytic cubic-eigenvalue
 * ltc_disk vs its 12-edge polygon control. §1.9 adds
 * lighting.cosineSpaceQuadUv (cosine-space tri_ray UV / exact horizon clip vs
 * the legacy orthogonal quadCookie stamp) and
 * lighting.dynamicScreenPrefilter (on-demand P04d GPU pyramid), both NOT
 * inert. u.jitter/u.frame are
 * sampled, but coordinates.jitterOwner still names no independent
 * temporal-output pass, so 'none' remains the honest default.
 *
 * Chapter 2 (§2.1-§2.6) removes the last transport inert group:
 * lighting.aoBackend now has THREE real GPU paths (none / xegtao /
 * shared_ssilvb); transport.backend has THREE (none / ssilvb /
 * radiance_cascades). transport.{missPolicy,multiBounce,historyMaxFrames,
 * deepLayer,guardBandPixels} are all consumed by P04f/P04j/P06/P07a/P07b.
 * strict_screen still forbids deepLayer / guardBandPixels>0 /
 * missPolicy!=zero_with_confidence / comparisonMode=expanded_inputs, so the
 * expanded-input features require screen_projection / presentation / reference.
 *
 * Chapter 8 (§8.1-§8.4) removes the remaining post & resolution inert groups:
 * - coordinates.jitterOwner defaults to 'temporal_output' (sole Halton(2,3)
 *   projection jitter owner on the primary camera, frozen under deterministicCapture).
 * - post.{taa,autoExposure,bloom,depthOfField,motionBlur} are all live WebGPU
 *   passes in P15_TemporalOutput / P16a-d_Post (pruned at zero cost when off).
 * - resolution.{internal,output,dynamic} drive the 3-tier display/render/signal
 *   decoupling with TAAU upsampling and tangent-plane JBU.
 */
export const rendererConfig = z.strictObject({
  schemaVersion,
  backend,
  threeRevision: z.string().regex(/^r\d+$/),
  pipelineId: z.string().min(1),
  inputMode,
  comparisonMode,
  resolution: z.strictObject({
    internal: size2,
    output: size2,
    devicePixelRatio: z.number().gt(0),
    dynamic: z.boolean(),
  }),
  coordinates: z.strictObject({
    units: z.literal('meters'),
    depth: z.enum(['forward_zero_to_one', 'reversed']),
    velocity: z.literal('current_minus_previous_uv'),
    /**
     * R-11 / post-audit fix: u.jitter and u.frame ARE now sampled by P07a,
     * P07b, P08 and P15; jitterUV comes from InputSource (replay halton_2_3 /
     * live halton) and frameIndex from the frame counter, not from this field.
     * No independent temporal-output PASS owns the jitter, so 'none' remains
     * the truthful default; 'temporal_output' is kept only so frozen
     * replay/result fixtures that still carry it keep parsing.
     */
    jitterOwner: z.enum(['none', 'temporal_output']),
  }),
  lighting: z.strictObject({
    environmentDiffuse: z.boolean(),
    environmentSpecular: z.boolean(),
    shadowMaps: z.boolean(),
    contactShadows: z.boolean(),
    aoBackend: z.enum(['none', 'xegtao', 'shared_ssilvb']),
    shadowFilter: z.enum(['hard', 'pcf', 'pcss']),
    /** M1 §1.1/§1.2: storage-buffer capacity, exactly the four supported tiers. */
    maxLights: z.union([z.literal(1), z.literal(16), z.literal(64), z.literal(256)]),
    clusteredCulling: z.boolean(),
    /** M1 §1.4: 1 keeps the legacy single 2048² map; 2-4 enables CSM atlas quadrants. */
    shadowCascades: z.number().int().min(1).max(4),
    cascadeBlend: unitInterval,
    /** M1 §1.5: Poisson blocker / variable-PCF tap counts and screen-space contact range. */
    pcssBlockerSamples: z.number().int().min(4).max(32),
    pcssFilterSamples: z.number().int().min(4).max(32),
    /** Angular radius of the directional source in radians (PCSS tan(theta)). */
    shadowAngularRadius: z.number().gt(0).max(0.4),
    contactShadowDistance: z.number().gt(0).max(4),
    /** M1 §1.6: LTC rectangular area lights and IES profile textures. */
    ltcAreaLights: z.boolean(),
    iesProfiles: z.boolean(),
    /**
     * §1.7: gates the extended-emitter shading branches (disk / tube / sphere /
     * hemisphere / projector cookie / textured quad). OFF must make every
     * extended light contribute ZERO direct radiance, which is exactly what the
     * signed GPU harness asserts.
     */
    extendedLightShapes: z.boolean(),
    /** §1.8: P04d cluster light-count heatmap debug view. */
    clusterHeatmap: z.boolean(),
    /**
     * §1.7 M4: allocate representative wide-angle perspective shadow slots
     * for rect / disk / tube emitters and enable anisotropic (elliptical)
     * PCSS kernels driven by each emitter's half-axis ratio. OFF must remove
     * every area-light shadow slot and restore an isotropic kernel.
     */
    areaLightShadows: z.boolean(),
    /**
     * §1.7 M4: ON = fully analytic Heitz & Hill 2017 cubic-eigenvalue
     * `ltc_disk` for disk/ellipse emitters; OFF = legacy 12-edge inscribed LTC
     * polygon, kept as the signed GPU A/B control. NOT inert: the deferred
     * P05a/P05b and forward F02 shared light loop branches on this uniform.
     */
    analyticDiskLtc: z.boolean(),
    /**
     * §1.9: ON = LTC cosine-space `tri_ray` perspective reflection UV +
     * dimensionless `d_tilde` trilinear LOD + exact 16-config horizon clip for
     * textured quads; OFF = the legacy view-space orthogonal `quadCookie`
     * stamp, kept as the signed GPU A/B control. NOT inert.
     */
    cosineSpaceQuadUv: z.boolean(),
    /**
     * §1.9: ON = a bound dynamic Canvas / <video> / explicit frame update
     * dispatches `P04d_AreaLightPrefilter` (two separable RGBA16F Gaussian
     * passes) and refreshes the LOD0..3 chain; OFF freezes the atlas so the
     * screen colour can no longer propagate to direct light or froxel fog.
     */
    dynamicScreenPrefilter: z.boolean(),
    /** Per-frame local-light shadow atlas update budget (importance round-robin). */
    localShadowBudget: z.number().int().min(0).max(16),
  }),
  transport: z.strictObject({
    backend: z.enum(['none', 'ssilvb', 'radiance_cascades']),
    scale: positiveUnitInterval,
    missPolicy: z.enum(['zero_with_confidence', 'environment_fallback', 'registered_probe']),
    multiBounce: z.boolean(),
    historyMaxFrames: z.number().int().min(0).max(64),
    deepLayer: z.boolean(),
    guardBandPixels: z.number().int().min(0).max(64),
  }),
  reflection: z.strictObject({
    enabled: z.boolean(),
    scale: positiveUnitInterval,
    source: z.literal('current_reflection_source_hdr'),
    historyMaxFrames: z.number().int().min(0).max(64),
    fallback: z.enum(['none', 'environment', 'probe']),
    /** §5.1: ON = 7-level Min/Max ConservativeHiZ mip ray marching; OFF = legacy 24-step control. */
    hiZTracing: z.boolean(),
    /** §5.2: ON = hit-distance virtual reflected-point reprojection; OFF = surface velocity control. */
    virtualReprojection: z.boolean(),
    /** §5.3: optional mirrored-camera planar reflection pass (presentation / screen_projection only). */
    planarReflection: z.boolean(),
    /** §5.3: world-space Y height of the horizontal mirror/water reflection plane in metres. */
    planarHeight: z.number().min(-50).max(50),
  }),
  fog: z.strictObject({
    mode: z.enum(['off', 'analytic', 'froxel']),
    /** Screen-space XY tile size in pixels driving 3D Storage3DTexture dimensions. */
    tilePixels: z.number().int().min(4).max(64),
    /** Configurable 3D Froxel depth slice count (`Storage3DTexture.depth`, 8..128). */
    depthSlices: z.number().int().min(8).max(128),
    historyMaxFrames: z.number().int().min(0).max(64),
    maxDistanceMeters: z.number().gt(0),
    transmittance: z.enum(['scalar', 'rgb']),
    scatterOpticalDepth: z.boolean(),
    /**
     * §1.7: P11a consumes `clusters.airIndicesRead` and adds closest-point
     * solid-angle per-light in-scattering to the froxel medium radiance.
     * OFF must make that term exactly zero (signed A/B harness uses this).
     */
    lightInscatter: z.boolean(),
  }),
  fsss: z.strictObject({
    variant: z.enum(['off', 'normalized_multiscale_a', 'paper_b']),
    enabled: z.boolean(),
    scale: positiveUnitInterval,
    mipLevels: z.number().int().min(1).max(12),
    strength: unitInterval,
    spreadScreenFraction: unitInterval,
    opticalDepthPower: z.number().gt(0).max(8),
    historyMaxFrames: z.number().int().min(0).max(64),
    transparentSources: z.boolean(),
  }),
  /** §3 AVBOIT adaptive voxel OIT (Drobot SIGGRAPH 2025) & deterministic GPU particles. */
  transparency: z.strictObject({
    mode: z.enum(['avboit', 'baseline']),
    physicalSlices: z.number().int().min(32).max(128),
    virtualSlices: z.union([z.literal(1024), z.literal(2048), z.literal(4096), z.literal(8192)]),
    depthOffsetSlices: z.number().min(-4).max(0),
    earlyOutDepth: z.boolean(),
    particles: z.boolean(),
    particlePreset: z.enum(['off', 'smoke', 'sparks', 'rain_snow', 't09_showcase']),
  }),
  /** §6 GBuffer 24 B/sample precision upgrade & M4–M5 advanced surface materials. */
  materials: z.strictObject({
    /** §6.2: Screen-space glass transmission & Beer-Lambert volume refraction (`P14f_TransmissionWater`). */
    transmission: z.boolean(),
    /** §6.3: Physically-based water surface (Beer-Lambert depth, dual waves, Fresnel, SSR/planar, soft shore). */
    water: z.boolean(),
    /** §6.4: Profile-based separable SkinDiffusion + backlit ear translucency (`P07s_SkinDiffusion`). */
    skinDiffusion: z.boolean(),
    /** §6.5: Extended PBR lobes (Clearcoat / Sheen / Anisotropy / Iridescence). */
    extendedPbr: z.boolean(),
    /** §6.5: Dual-lobe Kajiya-Kay / Marschner hair cards. */
    hair: z.boolean(),
    /** §6.5: Depth-projected OBB decals via ping-pong GBuffer modification + reactive mask (`P03_Decal`). */
    decals: z.boolean(),
    /** §6.5: Parallax Occlusion Mapping (steep raymarch + grazing self-shadow + parallax velocity). */
    pom: z.boolean(),
  }),
  /** §7.2 GPU-driven compute frustum/Hi-Z occlusion culling, distance LOD & drawIndirect. */
  culling: z.strictObject({
    /** Master switch for `P01c_GpuCull` + GPU `drawIndirect` / `drawIndexedIndirect`. */
    enabled: z.boolean(),
    /** 6-plane camera frustum culling inside `P01c_GpuCull`. */
    frustumCulling: z.boolean(),
    /** Previous-frame reprojected `ConservativeHiZ` occlusion culling inside `P01c_GpuCull`. */
    occlusionCulling: z.boolean(),
    /** Distance-based 3-tier LOD selection (`LOD0 / LOD1 / LOD2`) via compacted indirect buffers. */
    lodEnabled: z.boolean(),
    /** Multiplier scaling camera distance before LOD threshold comparison (`0.25..4`). */
    lodBias: z.number().min(0.25).max(4),
  }),
  post: z.strictObject({
    taa: z.boolean(),
    bloom: z.boolean(),
    motionBlur: z.boolean(),
    depthOfField: z.boolean(),
    autoExposure: z.boolean(),
    exposureEV: z.number().min(-24).max(24),
    outputTransformCount: z.number().int().min(0).max(4),
  }),
  benchmark: z.strictObject({
    tickRateHz: z.number().int().min(1).max(1000),
    seed: nonNegativeInt,
    warmupFrames: nonNegativeInt,
    historyPreRollFrames: nonNegativeInt,
    measureStartFrame: nonNegativeInt,
    captureFrames: positiveInt,
    repeats: z.number().int().min(1).max(16),
    ordering: z.enum(['ABBA', 'fixed_seed_random']),
    captureImagesDuringTiming: z.boolean(),
    historyStart: z.enum(['cold', 'warm']),
  }),
});

export type RendererConfig = z.infer<typeof rendererConfig>;

/** Complete expanded defaults. Never export a partial config as a result. */
export const DEFAULT_RENDERER_CONFIG: RendererConfig = {
  schemaVersion: 4,
  backend: 'three-webgpu',
  threeRevision: 'r187',
  pipelineId: 'deferred_screen_space',
  inputMode: 'strict_screen',
  comparisonMode: 'shared_representation',
  resolution: { internal: [1920, 1080], output: [1920, 1080], devicePixelRatio: 1, dynamic: false },
  coordinates: {
    units: 'meters',
    depth: 'forward_zero_to_one',
    velocity: 'current_minus_previous_uv',
    jitterOwner: 'temporal_output',
  },
  lighting: {
    environmentDiffuse: false,
    environmentSpecular: false,
    shadowMaps: true,
    contactShadows: true,
    aoBackend: 'shared_ssilvb',
    shadowFilter: 'pcf',
    maxLights: 64,
    clusteredCulling: true,
    shadowCascades: 1,
    cascadeBlend: 0.2,
    pcssBlockerSamples: 16,
    pcssFilterSamples: 16,
    shadowAngularRadius: 0.0045,
    contactShadowDistance: 0.6,
    ltcAreaLights: true,
    iesProfiles: true,
    extendedLightShapes: true,
    clusterHeatmap: false,
    areaLightShadows: false,
    analyticDiskLtc: true,
    cosineSpaceQuadUv: true,
    dynamicScreenPrefilter: true,
    localShadowBudget: 4,
  },
  transport: {
    backend: 'ssilvb',
    scale: 0.5,
    missPolicy: 'zero_with_confidence',
    multiBounce: false,
    historyMaxFrames: 8,
    deepLayer: false,
    guardBandPixels: 0,
  },
  reflection: {
    enabled: true,
    scale: 0.5,
    source: 'current_reflection_source_hdr',
    historyMaxFrames: 4,
    fallback: 'none',
    hiZTracing: true,
    virtualReprojection: true,
    planarReflection: false,
    planarHeight: 0.02,
  },
  fog: {
    mode: 'froxel',
    tilePixels: 12,
    depthSlices: 24,
    historyMaxFrames: 4,
    maxDistanceMeters: 40,
    transmittance: 'scalar',
    scatterOpticalDepth: true,
    lightInscatter: true,
  },
  fsss: {
    variant: 'normalized_multiscale_a',
    enabled: false,
    scale: 0.25,
    mipLevels: 5,
    strength: 0.5,
    spreadScreenFraction: 0.02,
    opticalDepthPower: 1,
    historyMaxFrames: 0,
    transparentSources: false,
  },
  transparency: {
    mode: 'avboit',
    physicalSlices: 128,
    virtualSlices: 2048,
    depthOffsetSlices: -2.0,
    earlyOutDepth: true,
    particles: false,
    particlePreset: 'off',
  },
  materials: {
    transmission: true,
    water: true,
    skinDiffusion: true,
    extendedPbr: true,
    hair: true,
    decals: true,
    pom: true,
  },
  culling: {
    enabled: true,
    frustumCulling: true,
    occlusionCulling: true,
    lodEnabled: true,
    lodBias: 1.0,
  },
  post: {
    taa: true,
    bloom: false,
    motionBlur: false,
    depthOfField: false,
    autoExposure: false,
    exposureEV: 0,
    outputTransformCount: 1,
  },
  benchmark: {
    tickRateHz: 60,
    seed: 36449,
    warmupFrames: 120,
    historyPreRollFrames: 120,
    measureStartFrame: 120,
    captureFrames: 600,
    repeats: 3,
    ordering: 'ABBA',
    captureImagesDuringTiming: false,
    historyStart: 'cold',
  },
};
