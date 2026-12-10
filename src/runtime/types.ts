import type { RenderTarget, Texture } from 'three/webgpu';
import type {
  FeatureMatrix,
  FrameSignal,
  InputMode,
  RendererConfig,
  ReplayFrameLight,
  ResultRecord,
  ScientificNeutralOptions,
} from '../contracts/index.js';
import type {
  BenchmarkArmId,
  BenchmarkHistoryStart,
  BenchmarkOrdering,
  BenchmarkSuiteResult,
} from '../benchmark/runner.js';
import type { CompiledGraph, FrameTiming, LocalSignal } from '../render/graph/types.js';
import type { AggregatedGpuTimingReport } from '../render/graph/gpuTimestamps.js';
import type { WebGpuCapabilities } from '../platform/three/createPlatform.js';
import type { VrrtStats } from '../render/transport/vrrtTileClassifier.js';
import type { SsRestirStats } from '../render/transport/ssRestir.js';
import type { BendSssStats } from '../render/lighting/bendSss.js';
import type { AtmosphereStats } from '../render/atmosphere/hillaireAtmosphere.js';
import type { CausticsStats } from '../render/materials/causticsNewton.js';
import type { WeatherStats } from '../render/materials/weatherWetness.js';
import type { ColorLutBakeStats } from '../render/post/colorLutBake.js';
import type { ColorScopesGpuStats } from '../render/post/colorScopes.js';
import type { PostPresetId } from '../render/post/postPresets.js';
import type { LightSpec } from '../render/lighting/lightTypes.js';
import type { CameraSample, InputSourceMode } from '../core/InputSource.js';

export type SplitScreenRightMode =
  | 'pipeline'
  | 'ablation_no_gi'
  | 'ablation_no_fog'
  | 'ablation_no_ssr'
  | 'ablation_deterministic_ssr';

/** §9.2 Real-time draggable GPU Split-Screen Wipe state. */
export interface SplitScreenState {
  readonly enabled: boolean;
  /** Normalized divider X position in [0.05, 0.95]. */
  readonly splitPosition: number;
  readonly leftLabel: string;
  readonly rightPipelineId: string;
  readonly rightMode: SplitScreenRightMode;
  readonly rightLabel: string;
}

export interface BenchmarkSuiteOptions {
  readonly arms?: readonly BenchmarkArmId[] | undefined;
  readonly warmupFrames?: number | undefined;
  readonly historyPreRollFrames?: number | undefined;
  readonly measureStartFrame?: number | undefined;
  readonly captureFrames?: number | undefined;
  readonly repeats?: number | undefined;
  readonly ordering?: BenchmarkOrdering | undefined;
  readonly historyStart?: BenchmarkHistoryStart | undefined;
}

export interface BlockerSummary {
  code: string;
  severity: string;
  message: string;
}

export interface RegisteredPipelineSummary {
  readonly id: string;
  readonly label: string;
  readonly description: string;
  readonly milestones: readonly string[];
  readonly passCount: number;
}

/**
 * P3: selectable anti-aliasing modes. TAA is deliberately NOT part of this set.
 * Note: three r187's WebGPU backend clamps sample counts to 1 or 4
 * (`WebGPUUtils.getSampleCount`), so a 2x MSAA mode cannot be honoured and is
 * not offered rather than being silently downgraded.
 */
export type AntialiasingMode = 'off' | 'msaa4' | 'fxaa' | 'msaa4+fxaa';

export interface AntialiasingState {
  mode: AntialiasingMode;
  msaaSamples: number;
  fxaaEnabled: boolean;
  /** Human-readable explanation of why TAA is not offered here. */
  taaNote: string;
}

/** P3: live camera state. `orbitEnabled` is true only in `live` input mode. */
export interface CameraState {
  position: [number, number, number];
  target: [number, number, number];
  fovDegrees: number;
  near: number;
  far: number;
  orbitEnabled: boolean;
  control: 'orbit';
}

export interface RuntimeStatus {
  phase: 'idle' | 'initialising' | 'ready' | 'error';
  backend: string;
  adapter: string;
  webgpuAvailable: boolean;
  deviceLost: boolean;
  error: string | null;
  frameIndex: number;
  fps: number;
  gpuFrameMs: number | null;
  paused: boolean;
  sceneId: string;
  pipelineId: string;
  /** Dynamically populated list of pipelines registered in `PipelineRegistry`. */
  pipelines: readonly RegisteredPipelineSummary[];
  /** InputSourceMode of the render loop: live / replay / scripted. */
  inputMode: InputSourceMode;
  /** RendererConfig.inputMode quality profile: strict_screen / presentation / ... */
  configInputMode: InputMode;
  /** Honest note about registered pipelines and active pipeline status. */
  pipelineNote: string;
  debugSignal: FrameSignal | LocalSignal | null;
  configHash: string;
  graph: CompiledGraph | null;
  lastTiming: FrameTiming | null;
  readiness: Record<string, string>;
  blockers: readonly BlockerSummary[];
  featureMatrix: FeatureMatrix | null;
  environmentPresetId: string | null;
  environmentChannels: {
    background: boolean;
    diffuseIrradiance: boolean;
    specularRadiance: boolean;
    giMissFallback: boolean;
  } | null;
  camera: CameraState;
  antialiasing: AntialiasingState;
  sceneLoading: boolean;
  sceneLoadMessage: string | null;
  /** M1 §1.1: active light count and the world-space lighting revision. */
  lightCount: number;
  lightingRevision: number;
  /** §4.3: volumetric medium revision (bumps on local volume / medium parameter edits). */
  mediumRevision: number;
  /** §9.2: first-class deterministic capture mode (freezes jitterUV & frame seed). */
  deterministicCapture: boolean;
  deterministicSeedFrame: number;
  /** §9.2: GPU Split-Screen Wipe state. */
  splitScreen: SplitScreenState;
  /** §9.2: active benchmark suite progress & latest aggregated result. */
  benchmarkRunning: boolean;
  benchmarkProgress: string | null;
  lastBenchmarkSuite: BenchmarkSuiteResult | null;
  log: readonly string[];
}

/**
 * Compact GPU readback statistics for a semantic signal. Used by numerical
 * regression harnesses: alpha channels carry real data in this pipeline
 * (transmittance, confidence, sky sentinel), so a silent 1.0 overwrite is a
 * correctness bug that a screenshot alone cannot reliably detect.
 */
export interface SignalStats {
  signal: string;
  width: number;
  height: number;
  /** Mean of RGBA in linear scene units (UNORM textures normalised to 0..1). */
  mean: [number, number, number, number];
  min: [number, number, number, number];
  max: [number, number, number, number];
  nanCount: number;
  infCount: number;
  zeroAlphaFraction: number;
}

import type {
  ScreenFrameOptions,
  ScreenGpuBindOptions,
} from '../render/lighting/areaLightPrefilter.js';
import type { HiZPyramidStats } from '../render/reflection/hizPyramid.js';
import type {
  ReflectionProbeReadback,
  ReflectionProbeSpec,
} from '../render/reflection/reflectionProbes.js';
import type { AvboitStats } from '../render/transparency/avboitState.js';
import type { FroxelStats } from '../render/fog/froxelVolume.js';
import type { GlobalFogMediumParams, LocalFogVolumeSpec } from '../render/fog/froxelMath.js';
import type { DecalSpec } from '../render/materials/decals.js';
import type { DynamicMotionStats } from '../render/geometry/motionContract.js';
import type { GpuCullingStats } from '../render/geometry/gpuCulling.js';
import type { DynamicDemoStatePatch } from '../scene/dynamicGeometryLabScene.js';
import type { AutoExposureGpuStats } from '../render/features/postProcessFeature.js';
import type { DynamicResolutionStats } from '../render/reconstruction/jointBilateralUpsample.js';
import type { RestirDiStats } from '../render/lighting/restirDi.js';
import type { ShadowBlockerHiZStats } from '../render/lighting/shadowBlockerHierarchy.js';
import type { SigmaShadowStats } from '../render/lighting/sigmaShadow.js';
import type { TsmAtlasStats } from '../render/lighting/shadowAtlas.js';
import type { SharcCacheStats } from '../render/transport/sharcCache.js';
import type { VisibilityBufferStats } from '../render/features/visibilityBufferFeature.js';
import type { ScreenOracleRunResult } from '../benchmark/screenOracle.js';

/** §14 GPU readback of ReSTIR DI, Blocker Hi-Z, SIGMA-lite, TSM, SHaRC & capacity expansions. */
export interface Chapter14Stats {
  readonly restirDi: RestirDiStats;
  readonly blockerHierarchy: ShadowBlockerHiZStats;
  readonly sigmaShadow: SigmaShadowStats;
  readonly tsm: TsmAtlasStats;
  readonly sharc: SharcCacheStats;
  readonly reversedZ: boolean;
  readonly materialRecordCapacity: number;
  readonly decalCapacity: number;
  readonly localFogVolumeCapacity: number;
}

/** §8 GPU readback of Auto Exposure Compute histogram, 3-tier resolution, TAA jitter, and P07a 2-MRT. */
export interface Chapter8Stats {
  readonly autoExposure: AutoExposureGpuStats;
  readonly resolution: DynamicResolutionStats;
  readonly jitterUV: readonly [number, number];
  readonly lightingRevision: number;
  readonly p07aMrtAttachments: number;
}

/** §6: GBuffer 24 B/sample attachment inventory + M4 material/decal/refraction counts. */
export interface MaterialsStats {
  readonly gbufferBytesPerSample: number;
  readonly gbufferAttachments: readonly {
    readonly name: string;
    readonly format: string;
    readonly bytesPerSample: number;
  }[];
  readonly materialRecordCount: number;
  readonly hasSkin: boolean;
  readonly hasExtendedPbr: boolean;
  readonly hasHair: boolean;
  readonly decalCount: number;
  readonly refractiveMeshCount: number;
}

/** §1.9: CPU state + GPU RGBA16F atlas readback of `P04d_AreaLightPrefilter`. */
export interface AreaLightPrefilterStats {
  readonly revision: number;
  readonly dispatchCount: number;
  readonly dirty: boolean;
  readonly enabled: number;
  readonly means: readonly (readonly [number, number, number])[];
  readonly gpuBound: readonly boolean[];
  readonly atlas: SignalStats;
}

/** Linear RGB triple, shared by the dynamic-screen runtime API. */
export type ScreenRgb = readonly [number, number, number];

/**
 * The single public surface consumed by the React DOM HUD. React never owns
 * the render loop or the three scene graph: it calls commands and renders the
 * status snapshot emitted by the runtime.
 */
export interface RuntimeApi {
  start(): Promise<void>;
  setConfig(next: RendererConfig): void;
  getConfig(): RendererConfig;
  /** v2.0 §0.2.2: One-click disable all artistic/stylized post-processing for unbiased numerical evaluation. */
  applyScientificNeutralPost(options?: ScientificNeutralOptions): void;
  setScene(sceneId: string): Promise<void>;
  setInputMode(mode: InputSourceMode): void;
  setPipeline(pipelineId: string): void;
  setDebugSignal(signal: FrameSignal | LocalSignal | null): void;
  setEnvironmentPreset(presetId: string): Promise<void>;
  setPaused(paused: boolean): void;
  stepFrame(): void;
  runBenchmark(arm: 'A' | 'B' | 'C' | 'D', frames?: number): Promise<ResultRecord>;
  /** §9.2: Full Doc §13.3 multi-arm ABBA / fixed_seed_random Cold/Warm benchmark suite. */
  runBenchmarkSuite(options?: BenchmarkSuiteOptions): Promise<BenchmarkSuiteResult>;
  /** §9.2: First-class deterministic capture mode (eliminates TEMPORAL_AB_NOISE_FLOOR). */
  setDeterministicCapture(enabled: boolean, options?: { readonly seedFrame?: number }): void;
  /** §9.2: Configure or drag the GPU Split-Screen Wipe comparator. */
  setSplitScreen(
    patch: Partial<Pick<SplitScreenState, 'enabled' | 'splitPosition' | 'rightPipelineId' | 'rightMode'>>,
  ): Promise<void>;
  /** §9.2: Re-capture the right-side comparison buffer at the current camera & frame. */
  refreshSplitCompare(): Promise<void>;
  exportResult(): Promise<void>;
  captureImage(): Promise<string>;
  /** §9.3: Full-resolution linear Float32 RGBA readback from WebGPU for HDR reference gating. */
  captureLinearHDR(
    signal?: FrameSignal | LocalSignal,
  ): Promise<{ width: number; height: number; floats: number[] }>;
  /** Read-only GPU introspection for numerical regression (never mutates state). */
  /** Pipeline-local signals (`<ns>:<name>`) are readable too, e.g. `fwd:OpaqueHDR`. */
  readSignalStats(
    signal:
      | FrameSignal
      | LocalSignal
      | 'GBuffer'
      | 'GBuffer#0'
      | 'GBuffer#1'
      | 'GBuffer#2'
      | 'GBuffer#3'
      | 'SceneDepth'
      | 'FroxelInject'
      | 'History'
      | 'GIHistory',
  ): Promise<SignalStats>;
  /** §6 diagnostics: GBuffer 24 B/sample attachments + M4 material/decal/refraction counts. */
  readMaterialsStats(): MaterialsStats;
  /** §6.5 diagnostic: override active depth-projected OBB decals (`null` restores scene defaults). */
  setDecals(decals: readonly DecalSpec[] | null): void;
  /** Read-only numeric uniform introspection (config -> GPU uniform wiring proofs). */
  readUniform(name: string): number | null;
  /** §2.1: GPU readback of the shared u32 SSILVB visibility bitmask storage buffer. */
  readSharedVisibilityStats(): Promise<{
    cells: number; maskMean: number; openSectorFraction: number;
    deepLayerFraction: number; aoMean: number; confidenceMean: number; nonZeroMasks: number;
    distinctSectorHits: number;
  }>;
  /** §3: GPU storage-buffer readback of AVBOIT 1D warp LUT, packed atomics, Early-Out & particles. */
  readAvboitStats(): Promise<AvboitStats>;
  /** §4: GPU readback of the real 3D Storage3DTexture Froxel volume stats. */
  readFroxelStats(): Promise<FroxelStats>;
  /** §7.1: Dynamic motion contract registration & reactive reset stats. */
  readDynamicMotionStats(): DynamicMotionStats;
  /** §7.2: GPU readback of compute culling counters & 3-tier LOD drawIndexedIndirect args. */
  readGpuCullingStats(): Promise<GpuCullingStats>;
  /** §7.1 diagnostic: control `t07_dynamic_geometry_lab` animation / compaction / respawn. */
  setDynamicDemoState(patch: DynamicDemoStatePatch): void;
  /** §7.1 diagnostic: inspect current `t07_dynamic_geometry_lab` state. */
  getDynamicDemoState(): Record<string, unknown> | null;
  /** §4.2: override active local fog volumes (`null` restores scene defaults). */
  setLocalFogVolumes(volumes: readonly LocalFogVolumeSpec[] | null): void;
  /** §4.4: override global fog medium parameters (`null` restores defaults). */
  setGlobalFogMedium(overrides: Partial<GlobalFogMediumParams> | null): void;
  /** §4.3 diagnostic: enable/disable automatic fog temporal history invalidation. */
  setFogAutoReset(enabled: boolean): void;
  /** §3 diagnostic: permute transparent mesh draw order (front_to_back / back_to_front) for OIT A/B. */
  setTransparentMeshOrder(mode: 'front_to_back' | 'back_to_front'): number;
  /** §3 diagnostic: toggle visibility of a named scene mesh (e.g. T09 red glass A/B). */
  setMeshVisibility(name: string, visible: boolean): boolean;
  /**
   * §2.3 T15 diagnostic: force the directional sun intensity for a real GPU
   * black field / light-off step. `null` restores the authored sun and any
   * muted emissive surfaces. `muteEmissive` zeroes mesh emission for a true
   * zero-input black room; `preserveHistory` keeps `GIHistory` intact across
   * the step so natural geometric-series decay can be measured on GPU.
   */
  setSunIntensity(
    value: number | null,
    options?: { readonly muteEmissive?: boolean; readonly preserveHistory?: boolean },
  ): void;
  /** Deterministic dynamic-light injection for scripted verification (null clears). */
  setLights(lights: readonly ReplayFrameLight[] | null): void;
  /** Scene-declared static light rig injection (null restores the loaded rig). */
  setSceneLights(lights: readonly LightSpec[] | null): void;
  /**
   * §1.7 A/B switch for FLAG_EMISSIVE_PROXY_COUPLED on every coupled emissive
   * mesh. `true` masks G2 emission in P06_Source (no double billing), `false`
   * restores the naive injection. Only affects the GBuffer G3.a validity bit;
   * the camera-visible emissive colour is untouched. Returns the mesh count.
   */
  setEmissiveProxyCoupled(enabled: boolean): number;
  /** GPU readback of the storage light buffer (first count*8 vec4 slots). */
  readLightBuffer(): Promise<{ count: number; revision: number; floats: number[] }>;
  /** GPU readback of clustered opaque / air light counts. */
  readClusterCounts(): Promise<{
    opaque: number[];
    air: number[];
    opaqueNonZero: number;
    airNonZero: number;
    maxOpaque: number;
    maxAir: number;
  }>;
  /** GPU readback of the 16-slot CSM / local shadow matrix, rect and param tables. */
  readShadowAtlas(): Promise<{
    matrices: number[];
    rects: number[];
    params: number[];
    /** §1.7 M4: per-slot (axisX, axisY, shapeCode, 0) anisotropic PCSS shape. */
    shapes: number[];
    jobCount: number;
    activeLocalLights: number;
    refreshedLocalLights: number;
    /** GPU readback of the 1024^2 local atlas colour (packed NDC depth). */
    localDepth: { mean: [number, number, number, number]; min: [number, number, number, number] };
    /** GPU readback of the CSM atlas colour, for shadow-map content evidence. */
    csmDepth: { mean: [number, number, number, number]; min: [number, number, number, number] };
    /** Live shadow uniform values, so an A/B can prove its INPUT really changed. */
    uniforms: {
      angularRadius: number;
      depthOrigin: number;
      blockerSamples: number;
      filterSamples: number;
      pcssOn: number;
      areaPcssOn: number;
      areaAnisoOverride: [number, number];
      areaAnisoOverrideOn: number;
      cascadeCount: number;
    };
  }>;
  /**
   * Diagnostic-only uniforms for the PCSS invariance harness. Not a config
   * switch: depthOrigin moves the light-view depth origin to prove the
   * directional model is translation-invariant and the finite model is not.
   */
  setShadowDiagnostics(diag: {
    depthOrigin?: number;
    blockerSamples?: number;
    filterSamples?: number;
    angularRadius?: number;
    /** Force the elliptical PCSS kernel scale; null restores the authored slot shape. */
    areaAniso?: readonly [number, number] | null;
  }): void;
  /**
   * Replace the IES profile atlas with parsed LM-63 text (null restores the
   * analytic defaults). `mode` selects unmasked raw-candela or masked
   * sphere-integral power-conserving photometry (M1 §1.6).
   */
  setIesProfiles(
    profiles: readonly string[] | null,
    mode?: 'unmasked' | 'masked',
  ): void;
  /**
   * M1 §1.8: switch a named lighting-lab rig preset (null restores the
   * scene-declared rig). Presets may also apply lighting config overrides
   * such as `maxLights` / `shadowCascades` / `shadowFilter`.
   */
  setLightRigPreset(name: string | null): Promise<void>;
  /**
   * §1.9: replace one dynamic screen tile with raw RGBA8 pixels
   * (SCREEN_SOURCE_SIZE² x 4 bytes). Marks the P04d atlas dirty so the very
   * next frame dispatches exactly one separable-Gaussian GPU update.
   */
  setDynamicScreenFrame(tile: number, frame: ArrayLike<number>, options?: ScreenFrameOptions): void;
  /** §1.9: fill one screen with a single linear RGB colour. */
  setDynamicScreenSolid(tile: number, rgb: ScreenRgb): void;
  /** §1.9: left/right two-colour split (acceptance rig for mirror reflections). */
  setDynamicScreenSplit(tile: number, left: ScreenRgb, right: ScreenRgb): void;
  /** §1.9: bind a live Canvas / HTML5 <video> source to a screen tile (defaults to sRGB decode). */
  bindDynamicScreenSource(
    tile: number,
    source: CanvasImageSource,
    auto?: boolean,
    options?: ScreenFrameOptions,
  ): void;
  /** §1.9: zero-copy GPU RenderTarget / Texture binding into `P04d_AreaLightPrefilter`. */
  bindDynamicScreenRenderTarget(
    tile: number,
    source: RenderTarget | Texture,
    options?: ScreenGpuBindOptions,
  ): void;
  /** §1.9: GPU readback of the LOD0..3 RGBA16F atlas + dispatch counters. */
  readAreaLightPrefilter(): Promise<AreaLightPrefilterStats>;
  /** §5.1: GPU readback of all 6 Min/Max ConservativeHiZ pyramid mip levels. */
  readHiZPyramid(): Promise<HiZPyramidStats>;
  /** §5.3: register custom Box / Sphere local reflection probes (`null` restores scene defaults). */
  setReflectionProbes(probes: readonly ReflectionProbeSpec[] | null): void;
  /** §5.3: GPU readback of the octahedral reflection-probe atlas + bake counters. */
  readReflectionProbes(): Promise<ReflectionProbeReadback>;
  /** §8: GPU readback of Auto Exposure Compute histogram, 3-tier resolution, TAA jitter & P07a 2-MRT. */
  readChapter8Stats(): Promise<Chapter8Stats>;
  /** §8.3: Deterministic dynamic resolution scale override (`null` resumes closed-loop feedback). */
  setDynamicScaleOverride(scale: number | null): boolean;
  /** §10.1: Toggle Cone-Cone Bent-Normal Specular Occlusion & Jimenez Multi-Bounce AO for A/B. */
  setChapter10Shading(opts: { specularOcclusion?: boolean; multiBounceAo?: boolean }): void;
  /** §10.2: Query probed WebGPU device capabilities (`timestamp-query`, `shader-f16`, `subgroups`). */
  getGpuCapabilities(): WebGpuCapabilities;
  /** §10.3: Enable/disable Variable-Rate Ray Tracing (VRRT) for signed A/B. */
  setVrrtEnabled(enabled: boolean): void;
  /** §10.3: Async GPU readback of VRRT 8x8 tile class counts, indirect workgroups & Load Balancer. */
  readVrrtStats(): Promise<VrrtStats>;
  /** §11.2: Snapshot of Bend Studio wave-based Compute 1D scanline SSS dispatch stats. */
  readBendSssStats(): BendSssStats;
  /** §11.3: Async GPU readback of Screen-Space ReSTIR GI reservoir & GI radiance stats. */
  readRestirStats(): Promise<SsRestirStats>;
  /** §12.1: Snapshot of real-time light-space dispersive caustics state. */
  readCausticsStats(): CausticsStats;
  /** §12.1: Diagnostic wave-scale override (`0` = calm flat water for energy conservation check; `null` = live waves). */
  setCausticsWaveScaleOverride(scale: number | null): void;
  /** §12.2: Async GPU readback of all 4 Hillaire 2020 atmosphere Compute LUTs & Dynamic Sky IBL. */
  readAtmosphereStats(): Promise<AtmosphereStats>;
  /** §12.3: Snapshot of Screen-Space Weather wetness / top-down rain-occlusion map state. */
  readWeatherStats(): WeatherStats;
  /** §12.3: One-click Bistro Rainy Night showcase preset (Weather + SSSR + AVBOIT rain + Froxel fog + Blue-Hour TOD). */
  applyRainyNightPreset(): void;
  /** §13.5.2: Apply one of the 5 curated PostProcess presets (`scientific_neutral` / `cinematic_filmic` / `anamorphic_neon` / `clean_hdr_showcase` / `architectural_outline`). */
  applyPostPreset(presetId: PostPresetId): void;
  /** §13.3.2: Parse and bind an external Adobe/Resolve `.cube` 3D LUT (`null` clears). */
  setExternalCubeLut(cubeText: string | null): { readonly title: string; readonly size: number } | null;
  /** §13.3.2: Async GPU readback of baked 32^3 Color 3D LUT + dirty-cache counters. */
  readColorLutStats(): Promise<ColorLutBakeStats>;
  /** §13.5.1: Async GPU readback of Compute RGB Parade / Waveform / Dual-Domain Exposure Histogram. */
  readColorScopesStats(): Promise<ColorScopesGpuStats>;
  /** §14: Async GPU readback of ReSTIR DI, Blocker Hi-Z, SIGMA-lite, TSM, SHaRC, Reversed-Z & capacity ceilings. */
  readChapter14Stats(): Promise<Chapter14Stats>;
  /** §14.5: Async GPU readback of Experimental Pipeline #4 (`visibility_buffer_deferred`) 8 B/sample rg32uint target. */
  readVisibilityBufferStats(): Promise<VisibilityBufferStats | null>;
  /** §14.1: Switch active scene lights to deterministic 1024/4096-light stress rig, 12-point TSM rig, or restore scene defaults. */
  setChapter14LightRig(preset: 'default' | 'stress_1024_lights' | 'stress_4096_lights' | 'tsm_12_points'): number;
  /** §14.5: Run high-sample deterministic Screen Oracle (64–256 spp) decomposing Cycles SMAPE into screen deficit vs denoiser/estimator error. */
  runScreenOracle(options?: {
    readonly samplesPerPixel?: number;
    readonly cyclesReferenceRgba?: Float32Array | null;
    readonly cyclesWidth?: number;
    readonly cyclesHeight?: number;
  }): Promise<ScreenOracleRunResult>;
  /** §10.4: Aggregate real hardware WebGPU timestamps across the 8 canonical logic groups. */
  readLogicGroupTimings(): AggregatedGpuTimingReport;
  /** §10.4: Render `count` timestamp-profiled frames and return the 8-logic-group GPU P50/P95/P99 report. */
  profileGpuLogicGroups(frames?: number): Promise<AggregatedGpuTimingReport>;
  /**
   * Deterministic live-camera injection for scripted GPU verification.
   * §1.9 uses it to place the dynamic screen 100% outside the view frustum
   * while the analytic area emitter keeps lighting the mirror floor.
   */
  setCamera(sample: CameraSample, options?: { readonly preserveHistory?: boolean }): void;
  setAntialiasing(mode: AntialiasingMode): void;
  resetCamera(): void;
  setOrbitEnabled(enabled: boolean): void;
  status(): RuntimeStatus;
  subscribe(listener: (status: RuntimeStatus) => void): () => void;
  dispose(): void;
}

export interface RuntimeOptions {
  canvasHost: HTMLElement;
  sceneIndexUrl?: string;
  environmentIndexUrl?: string;
  capabilityProbeUrl?: string;
  verificationUrl?: string;
  featureMatrix: FeatureMatrix;
  initialConfig: RendererConfig;
}
