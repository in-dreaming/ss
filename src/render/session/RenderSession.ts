import {
  Color,
  DataArrayTexture,
  DataTexture,
  DepthTexture,
  EquirectangularReflectionMapping,
  MeshBasicNodeMaterial,
  Vector2,
  Vector3,
  Vector4,
  type RenderTarget,
  type Texture,
} from 'three/webgpu';
import {
  acos,
  assignMaterialNodes,
  atan,
  clamp,
  dot,
  float,
  makeFullscreenMaterial,
  max,
  mix,
  modelViewProjection,
  normalize,
  positionView,
  reflect,
  screenUV,
  step,
  texture,
  textureLevel,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
  type MatrixRowUniforms,
  type TslInput,
  type TslNode,
  type TslTextureNode,
  type TslUniform,
} from '../../platform/three/tsl.js';
import {
  makeGBufferRenderTarget,
  makeRenderTarget,
  type RenderTargetOptions,
  type ThreePlatformContext,
} from '../../platform/three/createPlatform.js';
import {
  FrameMatrixTracker,
  SHADOW_MAP_SIZE,
  ShadowFrustumController,
  type ShadowFrustumSnapshot,
} from '../../platform/three/frameMatrices.js';
import {
  constantSignalStats,
  readRenderTargetFloat32,
  readRenderTargetStats,
  type LinearHdrReadback,
} from '../../platform/three/readback.js';
import type { FrameSignal, RendererConfig } from '../../contracts/index.js';
import type { SignalStats } from '../../runtime/types.js';
import { ResourcePool } from '../graph/ResourcePool.js';
import { LightDatabase } from '../lighting/lightTypes.js';
import { LightClusterResources } from '../lighting/lightClusters.js';
import {
  ANALYTIC_IES_SCALE,
  IES_PROFILE_COUNT,
  buildIesAtlas,
  buildLtcLutPair,
  parseIesProfile,
  updateIesAtlas,
  type IesMode,
  type IesProfile,
} from '../lighting/lightLuts.js';
import { buildCookieAtlas } from '../lighting/cookieAtlas.js';
import { AreaLightPrefilter } from '../lighting/areaLightPrefilter.js';
import { ShadowAtlasController, buildTsmClipKeepNode } from '../lighting/shadowAtlas.js';
import { RestirDiSystem } from '../lighting/restirDi.js';
import { ShadowBlockerHierarchySystem } from '../lighting/shadowBlockerHierarchy.js';
import { SigmaShadowSystem } from '../lighting/sigmaShadow.js';
import { SharcCacheSystem } from '../transport/sharcCache.js';
import { ConservativeHiZPyramid } from '../reflection/hizPyramid.js';
import { ReflectionProbeController } from '../reflection/reflectionProbes.js';
import {
  ReflectionSourcePyramid,
  createBlueNoise64Texture,
} from '../reflection/stochasticSsr.js';
import { SSR_RAY_PDF_SIGNAL } from '../reflection/ssrRayMarch.js';
import { BEND_SSS_SIGNAL, BendSssSystem } from '../lighting/bendSss.js';
import { SharedVisibilityField } from '../transport/sharedVisibility.js';
import { RESTIR_SPATIAL_SIGNAL, SsRestirSystem } from '../transport/ssRestir.js';
import { VrrtTileSystem } from '../transport/vrrtTileClassifier.js';
import { SourceRadiancePyramid } from '../transport/sourcePyramid.js';
import { XegtaoDepthPyramid } from '../transport/xegtaoDepthPyramid.js';
import { FroxelVolumeState } from '../fog/froxelVolume.js';
import { AvboitState } from '../transparency/avboitState.js';
import { MaterialRecordDatabase } from '../materials/materialRecords.js';
import { DecalDatabase } from '../materials/decals.js';
import { CausticsSystem } from '../materials/causticsNewton.js';
import { WeatherWetnessSystem } from '../materials/weatherWetness.js';
import { HillaireAtmosphereSystem } from '../atmosphere/hillaireAtmosphere.js';
import { octDecode, unpackG1MetaTsl, type G1MetaTsl } from '../materials/octNormal.js';
import { DynamicMotionSystem } from '../geometry/motionContract.js';
import { GpuCullingSystem, buildBatchedGpuCullPositionNode } from '../geometry/gpuCulling.js';
import {
  SPECULAR_HISTORY_SIGNAL,
  SSR_HIT_BUFFER_SIGNAL,
} from '../reflection/specularResolve.js';
import {
  DynamicResolutionController,
  computeResolutionTiers,
  jointBilateralUpsampleTsl,
  type DynamicResolutionStats,
  type ResolutionTiers,
} from '../reconstruction/jointBilateralUpsample.js';
import type {
  CompiledGraph,
  GraphSignal,
  LocalSignal,
  SignalFallbackPolicy,
} from '../graph/types.js';

export const FROXEL_COLS = 8;
export const FROXEL_ROWS = 3;
export const FROXEL_SLICES = FROXEL_COLS * FROXEL_ROWS;
export const FROXEL_TILE_W = 80;
export const FROXEL_TILE_H = 45;
export const FROXEL_ATLAS_W = FROXEL_TILE_W * FROXEL_COLS;
export const FROXEL_ATLAS_H = FROXEL_TILE_H * FROXEL_ROWS;

/** §8.3: Render-tier (internal shading resolution) HDR signals. */
const RENDER_HDR_SIGNALS: readonly FrameSignal[] = [
  'DirectDiffuseIrradiance',
  'DirectSpecularRadiance',
  'SourceRadiance',
  'IndirectDiffuseIrradiance',
  'IndirectSpecularRadiance',
  'ReflectionSourceHDR',
  'ClearOpaqueHDR',
  'OpaqueFogHDR',
  'FogPrefix',
  'FoggedHDR',
  'GIHistory',
];

/** §8.3: Display-tier (TAAU output + temporal display history) HDR signals. */
const DISPLAY_HDR_SIGNALS: readonly FrameSignal[] = [
  'FinalHDR',
  'TemporalHistory',
];

/** §8.3: Signal-tier (`transport.scale`) HDR signals. */
const SIGNAL_HDR_SIGNALS: readonly FrameSignal[] = [
  'DirectionalRadiance',
];

/** §8.3: Half-resolution (`1/2 × 1/2` of renderSize) signals aligned 1:1 with `P04f`. */
const HALF_HDR_SIGNALS: readonly FrameSignal[] = [
  'AOFilteredDepth',
];

const QUARTER_HDR_SIGNALS: readonly FrameSignal[] = [
  'ConservativeHiZ',
];

const FIXED_LAYOUT_SIGNALS = new Set<GraphSignal>([
  'GBufferDepth',
  'ShadowDepth',
  'VelocityBuffer',
  'FroxelGrid',
  'TransparentAccum',
]);

export interface SharedFrameUniforms {
  /** Render-tier resolution (`renderSize`). */
  readonly resolution: TslUniform<Vector2>;
  /** §8.3 Display-tier resolution (`displaySize`, TAAU & Post output). */
  readonly displayResolution: TslUniform<Vector2>;
  /** §8.3 Signal-tier resolution (`signalSize`, `transport.scale` / `reflection.scale`). */
  /** §8.3 Transport signal-tier grid size (`P07a_Transport`). */
  readonly signalResolution: TslUniform<Vector2>;
  /** §8.3 Reflection signal-tier grid size (`P08_SSR`, independent of `transport.scale`). */
  readonly reflectionSignalResolution: TslUniform<Vector2>;
  /** §8.3 Active internal-to-display ratio (`renderSize.x / displaySize.x`). */
  readonly renderScale: TslUniform<number>;
  readonly frame: TslUniform<number>;
  /** §8.1 Current-frame Halton sub-pixel jitter in UV units (`[-0.5/W, +0.5/W]`). */
  readonly jitter: TslUniform<Vector2>;
  readonly exposure: TslUniform<number>;
  readonly strictMiss: TslUniform<number>;
  readonly depthScale: TslUniform<number>;
  readonly camNear: TslUniform<number>;
  readonly camFar: TslUniform<number>;
  readonly camTanHalfFov: TslUniform<number>;
  readonly camAspect: TslUniform<number>;
  readonly camWorldPos: TslUniform<Vector3>;
  readonly cameraMotionUV: TslUniform<Vector2>;
  readonly lightRows: MatrixRowUniforms;
  readonly prevRows: MatrixRowUniforms;
  /** §7.1 / §7.2: previous-frame world-to-clip matrix rows (`P_{t-1} * V_{t-1}`). */
  readonly prevWorldToClipRows: MatrixRowUniforms;
  /** §7.2: current-frame world-to-clip matrix rows (`P_t * V_t`). */
  readonly currWorldToClipRows: MatrixRowUniforms;
  readonly camWorldRow0: TslUniform<Vector4>;
  readonly camWorldRow1: TslUniform<Vector4>;
  readonly camWorldRow2: TslUniform<Vector4>;
  /** §2.6 Guard-band viewport inset scale (`[1, 1]` when guardBandPixels === 0). */
  readonly guardScale: TslUniform<Vector2>;
  /** §14.5 WebGPU Reversed-Z [1, 0] depth-buffer mode flag (`1` when coordinates.depth === 'reversed'). */
  readonly reversedZ: TslUniform<number>;
}

export interface SharedEnvironmentState {
  readonly textureRef: { value: unknown };
  readonly envTexNode: TslTextureNode;
  readonly envReflTexNode: TslTextureNode;
  readonly envMissTexNode: TslTextureNode;
  readonly envIntensity: TslUniform<number>;
  readonly envRotation: TslUniform<number>;
  readonly envRotationMask: TslUniform<number>;
  readonly envBackgroundOn: TslUniform<number>;
  readonly envDiffuseOn: TslUniform<number>;
  readonly envSpecularOn: TslUniform<number>;
  readonly giMissFallbackOn: TslUniform<number>;
  equirectUV(direction: TslNode): TslNode;
  /** §11.3: Create a live rebindable equirectangular environment texture lookup along `worldDir`. */
  sampleEnvDirection(worldDir: TslNode): TslTextureNode;
  viewToWorldDir(viewDir: TslNode): TslNode;
  worldToViewDir(worldDir: TslNode): TslNode;
  viewToWorldPos(viewPos: TslNode): TslNode;
}

export interface SharedTransparencyContext {
  readonly sceneDepthTexNode: TslTextureNode;
  readonly lightDirectionView: TslUniform<Vector3>;
  readonly lightColor: TslUniform<Color>;
  readonly lightIntensity: TslUniform<number>;
  readonly ambientColor: TslUniform<Color>;
  readonly fogDensity: TslUniform<number>;
  readonly fogColor: TslUniform<Color>;
}

/**
 * Instance-scoped GPU render session backed by `ThreePlatformContext` and a
 * real `ResourcePool<RenderTarget>`.
 *
 * Replaces the old 1,875-line global-mutable `ThreeBundle` closure:
 * - Zero module-level mutable uniforms (`depthScale` & `transparency` live here);
 * - Real `ResourcePool<RenderTarget>` manages all semantic & pipeline-local RTs;
 * - Rebindable `TextureNode` registry enables true conditional pass skipping
 *   and zero-copy passthrough aliasing without stale VRAM or shader rebuilds.
 */
export class RenderSession {
  readonly platform: ThreePlatformContext;
  readonly pool = new ResourcePool<RenderTarget>();
  readonly gbuffer: RenderTarget;
  /** Persistent 1x hardware DepthTexture attached to `gbuffer` when MSAA is off. */
  private readonly gbufferDepthTexture: DepthTexture | null;
  readonly sceneDepth: RenderTarget;
  readonly froxelInject: RenderTarget;
  /** §9.2: full-res RGBA16F right-hand comparison buffer for GPU Split-Screen Wipe. */
  readonly splitCompareTarget: RenderTarget;
  /** §9.2: GPU Split-Screen Wipe uniforms consumed by P17_Present. */
  readonly splitState: {
    readonly enabled: TslUniform<number>;
    readonly splitPos: TslUniform<number>;
    readonly dividerWidth: TslUniform<number>;
  };
  /** §9.2: first-class deterministic capture flag (freezes stochastic frame seeds). */
  deterministicCapture = false;
  /** §14.5 Screen Oracle per-batch low-discrepancy R2 / golden-ratio phase offsets (strictly 0 in normal rendering). */
  oracleRotationOffset = 0;
  oracleRadialOffset = 0;
  readonly shadowFrustum = new ShadowFrustumController();
  readonly matrixTracker: FrameMatrixTracker;
  /** §14.3 Shared TSM packed-square 45° diagonal clip uniform (0 = off, 1..4 = triangle quadrant). */
  readonly tsmClipCode: TslUniform<number> = uniform(0);
  readonly defaultShadowMaterial: MeshBasicNodeMaterial;
  readonly defaultDepthMaterial: MeshBasicNodeMaterial;
  /** Depth material with `.b = 0` so `noShadowCast` roofs/lamps never cast screen contact shadows. */
  readonly noCasterDepthMaterial: MeshBasicNodeMaterial;
  /** M1 §1.1: CPU-side scene/replay light database and its GPU storage buffer. */
  readonly lights = new LightDatabase();
  /** M1 §1.2: clustered light list tables, built once the depth target exists. */
  readonly clusters: LightClusterResources;
  /**
   * M1 §1.6: three r187 fitted Heitz 2016 LTC matrices (ltc_1/ltc_2) and the
   * 256x128x8 RGBA16F `texture_2d_array` polar/azimuth IES atlas. `iesProfiles` holds parsed
   * LM-63 photometric webs so v6.y can carry the raw-candela scale.
   */
  readonly ltcMat: DataTexture;
  readonly ltcAmp: DataTexture;
  readonly iesAtlas: DataArrayTexture = buildIesAtlas();
  /** §1.7 CPU Gaussian-pyramid cookie atlas for projector / textured quad. */
  readonly cookieAtlas: DataTexture = buildCookieAtlas();
  /**
   * §1.9: owner of the on-demand `P04d` GPU RGBA16F LOD0..3 prefilter chain
   * and of the dynamic Canvas / <video> screen source. Both the direct-light
   * loop and P11a Froxel bind its atlas texture.
   */
  readonly areaLightPrefilter: AreaLightPrefilter;
  readonly iesProfiles: (IesProfile | null)[] = new Array(8).fill(null);
  /** M1 §1.4: light id -> shadow atlas slot, maintained by the shadow feature. */
  readonly shadowSlots = new Map<string, number>();
  /** M1 §1.4/§1.5: CSM + spot/point shadow atlas, GPU matrices and PCSS uniforms. */
  readonly shadowAtlas: ShadowAtlasController;
  /** §14.1: Tile-Level Stochastic Direct Lighting / Spatiotemporal ReSTIR DI (1024-4096 lights). */
  readonly restirDi: RestirDiSystem;
  /** §14.2: Light-Space Min/Max Blocker Hierarchy (`P01b_ShadowBlockerHiZ`) for PCSS Early-Out. */
  readonly shadowBlockerHiZ: ShadowBlockerHierarchySystem;
  /** §14.2: SIGMA-lite Penumbra-Width-Guided Spatiotemporal Shadow Denoiser (`P05s_SigmaShadow`). */
  readonly sigmaShadow: SigmaShadowSystem;
  /** §14.4: Arm D World-Space Hash Radiance Cache (`SHaRC` · `P07m_SharcUpdate`). */
  readonly sharc: SharcCacheSystem;
  /** §5.1: 6-level conservative Min/Max Hi-Z depth pyramid (`1/2 .. 1/64`). */
  readonly hizPyramid: ConservativeHiZPyramid;
  /** §2.4: 5-level depth-similarity weighted depth pyramid for XeGTAO. */
  readonly xegtaoPyramid: XegtaoDepthPyramid;
  /** §5.1 P06: 4-level Tent-filtered SourceRadiance pyramid for cone-traced GI. */
  readonly sourcePyramid: SourceRadiancePyramid;
  /** §11.1: Tileable 64×64 Blue-Noise DataTexture shared by SSSR & SS-ReSTIR. */
  readonly blueNoise64: DataTexture;
  /** §11.1: 5-level Separable Gaussian ReflectionSourceHDR cone-filtering pyramid. */
  readonly reflectionPyramid: ReflectionSourcePyramid;
  /** §11.2: Bend Studio Wave-Based Screen-Space Shadows (`P04m_BendSSS`) compute engine. */
  readonly bendSss: BendSssSystem;
  /** §11.3: Screen-Space ReSTIR GI (`P07j`–`P07l`) compute reservoir resampling engine. */
  readonly ssRestir: SsRestirSystem;
  /** §5.3: Box/Sphere Parallax-Corrected Reflection Probes + Planar Reflection controller. */
  readonly reflectionProbes: ReflectionProbeController;
  /** §2.1: one shared `u32` visibility bitmask + AO / bent / SH field storage. */
  readonly sharedVisibility: SharedVisibilityField;
  /** §10.3: Screen-space 8x8 tile classifier + Temporal Gradients + constant-budget VRRT. */
  readonly vrrt: VrrtTileSystem;
  /** §4: real 3D StorageTexture Froxel volume (CSM/local shadow + local fog volumes + temporal + RGB/tau_s). */
  readonly froxelVolume: FroxelVolumeState;
  /** §3: AVBOIT adaptive voxel OIT + deterministic Compute GPU particles. */
  readonly avboit: AvboitState;
  /** §6.4 / §6.5: GPU MaterialRecord storage table (clearcoat/sheen/anisotropy/iridescence/skin/hair). */
  readonly materials = new MaterialRecordDatabase();
  /** §6.5: GPU OBB depth-projected decal storage database (`P03_Decal`). */
  readonly decals = new DecalDatabase();
  /** §12.1: Real-time light-space Newton-projected dispersive caustics (`P14g_Caustics`). */
  readonly caustics: CausticsSystem;
  /** §12.2: Hillaire (EGSR 2020) 4-LUT Compute physical atmosphere & dynamic Sky IBL (`P00d_Atmosphere`). */
  readonly atmosphere: HillaireAtmosphereSystem;
  /** §12.3: Screen-space weather wetness, puddles, rain-occlusion & raindrop ripples (`P03b_Wetness`). */
  readonly weather: WeatherWetnessSystem;
  /** §7.1: Per-object dynamic motion contract (Skinned / Morph / Instanced / Batched + Reactive reset). */
  readonly dynamicMotion = new DynamicMotionSystem();
  /** §7.2: GPU compute frustum + prev-frame Hi-Z occlusion culling + 3-tier LOD indirect draw. */
  readonly gpuCulling: GpuCullingSystem;
  /** §8.3: Closed-loop dynamic resolution controller & 3-tier sizing state. */
  readonly dynamicResolution = new DynamicResolutionController(60);
  resolutionTiers: ResolutionTiers;
  /** §8.4: Monotonically incremented on lighting revisions so REBLUR-lite decouples geometric AO from lighting resets. */
  lightingRevision = 0;

  readonly frameUniforms: SharedFrameUniforms;
  readonly envState: SharedEnvironmentState;
  readonly transparencyContext: SharedTransparencyContext;
  /** Aggregated uniform dictionary exposed for diagnostics / legacy handle view. */
  readonly allUniforms: Record<string, TslUniform<any>> = {};

  /** Keyed by `signal` or `signal#attachmentIndex` for multi-attachment RTs. */
  private readonly boundSignalNodes = new Map<string, TslTextureNode[]>();
  /** Default attachment index for signals that share a multi-attachment MRT target. */
  private readonly defaultSignalAttachment = new Map<GraphSignal, number>([
    ['DirectSpecularRadiance', 1],
    ['SourceRadiance', 2],
    ['FogPrefix', 1],
    ['fog:TransmittanceTauS' as LocalSignal, 2],
    [SSR_RAY_PDF_SIGNAL, 1],
  ]);
  /** Active HUD/API debug signal name (used to gate diagnostic-only 2D atlas mirrors). */
  activeDebugSignal = 'FinalHDR';
  /** Active pipeline P17_Present capabilities (keeps `snapshotFinalToSplitCompare` in lockstep). */
  private activePresentUsesPost = false;
  private readonly splitUsesPostUniform = uniform(0);
  private readonly splitUsesRefractionUniform = uniform(0);
  /** Optional hook registered by P11a_Froxel to refresh 2D diagnostic slices on readback. */
  froxelDiagnosticRefresh: (() => void) | null = null;
  /** Optional hook registered by P04l_TileClassify to refresh VRRT visualization on readback. */
  vrrtDiagnosticRefresh: (() => void) | null = null;
  /** Optional hook registered by P04m_BendSSS to blit StorageTexture on diagnostic readback. */
  bendSssDiagnosticRefresh: (() => void) | null = null;
  /** Optional hook registered by P07l_ReSTIR_Spatial to blit StorageTexture on diagnostic readback. */
  restirDiagnosticRefresh: (() => void) | null = null;
  /** Frame counter stamped when shared L0 depth pass already built Hi-Z mip 0. */
  hizL0BuiltFrame = -1;
  private readonly boundEnvNodes: TslTextureNode[] = [];
  private readonly activeFallbackPolicies = new Map<GraphSignal, SignalFallbackPolicy>();
  private readonly perSignalFallbacks = new Map<string, RenderTarget>();
  private readonly localResizerSpecs = new Map<LocalSignal, 'render' | 'half' | 'quarter' | 'signal' | 'refl_signal' | 'display'>();
  private readonly resampleTexNode: TslTextureNode;
  private readonly resampleMaterial: MeshBasicNodeMaterial;
  private appliedDpr = 1;
  private readonly resetListeners: Array<() => void> = [];
  private readonly resizeListeners: Array<(width: number, height: number) => void> = [];
  private readonly disposeListeners: Array<() => void> = [];
  private readonly fxaaListeners: Array<(enabled: boolean) => void> = [];
  private readonly frustumListeners: Array<(snap: ShadowFrustumSnapshot) => void> = [];
  private readonly ownedMaterials: MeshBasicNodeMaterial[] = [];
  private fxaaEnabledState = false;
  private guardScaleState: [number, number] = [1, 1];
  private hostWidth: number;
  private hostHeight: number;
  private lastResolutionConfig: Pick<RendererConfig, 'resolution' | 'transport' | 'reflection'>;
  /** Diagnostic gate used by T15 step-decay harness to observe natural GI decay without forced reset. */
  suppressNextLightingReset = false;

  constructor(platform: ThreePlatformContext, initialConfig: RendererConfig) {
    this.platform = platform;
    this.hostWidth = platform.width;
    this.hostHeight = platform.height;
    this.lastResolutionConfig = {
      resolution: initialConfig.resolution,
      transport: initialConfig.transport,
      reflection: initialConfig.reflection,
    };
    this.resolutionTiers = computeResolutionTiers(
      this.hostWidth,
      this.hostHeight,
      initialConfig,
      this.dynamicResolution.currentScale,
    );
    const [physDispW, physDispH] = this.resolutionTiers.physicalDisplaySize;
    const [renderW, renderH] = this.resolutionTiers.renderSize;
    const [sigW, sigH] = this.resolutionTiers.signalSize;

    this.gbuffer = makeGBufferRenderTarget(renderW, renderH, true);
    this.gbufferDepthTexture = this.gbuffer.depthTexture;
    this.sceneDepth = makeRenderTarget(renderW, renderH, {
      hdr: true,
      depth: true,
      nearest: true,
    });
    this.froxelInject = makeRenderTarget(FROXEL_ATLAS_W, FROXEL_ATLAS_H, { hdr: true });
    this.splitCompareTarget = makeRenderTarget(physDispW, physDispH, { hdr: true });
    this.splitState = {
      enabled: uniform(0),
      splitPos: uniform(0.5),
      dividerWidth: uniform(0.002),
    };

    // §10.2 Fused 3-MRT direct-lighting + source-radiance RenderTarget (24 B/sample <= 32 B):
    //   #0 `output`         -> DirectDiffuseIrradiance
    //   #1 `directSpecular` -> DirectSpecularRadiance
    //   #2 `sourceRadiance` -> SourceRadiance
    const directLightingTarget = makeRenderTarget(renderW, renderH, { hdr: true, count: 3 });
    if (directLightingTarget.textures[0]) directLightingTarget.textures[0].name = 'output';
    if (directLightingTarget.textures[1]) directLightingTarget.textures[1].name = 'directSpecular';
    if (directLightingTarget.textures[2]) directLightingTarget.textures[2].name = 'sourceRadiance';

    // §10.2 Fused 3-MRT fog-medium + compose RenderTarget (24 B/sample <= 32 B):
    //   #0 `output`       -> OpaqueFogHDR
    //   #1 `fogPrefix`    -> FogPrefix
    //   #2 `fogTransTauS` -> fog:TransmittanceTauS
    const fogComposeTarget = makeRenderTarget(renderW, renderH, { hdr: true, count: 3 });
    if (fogComposeTarget.textures[0]) fogComposeTarget.textures[0].name = 'output';
    if (fogComposeTarget.textures[1]) fogComposeTarget.textures[1].name = 'fogPrefix';
    if (fogComposeTarget.textures[2]) fogComposeTarget.textures[2].name = 'fogTransTauS';

    for (const signal of RENDER_HDR_SIGNALS) {
      if (
        signal === 'DirectDiffuseIrradiance'
        || signal === 'DirectSpecularRadiance'
        || signal === 'SourceRadiance'
      ) {
        this.pool.registerSingle(signal, directLightingTarget);
      } else if (signal === 'OpaqueFogHDR' || signal === 'FogPrefix') {
        this.pool.registerSingle(signal, fogComposeTarget);
      } else {
        this.pool.registerSingle(signal, makeRenderTarget(renderW, renderH, { hdr: true }));
      }
    }
    this.pool.registerSingle('fog:TransmittanceTauS' as LocalSignal, fogComposeTarget);
    for (const signal of DISPLAY_HDR_SIGNALS) {
      this.pool.registerSingle(signal, makeRenderTarget(physDispW, physDispH, { hdr: true }));
    }
    for (const signal of SIGNAL_HDR_SIGNALS) {
      // §8.4: `DirectionalRadiance` is a 2-attachment RGBA16F MRT so `P07a_Transport`
      // writes both diffuse irradiance (`#0: output`) and signed L1 anisotropy
      // (`#1: directionalSh`) in a single 16-bin pass.
      const rt = signal === 'DirectionalRadiance'
        ? makeRenderTarget(sigW, sigH, { hdr: true, count: 2 })
        : makeRenderTarget(sigW, sigH, { hdr: true });
      if (signal === 'DirectionalRadiance') {
        if (rt.textures[0]) rt.textures[0].name = 'output';
        if (rt.textures[1]) rt.textures[1].name = 'directionalSh';
      }
      this.pool.registerSingle(signal, rt);
    }
    for (const signal of HALF_HDR_SIGNALS) {
      this.pool.registerSingle(
        signal,
        makeRenderTarget(Math.max(2, Math.ceil(renderW / 2)), Math.max(2, Math.ceil(renderH / 2)), { hdr: true }),
      );
    }
    for (const signal of QUARTER_HDR_SIGNALS) {
      this.pool.registerSingle(
        signal,
        makeRenderTarget(Math.max(2, Math.ceil(renderW / 4)), Math.max(2, Math.ceil(renderH / 4)), { hdr: true }),
      );
    }

    // `depth: true` already gives the atlas a depth renderbuffer for z-testing.
    // Attaching a full DepthTexture here wasted ~16 MiB of VRAM: no shader ever
    // sampled it (shadow depth is stored in the COLOR attachment instead).
    // Single-channel 32-bit float (`r32float`) + `NearestFilter`: delivers a
    // 4096² CSM atlas (2048² per cascade = 4× texel density) in the exact same
    // 64 MiB VRAM footprint as legacy 2048² RGBA32F while keeping zero fp16 acne.
    const shadowTarget = makeRenderTarget(SHADOW_MAP_SIZE, SHADOW_MAP_SIZE, {
      hdr: true,
      float32: true,
      redOnly: true,
      nearest: true,
      depth: true,
    });
    this.pool.registerSingle('ShadowDepth', shadowTarget);
    this.pool.registerSingle('VelocityBuffer', makeRenderTarget(renderW, renderH, { hdr: true }));
    this.pool.registerSingle('FroxelGrid', makeRenderTarget(FROXEL_ATLAS_W, FROXEL_ATLAS_H, { hdr: true }));
    this.pool.registerSingle('TransparentAccum', makeRenderTarget(renderW, renderH, { hdr: true, depth: true }));
    this.pool.registerSingle('GBufferDepth', this.gbuffer);

    this.matrixTracker = new FrameMatrixTracker(platform.camera);

    const lightRows: MatrixRowUniforms = {
      row0: uniform(new Vector4(1, 0, 0, 0)),
      row1: uniform(new Vector4(0, 1, 0, 0)),
      row2: uniform(new Vector4(0, 0, 1, 0)),
      row3: uniform(new Vector4(0, 0, 0, 1)),
    };
    const prevRows: MatrixRowUniforms = {
      row0: uniform(new Vector4(1, 0, 0, 0)),
      row1: uniform(new Vector4(0, 1, 0, 0)),
      row2: uniform(new Vector4(0, 0, 1, 0)),
      row3: uniform(new Vector4(0, 0, 0, 1)),
    };
    const prevWorldToClipRows: MatrixRowUniforms = {
      row0: uniform(new Vector4(1, 0, 0, 0)),
      row1: uniform(new Vector4(0, 1, 0, 0)),
      row2: uniform(new Vector4(0, 0, 1, 0)),
      row3: uniform(new Vector4(0, 0, 0, 1)),
    };
    const currWorldToClipRows: MatrixRowUniforms = {
      row0: uniform(new Vector4(1, 0, 0, 0)),
      row1: uniform(new Vector4(0, 1, 0, 0)),
      row2: uniform(new Vector4(0, 0, 1, 0)),
      row3: uniform(new Vector4(0, 0, 0, 1)),
    };

    const [reflSigW, reflSigH] = this.resolutionTiers.reflectionSignalSize;
    this.frameUniforms = {
      resolution: uniform(new Vector2(renderW, renderH)),
      displayResolution: uniform(new Vector2(physDispW, physDispH)),
      signalResolution: uniform(new Vector2(sigW, sigH)),
      reflectionSignalResolution: uniform(new Vector2(reflSigW, reflSigH)),
      renderScale: uniform(this.resolutionTiers.renderScale),
      frame: uniform(0),
      jitter: uniform(new Vector2(0, 0)),
      exposure: uniform(1),
      strictMiss: uniform(initialConfig.inputMode === 'strict_screen' ? 1 : 0),
      depthScale: uniform(100),
      camNear: uniform(0.05),
      camFar: uniform(1000),
      camTanHalfFov: uniform(Math.tan((60 * Math.PI) / 360)),
      camAspect: uniform(renderW / renderH),
      camWorldPos: uniform(new Vector3(0, 1.6, 4)),
      cameraMotionUV: uniform(new Vector2(0, 0)),
      lightRows,
      prevRows,
      prevWorldToClipRows,
      currWorldToClipRows,
      camWorldRow0: uniform(new Vector4(1, 0, 0, 0)),
      camWorldRow1: uniform(new Vector4(0, 1, 0, 0)),
      camWorldRow2: uniform(new Vector4(0, 0, 1, 0)),
      guardScale: uniform(new Vector2(1, 1)),
      reversedZ: uniform(initialConfig.coordinates.depth === 'reversed' ? 1 : 0),
    };

    this.registerUniforms({
      resolution: this.frameUniforms.resolution,
      displayResolution: this.frameUniforms.displayResolution,
      signalResolution: this.frameUniforms.signalResolution,
      reflectionSignalResolution: this.frameUniforms.reflectionSignalResolution,
      renderScale: this.frameUniforms.renderScale,
      frame: this.frameUniforms.frame,
      jitter: this.frameUniforms.jitter,
      exposure: this.frameUniforms.exposure,
      strictMiss: this.frameUniforms.strictMiss,
      depthScale: this.frameUniforms.depthScale,
      camNear: this.frameUniforms.camNear,
      camFar: this.frameUniforms.camFar,
      camTanHalfFov: this.frameUniforms.camTanHalfFov,
      camAspect: this.frameUniforms.camAspect,
      camWorldPos: this.frameUniforms.camWorldPos,
      cameraMotionUV: this.frameUniforms.cameraMotionUV,
      lightRow0: lightRows.row0,
      lightRow1: lightRows.row1,
      lightRow2: lightRows.row2,
      lightRow3: lightRows.row3,
      prevRow0: prevRows.row0,
      prevRow1: prevRows.row1,
      prevRow2: prevRows.row2,
      prevRow3: prevRows.row3,
      camWorldRow0: this.frameUniforms.camWorldRow0,
      camWorldRow1: this.frameUniforms.camWorldRow1,
      camWorldRow2: this.frameUniforms.camWorldRow2,
      guardScale: this.frameUniforms.guardScale,
      reversedZ: this.frameUniforms.reversedZ,
      splitEnabled: this.splitState.enabled,
      splitPos: this.splitState.splitPos,
    });

    this.defaultShadowMaterial = new MeshBasicNodeMaterial();
    this.defaultShadowMaterial.side = 2; // DoubleSide
    this.defaultShadowMaterial.alphaTest = 0.5;
    const defaultShadowZ = clamp(modelViewProjection.z.div(modelViewProjection.w), 0, 1);
    assignMaterialNodes(this.defaultShadowMaterial, {
      colorNode: vec4(defaultShadowZ, defaultShadowZ, defaultShadowZ, 1),
      opacityNode: buildTsmClipKeepNode(this.tsmClipCode),
    });

    this.defaultDepthMaterial = new MeshBasicNodeMaterial();
    assignMaterialNodes(this.defaultDepthMaterial, {
      positionNode: buildBatchedGpuCullPositionNode(this),
      colorNode: vec4(
        clamp(positionView.z.mul(-1).div(this.frameUniforms.depthScale), 0, 1),
        positionView.z.mul(-1),
        1,
        1,
      ),
    });

    this.noCasterDepthMaterial = new MeshBasicNodeMaterial();
    assignMaterialNodes(this.noCasterDepthMaterial, {
      positionNode: buildBatchedGpuCullPositionNode(this),
      colorNode: vec4(
        clamp(positionView.z.mul(-1).div(this.frameUniforms.depthScale), 0, 1),
        positionView.z.mul(-1),
        0,
        1,
      ),
    });

    const envIntensity = uniform(1);
    const envRotation = uniform(0);
    const envRotationMask = uniform(1);
    const envBackgroundOn = uniform(0);
    const envDiffuseOn = uniform(0);
    const envSpecularOn = uniform(0);
    const giMissFallbackOn = uniform(0);

    const equirectUV = (direction: TslNode): TslNode =>
      vec2(
        atan(direction.z, direction.x).div(6.2831853).add(0.5).add(envRotation.mul(envRotationMask)),
        float(1).sub(acos(clamp(direction.y, -1, 1)).div(3.14159265)),
      );

    const viewToWorldDir = (v: TslNode): TslNode =>
      normalize(
        vec3(
          dot(vec4(v, 0), this.frameUniforms.camWorldRow0),
          dot(vec4(v, 0), this.frameUniforms.camWorldRow1),
          dot(vec4(v, 0), this.frameUniforms.camWorldRow2),
        ),
      );

    // Transpose of orthonormal upper-3x3 `camera.matrixWorld` (world -> view).
    // Rows of camWorldRows are world X/Y/Z basis expressed in view space, so
    // world -> view multiplies by COLUMNS (`r0.c * w.x + r1.c * w.y + r2.c * w.z`).
    const worldToViewDir = (w: TslNode): TslNode => {
      const r0 = this.frameUniforms.camWorldRow0;
      const r1 = this.frameUniforms.camWorldRow1;
      const r2 = this.frameUniforms.camWorldRow2;
      return normalize(
        vec3(
          w.x.mul(r0.x).add(w.y.mul(r1.x)).add(w.z.mul(r2.x)),
          w.x.mul(r0.y).add(w.y.mul(r1.y)).add(w.z.mul(r2.y)),
          w.x.mul(r0.z).add(w.y.mul(r1.z)).add(w.z.mul(r2.z)),
        ),
      );
    };

    const viewToWorldPos = (v: TslNode): TslNode =>
      vec3(
        dot(vec4(v, 1), this.frameUniforms.camWorldRow0),
        dot(vec4(v, 1), this.frameUniforms.camWorldRow1),
        dot(vec4(v, 1), this.frameUniforms.camWorldRow2),
      );

    const viewRayDir = normalize(
      vec3(
        uv().x.mul(2).sub(1).mul(this.frameUniforms.camTanHalfFov).mul(this.frameUniforms.camAspect),
        float(1).sub(uv().y.mul(2)).mul(this.frameUniforms.camTanHalfFov),
        float(-1),
      ),
    );
    const g1Tex = this.gbuffer.textures[1]!;
    const decodedViewNormal = octDecode(texture(g1Tex, uv()).rg);
    const envSurfaceDir = viewToWorldDir(decodedViewNormal);
    const envReflDir = viewToWorldDir(reflect(viewRayDir, decodedViewNormal));
    const envMissDir = viewToWorldDir(viewRayDir);

    const envTexNode = texture(platform.blackPlaceholderTex, equirectUV(envSurfaceDir));
    const envReflTexNode = texture(platform.blackPlaceholderTex, equirectUV(envReflDir));
    const envMissTexNode = texture(platform.blackPlaceholderTex, equirectUV(envMissDir));
    // Prevent Three.js r187 TextureNode UUID-merging at WGSL compile time so
    // `envTexNode` (skyIblDiffuseTex) and `envReflTexNode` (skyIblSpecularTex)
    // keep independent GPU bindings when Dynamic Sky IBL activates later (§12.2).
    (envTexNode as unknown as { mergeable: boolean }).mergeable = false;
    (envReflTexNode as unknown as { mergeable: boolean }).mergeable = false;
    (envMissTexNode as unknown as { mergeable: boolean }).mergeable = false;
    this.boundEnvNodes.push(envTexNode, envReflTexNode, envMissTexNode);

    const textureRef = { value: platform.blackPlaceholderTex as unknown };
    const sampleEnvDirection = (worldDir: TslNode): TslTextureNode => {
      const node = textureLevel(textureRef.value, equirectUV(worldDir), 0);
      this.boundEnvNodes.push(node);
      return node;
    };

    this.envState = {
      textureRef,
      envTexNode,
      envReflTexNode,
      envMissTexNode,
      envIntensity,
      envRotation,
      envRotationMask,
      envBackgroundOn,
      envDiffuseOn,
      envSpecularOn,
      giMissFallbackOn,
      equirectUV,
      sampleEnvDirection,
      viewToWorldDir,
      worldToViewDir,
      viewToWorldPos,
    };

    this.registerUniforms({
      envIntensity,
      envRotation,
      envRotationMask,
      envBackgroundOn,
      envDiffuseOn,
      envSpecularOn,
      giMissFallbackOn,
    });

    const sceneDepthTexNode = texture(this.sceneDepth.textures[0]!, screenUV);
    this.transparencyContext = {
      sceneDepthTexNode,
      lightDirectionView: uniform(new Vector3(0.4, 0.8, 0.3).normalize()),
      lightColor: uniform(new Color(1, 0.96, 0.9)),
      lightIntensity: uniform(2.0),
      ambientColor: uniform(new Color(0.16, 0.17, 0.19)),
      fogDensity: uniform(0.035),
      fogColor: uniform(new Color(0.45, 0.55, 0.68)),
    };

    const ltc = buildLtcLutPair();
    this.ltcMat = ltc.mat;
    this.ltcAmp = ltc.amp;
    // Default analytic IES fallbacks are [0,1] gains restored with a 2x
    // scale. Without this, every profile-less spot silently loses half its
    // photometric gain until setIesProfiles() is called.
    this.lights.setIesScales(new Array(IES_PROFILE_COUNT).fill(ANALYTIC_IES_SCALE));
    this.clusters = new LightClusterResources(this, this.lights);
    this.shadowAtlas = new ShadowAtlasController(this);
    this.shadowBlockerHiZ = new ShadowBlockerHierarchySystem(this);
    this.areaLightPrefilter = new AreaLightPrefilter(platform);
    this.hizPyramid = new ConservativeHiZPyramid(renderW, renderH, this.sceneDepth);
    this.xegtaoPyramid = new XegtaoDepthPyramid(
      renderW,
      renderH,
      this.sceneDepth,
      this.hizPyramid.sharedXeGtaoL0Texture(),
    );
    this.sourcePyramid = new SourceRadiancePyramid(
      renderW,
      renderH,
      this.pool.current('SourceRadiance'),
      this.sceneDepth.textures[0]!,
      this.defaultSignalAttachment.get('SourceRadiance') ?? 0,
    );
    this.blueNoise64 = createBlueNoise64Texture();
    this.reflectionPyramid = new ReflectionSourcePyramid(
      renderW,
      renderH,
      this.pool.current('ReflectionSourceHDR'),
    );
    this.bendSss = new BendSssSystem(this);
    this.restirDi = new RestirDiSystem(this, this.lights);
    this.sigmaShadow = new SigmaShadowSystem(this);
    this.sharc = new SharcCacheSystem(this);
    this.reflectionProbes = new ReflectionProbeController(this);
    this.ssRestir = new SsRestirSystem(this);
    // Pre-allocate post:ImportanceFeedback before SharedVisibilityField so P04f
    // can consume the previous frame's motion/DOF importance feedback (§8.2).
    this.ensureLocalSignalTarget('post:ImportanceFeedback', 'quarter', { hdr: true });
    this.vrrt = new VrrtTileSystem(this);
    this.sharedVisibility = new SharedVisibilityField(this);
    this.froxelVolume = new FroxelVolumeState(this, initialConfig);
    this.weather = new WeatherWetnessSystem(this);
    this.avboit = new AvboitState(this);
    this.caustics = new CausticsSystem(this);
    this.atmosphere = new HillaireAtmosphereSystem(this);
    this.gpuCulling = new GpuCullingSystem(this);
    this.gpuCulling.syncConfig(initialConfig.culling);
    // §11.1: `refl:HitBuffer` (#0) + `refl:RayPdf` (#1) share one 2-MRT NearestFilter
    // RGBA16F target at `refl_signal` resolution so P08_Specular writes both in 1 pass.
    const ssrMrtTarget = makeRenderTarget(reflSigW, reflSigH, { hdr: true, count: 2, nearest: true });
    if (ssrMrtTarget.textures[0]) ssrMrtTarget.textures[0].name = 'output';
    if (ssrMrtTarget.textures[1]) ssrMrtTarget.textures[1].name = 'rayPdf';
    this.pool.registerSingle(SSR_HIT_BUFFER_SIGNAL, ssrMrtTarget);
    this.pool.registerSingle(SSR_RAY_PDF_SIGNAL, ssrMrtTarget);
    this.localResizerSpecs.set(SSR_HIT_BUFFER_SIGNAL, 'refl_signal');
    this.ensureLocalSignalTarget(SPECULAR_HISTORY_SIGNAL, 'render', { hdr: true });

    // §8.3: Reusable GPU bilinear resample material for smooth history transfer
    // across dynamic-resolution scale changes (never zeroing GI/Specular/PrevVel).
    this.resampleTexNode = texture(this.pool.current('GIHistory').textures[0]!, uv());
    this.resampleMaterial = makeFullscreenMaterial(() => this.resampleTexNode);
    this.onDispose(() => {
      this.resampleMaterial.dispose();
    });
  }

  /**
   * Replace IES atlas slices with parsed ANSI/IES LM-63 text (M1 §1.6).
   * `null` restores the eight deterministic analytic profiles.
   */
  setIesProfiles(texts: readonly string[] | null, mode: IesMode = 'masked'): void {
    for (let i = 0; i < this.iesProfiles.length; i += 1) {
      const text = texts?.[i];
      this.iesProfiles[i] = text ? parseIesProfile(text, mode) : null;
    }
    updateIesAtlas(this.iesAtlas, this.iesProfiles);
    // Analytic fallbacks are authored in [0,1] and need the legacy 2x gain;
    // parsed LM-63 profiles carry their own (much larger) peak/directivity.
    this.lights.setIesScales(this.iesProfiles.map((p) => p?.scale ?? ANALYTIC_IES_SCALE));
  }

  registerUniforms(entries: Readonly<Record<string, TslUniform<any>>>): void {
    for (const [key, u] of Object.entries(entries)) {
      if (!(key in this.allUniforms)) {
        this.allUniforms[key] = u;
      }
    }
  }

  /**
   * Read a numeric uniform owned by `createShadowFeature` without creating a
   * second, competing uniform handle. The atlas mirrors these values into its
   * own GPU uniforms so legacy HUD / replay bias calibration keeps working.
   */
  shadowFeatureUniform(name: string): number {
    const u = this.allUniforms[name];
    return u ? Number(u.value) : 0;
  }

  onResetHistory(listener: () => void): void {
    this.resetListeners.push(listener);
  }

  onResize(listener: (width: number, height: number) => void): void {
    this.resizeListeners.push(listener);
  }

  onDispose(listener: () => void): void {
    this.disposeListeners.push(listener);
  }

  setGuardBandScale(scale: readonly [number, number]): void {
    const sx = Math.max(0.5, Math.min(1, scale[0]));
    const sy = Math.max(0.5, Math.min(1, scale[1]));
    if (
      Math.abs(this.guardScaleState[0] - sx) > 1e-6
      || Math.abs(this.guardScaleState[1] - sy) > 1e-6
    ) {
      this.guardScaleState = [sx, sy];
      this.frameUniforms.guardScale.value.set(sx, sy);
      this.resetHistory();
    }
  }

  onFxaaChange(listener: (enabled: boolean) => void): void {
    this.fxaaListeners.push(listener);
    listener(this.fxaaEnabledState);
  }

  onShadowFrustumChange(listener: (snap: ShadowFrustumSnapshot) => void): void {
    this.frustumListeners.push(listener);
  }

  notifyShadowFrustum(snap: ShadowFrustumSnapshot): void {
    for (const listener of this.frustumListeners) {
      listener(snap);
    }
  }

  setFxaaEnabled(enabled: boolean): void {
    this.fxaaEnabledState = enabled;
    for (const listener of this.fxaaListeners) {
      listener(enabled);
    }
  }

  /** Allocate a pipeline-local transient signal RT on demand (e.g. 'fwd:SceneHDR'). */
  ensureLocalSignalTarget(
    signal: LocalSignal,
    scale: 'render' | 'half' | 'quarter' | 'signal' | 'refl_signal' | 'display' = 'render',
    opts: RenderTargetOptions = { hdr: true },
  ): RenderTarget {
    if (this.pool.has(signal)) return this.pool.current(signal);
    const [w, h] = this.computeTierExtent(scale);
    const rt = makeRenderTarget(w, h, opts);
    this.pool.registerSingle(signal, rt);
    this.localResizerSpecs.set(signal, scale);
    return rt;
  }

  /** Register a fixed-resolution pipeline-local target (never resized with canvas). */
  ensureFixedLocalSignalTarget(
    signal: LocalSignal,
    width: number,
    height: number,
    opts: RenderTargetOptions = { hdr: true },
  ): RenderTarget {
    if (this.pool.has(signal)) return this.pool.current(signal);
    const rt = makeRenderTarget(Math.max(1, width), Math.max(1, height), opts);
    this.pool.registerSingle(signal, rt);
    return rt;
  }

  private computeTierExtent(
    scale: 'render' | 'half' | 'quarter' | 'signal' | 'refl_signal' | 'display',
  ): readonly [number, number] {
    const [physDispW, physDispH] = this.resolutionTiers.physicalDisplaySize;
    const [renderW, renderH] = this.resolutionTiers.renderSize;
    const [sigW, sigH] = this.resolutionTiers.signalSize;
    const [reflSigW, reflSigH] = this.resolutionTiers.reflectionSignalSize;
    if (scale === 'display') return [physDispW, physDispH];
    if (scale === 'signal') return [sigW, sigH];
    if (scale === 'refl_signal') return [reflSigW, reflSigH];
    if (scale === 'half') return [Math.max(2, Math.ceil(renderW / 2)), Math.max(2, Math.ceil(renderH / 2))];
    if (scale === 'quarter') return [Math.max(2, Math.ceil(renderW / 4)), Math.max(2, Math.ceil(renderH / 4))];
    return [renderW, renderH];
  }

  /**
   * §8.3: Tangent-plane + normal-consistency 2×2 Joint Bilateral Upsample of
   * half-resolution `AOFilteredDepth.a`. Uses a single packed texture fetch per
   * tap (halving bandwidth) paired with the co-located 2×2 representative normal
   * from `SharedVisibilityField` and unjittered view-space reconstruction.
   */
  sampleAoJbu(coords?: TslNode): TslNode {
    const c = coords ?? uv();
    const vp = this.viewPositionAt(c);
    const centerN = this.decodeGBufferNormal(c);
    const halfSize = max(this.frameUniforms.resolution.mul(0.5), vec2(2, 2));
    const upsampled = jointBilateralUpsampleTsl({
      coordinate: c,
      lowSize: halfSize,
      centerPos: vp.position.xyz,
      centerNormal: centerN,
      centerZ: max(vp.z, float(0.05)),
      tanHalfFov: this.frameUniforms.camTanHalfFov,
      aspect: this.frameUniforms.camAspect,
      jitterUV: this.frameUniforms.jitter,
      sampleLowGuideAndValue: (tapUV) => {
        const s = this.sampleSignalLevel('AOFilteredDepth', tapUV, 0);
        return {
          z: max(s.r.mul(this.frameUniforms.depthScale), float(0.02)),
          geom: step(0.0001, s.r),
          value: s,
          // §8.3: Decode co-located 2×2 guide normal packed in AOFilteredDepth.gb
          // (zero extra storage-buffer bindings in P05a/P05b/P06/P10).
          normal: octDecode(vec2(s.g, s.b)),
        };
      },
      planeSigma: 0.04,
      normalPower: 8,
    });
    return clamp(mix(float(1), upsampled.a, step(0.5, vp.geom)), 0, 1);
  }

  /**
   * Create a rebindable TSL TextureNode reading `signal`.
   * Automatically tracks `pool` fallback/passthrough overrides when passes are skipped!
   */
  sampleSignal(signal: GraphSignal, coords?: TslNode): TslTextureNode {
    const att = this.defaultSignalAttachment.get(signal) ?? 0;
    return this.sampleSignalAttachment(signal, att, coords);
  }

  /**
   * Explicit attachment lookup for multi-attachment RenderTargets. Participates
   * in dynamic `ResourcePool` fallback rebinding exactly like `sampleSignal`.
   */
  sampleSignalAttachment(
    signal: GraphSignal,
    attachmentIndex: number,
    coords?: TslNode,
  ): TslTextureNode {
    const activeTarget = this.pool.resolve(signal);
    const tex = activeTarget.textures[attachmentIndex] ?? activeTarget.textures[0]!;
    const node = texture(tex, coords ?? uv());
    const key = `${signal}#${attachmentIndex}`;
    const list = this.boundSignalNodes.get(key) ?? [];
    list.push(node);
    this.boundSignalNodes.set(key, list);
    return node;
  }

  /**
   * Explicit-LOD (`textureSampleLevel` / `textureLoad`) signal lookup.
   * Safe inside non-uniform WGSL control flow (`Loop` / `If` / `Break`) while
   * still participating in dynamic `ResourcePool` fallback rebinding.
   */
  sampleSignalLevel(signal: GraphSignal, coords?: TslNode, level: TslInput = 0): TslTextureNode {
    const att = this.defaultSignalAttachment.get(signal) ?? 0;
    return this.sampleSignalAttachmentLevel(signal, att, coords, level);
  }

  /** Explicit-LOD lookup for a specific MRT attachment index (safe inside `If`/`Loop`). */
  sampleSignalAttachmentLevel(
    signal: GraphSignal,
    attachmentIndex: number,
    coords?: TslNode,
    level: TslInput = 0,
  ): TslTextureNode {
    const activeTarget = this.pool.resolve(signal);
    const tex = activeTarget.textures[attachmentIndex] ?? activeTarget.textures[0]!;
    const node = textureLevel(tex, coords ?? uv(), level);
    const key = `${signal}#${attachmentIndex}`;
    const list = this.boundSignalNodes.get(key) ?? [];
    list.push(node);
    this.boundSignalNodes.set(key, list);
    return node;
  }

  gbufferSample(attachmentIndex: 0 | 1 | 2 | 3, coords?: TslNode): TslTextureNode {
    return texture(this.gbuffer.textures[attachmentIndex]!, coords ?? uv());
  }

  /** §6.1: Decode octahedral view-space normal from `G1.rg` (`rgba16float`, NearestFilter). */
  decodeGBufferNormal(coords?: TslNode): TslNode {
    return octDecode(this.gbufferSample(1, coords).rg);
  }

  /** Explicit-LOD octahedral normal decode (safe inside non-uniform WGSL control flow). */
  decodeGBufferNormalLevel(coords: TslNode, level: TslInput = 0): TslNode {
    return octDecode(textureLevel(this.gbuffer.textures[1]!, coords, level).rg);
  }

  /** §6.1: Unpack exact 11-bit materialId + flags from `G1.a`. */
  gbufferMeta(coords?: TslNode): G1MetaTsl {
    return unpackG1MetaTsl(this.gbufferSample(1, coords).a);
  }

  viewPositionAt(sampleUV: TslNode): {
    readonly z: TslNode;
    readonly normDepth: TslNode;
    readonly geom: TslNode;
    readonly position: TslNode;
  } {
    const sd = texture(this.sceneDepth.textures[0]!, sampleUV);
    const z = sd.g;
    // §8.1: Undo sub-pixel projection jitter so view-space reconstruction matches
    // the exact unjittered world ray (`jitter == (0,0)` when TAA off / deterministic).
    const unjittered = sampleUV.sub(this.frameUniforms.jitter);
    const ndc = vec2(unjittered.x.mul(2).sub(1), float(1).sub(unjittered.y.mul(2)));
    return {
      z,
      normDepth: sd.r,
      geom: sd.a,
      position: vec4(
        ndc.x.mul(this.frameUniforms.camTanHalfFov).mul(this.frameUniforms.camAspect).mul(z),
        ndc.y.mul(this.frameUniforms.camTanHalfFov).mul(z),
        z.mul(-1),
        1,
      ),
    };
  }

  viewPosition(): ReturnType<RenderSession['viewPositionAt']> {
    return this.viewPositionAt(uv());
  }

  /** §6.1: Geometry mask now comes from 1x fp16 `sceneDepth.a` (G0.a carries metallic). */
  geometryMask(coords?: TslNode): TslNode {
    const sdAlpha = texture(this.sceneDepth.textures[0]!, coords ?? uv()).a;
    return clamp(sdAlpha.mul(100000), 0, 1);
  }

  /** Helper to create a fullscreen pass executor writing to `signal`. */
  writeSignalPass(signal: GraphSignal, build: () => TslNode): () => void {
    const material = makeFullscreenMaterial(build);
    this.ownedMaterials.push(material);
    return () => {
      this.clearSignalOverride(signal);
      const target = this.pool.current(signal);
      this.platform.quad.material = material;
      this.platform.renderer.setRenderTarget(target);
      this.platform.quad.render(this.platform.renderer);
      this.platform.renderer.setRenderTarget(null);
      this.pool.swap(signal);
    };
  }

  /** Zero-copy alias `signal` to `sourceSignal` (e.g. P13_FSSS when disabled). */
  aliasSignal(signal: GraphSignal, sourceSignal: GraphSignal): void {
    const target = this.pool.resolve(sourceSignal);
    this.pool.setOverride(signal, target);
    this.activeFallbackPolicies.set(signal, { passthrough: sourceSignal });
    this.rebindSignalNodes(signal);
  }

  /**
   * Per-signal 1x1 semantic fallback RenderTarget (`8 B` VRAM each).
   * Three.js r187 `NodeBuilder` deduplicates `TextureNode` bindings by texture
   * object identity at WGSL compile time; sharing one global `fallbacks.zero`
   * across multiple optional signals in the same pass would silently alias them
   * onto one binding and break later independent `rebindSignalNodes()` calls.
   */
  private getPerSignalFallback(
    signal: GraphSignal,
    kind: 'zero' | 'white' | 'identity_fog',
  ): RenderTarget {
    const key = `${signal}::${kind}`;
    let rt = this.perSignalFallbacks.get(key);
    if (!rt) {
      rt = makeRenderTarget(1, 1, { hdr: true });
      const renderer = this.platform.renderer;
      const prev = renderer.getRenderTarget();
      const prevClearColor = new Color();
      renderer.getClearColor(prevClearColor);
      const prevClearAlpha = renderer.getClearAlpha();
      renderer.setRenderTarget(rt);
      if (kind === 'white') {
        renderer.setClearColor(new Color(1, 1, 1), 1);
      } else if (kind === 'identity_fog') {
        renderer.setClearColor(new Color(0, 0, 0), 1);
      } else {
        renderer.setClearColor(new Color(0, 0, 0), 0);
      }
      renderer.clear();
      renderer.setClearColor(prevClearColor, prevClearAlpha);
      renderer.setRenderTarget(prev);
      this.perSignalFallbacks.set(key, rt);
    }
    return rt;
  }

  /**
   * Zero-copy ping-pong exchange of two single-slot signals' physical
   * RenderTargets, followed by immediate TSL texture node rebinding.
   */
  swapSignalTargets(a: GraphSignal, b: GraphSignal): void {
    this.pool.exchange(a, b);
    this.rebindSignalNodes(a);
    this.rebindSignalNodes(b);
  }

  /** Bind semantic `zero` fallback RT to `signal` and rebind all sampling nodes. */
  bindZeroFallback(signal: GraphSignal): void {
    this.platform.ensureFallbacksCleared();
    this.pool.setOverride(signal, this.getPerSignalFallback(signal, 'zero'));
    this.activeFallbackPolicies.set(signal, 'zero');
    this.rebindSignalNodes(signal);
  }

  /** Bind semantic `white` fallback RT to `signal` and rebind all sampling nodes. */
  bindWhiteFallback(signal: GraphSignal): void {
    this.platform.ensureFallbacksCleared();
    this.pool.setOverride(signal, this.getPerSignalFallback(signal, 'white'));
    this.activeFallbackPolicies.set(signal, 'white');
    this.rebindSignalNodes(signal);
  }

  clearSignalOverride(signal: GraphSignal): void {
    if (!this.pool.hasOverride(signal)) return;
    this.pool.setOverride(signal, null);
    this.activeFallbackPolicies.delete(signal);
    this.rebindSignalNodes(signal);
  }

  /**
   * Synchronise `ResourcePool` overrides with `CompiledGraph.fallbacks` so any
   * conditionally disabled pass cleanly binds its semantic fallback RT.
   */
  applyCompiledFallbacks(compiled: CompiledGraph | undefined): void {
    if (!compiled) return;
    this.platform.ensureFallbacksCleared();

    // First clear stale compile-time fallbacks whose producer is now active again.
    const nextSignals = new Set<GraphSignal>(compiled.fallbacks.map((f) => f.signal));
    for (const signal of [...this.activeFallbackPolicies.keys()]) {
      if (!nextSignals.has(signal)) {
        this.pool.setOverride(signal, null);
        this.activeFallbackPolicies.delete(signal);
        this.rebindSignalNodes(signal);
      }
    }

    // Apply constant fallbacks first, then passthroughs so chained passthroughs resolve.
    const passthroughs: Array<{ signal: GraphSignal; target: GraphSignal }> = [];
    for (const { signal, policy } of compiled.fallbacks) {
      if (!this.pool.has(signal)) continue;
      this.activeFallbackPolicies.set(signal, policy);
      if (typeof policy === 'object') {
        passthroughs.push({ signal, target: policy.passthrough });
        continue;
      }
      const fbTarget = policy === 'white'
        ? this.getPerSignalFallback(signal, 'white')
        : policy === 'identity_fog'
          ? this.getPerSignalFallback(signal, 'identity_fog')
          : this.getPerSignalFallback(signal, 'zero');
      this.pool.setOverride(signal, fbTarget);
      this.rebindSignalNodes(signal);
    }

    // Resolve chained passthroughs transitively (e.g. FoggedHDR -> OpaqueFogHDR -> ClearOpaqueHDR)
    // independent of declaration order.
    const passthroughMap = new Map<GraphSignal, GraphSignal>(
      passthroughs.map((p) => [p.signal, p.target]),
    );
    for (const { signal } of passthroughs) {
      let cur: GraphSignal = signal;
      const visited = new Set<GraphSignal>([cur]);
      while (passthroughMap.has(cur)) {
        const next = passthroughMap.get(cur)!;
        if (visited.has(next)) break;
        visited.add(next);
        cur = next;
      }
      if (!this.pool.has(cur)) continue;
      this.pool.setOverride(signal, this.pool.resolve(cur));
      this.rebindSignalNodes(signal);
    }

    // §7.2: If P04b_HiZ is pruned from the active graph, invalidate GPU occlusion
    // culling Hi-Z readiness so re-enabling it later never reads a stale frame.
    if (!compiled.passes.some((p) => p.id === 'P04b_HiZ')) {
      this.gpuCulling.invalidateHiZ();
    }
  }

  private rebindSignalNodes(signal: GraphSignal): void {
    const resolved = this.pool.resolve(signal);
    for (const [key, nodes] of this.boundSignalNodes) {
      if (key !== signal && !key.startsWith(`${signal}#`)) continue;
      const index = key === signal ? 0 : Number(key.slice(signal.length + 1)) || 0;
      const tex = resolved.textures[index] ?? resolved.textures[0];
      for (const node of nodes) {
        node.value = tex;
      }
    }
  }

  setDepthScale(metres: number): void {
    this.frameUniforms.depthScale.value = Math.max(1, metres);
  }

  createDynamicEnvTextureNode(coords: TslNode): TslTextureNode {
    const node = texture(this.envState.textureRef.value, coords);
    this.boundEnvNodes.push(node);
    return node;
  }

  setEnvironmentTexture(tex: Texture): void {
    this.envState.textureRef.value = tex;
    for (const node of this.boundEnvNodes) {
      node.value = tex;
    }
    tex.mapping = EquirectangularReflectionMapping;
  }

  setMsaaSamples(samples: number): void {
    const s = samples >= 4 ? 4 : 0;
    this.gbuffer.samples = s;
    // WebGPU forbids sampling a multisampled DepthTexture with a 1x sampler:
    // detach depthTexture under MSAA4 (P02_GBuffer falls back to 1x sceneDepth
    // rasterisation) and re-attach under 1x so hardware depth resolve runs.
    this.gbuffer.depthTexture = s > 0 ? null : this.gbufferDepthTexture;
    if (s === 0 && this.gbufferDepthTexture) {
      const img = this.gbufferDepthTexture.image as { width?: number; height?: number } | undefined;
      if (img && (img.width !== this.gbuffer.width || img.height !== this.gbuffer.height)) {
        this.gbuffer.setSize(this.gbuffer.width, this.gbuffer.height);
      }
    }
    this.avboit.accumTarget.samples = s;
  }

  debugTarget(signal: FrameSignal | string | null): RenderTarget {
    if (signal === null) return this.pool.resolve('FinalHDR');
    if (signal === 'GBuffer' || signal === 'GBufferDepth') return this.gbuffer;
    if (signal === 'History') return this.pool.resolve('TemporalHistory');
    if (this.pool.has(signal as GraphSignal)) {
      return this.pool.resolve(signal as GraphSignal);
    }
    return this.gbuffer;
  }

  /** Resolve the exact `Texture` attachment for a debug signal (handles multi-attachment MRTs). */
  debugTexture(signal: FrameSignal | string | null): Texture {
    const target = this.debugTarget(signal);
    const att = signal !== null
      ? (this.defaultSignalAttachment.get(signal as GraphSignal) ?? 0)
      : 0;
    return target.textures[att] ?? target.textures[0]!;
  }

  async readSignalStats(
    signal: GraphSignal | 'GBuffer' | 'GBuffer#0' | 'GBuffer#1' | 'GBuffer#2' | 'GBuffer#3' | 'SceneDepth' | 'FroxelInject' | 'History' | 'GIHistory',
  ): Promise<SignalStats> {
    if (signal === 'GBuffer' || signal === 'GBuffer#0') {
      return readRenderTargetStats(this.platform.renderer, this.gbuffer, signal, 0);
    }
    if (signal === 'GBuffer#1') {
      return readRenderTargetStats(this.platform.renderer, this.gbuffer, signal, 1);
    }
    if (signal === 'GBuffer#2') {
      return readRenderTargetStats(this.platform.renderer, this.gbuffer, signal, 2);
    }
    if (signal === 'GBuffer#3') {
      return readRenderTargetStats(this.platform.renderer, this.gbuffer, signal, 3);
    }
    if (signal === 'SceneDepth') {
      return readRenderTargetStats(this.platform.renderer, this.sceneDepth, signal, 0);
    }
    if (signal === 'FroxelInject') {
      if (this.froxelDiagnosticRefresh) {
        this.froxelDiagnosticRefresh();
      }
      return readRenderTargetStats(this.platform.renderer, this.froxelInject, signal);
    }
    if (signal === 'transport:DirectionalSH') {
      const policy = this.activeFallbackPolicies.get('DirectionalRadiance');
      if (typeof policy === 'string') {
        const baseTarget = this.pool.current('DirectionalRadiance');
        return constantSignalStats(signal, baseTarget.width, baseTarget.height, [0, 0, 0, 0]);
      }
      const target = this.pool.resolve('DirectionalRadiance');
      return readRenderTargetStats(this.platform.renderer, target, signal, target.textures.length > 1 ? 1 : 0);
    }
    const mapped: GraphSignal = signal === 'History' ? 'TemporalHistory' : signal;
    if (mapped === 'FroxelGrid' && this.froxelDiagnosticRefresh) {
      this.froxelDiagnosticRefresh();
    }
    if (mapped === 'gi:VrrtTileClass' && this.vrrtDiagnosticRefresh) {
      this.vrrtDiagnosticRefresh();
    }
    const policy = this.activeFallbackPolicies.get(mapped);
    if (typeof policy === 'string') {
      const rgba: readonly [number, number, number, number] = policy === 'white'
        ? [1, 1, 1, 1]
        : policy === 'identity_fog'
          ? [0, 0, 0, 1]
          : [0, 0, 0, 0];
      const baseTarget = this.pool.current(mapped);
      return constantSignalStats(signal, baseTarget.width, baseTarget.height, rgba);
    }
    if (mapped === BEND_SSS_SIGNAL && this.bendSssDiagnosticRefresh) {
      this.bendSssDiagnosticRefresh();
    }
    if (mapped === RESTIR_SPATIAL_SIGNAL && this.restirDiagnosticRefresh) {
      this.restirDiagnosticRefresh();
    }
    const target = this.pool.resolve(mapped);
    const att = this.defaultSignalAttachment.get(mapped) ?? 0;
    return readRenderTargetStats(
      this.platform.renderer,
      target,
      signal,
      target.textures.length > att ? att : 0,
    );
  }

  /** §9.3: Read full-resolution linear Float32 RGBA pixels from a RenderTarget signal. */
  async readSignalFloat32(
    signal: GraphSignal | 'History' | 'FinalHDR' | 'IndirectDiffuseIrradiance' | 'ClearOpaqueHDR' | 'FoggedHDR' | 'FogPrefix' = 'FinalHDR',
  ): Promise<LinearHdrReadback> {
    const mapped: GraphSignal = (signal === 'History' ? 'TemporalHistory' : signal) as GraphSignal;
    if (mapped === 'FroxelGrid' && this.froxelDiagnosticRefresh) {
      this.froxelDiagnosticRefresh();
    }
    if (mapped === 'gi:VrrtTileClass' && this.vrrtDiagnosticRefresh) {
      this.vrrtDiagnosticRefresh();
    }
    if (mapped === BEND_SSS_SIGNAL && this.bendSssDiagnosticRefresh) {
      this.bendSssDiagnosticRefresh();
    }
    if (mapped === RESTIR_SPATIAL_SIGNAL && this.restirDiagnosticRefresh) {
      this.restirDiagnosticRefresh();
    }
    const target = this.pool.resolve(mapped);
    const att = this.defaultSignalAttachment.get(mapped) ?? 0;
    return readRenderTargetFloat32(
      this.platform.renderer,
      target,
      signal,
      target.textures.length > att ? att : 0,
    );
  }

  private splitCopyMaterial: MeshBasicNodeMaterial | null = null;
  private splitCopyTexNode: TslTextureNode | null = null;
  private adaptedExposureGainNode: TslNode | null = null;

  /** Bind the shared P16 Auto-Exposure linear gain so Split-Screen sky matches P17_Present. */
  setAdaptedExposureGain(node: TslNode): void {
    this.adaptedExposureGainNode = node;
    // Rebuild lazily on next snapshot if already compiled without AE gain.
    if (this.splitCopyMaterial) {
      const idx = this.ownedMaterials.indexOf(this.splitCopyMaterial);
      if (idx >= 0) this.ownedMaterials.splice(idx, 1);
      this.splitCopyMaterial.dispose();
      this.splitCopyMaterial = null;
      this.splitCopyTexNode = null;
    }
  }

  /** Sync active pipeline P17_Present source flags so `snapshotFinalToSplitCompare` matches 1:1. */
  setActivePresentCapabilities(includePost: boolean, includeRefraction: boolean): void {
    this.activePresentUsesPost = includePost;
    this.splitUsesPostUniform.value = includePost ? 1 : 0;
    this.splitUsesRefractionUniform.value = includeRefraction ? 1 : 0;
  }

  /**
   * §9.2: Copy the current scene-linear HDR (`post:PostHDR` when active on the
   * current pipeline, else `FinalHDR`, with sky background baked in linear space
   * using the same `adaptedExposureGain` as `P17_Present`) into
   * `splitCompareTarget` so `P17_Present` can wipe seamlessly between two
   * arms/pipelines.
   */
  snapshotFinalToSplitCompare(): void {
    const postSignal = 'post:PostHDR' as GraphSignal;
    const finalTex = this.activePresentUsesPost && this.pool.has(postSignal)
      ? this.pool.resolve(postSignal).textures[0]!
      : this.pool.resolve('FinalHDR').textures[0]!;
    if (!this.splitCopyMaterial || !this.splitCopyTexNode) {
      const srcNode = texture(finalTex, uv());
      const depthMask = clamp(texture(this.sceneDepth.textures[0]!, uv()).a.mul(100000), 0, 1);
      const transCov = clamp(this.sampleSignal('TransparentAccum', uv()).a, float(0), float(1));
      const refractCov = this.pool.has('mat:RefractionHDR')
        ? clamp(this.sampleSignal('mat:RefractionHDR', uv()).a, float(0), float(1)).mul(this.splitUsesRefractionUniform)
        : float(0);
      const geomMask = max(depthMask, max(transCov, refractCov));
      const skyAutoGain = mix(float(1), this.adaptedExposureGainNode ?? float(1), this.splitUsesPostUniform);
      const snapRayView = vec3(
        uv().x.mul(2).sub(1).mul(this.frameUniforms.camTanHalfFov).mul(this.frameUniforms.camAspect),
        float(1).sub(uv().y.mul(2)).mul(this.frameUniforms.camTanHalfFov),
        float(-1),
      );
      const snapRayWorld = this.envState.viewToWorldDir(snapRayView);
      const atmosSkyLinear = max(
        this.atmosphere.sampleSkyViewTsl(snapRayWorld).mul(this.frameUniforms.exposure).mul(skyAutoGain),
        vec3(0),
      );
      const hdriSkyLinear = max(
        this.envState.envMissTexNode.rgb.mul(this.envState.envIntensity).mul(this.frameUniforms.exposure).mul(skyAutoGain),
        vec3(0),
      );
      const atmosOn = this.atmosphere.uniforms.enabled;
      const skyLinear = mix(hdriSkyLinear, atmosSkyLinear, atmosOn);
      const skyBgActive = max(this.envState.envBackgroundOn, atmosOn);
      const withSky = mix(
        srcNode.rgb,
        mix(srcNode.rgb, skyLinear, skyBgActive),
        float(1).sub(geomMask),
      );
      this.splitCopyTexNode = srcNode;
      this.splitCopyMaterial = makeFullscreenMaterial(() => vec4(max(withSky, vec3(0)), 1));
      this.ownedMaterials.push(this.splitCopyMaterial);
    } else {
      this.splitCopyTexNode.value = finalTex;
    }
    this.platform.quad.material = this.splitCopyMaterial;
    this.platform.renderer.setRenderTarget(this.splitCompareTarget);
    this.platform.quad.render(this.platform.renderer);
    this.platform.renderer.setRenderTarget(null);
  }

  /**
   * Doc §13.3 Cold-history contract: clear ALL temporal image histories
   * (TemporalHistory, GIHistory, SpecularHistory, FroxelVolume 3D history)
   * while PRESERVING previous-frame camera & rigid/skinned motion matrices
   * from replay frame `measureStartFrame - 1` so cold starts produce ZERO
   * artificial velocity spike.
   */
  resetImageHistoryOnly(): void {
    for (const listener of this.resetListeners) {
      listener();
    }
    this.pool.invalidateAll('cold_benchmark_start');
    this.froxelVolume.invalidateHistory('cold_benchmark_start');
    this.gpuCulling.invalidateHiZ();
  }

  resetHistory(): void {
    for (const listener of this.resetListeners) {
      listener();
    }
    this.pool.invalidateAll('reset');
    this.froxelVolume.invalidateHistory('reset');
    this.gpuCulling.invalidateHiZ();
    this.matrixTracker.reset(this.platform.camera);
  }

  /**
   * §1.1 / §6.4: a light count, position, colour or shadow-slot change
   * invalidates the temporal / GI / fog histories WITHOUT resetting camera
   * matrices (that would be a different kind of discontinuity).
   */
  invalidateLightingHistory(): void {
    this.lightingRevision += 1;
    if (this.suppressNextLightingReset) {
      this.suppressNextLightingReset = false;
      return;
    }
    for (const listener of this.resetListeners) {
      listener();
    }
    this.pool.invalidateAll('lighting_revision');
    this.froxelVolume.invalidateHistory('lighting_revision');
  }

  updateFrameMatrices(worldLightDir: Vector3, reversedZ = false): void {
    const j = this.frameUniforms.jitter.value;
    this.frameUniforms.reversedZ.value = reversedZ ? 1 : 0;
    const res = this.matrixTracker.update(
      this.platform.camera,
      this.shadowFrustum.camera,
      worldLightDir,
      this.guardScaleState,
      [j.x, j.y],
      reversedZ,
    );
    this.frameUniforms.lightRows.row0.value = res.lightRows[0];
    this.frameUniforms.lightRows.row1.value = res.lightRows[1];
    this.frameUniforms.lightRows.row2.value = res.lightRows[2];
    this.frameUniforms.lightRows.row3.value = res.lightRows[3];

    this.frameUniforms.prevRows.row0.value = res.prevRows[0];
    this.frameUniforms.prevRows.row1.value = res.prevRows[1];
    this.frameUniforms.prevRows.row2.value = res.prevRows[2];
    this.frameUniforms.prevRows.row3.value = res.prevRows[3];

    this.frameUniforms.prevWorldToClipRows.row0.value = res.prevWorldToClipRows[0];
    this.frameUniforms.prevWorldToClipRows.row1.value = res.prevWorldToClipRows[1];
    this.frameUniforms.prevWorldToClipRows.row2.value = res.prevWorldToClipRows[2];
    this.frameUniforms.prevWorldToClipRows.row3.value = res.prevWorldToClipRows[3];

    this.frameUniforms.currWorldToClipRows.row0.value = res.currWorldToClipRows[0];
    this.frameUniforms.currWorldToClipRows.row1.value = res.currWorldToClipRows[1];
    this.frameUniforms.currWorldToClipRows.row2.value = res.currWorldToClipRows[2];
    this.frameUniforms.currWorldToClipRows.row3.value = res.currWorldToClipRows[3];

    this.frameUniforms.camWorldPos.value.copy(res.camWorldPos);
    this.frameUniforms.cameraMotionUV.value.set(res.cameraMotionUV[0], res.cameraMotionUV[1]);

    this.frameUniforms.camWorldRow0.value = res.camWorldRows[0];
    this.frameUniforms.camWorldRow1.value = res.camWorldRows[1];
    this.frameUniforms.camWorldRow2.value = res.camWorldRows[2];

    if (this.allUniforms['lightDirectionView']) {
      (this.allUniforms['lightDirectionView'].value as Vector3).copy(res.lightDirectionView);
    }
    this.transparencyContext.lightDirectionView.value.copy(res.lightDirectionView);

    this.frameUniforms.camNear.value = Math.max(1e-4, this.platform.camera.near);
    this.frameUniforms.camFar.value = Math.max(this.platform.camera.near + 1, this.platform.camera.far);
    this.frameUniforms.camTanHalfFov.value = res.camTanHalfFov;
    this.frameUniforms.camAspect.value = res.camAspect;
    this.froxelVolume.syncPrevCamera(
      res.prevViewRows,
      res.prevCamWorldPos,
      res.prevCamTanHalfFov,
      res.prevCamAspect,
    );
    this.gpuCulling.syncFrameCamera({
      frustumPlanes: res.frustumPlanes,
      prevViewRow2: res.prevViewRows[2],
      prevCamWorldPos: res.prevCamWorldPos,
      camWorldPos: res.camWorldPos,
      nearPlane: this.platform.camera.near,
    });
  }

  /**
   * §8.3: Synchronise 3-tier resolution targets (`displaySize` / `renderSize` /
   * `signalSize`) whenever config (`resolution.*`, `transport.scale`,
   * `reflection.scale`) or dynamic resolution scale changes.
   *
   * Smooth scaling contract: when only `renderScale` changes (display size
   * unchanged), `FinalHDR` & `TemporalHistory` remain at `displaySize` so
   * TAAU smoothly resamples across scale transitions without flashing black.
   */
  syncResolutionConfig(
    config: Pick<RendererConfig, 'resolution' | 'transport' | 'reflection'>,
  ): boolean {
    this.lastResolutionConfig = {
      resolution: config.resolution,
      transport: config.transport,
      reflection: config.reflection,
    };
    const next = computeResolutionTiers(
      this.hostWidth,
      this.hostHeight,
      config,
      this.dynamicResolution.currentScale,
    );
    const prev = this.resolutionTiers;
    const displayChanged = next.displaySize[0] !== prev.displaySize[0]
      || next.displaySize[1] !== prev.displaySize[1]
      || next.physicalDisplaySize[0] !== prev.physicalDisplaySize[0]
      || next.physicalDisplaySize[1] !== prev.physicalDisplaySize[1];
    const renderChanged = next.renderSize[0] !== prev.renderSize[0]
      || next.renderSize[1] !== prev.renderSize[1];
    const signalChanged = next.signalSize[0] !== prev.signalSize[0]
      || next.signalSize[1] !== prev.signalSize[1];
    const reflSignalChanged = next.reflectionSignalSize[0] !== prev.reflectionSignalSize[0]
      || next.reflectionSignalSize[1] !== prev.reflectionSignalSize[1];
    const dprChanged = Math.abs(next.devicePixelRatio - this.appliedDpr) > 1e-4;
    if (!displayChanged && !renderChanged && !signalChanged && !reflSignalChanged && !dprChanged) {
      this.frameUniforms.renderScale.value = next.renderScale;
      return false;
    }
    this.applyResolutionTiers(next, displayChanged, renderChanged, signalChanged, reflSignalChanged, dprChanged);
    return true;
  }

  /** §8.3: Feed measured frame time into closed-loop dynamic resolution controller. */
  recordFrameTimeMs(
    frameMs: number,
    config: Pick<RendererConfig, 'resolution' | 'transport' | 'reflection'>,
  ): boolean {
    if (this.dynamicResolution.recordFrameMs(frameMs, config.resolution.dynamic)) {
      return this.syncResolutionConfig(config);
    }
    return false;
  }

  /** §8.3: Deterministic override for GPU verification & HUD testing. */
  setDynamicScaleOverride(
    scale: number | null,
    config?: Pick<RendererConfig, 'resolution' | 'transport' | 'reflection'>,
  ): boolean {
    this.dynamicResolution.setManualScale(scale);
    return this.syncResolutionConfig(config ?? this.lastResolutionConfig);
  }

  getResolutionStats(config?: Pick<RendererConfig, 'resolution'>): DynamicResolutionStats {
    return {
      enabled: config?.resolution.dynamic ?? this.lastResolutionConfig.resolution.dynamic,
      currentScale: this.dynamicResolution.currentScale,
      emaFrameMs: this.dynamicResolution.emaFrameMs,
      targetFrameMs: this.dynamicResolution.targetFrameMs,
      scaleChanges: this.dynamicResolution.scaleChanges,
      renderSize: this.resolutionTiers.renderSize,
      signalSize: this.resolutionTiers.signalSize,
      displaySize: this.resolutionTiers.displaySize,
    };
  }

  /**
   * §8.3: Smoothly resample a render-tier history RT onto a new resolution via
   * GPU bilinear blit instead of calling `.setSize()` (which zeroes VRAM and
   * would poison the next frame's temporal blend with black pixels).
   */
  private resizeHistoryWithResample(signal: GraphSignal, nextW: number, nextH: number): void {
    if (!this.pool.has(signal)) return;
    const oldRT = this.pool.current(signal);
    if (oldRT.width === nextW && oldRT.height === nextH) return;
    const nextRT = makeRenderTarget(nextW, nextH, { hdr: true });
    if (oldRT.width > 0 && oldRT.height > 0 && oldRT.textures[0]) {
      const prevQuadMat = this.platform.quad.material;
      this.resampleTexNode.value = oldRT.textures[0];
      this.platform.quad.material = this.resampleMaterial;
      this.platform.renderer.setRenderTarget(nextRT);
      this.platform.quad.render(this.platform.renderer);
      this.platform.renderer.setRenderTarget(null);
      this.platform.quad.material = prevQuadMat;
    }
    const prev = this.pool.replaceSingle(signal, nextRT);
    this.rebindSignalNodes(signal);
    prev.dispose();
  }

  private applyResolutionTiers(
    next: ResolutionTiers,
    displayChanged: boolean,
    renderChanged: boolean,
    signalChanged: boolean,
    reflSignalChanged: boolean,
    dprChanged: boolean,
  ): void {
    this.resolutionTiers = next;
    const [dispW, dispH] = next.displaySize;
    const [physDispW, physDispH] = next.physicalDisplaySize;
    const [renderW, renderH] = next.renderSize;
    const [sigW, sigH] = next.signalSize;
    const [reflSigW, reflSigH] = next.reflectionSignalSize;

    if (dprChanged) {
      this.appliedDpr = next.devicePixelRatio;
      this.platform.renderer.setPixelRatio(this.appliedDpr);
    }

    if (displayChanged || dprChanged) {
      // Three.js WebGPURenderer requires `setSize(cssW, cssH)` after `setPixelRatio(dpr)`
      // so the swapchain backing store updates to `round(css * dpr)`.
      this.platform.resize(dispW, dispH);
      this.splitCompareTarget.setSize(physDispW, physDispH);
      for (const signal of DISPLAY_HDR_SIGNALS) {
        this.pool.current(signal).setSize(physDispW, physDispH);
      }
    }

    const RESAMPLED_HISTORY_SIGNALS = new Set<GraphSignal>([
      'GIHistory',
      SPECULAR_HISTORY_SIGNAL,
      'temporal:PrevVelocity',
      'transport:GIFastHistory',
    ]);

    if (renderChanged) {
      this.gbuffer.setSize(renderW, renderH);
      this.sceneDepth.setSize(renderW, renderH);
      this.transparencyContext.sceneDepthTexNode.value = this.sceneDepth.textures[0];

      const resizedRenderTargets = new Set<RenderTarget>();
      for (const signal of RENDER_HDR_SIGNALS) {
        const rt = this.pool.current(signal);
        if (!displayChanged && RESAMPLED_HISTORY_SIGNALS.has(signal)) {
          this.resizeHistoryWithResample(signal, renderW, renderH);
        } else if (!resizedRenderTargets.has(rt)) {
          resizedRenderTargets.add(rt);
          rt.setSize(renderW, renderH);
        }
      }
      for (const signal of HALF_HDR_SIGNALS) {
        this.pool.current(signal).setSize(Math.max(2, Math.ceil(renderW / 2)), Math.max(2, Math.ceil(renderH / 2)));
      }
      for (const signal of QUARTER_HDR_SIGNALS) {
        this.pool.current(signal).setSize(Math.max(2, Math.ceil(renderW / 4)), Math.max(2, Math.ceil(renderH / 4)));
      }
      for (const signal of ['VelocityBuffer', 'TransparentAccum'] as const) {
        this.pool.current(signal).setSize(renderW, renderH);
      }
      this.clusters.resize(renderW, renderH);
      this.hizPyramid.resize(renderW, renderH);
      this.xegtaoPyramid.resize(renderW, renderH);
      this.sourcePyramid.resize(renderW, renderH);
      this.reflectionPyramid.resize(renderW, renderH);
      this.bendSss.resize(renderW, renderH);
      this.ssRestir.resize(renderW, renderH);
      this.vrrt.resize(renderW, renderH);
      this.sharedVisibility.resize(renderW, renderH);
      this.froxelVolume.resizeCanvas(renderW, renderH);
      this.avboit.resize(renderW, renderH);
    }

    if (signalChanged) {
      for (const signal of SIGNAL_HDR_SIGNALS) {
        this.pool.current(signal).setSize(sigW, sigH);
      }
    }

    for (const [localSignal, scale] of this.localResizerSpecs) {
      if (!this.pool.has(localSignal)) continue;
      const shouldResize = (scale === 'display' && (displayChanged || dprChanged))
        || (scale === 'signal' && signalChanged)
        || (scale === 'refl_signal' && reflSignalChanged)
        || ((scale === 'render' || scale === 'half' || scale === 'quarter') && renderChanged);
      if (shouldResize) {
        const [lw, lh] = this.computeTierExtent(scale);
        if (!displayChanged && scale === 'render' && RESAMPLED_HISTORY_SIGNALS.has(localSignal)) {
          this.resizeHistoryWithResample(localSignal, lw, lh);
        } else {
          this.pool.current(localSignal).setSize(lw, lh);
        }
      }
    }

    this.frameUniforms.resolution.value.set(renderW, renderH);
    this.frameUniforms.displayResolution.value.set(physDispW, physDispH);
    this.frameUniforms.signalResolution.value.set(sigW, sigH);
    this.frameUniforms.reflectionSignalResolution.value.set(reflSigW, reflSigH);
    this.frameUniforms.renderScale.value = next.renderScale;
    this.frameUniforms.camAspect.value = dispW / dispH;

    for (const listener of this.resizeListeners) {
      listener(renderW, renderH);
    }
    if (displayChanged || dprChanged) {
      this.resetHistory();
    } else if (renderChanged) {
      // Smooth dynamic-resolution transition: display-tier `TemporalHistory` stays
      // intact while render-tier GI/Specular/PrevVelocity histories were GPU-resampled.
      this.gpuCulling.invalidateHiZ();
    }
  }

  resize(nextWidth: number, nextHeight: number): void {
    const w = Math.max(2, Math.floor(nextWidth));
    const h = Math.max(2, Math.floor(nextHeight));
    const expectedCanvasW = Math.max(2, Math.floor(w * this.appliedDpr));
    const expectedCanvasH = Math.max(2, Math.floor(h * this.appliedDpr));
    if (
      this.hostWidth === w
      && this.hostHeight === h
      && Math.abs(this.platform.renderer.domElement.width - expectedCanvasW) <= 1
      && Math.abs(this.platform.renderer.domElement.height - expectedCanvasH) <= 1
    ) {
      return;
    }
    this.hostWidth = w;
    this.hostHeight = h;
    const next = computeResolutionTiers(
      w,
      h,
      this.lastResolutionConfig,
      this.dynamicResolution.currentScale,
    );
    this.applyResolutionTiers(next, true, true, true, true, false);
  }

  dispose(): void {
    const renderer = this.platform.renderer;
    for (const listener of this.disposeListeners) {
      listener();
    }
    this.pool.disposeAll((rt) => rt.dispose());
    for (const rt of this.perSignalFallbacks.values()) rt.dispose();
    this.perSignalFallbacks.clear();
    this.clusters.dispose(renderer);
    this.lights.dispose(renderer);
    this.materials.dispose(renderer);
    this.decals.dispose(renderer);
    this.dynamicMotion.dispose(renderer);
    this.shadowAtlas.dispose();
    this.restirDi.dispose(renderer);
    this.shadowBlockerHiZ.dispose(renderer);
    this.sigmaShadow.dispose();
    this.sharc.dispose(renderer);
    this.hizPyramid.dispose();
    this.xegtaoPyramid.dispose();
    this.sourcePyramid.dispose();
    this.blueNoise64.dispose();
    this.reflectionPyramid.dispose();
    this.bendSss.dispose(renderer);
    this.ssRestir.dispose(renderer);
    this.reflectionProbes.dispose();
    this.vrrt.dispose();
    this.sharedVisibility.dispose(renderer);
    this.froxelVolume.dispose(renderer);
    this.avboit.dispose(renderer);
    this.caustics.dispose();
    this.atmosphere.dispose();
    this.weather.dispose();
    this.gpuCulling.dispose(renderer);
    this.iesAtlas.dispose();
    this.cookieAtlas.dispose();
    this.areaLightPrefilter.dispose();
    // ltcMat / ltcAmp are shared singleton DataTextures owned by
    // RectAreaLightTexturesLib; disposing them would break a later runtime.
    this.froxelInject.dispose();
    this.gbufferDepthTexture?.dispose();
    this.sceneDepth.dispose();
    this.splitCompareTarget.dispose();
    for (const mat of this.ownedMaterials) {
      mat.dispose();
    }
    this.ownedMaterials.length = 0;
    this.defaultShadowMaterial.dispose();
    this.defaultDepthMaterial.dispose();
    this.noCasterDepthMaterial.dispose();
    this.platform.dispose();
  }
}
