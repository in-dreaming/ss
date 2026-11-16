import {
  Color,
  DataArrayTexture,
  DataTexture,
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
  decodeNormal,
  dot,
  float,
  makeFullscreenMaterial,
  modelViewProjection,
  normalize,
  positionView,
  reflect,
  screenUV,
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
import { constantSignalStats, readRenderTargetStats } from '../../platform/three/readback.js';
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
import { ShadowAtlasController } from '../lighting/shadowAtlas.js';
import { ConservativeHiZPyramid } from '../reflection/hizPyramid.js';
import { ReflectionProbeController } from '../reflection/reflectionProbes.js';
import {
  SPECULAR_HISTORY_SIGNAL,
  SSR_HIT_BUFFER_SIGNAL,
} from '../reflection/specularResolve.js';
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

const FULLRES_HDR_SIGNALS: readonly FrameSignal[] = [
  'DirectDiffuseIrradiance',
  'DirectSpecularRadiance',
  'SourceRadiance',
  'DirectionalRadiance',
  'IndirectDiffuseIrradiance',
  'IndirectSpecularRadiance',
  'ReflectionSourceHDR',
  'ClearOpaqueHDR',
  'OpaqueFogHDR',
  'FogPrefix',
  'FoggedHDR',
  'FinalHDR',
  'GIHistory',
  'TemporalHistory',
];

const QUARTER_HDR_SIGNALS: readonly FrameSignal[] = [
  'AOFilteredDepth',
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
  readonly resolution: TslUniform<Vector2>;
  readonly frame: TslUniform<number>;
  readonly jitter: TslUniform<Vector2>;
  readonly exposure: TslUniform<number>;
  readonly strictMiss: TslUniform<number>;
  readonly depthScale: TslUniform<number>;
  readonly camTanHalfFov: TslUniform<number>;
  readonly camAspect: TslUniform<number>;
  readonly camWorldPos: TslUniform<Vector3>;
  readonly cameraMotionUV: TslUniform<Vector2>;
  readonly lightRows: MatrixRowUniforms;
  readonly prevRows: MatrixRowUniforms;
  readonly camWorldRow0: TslUniform<Vector4>;
  readonly camWorldRow1: TslUniform<Vector4>;
  readonly camWorldRow2: TslUniform<Vector4>;
}

export interface SharedEnvironmentState {
  readonly textureRef: { value: unknown };
  readonly envTexNode: TslTextureNode;
  readonly envReflTexNode: TslTextureNode;
  readonly envMissTexNode: TslTextureNode;
  readonly envIntensity: TslUniform<number>;
  readonly envRotation: TslUniform<number>;
  readonly envBackgroundOn: TslUniform<number>;
  readonly envDiffuseOn: TslUniform<number>;
  readonly envSpecularOn: TslUniform<number>;
  readonly giMissFallbackOn: TslUniform<number>;
  equirectUV(direction: TslNode): TslNode;
  viewToWorldDir(viewDir: TslNode): TslNode;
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
  readonly sceneDepth: RenderTarget;
  readonly froxelInject: RenderTarget;
  readonly shadowFrustum = new ShadowFrustumController();
  readonly matrixTracker: FrameMatrixTracker;
  readonly defaultShadowMaterial: MeshBasicNodeMaterial;
  readonly defaultDepthMaterial: MeshBasicNodeMaterial;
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
  /** §5.1: 6-level conservative Min/Max Hi-Z depth pyramid (`1/2 .. 1/64`). */
  readonly hizPyramid: ConservativeHiZPyramid;
  /** §5.3: Box/Sphere Parallax-Corrected Reflection Probes + Planar Reflection controller. */
  readonly reflectionProbes: ReflectionProbeController;

  readonly frameUniforms: SharedFrameUniforms;
  readonly envState: SharedEnvironmentState;
  readonly transparencyContext: SharedTransparencyContext;
  /** Aggregated uniform dictionary exposed for diagnostics / legacy handle view. */
  readonly allUniforms: Record<string, TslUniform<any>> = {};

  private readonly boundSignalNodes = new Map<GraphSignal, TslTextureNode[]>();
  private readonly boundEnvNodes: TslTextureNode[] = [];
  private readonly activeFallbackPolicies = new Map<GraphSignal, SignalFallbackPolicy>();
  private readonly localResizerSpecs = new Map<LocalSignal, 'render' | 'half' | 'quarter'>();
  private readonly resetListeners: Array<() => void> = [];
  private readonly fxaaListeners: Array<(enabled: boolean) => void> = [];
  private readonly frustumListeners: Array<(snap: ShadowFrustumSnapshot) => void> = [];
  private fxaaEnabledState = false;

  constructor(platform: ThreePlatformContext, initialConfig: RendererConfig) {
    this.platform = platform;
    const { width, height } = platform;

    this.gbuffer = makeRenderTarget(width, height, { count: 4, depth: true, hdr: false });
    const gbufferNames = ['output', 'g1', 'g2', 'g3'] as const;
    for (let i = 0; i < 4; i += 1) {
      const tex = this.gbuffer.textures[i];
      if (tex) tex.name = gbufferNames[i]!;
    }
    this.sceneDepth = makeRenderTarget(width, height, { hdr: true, depth: true });
    this.froxelInject = makeRenderTarget(FROXEL_ATLAS_W, FROXEL_ATLAS_H, { hdr: true });

    for (const signal of FULLRES_HDR_SIGNALS) {
      this.pool.registerSingle(signal, makeRenderTarget(width, height, { hdr: true }));
    }
    for (const signal of QUARTER_HDR_SIGNALS) {
      this.pool.registerSingle(
        signal,
        makeRenderTarget(Math.ceil(width / 4), Math.ceil(height / 4), { hdr: true }),
      );
    }

    // `depth: true` already gives the atlas a depth renderbuffer for z-testing.
    // Attaching a full DepthTexture here wasted ~16 MiB of VRAM: no shader ever
    // sampled it (shadow depth is stored in the COLOR attachment instead).
    const shadowTarget = makeRenderTarget(SHADOW_MAP_SIZE, SHADOW_MAP_SIZE, { hdr: true, depth: true });
    this.pool.registerSingle('ShadowDepth', shadowTarget);
    this.pool.registerSingle('VelocityBuffer', makeRenderTarget(width, height, { hdr: true }));
    this.pool.registerSingle('FroxelGrid', makeRenderTarget(FROXEL_ATLAS_W, FROXEL_ATLAS_H, { hdr: true }));
    this.pool.registerSingle('TransparentAccum', makeRenderTarget(width, height, { hdr: true, depth: true }));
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

    this.frameUniforms = {
      resolution: uniform(new Vector2(width, height)),
      frame: uniform(0),
      jitter: uniform(new Vector2(0, 0)),
      exposure: uniform(1),
      strictMiss: uniform(initialConfig.inputMode === 'strict_screen' ? 1 : 0),
      depthScale: uniform(100),
      camTanHalfFov: uniform(Math.tan((60 * Math.PI) / 360)),
      camAspect: uniform(width / height),
      camWorldPos: uniform(new Vector3(0, 1.6, 4)),
      cameraMotionUV: uniform(new Vector2(0, 0)),
      lightRows,
      prevRows,
      camWorldRow0: uniform(new Vector4(1, 0, 0, 0)),
      camWorldRow1: uniform(new Vector4(0, 1, 0, 0)),
      camWorldRow2: uniform(new Vector4(0, 0, 1, 0)),
    };

    this.registerUniforms({
      resolution: this.frameUniforms.resolution,
      frame: this.frameUniforms.frame,
      jitter: this.frameUniforms.jitter,
      exposure: this.frameUniforms.exposure,
      strictMiss: this.frameUniforms.strictMiss,
      depthScale: this.frameUniforms.depthScale,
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
    });

    this.defaultShadowMaterial = new MeshBasicNodeMaterial();
    this.defaultShadowMaterial.side = 2; // DoubleSide
    assignMaterialNodes(this.defaultShadowMaterial, {
      colorNode: vec4(
        clamp(modelViewProjection.z.div(modelViewProjection.w), 0, 1),
      ),
    });

    this.defaultDepthMaterial = new MeshBasicNodeMaterial();
    assignMaterialNodes(this.defaultDepthMaterial, {
      colorNode: vec4(
        clamp(positionView.z.mul(-1).div(this.frameUniforms.depthScale), 0, 1),
        positionView.z.mul(-1),
        0,
        1,
      ),
    });

    const envIntensity = uniform(1);
    const envRotation = uniform(0);
    const envBackgroundOn = uniform(0);
    const envDiffuseOn = uniform(0);
    const envSpecularOn = uniform(0);
    const giMissFallbackOn = uniform(0);

    const equirectUV = (direction: TslNode): TslNode =>
      vec2(
        atan(direction.z, direction.x).div(6.2831853).add(0.5).add(envRotation),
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
    const decodedViewNormal = normalize(
      decodeNormal(texture(g1Tex, uv()).rgb).add(vec3(0, 0, 0.0001)),
    );
    const envSurfaceDir = viewToWorldDir(decodedViewNormal);
    const envReflDir = viewToWorldDir(reflect(viewRayDir, decodedViewNormal));
    const envMissDir = viewToWorldDir(viewRayDir);

    const envTexNode = texture(platform.blackPlaceholderTex, equirectUV(envSurfaceDir));
    const envReflTexNode = texture(platform.blackPlaceholderTex, equirectUV(envReflDir));
    const envMissTexNode = texture(platform.blackPlaceholderTex, equirectUV(envMissDir));
    this.boundEnvNodes.push(envTexNode, envReflTexNode, envMissTexNode);

    this.envState = {
      textureRef: { value: platform.blackPlaceholderTex },
      envTexNode,
      envReflTexNode,
      envMissTexNode,
      envIntensity,
      envRotation,
      envBackgroundOn,
      envDiffuseOn,
      envSpecularOn,
      giMissFallbackOn,
      equirectUV,
      viewToWorldDir,
      viewToWorldPos,
    };

    this.registerUniforms({
      envIntensity,
      envRotation,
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
    this.areaLightPrefilter = new AreaLightPrefilter(platform);
    this.hizPyramid = new ConservativeHiZPyramid(width, height, this.sceneDepth);
    this.reflectionProbes = new ReflectionProbeController(this);
    this.ensureLocalSignalTarget(SSR_HIT_BUFFER_SIGNAL, 'render', { hdr: true });
    this.ensureLocalSignalTarget(SPECULAR_HISTORY_SIGNAL, 'render', { hdr: true });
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
    scale: 'render' | 'half' | 'quarter' = 'render',
    opts: RenderTargetOptions = { hdr: true },
  ): RenderTarget {
    if (this.pool.has(signal)) return this.pool.current(signal);
    const divisor = scale === 'quarter' ? 4 : scale === 'half' ? 2 : 1;
    const w = divisor > 1 ? Math.ceil(this.platform.width / divisor) : this.platform.width;
    const h = divisor > 1 ? Math.ceil(this.platform.height / divisor) : this.platform.height;
    const rt = makeRenderTarget(w, h, opts);
    this.pool.registerSingle(signal, rt);
    this.localResizerSpecs.set(signal, scale);
    return rt;
  }

  /**
   * Create a rebindable TSL TextureNode reading `signal`.
   * Automatically tracks `pool` fallback/passthrough overrides when passes are skipped!
   */
  sampleSignal(signal: GraphSignal, coords?: TslNode): TslTextureNode {
    const activeTarget = this.pool.resolve(signal);
    const tex = activeTarget.textures[0]!;
    const node = texture(tex, coords ?? uv());
    const list = this.boundSignalNodes.get(signal) ?? [];
    list.push(node);
    this.boundSignalNodes.set(signal, list);
    return node;
  }

  /**
   * Explicit-LOD (`textureSampleLevel` / `textureLoad`) signal lookup.
   * Safe inside non-uniform WGSL control flow (`Loop` / `If` / `Break`) while
   * still participating in dynamic `ResourcePool` fallback rebinding.
   */
  sampleSignalLevel(signal: GraphSignal, coords?: TslNode, level: TslInput = 0): TslTextureNode {
    const activeTarget = this.pool.resolve(signal);
    const tex = activeTarget.textures[0]!;
    const node = textureLevel(tex, coords ?? uv(), level);
    const list = this.boundSignalNodes.get(signal) ?? [];
    list.push(node);
    this.boundSignalNodes.set(signal, list);
    return node;
  }

  gbufferSample(attachmentIndex: 0 | 1 | 2 | 3, coords?: TslNode): TslTextureNode {
    return texture(this.gbuffer.textures[attachmentIndex]!, coords ?? uv());
  }

  viewPositionAt(sampleUV: TslNode): {
    readonly z: TslNode;
    readonly normDepth: TslNode;
    readonly geom: TslNode;
    readonly position: TslNode;
  } {
    const sd = texture(this.sceneDepth.textures[0]!, sampleUV);
    const z = sd.g;
    const ndc = vec2(sampleUV.x.mul(2).sub(1), float(1).sub(sampleUV.y.mul(2)));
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

  geometryMask(): TslNode {
    const g0Alpha = texture(this.gbuffer.textures[0]!, uv()).a;
    return clamp(g0Alpha.mul(100000), 0, 1);
  }

  /** Helper to create a fullscreen pass executor writing to `signal`. */
  writeSignalPass(signal: GraphSignal, build: () => TslNode): () => void {
    const material = makeFullscreenMaterial(build);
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

  /** Bind semantic `zero` fallback RT to `signal` and rebind all sampling nodes. */
  bindZeroFallback(signal: GraphSignal): void {
    this.platform.ensureFallbacksCleared();
    this.pool.setOverride(signal, this.platform.fallbacks.zero);
    this.activeFallbackPolicies.set(signal, 'zero');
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
        ? this.platform.fallbacks.white
        : policy === 'identity_fog'
          ? this.platform.fallbacks.identityFog
          : this.platform.fallbacks.zero;
      this.pool.setOverride(signal, fbTarget);
      this.rebindSignalNodes(signal);
    }

    for (const { signal, target } of passthroughs) {
      if (!this.pool.has(target)) continue;
      this.pool.setOverride(signal, this.pool.resolve(target));
      this.rebindSignalNodes(signal);
    }
  }

  private rebindSignalNodes(signal: GraphSignal): void {
    const nodes = this.boundSignalNodes.get(signal);
    if (!nodes || nodes.length === 0) return;
    const tex = this.pool.resolve(signal).textures[0];
    for (const node of nodes) {
      node.value = tex;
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
    this.gbuffer.samples = samples >= 4 ? 4 : 0;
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

  async readSignalStats(
    signal: GraphSignal | 'GBuffer' | 'FroxelInject' | 'History' | 'GIHistory',
  ): Promise<SignalStats> {
    if (signal === 'GBuffer') {
      return readRenderTargetStats(this.platform.renderer, this.gbuffer, signal);
    }
    if (signal === 'FroxelInject') {
      return readRenderTargetStats(this.platform.renderer, this.froxelInject, signal);
    }
    const mapped: GraphSignal = signal === 'History' ? 'TemporalHistory' : signal;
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
    const target = this.pool.resolve(mapped);
    return readRenderTargetStats(this.platform.renderer, target, signal);
  }

  resetHistory(): void {
    for (const listener of this.resetListeners) {
      listener();
    }
    this.pool.invalidateAll('reset');
    this.matrixTracker.reset(this.platform.camera);
  }

  /**
   * §1.1 / §6.4: a light count, position, colour or shadow-slot change
   * invalidates the temporal / GI / fog histories WITHOUT resetting camera
   * matrices (that would be a different kind of discontinuity).
   */
  invalidateLightingHistory(): void {
    for (const listener of this.resetListeners) {
      listener();
    }
    this.pool.invalidateAll('lighting_revision');
  }

  updateFrameMatrices(worldLightDir: Vector3): void {
    const res = this.matrixTracker.update(
      this.platform.camera,
      this.shadowFrustum.camera,
      worldLightDir,
    );
    this.frameUniforms.lightRows.row0.value = res.lightRows[0];
    this.frameUniforms.lightRows.row1.value = res.lightRows[1];
    this.frameUniforms.lightRows.row2.value = res.lightRows[2];
    this.frameUniforms.lightRows.row3.value = res.lightRows[3];

    this.frameUniforms.prevRows.row0.value = res.prevRows[0];
    this.frameUniforms.prevRows.row1.value = res.prevRows[1];
    this.frameUniforms.prevRows.row2.value = res.prevRows[2];
    this.frameUniforms.prevRows.row3.value = res.prevRows[3];

    this.frameUniforms.camWorldPos.value.copy(res.camWorldPos);
    this.frameUniforms.cameraMotionUV.value.set(res.cameraMotionUV[0], res.cameraMotionUV[1]);

    this.frameUniforms.camWorldRow0.value = res.camWorldRows[0];
    this.frameUniforms.camWorldRow1.value = res.camWorldRows[1];
    this.frameUniforms.camWorldRow2.value = res.camWorldRows[2];

    if (this.allUniforms['lightDirectionView']) {
      (this.allUniforms['lightDirectionView'].value as Vector3).copy(res.lightDirectionView);
    }
    this.transparencyContext.lightDirectionView.value.copy(res.lightDirectionView);

    this.frameUniforms.camTanHalfFov.value = res.camTanHalfFov;
    this.frameUniforms.camAspect.value = res.camAspect;
  }

  resize(nextWidth: number, nextHeight: number): void {
    const w = Math.max(2, Math.floor(nextWidth));
    const h = Math.max(2, Math.floor(nextHeight));
    if (this.platform.renderer.domElement.width === w && this.platform.renderer.domElement.height === h) {
      return;
    }
    this.platform.resize(w, h);
    this.gbuffer.setSize(w, h);
    this.sceneDepth.setSize(w, h);
    this.transparencyContext.sceneDepthTexNode.value = this.sceneDepth.textures[0];

    for (const signal of FULLRES_HDR_SIGNALS) {
      this.pool.current(signal).setSize(w, h);
    }
    for (const signal of QUARTER_HDR_SIGNALS) {
      this.pool.current(signal).setSize(Math.ceil(w / 4), Math.ceil(h / 4));
    }
    for (const signal of ['VelocityBuffer', 'TransparentAccum'] as const) {
      this.pool.current(signal).setSize(w, h);
    }
    for (const [localSignal, scale] of this.localResizerSpecs) {
      if (this.pool.has(localSignal)) {
        const divisor = scale === 'quarter' ? 4 : scale === 'half' ? 2 : 1;
        this.pool.current(localSignal).setSize(
          divisor > 1 ? Math.ceil(w / divisor) : w,
          divisor > 1 ? Math.ceil(h / divisor) : h,
        );
      }
    }

    this.frameUniforms.resolution.value = new Vector2(w, h);
    this.frameUniforms.camAspect.value = w / h;
    this.clusters.resize(w, h);
    this.hizPyramid.resize(w, h);
    this.resetHistory();
  }

  dispose(): void {
    this.pool.disposeAll((rt) => rt.dispose());
    this.shadowAtlas.dispose();
    this.hizPyramid.dispose();
    this.reflectionProbes.dispose();
    this.iesAtlas.dispose();
    this.cookieAtlas.dispose();
    this.areaLightPrefilter.dispose();
    // ltcMat / ltcAmp are shared singleton DataTextures owned by
    // RectAreaLightTexturesLib; disposing them would break a later runtime.
    this.froxelInject.dispose();
    this.sceneDepth.dispose();
    this.defaultShadowMaterial.dispose();
    this.defaultDepthMaterial.dispose();
    this.platform.dispose();
  }
}
