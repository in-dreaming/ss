/**
 * Chapter 4 (`docs/todo_features.md` §4.1–§4.4): Configurable 3D StorageTexture
 * Froxel Volumetric Fog Engine.
 *
 * Replaces the hardcoded `80×45×24` 2D slice atlas with SIX real WebGPU 3D
 * `Storage3DTexture` volumes (`rgba16float`, dynamically resized to
 * `ceil(W/tilePixels) × ceil(H/tilePixels) × depthSlices`):
 *   - `injectTex3D`        : `(q.r, q.g, q.b, g_eff)` current-frame source
 *   - `extinctionTex3D`    : `(sigma_t.r, sigma_t.g, sigma_t.b, sigma_s_lum)`
 *   - `historyTex3D[0|1]`  : ping-pong temporally reprojected `(q.rgb, blendW)`
 *   - `prefixScatterTex3D` : integrated `(S.r, S.g, S.b, T_lum)`
 *   - `prefixTransTex3D`   : integrated `(T.r, T.g, T.b, tau_s)`
 *
 * Plus:
 *   - Deterministic seamless 32³ `Data3DTexture` (`noiseTex3D`) for 3D density
 *     volumes (`noise_box`);
 *   - Creation-order-independent additive Local Fog Volumes storage buffer
 *     (`MAX_LOCAL_FOG_VOLUMES = 64`, supporting `box`, `sphere`, `noise_box`);
 *   - 3D world-space temporal reprojection with automatic history invalidation
 *     on `lightingRevision`, `mediumRevision`, grid resize, or camera cut;
 *   - On-demand GPU `statsKernel` + `getArrayBufferAsync` readback (`readStats`).
 */
import {
  ClampToEdgeWrapping,
  Color,
  Data3DTexture,
  HalfFloatType,
  LinearFilter,
  RepeatWrapping,
  RGBAFormat,
  Storage3DTexture,
  UnsignedByteType,
  Vector3,
  Vector4,
  type WebGPURenderer,
} from 'three/webgpu';
import {
  Fn,
  If,
  Loop,
  abs,
  asComputeRenderer,
  clamp,
  disposeStorageAttributes,
  dot,
  exp,
  float,
  floor,
  fract,
  instanceIndex,
  ivec3,
  length,
  max,
  min,
  mix,
  normalize,
  pow,
  select,
  sin,
  sqrt,
  step,
  storage,
  StorageBufferAttribute,
  storageTexture3D,
  texture3DLevel,
  uint,
  uniform,
  uvec3,
  vec2,
  vec3,
  vec4,
  type TslNode,
  type TslStorageAttribute,
  type TslStorageNode,
  type TslUniform,
} from '../../platform/three/tsl.js';
import type { RendererConfig } from '../../contracts/index.js';
import type { RenderSession } from '../session/RenderSession.js';
import {
  accumulateAirLightInscatter,
  henyeyGreensteinPhaseNode,
} from '../lighting/airLightScatter.js';
import { sampleVolumetricSunShadow } from '../lighting/shadowSampling.js';
import {
  computeFroxelDimensions,
  DEFAULT_GLOBAL_FOG_MEDIUM,
  fogHistoryAlpha,
  hashMediumRevision,
  MAX_LOCAL_FOG_VOLUMES,
  REC709_LUMA,
  VOLUMETRIC_SELF_SHADOW_STEPS,
  type FroxelGridDimensions,
  type GlobalFogMediumParams,
  type LocalFogVolumeSpec,
} from './froxelMath.js';

const VOLUME_STRIDE_VEC4 = 6;
const NOISE_3D_SIZE = 32;
const STATS_VEC4_COUNT = 8;

export interface FroxelStats {
  readonly gridX: number;
  readonly gridY: number;
  readonly gridZ: number;
  readonly tilePixels: number;
  readonly depthSlices: number;
  readonly activeLocalVolumes: number;
  readonly mediumRevision: number;
  readonly lastResetReason: string | null;
  readonly historyValid: boolean;
  readonly historyAlpha: number;
  readonly qMean: readonly [number, number, number];
  readonly qMaxLuma: number;
  readonly histMean: readonly [number, number, number];
  readonly temporalReuseMean: number;
  readonly transmittanceMean: readonly [number, number, number];
  readonly transmittanceMin: readonly [number, number, number];
  readonly tauSMean: number;
  readonly tauSMax: number;
  readonly scatterMean: readonly [number, number, number];
  readonly scatterMax: number;
  readonly sigmaTMean: number;
  readonly sigmaSMean: number;
  readonly sigmaSMax: number;
  readonly qSpreadContrast: number;
  readonly nanCount: number;
}

export interface FroxelVolumeUniforms {
  readonly gridSize: TslUniform<Vector3>;
  readonly maxDistance: TslUniform<number>;
  readonly globalDensity: TslUniform<number>;
  readonly globalAlbedo: TslUniform<Vector3>;
  readonly globalAbsorptionWeights: TslUniform<Vector3>;
  readonly globalPhaseG: TslUniform<number>;
  readonly heightFalloff: TslUniform<number>;
  readonly baseHeight: TslUniform<number>;
  readonly ambientColor: TslUniform<Color>;
  readonly sunScatterGain: TslUniform<number>;
  readonly ambientScatterGain: TslUniform<number>;
  readonly lightInscatterOn: TslUniform<number>;
  readonly volumetricShadowsOn: TslUniform<number>;
  /** §12.4: Heterogeneous sun-direction volumetric self-shadowing gate (`fog.selfShadowing`). */
  readonly selfShadowingOn: TslUniform<number>;
  readonly rgbTransmittanceOn: TslUniform<number>;
  readonly localVolumeCount: TslUniform<number>;
  readonly historyAlpha: TslUniform<number>;
  readonly historyValid: TslUniform<number>;
  readonly subSliceJitterOn: TslUniform<number>;
  readonly fogEnabled: TslUniform<number>;
  readonly froxelActive: TslUniform<number>;
  readonly sunDirectionWorld: TslUniform<Vector3>;
  readonly sunColor: TslUniform<Color>;
  readonly sunIntensity: TslUniform<number>;
  readonly prevViewRow0: TslUniform<Vector4>;
  readonly prevViewRow1: TslUniform<Vector4>;
  readonly prevViewRow2: TslUniform<Vector4>;
  readonly prevCamWorldPos: TslUniform<Vector3>;
  readonly prevCamTanHalfFov: TslUniform<number>;
  readonly prevCamAspect: TslUniform<number>;
}

/** Deterministic integer hash for seamless 3D tileable density noise generation. */
function hash3i(x: number, y: number, z: number, period: number, seed: number): number {
  const px = ((x % period) + period) % period;
  const py = ((y % period) + period) % period;
  const pz = ((z % period) + period) % period;
  let h = (Math.imul(px, 374761393) + Math.imul(py, 668265263) + Math.imul(pz, 2147483647) + seed) >>> 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177) >>> 0;
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

function samplePeriodicValue3D(
  x: number,
  y: number,
  z: number,
  period: number,
  seed: number,
): number {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fy = y - iy;
  const fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const uz = fz * fz * (3 - 2 * fz);

  const c000 = hash3i(ix, iy, iz, period, seed);
  const c100 = hash3i(ix + 1, iy, iz, period, seed);
  const c010 = hash3i(ix, iy + 1, iz, period, seed);
  const c110 = hash3i(ix + 1, iy + 1, iz, period, seed);
  const c001 = hash3i(ix, iy, iz + 1, period, seed);
  const c101 = hash3i(ix + 1, iy, iz + 1, period, seed);
  const c011 = hash3i(ix, iy + 1, iz + 1, period, seed);
  const c111 = hash3i(ix + 1, iy + 1, iz + 1, period, seed);

  const x00 = c000 + (c100 - c000) * ux;
  const x10 = c010 + (c110 - c010) * ux;
  const x01 = c001 + (c101 - c001) * ux;
  const x11 = c011 + (c111 - c011) * ux;
  const y0 = x00 + (x10 - x00) * uy;
  const y1 = x01 + (x11 - x01) * uy;
  return y0 + (y1 - y0) * uz;
}

/**
 * Deterministic seamless 32³ volumetric density `Data3DTexture`:
 * R = multi-octave billow FBM density, G = high-freq detail, B = coarse blobs, A = 1.
 */
function buildFogNoise3DTexture(): Data3DTexture {
  const n = NOISE_3D_SIZE;
  const data = new Uint8Array(n * n * n * 4);
  for (let z = 0; z < n; z += 1) {
    for (let y = 0; y < n; y += 1) {
      for (let x = 0; x < n; x += 1) {
        const u = x / n;
        const v = y / n;
        const w = z / n;
        const o1 = samplePeriodicValue3D(u * 4, v * 4, w * 4, 4, 17);
        const o2 = samplePeriodicValue3D(u * 8, v * 8, w * 8, 8, 53);
        const o3 = samplePeriodicValue3D(u * 16, v * 16, w * 16, 16, 109);
        const fbm = o1 * 0.56 + o2 * 0.30 + o3 * 0.14;
        // Billow shaping accentuates wispy volumetric pockets vs clear gaps.
        const billow = Math.min(1, Math.max(0, (fbm - 0.22) * 1.65));
        const idx = (z * n * n + y * n + x) * 4;
        data[idx] = Math.round(billow * 255);
        data[idx + 1] = Math.round(o2 * 255);
        data[idx + 2] = Math.round(o1 * 255);
        data[idx + 3] = 255;
      }
    }
  }
  const tex = new Data3DTexture(data, n, n, n);
  tex.format = RGBAFormat;
  tex.type = UnsignedByteType;
  tex.magFilter = LinearFilter;
  tex.minFilter = LinearFilter;
  tex.wrapS = RepeatWrapping;
  tex.wrapT = RepeatWrapping;
  tex.wrapR = RepeatWrapping;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  return tex;
}

function makeStorage3D(w: number, h: number, d: number, name: string): Storage3DTexture {
  const tex = new Storage3DTexture(w, h, d);
  tex.name = name;
  tex.format = RGBAFormat;
  tex.type = HalfFloatType;
  tex.magFilter = LinearFilter;
  tex.minFilter = LinearFilter;
  tex.wrapS = ClampToEdgeWrapping;
  tex.wrapT = ClampToEdgeWrapping;
  tex.wrapR = ClampToEdgeWrapping;
  tex.generateMipmaps = false;
  return tex;
}

function createZeroVec4(x = 0, y = 0, z = 0, w = 0): Vector4 {
  return new Vector4(x, y, z, w);
}

export class FroxelVolumeState {
  readonly injectTex3D: Storage3DTexture;
  readonly extinctionTex3D: Storage3DTexture;
  readonly historyTex3D: readonly [Storage3DTexture, Storage3DTexture];
  readonly prefixScatterTex3D: Storage3DTexture;
  readonly prefixTransTex3D: Storage3DTexture;
  readonly noiseTex3D: Data3DTexture;

  readonly localVolumeAttr: TslStorageAttribute;
  readonly localVolumesNode: TslStorageNode;
  readonly statsAttr: TslStorageAttribute;
  readonly statsNode: TslStorageNode;

  readonly uniforms: FroxelVolumeUniforms;

  private dims: FroxelGridDimensions;
  private globalParams: GlobalFogMediumParams = { ...DEFAULT_GLOBAL_FOG_MEDIUM };
  private globalOverride: Partial<GlobalFogMediumParams> | null = null;
  private sceneDefaultVolumes: LocalFogVolumeSpec[] = [];
  private volumeOverride: LocalFogVolumeSpec[] | null = null;
  private activeVolumes: LocalFogVolumeSpec[] = [];
  private readonly volumeData = new Float32Array(MAX_LOCAL_FOG_VOLUMES * VOLUME_STRIDE_VEC4 * 4);

  private mediumHash = 0;
  private mediumRev = 1;
  private lastLightingRev = -1;
  private lastMaxDistance = 40;
  private lastSelfShadowing = true;
  private historyReadIndex: 0 | 1 = 0;
  private historyValidFlag = false;
  private lastReset: string | null = 'initial';
  private suppressAutoReset = false;

  private readonly injectKernel: TslNode;
  private readonly temporalKernel0to1: TslNode;
  private readonly temporalKernel1to0: TslNode;
  private readonly integrateKernelFrom1: TslNode;
  private readonly integrateKernelFrom0: TslNode;
  private readonly statsKernelFrom1: TslNode;
  private readonly statsKernelFrom0: TslNode;

  constructor(
    private readonly session: RenderSession,
    initialConfig: RendererConfig,
  ) {
    this.dims = computeFroxelDimensions(
      session.platform.width,
      session.platform.height,
      initialConfig.fog.tilePixels,
      initialConfig.fog.depthSlices,
    );
    this.lastMaxDistance = initialConfig.fog.maxDistanceMeters;
    this.lastSelfShadowing = initialConfig.fog.selfShadowing;

    const { gridX, gridY, gridZ } = this.dims;
    this.injectTex3D = makeStorage3D(gridX, gridY, gridZ, 'FroxelInject3D');
    this.extinctionTex3D = makeStorage3D(gridX, gridY, gridZ, 'FroxelExtinction3D');
    this.historyTex3D = [
      makeStorage3D(gridX, gridY, gridZ, 'FroxelHistory3D_A'),
      makeStorage3D(gridX, gridY, gridZ, 'FroxelHistory3D_B'),
    ];
    this.prefixScatterTex3D = makeStorage3D(gridX, gridY, gridZ, 'FroxelPrefixScatter3D');
    this.prefixTransTex3D = makeStorage3D(gridX, gridY, gridZ, 'FroxelPrefixTrans3D');
    this.noiseTex3D = buildFogNoise3DTexture();

    this.localVolumeAttr = new StorageBufferAttribute(
      MAX_LOCAL_FOG_VOLUMES * VOLUME_STRIDE_VEC4,
      4,
    ) as TslStorageAttribute;
    this.localVolumesNode = storage(
      this.localVolumeAttr,
      'vec4',
      MAX_LOCAL_FOG_VOLUMES * VOLUME_STRIDE_VEC4,
    ).toReadOnly();

    this.statsAttr = new StorageBufferAttribute(STATS_VEC4_COUNT, 4) as TslStorageAttribute;
    this.statsNode = storage(this.statsAttr, 'vec4', STATS_VEC4_COUNT);

    this.uniforms = {
      gridSize: uniform(new Vector3(gridX, gridY, gridZ)),
      maxDistance: uniform(initialConfig.fog.maxDistanceMeters),
      globalDensity: uniform(initialConfig.fog.mode === 'off' ? 0 : DEFAULT_GLOBAL_FOG_MEDIUM.density),
      globalAlbedo: uniform(new Vector3(...DEFAULT_GLOBAL_FOG_MEDIUM.albedo)),
      globalAbsorptionWeights: uniform(new Vector3(...DEFAULT_GLOBAL_FOG_MEDIUM.absorptionWeights)),
      globalPhaseG: uniform(DEFAULT_GLOBAL_FOG_MEDIUM.phaseG),
      heightFalloff: uniform(DEFAULT_GLOBAL_FOG_MEDIUM.heightFalloff),
      baseHeight: uniform(DEFAULT_GLOBAL_FOG_MEDIUM.baseHeight),
      ambientColor: uniform(new Color(...DEFAULT_GLOBAL_FOG_MEDIUM.ambientColor)),
      sunScatterGain: uniform(DEFAULT_GLOBAL_FOG_MEDIUM.sunScatterGain),
      ambientScatterGain: uniform(DEFAULT_GLOBAL_FOG_MEDIUM.ambientScatterGain),
      lightInscatterOn: uniform(initialConfig.fog.lightInscatter ? 1 : 0),
      volumetricShadowsOn: uniform(initialConfig.lighting.shadowMaps ? 1 : 0),
      selfShadowingOn: uniform(initialConfig.fog.selfShadowing ? 1 : 0),
      rgbTransmittanceOn: uniform(initialConfig.fog.transmittance === 'rgb' ? 1 : 0),
      localVolumeCount: uniform(0),
      historyAlpha: uniform(fogHistoryAlpha(initialConfig.fog.historyMaxFrames)),
      historyValid: uniform(0),
      subSliceJitterOn: uniform(initialConfig.fog.historyMaxFrames > 0 ? 1 : 0),
      fogEnabled: uniform(initialConfig.fog.mode === 'off' ? 0 : 1),
      froxelActive: uniform(initialConfig.fog.mode === 'froxel' ? 1 : 0),
      sunDirectionWorld: uniform(new Vector3(0.4, 0.8, 0.3).normalize()),
      sunColor: uniform(new Color(1, 0.96, 0.9)),
      sunIntensity: uniform(2.0),
      prevViewRow0: uniform(createZeroVec4(1, 0, 0, 0)),
      prevViewRow1: uniform(createZeroVec4(0, 1, 0, 0)),
      prevViewRow2: uniform(createZeroVec4(0, 0, 1, 0)),
      prevCamWorldPos: uniform(new Vector3(0, 1.6, 4)),
      prevCamTanHalfFov: uniform(Math.tan((60 * Math.PI) / 360)),
      prevCamAspect: uniform(session.platform.width / Math.max(1, session.platform.height)),
    };

    session.registerUniforms({
      froxelGridSize: this.uniforms.gridSize,
      froxelPhaseG: this.uniforms.globalPhaseG,
      froxelHistoryAlpha: this.uniforms.historyAlpha,
      froxelHistoryValid: this.uniforms.historyValid,
      froxelRgbTransmittanceOn: this.uniforms.rgbTransmittanceOn,
      froxelLocalVolumeCount: this.uniforms.localVolumeCount,
      froxelVolumetricShadowsOn: this.uniforms.volumetricShadowsOn,
    });

    this.injectKernel = this.buildInjectKernel();
    this.temporalKernel0to1 = this.buildTemporalKernel(this.historyTex3D[0], this.historyTex3D[1]);
    this.temporalKernel1to0 = this.buildTemporalKernel(this.historyTex3D[1], this.historyTex3D[0]);
    this.integrateKernelFrom1 = this.buildIntegrateKernel(this.historyTex3D[1]);
    this.integrateKernelFrom0 = this.buildIntegrateKernel(this.historyTex3D[0]);
    this.statsKernelFrom1 = this.buildStatsKernel(this.historyTex3D[1]);
    this.statsKernelFrom0 = this.buildStatsKernel(this.historyTex3D[0]);

    this.syncMediumHash(true);
  }

  get dimensions(): FroxelGridDimensions {
    return this.dims;
  }

  get mediumRevision(): number {
    return this.mediumRev;
  }

  get activeLocalVolumeCount(): number {
    return this.activeVolumes.length;
  }

  get lastResetReason(): string | null {
    return this.lastReset;
  }

  get currentGlobalMedium(): GlobalFogMediumParams {
    return this.globalParams;
  }

  /** Toggle automatic history invalidation (diagnostic A/B for §4.3 ghosting proof). */
  setAutoResetEnabled(enabled: boolean): void {
    this.suppressAutoReset = !enabled;
  }

  invalidateHistory(reason: string): void {
    if (
      this.suppressAutoReset
      && (reason === 'lighting_revision' || reason === 'medium_revision')
    ) {
      return;
    }
    this.historyValidFlag = false;
    this.uniforms.historyValid.value = 0;
    this.lastReset = reason;
  }

  setSceneDefaultVolumes(volumes: readonly LocalFogVolumeSpec[]): void {
    this.sceneDefaultVolumes = volumes.map((v) => ({ ...v }));
    if (this.volumeOverride === null) {
      this.uploadVolumes(this.sceneDefaultVolumes);
    }
  }

  setLocalVolumes(volumes: readonly LocalFogVolumeSpec[] | null): void {
    this.volumeOverride = volumes === null ? null : volumes.map((v) => ({ ...v }));
    this.uploadVolumes(this.volumeOverride ?? this.sceneDefaultVolumes);
  }

  setGlobalMedium(overrides: Partial<GlobalFogMediumParams> | null): void {
    this.globalOverride = overrides === null ? null : { ...overrides };
    this.applyGlobalMediumParams();
  }

  setBaseHeight(height: number): void {
    if (Math.abs(this.globalParams.baseHeight - height) <= 1e-4) return;
    this.globalParams = { ...this.globalParams, baseHeight: height };
    this.uniforms.baseHeight.value = this.globalOverride?.baseHeight ?? height;
  }

  syncSun(worldDir: Vector3, color: Color, intensity: number): void {
    this.uniforms.sunDirectionWorld.value.copy(worldDir).normalize();
    this.uniforms.sunColor.value.copy(color);
    this.uniforms.sunIntensity.value = intensity;
  }

  syncPrevCamera(
    prevViewRows: readonly [Vector4, Vector4, Vector4],
    prevCamWorldPos: Vector3,
    prevTanHalfFov: number,
    prevAspect: number,
  ): void {
    this.uniforms.prevViewRow0.value = prevViewRows[0];
    this.uniforms.prevViewRow1.value = prevViewRows[1];
    this.uniforms.prevViewRow2.value = prevViewRows[2];
    this.uniforms.prevCamWorldPos.value.copy(prevCamWorldPos);
    this.uniforms.prevCamTanHalfFov.value = prevTanHalfFov;
    this.uniforms.prevCamAspect.value = prevAspect;
  }

  /** Sync 3D texture grid dimensions, uniforms and temporal invalidation each frame. */
  update(config: RendererConfig, resetReason: string | null): void {
    const nextDims = computeFroxelDimensions(
      this.session.platform.width,
      this.session.platform.height,
      config.fog.tilePixels,
      config.fog.depthSlices,
    );
    if (
      nextDims.gridX !== this.dims.gridX
      || nextDims.gridY !== this.dims.gridY
      || nextDims.gridZ !== this.dims.gridZ
    ) {
      this.resizeGrid(nextDims);
      this.invalidateHistory('grid_resize');
    }

    if (Math.abs(config.fog.maxDistanceMeters - this.lastMaxDistance) > 1e-4) {
      this.lastMaxDistance = config.fog.maxDistanceMeters;
      this.invalidateHistory('max_distance_change');
    }
    if (config.fog.selfShadowing !== this.lastSelfShadowing) {
      this.lastSelfShadowing = config.fog.selfShadowing;
      this.invalidateHistory('self_shadow_toggle');
    }

    const lightRev = this.session.lights.currentRevision;
    if (this.lastLightingRev >= 0 && lightRev !== this.lastLightingRev && !this.suppressAutoReset) {
      this.invalidateHistory('lighting_revision');
    }
    this.lastLightingRev = lightRev;

    if (resetReason !== null && !this.suppressAutoReset) {
      this.invalidateHistory(resetReason);
    }

    this.applyGlobalMediumParams(config.fog.mode === 'off');

    const u = this.uniforms;
    u.maxDistance.value = Math.max(0.1, config.fog.maxDistanceMeters);
    u.lightInscatterOn.value = config.fog.lightInscatter ? 1 : 0;
    u.volumetricShadowsOn.value = config.lighting.shadowMaps ? 1 : 0;
    u.selfShadowingOn.value = config.fog.selfShadowing ? 1 : 0;
    u.rgbTransmittanceOn.value = config.fog.transmittance === 'rgb' ? 1 : 0;
    u.fogEnabled.value = config.fog.mode === 'off' ? 0 : 1;
    u.froxelActive.value = config.fog.mode === 'froxel' ? 1 : 0;
    const alpha = fogHistoryAlpha(config.fog.historyMaxFrames);
    u.historyAlpha.value = alpha;
    u.subSliceJitterOn.value = alpha > 0.001 ? 1 : 0;
    u.historyValid.value = this.historyValidFlag && alpha > 0.001 ? 1 : 0;
  }

  /** Dispatch the 3 ordered 3D WebGPU compute passes: Inject -> Temporal -> Integrate. */
  dispatch(): void {
    const renderer = asComputeRenderer(this.session.platform.renderer);
    const use0to1 = this.historyReadIndex === 0;
    renderer.compute(this.injectKernel);
    renderer.compute(use0to1 ? this.temporalKernel0to1 : this.temporalKernel1to0);
    renderer.compute(use0to1 ? this.integrateKernelFrom1 : this.integrateKernelFrom0);
    // Flip ping-pong so the freshly written history becomes next frame's read source.
    this.historyReadIndex = use0to1 ? 1 : 0;
    this.historyValidFlag = true;
    this.uniforms.historyValid.value = this.uniforms.historyAlpha.value > 0.001 ? 1 : 0;
  }

  /**
   * Reusable TSL helper: hardware 3D trilinear lookup of integrated
   * `(S.rgb, T_lum)` and `(T.rgb, tau_s)` at screen UV + 3D ray distance (metres).
   * Shared by `P11_Medium` and `P14d` AVBOIT transparents/particles!
   */
  samplePrefix3DNode(
    screenUV: TslNode,
    rayDistanceMeters: TslNode,
  ): {
    readonly scatter: TslNode;
    readonly transmittanceRgb: TslNode;
    readonly transmittanceLuma: TslNode;
    readonly tauS: TslNode;
  } {
    const u = this.uniforms;
    const maxD = max(u.maxDistance, float(0.1));
    const gZ = max(u.gridSize.z, float(1));
    const dNear = min(max(rayDistanceMeters, float(0)), maxD);
    const normD = clamp(dNear.div(maxD), 0, 1);
    const uCont = mix(
      float(0),
      clamp(pow(max(normD, float(0.000001)), float(1 / 1.5)), 0, 1),
      step(float(0.000001), normD),
    );
    // Exact zero-at-camera anchor: for 0 <= s < 1 (inside slice 0), blend from
    // identity `(S=0, T=1, tau_s=0)` to slice 0's end value; for s >= 1, sample
    // the 3D texture continuously at `w = (s - 0.5) / gridZ` (hardware trilinear!).
    const sliceCoord = uCont.mul(gZ);
    const firstSliceFrac = clamp(sliceCoord, 0, 1);
    const wTex = clamp(sliceCoord.sub(0.5).div(gZ), float(0.5).div(gZ), float(1).sub(float(0.5).div(gZ)));
    const halfXY = vec2(0.5).div(max(u.gridSize.xy, vec2(1)));
    const clampedUV = clamp(screenUV, halfXY, vec2(1).sub(halfXY));
    const uvw = vec3(clampedUV.x, clampedUV.y, wTex);

    const rawS = texture3DLevel(this.prefixScatterTex3D, uvw, 0);
    const rawT = texture3DLevel(this.prefixTransTex3D, uvw, 0);

    const scatter = rawS.rgb.mul(firstSliceFrac);
    const transmittanceRgb = mix(vec3(1, 1, 1), clamp(rawT.rgb, vec3(0), vec3(1)), firstSliceFrac);
    const transmittanceLuma = mix(float(1), clamp(rawS.a, 0, 1), firstSliceFrac);
    const tauS = max(rawT.a, float(0)).mul(firstSliceFrac);
    return { scatter, transmittanceRgb, transmittanceLuma, tauS };
  }

  /**
   * §12.4 Reusable TSL reflection-path fog integrator over an arbitrary 3D ray
   * segment `(originWorld, rayWorld, segmentDistMeters)` (matching
   * `applyReflectionPathFogCpu` verbatim).
   */
  integrateRaySegmentFogTsl(
    originWorld: TslNode,
    rayWorld: TslNode,
    segmentDistMeters: TslNode,
    enabled: TslNode,
  ): { readonly transmittance: TslNode; readonly inscatter: TslNode } {
    const u = this.uniforms;
    const lumaVec = vec3(REC709_LUMA[0], REC709_LUMA[1], REC709_LUMA[2]);
    const dist = max(segmentDistMeters, float(0));
    const kh = max(u.heightFalloff, float(0.0001));
    const dy0 = clamp(originWorld.y.sub(u.baseHeight), float(-25), float(25));
    const surfH = clamp(exp(dy0.mul(kh).mul(-1)), float(0.15), float(1.45));
    const a = clamp(rayWorld.y.mul(dist).mul(kh), float(-8), float(8));
    const absA = abs(a);
    const safeA = mix(float(0.002), a, step(float(0.002), absA));
    const expInt = mix(
      float(1).sub(a.mul(0.5)),
      float(1).sub(exp(a.mul(-1))).div(safeA),
      step(float(0.002), absA),
    );
    const baseOd = max(u.globalDensity, float(0))
      .mul(dist)
      .mul(float(0.35).add(float(0.65).mul(surfH).mul(expInt)));

    const gAlb = clamp(u.globalAlbedo, vec3(0), vec3(1));
    const tauSRgb = gAlb.mul(baseOd);
    const tauARgb = vec3(1, 1, 1).sub(gAlb).mul(max(u.globalAbsorptionWeights, vec3(0))).mul(baseOd);
    const rawTauTRgb = tauARgb.add(tauSRgb);
    const tauTLuma = max(dot(rawTauTRgb, lumaVec), float(0));
    const tauTEff = mix(vec3(tauTLuma, tauTLuma, tauTLuma), rawTauTRgb, u.rgbTransmittanceOn);

    const tRgb = vec3(
      exp(tauTEff.r.mul(-1)),
      exp(tauTEff.g.mul(-1)),
      exp(tauTEff.b.mul(-1)),
    );
    const sunDirW = normalize(u.sunDirectionWorld);
    const phaseGain = float(1).add(clamp(dot(rayWorld, sunDirW), float(-0.5), float(1)).mul(0.22));
    const oneMinusT = max(vec3(1, 1, 1).sub(tRgb), vec3(0));
    const rawInscatter = vec3(u.ambientColor).mul(phaseGain).mul(gAlb).mul(oneMinusT);

    const active = enabled.mul(u.fogEnabled);
    return {
      transmittance: mix(vec3(1, 1, 1), clamp(tRgb, vec3(0), vec3(1)), active),
      inscatter: max(rawInscatter, vec3(0)).mul(active),
    };
  }

  /**
   * Real GPU readback (`getArrayBufferAsync`) of the active 3D Froxel storage
   * textures (`injectTex3D`, `extinctionTex3D`, `historyTex3D`, `prefixScatterTex3D`,
   * `prefixTransTex3D`). Runs `statsKernel` on demand — zero per-frame cost.
   */
  async readStats(): Promise<FroxelStats> {
    const renderer = asComputeRenderer(this.session.platform.renderer);
    // historyReadIndex points to the most recently WRITTEN history texture after dispatch().
    const activeFrom1 = this.historyReadIndex === 1;
    await renderer.computeAsync(activeFrom1 ? this.statsKernelFrom1 : this.statsKernelFrom0);
    const raw = new Float32Array(await renderer.getArrayBufferAsync(this.statsAttr));
    const at = (i: number): number => {
      const v = raw[i];
      return typeof v === 'number' && Number.isFinite(v) ? v : 0;
    };
    return {
      gridX: Math.round(at(0)),
      gridY: Math.round(at(1)),
      gridZ: Math.round(at(2)),
      tilePixels: this.dims.tilePixels,
      depthSlices: this.dims.depthSlices,
      activeLocalVolumes: this.activeVolumes.length,
      mediumRevision: this.mediumRev,
      lastResetReason: this.lastReset,
      historyValid: this.historyValidFlag,
      historyAlpha: this.uniforms.historyAlpha.value,
      qMean: [at(4), at(5), at(6)],
      qMaxLuma: at(7),
      histMean: [at(8), at(9), at(10)],
      temporalReuseMean: at(11),
      transmittanceMean: [at(12), at(13), at(14)],
      transmittanceMin: [at(16), at(17), at(18)],
      tauSMean: at(15),
      tauSMax: at(19),
      scatterMean: [at(20), at(21), at(22)],
      scatterMax: at(23),
      sigmaTMean: at(24),
      sigmaSMean: at(25),
      sigmaSMax: at(26),
      qSpreadContrast: at(27),
      nanCount: Math.round(at(28)),
    };
  }

  resizeCanvas(width: number, height: number): void {
    const next = computeFroxelDimensions(width, height, this.dims.tilePixels, this.dims.depthSlices);
    if (next.gridX !== this.dims.gridX || next.gridY !== this.dims.gridY || next.gridZ !== this.dims.gridZ) {
      this.resizeGrid(next);
      this.invalidateHistory('resize');
    }
  }

  dispose(renderer?: WebGPURenderer): void {
    this.injectTex3D.dispose();
    this.extinctionTex3D.dispose();
    this.historyTex3D[0].dispose();
    this.historyTex3D[1].dispose();
    this.prefixScatterTex3D.dispose();
    this.prefixTransTex3D.dispose();
    this.noiseTex3D.dispose();
    disposeStorageAttributes(renderer, [this.localVolumeAttr, this.statsAttr]);
  }

  private resizeGrid(next: FroxelGridDimensions): void {
    this.dims = next;
    const { gridX, gridY, gridZ, totalVoxels } = next;
    this.injectTex3D.setSize(gridX, gridY, gridZ);
    this.extinctionTex3D.setSize(gridX, gridY, gridZ);
    this.historyTex3D[0].setSize(gridX, gridY, gridZ);
    this.historyTex3D[1].setSize(gridX, gridY, gridZ);
    this.prefixScatterTex3D.setSize(gridX, gridY, gridZ);
    this.prefixTransTex3D.setSize(gridX, gridY, gridZ);

    this.uniforms.gridSize.value.set(gridX, gridY, gridZ);
    (this.injectKernel as unknown as { count?: number }).count = totalVoxels;
    (this.temporalKernel0to1 as unknown as { count?: number }).count = totalVoxels;
    (this.temporalKernel1to0 as unknown as { count?: number }).count = totalVoxels;
    (this.integrateKernelFrom1 as unknown as { count?: number }).count = gridX * gridY;
    (this.integrateKernelFrom0 as unknown as { count?: number }).count = gridX * gridY;
  }

  private applyGlobalMediumParams(fogOff = false): void {
    const merged: GlobalFogMediumParams = {
      ...DEFAULT_GLOBAL_FOG_MEDIUM,
      baseHeight: this.globalParams.baseHeight,
      ...(this.globalOverride ?? {}),
    };
    this.globalParams = merged;
    const u = this.uniforms;
    u.globalDensity.value = fogOff ? 0 : Math.max(0, merged.density);
    u.globalAlbedo.value.set(
      Math.min(1, Math.max(0, merged.albedo[0])),
      Math.min(1, Math.max(0, merged.albedo[1])),
      Math.min(1, Math.max(0, merged.albedo[2])),
    );
    u.globalAbsorptionWeights.value.set(
      Math.max(0, merged.absorptionWeights[0]),
      Math.max(0, merged.absorptionWeights[1]),
      Math.max(0, merged.absorptionWeights[2]),
    );
    u.globalPhaseG.value = Math.min(0.95, Math.max(-0.95, merged.phaseG));
    u.heightFalloff.value = Math.max(0, merged.heightFalloff);
    u.baseHeight.value = merged.baseHeight;
    u.ambientColor.value.setRGB(merged.ambientColor[0], merged.ambientColor[1], merged.ambientColor[2]);
    u.sunScatterGain.value = Math.max(0, merged.sunScatterGain);
    u.ambientScatterGain.value = Math.max(0, merged.ambientScatterGain);
    this.syncMediumHash(false);
  }

  private uploadVolumes(volumes: readonly LocalFogVolumeSpec[]): void {
    const enabled = volumes
      .filter((v) => v.enabled !== false && (v.densityScale ?? 1) > 0)
      .slice(0, MAX_LOCAL_FOG_VOLUMES);
    this.activeVolumes = enabled.map((v) => ({ ...v }));
    this.volumeData.fill(0);

    for (let i = 0; i < enabled.length; i += 1) {
      const v = enabled[i]!;
      const o = i * VOLUME_STRIDE_VEC4 * 4;
      const shapeCode = v.kind === 'sphere' ? 1 : v.kind === 'noise_box' ? 2 : 0;
      const em = v.emission ?? [0, 0, 0];
      const no = v.noiseOffset ?? [0, 0, 0];

      // vec4 #0: center.xyz, shapeCode
      this.volumeData[o + 0] = v.center[0];
      this.volumeData[o + 1] = v.center[1];
      this.volumeData[o + 2] = v.center[2];
      this.volumeData[o + 3] = shapeCode;
      // vec4 #1: halfExtents.xyz, falloff
      this.volumeData[o + 4] = Math.max(0.01, v.halfExtents[0]);
      this.volumeData[o + 5] = Math.max(0.01, v.halfExtents[1]);
      this.volumeData[o + 6] = Math.max(0.01, v.halfExtents[2]);
      this.volumeData[o + 7] = Math.min(1, Math.max(0.001, v.falloff ?? 0.2));
      // vec4 #2: sigmaA.rgb, phaseG
      this.volumeData[o + 8] = Math.max(0, v.sigmaA[0]);
      this.volumeData[o + 9] = Math.max(0, v.sigmaA[1]);
      this.volumeData[o + 10] = Math.max(0, v.sigmaA[2]);
      this.volumeData[o + 11] = Math.min(0.95, Math.max(-0.95, v.phaseG ?? this.globalParams.phaseG));
      // vec4 #3: sigmaS.rgb, noiseScale
      this.volumeData[o + 12] = Math.max(0, v.sigmaS[0]);
      this.volumeData[o + 13] = Math.max(0, v.sigmaS[1]);
      this.volumeData[o + 14] = Math.max(0, v.sigmaS[2]);
      this.volumeData[o + 15] = Math.max(0.1, v.noiseScale ?? 1.5);
      // vec4 #4: emission.rgb, noiseContrast
      this.volumeData[o + 16] = Math.max(0, em[0]);
      this.volumeData[o + 17] = Math.max(0, em[1]);
      this.volumeData[o + 18] = Math.max(0, em[2]);
      this.volumeData[o + 19] = Math.min(1, Math.max(0, v.noiseContrast ?? 0.85));
      // vec4 #5: noiseOffset.xyz, densityScale
      this.volumeData[o + 20] = no[0];
      this.volumeData[o + 21] = no[1];
      this.volumeData[o + 22] = no[2];
      this.volumeData[o + 23] = Math.max(0, v.densityScale ?? 1);
    }

    (this.localVolumeAttr.array as Float32Array).set(this.volumeData);
    this.localVolumeAttr.needsUpdate = true;
    this.uniforms.localVolumeCount.value = enabled.length;
    this.syncMediumHash(false);
  }

  private syncMediumHash(initial: boolean): void {
    const nextHash = hashMediumRevision(this.globalParams, this.activeVolumes);
    if (initial) {
      this.mediumHash = nextHash;
      return;
    }
    if (nextHash !== this.mediumHash) {
      this.mediumHash = nextHash;
      this.mediumRev += 1;
      if (!this.suppressAutoReset) {
        this.invalidateHistory('medium_revision');
      }
    }
  }

  /**
   * Kernel 1: Medium + Local Fog Volumes + Directional CSM Shadow + Clustered
   * Local Spot/Point Shadow Atlas + Henyey-Greenstein Phase ->
   * writes `injectTex3D` `(q.rgb, g_eff)` and `extinctionTex3D` `(sigma_t.rgb, sigma_s_lum)`.
   */
  private buildInjectKernel(): TslNode {
    const u = this.uniforms;
    const f = this.session.frameUniforms;
    const toWorldDir = (v: TslNode): TslNode => this.session.envState.viewToWorldDir(v);
    const toWorldPos = (v: TslNode): TslNode => this.session.envState.viewToWorldPos(v);
    const lumaVec = vec3(REC709_LUMA[0], REC709_LUMA[1], REC709_LUMA[2]);

    const froxelDist = (uNorm: TslNode, maxD: TslNode): TslNode =>
      maxD.mul(uNorm).mul(sqrt(max(uNorm, float(0))));

    const injectOut = storageTexture3D(this.injectTex3D).toWriteOnly();
    const extinctOut = storageTexture3D(this.extinctionTex3D).toWriteOnly();

    return Fn(() => {
      const gx = uint(u.gridSize.x);
      const gy = uint(u.gridSize.y);
      const gz = uint(u.gridSize.z);
      const xyStride = gx.mul(gy);
      const total = xyStride.mul(gz);
      const idx = instanceIndex;

      If(idx.lessThan(total), () => {
        const z = idx.div(xyStride);
        const rem = idx.sub(z.mul(xyStride));
        const y = rem.div(gx);
        const x = rem.sub(y.mul(gx));

        const screenUV = vec2(
          float(x).add(0.5).div(max(u.gridSize.x, float(1))),
          float(y).add(0.5).div(max(u.gridSize.y, float(1))),
        );
        const maxD = max(u.maxDistance, float(0.1));
        const wCenter = float(z).add(0.5).div(max(u.gridSize.z, float(1)));
        // Evaluate at the exact slice centre `u_center = (z + 0.5) / gridZ` so
        // adjacent 16×16 froxel tiles never inject frozen white-noise mosaic
        // across sharp CSM/spotlight shadow boundaries, and static-camera
        // temporal reprojection maps `prevW === uvwCur.z` identically.
        const dSample = froxelDist(wCenter, maxD);

        const tileRayView = normalize(
          vec3(
            screenUV.x.mul(2).sub(1).mul(f.camTanHalfFov).mul(f.camAspect),
            float(1).sub(screenUV.y.mul(2)).mul(f.camTanHalfFov),
            float(-1),
          ),
        );
        const rayWorld = toWorldDir(tileRayView);
        const viewPos = tileRayView.mul(dSample);
        const worldPos = toWorldPos(viewPos);

        // --- 1. Global exponential height medium (doc §8.2) ----------------
        const dy = clamp(worldPos.y.sub(u.baseHeight), float(-25), float(25));
        const heightGain = float(0.35).add(
          float(0.65).mul(clamp(exp(dy.mul(u.heightFalloff).mul(-1)), float(0.15), float(1.45))),
        );
        const gDens = max(u.globalDensity, float(0)).mul(heightGain).mul(u.fogEnabled);
        const gAlb = clamp(u.globalAlbedo, vec3(0), vec3(1));
        const sigmaS = gAlb.mul(gDens).toVar('froxelSigmaS');
        const sigmaA = vec3(1, 1, 1).sub(gAlb).mul(max(u.globalAbsorptionWeights, vec3(0))).mul(gDens).toVar('froxelSigmaA');
        const emission = vec3(0, 0, 0).toVar('froxelEmission');
        const gScatInit = dot(sigmaS, lumaVec);
        const gNum = u.globalPhaseG.mul(gScatInit).toVar('froxelGNum');
        const gDen = gScatInit.toVar('froxelGDen');

        // --- 2. Creation-order-independent additive Local Fog Volumes (§4.2) -
        const volCount = uint(u.localVolumeCount);
        Loop({ start: uint(0), end: volCount, type: 'uint', condition: '<', name: 'vi' }, ({ vi }) => {
          const base = vi.mul(uint(VOLUME_STRIDE_VEC4));
          const v0 = this.localVolumesNode.element(base);
          const v1 = this.localVolumesNode.element(base.add(uint(1)));
          const v2 = this.localVolumesNode.element(base.add(uint(2)));
          const v3 = this.localVolumesNode.element(base.add(uint(3)));
          const v4 = this.localVolumesNode.element(base.add(uint(4)));
          const v5 = this.localVolumesNode.element(base.add(uint(5)));

          const center = v0.xyz;
          const shapeCode = v0.w;
          const halfExt = max(v1.xyz, vec3(0.01));
          const falloff = clamp(v1.w, float(0.001), float(1));
          const rel = worldPos.sub(center);

          const isSphere = step(float(0.5), shapeCode).mul(step(shapeCode, float(1.5)));
          const isNoiseBox = step(float(1.5), shapeCode);

          // Sphere radial metric
          const sphDist = length(rel).div(max(halfExt.x, float(0.01)));
          // Box Chebyshev metric
          const boxRel = abs(rel).div(halfExt);
          const boxDist = max(boxRel.x, max(boxRel.y, boxRel.z));
          const metric = mix(boxDist, sphDist, isSphere);

          const inside = step(metric, float(1));
          const edgeT = clamp(float(1).sub(metric).div(max(falloff, float(0.001))), float(0), float(1));
          const smoothW = edgeT.mul(edgeT).mul(float(3).sub(edgeT.mul(2))).mul(inside);

          // 3D tileable density texture modulation for `noise_box`
          const localUVW = rel.div(halfExt).mul(0.5).add(0.5).mul(v3.w).add(v5.xyz);
          const noiseDensity = texture3DLevel(this.noiseTex3D, localUVW, 0).r;
          const noiseMod = mix(
            float(1),
            float(1).sub(v4.w).add(v4.w.mul(noiseDensity)),
            isNoiseBox,
          );
          const wVol = smoothW.mul(noiseMod).mul(v5.w).mul(u.fogEnabled);

          const vSigmaA = v2.xyz.mul(wVol);
          const vSigmaS = v3.xyz.mul(wVol);
          const vEmission = v4.xyz.mul(wVol);

          sigmaA.addAssign(vSigmaA);
          sigmaS.addAssign(vSigmaS);
          emission.addAssign(vEmission);

          const vScatLuma = dot(vSigmaS, lumaVec);
          gNum.addAssign(v2.w.mul(vScatLuma));
          gDen.addAssign(vScatLuma);
        });

        const sigmaT = sigmaA.add(sigmaS);
        const sigmaSLuma = max(dot(sigmaS, lumaVec), float(0));
        const gEff = select(
          gDen.greaterThan(float(1e-6)),
          clamp(gNum.div(max(gDen, float(1e-6))), float(-0.92), float(0.92)),
          clamp(u.globalPhaseG, float(-0.92), float(0.92)),
        );

        // --- 3. Directional Sun CSM Volumetric Shadow + §12.4 Self-Shadowing + HG Phase
        const sunVisRaw = sampleVolumetricSunShadow(this.session, viewPos);
        const sunVis = mix(float(1), sunVisRaw, u.volumetricShadowsOn);
        const sunDirW = normalize(u.sunDirectionWorld);

        // §12.4 Heterogeneous volumetric self-shadowing: 5-step non-uniform sun-march
        // integrating global height fog + active local fog volumes along `+sunDirW` so
        // dense fog clouds/smoke show sun-lit fronts and self-shadowed backsides!
        const tauSunRgb = vec3(0).toVar('froxelSelfShadowTau');
        If(u.selfShadowingOn.mul(u.fogEnabled).greaterThan(0.5), () => {
          for (const [stepOff, stepDs] of VOLUMETRIC_SELF_SHADOW_STEPS) {
            const sp = worldPos.add(sunDirW.mul(stepOff));
            const sDy = clamp(sp.y.sub(u.baseHeight), float(-25), float(25));
            const sHeightGain = float(0.35).add(
              float(0.65).mul(clamp(exp(sDy.mul(u.heightFalloff).mul(-1)), float(0.15), float(1.45))),
            );
            const sGDens = max(u.globalDensity, float(0)).mul(sHeightGain);
            const sStepT = gAlb.add(vec3(1, 1, 1).sub(gAlb).mul(max(u.globalAbsorptionWeights, vec3(0))))
              .mul(sGDens).toVar('froxelSsStepT');

            Loop({ start: uint(0), end: volCount, type: 'uint', condition: '<', name: 'k' }, ({ k }) => {
              const base = k.mul(uint(VOLUME_STRIDE_VEC4));
              const v0 = this.localVolumesNode.element(base);
              const v1 = this.localVolumesNode.element(base.add(uint(1)));
              const v2 = this.localVolumesNode.element(base.add(uint(2)));
              const v3 = this.localVolumesNode.element(base.add(uint(3)));
              const v4 = this.localVolumesNode.element(base.add(uint(4)));
              const v5 = this.localVolumesNode.element(base.add(uint(5)));

              const center = v0.xyz;
              const shapeCode = v0.w;
              const halfExt = max(v1.xyz, vec3(0.01));
              const falloff = clamp(v1.w, float(0.001), float(1));
              const rel = sp.sub(center);

              const isSphere = step(float(0.5), shapeCode).mul(step(shapeCode, float(1.5)));
              const isNoiseBox = step(float(1.5), shapeCode);
              const sphDist = length(rel).div(max(halfExt.x, float(0.01)));
              const boxRel = abs(rel).div(halfExt);
              const boxDist = max(boxRel.x, max(boxRel.y, boxRel.z));
              const metric = mix(boxDist, sphDist, isSphere);

              const inside = step(metric, float(1));
              const edgeT = clamp(float(1).sub(metric).div(max(falloff, float(0.001))), float(0), float(1));
              const smoothW = edgeT.mul(edgeT).mul(float(3).sub(edgeT.mul(2))).mul(inside);
              const localUVW = rel.div(halfExt).mul(0.5).add(0.5).mul(v3.w).add(v5.xyz);
              const noiseDensity = texture3DLevel(this.noiseTex3D, localUVW, 0).r;
              const noiseMod = mix(
                float(1),
                float(1).sub(v4.w).add(v4.w.mul(noiseDensity)),
                isNoiseBox,
              );
              const wVol = smoothW.mul(noiseMod).mul(v5.w);
              sStepT.addAssign(v2.xyz.add(v3.xyz).mul(wVol));
            });

            tauSunRgb.addAssign(sStepT.mul(stepDs));
          }
        });
        const tauSunLuma = max(dot(tauSunRgb, lumaVec), float(0));
        const tauSunEff = mix(vec3(tauSunLuma, tauSunLuma, tauSunLuma), tauSunRgb, u.rgbTransmittanceOn);
        const selfShadowTrans = mix(
          vec3(1, 1, 1),
          vec3(
            exp(tauSunEff.r.mul(-1)),
            exp(tauSunEff.g.mul(-1)),
            exp(tauSunEff.b.mul(-1)),
          ),
          u.selfShadowingOn,
        );

        const sunCos = dot(rayWorld, sunDirW);
        // Normalised 4*pi*p_g gives 1.0 when isotropic and a forward Tyndall peak when g > 0.
        const sunPhaseGain = henyeyGreensteinPhaseNode(sunCos, gEff).mul(float(4 * Math.PI));
        const sunLit = u.sunColor
          .mul(u.sunIntensity)
          .mul(u.sunScatterGain)
          .mul(sunPhaseGain)
          .mul(sunVis)
          .mul(selfShadowTrans);
        const ambientLit = u.ambientColor.mul(u.ambientScatterGain);

        // --- 4. Clustered Air Lights + Local Shadow Atlas + HG Phase (§4.1) -
        const localAirIrrad = accumulateAirLightInscatter(this.session, {
          screenUV,
          viewPosition: viewPos,
          rayWorld,
          enabled: u.lightInscatterOn,
          phaseG: gEff,
          shadowsEnabled: u.volumetricShadowsOn,
        });

        // Exact doc §8.4 source term q = sigma_s * (sun + ambient + localLights) + j_e.
        // Strictly zero scattering when sigma_s == 0 (pure absorption)!
        const q = max(
          sigmaS.mul(sunLit.add(ambientLit).add(localAirIrrad)).add(emission),
          vec3(0),
        );

        const coord = uvec3(x, y, z);
        injectOut.store(coord, vec4(q, gEff));
        extinctOut.store(coord, vec4(sigmaT, sigmaSLuma));
      });
    })().compute(this.dims.totalVoxels, [64]);
  }

  /**
   * Kernel 2 (§4.3): 3D World-Space Temporal Reprojection (`FogTemporal`).
   * Reprojects each froxel's current world-space centre through the previous
   * frame's world->view matrix into previous 3D UVW, checks bounds and phase
   * view-angle compatibility, and blends into ping-pong `historyTex3D`.
   */
  private buildTemporalKernel(
    prevHistoryTex: Storage3DTexture,
    writeHistoryTex: Storage3DTexture,
  ): TslNode {
    const u = this.uniforms;
    const f = this.session.frameUniforms;
    const toWorldDir = (v: TslNode): TslNode => this.session.envState.viewToWorldDir(v);
    const toWorldPos = (v: TslNode): TslNode => this.session.envState.viewToWorldPos(v);
    const froxelDist = (uNorm: TslNode, maxD: TslNode): TslNode =>
      maxD.mul(uNorm).mul(sqrt(max(uNorm, float(0))));

    const histOut = storageTexture3D(writeHistoryTex).toWriteOnly();

    return Fn(() => {
      const gx = uint(u.gridSize.x);
      const gy = uint(u.gridSize.y);
      const gz = uint(u.gridSize.z);
      const xyStride = gx.mul(gy);
      const total = xyStride.mul(gz);
      const idx = instanceIndex;

      If(idx.lessThan(total), () => {
        const z = idx.div(xyStride);
        const rem = idx.sub(z.mul(xyStride));
        const y = rem.div(gx);
        const x = rem.sub(y.mul(gx));

        const uvwCur = vec3(
          float(x).add(0.5).div(max(u.gridSize.x, float(1))),
          float(y).add(0.5).div(max(u.gridSize.y, float(1))),
          float(z).add(0.5).div(max(u.gridSize.z, float(1))),
        );
        const curSample = texture3DLevel(this.injectTex3D, uvwCur, 0);
        const curQ = curSample.rgb;
        const gEff = curSample.a;

        const maxD = max(u.maxDistance, float(0.1));
        const dMid = froxelDist(uvwCur.z, maxD);

        const tileRayView = normalize(
          vec3(
            uvwCur.x.mul(2).sub(1).mul(f.camTanHalfFov).mul(f.camAspect),
            float(1).sub(uvwCur.y.mul(2)).mul(f.camTanHalfFov),
            float(-1),
          ),
        );
        const curRayWorld = toWorldDir(tileRayView);
        const worldPos = toWorldPos(tileRayView.mul(dMid));

        // World -> previous frame view space
        const wp4 = vec4(worldPos, float(1));
        const prevViewPos = vec3(
          dot(wp4, u.prevViewRow0),
          dot(wp4, u.prevViewRow1),
          dot(wp4, u.prevViewRow2),
        );
        const prevZ = prevViewPos.z.mul(-1);
        const safePrevZ = max(prevZ, float(0.01));
        const prevNdcX = prevViewPos.x.div(max(safePrevZ.mul(u.prevCamTanHalfFov).mul(u.prevCamAspect), float(1e-4)));
        const prevNdcY = prevViewPos.y.div(max(safePrevZ.mul(u.prevCamTanHalfFov), float(1e-4)));
        const prevU = prevNdcX.mul(0.5).add(0.5);
        const prevV = float(0.5).sub(prevNdcY.mul(0.5));
        const prevDist = length(prevViewPos);
        const prevNormD = clamp(prevDist.div(maxD), float(0), float(1));
        const prevW = pow(max(prevNormD, float(1e-6)), float(1 / 1.5));

        const inBounds = step(float(0.01), prevZ)
          .mul(step(float(0.002), prevU)).mul(step(prevU, float(0.998)))
          .mul(step(float(0.002), prevV)).mul(step(prevV, float(0.998)))
          .mul(step(float(0.0005), prevNormD)).mul(step(prevNormD, float(0.999)));

        // Doc §8.7: attenuate history when viewing direction changed under strong anisotropy g.
        const prevRayWorld = normalize(worldPos.sub(u.prevCamWorldPos).add(vec3(0, 0, 1e-6)));
        const cosAngle = clamp(dot(curRayWorld, prevRayWorld), float(0), float(1));
        const phaseAngleCompat = mix(float(1), pow(cosAngle, float(32)), abs(gEff));

        const prevQ = texture3DLevel(
          prevHistoryTex,
          vec3(clamp(prevU, 0, 1), clamp(prevV, 0, 1), clamp(prevW, 0, 1)),
          0,
        ).rgb;

        const wHist = clamp(
          u.historyAlpha.mul(u.historyValid).mul(inBounds).mul(phaseAngleCompat),
          float(0),
          float(0.95),
        );
        const filteredQ = mix(curQ, prevQ, wHist);

        histOut.store(uvec3(x, y, z), vec4(max(filteredQ, vec3(0)), wHist));
      });
    })().compute(this.dims.totalVoxels, [64]);
  }

  /**
   * Kernel 3 (§4.4): Front-to-back ordered RGB Beer-Lambert integration +
   * separated scattering optical depth `tau_s`. One thread per `(x, y)` ray
   * marches `z = 0 .. gridZ - 1` using exact 3D Euclidean segment lengths `ds`.
   */
  private buildIntegrateKernel(activeHistoryTex: Storage3DTexture): TslNode {
    const u = this.uniforms;
    const lumaVec = vec3(REC709_LUMA[0], REC709_LUMA[1], REC709_LUMA[2]);
    const froxelDist = (uNorm: TslNode, maxD: TslNode): TslNode =>
      maxD.mul(uNorm).mul(sqrt(max(uNorm, float(0))));

    const scatterOut = storageTexture3D(this.prefixScatterTex3D).toWriteOnly();
    const transOut = storageTexture3D(this.prefixTransTex3D).toWriteOnly();

    return Fn(() => {
      const gx = uint(u.gridSize.x);
      const gy = uint(u.gridSize.y);
      const gz = uint(u.gridSize.z);
      const totalRays = gx.mul(gy);
      const idx = instanceIndex;

      If(idx.lessThan(totalRays), () => {
        const y = idx.div(gx);
        const x = idx.sub(y.mul(gx));
        const maxD = max(u.maxDistance, float(0.1));
        const fzMax = max(u.gridSize.z, float(1));
        const uCoord = float(x).add(0.5).div(max(u.gridSize.x, float(1)));
        const vCoord = float(y).add(0.5).div(max(u.gridSize.y, float(1)));

        const accS = vec3(0, 0, 0).toVar('froxelAccS');
        const accT = vec3(1, 1, 1).toVar('froxelAccT');
        const accTauS = float(0).toVar('froxelAccTauS');

        Loop({ start: uint(0), end: gz, type: 'uint', condition: '<', name: 'fz' }, ({ fz }) => {
          const d0 = froxelDist(float(fz).div(fzMax), maxD);
          const d1 = froxelDist(float(fz).add(1).div(fzMax), maxD);
          const ds = max(d1.sub(d0), float(0));
          const wCoord = float(fz).add(0.5).div(fzMax);
          const uvw = vec3(uCoord, vCoord, wCoord);

          const q = max(texture3DLevel(activeHistoryTex, uvw, 0).rgb, vec3(0));
          const ext = texture3DLevel(this.extinctionTex3D, uvw, 0);
          const sigmaTRgb = max(ext.rgb, vec3(0));
          const sigmaTLuma = max(dot(sigmaTRgb, lumaVec), float(0));
          const sigmaTEff = mix(vec3(sigmaTLuma, sigmaTLuma, sigmaTLuma), sigmaTRgb, u.rgbTransmittanceOn);
          const sigmaSLuma = max(ext.a, float(0));

          const stepT = vec3(
            exp(sigmaTEff.r.mul(ds).mul(-1)),
            exp(sigmaTEff.g.mul(ds).mul(-1)),
            exp(sigmaTEff.b.mul(ds).mul(-1)),
          );
          const stepS = vec3(
            select(
              sigmaTEff.r.greaterThan(float(1e-5)),
              q.r.mul(float(1).sub(stepT.r)).div(max(sigmaTEff.r, float(1e-5))),
              q.r.mul(ds),
            ),
            select(
              sigmaTEff.g.greaterThan(float(1e-5)),
              q.g.mul(float(1).sub(stepT.g)).div(max(sigmaTEff.g, float(1e-5))),
              q.g.mul(ds),
            ),
            select(
              sigmaTEff.b.greaterThan(float(1e-5)),
              q.b.mul(float(1).sub(stepT.b)).div(max(sigmaTEff.b, float(1e-5))),
              q.b.mul(ds),
            ),
          );

          accS.addAssign(accT.mul(stepS));
          accT.assign(accT.mul(stepT));
          accTauS.addAssign(sigmaSLuma.mul(ds));

          const tLuma = clamp(dot(accT, lumaVec), float(0), float(1));
          const coord = uvec3(x, y, fz);
          scatterOut.store(coord, vec4(max(accS, vec3(0)), tLuma));
          transOut.store(coord, vec4(clamp(accT, vec3(0), vec3(1)), max(accTauS, float(0))));
        });
      });
    })().compute(this.dims.gridX * this.dims.gridY, [64]);
  }

  /**
   * On-demand 1-thread GPU reduction kernel sampling the live 3D storage
   * textures across a `8 × 6 × 8` strided lattice so `readStats()` returns
   * exact GPU numbers without ever stalling normal frames.
   */
  private buildStatsKernel(activeHistoryTex: Storage3DTexture): TslNode {
    const u = this.uniforms;
    const lumaVec = vec3(REC709_LUMA[0], REC709_LUMA[1], REC709_LUMA[2]);
    return Fn(() => {
      const qSum = vec3(0).toVar();
      const qMax = float(0).toVar();
      const qMin = float(1e9).toVar();
      const histSum = vec3(0).toVar();
      const reuseSum = float(0).toVar();
      const tSum = vec3(0).toVar();
      const tMin = vec3(1, 1, 1).toVar();
      const tauSSum = float(0).toVar();
      const tauSMax = float(0).toVar();
      const sSum = vec3(0).toVar();
      const sMax = float(0).toVar();
      const stSum = float(0).toVar();
      const ssSum = float(0).toVar();
      const ssMax = float(0).toVar();
      const nanCount = float(0).toVar();

      const nx = 8;
      const ny = 6;
      const nz = 8;

      Loop({ start: uint(0), end: uint(ny), type: 'uint', condition: '<', name: 'sy' }, ({ sy }) => {
        const vCoord = float(sy).add(0.5).div(float(ny));
        Loop({ start: uint(0), end: uint(nx), type: 'uint', condition: '<', name: 'sx' }, ({ sx }) => {
          const uCoord = float(sx).add(0.5).div(float(nx));
          // Far-slice prefix stats (last slice of the 3D volume)
          const farW = float(1).sub(float(0.5).div(max(u.gridSize.z, float(1))));
          const farUvw = vec3(uCoord, vCoord, farW);
          const prefS = texture3DLevel(this.prefixScatterTex3D, farUvw, 0);
          const prefT = texture3DLevel(this.prefixTransTex3D, farUvw, 0);

          sSum.addAssign(prefS.rgb);
          sMax.assign(max(sMax, max(prefS.r, max(prefS.g, prefS.b))));
          tSum.addAssign(prefT.rgb);
          tMin.assign(min(tMin, prefT.rgb));
          tauSSum.addAssign(prefT.a);
          tauSMax.assign(max(tauSMax, prefT.a));

          // Check NaN via `x != x`
          const bad = select(prefS.r.equal(prefS.r).and(prefT.r.equal(prefT.r)).and(prefT.a.equal(prefT.a)), float(0), float(1));
          nanCount.addAssign(bad);

          // Sample across depth slices for q / history / extinction stats
          Loop({ start: uint(0), end: uint(nz), type: 'uint', condition: '<', name: 'fz' }, ({ fz }) => {
            const wCoord = float(fz).add(0.5).div(float(nz));
            const uvw = vec3(uCoord, vCoord, wCoord);
            const inj = texture3DLevel(this.injectTex3D, uvw, 0);
            const ext = texture3DLevel(this.extinctionTex3D, uvw, 0);
            const his = texture3DLevel(activeHistoryTex, uvw, 0);

            qSum.addAssign(inj.rgb);
            const ql = dot(inj.rgb, lumaVec);
            qMax.assign(max(qMax, ql));
            qMin.assign(min(qMin, ql));
            histSum.addAssign(his.rgb);
            reuseSum.addAssign(his.a);
            stSum.addAssign(dot(ext.rgb, lumaVec));
            ssSum.addAssign(ext.a);
            ssMax.assign(max(ssMax, ext.a));
          });
        });
      });

      const invXY = float(1 / (nx * ny));
      const invXYZ = float(1 / (nx * ny * nz));
      this.statsNode.element(uint(0)).assign(vec4(u.gridSize, u.localVolumeCount));
      this.statsNode.element(uint(1)).assign(vec4(qSum.mul(invXYZ), qMax));
      this.statsNode.element(uint(2)).assign(vec4(histSum.mul(invXYZ), reuseSum.mul(invXYZ)));
      this.statsNode.element(uint(3)).assign(vec4(tSum.mul(invXY), tauSSum.mul(invXY)));
      this.statsNode.element(uint(4)).assign(vec4(tMin, tauSMax));
      this.statsNode.element(uint(5)).assign(vec4(sSum.mul(invXY), sMax));
      this.statsNode.element(uint(6)).assign(vec4(stSum.mul(invXYZ), ssSum.mul(invXYZ), ssMax, max(qMax.sub(qMin), float(0))));
      this.statsNode.element(uint(7)).assign(vec4(nanCount, float(0), float(0), float(0)));
    })().compute(1, [1]);
  }
}

void ivec3;
