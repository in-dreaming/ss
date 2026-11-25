/**
 * Strictly-typed Three.js / WebGPU pipeline session bundle (zero `@ts-nocheck`).
 *
 * Replaces the former 1,875-line monolithic `@ts-nocheck` closure by composing:
 *  - `ThreePlatformContext` (`src/platform/three/createPlatform.ts`);
 *  - `RenderSession` + `ResourcePool<RenderTarget>` (`src/render/session/RenderSession.ts`);
 *  - 10 self-contained `RenderFeature` modules (`src/render/features/*`).
 */
import type {
  MeshBasicNodeMaterial,
  OrthographicCamera,
  PerspectiveCamera,
  QuadMesh,
  RenderTarget,
  Scene,
  Texture,
  WebGPURenderer,
} from 'three/webgpu';
import type { FrameSignal, RendererConfig } from '../../contracts/index.js';
import {
  createThreePlatform,
  type PbrSurfaceDesc,
  type ThreePlatformContext,
} from '../../platform/three/createPlatform.js';
import type { TslNode, TslTextureNode, TslUniform } from '../../platform/three/tsl.js';
import type { LinearHdrReadback } from '../../platform/three/readback.js';
import type { SignalStats } from '../../runtime/types.js';
import type { SharedVisibilityStats } from '../transport/sharedVisibility.js';
import type { FroxelStats } from '../fog/froxelVolume.js';
import type { AvboitStats } from '../transparency/avboitState.js';
import type { DynamicMotionStats } from '../geometry/motionContract.js';
import type { GpuCullingStats } from '../geometry/gpuCulling.js';
import { createAreaLightPrefilterFeature, AREA_LIGHT_PREFILTER_SIGNAL } from '../features/areaLightPrefilterFeature.js';
import { LOCAL_SHADOW_ATLAS_SIGNAL } from '../lighting/shadowAtlas.js';
import { createDecalFeature } from '../features/decalFeature.js';
import { createDirectLightingFeature, type DirectLightingFeature } from '../features/directLightingFeature.js';
import { createFroxelFogFeature } from '../features/froxelFogFeature.js';
import { createFsssFeature } from '../features/fsssFeature.js';
import { createDeferredMaterialAdapter, createGBufferFeature } from '../features/gbufferFeature.js';
import { createGpuCullingFeature } from '../features/gpuCullingFeature.js';
import { createHierarchyFeature } from '../features/hierarchyFeature.js';
import { createLightClusterFeature, LIGHT_CULL_SIGNAL } from '../features/lightClusterFeature.js';
import { createPresentFeature } from '../features/presentFeature.js';
import {
  createReflectionComposeFeature,
  REFLECTION_LOCAL_SIGNALS,
} from '../features/reflectionComposeFeature.js';
import { createRefractionWaterFeature } from '../features/refractionWaterFeature.js';
import { createShadowFeature, type ShadowFeature } from '../features/shadowFeature.js';
import { createSkinDiffusionFeature } from '../features/skinDiffusionFeature.js';
import { createSsilvbTransportFeature } from '../features/ssilvbTransportFeature.js';
import { createTemporalFeature } from '../features/temporalFeature.js';
import {
  createPostProcessFeature,
  type AutoExposureGpuStats,
  type PostProcessFeature,
} from '../features/postProcessFeature.js';
import type { DynamicResolutionStats } from '../reconstruction/jointBilateralUpsample.js';
import { createAvboitTransparencyFeature } from '../features/avboitTransparencyFeature.js';
import { createSharedVisibilityFeature } from '../features/sharedVisibilityFeature.js';
import { createXegtaoFeature } from '../features/xegtaoFeature.js';
import { createRadianceCascadesFeature } from '../features/radianceCascadesFeature.js';
import { GBUFFER_ATTACHMENT_FORMATS } from '../materials/octNormal.js';
import type { LocalSignal, PassExecutor, PipelineMaterialAdapter } from '../graph/types.js';
import { assembleFeaturePipeline } from '../pipelines/featurePipeline.js';
import {
  DEFERRED_LOCAL_SIGNALS,
  DEFERRED_SIGNAL_FALLBACKS,
} from '../pipelines/deferredScreenSpace.js';
import { FROXEL_SLICES, RenderSession } from '../session/RenderSession.js';

export { FROXEL_SLICES };

export interface SignalHandleEntry {
  readonly read: RenderTarget;
  readonly write: RenderTarget;
  swap(): void;
}

export interface ThreeBundle {
  readonly platform: ThreePlatformContext;
  readonly session: RenderSession;
  /** §8.2 Shared post-processing feature instance reused by deferred & forward pipelines (zero duplicate VRAM). */
  readonly postProcessFeature: PostProcessFeature;
  readonly renderer: WebGPURenderer;
  readonly scene: Scene;
  readonly camera: PerspectiveCamera;
  readonly gbuffer: RenderTarget;
  readonly sceneDepth: RenderTarget;
  readonly froxelInject: RenderTarget;
  readonly signals: ReadonlyMap<FrameSignal, SignalHandleEntry>;
  readonly history: RenderTarget;
  readonly giHistory: RenderTarget;
  readonly quad: QuadMesh;
  readonly uniforms: Record<string, TslUniform<any>>;
  readonly environmentTexture: { value: unknown };
  readonly envTexNode: TslTextureNode;
  readonly envMissTexNode: TslTextureNode;
  readonly shadowCamera: OrthographicCamera;
  readonly shadowMaterial: MeshBasicNodeMaterial;
  readonly depthMaterial: MeshBasicNodeMaterial;
  readonly shadowFeature: ShadowFeature;
  readonly directLightingFeature: DirectLightingFeature;
  readonly deferredMaterialAdapter: PipelineMaterialAdapter<PbrSurfaceDesc>;
  readonly deferredExecutors: Map<string, PassExecutor<ThreeBundle>>;
  msaaSamples: number;
  equirectUV(direction: TslNode): TslNode;
  setEnvironmentTexture(tex: Texture): void;
  signalTexture(signal: FrameSignal): RenderTarget;
  swapSignal(signal: FrameSignal): RenderTarget;
  debugTexture(signal: FrameSignal | null): RenderTarget;
  setDepthScale(metres: number): void;
  setShadowFrustum(
    center: readonly [number, number, number],
    radius: number,
    lightDirection: readonly [number, number, number],
    focusCenter?: readonly [number, number, number],
    focusRadius?: number,
  ): void;
  updateShadowLightDirection(lightDirection: readonly [number, number, number]): void;
  restoreDefaultLight(): void;
  resetHistory(): void;
  updateFrameMatrices(): void;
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
  /** §9.3: Full-resolution linear Float32 RGBA readback for HDR reference comparison. */
  readSignalFloat32(
    signal?: FrameSignal | LocalSignal,
  ): Promise<LinearHdrReadback>;
  /**
   * §6 diagnostics: GBuffer attachment byte budget (exact 24 B/sample),
   * MaterialRecordDatabase slot counts, DecalDatabase count, and refractive
   * Layer 2 mesh count.
   */
  readMaterialsStats(): {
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
  };
  /**
   * §2.1 GPU readback of the REAL `array<u32>` visibility bitmask storage
   * buffer. `readSignalStats` only sees RenderTargets; this is the only way to
   * prove the shared representation is an integer bitmask and not a float fake.
   */
  readSharedVisibilityStats(): Promise<SharedVisibilityStats>;
  /**
   * §3 GPU readback of AVBOIT storage buffers (1D Depth Warp LUT metadata,
   * 8|8|8|8 mono & 10|10|10 colour atomic extinctions, overflowMinDepth,
   * zeroTransmittanceDepth, Early-Out drawIndirect args, GPU particles).
   */
  readAvboitStats(): Promise<AvboitStats>;
  /**
   * §4 GPU readback of the real 3D StorageTexture Froxel volume (dimensions,
   * injected source contrast, temporal reuse, RGB transmittance, tau_s, NaN count).
   */
  readFroxelStats(): Promise<FroxelStats>;
  /** §7.1 Dynamic motion contract registration & per-frame reactive counters. */
  readDynamicMotionStats(): DynamicMotionStats;
  /** §7.2 GPU readback of compute culling counters & 3-tier LOD `drawIndexedIndirect` args. */
  readGpuCullingStats(): Promise<GpuCullingStats>;
  /** §8 GPU readback of Auto Exposure Compute histogram + 3-tier resolution & TAA state. */
  readChapter8Stats(): Promise<{
    readonly autoExposure: AutoExposureGpuStats;
    readonly resolution: DynamicResolutionStats;
    readonly jitterUV: readonly [number, number];
    readonly lightingRevision: number;
    readonly p07aMrtAttachments: number;
  }>;
  setDynamicScaleOverride(scale: number | null): boolean;
  setMsaaSamples(samples: number): void;
  setFxaaEnabled(enabled: boolean): void;
  resize(width: number, height: number): void;
  dispose(): void;
}

export function createThreeBundle(host: HTMLElement, config: RendererConfig): ThreeBundle {
  const platform = createThreePlatform(host);
  const session = new RenderSession(platform, config);

  const shadowFeature = createShadowFeature(
    session,
    config.lighting.shadowMaps,
    config.lighting.shadowFilter,
  );
  const gpuCullingFeature = createGpuCullingFeature(session);
  const gbufferFeature = createGBufferFeature(session);
  const decalFeature = createDecalFeature(session);
  const hierarchyFeature = createHierarchyFeature(session, config.lighting.aoBackend);
  const lightClusterFeature = createLightClusterFeature(session);
  const areaLightPrefilterFeature = createAreaLightPrefilterFeature(session);
  const directLightingFeature = createDirectLightingFeature(session, shadowFeature);
  const sharedVisibilityFeature = createSharedVisibilityFeature(session);
  const xegtaoFeature = createXegtaoFeature(session);
  const radianceCascadesFeature = createRadianceCascadesFeature(session);
  const transportFeature = createSsilvbTransportFeature(session);
  const skinDiffusionFeature = createSkinDiffusionFeature(session);
  const reflectionFeature = createReflectionComposeFeature(session);
  const fogFeature = createFroxelFogFeature(
    session,
    directLightingFeature.uniforms.lightDirection,
    config.fog.mode,
    config.fog.maxDistanceMeters,
  );
  const fsssFeature = createFsssFeature(session);
  const refractionWaterFeature = createRefractionWaterFeature(session);
  const transparencyFeature = createAvboitTransparencyFeature(session);
  const temporalFeature = createTemporalFeature(session, config.post.taa, true);
  const postProcessFeature = createPostProcessFeature(session, true);
  session.setAdaptedExposureGain(postProcessFeature.adaptedExposureGain);
  const presentFeature = createPresentFeature(
    session,
    undefined,
    true,
    true,
    postProcessFeature.adaptedExposureGain,
  );

  const deferredMaterialAdapter = createDeferredMaterialAdapter(session);

  // Build read-only view over `session.pool` for diagnostics / size accounting.
  const signalsMap = new Map<FrameSignal, SignalHandleEntry>();
  for (const signal of session.pool.signals()) {
    const frameSig = signal as FrameSignal;
    signalsMap.set(frameSig, {
      get read() {
        return session.pool.resolve(signal);
      },
      get write() {
        return session.pool.current(signal);
      },
      swap() {
        session.pool.swap(signal);
      },
    });
  }

  const bundle: ThreeBundle = {
    platform,
    session,
    postProcessFeature,
    renderer: platform.renderer,
    scene: platform.scene,
    camera: platform.camera,
    gbuffer: session.gbuffer,
    sceneDepth: session.sceneDepth,
    froxelInject: session.froxelInject,
    signals: signalsMap,
    get history() {
      return session.pool.current('TemporalHistory');
    },
    get giHistory() {
      return session.pool.current('GIHistory');
    },
    quad: platform.quad,
    uniforms: session.allUniforms,
    environmentTexture: session.envState.textureRef,
    envTexNode: session.envState.envTexNode,
    envMissTexNode: session.envState.envMissTexNode,
    shadowCamera: session.shadowFrustum.camera,
    shadowMaterial: session.defaultShadowMaterial,
    depthMaterial: session.defaultDepthMaterial,
    shadowFeature,
    directLightingFeature,
    deferredMaterialAdapter,
    deferredExecutors: new Map(),
    msaaSamples: 0,
    equirectUV: (dir) => session.envState.equirectUV(dir),
    setEnvironmentTexture: (tex) => session.setEnvironmentTexture(tex),
    signalTexture: (signal) => session.pool.resolve(signal),
    swapSignal: (signal) => session.pool.swap(signal),
    debugTexture: (signal) => session.debugTarget(signal),
    setDepthScale: (metres) => session.setDepthScale(metres),
    setShadowFrustum(center, radius, lightDirection, focusCenter, focusRadius) {
      const snap = session.shadowFrustum.fitFrustum(
        center,
        radius,
        lightDirection,
        focusCenter,
        focusRadius,
      );
      directLightingFeature.syncShadowSnapshot(snap);
    },
    updateShadowLightDirection(lightDirection) {
      const snap = session.shadowFrustum.updateLightDirection(lightDirection);
      if (snap) directLightingFeature.syncShadowSnapshot(snap);
    },
    restoreDefaultLight() {
      directLightingFeature.uniforms.lightIntensity.value = session.shadowFrustum.defaultLightIntensity;
      directLightingFeature.uniforms.lightColor.value.copy(session.shadowFrustum.defaultLightColor);
      const snap = session.shadowFrustum.restoreDefaultDirection();
      if (snap) directLightingFeature.syncShadowSnapshot(snap);
    },
    resetHistory: () => session.resetHistory(),
    updateFrameMatrices: () =>
      session.updateFrameMatrices(directLightingFeature.uniforms.lightDirection.value),
    readSignalStats: (signal) => session.readSignalStats(signal),
    readSignalFloat32: (signal) => session.readSignalFloat32(signal),
    readMaterialsStats: () => ({
      gbufferBytesPerSample: GBUFFER_ATTACHMENT_FORMATS.reduce((s, a) => s + a.bytesPerSample, 0),
      gbufferAttachments: GBUFFER_ATTACHMENT_FORMATS.map((a) => ({
        name: a.name,
        format: a.format,
        bytesPerSample: a.bytesPerSample,
      })),
      materialRecordCount: session.materials.getStats().activeRecords,
      hasSkin: session.materials.hasSkin,
      hasExtendedPbr: session.materials.hasExtendedPbr,
      hasHair: session.materials.hasHair,
      decalCount: session.decals.count,
      refractiveMeshCount: session.platform.queues.refractive.length,
    }),
    readSharedVisibilityStats: () => session.sharedVisibility.readStats(),
    readAvboitStats: () => session.avboit.readStats(),
    readFroxelStats: () => session.froxelVolume.readStats(),
    readDynamicMotionStats: () => session.dynamicMotion.getStats(),
    readGpuCullingStats: () => session.gpuCulling.readStats(),
    readChapter8Stats: async () => ({
      autoExposure: await postProcessFeature.readAutoExposureStats(),
      resolution: session.getResolutionStats(),
      jitterUV: [
        session.frameUniforms.jitter.value.x,
        session.frameUniforms.jitter.value.y,
      ] as const,
      lightingRevision: session.lightingRevision,
      p07aMrtAttachments: session.pool.current('DirectionalRadiance').textures.length,
    }),
    setDynamicScaleOverride: (scale) => session.setDynamicScaleOverride(scale),
    setMsaaSamples(samples) {
      bundle.msaaSamples = samples >= 4 ? 4 : 0;
      session.setMsaaSamples(bundle.msaaSamples);
    },
    setFxaaEnabled: (enabled) => session.setFxaaEnabled(enabled),
    resize: (width, height) => session.resize(width, height),
    dispose: () => session.dispose(),
  };

  const assembled = assembleFeaturePipeline<ThreeBundle>({
    id: 'deferred_screen_space',
    label: 'Deferred + unified screen-space',
    description: 'Modular deferred + unified screen-space pipeline',
    milestones: ['M0', 'M1', 'M2', 'M3', 'M4', 'M5'],
    session,
    resourcesHandle: bundle,
    features: [
      gpuCullingFeature,
      shadowFeature,
      gbufferFeature,
      decalFeature,
      sharedVisibilityFeature,
      xegtaoFeature,
      hierarchyFeature,
      directLightingFeature,
      lightClusterFeature,
      areaLightPrefilterFeature,
      radianceCascadesFeature,
      transportFeature,
      skinDiffusionFeature,
      reflectionFeature,
      fogFeature,
      fsssFeature,
      refractionWaterFeature,
      transparencyFeature,
      temporalFeature,
      postProcessFeature,
      presentFeature,
    ],
    worldLightDirection: directLightingFeature.uniforms.lightDirection,
    materialAdapter: deferredMaterialAdapter,
    localSignals: [...DEFERRED_LOCAL_SIGNALS],
    signalFallbacks: DEFERRED_SIGNAL_FALLBACKS,
  });

  for (const [passId, exec] of assembled.executors()) {
    bundle.deferredExecutors.set(passId, exec);
  }

  return bundle;
}

export function createDeferredExecutors(
  bundle: ThreeBundle,
): Map<string, PassExecutor<ThreeBundle>> {
  return bundle.deferredExecutors;
}
