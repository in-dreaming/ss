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
import type { SignalStats } from '../../runtime/types.js';
import { createAreaLightPrefilterFeature, AREA_LIGHT_PREFILTER_SIGNAL } from '../features/areaLightPrefilterFeature.js';
import { LOCAL_SHADOW_ATLAS_SIGNAL } from '../lighting/shadowAtlas.js';
import { createDirectLightingFeature, type DirectLightingFeature } from '../features/directLightingFeature.js';
import { createFroxelFogFeature } from '../features/froxelFogFeature.js';
import { createFsssFeature } from '../features/fsssFeature.js';
import { createDeferredMaterialAdapter, createGBufferFeature } from '../features/gbufferFeature.js';
import { createHierarchyFeature } from '../features/hierarchyFeature.js';
import { createLightClusterFeature, LIGHT_CULL_SIGNAL } from '../features/lightClusterFeature.js';
import { createPresentFeature } from '../features/presentFeature.js';
import {
  createReflectionComposeFeature,
  REFLECTION_LOCAL_SIGNALS,
} from '../features/reflectionComposeFeature.js';
import { createShadowFeature, type ShadowFeature } from '../features/shadowFeature.js';
import { createSsilvbTransportFeature } from '../features/ssilvbTransportFeature.js';
import { createTemporalFeature } from '../features/temporalFeature.js';
import { createTransparencyFeature } from '../features/transparencyFeature.js';
import type { LocalSignal, PassExecutor, PipelineMaterialAdapter } from '../graph/types.js';
import { assembleFeaturePipeline } from '../pipelines/featurePipeline.js';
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
    signal: FrameSignal | LocalSignal | 'GBuffer' | 'FroxelInject' | 'History' | 'GIHistory',
  ): Promise<SignalStats>;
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
  const gbufferFeature = createGBufferFeature(session);
  const hierarchyFeature = createHierarchyFeature(session, config.lighting.aoBackend);
  const lightClusterFeature = createLightClusterFeature(session);
  const areaLightPrefilterFeature = createAreaLightPrefilterFeature(session);
  const directLightingFeature = createDirectLightingFeature(session, shadowFeature);
  const transportFeature = createSsilvbTransportFeature(session);
  const reflectionFeature = createReflectionComposeFeature(session);
  const fogFeature = createFroxelFogFeature(
    session,
    directLightingFeature.uniforms.lightDirection,
    config.fog.mode,
    config.fog.maxDistanceMeters,
  );
  const fsssFeature = createFsssFeature(session);
  const transparencyFeature = createTransparencyFeature(session);
  const temporalFeature = createTemporalFeature(session, config.post.taa, true);
  const presentFeature = createPresentFeature(session);

  const deferredMaterialAdapter = createDeferredMaterialAdapter(
    session.frameUniforms.depthScale,
    session.transparencyContext,
  );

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
    renderer: platform.renderer,
    scene: platform.scene,
    camera: platform.camera,
    gbuffer: session.gbuffer,
    sceneDepth: session.sceneDepth,
    froxelInject: session.froxelInject,
    signals: signalsMap,
    history: session.pool.current('TemporalHistory'),
    giHistory: session.pool.current('GIHistory'),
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
    milestones: ['M0', 'M1', 'M2', 'M3'],
    session,
    resourcesHandle: bundle,
    features: [
      shadowFeature,
      gbufferFeature,
      hierarchyFeature,
      directLightingFeature,
      lightClusterFeature,
      areaLightPrefilterFeature,
      transportFeature,
      reflectionFeature,
      fogFeature,
      fsssFeature,
      transparencyFeature,
      temporalFeature,
      presentFeature,
    ],
    worldLightDirection: directLightingFeature.uniforms.lightDirection,
    materialAdapter: deferredMaterialAdapter,
    localSignals: [
      LIGHT_CULL_SIGNAL,
      LOCAL_SHADOW_ATLAS_SIGNAL,
      AREA_LIGHT_PREFILTER_SIGNAL,
      ...REFLECTION_LOCAL_SIGNALS,
    ],
    signalFallbacks: {
      [LIGHT_CULL_SIGNAL]: 'zero',
      [LOCAL_SHADOW_ATLAS_SIGNAL]: 'white',
      [AREA_LIGHT_PREFILTER_SIGNAL]: 'zero',
      ...Object.fromEntries(REFLECTION_LOCAL_SIGNALS.map((s) => [s, 'zero' as const])),
    },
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
