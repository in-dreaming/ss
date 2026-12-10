import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import {
  DEFAULT_RENDERER_CONFIG,
  FRAME_SIGNALS,
  applyScientificNeutralPost,
  deviceCaps,
  parseConfig,
  stableStringify,
  strictScreenConfigIssues,
  validateCapabilities,
  validateEnvironment,
  validateFeatureSupport,
  validateImplementedValues,
  type CapabilityIssue,
  type DeviceCaps,
  type EnvironmentIndex,
  type FrameSignal,
  type RendererConfig,
  type Replay,
  type ReplayFrame,
  type ReplayFrameLight,
  type ResultRecord,
  type SceneIndex,
} from '../contracts/index.js';
import { buildResultRecord, downloadText, framesCsv, passStatsCsv } from '../benchmark/export.js';
import {
  ARM_PROFILES,
  buildBenchmarkSchedule,
  summarizeBenchmarkSuite,
  type BenchmarkArmId,
  type BenchmarkSuiteResult,
} from '../benchmark/runner.js';
import { InputSource, type CameraSample, type InputSourceMode } from '../core/InputSource.js';
import type { PbrSurfaceDesc } from '../platform/three/createPlatform.js';
import { asComputeRenderer } from '../platform/three/tsl.js';
import { readRenderTargetStats } from '../platform/three/readback.js';
import { LIGHT_STRIDE, type LightSpec } from '../render/lighting/lightTypes.js';
import { generateStressLightRig } from '../render/lighting/restirDi.js';
import { MAX_SHADOW_SLOTS, SHADOW_SLOT_STRIDE_VEC4 } from '../render/lighting/shadowAtlas.js';
import type { DecalSpec } from '../render/materials/decals.js';
import { runGpuScreenOracle } from '../benchmark/screenOracle.js';
import {
  defaultSceneReflectionProbes,
  type ReflectionProbeSpec,
} from '../render/reflection/reflectionProbes.js';
import { PipelineRegistry } from '../render/graph/PipelineRegistry.js';
import { RenderGraph, fnv1a32, validateCompiledPlan } from '../render/graph/RenderGraph.js';
import { FrameTimingRecorder } from '../render/graph/timing.js';
import {
  WebGpuPassTimestampProfiler,
  aggregateLogicGroupTimings,
} from '../render/graph/gpuTimestamps.js';
import type { CompiledGraph, FrameContext, FrameTiming, LocalSignal } from '../render/graph/types.js';
import { createDeferredPipeline } from '../render/pipelines/deferredScreenSpace.js';
import { createForwardBaselinePipeline } from '../render/pipelines/forwardBaseline.js';
import { createIndependentBaselinePipeline } from '../render/pipelines/independentBaseline.js';
import {
  createVisibilityBufferPipeline,
  type VisibilityBufferPipelineHandle,
} from '../render/pipelines/visibilityBufferPipeline.js';
import { createThreeBundle, type ThreeBundle } from '../render/three/ThreeBundle.js';
import { applyPostPreset, type PostPresetId } from '../render/post/postPresets.js';
import { EnvironmentManager } from '../scene/EnvironmentManager.js';
import { ReplayAnimator } from '../scene/ReplayAnimator.js';
import type {
  DynamicDemoStatePatch,
  DynamicLabController,
} from '../scene/dynamicGeometryLabScene.js';
import type { AnimationMixer } from 'three/webgpu';
import {
  clearLoadedScene,
  loadSceneIntoPlatform,
  rebindSceneMaterials,
  resolveLightRig,
} from '../scene/SceneLoader.js';
import type {
  AntialiasingMode,
  AntialiasingState,
  AreaLightPrefilterStats,
  BenchmarkSuiteOptions,
  BlockerSummary,
  CameraState,
  RuntimeApi,
  RuntimeOptions,
  RuntimeStatus,
  ScreenRgb,
  SplitScreenRightMode,
  SplitScreenState,
} from './types.js';

const TAA_NOTE = '§8.1 完整 TAA / TAAU 已在 P15_TemporalOutput 接入（Halton 16-phase 子像素抖动 + 5-tap Catmull-Rom 历史锐化 + Karis/YCoCg 3×3 方差裁剪 + ΔV 显露检测 + 统一 Reactive Mask），由 config.post.taa 控制。'
  + '抗锯齿模式可额外叠加：off / msaa4（GBuffer 4× MSAA）/ fxaa（对比度引导边缘过滤）/ msaa4+fxaa。';

const FRAME_SIGNAL_SET: ReadonlySet<string> = new Set<string>(FRAME_SIGNALS);

function aaState(mode: AntialiasingMode): AntialiasingState {
  const msaa = mode.includes('msaa4');
  const fxaa = mode.includes('fxaa');
  return {
    mode,
    msaaSamples: msaa ? 4 : 0,
    fxaaEnabled: fxaa,
    taaNote: TAA_NOTE,
  };
}

async function getJson<T>(url: string): Promise<T> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url} -> HTTP ${response.status}`);
  return response.json() as Promise<T>;
}

function syntheticReplayFrame(frameIndex: number): ReplayFrame {
  return {
    frameIndex,
    simulationTime: frameIndex / 60,
    camera: { position: [0, 1.6, 4], target: [0, 1.2, 0], fovDegrees: 60, near: 0.05, far: 1000 },
    lights: [],
    animations: [],
    environment: null,
    environmentRevision: 0,
    jitterUV: [0, 0],
    exposureEV: 0,
    events: [],
    historyReset: frameIndex === 0,
    resetReason: frameIndex === 0 ? 'first_frame' : null,
  };
}

function cloneCamera(camera: CameraSample): CameraSample {
  return { ...camera, position: [...camera.position], target: [...camera.target] };
}

/**
 * Orchestrates the render loop, input sampling, pipeline switching, scene &
 * environment management, and benchmark recording.
 *
 * Scene loading (`src/scene/`), platform primitives (`src/platform/three/`),
 * GPU resource pooling (`RenderSession`) and individual rendering features
 * (`src/render/features/*`) are cleanly decoupled behind narrow interfaces.
 */
export function createRuntime(options: RuntimeOptions): RuntimeApi {
  let config: RendererConfig = parseConfig(options.initialConfig ?? DEFAULT_RENDERER_CONFIG);
  let bundle: ThreeBundle | null = null;
  let visibilityPipelineHandle: VisibilityBufferPipelineHandle | null = null;
  let graph: RenderGraph | null = null;
  let compiled: CompiledGraph | null = null;
  let executors: Map<string, (ctx: FrameContext<ThreeBundle>) => void | Promise<void>> = new Map();
  let controls: OrbitControls | null = null;
  let resizeObserver: ResizeObserver | null = null;
  let operationQueue: Promise<unknown> = Promise.resolve();
  let raf = 0;
  let running = false;
  let rendering = false;
  let frameIndex = 0;
  let paused = false;
  let stepOnce = false;
  let debugSignal: FrameSignal | LocalSignal | null = null;
  let inputMode: InputSourceMode = 'live';
  let sceneId = 't01_color_bounce_box';
  let pipelineId = config.pipelineId || 'deferred_screen_space';
  let sceneIndex: SceneIndex | null = null;
  let caps: DeviceCaps | null = null;
  let replayJson: unknown = null;
  let sceneJson: unknown = null;
  let blockers: BlockerSummary[] = [];
  let readiness: Record<string, string> = {};
  let gpuFrameMs: number | null = null;
  let lastTiming: FrameTiming | null = null;
  let fps = 0;
  let fpsFrames = 0;
  let fpsStart = performance.now();
  let sceneLoading = false;
  let sceneLoadMessage: string | null = null;
  let sceneLightRig: readonly LightSpec[] = [];
  let sceneDefaultDecals: readonly DecalSpec[] = [];
  let activeLightRig: string | null = null;
  let autoEnabledT09Particles = false;
  let activeDynamicLab: DynamicLabController | null = null;
  let activeGltfMixer: AnimationMixer | null = null;
  /**
   * §2.3 T15 diagnostic: force the single directional sun intensity so the
   * browser harness can build a REAL black field and a light-off step on GPU.
   * `null` restores the authored sun. Never used by the HUD or benchmarks.
   */
  let sunIntensityOverride: number | null = null;
  let antialiasing: AntialiasingState = aaState('fxaa');
  let orbitEnabled = true;
  let defaultCamera: CameraSample = {
    position: [0, 1.6, 4],
    target: [0, 1.2, 0],
    fovDegrees: 60,
    near: 0.05,
    far: 1000,
  };

  const frames: FrameTiming[] = [];
  const presentationIntervals: number[] = [];
  let lastFrameEndMs = 0;
  let splitEnabled = false;
  let splitPosition = 0.5;
  let splitRightPipelineId = 'three_independent_baseline';
  let splitRightMode: SplitScreenRightMode = 'pipeline';
  let benchmarkRunning = false;
  let benchmarkProgress: string | null = null;
  let lastBenchmarkSuite: BenchmarkSuiteResult | null = null;
  const timingRecorder = new FrameTimingRecorder();
  const gpuProfiler = new WebGpuPassTimestampProfiler();
  const input = new InputSource([960, 540]);
  const registry = new PipelineRegistry();
  const envManager = new EnvironmentManager();
  const replayAnimator = new ReplayAnimator();
  const listeners = new Set<(status: RuntimeStatus) => void>();
  const logs: string[] = [];
  const device = {
    backend: 'unknown',
    adapter: 'unknown',
    webgpu: false,
    deviceLost: false,
    error: null as string | null,
  };

  function log(message: string): void {
    logs.push(message);
    while (logs.length > 80) logs.shift();
  }

  function cameraSnapshot(): CameraState {
    const camera = bundle?.camera;
    const target = controls?.target;
    return {
      position: camera ? [camera.position.x, camera.position.y, camera.position.z] : [...defaultCamera.position],
      target: target ? [target.x, target.y, target.z] : [...defaultCamera.target],
      fovDegrees: camera?.fov ?? defaultCamera.fovDegrees,
      near: camera?.near ?? defaultCamera.near,
      far: camera?.far ?? defaultCamera.far,
      orbitEnabled: orbitEnabled && controls?.enabled === true,
      control: 'orbit',
    };
  }

  function splitRightLabel(): string {
    if (splitRightMode === 'ablation_no_gi') return `${pipelineId} (No GI)`;
    if (splitRightMode === 'ablation_no_fog') return `${pipelineId} (No Fog)`;
    if (splitRightMode === 'ablation_no_ssr') return `${pipelineId} (No SSR)`;
    if (splitRightMode === 'ablation_deterministic_ssr') return `${pipelineId} (Deterministic SSR)`;
    return splitRightPipelineId;
  }

  function splitSnapshot(): SplitScreenState {
    return {
      enabled: splitEnabled,
      splitPosition,
      leftLabel: pipelineId,
      rightPipelineId: splitRightPipelineId,
      rightMode: splitRightMode,
      rightLabel: splitRightLabel(),
    };
  }

  function snapshot(phase: RuntimeStatus['phase']): RuntimeStatus {
    const pipelineList = registry.list();
    return {
      phase,
      backend: device.backend,
      adapter: device.adapter,
      webgpuAvailable: device.webgpu,
      deviceLost: device.deviceLost,
      error: device.error,
      frameIndex,
      fps,
      gpuFrameMs,
      paused,
      sceneId,
      pipelineId,
      pipelines: pipelineList,
      inputMode,
      configInputMode: config.inputMode,
      pipelineNote: pipelineList.length <= 1
        ? 'single registered pipeline; setPipeline() is a no-op'
        : `${pipelineList.length} pipelines registered (active: ${pipelineId})`,
      debugSignal,
      configHash: fnv1a32(stableStringify(config)),
      graph: compiled,
      lastTiming,
      readiness,
      blockers,
      featureMatrix: options.featureMatrix,
      environmentPresetId: envManager.getPresetId(),
      environmentChannels: envManager.getChannels(),
      camera: cameraSnapshot(),
      antialiasing,
      sceneLoading,
      sceneLoadMessage,
      lightCount: bundle?.session.lights.count ?? 0,
      lightingRevision: bundle?.session.lights.currentRevision ?? 0,
      mediumRevision: bundle?.session.froxelVolume.mediumRevision ?? 0,
      deterministicCapture: input.isDeterministicCapture,
      deterministicSeedFrame: input.deterministicSeedFrame,
      splitScreen: splitSnapshot(),
      benchmarkRunning,
      benchmarkProgress,
      lastBenchmarkSuite,
      log: [...logs],
    };
  }

  let status = snapshot('idle');
  const emit = (phase?: RuntimeStatus['phase']): void => {
    status = snapshot(phase ?? status.phase);
    for (const listener of listeners) listener(status);
  };

  function effectiveCaps(): DeviceCaps {
    if (caps) return caps;
    log('capability probe unavailable; setConfig enforces config-level gates only');
    return deviceCaps.parse({
      schemaVersion: 4,
      capturedAtUTC: new Date().toISOString(),
      browser: navigator.userAgent,
      userAgent: navigator.userAgent,
      OS: navigator.platform || 'unknown',
      webgpuAvailable: device.webgpu,
      adapterInfo: null,
      features: [],
      limits: {},
      maxColorAttachments: 4,
      maxColorAttachmentBytesPerSample: 128,
      maxStorageTexturesPerShaderStage: 8,
      timestampQuery: true,
      shaderF16: false,
      float32Filterable: false,
      mrt4PipelineCreated: true,
      computeStorageTextureOk: true,
      errors: [],
    });
  }

  function compile(): void {
    if (!graph) return;
    compiled = graph.compile(config, { matrix: options.featureMatrix });
    bundle?.session.applyCompiledFallbacks(compiled);
    const issues = [...graph.validate(), ...validateCompiledPlan(compiled)];
    for (const issue of issues) log(`graph ${issue.code}: ${issue.message}`);
    emit();
  }

  function applyConfigUniforms(): void {
    if (!bundle) return;
    bundle.session.frameUniforms.strictMiss.value = config.inputMode === 'strict_screen' ? 1 : 0;
    envManager.syncConfigChannels(config.inputMode);
  }

  function applyAntialiasing(): void {
    if (!bundle) return;
    bundle.setMsaaSamples(pipelineId === 'deferred_screen_space' ? antialiasing.msaaSamples : 0);
    bundle.setFxaaEnabled(antialiasing.fxaaEnabled);
    log(`AA -> ${antialiasing.mode} (MSAA ${antialiasing.msaaSamples}x, FXAA ${antialiasing.fxaaEnabled ? 'on' : 'off'})`);
    emit();
  }

  function syncControls(camera: CameraSample): void {
    if (!bundle) return;
    bundle.camera.position.set(...camera.position);
    bundle.camera.lookAt(camera.target[0], camera.target[1], camera.target[2]);
    bundle.camera.fov = camera.fovDegrees;
    bundle.camera.near = camera.near;
    bundle.camera.far = camera.far;
    bundle.camera.updateProjectionMatrix();
    bundle.camera.updateMatrixWorld(true);
    if (controls) {
      controls.target.set(camera.target[0], camera.target[1], camera.target[2]);
      controls.enabled = orbitEnabled && input.currentMode === 'live';
      controls.update();
    }
  }

  async function refreshEnvironment(force = false): Promise<void> {
    if (!bundle) return;
    const activeBundle = bundle;
    await envManager.refreshForSceneAndMode(
      config.inputMode,
      sceneId,
      (tex) => activeBundle.setEnvironmentTexture(tex),
      log,
      force,
    );
    emit();
  }

  async function setEnvironmentPreset(presetId: string): Promise<void> {
    if (!bundle) return;
    const activeBundle = bundle;
    await envManager.applyPreset(
      presetId,
      config.inputMode,
      (tex) => activeBundle.setEnvironmentTexture(tex),
      log,
    );
    emit();
  }

  function activatePipeline(id: string, rebindScene: boolean): void {
    if (!bundle) throw new Error('runtime not started');
    const definition = registry.get<ThreeBundle, PbrSurfaceDesc>(id);
    const nextGraph = new RenderGraph(id, definition.passes, {
      localSignals: definition.localSignals,
      signalFallbacks: definition.signalFallbacks,
      milestoneCeiling: definition.milestoneCeiling,
    });
    const issues = nextGraph.validate();
    if (issues.length > 0) {
      throw new Error(`PIPELINE_INVALID: ${issues.map((i) => `${i.code}:${i.passId}`).join(', ')}`);
    }

    graph = nextGraph;
    executors = definition.executors();
    pipelineId = id;
    config = { ...config, pipelineId: id };
    definition.activate?.();
    if (rebindScene && definition.materialAdapter) {
      bundle.session.materials.reset();
      rebindSceneMaterials(bundle.platform, definition.materialAdapter);
    }
    bundle.resetHistory();
    applyConfigUniforms();
    compile();
  }

  async function loadScene(id: string): Promise<void> {
    if (!bundle || !sceneIndex) throw new Error('runtime not started');
    sceneId = id;
    bundle.session.avboit.sceneId = id;
    sceneLoading = true;
    const entry = sceneIndex.scenes.find((item) => item.sceneId === id);
    sceneLoadMessage = entry ? `正在加载 ${entry.displayName}…` : `正在加载 ${id}…`;
    emit();
    replayAnimator.clear();

    try {
      const definition = registry.get<ThreeBundle, PbrSurfaceDesc>(pipelineId);
      const adapter = definition.materialAdapter ?? bundle.deferredMaterialAdapter;
      if (pipelineId === 'visibility_buffer_deferred') {
        definition.activate?.();
      }
      bundle.session.materials.reset();
      bundle.session.decals.clear();
      bundle.session.caustics.clear();
      bundle.session.weather.invalidateRainMap();
      bundle.session.dynamicMotion.clear();
      bundle.session.gpuCulling.clear();
      activeDynamicLab = null;
      activeGltfMixer = null;
      const loaded = await loadSceneIntoPlatform(id, sceneIndex, bundle.platform, adapter, log);
      sceneJson = loaded.sceneEntry;
      defaultCamera = loaded.defaultCamera;
      replayAnimator.bind(loaded.animatedItems);
      sceneDefaultDecals = loaded.decals;
      bundle.session.decals.setDecals(loaded.decals);
      activeDynamicLab = loaded.dynamicLab ?? null;
      activeGltfMixer = loaded.gltfMixer ?? null;

      // §7.1: register all dynamic meshes (Skinned / Morph / Instanced / Batched, plus
      // rigid node-animated glTF meshes driven by AnimationMixer; ReplayAnimator scenes
      // already write explicit motionUniform so they are not double-counted).
      const forceGltfRigid = activeGltfMixer !== null;
      for (const item of bundle.platform.queues.opaque) {
        bundle.session.dynamicMotion.registerMesh(item.mesh, forceGltfRigid);
      }
      if (activeDynamicLab) {
        const st = activeDynamicLab.getState();
        bundle.session.dynamicMotion.setInstanceIds(activeDynamicLab.instancedMesh, st.instancedIds);
        bundle.session.dynamicMotion.setInstanceIds(activeDynamicLab.batchedMesh, st.batchedIds);
      }

      // §7.2: register opaque scene meshes & optional 3-tier LOD indirect crowd
      bundle.session.gpuCulling.rebuildFromScene(bundle.platform.queues.opaque);
      if (activeDynamicLab) {
        bundle.session.gpuCulling.setCrowdInstances(activeDynamicLab.crowdSpecs);
      }

      sceneLightRig = loaded.sceneLights;
      if (activeLightRig !== null) {
        restoreRigConfig();
        activeLightRig = null;
      }
      bundle.session.lights.setSceneLights(sceneLightRig);
      bundle.session.froxelVolume.setLocalVolumes(null);
      bundle.session.froxelVolume.setGlobalMedium(loaded.globalFogOverrides ?? null);
      bundle.session.froxelVolume.setSceneDefaultVolumes(loaded.localFogVolumes);
      bundle.setDepthScale(loaded.depthScale);
      bundle.setShadowFrustum(
        loaded.shadowSetup.center,
        loaded.shadowSetup.radius,
        loaded.shadowSetup.lightDirection,
        loaded.shadowSetup.focusCenter,
        loaded.shadowSetup.focusRadius,
      );
      bundle.session.reflectionProbes.setSceneDefaults(
        defaultSceneReflectionProbes(
          id,
          loaded.shadowSetup.center,
          loaded.shadowSetup.radius,
          loaded.shadowSetup.focusCenter,
          loaded.shadowSetup.focusRadius,
        ),
      );
      input.setLiveCamera(defaultCamera);
      syncControls(defaultCamera);
      log(loaded.logMessage);

      replayJson = loaded.loadedReplay;
      if (replayJson && typeof replayJson === 'object' && 'frameCount' in replayJson) {
        input.useReplay(replayJson as Replay);
        input.useLive();
        log(`replay attached: ${(replayJson as Replay).replayId}, ${(replayJson as Replay).frameCount} frames`);
      }
      if (id === 't05_lighting_lab') {
        // Seed P04d tile 0 with the authored left-red / right-blue split so
        // enabling the `dynamic_screen` rig immediately shows colour instead of white.
        bundle.session.areaLightPrefilter.setSplit(
          0,
          [4.0, 0.12, 0.12],
          [0.12, 0.18, 4.0],
        );
      }
      if (id === 't09_avboit_lab' && (!config.transparency.particles || config.transparency.particlePreset === 'off')) {
        // Automatically enable the 4-emitter GPU particle showcase when entering
        // the T09 AVBOIT & GPU Particles lab so smoke, additive sparks and snow
        // are visible immediately without manual two-step HUD toggling.
        config = parseConfig({
          ...config,
          transparency: {
            ...config.transparency,
            particles: true,
            particlePreset: 't09_showcase',
          },
        });
        autoEnabledT09Particles = true;
        compile();
        applyConfigUniforms();
      } else if (id !== 't09_avboit_lab' && autoEnabledT09Particles) {
        autoEnabledT09Particles = false;
        if (config.transparency.particlePreset === 't09_showcase') {
          config = parseConfig({
            ...config,
            transparency: {
              ...config.transparency,
              particles: false,
              particlePreset: 'off',
            },
          });
          compile();
          applyConfigUniforms();
        }
      }
      sceneLoadMessage = null;
      bundle.resetHistory();
      log(`scene ready: ${id}`);
      await refreshEnvironment(true);
    } catch (error) {
      const message = (error as Error).message;
      sceneLoadMessage = `加载失败：${message}`;
      device.error = message;
      log(`scene load failed: ${message}`);
      throw error;
    } finally {
      sceneLoading = false;
      emit();
    }
  }

  function frameContext(index: number): FrameContext<ThreeBundle> | null {
    if (!bundle) return null;

    const sampled = input.sample(index);
    const authoredFrame = sampled.replayFrame ?? syntheticReplayFrame(index);
    // §2.3: inject a scripted directional state so `directLightingFeature`
    // derives a zero-intensity sun (real GPU black field / light-off step).
    // Keeping it in the replay frame means the normal light-buffer path, CSM
    // slot allocation and lightingRevision invalidation all run unchanged.
    const replayFrame = sunIntensityOverride === null ? authoredFrame : {
      ...authoredFrame,
      lights: [
        {
          lightId: 'chapter2_sun_switch',
          enabled: true,
          type: 'directional' as const,
          intensity: sunIntensityOverride,
          position: [0.4, 0.8, 0.3] as [number, number, number],
          color: [1, 1, 1] as [number, number, number],
        },
        ...authoredFrame.lights.filter((light) => light.type !== 'directional'),
      ],
    };
    const composedEnvironment = envManager.composeFrameEnvironment(config, replayFrame);
    const activeReplaySpec = replayJson && typeof replayJson === 'object' && 'animations' in replayJson
      ? (replayJson as Replay)
      : null;
    replayAnimator.drive(replayFrame, activeReplaySpec, index, sampled.mode === 'replay');
    if (activeDynamicLab) {
      activeDynamicLab.step(index, bundle.session.dynamicMotion, bundle.session.gpuCulling);
    }
    if (activeGltfMixer) {
      activeGltfMixer.update(1 / 60);
    }

    if (sampled.mode === 'live' && controls?.enabled) {
      controls.update();
      const camera = bundle.camera;
      input.setLiveCamera({
        position: [camera.position.x, camera.position.y, camera.position.z],
        target: [controls.target.x, controls.target.y, controls.target.z],
        fovDegrees: sampled.camera.fovDegrees,
        near: sampled.camera.near,
        far: sampled.camera.far,
      });
      camera.fov = sampled.camera.fovDegrees;
      camera.near = sampled.camera.near;
      camera.far = sampled.camera.far;
      camera.updateProjectionMatrix();
    } else {
      const camera = sampled.camera;
      bundle.camera.position.set(...camera.position);
      bundle.camera.lookAt(camera.target[0], camera.target[1], camera.target[2]);
      bundle.camera.fov = camera.fovDegrees;
      bundle.camera.near = camera.near;
      bundle.camera.far = camera.far;
      bundle.camera.updateProjectionMatrix();
      if (controls) controls.enabled = false;
    }
    bundle.camera.updateMatrixWorld(true);

    return {
      frameIndex: index,
      history: sampled.history,
      config,
      replayFrame: { ...replayFrame, environment: composedEnvironment },
      debugSignal,
      resources: bundle,
      timing: timingRecorder,
      compiledGraph: compiled ?? undefined,
      signals: (compiled?.resources ?? [])
        .filter((resource): resource is typeof resource & { signal: FrameSignal } =>
          FRAME_SIGNAL_SET.has(resource.signal))
        .map((resource) => ({
          name: resource.signal,
          domain: 'scene_linear' as const,
          sizeClass: resource.extent === 'quarter' ? ('quarter' as const) : ('render' as const),
          sourceRevision: index,
        })),
    };
  }

  async function renderFrame(
    index: number,
    opts?: { readonly resolveGpuTimestamp?: boolean },
  ): Promise<void> {
    if (!bundle || !compiled) return;
    const ctx = frameContext(index);
    if (!ctx) return;
    const start = performance.now();
    const shouldResolveGpu = opts?.resolveGpuTimestamp === true || index % 30 === 0;
    const profilingActive = await gpuProfiler.prepareFrame(bundle.renderer, shouldResolveGpu);
    for (const pass of compiled.passes) {
      const executor = executors.get(pass.id);
      if (!executor) {
        log(`missing executor for ${pass.id}`);
        continue;
      }
      const end = timingRecorder.begin(pass.id, pass.timingGroup);
      await executor(ctx);
      end();
      if (profilingActive) {
        gpuProfiler.recordPassAfter(bundle.renderer, pass.id, pass.timingGroup);
      }
    }
    let frameGpuMs: number | null = opts?.resolveGpuTimestamp ? null : gpuFrameMs;
    if (shouldResolveGpu) {
      try {
        if (profilingActive) {
          const resolved = await gpuProfiler.resolveFrame(bundle.renderer);
          if (resolved.available && resolved.totalGpuMs !== null) {
            timingRecorder.applyPassGpuTimings(resolved.passGpuMs);
            gpuFrameMs = resolved.totalGpuMs;
            frameGpuMs = resolved.totalGpuMs;
          } else {
            gpuFrameMs = null;
            frameGpuMs = null;
          }
        } else {
          const resolved = (await bundle.renderer.resolveTimestampsAsync('render')) ?? null;
          gpuFrameMs = resolved;
          frameGpuMs = resolved;
        }
      } catch (error) {
        gpuFrameMs = null;
        frameGpuMs = null;
        log(`timestamp query unavailable: ${(error as Error).message}`);
      }
    }
    const frameEndMs = performance.now();
    if (lastFrameEndMs > 0) {
      presentationIntervals.push(frameEndMs - lastFrameEndMs);
      while (presentationIntervals.length > 600) presentationIntervals.shift();
    }
    lastFrameEndMs = frameEndMs;
    lastTiming = timingRecorder.finish({
      frameIndex: index,
      gpuTotalMs: frameGpuMs,
      cpuFrameMs: frameEndMs - start,
    });
    // §8.3: Feed measured frame time into the closed-loop dynamic resolution controller.
    bundle.session.recordFrameTimeMs(frameGpuMs ?? (frameEndMs - start), config);
    frames.push(lastTiming);
    while (frames.length > 600) frames.shift();
  }

  /** Serialize async runtime operations (split-screen / benchmark / suite) to avoid re-entrancy. */
  function withOperationLock<T>(fn: () => Promise<T>): Promise<T> {
    const next = operationQueue.then(fn, fn);
    operationQueue = next.then(
      () => undefined,
      () => undefined,
    );
    return next;
  }

  /** Execute a single frame safely while holding the `rendering` guard. */
  async function renderFrameGuarded(
    index: number,
    opts?: { readonly resolveGpuTimestamp?: boolean },
  ): Promise<void> {
    await waitForIdleRender();
    rendering = true;
    try {
      await renderFrame(index, opts);
    } finally {
      rendering = false;
    }
  }

  async function loop(): Promise<void> {
    if (!running) return;
    if (rendering) {
      // Another guarded operation (e.g. benchmark or split compare) currently owns
      // the renderer; keep the RAF heartbeat alive instead of terminating the loop.
      raf = requestAnimationFrame(() => void loop());
      return;
    }
    rendering = true;
    try {
      if ((!paused || stepOnce) && status.phase === 'ready') {
        stepOnce = false;
        await renderFrame(frameIndex);
        frameIndex += 1;
        fpsFrames += 1;
        // Paused single-step mode must refresh the status snapshot immediately:
        // the periodic `frameIndex % 10` emit otherwise leaves status().frameIndex
        // stale for up to 9 steps and deterministic harnesses cannot pin a frame.
        if (paused) emit();
      }
      const elapsed = performance.now() - fpsStart;
      if (elapsed >= 1000) {
        fps = Math.round((fpsFrames * 1000 / elapsed) * 10) / 10;
        fpsFrames = 0;
        fpsStart = performance.now();
      }
      if (frameIndex % 10 === 0) emit();
    } catch (error) {
      device.error = (error as Error).stack ?? (error as Error).message;
      log(`frame error: ${device.error}`);
      running = false;
      emit('error');
    } finally {
      rendering = false;
      if (running) raf = requestAnimationFrame(() => void loop());
    }
  }

  async function start(): Promise<void> {
    try {
      emit('initialising');
      sceneIndex = await getJson<SceneIndex>(options.sceneIndexUrl ?? '/scenes/index.json');
      const loadedEnvIndex = await getJson<EnvironmentIndex>(
        options.environmentIndexUrl ?? '/environments/index.json',
      );
      envManager.setIndex(loadedEnvIndex);

      try {
        const probe = deviceCaps.safeParse(
          await getJson<unknown>(options.capabilityProbeUrl ?? '/reports/p1/capability-probe.json'),
        );
        if (probe.success) caps = probe.data;
        else log('capability probe failed schema validation');
      } catch {
        /* capability probe is optional */
      }

      try {
        const verification = await getJson<{
          blockers?: BlockerSummary[];
          readiness?: Record<string, string>;
        }>(options.verificationUrl ?? '/reports/p1/verification.json');
        blockers = verification.blockers ?? [];
        readiness = verification.readiness ?? {};
      } catch {
        /* verification report is optional */
      }

      bundle = createThreeBundle(options.canvasHost, config);
      await bundle.renderer.init();
      const rawBackend = bundle.renderer.backend as {
        isWebGPUBackend?: boolean;
        constructor?: { name?: string };
        adapter?: { info?: { vendor?: string; architecture?: string; device?: string } };
        device?: { adapterInfo?: { vendor?: string; architecture?: string; device?: string } };
      } | undefined;
      device.backend = rawBackend?.isWebGPUBackend
        ? 'three-webgpu / WebGPU'
        : (rawBackend?.constructor?.name ?? 'unknown');
      device.webgpu = Boolean(navigator.gpu);
      // Reuse the WebGPU adapter already acquired by `renderer.init()` instead of
      // calling `navigator.gpu.requestAdapter()` a second time.
      let adapterInfo = rawBackend?.adapter?.info ?? rawBackend?.device?.adapterInfo;
      if (!adapterInfo && navigator.gpu) {
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
        adapterInfo = adapter?.info;
      }
      device.adapter = adapterInfo
        ? [adapterInfo.vendor, adapterInfo.architecture, adapterInfo.device].filter(Boolean).join(' / ')
        : 'unknown';
      log(`renderer ${device.backend}, adapter ${device.adapter}`);

      // Register the primary Deferred Screen-Space pipeline, the heterogeneous
      // Forward PBR Baseline, AND the §9.1 Three.js Independent Baseline (Arm A).
      registry.register(createDeferredPipeline(bundle));
      registry.register(createForwardBaselinePipeline(bundle));
      registry.register(createIndependentBaselinePipeline(bundle));
      visibilityPipelineHandle = createVisibilityBufferPipeline(bundle);
      registry.register(visibilityPipelineHandle.definition);

      const initialPipelineId = registry.has(config.pipelineId)
        ? config.pipelineId
        : 'deferred_screen_space';
      activatePipeline(initialPipelineId, false);
      log(
        `graph compiled (${pipelineId}): ${compiled?.passes.length} passes, ${compiled?.timingGroups.length} timing groups`,
      );

      controls = new OrbitControls(bundle.camera, bundle.renderer.domElement);
      controls.enableDamping = true;
      controls.dampingFactor = 0.08;
      controls.screenSpacePanning = true;
      controls.enablePan = true;
      controls.enableZoom = true;
      controls.minDistance = 0.1;
      controls.maxDistance = 100000;
      controls.enabled = orbitEnabled;

      await loadScene(sceneIndex.defaultStartupSceneId);
      applyAntialiasing();

      let lastWidth = options.canvasHost.clientWidth;
      let lastHeight = options.canvasHost.clientHeight;
      resizeObserver?.disconnect();
      resizeObserver = new ResizeObserver(() => {
        const width = options.canvasHost.clientWidth;
        const height = options.canvasHost.clientHeight;
        if (width <= 0 || height <= 0 || (width === lastWidth && height === lastHeight)) return;
        lastWidth = width;
        lastHeight = height;
        bundle?.resize(width, height);
        input.setRenderSize([width, height]);
      });
      resizeObserver.observe(options.canvasHost);

      running = true;
      emit('ready');
      log('ready');
      raf = requestAnimationFrame(() => void loop());
    } catch (error) {
      device.error = (error as Error).stack ?? (error as Error).message;
      log(`initialisation failed: ${device.error}`);
      emit('error');
    }
  }

  function estimateMemoryBytes(): {
    textureBytes: number;
    geometryBytes: number;
    renderTargetBytes: number;
    totalBytes: number;
  } {
    let renderTargetBytes = 0;
    if (bundle) {
      const seenTargets = new Set<unknown>();
      const addTarget = (rt: { width?: number; height?: number; textures?: readonly unknown[]; samples?: number; depthBuffer?: boolean } | null | undefined): void => {
        if (!rt || seenTargets.has(rt)) return;
        seenTargets.add(rt);
        const tw = Math.max(0, rt.width ?? 0);
        const th = Math.max(0, rt.height ?? 0);
        const attachments = Math.max(1, rt.textures?.length ?? 1);
        const samples = Math.max(1, rt.samples ?? 1);
        // 8 B/pixel per RGBA16F attachment (+ 4 B/pixel when depthBuffer is allocated).
        renderTargetBytes += tw * th * (attachments * 8 + (rt.depthBuffer ? 4 : 0)) * samples;
      };
      addTarget(bundle.session.gbuffer);
      addTarget(bundle.session.sceneDepth);
      addTarget(bundle.session.froxelInject);
      addTarget(bundle.session.splitCompareTarget);
      for (const sig of bundle.session.pool.signals()) {
        addTarget(bundle.session.pool.current(sig));
        addTarget(bundle.session.pool.previous(sig));
      }
    } else {
      const w = options.canvasHost.clientWidth || 960;
      const h = options.canvasHost.clientHeight || 540;
      renderTargetBytes = w * h * 8;
    }
    let geometryBytes = 0;
    let textureBytes = 0;
    const seenGeos = new Set<unknown>();
    const seenTex = new Set<unknown>();
    for (const item of bundle?.platform.queues.all ?? []) {
      const geo = item.mesh.geometry;
      if (geo && !seenGeos.has(geo)) {
        seenGeos.add(geo);
        for (const attr of Object.values(geo.attributes)) {
          if (attr?.array?.byteLength) geometryBytes += attr.array.byteLength;
        }
        if (geo.index?.array?.byteLength) geometryBytes += geo.index.array.byteLength;
      }
      for (const tex of [item.desc.map, item.desc.normalMap, item.desc.metallicRoughnessMap, item.desc.emissiveMap]) {
        if (tex && !seenTex.has(tex)) {
          seenTex.add(tex);
          const img = (tex as unknown as { image?: { width?: number; height?: number } }).image;
          const tw = img?.width ?? 256;
          const th = img?.height ?? 256;
          textureBytes += tw * th * 4;
        }
      }
    }
    return {
      textureBytes,
      geometryBytes,
      renderTargetBytes,
      totalBytes: textureBytes + geometryBytes + renderTargetBytes,
    };
  }

  function inferActiveArm(): 'A' | 'B' | 'C' | 'D' {
    if (pipelineId === 'three_independent_baseline' || config.comparisonMode === 'independent') return 'A';
    if (config.comparisonMode === 'shared_infrastructure') return 'B';
    if (config.comparisonMode === 'expanded_inputs') return 'D';
    return 'C';
  }

  async function buildResult(
    arm: 'A' | 'B' | 'C' | 'D',
    runId: string,
    framesSlice: readonly FrameTiming[] = frames,
    intervalsSlice: readonly number[] = presentationIntervals,
  ): Promise<ResultRecord> {
    const mem = estimateMemoryBytes();
    return buildResultRecord({
      runId,
      config: {
        ...config,
        comparisonMode: ({
          A: 'independent',
          B: 'shared_infrastructure',
          C: 'shared_representation',
          D: 'expanded_inputs',
        } as const)[arm],
      },
      sceneJson: sceneJson ?? {},
      replayJson: replayJson ?? {},
      frames: framesSlice,
      presentationIntervalsMs: intervalsSlice,
      browser: navigator.userAgent,
      os: navigator.platform || 'unknown',
      gpu: device.adapter === 'unknown' ? null : device.adapter,
      actualBackend: device.webgpu ? 'three-webgpu' : 'webgl2-fallback',
      enabledFeatures: compiled?.passes.map((pass) => pass.id) ?? [],
      limits: {},
      sizes: (() => {
        const tiers = bundle?.session.getResolutionStats(config);
        const fallbackW = options.canvasHost.clientWidth || 960;
        const fallbackH = options.canvasHost.clientHeight || 540;
        const internal: [number, number] = tiers
          ? [tiers.renderSize[0], tiers.renderSize[1]]
          : [fallbackW, fallbackH];
        const signal: [number, number] = tiers
          ? [tiers.signalSize[0], tiers.signalSize[1]]
          : [Math.ceil(fallbackW / 4), Math.ceil(fallbackH / 4)];
        const display: [number, number] = tiers
          ? [tiers.displaySize[0], tiers.displaySize[1]]
          : [fallbackW, fallbackH];
        return { internal, signal, display };
      })(),
      memoryEstimates: mem,
      historyStart: config.benchmark.historyStart,
      notes: `arm ${arm}; pipeline=${pipelineId} (${compiled?.passes.length ?? 0} active passes); AA=${antialiasing.mode}; per-pass GPU attribution unavailable on three r187 public API`,
    });
  }

  /** Wait until any in-flight rAF render finishes so pipeline/config swaps never race. */
  async function waitForIdleRender(): Promise<void> {
    while (rendering) {
      await new Promise((resolve) => setTimeout(resolve, 4));
    }
  }

  /**
   * §9.2 Render the right-side Split-Screen comparison arm into
   * `session.splitCompareTarget` with identical camera & frameIndex, then
   * restore the left-side pipeline & config seamlessly.
   */
  async function refreshSplitCompareInternal(): Promise<void> {
    if (!bundle || !splitEnabled) return;
    const wasPaused = paused;
    paused = true;
    await waitForIdleRender();
    const savedPipelineId = pipelineId;
    const savedConfig = config;
    const savedFrameIndex = frameIndex;
    const savedDebugSignal = debugSignal;
    try {
      bundle.session.splitState.enabled.value = 0;
      debugSignal = null;
      let targetPipelineId = savedPipelineId;
      let targetConfig = savedConfig;
      if (splitRightMode === 'pipeline') {
        if (registry.has(splitRightPipelineId)) {
          targetPipelineId = splitRightPipelineId;
        }
      } else if (splitRightMode === 'ablation_no_gi') {
        targetConfig = parseConfig({
          ...savedConfig,
          transport: { ...savedConfig.transport, backend: 'none' },
        });
      } else if (splitRightMode === 'ablation_no_fog') {
        targetConfig = parseConfig({
          ...savedConfig,
          fog: { ...savedConfig.fog, mode: 'off' },
        });
      } else if (splitRightMode === 'ablation_no_ssr') {
        targetConfig = parseConfig({
          ...savedConfig,
          reflection: { ...savedConfig.reflection, enabled: false },
        });
      } else if (splitRightMode === 'ablation_deterministic_ssr') {
        targetConfig = parseConfig({
          ...savedConfig,
          reflection: {
            ...savedConfig.reflection,
            enabled: true,
            tracingMode: 'deterministic',
          },
        });
      }

      if (targetPipelineId !== pipelineId || targetConfig !== config) {
        config = targetConfig;
        activatePipeline(targetPipelineId, true);
        applyAntialiasing();
      }
      // Render 2 warm frames on the right arm so temporal/filter outputs settle
      // at the exact same camera, then copy linear FinalHDR into splitCompareTarget.
      await renderFrameGuarded(savedFrameIndex);
      await renderFrameGuarded(savedFrameIndex + 1);
      bundle.session.snapshotFinalToSplitCompare();
    } finally {
      config = savedConfig;
      debugSignal = savedDebugSignal;
      if (pipelineId !== savedPipelineId) {
        activatePipeline(savedPipelineId, true);
        applyAntialiasing();
      } else {
        activatePipeline(savedPipelineId, false);
      }
      bundle.session.splitState.splitPos.value = splitPosition;
      bundle.session.splitState.enabled.value = splitEnabled ? 1 : 0;
      // Re-render left side so the canvas immediately shows the composite wipe.
      await renderFrameGuarded(savedFrameIndex);
      frameIndex = savedFrameIndex + 1;
      paused = wasPaused;
      emit();
    }
  }

  /** Apply an Arm A/B/C/D profile (pipeline + comparisonMode + configPatch). */
  async function applyArmProfile(arm: BenchmarkArmId, baseConfig: RendererConfig): Promise<void> {
    const profile = ARM_PROFILES[arm];
    const patched = profile.applyToConfig(baseConfig);
    const targetPipeline = registry.has(patched.pipelineId)
      ? patched.pipelineId
      : 'deferred_screen_space';
    const switchedPipeline = targetPipeline !== pipelineId;
    const prevInputMode = config.inputMode;
    config = parseConfig({ ...patched, pipelineId: targetPipeline });
    gpuFrameMs = null;
    activatePipeline(targetPipeline, switchedPipeline);
    applyAntialiasing();
    if (config.inputMode !== prevInputMode) {
      await refreshEnvironment(true);
    }
  }

  /** M1 §1.8: rig presets carry lighting config overrides; remember the
   * previous values so switching back to the scene default is lossless. */
  let rigConfigBackup: Record<string, unknown> | null = null;

  function applyRigConfig(overrides: Readonly<Record<string, unknown>> | null): void {
    if (!overrides) return;
    const current = config.lighting as unknown as Record<string, unknown>;
    const keys = Object.keys(overrides).filter((key) => key in current);
    if (keys.length === 0) return;
    // Accumulate every field a preset has EVER touched. Recording only the
    // first preset's key set leaked later overrides (e.g. switching
    // cluster_stress_16 -> shadow_pcss_csm -> scene_default left
    // localShadowBudget / pcssBlockerSamples stuck at the preset values).
    if (!rigConfigBackup) rigConfigBackup = {};
    for (const key of keys) {
      if (!(key in rigConfigBackup)) rigConfigBackup[key] = current[key];
    }
    const next = { ...current };
    for (const [key, value] of Object.entries(overrides)) {
      if (key in current) next[key] = value;
    }
    api.setConfig({ ...config, lighting: next as unknown as RendererConfig['lighting'] });
  }

  function restoreRigConfig(): void {
    const backup = rigConfigBackup;
    rigConfigBackup = null;
    if (!backup) return;
    const next = {
      ...(config.lighting as unknown as Record<string, unknown>),
      ...backup,
    };
    api.setConfig({ ...config, lighting: next as unknown as RendererConfig['lighting'] });
  }

  const api: RuntimeApi = {
    start,
    setConfig(next) {
      const parsed = parseConfig(next);
      const envIndex = envManager.getIndex();
      const binding = envManager.resolveBinding(parsed.inputMode, sceneId);
      const issues: CapabilityIssue[] = [
        ...validateCapabilities(parsed, effectiveCaps()),
        ...validateFeatureSupport(parsed, options.featureMatrix),
        ...validateImplementedValues(parsed),
        ...strictScreenConfigIssues(parsed),
        ...(envIndex && binding ? validateEnvironment(parsed, envIndex, binding) : []),
      ];
      const seen = new Set<string>();
      const unique = issues.filter((issue) => {
        const key = `${issue.code}|${issue.message}`;
        if (seen.has(key)) return false;
        seen.add(key);
        return true;
      });
      const fatal = unique.filter(
        (issue) => issue.severity === 'error' && !issue.code.startsWith('ENV_'),
      );
      if (fatal.length > 0) {
        throw new Error(`CONFIG_REJECTED: ${fatal.map((i) => `${i.code}: ${i.message}`).join('; ')}`);
      }
      for (const advisory of unique.filter((i) => i.severity === 'error')) {
        log(`config advisory ${advisory.code}: ${advisory.message}`);
      }

      const nextPipelineId = parsed.pipelineId;
      config = parsed;
      if (bundle && nextPipelineId !== pipelineId && registry.has(nextPipelineId)) {
        activatePipeline(nextPipelineId, true);
      }
      void refreshEnvironment().catch((error) => log(`env refresh failed: ${(error as Error).message}`));
      applyConfigUniforms();
      compile();
      log(`config applied (${fnv1a32(stableStringify(config))})`);
    },
    getConfig: () => config,
    applyScientificNeutralPost(neutralOptions) {
      bundle?.setExternalCubeLut(null);
      api.setConfig(applyScientificNeutralPost(config, neutralOptions));
      log('scientific neutral post applied (artistic/optical post & external LUT disabled, outputTransformCount=1)');
    },
    setScene: async (id) => {
      await loadScene(id);
    },
    setInputMode(mode) {
      inputMode = mode;
      if (mode === 'live') {
        input.useLive();
        syncControls(input.getLiveCamera());
      } else if (mode === 'scripted') {
        const current = input.getLiveCamera();
        input.useScripted([
          current,
          { ...current, position: [current.position[0] + 1, current.position[1], current.position[2]] },
        ]);
        if (controls) controls.enabled = false;
      } else if (replayJson) {
        input.useReplay(replayJson as Replay);
        if (controls) controls.enabled = false;
      }
      bundle?.resetHistory();
      log(`input mode: ${mode}`);
      emit();
    },
    setPipeline(id) {
      if (!registry.has(id)) throw new Error(`unknown pipeline ${id}`);
      if (id === pipelineId) {
        log(`setPipeline(${id}): already active — no-op`);
        emit();
        return;
      }
      activatePipeline(id, true);
      applyAntialiasing();
      log(`pipeline switched -> ${id} (${compiled?.passes.length} active passes)`);
      emit();
    },
    setDebugSignal(signal) {
      debugSignal = signal;
      emit();
    },
    setEnvironmentPreset,
    setPaused(next) {
      paused = next;
      emit();
    },
    stepFrame() {
      stepOnce = true;
    },
    setCamera(sample: CameraSample, options?: { readonly preserveHistory?: boolean }) {
      input.setLiveCamera(sample);
      syncControls(sample);
      if (!options?.preserveHistory) {
        bundle?.resetHistory();
      }
      log(`camera pinned -> [${sample.position.join(',')}] looking at [${sample.target.join(',')}] fov=${sample.fovDegrees}`);
      emit();
    },
    setAntialiasing(mode) {
      antialiasing = aaState(mode);
      applyAntialiasing();
    },
    resetCamera() {
      input.setLiveCamera(cloneCamera(defaultCamera));
      syncControls(defaultCamera);
      bundle?.resetHistory();
      log('camera reset to scene default');
      emit();
    },
    setOrbitEnabled(enabled) {
      orbitEnabled = enabled;
      if (controls) controls.enabled = enabled && input.currentMode === 'live';
      log(`orbit controls ${enabled ? 'enabled' : 'disabled'}`);
      emit();
    },
    setDeterministicCapture(enabled, opts) {
      const seedFrame = opts?.seedFrame ?? frameIndex;
      input.setDeterministicCapture(enabled, seedFrame);
      if (bundle) {
        bundle.session.deterministicCapture = enabled;
        // Flush pre-capture jittered temporal/GI/specular histories when entering
        // deterministic capture so the frozen unjittered frame reaches an exact
        // 0.000000 fixed point cleanly.
        if (enabled) {
          bundle.resetHistory();
        }
      }
      log(`deterministicCapture=${enabled} (seedFrame=${seedFrame})`);
      emit();
    },
    async setSplitScreen(patch) {
      const needRefresh =
        (patch.enabled !== undefined && patch.enabled !== splitEnabled)
        || (patch.rightPipelineId !== undefined && patch.rightPipelineId !== splitRightPipelineId)
        || (patch.rightMode !== undefined && patch.rightMode !== splitRightMode);
      if (patch.enabled !== undefined) splitEnabled = patch.enabled;
      if (patch.splitPosition !== undefined) {
        splitPosition = Math.min(0.95, Math.max(0.05, patch.splitPosition));
      }
      if (patch.rightPipelineId !== undefined && registry.has(patch.rightPipelineId)) {
        splitRightPipelineId = patch.rightPipelineId;
      }
      if (patch.rightMode !== undefined) {
        splitRightMode = patch.rightMode;
      }
      if (bundle) {
        bundle.session.splitState.splitPos.value = splitPosition;
        bundle.session.splitState.enabled.value = splitEnabled ? 1 : 0;
      }
      if (splitEnabled && needRefresh) {
        await withOperationLock(() => refreshSplitCompareInternal());
      } else {
        if (paused && bundle) {
          await renderFrameGuarded(frameIndex);
        }
        emit();
      }
    },
    async refreshSplitCompare() {
      await withOperationLock(() => refreshSplitCompareInternal());
    },
    runBenchmark(arm, count) {
      return withOperationLock(async () => {
        const wasPaused = paused;
        paused = true;
        await waitForIdleRender();
        const savedSplit = splitEnabled;
        if (bundle && savedSplit) bundle.session.splitState.enabled.value = 0;

        const measuredFrames: FrameTiming[] = [];
        const measuredIntervals: number[] = [];
        try {
          if (count !== undefined) {
            gpuFrameMs = null;
            let prevEnd = performance.now();
            for (let i = 0; i < count; i += 1) {
              await renderFrameGuarded(frameIndex, { resolveGpuTimestamp: true });
              const now = performance.now();
              if (i > 0) measuredIntervals.push(now - prevEnd);
              prevEnd = now;
              if (lastTiming) measuredFrames.push(lastTiming);
              frameIndex += 1;
            }
            const record = await buildResult(arm, `p3-${arm}-${Date.now()}`, measuredFrames, measuredIntervals);
            log(`benchmark ${arm}: ${count} frames, ${measuredFrames.length} samples`);
            return record;
          }

          // Full Doc §13.3 single-arm benchmark driven by config.benchmark.*
          benchmarkRunning = true;
          const bm = config.benchmark;
          const baseConfig = config;
          const savedPipelineId = pipelineId;
          try {
            await applyArmProfile(arm, baseConfig);
            const warmup = Math.max(0, bm.warmupFrames);
            const preRoll = Math.max(0, bm.historyPreRollFrames);
            const measureStart = Math.max(0, bm.measureStartFrame);
            const capture = Math.max(1, bm.captureFrames);

            benchmarkProgress = `Arm ${arm}: warmup (${warmup}f)`;
            emit();
            for (let i = 0; i < warmup; i += 1) {
              await renderFrameGuarded(i);
              await new Promise<void>((r) => requestAnimationFrame(() => r()));
            }

            benchmarkProgress = `Arm ${arm}: pre-roll (${preRoll}f, ${bm.historyStart})`;
            emit();
            const preRollBase = Math.max(0, measureStart - preRoll);
            for (let i = 0; i < preRoll; i += 1) {
              await renderFrameGuarded(preRollBase + i);
              await new Promise<void>((r) => requestAnimationFrame(() => r()));
            }

            if (bm.historyStart === 'cold' && bundle) {
              bundle.session.resetImageHistoryOnly();
            }

            gpuFrameMs = null;
            benchmarkProgress = `Arm ${arm}: measuring (${capture}f @ f${measureStart})`;
            emit();
            let prevEnd = performance.now();
            for (let i = 0; i < capture; i += 1) {
              await renderFrameGuarded(measureStart + i, { resolveGpuTimestamp: true });
              await new Promise<void>((r) => requestAnimationFrame(() => r()));
              const now = performance.now();
              if (i > 0) measuredIntervals.push(now - prevEnd);
              prevEnd = now;
              if (lastTiming) measuredFrames.push(lastTiming);
            }
            frameIndex = measureStart + capture;
            const record = await buildResult(arm, `p3-${arm}-${Date.now()}`, measuredFrames, measuredIntervals);
            log(
              `benchmark ${arm} (${bm.historyStart}): warmup=${warmup} preRoll=${preRoll} capture=${capture} gpuP50=${record.gpuMs.p50?.toFixed(2) ?? 'n/a'}ms`,
            );
            return record;
          } finally {
            const restoreEnv = config.inputMode !== baseConfig.inputMode;
            config = baseConfig;
            gpuFrameMs = null;
            activatePipeline(savedPipelineId, true);
            applyAntialiasing();
            if (restoreEnv) await refreshEnvironment(true);
            benchmarkRunning = false;
            benchmarkProgress = null;
          }
        } finally {
          if (bundle && savedSplit) bundle.session.splitState.enabled.value = 1;
          paused = wasPaused;
          emit();
        }
      });
    },
    runBenchmarkSuite(opts) {
      return withOperationLock(async () => {
        const wasPaused = paused;
        paused = true;
        await waitForIdleRender();
        const savedSplit = splitEnabled;
        const savedPipelineId = pipelineId;
        const savedConfig = config;
        const savedFrameIndex = frameIndex;
        if (bundle && savedSplit) bundle.session.splitState.enabled.value = 0;

        const bm = config.benchmark;
        const arms = opts?.arms ?? (['A', 'C'] as const);
        const warmupFrames = Math.max(0, opts?.warmupFrames ?? bm.warmupFrames);
        const historyPreRollFrames = Math.max(0, opts?.historyPreRollFrames ?? bm.historyPreRollFrames);
        const measureStartFrame = Math.max(0, opts?.measureStartFrame ?? bm.measureStartFrame);
        const captureFrames = Math.max(1, opts?.captureFrames ?? bm.captureFrames);
        const repeats = Math.max(1, opts?.repeats ?? bm.repeats);
        const ordering = opts?.ordering ?? bm.ordering;
        const historyStart = opts?.historyStart ?? bm.historyStart;

        const schedule = buildBenchmarkSchedule(arms, repeats, ordering, bm.seed);

        benchmarkRunning = true;
        const runs: Array<{
          stepIndex: number;
          repeatIndex: number;
          arm: BenchmarkArmId;
          record: ResultRecord;
          rawCpuMs: number[];
          rawGpuMs: number[];
          rawPresentationMs: number[];
        }> = [];
        try {
          for (let idx = 0; idx < schedule.length; idx += 1) {
            const entry = schedule[idx]!;
            const profile = ARM_PROFILES[entry.arm];
            benchmarkProgress = `[${idx + 1}/${schedule.length}] Arm ${entry.arm} (${profile.pipelineId}) r${entry.repeatIndex + 1}`;
            emit();

            await applyArmProfile(entry.arm, savedConfig);
            // Isolate consecutive arms in ABBA / randomized schedules so prior-arm
            // history (e.g. Arm D probes -> Arm C strict_screen) never contaminates
            // warm pre-roll even when both arms share `deferred_screen_space`.
            bundle?.resetHistory();
            for (let i = 0; i < warmupFrames; i += 1) {
              await renderFrameGuarded(i);
              await new Promise<void>((r) => requestAnimationFrame(() => r()));
            }

            const preRollBase = Math.max(0, measureStartFrame - historyPreRollFrames);
            for (let i = 0; i < historyPreRollFrames; i += 1) {
              await renderFrameGuarded(preRollBase + i);
              await new Promise<void>((r) => requestAnimationFrame(() => r()));
            }

            if (historyStart === 'cold' && bundle) {
              bundle.session.resetImageHistoryOnly();
            }

            // Flush cached GPU timestamp before measurement so zero warmup/prior-arm
            // values can ever leak into this arm's percentiles.
            gpuFrameMs = null;
            const runFrames: FrameTiming[] = [];
            const runIntervals: number[] = [];
            let prevEnd = performance.now();
            for (let i = 0; i < captureFrames; i += 1) {
              await renderFrameGuarded(measureStartFrame + i, { resolveGpuTimestamp: true });
              await new Promise<void>((r) => requestAnimationFrame(() => r()));
              const now = performance.now();
              if (i > 0) runIntervals.push(now - prevEnd);
              prevEnd = now;
              if (lastTiming) runFrames.push(lastTiming);
            }

            const record = await buildResult(
              entry.arm,
              `suite-${entry.arm}-r${entry.repeatIndex}-${Date.now()}`,
              runFrames,
              runIntervals,
            );
            runs.push({
              stepIndex: entry.stepIndex,
              repeatIndex: entry.repeatIndex,
              arm: entry.arm,
              record,
              rawCpuMs: runFrames.map((f) => f.cpuFrameMs),
              rawGpuMs: runFrames.map((f) => f.gpuTotalMs).filter((v): v is number => v !== null),
              rawPresentationMs: runIntervals,
            });
          }

          const suite = summarizeBenchmarkSuite({
            suiteId: `suite-${sceneId}-${Date.now()}`,
            ordering,
            seed: bm.seed,
            repeats,
            historyStart,
            warmupFrames,
            historyPreRollFrames,
            measureStartFrame,
            captureFrames,
            schedule,
            runs,
          });
          lastBenchmarkSuite = suite;
          log(
            `benchmark suite done (${ordering}, ${historyStart}, ${runs.length} runs, C vs A GPU P95=${suite.armCvsArmA.gpuP95DeltaPct?.toFixed(1) ?? 'n/a'}%)`,
          );
          return suite;
        } finally {
          const restoreEnv = config.inputMode !== savedConfig.inputMode;
          config = savedConfig;
          gpuFrameMs = null;
          activatePipeline(savedPipelineId, true);
          applyAntialiasing();
          if (restoreEnv) await refreshEnvironment(true);
          frameIndex = savedFrameIndex;
          if (bundle && savedSplit) bundle.session.splitState.enabled.value = 1;
          benchmarkRunning = false;
          benchmarkProgress = null;
          paused = wasPaused;
          emit();
        }
      });
    },
    async exportResult() {
      const arm = inferActiveArm();
      const record = await buildResult(arm, `p3-export-${arm}-${Date.now()}`);
      downloadText('run.json', JSON.stringify(record, null, 2));
      downloadText('config.json', JSON.stringify(config, null, 2));
      downloadText('frames.csv', framesCsv(frames), 'text/csv');
      downloadText('pass_stats.csv', passStatsCsv(frames), 'text/csv');
      log(`result package exported (arm ${arm})`);
    },
    async captureImage() {
      if (!bundle) return '';
      return bundle.renderer.domElement.toDataURL('image/png');
    },
    async captureLinearHDR(signal = 'FinalHDR') {
      if (!bundle) throw new Error('runtime not started');
      await waitForIdleRender();
      rendering = true;
      try {
        const hdr = await bundle.readSignalFloat32(signal);
        return {
          width: hdr.width,
          height: hdr.height,
          floats: Array.from(hdr.data),
        };
      } finally {
        rendering = false;
      }
    },
    async readSignalStats(signal) {
      if (!bundle) throw new Error('runtime not started');
      await waitForIdleRender();
      rendering = true;
      try {
        return await bundle.readSignalStats(signal);
      } finally {
        rendering = false;
      }
    },
    readMaterialsStats() {
      if (!bundle) throw new Error('runtime not started');
      return bundle.readMaterialsStats();
    },
    setDecals(decals) {
      if (!bundle) throw new Error('runtime not started');
      bundle.session.decals.setDecals(decals === null ? sceneDefaultDecals : decals);
      emit();
    },
    async readSharedVisibilityStats() {
      if (!bundle) throw new Error('runtime not started');
      return bundle.readSharedVisibilityStats();
    },
    async readAvboitStats() {
      if (!bundle) throw new Error('runtime not started');
      return bundle.readAvboitStats();
    },
    async readFroxelStats() {
      if (!bundle) throw new Error('runtime not started');
      return bundle.readFroxelStats();
    },
    setLocalFogVolumes(volumes) {
      if (!bundle) throw new Error('runtime not started');
      bundle.session.froxelVolume.setLocalVolumes(volumes);
      emit();
    },
    setGlobalFogMedium(overrides) {
      if (!bundle) throw new Error('runtime not started');
      bundle.session.froxelVolume.setGlobalMedium(overrides);
      emit();
    },
    setFogAutoReset(enabled) {
      if (!bundle) throw new Error('runtime not started');
      bundle.session.froxelVolume.setAutoResetEnabled(enabled);
    },
    setTransparentMeshOrder(mode) {
      if (!bundle) throw new Error('runtime not started');
      const meshes: Array<{ mesh: import('three/webgpu').Mesh; z: number }> = [];
      bundle.platform.camera.updateMatrixWorld();
      const invCam = bundle.platform.camera.matrixWorldInverse;
      bundle.platform.scene.traverse((obj) => {
        const m = obj as import('three/webgpu').Mesh;
        if (!m.isMesh || !m.layers.isEnabled(1)) return;
        const p = m.position.clone().applyMatrix4(invCam);
        meshes.push({ mesh: m, z: -p.z });
      });
      meshes.sort((a, b) => (mode === 'front_to_back' ? a.z - b.z : b.z - a.z));
      meshes.forEach((entry, idx) => {
        entry.mesh.renderOrder = idx + 1;
        const parent = entry.mesh.parent;
        if (parent) {
          parent.remove(entry.mesh);
          parent.add(entry.mesh);
        }
      });
      return meshes.length;
    },
    setMeshVisibility(name, visible) {
      if (!bundle) throw new Error('runtime not started');
      let found = false;
      bundle.platform.scene.traverse((obj) => {
        if (obj.name === name || obj.userData?.['t09Role'] === name) {
          obj.visible = visible;
          found = true;
        }
      });
      return found;
    },
    readUniform(name: string) {
      if (!bundle) return null;
      const uniform = bundle.uniforms[name] as { value?: unknown } | undefined;
      if (!uniform || typeof uniform.value !== 'number') return null;
      return uniform.value;
    },
    setSunIntensity(
      value: number | null,
      sunOptions?: { readonly muteEmissive?: boolean; readonly preserveHistory?: boolean },
    ) {
      sunIntensityOverride = value === null ? null : Math.max(0, value);
      if (bundle) {
        const emissiveScale = value === null ? 1 : (sunOptions?.muteEmissive ? 0 : 1);
        for (const item of bundle.session.platform.queues.all) {
          const adaptedMain = item.adapted.main as unknown as {
            userData?: Record<string, unknown>;
          } | undefined;
          const node = adaptedMain?.userData?.['enjinEmissiveScale'] as
            { value: number } | undefined;
          if (node) node.value = emissiveScale;
        }
        if (sunOptions?.preserveHistory) {
          bundle.session.suppressNextLightingReset = true;
        } else {
          bundle.session.suppressNextLightingReset = false;
          bundle.session.invalidateLightingHistory();
        }
      }
      log(`chapter2 sun intensity ${sunIntensityOverride === null ? 'restored' : `-> ${sunIntensityOverride}`}`);
    },
    setLights(lights: readonly ReplayFrameLight[] | null) {
      if (!bundle) throw new Error('runtime not started');
      bundle.session.lights.setOverrideLights(lights ? [...lights] : null);
      log(`dynamic lights ${lights === null ? 'cleared' : `injected (${lights.length})`}`);
      emit();
    },
    setSceneLights(lights: readonly LightSpec[] | null) {
      if (!bundle) throw new Error('runtime not started');
      if (lights) sceneLightRig = [...lights];
      bundle.session.lights.setSceneLights(lights ? [...lights] : sceneLightRig);
      log(`scene light rig ${lights === null ? `restored (${sceneLightRig.length})` : `set (${lights.length})`}`);
      emit();
    },
    setEmissiveProxyCoupled(enabled: boolean) {
      if (!bundle) return 0;
      let touched = 0;
      for (const item of bundle.session.platform.queues.all) {
        const mat = item.mesh.material as unknown as {
          userData?: Record<string, unknown>;
        } | undefined;
        const node = mat?.userData?.['enjinProxyCoupled'] as
          { value: number } | undefined;
        const defaultValue = mat?.userData?.['enjinProxyCoupledDefault'];
        if (!node || typeof defaultValue !== 'number' || defaultValue <= 0) continue;
        // Only meshes that were actually authored as proxy-coupled participate
        // in the A/B; ordinary emissive meshes must keep injecting into P06.
        node.value = enabled ? defaultValue : 0;
        touched += 1;
      }
      return touched;
    },
    async readLightBuffer() {
      if (!bundle) throw new Error('runtime not started');
      const db = bundle.session.lights;
      const raw = await asComputeRenderer(bundle.renderer).getArrayBufferAsync(db.attribute);
      const all = new Float32Array(raw);
      return {
        count: db.count,
        revision: db.currentRevision,
        floats: Array.from(all.slice(0, db.count * LIGHT_STRIDE * 4)),
      };
    },
    async readClusterCounts() {
      if (!bundle) throw new Error('runtime not started');
      const { opaque, air } = await bundle.session.clusters.readCounts();
      const o = Array.from(opaque);
      const a = Array.from(air);
      let opaqueNonZero = 0;
      let airNonZero = 0;
      let maxOpaque = 0;
      let maxAir = 0;
      for (let i = 0; i < o.length; i += 1) {
        const ov = o[i] ?? 0;
        const av = a[i] ?? 0;
        if (ov > 0) opaqueNonZero += 1;
        if (av > 0) airNonZero += 1;
        maxOpaque = Math.max(maxOpaque, ov);
        maxAir = Math.max(maxAir, av);
      }
      return { opaque: o, air: a, opaqueNonZero, airNonZero, maxOpaque, maxAir };
    },
    async readShadowAtlas() {
      if (!bundle) throw new Error('runtime not started');
      const atlas = bundle.session.shadowAtlas;
      const gpu = asComputeRenderer(bundle.renderer);
      const [packedSlots, localDepth, csmDepth] = await Promise.all([
        gpu.getArrayBufferAsync(atlas.slotDataAttr).then((b) => new Float32Array(b)),
        readRenderTargetStats(bundle.renderer, atlas.localTarget, 'LocalShadowAtlas'),
        bundle.readSignalStats('ShadowDepth'),
      ]);
      const matrices: number[] = [];
      const rects: number[] = [];
      const params: number[] = [];
      const shapes: number[] = [];
      for (let s = 0; s < MAX_SHADOW_SLOTS; s += 1) {
        const base = s * SHADOW_SLOT_STRIDE_VEC4 * 4;
        for (let k = 0; k < 16; k += 1) matrices.push(packedSlots[base + k] ?? 0);
        for (let k = 0; k < 4; k += 1) rects.push(packedSlots[base + 16 + k] ?? 0);
        for (let k = 0; k < 4; k += 1) params.push(packedSlots[base + 20 + k] ?? 0);
        for (let k = 0; k < 4; k += 1) shapes.push(packedSlots[base + 24 + k] ?? 0);
      }
      return {
        matrices,
        rects,
        params,
        shapes,
        jobCount: atlas.jobCount,
        activeLocalLights: atlas.activeLocalLights,
        refreshedLocalLights: atlas.refreshedLocalLights,
        localDepth: { mean: localDepth.mean, min: localDepth.min },
        csmDepth: { mean: csmDepth.mean, min: csmDepth.min },
        uniforms: {
          angularRadius: atlas.uniforms.angularRadius.value,
          depthOrigin: atlas.uniforms.depthOrigin.value,
          blockerSamples: atlas.uniforms.blockerSamples.value,
          filterSamples: atlas.uniforms.filterSamples.value,
          pcssOn: atlas.uniforms.pcssOn.value,
          areaPcssOn: atlas.uniforms.areaPcssOn.value,
          areaAnisoOverride: [
            atlas.uniforms.areaAnisoOverride.value.x,
            atlas.uniforms.areaAnisoOverride.value.y,
          ],
          areaAnisoOverrideOn: atlas.uniforms.areaAnisoOverrideOn.value,
          cascadeCount: atlas.uniforms.cascadeCount.value,
        },
      };
    },
    setShadowDiagnostics(diag) {
      if (!bundle) throw new Error('runtime not started');
      bundle.session.shadowAtlas.setDiagnostics({
        ...(diag.depthOrigin === undefined ? {} : { depthOrigin: diag.depthOrigin }),
        ...(diag.blockerSamples === undefined ? {} : { blockerSamples: Math.round(diag.blockerSamples) }),
        ...(diag.filterSamples === undefined ? {} : { filterSamples: Math.round(diag.filterSamples) }),
        ...(diag.angularRadius === undefined ? {} : { angularRadius: diag.angularRadius }),
        ...(diag.areaAniso === undefined ? {} : { areaAniso: diag.areaAniso }),
      });
      log(`shadow diagnostics ${JSON.stringify(diag)}`);
      emit();
    },
    setIesProfiles(profiles, mode = 'masked') {
      if (!bundle) throw new Error('runtime not started');
      bundle.session.setIesProfiles(profiles ? [...profiles] : null, mode);
      log(`IES LM-63 profiles ${profiles === null ? 'reset' : `loaded (${profiles.length})`} mode=${mode}`);
      emit();
    },
    async setLightRigPreset(name) {
      if (!bundle) throw new Error('runtime not started');
      const resolved = await resolveLightRig(name, sceneId);
      if (name !== null) {
        applyRigConfig(resolved.config);
      } else {
        restoreRigConfig();
      }
      sceneLightRig = resolved.lights;
      activeLightRig = name;
      bundle.session.lights.setSceneLights(sceneLightRig);
      log(`light rig ${name ?? 'scene_default'}: ${resolved.label}, ${resolved.lights.length} lights`);
      emit();
    },
    setDynamicScreenFrame(tile, frame, frameOptions) {
      if (!bundle) throw new Error('runtime not started');
      bundle.session.areaLightPrefilter.setFrame(tile, frame, frameOptions);
      bundle.session.reflectionProbes.markDirty();
      log(`dynamic screen tile ${tile}: raw frame -> revision ${bundle.session.areaLightPrefilter.currentRevision}`);
      emit();
    },
    setDynamicScreenSolid(tile, rgb: ScreenRgb) {
      if (!bundle) throw new Error('runtime not started');
      bundle.session.areaLightPrefilter.setSolid(tile, rgb);
      bundle.session.reflectionProbes.markDirty();
      emit();
    },
    setDynamicScreenSplit(tile, left: ScreenRgb, right: ScreenRgb) {
      if (!bundle) throw new Error('runtime not started');
      bundle.session.areaLightPrefilter.setSplit(tile, left, right);
      bundle.session.reflectionProbes.markDirty();
      emit();
    },
    bindDynamicScreenSource(tile, source, auto = false, sourceOptions) {
      if (!bundle) throw new Error('runtime not started');
      bundle.session.areaLightPrefilter.bindSource(tile, source, auto, sourceOptions);
      emit();
    },
    bindDynamicScreenRenderTarget(tile, source, gpuOptions) {
      if (!bundle) throw new Error('runtime not started');
      bundle.session.areaLightPrefilter.bindRenderTarget(tile, source, gpuOptions);
      log(`dynamic screen tile ${tile}: GPU RenderTarget/Texture bound -> revision ${bundle.session.areaLightPrefilter.currentRevision}`);
      emit();
    },
    async readAreaLightPrefilter(): Promise<AreaLightPrefilterStats> {
      if (!bundle) throw new Error('runtime not started');
      const prefilter = bundle.session.areaLightPrefilter;
      const state = prefilter.state();
      const atlas = await prefilter.readStats();
      return {
        revision: state.revision,
        dispatchCount: state.dispatchCount,
        dirty: state.dirty,
        enabled: prefilter.prefilterEnabled,
        means: state.means,
        gpuBound: state.gpuBound,
        atlas,
      };
    },
    async readHiZPyramid() {
      if (!bundle) throw new Error('runtime not started');
      return bundle.session.hizPyramid.readStats(bundle.renderer);
    },
    setReflectionProbes(probes: readonly ReflectionProbeSpec[] | null) {
      if (!bundle) throw new Error('runtime not started');
      bundle.session.reflectionProbes.setProbes(probes);
      log(`reflection probes ${probes === null ? 'restored to scene defaults' : `set (${probes.length})`}`);
      emit();
    },
    async readReflectionProbes() {
      if (!bundle) throw new Error('runtime not started');
      return bundle.session.reflectionProbes.readStats();
    },
    readDynamicMotionStats() {
      if (!bundle) throw new Error('runtime not started');
      return bundle.readDynamicMotionStats();
    },
    async readGpuCullingStats() {
      if (!bundle) throw new Error('runtime not started');
      return bundle.readGpuCullingStats();
    },
    async readChapter8Stats() {
      if (!bundle) throw new Error('runtime not started');
      return bundle.readChapter8Stats();
    },
    setDynamicScaleOverride(scale: number | null) {
      if (!bundle) throw new Error('runtime not started');
      const changed = bundle.setDynamicScaleOverride(scale);
      if (changed) emit();
      return changed;
    },
    setChapter10Shading(opts) {
      if (!bundle) throw new Error('runtime not started');
      const u = bundle.session.allUniforms;
      if (opts.specularOcclusion !== undefined && u.specularOcclusionOn) {
        u.specularOcclusionOn.value = opts.specularOcclusion ? 1 : 0;
      }
      if (opts.multiBounceAo !== undefined && u.multiBounceAoOn) {
        u.multiBounceAoOn.value = opts.multiBounceAo ? 1 : 0;
      }
      emit();
    },
    getGpuCapabilities() {
      if (!bundle) {
        return {
          backendName: 'uninitialized',
          hasTimestampQuery: false,
          hasShaderF16: false,
          hasSubgroups: false,
          maxColorAttachmentBytesPerSample: 32,
          maxStorageBufferBindingSize: 134_217_728,
        };
      }
      return bundle.platform.queryCapabilities();
    },
    setVrrtEnabled(enabled: boolean) {
      if (!bundle) throw new Error('runtime not started');
      bundle.setVrrtEnabled(enabled);
      log(`VRRT ${enabled ? 'enabled' : 'disabled'}`);
      emit();
    },
    async readVrrtStats() {
      if (!bundle) throw new Error('runtime not started');
      return bundle.readVrrtStats();
    },
    readBendSssStats() {
      if (!bundle) throw new Error('runtime not started');
      return bundle.readBendSssStats();
    },
    async readRestirStats() {
      if (!bundle) throw new Error('runtime not started');
      return bundle.readRestirStats();
    },
    readCausticsStats() {
      if (!bundle) throw new Error('runtime not started');
      return bundle.readCausticsStats();
    },
    setCausticsWaveScaleOverride(scale: number | null) {
      if (!bundle) throw new Error('runtime not started');
      bundle.setCausticsWaveScaleOverride(scale);
    },
    async readAtmosphereStats() {
      if (!bundle) throw new Error('runtime not started');
      await waitForIdleRender();
      return bundle.readAtmosphereStats();
    },
    readWeatherStats() {
      if (!bundle) throw new Error('runtime not started');
      return bundle.readWeatherStats();
    },
    applyRainyNightPreset() {
      api.setConfig({
        ...config,
        inputMode: 'presentation',
        comparisonMode: 'expanded_inputs',
        reflection: {
          ...config.reflection,
          enabled: true,
          tracingMode: 'stochastic_vndf',
          coneFiltering: true,
          localRayReuse: true,
        },
        fog: {
          ...config.fog,
          mode: 'froxel',
          selfShadowing: true,
          reflectionFog: true,
        },
        transparency: {
          ...config.transparency,
          mode: 'avboit',
          particles: true,
          particlePreset: 'rain_snow',
        },
        atmosphere: {
          ...config.atmosphere,
          enabled: true,
          sunElevationDeg: -1.5,
          sunAzimuthDeg: 210,
          aerialPerspective: true,
          dynamicSkyIbl: true,
        },
        weather: {
          ...config.weather,
          enabled: true,
          wetness: 0.9,
          puddleStrength: 0.78,
          rippleIntensity: 0.85,
          rainOcclusion: true,
        },
      });
      log('applied §12.3 Rainy Night showcase preset (Weather + SSSR + AVBOIT rain + Froxel fog + Blue-Hour TOD)');
    },
    applyPostPreset(presetId: PostPresetId) {
      const next = applyPostPreset(config, presetId);
      if (presetId === 'scientific_neutral' && bundle) {
        bundle.setExternalCubeLut(null);
      }
      api.setConfig(next);
      log(`applied §13.5.2 post preset: ${presetId}`);
    },
    setExternalCubeLut(cubeText: string | null) {
      if (!bundle) throw new Error('runtime not started');
      const res = bundle.setExternalCubeLut(cubeText);
      log(res ? `loaded .cube 3D LUT "${res.title}" (${res.size}^3)` : 'cleared external .cube 3D LUT');
      emit();
      return res;
    },
    async readColorLutStats() {
      if (!bundle) throw new Error('runtime not started');
      await waitForIdleRender();
      return bundle.readColorLutStats();
    },
    async readColorScopesStats() {
      if (!bundle) throw new Error('runtime not started');
      await waitForIdleRender();
      return bundle.readColorScopesStats();
    },
    async readChapter14Stats() {
      if (!bundle) throw new Error('runtime not started');
      await waitForIdleRender();
      return bundle.readChapter14Stats();
    },
    async readVisibilityBufferStats() {
      if (!bundle || !visibilityPipelineHandle) return null;
      await waitForIdleRender();
      return visibilityPipelineHandle.feature.readStats();
    },
    setChapter14LightRig(preset) {
      if (!bundle) throw new Error('runtime not started');
      if (preset === 'default') {
        bundle.session.lights.setSceneLights(sceneLightRig);
        log(`restored default scene light rig (${sceneLightRig.length} lights)`);
        emit();
        return sceneLightRig.length;
      }
      if (preset === 'tsm_12_points') {
        // 12 calibrated colored shadow-casting point lights woven closely around
        // the T05 lighting lab stepped occluder boxes (left), pillars, and BRDF
        // spheres (right) at low-to-mid height so every box casts bold geometric
        // shadows across the floor & walls with crisp contrast and zero clipping.
        const anchors: readonly [number, number, number][] = [
          [-5.1, 0.85, -2.0],
          [-2.1, 0.95, -2.3],
          [-4.7, 1.05, -4.7],
          [-1.5, 1.15, -4.9],
          [-4.3, 1.10, -7.4],
          [-0.9, 1.25, -7.5],
          [-3.8, 1.15, -10.1],
          [-0.4, 1.25, -10.3],
          [1.6, 0.90, -4.4],
          [4.2, 0.95, -5.2],
          [2.2, 1.05, -7.2],
          [4.6, 1.10, -8.2],
        ];
        const pts: LightSpec[] = anchors.map((pos, i) => {
          const angle = (i / 12) * Math.PI * 2;
          return {
            id: `tsm_pt_${i}`,
            kind: 'point',
            enabled: true,
            position: pos,
            color: [
              0.55 + 0.45 * Math.cos(angle),
              0.55 + 0.45 * Math.cos(angle + 2.09),
              0.55 + 0.45 * Math.cos(angle + 4.18),
            ],
            intensity: 4.5,
            range: 11.0,
            castShadow: true,
            sourceRadius: 0.2,
          };
        });
        bundle.session.lights.setSceneLights(pts);
        api.setConfig({
          ...config,
          lighting: {
            ...config.lighting,
            maxLights: 64,
            directMode: 'clustered',
            shadowMaps: true,
            shadowFilter: 'pcf',
            pointShadowBackend: 'tetrahedral_4face',
            tsmPacking: 'packed_square_1tile',
            localShadowBudget: 16,
          },
        });
        log(`applied TSM 12-point shadow light rig (12 calibrated shadow-casting point lights + packed_square_1tile config)`);
        emit();
        return pts.length;
      }
      const is4096 = preset === 'stress_4096_lights';
      const count = is4096 ? 4096 : 1024;
      const rig = generateStressLightRig(count);
      bundle.session.lights.setSceneLights(rig);
      api.setConfig({
        ...config,
        lighting: {
          ...config.lighting,
          maxLights: is4096 ? 4096 : 1024,
          directMode: 'restir_di',
          restirDiCandidates: 8,
          restirDiSpatialNeighbors: 2,
          restirDiTemporalReuse: true,
        },
      });
      log(`applied ReSTIR DI stress light rig (${rig.length} dynamic lights + restir_di config)`);
      emit();
      return rig.length;
    },
    async runScreenOracle(oracleOpts) {
      return withOperationLock(async () => {
        if (!bundle) throw new Error('runtime not started');
        const wasRunning = running;
        const savedConfig = config;
        const savedDetEnabled = input.isDeterministicCapture;
        const savedDetSeed = input.deterministicSeedFrame;
        running = false;
        try {
          return await runGpuScreenOracle({
            session: bundle.session,
            config,
            stepFrame: async () => {
              await renderFrame(frameIndex);
              frameIndex += 1;
            },
            setHistoryMaxFrames: (frames: number) => {
              config = {
                ...config,
                transport: {
                  ...config.transport,
                  historyMaxFrames: frames,
                },
              };
            },
            setBatchSeed: (_b: number, seed: number) => {
              // Pin jitter to [0, 0] on identical GBuffer pixels while advancing `history.frameId` cleanly!
              input.setDeterministicCapture(true, seed);
            },
            ...(oracleOpts?.samplesPerPixel === undefined ? {} : { samplesPerPixel: oracleOpts.samplesPerPixel }),
            ...(oracleOpts?.cyclesReferenceRgba === undefined ? {} : { cyclesReferenceRgba: oracleOpts.cyclesReferenceRgba }),
            ...(oracleOpts?.cyclesWidth === undefined ? {} : { cyclesWidth: oracleOpts.cyclesWidth }),
            ...(oracleOpts?.cyclesHeight === undefined ? {} : { cyclesHeight: oracleOpts.cyclesHeight }),
          });
        } finally {
          input.setDeterministicCapture(savedDetEnabled, savedDetSeed);
          config = savedConfig;
          if (wasRunning) {
            running = true;
            raf = requestAnimationFrame(loop);
          }
        }
      });
    },
    readLogicGroupTimings() {
      return aggregateLogicGroupTimings(frames);
    },
    async profileGpuLogicGroups(count = 20) {
      return withOperationLock(async () => {
        if (!bundle) throw new Error('runtime not started');
        const wasRunning = running;
        running = false;
        const sampled: FrameTiming[] = [];
        try {
          const n = Math.max(1, Math.min(120, Math.floor(count)));
          for (let i = 0; i < n; i += 1) {
            await renderFrameGuarded(frameIndex, { resolveGpuTimestamp: true });
            frameIndex += 1;
            if (lastTiming) sampled.push(lastTiming);
          }
          emit();
          return aggregateLogicGroupTimings(sampled);
        } finally {
          if (wasRunning) {
            running = true;
            raf = requestAnimationFrame(loop);
          }
        }
      });
    },
    setDynamicDemoState(patch: DynamicDemoStatePatch) {
      if (!bundle) throw new Error('runtime not started');
      if (!activeDynamicLab) return;
      activeDynamicLab.applyPatch(patch, bundle.session.dynamicMotion);
      if (patch.resetDemo) {
        bundle.session.dynamicMotion.resetHistory();
      }
      emit();
    },
    getDynamicDemoState() {
      return activeDynamicLab ? { ...activeDynamicLab.getState() } : null;
    },
    status: () => status,
    subscribe(listener) {
      listeners.add(listener);
      listener(status);
      return () => listeners.delete(listener);
    },
    dispose() {
      running = false;
      cancelAnimationFrame(raf);
      resizeObserver?.disconnect();
      resizeObserver = null;
      controls?.dispose();
      if (bundle) clearLoadedScene(bundle.platform);
      bundle?.dispose();
      listeners.clear();
    },
  };

  if (typeof window !== 'undefined') {
    (window as unknown as Record<string, unknown>)['__P2_RUNTIME'] = api;
  }
  return api;
}
