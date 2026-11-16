import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import {
  DEFAULT_RENDERER_CONFIG,
  FRAME_SIGNALS,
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
import { InputSource, type CameraSample, type InputSourceMode } from '../core/InputSource.js';
import type { PbrSurfaceDesc } from '../platform/three/createPlatform.js';
import { asComputeRenderer } from '../platform/three/tsl.js';
import { readRenderTargetStats } from '../platform/three/readback.js';
import { LIGHT_STRIDE, type LightSpec } from '../render/lighting/lightTypes.js';
import {
  defaultSceneReflectionProbes,
  type ReflectionProbeSpec,
} from '../render/reflection/reflectionProbes.js';
import { PipelineRegistry } from '../render/graph/PipelineRegistry.js';
import { RenderGraph, fnv1a32 } from '../render/graph/RenderGraph.js';
import { FrameTimingRecorder } from '../render/graph/timing.js';
import type { CompiledGraph, FrameContext, FrameTiming } from '../render/graph/types.js';
import { createDeferredPipeline } from '../render/pipelines/deferredScreenSpace.js';
import { createForwardBaselinePipeline } from '../render/pipelines/forwardBaseline.js';
import { createThreeBundle, type ThreeBundle } from '../render/three/ThreeBundle.js';
import { EnvironmentManager } from '../scene/EnvironmentManager.js';
import { ReplayAnimator } from '../scene/ReplayAnimator.js';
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
  BlockerSummary,
  CameraState,
  RuntimeApi,
  RuntimeOptions,
  RuntimeStatus,
  ScreenRgb,
} from './types.js';

const TAA_NOTE = 'TAA / 时域抗锯齿本轮明确不接入（改动大且需要完整 motion vector 与 history 稳定性）。'
  + '当前可选：off / msaa4（GBuffer 4x MSAA）/ fxaa（对比度引导 5-tap 后处理）/ msaa4+fxaa。'
  + 'config.post.taa 只是既有的短历史消融开关，不是 AA 方案。';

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
  let graph: RenderGraph | null = null;
  let compiled: CompiledGraph | null = null;
  let executors: Map<string, (ctx: FrameContext<ThreeBundle>) => void | Promise<void>> = new Map();
  let controls: OrbitControls | null = null;
  let raf = 0;
  let running = false;
  let rendering = false;
  let frameIndex = 0;
  let paused = false;
  let stepOnce = false;
  let debugSignal: FrameSignal | null = null;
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
  let activeLightRig: string | null = null;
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
  const timingRecorder = new FrameTimingRecorder();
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
    const issues = graph.validate();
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

    if (rebindScene && definition.materialAdapter) {
      rebindSceneMaterials(bundle.platform, definition.materialAdapter);
    }

    graph = nextGraph;
    executors = definition.executors();
    pipelineId = id;
    config = { ...config, pipelineId: id };
    definition.activate?.();
    bundle.resetHistory();
    applyConfigUniforms();
    compile();
  }

  async function loadScene(id: string): Promise<void> {
    if (!bundle || !sceneIndex) throw new Error('runtime not started');
    sceneId = id;
    sceneLoading = true;
    const entry = sceneIndex.scenes.find((item) => item.sceneId === id);
    sceneLoadMessage = entry ? `正在加载 ${entry.displayName}…` : `正在加载 ${id}…`;
    emit();
    replayAnimator.clear();

    try {
      const definition = registry.get<ThreeBundle, PbrSurfaceDesc>(pipelineId);
      const adapter = definition.materialAdapter ?? bundle.deferredMaterialAdapter;
      const loaded = await loadSceneIntoPlatform(id, sceneIndex, bundle.platform, adapter, log);
      sceneJson = loaded.sceneEntry;
      defaultCamera = loaded.defaultCamera;
      replayAnimator.bind(loaded.animatedItems);

      sceneLightRig = loaded.sceneLights;
      if (activeLightRig !== null) {
        restoreRigConfig();
        activeLightRig = null;
      }
      bundle.session.lights.setSceneLights(sceneLightRig);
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
    const replayFrame = sampled.replayFrame ?? syntheticReplayFrame(index);
    const composedEnvironment = envManager.composeFrameEnvironment(config, replayFrame);
    const activeReplaySpec = replayJson && typeof replayJson === 'object' && 'animations' in replayJson
      ? (replayJson as Replay)
      : null;
    replayAnimator.drive(replayFrame, activeReplaySpec, index, sampled.mode === 'replay');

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

    const frameSignalSet = new Set<string>(FRAME_SIGNALS);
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
          frameSignalSet.has(resource.signal))
        .map((resource) => ({
          name: resource.signal,
          domain: 'scene_linear' as const,
          sizeClass: resource.extent === 'quarter' ? ('quarter' as const) : ('render' as const),
          sourceRevision: index,
        })),
    };
  }

  async function renderFrame(index: number): Promise<void> {
    if (!bundle || !compiled) return;
    const ctx = frameContext(index);
    if (!ctx) return;
    const start = performance.now();
    for (const pass of compiled.passes) {
      const executor = executors.get(pass.id);
      if (!executor) {
        log(`missing executor for ${pass.id}`);
        continue;
      }
      const end = timingRecorder.begin(pass.id, pass.timingGroup);
      await executor(ctx);
      end();
    }
    if (index % 30 === 0) {
      try {
        gpuFrameMs = (await bundle.renderer.resolveTimestampsAsync('render')) ?? null;
      } catch (error) {
        gpuFrameMs = null;
        log(`timestamp query unavailable: ${(error as Error).message}`);
      }
    }
    lastTiming = timingRecorder.finish({
      frameIndex: index,
      gpuTotalMs: gpuFrameMs,
      cpuFrameMs: performance.now() - start,
    });
    frames.push(lastTiming);
    while (frames.length > 600) frames.shift();
  }

  async function loop(): Promise<void> {
    if (!running || rendering) return;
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
      const rawBackend = bundle.renderer.backend as { isWebGPUBackend?: boolean; constructor?: { name?: string } } | undefined;
      device.backend = rawBackend?.isWebGPUBackend
        ? 'three-webgpu / WebGPU'
        : (rawBackend?.constructor?.name ?? 'unknown');
      device.webgpu = Boolean(navigator.gpu);
      const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
      device.adapter = adapter?.info
        ? [adapter.info.vendor, adapter.info.architecture, adapter.info.device].filter(Boolean).join(' / ')
        : 'unknown';
      log(`renderer ${device.backend}, adapter ${device.adapter}`);

      // Register both the primary Deferred Screen-Space pipeline AND the
      // heterogeneous Forward PBR Baseline pipeline in PipelineRegistry.
      registry.register(createDeferredPipeline(bundle));
      registry.register(createForwardBaselinePipeline(bundle));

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
      const observer = new ResizeObserver(() => {
        const width = options.canvasHost.clientWidth;
        const height = options.canvasHost.clientHeight;
        if (width <= 0 || height <= 0 || (width === lastWidth && height === lastHeight)) return;
        lastWidth = width;
        lastHeight = height;
        bundle?.resize(width, height);
        input.setRenderSize([width, height]);
      });
      observer.observe(options.canvasHost);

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

  async function buildResult(arm: 'A' | 'B' | 'C' | 'D', runId: string): Promise<ResultRecord> {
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
      frames,
      browser: navigator.userAgent,
      os: navigator.platform || 'unknown',
      gpu: device.adapter === 'unknown' ? null : device.adapter,
      actualBackend: device.webgpu ? 'three-webgpu' : 'webgl2-fallback',
      enabledFeatures: compiled?.passes.map((pass) => pass.id) ?? [],
      limits: {},
      sizes: {
        internal: [options.canvasHost.clientWidth || 960, options.canvasHost.clientHeight || 540],
        signal: [
          Math.ceil((options.canvasHost.clientWidth || 960) / 4),
          Math.ceil((options.canvasHost.clientHeight || 540) / 4),
        ],
        display: [options.canvasHost.clientWidth || 960, options.canvasHost.clientHeight || 540],
      },
      memoryEstimates: {
        textureBytes: 0,
        geometryBytes: 0,
        renderTargetBytes:
          (bundle?.signals.size ?? 0)
          * (options.canvasHost.clientWidth || 960)
          * (options.canvasHost.clientHeight || 540)
          * 8,
        totalBytes: 0,
      },
      historyStart: config.benchmark.historyStart,
      notes: `arm ${arm}; pipeline=${pipelineId} (${compiled?.passes.length ?? 0} active passes); AA=${antialiasing.mode}; per-pass GPU attribution unavailable on three r187 public API`,
    });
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
    async runBenchmark(arm, count = 120) {
      const wasPaused = paused;
      paused = false;
      const before = frames.length;
      for (let i = 0; i < count; i += 1) {
        await renderFrame(frameIndex);
        frameIndex += 1;
      }
      paused = wasPaused;
      const record = await buildResult(arm, `p3-${arm}-${Date.now()}`);
      log(`benchmark ${arm}: ${count} frames, ${frames.length - before} samples`);
      emit();
      return record;
    },
    async exportResult() {
      const record = await buildResult('C', `p3-export-${Date.now()}`);
      downloadText('run.json', JSON.stringify(record, null, 2));
      downloadText('frames.csv', framesCsv(frames), 'text/csv');
      downloadText('pass_stats.csv', passStatsCsv(frames), 'text/csv');
      log('result package exported');
    },
    async captureImage() {
      if (!bundle) return '';
      return bundle.renderer.domElement.toDataURL('image/png');
    },
    async readSignalStats(signal) {
      if (!bundle) throw new Error('runtime not started');
      return bundle.readSignalStats(signal);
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
      const [matrices, rects, params, shapes, localDepth, csmDepth] = await Promise.all([
        gpu.getArrayBufferAsync(atlas.matrixAttr).then((b) => Array.from(new Float32Array(b))),
        gpu.getArrayBufferAsync(atlas.rectAttr).then((b) => Array.from(new Float32Array(b))),
        gpu.getArrayBufferAsync(atlas.paramAttr).then((b) => Array.from(new Float32Array(b))),
        gpu.getArrayBufferAsync(atlas.shapeAttr).then((b) => Array.from(new Float32Array(b))),
        readRenderTargetStats(bundle.renderer, atlas.localTarget, 'LocalShadowAtlas'),
        bundle.readSignalStats('ShadowDepth'),
      ]);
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
    status: () => status,
    subscribe(listener) {
      listeners.add(listener);
      listener(status);
      return () => listeners.delete(listener);
    },
    dispose() {
      running = false;
      cancelAnimationFrame(raf);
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
