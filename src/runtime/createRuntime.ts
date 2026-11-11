import {
  DEFAULT_RENDERER_CONFIG,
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
  type EnvironmentBinding,
  type EnvironmentChannels,
  type EnvironmentIndex,
  type FrameSignal,
  type RendererConfig,
  type Replay,
  type ReplayFrame,
  type ResultRecord,
  type SceneIndex,
} from '../contracts/index.js';
import { InputSource, type CameraSample, type InputSourceMode } from '../core/InputSource.js';
import { RenderGraph, fnv1a32 } from '../render/graph/RenderGraph.js';
import { PipelineRegistry } from '../render/graph/PipelineRegistry.js';
import { ResourcePool } from '../render/graph/ResourcePool.js';
import { FrameTimingRecorder } from '../render/graph/timing.js';
import type { CompiledGraph, FrameContext, FrameTiming } from '../render/graph/types.js';
import { createDeferredPipeline } from '../render/pipelines/deferredScreenSpace.js';
import {
  buildProceduralRoom,
  createGBufferMaterial,
  createTransparentMaterial,
  createThreeBundle,
  setDepthScale,
  type ThreeBundle,
} from '../render/three/ThreeBundle.js';
import { buildResultRecord, downloadText, framesCsv, passStatsCsv } from '../benchmark/export.js';
import type {
  AntialiasingMode,
  AntialiasingState,
  BlockerSummary,
  CameraState,
  RuntimeApi,
  RuntimeOptions,
  RuntimeStatus,
} from './types.js';

import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { KTX2Loader } from 'three/addons/loaders/KTX2Loader.js';
import { RGBELoader } from 'three/addons/loaders/RGBELoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { Box3, Color, Matrix4, Vector3 } from 'three/webgpu';

const STRICT_CHANNELS: EnvironmentChannels = {
  background: true, diffuseIrradiance: false, specularRadiance: false, giMissFallback: false,
};
const PRESENTATION_CHANNELS: EnvironmentChannels = {
  background: true, diffuseIrradiance: true, specularRadiance: true, giMissFallback: true,
};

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

export function createRuntime(options: RuntimeOptions): RuntimeApi {
  let config: RendererConfig = parseConfig(options.initialConfig ?? DEFAULT_RENDERER_CONFIG);
  let bundle: ThreeBundle | null = null;
  let graph: RenderGraph | null = null;
  let compiled: CompiledGraph | null = null;
  let executors: Map<string, (ctx: FrameContext<ThreeBundle>) => void | Promise<void>> = new Map();
  let pool: ResourcePool<unknown> | null = null;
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
  let pipelineId = 'deferred_screen_space';
  let environmentPresetId = 'black';
  let sceneIndex: SceneIndex | null = null;
  let environmentIndex: EnvironmentIndex | null = null;
  /** Resolved (inputMode, sceneId) binding: the single source of preset / channels / frame params. */
  let activeBinding: EnvironmentBinding | null = null;
  /** Last (inputMode|sceneId) the binding was resolved for. */
  let appliedEnvironmentKey = '';
  /** Captured device capability probe, used by setConfig's validateCapabilities(). */
  let caps: DeviceCaps | null = null;
  /** Meshes driven by replay animations (A4). */
  let animatedMeshes: Array<{ id: string; mesh: any; baseX: number; prevX: number }> = [];
  /** Previous frame's camera world matrix, handed to ThreeBundle for P03 (R-17). */
  let previousCameraWorld: Matrix4 | null = null;
  /** Monotonic token so a slow HDR load cannot overwrite a newer preset choice. */
  let presetLoadToken = 0;
  let replayJson: unknown = null;
  let sceneJson: unknown = null;
  let blockers: BlockerSummary[] = [];
  let readiness: Record<string, string> = {};
  let environmentChannels: EnvironmentChannels | null = { ...STRICT_CHANNELS };
  let gpuFrameMs: number | null = null;
  let lastTiming: FrameTiming | null = null;
  let fps = 0;
  let fpsFrames = 0;
  let fpsStart = performance.now();
  let sceneLoading = false;
  let sceneLoadMessage: string | null = null;
  let antialiasing: AntialiasingState = aaState('fxaa');
  let orbitEnabled = true;
  let defaultCamera: CameraSample = {
    position: [0, 1.6, 4], target: [0, 1.2, 0], fovDegrees: 60, near: 0.05, far: 1000,
  };
  const frames: FrameTiming[] = [];
  const timingRecorder = new FrameTimingRecorder();
  const input = new InputSource([960, 540]);
  const registry = new PipelineRegistry();
  const listeners = new Set<(status: RuntimeStatus) => void>();
  const logs: string[] = [];
  const device = {
    backend: 'unknown', adapter: 'unknown', webgpu: false, deviceLost: false, error: null as string | null,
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
      inputMode,
      configInputMode: config.inputMode,
      pipelineNote: registry.list().length === 1
        ? 'single registered pipeline; setPipeline() is a no-op'
        : `${registry.list().length} pipelines registered`,
      debugSignal,
      configHash: fnv1a32(stableStringify(config)),
      graph: compiled,
      lastTiming,
      readiness,
      blockers,
      featureMatrix: options.featureMatrix,
      environmentPresetId,
      environmentChannels,
      camera: cameraSnapshot(),
      antialiasing,
      sceneLoading,
      sceneLoadMessage,
      log: [...logs],
    };
  }

  let status = snapshot('idle');
  const emit = (phase?: RuntimeStatus['phase']): void => {
    status = snapshot(phase ?? status.phase);
    for (const listener of listeners) listener(status);
  };

  /** Fallback channel mask when no binding is registered (heavy + strict scenes). */
  function channelsFallback(): EnvironmentChannels {
    return config.inputMode === 'strict_screen' ? { ...STRICT_CHANNELS } : { ...PRESENTATION_CHANNELS };
  }

  function channelsFor(): EnvironmentChannels {
    return activeBinding ? { ...activeBinding.channels } : channelsFallback();
  }

  /**
   * Device capability baseline for setConfig's validateCapabilities() call.
   * The real captured probe is loaded at start(); if it is unavailable we do
   * NOT fabricate GPU limits — we supply a neutral baseline whose only effect
   * is to let the CONFIG-level gates (strict isolation / FSSS variant / output
   * transform) run, with a log line making the missing probe explicit.
   */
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

  /**
   * R-08: the ONE source of environment truth. Resolve the declared binding
   * for (config.inputMode, sceneId) from environments/index.json. Bindings are
   * ordered; an exact scene match wins over a null-scene fallback, and the
   * first match wins — so strict_screen on T01 resolves to `t01_strict`
   * (black, the all-zero baseline) rather than `t15_constant_strict`.
   * `screen_projection` / `reference` have no own binding and use presentation.
   */
  function resolveBinding(mode: RendererConfig['inputMode'], id: string): EnvironmentBinding | null {
    if (!environmentIndex) return null;
    const wanted = mode === 'strict_screen' ? 'strict_screen' : 'presentation';
    const candidates = environmentIndex.bindings.filter(
      (entry) => entry.inputMode === wanted && (entry.sceneId === null || entry.sceneId === id),
    );
    return candidates.find((entry) => entry.sceneId === id) ?? candidates[0] ?? null;
  }

  /**
   * Re-resolve and apply the environment. Called by start / setScene /
   * setConfig(inputMode); setEnvironmentPreset() bypasses it to apply an
   * explicit texture-only override, which simply stays in place because this
   * function early-returns while (inputMode, sceneId) is unchanged.
   * No hardcoded preset anywhere: a mode/scene change re-applies the binding,
   * so strict_screen always lands on the declared black baseline (R-08).
   */
  async function refreshEnvironment(force = false): Promise<void> {
    const key = `${config.inputMode}|${sceneId}`;
    if (!force && key === appliedEnvironmentKey) return;
    appliedEnvironmentKey = key;
    const binding = resolveBinding(config.inputMode, sceneId);
    activeBinding = binding;
    environmentChannels = binding ? { ...binding.channels } : channelsFallback();
    const presetId = binding?.presetId ?? environmentIndex?.defaultPresetId ?? 'black';
    await setEnvironmentPreset(presetId);
  }

  function compile(): void {
    if (!graph) return;
    compiled = graph.compile(config, { matrix: options.featureMatrix });
    const issues = graph.validate();
    for (const issue of issues) log(`graph ${issue.code}: ${issue.message}`);
    emit();
  }

  function applyConfigUniforms(): void {
    if (!bundle) return;
    bundle.uniforms.strictMiss.value = config.inputMode === 'strict_screen' ? 1 : 0;
    environmentChannels = channelsFor();
  }

  /** Apply the AA mode to the GPU (MSAA on GBuffer, FXAA uniform in P17). */
  function applyAntialiasing(): void {
    if (!bundle) return;
    bundle.setMsaaSamples(antialiasing.msaaSamples);
    bundle.setFxaaEnabled(antialiasing.fxaaEnabled);
    log(`AA -> ${antialiasing.mode} (MSAA ${antialiasing.msaaSamples}x, FXAA ${antialiasing.fxaaEnabled ? 'on' : 'off'})`);
    emit();
  }

  /** Point OrbitControls at a camera sample. */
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

  /** Free per-mesh materials before replacing a scene (heavy scenes leak otherwise). */
  function clearScene(): void {
    if (!bundle) return;
    for (const child of [...bundle.scene.children]) {
      child.traverse?.((object: any) => {
        if (!object.isMesh) return;
        const materials = Array.isArray(object.material) ? object.material : [object.material];
        for (const material of materials) material?.dispose?.();
      });
      bundle.scene.remove(child);
    }
    bundle.transparentObjects.length = 0;
  }

  async function loadScene(id: string): Promise<void> {
    if (!bundle || !sceneIndex) throw new Error('runtime not started');
    // Narrowing is lost inside the gltf traverse callback because `bundle` is
    // a mutable closure variable; capture it once for strict TypeScript.
    const activeBundle = bundle;
    const entry = sceneIndex.scenes.find((item) => item.sceneId === id);
    if (!entry) throw new Error(`unknown scene ${id}`);
    sceneId = id;
    sceneJson = entry;
    sceneLoading = true;
    sceneLoadMessage = `正在加载 ${entry.displayName}…`;
    emit();
    clearScene();
    animatedMeshes = [];

    // Load the versioned replay FIRST. Its frame-0 camera is the authored,
    // fixed viewpoint for the scene; the naive bounding-box fit used to place
    // a heavy-scene camera outside the hacienda and left ~87% of the frame as
    // sky (visible background), which looked like flat colour panels.
    const replayPath = id === 't01_color_bounce_box'
      ? 'scenes/procedural/T01.replay.json'
      : `${entry.manifestPath.replace(/\/manifest\.json$/, '')}/${id}.replay.json`;
    let loadedReplay: unknown = null;
    try { loadedReplay = await getJson(`/${replayPath}`); }
    catch { /* T15 / provisional replays are optional */ }

    try {
      if (id === 't01_color_bounce_box') {
        const room = buildProceduralRoom();
        for (const child of [...room.scene.children]) bundle.scene.add(child);
        bundle.transparentObjects.push(...room.transparent);
        // A4: the replay's `emissive_panel_moving` animation must reach a real
        // mesh transform + per-object motionUniform. buildProceduralRoom only
        // returns an ordered `animated` array, so bind the first entry to the
        // authored objectId here (no ThreeBundle.ts change needed).
        animatedMeshes = room.animated.map((mesh, i) => ({
          id: i === 0 ? 'emissive_panel_moving' : `animated_${i}`,
          mesh,
          baseX: mesh.position.x,
          prevX: mesh.position.x,
        }));
        setDepthScale(20);
        defaultCamera = {
          position: [0, 1.6, 4], target: [0, 1.2, 0], fovDegrees: 60, near: 0.05, far: 1000,
        };
        bundle.setShadowFrustum([0, 1.5, 0], 3.2, [0.4, 0.8, 0.3]);
        input.setLiveCamera(defaultCamera);
        syncControls(defaultCamera);
        log(`scene ${id}: procedural T01 colour-bounce room (opaque + transparent panel)`);
      } else {
        const manifest = await getJson<{ cooked: { uri: string }; replay: { uri: string | null } }>(`/${entry.manifestPath}`);
        // The manifest is authoritative if a future scene stores its replay
        // somewhere other than the scene-index-derived path.
        if (manifest.replay?.uri && manifest.replay.uri !== replayPath) {
          try { loadedReplay = await getJson(`/${manifest.replay.uri}`); }
          catch { /* fall back to the derived replay already loaded */ }
        }
        const loader = new GLTFLoader();
        const ktx2 = new KTX2Loader()
          .setTranscoderPath('/node_modules/three/examples/jsm/libs/basis/')
          .detectSupport(bundle.renderer);
        loader.setKTX2Loader(ktx2);
        loader.setMeshoptDecoder(MeshoptDecoder);
        const gltf = await loader.loadAsync(`/${manifest.cooked.uri}`);
        let meshes = 0;
        let transparent = 0;
        gltf.scene.traverse((object: any) => {
          if (!object.isMesh) return;
          const src = object.material;
          const source = Array.isArray(src) ? src[0] : src;
          // An alphaTest cutout is an OPAQUE surface with a hole mask, not a
          // translucent one. Routing every alpha-tested San Miguel material to
          // layer 1 removed most of its geometry from P02's GBuffer.
          const isTransparent = source?.transparent === true;
          // PBR channel wiring: GLTFLoader already decoded these maps/factors;
          // hand them to the shader agent's createGBufferMaterial options.
          // baseColorFactor is the glTF factor multiplied with texture(map);
          // pass a WHITE baseColor (not source.color) so the untextured case
          // stays byte-identical to the old behaviour instead of squaring it.
          const hasColor = !!source?.color;
          const pbr = {
            normalMap: source?.normalMap ?? null,
            metallicRoughnessMap: source?.roughnessMap ?? source?.metalnessMap ?? null,
            emissiveMap: source?.emissiveMap ?? null,
            baseColorFactor: hasColor
              ? [source.color.r, source.color.g, source.color.b, source?.opacity ?? 1] as [number, number, number, number]
              : undefined,
            baseColor: hasColor ? new Color(1, 1, 1) : undefined,
            side: source?.side,
          };
          if (isTransparent) {
            object.material = createTransparentMaterial({
              map: source?.map ?? null,
              opacity: source?.opacity ?? 0.6,
              alphaTest: source?.alphaTest ?? 0,
              ...pbr,
            });
            object.layers.set(1);
            activeBundle.transparentObjects.push(object);
            transparent += 1;
          } else {
            object.material = createGBufferMaterial({
              map: source?.map ?? null,
              roughness: source?.roughness ?? 0.8,
              metallic: source?.metalness ?? 0,
              emissive: source?.emissive ? new Color(source.emissive.r, source.emissive.g, source.emissive.b) : undefined,
              alphaTest: source?.alphaTest ?? 0,
              ...pbr,
            });
            object.layers.set(0);
          }
          meshes += 1;
        });
        bundle.scene.add(gltf.scene);
        const bounds = new Box3().setFromObject(gltf.scene);
        const center = bounds.getCenter(new Vector3());
        const size = bounds.getSize(new Vector3());
        const radius = Math.max(size.x, size.y, size.z, 0.01);
        bundle.setShadowFrustum(
          [center.x, center.y, center.z], radius, [0.4, 0.8, 0.3],
        );
        const authored = (loadedReplay as { camera?: Array<{
          frame: number; position: [number, number, number]; target: [number, number, number];
          fovDegrees: number; near: number; far: number;
        }> } | null)?.camera?.[0];
        if (authored) {
          defaultCamera = {
            position: [...authored.position],
            target: [...authored.target],
            fovDegrees: authored.fovDegrees,
            near: authored.near,
            far: authored.far,
          };
          log(`scene ${id}: using authored replay camera frame ${authored.frame}`);
        } else {
          defaultCamera = {
            position: [center.x + radius * 0.42, center.y + radius * 0.24, center.z + radius * 0.82],
            target: [center.x, center.y, center.z],
            fovDegrees: 60,
            near: Math.max(0.01, radius / 10000),
            far: radius * 20,
          };
          log(`scene ${id}: no authored camera, using bounding-box fit`);
        }
        // G0.a is UNORM8. Normalising by the authored far plane keeps as much
        // of that 8-bit range as possible; radius*4 pushed typical interior
        // depths down to ~6/255 and quantised fog / GI depths to almost zero.
        setDepthScale(Math.max(1, defaultCamera.far));
        input.setLiveCamera(defaultCamera);
        syncControls(defaultCamera);
        log(`scene ${id}: ${meshes} meshes (${transparent} transparent) from ${manifest.cooked.uri}, radius ${radius.toFixed(1)} m`);
      }

      replayJson = loadedReplay;
      if (replayJson && typeof replayJson === 'object' && 'frameCount' in replayJson) {
        input.useReplay(replayJson as Replay);
        input.useLive();
        log(`replay attached: ${(replayJson as Replay).replayId}, ${(replayJson as Replay).frameCount} frames`);
      }
      sceneLoadMessage = null;
      log(`scene ready: ${id}`);
      // R-08: a scene change re-resolves (inputMode, sceneId) -> binding.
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

  async function setEnvironmentPreset(presetId: string): Promise<void> {
    if (!bundle || !environmentIndex) return;
    const asset = environmentIndex.assets.find((entry) => entry.id === presetId);
    if (!asset || asset.status !== 'available' || !asset.uri) {
      log(`environment ${presetId} unavailable`);
      return;
    }
    const rgbe = new RGBELoader();
    const token = ++presetLoadToken;
    const texture = await rgbe.loadAsync(`/${asset.uri}`);
    if (token !== presetLoadToken) return; // a newer preset superseded this load
    bundle.setEnvironmentTexture(texture);
    environmentPresetId = presetId;
    // Explicit preset switch is a texture-only override; channels / intensity /
    // rotation / exposureEV still come from the resolved binding (R-08/R-09).
    environmentChannels = channelsFor();
    log(`environment applied: ${presetId} (${config.inputMode}, binding ${activeBinding?.id ?? 'none'})`);
    emit();
  }

  /**
   * A4: drive the replay's `emissive_panel_moving` sweep onto a real mesh and
   * its material.userData.motionUniform (screen UV / frame). Only replay mode
   * drives animation, so live/static frames stay bit-identical for the
   * determinism A/B checks. Phase is interpolated across the authored
   * keyframes (sampleReplay folds to a step-wise latest state), which yields a
   * genuine per-frame displacement instead of a jump every 100 frames.
   */
  function driveReplayAnimations(replayFrame: ReplayFrame, index: number, active: boolean): void {
    if (animatedMeshes.length === 0) return;
    const spec = replayJson && typeof replayJson === 'object' && 'animations' in replayJson
      ? replayJson as Replay : null;
    const frameCount = spec?.frameCount ?? 1;
    const localFrame = index % frameCount;
    for (const entry of animatedMeshes) {
      const state = replayFrame.animations.find((a) => a.objectId === entry.id);
      const motion = entry.mesh.material?.userData?.motionUniform;
      if (!active || state?.paused) {
        entry.mesh.position.x = entry.baseX;
        entry.prevX = entry.baseX;
        motion?.value?.set?.(0, 0);
        continue;
      }
      let phase = state?.phase ?? 0;
      if (spec) {
        const keys = spec.animations
          .filter((a) => a.objectId === entry.id)
          .sort((a, b) => a.frame - b.frame);
        if (keys.length > 0) {
          let lower = keys[0]!;
          let upper = lower;
          for (const key of keys) {
            if (key.frame <= localFrame) lower = key;
            if (key.frame > localFrame) { upper = key; break; }
            upper = key;
          }
          const span = upper.frame - lower.frame;
          const t = span > 0 ? (localFrame - lower.frame) / span : 0;
          phase = lower.phase + (upper.phase - lower.phase) * t;
        }
      }
      const x = entry.baseX + Math.sin(phase * Math.PI * 2) * 0.8;
      entry.mesh.position.x = x;
      const dx = x - entry.prevX;
      entry.prevX = x;
      // Screen-UV/frame displacement. The shader-side MOTION_UV_RANGE is 0.02;
      // a world dx at the panel's depth maps to ~dx*0.35 UV. createGBufferMaterial
      // encodes this into G3.rg (0.5 == no motion) for P03's object component.
      const uvDx = Math.max(-0.02, Math.min(0.02, dx * 0.35));
      motion?.value?.set?.(uvDx, 0);
    }
  }

  function frameContext(index: number): FrameContext<ThreeBundle> | null {
    if (!bundle) return null;

    // R-17: capture the PREVIOUS frame's camera world matrix before this
    // frame overwrites the camera, and hand it to ThreeBundle (P00's
    // updateFrameMatrices consumes bundle.runtimePreviousCameraWorld when
    // building the previous VP, so replay/scripted cuts produce velocity).
    previousCameraWorld = bundle.camera.matrixWorld.clone();
    (bundle as unknown as Record<string, unknown>).runtimePreviousCameraWorld = previousCameraWorld;

    const sampled = input.sample(index);
    const replayFrame = sampled.replayFrame ?? syntheticReplayFrame(index);

    // ---- R-08 + R-09: explicit environment composition -------------------
    // Priority (chosen deliberately, documented in wiring-fix.md):
    //  * presetId / channels / intensity / rotationRadians come from the
    //    (config.inputMode, sceneId) binding — the SINGLE resolution path used
    //    by start / setScene / setConfig / setEnvironmentPreset.
    //  * exposureEV = config.post.exposureEV (renderer control; MUST stay
    //    effective in EVERY InputSourceMode) + binding.exposureEV. The replay's
    //    OWN authored exposure is carried separately by history.exposureScale
    //    (InputSource); all shipped replays declare 0, so P00 applies the
    //    composed EV exactly once instead of squaring it.
    //  * The replay frame's own environment.channels / exposureEV are NOT
    //    allowed to wholesale-replace the config: that replacement is exactly
    //    R-09 (presentation IBL + exposureEV silently died on replay). The
    //    replay's environmentRevision still feeds lightingRevision, and
    //    config IBL switches remain the final gate in P00.
    const binding = activeBinding;
    const channels: EnvironmentChannels = { ...(binding?.channels ?? channelsFallback()) };
    const exposureEV = config.post.exposureEV + (binding?.exposureEV ?? 0);
    const composedEnvironment = {
      presetId: environmentPresetId ?? binding?.presetId ?? 'black',
      rotationRadians: binding?.rotationRadians ?? replayFrame.environment?.rotationRadians ?? 0,
      intensity: binding?.intensity ?? replayFrame.environment?.intensity ?? 1,
      exposureEV,
      channels,
    };
    environmentChannels = { ...channels };
    driveReplayAnimations(replayFrame, index, sampled.mode === 'replay');

    if (sampled.mode === 'live' && controls?.enabled) {
      // LIVE: the orbit controller owns the camera. Do NOT overwrite it from a
      // replay sample — otherwise mouse dragging is undone on the next frame.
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
      // REPLAY / SCRIPTED: frameIndex drives the camera, never the rAF clock.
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
      signals: compiled?.resources.map((resource) => ({
        name: resource.signal,
        domain: 'scene_linear' as const,
        sizeClass: resource.extent === 'quarter' ? 'quarter' as const : 'render' as const,
        sourceRevision: index,
      })) ?? [],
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
    // Aggregate GPU time is available on three r187; per-pass attribution is
    // not public API, so pass gpuMs stays null instead of being fabricated.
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
    for (const signal of compiled.resources) pool?.advance(signal.signal, ctx.history);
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
      }
      const elapsed = performance.now() - fpsStart;
      if (elapsed >= 1000) {
        fps = Math.round(fpsFrames * 1000 / elapsed * 10) / 10;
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
      environmentIndex = await getJson<EnvironmentIndex>(options.environmentIndexUrl ?? '/environments/index.json');
      try {
        const probe = deviceCaps.safeParse(await getJson<unknown>(
          options.capabilityProbeUrl ?? '/reports/p1/capability-probe.json',
        ));
        if (probe.success) caps = probe.data;
        else log('capability probe failed schema validation');
      } catch { /* capability probe is optional */ }
      try {
        const verification = await getJson<{ blockers?: BlockerSummary[]; readiness?: Record<string, string> }>(
          options.verificationUrl ?? '/reports/p1/verification.json',
        );
        blockers = verification.blockers ?? [];
        readiness = verification.readiness ?? {};
      } catch { /* verification report is optional */ }

      bundle = createThreeBundle(options.canvasHost, config);
      await bundle.renderer.init();
      device.backend = bundle.renderer.backend?.isWebGPUBackend ? 'three-webgpu / WebGPU' : (bundle.renderer.backend?.constructor?.name ?? 'unknown');
      device.webgpu = !!navigator.gpu;
      const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
      device.adapter = adapter?.info
        ? [adapter.info.vendor, adapter.info.architecture, adapter.info.device].filter(Boolean).join(' / ')
        : 'unknown';
      log(`renderer ${device.backend}, adapter ${device.adapter}`);

      graph = new RenderGraph('deferred_screen_space');
      const pipeline = createDeferredPipeline(bundle);
      registry.register(pipeline);
      for (const pass of pipeline.passes) graph.register(pass);
      const issues = graph.validate();
      if (issues.length > 0) throw new Error(`RenderGraph invalid: ${issues.map((i) => `${i.code}:${i.passId}`).join(', ')}`);
      executors = pipeline.executors();
      compile();
      log(`graph compiled: ${compiled?.passes.length} passes, ${compiled?.timingGroups.length} timing groups`);

      pool = new ResourcePool<unknown>();
      for (const resource of compiled?.resources ?? []) {
        pool.register(resource.signal, resource.aliasGroup, `${resource.aliasGroup}:previous`);
      }
      applyConfigUniforms();

      // P1-style live camera: left-drag orbit, wheel dolly, right-drag pan.
      controls = new OrbitControls(bundle.camera, bundle.renderer.domElement);
      controls.enableDamping = true;
      controls.dampingFactor = 0.08;
      controls.screenSpacePanning = true;
      controls.enablePan = true;
      controls.enableZoom = true;
      controls.minDistance = 0.1;
      controls.maxDistance = 100000;
      controls.enabled = orbitEnabled;

      // loadScene() ends with refreshEnvironment(true), which resolves the
      // (config.inputMode, sceneId) binding from environments/index.json.
      // There is deliberately no hardcoded 'studio_small_09_1k' here any more:
      // strict_screen must start on the declared black baseline (R-08).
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
      config: { ...config, comparisonMode: ({
        A: 'independent', B: 'shared_infrastructure', C: 'shared_representation', D: 'expanded_inputs',
      } as const)[arm] },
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
        signal: [Math.ceil((options.canvasHost.clientWidth || 960) / 4), Math.ceil((options.canvasHost.clientHeight || 540) / 4)],
        display: [options.canvasHost.clientWidth || 960, options.canvasHost.clientHeight || 540],
      },
      memoryEstimates: {
        textureBytes: 0, geometryBytes: 0,
        renderTargetBytes: (bundle?.signals.size ?? 0) * (options.canvasHost.clientWidth || 960)
          * (options.canvasHost.clientHeight || 540) * 8,
        totalBytes: 0,
      },
      historyStart: config.benchmark.historyStart,
      notes: `arm ${arm}; P3 pass graph (${compiled?.passes.length ?? 0} passes); AA=${antialiasing.mode}; per-pass GPU attribution unavailable on three r187 public API`,
    });
  }

  const api: RuntimeApi = {
    start,
    setConfig(next) {
      const parsed = parseConfig(next);

      // R-07: setConfig used to call parseConfig only, so pcss / xegtao /
      // radiance_cascades / fsss(off+enabled) / strict deepLayer all slipped
      // through. Wire the three contract validators at the runtime boundary.
      // The old inline STRICT_SCREEN_ENV_ISOLATION guard is GONE: its rules now
      // live in strictScreenConfigIssues(), which validateEnvironment also
      // calls — one rule set, no drift. deepLayer / guardBandPixels /
      // expanded_inputs+strict are covered by validateCapabilities.
      const binding = resolveBinding(parsed.inputMode, sceneId);
      const issues: CapabilityIssue[] = [
        ...validateCapabilities(parsed, effectiveCaps()),
        ...validateFeatureSupport(parsed, options.featureMatrix),
        ...validateImplementedValues(parsed),
        ...strictScreenConfigIssues(parsed),
        ...(environmentIndex && binding
          ? validateEnvironment(parsed, environmentIndex, binding)
          : []),
      ];
      // validateEnvironment delegates the strict config rules to the same
      // helper we call above, so dedupe identical (code, message) pairs.
      const seen = new Set<string>();
      const unique = issues.filter((issue) => {
        const key = `${issue.code}|${issue.message}`;
        if (seen.has(key)) return false;
        seen.add(key);
        return true;
      });
      // Enforce strict_screen isolation + unsupported features / values.
      // ENV_* binding<->config channel-agreement errors are advisory here:
      // turning IBL channels OFF in presentation is a legitimate A/B ablation,
      // and that agreement is a DATA-contract check done at index parse time.
      const fatal = unique.filter(
        (issue) => issue.severity === 'error' && !issue.code.startsWith('ENV_'),
      );
      if (fatal.length > 0) {
        throw new Error(`CONFIG_REJECTED: ${fatal.map((i) => `${i.code}: ${i.message}`).join('; ')}`);
      }
      for (const advisory of unique.filter((i) => i.severity === 'error')) {
        log(`config advisory ${advisory.code}: ${advisory.message}`);
      }

      config = parsed;
      // A config.inputMode change re-resolves (inputMode, sceneId) -> binding
      // so strict_screen lands on the declared black baseline (R-08).
      void refreshEnvironment().catch((error) => log(`env refresh failed: ${(error as Error).message}`));
      applyConfigUniforms();
      compile();
      log(`config applied (${fnv1a32(stableStringify(config))})`);
    },
    getConfig: () => config,
    setScene: async (id) => { await loadScene(id); },
    setInputMode(mode) {
      inputMode = mode;
      if (mode === 'live') {
        input.useLive();
        syncControls(input.getLiveCamera());
      } else if (mode === 'scripted') {
        const current = input.getLiveCamera();
        input.useScripted([current, { ...current, position: [current.position[0] + 1, current.position[1], current.position[2]] }]);
        if (controls) controls.enabled = false;
      } else if (replayJson) {
        input.useReplay(replayJson as Replay);
        if (controls) controls.enabled = false;
      }
      log(`input mode: ${mode}`);
      emit();
    },
    setPipeline(id) {
      if (!registry.has(id)) throw new Error(`unknown pipeline ${id}`);
      if (id === pipelineId) {
        // R-13: with a single registered pipeline there is nothing to switch
        // to. Say so explicitly instead of silently changing a status field.
        log(`setPipeline(${id}): already active; no other pipeline registered — no-op`);
        emit();
        return;
      }
      // A real switch rebuilds the graph, executors, compiled plan and pool —
      // not just the status label. Unreachable in P3 (one pipeline), but kept
      // so setPipeline is honest if a second definition is ever registered.
      const definition = registry.get<ThreeBundle>(id);
      const nextGraph = new RenderGraph(id);
      for (const spec of definition.passes) nextGraph.register(spec);
      const issues = nextGraph.validate();
      if (issues.length > 0) {
        throw new Error(`PIPELINE_INVALID: ${issues.map((i) => `${i.code}:${i.passId}`).join(', ')}`);
      }
      graph = nextGraph;
      executors = definition.executors();
      pipelineId = id;
      compile();
      pool = new ResourcePool<unknown>();
      for (const resource of compiled?.resources ?? []) {
        pool.register(resource.signal, resource.aliasGroup, `${resource.aliasGroup}:previous`);
      }
      applyConfigUniforms();
      log(`pipeline rebuilt: ${id} (${compiled?.passes.length} passes)`);
      emit();
    },
    setDebugSignal(signal) {
      debugSignal = signal;
      emit();
    },
    setEnvironmentPreset,
    setPaused(next) { paused = next; emit(); },
    stepFrame() { stepOnce = true; },
    setAntialiasing(mode) {
      antialiasing = aaState(mode);
      applyAntialiasing();
    },
    resetCamera() {
      input.setLiveCamera(cloneCamera(defaultCamera));
      syncControls(defaultCamera);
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
    status: () => status,
    subscribe(listener) { listeners.add(listener); listener(status); return () => listeners.delete(listener); },
    dispose() {
      running = false;
      cancelAnimationFrame(raf);
      controls?.dispose();
      bundle?.dispose();
      listeners.clear();
    },
  };

  // Exposed for the headless verification harness only; the React HUD uses
  // the returned RuntimeApi directly.
  if (typeof window !== 'undefined') {
    (window as unknown as Record<string, unknown>).__P2_RUNTIME = api;
  }
  return api;
}
