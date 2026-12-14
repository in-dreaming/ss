import { Color, MathUtils, Vector3, WebGPUCoordinateSystem } from 'three/webgpu';
import { createPassSolarOrbit, visibleSolarDisk } from '../../scenes/meadow_dance/solar.mjs';
import { expandConfig, FEATURE_MATRIX_P3 } from '../contracts/index.js';
import { InputSource } from '../core/InputSource.js';
import { readRenderTargetFloat32 } from '../platform/three/readback.js';
import { evalTodLightingFromElevationCpu } from '../render/atmosphere/hillaireAtmosphere.js';
import { RenderGraph, validateCompiledPlan } from '../render/graph/RenderGraph.js';
import type { FrameContext, GraphSignal } from '../render/graph/types.js';
import { FrameTimingRecorder } from '../render/graph/timing.js';
import {
  ALPINE_WEATHER_SIGNAL, createAlpineWeatherController, createAlpineWeatherFeature,
} from '../render/features/alpineWeatherFeature.js';
import { createDeferredPipeline } from '../render/pipelines/deferredScreenSpace.js';
import { createThreeBundle, type ThreeBundle } from '../render/three/ThreeBundle.js';
import { populateQueues } from '../scene/SceneLoader.js';
import { loadPassAssets, type PassCostume, type PonytailMode } from '../scene/passAssets.js';
import { AlpineSnowHistory } from '../scene/alpineSnowHistory.js';

export interface AlpineFrame {
  weather: number;
  snow: boolean;
  seconds: number;
  flash: number;
  hour: number;
  danceSeconds: number;
  hairMode?: PonytailMode;
  cloudSea?: number;
  cloudSeaHeight?: number;
  diagnostic?: 0 | 1 | 2 | 3 | 4 | 5 | 6;
}

/** Fixed-camera host for the normal deferred pipeline. The caller owns time
 * and the canvas layout so interactive playback and reproducible captures
 * submit precisely the same graph. */
export async function createAlpinePass(canvas: HTMLCanvasElement, options: {
  dancerHead?: 'aera' | 'eve'; shot?: 'wide' | 'portrait' | 'hair'; costume?: PassCostume;
} = {}) {
  const size: [number, number] = [canvas.width, canvas.height];
  const config = expandConfig({
    inputMode: 'presentation',
    resolution: { output: size, internal: size, devicePixelRatio: 1, dynamic: false },
    lighting: { contactShadows: false, aoBackend: 'none' },
    transport: { backend: 'none' },
    reflection: { enabled: false },
    fog: { mode: 'off' },
    fsss: { variant: 'off' },
    materials: { decals: false, transmission: false, water: false, skinDiffusion: false },
    culling: { enabled: false },
    post: { taa: false, autoExposure: false },
    weather: { enabled: false },
  });
  const bundle = createThreeBundle(canvas, config);
  let loaded: Awaited<ReturnType<typeof loadPassAssets>> | undefined;
  try {
    await bundle.renderer.init();
    const device = bundle.platform.getGpuDevice();
    if (!device) throw new Error('垭口天气需要可用的 WebGPU 设备');

    const assets = await loadPassAssets(bundle.deferredMaterialAdapter, options.dancerHead, options.costume);
    loaded = assets;
    const exposureResponse = await fetch('/scenes/meadow_dance/calibration/tod-exposure.json');
    if (!exposureResponse.ok) throw new Error('垭口曝光标定读取失败');
    const exposure = await exposureResponse.json() as {sunGain: number; skyGain: number};

    bundle.scene.add(assets.group);
    populateQueues(bundle.platform, assets.items);
    bundle.camera.copy(assets.camera, false);
    bundle.camera.coordinateSystem = WebGPUCoordinateSystem;
    bundle.camera.updateProjectionMatrix();
    bundle.camera.updateMatrixWorld(true);
    bundle.setDepthScale(assets.camera.far);
    // The distant terrain already carries the reconstructed directional horizon.
    // Reserve the camera shadow map's texels for the cairn, moving skin and cloth.
    const focus = assets.anchor.toArray();
    bundle.setShadowFrustum(focus, 12, assets.sunDirection.toArray(), focus, 6);
    bundle.setMsaaSamples(0);
    bundle.setFxaaEnabled(false);
    bundle.resetHistory();

    const orbit = createPassSolarOrbit(assets.sunDirection);
    const sky = new Color();
    const neutralSky = new Color(.6, .65, .7);
    const controller = createAlpineWeatherController();
    const snowHistory = new AlpineSnowHistory();
    let groundSnow = snowHistory.at(0);
    const shot = options.shot ?? 'wide';
    const weather = createAlpineWeatherFeature(bundle.session, controller, 'ClearOpaqueHDR', assets,
      shot === 'wide' ? undefined : assets.camera);
    const pipeline = createDeferredPipeline(bundle);
    // P15 reads the weather output through the FoggedHDR -> OpaqueFogHDR
    // passthrough below. Expose that dependency explicitly for the graph's
    // lifetime analysis, which does not infer consumers from fallback chains.
    const passes = pipeline.passes.map(pass => pass.id === 'P15_TemporalOutput'
      ? { ...pass, reads: [...pass.reads, ALPINE_WEATHER_SIGNAL] }
      : pass);
    const graph = new RenderGraph(pipeline.id, [...passes, ...weather.passes], {
      localSignals: [...(pipeline.localSignals ?? []), ALPINE_WEATHER_SIGNAL],
      signalFallbacks: {
        ...pipeline.signalFallbacks,
        // The alpine volume integrates to the first photographed or rasterized
        // surface. Feed its result to temporal resolve/transparency via the same
        // semantic signal used by the ordinary medium pass.
        OpaqueFogHDR: { passthrough: ALPINE_WEATHER_SIGNAL },
      },
    });
    const issues = graph.validate();
    if (issues.length) throw new Error(issues.map(issue => issue.message).join('\n'));
    const compile = () => {
      const compiled = graph.compile(config, { matrix: FEATURE_MATRIX_P3 });
      const problems = validateCompiledPlan(compiled);
      if (problems.length) throw new Error(problems.map(issue => issue.message).join('\n'));
      for (const pass of ['P02_GBuffer', 'P10_OpaqueCompose', ...weather.passes.map(p => p.id)]) {
        if (!compiled.passes.some(p => p.id === pass)) throw new Error('垭口渲染阶段未编译 ' + pass);
      }
      return compiled;
    };
    let compiled = compile();
    const executors = new Map(pipeline.executors());
    for (const [name, execute] of weather.createExecutors()) {
      executors.set(name, ctx => {
        const weatherContext = { ...ctx, resources: bundle.session };
        weather.update?.(weatherContext);
        return execute(weatherContext);
      });
    }
    const input = new InputSource(size);
    const timing = new FrameTimingRecorder();
    const sternum = assets.dancer.group.getObjectByName('spine_04');
    const socket = assets.dancer.headSocket;
    const eyes = ['FACIAL_L_Eye','FACIAL_R_Eye'].map(name=>assets.dancer.group.getObjectByName(name));
    if (!eyes[0] || !eyes[1]) throw Error('试镜缺少眼位参考');
    const leftEye = eyes[0], rightEye = eyes[1];
    const face = new Vector3(), otherEye = new Vector3(), aim = new Vector3();
    const cameraSample = { ...assets.cameraSample };
    function updateFraming() {
      leftEye.getWorldPosition(face);
      rightEye.getWorldPosition(otherEye);
      face.lerp(otherEye,.5);
      if (shot === 'wide') return;
      // Change focal length and aim at a common Aera landmark while retaining
      // the original optical centre. The subject's BVH pose supplies the yaw.
      aim.copy(face).y -= shot === 'hair' ? .58 : .060;
      bundle.camera.up.set(0,1,0).applyQuaternion(assets.camera.quaternion);
      bundle.camera.lookAt(aim);
      const halfHeight = shot === 'hair' ? .95 : .275;
      bundle.camera.fov = MathUtils.radToDeg(2*Math.atan(halfHeight / aim.distanceTo(bundle.camera.position)));
      bundle.camera.updateProjectionMatrix();
      bundle.camera.updateMatrixWorld(true);
      cameraSample.target = aim.toArray();
      cameraSample.fovDegrees = bundle.camera.fov;
    }
    let frameIndex = 0;
    let lastPose = Number.NaN;
    let submitted = false;
    let disposed = false;
    async function render(frame: AlpineFrame) {
      if (disposed || submitted) throw new Error('垭口渲染器当前无法接收帧');
      const cloudSea = frame.cloudSea ?? 0, cloudSeaHeight = frame.cloudSeaHeight ?? .7;
      if (![frame.weather, frame.seconds, frame.flash, frame.hour, frame.danceSeconds, cloudSea, cloudSeaHeight].every(Number.isFinite)) {
        throw new Error('垭口天气与舞蹈参数必须为有限数值');
      }
      submitted = true;
      try {
        if (size[0] !== canvas.width || size[1] !== canvas.height) {
          size[0] = canvas.width;
          size[1] = canvas.height;
          bundle.resize(...size);
          input.setRenderSize(size);
          bundle.camera.aspect = assets.camera.aspect;
          bundle.camera.updateProjectionMatrix();
        }
        if (assets.dancer.dancerHead === 'eve' && frame.hairMode && assets.dancer.hairMode !== frame.hairMode) {
          assets.dancer.setHairMode(frame.hairMode);
        }
        if (lastPose !== frame.danceSeconds) {
          assets.seek(frame.danceSeconds);
          updateFraming();
          lastPose = frame.danceSeconds;
        }
        assets.updateWind(frame.seconds, .35 + .60 * MathUtils.clamp(frame.weather / 4, 0, 1));
        const solar = orbit.at(frame.hour);
        const atmosphere = evalTodLightingFromElevationCpu(solar.elevation);
        const irradiance = atmosphere.sunIntensity * visibleSolarDisk(solar.elevation) * exposure.sunGain;
        const [r, g, b] = atmosphere.fogAmbientColor;
        const luma = Math.max(.015, .2126*r + .7152*g + .0722*b);
        const skyPower = .07 + .5 * MathUtils.smoothstep(solar.elevation, -12, 12);
        sky.setRGB(r, g, b).multiplyScalar(.52/luma).lerp(neutralSky, .58)
          .multiplyScalar(skyPower / .57 * exposure.skyGain);
        const sunlight: [number, number, number] = [
          atmosphere.sunColor[0] * irradiance / Math.PI,
          atmosphere.sunColor[1] * irradiance / Math.PI,
          atmosphere.sunColor[2] * irradiance / Math.PI,
        ];
        snowHistory.setAt(frame.seconds, frame.weather, frame.snow);
        groundSnow = snowHistory.at(frame.seconds);
        assets.updateSnowDepth(groundSnow.loadMm);
        const rain = Math.min(1, Math.max(0, frame.weather - 2));
        const meltFilm = -Math.expm1(-groundSnow.meltWaterMm / .6);
        const wetness = Math.max(rain, meltFilm > .001 ? meltFilm : 0);
        const precipitationChanged = config.weather.enabled !== (wetness > 0);
        config.weather.enabled = wetness > 0;
        // The reconstructed pass is predominantly porous gravel and stone.
        // Leave a broad wet highlight instead of turning facets into mirrors.
        config.weather.wetness = .72 * wetness;
        config.weather.puddleStrength = .20 * rain;
        config.weather.rippleIntensity = .7 * rain;
        if (precipitationChanged) compiled = compile();
        // The native wet-surface kernel derives ripple phase from frameId/60.
        // Use the same clock as the drops and clouds, including when scrubbing.
        input.setDeterministicCapture(true, Math.round(Math.max(0, frame.seconds) * 60));
        controller.set({ progress: frame.weather, snow: Number(frame.snow), time: frame.seconds, cloudSea, cloudSeaHeight,
          snowLoad: groundSnow.loadMm, meltWater: groundSnow.meltWaterMm,
          flash: frame.flash, hour: frame.hour, sunDirection: solar.direction, sunColor: sunlight,
          skyColor: [sky.r, sky.g, sky.b], atmosphereTint: atmosphere.fogAmbientColor,
          diagnostic: frame.diagnostic ?? 0 });
        const context: FrameContext<ThreeBundle> = {
          frameIndex, config, resources: bundle, debugSignal: null, timing, signals: [], compiledGraph: compiled,
          history: input.sample(frameIndex).history,
          replayFrame: {
            frameIndex, simulationTime: frame.seconds, camera: cameraSample,
            lights: [{ lightId: 'alpine_sun', enabled: true, type: 'directional', position: solar.direction,
              intensity: irradiance, color: [...atmosphere.sunColor] }],
            animations: [], environment: null, environmentRevision: 0, jitterUV: [0, 0], exposureEV: 0,
            events: [], historyReset: frameIndex === 0, resetReason: frameIndex === 0 ? 'first_frame' : null,
          },
        };
        for (const pass of compiled.passes) {
          const execute = executors.get(pass.id);
          if (!execute) throw new Error('缺少垭口渲染阶段 ' + pass.id);
          await execute(context);
        }
        frameIndex++;
      } finally {
        submitted = false;
      }
    }
    return {
      render,
      snowHistory,
      duration: assets.duration,
      frameCount: assets.frameCount,
      frameTime: assets.frameTime,
      get diagnostics() {
        const point = sternum?.getWorldPosition(new Vector3()).project(bundle.camera);
        const uv = face.clone().project(bundle.camera);
        const localEyeRay = socket.worldToLocal(bundle.camera.position.clone()).sub(socket.worldToLocal(face.clone())).normalize();
        return { backend: 'WebGPU', dancerHead: assets.dancer.dancerHead, hairMode: assets.dancer.hairMode,
          costume: assets.dancer.costume, clothMode: assets.dancer.clothMode, shot,
          dancerFaceUV: [(.5+uv.x*.5),(.5-uv.y*.5)], faceForward: new Vector3(0,0,1).transformDirection(socket.matrixWorld).toArray(),
          faceYawDegrees: MathUtils.radToDeg(Math.atan2(localEyeRay.x,localEyeRay.z)),
          cameraPosition: bundle.camera.position.toArray(), cameraFovDegrees: bundle.camera.fov,
          groundSnow: { ...groundSnow }, snowRelief: { ...assets.snowCapGeometry.stats },
          adapter: device.adapterInfo.description || device.adapterInfo.architecture,
          pipeline: pipeline.id, passes: compiled.passes.map(pass => pass.id), frameCount: frameIndex,
          danceFrames: assets.frameCount, near: bundle.camera.near, far: bundle.camera.far,
          opaqueMeshes: bundle.platform.queues.opaque.length, size: [...size],
          nearTriangles: assets.nearTriangles, farTriangles: assets.farTriangles,
          projectionErrorPx: assets.projectionErrorPx, vegetationInstances: assets.vegetationInstances,
          sunDirection: [...controller.state.sunDirection],
          dancerChestUV: point ? [(point.x + 1) / 2, (1 - point.y) / 2] : null };
      },
      captureLinearHDR(signal: GraphSignal = ALPINE_WEATHER_SIGNAL) {
        return bundle.readSignalFloat32(signal);
      },
      captureSceneDepth() {
        return readRenderTargetFloat32(bundle.renderer, bundle.sceneDepth, 'SceneDepth');
      },
      dispose() {
        if (disposed) return;
        disposed = true;
        assets.dispose();
        bundle.dispose();
      },
    };
  } catch (error) {
    loaded?.dispose();
    bundle.dispose();
    throw error;
  }
}
