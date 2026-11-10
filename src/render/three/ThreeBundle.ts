// @ts-nocheck
/**
 * three r187 WebGPU adapter for the RenderGraph.
 *
 * Why @ts-nocheck: @types/three models TSL nodes with hundreds of mutually
 * incompatible generic node types (vec2/vec3/vec4/int/mat4 Node<T>). Typing a
 * full-screen shader graph against those generics produces no additional safety
 * — the real contract is the WGSL the builder emits, which is validated in a
 * real Chrome/WebGPU browser. Framework code (RenderGraph, contracts, replay,
 * timing, runtime) remains fully strict TypeScript.
 *
 * Design:
 *  - one STABLE RenderTarget per FrameSignal, so TSL texture nodes are built
 *    once and never dangle after a buffer swap;
 *  - a dedicated, also stable, history RT updated at end of frame by P18;
 *  - real ping-pong was proven separately in tools/p2/m0-spike.js (M0 go).
 *  - all scene-linear signals are HalfFloat; one explicit output transform in
 *    P17_Present (ACES + linear->sRGB) and three's own transform disabled.
 *
 * P3:
 *  - P01 real light-space shadow depth map + 3x3 PCF in P05a/P05b;
 *  - P03 velocity buffer (camera reprojection + per-object G3 motion);
 *  - P11a froxel atlas (injection + depth prefix integration);
 *  - P14 independent transparency pass with premultiplied-alpha accumulation;
 *  - MSAA on the GBuffer and contrast-guided FXAA in P17. TAA is NOT wired.
 */
import {
  BoxGeometry,
  Color,
  CustomBlending,
  DataTexture,
  DepthTexture,
  DoubleSide,
  EquirectangularReflectionMapping,
  HalfFloatType,
  LinearFilter,
  LinearSRGBColorSpace,
  Matrix4,
  Mesh,
  MeshBasicNodeMaterial,
  NoBlending,
  NoToneMapping,
  OneFactor,
  OneMinusSrcAlphaFactor,
  OrthographicCamera,
  PerspectiveCamera,
  QuadMesh,
  RGBAFormat,
  RenderTarget,
  Scene,
  SphereGeometry,
  UnsignedByteType,
  Vector2,
  Vector3,
  Vector4,
  WebGPURenderer,
} from 'three/webgpu';
import {
  abs,
  acos,
  atan,
  clamp,
  color,
  dot,
  exp,
  float,
  floor,
  fract,
  max,
  min,
  mix,
  modelViewProjection,
  mrt,
  normalView,
  normalize,
  positionView,
  pow,
  step,
  texture,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import type { FrameSignal, RendererConfig } from '../../contracts/index.js';
import type { PassExecutor } from '../graph/types.js';

/** Public handle type. three-owned fields are intentionally loose (TSL generics). */
export interface ThreeBundle {
  renderer: any;
  scene: any;
  camera: any;
  gbuffer: any;
  signals: Map<FrameSignal, { read: any; write: any; swap(): void }>;
  /** Pre-exposure temporal history (P15). */
  history: any;
  /** Dedicated GI accumulation history (P07b). Never FinalHDR. */
  giHistory: any;
  quad: any;
  uniforms: Record<string, any>;
  environmentTexture: { value: unknown };
  envTexNode: any;
  envMissTexNode: any;
  equirectUV(direction: any): any;
  setEnvironmentTexture(tex: any): void;
  signalTexture(signal: FrameSignal): any;
  swapSignal(signal: FrameSignal): any;
  debugTexture(signal: FrameSignal | null): any;
  /** P3 resources owned by the adapter. */
  shadowCamera: any;
  shadowMaterial: any;
  froxelInject: any;
  transparentObjects: any[];
  /** P3 CPU-side frame matrices + frustum setup (called by the runtime). */
  setShadowFrustum(center: [number, number, number], radius: number, lightDirection: [number, number, number]): void;
  updateFrameMatrices(): void;
  /** Read-only GPU readback used by numerical regression harnesses. */
  readSignalStats(signal: FrameSignal | 'GBuffer' | 'FroxelInject' | 'History' | 'GIHistory'): Promise<{
    signal: string; width: number; height: number;
    mean: [number, number, number, number];
    min: [number, number, number, number];
    max: [number, number, number, number];
    nanCount: number; infCount: number; zeroAlphaFraction: number;
  }>;
  setMsaaSamples(samples: number): void;
  setFxaaEnabled(enabled: boolean): void;
  resize(width: number, height: number): void;
  dispose(): void;
}

const HDR_SIGNALS = [
  'DirectDiffuseIrradiance', 'DirectSpecularRadiance', 'SourceRadiance',
  'DirectionalRadiance', 'IndirectDiffuseIrradiance', 'IndirectSpecularRadiance',
  'ReflectionSourceHDR', 'ClearOpaqueHDR', 'FogPrefix', 'FoggedHDR', 'FinalHDR',
];
const LOWRES_SIGNALS = ['AOFilteredDepth', 'ConservativeHiZ'];
/** P3 signals with dedicated (non-full-resolution) layouts. */
const SPECIAL_SIGNALS = ['ShadowDepth', 'VelocityBuffer', 'FroxelGrid', 'TransparentAccum'];

const SHADOW_MAP_SIZE = 1024;
/** Froxel atlas: 24 depth slices in an 8x3 grid of 80x45 screen tiles. */
const FROXEL_COLS = 8;
const FROXEL_ROWS = 3;
export const FROXEL_SLICES = FROXEL_COLS * FROXEL_ROWS;
const FROXEL_TILE_W = 80;
const FROXEL_TILE_H = 45;
const FROXEL_ATLAS_W = FROXEL_TILE_W * FROXEL_COLS;
const FROXEL_ATLAS_H = FROXEL_TILE_H * FROXEL_ROWS;

/** Scene-linear view depth is normalised by this shared scale (metres). */
export const DEPTH_SCALE = uniform(100);

export function setDepthScale(metres: number): void {
  DEPTH_SCALE.value = Math.max(1, metres);
}

function makeTarget(width, height, opts = {}) {
  return new RenderTarget(Math.max(1, width), Math.max(1, height), {
    count: opts.count ?? 1,
    depthBuffer: opts.depth ?? false,
    format: RGBAFormat,
    type: opts.hdr === false ? UnsignedByteType : HalfFloatType,
    minFilter: LinearFilter,
    magFilter: LinearFilter,
    generateMipmaps: false,
  });
}

/** Stable target: read and write are the same GPU texture; swap() is a no-op. */
function stableTarget(width, height, hdr = true) {
  const target = makeTarget(width, height, { hdr });
  return { read: target, write: target, swap() {} };
}

function encodeNormal(node) {
  return node.mul(0.5).add(0.5);
}
function decodeNormal(node) {
  return node.mul(2).sub(1);
}

/** Row-major extraction of a three Matrix4 (column-major `elements`). */
function matrixRows(matrix: Matrix4): Vector4[] {
  const e = matrix.elements;
  return [
    new Vector4(e[0], e[4], e[8], e[12]),
    new Vector4(e[1], e[5], e[9], e[13]),
    new Vector4(e[2], e[6], e[10], e[14]),
    new Vector4(e[3], e[7], e[11], e[15]),
  ];
}

/** IEEE 754 binary16 -> JS number (GPU readback of HalfFloat render targets). */
function decodeF16(bits: number): number {
  const sign = (bits & 0x8000) !== 0 ? -1 : 1;
  const exponent = (bits >> 10) & 0x1f;
  const mantissa = bits & 0x3ff;
  if (exponent === 0) return sign * 2 ** -14 * (mantissa / 1024);
  if (exponent === 31) return mantissa !== 0 ? Number.NaN : sign * Number.POSITIVE_INFINITY;
  return sign * 2 ** (exponent - 15) * (1 + mantissa / 1024);
}

/** ACES approximation + linear->sRGB. Exactly one output transform exists. */
function acesGamma(c) {
  const x = max(c, vec3(0));
  const aces = clamp(
    x.mul(float(2).mul(x).add(0.03))
      .div(x.mul(float(2).mul(x).add(0.59)).add(0.14)),
    vec3(0), vec3(1),
  );
  return pow(aces, vec3(1 / 2.2));
}

/**
 * @param {HTMLElement} host
 * @param {RendererConfig} config
 */
export function createThreeBundle(host: HTMLElement, config: RendererConfig): ThreeBundle {
  const width = Math.max(2, Math.floor(host.clientWidth || 960));
  const height = Math.max(2, Math.floor(host.clientHeight || 540));
  const renderer = new WebGPURenderer({ antialias: false, trackTimestamp: true });
  renderer.setPixelRatio(1);
  renderer.setSize(width, height);
  renderer.toneMapping = NoToneMapping;
  renderer.outputColorSpace = LinearSRGBColorSpace;
  host.prepend(renderer.domElement);

  const scene = new Scene();
  const camera = new PerspectiveCamera(60, width / height, 0.05, 10000);
  camera.position.set(0, 1.6, 4);
  camera.layers.set(0);

  // ---- Four-attachment GBuffer + depth ------------------------------------
  const gbuffer = makeTarget(width, height, { count: 4, depth: true, hdr: false });
  const names = ['output', 'g1', 'g2', 'g3'];
  for (let i = 0; i < 4; i += 1) gbuffer.textures[i].name = names[i];
  gbuffer.depthTexture = new DepthTexture(width, height);
  gbuffer.depthTexture.name = 'GBufferDepth';

  /** @type {Map<FrameSignal, {read: RenderTarget, write: RenderTarget, swap(): void}>} */
  const signals = new Map();
  for (const signal of HDR_SIGNALS) signals.set(signal, stableTarget(width, height, true));
  for (const signal of LOWRES_SIGNALS) {
    signals.set(signal, stableTarget(Math.ceil(width / 4), Math.ceil(height / 4), false));
  }
  // P3 dedicated layouts. The shadow map needs a real depth attachment.
  const shadowTarget = makeTarget(SHADOW_MAP_SIZE, SHADOW_MAP_SIZE, { hdr: true, depth: true });
  shadowTarget.depthTexture = new DepthTexture(SHADOW_MAP_SIZE, SHADOW_MAP_SIZE);
  shadowTarget.depthTexture.name = 'ShadowMapDepth';
  signals.set('ShadowDepth', { read: shadowTarget, write: shadowTarget, swap() {} });
  signals.set('VelocityBuffer', stableTarget(width, height, true));
  signals.set('FroxelGrid', stableTarget(FROXEL_ATLAS_W, FROXEL_ATLAS_H, true));
  signals.set('TransparentAccum', stableTarget(width, height, true));
  /** Injection atlas is an internal scratch target, not a FrameSignal. */
  const froxelInject = makeTarget(FROXEL_ATLAS_W, FROXEL_ATLAS_H, { hdr: true });
  signals.set('GBufferDepth', { read: gbuffer, write: gbuffer, swap() {} });
  const history = makeTarget(width, height, { hdr: true });
  // P07b used to read `history`, which P18 filled with FinalHDR (post-exposure,
  // post-fog, with transparency and background). Feeding a tonemapped frame back
  // into a scene-linear GI resolve is a unit error and a colour feedback path.
  // Keep a separate RT that only ever contains the resolved indirect radiance.
  const giHistory = makeTarget(width, height, { hdr: true });

  const shadowCamera = new OrthographicCamera(-10, 10, 10, -10, 0.1, 200);
  shadowCamera.layers.set(0);
  const shadowMaterial = new MeshBasicNodeMaterial();
  shadowMaterial.side = DoubleSide;

  const uniforms = {
    lightDirection: uniform(new Vector3(0.4, 0.8, 0.3).normalize()),
    /** Same light expressed in VIEW space for dot() against G1's normalView. */
    lightDirectionView: uniform(new Vector3(0.4, 0.8, 0.3).normalize()),
    lightColor: uniform(new Color(1, 0.96, 0.9)),
    lightIntensity: uniform(2.0),
    exposure: uniform(1),
    frame: uniform(0),
    jitter: uniform(new Vector2(0, 0)),
    fogDensity: uniform(0.035),
    fogColor: uniform(new Color(0.45, 0.55, 0.68)),
    giStrength: uniform(1),
    ssrStrength: uniform(1),
    fsssStrength: uniform(0.5),
    envIntensity: uniform(1),
    envRotation: uniform(0),
    resolution: uniform(new Vector2(width, height)),
    strictMiss: uniform(config.inputMode === 'strict_screen' ? 1 : 0),
    /** 0 until P18 has written a valid GI history; frame 0 must not read VRAM garbage. */
    giHistoryValid: uniform(0),
    envBackgroundOn: uniform(0),
    showBackground: uniform(1),
    envDiffuseOn: uniform(0),
    envSpecularOn: uniform(0),
    giMissFallbackOn: uniform(0),
    // ---- P3 shadow / velocity / froxel / AA uniforms -------------------
    // A Matrix4 is passed as four vec4 rows so the WGSL is a plain dot()
    // product rather than relying on mat4 uniform binding details.
    lightRow0: uniform(new Vector4(1, 0, 0, 0)),
    lightRow1: uniform(new Vector4(0, 1, 0, 0)),
    lightRow2: uniform(new Vector4(0, 0, 1, 0)),
    lightRow3: uniform(new Vector4(0, 0, 0, 1)),
    prevRow0: uniform(new Vector4(1, 0, 0, 0)),
    prevRow1: uniform(new Vector4(0, 1, 0, 0)),
    prevRow2: uniform(new Vector4(0, 0, 1, 0)),
    prevRow3: uniform(new Vector4(0, 0, 0, 1)),
    // Camera WORLD rotation rows. G1 stores a VIEW-space normal and the
    // environment map is in world space; sampling it with a view-space vector
    // made IBL rotate with the camera instead of the scene.
    camWorldRow0: uniform(new Vector4(1, 0, 0, 0)),
    camWorldRow1: uniform(new Vector4(0, 1, 0, 0)),
    camWorldRow2: uniform(new Vector4(0, 0, 1, 0)),
    camTanHalfFov: uniform(Math.tan((60 * Math.PI) / 360)),
    camAspect: uniform(width / height),
    shadowFar: uniform(200),
    shadowTexel: uniform(new Vector2(1 / SHADOW_MAP_SIZE, 1 / SHADOW_MAP_SIZE)),
    shadowBias: uniform(0.0035),
    shadowOn: uniform(config.lighting.shadowMaps ? 1 : 0),
    shadowPcf: uniform(config.lighting.shadowFilter === 'pcf' ? 1 : 0),
    fogFroxelOn: uniform(config.fog.mode === 'froxel' ? 1 : 0),
    fogMaxDistance: uniform(config.fog.maxDistanceMeters),
    fxaaOn: uniform(0),
    fxaaStrength: uniform(0.75),
    /** Display-only gain for small-valued debug signals (velocity is ~1e-3 UV). */
    debugGain: uniform(1),
    objectMotion: uniform(new Vector2(0, 0)),
  };

  // Store EXACTLY the receiver's quantity: clip.z/clip.w of the shadow
  // camera. Writing -positionView.z/far instead produced a systematic offset
  // against three r187's WebGPU orthographic projection and every surface was
  // misclassified as lit. `modelViewProjection` is the current object's clip
  // position, so P01 and P05 share one convention by construction.
  shadowMaterial.colorNode = vec4(
    clamp(modelViewProjection.z.div(modelViewProjection.w), 0, 1),
  );

  // A 1x1 black placeholder keeps the shader graph stable before an HDRI is
  // loaded; setEnvironmentTexture() only rebinds `.value`, never rebuilds WGSL.
  const placeholder = new DataTexture(new Uint8Array([0, 0, 0, 255]), 1, 1, RGBAFormat, UnsignedByteType);
  placeholder.needsUpdate = true;
  const environmentTexture = { value: /** @type {any} */ (placeholder) };
  const equirectUV = (direction) => vec2(
    atan(direction.z, direction.x).div(6.2831853).add(0.5).add(uniforms.envRotation),
    acos(clamp(direction.y, -1, 1)).div(3.14159265),
  );
  /**
   * Rotate a VIEW-space direction into WORLD space with the camera's world
   * rotation rows (w=0 so translation is dropped). The equirectangular map is
   * world-aligned; feeding it a view-space normal used to make the environment
   * lighting swim as the camera orbited.
   */
  const viewToWorldDir = (v) => normalize(vec3(
    dot(vec4(v, 0), uniforms.camWorldRow0),
    dot(vec4(v, 0), uniforms.camWorldRow1),
    dot(vec4(v, 0), uniforms.camWorldRow2),
  ));
  // Surface IBL is a first-order approximation: one sample along the surface
  // normal standing in for the irradiance hemisphere integral (doc 9.4).
  const envSurfaceDirection = viewToWorldDir(
    decodeNormal(texture(gbuffer.textures[1], uv()).rgb).add(vec3(0, 0, 0.001)),
  );
  // The visible background must follow the CAMERA RAY, not a screen-space
  // vector: the old normalize(vec3(uv*2-1, 1)) swept the HDRI's sun disc
  // across arbitrary screen positions and produced white/purple blotches.
  const envMissDirection = viewToWorldDir(vec3(
    uv().x.mul(2).sub(1).mul(uniforms.camTanHalfFov).mul(uniforms.camAspect),
    uv().y.mul(2).sub(1).mul(uniforms.camTanHalfFov),
    float(-1),
  ));
  const envTexNode = texture(placeholder, equirectUV(envSurfaceDirection));
  const envMissTexNode = texture(placeholder, equirectUV(envMissDirection));

  const quad = new QuadMesh(new MeshBasicNodeMaterial());

  const transparentObjects: any[] = [];
  const previousCameraWorld = new Matrix4().copy(camera.matrixWorld);
  const scratch = new Matrix4();

  const bundle = {
    renderer, scene, camera, gbuffer, signals, history, giHistory, quad, uniforms, environmentTexture,
    envTexNode, envMissTexNode, equirectUV, shadowCamera, shadowMaterial, froxelInject,
    transparentObjects,
    setEnvironmentTexture(tex) {
      environmentTexture.value = tex;
      envTexNode.value = tex;
      envMissTexNode.value = tex;
      if (tex) tex.mapping = EquirectangularReflectionMapping;
    },
    signalTexture(signal) {
      const entry = signals.get(signal);
      if (!entry) throw new Error(`no render target for ${signal}`);
      return entry.read;
    },
    swapSignal(signal) {
      const entry = signals.get(signal);
      if (!entry) throw new Error(`no render target for ${signal}`);
      entry.swap();
      return entry.read;
    },
    debugTexture(signal) {
      if (signal === null) return signals.get('FinalHDR').read;
      return signals.get(signal)?.read ?? gbuffer;
    },
    /** Fit an orthographic light frustum around the scene bounds. */
    setShadowFrustum(center, radius, lightDirection) {
      const c = new Vector3(...center);
      const dir = new Vector3(...lightDirection).normalize();
      const r = Math.max(1, radius * 1.15);
      const far = r * 4;
      shadowCamera.left = -r;
      shadowCamera.right = r;
      shadowCamera.top = r;
      shadowCamera.bottom = -r;
      shadowCamera.near = 0.01;
      shadowCamera.far = far;
      shadowCamera.position.copy(c).addScaledVector(dir, far * 0.5);
      shadowCamera.lookAt(c);
      shadowCamera.updateMatrixWorld(true);
      shadowCamera.updateProjectionMatrix();
      uniforms.shadowFar.value = far;
      uniforms.lightDirection.value = dir;
    },
    /**
     * Compute the light-space and previous-frame matrices in VIEW space:
     *   lightRows = shadowProjection * shadowView * cameraWorld
     *   prevRows  = cameraProjection * inverse(previousCameraWorld) * cameraWorld
     * so a reconstructed current view-space position can be transformed by
     * plain vec4 dot products in WGSL.
     */
    updateFrameMatrices() {
      camera.updateMatrixWorld(true);
      const lightVP = scratch
        .multiplyMatrices(shadowCamera.projectionMatrix, shadowCamera.matrixWorldInverse)
        .multiply(camera.matrixWorld)
        .clone();
      const rows = matrixRows(lightVP);
      uniforms.lightRow0.value = rows[0];
      uniforms.lightRow1.value = rows[1];
      uniforms.lightRow2.value = rows[2];
      uniforms.lightRow3.value = rows[3];

      const prevView = new Matrix4().copy(previousCameraWorld).invert();
      const prevVP = new Matrix4()
        .multiplyMatrices(camera.projectionMatrix, prevView)
        .multiply(camera.matrixWorld);
      const prevRows = matrixRows(prevVP);
      uniforms.prevRow0.value = prevRows[0];
      uniforms.prevRow1.value = prevRows[1];
      uniforms.prevRow2.value = prevRows[2];
      uniforms.prevRow3.value = prevRows[3];
      previousCameraWorld.copy(camera.matrixWorld);

      // World rotation rows for view->world environment directions.
      const worldRows = matrixRows(camera.matrixWorld);
      uniforms.camWorldRow0.value = worldRows[0];
      uniforms.camWorldRow1.value = worldRows[1];
      uniforms.camWorldRow2.value = worldRows[2];

      // P05a/P05b dot() a VIEW-space GBuffer normal with the light vector.
      // Keep the replay's WORLD-space value intact (it is also used by the
      // shadow frustum) and expose a separate view-space copy, recomputed from
      // scratch each frame so a missing replay light cannot accumulate rotations.
      const viewOfCamera = new Matrix4().copy(camera.matrixWorld).invert();
      uniforms.lightDirectionView.value = uniforms.lightDirection.value
        .clone()
        .transformDirection(viewOfCamera);

      uniforms.camTanHalfFov.value = Math.tan((camera.fov * Math.PI) / 360);
      uniforms.camAspect.value = camera.aspect;
    },
    /**
     * Copy a render target back to the CPU and reduce it to compact statistics.
     * UNORM8 targets are normalised to 0..1 so GBuffer depth and HDR
     * transmittance are comparable. This is intentionally read-only: no
     * renderer state (clear colour, target, material) is changed.
     */
    async readSignalStats(signal) {
      const target = signal === 'GBuffer' ? gbuffer
        : signal === 'FroxelInject' ? froxelInject
          : signal === 'History' ? history
            : signal === 'GIHistory' ? giHistory
              : signals.get(signal)?.read;
      if (!target) throw new Error(`no render target for ${signal}`);
      const w = target.width;
      const h = target.height;
      const buffer = await renderer.readRenderTargetPixelsAsync(target, 0, 0, w, h, 0);
      const isHalf = target.textures[0].type === HalfFloatType;
      const f16 = isHalf && ArrayBuffer.isView(buffer)
        ? new Uint16Array(buffer.buffer, buffer.byteOffset, buffer.length)
        : null;
      const u8 = !isHalf && ArrayBuffer.isView(buffer)
        ? new Uint8Array(buffer.buffer, buffer.byteOffset, buffer.length)
        : null;
      const mean = [0, 0, 0, 0];
      const lo = [Infinity, Infinity, Infinity, Infinity];
      const hi = [-Infinity, -Infinity, -Infinity, -Infinity];
      let nanCount = 0;
      let infCount = 0;
      let zeroAlpha = 0;
      const pixels = w * h;
      for (let i = 0; i < pixels; i += 1) {
        for (let c = 0; c < 4; c += 1) {
          const k = i * 4 + c;
          let v = 0;
          if (f16) v = decodeF16(f16[k]);
          else if (u8) v = u8[k] / 255;
          if (Number.isNaN(v)) { nanCount += 1; continue; }
          if (!Number.isFinite(v)) { infCount += 1; continue; }
          mean[c] += v;
          if (v < lo[c]) lo[c] = v;
          if (v > hi[c]) hi[c] = v;
          if (c === 3 && v === 0) zeroAlpha += 1;
        }
      }
      const round = (x) => Math.round(x * 100000) / 100000;
      return {
        signal, width: w, height: h,
        mean: mean.map((v) => round(v / pixels)),
        min: lo.map(round),
        max: hi.map(round),
        nanCount, infCount,
        zeroAlphaFraction: round(zeroAlpha / pixels),
      };
    },
    setMsaaSamples(samples) {
      // WebGPUUtils.getSampleCount clamps to 1 or 4; exposing anything else
      // would silently lie about the active MSAA level.
      gbuffer.samples = samples >= 4 ? 4 : 0;
    },
    setFxaaEnabled(enabled) {
      uniforms.fxaaOn.value = enabled ? 1 : 0;
    },
    resize(nextWidth, nextHeight) {
      const w = Math.max(2, Math.floor(nextWidth));
      const h = Math.max(2, Math.floor(nextHeight));
      if (renderer.domElement.width === w && renderer.domElement.height === h) return;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
      gbuffer.setSize(w, h);
      for (const [signal, entry] of signals) {
        if (signal === 'GBufferDepth' || SPECIAL_SIGNALS.includes(signal)) continue;
        const quarter = LOWRES_SIGNALS.includes(signal);
        entry.read.setSize(quarter ? Math.ceil(w / 4) : w, quarter ? Math.ceil(h / 4) : h);
      }
      for (const signal of ['VelocityBuffer', 'TransparentAccum']) {
        signals.get(signal).read.setSize(w, h);
      }
      history.setSize(w, h);
      giHistory.setSize(w, h);
      uniforms.resolution.value = new Vector2(w, h);
      uniforms.camAspect.value = w / h;
    },
    dispose() {
      for (const entry of signals.values()) entry.read.dispose();
      froxelInject.dispose();
      gbuffer.dispose();
      history.dispose();
      giHistory.dispose();
      renderer.dispose();
    },
  };
  return bundle;
}

/**
 * Unlit four-MRT GBuffer material (doc 4.3 / P02).
 * G0 albedo+depth, G1 encoded view normal+roughness, G2 emissive+metallic,
 * G3 motion+flags. No direct lighting here.
 */
export function createGBufferMaterial(options: Record<string, unknown> = {}): any {
  const material = new MeshBasicNodeMaterial();
  const base = options.map
    ? texture(options.map, uv())
    : color(options.baseColor ?? new Color(0.8, 0.8, 0.8));
  const roughness = uniform(options.roughness ?? 0.8);
  const metallic = uniform(options.metalness ?? options.metallic ?? 0);
  const emissive = uniform(options.emissive ?? new Color(0, 0, 0));
  const motion = uniform(options.motion ?? new Vector2(0, 0));
  const flags = uniform(options.flags ?? 0);
  const linearDepth = clamp(positionView.z.mul(-1).div(DEPTH_SCALE), 0, 1);
  material.mrtNode = mrt({
    output: vec4(base.rgb, linearDepth),
    g1: vec4(encodeNormal(normalView), roughness),
    g2: vec4(emissive, metallic),
    g3: vec4(motion, flags, 1),
  });
  if (options.alphaTest !== undefined && options.alphaTest > 0 && options.map) {
    material.alphaTest = options.alphaTest;
    material.alphaTestNode = texture(options.map, uv()).a;
  }
  material.depthWrite = true;
  return material;
}

/**
 * P3 independent transparency pass material. Premultiplied-alpha "over"
 * accumulation, so P15 compositing is `accum.rgb + opaque * (1 - accum.a)`.
 */
export function createTransparentMaterial(options: Record<string, unknown> = {}): any {
  const material = new MeshBasicNodeMaterial();
  const base = options.map
    ? texture(options.map, uv())
    : color(options.baseColor ?? new Color(0.8, 0.8, 0.8));
  const alpha = uniform(options.opacity ?? 0.55);
  material.colorNode = vec4(base.rgb.mul(alpha), alpha);
  material.transparent = true;
  material.depthWrite = false;
  material.side = DoubleSide;
  material.blending = CustomBlending;
  material.blendSrc = OneFactor;
  material.blendDst = OneMinusSrcAlphaFactor;
  material.blendSrcAlpha = OneFactor;
  material.blendDstAlpha = OneMinusSrcAlphaFactor;
  if (options.alphaTest !== undefined && options.alphaTest > 0 && options.map) {
    material.alphaTest = options.alphaTest;
    material.alphaTestNode = texture(options.map, uv()).a;
  }
  return material;
}

/** Procedural T01 colour-bounce room (doc 14.1). Deterministic, no asset load. */
export function buildProceduralRoom(): { scene: any; animated: any[]; transparent: any[] } {
  const room = new Scene();
  const animated = [];
  const transparent = [];
  const add = (geometry, position, options) => {
    const mesh = new Mesh(geometry, createGBufferMaterial(options));
    mesh.position.set(...position);
    room.add(mesh);
    return mesh;
  };
  const box = (w, h, d) => new BoxGeometry(w, h, d);
  add(box(4, 3, 0.08), [0, 1.5, -2], { baseColor: new Color(0.85, 0.85, 0.85) });
  add(box(4, 0.08, 4), [0, 0, 0], { baseColor: new Color(0.8, 0.8, 0.8) });
  add(box(0.08, 3, 4), [-2, 1.5, 0], { baseColor: new Color(0.85, 0.12, 0.12) });
  add(box(0.08, 3, 4), [2, 1.5, 0], { baseColor: new Color(0.1, 0.75, 0.2) });
  add(box(4, 0.08, 4), [0, 3, 0], { baseColor: new Color(0.72, 0.72, 0.72) });
  add(new SphereGeometry(0.55, 32, 24), [-0.55, 0.62, -0.35], {
    baseColor: new Color(0.9, 0.9, 0.92), roughness: 0.12, metallic: 1,
  });
  add(box(0.08, 1.6, 1.4), [0.9, 0.8, -0.7], { baseColor: new Color(0.8, 0.8, 0.78) });
  // P3: a genuinely transparent panel, rendered by P14 not by P02.
  const panel = new Mesh(
    box(1.1, 1.2, 0.03),
    createTransparentMaterial({ baseColor: new Color(0.5, 0.7, 0.9), opacity: 0.45 }),
  );
  panel.position.set(-1.2, 1.1, 0.4);
  panel.layers.set(1);
  room.add(panel);
  transparent.push(panel);
  const emissive = add(box(1.2, 0.7, 0.04), [0, 1.9, -1.85], {
    baseColor: new Color(1, 1, 1), emissive: new Color(3.2, 3.0, 2.7), flags: 2,
  });
  animated.push(emissive);
  return { scene: room, animated, transparent };
}

/** Build a fullscreen material once; its texture nodes stay stable. */
function makeFullscreenMaterial(build) {
  const material = new MeshBasicNodeMaterial();
  material.depthTest = false;
  material.depthWrite = false;
  /**
   * three r187 NodeMaterial.setupDiffuseColor() forces `diffuseColor.a = 1`
   * whenever NodeBuilder.isOpaque() is true (transparent===false &&
   * blending===NormalBlending). Every fullscreen pass here stores a REAL
   * quantity in alpha: FogPrefix transmittance, FroxelGrid transmittance,
   * injection scatter.b, SSR confidence, GBuffer velocity etc. With the
   * default blending those channels silently became 1.0, which destroyed
   * Beer-Lambert extinction and inflated the froxel blue scatter ~10x.
   * NoBlending replaces the destination (no alpha blend) and makes
   * isOpaque() false, so the authored alpha is written verbatim.
   */
  material.blending = NoBlending;
  material.colorNode = build();
  return material;
}

function sample(bundle, signal) {
  return texture(bundle.signalTexture(signal).textures[0], uv());
}

function gbufferSample(bundle, index) {
  return texture(bundle.gbuffer.textures[index], uv());
}

function writePass(bundle, signal, build) {
  const material = makeFullscreenMaterial(build);
  return () => {
    const entry = bundle.signals.get(signal);
    bundle.quad.material = material;
    bundle.renderer.setRenderTarget(entry.write);
    bundle.quad.render(bundle.renderer);
    bundle.renderer.setRenderTarget(null);
    entry.swap();
  };
}

/** Reconstruct positive view-space Z and a view-space position from G0.a. */
function viewPosition(bundle) {
  const z = clamp(gbufferSample(bundle, 0).a, 0, 1).mul(DEPTH_SCALE);
  const ndc = uv().mul(2).sub(1);
  return {
    z,
    position: vec4(
      ndc.x.mul(bundle.uniforms.camTanHalfFov).mul(bundle.uniforms.camAspect).mul(z),
      ndc.y.mul(bundle.uniforms.camTanHalfFov).mul(z),
      z.mul(-1),
      1,
    ),
  };
}

function dotRows(u, position, prefix) {
  return vec4(
    dot(u[`${prefix}Row0`], position),
    dot(u[`${prefix}Row1`], position),
    dot(u[`${prefix}Row2`], position),
    dot(u[`${prefix}Row3`], position),
  );
}

/** Every executor performs real GPU work. Fusion follows doc 5.1. */
export function createDeferredExecutors(bundle: ThreeBundle): Map<string, PassExecutor<ThreeBundle>> {
  const u = bundle.uniforms;
  const executors = new Map<string, PassExecutor<ThreeBundle>>();
  let taaEnabled = true;

  // P17 and P18 materials are built once. The present material keeps direct
  // handles on its source texture nodes so the debug view can rebind `.value`
  // without rebuilding the shader graph.
  const presentSource0 = bundle.signalTexture('FinalHDR').textures[0];
  const fxaaTexel = vec2(1, 1).div(u.resolution);
  const fxaaNodes = [
    texture(presentSource0, uv()),
    texture(presentSource0, uv().add(vec2(-1, 0).mul(fxaaTexel))),
    texture(presentSource0, uv().add(vec2(1, 0).mul(fxaaTexel))),
    texture(presentSource0, uv().add(vec2(0, -1).mul(fxaaTexel))),
    texture(presentSource0, uv().add(vec2(0, 1).mul(fxaaTexel))),
  ];
  const sceneDepth = texture(bundle.gbuffer.textures[0], uv()).a;
  /**
   * G0.a is BOTH normalised view depth AND the sky sentinel. P02 now clears
   * alpha to 0, so sky = 0 and every fullscreen lighting pass must early-out
   * there. Depth values are >= 1/DEPTH_SCALE for any real surface, so the
   * 1e5 gain saturates to 1 without clipping near geometry.
   */
  const geometryMask = clamp(sceneDepth.mul(100000), 0, 1);
  /** Defence in depth against a runtime bypass of the strict_screen guard. */
  const envAllowed = float(1).sub(u.strictMiss);
  // The visible background is an HDR radiance field and must go through the
  // SAME exposure as the scene. P15 applies exposure to geometry; skipping it
  // here made the sky jump whenever exposureEV or the replay exposure changed.
  const skyLdr = acesGamma(
    max(bundle.envMissTexNode.rgb.mul(u.envIntensity).mul(u.exposure), vec3(0)),
  );
  // The visible background is its OWN channel (doc 4.2 / 9.4). Apply it after
  // the single output transform so both the plain and FXAA paths keep the sky.
  const withBackground = (c) => mix(
    c,
    mix(c, skyLdr, u.envBackgroundOn),
    float(1).sub(geometryMask).mul(u.showBackground),
  );
  // Contrast-guided 5-tap edge blur. Each tap goes through the SAME single
  // output transform, so FXAA operates on display-referred values as it should.
  const taps = fxaaNodes.map((node) => acesGamma(node.rgb.mul(u.debugGain)));
  const luma = (c) => dot(c, vec3(0.299, 0.587, 0.114));
  const lumaMin = min(min(luma(taps[1]), luma(taps[2])), min(luma(taps[3]), luma(taps[4])));
  const lumaMax = max(max(luma(taps[1]), luma(taps[2])), max(luma(taps[3]), luma(taps[4])));
  const contrast = lumaMax.sub(lumaMin);
  const blurred = taps[1].add(taps[2]).add(taps[3]).add(taps[4]).add(taps[0]).div(5);
  const edge = clamp(contrast.mul(4).mul(u.fxaaStrength), 0, 1).mul(step(0.02, contrast));
  const plainLdr = withBackground(taps[0]);
  const fxaaLdr = withBackground(mix(taps[0], blurred, edge));
  const debugPresentMaterial = makeFullscreenMaterial(() => vec4(mix(plainLdr, fxaaLdr, u.fxaaOn), 1));
  // Both histories are PRE-exposure scene-linear radiance. Copying FinalHDR
  // would feed tonemapped/exposed values back into the next frame's resolve.
  const historyMaterial = makeFullscreenMaterial(
    () => texture(bundle.signalTexture('FoggedHDR').textures[0], uv()).rgb,
  );
  const giHistoryMaterial = makeFullscreenMaterial(
    () => texture(bundle.signalTexture('IndirectDiffuseIrradiance').textures[0], uv()).rgb,
  );

  // Shadow PCF is shared by P05a and P05b.
  function shadowVisibility() {
    const { position } = viewPosition(bundle);
    const clip = dotRows(u, position, 'light');
    // Sky pixels reconstruct to the camera origin, whose shadow clip.w can be
    // 0. A raw divide would emit Inf/NaN, and NaN * geometryMask is still NaN —
    // that contaminated neighbouring taps in GI/SSR. Guard the divisor before
    // any downstream multiply (`inside` also rejects the degenerate case).
    const safeW = mix(float(0.0001), clip.w, step(float(0.0001), abs(clip.w)));
    const ndc = clip.xyz.div(safeW);
    const sUV = vec2(ndc.x.mul(0.5).add(0.5), ndc.y.mul(0.5).add(0.5));
    const inside = step(0, sUV.x).mul(step(sUV.x, 1))
      .mul(step(0, sUV.y)).mul(step(sUV.y, 1))
      .mul(step(0, ndc.z)).mul(step(ndc.z, 1));
    const receiver = ndc.z.sub(u.shadowBias);
    const shadowTex = bundle.signalTexture('ShadowDepth').textures[0];
    // Unrolled 3x3 PCF. A nested TSL Loop does not accumulate into an outer
    // toVar() reliably in three r187's WGSL backend, so the nine taps are
    // emitted explicitly. `shadowPcf` masks the outer eight for hard shadows.
    const offsets = [
      [-1, -1], [0, -1], [1, -1],
      [-1, 0], [0, 0], [1, 0],
      [-1, 1], [0, 1], [1, 1],
    ];
    let lit = float(0);
    for (const [ox, oy] of offsets) {
      const outer = (ox === 0 && oy === 0) ? 0 : 1;
      const weight = mix(float(1 - outer), float(1), u.shadowPcf);
      const d = texture(shadowTex, sUV.add(vec2(ox, oy).mul(u.shadowTexel))).r;
      lit = lit.add(step(receiver, d).mul(weight));
    }
    const denom = mix(float(1), float(9), u.shadowPcf);
    const filtered = clamp(lit.div(denom), 0, 1);
    return mix(float(1), mix(float(1), filtered, inside), u.shadowOn);
  }

  // ---- P00 Update: uniforms + frame matrices ------------------------------
  executors.set('P00_Update', (ctx) => {
    taaEnabled = ctx.config.post.taa;
    u.frame.value = ctx.frameIndex;
    u.jitter.value = new Vector2(ctx.history.jitterUV[0], ctx.history.jitterUV[1]);
    u.exposure.value = ctx.history.exposureScale;
    u.strictMiss.value = ctx.config.inputMode === 'strict_screen' ? 1 : 0;
    u.giStrength.value = ctx.config.transport.backend === 'none' ? 0 : ctx.config.transport.scale * 2;
    u.ssrStrength.value = ctx.config.reflection.enabled ? ctx.config.reflection.scale * 2 : 0;
    u.fsssStrength.value = ctx.config.fsss.enabled ? ctx.config.fsss.strength : 0;
    u.fogDensity.value = ctx.config.fog.mode === 'off' ? 0 : 0.035;
    u.fogFroxelOn.value = ctx.config.fog.mode === 'froxel' ? 1 : 0;
    u.fogMaxDistance.value = ctx.config.fog.maxDistanceMeters;
    u.shadowOn.value = ctx.config.lighting.shadowMaps ? 1 : 0;
    u.shadowPcf.value = ctx.config.lighting.shadowFilter === 'pcf' ? 1 : 0;
    const light = ctx.replayFrame?.lights.find((entry) => entry.enabled);
    if (light) {
      u.lightIntensity.value = light.intensity;
      u.lightColor.value = new Color(...light.color);
      u.lightDirection.value = new Vector3(...light.position).normalize();
    }
    const channels = ctx.replayFrame?.environment?.channels ?? null;
    // Runtime-boundary enforcement. The contract layer already rejects an IBL
    // in strict_screen, but a hand-built FrameContext or a live-mode override
    // must not be able to smuggle environment radiance into a strict result.
    const strict = ctx.config.inputMode === 'strict_screen';
    u.envBackgroundOn.value = channels?.background ? 1 : 0;
    u.envDiffuseOn.value = !strict && channels?.diffuseIrradiance
      && ctx.config.lighting.environmentDiffuse ? 1 : 0;
    u.envSpecularOn.value = !strict && channels?.specularRadiance
      && ctx.config.lighting.environmentSpecular
      && ctx.config.reflection.fallback !== 'none' ? 1 : 0;
    u.giMissFallbackOn.value = !strict && channels?.giMissFallback ? 1 : 0;
    if (ctx.replayFrame?.environment) {
      u.envIntensity.value = ctx.replayFrame.environment.intensity;
      u.envRotation.value = ctx.replayFrame.environment.rotationRadians;
      u.exposure.value *= 2 ** ctx.replayFrame.environment.exposureEV;
    }
    bundle.camera.layers.set(0);
    bundle.updateFrameMatrices();
  });

  // ---- P01 ShadowDepth: real light-space depth map -------------------------
  // three r187's WebGPU renderer does NOT honour `scene.overrideMaterial` for
  // NodeMaterials (the shadow map silently contained the GBuffer albedo).
  // Swap each mesh's material explicitly and restore it after the render.
  executors.set('P01_Shadow', () => {
    const restore: Array<[any, any]> = [];
    bundle.scene.traverse((object: any) => {
      if (!object.isMesh) return;
      restore.push([object, object.material]);
      object.material = bundle.shadowMaterial;
    });
    bundle.camera.layers.set(0);
    bundle.shadowCamera.layers.set(0);
    bundle.renderer.setRenderTarget(bundle.signalTexture('ShadowDepth'));
    bundle.renderer.setClearColor(new Color(1, 1, 1), 1);
    bundle.renderer.clear();
    bundle.renderer.render(bundle.scene, bundle.shadowCamera);
    bundle.renderer.setRenderTarget(null);
    for (const [object, material] of restore) object.material = material;
  });

  // ---- P02 GBuffer (opaque layer only) ------------------------------------
  executors.set('P02_GBuffer', () => {
    bundle.camera.layers.set(0);
    bundle.renderer.setRenderTarget(bundle.gbuffer);
    bundle.renderer.setClearColor(new Color(0, 0, 0), 0);
    bundle.renderer.clear();
    bundle.renderer.render(bundle.scene, bundle.camera);
    bundle.renderer.setRenderTarget(null);
  });

  // ---- P03 VelocityBuffer: reprojection + per-object G3 motion ------------
  executors.set('P03_Velocity', writePass(bundle, 'VelocityBuffer', () => {
    const { position } = viewPosition(bundle);
    const clip = dotRows(u, position, 'prev');
    // Same degenerate-divisor guard as shadowVisibility(): at the camera origin
    // the previous view-space w is 0. Without it velocity becomes Inf/NaN and
    // P15 reprojects the whole frame from an undefined UV.
    const safeW = mix(float(0.0001), clip.w, step(float(0.0001), abs(clip.w)));
    const prevNdc = clip.xyz.div(safeW);
    const prevUV = vec2(prevNdc.x.mul(0.5).add(0.5), prevNdc.y.mul(0.5).add(0.5));
    const cameraMotion = uv().sub(prevUV);
    const objectMotion = gbufferSample(bundle, 3).rg.mul(2).sub(1).mul(0.02);
    const valid = step(0, clip.w).mul(step(0, prevUV.x)).mul(step(prevUV.x, 1))
      .mul(step(0, prevUV.y)).mul(step(prevUV.y, 1));
    // Sky has no surface and no velocity. Multiplying here (after the finite
    // guard) keeps the temporal reprojection at uv() for background pixels.
    return vec4(cameraMotion.mul(valid).add(objectMotion).mul(geometryMask), 0, 1);
  }));

  // ---- P04a AOFilteredDepth ------------------------------------------------
  executors.set('P04a_AODepth', writePass(bundle, 'AOFilteredDepth', () => {
    const depth = gbufferSample(bundle, 0).a;
    return vec4(depth, depth, depth, 1);
  }));

  // ---- P04b ConservativeHiZ -----------------------------------------------
  executors.set('P04b_HiZ', writePass(bundle, 'ConservativeHiZ', () => {
    // NOTE: `-node.x` is a JS unary minus on a TSL node object and silently
    // becomes NaN in the generated WGSL. Always use `.mul(-1)` on the node.
    const texel = vec2(4, 4).div(u.resolution);
    const nx = texel.x.mul(-1);
    const ny = texel.y.mul(-1);
    const d0 = texture(bundle.gbuffer.textures[0], uv().add(vec2(texel.x, texel.y))).a;
    const d1 = texture(bundle.gbuffer.textures[0], uv().add(vec2(nx, texel.y))).a;
    const d2 = texture(bundle.gbuffer.textures[0], uv().add(vec2(texel.x, ny))).a;
    const d3 = texture(bundle.gbuffer.textures[0], uv().add(vec2(nx, ny))).a;
    const hi = max(max(d0, d1), max(d2, d3));
    return vec4(hi, hi, hi, 1);
  }));

  // ---- P05a Direct diffuse (pure metal => no Lambert) + shadow PCF --------
  executors.set('P05a_DirectDiffuse', writePass(bundle, 'DirectDiffuseIrradiance', () => {
    const albedo = gbufferSample(bundle, 0).rgb;
    const n = normalize(decodeNormal(gbufferSample(bundle, 1).rgb));
    const metallic = gbufferSample(bundle, 2).a;
    const ndl = max(dot(n, normalize(u.lightDirectionView)), 0);
    // The replay's `intensity` is an IRRADIANCE (E). A Lambertian BRDF emits
    // L = albedo/pi * E * NdotL. Omitting the 1/pi put a 0.85-albedo wall at
    // L~2.5, deep in ACES's shoulder: every surface clipped to near-white and
    // toggling IBL/GI became invisible. This is an energy-unit fix, not an
    // exposure fudge (the fixed replay stays at exposureEV 0).
    const diffuse = albedo.mul(u.lightColor).mul(u.lightIntensity).mul(ndl)
      .mul(float(1).sub(metallic)).div(Math.PI);
    // Sky pixels carry no surface: never let direct light leak into them or
    // into the GI source that samples this buffer.
    return max(vec4(diffuse.mul(shadowVisibility()).mul(geometryMask), 1), vec4(0));
  }));

  // ---- P05b Direct specular + shadow PCF ----------------------------------
  executors.set('P05b_DirectSpecular', writePass(bundle, 'DirectSpecularRadiance', () => {
    const n = normalize(decodeNormal(gbufferSample(bundle, 1).rgb));
    const roughness = gbufferSample(bundle, 1).a;
    const metallic = gbufferSample(bundle, 2).a;
    const l = normalize(u.lightDirectionView);
    // In view space the eye looks down -Z, so the view vector at the centre of
    // the frame is +Z; this is the same space as G1's normalView.
    const h = normalize(l.add(vec3(0, 0, 1)));
    const specPower = pow(float(2).div(max(roughness.mul(roughness), 0.02)), 2);
    const spec = pow(max(dot(n, h), 0), specPower).mul(mix(0.04, 1, metallic));
    // Same irradiance->radiance convention as P05a. A full lobe normalisation
    // (p+2)/2pi would need prefiltered BRDF integration; 1/pi is the
    // conservative common scale that keeps specular in ACES's linear region.
    return max(vec4(u.lightColor, 1).mul(spec).mul(u.lightIntensity).div(Math.PI)
      .mul(shadowVisibility()).mul(geometryMask), vec4(0));
  }));

  // ---- P06 SourceRadiance --------------------------------------------------
  executors.set('P06_Source', writePass(bundle, 'SourceRadiance', () => {
    const direct = sample(bundle, 'DirectDiffuseIrradiance').rgb;
    const emission = gbufferSample(bundle, 2).rgb;
    const aoDepth = sample(bundle, 'AOFilteredDepth').r;
    const occlusion = clamp(float(1).sub(aoDepth.mul(0.15)), 0, 1);
    return max(vec4(direct.add(emission).mul(occlusion).mul(geometryMask), 1), vec4(0));
  }));

  // ---- P07a Transport ------------------------------------------------------
  executors.set('P07a_Transport', writePass(bundle, 'DirectionalRadiance', () => {
    const n = normalize(decodeNormal(gbufferSample(bundle, 1).rgb));
    const depth = sample(bundle, 'AOFilteredDepth').r;
    const radius = clamp(float(0.03).add(depth.mul(0.02)), 0.01, 0.08);
    // Eight golden-angle taps unrolled at build time. A TSL Loop with an outer
    // toVar() accumulator silently yields zero on this WGSL backend.
    let accum = vec3(0, 0, 0);
    let missFraction = float(0);
    for (let i = 0; i < 8; i += 1) {
      const angle = i * 2.399963;
      const r = radius.mul(Math.sqrt((i + 1) / 8));
      const offset = vec2(Math.cos(angle), Math.sin(angle)).mul(r);
      const tapDepth = texture(bundle.signalTexture('AOFilteredDepth').textures[0], uv().add(offset)).r;
      const tapN = normalize(decodeNormal(texture(bundle.gbuffer.textures[1], uv().add(offset)).rgb));
      const weight = clamp(float(1).sub(abs(tapDepth.sub(depth)).mul(40)), 0, 1)
        .mul(clamp(dot(n, tapN), 0.1, 1));
      const radiance = texture(bundle.signalTexture('SourceRadiance').textures[0], uv().add(offset)).rgb;
      accum = accum.add(radiance.mul(weight));
      // A tap with no depth behind it is a MISS into the environment. Only
      // those rays may use the HDRI fallback. The old code added the same
      // environment term to EVERY pixel (including a fully enclosed room),
      // which was the dominant wash-out in presentation mode.
      missFraction = missFraction.add(float(1).sub(step(float(0.0001), tapDepth)));
    }
    const gi = accum.div(8).mul(u.giStrength);
    // A single equirect texel is a RADIANCE sample, not a hemisphere irradiance
    // integral. gradient_sky's sun disc is ~48, which used to swamp the whole
    // GI field and wash out every albedo detail. Reinhard-limit the miss term
    // into [0,1) so it stays a bounded boundary condition (doc 9.4).
    const envMissRaw = max(bundle.envMissTexNode.rgb.mul(u.envIntensity), vec3(0));
    const envMiss = envMissRaw.div(vec3(1).add(envMissRaw));
    const miss = envMiss.mul(u.giMissFallbackOn).mul(envAllowed).mul(missFraction.div(8));
    return max(vec4(gi.add(miss).mul(geometryMask), 1), vec4(0));
  }));

  // ---- P07b DiffuseResolve -------------------------------------------------
  executors.set('P07b_DiffuseResolve', writePass(bundle, 'IndirectDiffuseIrradiance', () => {
    const noisy = sample(bundle, 'DirectionalRadiance').rgb;
    // GI history is the PREVIOUS resolved indirect radiance, not the presented
    // frame. P18 maintains giHistory; frame 0 has no valid history yet.
    const previous = texture(bundle.giHistory.textures[0], uv()).rgb;
    const historyWeight = clamp(u.giStrength.mul(0.35), 0, 0.6).mul(u.giHistoryValid);
    return max(vec4(mix(noisy, previous, historyWeight).mul(geometryMask), 1), vec4(0));
  }));

  // ---- P07c ReflectionSourceHDR -------------------------------------------
  executors.set('P07c_ReflectionSource', writePass(bundle, 'ReflectionSourceHDR', () => {
    const direct = sample(bundle, 'DirectDiffuseIrradiance').rgb;
    const spec = sample(bundle, 'DirectSpecularRadiance').rgb;
    const gi = sample(bundle, 'IndirectDiffuseIrradiance').rgb;
    const albedo = gbufferSample(bundle, 0).rgb;
    const metallic = gbufferSample(bundle, 2).a;
    const emission = gbufferSample(bundle, 2).rgb;
    // Mirror P10's material weighting so SSR samples the same outgoing
    // radiance as the opaque composite. Previously the raw incoming GI was
    // added unchecked, making reflection sources brighter than the scene.
    const indirect = gi.mul(albedo).mul(float(1).sub(metallic));
    return max(vec4(direct.add(spec).add(indirect).add(emission).mul(geometryMask), 1), vec4(0));
  }));

  // ---- P08 Specular --------------------------------------------------------
  executors.set('P08_Specular', writePass(bundle, 'IndirectSpecularRadiance', () => {
    const n = normalize(decodeNormal(gbufferSample(bundle, 1).rgb));
    const roughness = gbufferSample(bundle, 1).a;
    const metallic = gbufferSample(bundle, 2).a;
    const depth = sample(bundle, 'AOFilteredDepth').r;
    const refl = vec2(n.x, n.y).mul(roughness.mul(0.25).add(0.02));
    // Fixed-step SSR march unrolled at build time (same WGSL loop caveat).
    let hit = vec3(0, 0, 0);
    let confidence = float(0);
    for (let i = 1; i < 9; i += 1) {
      const t = float(i / 9);
      const p = uv().add(refl.mul(t));
      const sceneDepth = texture(bundle.signalTexture('ConservativeHiZ').textures[0], p).r;
      const delta = abs(sceneDepth.sub(depth.add(t.mul(0.02))));
      const isHit = clamp(float(1).sub(delta.mul(60)), 0, 1);
      const radiance = texture(bundle.signalTexture('ReflectionSourceHDR').textures[0], p).rgb;
      hit = hit.add(radiance.mul(isHit).mul(0.125));
      confidence = confidence.add(isHit.mul(0.125));
    }
    const fresnel = mix(0.04, 1, metallic).mul(float(1).sub(roughness.mul(0.7)));
    return max(vec4(
      hit.mul(fresnel).mul(u.ssrStrength).mul(geometryMask),
      confidence.mul(geometryMask),
    ), vec4(0));
  }));

  // ---- P10 OpaqueCompose ---------------------------------------------------
  executors.set('P10_OpaqueCompose', writePass(bundle, 'ClearOpaqueHDR', () => {
    // Energy bookkeeping (doc 4.2 / 9.4):
    //  - DirectDiffuseIrradiance is already OUTGOING diffuse radiance: it was
    //    multiplied by albedo and (1-metallic) in P05a.
    //  - DirectionalRadiance/IndirectDiffuseIrradiance is INCOMING GI radiance,
    //    so the receiver's BRDF must be applied exactly once here.
    //  - Emission is added exactly once (it also appears in P06/P07c as a
    //    transport/reflection SOURCE, which is a different signal).
    //  - Every term is scene-linear; exposure is applied once in P15.
    const directDiffuse = sample(bundle, 'DirectDiffuseIrradiance').rgb;
    const directSpecular = sample(bundle, 'DirectSpecularRadiance').rgb;
    const giIncoming = sample(bundle, 'IndirectDiffuseIrradiance').rgb;
    const indirectSpecular = sample(bundle, 'IndirectSpecularRadiance').rgb;
    const emission = gbufferSample(bundle, 2).rgb;
    const albedo = gbufferSample(bundle, 0).rgb;
    const metallic = gbufferSample(bundle, 2).a;
    const roughness = gbufferSample(bundle, 1).a;
    // For a Lambertian BRDF under a near-uniform hemisphere, outgoing
    // radiance = albedo * L_avg. No extra (1-metallic) on the direct term:
    // the old code applied it TWICE and squashed every dielectric highlight.
    const diffuse = directDiffuse.add(
      giIncoming.mul(albedo).mul(float(1).sub(metallic)),
    );
    // A single equirect texel is a RADIANCE sample. A real IBL needs a
    // prefiltered irradiance integral; until PMREM is wired we use a bounded
    // first-order estimate (Reinhard with a white point of 4). studio_small_09
    // peaks at 524 and gradient_sky at 48 — feeding those straight into the
    // BRDF saturated ACES and erased all albedo detail.
    const envRaw = max(bundle.envTexNode.rgb.mul(u.envIntensity), vec3(0));
    const envAvg = envRaw.div(vec3(1).add(envRaw.div(4)));
    const envDiffuse = envAvg.mul(albedo).mul(float(1).sub(metallic))
      .mul(u.envDiffuseOn).mul(envAllowed);
    const envSpecular = envAvg.mul(mix(0.04, 1, metallic))
      .mul(float(1).sub(roughness.mul(0.7)))
      .mul(u.envSpecularOn).mul(envAllowed);
    return max(vec4(
      diffuse.add(directSpecular).add(indirectSpecular).add(emission)
        .add(envDiffuse).add(envSpecular).mul(geometryMask), 1,
    ), vec4(0));
  }));

  // ---- P11a FroxelGrid: injection atlas + depth prefix integration --------
  const injectMaterial = makeFullscreenMaterial(() => {
    const atlas = uv().mul(vec2(FROXEL_COLS, FROXEL_ROWS));
    const cell = floor(atlas);
    const tile = fract(atlas);
    const slice = cell.y.mul(FROXEL_COLS).add(cell.x);
    // Height-dependent extinction plus a deterministic horizontal variation so
    // the volume is not a flat constant field (T10 constant-field invariant).
    const heightFalloff = exp(tile.y.mul(-2));
    const sigma = u.fogDensity.mul(heightFalloff.mul(0.8).add(0.2))
      .mul(u.fogMaxDistance).div(FROXEL_SLICES);
    const scatter = u.fogColor.mul(sigma).mul(float(1).add(tile.x.mul(0.15)));
    return vec4(sigma, scatter);
  });
  /**
   * Closed-form prefix integration. The injection density depends only on the
   * screen tile, NOT on the depth slice, so the discrete sum over slices is a
   * geometric series:
   *   T(k) = exp(-sigma * (k+1))
   *   S(k) = scatter * (1 - T(k)) / (1 - exp(-sigma))
   * This is the exact integral of the injected froxels, and avoids a WGSL loop
   * whose toVar()/addAssign accumulation is unreliable on three r187.
   */
  const integrateMaterial = makeFullscreenMaterial(() => {
    const atlas = uv().mul(vec2(FROXEL_COLS, FROXEL_ROWS));
    const cell = floor(atlas);
    const slice = cell.y.mul(FROXEL_COLS).add(cell.x);
    const inj = texture(bundle.froxelInject.textures[0], uv());
    const sigma = inj.r;
    const scatter = inj.gba;
    const T = exp(sigma.mul(slice.add(1)).mul(-1));
    const oneMinusExp = max(float(1).sub(exp(sigma.mul(-1))), float(0.0001));
    const S = scatter.mul(float(1).sub(T)).div(oneMinusExp);
    return vec4(S, T);
  });
  executors.set('P11a_Froxel', () => {
    bundle.quad.material = injectMaterial;
    bundle.renderer.setRenderTarget(bundle.froxelInject);
    bundle.quad.render(bundle.renderer);
    bundle.quad.material = integrateMaterial;
    const entry = bundle.signals.get('FroxelGrid');
    bundle.renderer.setRenderTarget(entry.write);
    bundle.quad.render(bundle.renderer);
    bundle.renderer.setRenderTarget(null);
    entry.swap();
  });

  // ---- P11 Medium: analytic prefix blended with froxel prefix -------------
  executors.set('P11_Medium', writePass(bundle, 'FogPrefix', () => {
    const depth = sample(bundle, 'AOFilteredDepth').r;
    const distanceMeters = depth.mul(DEPTH_SCALE);
    const tau = u.fogDensity.mul(distanceMeters);
    const analytic = vec4(u.fogColor.mul(float(1).sub(exp(tau.mul(-1)))), exp(tau.mul(-1)));
    const sliceF = clamp(floor(distanceMeters.div(u.fogMaxDistance).mul(FROXEL_SLICES)), 0, FROXEL_SLICES - 1);
    const row = floor(sliceF.div(FROXEL_COLS));
    const col = sliceF.sub(row.mul(FROXEL_COLS));
    // The injection atlas stores each depth slice in one 8x3 cell whose local
    // coordinate is the screen tile position. `clamp(uv())` used the whole
    // screen UV as a per-cell offset and blended unrelated tiles.
    const tileLocal = fract(uv().mul(vec2(FROXEL_COLS, FROXEL_ROWS)));
    const atlasUV = vec2(col, row).add(tileLocal).div(vec2(FROXEL_COLS, FROXEL_ROWS));
    const froxel = texture(bundle.signalTexture('FroxelGrid').textures[0], atlasUV);
    return mix(analytic, froxel, u.fogFroxelOn);
  }));

  // ---- P12 FogCompose + fused P13 FSSS-A ----------------------------------
  executors.set('P12_FogCompose', writePass(bundle, 'FoggedHDR', () => {
    const clear = sample(bundle, 'ClearOpaqueHDR').rgb;
    const prefix = sample(bundle, 'FogPrefix');
    // T10 invariant: alpha=0 must not change the background. Sky pixels carry
    // no participating medium, so transmittance is 1 and in-scatter is 0 there.
    // Without this the froxel prefix injected a constant scatter into the sky.
    const transmittance = mix(float(1), prefix.a, geometryMask);
    const inscatter = prefix.rgb.mul(geometryMask);
    const fogged = clear.mul(transmittance).add(inscatter);
    const tau = float(1).sub(transmittance);
    const spread = tau.mul(0.012).mul(u.fsssStrength);
    let blurred = vec3(0, 0, 0);
    for (let i = 0; i < 5; i += 1) {
      const fi = i - 2;
      const angle = fi * 1.256637;
      const offset = vec2(Math.cos(angle), Math.sin(angle))
        .mul(spread.mul(Math.abs(fi) + 1));
      const c = texture(bundle.signalTexture('ClearOpaqueHDR').textures[0], uv().add(offset)).rgb;
      blurred = blurred.add(c.mul(transmittance).add(inscatter).mul(0.2));
    }
    return max(vec4(mix(fogged, blurred, clamp(u.fsssStrength, 0, 1)), 1), vec4(0));
  }));

  // ---- P14 TransparentAccum: independent alpha pass -----------------------
  executors.set('P14_Transparency', () => {
    const entry = bundle.signals.get('TransparentAccum');
    bundle.camera.layers.set(1);
    bundle.renderer.setRenderTarget(entry.write);
    bundle.renderer.setClearColor(new Color(0, 0, 0), 0);
    bundle.renderer.clear();
    bundle.renderer.render(bundle.scene, bundle.camera);
    bundle.renderer.setRenderTarget(null);
    bundle.camera.layers.set(0);
    entry.swap();
  });

  // ---- P15 TemporalOutput: velocity reprojection + transparency composite -
  executors.set('P15_TemporalOutput', writePass(bundle, 'FinalHDR', () => {
    const fogged = sample(bundle, 'FoggedHDR').rgb;
    const velocity = sample(bundle, 'VelocityBuffer').rg;
    const historyUV = clamp(uv().sub(velocity), vec2(0), vec2(1));
    const previous = texture(bundle.history.textures[0], historyUV).rgb;
    // `max(fogged, min(fogged, previous))` is an identity — it always returns
    // `fogged`, so the short-history path never clamped anything and any
    // reprojection error was blended in unconditionally. Use a real 4-tap
    // neighbourhood clamp of the CURRENT frame (pre-exposure, same units as
    // `history`, which P18 now copies from FoggedHDR).
    const texel = vec2(1, 1).div(u.resolution);
    const fogTex = bundle.signalTexture('FoggedHDR').textures[0];
    const n0 = texture(fogTex, uv().add(vec2(texel.x, 0))).rgb;
    const n1 = texture(fogTex, uv().add(vec2(texel.x.mul(-1), 0))).rgb;
    const n2 = texture(fogTex, uv().add(vec2(0, texel.y))).rgb;
    const n3 = texture(fogTex, uv().add(vec2(0, texel.y.mul(-1)))).rgb;
    const lo = min(min(n0, n1), min(n2, n3));
    const hi = max(max(n0, n1), max(n2, n3));
    const clamped = clamp(previous, lo, hi);
    const temporal = taaEnabled ? mix(fogged, clamped, 0.35) : fogged;
    const accum = sample(bundle, 'TransparentAccum');
    const composited = accum.rgb.add(temporal.mul(float(1).sub(clamp(accum.a, 0, 1))));
    return max(vec4(composited.mul(u.exposure), 1), vec4(0));
  }));

  // ---- P17 Present: one explicit output transform, debug view rebind ------
  executors.set('P17_Present', (ctx) => {
    u.showBackground.value = ctx.debugSignal === null ? 1 : 0;
    u.debugGain.value = ctx.debugSignal === 'VelocityBuffer' ? 16 : 1;
    const tex = bundle.debugTexture(ctx.debugSignal).textures[0];
    for (const node of fxaaNodes) node.value = tex;
    bundle.quad.material = debugPresentMaterial;
    bundle.renderer.setRenderTarget(null);
    bundle.quad.render(bundle.renderer);
  });

  // ---- P18 Metrics: maintain the two independent, unit-correct histories ---
  executors.set('P18_Metrics', () => {
    bundle.quad.material = historyMaterial;
    bundle.renderer.setRenderTarget(bundle.history);
    bundle.quad.render(bundle.renderer);
    bundle.quad.material = giHistoryMaterial;
    bundle.renderer.setRenderTarget(bundle.giHistory);
    bundle.quad.render(bundle.renderer);
    bundle.renderer.setRenderTarget(null);
    // Only now may P07b trust giHistory; frame 0 otherwise reads undefined VRAM.
    u.giHistoryValid.value = 1;
  });

  return executors;
}
