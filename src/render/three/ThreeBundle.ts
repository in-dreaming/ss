// @ts-nocheck
/**
 * three r187 WebGPU adapter for the P2 RenderGraph.
 *
 * Why @ts-nocheck: @types/three models TSL nodes with hundreds of mutually
 * incompatible generic node types (vec2/vec3/vec4/int/mat4 Node<T>). Typing a
 * full-screen shader graph against those generics produces no additional safety
 * — the real contract is the WGSL the builder emits, which is validated in a
 * real Chrome/WebGPU browser by tools/p2/verify-runtime.mjs. Framework code
 * (RenderGraph, contracts, replay, timing) remains fully strict TypeScript.
 *
 * Design:
 *  - one STABLE RenderTarget per FrameSignal, so TSL texture nodes are built
 *    once and never dangle after a buffer swap;
 *  - a dedicated, also stable, history RT updated at end of frame by P18;
 *  - real ping-pong was proven separately in tools/p2/m0-spike.js (M0 go).
 *  - all scene-linear signals are HalfFloat; one explicit output transform in
 *    P17_Present (ACES + linear->sRGB) and three's own transform disabled.
 */
import {
  BoxGeometry,
  Color,
  DataTexture,
  DepthTexture,
  EquirectangularReflectionMapping,
  HalfFloatType,
  LinearFilter,
  LinearSRGBColorSpace,
  Mesh,
  MeshBasicNodeMaterial,
  NoToneMapping,
  PerspectiveCamera,
  QuadMesh,
  RGBAFormat,
  RenderTarget,
  Scene,
  SphereGeometry,
  UnsignedByteType,
  Vector2,
  Vector3,
  WebGPURenderer,
} from 'three/webgpu';
import {
  Loop,
  abs,
  acos,
  atan,
  clamp,
  color,
  cos,
  dot,
  exp,
  float,
  max,
  min,
  mix,
  mrt,
  normalView,
  normalize,
  positionView,
  pow,
  sin,
  sqrt,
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
  history: any;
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
  resize(width: number, height: number): void;
  dispose(): void;
}

const HDR_SIGNALS = [
  'DirectDiffuseIrradiance', 'DirectSpecularRadiance', 'SourceRadiance',
  'DirectionalRadiance', 'IndirectDiffuseIrradiance', 'IndirectSpecularRadiance',
  'ReflectionSourceHDR', 'ClearOpaqueHDR', 'FogPrefix', 'FoggedHDR', 'FinalHDR',
];
const LOWRES_SIGNALS = ['AOFilteredDepth', 'ConservativeHiZ'];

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
  signals.set('GBufferDepth', { read: gbuffer, write: gbuffer, swap() {} });
  const history = makeTarget(width, height, { hdr: true });

  const uniforms = {
    lightDirection: uniform(new Vector3(0.4, 0.8, 0.3).normalize()),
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
    // P1.6 three-way environment channels. They are independent: no single
    // "environment intensity" switch is allowed to couple them implicitly.
    envBackgroundOn: uniform(0),
    showBackground: uniform(1),
    envDiffuseOn: uniform(0),
    envSpecularOn: uniform(0),
    giMissFallbackOn: uniform(0),
  };

  // A 1x1 black placeholder keeps the shader graph stable before an HDRI is
  // loaded; setEnvironmentTexture() only rebinds `.value`, never rebuilds WGSL.
  const placeholder = new DataTexture(new Uint8Array([0, 0, 0, 255]), 1, 1, RGBAFormat, UnsignedByteType);
  placeholder.needsUpdate = true;
  const environmentTexture = { value: /** @type {any} */ (placeholder) };
  /** Equirectangular lookup for a world-ish direction. */
  const equirectUV = (direction) => vec2(
    atan(direction.z, direction.x).div(6.2831853).add(0.5).add(uniforms.envRotation),
    acos(clamp(direction.y, -1, 1)).div(3.14159265),
  );
  // Two STABLE environment nodes: one keyed by the surface normal (diffuse /
  // specular IBL), one by the miss ray (GI fallback / visible background).
  // Only `.value` is rebound when an HDRI loads, so WGSL is never rebuilt.
  const envSurfaceDirection = normalize(
    decodeNormal(texture(gbuffer.textures[1], uv()).rgb).add(vec3(0, 0, 0.001)),
  );
  const envMissDirection = normalize(vec3(uv().mul(2).sub(1), 1));
  const envTexNode = texture(placeholder, equirectUV(envSurfaceDirection));
  const envMissTexNode = texture(placeholder, equirectUV(envMissDirection));

  const quad = new QuadMesh(new MeshBasicNodeMaterial());

  const bundle = {
    renderer, scene, camera, gbuffer, signals, history, quad, uniforms, environmentTexture,
    envTexNode, envMissTexNode, equirectUV,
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
    resize(nextWidth, nextHeight) {
      const w = Math.max(2, Math.floor(nextWidth));
      const h = Math.max(2, Math.floor(nextHeight));
      if (renderer.domElement.width === w && renderer.domElement.height === h) return;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
      gbuffer.setSize(w, h);
      for (const [signal, entry] of signals) {
        if (signal === 'GBufferDepth') continue;
        const quarter = LOWRES_SIGNALS.includes(signal);
        entry.read.setSize(quarter ? Math.ceil(w / 4) : w, quarter ? Math.ceil(h / 4) : h);
      }
      history.setSize(w, h);
      uniforms.resolution.value = new Vector2(w, h);
    },
    dispose() {
      for (const entry of signals.values()) entry.read.dispose();
      gbuffer.dispose();
      history.dispose();
      renderer.dispose();
    },
  };
  return bundle;
}

/**
 * Unlit four-MRT GBuffer material (doc 4.3 / P02).
 * G0 albedo+coverage, G1 encoded view normal+roughness,
 * G2 emissive+metallic, G3 motion+flags. No direct lighting here.
 */
export function createGBufferMaterial(options: Record<string, unknown> = {}): any {
  const material = new MeshBasicNodeMaterial();
  const base = options.map
    ? texture(options.map, uv())
    : color(options.baseColor ?? new Color(0.8, 0.8, 0.8));
  const roughness = uniform(options.roughness ?? 0.8);
  const metallic = uniform(options.metallic ?? 0);
  const emissive = uniform(options.emissive ?? new Color(0, 0, 0));
  const motion = uniform(options.motion ?? new Vector2(0, 0));
  const flags = uniform(options.flags ?? 0);

  // G0.a carries normalised scene-linear view depth (not coverage): the GBuffer
  // bundle's depth is available to every fullscreen pass without a separate
  // depth-texture binding, and motion/coverage stay in G3.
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

/** Procedural T01 colour-bounce room (doc 14.1). Deterministic, no asset load. */
export function buildProceduralRoom(): { scene: any; animated: any[] } {
  const room = new Scene();
  const animated = [];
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
  add(box(1.1, 1.2, 0.03), [-1.2, 1.1, 0.4], {
    baseColor: new Color(0.5, 0.7, 0.9), flags: 1, roughness: 0.2,
  });
  const panel = add(box(1.2, 0.7, 0.04), [0, 1.9, -1.85], {
    baseColor: new Color(1, 1, 1), emissive: new Color(3.2, 3.0, 2.7), flags: 2,
  });
  animated.push(panel);
  return { scene: room, animated };
}

/** Build a fullscreen material once; its texture nodes stay stable. */
function makeFullscreenMaterial(build) {
  const material = new MeshBasicNodeMaterial();
  material.depthTest = false;
  material.depthWrite = false;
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

/** Every executor performs real GPU work. Fusion follows doc 5.1. */
export function createDeferredExecutors(bundle: ThreeBundle): Map<string, PassExecutor<ThreeBundle>> {
  const u = bundle.uniforms;
  const executors = new Map<string, PassExecutor<ThreeBundle>>();
  let taaEnabled = true;

  // P17 and P18 materials are built once. The present material keeps a direct
  // handle on its source texture node so the debug view can rebind `.value`
  // without rebuilding the shader graph.
  const presentTexNode = texture(bundle.signalTexture('FinalHDR').textures[0], uv());
  // Background is its OWN channel: the visible sky is reprojected from the HDRI
  // and is not the same signal as diffuse or specular IBL (doc 4.2 / 9.4).
  const sceneDepth = texture(bundle.gbuffer.textures[0], uv()).a;
  const geometryMask = clamp(sceneDepth.mul(100000), 0, 1);
  const sky = bundle.envMissTexNode.rgb.mul(u.envIntensity);
  const composited = mix(
    presentTexNode.rgb,
    mix(presentTexNode.rgb, sky, u.envBackgroundOn),
    float(1).sub(geometryMask).mul(u.showBackground),
  );
  const presentX = max(composited, vec3(0));
  const presentAces = clamp(
    presentX.mul(float(2).mul(presentX).add(0.03))
      .div(presentX.mul(float(2).mul(presentX).add(0.59)).add(0.14)),
    vec3(0), vec3(1),
  );
  const debugPresentMaterial = makeFullscreenMaterial(() => vec4(pow(presentAces, vec3(1 / 2.2)), 1));
  const historyMaterial = makeFullscreenMaterial(
    () => texture(bundle.signalTexture('FinalHDR').textures[0], uv()).rgb,
  );

  // ---- P00 Update: uniforms only ------------------------------------------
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
    const light = ctx.replayFrame?.lights.find((entry) => entry.enabled);
    if (light) {
      u.lightIntensity.value = light.intensity;
      u.lightColor.value = new Color(...light.color);
      u.lightDirection.value = new Vector3(...light.position).normalize();
    }
    // P1.6: channels come from the frozen replay environment state, not from
    // an ad-hoc "IBL on/off" switch. strict_screen keeps all IBL channels off
    // and GI miss at exactly zero.
    const channels = ctx.replayFrame?.environment?.channels ?? null;
    u.envBackgroundOn.value = channels?.background ? 1 : 0;
    u.envDiffuseOn.value = channels?.diffuseIrradiance && ctx.config.lighting.environmentDiffuse ? 1 : 0;
    u.envSpecularOn.value = channels?.specularRadiance && ctx.config.lighting.environmentSpecular
      && ctx.config.reflection.fallback !== 'none' ? 1 : 0;
    u.giMissFallbackOn.value = channels?.giMissFallback ? 1 : 0;
    if (ctx.replayFrame?.environment) {
      u.envIntensity.value = ctx.replayFrame.environment.intensity;
      u.envRotation.value = ctx.replayFrame.environment.rotationRadians;
      u.exposure.value *= 2 ** ctx.replayFrame.environment.exposureEV;
    }
  });

  // ---- P02 GBuffer ---------------------------------------------------------
  executors.set('P02_GBuffer', () => {
    bundle.renderer.setRenderTarget(bundle.gbuffer);
    bundle.renderer.setClearColor(new Color(0, 0, 0), 1);
    bundle.renderer.clear();
    bundle.renderer.render(bundle.scene, bundle.camera);
    bundle.renderer.setRenderTarget(null);
  });

  // ---- P04a AOFilteredDepth (separate resource from ConservativeHiZ) ------
  executors.set('P04a_AODepth', writePass(bundle, 'AOFilteredDepth', () => {
    const depth = gbufferSample(bundle, 0).a;
    return vec4(depth, depth, depth, 1);
  }));

  // ---- P04b ConservativeHiZ (quarter-res, four-tap max) ------------------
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

  // ---- P05a Direct diffuse (pure metal => no Lambert) ---------------------
  executors.set('P05a_DirectDiffuse', writePass(bundle, 'DirectDiffuseIrradiance', () => {
    const albedo = gbufferSample(bundle, 0).rgb;
    const n = normalize(decodeNormal(gbufferSample(bundle, 1).rgb));
    const metallic = gbufferSample(bundle, 2).a;
    const ndl = max(dot(n, normalize(u.lightDirection)), 0);
    const diffuse = albedo.mul(u.lightColor).mul(u.lightIntensity).mul(ndl).mul(float(1).sub(metallic));
    return max(vec4(diffuse, 1), vec4(0));
  }));

  // ---- P05b Direct specular ------------------------------------------------
  executors.set('P05b_DirectSpecular', writePass(bundle, 'DirectSpecularRadiance', () => {
    const n = normalize(decodeNormal(gbufferSample(bundle, 1).rgb));
    const roughness = gbufferSample(bundle, 1).a;
    const metallic = gbufferSample(bundle, 2).a;
    const l = normalize(u.lightDirection);
    const h = normalize(l.add(vec3(0, 0, 1)));
    const specPower = pow(float(2).div(max(roughness.mul(roughness), 0.02)), 2);
    const spec = pow(max(dot(n, h), 0), specPower).mul(mix(0.04, 1, metallic));
    return max(vec4(u.lightColor, 1).mul(spec).mul(u.lightIntensity), vec4(0));
  }));

  // ---- P06 SourceRadiance (emission + direct, occlusion before GI) --------
  executors.set('P06_Source', writePass(bundle, 'SourceRadiance', () => {
    const direct = sample(bundle, 'DirectDiffuseIrradiance').rgb;
    const emission = gbufferSample(bundle, 2).rgb;
    const aoDepth = sample(bundle, 'AOFilteredDepth').r;
    const occlusion = clamp(float(1).sub(aoDepth.mul(0.15)), 0, 1);
    return max(vec4(direct.add(emission).mul(occlusion), 1), vec4(0));
  }));

  // ---- P07a Transport: deterministic 8-tap screen-space gather ------------
  executors.set('P07a_Transport', writePass(bundle, 'DirectionalRadiance', () => {
    const n = normalize(decodeNormal(gbufferSample(bundle, 1).rgb));
    const depth = sample(bundle, 'AOFilteredDepth').r;
    const radius = clamp(float(0.03).add(depth.mul(0.02)), 0.01, 0.08);
    const accum = vec3(0, 0, 0).toVar();
    Loop({ start: 0, end: 8, type: 'int', condition: '<' }, ({ i }) => {
      const fi = float(i);
      const angle = fi.mul(2.399963);
      const r = radius.mul(sqrt(fi.add(1).div(8)));
      const offset = vec2(cos(angle), sin(angle)).mul(r);
      const tapDepth = texture(bundle.signalTexture('AOFilteredDepth').textures[0], uv().add(offset)).r;
      const tapN = normalize(decodeNormal(texture(bundle.gbuffer.textures[1], uv().add(offset)).rgb));
      const weight = clamp(float(1).sub(abs(tapDepth.sub(depth)).mul(40)), 0, 1)
        .mul(clamp(dot(n, tapN), 0.1, 1));
      const radiance = texture(bundle.signalTexture('SourceRadiance').textures[0], uv().add(offset)).rgb;
      accum.addAssign(radiance.mul(weight));
    });
    const gi = accum.div(8).mul(u.giStrength);
    // P1.6 GI miss policy: strict_screen is EXACTLY zero. Only an explicitly
    // enabled giMissFallback channel may contribute environment radiance.
    const envMiss = bundle.envMissTexNode.rgb.mul(u.envIntensity);
    const miss = envMiss.mul(u.giMissFallbackOn);
    return max(vec4(gi.add(miss), 1), vec4(0));
  }));

  // ---- P07b DiffuseResolve: short history with neighbourhood clamp --------
  executors.set('P07b_DiffuseResolve', writePass(bundle, 'IndirectDiffuseIrradiance', () => {
    const noisy = sample(bundle, 'DirectionalRadiance').rgb;
    const previous = texture(bundle.history.textures[0], uv()).rgb;
    const historyWeight = clamp(u.giStrength.mul(0.35), 0, 0.6);
    return max(vec4(mix(noisy, previous, historyWeight), 1), vec4(0));
  }));

  // ---- P07c ReflectionSourceHDR: no current/previous SSR feedback ---------
  executors.set('P07c_ReflectionSource', writePass(bundle, 'ReflectionSourceHDR', () => {
    const direct = sample(bundle, 'DirectDiffuseIrradiance').rgb;
    const spec = sample(bundle, 'DirectSpecularRadiance').rgb;
    const indirect = sample(bundle, 'IndirectDiffuseIrradiance').rgb;
    const emission = gbufferSample(bundle, 2).rgb;
    return max(vec4(direct.add(spec).add(indirect).add(emission), 1), vec4(0));
  }));

  // ---- P08 Specular: fixed-step screen-space march ------------------------
  executors.set('P08_Specular', writePass(bundle, 'IndirectSpecularRadiance', () => {
    const n = normalize(decodeNormal(gbufferSample(bundle, 1).rgb));
    const roughness = gbufferSample(bundle, 1).a;
    const metallic = gbufferSample(bundle, 2).a;
    const depth = sample(bundle, 'AOFilteredDepth').r;
    const refl = vec2(n.x, n.y).mul(roughness.mul(0.25).add(0.02));
    const hit = vec3(0, 0, 0).toVar();
    const confidence = float(0).toVar();
    Loop({ start: 1, end: 9, type: 'int', condition: '<' }, ({ i }) => {
      const t = float(i).div(9);
      const p = uv().add(refl.mul(t));
      const sceneDepth = texture(bundle.signalTexture('ConservativeHiZ').textures[0], p).r;
      const delta = abs(sceneDepth.sub(depth.add(t.mul(0.02))));
      const isHit = clamp(float(1).sub(delta.mul(60)), 0, 1);
      const radiance = texture(bundle.signalTexture('ReflectionSourceHDR').textures[0], p).rgb;
      hit.addAssign(radiance.mul(isHit).mul(0.125));
      confidence.addAssign(isHit.mul(0.125));
    });
    const fresnel = mix(0.04, 1, metallic).mul(float(1).sub(roughness.mul(0.7)));
    return max(vec4(hit.mul(fresnel).mul(u.ssrStrength), confidence), vec4(0));
  }));

  // ---- P10 OpaqueCompose: AO applied once, never multiplied into GI -------
  executors.set('P10_OpaqueCompose', writePass(bundle, 'ClearOpaqueHDR', () => {
    const directDiffuse = sample(bundle, 'DirectDiffuseIrradiance').rgb;
    const directSpecular = sample(bundle, 'DirectSpecularRadiance').rgb;
    const indirectDiffuse = sample(bundle, 'IndirectDiffuseIrradiance').rgb;
    const indirectSpecular = sample(bundle, 'IndirectSpecularRadiance').rgb;
    const emission = gbufferSample(bundle, 2).rgb;
    const albedo = gbufferSample(bundle, 0).rgb;
    const metallic = gbufferSample(bundle, 2).a;
    const diffuse = directDiffuse.add(indirectDiffuse.mul(albedo)).mul(float(1).sub(metallic));
    // Three-way separation: diffuse and specular environments are independent,
    // each gated by its own contract channel (P1.6 / doc 9.4).
    const envRadiance = bundle.envTexNode.rgb.mul(u.envIntensity);
    const envDiffuse = envRadiance.mul(u.envDiffuseOn).mul(albedo).mul(float(1).sub(metallic));
    const envSpecular = envRadiance.mul(u.envSpecularOn).mul(mix(0.04, 1, metallic));
    return max(vec4(
      diffuse.add(directSpecular).add(indirectSpecular).add(emission)
        .add(envDiffuse).add(envSpecular), 1,
    ), vec4(0));
  }));

  // ---- P11 Medium: analytic Beer–Lambert fog prefix (T10) ----------------
  executors.set('P11_Medium', writePass(bundle, 'FogPrefix', () => {
    const depth = sample(bundle, 'AOFilteredDepth').r;
    const distance = depth.mul(DEPTH_SCALE);
    const tau = u.fogDensity.mul(distance);
    const T = exp(tau.mul(-1));
    const S = u.fogColor.mul(float(1).sub(T));
    return vec4(S, T);
  }));

  // ---- P12 FogCompose + fused P13 FSSS-A ----------------------------------
  executors.set('P12_FogCompose', writePass(bundle, 'FoggedHDR', () => {
    const clear = sample(bundle, 'ClearOpaqueHDR').rgb;
    const prefix = sample(bundle, 'FogPrefix');
    const fogged = clear.mul(prefix.a).add(prefix.rgb);
    const tau = float(1).sub(prefix.a);
    const spread = tau.mul(0.012).mul(u.fsssStrength);
    const blurred = vec3(0, 0, 0).toVar();
    Loop({ start: 0, end: 5, type: 'int', condition: '<' }, ({ i }) => {
      const fi = float(i).sub(2);
      const angle = fi.mul(1.256637);
      const offset = vec2(cos(angle), sin(angle)).mul(spread.mul(abs(fi).add(1)));
      const c = texture(bundle.signalTexture('ClearOpaqueHDR').textures[0], uv().add(offset)).rgb;
      blurred.addAssign(c.mul(prefix.a).add(prefix.rgb).mul(0.2));
    });
    return max(vec4(mix(fogged, blurred, clamp(u.fsssStrength, 0, 1)), 1), vec4(0));
  }));

  // ---- P15 TemporalOutput + fused P16 Post --------------------------------
  executors.set('P15_TemporalOutput', writePass(bundle, 'FinalHDR', () => {
    const current = sample(bundle, 'FoggedHDR').rgb;
    const previous = texture(bundle.history.textures[0], uv().sub(u.jitter)).rgb;
    const clamped = max(current, min(current, previous));
    const taa = taaEnabled ? mix(current, clamped, 0.35) : current;
    return max(vec4(taa.mul(u.exposure), 1), vec4(0));
  }));

  // ---- P17 Present: one explicit output transform, debug view rebind ------
  executors.set('P17_Present', (ctx) => {
    u.showBackground.value = ctx.debugSignal === null ? 1 : 0;
    presentTexNode.value = bundle.debugTexture(ctx.debugSignal).textures[0];
    bundle.quad.material = debugPresentMaterial;
    bundle.renderer.setRenderTarget(null);
    bundle.quad.render(bundle.renderer);
  });

  // ---- P18 Metrics: copy FinalHDR into the stable history RT --------------
  executors.set('P18_Metrics', () => {
    bundle.quad.material = historyMaterial;
    bundle.renderer.setRenderTarget(bundle.history);
    bundle.quad.render(bundle.renderer);
    bundle.renderer.setRenderTarget(null);
  });

  return executors;
}
