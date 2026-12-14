import {
  Color,
  DataTexture,
  DepthFormat,
  DepthTexture,
  FloatType,
  HalfFloatType,
  LinearFilter,
  LinearSRGBColorSpace,
  MeshBasicNodeMaterial,
  NearestFilter,
  NoToneMapping,
  PerspectiveCamera,
  QuadMesh,
  RGFormat,
  RGBAFormat,
  RedFormat,
  RenderTarget,
  Scene,
  UnsignedByteType,
  UnsignedIntType,
  WebGPUCoordinateSystem,
  WebGPURenderer,
  type Mesh,
  type Texture,
} from 'three/webgpu';
import type { AdaptedMeshMaterials } from '../../render/graph/types.js';

/**
 * Pipeline-agnostic PBR surface descriptor extracted once per mesh at scene
 * load time. Any registered pipeline (4-MRT Deferred, Forward+, Independent
 * Baseline, etc.) adapts this descriptor into its own node materials without
 * re-parsing glTF assets.
 */
export interface PbrSurfaceDesc {
  /** Optional stable identity for passes selecting a surface in the deferred G-buffer. */
  readonly materialRecordTag?: string;
  readonly transparent: boolean;
  readonly implicitGlass: boolean;
  readonly opacity: number;
  readonly baseColor: readonly [number, number, number];
  readonly baseColorFactor?: readonly [number, number, number, number] | undefined;
  /** Multiply base reflectance by the linear COLOR_0 attribute when supplied by the mesh. */
  readonly vertexColors?: boolean;
  readonly instanceColors?: boolean;
  /** Diffuse backlighting coefficient for thin, two-sided leaves. */
  readonly thinDiffuseTransmission?: number;
  readonly roughness: number;
  readonly metallic: number;
  readonly emissive: readonly [number, number, number];
  readonly alphaTest: number;
  readonly implicitAlphaMask: boolean;
  readonly side?: number | undefined;
  readonly noShadowCast: boolean;
  /** Exclude transparent-sunlight roofs & emissive lamps from screen-space contact shadows. */
  readonly noContactShadow?: boolean | undefined;
  readonly map: Texture | null;
  readonly normalMap: Texture | null;
  /** Tangent-space XY scale as decoded by GLTFLoader, including handedness. */
  readonly normalScale?: readonly [number, number] | undefined;
  readonly metallicRoughnessMap: Texture | null;
  readonly emissiveMap: Texture | null;
  readonly flags: number;
  /**
   * §1.7 FLAG_EMISSIVE_PROXY_COUPLED: the mesh is visually emissive (G2.rgb is
   * preserved for the camera / bloom) but MUST NOT inject its emission into
   * P06_Source, because an analytic proxy light already carries its energy.
   */
  readonly emissiveProxyCoupled?: boolean | undefined;
  /**
   * §3.2 AVBOIT coloured transmission filter tint (e.g. `[0.95, 0.08, 0.08]` for
   * red stained glass). When set on a transparent surface, extinction is
   * splatted into the 10|10|10 colour buffer so background smoke/geometry
   * inherits the transmitted filter colour.
   */
  readonly transmissionTint?: readonly [number, number, number] | undefined;
  // --- §6.1 Material AO ----------------------------------------------------
  readonly aoMap?: Texture | null | undefined;
  readonly aoMapIntensity?: number | undefined;
  // --- §6.2 Glass Transmission & Volume (KHR_materials_transmission/volume/ior)
  readonly transmission?: number | undefined;
  readonly ior?: number | undefined;
  readonly thickness?: number | undefined;
  readonly attenuationColor?: readonly [number, number, number] | undefined;
  readonly attenuationDistance?: number | undefined;
  // --- §6.3 Water Surface --------------------------------------------------
  readonly isWater?: boolean | undefined;
  readonly waterAbsorption?: readonly [number, number, number] | undefined;
  readonly waterScatterColor?: readonly [number, number, number] | undefined;
  readonly waterWaveStrength?: number | undefined;
  readonly waterShoreDepth?: number | undefined;
  // --- §6.4 Skin Subsurface Scattering (SkinDiffusion) ---------------------
  readonly skinProfile?: number | undefined;
  readonly subsurfaceRadius?: number | undefined;
  readonly subsurfaceColor?: readonly [number, number, number] | undefined;
  readonly subsurfaceThickness?: number | undefined;
  // --- §6.5 Extended PBR Lobes (KHR_materials_clearcoat/sheen/anisotropy/iridescence)
  readonly clearcoat?: number | undefined;
  readonly clearcoatRoughness?: number | undefined;
  readonly sheen?: number | undefined;
  readonly sheenColor?: readonly [number, number, number] | undefined;
  readonly sheenRoughness?: number | undefined;
  readonly anisotropy?: number | undefined;
  readonly anisotropyRotation?: number | undefined;
  readonly iridescence?: number | undefined;
  readonly iridescenceIOR?: number | undefined;
  readonly iridescenceThickness?: number | undefined;
  // --- §6.5 Dual-Lobe Hair Cards -------------------------------------------
  readonly isHair?: boolean | undefined;
  readonly hairShift?: number | undefined;
  readonly hairSecondaryTint?: number | undefined;
  // --- §6.5 Parallax Occlusion Mapping (POM) -------------------------------
  readonly heightMap?: Texture | null | undefined;
  readonly pomScale?: number | undefined;
}

export interface MeshRenderItem {
  readonly id: string;
  readonly mesh: Mesh;
  readonly desc: PbrSurfaceDesc;
  adapted: AdaptedMeshMaterials;
}

/**
 * Pre-classified flat render queues built at scene load / pipeline switch time.
 * Eliminates expensive recursive `scene.traverse()` calls from per-frame
 * shadow and GBuffer/depth executors.
 */
export interface SceneRenderQueues {
  opaque: MeshRenderItem[];
  transparent: MeshRenderItem[];
  /** §6.2 / §6.3 Layer-2 refractive glass & water surfaces (`P14f_TransmissionWater`). */
  refractive: MeshRenderItem[];
  all: MeshRenderItem[];
}

export interface FallbackTargets {
  readonly zero: RenderTarget;
  readonly white: RenderTarget;
  readonly identityFog: RenderTarget;
  readonly initialized: { value: boolean };
}

export interface RenderTargetOptions {
  readonly count?: number | undefined;
  readonly depth?: boolean | undefined;
  readonly hdr?: boolean | undefined;
  readonly float32?: boolean | undefined;
  readonly redOnly?: boolean | undefined;
  readonly nearest?: boolean | undefined;
}

export function makeRenderTarget(
  width: number,
  height: number,
  opts: RenderTargetOptions = {},
): RenderTarget {
  const filter = opts.nearest ? NearestFilter : LinearFilter;
  return new RenderTarget(Math.max(1, width), Math.max(1, height), {
    count: opts.count ?? 1,
    depthBuffer: opts.depth ?? false,
    format: opts.redOnly ? RedFormat : RGBAFormat,
    type: opts.float32 ? FloatType : (opts.hdr === false ? UnsignedByteType : HalfFloatType),
    minFilter: filter,
    magFilter: filter,
    generateMipmaps: false,
  });
}

/**
 * §6.1 / doc §4.3 24 B/sample heterogeneous 4-MRT GBuffer RenderTarget:
 *  - G0 (`output`): `rgba8unorm`  (4 B) — linear BaseColor.rgb + Metallic.a
 *  - G1 (`g1`):     `rgba16float` (8 B) — Octahedral viewNormal.rg + Roughness.b + MetaFlags.a
 *  - G2 (`g2`):     `rgba16float` (8 B) — Unclamped linear HDR Emissive.rgb + MaterialAO.a
 *  - G3 (`g3`):     `rg16float`   (4 B) — Unclamped signed float UV velocity.rg
 *
 * All four attachments use `NearestFilter` (linear filtering across folded
 * octahedral normal seams or integer metadata flags corrupts samples).
 */
export function makeGBufferRenderTarget(
  width: number,
  height: number,
  depth = true,
): RenderTarget {
  const w = Math.max(1, width);
  const h = Math.max(1, height);
  let depthTex: DepthTexture | null = null;
  if (depth) {
    depthTex = new DepthTexture(w, h);
    depthTex.format = DepthFormat;
    // §14.5: depth32float (mandatory core WebGPU format, same 4 B/sample) so
    // Reversed-Z (`coordinates.depth = 'reversed'`) gets true float32 far-field precision.
    depthTex.type = FloatType;
    depthTex.minFilter = NearestFilter;
    depthTex.magFilter = NearestFilter;
  }
  const rt = new RenderTarget(w, h, {
    count: 4,
    depthBuffer: depth,
    ...(depthTex ? { depthTexture: depthTex } : {}),
    format: RGBAFormat,
    type: UnsignedByteType,
    minFilter: NearestFilter,
    magFilter: NearestFilter,
    generateMipmaps: false,
  });
  const specs = [
    { name: 'output', format: RGBAFormat, type: UnsignedByteType },
    { name: 'g1', format: RGBAFormat, type: HalfFloatType },
    { name: 'g2', format: RGBAFormat, type: HalfFloatType },
    { name: 'g3', format: RGFormat, type: HalfFloatType },
  ] as const;
  for (let i = 0; i < specs.length; i += 1) {
    const tex = rt.textures[i];
    const spec = specs[i]!;
    if (tex) {
      tex.name = spec.name;
      tex.format = spec.format;
      tex.type = spec.type;
      tex.minFilter = NearestFilter;
      tex.magFilter = NearestFilter;
      tex.generateMipmaps = false;
    }
  }
  return rt;
}

/**
 * §10.2 WebGPU device hardware capabilities probed once after `renderer.init()`.
 * Used to expose `timestamp-query`, `shader-f16`, `subgroups`, and attachment
 * limits for both runtime scheduling and Pareto benchmark reports.
 */
export interface WebGpuCapabilities {
  readonly backendName: string;
  readonly hasTimestampQuery: boolean;
  readonly hasShaderF16: boolean;
  readonly hasSubgroups: boolean;
  readonly maxColorAttachmentBytesPerSample: number;
  readonly maxStorageBufferBindingSize: number;
}

/**
 * Pipeline-agnostic Three.js / WebGPU platform context.
 * Owns only the WebGPURenderer, primary Scene, Camera, fullscreen QuadMesh,
 * placeholder textures and 1x1 HalfFloat fallback render targets.
 */
export interface ThreePlatformContext {
  readonly renderer: WebGPURenderer;
  readonly scene: Scene;
  readonly camera: PerspectiveCamera;
  readonly quad: QuadMesh;
  readonly blackPlaceholderTex: DataTexture;
  readonly zeroPlaceholderTex: DataTexture;
  readonly fallbacks: FallbackTargets;
  readonly queues: SceneRenderQueues;
  width: number;
  height: number;
  getGpuDevice(): GPUDevice | null;
  queryCapabilities(): WebGpuCapabilities;
  ensureFallbacksCleared(): void;
  resize(width: number, height: number): void;
  dispose(): void;
}

export function createThreePlatform(host: HTMLElement): ThreePlatformContext {
  const canvas = host instanceof HTMLCanvasElement ? host : undefined;
  const width = Math.max(2, Math.floor(canvas?.width ?? (host.clientWidth || 960)));
  const height = Math.max(2, Math.floor(canvas?.height ?? (host.clientHeight || 540)));

  const renderer = new WebGPURenderer({ ...(canvas ? { canvas } : {}), antialias: false, trackTimestamp: !canvas });
  renderer.setPixelRatio(1);
  renderer.setSize(width, height, !canvas);
  renderer.toneMapping = NoToneMapping;
  renderer.outputColorSpace = LinearSRGBColorSpace;
  if (!canvas) host.prepend(renderer.domElement);

  const scene = new Scene();
  const camera = new PerspectiveCamera(60, width / height, 0.05, 10000);
  camera.coordinateSystem = WebGPUCoordinateSystem;
  camera.position.set(0, 1.6, 4);
  camera.updateProjectionMatrix();
  camera.layers.set(0);

  const quad = new QuadMesh(new MeshBasicNodeMaterial());

  const blackPlaceholderTex = new DataTexture(
    new Uint8Array([0, 0, 0, 255]),
    1,
    1,
    RGBAFormat,
    UnsignedByteType,
  );
  blackPlaceholderTex.needsUpdate = true;

  const zeroPlaceholderTex = new DataTexture(
    new Uint8Array([0, 0, 0, 0]),
    1,
    1,
    RGBAFormat,
    UnsignedByteType,
  );
  zeroPlaceholderTex.needsUpdate = true;

  const fallbacks: FallbackTargets = {
    zero: makeRenderTarget(1, 1, { hdr: true }),
    white: makeRenderTarget(1, 1, { hdr: true }),
    identityFog: makeRenderTarget(1, 1, { hdr: true }),
    initialized: { value: false },
  };

  const queues: SceneRenderQueues = {
    opaque: [],
    transparent: [],
    refractive: [],
    all: [],
  };

  const getGpuDevice = (): GPUDevice | null => {
    const backend = (renderer as unknown as { backend?: { device?: GPUDevice } }).backend;
    return backend?.device ?? null;
  };

  let cachedCapabilities: WebGpuCapabilities | null = null;
  const queryCapabilities = (): WebGpuCapabilities => {
    const device = getGpuDevice();
    if (cachedCapabilities && (!device || cachedCapabilities.backendName === 'webgpu')) {
      return cachedCapabilities;
    }
    const features = device?.features;
    const limits = device?.limits;
    const caps: WebGpuCapabilities = {
      backendName: device ? 'webgpu' : 'uninitialized',
      hasTimestampQuery: Boolean(features?.has('timestamp-query')),
      hasShaderF16: Boolean(features?.has('shader-f16')),
      hasSubgroups: Boolean(
        features?.has('subgroups' as GPUFeatureName)
        || features?.has('chromium-experimental-subgroups' as GPUFeatureName),
      ),
      maxColorAttachmentBytesPerSample: Number(limits?.maxColorAttachmentBytesPerSample ?? 32),
      maxStorageBufferBindingSize: Number(limits?.maxStorageBufferBindingSize ?? 134_217_728),
    };
    if (device) cachedCapabilities = caps;
    return caps;
  };

  const platform: ThreePlatformContext = {
    renderer,
    scene,
    camera,
    quad,
    blackPlaceholderTex,
    zeroPlaceholderTex,
    fallbacks,
    queues,
    width,
    height,
    getGpuDevice,
    queryCapabilities,
    ensureFallbacksCleared() {
      if (fallbacks.initialized.value) return;
      renderer.setRenderTarget(fallbacks.zero);
      renderer.setClearColor(new Color(0, 0, 0), 0);
      renderer.clear();

      renderer.setRenderTarget(fallbacks.white);
      renderer.setClearColor(new Color(1, 1, 1), 1);
      renderer.clear();

      renderer.setRenderTarget(fallbacks.identityFog);
      renderer.setClearColor(new Color(0, 0, 0), 1);
      renderer.clear();

      renderer.setRenderTarget(null);
      fallbacks.initialized.value = true;
    },
    resize(nextWidth: number, nextHeight: number) {
      const w = Math.max(2, Math.floor(nextWidth));
      const h = Math.max(2, Math.floor(nextHeight));
      platform.width = w;
      platform.height = h;
      camera.aspect = w / h;
      camera.coordinateSystem = WebGPUCoordinateSystem;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h, !canvas);
    },
    dispose() {
      fallbacks.zero.dispose();
      fallbacks.white.dispose();
      fallbacks.identityFog.dispose();
      blackPlaceholderTex.dispose();
      zeroPlaceholderTex.dispose();
      renderer.dispose();
    },
  };

  return platform;
}
