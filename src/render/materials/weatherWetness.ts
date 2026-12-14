/**
 * §12.3 — Screen-Space Weather (`P03b_Wetness`): Dynamic Wet Surfaces,
 * Puddles, Shelter Rain-Occlusion & Animated Raindrop Ripples.
 *
 * Pure float64 CPU math oracles + WebGPU top-down orthographic rain-occlusion
 * depth map (`RainDepthMap`, dirty-cached) + TSL GBuffer wetness/puddle/ripple
 * evaluator shared with `weatherWetnessFeature.ts`.
 */
import {
  Box3,
  Color,
  DoubleSide,
  HalfFloatType,
  LinearFilter,
  MeshBasicNodeMaterial,
  NoBlending,
  OrthographicCamera,
  RGBAFormat,
  RenderTarget,
  Vector3,
} from 'three/webgpu';
import {
  Fn,
  abs,
  assignMaterialNodes,
  clamp,
  cos,
  dot,
  exp,
  float,
  floor,
  fract,
  max,
  min,
  mix,
  normalize,
  positionWorld,
  pow,
  sin,
  sqrt,
  step,
  textureLevel,
  uniform,
  vec2,
  vec3,
  vec4,
  type TslNode,
  type TslUniform,
} from '../../platform/three/tsl.js';
import type { LocalSignal } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';

/** Full-res RGBA16F diagnostic/control mask emitted by `P03b_Wetness`: `(wetness, puddle, exposed, ripple)`. */
export const WEATHER_WETNESS_SIGNAL: LocalSignal = 'weather:WetnessMask';
export const RAIN_OCCLUSION_RESOLUTION = 512;

export type Vec3Tuple = readonly [number, number, number];

export interface WeatherSurfaceInputCpu {
  readonly albedo: Vec3Tuple;
  readonly metallic: number;
  readonly roughness: number;
  readonly worldPos: Vec3Tuple;
  readonly worldNormal: Vec3Tuple;
  readonly materialAO: number;
  readonly overheadMaxY: number | null;
  readonly wetness: number;
  readonly puddleStrength: number;
  readonly rippleIntensity: number;
  readonly rainOcclusion: boolean;
  readonly timeSec: number;
}

export interface WeatherSurfaceOutputCpu {
  readonly albedo: Vec3Tuple;
  readonly roughness: number;
  readonly worldNormal: Vec3Tuple;
  readonly effectiveWetness: number;
  readonly puddleMask: number;
  readonly exposedMask: number;
  readonly rippleStrength: number;
}

function clamp01(x: number): number {
  return Math.max(0, Math.min(1, x));
}

function smoothstepCpu(edge0: number, edge1: number, x: number): number {
  const t = clamp01((x - edge0) / Math.max(edge1 - edge0, 1e-6));
  return t * t * (3 - 2 * t);
}

function fractCpu(x: number): number {
  return x - Math.floor(x);
}

function hash21Cpu(px: number, pz: number): number {
  const h = Math.sin(px * 127.1 + pz * 311.7) * 43758.5453123;
  return fractCpu(h);
}

function hash22Cpu(px: number, pz: number): readonly [number, number] {
  return [
    fractCpu(Math.sin(px * 127.1 + pz * 311.7) * 43758.5453),
    fractCpu(Math.sin(px * 269.5 + pz * 183.3) * 43758.5453),
  ];
}

/** Deterministic multi-octave world-XZ puddle heightfield noise in `[0, 1]`. */
export function evalPuddleNoiseCpu(wx: number, wz: number): number {
  const n1 = 0.5 + 0.5 * Math.sin(wx * 0.55 + Math.cos(wz * 0.48) * 1.4) * Math.cos(wz * 0.52 - Math.sin(wx * 0.41) * 1.2);
  const n2 = 0.5 + 0.5 * Math.sin(wx * 1.35 - wz * 1.15 + 0.7) * Math.cos(wx * 0.95 + wz * 1.45 - 0.5);
  return clamp01(n1 * 0.65 + n2 * 0.35);
}

/**
 * Deterministic animated concentric raindrop ripple normal perturbation
 * `(dHx, dHz, rippleStrength)` matching GPU `evalRaindropRipplesTsl` verbatim.
 */
export function evalRaindropRipplesCpu(
  wx: number,
  wz: number,
  timeSec: number,
): readonly [number, number, number] {
  let dHx = 0;
  let dHz = 0;
  let ampSum = 0;
  const layers: readonly (readonly [number, number, number])[] = [
    [2.4, 0.85, 0.0],
    [4.1, 1.15, 0.37],
  ];
  for (const [scale, speed, phaseBias] of layers) {
    const gx = wx * scale;
    const gz = wz * scale;
    const ix = Math.floor(gx);
    const iz = Math.floor(gz);
    const fx = gx - ix;
    const fz = gz - iz;
    const [cxRaw, czRaw] = hash22Cpu(ix, iz);
    const cx = 0.22 + 0.56 * cxRaw;
    const cz = 0.22 + 0.56 * czRaw;
    const phase = hash21Cpu(ix + 19.3, iz + 47.1) + phaseBias;
    const life = fractCpu(timeSec * speed + phase);
    const dx = fx - cx;
    const dz = fz - cz;
    const dist = Math.hypot(dx, dz);
    const ringRadius = life * 0.42;
    const delta = dist - ringRadius;
    const ringEnv = Math.exp(-(delta * delta) / (0.055 * 0.055));
    const fade = Math.pow(1 - life, 1.5) * (dist < 0.48 ? 1 : 0);
    const wave = Math.sin(delta * 42.0) * ringEnv * fade;
    const invDist = dist > 1e-4 ? 1 / dist : 0;
    dHx += dx * invDist * wave * 0.22;
    dHz += dz * invDist * wave * 0.22;
    ampSum += Math.abs(wave) * 0.5;
  }
  return [dHx, dHz, clamp01(ampSum)];
}

/**
 * Pure float64 CPU physical wetness oracle (Lekner-Dorf porous water-film
 * internal-reflection darkening, roughness drop, puddle normal flattening,
 * raindrop ripples, and overhead shelter occlusion).
 */
export function evaluateWeatherSurfaceCpu(
  input: WeatherSurfaceInputCpu,
): WeatherSurfaceOutputCpu {
  const wetGlobal = clamp01(input.wetness);
  const puddleStr = clamp01(input.puddleStrength);
  const rippleStr = clamp01(input.rippleIntensity);
  const nLen = Math.hypot(input.worldNormal[0], input.worldNormal[1], input.worldNormal[2]) || 1;
  const nx = input.worldNormal[0] / nLen;
  const ny = input.worldNormal[1] / nLen;
  const nz = input.worldNormal[2] / nLen;

  // Overhead shelter test: roof/eave >= 0.25m above surface blocks direct rain
  let shelterBlocked = 0;
  if (input.rainOcclusion && input.overheadMaxY !== null) {
    shelterBlocked = smoothstepCpu(0.18, 0.48, input.overheadMaxY - input.worldPos[1]);
  }
  const skyFacing = smoothstepCpu(-0.08, 0.35, ny);
  const aoAccess = 0.35 + 0.65 * clamp01(input.materialAO);
  const exposedMask = clamp01((1 - shelterBlocked) * skyFacing * aoAccess);
  const effectiveWetness = clamp01(wetGlobal * exposedMask);

  // Porous linear albedo darkening (metals & mirror-smooth surfaces barely darken)
  const porosity = clamp01((1 - clamp01(input.metallic)) * smoothstepCpu(0.12, 0.85, clamp01(input.roughness)));
  const darkenMix = effectiveWetness * porosity;
  const darkenExp = 1.0 + 0.85 * darkenMix;
  const darkenGain = 1.0 - 0.32 * darkenMix;
  const albedo: Vec3Tuple = [
    input.albedo[0] * (1 - darkenMix) + Math.pow(Math.max(input.albedo[0], 1e-4), darkenExp) * darkenGain * darkenMix,
    input.albedo[1] * (1 - darkenMix) + Math.pow(Math.max(input.albedo[1], 1e-4), darkenExp) * darkenGain * darkenMix,
    input.albedo[2] * (1 - darkenMix) + Math.pow(Math.max(input.albedo[2], 1e-4), darkenExp) * darkenGain * darkenMix,
  ];

  // Horizontal puddle formation in low-noise upward flats
  const flatMask = smoothstepCpu(0.84, 0.96, ny);
  const pNoise = evalPuddleNoiseCpu(input.worldPos[0], input.worldPos[2]);
  const threshold = 1.0 - puddleStr * 0.82;
  const puddleMask = clamp01(
    flatMask * smoothstepCpu(threshold - 0.08, threshold + 0.14, pNoise) * effectiveWetness * (puddleStr > 0.001 ? 1 : 0),
  );

  // Roughness reduction (damp film -> glossy; puddle -> mirror-smooth ~0.035)
  const r0 = clamp01(input.roughness);
  const wetRough = r0 * (1 - effectiveWetness * 0.85) + Math.min(r0, 0.14) * (effectiveWetness * 0.85);
  const roughness = wetRough * (1 - puddleMask) + 0.035 * puddleMask;

  // Normal flattening in puddles + concentric raindrop ripples
  const flatBlend = puddleMask * 0.92;
  let outNx = nx * (1 - flatBlend);
  let outNy = ny * (1 - flatBlend) + 1.0 * flatBlend;
  let outNz = nz * (1 - flatBlend);
  const [rDx, rDz, rAmp] = evalRaindropRipplesCpu(input.worldPos[0], input.worldPos[2], input.timeSec);
  const rippleWeight = puddleMask * rippleStr;
  outNx += rDx * rippleWeight;
  outNz += rDz * rippleWeight;
  const outLen = Math.hypot(outNx, outNy, outNz) || 1;

  return {
    albedo,
    roughness,
    worldNormal: [outNx / outLen, outNy / outLen, outNz / outLen],
    effectiveWetness,
    puddleMask,
    exposedMask,
    rippleStrength: clamp01(rAmp * rippleWeight),
  };
}

export interface WeatherStats {
  readonly enabled: boolean;
  readonly wetness: number;
  readonly puddleStrength: number;
  readonly rippleIntensity: number;
  readonly rainOcclusion: boolean;
  readonly rainMapCaptures: number;
  readonly rainHalfExtent: number;
}

/**
 * Top-down orthographic Rain-Occlusion Depth Map & Weather uniform controller.
 * Captures the highest opaque surface `worldY` from directly overhead (`+Y -> -Y`)
 * so roofs, overhangs, awnings, and balconies keep sheltered ground dry.
 */
export class WeatherWetnessSystem {
  /** Optional water supply for a scene with persistent, spatially varying meltwater. */
  surfaceWetness?: (worldNormal: TslNode, packedMaterial: TslNode) => TslNode;
  readonly rainOcclusionRT: RenderTarget;
  readonly rainCamera: OrthographicCamera;
  readonly uniforms: {
    readonly enabled: TslUniform<number>;
    readonly wetness: TslUniform<number>;
    readonly puddleStrength: TslUniform<number>;
    readonly rippleIntensity: TslUniform<number>;
    readonly rainOcclusionOn: TslUniform<number>;
    readonly rainCenterXZ: TslUniform<Vector3>;
    readonly rainHalfExtent: TslUniform<number>;
  };

  private readonly rainHeightMaterial: MeshBasicNodeMaterial;
  private readonly clearRain = new Color(-1000, 0, 0);
  private readonly tmpBox = new Box3();
  private readonly tmpItemBox = new Box3();
  private lastSceneSignature = '';
  private lastCamX = Number.NaN;
  private lastCamZ = Number.NaN;
  private rainCaptures = 0;

  constructor(private readonly session: RenderSession) {
    this.rainOcclusionRT = new RenderTarget(RAIN_OCCLUSION_RESOLUTION, RAIN_OCCLUSION_RESOLUTION, {
      type: HalfFloatType,
      format: RGBAFormat,
      minFilter: LinearFilter,
      magFilter: LinearFilter,
      depthBuffer: true,
    });
    this.rainCamera = new OrthographicCamera(-20, 20, 20, -20, 0.2, 200);

    this.uniforms = {
      enabled: uniform(0),
      wetness: uniform(0.75),
      puddleStrength: uniform(0.65),
      rippleIntensity: uniform(0.7),
      rainOcclusionOn: uniform(1),
      rainCenterXZ: uniform(new Vector3(0, 0, 0)),
      rainHalfExtent: uniform(24),
    };

    // Write world-space Y height of the highest overhead surface (`.r = worldY, .a = 1`)
    this.rainHeightMaterial = new MeshBasicNodeMaterial();
    this.rainHeightMaterial.side = DoubleSide;
    this.rainHeightMaterial.blending = NoBlending;
    assignMaterialNodes(this.rainHeightMaterial, {
      fragmentNode: vec4(positionWorld.y, float(0), float(0), float(1)),
    });
  }

  getStats(): WeatherStats {
    return {
      enabled: this.uniforms.enabled.value > 0.5,
      wetness: this.uniforms.wetness.value,
      puddleStrength: this.uniforms.puddleStrength.value,
      rippleIntensity: this.uniforms.rippleIntensity.value,
      rainOcclusion: this.uniforms.rainOcclusionOn.value > 0.5,
      rainMapCaptures: this.rainCaptures,
      rainHalfExtent: this.uniforms.rainHalfExtent.value,
    };
  }

  /** Force a fresh overhead rain-occlusion capture on next active frame (e.g. after scene switch). */
  invalidateRainMap(): void {
    this.lastSceneSignature = '';
  }

  /**
   * Dirty-cached top-down orthographic capture of highest opaque `worldY`.
   * Re-captures only when the scene mesh count/bounds change or camera shifts > 5m.
   */
  captureRainOcclusionIfNeeded(): void {
    if (this.uniforms.enabled.value < 0.5 || this.uniforms.rainOcclusionOn.value < 0.5) return;

    const opaque = this.session.platform.queues.opaque;
    const camPos = this.session.platform.camera.position;
    const sig = `${opaque.length}|${opaque[0]?.id ?? ''}|${opaque[opaque.length - 1]?.id ?? ''}`;
    const moved = !Number.isFinite(this.lastCamX)
      || Math.hypot(camPos.x - this.lastCamX, camPos.z - this.lastCamZ) > 5.0;

    if (sig === this.lastSceneSignature && !moved) return;

    // Scan ALL opaque meshes for accurate scene XZ/Y bounds (no 256-mesh cap)
    // and collect alpha-cutout foliage/trellises to exclude from solid roof occlusion.
    this.tmpBox.makeEmpty();
    const hiddenCutouts: Array<{ mesh: { visible: boolean }; prevVisible: boolean }> = [];
    for (let i = 0; i < opaque.length; i += 1) {
      const item = opaque[i]!;
      item.mesh.updateWorldMatrix(true, false);
      const geo = item.mesh.geometry;
      if (geo) {
        if (!geo.boundingBox) geo.computeBoundingBox();
        if (geo.boundingBox) {
          this.tmpItemBox.copy(geo.boundingBox).applyMatrix4(item.mesh.matrixWorld);
        } else {
          this.tmpItemBox.setFromObject(item.mesh);
        }
      } else {
        this.tmpItemBox.setFromObject(item.mesh);
      }
      if (!this.tmpItemBox.isEmpty()) this.tmpBox.union(this.tmpItemBox);
      if ((item.desc.implicitAlphaMask || item.desc.alphaTest > 0) && item.mesh.visible) {
        hiddenCutouts.push({ mesh: item.mesh, prevVisible: item.mesh.visible });
      }
    }

    const maxY = this.tmpBox.isEmpty() ? 30 : Math.max(this.tmpBox.max.y + 4, camPos.y + 12);
    const minY = this.tmpBox.isEmpty() ? -10 : Math.min(this.tmpBox.min.y - 4, camPos.y - 12);
    const sceneHalfXZ = this.tmpBox.isEmpty()
      ? 24
      : Math.max(
          Math.abs(this.tmpBox.max.x - this.tmpBox.min.x) * 0.55,
          Math.abs(this.tmpBox.max.z - this.tmpBox.min.z) * 0.55,
        );
    const halfExtent = Math.max(10, Math.min(40, sceneHalfXZ));
    const cx = this.tmpBox.isEmpty() ? camPos.x : (sceneHalfXZ <= 36 ? (this.tmpBox.min.x + this.tmpBox.max.x) * 0.5 : camPos.x);
    const cz = this.tmpBox.isEmpty() ? camPos.z : (sceneHalfXZ <= 36 ? (this.tmpBox.min.z + this.tmpBox.max.z) * 0.5 : camPos.z);

    this.uniforms.rainCenterXZ.value.set(cx, maxY, cz);
    this.uniforms.rainHalfExtent.value = halfExtent;

    // Top-down orthographic camera looking straight down `-Y`, with `up = (0, 0, -1)`
    // so `+X` maps to right (`u -> 1`) and `+Z` maps to bottom (`v -> 1`).
    this.rainCamera.position.set(cx, maxY + 2, cz);
    this.rainCamera.up.set(0, 0, -1);
    this.rainCamera.lookAt(cx, minY, cz);
    this.rainCamera.left = -halfExtent;
    this.rainCamera.right = halfExtent;
    this.rainCamera.top = halfExtent;
    this.rainCamera.bottom = -halfExtent;
    this.rainCamera.near = 0.2;
    this.rainCamera.far = Math.max(20, (maxY + 2) - minY + 4);
    this.rainCamera.updateProjectionMatrix();
    this.rainCamera.updateMatrixWorld(true);
    this.rainCamera.layers.set(0);

    const renderer = this.session.platform.renderer;
    const scene = this.session.platform.scene;
    const prevOverride = scene.overrideMaterial;
    const prevAutoClear = renderer.autoClear;
    for (const entry of hiddenCutouts) {
      entry.mesh.visible = false;
    }
    try {
      scene.overrideMaterial = this.rainHeightMaterial;
      renderer.autoClear = false;
      renderer.setRenderTarget(this.rainOcclusionRT);
      renderer.setClearColor(this.clearRain, 0);
      renderer.clear();
      renderer.render(scene, this.rainCamera);
    } finally {
      for (const entry of hiddenCutouts) {
        entry.mesh.visible = entry.prevVisible;
      }
      scene.overrideMaterial = prevOverride;
      renderer.setRenderTarget(null);
      renderer.autoClear = prevAutoClear;
    }

    this.lastSceneSignature = sig;
    this.lastCamX = camPos.x;
    this.lastCamZ = camPos.z;
    this.rainCaptures += 1;
  }

  /**
   * GPU TSL twin of `evaluateWeatherSurfaceCpu`, returning modified albedo,
   * roughness, view-space normal, and diagnostic `(wetness, puddle, exposed, ripple)`.
   */
  evaluateWeatherTsl(
    albedo: TslNode,
    metallic: TslNode,
    roughness: TslNode,
    materialAO: TslNode,
    worldPos: TslNode,
    worldN: TslNode,
    packedMaterial?: TslNode,
  ): {
    readonly outAlbedo: TslNode;
    readonly outRoughness: TslNode;
    readonly outWorldNormal: TslNode;
    readonly maskVec4: TslNode;
  } {
    const u = this.uniforms;
    const f = this.session.frameUniforms;

    const smoothstepTsl = (e0: TslNode, e1: TslNode, x: TslNode): TslNode => {
      const t = clamp(x.sub(e0).div(max(e1.sub(e0), float(1e-5))), float(0), float(1));
      return t.mul(t).mul(float(3).sub(t.mul(2)));
    };

    // 1. Overhead shelter rain-occlusion test via top-down RainDepthMap
    const rainU = worldPos.x.sub(u.rainCenterXZ.x).div(max(u.rainHalfExtent.mul(2), float(1))).add(0.5);
    const rainV = worldPos.z.sub(u.rainCenterXZ.z).div(max(u.rainHalfExtent.mul(2), float(1))).add(0.5);
    const inRain = step(float(0.005), rainU).mul(step(rainU, float(0.995)))
      .mul(step(float(0.005), rainV)).mul(step(rainV, float(0.995)));
    const rainSample = textureLevel(
      this.rainOcclusionRT.texture,
      clamp(vec2(rainU, rainV), vec2(0.005), vec2(0.995)),
      0,
    );
    const hasRainHit = step(float(0.5), rainSample.a).mul(inRain);
    const overheadGap = rainSample.r.sub(worldPos.y);
    const shelterBlocked = smoothstepTsl(float(0.18), float(0.48), overheadGap)
      .mul(hasRainHit)
      .mul(u.rainOcclusionOn);

    const skyFacing = smoothstepTsl(float(-0.08), float(0.35), worldN.y);
    const aoAccess = float(0.35).add(clamp(materialAO, float(0), float(1)).mul(0.65));
    const exposedMask = clamp(float(1).sub(shelterBlocked).mul(skyFacing).mul(aoAccess), float(0), float(1));
    const supply = packedMaterial && this.surfaceWetness
      ? this.surfaceWetness(worldN, packedMaterial) : u.wetness;
    const effWet = clamp(supply.mul(exposedMask).mul(u.enabled), float(0), float(1));

    // 2. Porous wet linear albedo darkening (Lekner-Dorf internal reflection)
    const porosity = clamp(
      float(1).sub(clamp(metallic, float(0), float(1)))
        .mul(smoothstepTsl(float(0.12), float(0.85), clamp(roughness, float(0), float(1)))),
      float(0),
      float(1),
    );
    const darkenMix = effWet.mul(porosity);
    const darkenExp = float(1).add(darkenMix.mul(0.85));
    const darkenGain = float(1).sub(darkenMix.mul(0.32));
    const safeAlb = max(albedo, vec3(1e-4));
    const darkAlb = vec3(
      pow(safeAlb.r, darkenExp),
      pow(safeAlb.g, darkenExp),
      pow(safeAlb.b, darkenExp),
    ).mul(darkenGain);
    const outAlbedo = mix(albedo, darkAlb, darkenMix);

    // 3. Multi-octave world-XZ puddle noise on horizontal upward flats
    const wx = worldPos.x;
    const wz = worldPos.z;
    const n1 = float(0.5).add(
      sin(wx.mul(0.55).add(cos(wz.mul(0.48)).mul(1.4)))
        .mul(cos(wz.mul(0.52).sub(sin(wx.mul(0.41)).mul(1.2))))
        .mul(0.5),
    );
    const n2 = float(0.5).add(
      sin(wx.mul(1.35).sub(wz.mul(1.15)).add(0.7))
        .mul(cos(wx.mul(0.95).add(wz.mul(1.45)).sub(0.5)))
        .mul(0.5),
    );
    const pNoise = clamp(n1.mul(0.65).add(n2.mul(0.35)), float(0), float(1));
    const flatMask = smoothstepTsl(float(0.84), float(0.96), worldN.y);
    const pThresh = float(1).sub(u.puddleStrength.mul(0.82));
    const puddleMask = clamp(
      flatMask
        .mul(smoothstepTsl(pThresh.sub(0.08), pThresh.add(0.14), pNoise))
        .mul(effWet)
        .mul(step(float(0.001), u.puddleStrength)),
      float(0),
      float(1),
    );

    // 4. Roughness drop (wet film -> glossy; puddle -> mirror-smooth 0.035)
    const r0 = clamp(roughness, float(0.02), float(1));
    const wetRough = mix(r0, min(r0, float(0.14)), effWet.mul(0.85));
    const outRoughness = mix(wetRough, float(0.035), puddleMask);

    // 5. Puddle normal flattening + 2-layer deterministic animated concentric raindrop ripples
    const timeSec = f.frame.div(60);
    const rippleLayer = (scale: number, speed: number, phaseBias: number) => {
      const gx = wx.mul(scale);
      const gz = wz.mul(scale);
      const ix = floor(gx);
      const iz = floor(gz);
      const fx = gx.sub(ix);
      const fz = gz.sub(iz);
      const cxRaw = fract(sin(ix.mul(127.1).add(iz.mul(311.7))).mul(43758.5453));
      const czRaw = fract(sin(ix.mul(269.5).add(iz.mul(183.3))).mul(43758.5453));
      const cx = float(0.22).add(cxRaw.mul(0.56));
      const cz = float(0.22).add(czRaw.mul(0.56));
      const phase = fract(sin(ix.add(19.3).mul(127.1).add(iz.add(47.1).mul(311.7))).mul(43758.5453)).add(phaseBias);
      const life = fract(timeSec.mul(speed).add(phase));
      const dx = fx.sub(cx);
      const dz = fz.sub(cz);
      const dist = sqrt(dx.mul(dx).add(dz.mul(dz)).add(1e-6));
      const ringR = life.mul(0.42);
      const delta = dist.sub(ringR);
      const env = exp(delta.mul(delta).div(float(0.055 * 0.055)).negate());
      const fade = pow(max(float(1).sub(life), float(0)), float(1.5)).mul(step(dist, float(0.48)));
      const wave = sin(delta.mul(42.0)).mul(env).mul(fade);
      return {
        dx: dx.div(dist).mul(wave).mul(0.22),
        dz: dz.div(dist).mul(wave).mul(0.22),
        amp: abs(wave).mul(0.5),
      };
    };
    const rL1 = rippleLayer(2.4, 0.85, 0.0);
    const rL2 = rippleLayer(4.1, 1.15, 0.37);
    const rippleWeight = puddleMask.mul(u.rippleIntensity);
    const flatN = mix(worldN, vec3(0, 1, 0), puddleMask.mul(0.92));
    const rippleN = flatN.add(
      vec3(rL1.dx.add(rL2.dx), float(0), rL1.dz.add(rL2.dz)).mul(rippleWeight),
    );
    const outWorldNormal = normalize(rippleN);
    const rippleStrength = clamp(rL1.amp.add(rL2.amp).mul(rippleWeight), float(0), float(1));

    return {
      outAlbedo,
      outRoughness,
      outWorldNormal,
      maskVec4: vec4(effWet, puddleMask, exposedMask, rippleStrength),
    };
  }

  dispose(): void {
    this.rainOcclusionRT.dispose();
    this.rainHeightMaterial.dispose();
  }
}
