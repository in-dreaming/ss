/**
 * §5.3 — Box/Sphere Parallax-Corrected Local Reflection Probe Array
 *        (`P04e_ReflectionProbe`, `reflection.fallback = 'probe'`)
 *        + Optional Planar Mirror/Water Reflection (`P07d_PlanarReflection`,
 *        `reflection.planarReflection`).
 *
 * Replaces the old `0.25 * envDiffAvg * albedo` diffuse placeholder with:
 *  1. Up to 8 local reflection probes (`shape: 'box' | 'sphere'`) packed into a
 *     read-only WebGPU storage buffer (4 vec4 per probe: oriented box OBB or
 *     sphere proxy volume, independent capture origin, smooth boundary blend).
 *  2. On-demand 6-face GPU cubemap capture (`384x64 RGBA16F` strip) using a
 *     pipeline-agnostic world-space lit capture material (`positionWorld` /
 *     `normalWorld`), prefiltered in 3D direction space (9-tap spherical cone
 *     gather, zero octahedral seam distortion) into an `8 probes x 5 roughness
 *     LODs` (`512x320 RGBA16F`) octahedral probe atlas (`refl:ProbeAtlas`).
 *  3. Lagarde 2012 Parallax-Corrected Cubemap (PCC) ray-OBB / ray-sphere exit
 *     intersection in both CPU (`evaluateParallaxProbesCpu`) and TSL
 *     (`evaluateParallaxProbesTsl`).
 *  4. Optional right-handed mirrored-camera Planar Reflection pass
 *     (`P07d_PlanarReflection` -> `refl:PlanarReflection`), with world-space
 *     clip-plane `discard()` (`y < planarHeight + eps`) and exact
 *     `planarVP * mainCameraWorld` projective lookup + normal-ripple offset.
 */
import {
  Color,
  DoubleSide,
  Matrix4,
  MeshBasicNodeMaterial,
  PerspectiveCamera,
  Vector3,
  Vector4,
  WebGPUCoordinateSystem,
  type Material,
  type RenderTarget,
  type Side,
} from 'three/webgpu';
import {
  Fn,
  If,
  Loop,
  StorageBufferAttribute,
  abs,
  assignMaterialNodes,
  clamp,
  color,
  dot,
  dotMatrixRows,
  float,
  floor,
  makeFullscreenMaterial,
  max,
  min,
  mix,
  normalWorld,
  normalize,
  positionWorld,
  select,
  sign,
  sqrt,
  step,
  storage,
  texture,
  textureLevel,
  uint,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
  type MatrixRowUniforms,
  type TslNode,
  type TslStorageAttribute,
  type TslStorageNode,
  type TslUniform,
} from '../../platform/three/tsl.js';
import {
  makeRenderTarget,
  type MeshRenderItem,
  type PbrSurfaceDesc,
} from '../../platform/three/createPlatform.js';
import { matrixRows } from '../../platform/three/frameMatrices.js';
import { readRenderTargetStats } from '../../platform/three/readback.js';
import { factorRGBA } from '../../scene/materialHeuristics.js';
import type { SignalStats } from '../../runtime/types.js';
import type { LocalSignal } from '../graph/types.js';
import { effectiveIntensity, type LightSpec } from '../lighting/lightTypes.js';
import type { RenderSession } from '../session/RenderSession.js';

export const REFLECTION_PROBE_ATLAS_SIGNAL: LocalSignal = 'refl:ProbeAtlas';
export const PLANAR_REFLECTION_SIGNAL: LocalSignal = 'refl:PlanarReflection';

export const MAX_REFLECTION_PROBES = 8;
export const PROBE_STRIDE = 4; // 4 vec4 per probe
export const PROBE_LOD_LEVELS = 5;
export const PROBE_MAX_LOD = PROBE_LOD_LEVELS - 1;
export const PROBE_CELL_SIZE = 64;
export const PROBE_ATLAS_W = PROBE_CELL_SIZE * MAX_REFLECTION_PROBES;
export const PROBE_ATLAS_H = PROBE_CELL_SIZE * PROBE_LOD_LEVELS;
export const PROBE_CUBE_FACE_SIZE = 64;

export type ProbeShape = 'box' | 'sphere';
export type Vec3 = readonly [number, number, number];

export interface ReflectionProbeSpec {
  readonly id: string;
  readonly shape: ProbeShape;
  /** World-space proxy volume centre. */
  readonly center: Vec3;
  /** For `box`: half-extents `(hx, hy, hz)`; for `sphere`: `[r, r, r]` (or set `radius`). */
  readonly halfExtents?: Vec3;
  /** Optional sphere radius in metres when `shape === 'sphere'`. */
  readonly radius?: number;
  /** World-space cubemap capture origin (defaults to `center`). */
  readonly capturePosition?: Vec3;
  /** Optional yaw rotation around world +Y in radians (`box` OBB orientation). */
  readonly yawRadians?: number;
  /** Boundary fade fraction in `(0, 1]` (defaults to `0.18`). */
  readonly blendDistance?: number;
  /** Radiance multiplier (defaults to `1.0`). */
  readonly intensity?: number;
}

export interface ParallaxHitCpu {
  readonly hit: boolean;
  readonly weight: number;
  readonly hitPointWorld: Vec3;
  readonly correctedDirWorld: Vec3;
  readonly tExit: number;
}

// ---------------------------------------------------------------------------
// Pure CPU math & unit-test oracles (octahedral + Box/Sphere PCC + planar)
// ---------------------------------------------------------------------------

export function octEncodeCpu(dir: Vec3): readonly [number, number] {
  const l1 = Math.max(Math.abs(dir[0]) + Math.abs(dir[1]) + Math.abs(dir[2]), 1e-8);
  let px = dir[0] / l1;
  let py = dir[1] / l1;
  if (dir[2] < 0) {
    const ox = (1 - Math.abs(py)) * (px >= 0 ? 1 : -1);
    const oy = (1 - Math.abs(px)) * (py >= 0 ? 1 : -1);
    px = ox;
    py = oy;
  }
  return [px * 0.5 + 0.5, py * 0.5 + 0.5];
}

export function octDecodeCpu(octUv: readonly [number, number]): Vec3 {
  const fx = octUv[0] * 2 - 1;
  const fy = octUv[1] * 2 - 1;
  const vz = 1 - Math.abs(fx) - Math.abs(fy);
  const t = Math.max(-vz, 0);
  const vx = fx + (fx >= 0 ? -t : t);
  const vy = fy + (fy >= 0 ? -t : t);
  const len = Math.max(Math.hypot(vx, vy, vz), 1e-8);
  return [vx / len, vy / len, vz / len];
}

function smoothstepCpu(e0: number, e1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - e0) / Math.max(e1 - e0, 1e-6)));
  return t * t * (3 - 2 * t);
}

/**
 * Lagarde 2012 Parallax-Corrected Cubemap ray intersection for a single
 * oriented `box` (OBB) or `sphere` probe.
 */
export function intersectParallaxProbeCpu(
  probe: ReflectionProbeSpec,
  worldPos: Vec3,
  worldReflDir: Vec3,
): ParallaxHitCpu {
  const dirLen = Math.max(Math.hypot(worldReflDir[0], worldReflDir[1], worldReflDir[2]), 1e-8);
  const rw: Vec3 = [worldReflDir[0] / dirLen, worldReflDir[1] / dirLen, worldReflDir[2] / dirLen];
  const yaw = probe.yawRadians ?? 0;
  const c = Math.cos(yaw);
  const s = Math.sin(yaw);

  // World -> probe local (yaw around +Y).
  const toLocal = (v: Vec3): Vec3 => [
    c * v[0] + s * v[2],
    v[1],
    -s * v[0] + c * v[2],
  ];
  const toWorld = (v: Vec3): Vec3 => [
    c * v[0] - s * v[2],
    v[1],
    s * v[0] + c * v[2],
  ];

  const rel: Vec3 = [
    worldPos[0] - probe.center[0],
    worldPos[1] - probe.center[1],
    worldPos[2] - probe.center[2],
  ];
  const p = toLocal(rel);
  const r = toLocal(rw);
  const blend = Math.max(0.02, Math.min(1, probe.blendDistance ?? 0.18));

  let normDist = 2;
  let tExit = 0;

  const rFallback = probe.radius ?? 4;
  const ext = probe.halfExtents ?? [rFallback, rFallback, rFallback];
  const maxNorm = 1 + 0.5 * blend;
  let pRay: Vec3 = p;

  if (probe.shape === 'sphere') {
    const radius = Math.max(0.05, probe.radius ?? ext[0]);
    const dist = Math.hypot(p[0], p[1], p[2]);
    normDist = dist / radius;
    if (normDist >= maxNorm) {
      return { hit: false, weight: 0, hitPointWorld: worldPos, correctedDirWorld: rw, tExit: 0 };
    }
    if (dist > radius * 0.998 && dist > 1e-6) {
      const k = (radius * 0.998) / dist;
      pRay = [p[0] * k, p[1] * k, p[2] * k];
    }
    const pRaySq = pRay[0] * pRay[0] + pRay[1] * pRay[1] + pRay[2] * pRay[2];
    const b = pRay[0] * r[0] + pRay[1] * r[1] + pRay[2] * r[2];
    const c0 = pRaySq - radius * radius;
    const disc = Math.max(b * b - c0, 0);
    tExit = Math.max(-b + Math.sqrt(disc), 0);
  } else {
    const hx = Math.max(0.05, ext[0]);
    const hy = Math.max(0.05, ext[1]);
    const hz = Math.max(0.05, ext[2]);
    normDist = Math.max(Math.abs(p[0]) / hx, Math.abs(p[1]) / hy, Math.abs(p[2]) / hz);
    if (normDist >= maxNorm) {
      return { hit: false, weight: 0, hitPointWorld: worldPos, correctedDirWorld: rw, tExit: 0 };
    }
    pRay = [
      Math.max(-hx * 0.998, Math.min(hx * 0.998, p[0])),
      Math.max(-hy * 0.998, Math.min(hy * 0.998, p[1])),
      Math.max(-hz * 0.998, Math.min(hz * 0.998, p[2])),
    ];
    const axisSlab = (pi: number, ri: number, hi: number): number => {
      const safeR = Math.abs(ri) < 1e-6 ? (ri >= 0 ? 1e-6 : -1e-6) : ri;
      const t1 = (-hi - pi) / safeR;
      const t2 = (hi - pi) / safeR;
      return Math.max(t1, t2);
    };
    tExit = Math.max(
      0,
      Math.min(axisSlab(pRay[0], r[0], hx), axisSlab(pRay[1], r[1], hy), axisSlab(pRay[2], r[2], hz)),
    );
  }

  const weight = smoothstepCpu(0, blend, maxNorm - normDist) * (probe.intensity ?? 1);
  const localHit: Vec3 = [pRay[0] + r[0] * tExit, pRay[1] + r[1] * tExit, pRay[2] + r[2] * tExit];
  const worldHitRel = toWorld(localHit);
  const hitPointWorld: Vec3 = [
    probe.center[0] + worldHitRel[0],
    probe.center[1] + worldHitRel[1],
    probe.center[2] + worldHitRel[2],
  ];
  const cap = probe.capturePosition ?? probe.center;
  const dx = hitPointWorld[0] - cap[0];
  const dy = hitPointWorld[1] - cap[1];
  const dz = hitPointWorld[2] - cap[2];
  const dLen = Math.max(Math.hypot(dx, dy, dz), 1e-8);
  return {
    hit: weight > 0,
    weight,
    hitPointWorld,
    correctedDirWorld: [dx / dLen, dy / dLen, dz / dLen],
    tExit,
  };
}

/** Mirror a 3D point across horizontal plane `y = planeHeight`. */
export function mirrorPointAcrossHorizontalPlaneCpu(point: Vec3, planeHeight: number): Vec3 {
  return [point[0], 2 * planeHeight - point[1], point[2]];
}

/** Default per-scene Box & Sphere reflection probes. */
export function defaultSceneReflectionProbes(
  sceneId: string,
  center: Vec3,
  radius: number,
  focusCenter?: Vec3,
  focusRadius?: number,
): ReflectionProbeSpec[] {
  if (sceneId === 't01_color_bounce_box') {
    return [{
      id: 't01_room_box',
      shape: 'box',
      center: [0, 1.5, 0],
      halfExtents: [2.02, 1.52, 2.02],
      capturePosition: [0, 1.45, 0],
      blendDistance: 0.12,
      intensity: 1.0,
    }];
  }
  if (sceneId === 't05_lighting_lab') {
    return [
      {
        id: 't05_brdf_screen_box',
        shape: 'box',
        center: [3.4, 1.65, -4.5],
        halfExtents: [3.5, 1.75, 4.8],
        capturePosition: [3.4, 1.35, -3.6],
        blendDistance: 0.16,
        intensity: 1.0,
      },
      {
        id: 't05_gallery_sphere',
        shape: 'sphere',
        center: [-2.4, 1.6, -10.5],
        halfExtents: [6.2, 6.2, 6.2],
        capturePosition: [-2.4, 1.5, -10.5],
        blendDistance: 0.22,
        intensity: 1.0,
      },
      {
        id: 't05_corridor_box',
        shape: 'box',
        center: [0, 1.7, -16.0],
        halfExtents: [6.9, 1.8, 16.0],
        capturePosition: [0, 1.6, -15.0],
        blendDistance: 0.15,
        intensity: 0.95,
      },
    ];
  }
  const fc = focusCenter ?? center;
  const fr = Math.max(2, focusRadius ?? radius * 0.45);
  const outer = Math.max(fr * 1.4, radius * 0.85);
  return [
    {
      id: `${sceneId}_focus_box`,
      shape: 'box',
      center: fc,
      halfExtents: [fr, Math.max(2, fr * 0.6), fr],
      capturePosition: fc,
      blendDistance: 0.2,
      intensity: 1.0,
    },
    {
      id: `${sceneId}_outer_sphere`,
      shape: 'sphere',
      center,
      halfExtents: [outer, outer, outer],
      capturePosition: fc,
      blendDistance: 0.25,
      intensity: 0.9,
    },
  ];
}

// ---------------------------------------------------------------------------
// TSL Octahedral + 6-face Cube Strip + World-Space Capture Material
// ---------------------------------------------------------------------------

function octEncodeTsl(dir: TslNode): TslNode {
  const l1 = max(abs(dir.x).add(abs(dir.y)).add(abs(dir.z)), float(1e-6));
  const p = dir.xy.div(l1);
  const sx = select(p.x.greaterThanEqual(0), float(1), float(-1));
  const sy = select(p.y.greaterThanEqual(0), float(1), float(-1));
  const folded = vec2(float(1).sub(abs(p.y)).mul(sx), float(1).sub(abs(p.x)).mul(sy));
  const oct = select(dir.z.lessThan(0), folded, p);
  return oct.mul(0.5).add(0.5);
}

function octDecodeTsl(octUv: TslNode): TslNode {
  const f = octUv.mul(2).sub(1);
  const vz = float(1).sub(abs(f.x)).sub(abs(f.y));
  const t = max(vz.negate(), float(0));
  const vx = f.x.add(select(f.x.greaterThanEqual(0), t.negate(), t));
  const vy = f.y.add(select(f.y.greaterThanEqual(0), t.negate(), t));
  return normalize(vec3(vx, vy, vz));
}

/**
 * Six right-handed cube-face camera bases `(forward, right, up)` satisfying
 * `right x up = -forward` (`det([right, up, -forward]) = +1`).
 */
const CUBE_FACE_BASES: ReadonlyArray<{
  readonly forward: Vec3;
  readonly right: Vec3;
  readonly up: Vec3;
}> = [
  { forward: [1, 0, 0], right: [0, 0, -1], up: [0, 1, 0] },   // 0: +X
  { forward: [-1, 0, 0], right: [0, 0, 1], up: [0, 1, 0] },   // 1: -X
  { forward: [0, 1, 0], right: [1, 0, 0], up: [0, 0, 1] },    // 2: +Y
  { forward: [0, -1, 0], right: [1, 0, 0], up: [0, 0, -1] },  // 3: -Y
  { forward: [0, 0, 1], right: [-1, 0, 0], up: [0, 1, 0] },   // 4: +Z
  { forward: [0, 0, -1], right: [1, 0, 0], up: [0, 1, 0] },   // 5: -Z
];

function sampleCubeStripTsl(stripTex: unknown, worldDir: TslNode): TslNode {
  const d = normalize(worldDir);
  const ax = abs(d.x);
  const ay = abs(d.y);
  const az = abs(d.z);
  const isX = step(ay, ax).mul(step(az, ax));
  const isY = float(1).sub(isX).mul(step(az, ay));
  const isZ = clamp(float(1).sub(isX).sub(isY), 0, 1);

  const faceX = mix(float(0), float(1), step(d.x, 0));
  const faceY = mix(float(2), float(3), step(d.y, 0));
  const faceZ = mix(float(4), float(5), step(d.z, 0));
  const face = isX.mul(faceX).add(isY.mul(faceY)).add(isZ.mul(faceZ));

  const maX = max(ax, float(1e-5));
  const maY = max(ay, float(1e-5));
  const maZ = max(az, float(1e-5));

  // Exact projections matching CUBE_FACE_BASES (`ndc = (dot(d,R), dot(d,U))/dot(d,F)`).
  const ndcX = mix(d.z.negate(), d.z, step(d.x, 0)).div(maX);
  const ndcYX = d.y.div(maX);

  const ndcXY = d.x.div(maY);
  const ndcYY = mix(d.z, d.z.negate(), step(d.y, 0)).div(maY);

  const ndcXZ = mix(d.x.negate(), d.x, step(d.z, 0)).div(maZ);
  const ndcYZ = d.y.div(maZ);

  const ndc = vec2(
    isX.mul(ndcX).add(isY.mul(ndcXY)).add(isZ.mul(ndcXZ)),
    isX.mul(ndcYX).add(isY.mul(ndcYY)).add(isZ.mul(ndcYZ)),
  );
  const pad = 0.5 / PROBE_CUBE_FACE_SIZE;
  const localUV = vec2(
    clamp(ndc.x.mul(0.5).add(0.5), pad, 1 - pad),
    clamp(float(0.5).sub(ndc.y.mul(0.5)), pad, 1 - pad),
  );
  const stripUV = vec2(face.add(localUV.x).div(6), localUV.y);
  return textureLevel(stripTex, stripUV, 0).rgb;
}

const MAX_CAPTURE_LOCAL_LIGHTS = 8;

interface WorldCaptureUniforms {
  readonly sunDirWorld: TslUniform<Vector3>;
  readonly sunRadiance: TslUniform<Vector3>;
  readonly ambientIrradiance: TslUniform<Vector3>;
  /** `dot(vec4(worldPos, 1), clipPlane) < 0` discards the fragment. */
  readonly clipPlane: TslUniform<Vector4>;
  readonly localPosRange: readonly TslUniform<Vector4>[];
  readonly localColorCount: readonly TslUniform<Vector4>[];
}

interface RendererCaptureApi {
  setRenderTarget(target: RenderTarget | null): void;
  setClearColor(color: Color, alpha?: number): void;
  getClearColor(target: Color): Color;
  getClearAlpha(): number;
  clear(): void;
  render(scene: unknown, camera: unknown): void;
  autoClear: boolean;
}

function buildWorldCaptureMaterial(
  desc: PbrSurfaceDesc,
  u: WorldCaptureUniforms,
): MeshBasicNodeMaterial {
  const mat = new MeshBasicNodeMaterial();
  if (desc.side !== undefined) mat.side = desc.side as Side;
  mat.depthTest = true;
  mat.depthWrite = true;

  const [fr, fg, fb, fa] = factorRGBA(desc.baseColorFactor, [1, 1, 1, 1]);
  const cutoff = desc.alphaTest > 0
    ? desc.alphaTest
    : (desc.implicitAlphaMask && desc.map ? 0.5 : 0);

  const frag = Fn(() => {
    const planeDist = dot(vec4(positionWorld, 1), u.clipPlane);
    planeDist.lessThan(0).discard();

    const mapNode = desc.map ? texture(desc.map, uv()) : null;
    let albedo = mapNode
      ? mapNode.rgb
      : color(new Color(desc.baseColor[0], desc.baseColor[1], desc.baseColor[2]));
    if (desc.baseColorFactor) albedo = albedo.mul(vec3(fr, fg, fb));

    if (cutoff > 0 && mapNode) {
      mapNode.a.mul(fa).lessThanEqual(float(cutoff)).discard();
    }

    const mr = desc.metallicRoughnessMap ? texture(desc.metallicRoughnessMap, uv()) : null;
    const metallic = mr ? mr.b : float(desc.metallic);
    const diffuseColor = albedo.mul(float(1).sub(metallic.mul(0.85)));

    const emissiveBase = vec3(desc.emissive[0], desc.emissive[1], desc.emissive[2]);
    const emission = desc.emissiveMap
      ? texture(desc.emissiveMap, uv()).rgb.mul(emissiveBase)
      : emissiveBase;

    const nw = normalize(normalWorld);
    const sunNdotL = max(dot(nw, normalize(u.sunDirWorld)), float(0));
    let lit = diffuseColor.mul(
      u.sunRadiance.mul(sunNdotL).div(Math.PI).add(u.ambientIrradiance),
    );

    for (let i = 0; i < MAX_CAPTURE_LOCAL_LIGHTS; i += 1) {
      const pr = u.localPosRange[i]!;
      const cc = u.localColorCount[i]!;
      const active = step(0.5, cc.w);
      const toL = pr.xyz.sub(positionWorld);
      const dist = max(toL.length(), float(0.15));
      const range = max(pr.w, float(0.1));
      const ratio = clamp(dist.div(range), 0, 1);
      const t = float(1).sub(ratio.mul(ratio).mul(ratio).mul(ratio));
      const atten = t.mul(t).div(dist.mul(dist).add(0.25));
      const ndl = max(dot(nw, toL.div(dist)), float(0));
      lit = lit.add(diffuseColor.mul(cc.xyz).mul(ndl).mul(atten).mul(active).div(Math.PI));
    }

    return vec4(max(lit.add(emission), vec3(0)), 1);
  })();

  assignMaterialNodes(mat, { fragmentNode: frag });
  return mat;
}

export interface ReflectionProbeReadback {
  readonly probeCount: number;
  readonly bakeCount: number;
  readonly dirty: boolean;
  readonly specs: readonly ReflectionProbeSpec[];
  readonly atlas: SignalStats;
}

/**
 * Owns both the Parallax-Corrected Reflection Probe Array (`refl:ProbeAtlas`)
 * and the optional Planar Reflection camera pass (`refl:PlanarReflection`).
 */
export class ReflectionProbeController {
  readonly probeAttr: TslStorageAttribute;
  readonly gpuProbes: TslStorageNode;
  readonly probeCountUniform: TslUniform<number> = uniform(0);
  readonly planarOnUniform: TslUniform<number> = uniform(0);
  readonly planarHeightUniform: TslUniform<number> = uniform(0.02);
  readonly planarNormalUniform: TslUniform<Vector3> = uniform(new Vector3(0, 1, 0));
  readonly planarRows: MatrixRowUniforms = {
    row0: uniform(new Vector4(1, 0, 0, 0)),
    row1: uniform(new Vector4(0, 1, 0, 0)),
    row2: uniform(new Vector4(0, 0, 1, 0)),
    row3: uniform(new Vector4(0, 0, 0, 1)),
  };

  readonly atlasTarget: RenderTarget;
  private readonly cubeStripTarget: RenderTarget;
  private readonly probeData = new Float32Array(MAX_REFLECTION_PROBES * PROBE_STRIDE * 4);
  private readonly cubeCameras: readonly PerspectiveCamera[];
  private readonly planarCamera: PerspectiveCamera;
  private readonly captureUniforms: WorldCaptureUniforms;
  private readonly prefilterProbeIndex: TslUniform<number> = uniform(0);
  private readonly prefilterMaterial: ReturnType<typeof makeFullscreenMaterial>;
  private readonly materialCache = new WeakMap<MeshRenderItem, MeshBasicNodeMaterial>();
  private cachedMaterials: MeshBasicNodeMaterial[] = [];
  private specs: ReflectionProbeSpec[] = [];
  private sceneDefaults: ReflectionProbeSpec[] = [];
  private customOverride = false;
  private dirty = true;
  private bakeCount = 0;
  private lastLightingRevision = -1;
  private lastScreenRevision = -1;
  private readonly black = new Color(0, 0, 0);
  private readonly scratchMat = new Matrix4();

  constructor(private readonly session: RenderSession) {
    this.probeAttr = new StorageBufferAttribute(
      MAX_REFLECTION_PROBES * PROBE_STRIDE, 4,
    ) as TslStorageAttribute;
    this.gpuProbes = storage(
      this.probeAttr, 'vec4', MAX_REFLECTION_PROBES * PROBE_STRIDE,
    ).toReadOnly();

    this.cubeStripTarget = makeRenderTarget(
      PROBE_CUBE_FACE_SIZE * 6, PROBE_CUBE_FACE_SIZE, { hdr: true, depth: true },
    );
    this.atlasTarget = makeRenderTarget(PROBE_ATLAS_W, PROBE_ATLAS_H, { hdr: true });
    this.atlasTarget.textures[0]!.name = 'ReflectionProbeOctAtlas';
    this.session.pool.registerSingle(REFLECTION_PROBE_ATLAS_SIGNAL, this.atlasTarget);
    this.session.ensureLocalSignalTarget(PLANAR_REFLECTION_SIGNAL, 'half', {
      hdr: true,
      depth: true,
    });

    this.cubeCameras = CUBE_FACE_BASES.map(() => {
      const cam = new PerspectiveCamera(90, 1, 0.05, 400);
      cam.coordinateSystem = WebGPUCoordinateSystem;
      cam.layers.set(0);
      cam.matrixAutoUpdate = false;
      return cam;
    });
    this.planarCamera = new PerspectiveCamera(60, 16 / 9, 0.05, 1000);
    this.planarCamera.coordinateSystem = WebGPUCoordinateSystem;
    this.planarCamera.layers.set(0);

    this.captureUniforms = {
      sunDirWorld: uniform(new Vector3(0.4, 0.8, 0.3).normalize()),
      sunRadiance: uniform(new Vector3(2, 1.92, 1.8)),
      ambientIrradiance: uniform(new Vector3(0.14, 0.15, 0.17)),
      clipPlane: uniform(new Vector4(0, 1, 0, 1e6)),
      localPosRange: Array.from({ length: MAX_CAPTURE_LOCAL_LIGHTS }, () =>
        uniform(new Vector4(0, 0, 0, 1)),
      ),
      localColorCount: Array.from({ length: MAX_CAPTURE_LOCAL_LIGHTS }, () =>
        uniform(new Vector4(0, 0, 0, 0)),
      ),
    };

    const stripTex = this.cubeStripTarget.textures[0]!;
    const CONE_TAPS: ReadonlyArray<readonly [number, number]> = [
      [0, 0],
      [1, 0], [-1, 0], [0, 1], [0, -1],
      [0.7071, 0.7071], [-0.7071, 0.7071], [0.7071, -0.7071], [-0.7071, -0.7071],
    ];
    this.prefilterMaterial = makeFullscreenMaterial(() => Fn(() => {
      // Viewport scissor restricts rendering to column `prefilterProbeIndex`
      // (`64x320`), where QuadMesh `uv().x` already spans `[0, 1]` across the
      // single probe column while `uv().y` spans roughness LODs `0..4`.
      const scaledY = uv().y.mul(PROBE_LOD_LEVELS);
      const lod = floor(scaledY);
      const cellY = scaledY.sub(lod);
      const cellX = uv().x;
      const dir = octDecodeTsl(vec2(cellX, cellY));

      const upRef = select(abs(dir.y).greaterThan(0.95), vec3(1, 0, 0), vec3(0, 1, 0));
      const tangent = normalize(upRef.cross(dir));
      const bitangent = dir.cross(tangent);

      const roughNorm = lod.div(PROBE_MAX_LOD);
      const coneRadius = roughNorm.mul(roughNorm).mul(0.85);

      let sum = vec3(0);
      let wSum = float(0);
      for (let k = 0; k < CONE_TAPS.length; k += 1) {
        const [tx, ty] = CONE_TAPS[k]!;
        const w = float(k === 0 ? 2.0 : 1.0);
        const sampleDir = normalize(
          dir
            .add(tangent.mul(coneRadius.mul(tx)))
            .add(bitangent.mul(coneRadius.mul(ty))),
        );
        sum = sum.add(sampleCubeStripTsl(stripTex, sampleDir).mul(w));
        wSum = wSum.add(w);
      }
      return vec4(sum.div(wSum), 1);
    })());
  }

  get probeCount(): number {
    return this.specs.length;
  }

  get currentSpecs(): readonly ReflectionProbeSpec[] {
    return this.specs;
  }

  /** Set scene-fitted default probes (preserves explicit user override if active). */
  setSceneDefaults(probes: readonly ReflectionProbeSpec[]): void {
    this.sceneDefaults = probes.slice(0, MAX_REFLECTION_PROBES);
    this.clearMaterialCache();
    if (!this.customOverride) {
      this.specs = [...this.sceneDefaults];
      this.packProbes();
      this.dirty = true;
    } else {
      this.dirty = true;
    }
  }

  /** Override probes from runtime / test harness (`null` restores scene defaults). */
  setProbes(probes: readonly ReflectionProbeSpec[] | null): void {
    if (probes === null) {
      this.customOverride = false;
      this.specs = [...this.sceneDefaults];
    } else {
      this.customOverride = true;
      this.specs = probes.slice(0, MAX_REFLECTION_PROBES);
    }
    this.packProbes();
    this.dirty = true;
  }

  markDirty(): void {
    this.dirty = true;
  }

  private clearMaterialCache(): void {
    for (const mat of this.cachedMaterials) mat.dispose();
    this.cachedMaterials = [];
  }

  private captureMaterialFor(item: MeshRenderItem): MeshBasicNodeMaterial {
    const cached = this.materialCache.get(item);
    if (cached) return cached;
    const created = buildWorldCaptureMaterial(item.desc, this.captureUniforms);
    this.materialCache.set(item, created);
    this.cachedMaterials.push(created);
    return created;
  }

  private packProbes(): void {
    this.probeData.fill(0);
    let offset = 0;
    for (let i = 0; i < this.specs.length; i += 1) {
      const p = this.specs[i]!;
      const cap = p.capturePosition ?? p.center;
      const yaw = p.yawRadians ?? 0;
      const rFallback = p.radius ?? 4;
      const ext = p.halfExtents ?? [rFallback, rFallback, rFallback];
      const hx = Math.max(0.05, ext[0]);
      const hy = Math.max(0.05, ext[1]);
      const hz = Math.max(0.05, ext[2]);
      const sphereR = Math.max(0.05, p.radius ?? ext[0]);
      const write = (a: number, b: number, c: number, d: number): void => {
        this.probeData[offset] = a;
        this.probeData[offset + 1] = b;
        this.probeData[offset + 2] = c;
        this.probeData[offset + 3] = d;
        offset += 4;
      };
      write(p.center[0], p.center[1], p.center[2], p.shape === 'sphere' ? 1 : 0);
      write(hx, hy, hz, sphereR);
      write(cap[0], cap[1], cap[2], Math.max(0.02, Math.min(1, p.blendDistance ?? 0.18)));
      write(Math.cos(yaw), Math.sin(yaw), p.intensity ?? 1, i);
    }
    (this.probeAttr.array as Float32Array).set(this.probeData);
    this.probeAttr.needsUpdate = true;
    this.probeCountUniform.value = this.specs.length;
  }

  private syncWorldCaptureLighting(sunDir: Vector3, sunColor: Color, sunIntensity: number): void {
    const u = this.captureUniforms;
    u.sunDirWorld.value.copy(sunDir).normalize();
    u.sunRadiance.value.set(
      sunColor.r * sunIntensity,
      sunColor.g * sunIntensity,
      sunColor.b * sunIntensity,
    );
    const amb = this.session.transparencyContext.ambientColor.value;
    u.ambientIrradiance.value.set(amb.r, amb.g, amb.b);

    const packed = this.session.lights.packed
      .filter((entry) => entry.spec.kind !== 'directional' && entry.spec.kind !== 'hemisphere');
    for (let i = 0; i < MAX_CAPTURE_LOCAL_LIGHTS; i += 1) {
      const entry = packed[i];
      if (!entry) {
        u.localColorCount[i]!.value.set(0, 0, 0, 0);
        continue;
      }
      const s = entry.spec;
      const eff = effectiveIntensity(s);
      u.localPosRange[i]!.value.set(
        s.position[0], s.position[1], s.position[2], Math.max(0.5, s.range ?? 20),
      );
      u.localColorCount[i]!.value.set(
        s.color[0] * eff, s.color[1] * eff, s.color[2] * eff, 1,
      );
    }
  }

  /**
   * `P04e_ReflectionProbe` executor: zero GPU cost unless `fallback === 'probe'`
   * AND the scene / light revision / probe list changed.
   */
  runProbeCapture(
    enabled: boolean,
    sunDir: Vector3,
    sunColor: Color,
    sunIntensity: number,
  ): void {
    const lightRev = this.session.lights.currentRevision;
    const screenRev = this.session.areaLightPrefilter.currentRevision;
    if (lightRev !== this.lastLightingRevision || screenRev !== this.lastScreenRevision) {
      this.dirty = true;
    }
    if (!enabled || !this.dirty || this.specs.length === 0) return;

    this.dirty = false;
    this.lastLightingRevision = lightRev;
    this.lastScreenRevision = screenRev;
    this.bakeCount += 1;

    this.syncWorldCaptureLighting(sunDir, sunColor, sunIntensity);
    this.captureUniforms.clipPlane.value.set(0, 1, 0, 1e6);

    const renderer = this.session.platform.renderer as unknown as RendererCaptureApi;
    const opaque = this.session.platform.queues.opaque;
    const quad = this.session.platform.quad;
    const savedQuadMat = quad.material;
    const savedAutoClear = renderer.autoClear;
    const oldColor = renderer.getClearColor(new Color()).clone();
    const oldAlpha = renderer.getClearAlpha();
    const savedMaterials = opaque.map((item) => item.mesh.material);

    for (const item of opaque) {
      item.mesh.material = this.captureMaterialFor(item) as Material;
    }

    try {
      const strip = this.cubeStripTarget;
      const atlas = this.atlasTarget;
      const skyR = this.captureUniforms.ambientIrradiance.value.x * 0.45;
      const skyG = this.captureUniforms.ambientIrradiance.value.y * 0.50;
      const skyB = this.captureUniforms.ambientIrradiance.value.z * 0.58;
      const skyClear = new Color(skyR, skyG, skyB);

      for (let i = 0; i < this.specs.length; i += 1) {
        const probe = this.specs[i]!;
        const cap = probe.capturePosition ?? probe.center;

        // 1. Render all 6 cube faces into the 384x64 strip.
        strip.viewport.set(0, 0, strip.width, strip.height);
        strip.scissor.set(0, 0, strip.width, strip.height);
        strip.scissorTest = false;
        renderer.setClearColor(skyClear, 1);
        renderer.setRenderTarget(strip);
        renderer.clear();

        renderer.autoClear = false;
        for (let face = 0; face < 6; face += 1) {
          const basis = CUBE_FACE_BASES[face]!;
          const cam = this.cubeCameras[face]!;
          const rx = new Vector3(...basis.right);
          const uy = new Vector3(...basis.up);
          const bz = new Vector3(-basis.forward[0], -basis.forward[1], -basis.forward[2]);
          cam.matrixWorld.makeBasis(rx, uy, bz);
          cam.matrixWorld.setPosition(cap[0], cap[1], cap[2]);
          cam.matrixWorldInverse.copy(cam.matrixWorld).invert();
          cam.updateProjectionMatrix();

          strip.viewport.set(
            face * PROBE_CUBE_FACE_SIZE, 0, PROBE_CUBE_FACE_SIZE, PROBE_CUBE_FACE_SIZE,
          );
          strip.scissor.set(
            face * PROBE_CUBE_FACE_SIZE, 0, PROBE_CUBE_FACE_SIZE, PROBE_CUBE_FACE_SIZE,
          );
          strip.scissorTest = true;
          renderer.setRenderTarget(strip);
          renderer.render(this.session.platform.scene, cam);
        }

        // 2. Prefilter the 6 faces in 3D direction space into column `i` (`LOD 0..4`).
        this.prefilterProbeIndex.value = i;
        atlas.viewport.set(i * PROBE_CELL_SIZE, 0, PROBE_CELL_SIZE, PROBE_ATLAS_H);
        atlas.scissor.set(i * PROBE_CELL_SIZE, 0, PROBE_CELL_SIZE, PROBE_ATLAS_H);
        atlas.scissorTest = true;
        quad.material = this.prefilterMaterial;
        renderer.setRenderTarget(atlas);
        quad.render(this.session.platform.renderer);
      }

      strip.scissorTest = false;
      strip.viewport.set(0, 0, strip.width, strip.height);
      atlas.scissorTest = false;
      atlas.viewport.set(0, 0, atlas.width, atlas.height);
    } finally {
      quad.material = savedQuadMat;
      renderer.autoClear = savedAutoClear;
      renderer.setClearColor(oldColor, oldAlpha);
      renderer.setRenderTarget(null);
      for (let i = 0; i < opaque.length; i += 1) {
        opaque[i]!.mesh.material = savedMaterials[i]!;
      }
    }
  }

  /**
   * `P07d_PlanarReflection` executor: renders the mirrored scene across
   * `y = planarHeight` with world-space clip-plane discard when enabled, or
   * binds the zero fallback with zero GPU draw calls when disabled.
   */
  runPlanarReflection(
    enabled: boolean,
    planarHeight: number,
    sunDir: Vector3,
    sunColor: Color,
    sunIntensity: number,
  ): void {
    this.planarHeightUniform.value = planarHeight;
    this.planarOnUniform.value = enabled ? 1 : 0;

    if (!enabled) {
      this.session.bindZeroFallback(PLANAR_REFLECTION_SIGNAL);
      return;
    }

    this.session.clearSignalOverride(PLANAR_REFLECTION_SIGNAL);
    const mainCam = this.session.platform.camera;
    mainCam.updateMatrixWorld(true);

    const eye = new Vector3().setFromMatrixPosition(mainCam.matrixWorld);
    const fwd = new Vector3(0, 0, -1).transformDirection(mainCam.matrixWorld);
    const lookTarget = eye.clone().addScaledVector(fwd, 10);

    const mirroredEye = mirrorPointAcrossHorizontalPlaneCpu([eye.x, eye.y, eye.z], planarHeight);
    const mirroredTarget = mirrorPointAcrossHorizontalPlaneCpu(
      [lookTarget.x, lookTarget.y, lookTarget.z],
      planarHeight,
    );

    const pCam = this.planarCamera;
    pCam.fov = mainCam.fov;
    pCam.aspect = mainCam.aspect;
    pCam.near = mainCam.near;
    pCam.far = mainCam.far;
    pCam.up.set(0, 1, 0);
    pCam.position.set(mirroredEye[0], mirroredEye[1], mirroredEye[2]);
    pCam.lookAt(mirroredTarget[0], mirroredTarget[1], mirroredTarget[2]);
    pCam.coordinateSystem = WebGPUCoordinateSystem;
    pCam.updateMatrixWorld(true);
    pCam.updateProjectionMatrix();

    // `planarVP * mainCameraWorld`: maps a main-camera VIEW-space position on
    // the mirror plane directly to its perspective-exact planar reflection UV!
    const vp = this.scratchMat
      .multiplyMatrices(pCam.projectionMatrix, pCam.matrixWorldInverse)
      .multiply(mainCam.matrixWorld);
    const rows = matrixRows(vp);
    this.planarRows.row0.value.copy(rows[0]);
    this.planarRows.row1.value.copy(rows[1]);
    this.planarRows.row2.value.copy(rows[2]);
    this.planarRows.row3.value.copy(rows[3]);

    this.syncWorldCaptureLighting(sunDir, sunColor, sunIntensity);
    // Clip everything at or below the mirror plane (`y - (planarHeight + 0.015) < 0`).
    this.captureUniforms.clipPlane.value.set(0, 1, 0, -(planarHeight + 0.015));

    const renderer = this.session.platform.renderer as unknown as RendererCaptureApi;
    const opaque = this.session.platform.queues.opaque;
    const target = this.session.pool.current(PLANAR_REFLECTION_SIGNAL);
    const savedAutoClear = renderer.autoClear;
    const oldColor = renderer.getClearColor(new Color()).clone();
    const oldAlpha = renderer.getClearAlpha();
    const savedMaterials = opaque.map((item) => item.mesh.material);

    for (const item of opaque) {
      const capMat = this.captureMaterialFor(item);
      if (item.desc.side === undefined) capMat.side = DoubleSide;
      item.mesh.material = capMat as Material;
    }

    try {
      renderer.autoClear = true;
      // Alpha = 0 on sky clear so P10 knows which pixels hit reflected geometry!
      renderer.setClearColor(this.black, 0);
      renderer.setRenderTarget(target);
      renderer.clear();
      renderer.render(this.session.platform.scene, pCam);
      this.session.pool.swap(PLANAR_REFLECTION_SIGNAL);
    } finally {
      renderer.autoClear = savedAutoClear;
      renderer.setClearColor(oldColor, oldAlpha);
      renderer.setRenderTarget(null);
      for (let i = 0; i < opaque.length; i += 1) {
        opaque[i]!.mesh.material = savedMaterials[i]!;
      }
    }
  }

  /**
   * TSL evaluator for Box & Sphere Parallax-Corrected Local Reflection Probes.
   * Must be called inside a `Fn(() => { ... })()` scope.
   */
  evaluateParallaxProbesTsl(
    worldPos: TslNode,
    worldReflDir: TslNode,
    roughness: TslNode,
  ): { readonly radiance: TslNode; readonly weight: TslNode } {
    const rw = normalize(worldReflDir);
    const atlasTex = this.atlasTarget.textures[0]!;
    const accumRad = vec3(0).toVar('probeAccumRad');
    const accumW = float(0).toVar('probeAccumW');

    const roughLod = clamp(roughness, float(0), float(1)).mul(PROBE_MAX_LOD);
    const lodLo = floor(roughLod);
    const lodHi = min(lodLo.add(1), float(PROBE_MAX_LOD));
    const lodFrac = clamp(roughLod.sub(lodLo), float(0), float(1));
    const pad = 1.5 / PROBE_CELL_SIZE;

    const sampleProbeLod = (probeIdx: TslNode, oct: TslNode, lodLevel: TslNode): TslNode => {
      const cu = clamp(oct.x, float(pad), float(1 - pad));
      const cv = clamp(oct.y, float(pad), float(1 - pad));
      const atlasUV = vec2(
        probeIdx.add(cu).div(MAX_REFLECTION_PROBES),
        lodLevel.add(cv).div(PROBE_LOD_LEVELS),
      );
      return textureLevel(atlasTex, atlasUV, 0).rgb;
    };

    Loop(
      { start: uint(0), end: uint(this.probeCountUniform), type: 'uint', condition: '<', name: 'i' },
      ({ i }) => {
        const base = uint(i).mul(PROBE_STRIDE);
        const p0 = this.gpuProbes.element(base);
        const p1 = this.gpuProbes.element(base.add(1));
        const p2 = this.gpuProbes.element(base.add(2));
        const p3 = this.gpuProbes.element(base.add(3));

        const center = p0.xyz;
        const isSphere = step(0.5, p0.w);
        const halfExt = max(p1.xyz, vec3(0.05));
        const radius = max(p1.w, float(0.05));
        const capPos = p2.xyz;
        const blend = max(p2.w, float(0.02));
        const cosY = p3.x;
        const sinY = p3.y;
        const intensity = p3.z;
        const probeIdx = p3.w;

        const rel = worldPos.sub(center);
        const pLocal = vec3(
          cosY.mul(rel.x).add(sinY.mul(rel.z)),
          rel.y,
          sinY.negate().mul(rel.x).add(cosY.mul(rel.z)),
        );
        const rLocal = vec3(
          cosY.mul(rw.x).add(sinY.mul(rw.z)),
          rw.y,
          sinY.negate().mul(rw.x).add(cosY.mul(rw.z)),
        );

        // Box slab exit + normDist (clamp ray origin inside 0.998*h so room
        // walls & floors sitting right on normDist ~= 1.0 shoot cleanly across).
        const boxNorm = max(
          max(abs(pLocal.x).div(halfExt.x), abs(pLocal.y).div(halfExt.y)),
          abs(pLocal.z).div(halfExt.z),
        );
        const pBox = clamp(pLocal, halfExt.mul(-0.998), halfExt.mul(0.998));
        const safeR = vec3(
          select(abs(rLocal.x).lessThan(1e-5), sign(rLocal.x.add(1e-9)).mul(1e-5), rLocal.x),
          select(abs(rLocal.y).lessThan(1e-5), sign(rLocal.y.add(1e-9)).mul(1e-5), rLocal.y),
          select(abs(rLocal.z).lessThan(1e-5), sign(rLocal.z.add(1e-9)).mul(1e-5), rLocal.z),
        );
        const t1 = halfExt.negate().sub(pBox).div(safeR);
        const t2 = halfExt.sub(pBox).div(safeR);
        const tMax3 = max(t1, t2);
        const tBox = max(min(min(tMax3.x, tMax3.y), tMax3.z), float(0));

        // Sphere quadratic exit + normDist.
        const pLen = pLocal.length();
        const sphNorm = pLen.div(radius);
        const sphScale = min(float(1), radius.mul(0.998).div(max(pLen, float(1e-5))));
        const pSph = pLocal.mul(sphScale);
        const pSphLenSq = dot(pSph, pSph);
        const bTerm = dot(pSph, rLocal);
        const cTerm = pSphLenSq.sub(radius.mul(radius));
        const disc = max(bTerm.mul(bTerm).sub(cTerm), float(0));
        const tSph = max(bTerm.negate().add(sqrt(disc)), float(0));

        const normDist = mix(boxNorm, sphNorm, isSphere);
        const pRay = mix(pBox, pSph, isSphere);
        const tExit = mix(tBox, tSph, isSphere);
        const maxNorm = float(1).add(blend.mul(0.5));
        const inside = step(normDist, maxNorm);

        const tFade = clamp(maxNorm.sub(normDist).div(blend), 0, 1);
        const wProbe = tFade.mul(tFade).mul(float(3).sub(tFade.mul(2))).mul(inside);

        If(wProbe.greaterThan(1e-4), () => {
          const hitLocal = pRay.add(rLocal.mul(tExit));
          const hitWorldRel = vec3(
            cosY.mul(hitLocal.x).sub(sinY.mul(hitLocal.z)),
            hitLocal.y,
            sinY.mul(hitLocal.x).add(cosY.mul(hitLocal.z)),
          );
          const hitWorld = center.add(hitWorldRel);
          const pccDir = normalize(hitWorld.sub(capPos));
          const oct = octEncodeTsl(pccDir);
          const sLo = sampleProbeLod(probeIdx, oct, lodLo);
          const sHi = sampleProbeLod(probeIdx, oct, lodHi);
          const probeRad = mix(sLo, sHi, lodFrac).mul(intensity);
          accumRad.addAssign(probeRad.mul(wProbe));
          accumW.addAssign(wProbe);
        });
      },
    );

    const totalMask = clamp(accumW, 0, 1);
    const resolved = accumRad.div(max(accumW, float(1e-4)));
    return { radiance: resolved.mul(totalMask), weight: totalMask };
  }

  async readStats(): Promise<ReflectionProbeReadback> {
    const atlas = await readRenderTargetStats(
      this.session.platform.renderer,
      this.atlasTarget,
      REFLECTION_PROBE_ATLAS_SIGNAL,
    );
    return {
      probeCount: this.specs.length,
      bakeCount: this.bakeCount,
      dirty: this.dirty,
      specs: [...this.specs],
      atlas,
    };
  }

  dispose(): void {
    this.clearMaterialCache();
    this.cubeStripTarget.dispose();
    this.prefilterMaterial.dispose();
  }
}
