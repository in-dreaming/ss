/**
 * §12.1 — Ultrafast Screen-Space Refraction & Real-Time Light-Space Dispersive
 * Caustics via Tangent-Plane Newton's Method (JCGT 2026).
 *
 * Two tightly coupled components + pure float64 CPU math oracles:
 *  1. `newtonRefractScreenTsl` / `solveNewtonRefractionCpu`:
 *     Upgrades `P14f_TransmissionWater` from single-step UV offsets to 3-step
 *     tangent-plane Newton's method solving `dot(P0 + t*T - Q_k, N_k) = 0` over
 *     `1x sceneDepth` + `GBuffer#1` view normals, with explicit depth-discontinuity
 *     detection and foreground-occluder safe fallback.
 *  2. `CausticsSystem` (`P14g_Caustics`):
 *     Reuses the primary sun light direction to capture a tight orthographic
 *     receiver depth/normal map over active layer-2 refractive meshes, projects
 *     water waves and thick glass spheres along refracted sun rays onto receivers
 *     via 3-step light-space tangent-plane Newton iteration, and rasterizes
 *     energy-conserving RGB dispersive caustics using hardware `dFdx`/`dFdy`
 *     micro-area compression ratios (`|dOrigX x dOrigY| / |dHitX x dHitY|`) into
 *     `mat:CausticsMap` (`512x512` RGBA16F). Zero GPU cost when pruned.
 */
import {
  AddEquation,
  Box3,
  Color,
  CustomBlending,
  DoubleSide,
  FrontSide,
  HalfFloatType,
  LinearFilter,
  Matrix4,
  Mesh,
  MeshBasicNodeMaterial,
  NoBlending,
  OneFactor,
  OrthographicCamera,
  PlaneGeometry,
  RGBAFormat,
  RenderTarget,
  Scene,
  Sphere,
  Vector3,
  Vector4,
  type BufferGeometry,
} from 'three/webgpu';
import {
  Fn,
  If,
  abs,
  assignMaterialNodes,
  clamp,
  cos,
  dFdx,
  dFdy,
  dot,
  dotMatrixRows,
  float,
  length,
  makeFullscreenMaterial,
  max,
  min,
  mix,
  modelWorldMatrix,
  normalWorld,
  normalize,
  positionLocal,
  positionView,
  pow,
  screenUV,
  select,
  sqrt,
  step,
  textureLevel,
  uniform,
  uv,
  varying,
  vec2,
  vec3,
  vec4,
  viewportCoordinate,
  type TslNode,
  type TslUniform,
} from '../../platform/three/tsl.js';
import type { PbrSurfaceDesc } from '../../platform/three/createPlatform.js';
import type { LocalSignal } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import { octDecode } from './octNormal.js';
import { DEFAULT_WATER_PARAMS, iorToF0 } from './refractionWater.js';

/** Light-space dispersive caustics map (`512x512` RGBA16F: `.rgb = caustic ratio`, `.a = coverage`). */
export const CAUSTICS_MAP_SIGNAL: LocalSignal = 'mat:CausticsMap';
export const CAUSTICS_RESOLUTION = 512;
export const CAUSTICS_MAX_GAIN = 6.0;
/** Shared capillary wave harmonic weight used identically by `P14f_TransmissionWater` and `P14g_Caustics`. */
export const WATER_WAVE_CAPILLARY_WEIGHT = 0.85;

export type Vec2Tuple = readonly [number, number];
export type Vec3Tuple = readonly [number, number, number];

export interface NewtonSurfaceSampleCpu {
  readonly position: Vec3Tuple;
  readonly normal: Vec3Tuple;
  readonly depth: number;
  readonly valid: boolean;
}

export interface NewtonRefractResultCpu {
  readonly t: number;
  readonly hitPosition: Vec3Tuple;
  readonly residual: number;
  readonly iterations: number;
  readonly converged: boolean;
  readonly fellBack: boolean;
}

function dot3(a: Vec3Tuple, b: Vec3Tuple): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function norm3(v: Vec3Tuple): Vec3Tuple {
  const len = Math.hypot(v[0], v[1], v[2]);
  if (len < 1e-8) return [0, 0, -1];
  return [v[0] / len, v[1] / len, v[2] / len];
}

/**
 * Pure float64 Snell refraction vector (CPU oracle twin of GPU Snell refraction).
 * `I` is unit incident direction (pointing INTO the interface); `N` is unit
 * surface normal pointing against `I` (`dot(I, N) < 0`); `eta = iorFrom / iorTo`.
 */
export function snellRefractCpu(
  incident: Vec3Tuple,
  normal: Vec3Tuple,
  eta: number,
): Vec3Tuple {
  const I = norm3(incident);
  let N = norm3(normal);
  let cosI = -dot3(I, N);
  if (cosI < 0) {
    N = [-N[0], -N[1], -N[2]];
    cosI = -cosI;
  }
  const sin2T = eta * eta * Math.max(0, 1 - cosI * cosI);
  const cosT = Math.sqrt(Math.max(1e-4, 1 - sin2T));
  const k = eta * cosI - cosT;
  return norm3([
    I[0] * eta + N[0] * k,
    I[1] * eta + N[1] * k,
    I[2] * eta + N[2] * k,
  ]);
}

/**
 * Single tangent-plane Newton step solving `dot(P0 + t * T - Q, N) = 0`.
 * Falls back to vertical ray-depth residual update when the ray is grazing the
 * local tangent plane (`|dot(T, N)| < 0.15`).
 */
export function newtonRefractTangentPlaneStepCpu(
  p0: Vec3Tuple,
  rayDir: Vec3Tuple,
  tCur: number,
  samplePos: Vec3Tuple,
  sampleNormal: Vec3Tuple,
  minT = 0.02,
  maxT = 16.0,
): number {
  const T = norm3(rayDir);
  const N = norm3(sampleNormal);
  const denom = dot3(T, N);
  let tNext: number;
  if (Math.abs(denom) >= 0.15) {
    const diff: Vec3Tuple = [
      samplePos[0] - p0[0],
      samplePos[1] - p0[1],
      samplePos[2] - p0[2],
    ];
    tNext = dot3(diff, N) / denom;
  } else {
    const rayZ = -(p0[2] + tCur * T[2]);
    const surfZ = -samplePos[2];
    tNext = tCur + (surfZ - rayZ) / Math.max(-T[2], 0.25);
  }
  return Math.max(minT, Math.min(maxT, tNext));
}

/**
 * Multi-iteration tangent-plane Newton refraction solver (CPU oracle twin of
 * `newtonRefractScreenTsl`), with foreground-occluder rejection and depth
 * discontinuity clamping.
 */
export function solveNewtonRefractionCpu(
  p0: Vec3Tuple,
  rayDir: Vec3Tuple,
  initialT: number,
  surfaceDepth: number,
  sampleSurfaceAtRayPoint: (rayPoint: Vec3Tuple) => NewtonSurfaceSampleCpu,
  options?: { readonly iterations?: number; readonly minT?: number; readonly maxT?: number },
): NewtonRefractResultCpu {
  const iterations = Math.max(1, Math.min(6, options?.iterations ?? 3));
  const minT = options?.minT ?? 0.02;
  const maxT = options?.maxT ?? 16.0;
  const T = norm3(rayDir);
  let t = Math.max(minT, Math.min(maxT, initialT));
  let lastValidT = t;
  let lastValidPos: Vec3Tuple = [p0[0] + T[0] * t, p0[1] + T[1] * t, p0[2] + T[2] * t];
  let hasValid = false;
  let prevDepth = surfaceDepth;
  let fellBack = false;
  let usedIters = 0;

  for (let i = 0; i < iterations; i += 1) {
    usedIters = i + 1;
    const rayP: Vec3Tuple = [p0[0] + T[0] * t, p0[1] + T[1] * t, p0[2] + T[2] * t];
    const s = sampleSurfaceAtRayPoint(rayP);
    if (!s.valid || s.depth < surfaceDepth - 0.015) {
      fellBack = true;
      break;
    }
    if (i > 0 && hasValid) {
      const jump = Math.abs(s.depth - prevDepth);
      const discLimit = Math.max(0.55, prevDepth * 0.35);
      if (jump > discLimit) {
        fellBack = true;
        break;
      }
    }
    prevDepth = s.depth;
    hasValid = true;
    lastValidT = t;
    lastValidPos = rayP;
    const tNext = newtonRefractTangentPlaneStepCpu(p0, T, t, s.position, s.normal, minT, maxT);
    t = tNext;
    if (Math.abs(tNext - lastValidT) < 1e-4) {
      lastValidT = tNext;
      lastValidPos = [p0[0] + T[0] * t, p0[1] + T[1] * t, p0[2] + T[2] * t];
      break;
    }
  }

  const finalT = fellBack && hasValid ? lastValidT : t;
  const hitPosition: Vec3Tuple = [
    p0[0] + T[0] * finalT,
    p0[1] + T[1] * finalT,
    p0[2] + T[2] * finalT,
  ];
  const finalSample = sampleSurfaceAtRayPoint(hitPosition);
  const residual = finalSample.valid
    ? Math.abs((-hitPosition[2]) - finalSample.depth)
    : Number.POSITIVE_INFINITY;

  return {
    t: finalT,
    hitPosition: fellBack && hasValid ? lastValidPos : hitPosition,
    residual,
    iterations: usedIters,
    converged: finalSample.valid && residual < 0.02,
    fellBack,
  };
}

/**
 * Pure float64 micro-area compression Jacobian oracle for energy-conserving
 * caustics (`|det(dOrig)| / |det(dHit)|`).
 * On a flat calm water plane (`dOrig == dHit`), returns exactly `1.0`.
 */
export function computeCausticAreaRatioCpu(
  dOrigX: Vec2Tuple,
  dOrigY: Vec2Tuple,
  dHitX: Vec2Tuple,
  dHitY: Vec2Tuple,
  maxGain = CAUSTICS_MAX_GAIN,
): number {
  const areaOrig = Math.abs(dOrigX[0] * dOrigY[1] - dOrigX[1] * dOrigY[0]);
  const areaHit = Math.abs(dHitX[0] * dHitY[1] - dHitX[1] * dHitY[0]);
  if (areaHit < 1e-9) return 0;
  return Math.max(0, Math.min(maxGain, areaOrig / areaHit));
}

/**
 * §12.1 GPU Tangent-Plane Newton's Method Screen-Space Refraction (JCGT 2026).
 *
 * Solves `dot(startViewPos + t * refractDirView - Q_k, N_k) = 0` over 3 Newton
 * iterations using `1x sceneDepth` + `GBuffer#1` view normals, guarding against
 * foreground occluders (`candZ < surfaceZ - 0.015`), off-screen UV leaves, and
 * silhouette depth discontinuities.
 */
export function newtonRefractScreenTsl(
  session: RenderSession,
  startViewPos: TslNode,
  refractDirView: TslNode,
  surfaceZ: TslNode,
  initialT: TslNode,
  maxT: TslNode,
  iterations = 3,
): { readonly uv: TslNode; readonly hitZ: TslNode; readonly valid: TslNode } {
  const f = session.frameUniforms;
  const depthTex = session.sceneDepth.textures[0]!;
  const g1Tex = session.gbuffer.textures[1]!;

  const projectViewToUv = (vp: TslNode): TslNode => {
    const vz = max(vp.z.negate(), float(0.05));
    const ndcX = vp.x.div(max(vz.mul(f.camTanHalfFov).mul(f.camAspect), float(0.01)));
    const ndcY = vp.y.div(max(vz.mul(f.camTanHalfFov), float(0.01)));
    return vec2(ndcX.mul(0.5).add(0.5), float(0.5).sub(ndcY.mul(0.5)));
  };

  const reconstructViewPosAt = (sampleUv: TslNode, linearZ: TslNode): TslNode =>
    vec3(
      sampleUv.x.mul(2).sub(1).mul(f.camTanHalfFov).mul(f.camAspect).mul(linearZ),
      float(1).sub(sampleUv.y.mul(2)).mul(f.camTanHalfFov).mul(linearZ),
      linearZ.negate(),
    );

  // Step 0: Exact analytic tangent-plane seed from the background surface directly
  // behind `screenUV` when the ray actually travels forward toward that plane.
  const startSd = textureLevel(depthTex, screenUV, 0);
  const startHasGeom = step(float(0.5), startSd.a);
  const startBehind = clamp(startSd.g.sub(surfaceZ).div(0.04), float(0), float(1));
  const fallbackZ = max(mix(surfaceZ.add(3.0), startSd.g, startHasGeom), surfaceZ);
  const startQ = reconstructViewPosAt(screenUV, startSd.g);
  const startN = octDecode(textureLevel(g1Tex, screenUV, 0).rg);
  const startDenom = dot(refractDirView, startN);
  const startSafeDenom = select(
    startDenom.greaterThanEqual(0),
    max(startDenom, float(0.18)),
    min(startDenom, float(-0.18)),
  );
  const tPlane0Raw = dot(startQ.sub(startViewPos), startN).div(startSafeDenom);
  const tPlane0Valid = step(float(0.03), tPlane0Raw).mul(step(tPlane0Raw, maxT));
  const tPlane0 = clamp(tPlane0Raw, float(0.02), maxT);
  // Only seed planar tangent plane when startViewPos is close to screenUV's ray (water / thin panes);
  // thick curved glass starts at shifted exit pos and uses its analytic `initialT` directly.
  const startRayUV = projectViewToUv(startViewPos);
  const startAligned = step(length(startRayUV.sub(screenUV)), float(0.015));
  const startPlaneWeight = startHasGeom
    .mul(startBehind)
    .mul(tPlane0Valid)
    .mul(startAligned)
    .mul(clamp(abs(startDenom).sub(0.18).div(0.22), float(0), float(1)));
  const tSeed = clamp(mix(initialT, tPlane0, startPlaneWeight), float(0.02), maxT);

  const tCur = tSeed.toVar('newtonT');
  const prevSceneZ = fallbackZ.toVar('newtonPrevZ');

  // Continuous Newton tangent-plane refinement (zero binary `stopped` latches,
  // zero discrete `0.55^k` halving terraces, smooth `tDepth -> tTangent` blend).
  const nIters = Math.max(1, Math.min(4, iterations));
  for (let iter = 0; iter < nIters; iter += 1) {
    const rayP = startViewPos.add(refractDirView.mul(tCur));
    const rawUV = projectViewToUv(rayP);
    const edgeX = clamp(min(rawUV.x, float(1).sub(rawUV.x)).div(0.025), float(0), float(1));
    const edgeY = clamp(min(rawUV.y, float(1).sub(rawUV.y)).div(0.025), float(0), float(1));
    const inFrSmooth = edgeX.mul(edgeY);
    const cUV = clamp(rawUV, vec2(0.004), vec2(0.996));
    const sd = textureLevel(depthTex, cUV, 0);
    const hasGeom = step(float(0.5), sd.a);
    const behindSmooth = clamp(sd.g.sub(surfaceZ).add(0.01).div(0.08), float(0), float(1));

    // Tight smooth depth-continuity weight prevents rays from jumping across
    // pool-wall / silhouette depth cliffs while keeping curved/flat backdrops converged.
    const discLim = max(float(0.35), abs(prevSceneZ.sub(surfaceZ)).mul(0.65));
    const depthJump = abs(sd.g.sub(prevSceneZ));
    const discScale = iter === 0 ? float(0.85) : float(0.60);
    const discSmooth = clamp(
      float(1).sub(depthJump.sub(discLim.mul(discScale)).div(max(discLim.mul(discScale), float(0.08)))),
      float(0),
      float(1),
    );
    const stepW = inFrSmooth.mul(hasGeom).mul(behindSmooth).mul(discSmooth);

    const qPos = reconstructViewPosAt(cUV, sd.g);
    const qN = octDecode(textureLevel(g1Tex, cUV, 0).rg);
    const denom = dot(refractDirView, qN);
    const absDenom = abs(denom);
    const safeDenom = select(
      denom.greaterThanEqual(0),
      max(denom, float(0.16)),
      min(denom, float(-0.16)),
    );
    const tTangent = dot(qPos.sub(startViewPos), qN).div(safeDenom);
    const tDepth = tCur.add(sd.g.sub(rayP.z.negate()).div(max(refractDirView.z.negate(), float(0.25))));
    // Smooth tangent-vs-depth blend eliminates 1px dotted seam at |dot(T, N)| == 0.18
    const tangentBlend = clamp(absDenom.sub(0.16).div(0.20), float(0), float(1));
    const tRaw = mix(tDepth, tTangent, tangentBlend);
    const maxDelta = max(tCur.mul(0.60), float(0.32));
    const tClamped = clamp(clamp(tRaw, tCur.sub(maxDelta), tCur.add(maxDelta)), float(0.02), maxT);

    tCur.assign(mix(tCur, tClamped, stepW));
    prevSceneZ.assign(mix(prevSceneZ, sd.g, stepW));
  }

  // Final ray endpoint: `rayEndZ = -finalRayP.z` stays C1 continuous even when
  // `finalRawUV` crosses onto a foreground concrete rim wall, eliminating both
  // sawtooth teeth and horizontal Beer-Lambert depth terraces!
  const finalRayP = startViewPos.add(refractDirView.mul(tCur));
  const finalRawUV = projectViewToUv(finalRayP);
  const edgeX = clamp(min(finalRawUV.x, float(1).sub(finalRawUV.x)).div(0.03), float(0), float(1));
  const edgeY = clamp(min(finalRawUV.y, float(1).sub(finalRawUV.y)).div(0.03), float(0), float(1));
  const edgeFade = edgeX.mul(edgeY);
  const finalClampedUV = clamp(finalRawUV, vec2(0.004), vec2(0.996));

  // Sub-pixel 6-step binary search (`1/64` of ΔUV, < 0.4 px) ONLY when `finalClampedUV`
  // actually hits a foreground occluder (`sd.g < surfaceZ - 0.01`, e.g., front concrete
  // pool rim or foreground magenta pillar). Completely eliminates coarse N-step sawtooth
  // teeth and horizontal terraces while keeping curved glass refraction crisp!
  const finalSdCheck = textureLevel(depthTex, finalClampedUV, 0);
  const finalHitFg = step(float(0.5), finalSdCheck.a).mul(step(finalSdCheck.g, surfaceZ.sub(0.01)));
  const safeFrac = float(1).toVar('newtonSafeFrac');
  If(finalHitFg.greaterThan(0.5), () => {
    const sLo = float(0).toVar('newtonSLo');
    const sHi = float(1).toVar('newtonSHi');
    for (let b = 0; b < 6; b += 1) {
      const sMid = sLo.add(sHi).mul(0.5);
      const midUV = mix(screenUV, finalClampedUV, sMid);
      const midSd = textureLevel(depthTex, midUV, 0);
      const midFg = step(float(0.5), midSd.a).mul(step(midSd.g, surfaceZ.sub(0.01)));
      sLo.assign(select(midFg.greaterThan(0.5), sLo, sMid));
      sHi.assign(select(midFg.greaterThan(0.5), sMid, sHi));
    }
    // Slight 0.94 margin keeps bilinear color fetches strictly inside the background behind the rim
    safeFrac.assign(sLo.mul(0.94));
  });

  const safeUvFrac = safeFrac.mul(edgeFade);
  const outUV = mix(screenUV, finalClampedUV, safeUvFrac);

  // Smooth optical depth: blend converged geometric ray depth `-finalRayP.z` with
  // verified background depth `outSd.g` only when continuous, never snapping on cliffs.
  const outSd = textureLevel(depthTex, outUV, 0);
  const outHasGeom = step(float(0.5), outSd.a);
  const outBehind = clamp(outSd.g.sub(surfaceZ).add(0.01).div(0.06), float(0), float(1));
  const rayEndZ = max(finalRayP.z.negate(), surfaceZ.add(0.001));
  const zAgree = clamp(
    float(1).sub(abs(outSd.g.sub(rayEndZ)).sub(0.25).div(0.45)),
    float(0),
    float(1),
  );
  const outZ = mix(rayEndZ, outSd.g, outHasGeom.mul(outBehind).mul(zAgree).mul(safeUvFrac));
  return { uv: outUV, hitZ: max(outZ, surfaceZ.add(0.001)), valid: safeUvFrac };
}

interface CausticProxyEntry {
  readonly mesh: Mesh;
  readonly material: MeshBasicNodeMaterial;
  readonly ownedGeometry: BufferGeometry | null;
  readonly sourceMesh: Mesh;
  readonly desc: PbrSurfaceDesc;
}

export interface CausticsStats {
  readonly enabled: boolean;
  readonly resolution: number;
  readonly refractiveMeshCount: number;
  readonly dispersion: number;
  readonly intensity: number;
  readonly waveScaleOverride: number | null;
  readonly lightHalfExtent: number;
  readonly lightVP: readonly number[];
  readonly dispatchCount: number;
}

/**
 * §12.1 Light-Space Real-Time Dispersive Caustics System (`P14g_Caustics`).
 *
 * Captures an orthographic sun-view receiver depth/normal map over active
 * refractive meshes and projects water & glass surfaces in 3 chromatic R/G/B
 * passes onto `mat:CausticsMap` using tangent-plane Newton's method + hardware
 * `dFdx`/`dFdy` area compression ratios.
 */
export class CausticsSystem {
  readonly receiverRT: RenderTarget;
  readonly causticAccumRT: RenderTarget;
  readonly lightCamera: OrthographicCamera;
  readonly causticScene: Scene;
  readonly uniforms: {
    readonly enabled: TslUniform<number>;
    readonly dispersion: TslUniform<number>;
    readonly intensity: TslUniform<number>;
    readonly waveScale: TslUniform<number>;
    readonly channelIndex: TslUniform<number>;
    readonly channelMask: TslUniform<Vector3>;
    readonly lightRow0: TslUniform<Vector4>;
    readonly lightRow1: TslUniform<Vector4>;
    readonly lightRow2: TslUniform<Vector4>;
    readonly lightRow3: TslUniform<Vector4>;
    readonly lightDirWorld: TslUniform<Vector3>;
    readonly lightRightWorld: TslUniform<Vector3>;
    readonly lightUpWorld: TslUniform<Vector3>;
    readonly lightOriginWorld: TslUniform<Vector3>;
    readonly lightHalfExtent: TslUniform<number>;
  };

  private readonly receiverMaterial: MeshBasicNodeMaterial;
  private readonly combineMaterial: MeshBasicNodeMaterial;
  private proxies = new WeakMap<Mesh, CausticProxyEntry>();
  private readonly allProxies: CausticProxyEntry[] = [];
  private readonly activeProxies: CausticProxyEntry[] = [];
  private readonly tmpBox = new Box3();
  private readonly tmpItemBox = new Box3();
  private readonly tmpSphere = new Sphere();
  private readonly tmpVP = new Matrix4();
  private readonly tmpUp = new Vector3(0, 1, 0);
  private readonly tmpRight = new Vector3();
  private readonly tmpCamUp = new Vector3();
  private readonly clearReceiver = new Color(0, 1, 0);
  private readonly clearZero = new Color(0, 0, 0);
  private waveScaleOverride: number | null = null;
  private dispatchCount = 0;

  constructor(private readonly session: RenderSession) {
    this.receiverRT = new RenderTarget(CAUSTICS_RESOLUTION, CAUSTICS_RESOLUTION, {
      type: HalfFloatType,
      format: RGBAFormat,
      minFilter: LinearFilter,
      magFilter: LinearFilter,
      depthBuffer: true,
    });
    this.causticAccumRT = new RenderTarget(CAUSTICS_RESOLUTION, CAUSTICS_RESOLUTION, {
      type: HalfFloatType,
      format: RGBAFormat,
      minFilter: LinearFilter,
      magFilter: LinearFilter,
      depthBuffer: false,
    });
    this.lightCamera = new OrthographicCamera(-5, 5, 5, -5, 0.5, 40);
    this.causticScene = new Scene();

    this.uniforms = {
      enabled: uniform(0),
      dispersion: uniform(0.025),
      intensity: uniform(1.0),
      waveScale: uniform(1.0),
      channelIndex: uniform(1),
      channelMask: uniform(new Vector3(0, 1, 0)),
      lightRow0: uniform(new Vector4(1, 0, 0, 0)),
      lightRow1: uniform(new Vector4(0, 1, 0, 0)),
      lightRow2: uniform(new Vector4(0, 0, 1, 0)),
      lightRow3: uniform(new Vector4(0, 0, 0, 1)),
      lightDirWorld: uniform(new Vector3(0.4, 0.8, 0.3).normalize()),
      lightRightWorld: uniform(new Vector3(1, 0, 0)),
      lightUpWorld: uniform(new Vector3(0, 1, 0)),
      lightOriginWorld: uniform(new Vector3(0, 10, 0)),
      lightHalfExtent: uniform(5.0),
    };

    // Receiver capture material: stores `(worldN.xyz, linearLightDepth)`
    this.receiverMaterial = new MeshBasicNodeMaterial();
    this.receiverMaterial.side = DoubleSide;
    this.receiverMaterial.blending = NoBlending;
    assignMaterialNodes(this.receiverMaterial, {
      fragmentNode: Fn(() => {
        const wn = normalize(normalWorld);
        const linZ = max(positionView.z.negate(), float(0.05));
        return vec4(wn, linZ);
      })(),
    });

    // Pack additive RGB caustics + receiver linear depth into ONE RGBA16F signal
    // (`mat:CausticsMap`) so P05a_DirectDiffuse consumes only 1 texture slot (<= 16 WebGPU limit!).
    // Full 3-channel coverage (`fullCov ~ 1`) preserves both focused filaments (>1) and
    // divergent troughs (<1) for exact energy conservation (~1.0); partial 1- or 2-channel
    // dispersion fringes stay >= 1.0 on missing channels so partial fringes produce clean
    // rainbow highlights with ZERO flat cyan blocks or hard step(0.60) cliffs!
    this.combineMaterial = makeFullscreenMaterial(() => Fn(() => {
      const accum = textureLevel(this.causticAccumRT.texture, uv(), 0);
      const rec = textureLevel(this.receiverRT.texture, uv(), 0);
      const hasRec = step(float(0.01), rec.w);
      const hasAny = step(float(0.05), accum.a).mul(hasRec);
      const fullCov = clamp(accum.a.sub(0.68).div(0.28), float(0), float(1));
      const fringeRgb = vec3(
        mix(max(float(1), accum.r), accum.r, fullCov),
        mix(max(float(1), accum.g), accum.g, fullCov),
        mix(max(float(1), accum.b), accum.b, fullCov),
      );
      const smoothCov = clamp(accum.a.mul(1.25), float(0), float(1));
      const outRgb = mix(vec3(1, 1, 1), fringeRgb, smoothCov);
      return vec4(outRgb.mul(hasAny), rec.w.mul(hasAny));
    })());
  }

  setWaveScaleOverride(scale: number | null): void {
    this.waveScaleOverride = scale === null ? null : Math.max(0, Math.min(4, scale));
    this.uniforms.waveScale.value = this.waveScaleOverride ?? 1.0;
  }

  getStats(): CausticsStats {
    return {
      enabled: this.uniforms.enabled.value > 0.5,
      resolution: CAUSTICS_RESOLUTION,
      refractiveMeshCount: this.session.platform.queues.refractive.length,
      dispersion: this.uniforms.dispersion.value,
      intensity: this.uniforms.intensity.value,
      waveScaleOverride: this.waveScaleOverride,
      lightHalfExtent: this.uniforms.lightHalfExtent.value,
      lightVP: Array.from(this.tmpVP.elements),
      dispatchCount: this.dispatchCount,
    };
  }

  private getOrCreateProxy(sourceMesh: Mesh, desc: PbrSurfaceDesc): CausticProxyEntry {
    const existing = this.proxies.get(sourceMesh);
    if (existing) return existing;

    const isWater = desc.isWater === true;
    let geometry: BufferGeometry = sourceMesh.geometry;
    let ownedGeometry: BufferGeometry | null = null;
    if (isWater) {
      const posAttr = sourceMesh.geometry.getAttribute('position');
      if (!posAttr || posAttr.count < 1024) {
        sourceMesh.geometry.computeBoundingBox();
        const bb = sourceMesh.geometry.boundingBox;
        const w = bb ? Math.max(0.1, bb.max.x - bb.min.x) : 3.0;
        const h = bb ? Math.max(0.1, bb.max.y - bb.min.y) : 3.0;
        ownedGeometry = new PlaneGeometry(w, h, 72, 72);
        geometry = ownedGeometry;
      }
    }

    const material = this.buildCausticMaterial(desc);
    const proxyMesh = new Mesh(geometry, material);
    proxyMesh.frustumCulled = false;
    proxyMesh.matrixAutoUpdate = false;

    const entry: CausticProxyEntry = {
      mesh: proxyMesh,
      material,
      ownedGeometry,
      sourceMesh,
      desc,
    };
    this.proxies.set(sourceMesh, entry);
    this.allProxies.push(entry);
    return entry;
  }

  private buildCausticMaterial(desc: PbrSurfaceDesc): MeshBasicNodeMaterial {
    const isWater = desc.isWater === true;
    const u = this.uniforms;
    const f = this.session.frameUniforms;
    const iorBase = Math.max(1.05, desc.ior ?? (isWater ? DEFAULT_WATER_PARAMS.ior : 1.5));
    const waveStrength = isWater ? (desc.waterWaveStrength ?? DEFAULT_WATER_PARAMS.waveStrength) : 0;
    const thickness = isWater ? 0 : Math.max(0.02, desc.thickness ?? 0.5);
    const attCol = desc.attenuationColor ?? [1, 1, 1];
    const attDist = Math.max(0.05, desc.attenuationDistance ?? 8.0);
    // Gentle volume tint for thick colored glass (neutral white for clear glass / water)
    const tintR = isWater ? 1.0 : Math.exp((Math.log(Math.max(attCol[0], 0.05)) / attDist) * Math.min(thickness, 0.55) * 0.45);
    const tintG = isWater ? 1.0 : Math.exp((Math.log(Math.max(attCol[1], 0.05)) / attDist) * Math.min(thickness, 0.55) * 0.45);
    const tintB = isWater ? 1.0 : Math.exp((Math.log(Math.max(attCol[2], 0.05)) / attDist) * Math.min(thickness, 0.55) * 0.45);

    const lightRows = {
      row0: u.lightRow0,
      row1: u.lightRow1,
      row2: u.lightRow2,
      row3: u.lightRow3,
    };

    // Compute exact world position from `modelWorldMatrix * positionLocal` (safe under custom vertexNode!)
    const evalVertexWorldPos = (): TslNode =>
      modelWorldMatrix.mul(vec4(positionLocal, float(1))).xyz;

    // Deterministic world-space wave normal (dual swell + capillary ripples matching P14f_TransmissionWater).
    // Strictly flat `(0, 1, 0)` when `u.waveScale == 0` for exact calm-water energy conservation (~1.0).
    const evalSurfaceWorldNormal = (wp: TslNode): TslNode => {
      if (!isWater) {
        return normalize(normalWorld);
      }
      const timeSec = f.frame.div(60);
      const wx = wp.x;
      const wz = wp.z;
      const wStr = float(waveStrength).mul(u.waveScale);
      const p1 = wx.mul(2.8).add(wz.mul(1.9)).add(timeSec.mul(1.45));
      const q1 = wx.mul(1.7).sub(wz.mul(3.1)).sub(timeSec.mul(1.15));
      const p2 = wx.mul(6.4).sub(wz.mul(5.2)).add(timeSec.mul(2.35));
      const q2 = wx.mul(4.9).add(wz.mul(7.1)).sub(timeSec.mul(1.95));
      // Physical capillary wave harmonics (k ~ 9-12 rad/m) whose second derivative focuses real pool caustic filaments
      const p3 = wx.mul(9.2).add(wz.mul(6.8)).sub(timeSec.mul(2.85));
      const q3 = wx.mul(7.4).sub(wz.mul(10.6)).add(timeSec.mul(3.15));
      const slopeX = cos(p1).mul(0.55).add(cos(p2).mul(0.45)).add(cos(p3).mul(WATER_WAVE_CAPILLARY_WEIGHT)).mul(wStr);
      const slopeZ = cos(q1).mul(0.55).add(cos(q2).mul(0.45)).add(cos(q3).mul(WATER_WAVE_CAPILLARY_WEIGHT)).mul(wStr);
      return normalize(vec3(slopeX.negate(), float(1), slopeZ.negate()));
    };

    const projectWorldToLightClip = (wp: TslNode): TslNode =>
      dotMatrixRows(lightRows, vec4(wp, 1));

    const worldFromLightUvDepth = (luv: TslNode, lDepth: TslNode): TslNode => {
      const ndcX = luv.x.mul(2).sub(1);
      const ndcY = float(1).sub(luv.y.mul(2));
      return u.lightOriginWorld
        .add(u.lightRightWorld.mul(ndcX.mul(u.lightHalfExtent)))
        .add(u.lightUpWorld.mul(ndcY.mul(u.lightHalfExtent)))
        .add(u.lightDirWorld.negate().mul(lDepth));
    };

    // Pure ALU vertex metadata varyings (original light-space clip XY + surf light depth + transmission weight)
    const wpVert = evalVertexWorldPos();
    const origClipVert = projectWorldToLightClip(wpVert);
    const surfNVert = evalSurfaceWorldNormal(wpVert);
    const cosSunVert = dot(surfNVert, u.lightDirWorld);
    const surfLightDepthVert = dot(wpVert.sub(u.lightOriginWorld), u.lightDirWorld.negate());
    const f0 = float(iorToF0(iorBase));
    const fresnelVert = f0.add(float(1).sub(f0).mul(pow(float(1).sub(clamp(cosSunVert, 0, 1)), 5)));
    const transWeightVert = float(1).sub(fresnelVert).mul(isWater ? float(1) : float(desc.transmission ?? 0.92));
    // Reject grazing/back-facing glass box faces (`cosSun < 0.22`) AND smoothly fade out
    // water/glass vertices that are themselves shadowed by a taller rim/wall above them
    // (`recVert.w < surfLightDepthVert`), eliminating wall-shadow triangle sawteeth!
    const origUvVert = clamp(
      vec2(origClipVert.x.mul(0.5).add(0.5), float(0.5).sub(origClipVert.y.mul(0.5))),
      vec2(0.002),
      vec2(0.998),
    );
    const recVert = textureLevel(this.receiverRT.texture, origUvVert, 0);
    const hasRecVert = step(float(0.01), recVert.w);
    const unoccludedByRim = mix(
      float(1),
      clamp(recVert.w.sub(surfLightDepthVert.sub(0.08)).div(0.10), float(0), float(1)),
      hasRecVert,
    );
    const facingGate = (isWater ? step(float(0.05), cosSunVert) : step(float(0.22), cosSunVert))
      .mul(unoccludedByRim);

    const vOrigXY = varying(origClipVert.xy, `vCaustOrigXY_${isWater ? 'w' : 'g'}`);
    const vSurfMeta = varying(
      vec4(surfLightDepthVert, transWeightVert, facingGate, float(1)),
      `vCaustMeta_${isWater ? 'w' : 'g'}`,
    );

    // Vertex shader: Snell chromatic refraction + 3-iteration light-space tangent-plane Newton projection
    const vertexNode = Fn(() => {
      const pSurf = evalVertexWorldPos();
      const nSurf = evalSurfaceWorldNormal(pSurf);
      const lToSun = u.lightDirWorld;
      const iSun = lToSun.negate();
      const cosI = clamp(dot(nSurf, lToSun), float(0.05), float(1));

      // Chromatic R/G/B IOR shift: channelIndex 0 -> -disp, 1 -> 0, 2 -> +disp
      const dispShift = u.channelIndex.sub(1.0).mul(u.dispersion);
      const iorC = clamp(float(iorBase).add(dispShift), float(1.04), float(2.2));
      const eta1 = float(1).div(iorC);

      const sin2T1 = eta1.mul(eta1).mul(max(float(1).sub(cosI.mul(cosI)), float(0)));
      const cosT1 = sqrt(max(float(1).sub(sin2T1), float(0.01)));
      const t1 = normalize(iSun.mul(eta1).add(nSurf.mul(eta1.mul(cosI).sub(cosT1))));

      // Water has 1 air->water refraction; thick glass refracts through entry & curved exit face
      const startP = pSurf.toVar('caustStartP');
      const rayT = t1.toVar('caustRayT');
      if (!isWater && thickness > 0.12) {
        const chord = float(Math.min(thickness, 1.0)).mul(max(cosT1, float(0.35)));
        const pExit = pSurf.add(t1.mul(chord));
        const estCenter = pSurf.sub(nSurf.mul(Math.min(thickness, 1.0) * 0.5));
        const nExitOut = normalize(pExit.sub(estCenter).add(vec3(0, 1e-4, 0)));
        const nExitIn = nExitOut.negate();
        const cosI2 = clamp(dot(nExitIn, t1.negate()), float(0.08), float(1));
        const sin2T2 = iorC.mul(iorC).mul(max(float(1).sub(cosI2.mul(cosI2)), float(0)));
        const tirMask = step(sin2T2, float(0.92));
        const cosT2 = sqrt(max(float(1).sub(min(sin2T2, float(0.92))), float(0.08)));
        const tExit = normalize(t1.mul(iorC).add(nExitIn.mul(iorC.mul(cosI2).sub(cosT2))));
        startP.assign(pExit);
        rayT.assign(normalize(mix(t1, tExit, tirMask)));
      }

      const startLightDepth = dot(startP.sub(u.lightOriginWorld), iSun);
      const startClip = projectWorldToLightClip(startP);
      const startUV = clamp(
        vec2(startClip.x.mul(0.5).add(0.5), float(0.5).sub(startClip.y.mul(0.5))),
        vec2(0.002),
        vec2(0.998),
      );
      const rec0 = textureLevel(this.receiverRT.texture, startUV, 0);
      const rec0Behind = step(float(0.01), rec0.w).mul(step(startLightDepth.sub(0.02), rec0.w));
      const dz0 = max(rec0.w.sub(startLightDepth), float(0.05));
      const rayForward0 = max(dot(rayT, iSun), float(0.35));
      const maxMarchT = float(isWater ? 4.5 : 3.5);
      const tCur = clamp(
        mix(float(isWater ? 0.85 : 0.6), dz0.div(rayForward0), rec0Behind),
        float(0.02),
        maxMarchT,
      ).toVar('caustNewtonT');

      // 3-iteration light-space tangent-plane Newton solver against receiver depth+normal map
      for (let iter = 0; iter < 3; iter += 1) {
        const pk = startP.add(rayT.mul(tCur));
        const ck = projectWorldToLightClip(pk);
        const uvk = clamp(
          vec2(ck.x.mul(0.5).add(0.5), float(0.5).sub(ck.y.mul(0.5))),
          vec2(0.002),
          vec2(0.998),
        );
        const rec = textureLevel(this.receiverRT.texture, uvk, 0);
        const recValid = step(float(0.01), rec.w).mul(step(startLightDepth.sub(0.05), rec.w));
        If(recValid.greaterThan(0.5), () => {
          const qk = worldFromLightUvDepth(uvk, rec.w);
          const nk = normalize(rec.xyz.add(vec3(0, 1e-4, 0)));
          const denom = dot(rayT, nk);
          const safeDenom = select(
            denom.greaterThanEqual(0),
            max(denom, float(0.20)),
            min(denom, float(-0.20)),
          );
          const tPlane = dot(qk.sub(startP), nk).div(safeDenom);
          const pkLightDepth = dot(pk.sub(u.lightOriginWorld), iSun);
          const tFallback = tCur.add(rec.w.sub(pkLightDepth).div(rayForward0));
          const tNext = select(abs(denom).greaterThan(0.20), tPlane, tFallback);
          tCur.assign(clamp(tNext, float(0.01), maxMarchT));
        });
      }

      const pHit = startP.add(rayT.mul(tCur));
      const hitClip = projectWorldToLightClip(pHit);
      return vec4(hitClip.x, hitClip.y, float(0.5), float(1));
    })();

    // Fragment shader: hardware dFdx/dFdy micro-area compression ratio (energy conserving!)
    // Use exact `viewportCoordinate / CAUSTICS_RESOLUTION` (NOT `screenUV`, which uses canvas size!).
    const fragmentNode = Fn(() => {
      const rtUV = viewportCoordinate.xy.div(float(CAUSTICS_RESOLUTION));
      const hitXY = vec2(rtUV.x.mul(2).sub(1), float(1).sub(rtUV.y.mul(2)));
      const dOx = dFdx(vOrigXY);
      const dOy = dFdy(vOrigXY);
      const dHx = dFdx(hitXY);
      const dHy = dFdy(hitXY);
      const areaOrig = abs(dOx.x.mul(dOy.y).sub(dOx.y.mul(dOy.x)));
      const areaHit = abs(dHx.x.mul(dHy.y).sub(dHx.y.mul(dHy.x)));

      const rec = textureLevel(this.receiverRT.texture, clamp(rtUV, vec2(0.002), vec2(0.998)), 0);
      const hasReceiver = step(float(0.01), rec.w);
      const receiverBelow = step(vSurfMeta.x.sub(0.04), rec.w);
      // Reject folded / stretched discontinuity slivers (triangles straddling vertical
      // basin walls & seabed) and grazing vertical receiver faces so dark corner fans
      // never darken the underwater floor.
      const hitSpan = max(length(dHx), length(dHy));
      const origSpan = max(length(dOx), length(dOy));
      const notFolded = step(areaHit, max(areaOrig.mul(5.5), float(1e-5)))
        .mul(step(hitSpan, max(origSpan.mul(4.5), float(0.025))));
      const recN = normalize(rec.xyz.add(vec3(0, 1e-4, 0)));
      const recFacingSun = step(float(0.20), dot(recN, u.lightDirWorld));
      const valid = hasReceiver.mul(receiverBelow).mul(vSurfMeta.z).mul(notFolded).mul(recFacingSun);

      const rawRatio = areaOrig.div(max(areaHit, float(1e-7)));
      const gain = clamp(rawRatio, float(0), float(CAUSTICS_MAX_GAIN))
        .mul(vSurfMeta.y)
        .mul(valid);

      const tintRgb = vec3(tintR, tintG, tintB);
      const rgbOut = u.channelMask.mul(tintRgb).mul(gain);
      const alphaCov = valid.mul(float(1 / 3));
      return max(vec4(rgbOut, alphaCov), vec4(0));
    })();

    const mat = new MeshBasicNodeMaterial();
    mat.depthTest = false;
    mat.depthWrite = false;
    mat.side = isWater ? DoubleSide : FrontSide;
    mat.blending = CustomBlending;
    mat.blendEquation = AddEquation;
    mat.blendSrc = OneFactor;
    mat.blendDst = OneFactor;
    assignMaterialNodes(mat, { vertexNode, fragmentNode });
    return mat;
  }

  /**
   * Frame the orthographic sun camera around active layer-2 refractive meshes
   * and run:
   *   (1) receiver depth/normal capture (layer-0 opaque geometry)
   *   (2) 3-channel R/G/B Newton-projected caustic rasterization into `target`.
   */
  render(target: RenderTarget, lightDirWorld: Vector3): boolean {
    const refractive = this.session.platform.queues.refractive;
    if (refractive.length === 0 || this.uniforms.enabled.value < 0.5) {
      return false;
    }

    // 1. Compute tight world bounding sphere of all refractive meshes
    this.tmpBox.makeEmpty();
    for (const item of refractive) {
      item.mesh.updateWorldMatrix(true, false);
      this.tmpItemBox.setFromObject(item.mesh);
      if (!this.tmpItemBox.isEmpty()) {
        this.tmpBox.union(this.tmpItemBox);
      }
    }
    if (this.tmpBox.isEmpty()) return false;
    this.tmpBox.getBoundingSphere(this.tmpSphere);

    const sunDir = this.uniforms.lightDirWorld.value.copy(lightDirWorld);
    if (sunDir.lengthSq() < 1e-6) sunDir.set(0.4, 0.8, 0.3);
    sunDir.normalize();

    const halfExtent = Math.max(3.6, this.tmpSphere.radius + 2.2);
    const camDist = halfExtent * 2.4;
    const center = this.tmpSphere.center;
    const camPos = this.uniforms.lightOriginWorld.value
      .copy(center)
      .addScaledVector(sunDir, camDist);

    this.tmpUp.set(Math.abs(sunDir.y) > 0.96 ? 1 : 0, Math.abs(sunDir.y) > 0.96 ? 0 : 1, 0);
    this.lightCamera.position.copy(camPos);
    this.lightCamera.up.copy(this.tmpUp);
    this.lightCamera.lookAt(center);
    this.lightCamera.left = -halfExtent;
    this.lightCamera.right = halfExtent;
    this.lightCamera.top = halfExtent;
    this.lightCamera.bottom = -halfExtent;
    this.lightCamera.near = 0.25;
    this.lightCamera.far = camDist * 2.5 + halfExtent * 2;
    this.lightCamera.updateProjectionMatrix();
    this.lightCamera.updateMatrixWorld(true);

    // Extract camera basis vectors & VP rows for shader world-reconstruction
    const m = this.lightCamera.matrixWorld.elements;
    this.tmpRight.set(m[0]!, m[1]!, m[2]!).normalize();
    this.tmpCamUp.set(m[4]!, m[5]!, m[6]!).normalize();
    this.uniforms.lightRightWorld.value.copy(this.tmpRight);
    this.uniforms.lightUpWorld.value.copy(this.tmpCamUp);
    this.uniforms.lightHalfExtent.value = halfExtent;

    this.tmpVP.multiplyMatrices(
      this.lightCamera.projectionMatrix,
      this.lightCamera.matrixWorldInverse,
    );
    const e = this.tmpVP.elements;
    this.uniforms.lightRow0.value.set(e[0]!, e[4]!, e[8]!, e[12]!);
    this.uniforms.lightRow1.value.set(e[1]!, e[5]!, e[9]!, e[13]!);
    this.uniforms.lightRow2.value.set(e[2]!, e[6]!, e[10]!, e[14]!);
    this.uniforms.lightRow3.value.set(e[3]!, e[7]!, e[11]!, e[15]!);

    const renderer = this.session.platform.renderer;
    const scene = this.session.platform.scene;

    // 2. Capture opaque layer-0 receiver depth & world normal from sun view
    const prevOverride = scene.overrideMaterial;
    const prevAutoClear = renderer.autoClear;
    this.lightCamera.layers.set(0);
    scene.overrideMaterial = this.receiverMaterial;
    renderer.autoClear = false;
    renderer.setRenderTarget(this.receiverRT);
    // Clear receiver depth `.a = 0` (empty sentinel) so unhit pixels never receive caustics
    renderer.setClearColor(this.clearReceiver, 0);
    renderer.clear();
    renderer.render(scene, this.lightCamera);
    scene.overrideMaterial = prevOverride;

    // 3. Synchronize proxy caustic scene with active clear refractive & water meshes
    // (skip heavily frosted glass roughness > 0.25 which diffuses light rather than focusing caustics)
    while (this.causticScene.children.length > 0) {
      this.causticScene.remove(this.causticScene.children[0]!);
    }
    this.activeProxies.length = 0;
    for (const item of refractive) {
      if (!item.mesh.visible) continue;
      if (item.desc.isWater !== true && (item.desc.roughness ?? 0.05) > 0.25) continue;
      const entry = this.getOrCreateProxy(item.mesh, item.desc);
      entry.mesh.matrixWorld.copy(item.mesh.matrixWorld);
      entry.mesh.matrix.copy(item.mesh.matrixWorld);
      this.causticScene.add(entry.mesh);
      this.activeProxies.push(entry);
    }

    // 4. Additive 3-channel chromatic R / G / B caustic rasterization -> causticAccumRT
    renderer.setRenderTarget(this.causticAccumRT);
    renderer.setClearColor(this.clearZero, 0);
    renderer.clear();

    if (this.activeProxies.length > 0) {
      this.lightCamera.layers.set(0);
      const channels: readonly (readonly [number, number, number, number])[] = [
        [0, 1, 0, 0],
        [1, 0, 1, 0],
        [2, 0, 0, 1],
      ];
      for (const [chIdx, mr, mg, mb] of channels) {
        this.uniforms.channelIndex.value = chIdx;
        this.uniforms.channelMask.value.set(mr, mg, mb);
        renderer.render(this.causticScene, this.lightCamera);
      }
    }

    // 5. Pack (caustics.rgb, receiverLightDepth) into single target `mat:CausticsMap`
    // so P05a_DirectDiffuse consumes only 1 texture binding (staying <= 16 WebGPU baseline!).
    this.session.platform.quad.material = this.combineMaterial;
    renderer.setRenderTarget(target);
    this.session.platform.quad.render(renderer);

    renderer.setRenderTarget(null);
    renderer.autoClear = prevAutoClear;
    this.dispatchCount += 1;
    return true;
  }

  /**
   * Reproject `worldPos` into `mat:CausticsMap` inside `P05a_DirectDiffuse`
   * using ONLY 1 sampled texture (`CAUSTICS_MAP_SIGNAL`, whose `.a` carries
   * exact receiver linear light depth on covered pixels and `0` elsewhere).
   */
  sampleCausticsModTsl(worldPos: TslNode, worldN: TslNode): TslNode {
    const u = this.uniforms;
    const lightRows = {
      row0: u.lightRow0,
      row1: u.lightRow1,
      row2: u.lightRow2,
      row3: u.lightRow3,
    };
    const clip = dotMatrixRows(lightRows, vec4(worldPos, 1));
    const cUV = vec2(clip.x.mul(0.5).add(0.5), float(0.5).sub(clip.y.mul(0.5)));
    const inBounds = step(float(0.006), cUV.x)
      .mul(step(cUV.x, float(0.994)))
      .mul(step(float(0.006), cUV.y))
      .mul(step(cUV.y, float(0.994)));
    const clampedUV = clamp(cUV, vec2(0.006), vec2(0.994));

    const caust = this.session.sampleSignalLevel(CAUSTICS_MAP_SIGNAL, clampedUV, 0);
    const pixLightDepth = dot(worldPos.sub(u.lightOriginWorld), u.lightDirWorld.negate());
    const hasCaust = step(float(0.01), caust.a);
    const depthMatch = step(abs(pixLightDepth.sub(caust.a)), float(0.45)).mul(hasCaust);
    const facingSun = step(float(0.02), dot(worldN, u.lightDirWorld));

    const cov = inBounds.mul(depthMatch).mul(facingSun).mul(u.enabled);
    const modulated = max(
      vec3(1).add(caust.rgb.sub(vec3(1)).mul(u.intensity)),
      vec3(0.05),
    );
    return mix(vec3(1), modulated, cov);
  }

  /** Dispose and release all per-scene caustic proxies on scene reload (prevents GPU resource leaks). */
  clear(): void {
    while (this.causticScene.children.length > 0) {
      this.causticScene.remove(this.causticScene.children[0]!);
    }
    for (const entry of this.allProxies) {
      entry.material.dispose();
      entry.ownedGeometry?.dispose();
    }
    this.allProxies.length = 0;
    this.activeProxies.length = 0;
    this.proxies = new WeakMap<Mesh, CausticProxyEntry>();
  }

  dispose(): void {
    this.clear();
    this.receiverRT.dispose();
    this.causticAccumRT.dispose();
    this.receiverMaterial.dispose();
    this.combineMaterial.dispose();
  }
}
