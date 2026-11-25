/**
 * §6.5 Parallax Occlusion Mapping (POM · M5):
 *  - Steep parallax heightfield raymarching + linear sub-layer intersection
 *    refinement (zero stair-stepping).
 *  - Heightfield gradient normal perturbation (tangent -> view space).
 *  - Approximate directional self-shadowing (4-step grazing raymarch attenuating
 *    `G2.a` material AO inside recessed relief crevices).
 *  - Parallax-corrected previous-frame UV velocity (`deltaMotionUV` written into
 *    unclamped `G3.rg` `rg16float` so temporal reprojection tracks the recessed
 *    relief depth rather than the flat proxy quad!).
 */
import {
  DataTexture,
  LinearFilter,
  NoColorSpace,
  RGBAFormat,
  RepeatWrapping,
  UnsignedByteType,
} from 'three/webgpu';
import {
  clamp,
  cross,
  dFdx,
  dFdy,
  dot,
  float,
  max,
  mix,
  normalize,
  select,
  sqrt,
  step,
  textureLevel,
  vec2,
  vec3,
  type TslNode,
} from '../../platform/three/tsl.js';

export const POM_LAYERS = 12;
export const POM_SHADOW_STEPS = 4;

/**
 * Deterministic procedural brick/cobble heightfield `DataTexture` (128x128 RGBA8):
 *  - R = height `[0..1]` (`1` = raised stone/brick face, `0` = deep mortar groove)
 *  - G/B = precomputed central-difference slope `(dh/du, dh/dv)` mapped to `[0..1]`
 *  - A = crevice cavity factor `[0..1]`
 * Zero external assets; repeats seamlessly via `RepeatWrapping`.
 */
export function buildProceduralReliefHeightMap(size = 128): DataTexture {
  const height = new Float32Array(size * size);
  for (let y = 0; y < size; y += 1) {
    const v = y / size;
    const row = Math.floor(v * 4);
    const rv = (v * 4) - row;
    for (let x = 0; x < size; x += 1) {
      const u = (x / size + (row % 2 === 1 ? 0.25 : 0)) % 1;
      const col = Math.floor(u * 2);
      const cu = (u * 2) - col;
      // Mortar bevel widths
      const edgeU = Math.min(cu, 1 - cu);
      const edgeV = Math.min(rv, 1 - rv);
      const bevelU = Math.min(1, Math.max(0, (edgeU - 0.06) / 0.10));
      const bevelV = Math.min(1, Math.max(0, (edgeV - 0.08) / 0.12));
      const dome = Math.sin(bevelU * Math.PI * 0.5) * Math.sin(bevelV * Math.PI * 0.5);
      // Subtle relief micro-ripple on brick top
      const micro = 0.06 * Math.sin(x * 0.35 + row * 1.7) * Math.cos(y * 0.42 + col * 2.1);
      height[y * size + x] = Math.max(0, Math.min(1, dome * 0.92 + Math.max(0, micro)));
    }
  }

  const data = new Uint8Array(size * size * 4);
  const sampleH = (ix: number, iy: number): number => {
    const wx = ((ix % size) + size) % size;
    const wy = ((iy % size) + size) % size;
    return height[wy * size + wx]!;
  };

  for (let y = 0; y < size; y += 1) {
    for (let x = 0; x < size; x += 1) {
      const h = sampleH(x, y);
      const dhdu = (sampleH(x + 1, y) - sampleH(x - 1, y)) * 0.5;
      const dhdv = (sampleH(x, y + 1) - sampleH(x, y - 1)) * 0.5;
      const k = (y * size + x) * 4;
      data[k + 0] = Math.round(h * 255);
      data[k + 1] = Math.round(Math.max(0, Math.min(1, dhdu * 2.5 + 0.5)) * 255);
      data[k + 2] = Math.round(Math.max(0, Math.min(1, dhdv * 2.5 + 0.5)) * 255);
      data[k + 3] = Math.round(Math.max(0.25, Math.min(1, 0.35 + h * 0.65)) * 255);
    }
  }

  const tex = new DataTexture(data, size, size, RGBAFormat, UnsignedByteType);
  tex.wrapS = RepeatWrapping;
  tex.wrapT = RepeatWrapping;
  tex.minFilter = LinearFilter;
  tex.magFilter = LinearFilter;
  tex.colorSpace = NoColorSpace;
  tex.needsUpdate = true;
  return tex;
}

export interface PomEvalTslResult {
  readonly displacedUV: TslNode;
  readonly viewNormal: TslNode;
  readonly selfShadowAO: TslNode;
  /** View-space inward depth offset along view ray in metres (for parallax velocity). */
  readonly depthOffsetMeters: TslNode;
}

/**
 * TSL Steep POM + Linear Refinement + Height Normal + Self-Shadowing.
 * Uses unrolled fixed-step marching (`POM_LAYERS = 12`) with `textureLevel(..., 0)`
 * so it compiles cleanly in WGSL without non-uniform control-flow issues.
 */
export function buildPomEvaluationTsl(args: {
  readonly heightMap: unknown;
  readonly baseUV: TslNode;
  readonly viewPos: TslNode;
  readonly geomNormalView: TslNode;
  readonly lightDirView: TslNode;
  readonly pomScale: TslNode;
  readonly enabled: TslNode;
}): PomEvalTslResult {
  const N = normalize(args.geomNormalView);
  const V = normalize(args.viewPos.negate());

  // Construct a true UV-aligned orthonormal cotangent frame `(T, B)` in view
  // space from screen-space derivatives (Tenth-Planet method, matching Three.js
  // `tangentViewFrame`), with a safe fallback when UV gradients are degenerate.
  const q0 = dFdx(args.viewPos);
  const q1 = dFdy(args.viewPos);
  const st0 = dFdx(args.baseUV);
  const st1 = dFdy(args.baseUV);
  const q1perp = cross(q1, N);
  const q0perp = cross(N, q0);
  const rawT = q1perp.mul(st0.x).add(q0perp.mul(st1.x));
  const rawB = q1perp.mul(st0.y).add(q0perp.mul(st1.y));
  const det = max(dot(rawT, rawT), dot(rawB, rawB));
  const hasUvBasis = step(float(1e-10), det);
  const invDet = float(1).div(sqrt(max(det, float(1e-10))));
  const refAxis = select(dot(N, vec3(0, 1, 0)).mul(dot(N, vec3(0, 1, 0))).lessThan(0.92), vec3(0, 1, 0), vec3(1, 0, 0));
  const fbT = normalize(cross(refAxis, N));
  const fbB = normalize(cross(N, fbT));
  // Gram-Schmidt orthonormalise T/B against N while preserving UV orientation
  const cotT = normalize(rawT.mul(invDet).sub(N.mul(dot(rawT.mul(invDet), N))));
  const cotB = normalize(rawB.mul(invDet).sub(N.mul(dot(rawB.mul(invDet), N))));
  const T = normalize(mix(fbT, cotT, hasUvBasis));
  const B = normalize(mix(fbB, cotB, hasUvBasis));

  const Vts = normalize(vec3(dot(V, T), dot(V, B), max(dot(V, N), float(0.15))));
  const scale = args.pomScale.mul(args.enabled);
  // Walking INTO the relief along `-V` shifts UV by `-Vts.xy / Vts.z * scale`.
  const maxParallax = Vts.xy.div(max(Vts.z, float(0.25))).mul(scale);

  const stepUV = maxParallax.div(POM_LAYERS);
  const stepLayer = float(1 / POM_LAYERS);

  // Branch-free fixed-step steep parallax search + linear interpolation refinement.
  // Height map stores `h in [0, 1]` where `1 = raised brick top (depth = 0)`
  // and `0 = recessed mortar floor (depth = 1)`. Ray descends from `curLayer = 0`
  // (top) to `1` (bottom) and hits when `curLayer >= sampleDepth = 1 - h`.
  // Caching `prevDepth` from the prior step halves height-map fetches (24 -> 12).
  let hitFound = float(0);
  let curUV = args.baseUV;
  let prevUV = args.baseUV;
  let curLayer = float(0);
  let hitUV = args.baseUV;
  let hitDepth = float(0);
  let prevDepth = float(0);

  for (let i = 0; i < POM_LAYERS; i += 1) {
    const sampleDepth = float(1).sub(textureLevel(args.heightMap, curUV, 0).r);
    const isHitNow = step(sampleDepth, curLayer).mul(float(1).sub(hitFound));
    const prevLayer = max(curLayer.sub(stepLayer), float(0));
    const stepPrevDepth = i === 0 ? sampleDepth : prevDepth;
    const afterDiff = sampleDepth.sub(curLayer);
    const beforeDiff = stepPrevDepth.sub(prevLayer);
    const denom = max(beforeDiff.sub(afterDiff), float(1e-4));
    const frac = clamp(beforeDiff.div(denom), float(0), float(1));
    const refinedUV = mix(prevUV, curUV, frac);
    const refinedDepth = mix(stepPrevDepth, sampleDepth, frac);

    hitUV = mix(hitUV, refinedUV, isHitNow);
    hitDepth = mix(hitDepth, refinedDepth, isHitNow);
    hitFound = max(hitFound, isHitNow);

    prevUV = curUV;
    prevDepth = sampleDepth;
    curUV = curUV.sub(stepUV);
    curLayer = curLayer.add(stepLayer);
  }
  // If the ray reached the bottom layer without hitting, clamp to the final UV/depth.
  const finalHitUV = mix(curUV, hitUV, hitFound);
  const finalHitDepth = mix(prevDepth, hitDepth, hitFound);

  const finalUV = mix(args.baseUV, finalHitUV, args.enabled);
  const finalSample = textureLevel(args.heightMap, finalUV, 0);
  const finalH = mix(float(1), float(1).sub(finalHitDepth), args.enabled);

  // Heightfield gradient normal perturbation (UV tangent -> view space)
  const slopeU = finalSample.g.sub(0.5).mul(2.4).mul(args.enabled);
  const slopeV = finalSample.b.sub(0.5).mul(2.4).mul(args.enabled);
  const perturbedNormal = normalize(
    N.sub(T.mul(slopeU)).sub(B.mul(slopeV)),
  );

  // 4-step grazing self-shadow raymarch toward primary light in tangent space
  const L = normalize(args.lightDirView);
  const Lts = vec3(dot(L, T), dot(L, B), dot(L, N));
  const litFacing = step(float(0.02), Lts.z);
  const shadowStepUV = Lts.xy.div(max(Lts.z, float(0.25))).mul(scale).div(POM_SHADOW_STEPS);
  const shadowStepH = float(1).sub(finalH).div(POM_SHADOW_STEPS);

  let shadowOcc = float(0);
  for (let s = 1; s <= POM_SHADOW_STEPS; s += 1) {
    const sUV = finalUV.add(shadowStepUV.mul(s));
    const rayH = finalH.add(shadowStepH.mul(s));
    const occH = textureLevel(args.heightMap, sUV, 0).r;
    const delta = max(occH.sub(rayH), float(0));
    shadowOcc = max(shadowOcc, delta.mul(2.8));
  }
  const cavity = mix(float(1), finalSample.a, args.enabled);
  const selfShadow = clamp(float(1).sub(shadowOcc.mul(litFacing).mul(args.enabled)), float(0.22), float(1));
  const selfShadowAO = cavity.mul(selfShadow);

  // Recessed depth offset along view ray (in metres) for parallax velocity reprojection
  const depthOffsetMeters = float(1).sub(finalH).mul(scale).div(max(Vts.z, float(0.25)));

  return {
    displacedUV: finalUV,
    viewNormal: perturbedNormal,
    selfShadowAO,
    depthOffsetMeters,
  };
}

// ---------------------------------------------------------------------------
// CPU Oracle for POM Steep Raymarch, Self-Shadowing & Parallax Depth Offset
// ---------------------------------------------------------------------------

export function pomRaymarchCpu(args: {
  readonly heightFn: (u: number, v: number) => number;
  readonly baseUV: readonly [number, number];
  readonly viewTangent: readonly [number, number, number];
  readonly lightTangent: readonly [number, number, number];
  readonly pomScale: number;
}): {
  readonly displacedUV: [number, number];
  readonly height: number;
  readonly selfShadow: number;
  readonly depthOffset: number;
} {
  const vz = Math.max(args.viewTangent[2], 0.25);
  const maxPx = (args.viewTangent[0] / vz) * args.pomScale;
  const maxPy = (args.viewTangent[1] / vz) * args.pomScale;
  const stepX = maxPx / POM_LAYERS;
  const stepY = maxPy / POM_LAYERS;
  const stepLayer = 1 / POM_LAYERS;

  let curU = args.baseUV[0];
  let curV = args.baseUV[1];
  let prevU = curU;
  let prevV = curV;
  let curLayer = 0;
  let hitU = curU;
  let hitV = curV;
  let hitDepth = 1 - args.heightFn(curU, curV);
  let found = false;

  for (let i = 0; i < POM_LAYERS; i += 1) {
    const depth = 1 - args.heightFn(curU, curV);
    if (!found && depth <= curLayer) {
      const prevLayer = Math.max(0, curLayer - stepLayer);
      const prevDepth = 1 - args.heightFn(prevU, prevV);
      const afterDiff = depth - curLayer;
      const beforeDiff = prevDepth - prevLayer;
      const frac = Math.max(0, Math.min(1, beforeDiff / Math.max(beforeDiff - afterDiff, 1e-4)));
      hitU = prevU + (curU - prevU) * frac;
      hitV = prevV + (curV - prevV) * frac;
      hitDepth = prevDepth + (depth - prevDepth) * frac;
      found = true;
    }
    prevU = curU;
    prevV = curV;
    curU -= stepX;
    curV -= stepY;
    curLayer += stepLayer;
  }
  if (!found) {
    hitU = curU;
    hitV = curV;
    hitDepth = 1 - args.heightFn(curU, curV);
  }
  const hitH = 1 - hitDepth;

  let shadowOcc = 0;
  if (args.lightTangent[2] > 0.02) {
    const lz = Math.max(args.lightTangent[2], 0.25);
    const sx = ((args.lightTangent[0] / lz) * args.pomScale) / POM_SHADOW_STEPS;
    const sy = ((args.lightTangent[1] / lz) * args.pomScale) / POM_SHADOW_STEPS;
    const sh = (1 - hitH) / POM_SHADOW_STEPS;
    for (let s = 1; s <= POM_SHADOW_STEPS; s += 1) {
      const occH = args.heightFn(hitU + sx * s, hitV + sy * s);
      shadowOcc = Math.max(shadowOcc, Math.max(0, occH - (hitH + sh * s)) * 2.8);
    }
  }
  const selfShadow = Math.max(0.22, Math.min(1, 1 - shadowOcc));
  const depthOffset = ((1 - hitH) * args.pomScale) / Math.max(args.viewTangent[2], 0.25);

  return {
    displacedUV: [hitU, hitV],
    height: hitH,
    selfShadow,
    depthOffset,
  };
}
