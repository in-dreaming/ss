/**
 * §10.1 — Bent-Normal Cone-Cone Specular Occlusion & Jimenez Multi-Bounce AO.
 *
 * Shared CPU oracle + TSL GPU implementation:
 *  1. `jimenezMultiBounceAo`: cubic chromatic multi-bounce approximation
 *     (Jimenez et al., SIGGRAPH 2016) eliminating overly dark grey corners on
 *     high-albedo walls while preserving exact white-furnace (`ao = 1 -> 1`)
 *     and black (`ao = 0 -> 0`) boundaries.
 *  2. `coneConeSpecularOcclusion`: exact Oat & Sander (2007) spherical-cap
 *     intersection between the GGX specular reflection cone `(R, theta_spec(r))`
 *     and the bent-normal visibility aperture `(B, theta_occ(ao))`, normalised
 *     against the unoccluded hemisphere baseline `(N, pi/2)` so open flat
 *     planes suffer strictly ZERO darkening while occluded corners / under-table
 *     crevices suppress probe/IBL sky leaks.
 */
import {
  Fn,
  acos,
  clamp,
  cos,
  dot,
  exp2,
  float,
  max,
  min,
  mix,
  pow,
  select,
  sin,
  step,
  vec3,
  type TslNode,
} from '../../platform/three/tsl.js';

export type Vec3Tuple = readonly [number, number, number];

const HALF_PI = Math.PI * 0.5;
const TWO_PI = Math.PI * 2.0;

const clampNum = (x: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, x));

// ---------------------------------------------------------------------------
// 1. Jimenez (2016) Chromatic Multi-Bounce AO
// ---------------------------------------------------------------------------

/**
 * Cubic chromatic multi-bounce AO (CPU oracle).
 * Coefficients match Jimenez 2016 with `c = 1 - a - b` exact-endpoint polish
 * so `ao = 1` maps identically to `1` (white-furnace conservation) and `ao = 0`
 * maps identically to `0`.
 */
export function jimenezMultiBounceAoCpu(ao: number, albedo: Vec3Tuple): [number, number, number] {
  const x = clampNum(ao, 0, 1);
  const evalChannel = (rhoRaw: number): number => {
    const rho = clampNum(rhoRaw, 0, 1);
    const a = 2.0404 * rho - 0.3324;
    const b = -4.7951 * rho + 0.6417;
    const c = 2.7547 * rho + 0.6907;
    return clampNum(x * (x * (x * a + b) + c), 0, 1);
  };
  return [evalChannel(albedo[0]), evalChannel(albedo[1]), evalChannel(albedo[2])];
}

/** GPU TSL counterpart of `jimenezMultiBounceAoCpu`. */
export function jimenezMultiBounceAoTsl(ao: TslNode, albedo: TslNode): TslNode {
  const x = clamp(ao, float(0), float(1));
  const rho = clamp(albedo, vec3(0), vec3(1));
  const a = rho.mul(2.0404).sub(vec3(0.3324));
  const b = rho.mul(-4.7951).add(vec3(0.6417));
  const c = rho.mul(2.7547).add(vec3(0.6907));
  return clamp(a.mul(x).add(b).mul(x).add(c).mul(x), vec3(0), vec3(1));
}

// ---------------------------------------------------------------------------
// 2. Cone-Cone Bent-Normal Specular Occlusion (Oat & Sander 2007)
// ---------------------------------------------------------------------------

/** Monotone GGX roughness -> specular cone half-angle in `[0.15, pi/2]`. */
export function specularConeHalfAngleCpu(roughness: number): number {
  const r = clampNum(roughness, 0.02, 1);
  return clampNum(Math.atan(2.0 * r * r) + 0.15, 0.15, HALF_PI);
}

/** Solid-angle-preserving AO -> open visibility cone half-angle in `[0, pi/2]`. */
export function visibilityConeHalfAngleCpu(ao: number): number {
  const a = clampNum(ao, 0, 1);
  return Math.acos(clampNum(1 - a, 0, 1));
}

/**
 * Exact spherical-cap intersection area `A_cap(r1, r2, gamma)` in `[0, 4*pi]`
 * (Oat & Sander 2007). Returns `0` when disjoint, `2*pi*(1 - cos(min(r1,r2)))`
 * when nested, and the exact spherical-lune integral on partial overlap.
 */
export function sphericalCapIntersectionAreaCpu(r1Raw: number, r2Raw: number, gammaRaw: number): number {
  const r1 = clampNum(r1Raw, 0, HALF_PI);
  const r2 = clampNum(r2Raw, 0, HALF_PI);
  const gamma = clampNum(gammaRaw, 0, Math.PI);

  if (r1 <= 1e-6 || r2 <= 1e-6) return 0;
  if (gamma >= r1 + r2) return 0;
  if (gamma <= Math.abs(r1 - r2)) {
    const rMin = Math.min(r1, r2);
    return TWO_PI * (1 - Math.cos(rMin));
  }

  const cr1 = Math.cos(r1);
  const sr1 = Math.max(Math.sin(r1), 1e-6);
  const cr2 = Math.cos(r2);
  const sr2 = Math.max(Math.sin(r2), 1e-6);
  const cg = Math.cos(gamma);
  const sg = Math.max(Math.sin(gamma), 1e-6);

  const phi1 = Math.acos(clampNum((cr2 - cr1 * cg) / (sr1 * sg), -1, 1));
  const phi2 = Math.acos(clampNum((cr1 - cr2 * cg) / (sr2 * sg), -1, 1));
  const phiP = Math.acos(clampNum((cg - cr1 * cr2) / (sr1 * sr2), -1, 1));

  return Math.max(0, TWO_PI - 2 * phiP - 2 * phi1 * cr1 - 2 * phi2 * cr2);
}

/**
 * Normalized Cone-Cone Bent-Normal Specular Occlusion in `[0, 1]` (CPU oracle).
 *
 * Divides the bent-cone/spec-cone intersection by the unoccluded hemisphere
 * baseline `(N, pi/2)` so:
 *  - `ao = 1` with `bentNormal = normal` yields **exact `1.0`** at every
 *    roughness and viewing angle (zero darkening on open planes);
 *  - `ao = 0` yields **exact `0.0`** (zero corner sky leak);
 *  - Tilting `bentNormal` away from reflection `R` smoothly attenuates indirect
 *    specular reflection proportional to the true spherical cone overlap.
 */
export function coneConeSpecularOcclusionCpu(
  ao: number,
  roughness: number,
  normal: Vec3Tuple,
  bentNormal: Vec3Tuple,
  reflDir: Vec3Tuple,
): number {
  const a = clampNum(ao, 0, 1);
  if (a <= 1e-5) return 0;

  const rSpec = specularConeHalfAngleCpu(roughness);
  const rOcc = visibilityConeHalfAngleCpu(a);

  const dotBR = clampNum(
    bentNormal[0] * reflDir[0] + bentNormal[1] * reflDir[1] + bentNormal[2] * reflDir[2],
    -1,
    1,
  );
  const dotNR = clampNum(
    normal[0] * reflDir[0] + normal[1] * reflDir[1] + normal[2] * reflDir[2],
    -1,
    1,
  );

  const gammaOcc = Math.acos(dotBR);
  const gammaHem = Math.acos(dotNR);

  const areaOcc = sphericalCapIntersectionAreaCpu(rSpec, rOcc, gammaOcc);
  const areaBase = sphericalCapIntersectionAreaCpu(rSpec, HALF_PI, gammaHem);
  const coneRatio = areaBase <= 1e-6 ? a : clampNum(areaOcc / areaBase, 0, 1);

  // Smooth-mirror stabilization (Lagarde 2014): prevents binary cliff-edge
  // speckling on low-roughness mirror floors (both grazing AND top-down near
  // lightly occluded objects where `ao > 0.45`) while preserving full Oat &
  // Sander directional occlusion inside deep occluded corners (`ao <= 0.45`).
  const r = clampNum(roughness, 0.02, 1);
  const ndotR = clampNum(dotNR, 0, 1);
  const lagardeExp = Math.pow(2, -16 * r - 1);
  const lagardeBase = clampNum(Math.pow(clampNum(ndotR + a, 0, 2), lagardeExp) - 1 + a, 0, 1);
  const dirGuard = clampNum(dotBR / Math.max(ndotR, 0.15), 0.25, 1.0);
  const grazingWeight = (1 - ndotR) * (1 - ndotR) * (1 - r);
  const openMirrorWeight = clampNum((a - 0.45) / 0.45, 0, 1) * (1 - r);
  const stabWeight = Math.max(grazingWeight, openMirrorWeight);
  const stabilized = coneRatio + (Math.max(coneRatio, lagardeBase * dirGuard) - coneRatio) * stabWeight;
  return clampNum(stabilized, 0, 1);
}

/** GPU TSL spherical-cap intersection area mirroring `sphericalCapIntersectionAreaCpu`. */
function sphericalCapIntersectionAreaTsl(r1In: TslNode, r2In: TslNode, gammaIn: TslNode): TslNode {
  return Fn(() => {
    const r1 = clamp(r1In, float(0), float(HALF_PI));
    const r2 = clamp(r2In, float(0), float(HALF_PI));
    const gamma = clamp(gammaIn, float(0), float(Math.PI));

    const rMin = min(r1, r2);
    const nestedArea = float(TWO_PI).mul(float(1).sub(cos(rMin)));

    const cr1 = cos(r1);
    const sr1 = max(sin(r1), float(1e-5));
    const cr2 = cos(r2);
    const sr2 = max(sin(r2), float(1e-5));
    const cg = cos(gamma);
    const sg = max(sin(gamma), float(1e-5));

    const phi1 = acos(clamp(cr2.sub(cr1.mul(cg)).div(sr1.mul(sg)), float(-1), float(1)));
    const phi2 = acos(clamp(cr1.sub(cr2.mul(cg)).div(sr2.mul(sg)), float(-1), float(1)));
    const phiP = acos(clamp(cg.sub(cr1.mul(cr2)).div(sr1.mul(sr2)), float(-1), float(1)));

    const partialArea = max(
      float(TWO_PI).sub(phiP.mul(2)).sub(phi1.mul(cr1).mul(2)).sub(phi2.mul(cr2).mul(2)),
      float(0),
    );

    const diff = max(r1.sub(r2), r2.sub(r1));
    const isNested = step(gamma, diff);
    const isDisjoint = step(r1.add(r2), gamma);
    const hasRadius = step(float(1e-5), rMin);
    const area = mix(partialArea, nestedArea, isNested);
    return area.mul(float(1).sub(isDisjoint)).mul(hasRadius);
  })();
}

/**
 * GPU TSL counterpart of `coneConeSpecularOcclusionCpu`.
 * Uses a fast polynomial `atan(x)` approximation (`x / (1 + 0.28 * x^2)` for
 * `x <= 1`, `pi/2 - x / (x^2 + 0.28)` for `x > 1`, max error < 0.004 rad)
 * to stay 100% portable across all TSL builds without requiring an `atan` export.
 */
export function coneConeSpecularOcclusionTsl(
  ao: TslNode,
  roughness: TslNode,
  normalView: TslNode,
  bentNormalView: TslNode,
  reflView: TslNode,
): TslNode {
  return Fn(() => {
    const a = clamp(ao, float(0), float(1));
    const r = clamp(roughness, float(0.02), float(1));
    const x = r.mul(r).mul(2.0);
    const x2 = x.mul(x);
    const atanSmall = x.div(float(1).add(x2.mul(0.28)));
    const atanLarge = float(HALF_PI).sub(x.div(x2.add(0.28)));
    const atanX = select(x.lessThanEqual(float(1)), atanSmall, atanLarge);
    const rSpec = clamp(atanX.add(0.15), float(0.15), float(HALF_PI));
    const rOcc = acos(clamp(float(1).sub(a), float(0), float(1)));

    const dotBR = clamp(dot(bentNormalView, reflView), float(-1), float(1));
    const dotNR = clamp(dot(normalView, reflView), float(-1), float(1));
    const gammaOcc = acos(dotBR);
    const gammaHem = acos(dotNR);

    const areaOcc = sphericalCapIntersectionAreaTsl(rSpec, rOcc, gammaOcc);
    const areaBase = sphericalCapIntersectionAreaTsl(rSpec, float(HALF_PI), gammaHem);
    const coneRatio = select(
      areaBase.greaterThan(float(1e-5)),
      clamp(areaOcc.div(max(areaBase, float(1e-5))), float(0), float(1)),
      a,
    );

    // Smooth-mirror stabilization (Lagarde 2014) mirroring CPU oracle.
    const ndotR = clamp(dotNR, float(0), float(1));
    const lagardeExp = exp2(r.mul(-16).sub(1));
    const lagardeBase = clamp(
      pow(clamp(ndotR.add(a), float(0.0001), float(2)), lagardeExp).sub(1).add(a),
      float(0),
      float(1),
    );
    const dirGuard = clamp(dotBR.div(max(ndotR, float(0.15))), float(0.25), float(1));
    const oneMinusNR = float(1).sub(ndotR);
    const grazingWeight = oneMinusNR.mul(oneMinusNR).mul(float(1).sub(r));
    const openMirrorWeight = clamp(a.sub(0.45).div(0.45), float(0), float(1)).mul(float(1).sub(r));
    const stabWeight = max(grazingWeight, openMirrorWeight);
    const stabilized = clamp(
      mix(coneRatio, max(coneRatio, lagardeBase.mul(dirGuard)), stabWeight),
      float(0),
      float(1),
    );
    return select(a.greaterThan(float(1e-5)), stabilized, float(0));
  })();
}
