import {
  Loop,
  abs,
  atan,
  clamp,
  dot,
  float,
  floor,
  max,
  min,
  mix,
  mod,
  normalize,
  sqrt,
  step,
  textureLevel,
  uint,
  vec2,
  vec3,
  type TslNode,
  type TslUniform,
} from '../../platform/three/tsl.js';
import type { RenderSession } from '../session/RenderSession.js';
import {
  SCREEN_COOKIE_OFFSET,
  SCREEN_MAX_LOD,
  SCREEN_TILES,
  screenCellUv,
} from './areaLightPrefilter.js';
import { MAX_LIGHTS_PER_CLUSTER } from './lightClusters.js';
import {
  FLAG_IS_TRI,
  FLAG_TWO_SIDED,
  LIGHT_DIRECTIONAL,
  LIGHT_DISK,
  LIGHT_HEMISPHERE,
  LIGHT_POINT,
  LIGHT_PROJECTOR,
  LIGHT_RECT,
  LIGHT_SPHERE,
  LIGHT_SPOT,
  LIGHT_TUBE,
} from './lightTypes.js';
import { sampleVolumetricLocalShadow } from './shadowSampling.js';

const PI = Math.PI;
/** In-scattering single-scattering albedo (sigma_s / sigma_t) of clean water/haze mist. */
export const AIR_SCATTER_ALBEDO = 0.78;

/**
 * §4.1 Henyey-Greenstein phase function `p_g(cosTheta)`:
 *   p_g(mu) = (1 - g^2) / (4*pi * (1 + g^2 - 2*g*mu)^(3/2))
 * Normalised over the sphere (`integral p_g dOmega = 1`).
 * `cosTheta = dot(rayWorld, dirToLightWorld)` so looking toward a lamp (`+1`)
 * produces the forward-scattering silver-lining / Tyndall peak when `g > 0`.
 */
export function henyeyGreensteinPhaseNode(cosTheta: TslNode, phaseG: TslNode): TslNode {
  const g = clamp(phaseG, float(-0.92), float(0.92));
  const mu = clamp(cosTheta, float(-1), float(1));
  const g2 = g.mul(g);
  const denom = max(float(1).add(g2).sub(g.mul(2).mul(mu)), float(0.0025));
  return float(1).sub(g2).div(denom.mul(sqrt(denom)).mul(float(4 * PI)));
}

export interface AirScatterInputs {
  /** Screen UV of this froxel-tile pixel (NOT the froxel atlas UV). */
  readonly screenUV: TslNode;
  /** View-space position of the froxel cell centre (camera at the origin). */
  readonly viewPosition: TslNode;
  /** World-space camera -> froxel cell direction. */
  readonly rayWorld: TslNode;
  /** 0/1 config gate. OFF must produce exactly zero added radiance. */
  readonly enabled: TslUniform<number>;
  /** §4.1: effective voxel Henyey-Greenstein anisotropy `g` (defaults to 0.45). */
  readonly phaseG?: TslNode;
  /** §4.1: 0/1 volumetric shadow sampling gate (defaults to 1). */
  readonly shadowsEnabled?: TslNode;
}

/**
 * §1.7 / §1.8 / §4.1: consume the clustered `airIndicesRead` light table in P11a.
 *
 * The opaque table is clipped by surface depth; the AIR table is not, so a
 * lamp that only illuminates the air in front of the visible wall (or sits
 * completely off-screen behind a window grille!) survives here.
 *
 * §4.1 upgrades:
 *   - Samples `light:LocalShadowAtlas` (`v3.w` shadowSlot) for spot & point
 *     lights so occluded air stays dark and window slats carve real God Rays;
 *   - Replaces the ad-hoc linear phase gain with the normalised
 *     Henyey-Greenstein phase function `p_g(omega_i, omega_o)`.
 *
 * Must be called INSIDE a TSL Fn() scope (creates mutable shader variables).
 */
export function accumulateAirLightInscatter(
  session: RenderSession,
  input: AirScatterInputs,
): TslNode {
  const clusters = session.clusters;
  const u = clusters.uniforms;
  const viewZ = max(input.viewPosition.z.negate(), u.near);
  const phaseG = input.phaseG ?? float(0.45);
  const shadowsOn = input.shadowsEnabled ?? float(1);
  // Exact same cluster id as surface shading, so the air list and the direct
  // light loop can never disagree about which lamps are in this froxel.
  const clusterId = uint(clusters.clusterIdAt(input.screenUV, viewZ));
  const scatter = vec3(0).toVar('airLightInscatter');
  const airCount = uint(min(
    float(clusters.airCountsRead.element(clusterId)),
    float(MAX_LIGHTS_PER_CLUSTER),
  ));

  Loop({ start: uint(0), end: airCount, type: 'uint', condition: '<', name: 'ail' }, ({ ail }) => {
    const li = clusters.airIndicesRead.element(
      clusterId.mul(MAX_LIGHTS_PER_CLUSTER).add(ail),
    );
    const v0 = clusters.lightField(li, 0);
    const v1 = clusters.lightField(li, 1);
    const v2 = clusters.lightField(li, 2);
    const v3 = clusters.lightField(li, 3);
    const v4 = clusters.lightField(li, 4);
    const v5 = clusters.lightField(li, 5);
    const v6 = clusters.lightField(li, 6);
    const v7 = clusters.lightField(li, 7);

    const kind = v0.w;
    const nearCode = (code: number): TslNode =>
      step(float(code - 0.5), kind).mul(step(kind, float(code + 0.5)));
    const isPoint = nearCode(LIGHT_POINT);
    const isRect = nearCode(LIGHT_RECT);
    const isDisk = nearCode(LIGHT_DISK);
    const isSphere = nearCode(LIGHT_SPHERE);
    const isTube = nearCode(LIGHT_TUBE);
    const isCone = max(nearCode(LIGHT_SPOT), nearCode(LIGHT_PROJECTOR));
    const isArea = max(isRect, isDisk);
    const isGlobal = max(nearCode(LIGHT_DIRECTIONAL), nearCode(LIGHT_HEMISPHERE));
    void isSphere;

    const centre = v0.xyz;
    const axis = normalize(v1.xyz);
    const right = normalize(v4.xyz);
    const up = normalize(v5.xyz);
    const halfWidth = max(v4.w, float(0.01));
    const halfHeight = max(v5.w, float(0.01));
    const radius = max(v3.z, float(0.02));
    const range = max(v1.w, float(0.1));
    const shadowSlot = v3.w;

    /**
     * §1.9: a dynamic screen area light carries its P04d tile index in v7.x
     * (>= SCREEN_COOKIE_OFFSET). Sample the LOD3 cell centre — the spatially
     * uniform radiation mean of the whole screen — and colour the in-scattered
     * radiance with it.
     */
    const dynamic = step(float(SCREEN_COOKIE_OFFSET - 0.5), v7.x)
      .mul(step(float(0), v7.x))
      .mul(max(nearCode(LIGHT_RECT), nearCode(LIGHT_DISK)));
    const screenTile = clamp(
      v7.x.sub(SCREEN_COOKIE_OFFSET), float(0), float(SCREEN_TILES - 1),
    );
    const lod3 = textureLevel(
      session.areaLightPrefilter.atlasTexture,
      screenCellUv(screenTile, float(SCREEN_MAX_LOD), float(0.5), float(0.5)),
      0,
    ).rgb;
    const radiance = v2.xyz.mul(v2.w).mul(mix(vec3(1), lod3, dynamic));
    const twoSided = mod(floor(v6.w.div(FLAG_TWO_SIDED)), 2);
    const isTri = mod(floor(v6.w.div(FLAG_IS_TRI)), 2);

    const delta = input.viewPosition.sub(centre);
    const lx = dot(delta, right);
    const ly = dot(delta, up);
    const lz = dot(delta, axis);
    const centreDistance = max(delta.length(), float(0.05));

    // Closest point on each emitter primitive (all in view space).
    const rectClosest = centre
      .add(right.mul(clamp(lx, halfWidth.negate(), halfWidth)))
      .add(up.mul(clamp(ly, halfHeight.negate(), halfHeight)));
    const unitDisk = vec2(lx.div(halfWidth), ly.div(halfHeight));
    const unitLen = sqrt(max(dot(unitDisk, unitDisk), float(1e-6)));
    const diskQ = unitDisk.div(max(unitLen, float(1)));
    const diskClosest = centre
      .add(right.mul(diskQ.x.mul(halfWidth)))
      .add(up.mul(diskQ.y.mul(halfHeight)));
    const segT = clamp(lz.div(halfWidth), float(-1), float(1));
    const tubeClosest = centre.add(axis.mul(halfWidth.mul(segT)));
    const closest = mix(
      mix(mix(rectClosest, diskClosest, isDisk), tubeClosest, isTube),
      centre,
      float(1).sub(max(isArea, isTube)),
    );

    const toClosest = closest.sub(input.viewPosition);
    const closestDistance = max(toClosest.length(), float(0.05));
    const L = toClosest.div(closestDistance);

    // Emitting-side cosine; two-sided rect/disk emit from both hemispheres,
    // and omnidirectional emitters (point / sphere / tube) emit across 4*pi.
    const cosEmit = dot(axis, L.negate());
    const emitCos = mix(max(cosEmit, float(0)), abs(cosEmit), twoSided);
    const frontMask = mix(
      float(1),
      max(step(float(0), cosEmit), twoSided),
      max(isArea, isCone),
    );

    const areaRect = float(4).mul(halfWidth).mul(halfHeight)
      .mul(mix(float(1), float(0.5), isTri));
    const areaDisk = float(PI).mul(halfWidth).mul(halfHeight);
    const emitterArea = mix(areaRect, areaDisk, isDisk);
    const omegaArea = emitterArea.mul(emitCos).div(
      closestDistance.mul(closestDistance)
        .add(emitterArea.div(PI))
        .add(float(1e-4)),
    );

    // Exact r/(d^2+l^2) line integral over [-halfWidth, +halfWidth].
    const perpendicular = max(
      input.viewPosition.sub(tubeClosest).length(),
      radius,
    );
    const segA = halfWidth.sub(halfWidth.mul(segT));
    const segB = halfWidth.add(halfWidth.mul(segT));
    const omegaTube = min(
      radius.mul(2).div(perpendicular)
        .mul(atan(segA, perpendicular).add(atan(segB, perpendicular))),
      float(2 * PI),
    );

    // Volumetric voxel softening: a finite 16x16 froxel cell cannot resolve a
    // 0.1m point/spot singularity without exploding one voxel to clipped white
    // (a blocky square at the spotlight apex). Clamp the volumetric solid-angle
    // denominator radius to >= 0.42m and smoothly ramp spot cones off the apex.
    const volRadius = max(radius, float(0.42));
    const omegaPunctual = float(1).div(
      centreDistance.mul(centreDistance).add(volRadius.mul(volRadius)).add(float(1e-4)),
    );
    const omega = mix(
      mix(omegaPunctual, omegaArea, isArea),
      omegaTube,
      isTube,
    ).mul(frontMask);

    // Smooth range truncation, identical shape to physicalDistanceAttenuation.
    const t = min(closestDistance.div(range), float(1));
    const t4 = t.mul(t).mul(t).mul(t);
    const w = max(float(1).sub(t4), float(0));
    const window = w.mul(w);

    // Spot / projector cone envelope (axis is light -> scene, L is P -> light).
    const cosAngle = clamp(dot(axis, L.negate()), float(-1), float(1));
    const coneWidth = max(v3.y.sub(v3.x), float(0.12));
    const coneT = clamp(
      cosAngle.sub(v3.x).div(coneWidth),
      float(0), float(1),
    );
    const apexT = clamp(centreDistance.div(float(0.55)), float(0), float(1));
    const apexSmooth = apexT.mul(apexT).mul(float(3).sub(apexT.mul(2)));
    const cone = mix(
      float(1),
      coneT.mul(coneT).mul(float(3).sub(coneT.mul(2))).mul(apexSmooth),
      isCone,
    );

    // §4.1: Local Shadow Atlas visibility (spot tile / 6-face point cubemap).
    const rawShadowVis = sampleVolumetricLocalShadow(
      session,
      input.viewPosition,
      L,
      shadowSlot,
      isPoint,
    );
    const shadowVis = mix(float(1), rawShadowVis, shadowsOn);

    // §4.1: Normalised Henyey-Greenstein phase function p_g(omega_i, omega_o).
    // Physically normalised over the sphere (`integral p_g dOmega = 1`),
    // matching exact volumetric single-scattering `q = sigma_s * E_i * p_g`.
    const lightDirWorld = session.envState.viewToWorldDir(L);
    const phasePg = henyeyGreensteinPhaseNode(dot(input.rayWorld, lightDirWorld), phaseG);

    scatter.addAssign(
      radiance
        .mul(omega)
        .mul(window)
        .mul(cone)
        .mul(shadowVis)
        .mul(phasePg)
        .mul(float(1).sub(isGlobal)),
    );
  });

  return scatter.mul(input.enabled);
}
