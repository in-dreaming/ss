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
  LIGHT_PROJECTOR,
  LIGHT_RECT,
  LIGHT_SPHERE,
  LIGHT_SPOT,
  LIGHT_TUBE,
} from './lightTypes.js';

const PI = Math.PI;
/** In-scattering albedo of the participating medium (scattering / extinction). */
export const AIR_SCATTER_ALBEDO = 0.30;

export interface AirScatterInputs {
  /** Screen UV of this froxel-tile pixel (NOT the froxel atlas UV). */
  readonly screenUV: TslNode;
  /** View-space position of the froxel cell centre (camera at the origin). */
  readonly viewPosition: TslNode;
  /** World-space camera -> froxel cell direction. */
  readonly rayWorld: TslNode;
  /** 0/1 config gate. OFF must produce exactly zero added radiance. */
  readonly enabled: TslUniform<number>;
}

/**
 * §1.7 / §1.8: consume the clustered `airIndicesRead` light table in P11a.
 *
 * The opaque table is clipped by surface depth; the AIR table is not, so a
 * lamp that only illuminates the air in front of the visible wall survives
 * here. For each froxel cell we evaluate a CLOSEST-POINT closed-form solid
 * angle instead of the (much more expensive) fitted-LTC matrix integral:
 *
 *   rect / disk : Omega ~ A * |cos| / (d_closest^2 + A/pi)
 *   tube        : Omega ~ 2r/d * [atan((L-z)/d) + atan((L+z)/d)]
 *                 (exact integral of r/(d^2 + l^2) along the segment)
 *   sphere/point: I / (d^2 + r^2)  (softened inverse square)
 *
 * Directional sun and hemisphere fill are deliberately skipped: their ambient
 * contribution is already carried by `fogColor * phase`, so adding them again
 * would double-bill the sky. Spot / projector get their cone envelope, all
 * finite lights get the same (1 - (d/R)^4)^2 range window as surface shading.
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
    const isRect = nearCode(LIGHT_RECT);
    const isDisk = nearCode(LIGHT_DISK);
    const isSphere = nearCode(LIGHT_SPHERE);
    const isTube = nearCode(LIGHT_TUBE);
    const isCone = max(nearCode(LIGHT_SPOT), nearCode(LIGHT_PROJECTOR));
    const isArea = max(isRect, isDisk);
    const isGlobal = max(nearCode(LIGHT_DIRECTIONAL), nearCode(LIGHT_HEMISPHERE));

    const centre = v0.xyz;
    const axis = normalize(v1.xyz);
    const right = normalize(v4.xyz);
    const up = normalize(v5.xyz);
    const halfWidth = max(v4.w, float(0.01));
    const halfHeight = max(v5.w, float(0.01));
    const radius = max(v3.z, float(0.02));
    const range = max(v1.w, float(0.1));
    /**
     * §1.9: a dynamic screen area light carries its P04d tile index in v7.x
     * (>= SCREEN_COOKIE_OFFSET). Sample the LOD3 cell centre — the spatially
     * uniform radiation mean of the whole screen — and colour the in-scattered
     * radiance with it. This is the LV_Apply equivalent: fog in front of a
     * screen that is entirely OUTSIDE the camera frustum still changes colour
     * with the video frame, with no SSR / SSILVB dependency.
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

    // Emitting-side cosine; two-sided rect/disk emit from both hemispheres.
    const cosEmit = dot(axis, L.negate());
    const emitCos = mix(max(cosEmit, float(0)), abs(cosEmit), twoSided);
    const frontMask = max(step(float(0), cosEmit), twoSided);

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

    const omegaPunctual = float(1).div(
      centreDistance.mul(centreDistance).add(radius.mul(radius)).add(float(1e-4)),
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
    const coneT = clamp(
      cosAngle.sub(v3.x).div(max(v3.y.sub(v3.x), float(1e-3))),
      float(0), float(1),
    );
    const cone = mix(float(1), coneT.mul(coneT).mul(float(3).sub(coneT.mul(2))), isCone);

    // Anisotropic (Mie-like) phase gain: brighter when looking towards a lamp.
    const lightDirWorld = session.envState.viewToWorldDir(L);
    const phaseGain = float(1).add(
      clamp(dot(input.rayWorld, lightDirWorld), float(-0.5), float(1)).mul(0.35),
    );

    scatter.addAssign(
      radiance
        .mul(omega)
        .mul(window)
        .mul(cone)
        .mul(phaseGain)
        .mul(float(AIR_SCATTER_ALBEDO).div(4 * PI))
        .mul(float(1).sub(isGlobal)),
    );
  });

  return scatter.mul(input.enabled);
}
