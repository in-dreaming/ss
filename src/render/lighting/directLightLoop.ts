import {
  If,
  Loop,
  acos,
  atan,
  clamp,
  cross,
  dot,
  float,
  floor,
  max,
  mix,
  mod,
  normalize,
  select,
  step,
  uint,
  vec3,
  vec4,
  type TslNode,
  type TslUniform,
} from '../../platform/three/tsl.js';
import type { RenderSession } from '../session/RenderSession.js';
import {
  cookTorranceGGX,
  iesAttenuation,
  ltcRectLight,
  physicalDistanceAttenuation,
  sampleLtcLobes,
  spotConeAttenuation,
} from './brdf.js';
import {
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
import {
  hemisphereFill,
  ltcDiskLight,
  ltcTubeLight,
  projectorCookie,
  quadCookie,
  sphereLight,
  type ShapeLightArgs,
} from './lightShapes.js';
import { cosineTexturedQuad } from './ltcTexturedQuad.js';
import { buildLocalShadowVisibility } from './shadowSampling.js';
import {
  evaluateExtendedPbrTsl,
  evaluateHairDualLobeTsl,
} from '../materials/extendedBrdf.js';

export interface DirectLightInputs {
  readonly P: TslNode;
  readonly N: TslNode;
  readonly V: TslNode;
  readonly albedo: TslNode;
  readonly roughness: TslNode;
  readonly metallic: TslNode;
  readonly screenUV: TslNode;
  readonly viewZ: TslNode;
  /** One for forward fragments, sceneDepth-alpha geometry mask for deferred fullscreen passes. */
  readonly surfaceMask: TslNode;
  /** Primary-sun visibility (PCF / PCSS / CSM), evaluated once per fragment. */
  readonly sunVisibility: TslNode;
  readonly ltcEnabled: TslUniform<number>;
  readonly iesEnabled: TslUniform<number>;
  /** §1.7: gates ALL extended-emitter branches (signed A/B harness uses it). */
  readonly shapesEnabled: TslUniform<number>;
  /** §1.7 M4: analytic cubic-eigenvalue ltc_disk vs 12-edge polygon control. */
  readonly analyticDiskEnabled: TslUniform<number>;
  /**
   * §1.9: cosine-space `tri_ray` textured quad + exact horizon clip vs the
   * legacy view-space orthogonal `quadCookie` stamp (signed GPU A/B control).
   */
  readonly cosineQuadEnabled: TslUniform<number>;
  /** AOFilteredDepth.a in deferred; 1 in forward (no AO target there). */
  readonly ao: TslNode;
  /** §6.5 Optional extended PBR / Hair MaterialRecord selector & runtime gates. */
  readonly materialId?: TslNode | undefined;
  readonly isExtendedBrdf?: TslNode | undefined;
  readonly isHair?: TslNode | undefined;
  readonly extendedPbrEnabled?: TslUniform<number> | undefined;
  readonly hairEnabled?: TslUniform<number> | undefined;
  /** §12.1 Optional RGB dispersive caustics modulation applied strictly to directional sun irradiance. */
  readonly sunCausticMod?: TslNode | undefined;
  /** §14.1 Optional runtime gate enabling ReSTIR DI 1-2 winning light evaluation (deferred P05a). */
  readonly restirDiEnabled?: TslUniform<number> | undefined;
}

export interface DirectLightAccumulation {
  readonly diffuse: TslNode;
  readonly specular: TslNode;
}

/**
 * Shared multi-light direct-lighting loop for the deferred P05a/P05b and the
 * forward F02 path (todo §1.2, §1.3, §1.6, §1.7). Must be called INSIDE a TSL
 * Fn() scope because it creates mutable shader variables.
 *
 *   directional -> constant L, no inverse-square, CSM/PCSS sun shadow
 *   point       -> 1/d^2 + smooth range cut + local cube shadow
 *   spot        -> point + inner/outer cone + IES + local atlas shadow
 *   rect        -> fitted-LTC diffuse AND specular (no 1/d^2, no NdotL)
 *   disk        -> analytic cubic-eigenvalue ltc_disk (12-edge polygon A/B control)
 *   tube        -> closed-form cosine LINE integral, no MRP representative point
 *   sphere      -> Karis sphere MRP + GGX roughness widening + diffuse wrap
 *   hemisphere  -> global sky/ground normal interpolation gated by AO
 *   projector   -> spot cone + perspective/ortho frustum cookie + roughness LOD
 *   rect/disk + cookie -> Gram-Schmidt-free textured quad prefilter LOD
 */
export function accumulateDirectLights(
  session: RenderSession,
  input: DirectLightInputs,
): DirectLightAccumulation {
  const clusters = session.clusters;
  const diffuse = vec3(0).toVar('directDiffuseAccum');
  const specular = vec3(0).toVar('directSpecularAccum');
  // §1.6/§1.7: ONE fitted-LTC LUT fetch per pixel, outside the multi-light
  // loop. Rect / disk / tube all share this same pair.
  const lobes = sampleLtcLobes(
    session.ltcMat,
    session.ltcAmp,
    input.N,
    input.V,
    input.roughness,
  );
  const worldNormal = session.envState.viewToWorldDir(input.N);
  const matRec = input.materialId ? session.materials.readRecordTsl(input.materialId) : null;
  const thinTransmission = matRec ? max(matRec.m3.x.negate(), float(0)) : null;
  const runExtPbr = (input.isExtendedBrdf && input.extendedPbrEnabled)
    ? input.isExtendedBrdf.mul(input.extendedPbrEnabled)
    : null;
  const runHair = (input.isHair && input.hairEnabled)
    ? input.isHair.mul(input.hairEnabled)
    : null;

  const evaluateSingleLight = (li: TslNode, weightScale: TslNode): void => {
    const v0 = clusters.lightField(li, 0);
    const v1 = clusters.lightField(li, 1);
    const v2 = clusters.lightField(li, 2);
    const v3 = clusters.lightField(li, 3);
    const v4 = clusters.lightField(li, 4);
    const v5 = clusters.lightField(li, 5);
    const v6 = clusters.lightField(li, 6);
    const v7 = clusters.lightField(li, 7);

    const kind = v0.w;
    const near = (code: number): TslNode =>
      step(float(code - 0.5), kind).mul(step(kind, float(code + 0.5)));
    const isDirectional = step(kind, float(LIGHT_DIRECTIONAL + 0.5));
    const isPoint = near(LIGHT_POINT);
    const isSpot = near(LIGHT_SPOT);
    const isRect = near(LIGHT_RECT);
    const isDisk = near(LIGHT_DISK);
    const isSphere = near(LIGHT_SPHERE);
    const isTube = near(LIGHT_TUBE);
    const isHemisphere = near(LIGHT_HEMISPHERE);
    const isProjector = near(LIGHT_PROJECTOR);
    const isCone = max(isSpot, isProjector);
    const isGlobal = max(isDirectional, isHemisphere);
    const isExtended = step(float(LIGHT_DISK - 0.5), kind);

    const toLight = v0.xyz.sub(input.P);
    const distance = max(toLight.length(), float(0.001));
    const localL = toLight.div(distance);
    // Directional lights store surface->light in v1.xyz; local lights use the
    // geometric direction from the shaded point to the light position.
    const L = normalize(mix(localL, normalize(v1.xyz), isDirectional));

    // Physical inverse-square falloff with a smooth range cut (punctual only).
    const pointAtten = physicalDistanceAttenuation(distance, v1.w);
    const attenuation = mix(pointAtten, float(1), isGlobal);

    // Spot cone: v1.xyz is the light's forward axis (light -> scene).
    const axis = normalize(v1.xyz);
    const cosAngle = clamp(dot(axis, L.mul(-1)), float(-1), float(1));
    const cone = spotConeAttenuation(cosAngle, v3.x, v3.y);
    const coneMask = mix(float(1), cone, isCone);

    // 2D (polar, azimuth) LM-63 / analytic IES atlas; -1 is a unit response.
    // 256 point lights must NOT pay for 256 acos/atan/atlas fetches when no
    // profile is bound, so the whole photometric path is behind two branches.
    const iesMask = float(1).toVar('iesMask');
    If(max(isCone, isPoint).mul(input.iesEnabled).greaterThan(0.5), () => {
      If(v6.x.greaterThanEqual(0), () => {
        const polar = acos(cosAngle);
        const azimuth = atan(
          dot(L.mul(-1), normalize(v5.xyz)),
          dot(L.mul(-1), normalize(v4.xyz)),
        ).add(Math.PI);
        iesMask.assign(iesAttenuation({
          iesTexture: session.iesAtlas,
          profileId: v6.x,
          polar,
          azimuth,
          enabled: input.iesEnabled,
          iesScale: v6.y,
        }));
      });
    });

    // §1.4: local spot / point lights sample their own atlas tile (v3.w is the
    // slot, -1 means no shadow slot). Directional lights use the CSM/PCSS sun
    // visibility evaluated once per fragment.
    const localVisibility = buildLocalShadowVisibility(
      session,
      vec4(input.P, 1),
      input.N,
      L,
      v3.w,
      isPoint,
      input.screenUV,
    );
    const visibility = mix(localVisibility, input.sunVisibility, isDirectional);
    const causticMod = input.sunCausticMod
      ? mix(vec3(1, 1, 1), input.sunCausticMod, isDirectional)
      : vec3(1, 1, 1);
    const lightColor = v2.rgb.mul(v2.w).mul(causticMod);
    const radiance = lightColor.mul(attenuation).mul(coneMask).mul(iesMask).mul(visibility);
    // Area / extended emitters must NOT be pre-multiplied by 1/d^2 or NdotL:
    // the LTC form factor already contains both.
    const shapeRadiance = lightColor.mul(coneMask).mul(iesMask).mul(visibility);

    const brdf = cookTorranceGGX({
      N: input.N,
      V: input.V,
      L,
      albedo: input.albedo,
      roughness: input.roughness,
      metallic: input.metallic,
      radiance,
    });

    const lightDiffuse = brdf.diffuse.toVar('lightDiffuse');
    const lightSpecular = brdf.specular.toVar('lightSpecular');
    if (thinTransmission) {
      const back = max(dot(input.N, L).negate(), float(0)).mul(thinTransmission).mul(1 / Math.PI);
      lightDiffuse.addAssign(input.albedo.mul(radiance).mul(back));
    }

    // §6.5 Extended PBR lobes (Clearcoat / Sheen / Anisotropy / Iridescence)
    // Branch-guarded so standard PBR pixels pay zero extra ALU.
    if (matRec && runExtPbr) {
      If(runExtPbr.mul(float(1).sub(isExtended)).greaterThan(0.5), () => {
        const ext = evaluateExtendedPbrTsl({
          N: input.N,
          V: input.V,
          L,
          albedo: input.albedo,
          roughness: input.roughness,
          metallic: input.metallic,
          radiance,
          rec: matRec,
        });
        lightDiffuse.assign(ext.diffuse);
        lightSpecular.assign(ext.specular);
      });
    }
    // §6.5 Dual-lobe Hair Cards (Kajiya-Kay / Marschner R + TRT lobes)
    if (matRec && runHair) {
      If(runHair.mul(float(1).sub(isExtended)).greaterThan(0.5), () => {
        const hair = evaluateHairDualLobeTsl({
          N: input.N,
          V: input.V,
          L,
          albedo: input.albedo,
          roughness: input.roughness,
          radiance,
          rec: matRec,
        });
        lightDiffuse.assign(hair.diffuse);
        lightSpecular.assign(hair.specular);
      });
    }

    // Extended lights replace the punctual approximation entirely.
    If(isExtended.greaterThan(0.5), () => {
      lightDiffuse.assign(vec3(0));
      lightSpecular.assign(vec3(0));
    });

    const flags = v6.w;
    const twoSided = mod(floor(flags.div(2)), 2);
    const isTri = mod(floor(flags.div(32)), 2);
    const hasCookie = step(float(0), v7.x).mul(input.shapesEnabled);
    const shapeArgs: ShapeLightArgs = {
      P: input.P,
      N: input.N,
      V: input.V,
      albedo: input.albedo,
      roughness: input.roughness,
      metallic: input.metallic,
      t1: lobes.t1,
      t2: lobes.t2,
      radiance: shapeRadiance,
      lightColor: v2.rgb,
      attenuation,
      visibility,
      range: v1.w,
      centre: v0.xyz,
      axis: v1.xyz,
      right: v4.xyz,
      up: v5.xyz,
      halfWidth: v4.w,
      halfHeight: v5.w,
      sourceRadius: v3.z,
      cosOuter: v3.x,
      groundColor: v3.xyz.mul(v2.w),
      twoSided,
      flags,
      cookie: v7,
      cookieTexture: session.cookieAtlas,
      worldNormal,
      ao: input.ao,
      analyticDisk: input.analyticDiskEnabled,
    };

    // --- §1.6 fitted-LTC RECT (and its textured-quad twin) ----------------
    // Branch-guarded: the 4-vertex polygon integral is only executed for
    // actual rect lights, not for every point/spot in a 256-light cluster.
    If(isRect.mul(input.ltcEnabled).greaterThan(0.5), () => {
      const right = v4.xyz.mul(v4.w);
      const up = v5.xyz.mul(v5.w);
      const centre = v0.xyz;
      // Winding chosen for OUR frame (right x up = +axis, where axis is the
      // emission direction). cross(p1-p0, p3-p0) = +4*axis, so a receiver in
      // front of the emitter has front=1. When FLAG_IS_TRI (bit5) is set, c2
      // collapses onto c1 (`[c0, c1, c1, c3]`): the zero-length edge integral
      // vanishes while `cross(p1-p0, p3-p0)` stays non-degenerate.
      const c0 = centre.sub(right).sub(up);
      const c1 = centre.add(right).sub(up);
      const c2 = mix(centre.add(right).add(up), c1, isTri);
      const c3 = centre.sub(right).add(up);
      const corners: [TslNode, TslNode, TslNode, TslNode] = [c0, c1, c2, c3];
      // §1.6 spec calls for a dimensionless window on the CLOSEST-POINT
      // distance d_perp / sqrt(A), NOT the centre distance. Clamp the receiver
      // projection onto the rect (or simplex triangle) before measuring.
      const rightUnit = normalize(v4.xyz);
      const upUnit = normalize(v5.xyz);
      const delta = input.P.sub(centre);
      const rawDx = clamp(dot(delta, rightUnit), v4.w.negate(), v4.w);
      const rawDy = clamp(dot(delta, upUnit), v5.w.negate(), v5.w);
      const triExcess = max(
        rawDx.div(max(v4.w, float(1e-4))).add(rawDy.div(max(v5.w, float(1e-4)))),
        float(0),
      ).mul(0.5).mul(isTri);
      const dx = rawDx.sub(v4.w.mul(triExcess));
      const dy = rawDy.sub(v5.w.mul(triExcess));
      const closest = centre.add(rightUnit.mul(dx)).add(upUnit.mul(dy));
      const closestDistance = max(closest.sub(input.P).length(), float(0.001));

      // §1.9: a textured quad switches to the LTC cosine-space kernel. The
      // legacy ltcRectLight (Hill clipped-sphere + orthogonal quadCookie) is
      // retained verbatim as the signed GPU A/B control for the plain rects.
      If(hasCookie.mul(input.cosineQuadEnabled).greaterThan(0.5), () => {
        const q = cosineTexturedQuad({
          N: input.N,
          V: input.V,
          P: input.P,
          albedo: input.albedo,
          metallic: input.metallic,
          roughness: input.roughness,
          t1: lobes.t1,
          t2: lobes.t2,
          corners,
          lightNormal: cross(
            corners[1].sub(corners[0]),
            corners[3].sub(corners[0]),
          ),
          radiance: shapeRadiance,
          distance: closestDistance,
          range: v1.w,
          twoSided,
          isTri,
          cookie: v7,
          cookieTexture: session.cookieAtlas,
          screenTexture: session.areaLightPrefilter.atlasTexture,
        });
        lightDiffuse.assign(q.diffuse);
        lightSpecular.assign(q.specular);
      }).Else(() => {
        const ltc = ltcRectLight({
          N: input.N,
          V: input.V,
          P: input.P,
          corners,
          t1: lobes.t1,
          t2: lobes.t2,
          albedo: input.albedo,
          metallic: input.metallic,
          radiance: shapeRadiance,
          distance: closestDistance,
          range: v1.w,
          twoSided,
        });
        lightDiffuse.assign(ltc.diffuse);
        lightSpecular.assign(ltc.specular);
      });
    });

    // --- §1.7 extended emitters (gated by lighting.extendedLightShapes) ---
    If(isDisk.mul(input.ltcEnabled).mul(input.shapesEnabled).greaterThan(0.5), () => {
      const disk = ltcDiskLight(shapeArgs);
      lightDiffuse.addAssign(disk.diffuse);
      lightSpecular.addAssign(disk.specular);
    });
    If(isTube.mul(input.ltcEnabled).mul(input.shapesEnabled).greaterThan(0.5), () => {
      const tube = ltcTubeLight(shapeArgs);
      lightDiffuse.addAssign(tube.diffuse);
      lightSpecular.addAssign(tube.specular);
    });
    If(isSphere.mul(input.shapesEnabled).greaterThan(0.5), () => {
      const sphere = sphereLight(shapeArgs);
      lightDiffuse.addAssign(sphere.diffuse);
      lightSpecular.addAssign(sphere.specular);
    });
    If(isHemisphere.mul(input.shapesEnabled).greaterThan(0.5), () => {
      const fill = hemisphereFill(shapeArgs);
      lightDiffuse.addAssign(fill.diffuse);
      lightSpecular.addAssign(fill.specular);
    });
    If(isProjector.mul(input.shapesEnabled).greaterThan(0.5), () => {
      // Projectors are spot-class: keep the punctual GGX core with the cone
      // mask, then modulate by the frustum cookie below.
      const projected = cookTorranceGGX({
        N: input.N, V: input.V, L,
        albedo: input.albedo,
        roughness: input.roughness,
        metallic: input.metallic,
        radiance,
      });
      lightDiffuse.addAssign(projected.diffuse);
      lightSpecular.addAssign(projected.specular);
    });

    // --- §1.7 cookie / gobo / textured quad --------------------------------
    // Explicit LOD cells are CPU prefiltered; diffuse LOD follows the physical
    // aperture (or d_perp/sqrt(A) for a quad), specular LOD follows roughness.
    // §1.9: a rect with the cosine-space kernel already folded its texture in;
    // applying the legacy orthogonal cookie again would double-modulate it.
    If(hasCookie.mul(float(1).sub(isRect.mul(input.cosineQuadEnabled))).greaterThan(0.5), () => {
      const onPlane = max(isRect, isDisk);
      const quad = quadCookie(shapeArgs);
      const projected = projectorCookie(shapeArgs);
      const cookieDiffuse = mix(projected.diffuse, quad.diffuse, onPlane);
      const cookieSpecular = mix(projected.specular, quad.specular, onPlane);
      const cookieMask = mix(projected.mask, quad.mask, onPlane);
      lightDiffuse.assign(lightDiffuse.mul(mix(vec3(1), cookieDiffuse, cookieMask)));
      lightSpecular.assign(lightSpecular.mul(mix(vec3(1), cookieSpecular, cookieMask)));
    });

    // extendedLightShapes = false MUST remove every extended contribution.
    const keep = float(1).sub(isExtended.mul(float(1).sub(input.shapesEnabled))).mul(weightScale);
    diffuse.addAssign(lightDiffuse.mul(keep));
    specular.addAssign(lightSpecular.mul(keep));
  };

  // Single unified light loop emitting `evaluateSingleLight` EXACTLY ONCE in WGSL
  // across clustered, unclustered, and §14.1 ReSTIR DI paths (5x smaller WGSL & fast compile!).
  const clusterRange = clusters.clusterRangeAt(input.screenUV, input.viewZ);
  const useCluster = clusters.uniforms.enabled.greaterThan(0.5);
  const stdCount = select(useCluster, clusterRange.count, uint(session.lights.lightCount));

  if (input.restirDiEnabled) {
    const useRestir = input.restirDiEnabled.greaterThan(0.5);
    const winners = session.restirDi.sampleWinnersAt(input.screenUV);
    const gCount = uint(session.lights.globalLightCount).toVar();
    const loopCount = select(useRestir, gCount.add(uint(2)), stdCount).toVar();

    Loop({ start: uint(0), end: loopCount, type: 'uint', condition: '<', name: 'k' }, ({ k }) => {
      const stdLi = select(useCluster, clusters.indicesRead.element(clusterRange.base.add(k)), k);

      // ReSTIR DI slots:
      //   k < globalLightCount  -> ALL leading directional & hemisphere lights evaluated deterministically (W = 1)
      //   k == globalLightCount -> local reservoir winner A
      //   k == globalLightCount + 1 -> local reservoir winner B
      const isGlobalSlot = k.lessThan(gCount);
      const isSlotA = k.equal(gCount);
      const restirRawIdx = select(isGlobalSlot, float(k), select(isSlotA, winners.lightA, winners.lightB));
      const restirW = select(isGlobalSlot, float(1), select(isSlotA, winners.weightA, winners.weightB));
      const restirValid = select(
        isGlobalSlot,
        float(1),
        step(float(-0.5), restirRawIdx).mul(step(float(1e-6), restirW)),
      );

      const li = select(useRestir, uint(max(restirRawIdx, float(0))), stdLi);
      const wScale = select(useRestir, restirW, float(1));
      const active = select(useRestir, restirValid, float(1));
      If(active.greaterThan(0.5), () => {
        evaluateSingleLight(li, wScale);
      });
    });
  } else {
    Loop({ start: uint(0), end: stdCount, type: 'uint', condition: '<', name: 'k' }, ({ k }) => {
      const li = select(useCluster, clusters.indicesRead.element(clusterRange.base.add(k)), k);
      evaluateSingleLight(li, float(1));
    });
  }

  return {
    diffuse: max(diffuse.mul(input.surfaceMask), vec3(0)),
    specular: max(specular.mul(input.surfaceMask), vec3(0)),
  };
}
