import {
  If,
  abs,
  atan,
  clamp,
  dot,
  float,
  floor,
  log2,
  max,
  min,
  mix,
  mod,
  normalize,
  pow,
  reflect,
  sqrt,
  step,
  textureLevel,
  vec2,
  vec3,
  type TslNode,
  type TslTextureNode,
} from '../../platform/three/tsl.js';
import {
  COOKIE_LOD_LEVELS,
  COOKIE_TILE_SIZE,
  COOKIE_TILES,
} from './cookieAtlas.js';
import {
  areaLightWindow,
  cookTorranceGGX,
  ltcAnalyticDiskLight,
  ltcFresnelWeights,
  ltcPolygonLight,
  physicalDistanceAttenuation,
} from './brdf.js';

const PI = Math.PI;
/** Legacy 12-edge polygon used as the signed A/B control for the analytic path. */
const DISK_SEGMENTS = 12;

/**
 * §1.7 extended-emitter shading kernel.
 *
 * Every entry point returns {diffuse, specular} in the SAME units as the
 * punctual `cookTorranceGGX` path and is called from inside the multi-light
 * `Fn()` scope (so `.toVar()` / `If()` branches are legal). All sampling uses
 * explicit `textureLevel(..., 0)`: on standard WebGPU `textureSample` inside
 * non-uniform control flow is undefined/forbidden.
 *
 * What is genuinely analytic vs. discretised (kept honest):
 *   - rect / quad : exact 4-edge LTC polygon integral (Heitz 2016).
 *   - disk/ellipse: DEFAULT is the fully analytic cubic-eigenvalue `ltc_disk`
 *                   (Heitz & Hill 2017): Gram eigen decomposition -> elliptical
 *                   cone characteristic cubic -> exact L1/L2 closed form ->
 *                   Hill horizon clip, for BOTH diffuse and specular lobes.
 *                   `lighting.analyticDiskLtc = false` selects the legacy
 *                   12-edge inscribed polygon as a signed A/B control.
 *   - tube        : closed-form cosine LINE integral (Heitz & Hill 2017) with a
 *                   finite-radius width factor. NO Karis MRP representative
 *                   point, so there is no reflection-ray flip crease.
 *   - sphere      : Karis sphere MRP + GGX roughness widening + diffuse wrap.
 *   - hemisphere  : sky/ground normal interpolation gated by AO.
 *   - projector   : perspective/ortho frustum UV + CPU Gaussian-pyramid cookie
 *                   LOD cells selected by roughness / physical aperture.
 */
export interface ShapeLightArgs {
  readonly P: TslNode;
  readonly N: TslNode;
  readonly V: TslNode;
  readonly albedo: TslNode;
  readonly roughness: TslNode;
  readonly metallic: TslNode;
  readonly t1: TslTextureNode;
  readonly t2: TslTextureNode;
  /** Pre-multiplied emitter radiance: colour * intensity * cone * IES * shadow. */
  readonly radiance: TslNode;
  readonly lightColor: TslNode;
  readonly attenuation: TslNode;
  readonly visibility: TslNode;
  readonly range: TslNode;
  readonly centre: TslNode;
  readonly axis: TslNode;
  readonly right: TslNode;
  readonly up: TslNode;
  readonly halfWidth: TslNode;
  readonly halfHeight: TslNode;
  readonly sourceRadius: TslNode;
  readonly cosOuter: TslNode;
  /** v3.xyz * intensity; hemisphere lights use it as the ground irradiance. */
  readonly groundColor: TslNode;
  readonly twoSided: TslNode;
  readonly flags: TslNode;
  readonly cookie: TslNode;
  readonly cookieTexture: unknown;
  /** session.envState.viewToWorldDir(N), for the hemisphere fill. */
  readonly worldNormal: TslNode;
  readonly ao: TslNode;
  /**
   * §1.7 M4: 1 = analytic cubic-eigenvalue ltc_disk, 0 = legacy 12-edge
   * polygon. Wired from lighting.analyticDiskLtc for the signed GPU A/B.
   */
  readonly analyticDisk: TslNode;
}

export interface ShapeLightResult {
  readonly diffuse: TslNode;
  readonly specular: TslNode;
}

const ZERO: ShapeLightResult = { diffuse: vec3(0), specular: vec3(0) };

/** `flags` bitfield extraction without integer ops (float storage buffer). */
function bit(flags: TslNode, value: number): TslNode {
  return mod(floor(flags.div(value)), 2);
}

/** Receivers on the emitting side only (single-sided area emitters). */
function frontFacing(P: TslNode, centre: TslNode, axis: TslNode): TslNode {
  return step(0, dot(normalize(axis), P.sub(centre)));
}

/** Closest-point distance on a rectangle, used by the dimensionless window. */
function rectClosestDistance(
  P: TslNode, centre: TslNode, right: TslNode, up: TslNode,
  halfWidth: TslNode, halfHeight: TslNode,
): TslNode {
  const r = normalize(right);
  const u = normalize(up);
  const d = P.sub(centre);
  const dx = clamp(dot(d, r), halfWidth.negate(), halfWidth);
  const dy = clamp(dot(d, u), halfHeight.negate(), halfHeight);
  const closest = centre.add(r.mul(dx)).add(u.mul(dy));
  return max(closest.sub(P).length(), float(0.001));
}

// ---------------------------------------------------------------------------
// Disk / Ellipse (typeCode 4)
// ---------------------------------------------------------------------------
export function ltcDiskLight(a: ShapeLightArgs): ShapeLightResult {
  const r = normalize(a.right);
  const u = normalize(a.up);
  const axis = normalize(a.axis);
  const axisU = r.mul(a.halfWidth);
  const axisW = u.mul(a.halfHeight);
  const front = frontFacing(a.P, a.centre, axis);
  const facing = max(front, float(1).sub(front).mul(a.twoSided));
  const closest = rectClosestDistance(
    a.P, a.centre, a.right, a.up, a.halfWidth, a.halfHeight,
  );

  // Only ONE of the two kernels executes per fragment. The legacy polygon is
  // retained as a signed A/B control (an inscribed 12-gon covers 3/pi of the
  // true disk, so the analytic path MUST be brighter by ~4.7%).
  const diffuse = vec3(0).toVar('diskDiffuse');
  const specular = vec3(0).toVar('diskSpecular');
  If(a.analyticDisk.greaterThan(0.5), () => {
    const lobes = ltcAnalyticDiskLight({
      N: a.N, V: a.V, P: a.P,
      centre: a.centre,
      axisU,
      axisW,
      lightNormal: axis,
      t1: a.t1, t2: a.t2,
      albedo: a.albedo, metallic: a.metallic,
      radiance: a.radiance,
      distance: closest,
      range: a.range,
      twoSided: a.twoSided,
    });
    diffuse.assign(lobes.diffuse);
    specular.assign(lobes.specular);
  }).Else(() => {
    const corners: TslNode[] = [];
    for (let i = 0; i < DISK_SEGMENTS; i += 1) {
      const theta = (2 * PI * i) / DISK_SEGMENTS;
      corners.push(
        a.centre
          .add(r.mul(a.halfWidth.mul(Math.cos(theta))))
          .add(u.mul(a.halfHeight.mul(Math.sin(theta)))),
      );
    }
    const lobes = ltcPolygonLight({
      N: a.N, V: a.V, P: a.P,
      corners,
      lightNormal: axis,
      t1: a.t1, t2: a.t2,
      albedo: a.albedo, metallic: a.metallic,
      radiance: a.radiance,
      distance: closest,
      range: a.range,
      twoSided: a.twoSided,
    });
    diffuse.assign(lobes.diffuse);
    specular.assign(lobes.specular);
  });
  return {
    diffuse: diffuse.mul(facing),
    specular: specular.mul(facing),
  };
}

// ---------------------------------------------------------------------------
// Tube / Capsule (typeCode 6) — closed-form cosine line integral
// ---------------------------------------------------------------------------
function ltcBasis(N: TslNode, V: TslNode, t1: TslTextureNode): {
  readonly basis: (p: TslNode) => TslNode;
  readonly fitted: (p: TslNode) => TslNode;
} {
  const T1 = normalize(V.sub(N.mul(dot(V, N))).add(vec3(1e-5, 0, 0)));
  const T2 = normalize(N.cross(T1).negate());
  const basis = (p: TslNode): TslNode => vec3(dot(p, T1), dot(p, T2), dot(p, N));
  const fitted = (p: TslNode): TslNode => {
    const l = basis(p);
    return vec3(
      t1.x.mul(l.x).add(t1.z.mul(l.z)),
      l.y,
      t1.y.mul(l.x).add(t1.w.mul(l.z)),
    );
  };
  return { basis, fitted };
}

/**
 * I_line from Heitz & Hill 2017, GPU Zen Ch. "Linear-Light Shading with LTC":
 *   F_po(d,l)  = l / (d(d²+l²)) + atan(l/d) / d²
 *   F_wt(d,l)  = l² / (d(d²+l²))
 *   I = (F_po(l2)-F_po(l1))*p_o.z + (F_wt(l2)-F_wt(l1))*w_t.z   (times 1/pi)
 * A negative result is below the horizon and clipped to zero.
 */
function lineIntegral(
  p1: TslNode,
  p2: TslNode,
): TslNode {
  const direction = p2.sub(p1);
  const wt = direction.div(max(direction.length(), float(1e-4)));
  const l1 = dot(p1, wt);
  const l2 = dot(p2, wt);
  const po = p1.sub(wt.mul(l1));
  const d = max(po.length(), float(1e-3));
  const denom = (l: TslNode): TslNode => d.mul(d.mul(d).add(l.mul(l)));
  const fpo = (l: TslNode): TslNode =>
    l.div(max(denom(l), float(1e-6))).add(atan(l, d).div(d.mul(d)));
  const fwt = (l: TslNode): TslNode =>
    l.mul(l).div(max(denom(l), float(1e-6)));
  const raw = fpo(l2).sub(fpo(l1)).mul(po.z)
    .add(fwt(l2).sub(fwt(l1)).mul(wt.z))
    .mul(float(1 / PI));
  return max(raw, float(0));
}

export function ltcTubeLight(a: ShapeLightArgs): ShapeLightResult {
  const axis = normalize(a.axis);
  const pA = a.centre.sub(axis.mul(a.halfWidth));
  const pB = a.centre.add(axis.mul(a.halfWidth));
  const { basis, fitted } = ltcBasis(a.N, a.V, a.t1);
  // Finite cylinder radius -> width Jacobian. Clamped to the full hemisphere
  // solid angle so a close-up tube can never over-bill energy.
  const width = a.sourceRadius.mul(2);
  const diffuseForm = min(float(1), lineIntegral(
    basis(pA.sub(a.P)), basis(pB.sub(a.P)),
  ).mul(width));
  const specularForm = min(float(1), lineIntegral(
    fitted(pA.sub(a.P)), fitted(pB.sub(a.P)),
  ).mul(width));
  // Closest point on the SEGMENT for the dimensionless truncation window.
  const t = clamp(
    dot(a.P.sub(a.centre), axis).div(max(a.halfWidth, float(0.01))),
    float(-1), float(1),
  );
  const closest = a.centre.add(axis.mul(a.halfWidth.mul(t)));
  const window = areaLightWindow(max(closest.sub(a.P).length(), float(0.001)), a.range);
  const weights = ltcFresnelWeights(a.t2, a.albedo, a.metallic);
  return {
    diffuse: a.radiance.mul(weights.diffuse).mul(diffuseForm).mul(window),
    specular: a.radiance.mul(weights.specular).mul(specularForm).mul(window),
  };
}

// ---------------------------------------------------------------------------
// Sphere (typeCode 5) — Karis MRP + 2D GGX roughness widening
// ---------------------------------------------------------------------------
export function sphereLight(a: ShapeLightArgs): ShapeLightResult {
  const toCentre = a.centre.sub(a.P);
  const d = max(toCentre.length(), float(1e-3));
  const L = toCentre.div(d);
  const R = reflect(a.V.negate(), a.N);
  const closestOnRay = R.mul(max(dot(toCentre, R), float(0)));
  const delta = toCentre.sub(closestOnRay);
  const deltaLength = max(delta.length(), float(1e-3));
  const Lmrp = normalize(toCentre.sub(
    delta.mul(clamp(a.sourceRadius.div(deltaLength), float(0), float(1))),
  ));
  const alpha = max(a.roughness.mul(a.roughness), float(0.002));
  const alphaPrime = clamp(
    alpha.add(a.sourceRadius.div(max(d.mul(2), float(1e-3)))), alpha, float(1),
  );
  const energy = pow(alpha.div(alphaPrime), 2);
  const radiusRatio = a.sourceRadius.div(max(d, float(1e-3)));
  // Smooth horizon crossing: a sphere straddling the tangent plane keeps a
  // spherical-cap contribution instead of the punctual hard NdotL cut.
  const wrap = clamp(
    dot(a.N, L).add(radiusRatio).div(float(1).add(radiusRatio)),
    float(0), float(1),
  );
  const brdf = cookTorranceGGX({
    N: a.N, V: a.V, L: Lmrp,
    albedo: a.albedo,
    roughness: sqrt(alphaPrime),
    metallic: a.metallic,
    radiance: a.radiance
      .mul(physicalDistanceAttenuation(max(d, a.sourceRadius), a.range))
      .mul(a.visibility),
  });
  const ndl = max(dot(a.N, Lmrp), float(1e-4));
  return {
    diffuse: brdf.diffuse.mul(clamp(wrap.div(ndl), float(0), float(2))),
    specular: brdf.specular.mul(energy),
  };
}

// ---------------------------------------------------------------------------
// Hemisphere fill (typeCode 7) — global, AO-modulated
// ---------------------------------------------------------------------------
export function hemisphereFill(a: ShapeLightArgs): ShapeLightResult {
  const t = clamp(a.worldNormal.y.mul(0.5).add(0.5), float(0), float(1));
  // v3.xyz carries the ground colour when kind === 'hemisphere'; `radiance`
  // already holds skyColour * intensity. AOFilteredDepth.a is the only
  // occlusion applied (research doc §1 table "hemisphere fill").
  const irradiance = mix(a.groundColor, a.radiance, t).mul(a.ao);
  // Pure diffuse ambient term: no specular lobe, no inverse-square falloff,
  // no shadow. It is a global light, exactly like the directional sun.
  return {
    diffuse: irradiance.mul(a.albedo).mul(float(1).sub(a.metallic)).div(PI),
    specular: vec3(0),
  };
}

// ---------------------------------------------------------------------------
// Projector / cookie (typeCode 8) + textured quad (rect + cookie)
// ---------------------------------------------------------------------------
function sampleCookieCell(
  tex: unknown,
  tile: TslNode,
  lod: TslNode,
  u: TslNode,
  v: TslNode,
): TslNode {
  // Explicit LOD cells: no hardware mip chain, so neighbouring patterns can
  // never bleed into each other. Guard-band grows with the blur footprint.
  const pad = float(1 / (COOKIE_TILE_SIZE * 2)).add(lod.div(COOKIE_TILE_SIZE));
  const cu = clamp(u, pad, float(1).sub(pad));
  const cv = clamp(v, pad, float(1).sub(pad));
  const atlasUV = vec2(
    tile.add(cu).div(COOKIE_TILES),
    lod.add(cv).div(COOKIE_LOD_LEVELS),
  );
  return textureLevel(tex, atlasUV, 0).rgb;
}

export interface CookieResult {
  readonly diffuse: TslNode;
  readonly specular: TslNode;
  readonly mask: TslNode;
}

/** Perspective frustum (spot/projector) or orthographic box projection. */
export function projectorCookie(a: ShapeLightArgs): CookieResult {
  const axis = normalize(a.axis);
  const r = normalize(a.right);
  const u = normalize(a.up);
  const d = a.P.sub(a.centre);
  const z = dot(d, axis);
  const front = step(float(0.001), z);
  const sinOuter = sqrt(max(float(1).sub(a.cosOuter.mul(a.cosOuter)), float(0)));
  const tanOuter = sinOuter.div(max(a.cosOuter, float(0.01)));
  const aspect = max(a.cookie.z, float(0.05));
  const perspU = dot(d, r).div(max(z.mul(tanOuter).mul(aspect).mul(2), float(1e-4))).add(0.5);
  const perspV = dot(d, u).div(max(z.mul(tanOuter).mul(2), float(1e-4))).add(0.5);
  const orthoU = dot(d, r).div(max(a.halfWidth.mul(2), float(1e-4))).add(0.5);
  const orthoV = dot(d, u).div(max(a.halfHeight.mul(2), float(1e-4))).add(0.5);
  const ortho = bit(a.flags, 8);
  const localU = mix(perspU, orthoU, ortho);
  const localV = mix(perspV, orthoV, ortho);

  // Signed box distance -> soft frustum border (penumbraSoftness in v7.w).
  const sd = max(abs(localU.sub(0.5)).sub(0.5), abs(localV.sub(0.5)).sub(0.5));
  const border = clamp(sd.negate().div(max(a.cookie.w, float(0.01))), float(0), float(1));
  const inside = step(localU, float(1)).mul(step(float(0), localU))
    .mul(step(localV, float(1))).mul(step(float(0), localV));
  const mask = front.mul(border).mul(inside);

  const maxLod = max(a.cookie.y, float(0));
  const lodDiffuse = floor(clamp(
    a.sourceRadius.div(max(z, float(0.1))).mul(maxLod), float(0), maxLod,
  ).add(0.5));
  const lodSpecular = floor(clamp(
    sqrt(max(a.roughness, float(0))).mul(maxLod), float(0), maxLod,
  ).add(0.5));
  const tile = clamp(a.cookie.x, float(0), float(COOKIE_TILES - 1));
  return {
    diffuse: sampleCookieCell(a.cookieTexture, tile, lodDiffuse, localU, localV),
    specular: sampleCookieCell(a.cookieTexture, tile, lodSpecular, localU, localV),
    mask,
  };
}

/**
 * Textured quad: Gram-Schmidt-free plane projection onto (right, up), with the
 * dimensionless `d_perp / sqrt(A)` Gaussian prefilter LOD from Heitz 2016 §5.
 */
export function quadCookie(a: ShapeLightArgs): CookieResult {
  const r = normalize(a.right);
  const u = normalize(a.up);
  const axis = normalize(a.axis);
  const d = a.P.sub(a.centre);
  const localU = dot(d, r).div(max(a.halfWidth.mul(2), float(1e-4))).add(0.5);
  const localV = dot(d, u).div(max(a.halfHeight.mul(2), float(1e-4))).add(0.5);
  const inside = step(localU, float(1)).mul(step(float(0), localU))
    .mul(step(localV, float(1))).mul(step(float(0), localV))
    .mul(frontFacing(a.P, a.centre, axis).add(a.twoSided.mul(float(1).sub(
      frontFacing(a.P, a.centre, axis),
    ))));
  const area = max(a.halfWidth.mul(a.halfHeight).mul(4), float(1e-4));
  const dTilde = abs(dot(d, axis)).div(sqrt(area));
  const maxLod = max(a.cookie.y, float(0));
  const lodDiffuse = floor(clamp(
    log2(max(dTilde.mul(COOKIE_TILE_SIZE / 4), float(0.01))), float(0), maxLod,
  ).add(0.5));
  const lodSpecular = floor(clamp(
    sqrt(max(a.roughness, float(0))).mul(maxLod), float(0), maxLod,
  ).add(0.5));
  const tile = clamp(a.cookie.x, float(0), float(COOKIE_TILES - 1));
  return {
    diffuse: sampleCookieCell(a.cookieTexture, tile, lodDiffuse, localU, localV),
    specular: sampleCookieCell(a.cookieTexture, tile, lodSpecular, localU, localV),
    mask: inside,
  };
}

/** Apply a cookie result to a punctual/area lobe pair. */
export function applyCookie(
  lobes: ShapeLightResult,
  cookie: CookieResult,
  hasCookie: TslNode,
): ShapeLightResult {
  const diffuse = lobes.diffuse.toVar('cookieDiffuse');
  const specular = lobes.specular.toVar('cookieSpecular');
  If(hasCookie.greaterThan(0.5), () => {
    diffuse.assign(diffuse.mul(mix(vec3(1), cookie.diffuse, cookie.mask)));
    specular.assign(specular.mul(mix(vec3(1), cookie.specular, cookie.mask)));
  });
  return { diffuse, specular };
}

export { ZERO };
