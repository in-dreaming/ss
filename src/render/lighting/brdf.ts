import {
  abs,
  atan,
  clamp,
  cos,
  cross,
  dot,
  float,
  fract,
  int,
  max,
  min,
  mix,
  normalize,
  pow,
  select,
  sqrt,
  step,
  textureLevel,
  vec2,
  vec3,
  type TslNode,
  type TslTextureNode,
} from '../../platform/three/tsl.js';
import {
  IES_ATLAS_LAYERS,
  IES_ATLAS_WIDTH,
  LTC_LUT_SIZE,
} from './lightLuts.js';

const PI = Math.PI;

export interface BrdfSurface {
  readonly N: TslNode;
  readonly V: TslNode;
  readonly L: TslNode;
  readonly albedo: TslNode;
  readonly roughness: TslNode;
  readonly metallic: TslNode;
  /** Incoming radiance (light colour * intensity * attenuation). */
  readonly radiance: TslNode;
}

export interface BrdfResult {
  readonly diffuse: TslNode;
  readonly specular: TslNode;
}

/**
 * Full isotropic Cook-Torrance microfacet BRDF (todo §1.3).
 *
 *  D  = GGX / Trowbridge-Reitz
 *  G  = Smith with Schlick-GGX (k = (roughness+1)^2 / 8, direct lighting)
 *  F  = Schlick, F0 = mix(0.04, albedo, metallic)
 *  kD = (1-F)(1-metallic)   <-- strictly complementary to the specular lobe
 *
 * Both lobes are multiplied by NdotL * radiance and the diffuse lobe keeps the
 * 1/PI energy normalisation of the legacy Lambert path.
 */
export function cookTorranceGGX(s: BrdfSurface): BrdfResult {
  const N = s.N;
  const V = s.V;
  const L = s.L;
  const H = normalize(V.add(L));
  const NdotL = max(dot(N, L), float(0));
  const NdotV = max(dot(N, V), float(0.0001));
  const NdotH = max(dot(N, H), float(0));
  const VdotH = max(dot(V, H), float(0));

  const rough = clamp(s.roughness, float(0.045), float(1));
  const alpha = max(rough.mul(rough), float(0.002));
  const alpha2 = alpha.mul(alpha);
  const denomD = NdotH.mul(NdotH).mul(alpha2.sub(1)).add(1);
  const D = alpha2.div(max(denomD.mul(denomD).mul(PI), float(1e-7)));

  const k = pow(rough.add(1), 2).div(8);
  const gv = NdotV.div(NdotV.mul(k.oneMinus()).add(k));
  const gl = NdotL.div(max(NdotL.mul(k.oneMinus()).add(k), float(1e-5)));
  const G = gv.mul(gl);

  const F0 = mix(vec3(0.04), s.albedo, s.metallic);
  const fresnel = pow(float(1).sub(VdotH), 5);
  const F = F0.add(vec3(1).sub(F0).mul(fresnel));

  const specularBRDF = D.mul(G).mul(F).div(max(float(4).mul(NdotV).mul(NdotL), float(1e-5)));
  const diffuseBRDF = vec3(1).sub(F).mul(float(1).sub(s.metallic)).mul(s.albedo).div(PI);
  const incident = s.radiance.mul(NdotL);
  return {
    diffuse: diffuseBRDF.mul(incident),
    specular: specularBRDF.mul(incident),
  };
}

/** Smooth squared-distance truncation: (1 - (d/R)^4)^2, exactly zero at R. */
export function physicalDistanceAttenuation(distance: TslNode, range: TslNode): TslNode {
  const dOverR = distance.div(max(range, float(0.01)));
  const t = clamp(float(1).sub(pow(dOverR, 4)), float(0), float(1));
  return t.mul(t).div(max(distance.mul(distance), float(0.01)));
}

/**
 * Dimensionless smooth truncation window for AREA lights (§1.6 / §1.7):
 * unlike the punctual 1/d^2 term this carries NO inverse-square falloff and
 * NO NdotL, because the LTC polygon form factor already contains both.
 */
export function areaLightWindow(distance: TslNode, range: TslNode): TslNode {
  const t = clamp(float(1).sub(pow(distance.div(max(range, float(0.01))), 4)), float(0), float(1));
  return t.mul(t);
}

/** Spot inner/outer cone smoothstep on cos(angle), monotone and clamped. */
export function spotConeAttenuation(
  cosAngle: TslNode,
  cosOuter: TslNode,
  cosInner: TslNode,
): TslNode {
  const t = clamp(
    cosAngle.sub(cosOuter).div(max(cosInner.sub(cosOuter), float(1e-4))),
    float(0),
    float(1),
  );
  return t.mul(t);
}

/**
 * M1 §1.6: sample the fitted Heitz et al. 2016 LTC matrices ONCE per pixel,
 * outside the multi-light loop. `ltc_1` carries the inverse-lobe matrix
 * (a, b, c, d); `ltc_2` carries the Stephen Hill Fresnel approximation terms.
 * The LUT is parameterised by (sqrt(alpha), sqrt(1 - NdotV)).
 */
export function sampleLtcLobes(
  ltcMat: unknown,
  ltcAmp: unknown,
  N: TslNode,
  V: TslNode,
  roughness: TslNode,
): { readonly t1: TslTextureNode; readonly t2: TslTextureNode } {
  const scale = (LTC_LUT_SIZE - 1) / LTC_LUT_SIZE;
  const bias = 0.5 / LTC_LUT_SIZE;
  const ndotv = clamp(dot(N, V), float(0), float(1));
  const lutUV = vec2(
    clamp(roughness, 0, 1).mul(scale).add(bias),
    sqrt(max(float(1).sub(ndotv), float(0))).mul(scale).add(bias),
  );
  // Level 0 is mandatory here: `texture()` lowers to `textureSample`, which
  // requires uniform control flow in WGSL. These LUTs have no mip chain and
  // this fetch happens outside the multi-light loop, but using the explicit
  // level keeps the whole lighting graph valid on standard (non-unsafe)
  // WebGPU implementations.
  return {
    t1: textureLevel(ltcMat, lutUV, 0),
    t2: textureLevel(ltcAmp, lutUV, 0),
  };
}

/** Rational polynomial edge integral (three r187 LTC.js, no acos). */
export function edgeVectorFormFactor(v1: TslNode, v2: TslNode): TslNode {
  const x = dot(v1, v2);
  const y = abs(x);
  const a = y.mul(0.0145206).add(0.4965155).mul(y).add(0.8543985);
  const b = y.add(4.1616724).mul(y).add(3.4175940);
  const v = a.div(b);
  const neg = float(1)
    .div(sqrt(max(float(1).sub(x.mul(x)), float(1e-7))))
    .mul(0.5)
    .sub(v);
  const thetaOverSinTheta = select(x.greaterThan(0), v, neg);
  return cross(v1, v2).mul(thetaOverSinTheta);
}

/**
 * Vector edge integral over the projected polygon (Hill / Heitz LTC).
 * §1.7: N vertices (4 for a rect, 12 for a discretised LTC ellipse) share the
 * SAME fitted ltc_1/ltc_2 fetch and the same branch-free rational edge integral.
 */
function polygonFormFactor(
  corners: readonly TslNode[],
  transform: (p: TslNode) => TslNode,
): TslNode {
  const c = corners.map((p) => normalize(transform(p)));
  let f = vec3(0);
  for (let i = 0; i < c.length; i += 1) {
    f = f.add(edgeVectorFormFactor(c[i]!, c[(i + 1) % c.length]!));
  }
  return f;
}

/**
 * Clipped-sphere form factor (Hill, "Real-Time Area Lighting" p.102).
 * `f.z` is signed: reversing the polygon winding negates the whole vector,
 * so a two-sided emitter MUST negate `f` on its back face rather than take
 * `abs(f)` (which would double-count the projected area).
 */
function clippedSphereFormFactor(f: TslNode): TslNode {
  const l = f.length();
  return max(l.mul(l).add(f.z).div(l.add(1)), float(0));
}

export interface LtcRectArgs {
  readonly N: TslNode;
  readonly V: TslNode;
  readonly P: TslNode;
  /**
   * Wound so cross(c1-c0, c3-c0) points along the light's emission axis.
   * NOTE: this is the REVERSE of three's RectAreaLightNode order, because our
   * tangent frame satisfies right x up = +axis (three: right x up = -forward).
   */
  readonly corners: readonly [TslNode, TslNode, TslNode, TslNode];
  readonly t1: TslTextureNode;
  readonly t2: TslTextureNode;
  readonly albedo: TslNode;
  readonly metallic: TslNode;
  /** Light colour * intensity (NO 1/d^2, NO NdotL —— the form factor has both). */
  readonly radiance: TslNode;
  readonly distance: TslNode;
  readonly range: TslNode;
  readonly twoSided: TslNode;
}

export interface LtcPolygonArgs extends Omit<LtcRectArgs, 'corners'> {
  /** CCW (viewed from the emission side) polygon, any vertex count >= 3. */
  readonly corners: readonly TslNode[];
  /** Emission-side normal; a single-sided emitter rejects receivers behind it. */
  readonly lightNormal: TslNode;
}

/**
 * Generic fitted-LTC polygon: evaluates BOTH the diffuse (identity transform)
 * and specular (fitted inverse matrix) lobes with ONE shared ltc_1/ltc_2 fetch
 * per pixel. §1.7 uses N=12 for a disk/ellipse and N=4 for a rect/quad.
 *
 * Fixes the two prototype bugs called out in
 * docs/features/light.补充_场景光源类型方案调研.md §二:
 *   - specular is a real LTC lobe, not a pin-point punctual GGX highlight;
 *   - radiance is never multiplied by 1/d^2 and NdotL twice.
 */
export function ltcPolygonLight(args: LtcPolygonArgs): { diffuse: TslNode; specular: TslNode } {
  const { N, V, P, t1, t2 } = args;
  const T1 = normalize(V.sub(N.mul(dot(V, N))).add(vec3(1e-5, 0, 0)));
  const T2 = cross(N, T1).negate();

  const basis = (p: TslNode): TslNode => vec3(
    dot(p, T1),
    dot(p, T2),
    dot(p, N),
  );
  const fitted = (p: TslNode): TslNode => {
    const local = basis(p);
    return vec3(
      t1.x.mul(local.x).add(t1.z.mul(local.z)),
      local.y,
      t1.y.mul(local.x).add(t1.w.mul(local.z)),
    );
  };

  const fSpec = polygonFormFactor(args.corners, (p) => fitted(p.sub(P)));
  const fDiff = polygonFormFactor(args.corners, (p) => basis(p.sub(P)));

  // A single-sided emitter bails on the back face. A two-sided emitter must
  // instead NEGATE the whole vector form factor (equivalent to reversing the
  // polygon winding): on the back face f.z < 0 and (l² + f.z)/(l+1) clamps to
  // zero, so simply skipping the sign flip silently kills the lobe.
  const front = step(0, dot(args.lightNormal, P.sub(args.corners[0]!)));
  const flip = float(1).sub(front).mul(args.twoSided);
  const winding = float(1).sub(flip.mul(2));
  const facing = max(front, flip);
  const specularForm = clippedSphereFormFactor(fSpec.mul(winding));
  const diffuseForm = clippedSphereFormFactor(fDiff.mul(winding));
  const window = areaLightWindow(args.distance, args.range);

  const F0 = mix(vec3(0.04), args.albedo, args.metallic);
  const fresnel = F0.mul(t2.x).add(vec3(1).sub(F0).mul(t2.y));
  const kD = vec3(1).sub(fresnel).mul(float(1).sub(args.metallic)).mul(args.albedo);
  const scale = window.mul(facing);
  return {
    diffuse: args.radiance.mul(kD).mul(diffuseForm).mul(scale),
    specular: args.radiance.mul(fresnel).mul(specularForm).mul(scale),
  };
}

/** Rect/quad convenience wrapper: the winding satisfies right x up = +axis. */
export function ltcRectLight(args: LtcRectArgs): { diffuse: TslNode; specular: TslNode } {
  // OUR tangent frame satisfies right x up = +axis (three uses the opposite).
  // See docs/features/light.补充_场景光源类型方案调研.md §3.1.
  const v1 = args.corners[1].sub(args.corners[0]);
  const v2 = args.corners[3].sub(args.corners[0]);
  return ltcPolygonLight({
    ...args,
    corners: args.corners as unknown as readonly TslNode[],
    lightNormal: cross(v1, v2),
  });
}

/** Stephen Hill LTC Fresnel weights (shared by rect / disk / tube lobes). */
export function ltcFresnelWeights(
  t2: TslTextureNode,
  albedo: TslNode,
  metallic: TslNode,
): { readonly specular: TslNode; readonly diffuse: TslNode } {
  const F0 = mix(vec3(0.04), albedo, metallic);
  const specular = F0.mul(t2.x).add(vec3(1).sub(F0).mul(t2.y));
  return {
    specular,
    diffuse: vec3(1).sub(specular).mul(float(1).sub(metallic)).mul(albedo),
  };
}

// ---------------------------------------------------------------------------
// §1.7 M4: ANALYTIC ltc_disk (Heitz & Hill 2017), TSL mirror of ltcDiskMath.ts
// ---------------------------------------------------------------------------

/** Signed division that can never produce NaN at an almost-zero denominator. */
function safeDivTsl(numerator: TslNode, denominator: TslNode): TslNode {
  const s = select(denominator.greaterThanEqual(0), float(1), float(-1));
  return numerator.div(s.mul(max(abs(denominator), float(1e-7))));
}

interface CubicRoots {
  /** Positive eigenvalue (large). */
  readonly e1: TslNode;
  /** The SINGLE negative eigenvalue (always the smallest root). */
  readonly e2: TslNode;
  /** Positive eigenvalue (small). */
  readonly e3: TslNode;
}

/**
 * Blinn's "How to solve a cubic equation, revisited" rooter, ported from
 * `selfshadow/ltc_code/webgl/shaders/ltc/ltc_disk.fs`. Coefficients are
 * ASCENDING powers: c3*x^3 + c2*x^2 + c1*x + c0 = 0. The reference solver
 * returns the smallest root in slot y; we make that explicit with `select`.
 *
 * Entirely branch-free: no WGSL non-uniform control flow, no `textureSample`.
 */
function solveCubicTsl(
  c0: TslNode,
  c1: TslNode,
  c2: TslNode,
  c3: TslNode,
): CubicRoots {
  const inv = safeDivTsl(float(1), c3);
  const D = c0.mul(inv);
  const C = c1.mul(inv).div(3);
  const B = c2.mul(inv).div(3);

  const dx = C.sub(B.mul(B));
  const dy = D.sub(C.mul(B));
  const dz = B.mul(D).sub(C.mul(C));
  const discriminant = max(dx.mul(dz).mul(4).sub(dy.mul(dy)), float(0));
  const sqrtDisc = sqrt(discriminant);

  // Algorithm A: largest root. atan(y, x) == atan2(y, x).
  const thetaA = atan(sqrtDisc, B.mul(dx).mul(2).sub(dy)).div(3);
  const qa = sqrt(max(dx.negate(), float(1e-12))).mul(2);
  const x1a = qa.mul(cos(thetaA));
  const x3a = qa.mul(cos(thetaA.add((2 * PI) / 3)));
  const xlcX = select(x1a.add(x3a).greaterThan(B.mul(2)), x1a, x3a).sub(B);

  // Algorithm D: smallest root.
  const Dd = C.mul(dz).mul(2).sub(D.mul(dy));
  const thetaD = atan(D.mul(sqrtDisc), Dd.negate()).div(3);
  const qd = sqrt(max(dz.negate(), float(1e-12))).mul(2);
  const x1d = qd.mul(cos(thetaD));
  const x3d = qd.mul(cos(thetaD.add((2 * PI) / 3)));
  const xscY = select(x1d.add(x3d).lessThan(C.mul(2)), x1d, x3d).add(C);
  const xscX = D.negate();

  const E = xscY;                                  // xlc.y === 1
  const F = xlcX.mul(xscY).negate().sub(xscX);
  const G = xlcX.mul(xscX);
  const xmcX = C.mul(F).sub(B.mul(G));
  const xmcY = B.mul(F).negate().add(C.mul(E));

  const r1 = safeDivTsl(xscX, xscY);
  const r2 = safeDivTsl(xmcX, xmcY);
  const r3 = xlcX;                                // xlc.y === 1
  const r1Min = r1.lessThan(r2).and(r1.lessThan(r3));
  const r3Min = r3.lessThan(r1).and(r3.lessThan(r2));
  return {
    e1: select(r1Min, r2, r1),
    e2: select(r1Min, r1, select(r3Min, r3, r2)),
    e3: select(r3Min, r2, r3),
  };
}

interface DiskForm {
  /** Unclipped elliptical-cone cosine form factor. */
  readonly form: TslNode;
  /** Hill horizon-clipped form factor (what reaches the surface). */
  readonly clipped: TslNode;
  /** 1 for a valid cone, 0 for a collapsed axis / in-plane receiver. */
  readonly valid: TslNode;
}

/**
 * Analytic cosine form factor of a disk/ellipse in LTC cosine space.
 *
 * `centre`, `axisU` and `axisW` are the disk centre (relative to P) and its
 * two conjugate half-axes AFTER the cosine-space rotation and, for the
 * specular lobe, the fitted inverse-LTC matrix. The 2x2 Gram eigen
 * decomposition orthogonalises sheared axes; then the elliptical cone quadric
 * coefficients and its three eigenvalues give the exact unclipped form factor
 *
 *   F = L1*L2 / sqrt((1+L1^2)(1+L2^2)),  L1=sqrt(-e2/e3), L2=sqrt(-e2/e1).
 *
 * CPU twin + Monte Carlo oracles: src/render/lighting/ltcDiskMath.test.ts.
 */
function analyticDiskFormTsl(
  centre: TslNode,
  axisU: TslNode,
  axisW: TslNode,
): DiskForm {
  const d11 = dot(axisU, axisU);
  const d22 = dot(axisW, axisW);
  const d12 = dot(axisU, axisW);
  const sheared = abs(d12)
    .div(sqrt(max(d11.mul(d22), float(1e-12))))
    .greaterThan(float(1e-4));

  // --- 2x2 Gram eigen decomposition of the conjugate half-axes ----------
  const tr = d11.add(d22);
  const det = sqrt(max(d11.mul(d22).sub(d12.mul(d12)), float(0)));
  const u = sqrt(max(tr.sub(det.mul(2)), float(0))).mul(0.5);
  const v = sqrt(max(tr.add(det.mul(2)), float(1e-12))).mul(0.5);
  const eMax = u.add(v).mul(u.add(v));
  const eMin = u.sub(v).mul(u.sub(v));
  const lin = (a: TslNode, ka: TslNode, b: TslNode, kb: TslNode): TslNode =>
    a.mul(ka).add(b.mul(kb));
  const d11Big = d11.greaterThan(d22);
  const shearV1 = select(
    d11Big,
    lin(axisU, d12, axisW, eMax.sub(d11)),
    lin(axisW, d12, axisU, eMax.sub(d22)),
  );
  const shearV2 = select(
    d11Big,
    lin(axisU, d12, axisW, eMin.sub(d11)),
    lin(axisW, d12, axisU, eMin.sub(d22)),
  );
  const aShear = safeDivTsl(float(1), max(eMax, float(1e-12)));
  const bShear = safeDivTsl(float(1), max(eMin, float(1e-12)));
  const aOrtho = safeDivTsl(float(1), max(d11, float(1e-12)));
  const bOrtho = safeDivTsl(float(1), max(d22, float(1e-12)));
  const a = select(sheared, aShear, aOrtho);
  const b = select(sheared, bShear, bOrtho);
  const V1 = select(
    sheared,
    normalize(shearV1.add(vec3(1e-9, 0, 0))),
    axisU.mul(sqrt(aOrtho)),
  );
  const V2 = select(
    sheared,
    normalize(shearV2.add(vec3(1e-9, 0, 0))),
    axisW.mul(sqrt(bOrtho)),
  );

  // --- elliptical cone quadric ------------------------------------------
  const V3raw = cross(V1, V2);
  const V3 = select(dot(centre, V3raw).lessThan(0), V3raw.negate(), V3raw);
  const L = max(dot(centre, V3), float(1e-5));
  const x0 = dot(V1, centre).div(L);
  const y0 = dot(V2, centre).div(L);
  const aa = a.mul(L).mul(L);
  const bb = b.mul(L).mul(L);
  const c0 = aa.mul(bb);
  const c1 = aa.mul(bb)
    .mul(float(1).add(x0.mul(x0)).add(y0.mul(y0)))
    .sub(aa).sub(bb);
  const c2 = float(1)
    .sub(aa.mul(float(1).add(x0.mul(x0))))
    .sub(bb.mul(float(1).add(y0.mul(y0))));
  const roots = solveCubicTsl(c0, c1, c2, float(1));

  const negE2 = roots.e2.negate();
  const L1 = sqrt(max(safeDivTsl(negE2, roots.e3), float(0)));
  const L2 = sqrt(max(safeDivTsl(negE2, roots.e1), float(0)));
  const denom = sqrt(max(
    float(1).add(L1.mul(L1)).mul(float(1).add(L2.mul(L2))),
    float(1e-12),
  ));
  const form = safeDivTsl(L1.mul(L2), denom);

  // Main-energy direction: rotate the cone's average direction back from the
  // (V1,V2,V3) frame into cosine space, then apply Hill's horizon clip.
  const avgX = safeDivTsl(aa.mul(x0), aa.sub(roots.e2));
  const avgY = safeDivTsl(bb.mul(y0), bb.sub(roots.e2));
  const avgDir = normalize(
    V1.mul(avgX).add(V2.mul(avgY)).add(V3).add(vec3(1e-9, 0, 0)),
  );
  const clipped = max(
    form.mul(form).add(form.mul(avgDir.z)).div(form.add(1)),
    float(0),
  );
  const valid = step(float(1e-5), L)
    .mul(step(float(1e-12), min(d11, d22)))
    .mul(step(float(0), clipped));
  return {
    form: form.mul(valid),
    clipped: min(clipped.mul(valid), float(1)),
    valid,
  };
}

export interface LtcAnalyticDiskArgs {
  readonly N: TslNode;
  readonly V: TslNode;
  readonly P: TslNode;
  /** Disk centre in the same (view/world) space as P. */
  readonly centre: TslNode;
  /** First half-axis vector: right * halfWidth. */
  readonly axisU: TslNode;
  /** Second half-axis vector: up * halfHeight. */
  readonly axisW: TslNode;
  /** Emission-side normal (single-sided rejection / two-sided gate). */
  readonly lightNormal: TslNode;
  readonly t1: TslTextureNode;
  readonly t2: TslTextureNode;
  readonly albedo: TslNode;
  readonly metallic: TslNode;
  /** colour * intensity * cone * IES * shadow — NO 1/d^2, NO NdotL. */
  readonly radiance: TslNode;
  readonly distance: TslNode;
  readonly range: TslNode;
  readonly twoSided: TslNode;
}

/**
 * Fully analytic LTC disk/ellipse: no polygon discretisation, no extra LUT.
 * Diffuse uses the identity transform, specular the fitted inverse-LTC matrix,
 * both sharing the ONE ltc_1/ltc_2 fetch made outside the multi-light loop.
 */
export function ltcAnalyticDiskLight(
  args: LtcAnalyticDiskArgs,
): { readonly diffuse: TslNode; readonly specular: TslNode } {
  const { N, V, P, t1, t2 } = args;
  const T1 = normalize(V.sub(N.mul(dot(V, N))).add(vec3(1e-5, 0, 0)));
  const T2 = cross(N, T1).negate();
  const basis = (p: TslNode): TslNode => vec3(dot(p, T1), dot(p, T2), dot(p, N));
  const fitted = (p: TslNode): TslNode => {
    const l = basis(p);
    return vec3(
      t1.x.mul(l.x).add(t1.z.mul(l.z)),
      l.y,
      t1.y.mul(l.x).add(t1.w.mul(l.z)),
    );
  };
  const d = args.centre.sub(P);
  const specularForm = analyticDiskFormTsl(fitted(d), fitted(args.axisU), fitted(args.axisW));
  const diffuseForm = analyticDiskFormTsl(basis(d), basis(args.axisU), basis(args.axisW));

  const front = step(0, dot(args.lightNormal, P.sub(args.centre)));
  const facing = max(front, float(1).sub(front).mul(args.twoSided));
  const scale = areaLightWindow(args.distance, args.range).mul(facing);
  const weights = ltcFresnelWeights(t2, args.albedo, args.metallic);
  return {
    diffuse: args.radiance.mul(weights.diffuse).mul(diffuseForm.clipped).mul(scale),
    specular: args.radiance.mul(weights.specular).mul(specularForm.clipped).mul(scale),
  };
}

/**
 * M1 §1.6: 2D (polar, azimuth) IES lookup from a REAL 256x128x8 RGBA16F
 * `texture_2d_array` (one layer per LM-63 / analytic profile). Polar is
 * clamped by wrapS, azimuth repeats by wrapT, and the hardware layer index
 * isolates profiles — no stacked-atlas seam and no cross-profile bleeding.
 * Texels are half floats, so `iesScale` carries the photometric multiplier
 * without the old 8-bit `gain/2` dynamic-range ceiling.
 */
export function iesAttenuation(args: {
  readonly iesTexture: unknown;
  readonly profileId: TslNode;
  readonly polar: TslNode;
  readonly azimuth: TslNode;
  readonly enabled: TslNode;
  readonly iesScale: TslNode;
}): TslNode {
  const valid = clamp(args.profileId.add(1), 0, 1);
  const polar = clamp(args.polar.div(PI), 0, 0.9999);
  const azimuth = fract(args.azimuth.div(2 * PI));
  const u = polar.mul((IES_ATLAS_WIDTH - 1) / IES_ATLAS_WIDTH).add(0.5 / IES_ATLAS_WIDTH);
  // §1.6: a REAL texture_2d_array. wrapS clamps polar, wrapT repeats azimuth,
  // and the hardware layer index isolates profiles — the old stacked-atlas
  // manual seam clamp and cross-profile bleed simply cannot happen any more.
  const layer = int(clamp(args.profileId, 0, IES_ATLAS_LAYERS - 1));
  const sample = textureLevel(args.iesTexture, vec2(u, azimuth), 0).depth(layer).r;
  return mix(float(1), sample.mul(args.iesScale), valid.mul(args.enabled));
}
