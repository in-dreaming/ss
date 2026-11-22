/**
 * §6.5 Extended PBR Multi-Lobe BRDF & Hair Dual-Lobe Shading (M4).
 *
 * Implements physically-based glTF 2.0 material extensions plus dual-lobe hair:
 *  - KHR_materials_clearcoat   : second isotropic GGX lobe (F0=0.04) with
 *                                energy-conserving base attenuation (1 - cc * F_cc).
 *  - KHR_materials_sheen       : Estevez & Kulla 2017 Charlie NDF + Ashikhmin
 *                                visibility + albedo-scaling energy conservation.
 *  - KHR_materials_anisotropy  : Heitz/Burley rotated-tangent anisotropic GGX
 *                                NDF + height-correlated Smith visibility.
 *  - KHR_materials_iridescence : Belcour & Barla 2017 thin-film Airy interference
 *                                spectral RGB Fresnel shift (IOR + thickness nm).
 *  - Hair Cards Dual-Lobe      : Kajiya-Kay / Marschner primary (R, root-shifted)
 *                                + secondary (TRT, tip-shifted melanin-tinted)
 *                                specular bands + wrapped strand diffuse.
 *
 * Both TSL GPU evaluators and exact CPU reference oracles live here.
 */
import {
  abs,
  clamp,
  cos,
  cross,
  dot,
  exp,
  float,
  max,
  mix,
  normalize,
  pow,
  select,
  sin,
  sqrt,
  vec3,
  type TslNode,
} from '../../platform/three/tsl.js';
import type { BrdfResult } from '../lighting/brdf.js';
import type { MaterialRecordTsl } from './materialRecords.js';

const PI = Math.PI;

/** Build a stable orthonormal tangent frame `(T, B)` around unit normal `N`, rotated by `angle`. */
function buildRotatedTangentFrameTsl(
  N: TslNode,
  angle: TslNode,
): { readonly T: TslNode; readonly B: TslNode } {
  // Choose a reference axis never parallel to N (avoiding pole singularity).
  const up = select(abs(N.y).lessThan(0.95), vec3(0, 1, 0), vec3(1, 0, 0));
  const t0 = normalize(cross(up, N));
  const b0 = cross(N, t0);
  const c = cos(angle);
  const s = sin(angle);
  const T = normalize(t0.mul(c).add(b0.mul(s)));
  const B = cross(N, T);
  return { T, B };
}

/**
 * Belcour & Barla 2017 thin-film spectral Airy interference approximation
 * (KHR_materials_iridescence reference formulation).
 * Returns thin-film Fresnel RGB reflectance for given `cosTheta1 = VdotH`.
 */
export function evalIridescenceFresnelTsl(
  cosTheta1: TslNode,
  iorFilm: TslNode,
  thicknessNm: TslNode,
  baseF0: TslNode,
): TslNode {
  // Snell's law inside thin film (outside IOR = 1.0)
  const sin2Theta2 = float(1).sub(cosTheta1.mul(cosTheta1)).div(max(iorFilm.mul(iorFilm), float(1.01)));
  const cosTheta2 = sqrt(max(float(1).sub(sin2Theta2), float(0.001)));

  // Optical path difference in nanometres
  const opd = float(2).mul(iorFilm).mul(thicknessNm).mul(cosTheta2);

  // Air-to-film Fresnel R12 (scalar dielectric)
  const r0Film = pow(iorFilm.sub(1).div(iorFilm.add(1)), 2);
  const R12 = r0Film.add(float(1).sub(r0Film).mul(pow(float(1).sub(cosTheta1), 5)));
  const T121 = float(1).sub(R12);

  // Film-to-base Fresnel R23 (RGB)
  const R23 = baseF0.add(vec3(1).sub(baseF0).mul(pow(float(1).sub(cosTheta2), 5)));

  // Airy interference phase for R(650nm), G(510nm), B(475nm) wavelengths
  const phaseShift = float(PI); // half-wave shift at air->denser-film interface
  const phaseR = opd.mul((2 * PI) / 650).add(phaseShift);
  const phaseG = opd.mul((2 * PI) / 510).add(phaseShift);
  const phaseB = opd.mul((2 * PI) / 475).add(phaseShift);
  const cosPhase = vec3(cos(phaseR), cos(phaseG), cos(phaseB));

  // First-order + coherent multiple-bounce Airy envelope
  const sqrtR12R23 = sqrt(max(R23.mul(R12), vec3(1e-6)));
  const num = vec3(R12).add(R23.mul(T121.mul(T121))).add(sqrtR12R23.mul(T121).mul(2).mul(cosPhase));
  const den = vec3(1).add(R23.mul(R12)).sub(sqrtR12R23.mul(2).mul(cosPhase));
  // Gentle coherence damping for very thick films (> 800nm)
  const coherence = exp(max(thicknessNm.sub(800), float(0)).mul(-0.0015));
  const thinFilm = clamp(num.div(max(den, vec3(0.05))), vec3(0), vec3(1));
  return mix(R23, thinFilm, coherence);
}

/**
 * Evaluate extended multi-lobe PBR direct lighting (Anisotropy + Iridescence +
 * Sheen + Clearcoat) with strict energy conservation.
 */
export function evaluateExtendedPbrTsl(args: {
  readonly N: TslNode;
  readonly V: TslNode;
  readonly L: TslNode;
  readonly albedo: TslNode;
  readonly roughness: TslNode;
  readonly metallic: TslNode;
  readonly radiance: TslNode;
  readonly rec: MaterialRecordTsl;
}): BrdfResult {
  const { N, V, L, albedo, metallic, radiance, rec } = args;
  const H = normalize(V.add(L));
  const NdotL = max(dot(N, L), float(0));
  const NdotV = max(dot(N, V), float(0.0001));
  const NdotH = max(dot(N, H), float(0));
  const VdotH = max(dot(V, H), float(0));
  const incident = radiance.mul(NdotL);

  const clearcoat = clamp(rec.m0.x, float(0), float(1));
  const ccRough = clamp(rec.m0.y, float(0.03), float(1));
  const sheen = clamp(rec.m0.z, float(0), float(1));
  const sheenRough = clamp(rec.m0.w, float(0.05), float(1));
  const sheenColor = clamp(rec.m1.xyz, vec3(0), vec3(1));
  const anisotropy = clamp(rec.m1.w, float(-1), float(1));
  const anisoRot = rec.m2.x;
  const iridescence = clamp(rec.m2.y, float(0), float(1));
  const iridIOR = max(rec.m2.z, float(1.05));
  const iridThick = max(rec.m2.w, float(50));

  const rough = clamp(args.roughness, float(0.045), float(1));
  const alpha = max(rough.mul(rough), float(0.002));

  // --- Base Fresnel (with optional KHR_materials_iridescence) -------------
  const F0 = mix(vec3(0.04), albedo, metallic);
  const schlickF = F0.add(vec3(1).sub(F0).mul(pow(float(1).sub(VdotH), 5)));
  const iridF = evalIridescenceFresnelTsl(VdotH, iridIOR, iridThick, F0);
  const F = mix(schlickF, iridF, iridescence);

  // --- Base Specular NDF + Visibility (isotropic or glTF 2.0 KHR_materials_anisotropy)
  // Official glTF 2.0 mapping: widen roughness along the brushed axis via
  // `mix(alpha, 1.0, strength^2)` rather than collapsing the cross axis to 0,
  // avoiding 1-pixel specular aliasing and dark body dropouts.
  const { T, B } = buildRotatedTangentFrameTsl(N, anisoRot);
  const anisoAbs = abs(anisotropy);
  const anisoWide = mix(alpha, float(1.0), anisoAbs.mul(anisoAbs));
  const isPosAniso = anisotropy.greaterThanEqual(0);
  const alphaT = max(select(isPosAniso, anisoWide, alpha), float(0.004));
  const alphaB = max(select(isPosAniso, alpha, anisoWide), float(0.004));
  const TdotH = dot(T, H);
  const BdotH = dot(B, H);
  const denomAniso = TdotH.mul(TdotH).div(alphaT.mul(alphaT))
    .add(BdotH.mul(BdotH).div(alphaB.mul(alphaB)))
    .add(NdotH.mul(NdotH));
  const Dbase = float(1).div(max(float(PI).mul(alphaT).mul(alphaB).mul(denomAniso).mul(denomAniso), float(1e-7)));

  const TdotV = dot(T, V);
  const BdotV = dot(B, V);
  const TdotL = dot(T, L);
  const BdotL = dot(B, L);
  const lambdaV = NdotL.mul(sqrt(max(
    alphaT.mul(TdotV).mul(alphaT.mul(TdotV))
      .add(alphaB.mul(BdotV).mul(alphaB.mul(BdotV)))
      .add(NdotV.mul(NdotV)),
    float(1e-6),
  )));
  const lambdaL = NdotV.mul(sqrt(max(
    alphaT.mul(TdotL).mul(alphaT.mul(TdotL))
      .add(alphaB.mul(BdotL).mul(alphaB.mul(BdotL)))
      .add(NdotL.mul(NdotL)),
    float(1e-6),
  )));
  const VisBase = float(0.5).div(max(lambdaV.add(lambdaL), float(1e-5)));

  const baseSpec = Dbase.mul(VisBase).mul(F);
  const baseDiff = vec3(1).sub(F).mul(float(1).sub(metallic)).mul(albedo).div(PI);

  // --- KHR_materials_sheen (Charlie NDF + Ashikhmin visibility) -----------
  const invAlphaSheen = float(1).div(max(sheenRough.mul(sheenRough), float(0.01)));
  const sin2H = max(float(1).sub(NdotH.mul(NdotH)), float(0.0001));
  const Dcharlie = float(2).add(invAlphaSheen)
    .mul(pow(sin2H, invAlphaSheen.mul(0.5)))
    .div(2 * PI);
  const Vcharlie = float(1).div(max(
    float(4).mul(NdotL.add(NdotV).sub(NdotL.mul(NdotV))),
    float(0.05),
  ));
  const sheenSpec = sheenColor.mul(sheen).mul(Dcharlie).mul(Vcharlie);
  // Albedo-scaling energy conservation for sheen layer
  const maxSheenC = max(sheenColor.x, max(sheenColor.y, sheenColor.z));
  const sheenE = clamp(float(0.15).add(float(0.45).mul(pow(float(1).sub(NdotV), 3))), float(0), float(0.85));
  const sheenAtten = clamp(float(1).sub(sheen.mul(maxSheenC).mul(sheenE)), float(0.15), float(1));

  // --- KHR_materials_clearcoat (second GGX lobe, F0 = 0.04) ---------------
  const ccAlpha = max(ccRough.mul(ccRough), float(0.0015));
  const ccAlpha2 = ccAlpha.mul(ccAlpha);
  const ccDenomD = NdotH.mul(NdotH).mul(ccAlpha2.sub(1)).add(1);
  const Dcc = ccAlpha2.div(max(ccDenomD.mul(ccDenomD).mul(PI), float(1e-7)));
  const Vcc = float(0.25).div(max(VdotH.mul(VdotH), float(0.04)));
  const Fcc = float(0.04).add(float(0.96).mul(pow(float(1).sub(VdotH), 5)));
  const ccSpec = vec3(Dcc.mul(Vcc).mul(Fcc).mul(clearcoat));
  const ccAtten = float(1).sub(clearcoat.mul(Fcc));

  const outDiffuse = baseDiff.mul(sheenAtten).mul(ccAtten).mul(incident);
  const outSpecular = baseSpec.mul(sheenAtten).add(sheenSpec).mul(ccAtten).add(ccSpec).mul(incident);
  return {
    diffuse: outDiffuse,
    specular: outSpecular,
  };
}

/**
 * §6.5 Dual-Lobe Hair BRDF (Kajiya-Kay / Marschner approximation):
 *  - Primary (R) lobe: cuticle-shifted toward root, crisp white/light highlight.
 *  - Secondary (TRT) lobe: shifted toward tip, wider, tinted by hair melanin albedo.
 *  - Diffuse: Kajiya-Kay wrapped strand `sin(T, L)` energy-normalized.
 */
export function evaluateHairDualLobeTsl(args: {
  readonly N: TslNode;
  readonly V: TslNode;
  readonly L: TslNode;
  readonly albedo: TslNode;
  readonly roughness: TslNode;
  readonly radiance: TslNode;
  readonly rec: MaterialRecordTsl;
}): BrdfResult {
  const { N, V, L, albedo, roughness, radiance, rec } = args;
  const H = normalize(V.add(L));
  const NdotL = max(dot(N, L), float(0));
  const shiftBase = rec.m3.z; // default ~0.10
  const secondaryTint = clamp(rec.m3.w, float(0), float(1));

  // Strand tangent aligned along vertical/gravity flow orthogonal to N.
  const refAxis = select(abs(N.y).lessThan(0.95), vec3(0, 1, 0), vec3(0, 0, 1));
  const bitan = normalize(cross(refAxis, N));
  const T = normalize(cross(N, bitan));

  // Cuticle tilt shifts: R shifts toward tip (-shift), TRT toward root (+1.6*shift)
  const T1 = normalize(T.add(N.mul(shiftBase.negate())));
  const T2 = normalize(T.add(N.mul(shiftBase.mul(1.6))));

  const T1dotH = dot(T1, H);
  const T2dotH = dot(T2, H);
  const sinTH1 = sqrt(max(float(1).sub(T1dotH.mul(T1dotH)), float(0.0001)));
  const sinTH2 = sqrt(max(float(1).sub(T2dotH.mul(T2dotH)), float(0.0001)));

  // Keratin dielectric Fresnel (IOR ~ 1.55 -> F0 = 0.0465) + 1/pi energy
  // normalization prevents whiteout on multi-light vertical hair cards while
  // revealing distinct white R and warm melanin-tinted TRT highlight bands.
  const VdotH = clamp(dot(V, H), float(0), float(1));
  const fKeratin = float(0.0465).add(float(0.9535).mul(pow(float(1).sub(VdotH), 5)));
  const exp1 = mix(float(140), float(24), clamp(roughness, 0, 1));
  const exp2 = mix(float(48), float(12), clamp(roughness, 0, 1));
  const specR = pow(sinTH1, exp1).mul(fKeratin).mul(0.85);
  const specTRT = pow(sinTH2, exp2).mul(0.24).div(PI);

  const strandAtten = clamp(NdotL.mul(0.85).add(0.15), float(0), float(1));
  const TdotL = dot(T, L);
  const sinTL = sqrt(max(float(1).sub(TdotL.mul(TdotL)), float(0)));
  const hairDiff = albedo.mul(sinTL.mul(0.45).add(NdotL.mul(0.55))).div(PI);
  const tintColor = mix(vec3(1), albedo, secondaryTint);
  const hairSpec = vec3(specR).add(tintColor.mul(specTRT)).mul(strandAtten);

  return {
    diffuse: hairDiff.mul(radiance),
    specular: hairSpec.mul(radiance),
  };
}

// ---------------------------------------------------------------------------
// CPU Reference Oracles (Vitest verification of every M4 BRDF lobe)
// ---------------------------------------------------------------------------

type Vec3 = readonly [number, number, number];

function dot3(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
function cross3(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}
function norm3(a: Vec3): Vec3 {
  const l = Math.max(Math.hypot(a[0], a[1], a[2]), 1e-12);
  return [a[0] / l, a[1] / l, a[2] / l];
}
function add3(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}
function scale3(a: Vec3, s: number): Vec3 {
  return [a[0] * s, a[1] * s, a[2] * s];
}

export function evalIridescenceCpu(
  cosTheta1: number,
  iorFilm: number,
  thicknessNm: number,
  baseF0: Vec3,
): [number, number, number] {
  const sin2Theta2 = (1 - cosTheta1 * cosTheta1) / Math.max(iorFilm * iorFilm, 1.01);
  const cosTheta2 = Math.sqrt(Math.max(1 - sin2Theta2, 0.001));
  const opd = 2 * iorFilm * thicknessNm * cosTheta2;
  const r0Film = ((iorFilm - 1) / (iorFilm + 1)) ** 2;
  const R12 = r0Film + (1 - r0Film) * (1 - cosTheta1) ** 5;
  const T121 = 1 - R12;
  const lambdas: Vec3 = [650, 510, 475];
  const coherence = Math.exp(-Math.max(thicknessNm - 800, 0) * 0.0015);
  const out: [number, number, number] = [0, 0, 0];
  for (let c = 0; c < 3; c += 1) {
    const R23 = baseF0[c]! + (1 - baseF0[c]!) * (1 - cosTheta2) ** 5;
    const phase = (opd * 2 * PI) / lambdas[c]! + PI;
    const cosP = Math.cos(phase);
    const s = Math.sqrt(Math.max(R23 * R12, 1e-6));
    const num = R12 + R23 * T121 * T121 + 2 * s * T121 * cosP;
    const den = Math.max(1 + R23 * R12 - 2 * s * cosP, 0.05);
    const thinFilm = Math.max(0, Math.min(1, num / den));
    out[c] = R23 * (1 - coherence) + thinFilm * coherence;
  }
  return out;
}

export function evalCharlieSheenCpu(
  NdotH: number,
  NdotV: number,
  NdotL: number,
  sheenRoughness: number,
): number {
  const r = Math.max(0.05, Math.min(1, sheenRoughness));
  const invAlpha = 1 / Math.max(r * r, 0.01);
  const sin2H = Math.max(1 - NdotH * NdotH, 0.0001);
  const D = ((2 + invAlpha) * sin2H ** (invAlpha * 0.5)) / (2 * PI);
  const V = 1 / Math.max(4 * (NdotL + NdotV - NdotL * NdotV), 0.05);
  return D * V;
}

export function evalAnisotropicGgxCpu(
  N: Vec3,
  V: Vec3,
  L: Vec3,
  roughness: number,
  anisotropy: number,
  rotation = 0,
): number {
  const H = norm3(add3(V, L));
  const NdotH = Math.max(dot3(N, H), 0);
  const NdotV = Math.max(dot3(N, V), 0.0001);
  const NdotL = Math.max(dot3(N, L), 0);
  if (NdotL <= 0) return 0;
  const up: Vec3 = Math.abs(N[1]) < 0.95 ? [0, 1, 0] : [1, 0, 0];
  const t0 = norm3(cross3(up, N));
  const b0 = cross3(N, t0);
  const c = Math.cos(rotation);
  const s = Math.sin(rotation);
  const T = norm3(add3(scale3(t0, c), scale3(b0, s)));
  const B = cross3(N, T);
  const alpha = Math.max(roughness * roughness, 0.002);
  const anisoAbs = Math.abs(anisotropy);
  const anisoWide = alpha * (1 - anisoAbs * anisoAbs) + anisoAbs * anisoAbs;
  const alphaT = Math.max(anisotropy >= 0 ? anisoWide : alpha, 0.004);
  const alphaB = Math.max(anisotropy >= 0 ? alpha : anisoWide, 0.004);
  const TdotH = dot3(T, H);
  const BdotH = dot3(B, H);
  const denom = (TdotH * TdotH) / (alphaT * alphaT) + (BdotH * BdotH) / (alphaB * alphaB) + NdotH * NdotH;
  const D = 1 / Math.max(PI * alphaT * alphaB * denom * denom, 1e-7);
  const TdotV = dot3(T, V);
  const BdotV = dot3(B, V);
  const TdotL = dot3(T, L);
  const BdotL = dot3(B, L);
  const lv = NdotL * Math.sqrt(Math.max((alphaT * TdotV) ** 2 + (alphaB * BdotV) ** 2 + NdotV * NdotV, 1e-6));
  const ll = NdotV * Math.sqrt(Math.max((alphaT * TdotL) ** 2 + (alphaB * BdotL) ** 2 + NdotL * NdotL, 1e-6));
  const Vis = 0.5 / Math.max(lv + ll, 1e-5);
  return D * Vis * NdotL;
}

export function evalHairDualLobeCpu(
  N: Vec3,
  V: Vec3,
  L: Vec3,
  albedo: Vec3,
  roughness: number,
  shift = 0.1,
  secondaryTint = 0.65,
): { readonly primary: number; readonly secondary: [number, number, number] } {
  const H = norm3(add3(V, L));
  const refAxis: Vec3 = Math.abs(N[1]) < 0.95 ? [0, 1, 0] : [0, 0, 1];
  const bitan = norm3(cross3(refAxis, N));
  const T = norm3(cross3(N, bitan));
  const T1 = norm3(add3(T, scale3(N, -shift)));
  const T2 = norm3(add3(T, scale3(N, shift * 1.6)));
  const sinTH1 = Math.sqrt(Math.max(1 - dot3(T1, H) ** 2, 0.0001));
  const sinTH2 = Math.sqrt(Math.max(1 - dot3(T2, H) ** 2, 0.0001));
  const VdotH = Math.max(0, Math.min(1, dot3(V, H)));
  const fKeratin = 0.0465 + 0.9535 * (1 - VdotH) ** 5;
  const exp1 = 140 * (1 - roughness) + 24 * roughness;
  const exp2 = 48 * (1 - roughness) + 12 * roughness;
  const specR = sinTH1 ** exp1 * fKeratin * 0.85;
  const specTRT = (sinTH2 ** exp2 * 0.24) / PI;
  return {
    primary: specR,
    secondary: [
      specTRT * (1 - secondaryTint + albedo[0] * secondaryTint),
      specTRT * (1 - secondaryTint + albedo[1] * secondaryTint),
      specTRT * (1 - secondaryTint + albedo[2] * secondaryTint),
    ],
  };
}
