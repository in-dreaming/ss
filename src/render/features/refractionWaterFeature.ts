/**
 * §6.2 Glass Transmission & Screen-Space Refraction + §6.3 Water Surface
 * (`P14f_TransmissionWater` · M4).
 *
 * Strictly obeys doc §9.2:
 *  - Samples UNFOGGED `ClearOpaqueHDR` and `1x sceneDepth` (NEVER `FoggedHDR` /
 *    `OpaqueFogHDR`), applying Beer-Lambert volume absorption and EXACTLY ONE
 *    camera->surface fog step (eliminating background double-fogging).
 *  - Renders layer-2 refractive glass & water meshes into pipeline-local
 *    `mat:RefractionHDR` (`RGBA16F`: `.rgb = resolved radiance`, `.a = coverage`).
 *  - Zero GPU cost when `materials.transmission = false && materials.water = false`
 *    (graph-pruned) or when the scene has 0 layer-2 meshes.
 */
import {
  Color,
  DoubleSide,
  FrontSide,
  MeshBasicNodeMaterial,
  NoBlending,
  type Side,
} from 'three/webgpu';
import {
  Discard,
  Fn,
  If,
  abs,
  assignMaterialNodes,
  clamp,
  color,
  cos,
  dot,
  dotMatrixRows,
  exp,
  float,
  length,
  max,
  min,
  mix,
  normalMap,
  normalView,
  normalize,
  positionView,
  positionWorld,
  pow,
  reflect,
  screenUV,
  sin,
  sqrt,
  step,
  texture,
  textureLevel,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
  type TslNode,
  type TslUniform,
} from '../../platform/three/tsl.js';
import type { PbrSurfaceDesc } from '../../platform/three/createPlatform.js';
import { factorRGBA } from '../../scene/materialHeuristics.js';
import type { FrameContext, LocalSignal, PassExecutor, RenderPassSpec } from '../graph/types.js';
import {
  PLANAR_REFLECTION_SIGNAL,
  REFLECTION_PROBE_ATLAS_SIGNAL,
} from '../reflection/reflectionProbes.js';
import { DEFAULT_WATER_PARAMS, iorToF0 } from '../materials/refractionWater.js';
import {
  CAUSTICS_MAP_SIGNAL,
  CAUSTICS_RESOLUTION,
  WATER_WAVE_CAPILLARY_WEIGHT,
  newtonRefractScreenTsl,
} from '../materials/causticsNewton.js';
import { ATMOSPHERE_LUTS_SIGNAL } from './atmosphereFeature.js';
import type { RenderSession } from '../session/RenderSession.js';
import { makePassSpec, type RenderFeature } from './types.js';

/** Full-res RGBA16F resolved refractive glass & water surface output + coverage `.a`. */
export const REFRACTION_HDR_SIGNAL: LocalSignal = 'mat:RefractionHDR';
export const REFRACTION_WATER_LOCAL_SIGNALS: readonly LocalSignal[] = [
  REFRACTION_HDR_SIGNAL,
  CAUSTICS_MAP_SIGNAL,
];

export const CAUSTICS_PASS_SPEC: RenderPassSpec = makePassSpec(
  'P14g_Caustics',
  'P14g Light-Space Dispersive Caustics · Newton sun-ray projection + dFdx/dFdy area ratio (JCGT 2026)',
  'shadow',
  'M5',
  [],
  [CAUSTICS_MAP_SIGNAL],
  'caustics',
  {
    requiresFeatures: ['light_space_caustics'],
    condition: {
      kind: 'allOf',
      conditions: [
        { kind: 'flag', path: 'materials.caustics', equals: true },
        {
          kind: 'anyOf',
          conditions: [
            { kind: 'flag', path: 'materials.transmission', equals: true },
            { kind: 'flag', path: 'materials.water', equals: true },
          ],
        },
      ],
    },
  },
);

export const REFRACTION_WATER_PASS_SPECS: readonly RenderPassSpec[] = [
  makePassSpec(
    'P14f_TransmissionWater',
    'P14f Transmission & Water · unfogged ClearOpaqueHDR Newton refraction + Beer-Lambert water',
    'transparency',
    'M4',
    ['ClearOpaqueHDR', 'GBufferDepth'],
    [REFRACTION_HDR_SIGNAL],
    'transparency',
    {
      optionalReads: [
        'FogPrefix',
        'FroxelGrid',
        'ShadowDepth',
        'IndirectSpecularRadiance',
        REFLECTION_PROBE_ATLAS_SIGNAL,
        PLANAR_REFLECTION_SIGNAL,
        ATMOSPHERE_LUTS_SIGNAL,
      ],
      condition: {
        kind: 'anyOf',
        conditions: [
          { kind: 'flag', path: 'materials.transmission', equals: true },
          { kind: 'flag', path: 'materials.water', equals: true },
        ],
      },
    },
  ),
];

export interface RefractionWaterUniforms {
  readonly transmissionEnabled: TslUniform<number>;
  readonly waterEnabled: TslUniform<number>;
  readonly newtonRefractionEnabled: TslUniform<number>;
}

/**
 * Sample camera->surface fog ONCE at linear view depth `surfaceZ` from the
 * 3D Froxel prefix volume (when froxel mode is active) or analytic fallback.
 * Never double-fogs an already-fogged background!
 */
function sampleSingleSurfaceFogTsl(
  session: RenderSession,
  surfaceUV: TslNode,
  surfaceZ: TslNode,
): { readonly scatter: TslNode; readonly transmittance: TslNode } {
  const f = session.frameUniforms;
  const tc = session.transparencyContext;
  const fogOn = session.allUniforms['fogModeOn'] ?? session.allUniforms['fogOn'] ?? float(0);
  const froxelOn = session.allUniforms['fogFroxelOn'] ?? session.allUniforms['froxelOn'] ?? float(0);
  const fogMaxDist = session.allUniforms['fogMaxDistance'] ?? session.allUniforms['fogMaxDist'] ?? float(40);
  const fogDensity = session.allUniforms['fogDensity'] ?? tc.fogDensity;

  // Analytic Beer-Lambert fog at surfaceZ
  const d = minDist(surfaceZ, fogMaxDist);
  const tAnalytic = exp(d.mul(fogDensity).negate());
  const sAnalytic = vec3(tc.fogColor).mul(float(1).sub(tAnalytic)).mul(0.85);

  // 3D Froxel prefix volume lookup at surfaceZ
  const froxel = session.froxelVolume.samplePrefix3DNode(surfaceUV, surfaceZ);
  const scatter = mix(sAnalytic, froxel.scatter, froxelOn).mul(fogOn);
  const trans = mix(vec3(1), mix(vec3(tAnalytic), froxel.transmittanceRgb, froxelOn), fogOn);
  return {
    scatter,
    transmittance: clamp(trans, vec3(0), vec3(1)),
  };
}

function minDist(a: TslNode, b: TslNode): TslNode {
  return mix(a, b, step(b, a));
}

/**
 * Evaluate sun GGX highlight + optional planar / probe / env reflection for
 * glossy glass and water surfaces.
 */
function evaluateSurfaceReflectionTsl(
  session: RenderSession,
  viewPos: TslNode,
  nView: TslNode,
  roughness: TslNode,
  isWater: boolean,
): TslNode {
  const env = session.envState;
  const f = session.frameUniforms;
  const probes = session.reflectionProbes;
  const envAllowed = float(1).sub(f.strictMiss);

  const V = normalize(viewPos.negate());
  const viewRay = normalize(viewPos);
  const reflView = normalize(reflect(viewRay, nView));
  const worldPos = env.viewToWorldPos(viewPos);
  const worldN = env.viewToWorldDir(nView);
  const reflWorld = env.viewToWorldDir(reflView);

  // Direct sun GGX specular glint
  const lightDirU = session.allUniforms['lightDirectionView'];
  const lightColorU = session.allUniforms['lightColor'];
  const lightIntU = session.allUniforms['lightIntensity'];
  const L = lightDirU ? normalize(lightDirU) : normalize(vec3(0.4, 0.8, 0.3));
  const lightRad = (lightColorU ? lightColorU : vec3(1, 0.96, 0.9))
    .mul(lightIntU ? lightIntU : float(2));
  const H = normalize(V.add(L));
  const NdotH = max(dot(nView, H), float(0));
  const NdotL = max(dot(nView, L), float(0));
  const alpha = max(roughness.mul(roughness), float(0.004));
  const alpha2 = alpha.mul(alpha);
  const denomD = NdotH.mul(NdotH).mul(alpha2.sub(1)).add(1);
  const D = alpha2.div(max(denomD.mul(denomD).mul(Math.PI), float(1e-6)));
  const sunSpec = lightRad.mul(D).mul(NdotL).mul(0.28);

  // Smooth 16-step screen-space reflection march on ClearOpaqueHDR with soft
  // screen-edge fade and distance thickness window (eliminates coarse 4-step blobs).
  const ssrColor = vec3(0).toVar('refractSsrColor');
  const ssrHit = float(0).toVar('refractSsrHit');
  const numSteps = isWater ? 16 : 10;
  const maxDist = isWater ? 7.5 : 4.2;
  for (let i = 1; i <= numSteps; i += 1) {
    const t = i / numSteps;
    const dist = maxDist * t * t;
    const sampleP = viewPos.add(reflView.mul(dist));
    const sampleZ = sampleP.z.negate();
    const ndcX = sampleP.x.div(max(sampleZ.mul(f.camTanHalfFov).mul(f.camAspect), float(0.01)));
    const ndcY = sampleP.y.div(max(sampleZ.mul(f.camTanHalfFov), float(0.01)));
    const rUV = vec2(ndcX.mul(0.5).add(0.5), float(0.5).sub(ndcY.mul(0.5)));
    const edgeX = clamp(float(0.5).sub(abs(rUV.x.sub(0.5))).div(0.08), float(0), float(1));
    const edgeY = clamp(float(0.5).sub(abs(rUV.y.sub(0.5))).div(0.08), float(0), float(1));
    const edgeFade = edgeX.mul(edgeY).mul(step(float(0.08), sampleZ));
    const clampedUV = clamp(rUV, vec2(0.004), vec2(0.996));
    const depthSample = textureLevel(session.sceneDepth.textures[0]!, clampedUV, 0);
    const hitZ = depthSample.g;
    const hitDelta = sampleZ.sub(hitZ);
    const slabThickness = float(0.18 + dist * 0.14);
    const hitMask = step(float(0.01), edgeFade)
      .mul(step(float(0.5), depthSample.a))
      .mul(step(float(0.0), hitDelta))
      .mul(step(hitDelta, slabThickness))
      .mul(float(1).sub(ssrHit));
    const rawHitRad = session.sampleSignalLevel('ClearOpaqueHDR', clampedUV, 0).rgb;
    const reflFogGate = session.allUniforms['reflectionFogOn'] ?? float(0);
    const rFog = session.froxelVolume.integrateRaySegmentFogTsl(
      worldPos,
      reflWorld,
      float(dist),
      reflFogGate,
    );
    const hitRad = rawHitRad.mul(rFog.transmittance).add(rFog.inscatter);
    ssrColor.assign(mix(ssrColor, hitRad, hitMask));
    ssrHit.assign(max(ssrHit, hitMask.mul(edgeFade)));
  }

  // Optional planar reflection linkage for water/horizontal mirrors
  const planarCol = vec3(0).toVar('waterPlanarCol');
  const planarConf = float(0).toVar('waterPlanarConf');
  If(probes.planarOnUniform.mul(envAllowed).greaterThan(0.5), () => {
    const ripple = vec3(worldN.x.mul(0.32), float(0), worldN.z.mul(0.32));
    const pClip = dotMatrixRows(probes.planarRows, vec4(viewPos.add(ripple), 1));
    const pSafeW = mix(float(0.0001), pClip.w, step(float(0.0001), abs(pClip.w)));
    const pNdc = pClip.xyz.div(pSafeW);
    const pUV = vec2(pNdc.x.mul(0.5).add(0.5), float(0.5).sub(pNdc.y.mul(0.5)));
    const inP = step(0.002, pUV.x).mul(step(pUV.x, 0.998))
      .mul(step(0.002, pUV.y)).mul(step(pUV.y, 0.998))
      .mul(step(float(0.001), pClip.w));
    const pSample = session.sampleSignalLevel(PLANAR_REFLECTION_SIGNAL, clamp(pUV, vec2(0.002), vec2(0.998)), 0);
    planarConf.assign(clamp(pSample.a, 0, 1).mul(inP));
    planarCol.assign(pSample.rgb);
  });

  // Smooth fallback reflection: studio sky gradient in strict_screen, HDRI IBL, or §12.2 Dynamic Sky IBL
  const upGrad = clamp(reflWorld.y.mul(0.5).add(0.5), float(0), float(1));
  const fallbackSky = mix(vec3(0.14, 0.17, 0.21), vec3(0.42, 0.52, 0.64), upGrad);
  const envTex = session.createDynamicEnvTextureNode(env.equirectUV(reflWorld));
  const envRefl = max(envTex.rgb.mul(env.envIntensity), vec3(0)).mul(env.envSpecularOn).mul(envAllowed);
  const dynSkyOn = session.atmosphere.uniforms.dynamicIblOn.mul(envAllowed);
  const dynSkyRefl = max(session.atmosphere.sampleSkyViewTsl(reflWorld), vec3(0));
  const baseEnvOrSky = mix(fallbackSky.mul(0.45), envRefl, env.envSpecularOn.mul(envAllowed));
  const envOrSky = mix(baseEnvOrSky, dynSkyRefl, dynSkyOn);

  const screenRefl = mix(ssrColor, planarCol, planarConf);
  const screenConf = max(ssrHit, planarConf);
  return sunSpec.add(mix(envOrSky, screenRefl, screenConf));
}

/**
 * Build a layer-2 refractive glass OR water NodeMaterial for `P14f_TransmissionWater`.
 */
export function createRefractiveWaterMaterial(
  desc: PbrSurfaceDesc,
  session: RenderSession,
): MeshBasicNodeMaterial {
  const isWater = desc.isWater === true;
  const material = new MeshBasicNodeMaterial();
  // Enable hardware depth test/write on REFRACTION_HDR_SIGNAL's dedicated depth
  // buffer so closed 3D glass spheres & boxes never draw back faces over front
  // faces, while manual sceneDepth discard handles opaque foreground occlusion!
  material.depthTest = true;
  material.depthWrite = true;
  material.blending = NoBlending;
  material.side = (desc.side ?? (isWater ? DoubleSide : FrontSide)) as Side;

  const f = session.frameUniforms;

  const fragmentNode = Fn(() => {
    const myZ = positionView.z.negate();
    const opaqueSd = textureLevel(session.sceneDepth.textures[0]!, screenUV, 0);
    const opaqueZ = opaqueSd.g;
    const hasOpaque = step(float(0.5), opaqueSd.a);
    // Manual occlusion test against 1x fp16 opaque sceneDepth
    Discard(hasOpaque.mul(step(opaqueZ.add(0.015), myZ)).greaterThan(0.5));

    const gateUniform = isWater
      ? (session.allUniforms['waterEnabled'] ?? float(1))
      : (session.allUniforms['transmissionEnabled'] ?? float(1));
    Discard(gateUniform.lessThan(0.5));

    const viewPos = positionView.xyz;
    const I = normalize(viewPos);
    const V = I.negate();

    if (isWater) {
      // --- §6.3 Water Surface ---------------------------------------------
      const wAbs = desc.waterAbsorption ?? DEFAULT_WATER_PARAMS.absorption;
      const wScat = desc.waterScatterColor ?? DEFAULT_WATER_PARAMS.scatterColor;
      const wStrength = desc.waterWaveStrength ?? DEFAULT_WATER_PARAMS.waveStrength;
      const shoreDepth = Math.max(0.02, desc.waterShoreDepth ?? DEFAULT_WATER_PARAMS.shoreSoftDepth);
      const ior = desc.ior ?? DEFAULT_WATER_PARAMS.ior;

      // Deterministic dual-layer scrolling wave normals driven by frame index
      const timeSec = f.frame.div(60);
      const wx = positionWorld.x;
      const wz = positionWorld.z;
      const waveScale = session.caustics.uniforms.waveScale;
      const p1 = wx.mul(2.8).add(wz.mul(1.9)).add(timeSec.mul(1.45));
      const q1 = wx.mul(1.7).sub(wz.mul(3.1)).sub(timeSec.mul(1.15));
      const p2 = wx.mul(6.4).sub(wz.mul(5.2)).add(timeSec.mul(2.35));
      const q2 = wx.mul(4.9).add(wz.mul(7.1)).sub(timeSec.mul(1.95));
      const p3 = wx.mul(9.2).add(wz.mul(6.8)).sub(timeSec.mul(2.85));
      const q3 = wx.mul(7.4).sub(wz.mul(10.6)).add(timeSec.mul(3.15));
      const slopeX = cos(p1).mul(0.55).add(cos(p2).mul(0.45)).add(cos(p3).mul(WATER_WAVE_CAPILLARY_WEIGHT)).mul(wStrength).mul(waveScale);
      const slopeZ = cos(q1).mul(0.55).add(cos(q2).mul(0.45)).add(cos(q3).mul(WATER_WAVE_CAPILLARY_WEIGHT)).mul(wStrength).mul(waveScale);
      const worldWaveN = normalize(vec3(slopeX.negate(), float(1), slopeZ.negate()));
      // Transform world wave normal to view space via TRUE transpose of camWorldRows!
      const nView = session.envState.worldToViewDir(worldWaveN);

      // Legacy single-step UV shift (A/B control when materials.newtonRefraction=false)
      const refractShift = vec2(slopeX, slopeZ).mul(0.045);
      const legacyCandUV = clamp(screenUV.add(refractShift), vec2(0.004), vec2(0.996));
      const legacyCandSd = textureLevel(session.sceneDepth.textures[0]!, legacyCandUV, 0);
      const legacyCandBehind = step(myZ.sub(0.01), legacyCandSd.g).mul(step(float(0.5), legacyCandSd.a));
      const legacyBgUV = mix(screenUV, legacyCandUV, legacyCandBehind);
      const legacyBgZ = mix(
        mix(myZ.add(3.0), opaqueZ, hasOpaque),
        legacyCandSd.g,
        legacyCandBehind,
      );

      // §12.1 JCGT 2026 Tangent-plane Newton's method underwater Snell refraction (3 iterations)
      const etaWater = float(1 / ior);
      const cosIWater = clamp(dot(nView, V), float(0), float(1));
      const sin2TWater = etaWater.mul(etaWater).mul(max(float(1).sub(cosIWater.mul(cosIWater)), float(0)));
      const cosTWater = sqrt(max(float(1).sub(sin2TWater), float(0.001)));
      const waterRefractDir = normalize(I.mul(etaWater).add(nView.mul(etaWater.mul(cosIWater).sub(cosTWater))));
      const initWaterT = clamp(
        max(mix(float(1.2), opaqueZ.sub(myZ), hasOpaque), float(0.05)).mul(0.55),
        float(0.03),
        float(8.0),
      );
      const newtonWater = newtonRefractScreenTsl(
        session,
        viewPos,
        waterRefractDir,
        myZ,
        initWaterT,
        float(8.0),
        3,
      );
      const newtonOn = session.allUniforms['newtonRefractionEnabled'] ?? float(1);
      const bgUV = mix(legacyBgUV, newtonWater.uv, newtonOn);
      const bgZ = mix(legacyBgZ, newtonWater.hitZ, newtonOn);
      // True 3D underwater Euclidean optical path length `||hitViewPos - viewPos||`
      // for Beer-Lambert absorption under Snell refraction (view-Z delta `bgZ - myZ`
      // underestimates steep downward-refracted rays!).
      const hitViewPos = vec3(
        bgUV.x.mul(2).sub(1).mul(f.camTanHalfFov).mul(f.camAspect).mul(bgZ),
        float(1).sub(bgUV.y.mul(2)).mul(f.camTanHalfFov).mul(bgZ),
        bgZ.negate(),
      );
      const path3D = length(hitViewPos.sub(viewPos)).mul(step(myZ, bgZ));
      const waterDepth = mix(max(bgZ.sub(myZ), float(0)), path3D, newtonOn);

      // Sample UNFOGGED ClearOpaqueHDR for underwater floor
      const bgClear = session.sampleSignalLevel('ClearOpaqueHDR', bgUV, 0).rgb;

      // Beer-Lambert RGB underwater depth absorption (red absorbs fastest, blue deepest)
      const Twater = vec3(
        exp(waterDepth.mul(-wAbs[0])),
        exp(waterDepth.mul(-wAbs[1])),
        exp(waterDepth.mul(-wAbs[2])),
      );
      const lightInt = session.allUniforms['lightIntensity'] ?? float(2);
      const underwater = bgClear.mul(Twater).add(
        vec3(wScat[0], wScat[1], wScat[2]).mul(vec3(1).sub(Twater)).mul(clamp(lightInt.mul(0.55), float(0.25), float(1.6))),
      );

      // Schlick Fresnel (IOR = 1.333, F0 ~ 0.02) + SSR/Planar/Sky reflection
      const cosV = clamp(dot(nView, V), float(0), float(1));
      const f0 = float(iorToF0(ior));
      const fresnel = f0.add(float(1).sub(f0).mul(pow(float(1).sub(cosV), 5)));
      const refl = evaluateSurfaceReflectionTsl(session, viewPos, nView, float(0.06), true);

      // Soft shoreline feathering + delicate foam crest
      const tShore = clamp(waterDepth.div(shoreDepth), float(0), float(1));
      const shoreAlpha = tShore.mul(tShore).mul(float(3).sub(tShore.mul(2)));
      const foamBand = clamp(float(1).sub(waterDepth.div(Math.max(0.02, shoreDepth * 0.38))), float(0), float(1))
        .mul(step(float(0.008), waterDepth))
        .mul(sin(wx.mul(11).add(wz.mul(9)).add(timeSec.mul(2.1))).mul(0.35).add(0.65))
        .mul(0.28);

      const surfaceRad = mix(underwater, refl, fresnel).add(vec3(foamBand));
      const fog = sampleSingleSurfaceFogTsl(session, screenUV, myZ);
      const foggedWater = surfaceRad.mul(fog.transmittance).add(fog.scatter);
      return max(vec4(foggedWater, shoreAlpha), vec4(0));
    }

    // --- §6.2 Glass Transmission & Screen-Space Refraction ----------------
    const baseCol = desc.map
      ? texture(desc.map, uv()).rgb
      : color(new Color(desc.baseColor[0], desc.baseColor[1], desc.baseColor[2]));
    const [fr, fg, fb] = factorRGBA(desc.baseColorFactor, [1, 1, 1, 1]);
    const tint = desc.baseColorFactor ? baseCol.mul(vec3(fr, fg, fb)) : baseCol;

    const nView = desc.normalMap
      ? normalize(normalMap(texture(desc.normalMap, uv()).xyz))
      : normalize(normalView);
    // Flip normal to face viewer on double-sided thin panes
    const N = mix(nView.negate(), nView, step(float(0), dot(nView, V)));
    const ior = Math.max(1.01, desc.ior ?? 1.5);
    const eta = float(1 / ior);
    const thickness = Math.max(0, desc.thickness ?? 0.02);
    const roughness = clamp(float(desc.roughness ?? 0.05), float(0.01), float(1));
    const transmission = clamp(float(desc.transmission ?? 0.92), float(0), float(1));

    // Snell's law refraction ray
    const cosI = clamp(dot(N, V), float(0), float(1));
    const sin2T = eta.mul(eta).mul(max(float(1).sub(cosI.mul(cosI)), float(0)));
    const cosT = sqrt(max(float(1).sub(sin2T), float(0.001)));
    const T_ray = normalize(I.mul(eta).add(N.mul(eta.mul(cosI).sub(cosT))));

    // Legacy single-step volumetric exit projection (A/B control when newtonRefraction=false)
    const effectiveThick = Math.max(thickness, 0.04);
    const exitPos = viewPos.add(T_ray.mul(effectiveThick));
    const exitZ = max(exitPos.z.negate(), float(0.05));
    const exitNdcX = exitPos.x.div(max(exitZ.mul(f.camTanHalfFov).mul(f.camAspect), float(0.01)));
    const exitNdcY = exitPos.y.div(max(exitZ.mul(f.camTanHalfFov), float(0.01)));
    const rawRefractUV = vec2(exitNdcX.mul(0.5).add(0.5), float(0.5).sub(exitNdcY.mul(0.5)));
    const inFrame = step(float(0.005), rawRefractUV.x).mul(step(rawRefractUV.x, float(0.995)))
      .mul(step(float(0.005), rawRefractUV.y)).mul(step(rawRefractUV.y, float(0.995)));
    const clampedRefractUV = clamp(rawRefractUV, vec2(0.005), vec2(0.995));

    // Foreground depth rejection: reject ONLY opaque occluders CLOSER than the
    // glass; sky (`refSd.a < 0.5`) is infinitely behind the glass!
    const refSd = textureLevel(session.sceneDepth.textures[0]!, clampedRefractUV, 0);
    const refHasGeom = step(float(0.5), refSd.a);
    const refBehind = mix(float(1), step(myZ.sub(0.02), refSd.g), refHasGeom);
    const useRefracted = inFrame.mul(refBehind);
    const legacySampleUV = mix(screenUV, clampedRefractUV, useRefracted);

    // §12.1 JCGT 2026 Tangent-plane Newton's method screen refraction (3 iterations):
    // for thick curved glass spheres/volumes, apply second glass->air exit refraction
    // before marching to the true background surface intersection via tangent planes!
    const glassNewtonOn = session.allUniforms['newtonRefractionEnabled'] ?? float(1);
    const chordLen = float(effectiveThick).mul(max(cosT, float(0.32)));
    const sphereExitPos = viewPos.add(T_ray.mul(chordLen));
    const estSphereCenter = viewPos.sub(N.mul(effectiveThick * 0.5));
    const exitNOut = normalize(sphereExitPos.sub(estSphereCenter).add(vec3(0, 0, -1e-4)));
    const exitNIn = exitNOut.negate();
    const cosI2 = clamp(dot(exitNIn, T_ray.negate()), float(0.05), float(1));
    const sin2T2 = float(ior * ior).mul(max(float(1).sub(cosI2.mul(cosI2)), float(0)));
    const tirOk = step(sin2T2, float(0.96));
    const cosT2 = sqrt(max(float(1).sub(min(sin2T2, float(0.96))), float(0.04)));
    const exitRayCurved = normalize(T_ray.mul(ior).add(exitNIn.mul(float(ior).mul(cosI2).sub(cosT2))));
    const isThickGlass = step(float(0.15), float(thickness));
    const startNewtonPos = mix(exitPos, sphereExitPos, isThickGlass);
    const newtonRayDir = normalize(mix(T_ray, mix(T_ray, exitRayCurved, tirOk), isThickGlass));
    const startNewtonZ = max(startNewtonPos.z.negate(), myZ);
    const initGlassT = clamp(
      max(mix(float(2.0), opaqueZ.sub(startNewtonZ), hasOpaque), float(0.08))
        .div(max(newtonRayDir.z.negate(), float(0.25))),
      float(0.04),
      float(12.0),
    );
    const newtonGlass = newtonRefractScreenTsl(
      session,
      startNewtonPos,
      newtonRayDir,
      myZ,
      initGlassT,
      float(12.0),
      3,
    );
    const sampleUV = mix(legacySampleUV, newtonGlass.uv, glassNewtonOn);
    const sampleBgSd = textureLevel(session.sceneDepth.textures[0]!, sampleUV, 0);
    const sampleBgHasGeom = step(float(0.5), sampleBgSd.a);
    const sampleBgZ = max(mix(myZ.add(10.0), sampleBgSd.g, sampleBgHasGeom), myZ);

    // 9-tap roughness-aware frosted disk blur over UNFOGGED ClearOpaqueHDR,
    // with per-tap foreground depth rejection so frosted glass never bleeds
    // closer foreground occluders into the background!
    const texel = vec2(1, 1).div(f.resolution);
    const blurRadius = roughness.mul(roughness).mul(32);
    const centerCol = session.sampleSignalLevel('ClearOpaqueHDR', sampleUV, 0).rgb;
    const diskOffsets: readonly (readonly [number, number, number])[] = [
      [1.0, 0.0, 0.12],
      [-1.0, 0.0, 0.12],
      [0.0, 1.0, 0.12],
      [0.0, -1.0, 0.12],
      [0.707, 0.707, 0.08],
      [-0.707, 0.707, 0.08],
      [0.707, -0.707, 0.08],
      [-0.707, -0.707, 0.08],
    ];
    let blurAcc = centerCol.mul(0.20);
    let blurW = float(0.20);
    for (const [ox, oy, w] of diskOffsets) {
      const tUV = clamp(sampleUV.add(vec2(blurRadius.mul(ox), blurRadius.mul(oy)).mul(texel)), vec2(0.004), vec2(0.996));
      const tSd = textureLevel(session.sceneDepth.textures[0]!, tUV, 0);
      const tBehind = mix(float(1), step(myZ.sub(0.02), tSd.g), step(float(0.5), tSd.a));
      const tw = float(w).mul(tBehind);
      blurAcc = blurAcc.add(session.sampleSignalLevel('ClearOpaqueHDR', tUV, 0).rgb.mul(tw));
      blurW = blurW.add(tw);
    }
    const bgClear = blurAcc.div(max(blurW, float(1e-4)));

    // Exact KHR_materials_volume Beer-Lambert absorption
    const attCol = desc.attenuationColor ?? [1, 1, 1];
    const attDist = Math.max(0.001, desc.attenuationDistance ?? 1000);
    const pathLen = float(thickness).div(max(cosT, float(0.25)));
    const sigmaR = Math.log(Math.max(attCol[0], 1e-4)) / attDist;
    const sigmaG = Math.log(Math.max(attCol[1], 1e-4)) / attDist;
    const sigmaB = Math.log(Math.max(attCol[2], 1e-4)) / attDist;
    const volAbs = vec3(
      exp(pathLen.mul(sigmaR)),
      exp(pathLen.mul(sigmaG)),
      exp(pathLen.mul(sigmaB)),
    );

    // Exact Beer-Lambert background fog segment `glassZ -> bgZ` + single
    // `camera -> glassZ` fog step (matches `composeGlassSingleFogCpu` verbatim:
    // ZERO double-fogging AND seamless fog continuity across clear glass edges).
    const fogGlass = sampleSingleSurfaceFogTsl(session, screenUV, myZ);
    const fogBg = sampleSingleSurfaceFogTsl(session, sampleUV, sampleBgZ);
    const safeGlassT = max(fogGlass.transmittance, vec3(1e-4));
    const segT = clamp(fogBg.transmittance.div(safeGlassT), vec3(0), vec3(1));
    const segS = max(fogBg.scatter.sub(fogGlass.scatter).div(safeGlassT), vec3(0));
    const behindGlass = bgClear.mul(segT).add(segS);

    const f0 = float(iorToF0(ior));
    const fresnel = f0.add(float(1).sub(f0).mul(pow(float(1).sub(cosI), 5)));
    const transmitted = behindGlass.mul(tint).mul(volAbs).mul(transmission).mul(float(1).sub(fresnel));
    const refl = evaluateSurfaceReflectionTsl(session, viewPos, N, roughness, false).mul(fresnel);

    // Apply EXACTLY ONE camera->glass fog step (NO double fogging!)
    const glassOut = transmitted.add(refl).mul(fogGlass.transmittance).add(fogGlass.scatter);
    return max(vec4(glassOut, float(1)), vec4(0));
  })();

  assignMaterialNodes(material, { fragmentNode });
  return material;
}

export function createRefractionWaterFeature(
  session: RenderSession,
): RenderFeature & { readonly uniforms: RefractionWaterUniforms } {
  session.ensureLocalSignalTarget(REFRACTION_HDR_SIGNAL, 'render', { hdr: true, depth: true });
  session.ensureFixedLocalSignalTarget(CAUSTICS_MAP_SIGNAL, CAUSTICS_RESOLUTION, CAUSTICS_RESOLUTION, {
    hdr: true,
    depth: false,
  });

  const uniforms: RefractionWaterUniforms = {
    transmissionEnabled: uniform(1),
    waterEnabled: uniform(1),
    newtonRefractionEnabled: uniform(1),
  };
  session.registerUniforms({
    transmissionEnabled: uniforms.transmissionEnabled,
    waterEnabled: uniforms.waterEnabled,
    newtonRefractionEnabled: uniforms.newtonRefractionEnabled,
  });

  const clearZero = new Color(0, 0, 0);

  return {
    id: 'refraction_water',
    passes: [CAUSTICS_PASS_SPEC, ...REFRACTION_WATER_PASS_SPECS],
    uniforms,
    update(ctx: FrameContext<RenderSession>): void {
      uniforms.transmissionEnabled.value = ctx.config.materials.transmission ? 1 : 0;
      uniforms.waterEnabled.value = ctx.config.materials.water ? 1 : 0;
      uniforms.newtonRefractionEnabled.value = ctx.config.materials.newtonRefraction ? 1 : 0;
      const causticsActive = ctx.config.materials.caustics
        && (ctx.config.materials.transmission || ctx.config.materials.water);
      session.caustics.uniforms.enabled.value = causticsActive ? 1 : 0;
      session.caustics.uniforms.dispersion.value = ctx.config.materials.causticsDispersion;
      session.caustics.uniforms.intensity.value = ctx.config.materials.causticsIntensity;
    },
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();

      executors.set('P14g_Caustics', () => {
        if (session.platform.queues.refractive.length === 0) {
          session.bindZeroFallback(CAUSTICS_MAP_SIGNAL);
          return;
        }
        session.clearSignalOverride(CAUSTICS_MAP_SIGNAL);
        const target = session.pool.current(CAUSTICS_MAP_SIGNAL);
        const lightDir = session.allUniforms['lightDirection']?.value as
          | import('three/webgpu').Vector3
          | undefined;
        const ok = session.caustics.render(
          target,
          lightDir ?? session.caustics.uniforms.lightDirWorld.value,
        );
        if (!ok) {
          session.bindZeroFallback(CAUSTICS_MAP_SIGNAL);
        }
      });

      executors.set('P14f_TransmissionWater', (ctx) => {
        if (session.platform.queues.refractive.length === 0) {
          session.bindZeroFallback(REFRACTION_HDR_SIGNAL);
          return;
        }
        session.clearSignalOverride(REFRACTION_HDR_SIGNAL);
        const renderer = session.platform.renderer;
        const rendererApi = renderer as unknown as { setClearDepth?: (d: number) => void };
        const reversedZ = ctx.config.coordinates.depth === 'reversed';
        const depthFunc = reversedZ ? 6 : 3; // GreaterEqualDepth : LessEqualDepth
        for (const item of session.platform.queues.refractive) {
          const m = item.mesh.material as { depthFunc?: number };
          if (m.depthFunc !== depthFunc) m.depthFunc = depthFunc;
        }
        const target = session.pool.current(REFRACTION_HDR_SIGNAL);

        session.platform.camera.layers.set(2);
        renderer.setRenderTarget(target);
        renderer.setClearColor(clearZero, 0);
        rendererApi.setClearDepth?.(reversedZ ? 0 : 1);
        renderer.clear();
        renderer.render(session.platform.scene, session.platform.camera);
        rendererApi.setClearDepth?.(1);
        renderer.setRenderTarget(null);
        session.platform.camera.layers.set(0);
        session.pool.swap(REFRACTION_HDR_SIGNAL);
      });

      return executors;
    },
  };
}
