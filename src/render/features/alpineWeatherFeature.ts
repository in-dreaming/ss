import { Vector3, Vector4, type PerspectiveCamera, type Texture } from 'three/webgpu';
import { wgslFn } from 'three/tsl';
import type { PbrSurfaceDesc } from '../../platform/three/createPlatform.js';
import {
  abs, clamp, dot, float, Fn, max, min, mix, normalize, select, texture, uniform,
  uv, vec2, vec3, vec4, type TslNode,
} from '../../platform/three/tsl.js';
import type { GraphSignal, LocalSignal } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import { makePassSpec, type RenderFeature } from './types.js';
import { alpineWeatherShader } from './alpineWeatherShader.js';
import { unpackG1MetaTsl } from '../materials/octNormal.js';
import { WEATHER_WETNESS_SIGNAL } from '../materials/weatherWetness.js';
export { alpineCloudCell, alpineCloudLayer, alpineLightningPosition } from './alpineWeatherShader.js';

type Triple = readonly [number, number, number];

export interface AlpineWeatherState {
  progress: number;
  snow: number;
  time: number;
  flash: number;
  hour: number;
  sunDirection: Triple;
  sunColor: Triple;
  skyColor: Triple;
  atmosphereTint: Triple;
  diagnostic: number;
  snowLoad: number;
  meltWater: number;
  cloudSea: number;
  cloudSeaHeight: number;
}

const saturate = (n: number, upper = 1) => Math.max(0, Math.min(upper, n));

export function createAlpineWeatherController() {
  const state: AlpineWeatherState = {
    progress: 0, snow: 0, time: 0, flash: 0, hour: 8.17, diagnostic: 0, snowLoad: 0, meltWater: 0,
    cloudSea: 0, cloudSeaHeight: 0.7,
    sunDirection: [-0.686, 0.600, -0.411], sunColor: [1.25, 1.17, 1.03],
    skyColor: [0.056,0.063,0.069], atmosphereTint: [0.336,0.464,0.656],
  };
  // P03b reads the same liquid state before direct lighting that P10v reads
  // after lighting. Update these uniforms at input time, including on seeks.
  const ground = uniform(new Vector4());
  function set(patch: Partial<AlpineWeatherState>) {
    for (const key of ['progress','snow','time','flash','hour','diagnostic','snowLoad','meltWater','cloudSea'] as const) {
      const value = patch[key];
      if (value === undefined || !Number.isFinite(value)) continue;
      const upper = { progress: 4, snow: 1, time: Number.MAX_SAFE_INTEGER, flash: 1, hour: 24,
        diagnostic: 6, snowLoad: Number.MAX_SAFE_INTEGER, meltWater: Number.MAX_SAFE_INTEGER, cloudSea: 1 }[key];
      state[key] = saturate(value, upper);
    }
    if (patch.cloudSeaHeight !== undefined && Number.isFinite(patch.cloudSeaHeight)) {
      state.cloudSeaHeight = Math.max(-2.5,Math.min(1.25,patch.cloudSeaHeight));
    }
    if (patch.sunDirection?.every(Number.isFinite)) state.sunDirection = [...patch.sunDirection];
    if (patch.sunColor?.every(Number.isFinite)) state.sunColor = [...patch.sunColor];
    if (patch.skyColor?.every(Number.isFinite)) state.skyColor = [...patch.skyColor];
    if (patch.atmosphereTint?.every(Number.isFinite)) state.atmosphereTint = [...patch.atmosphereTint];
    ground.value.set(state.snowLoad, 1-Math.exp(-state.meltWater/.6), saturate(state.progress-2,1), 0);
  }
  return { state, set, ground };
}
export type AlpineWeatherController = ReturnType<typeof createAlpineWeatherController>;

// A leader return stroke followed by a weaker re-strike. The cloud, medium,
// surface irradiance and bolt all sample this *one* instantaneous event value.
export function alpineLightningPulse(elapsed: number): number {
  if (!Number.isFinite(elapsed) || elapsed < 0 || elapsed > 0.9) return 0;
  return Math.max(Math.exp(-elapsed/0.066), elapsed < 0.13 ? 0 : 0.64*Math.exp(-(elapsed-0.13)/0.11));
}

interface AlpineWeatherAssets {
  albedo: Texture;
  depth: Texture;
  normal: Texture;
  skyPlate: Texture;
  terrainHorizon: Texture;
  terrainLayers: number;
  horizonMaxDeg: number;
  horizonMinDepth: number;
  snowExposure: Texture;
  snowTerrainDesc: PbrSurfaceDesc;
  snowFoliageDesc: PbrSurfaceDesc;
  snowCapDesc: PbrSurfaceDesc;
}

export const ALPINE_WEATHER_SIGNAL: LocalSignal = 'alpine:WeatherHDR';

// Local typed boundary for native WGSL invoked from ss's TSL graph.
const shade = wgslFn(alpineWeatherShader) as unknown as (...args: TslNode[]) => TslNode;

export function createAlpineWeatherFeature(
  session: RenderSession,
  controller: AlpineWeatherController,
  input: GraphSignal,
  assets: AlpineWeatherAssets,
  plateCamera?: PerspectiveCamera,
): RenderFeature {
  session.ensureLocalSignalTarget(ALPINE_WEATHER_SIGNAL, 'render', { hdr: true });
  const weather = uniform(new Vector4());
  const control = uniform(new Vector4());
  const sea = uniform(new Vector4());
  const sun = uniform(new Vector3());
  const radiance = uniform(new Vector3());
  const skylight = uniform(new Vector3());
  const atmosphere = uniform(new Vector3());
  const horizonLayer = uniform(new Vector4());
  const terrainId = session.materials.registerSurface(assets.snowTerrainDesc);
  const foliageId = session.materials.registerSurface(assets.snowFoliageDesc);
  const capId = session.materials.registerSurface(assets.snowCapDesc);
  if (!terrainId || !foliageId || !capId || new Set([terrainId,foliageId,capId]).size !== 3) {
    throw Error('地形、草叶与雪层需要独立的材质记录');
  }
  // Portrait rays originate at the calibration centre, with a narrower lens
  // and a new aim. Map each ray to the optical-axis depth camera of the plate.
  const viewRayAt = (st: TslNode) => {
    const f = session.frameUniforms;
    return vec3(st.x.mul(2).sub(1).mul(f.camTanHalfFov).mul(f.camAspect),
      float(1).sub(st.y.mul(2)).mul(f.camTanHalfFov),-1);
  };
  const registeredAt = (st: TslNode, viewRay: TslNode) => {
    if (!plateCamera) return { coords:st, depthRatio:float(1) };
    const worldRay = session.envState.viewToWorldDir(viewRay);
    const q = plateCamera.quaternion, tan = Math.tan(plateCamera.fov*Math.PI/360);
    const right = new Vector3(1,0,0).applyQuaternion(q);
    const up = new Vector3(0,1,0).applyQuaternion(q);
    const forward = new Vector3(0,0,-1).applyQuaternion(q);
    const ratio = float(1).div(max(dot(worldRay,vec3(forward.x,forward.y,forward.z)),.001));
    const u = dot(worldRay,vec3(right.x,right.y,right.z)).mul(ratio).mul(.5/(tan*plateCamera.aspect)).add(.5);
    const v = dot(worldRay,vec3(up.x,up.y,up.z)).mul(ratio).mul(-.5/tan).add(.5);
    return {coords:vec2(u,v),depthRatio:ratio.div(viewRay.length())};
  };
  const atlasAt = (st: TslNode) => texture(assets.snowExposure,st);
  session.weather.surfaceWetness = (worldNormal, packedMaterial) => {
    const id = unpackG1MetaTsl(packedMaterial).materialId;
    const st = uv();
    const atlas = atlasAt(registeredAt(st,viewRayAt(st)).coords);
    const leaf = id.equal(foliageId);
    const registered = atlas.a.greaterThan(.5).and(atlas.b.greaterThan(.5)).and(id.equal(terrainId));
    const opening = select(leaf.and(atlas.a.lessThan(.5)), 1, atlas.r);
    const retained = select(leaf, float(.23).add(max(worldNormal.y,0).mul(.77)), max(atlas.g.mul(2).sub(1),0));
    const receiver = registered.or(leaf);
    const waterFromSnow = controller.ground.y.mul(retained).mul(select(receiver,1,0));
    // The local depth field resolves cairn shelves finer than the scene-wide rain map.
    // Other materials retain the scene's ordinary rain supply and exposure tests.
    const precipitationAccess = select(receiver,opening,1);
    return select(id.equal(capId),0,max(controller.ground.z,waterFromSnow).mul(precipitationAccess).mul(.72));
  };
  return {
    id: 'alpine_weather',
    passes: [makePassSpec(
      'P10v_AlpineWeather', 'Alpine weather · cloud transmittance, valley mist, wet lightning and precipitation',
      'medium', 'M5',
      [input, 'GBufferDepth', 'DirectDiffuseIrradiance', 'DirectSpecularRadiance'],
      [ALPINE_WEATHER_SIGNAL], 'weather', { colorDomain: 'scene_linear', optionalReads: [WEATHER_WETNESS_SIGNAL] },
    )],
    update() {
      const s = controller.state;
      weather.value.set(s.progress, s.snow, s.time, s.flash);
      sea.value.set(s.cloudSea,s.cloudSeaHeight,0,0);
      const f = session.frameUniforms;
      const [, height] = session.resolutionTiers.renderSize;
      control.value.set(s.diagnostic, 0.5*height/Math.max(0.01,f.camTanHalfFov.value), 1, 0);
      sun.value.fromArray(s.sunDirection).normalize();
      radiance.value.fromArray(s.sunColor);
      skylight.value.fromArray(s.skyColor);
      atmosphere.value.fromArray(s.atmosphereTint);
      const layer = ((Math.atan2(sun.value.z,sun.value.x)/(Math.PI*2) + 1)%1) * assets.terrainLayers;
      const first = Math.floor(layer);
      horizonLayer.value.set(first, (first+1)%assets.terrainLayers, layer-first,
        Math.asin(sun.value.y)*180/Math.PI);
    },
    createExecutors() {
      const draw = session.writeSignalPass(ALPINE_WEATHER_SIGNAL, () => Fn(() => {
        const f = session.frameUniforms;
        const st = uv();
        const viewRay = viewRayAt(st);
        const plateView = registeredAt(st,viewRay);
        const plateUV = plateView.coords;
        const vp = session.viewPosition();
        const referenceZ = texture(assets.depth,plateUV).r;
        const photoZ = referenceZ.mul(plateView.depthRatio);
        const validPhoto = photoZ.greaterThan(0.0);
        const hasMesh = vp.geom.greaterThan(0.5);
        const id = session.gbufferMeta().materialId;
        const cap = hasMesh.and(id.equal(capId));
        const photoInFront = photoZ.add(max(0.14,photoZ.mul(0.065))).lessThan(vp.z);
        const fallback = validPhoto.and(vp.geom.lessThan(0.5).or(photoInFront.and(id.notEqual(capId))));
        const usePhoto = select(fallback, 1, 0);
        const hasSurface = select(hasMesh.or(validPhoto),1,0);
        const worldNormal = session.envState.viewToWorldDir(session.decodeGBufferNormal());
        const photoNormal = texture(assets.normal,plateUV).rgb.mul(2).sub(1);
        const normal = mix(worldNormal,photoNormal,usePhoto);
        const ray = session.envState.viewToWorldDir(normalize(viewRay));
        const d = mix(vp.z, photoZ, usePhoto).mul(viewRay.length());
        const base = session.sampleSignal(input).rgb;
        const diffuse = session.sampleSignal('DirectDiffuseIrradiance').rgb;
        const specular = session.sampleSignal('DirectSpecularRadiance').rgb;
        const meshAlbedo = session.gbufferSample(0).rgb;
        const meshRoughness = session.gbufferSample(1).b;
        const plate = texture(assets.albedo,plateUV).rgb;
        const h0 = texture(assets.terrainHorizon,plateUV).depth(horizonLayer.x).r;
        const h1 = texture(assets.terrainHorizon,plateUV).depth(horizonLayer.y).r;
        const angle = mix(h0,h1,horizonLayer.z).mul(assets.horizonMaxDeg);
        const disk = clamp(horizonLayer.w.sub(angle).div(0.532).add(0.5),0,1);
        const sameLandscape = abs(vp.z.sub(photoZ)).lessThan(max(0.35, photoZ.mul(0.085)));
        const distanceGate = referenceZ.greaterThan(assets.horizonMinDepth);
        const horizon = select(distanceGate.and(sameLandscape.or(fallback)), disk, 1);
        // The extra wet flash lobe is reserved for registered terrain rather
        // than skin or fabric. Native GBuffer wetness controls the base BRDF.
        const onTerrain = select(sameLandscape.or(fallback), 1, 0);
        const snowAtlas = atlasAt(plateUV);
        const leaf = hasMesh.and(usePhoto.lessThan(.5)).and(id.equal(foliageId));
        const ground = snowAtlas.a.greaterThan(.5).and(snowAtlas.b.greaterThan(.5))
          .and(fallback.or(hasMesh.and(id.equal(terrainId))));
        const kind = select(cap,2,select(leaf,.5,select(ground,1,0)));
        const opening = select(leaf.and(snowAtlas.a.lessThan(.5)), 1, snowAtlas.r);
        const upness = select(leaf,max(normal.y,0),max(snowAtlas.g.mul(2).sub(1),0));
        const wetMask = session.sampleSignal(WEATHER_WETNESS_SIGNAL).r;
        return shade(base,min(diffuse.add(specular),max(base,vec3(0))),diffuse,vec4(meshAlbedo,meshRoughness),
          normal,f.camWorldPos,ray,d,hasSurface,plate,texture(assets.skyPlate,plateUV).rgb,usePhoto,horizon,
          sun,radiance,skylight,atmosphere,weather,vec4(control.x,control.y,onTerrain,0),
          controller.ground,vec4(opening,upness,kind,wetMask),sea);
      })());
      return new Map([['P10v_AlpineWeather',draw]]);
    },
  };
}
