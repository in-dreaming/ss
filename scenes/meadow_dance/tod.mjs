import * as THREE from 'three';
import { calibrateSun, loadCairnNormals } from './lighting.mjs';
import { loadTerrainHorizon } from './terrain-horizon.mjs';
import { createPassSolarOrbit, sunRadiusDeg, visibleSolarDisk } from './solar.mjs';

const clamp = THREE.MathUtils.clamp;
const degrees = THREE.MathUtils.radToDeg;

// The photogrammetric camera looks down -Z; all lighting vectors here point
// from the scene towards the sun in the same Y-up world as the dancer.
function sampleAtmosphere(table, elevation) {
  const index = clamp((elevation - table.min) / table.step, 0, table.samples.length - 1);
  const i = Math.floor(index), j = Math.min(i + 1, table.samples.length - 1);
  return table.samples[i].map((v,k) => THREE.MathUtils.lerp(v, table.samples[j][k], index - i));
}

async function loadNormalField(model) {
  const url = new URL('./calibration/' + model.normal.file, import.meta.url);
  const response = await fetch(url);
  if (!response.ok) throw new Error('无法读取垭口场景法线');
  const samples = new Int8Array(await response.arrayBuffer());
  const {width,height} = model.normal;
  if (samples.length !== width * height * 3) throw new Error('垭口场景法线尺寸不符');
  const rgba = new Uint8Array(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    const x = samples[3*i], y = samples[3*i+1], z = samples[3*i+2];
    rgba[4*i] = x + 128;
    rgba[4*i+1] = y + 128;
    rgba[4*i+2] = z + 128;
    // MoGe has no first surface for a ray through the open sky.
    rgba[4*i+3] = x || y || z ? 255 : 0;
  }
  const texture = new THREE.DataTexture(rgba, width, height);
  texture.minFilter = texture.magFilter = THREE.LinearFilter;
  texture.needsUpdate = true;
  return texture;
}

const relief = /* glsl */`
uniform sampler2D passAlbedo, passNormals, rockDetail, originalPlate;
uniform mat3 cameraFrame;
uniform mat4 invProjection;
uniform vec4 rockRect;
uniform vec3 lightDir, directLight, skyLight, atmosphereTint;
uniform highp sampler2DArray terrainHorizon;
uniform sampler2D farMask;
uniform vec3 horizonLayers;
uniform float horizonMaxDeg, solarElevation, flatDisk;
uniform bool terrainEnabled, terrainDiagnostic;
varying vec2 plateUV;

vec3 evaluatePass(float shadowVisibility, bool backdrop) {
  vec2 topUV = vec2(plateUV.x, 1.0 - plateUV.y);
  vec4 field = texture2D(passNormals, topUV);
  // Invalid samples at the skyline contribute zero in decoded normal space.
  vec3 encoded = (field.rgb * 255.0 - 128.0) / 127.0;
  vec3 normal = cameraFrame * (encoded / max(length(encoded), 0.001));
  vec2 tileUV = (topUV - rockRect.xy) / (rockRect.zw - rockRect.xy);
  vec4 detail = texture2D(rockDetail, vec2(tileUV.x, 1.0 - tileUV.y));
  float inTile = step(0., min(tileUV.x,tileUV.y)) * step(max(tileUV.x,tileUV.y),1.);
  vec3 finer = (detail.rgb * 2.0 - 1.0) * vec3(-1.0, 1.0, 1.0);
  finer = cameraFrame * (finer / max(length(finer), 0.001));
  float weight = inTile * detail.a * .66 * smoothstep(-.45,.15,dot(normal,finer));
  normal = mix(normal, finer, weight);
  normal /= max(length(normal), 0.001);
  float disk = flatDisk;
  bool farTerrain = backdrop && (terrainEnabled || terrainDiagnostic) && texture2D(farMask,topUV).r > .5;
  if (farTerrain && terrainEnabled && flatDisk > 0.) {
    float h0 = texture(terrainHorizon,vec3(topUV,horizonLayers.x)).r;
    float h1 = texture(terrainHorizon,vec3(topUV,horizonLayers.y)).r;
    float height = solarElevation - mix(h0,h1,horizonLayers.z) * horizonMaxDeg;
    float x = clamp(height / ${sunRadiusDeg},-1.,1.);
    disk = (acos(-x) + x * sqrt(max(0.,1.-x*x))) / 3.14159265;
  }
  float incidence = max(0.,dot(normal,lightDir)) * shadowVisibility;
  if (terrainDiagnostic) {
    if (!farTerrain) return vec3(0.);
    float litDisk = any(greaterThan(directLight, vec3(0.))) ? disk : 0.;
    return vec3(litDisk,litDisk * incidence,1.);
  }
  // directLight already contains flat-horizon extinction. Replace just that
  // disk factor for a distant receiver, leaving calibrated skylight untouched.
  float terrainVisibility = farTerrain && flatDisk > 0. ? clamp(disk / flatDisk,0.,1.) : 1.;
  vec3 albedo = texture2D(passAlbedo,plateUV).rgb;
  // Irradiance for a diffuse surface under a sky and ground hemisphere.
  // Horizon-facing normals receive both instead of a directional dark edge.
  float hemi = .75 + .25 * normal.y;
  vec3 ground = albedo * (skyLight * hemi + directLight * incidence * terrainVisibility);
  if (field.a >= .999) return ground;

  vec4 ray = invProjection * vec4(plateUV * 2.0 - 1.0,1.0,1.0);
  vec3 worldDir = normalize(cameraFrame * ray.xyz);
  float horizon = pow(1.0 - clamp(worldDir.y,0.0,1.0),3.0);
  // A fixed cloud transmittance pattern comes from the observed sky alone.
  // Its lighting and the underlying sky radiance change with the TOD.
  float cloud = smoothstep(.34,.97,dot(texture2D(originalPlate,plateUV).rgb,vec3(.2126,.7152,.0722)));
  vec3 clearSky = mix(atmosphereTint * vec3(.73,.90,1.26),atmosphereTint * 1.47,horizon);
  float facingSun = max(dot(worldDir,lightDir),0.);
  vec3 sky = mix(clearSky,vec3(dot(atmosphereTint,vec3(.2126,.7152,.0722))) * 1.72,cloud * .67);
  sky += directLight * (.065 * pow(facingSun,10.) + 3.0 * smoothstep(.99990,.99997,facingSun)) * (1.0 - .8*cloud);
  return mix(sky, ground, field.a);
}
`;
const backdropVertex = /* glsl */`
varying vec2 plateUV;
void main() {
  plateUV=uv;
  gl_Position=vec4(position.xy,1.0,1.0);
}
`;
const surfaceVertex = /* glsl */`
#include <common>
#include <shadowmap_pars_vertex>
varying vec2 plateUV;
void main() {
  plateUV = uv;
  vec4 worldPosition = modelMatrix * vec4(position,1.);
  vec4 mvPosition = viewMatrix * worldPosition;
  vec3 transformedNormal = normalMatrix * normal;
  gl_Position = projectionMatrix * mvPosition;
  #include <shadowmap_vertex>
}
`;
const surfaceFragment = /* glsl */`
#include <common>
#include <shadowmap_pars_fragment>
uniform bool receiveShadow;
#include <shadowmask_pars_fragment>
` + relief + `
void main() {
  gl_FragColor = vec4(evaluatePass(getShadowMask(),false),1.);
  if (terrainDiagnostic) return;
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;
const backdropFragment = relief + `
void main() {
  gl_FragColor = vec4(evaluatePass(1.,true),1.);
  if (terrainDiagnostic) return;
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

// Specular IBL contains a low-frequency sky and ground. The punctual sun is
// evaluated by Three's BRDF separately, so its highlight occurs only once.
function makeSkyEnvironment(generator, sky) {
  const w=128, h=64, values=new Uint16Array(w*h*4);
  for(let y=0; y<h; y++) {
    const up = Math.sin(((y+.5)/h-.5)*Math.PI);
    const ground = sky.clone().multiply(new THREE.Color(.25,.21,.16));
    const horizon = sky.clone().multiplyScalar(1.15);
    const zenith = sky.clone().multiply(new THREE.Color(.69,.84,1.15));
    const row = up<0 ? ground.lerp(horizon,Math.exp(6*up)) : horizon.lerp(zenith,Math.sqrt(up));
    for(let x=0;x<w;x++) {
      const i=4*(y*w+x);
      values[i]=THREE.DataUtils.toHalfFloat(row.r); values[i+1]=THREE.DataUtils.toHalfFloat(row.g);
      values[i+2]=THREE.DataUtils.toHalfFloat(row.b); values[i+3]=THREE.DataUtils.toHalfFloat(1);
    }
  }
  const input=new THREE.DataTexture(values,w,h,THREE.RGBAFormat,THREE.HalfFloatType);
  input.mapping=THREE.EquirectangularReflectionMapping; input.colorSpace=THREE.LinearSRGBColorSpace; input.needsUpdate=true;
  const result=generator.fromEquirectangular(input);
  input.dispose();
  return result;
}

export async function createPassTOD({ renderer,scene,calibration,surface,anchor,albedoTexture,originalTexture,normals,exposure }) {
  const { camera, model }=calibration;
  const [normalField,todTable,detail,energy,terrain] = await Promise.all([
    loadNormalField(model),
    fetch(new URL('./calibration/tod-lighting.json',import.meta.url)).then(r=>{if(!r.ok)throw Error('无法读取 ss 大气模型');return r.json();}),
    normals ?? loadCairnNormals(),
    exposure ?? fetch(new URL('./calibration/tod-exposure.json',import.meta.url)).then(r=>{
      if(!r.ok)throw Error('无法读取垭口晨光曝光标定');
      return r.json();
    }),
    loadTerrainHorizon(calibration),
  ]);
  const measured=calibrateSun(calibration);
  const cast = new THREE.Vector3().fromArray(measured.castPerMeter);
  const morning = new THREE.Vector3(-cast.x,1,-cast.z).normalize();
  const solarOrbit = createPassSolarOrbit(morning);
  const { morningHour, sunriseHour, sunsetHour } = solarOrbit;
  const lightingDirection = new THREE.Vector3();
  const directLight = new THREE.Color(), skyLight = new THREE.Color(), tint = new THREE.Color();

  const passUniforms = {
    passAlbedo:{value:albedoTexture}, originalPlate:{value:originalTexture}, passNormals:{value:normalField},
    rockDetail:{value:detail.texture}, rockRect:{value:detail.uvRect},
    cameraFrame:{value:new THREE.Matrix3().setFromMatrix4(camera.matrixWorld)},
    invProjection:{value:camera.projectionMatrixInverse}, lightDir:{value:lightingDirection},
    directLight:{value:directLight}, skyLight:{value:skyLight}, atmosphereTint:{value:tint},
    terrainHorizon:{value:terrain.horizon}, farMask:{value:terrain.farMask}, horizonMaxDeg:{value:terrain.angleMaxDeg},
    horizonLayers:{value:new THREE.Vector3()}, solarElevation:{value:0}, flatDisk:{value:0},
    terrainEnabled:{value:true}, terrainDiagnostic:{value:false},
  };
  const backdropMaterial = new THREE.ShaderMaterial({ uniforms:passUniforms, vertexShader:backdropVertex, fragmentShader:backdropFragment,
    depthTest:false, depthWrite:false });
  const backdrop = new THREE.Mesh(new THREE.PlaneGeometry(2,2),backdropMaterial);
  backdrop.name='Relit distant terrain and sky'; backdrop.userData.passBackdrop=true;
  backdrop.frustumCulled=false; backdrop.renderOrder=-100;
  const terrainMaterial = new THREE.ShaderMaterial({
    uniforms:{...THREE.UniformsUtils.clone(THREE.UniformsLib.lights), ...passUniforms},
    lights:true, vertexShader:surfaceVertex, fragmentShader:surfaceFragment, side:THREE.DoubleSide,
  });
  // The RGB-D surface has one observed side. Both sides block incident light.
  terrainMaterial.shadowSide=THREE.DoubleSide;
  const receiver=new THREE.Mesh(surface.geometry,terrainMaterial);
  receiver.name='Relit visible pass geometry'; receiver.castShadow=true; receiver.receiveShadow=true;
  receiver.renderOrder=-2;

  renderer.shadowMap.enabled=true;
  renderer.shadowMap.type=THREE.PCFShadowMap;
  const sun=new THREE.DirectionalLight(0xffffff,1);
  const sky=new THREE.HemisphereLight(0xffffff,0xffffff,1);
  sun.name='Pass TOD sun'; sky.name='Pass TOD skylight';
  sun.target.position.copy(anchor).add(new THREE.Vector3(.5,.5,0));
  sun.castShadow=true; sun.shadow.mapSize.set(2048,2048);
  Object.assign(sun.shadow.camera,{left:-7.5,right:7.5,bottom:-7.5,top:7.5,near:.2,far:39});
  sun.shadow.camera.updateProjectionMatrix(); sun.shadow.bias=-.00022; sun.shadow.normalBias=.007; sun.shadow.radius=1.5;
  scene.add(backdrop,receiver,sun,sun.target,sky);

  const previousEnvironment=scene.environment, previousIntensity=scene.environmentIntensity, previousBackground=scene.background;
  const generator = new THREE.PMREMGenerator(renderer);
  let environment, environmentKey;
  const state = { mode:'morning', hour:morningHour, morningHour, sunriseHour, sunsetHour,
    shadows:true, terrainShadows:true, original:false, model:todTable.source, exposure:{skyGain:energy.skyGain,sunGain:energy.sunGain} };
  function apply(hour,mode) {
    const { elevation, bearing, direction } = solarOrbit.at(hour);
    lightingDirection.fromArray(direction);
    const atm=sampleAtmosphere(todTable,elevation);
    tint.setRGB(atm[4],atm[5],atm[6]);
    const twilight=THREE.MathUtils.smoothstep(elevation,-12,12);
    const ambientPower=.07 + .5*twilight;
    const luma=Math.max(.015,.2126*tint.r+.7152*tint.g+.0722*tint.b);
    skyLight.copy(tint).multiplyScalar(.52 / luma).lerp(new THREE.Color(.6,.65,.7),.58).multiplyScalar(ambientPower/.57 * energy.skyGain);
    sun.color.setRGB(atm[0],atm[1],atm[2]);
    const diskAboveHorizon=visibleSolarDisk(elevation);
    sun.intensity=mode==='skyOnly' ? 0 : atm[3]*diskAboveHorizon*energy.sunGain;
    const azimuth=THREE.MathUtils.euclideanModulo(degrees(bearing),360);
    const layer=azimuth/360*terrain.layers, first=Math.floor(layer);
    passUniforms.horizonLayers.value.set(first,(first+1)%terrain.layers,layer-first);
    passUniforms.solarElevation.value=elevation;
    passUniforms.flatDisk.value=diskAboveHorizon;
    sun.position.copy(sun.target.position).addScaledVector(lightingDirection,19);
    directLight.copy(sun.color).multiplyScalar(sun.intensity/Math.PI);
    // Match Three's irradiance/pi conversion used for opaque diffuse materials.
    sky.color.copy(skyLight); sky.groundColor.copy(skyLight).multiplyScalar(.5); sky.intensity=Math.PI;
    const key=Math.round(elevation/3);
    if (environmentKey!==key) {
      const next=makeSkyEnvironment(generator,skyLight);
      scene.environment=next.texture; scene.environmentIntensity=.7;
      environment?.dispose(); environment=next; environmentKey=key;
    }
    Object.assign(state,{hour,mode,elevation,azimuth,
      sunDirection:lightingDirection.toArray(),sunIrradiance:directLight.toArray(),skyIrradiance:skyLight.toArray(),
      sunIntensity:sun.intensity,modelSunIntensity:atm[3],sunColor:sun.color.toArray(),fogAmbientColor:tint.toArray()});
  }
  function setMode(mode) {
    if(!['skyOnly','morning','reverse'].includes(mode)) throw new Error('未知垭口光照模式');
    apply(mode==='reverse'?24-morningHour:morningHour,mode);
  }
  function setHour(hour) {
    if(!Number.isFinite(hour)) throw new Error('无效太阳时');
    apply(clamp(hour,0,24),'custom');
  }
  function setVisible(on) {
    state.shadows=Boolean(on);
    sun.shadow.intensity=on?1:0;
    passUniforms.terrainEnabled.value=state.shadows && state.terrainShadows;
  }
  function setTerrainShadows(on) {
    state.terrainShadows=Boolean(on);
    passUniforms.terrainEnabled.value=state.shadows && state.terrainShadows;
  }
  function setTerrainDiagnostic(on) {
    passUniforms.terrainDiagnostic.value=Boolean(on);
  }
  function setOriginal(on) {
    state.original=Boolean(on); backdrop.visible=receiver.visible=!on;
    scene.background=on?originalTexture:null;
  }
  setMode('morning'); setOriginal(false);
  return { sun,sky,receiver,backdrop,calibration:measured,state,setMode,setHour,setVisible,setOriginal,setTerrainShadows,setTerrainDiagnostic,
    projectShadow(point) {
      const y=lightingDirection.y;
      return point.clone().addScaledVector(lightingDirection, -point.y / (Math.abs(y)<1e-6?1e-6:y)).setY(0);
    },
    dispose() {
      scene.remove(backdrop,receiver,sun,sky,sun.target);
      scene.background=previousBackground; scene.environment=previousEnvironment; scene.environmentIntensity=previousIntensity;
      environment?.dispose(); generator.dispose(); normalField.dispose(); detail.texture.dispose();
      terrain.horizon.dispose(); terrain.farMask.dispose();
      backdrop.geometry.dispose(); backdropMaterial.dispose(); terrainMaterial.dispose(); sun.dispose();
    },
  };
}
