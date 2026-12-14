import {
  BufferAttribute, DataTexture, DoubleSide, FloatType, Group, LinearFilter, Material,
  Mesh, MeshStandardMaterial, NearestFilter, PerspectiveCamera, RedFormat, RGBAFormat,
  SRGBColorSpace, TextureLoader, Vector3, WebGPUCoordinateSystem,
  type BufferGeometry, type DataArrayTexture, type InstancedMesh,
} from 'three/webgpu';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import type { CameraSample } from '../core/InputSource.js';
import type { MeshRenderItem, PbrSurfaceDesc } from '../platform/three/createPlatform.js';
import type { PipelineMaterialAdapter } from '../render/graph/types.js';
import { extractGltfSurfaceDesc } from './materialHeuristics.js';
import { createPassVegetation } from './passVegetation.js';
import { createPassNormals } from './passNormals.js';
import { createPassSnowExposure } from './passSnowExposure.js';
import { createPassSnowVolume } from './passSnowVolume.js';

const base = '/scenes/meadow_dance/';
interface Model {
  width: number; height: number; fx: number; fy: number; cx: number; cy: number;
  depth: {width: number; height: number; file: string};
  normal: {width: number; height: number; file: string};
}
interface Calibration {
  model: Model;
  camera: PerspectiveCamera;
  depthZ: Float32Array;
  groundAt(u: number, v: number): Vector3 | null;
}
export type PonytailMode = 'rigid' | 'tinyNeDO';
export type PassCostume = 'feitian' | 'diaochan-dw8';

interface Dancer {
  group: Group;
  headSocket: Group;
  dancerHead: 'aera' | 'eve';
  readonly costume: PassCostume;
  readonly clothMode: string;
  readonly hairMode: PonytailMode;
  setHairMode(mode: PonytailMode): void;
  skirt: Mesh;
  duration: number; frameTime: number; frameCount: number;
  apply(seconds: number): void;
  dispose(): void;
}
interface SourceSurface {
  geometry: BufferGeometry;
  statistics: { triangles: number; nearLimit: number };
  dispose(): void;
}
interface SourceHorizon {
  horizon: DataArrayTexture; farMask: DataTexture; layers: number; angleMaxDeg: number;
}

// These shared ES modules resolve their own binary resources relative to their original
// URLs. The static host and the main Vite entry both serve the same dance and cloth caches.
function sceneModule<T>(name: string): Promise<T> {
  return import(/* @vite-ignore */ base + name);
}

export async function loadPassAssets(adapter: PipelineMaterialAdapter<PbrSurfaceDesc>, dancerHead: Dancer['dancerHead'] = 'aera', costume: PassCostume = 'feitian') {
  const loader = new TextureLoader();
  const [albedo, skyPlate, cameraLib, surfaceLib, danceLib, lightLib, horizonLib, terrain] = await Promise.all([
    loader.loadAsync(base + 'backgrounds/mani-pass-albedo.jpg'),
    loader.loadAsync(base + 'backgrounds/mani-pass-valley.jpg'),
    sceneModule<{ loadPassCalibration(image: HTMLImageElement): Promise<Calibration> }>('camera.mjs'),
    sceneModule<{ buildPassSurface(c: Calibration, d: Float32Array, w: number, h: number): SourceSurface }>('surface.mjs'),
    sceneModule<{ loadDancer(options: {dancerHead: Dancer['dancerHead']; hairMode: PonytailMode; costume: PassCostume}): Promise<Dancer> }>('dancer.mjs'),
    sceneModule<{ calibrateSun(c: Calibration): {castPerMeter: [number, number, number]} }>('lighting.mjs'),
    sceneModule<{ loadTerrainHorizon(c: Calibration): Promise<SourceHorizon> }>('terrain-horizon.mjs'),
    new GLTFLoader().loadAsync(base + 'calibration/terrain-relief.glb'),
  ]);
  const calibration = await cameraLib.loadPassCalibration(skyPlate.image);
  const { model, depthZ } = calibration;
  if (albedo.image.naturalWidth !== model.width || albedo.image.naturalHeight !== model.height) {
    throw Error('去光照底图尺寸与相机标定不符');
  }
  // One top-left UV convention for the G-buffer and all HDR weather lookups.
  for (const t of [albedo, skyPlate]) {
    t.flipY = false;
    t.colorSpace = SRGBColorSpace;
    t.needsUpdate = true;
  }
  const near = surfaceLib.buildPassSurface(calibration, depthZ, model.depth.width, model.depth.height);
  const [dancer, skyHorizon, normals, vegetation, cairn] = await Promise.all([
    danceLib.loadDancer({dancerHead, hairMode: dancerHead === 'eve' ? 'tinyNeDO' : 'rigid', costume}), horizonLib.loadTerrainHorizon(calibration),
    createPassNormals(base, model.normal, calibration.camera),
    createPassVegetation(base, calibration, near, albedo.image),
    fetch(base+'perception/cairn-region.json').then(async response => {
      if (!response.ok) throw Error('无法读取玛尼堆范围');
      return response.json() as Promise<{referenceSize:[number,number];outline:[number,number][]}>;
    }),
  ]);
  const {texture: snowExposure, cairnVertices} = createPassSnowExposure(near, model.depth.width, model.depth.height, normals.sample, cairn);
  const snowCapGeometry = createPassSnowVolume(near.geometry, snowExposure, cairnVertices, calibration.camera);
  skyHorizon.farMask.dispose();
  const camera = new PerspectiveCamera();
  camera.copy(calibration.camera);
  camera.far = 512;
  camera.coordinateSystem = WebGPUCoordinateSystem;
  camera.projectionMatrix.makePerspective(
    -model.cx * camera.near / model.fx, (model.width - model.cx) * camera.near / model.fx,
    model.cy * camera.near / model.fy, -(model.height - model.cy) * camera.near / model.fy,
    camera.near, camera.far, camera.coordinateSystem);
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
  camera.updateMatrixWorld(true);
  const cameraSample: CameraSample = {
    position: camera.position.toArray(),
    target: camera.getWorldDirection(new Vector3()).add(camera.position).toArray(),
    fovDegrees: camera.fov, near: camera.near, far: camera.far,
  };
  const depth = new DataTexture(depthZ, model.depth.width, model.depth.height, RedFormat, FloatType);
  depth.minFilter = depth.magFilter = NearestFilter;
  depth.needsUpdate = true;
  const group = new Group();
  group.name = 'Calibrated alpine pass';
  const surfaceMaterial = new MeshStandardMaterial({ map: albedo, roughness: .84, side: DoubleSide });
  surfaceMaterial.name = 'Pass registered diffuse reflectance';
  const nearMesh = new Mesh(near.geometry, surfaceMaterial);
  nearMesh.name = 'Near pass and engraved cairn';
  group.add(nearMesh, terrain.scene, dancer.group, vegetation.group, snowCapGeometry.mesh);
  const normal = normals.texture;
  normal.minFilter = normal.magFilter = LinearFilter;
  const uv = near.geometry.getAttribute('uv');
  for (let i = 0; i < uv.count; i++) uv.setY(i, 1 - uv.getY(i));
  uv.needsUpdate = true;
  const projection = new Vector3();
  let projectionErrorPx = 0, farTriangles = 0;
  const oldTerrainMaterials = new Set<Material>();
  function prepareSurface(mesh: Mesh) {
    const geometry = mesh.geometry, pos = geometry.getAttribute('position'), tex = geometry.getAttribute('uv');
    const directions = new Float32Array(pos.count * 3);
    if (!geometry.hasAttribute('normal')) geometry.computeVertexNormals();
    const original = geometry.getAttribute('normal');
    for (let i = 0; i < pos.count; i++) {
      const u = tex.getX(i), v = tex.getY(i);
      projection.fromBufferAttribute(pos, i).project(camera);
      projectionErrorPx = Math.max(projectionErrorPx, Math.hypot(
        (.5 + .5 * projection.x - u) * model.width, (.5 - .5 * projection.y - v) * model.height));
      if (!normals.sample(u, v, projection)) projection.fromBufferAttribute(original, i);
      projection.toArray(directions, 3 * i);
    }
    geometry.setAttribute('normal', new BufferAttribute(directions, 3));
    mesh.castShadow = mesh.receiveShadow = true;
    mesh.userData['passTerrain'] = true;
  }
  prepareSurface(nearMesh);
  terrain.scene.traverse(child => {
    const m = child as Mesh;
    if (!m.isMesh) return;
    for (const mat of Array.isArray(m.material) ? m.material : [m.material]) oldTerrainMaterials.add(mat);
    m.material = surfaceMaterial;
    m.name = 'Reconstructed snow peaks and glacial valley';
    farTriangles += (m.geometry.index?.count ?? m.geometry.getAttribute('position').count) / 3;
    prepareSurface(m);
  });
  for (const m of oldTerrainMaterials) m.dispose();
  if (projectionErrorPx > .01 || !farTriangles) throw Error('粗地形与垭口相机配准失败');
  const anchor = calibration.groundAt(.475, .85);
  if (!anchor) throw Error('垭口舞台缺少标定支撑点');
  dancer.group.rotation.y = .24;
  const pathMiddle = new Vector3(.939, 0, .232).applyQuaternion(dancer.group.quaternion);
  dancer.group.position.copy(anchor).sub(pathMiddle);
  dancer.apply(0);
  const cast = lightLib.calibrateSun(calibration).castPerMeter;
  const sunDirection = new Vector3(-cast[0], 1, -cast[2]).normalize();
  const items: MeshRenderItem[] = [];
  const originals = new Map<Mesh, Material>();
  let snowTerrainDesc: PbrSurfaceDesc | undefined, snowFoliageDesc: PbrSurfaceDesc | undefined, snowCapDesc: PbrSurfaceDesc | undefined;
  group.traverseVisible(node => {
    const mesh = node as Mesh;
    if (!mesh.isMesh) return;
    if (Array.isArray(mesh.material)) throw Error('垭口多材质网格需要拆分为独立绘制组 ' + mesh.name);
    const raw = mesh.material;
    originals.set(mesh, raw);
    const desc: PbrSurfaceDesc = {
      ...extractGltfSurfaceDesc(raw, !mesh.castShadow),
      ...(mesh.userData['passTerrain'] ? { materialRecordTag: 'alpine-terrain' } : {}),
      ...(mesh === snowCapGeometry.mesh ? { materialRecordTag: 'alpine-snow-volume' } : {}),
      vertexColors: raw.vertexColors && mesh.geometry.hasAttribute('color'),
      instanceColors: Boolean((mesh as InstancedMesh).instanceColor),
      thinDiffuseTransmission: mesh.parent === vegetation.group ? .35 : 0,
    };
    if (mesh.userData['passTerrain']) snowTerrainDesc=desc;
    if (mesh.parent === vegetation.group) snowFoliageDesc=desc;
    if (mesh === snowCapGeometry.mesh) snowCapDesc=desc;
    const adapted = adapter.adaptSurface(desc);
    mesh.material = adapted.main as Material;
    mesh.layers.set(desc.transparent ? 1 : 0);
    items.push({ id: mesh.name || mesh.uuid, mesh, desc, adapted });
  });
  if (!snowTerrainDesc || !snowFoliageDesc || !snowCapDesc) throw Error('积雪表面未绑定到垭口地形、植被与雪层');
  group.updateMatrixWorld(true);
  let currentPose = 0;
  function seek(seconds: number) {
    const t = Math.min(dancer.duration, Math.max(0, seconds));
    if (t !== currentPose) dancer.apply(t);
    currentPose = t;
  }
  return {
    group, items, camera, cameraSample, anchor, depth, albedo, normal, skyPlate, sunDirection,
    snowExposure, snowCapGeometry, updateSnowDepth: snowCapGeometry.update, snowCapDesc: snowCapDesc as PbrSurfaceDesc,
    snowTerrainDesc: snowTerrainDesc as PbrSurfaceDesc, snowFoliageDesc: snowFoliageDesc as PbrSurfaceDesc,
    terrainHorizon: skyHorizon.horizon, terrainLayers: skyHorizon.layers,
    horizonMaxDeg: skyHorizon.angleMaxDeg, horizonMinDepth: near.statistics.nearLimit,
    duration: dancer.duration, frameTime: dancer.frameTime, frameCount: dancer.frameCount,
    dancer, seek, apply: seek, projectionErrorPx, nearTriangles: near.statistics.triangles, farTriangles,
    vegetationInstances: vegetation.instances, updateWind: vegetation.updateWind,
    dispose() {
      group.removeFromParent();
      for (const item of items) {
        item.mesh.material = originals.get(item.mesh)!;
        item.adapted.dispose();
      }
      dancer.dispose();
      vegetation.dispose();
      snowCapGeometry.dispose();
      near.dispose();
      terrain.scene.traverse(o => { const m = o as Mesh; if (m.isMesh) m.geometry.dispose(); });
      surfaceMaterial.dispose();
      for (const t of [albedo, skyPlate, depth, normal, skyHorizon.horizon, snowExposure]) t.dispose();
    },
  };
}

export type PassAssets = Awaited<ReturnType<typeof loadPassAssets>>;
