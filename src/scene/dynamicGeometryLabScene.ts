/**
 * §7 Dynamic Geometry Motion Contract & GPU-Driven Culling / LOD Lab (`t07_dynamic_geometry_lab`).
 *
 * Self-contained procedural lab (zero external asset downloads) exercising:
 *  - Zone 1 (left foreground): Two multi-bone `SkinnedMesh` Foxes explicitly
 *    SHARING ONE adapted `MeshBasicNodeMaterial` instance with independent
 *    `Skeleton` poses & pause switches (proves zero material-sharing cross-talk).
 *  - Zone 2 (center foreground): 8-target `MorphTargets` mesh (`morphTargetsRelative = true`)
 *    with orthogonal position/normal morphs (equivalent to `MorphStressTest`).
 *  - Zone 3 (right foreground): `InstancedMesh` (12 instances) + `BatchedMesh`
 *    (2 geometries × 4 instances) with stable logical `entityId` tracking and
 *    scriptable compaction / respawn triggers for Reactive history reset.
 *  - Zone 4 (mid/far background): Solid occluder wall + 12 hidden opaque meshes +
 *    8 off-frustum meshes + 72-instance 3-tier LOD (`LOD0/LOD1/LOD2`) GPU-culled
 *    indirect crowd (`P01c_GpuCull` + `drawIndexedIndirect`).
 */
import {
  BatchedMesh,
  Bone,
  BoxGeometry,
  BufferGeometry,
  CylinderGeometry,
  Float32BufferAttribute,
  Group,
  InstancedMesh,
  Matrix4,
  Mesh,
  Quaternion,
  Skeleton,
  SkinnedMesh,
  SphereGeometry,
  TorusGeometry,
  Uint16BufferAttribute,
  Vector3,
  type Material,
} from 'three/webgpu';
import type {
  MeshRenderItem,
  PbrSurfaceDesc,
  ThreePlatformContext,
} from '../platform/three/createPlatform.js';
import type { PipelineMaterialAdapter } from '../render/graph/types.js';
import type { DynamicMotionSystem } from '../render/geometry/motionContract.js';
import type { CrowdInstanceSpec, GpuCullingSystem } from '../render/geometry/gpuCulling.js';

export interface DynamicDemoStatePatch {
  readonly foxAPaused?: boolean;
  readonly foxBPaused?: boolean;
  readonly morphPaused?: boolean;
  readonly instancedPaused?: boolean;
  readonly batchedPaused?: boolean;
  readonly triggerInstancedCompaction?: boolean;
  readonly triggerBatchedRespawn?: boolean;
  readonly resetDemo?: boolean;
}

export interface DynamicLabController {
  readonly items: MeshRenderItem[];
  readonly foxA: SkinnedMesh;
  readonly foxB: SkinnedMesh;
  readonly morphMesh: Mesh;
  readonly instancedMesh: InstancedMesh;
  readonly batchedMesh: BatchedMesh;
  readonly crowdSpecs: readonly CrowdInstanceSpec[];
  step(frameIndex: number, motionSystem: DynamicMotionSystem, cullingSystem: GpuCullingSystem): void;
  applyPatch(patch: DynamicDemoStatePatch, motionSystem: DynamicMotionSystem): void;
  getState(): {
    readonly foxAPaused: boolean;
    readonly foxBPaused: boolean;
    readonly morphPaused: boolean;
    readonly instancedPaused: boolean;
    readonly batchedPaused: boolean;
    readonly foxSharedMaterial: boolean;
    readonly instancedCount: number;
    readonly instancedIds: readonly number[];
    readonly batchedIds: readonly number[];
    readonly compactionTriggerCount: number;
    readonly batchedRespawnCount: number;
  };
}

function makeDesc(
  baseColor: [number, number, number],
  roughness: number,
  metallic = 0,
  extra: Partial<PbrSurfaceDesc> = {},
): PbrSurfaceDesc {
  return {
    baseColor,
    roughness,
    metallic,
    emissive: [0, 0, 0],
    transparent: false,
    implicitGlass: false,
    implicitAlphaMask: false,
    noShadowCast: false,
    map: null,
    normalMap: null,
    metallicRoughnessMap: null,
    emissiveMap: null,
    opacity: 1,
    alphaTest: 0,
    flags: 0,
    ...extra,
  };
}

/**
 * Merge an array of positioned box parts into a single indexed `BufferGeometry`
 * with explicit `skinIndex` (4 × u16) and `skinWeight` (4 × f32) attributes.
 */
function buildSkinnedFoxGeometry(): { geometry: BufferGeometry; rootBone: Bone; bones: Bone[] } {
  // 7-bone hierarchy:
  //  0: pelvis (root)
  //  1: spine -> 2: head
  //  3: tailBase -> 4: tailTip
  //  5: frontLegs
  //  6: hindLegs
  const pelvis = new Bone(); pelvis.name = 'pelvis'; pelvis.position.set(0, 0.56, 0);
  const spine = new Bone(); spine.name = 'spine'; spine.position.set(0, 0.08, 0.28);
  const head = new Bone(); head.name = 'head'; head.position.set(0, 0.22, 0.30);
  const tailBase = new Bone(); tailBase.name = 'tailBase'; tailBase.position.set(0, 0.04, -0.34);
  const tailTip = new Bone(); tailTip.name = 'tailTip'; tailTip.position.set(0, 0.06, -0.32);
  const frontLegs = new Bone(); frontLegs.name = 'frontLegs'; frontLegs.position.set(0, -0.06, 0.28);
  const hindLegs = new Bone(); hindLegs.name = 'hindLegs'; hindLegs.position.set(0, -0.06, -0.26);

  pelvis.add(spine, tailBase, frontLegs, hindLegs);
  spine.add(head);
  tailBase.add(tailTip);
  const bones = [pelvis, spine, head, tailBase, tailTip, frontLegs, hindLegs];

  interface Part {
    readonly geo: BufferGeometry;
    readonly offset: [number, number, number];
    readonly boneA: number;
    readonly boneB: number;
    readonly wA: number;
  }

  const parts: Part[] = [
    // Torso (pelvis + spine)
    { geo: new BoxGeometry(0.42, 0.36, 0.68, 2, 2, 4), offset: [0, 0.60, 0.0], boneA: 0, boneB: 1, wA: 0.55 },
    // Chest / neck (spine)
    { geo: new BoxGeometry(0.36, 0.34, 0.34, 2, 2, 2), offset: [0, 0.72, 0.36], boneA: 1, boneB: 2, wA: 0.75 },
    // Head + snout + ears (head)
    { geo: new BoxGeometry(0.36, 0.32, 0.38, 2, 2, 2), offset: [0, 0.90, 0.58], boneA: 2, boneB: 1, wA: 0.95 },
    { geo: new BoxGeometry(0.18, 0.14, 0.24, 1, 1, 1), offset: [0, 0.84, 0.84], boneA: 2, boneB: 2, wA: 1.0 },
    { geo: new BoxGeometry(0.10, 0.22, 0.08, 1, 1, 1), offset: [-0.12, 1.14, 0.54], boneA: 2, boneB: 2, wA: 1.0 },
    { geo: new BoxGeometry(0.10, 0.22, 0.08, 1, 1, 1), offset: [0.12, 1.14, 0.54], boneA: 2, boneB: 2, wA: 1.0 },
    // Tail (tailBase + tailTip)
    { geo: new BoxGeometry(0.20, 0.20, 0.38, 2, 2, 2), offset: [0, 0.64, -0.48], boneA: 3, boneB: 4, wA: 0.7 },
    { geo: new BoxGeometry(0.24, 0.24, 0.38, 2, 2, 2), offset: [0, 0.70, -0.82], boneA: 4, boneB: 3, wA: 0.9 },
    // 4 legs (frontLegs / hindLegs)
    { geo: new BoxGeometry(0.12, 0.50, 0.14, 1, 2, 1), offset: [-0.15, 0.26, 0.26], boneA: 5, boneB: 0, wA: 0.9 },
    { geo: new BoxGeometry(0.12, 0.50, 0.14, 1, 2, 1), offset: [0.15, 0.26, 0.26], boneA: 5, boneB: 0, wA: 0.9 },
    { geo: new BoxGeometry(0.12, 0.50, 0.14, 1, 2, 1), offset: [-0.15, 0.26, -0.24], boneA: 6, boneB: 0, wA: 0.9 },
    { geo: new BoxGeometry(0.12, 0.50, 0.14, 1, 2, 1), offset: [0.15, 0.26, -0.24], boneA: 6, boneB: 0, wA: 0.9 },
  ];

  const positions: number[] = [];
  const normals: number[] = [];
  const uvs: number[] = [];
  const skinIndices: number[] = [];
  const skinWeights: number[] = [];
  const indices: number[] = [];
  let vertexBase = 0;

  for (const part of parts) {
    const pos = part.geo.getAttribute('position');
    const norm = part.geo.getAttribute('normal');
    const uvAttr = part.geo.getAttribute('uv');
    const idx = part.geo.index;
    const wB = 1 - part.wA;
    for (let i = 0; i < pos.count; i += 1) {
      positions.push(
        pos.getX(i) + part.offset[0],
        pos.getY(i) + part.offset[1],
        pos.getZ(i) + part.offset[2],
      );
      normals.push(norm.getX(i), norm.getY(i), norm.getZ(i));
      uvs.push(uvAttr.getX(i), uvAttr.getY(i));
      skinIndices.push(part.boneA, part.boneB, 0, 0);
      skinWeights.push(part.wA, wB, 0, 0);
    }
    if (idx) {
      for (let i = 0; i < idx.count; i += 1) {
        indices.push(idx.getX(i) + vertexBase);
      }
    }
    vertexBase += pos.count;
    part.geo.dispose();
  }

  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new Float32BufferAttribute(positions, 3));
  geometry.setAttribute('normal', new Float32BufferAttribute(normals, 3));
  geometry.setAttribute('uv', new Float32BufferAttribute(uvs, 2));
  geometry.setAttribute('skinIndex', new Uint16BufferAttribute(skinIndices, 4));
  geometry.setAttribute('skinWeight', new Float32BufferAttribute(skinWeights, 4));
  geometry.setIndex(indices);
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();
  return { geometry, rootBone: pelvis, bones };
}

/** Build an 8-target relative morph sphere (`MorphStressTest` equivalent). */
function buildEightTargetMorphGeometry(): BufferGeometry {
  const geo = new SphereGeometry(0.64, 28, 20);
  const pos = geo.getAttribute('position');
  const norm = geo.getAttribute('normal');
  const vCount = pos.count;
  const morphPositions: Float32BufferAttribute[] = [];
  const morphNormals: Float32BufferAttribute[] = [];

  for (let t = 0; t < 8; t += 1) {
    const dp = new Float32Array(vCount * 3);
    const dn = new Float32Array(vCount * 3);
    for (let i = 0; i < vCount; i += 1) {
      const x = pos.getX(i);
      const y = pos.getY(i);
      const z = pos.getZ(i);
      let dx = 0;
      let dy = 0;
      let dz = 0;
      switch (t) {
        case 0: dx = x * 0.42; dy = -y * 0.14; break;
        case 1: dy = y * 0.42; dx = -x * 0.14; break;
        case 2: dz = z * 0.44; break;
        case 3: dx = Math.sin(y * 5.0) * 0.20; break;
        case 4: dy = Math.sin(x * 5.0) * 0.20; break;
        case 5: {
          const lobe = Math.sin(x * 4.2) * Math.cos(y * 4.2) * 0.22;
          dx = norm.getX(i) * lobe;
          dy = norm.getY(i) * lobe;
          dz = norm.getZ(i) * lobe;
          break;
        }
        case 6: dx = y * 0.28; dz = -x * 0.22; break;
        case 7: {
          const pinch = (Math.abs(x) + Math.abs(y) + Math.abs(z) - 0.85) * 0.26;
          dx = norm.getX(i) * pinch;
          dy = norm.getY(i) * pinch;
          dz = norm.getZ(i) * pinch;
          break;
        }
      }
      dp[i * 3] = dx;
      dp[i * 3 + 1] = dy;
      dp[i * 3 + 2] = dz;
      // Subtle normal delta aligned with displacement
      dn[i * 3] = dx * 0.35;
      dn[i * 3 + 1] = dy * 0.35;
      dn[i * 3 + 2] = dz * 0.35;
    }
    morphPositions.push(new Float32BufferAttribute(dp, 3));
    morphNormals.push(new Float32BufferAttribute(dn, 3));
  }

  geo.morphAttributes['position'] = morphPositions;
  geo.morphAttributes['normal'] = morphNormals;
  geo.morphTargetsRelative = true;
  geo.computeBoundingBox();
  geo.computeBoundingSphere();
  return geo;
}

export function createDynamicGeometryLabScene(
  platform: ThreePlatformContext,
  adapter: PipelineMaterialAdapter<PbrSurfaceDesc>,
): DynamicLabController {
  const items: MeshRenderItem[] = [];
  const root = new Group();
  root.name = 't07_dynamic_geometry_lab';
  platform.scene.add(root);

  const addStaticMesh = (
    id: string,
    geo: BufferGeometry,
    desc: PbrSurfaceDesc,
    pos: [number, number, number],
    rot: [number, number, number] = [0, 0, 0],
  ): Mesh => {
    const adapted = adapter.adaptSurface(desc);
    const mesh = new Mesh(geo, adapted.main as Material);
    mesh.name = id;
    mesh.position.set(pos[0], pos[1], pos[2]);
    mesh.rotation.set(rot[0], rot[1], rot[2]);
    mesh.layers.set(0);
    root.add(mesh);
    items.push({ id, mesh, desc, adapted });
    return mesh;
  };

  // --- Architectural studio enclosure ---
  addStaticMesh(
    't07_floor',
    new BoxGeometry(36, 0.2, 44),
    makeDesc([0.36, 0.38, 0.42], 0.84, 0.04),
    [0, -0.1, -6],
  );
  addStaticMesh(
    't07_backdrop',
    new BoxGeometry(36, 12, 0.4),
    makeDesc([0.22, 0.25, 0.31], 0.90, 0.0),
    [0, 5.8, -24],
  );
  // Subtle foreground pedestals for zones 1, 2, 3
  addStaticMesh(
    't07_pedestal_fox',
    new BoxGeometry(3.2, 0.14, 1.8),
    makeDesc([0.26, 0.28, 0.32], 0.72, 0.1),
    [-2.25, 0.07, 1.0],
  );
  addStaticMesh(
    't07_pedestal_morph',
    new CylinderGeometry(0.95, 1.05, 0.18, 28),
    makeDesc([0.26, 0.28, 0.32], 0.68, 0.12),
    [0.0, 0.09, 1.0],
  );
  addStaticMesh(
    't07_pedestal_instanced',
    new BoxGeometry(3.1, 0.14, 1.8),
    makeDesc([0.26, 0.28, 0.32], 0.72, 0.1),
    [2.55, 0.07, 1.0],
  );

  // --- ZONE 1: Dual SkinnedMesh Foxes SHARING ONE material instance (§7.1.1) ---
  const foxDesc = makeDesc([0.88, 0.44, 0.14], 0.52, 0.04, { flags: 1 });
  const sharedFoxAdapted = adapter.adaptSurface(foxDesc);
  const foxAData = buildSkinnedFoxGeometry();
  const foxBData = buildSkinnedFoxGeometry();

  const foxA = new SkinnedMesh(foxAData.geometry, sharedFoxAdapted.main as Material);
  foxA.name = 't07_fox_a';
  foxA.position.set(-2.95, 0.14, 1.0);
  foxA.rotation.y = 0.55;
  foxA.add(foxAData.rootBone);
  const skelA = new Skeleton(foxAData.bones);
  foxA.bind(skelA);
  foxA.frustumCulled = false;
  root.add(foxA);

  const foxB = new SkinnedMesh(foxBData.geometry, sharedFoxAdapted.main as Material);
  foxB.name = 't07_fox_b';
  foxB.position.set(-1.55, 0.14, 1.0);
  foxB.rotation.y = -0.35;
  foxB.add(foxBData.rootBone);
  const skelB = new Skeleton(foxBData.bones);
  foxB.bind(skelB);
  foxB.frustumCulled = false;
  root.add(foxB);

  // Share the exact same AdaptedMeshMaterials (no-op dispose on foxB so double-dispose never happens)
  items.push({ id: 't07_fox_a', mesh: foxA, desc: foxDesc, adapted: sharedFoxAdapted });
  items.push({
    id: 't07_fox_b',
    mesh: foxB,
    desc: foxDesc,
    adapted: { ...sharedFoxAdapted, dispose() { /* owned by t07_fox_a */ } },
  });

  // --- ZONE 2: 8-Target Morph Mesh (`MorphStressTest` equivalent, §7.1.2) ---
  const morphDesc = makeDesc([0.22, 0.72, 0.86], 0.34, 0.18, { flags: 1 });
  const morphAdapted = adapter.adaptSurface(morphDesc);
  const morphGeo = buildEightTargetMorphGeometry();
  const morphMesh = new Mesh(morphGeo, morphAdapted.main as Material);
  morphMesh.name = 't07_morph_target_8';
  morphMesh.position.set(0.0, 1.08, 1.0);
  morphMesh.morphTargetInfluences = [0, 0, 0, 0, 0, 0, 0, 0];
  morphMesh.frustumCulled = false;
  root.add(morphMesh);
  items.push({ id: 't07_morph_target_8', mesh: morphMesh, desc: morphDesc, adapted: morphAdapted });

  // --- ZONE 3A: InstancedMesh with logical entityId + compaction (§7.1.3) ---
  const instDesc = makeDesc([0.30, 0.80, 0.44], 0.36, 0.32, { flags: 1 });
  const instAdapted = adapter.adaptSurface(instDesc);
  const instGeo = new BoxGeometry(0.28, 0.28, 0.28);
  const INST_MAX = 12;
  const instancedMesh = new InstancedMesh(instGeo, instAdapted.main as Material, INST_MAX);
  instancedMesh.name = 't07_instanced_cubes';
  instancedMesh.frustumCulled = false;
  root.add(instancedMesh);
  items.push({ id: 't07_instanced_cubes', mesh: instancedMesh, desc: instDesc, adapted: instAdapted });

  // --- ZONE 3B: BatchedMesh (2 geometries × 4 instances = 8, §7.1.3) ---
  const batchDesc = makeDesc([0.84, 0.30, 0.62], 0.32, 0.45, { flags: 1 });
  const batchAdapted = adapter.adaptSurface(batchDesc);
  const torusGeo = new TorusGeometry(0.14, 0.055, 10, 20);
  const boxGeo = new BoxGeometry(0.24, 0.24, 0.24);
  const maxVerts = torusGeo.getAttribute('position').count + boxGeo.getAttribute('position').count + 64;
  const maxIdx = (torusGeo.index?.count ?? 0) + (boxGeo.index?.count ?? 0) + 128;
  const batchedMesh = new BatchedMesh(8, maxVerts, maxIdx, batchAdapted.main as Material);
  batchedMesh.name = 't07_batched_props';
  batchedMesh.frustumCulled = false;
  const torusGeoId = batchedMesh.addGeometry(torusGeo);
  const boxGeoId = batchedMesh.addGeometry(boxGeo);
  torusGeo.dispose();
  boxGeo.dispose();
  const batchedHandles: number[] = [];
  for (let i = 0; i < 8; i += 1) {
    batchedHandles.push(batchedMesh.addInstance(i % 2 === 0 ? torusGeoId : boxGeoId));
  }
  root.add(batchedMesh);
  items.push({ id: 't07_batched_props', mesh: batchedMesh, desc: batchDesc, adapted: batchAdapted });

  // --- ZONE 4: §7.2 GPU Culling, Prev-Frame Hi-Z Occluder Wall & Hidden/Offscreen Meshes ---
  // Big solid stone occluder wall spanning x in [-3.4, 3.4], y in [0, 3.4], z = -3.8
  addStaticMesh(
    't07_occluder_wall',
    new BoxGeometry(6.8, 3.4, 0.48),
    makeDesc([0.46, 0.44, 0.40], 0.82, 0.02),
    [0.0, 1.7, -3.8],
  );
  // Decorative side pillars framing the occluder wall
  addStaticMesh(
    't07_pillar_left',
    new BoxGeometry(0.55, 3.8, 0.65),
    makeDesc([0.58, 0.56, 0.52], 0.72, 0.08),
    [-3.6, 1.9, -3.8],
  );
  addStaticMesh(
    't07_pillar_right',
    new BoxGeometry(0.55, 3.8, 0.65),
    makeDesc([0.58, 0.56, 0.52], 0.72, 0.08),
    [3.6, 1.9, -3.8],
  );

  // 12 scene meshes completely hidden behind `t07_occluder_wall` (inside frustum, Hi-Z occluded!)
  const hiddenGeo = new BoxGeometry(0.55, 0.55, 0.55);
  const hiddenDesc = makeDesc([0.92, 0.22, 0.22], 0.5, 0.1);
  for (let i = 0; i < 12; i += 1) {
    const col = i % 4;
    const row = Math.floor(i / 4);
    addStaticMesh(
      `t07_occluded_mesh_${i}`,
      hiddenGeo,
      hiddenDesc,
      [-1.5 + col * 1.0, 0.65 + row * 0.65, -8.8 - (i % 3) * 0.9],
    );
  }

  // 8 scene meshes strictly outside the camera frustum (behind/far-side -> frustum culled!)
  const offGeo = new BoxGeometry(0.7, 0.7, 0.7);
  const offDesc = makeDesc([0.22, 0.44, 0.92], 0.5, 0.1);
  for (let i = 0; i < 8; i += 1) {
    const side = i < 4 ? -1 : 1;
    const k = i % 4;
    addStaticMesh(
      `t07_offscreen_mesh_${i}`,
      offGeo,
      offDesc,
      [side * (14 + k * 1.5), 1.4, 14.0 + k * 1.2],
    );
  }

  // --- ZONE 4B: 72-instance 3-Tier LOD GPU-Culled Indirect Crowd ---
  const crowdSpecs: CrowdInstanceSpec[] = [];
  let cid = 0;
  const pushCrowd = (
    x: number,
    y: number,
    z: number,
    radius: number,
    color: [number, number, number],
    roughness: number,
    metallic: number,
  ): void => {
    const m = new Matrix4().compose(
      new Vector3(x, y, z),
      new Quaternion(),
      new Vector3(radius, radius, radius),
    );
    crowdSpecs.push({
      id: cid++,
      matrix: m,
      prevMatrix: m.clone(),
      radius,
      color,
      roughness,
      metallic,
      lod0Distance: 12.5,
      lod1Distance: 20.0,
      allowOcclusion: true,
    });
  };

  // 16 Near Visible (LOD0: distance ~8–11.5m, flanking left & right of occluder wall)
  for (let i = 0; i < 16; i += 1) {
    const side = i % 2 === 0 ? -1 : 1;
    const idx = Math.floor(i / 2);
    const col = idx % 2;
    const row = Math.floor(idx / 2);
    pushCrowd(
      side * (4.15 + col * 0.85),
      0.55 + row * 0.72,
      -1.2 - col * 0.7,
      0.28,
      [0.95, 0.68, 0.20],
      0.28,
      0.65,
    );
  }
  // 20 Mid Visible (LOD1: distance ~14–18.5m, flanking further back)
  for (let i = 0; i < 20; i += 1) {
    const side = i % 2 === 0 ? -1 : 1;
    const idx = Math.floor(i / 2);
    const col = idx % 2;
    const row = Math.floor(idx / 2);
    pushCrowd(
      side * (4.9 + col * 1.2),
      0.65 + row * 0.82,
      -6.5 - col * 2.2,
      0.36,
      [0.24, 0.78, 0.92],
      0.38,
      0.35,
    );
  }
  // 16 Far Visible (LOD2: distance ~22–26.5m, high arch above the occluder wall)
  for (let i = 0; i < 16; i += 1) {
    const col = i % 8;
    const row = Math.floor(i / 8);
    pushCrowd(
      -5.6 + col * 1.6,
      4.5 + row * 1.25,
      -15.5 - row * 2.4,
      0.46,
      [0.62, 0.44, 0.94],
      0.46,
      0.2,
    );
  }
  // 12 Hidden Behind Occluder Wall (Hi-Z Occluded!)
  for (let i = 0; i < 12; i += 1) {
    const col = i % 4;
    const row = Math.floor(i / 4);
    pushCrowd(
      -1.5 + col * 1.0,
      0.7 + row * 0.65,
      -7.4 - (i % 2) * 0.8,
      0.26,
      [0.95, 0.18, 0.18],
      0.4,
      0.1,
    );
  }
  // 8 Off-Frustum Behind Camera (Frustum Culled!)
  for (let i = 0; i < 8; i += 1) {
    pushCrowd(
      -3.5 + i * 1.0,
      1.6,
      14.5,
      0.35,
      [0.2, 0.9, 0.3],
      0.4,
      0.1,
    );
  }

  // --- Animation & entity-slot state ---
  let foxAPaused = false;
  let foxBPaused = false;
  let morphPaused = false;
  let instancedPaused = false;
  let batchedPaused = false;

  let foxAPhase = 0;
  let foxBPhase = Math.PI * 0.65;
  let morphPhase = 0;
  let instPhase = 0;
  let batchPhase = 0;
  let nextInstEntityId = 1000;
  let nextBatchEntityId = 2000;
  let compactionTriggerCount = 0;
  let batchedRespawnCount = 0;

  let instSlots: Array<{ entityId: number; col: number; row: number }> = [];
  let batchSlots: Array<{ entityId: number; handle: number; col: number; row: number; teleportOffset: number }> = [];

  const resetSlots = (): void => {
    instSlots = [];
    for (let i = 0; i < INST_MAX; i += 1) {
      instSlots.push({ entityId: 100 + i, col: i % 4, row: Math.floor(i / 4) });
    }
    batchSlots = [];
    for (let i = 0; i < batchedHandles.length; i += 1) {
      batchSlots.push({
        entityId: 200 + i,
        handle: batchedHandles[i]!,
        col: i % 2,
        row: Math.floor(i / 2),
        teleportOffset: 0,
      });
    }
  };
  resetSlots();

  const scratchMat = new Matrix4();
  const scratchPos = new Vector3();
  const scratchQuat = new Quaternion();
  const scratchScale = new Vector3(1, 1, 1);

  const poseFox = (bones: Bone[], phase: number): void => {
    // Pelvis bounce + torso sway + head nod + lively tail wag + striding legs
    bones[0]!.position.y = 0.56 + Math.sin(phase * 2.0) * 0.08;
    bones[0]!.rotation.y = Math.sin(phase) * 0.30;
    bones[1]!.rotation.y = Math.sin(phase + 0.5) * 0.34;
    bones[2]!.rotation.x = Math.sin(phase * 1.5) * 0.28;
    bones[2]!.rotation.y = Math.cos(phase) * 0.36;
    bones[3]!.rotation.y = Math.sin(phase * 2.4) * 0.65;
    bones[4]!.rotation.y = Math.sin(phase * 2.4 - 0.6) * 0.72;
    bones[5]!.rotation.x = Math.sin(phase * 2.0) * 0.52;
    bones[6]!.rotation.x = -Math.sin(phase * 2.0) * 0.52;
  };

  const writeInstances = (motionSystem?: DynamicMotionSystem): void => {
    instancedMesh.count = instSlots.length;
    const instIds: number[] = [];
    for (let i = 0; i < instSlots.length; i += 1) {
      const slot = instSlots[i]!;
      instIds.push(slot.entityId);
      const swayX = Math.sin(instPhase + slot.row * 0.7) * 0.28;
      scratchPos.set(1.38 + slot.col * 0.42 + swayX, 0.44 + slot.row * 0.46, 0.92);
      scratchQuat.setFromAxisAngle(new Vector3(0, 1, 0), instPhase * 0.7 + slot.col * 0.4);
      scratchMat.compose(scratchPos, scratchQuat, scratchScale);
      instancedMesh.setMatrixAt(i, scratchMat);
    }
    instancedMesh.instanceMatrix.needsUpdate = true;

    const batchIds: number[] = [];
    for (let i = 0; i < batchSlots.length; i += 1) {
      const slot = batchSlots[i]!;
      batchIds.push(slot.entityId);
      const bobY = Math.sin(batchPhase + slot.col * 1.2 + slot.row * 0.5) * 0.24;
      scratchPos.set(
        3.22 + slot.col * 0.42 + slot.teleportOffset,
        0.42 + slot.row * 0.42 + bobY,
        0.92,
      );
      scratchQuat.setFromAxisAngle(new Vector3(1, 0.6, 0).normalize(), batchPhase * 0.8 + i * 0.5);
      scratchMat.compose(scratchPos, scratchQuat, scratchScale);
      batchedMesh.setMatrixAt(slot.handle, scratchMat);
    }

    if (motionSystem) {
      motionSystem.setInstanceIds(instancedMesh, instIds);
      motionSystem.setInstanceIds(batchedMesh, batchIds);
    }
  };

  // Initial pose at frame 0
  poseFox(foxAData.bones, foxAPhase);
  poseFox(foxBData.bones, foxBPhase);
  writeInstances();

  return {
    items,
    foxA,
    foxB,
    morphMesh,
    instancedMesh,
    batchedMesh,
    crowdSpecs,
    step(_frameIndex, motionSystem, _cullingSystem) {
      const dt = 0.14;
      if (!foxAPaused) foxAPhase += dt;
      if (!foxBPaused) foxBPhase += dt * 1.15;
      if (!morphPaused) morphPhase += dt * 1.3;
      if (!instancedPaused) instPhase += dt * 1.1;
      if (!batchedPaused) batchPhase += dt * 1.25;

      poseFox(foxAData.bones, foxAPhase);
      poseFox(foxBData.bones, foxBPhase);

      const inf = morphMesh.morphTargetInfluences!;
      for (let t = 0; t < 8; t += 1) {
        inf[t] = 0.5 + 0.5 * Math.sin(morphPhase * (0.9 + t * 0.17) + t * 0.82);
      }

      writeInstances(motionSystem);
    },
    applyPatch(patch, motionSystem) {
      if (patch.resetDemo) {
        foxAPaused = false;
        foxBPaused = false;
        morphPaused = false;
        instancedPaused = false;
        batchedPaused = false;
        foxAPhase = 0;
        foxBPhase = Math.PI * 0.65;
        morphPhase = 0;
        instPhase = 0;
        batchPhase = 0;
        resetSlots();
      }
      if (patch.foxAPaused !== undefined) foxAPaused = patch.foxAPaused;
      if (patch.foxBPaused !== undefined) foxBPaused = patch.foxBPaused;
      if (patch.morphPaused !== undefined) morphPaused = patch.morphPaused;
      if (patch.instancedPaused !== undefined) instancedPaused = patch.instancedPaused;
      if (patch.batchedPaused !== undefined) batchedPaused = patch.batchedPaused;

      if (patch.triggerInstancedCompaction) {
        // Delete mid-array slot #2, compact remaining slots down by 1 (preserving their
        // logical entityIds!), and append a newly spawned entityId at the tail slot so
        // the GPU sees: survivors -> smooth true velocity, new spawn -> 0 velocity + Reactive!
        compactionTriggerCount += 1;
        const removed = instSlots.splice(2, 1)[0]!;
        instSlots.push({
          entityId: ++nextInstEntityId,
          col: removed.col,
          row: removed.row,
        });
        writeInstances(motionSystem);
      }

      if (patch.triggerBatchedRespawn) {
        // Reassign handle #2 to a fresh entityId and teleport its X offset -> triggers
        // Reactive reset (G3 = 0, VelocityBuffer.b = 1) with zero ghost trail.
        batchedRespawnCount += 1;
        const target = batchSlots[2]!;
        target.entityId = ++nextBatchEntityId;
        target.teleportOffset = target.teleportOffset === 0 ? 0.24 : 0;
        writeInstances(motionSystem);
      }
    },
    getState() {
      return {
        foxAPaused,
        foxBPaused,
        morphPaused,
        instancedPaused,
        batchedPaused,
        foxSharedMaterial: foxA.material === foxB.material,
        instancedCount: instSlots.length,
        instancedIds: instSlots.map((s) => s.entityId),
        batchedIds: batchSlots.map((s) => s.entityId),
        compactionTriggerCount,
        batchedRespawnCount,
      };
    },
  };
}
