/**
 * §7.2 GPU-Driven Compute Frustum Culling, Previous-Frame Reprojected
 * `ConservativeHiZ` Occlusion Culling, Distance LOD Selection & `drawIndirect`.
 *
 * Zero mesh shaders, zero non-standard extensions, zero CPU readback in the
 * frame loop:
 *  1. Scene-wide opaque meshes (Bistro / San Miguel / Sponza / T07):
 *     Compute pass `P01c_GpuCull` tests every opaque mesh's world sphere/AABB
 *     against the 6 WebGPU [0,1] frustum planes and previous-frame 6-level
 *     `ConservativeHiZ` pyramid (`mip0..mip5`), writing `instanceCount = 0 | N`
 *     directly into a 20-byte-stride `IndirectStorageBufferAttribute` consumed
 *     by hardware `drawIndexedIndirect` / `drawIndirect` in `P02_GBuffer`.
 *     `P01_Shadow` runs without main-camera indirect args so off-screen objects
 *     never drop their shadows.
 *  2. Multi-LOD GPU-culled instanced crowd (`LOD0 / LOD1 / LOD2`):
 *     One compute pass performs frustum culling + prev-frame `ConservativeHiZ`
 *     occlusion culling + distance LOD selection (`dist * lodBias`) with atomic
 *     stream compaction into 3 per-LOD visible-ID buffers and 3 `drawIndexedIndirect`
 *     commands (`3 * 5 u32 = 60 B`), rendered into `P02_GBuffer` (4-MRT with exact
 *     previous-frame motion into `G3.rg`) and `sceneDepth`.
 */
import {
  Box3,
  BufferGeometry,
  DoubleSide,
  IcosahedronGeometry,
  Matrix4,
  Mesh,
  MeshBasicNodeMaterial,
  NoBlending,
  OctahedronGeometry,
  Scene,
  Sphere,
  SphereGeometry,
  Vector2,
  Vector3,
  Vector4,
  type BatchedMesh,
  type InstancedMesh,
  type Material,
  type SkinnedMesh,
  type WebGPURenderer,
} from 'three/webgpu';
import {
  Fn,
  If,
  IndirectStorageBufferAttribute,
  StorageBufferAttribute,
  abs,
  asComputeRenderer,
  assignMaterialNodes,
  atomicAdd,
  atomicStore,
  batchIndirectIndex,
  bitOr,
  cameraProjectionMatrix,
  cameraViewMatrix,
  ceil,
  clamp,
  disposeStorageAttributes,
  dot,
  dotMatrixRows,
  float,
  floor,
  instanceIndex,
  length,
  log2,
  mat4,
  max,
  min,
  mrt,
  normalGeometry,
  normalize,
  positionGeometry,
  positionLocal,
  select,
  shiftLeft,
  step,
  storage,
  textureLevel,
  uint,
  uniform,
  uvec4,
  varying,
  vec2,
  vec3,
  vec4,
  type TslNode,
  type TslStorageAttribute,
  type TslStorageNode,
  type TslUniform,
} from '../../platform/three/tsl.js';
import type { MeshRenderItem } from '../../platform/three/createPlatform.js';
import {
  octEncode,
  packG1Meta,
} from '../materials/octNormal.js';
import {
  HIZ_MIP_LEVELS,
  type HiZCell,
  type HiZMipDimension,
} from '../reflection/hizPyramid.js';
import type { RenderSession } from '../session/RenderSession.js';

export const MAX_CULLED_MESHES = 2048;
export const MAX_CROWD_INSTANCES = 512;
export const MAX_BATCHED_SUB_INSTANCES = 1024;
/** Reserved Visibility Buffer `drawId` (`14-bit` field in `rg32uint.r`) for GPU-culled indirect crowd instances. */
export const CROWD_VIS_DRAW_ID = 16383;
export const GPU_CULL_STATS_WORDS = 16;

export interface CrowdInstanceSpec {
  readonly id: number;
  readonly matrix: Matrix4;
  readonly prevMatrix?: Matrix4 | undefined;
  readonly radius: number;
  readonly color: readonly [number, number, number];
  readonly roughness: number;
  readonly metallic: number;
  readonly lod0Distance: number;
  readonly lod1Distance: number;
  readonly allowOcclusion?: boolean | undefined;
}

export interface GpuCullingStats {
  readonly enabled: boolean;
  readonly frustumCulling: boolean;
  readonly occlusionCulling: boolean;
  readonly lodEnabled: boolean;
  readonly lodBias: number;
  readonly hizValid: boolean;
  readonly meshTotal: number;
  readonly meshVisible: number;
  readonly meshCulledFrustum: number;
  readonly meshCulledOcclusion: number;
  readonly crowdTotal: number;
  readonly crowdVisible: number;
  readonly crowdCulledFrustum: number;
  readonly crowdCulledOcclusion: number;
  /** §14.5 BatchedMesh per-sub-instance GPU frustum + Hi-Z occlusion culling stats. */
  readonly batchedTotal?: number;
  readonly batchedVisible?: number;
  readonly batchedCulledFrustum?: number;
  readonly batchedCulledOcclusion?: number;
  readonly lod0Count: number;
  readonly lod1Count: number;
  readonly lod2Count: number;
  readonly dispatchCount: number;
  readonly lodIndirectArgs: readonly [
    readonly [number, number, number, number, number],
    readonly [number, number, number, number, number],
    readonly [number, number, number, number, number],
  ];
}

// ---------------------------------------------------------------------------
// Pure CPU Mathematical Oracles (unit-tested in `chapter7.test.ts`)
// ---------------------------------------------------------------------------

/** Returns `true` if a world bounding sphere intersects or lies inside all 6 frustum planes. */
export function testSphereFrustumCpu(
  planes: readonly Vector4[],
  cx: number,
  cy: number,
  cz: number,
  radius: number,
): boolean {
  for (let i = 0; i < planes.length; i += 1) {
    const p = planes[i]!;
    const dist = p.x * cx + p.y * cy + p.z * cz + p.w;
    if (dist < -radius) return false;
  }
  return true;
}

/**
 * Pure helper: returns true when toggling culling or occlusion culling from OFF -> ON,
 * in which case previous-frame `ConservativeHiZ` may be stale and must be invalidated.
 */
export function shouldInvalidateHiZOnToggle(
  prevEnabled: boolean,
  prevOcclusion: boolean,
  nextEnabled: boolean,
  nextOcclusion: boolean,
): boolean {
  return (!prevEnabled && nextEnabled) || (!prevOcclusion && nextOcclusion);
}

/** CPU oracle for distance-based 3-tier LOD selection. */
export function selectDistanceLodCpu(
  distance: number,
  lodBias: number,
  lod0Distance: number,
  lod1Distance: number,
  lodEnabled: boolean,
): 0 | 1 | 2 {
  if (!lodEnabled) return 0;
  const d = Math.max(0, distance) * Math.max(0.25, lodBias);
  if (d < lod0Distance) return 0;
  if (d < lod1Distance) return 1;
  return 2;
}

export interface HiZOcclusionOracleResult {
  readonly occluded: boolean;
  readonly mipLevel: number;
  readonly minZ: number;
  readonly occluderMaxZ: number;
}

/**
 * Pure CPU oracle of conservative previous-frame Hi-Z occlusion culling.
 * Mirrors the exact WGSL kernel used in `P01c_GpuCull`.
 */
export function testHiZOcclusionCpu(params: {
  readonly prevWorldToClip: Matrix4;
  readonly prevViewRow2: Vector4;
  readonly prevCamWorldPos: Vector3;
  readonly nearPlane: number;
  readonly mips: readonly (readonly HiZCell[])[];
  readonly dims: readonly HiZMipDimension[];
  readonly center: Vector3;
  readonly halfExtents: Vector3;
  readonly radius: number;
}): HiZOcclusionOracleResult {
  const {
    prevWorldToClip,
    prevViewRow2,
    prevCamWorldPos,
    nearPlane,
    mips,
    dims,
    center,
    halfExtents,
    radius,
  } = params;

  if (center.distanceTo(prevCamWorldPos) <= radius * 1.15) {
    return { occluded: false, mipLevel: 0, minZ: 0, occluderMaxZ: 0 };
  }

  const prevCenterZ = -(
    prevViewRow2.x * center.x
    + prevViewRow2.y * center.y
    + prevViewRow2.z * center.z
    + prevViewRow2.w
  );
  const minZ = prevCenterZ - radius;
  if (minZ <= nearPlane * 1.5) {
    return { occluded: false, mipLevel: 0, minZ, occluderMaxZ: 0 };
  }

  let minU = 1e9;
  let maxU = -1e9;
  let minV = 1e9;
  let maxV = -1e9;
  for (let ix = -1; ix <= 1; ix += 2) {
    for (let iy = -1; iy <= 1; iy += 2) {
      for (let iz = -1; iz <= 1; iz += 2) {
        const c = new Vector4(
          center.x + ix * halfExtents.x,
          center.y + iy * halfExtents.y,
          center.z + iz * halfExtents.z,
          1,
        ).applyMatrix4(prevWorldToClip);
        if (c.w <= 1e-3) {
          return { occluded: false, mipLevel: 0, minZ, occluderMaxZ: 0 };
        }
        const u = (c.x / c.w) * 0.5 + 0.5;
        const v = 0.5 - (c.y / c.w) * 0.5;
        if (u < minU) minU = u;
        if (u > maxU) maxU = u;
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
      }
    }
  }

  if (minU < 0.01 || maxU > 0.99 || minV < 0.01 || maxV > 0.99) {
    return { occluded: false, mipLevel: 0, minZ, occluderMaxZ: 0 };
  }

  const d0 = dims[0]!;
  // Pad projected AABB by 1 mip0 texel for camera-motion / grazing silhouette safety.
  const padU = 1 / Math.max(1, d0.width);
  const padV = 1 / Math.max(1, d0.height);
  const pMinU = Math.max(0.0005, minU - padU);
  const pMaxU = Math.min(0.9995, maxU + padU);
  const pMinV = Math.max(0.0005, minV - padV);
  const pMaxV = Math.min(0.9995, maxV + padV);

  const rectPx = Math.max((pMaxU - pMinU) * d0.width, (pMaxV - pMinV) * d0.height);
  let mipLevel = Math.max(0, Math.ceil(Math.log2(Math.max(rectPx, 1))));
  if (mipLevel >= dims.length) {
    // Footprint exceeds what 4 corner taps at the coarsest mip can conservatively cover.
    return { occluded: false, mipLevel: dims.length - 1, minZ, occluderMaxZ: 0 };
  }
  let md = dims[mipLevel]!;
  let ix0 = Math.max(0, Math.min(md.width - 1, Math.floor(pMinU * md.width)));
  let ix1 = Math.max(0, Math.min(md.width - 1, Math.floor(pMaxU * md.width)));
  let iy0 = Math.max(0, Math.min(md.height - 1, Math.floor(pMinV * md.height)));
  let iy1 = Math.max(0, Math.min(md.height - 1, Math.floor(pMaxV * md.height)));
  if (ix1 - ix0 > 1 || iy1 - iy0 > 1) {
    mipLevel += 1;
    if (mipLevel >= dims.length) {
      return { occluded: false, mipLevel: dims.length - 1, minZ, occluderMaxZ: 0 };
    }
    md = dims[mipLevel]!;
    ix0 = Math.max(0, Math.min(md.width - 1, Math.floor(pMinU * md.width)));
    ix1 = Math.max(0, Math.min(md.width - 1, Math.floor(pMaxU * md.width)));
    iy0 = Math.max(0, Math.min(md.height - 1, Math.floor(pMinV * md.height)));
    iy1 = Math.max(0, Math.min(md.height - 1, Math.floor(pMaxV * md.height)));
    if (ix1 - ix0 > 1 || iy1 - iy0 > 1) {
      return { occluded: false, mipLevel, minZ, occluderMaxZ: 0 };
    }
  }
  const mip = mips[mipLevel]!;
  const s00 = mip[iy0 * md.width + ix0]!;
  const s10 = mip[iy0 * md.width + ix1]!;
  const s01 = mip[iy1 * md.width + ix0]!;
  const s11 = mip[iy1 * md.width + ix1]!;

  // Require 100% solid geometry coverage (tri-state 1.0) in all 4 corner cells so
  // mixed sky+pillar blocks (0.75) NEVER falsely occlude background geometry.
  const allSolid = Math.min(s00.hasGeometry, s10.hasGeometry, s01.hasGeometry, s11.hasGeometry);
  const occluderMaxZ = Math.max(s00.maxZ, s10.maxZ, s01.maxZ, s11.maxZ);
  const bias = Math.max(0.2, minZ * 0.035);
  const occluded = allSolid > 0.95 && occluderMaxZ > 1e-3 && minZ > occluderMaxZ + bias;
  return { occluded, mipLevel, minZ, occluderMaxZ };
}

// ---------------------------------------------------------------------------
// Internal Scene Mesh Entry
// ---------------------------------------------------------------------------

interface CulledSceneMeshEntry {
  readonly mesh: Mesh;
  readonly slot: number;
  readonly originalGeometry: BufferGeometry;
  readonly indirectGeometry: BufferGeometry;
  readonly originalFrustumCulled: boolean;
  readonly isDynamic: boolean;
  readonly isInstanced: boolean;
  readonly allowOcclusion: boolean;
  readonly baseLocalBox: Box3;
  readonly localBox: Box3;
  readonly localSphere: Sphere;
  readonly drawCount: number;
  baseInstanceCount: number;
  readonly firstIndex: number;
}

function createZeroCopyGeometryAlias(src: BufferGeometry): BufferGeometry {
  const alias = new BufferGeometry();
  alias.attributes = src.attributes;
  alias.index = src.index;
  alias.morphAttributes = src.morphAttributes;
  alias.morphTargetsRelative = src.morphTargetsRelative;
  alias.groups = src.groups;
  alias.drawRange = { ...src.drawRange };
  alias.boundingBox = src.boundingBox;
  alias.boundingSphere = src.boundingSphere;
  alias.userData = src.userData;
  return alias;
}

function writeMat4(dst: Float32Array, slot: number, m: Matrix4): void {
  const base = slot * 16;
  const e = m.elements;
  for (let i = 0; i < 16; i += 1) dst[base + i] = e[i]!;
}

// ---------------------------------------------------------------------------
// GpuCullingSystem (owned by RenderSession)
// ---------------------------------------------------------------------------

/**
 * §14.5 Vertex-stage TSL `positionNode` that directly consumes GPU
 * `cullBatchedKernel` (`batchedVisibleRead`, covering BOTH 6-plane frustum
 * AND previous-frame Conservative Hi-Z occlusion!) on `BatchedMesh` draws
 * with zero overhead on non-batched meshes.
 */
export function buildBatchedGpuCullPositionNode(session?: RenderSession): TslNode {
  return Fn((builder) => {
    const maybeBatched = builder.object as { isBatchedMesh?: boolean } | undefined;
    if (!maybeBatched?.isBatchedMesh || !session?.gpuCulling) {
      return positionLocal;
    }
    const baseSlot = uniform(0).onObjectUpdate((frame, self) => {
      const ud = (frame.object as { userData?: Record<string, unknown> })?.userData;
      self.value = typeof ud?.['enjinBatchedCullBase'] === 'number' ? ud['enjinBatchedCullBase'] : 0;
    });
    const active = session.gpuCulling.batchedCullingActive;
    const vis = session.gpuCulling.batchedVisibleRead.element(
      uint(baseSlot).add(uint(batchIndirectIndex)),
    );
    const culled = active.greaterThan(0.5).and(vis.equal(uint(0)));
    // Degenerate off-frustum point -> hardware rasterizer drops the triangle before fragment stage!
    return select(culled, vec3(0, 0, 1e6), positionLocal);
  })();
}

export class GpuCullingSystem {
  private readonly session: RenderSession;

  // --- Scene-wide opaque mesh culling GPU buffers ---
  private readonly meshBoundsArray = new Float32Array(MAX_CULLED_MESHES * 8);
  private readonly meshDrawMetaArray = new Uint32Array(MAX_CULLED_MESHES * 4);
  private readonly meshIndirectArray = new Uint32Array(MAX_CULLED_MESHES * 5);
  readonly meshBoundsAttr: TslStorageAttribute;
  readonly meshDrawMetaAttr: TslStorageAttribute;
  readonly meshIndirectAttr: TslStorageAttribute;

  // --- Multi-LOD GPU-culled instanced crowd buffers ---
  private readonly crowdTransformsArray = new Float32Array(MAX_CROWD_INSTANCES * 16);
  private readonly crowdPrevTransformsArray = new Float32Array(MAX_CROWD_INSTANCES * 16);
  private readonly crowdBoundsArray = new Float32Array(MAX_CROWD_INSTANCES * 4);
  private readonly crowdColorsArray = new Float32Array(MAX_CROWD_INSTANCES * 4);
  private readonly crowdLodParamsArray = new Float32Array(MAX_CROWD_INSTANCES * 4);
  private readonly lodVisibleIdsArray = new Uint32Array(MAX_CROWD_INSTANCES * 3);
  private readonly lodIndirectArray = new Uint32Array(15); // 3 * 5 u32
  readonly crowdTransformsAttr: TslStorageAttribute;
  readonly crowdPrevTransformsAttr: TslStorageAttribute;
  readonly crowdBoundsAttr: TslStorageAttribute;
  readonly crowdColorsAttr: TslStorageAttribute;
  readonly crowdLodParamsAttr: TslStorageAttribute;
  readonly crowdColorsRead: TslStorageNode;
  readonly crowdLodRead: TslStorageNode;
  readonly lodVisibleIdsAttr: TslStorageAttribute;
  readonly lodIndirectAttr: TslStorageAttribute;

  // --- §14.5 BatchedMesh per-sub-instance GPU culling buffers ---
  private readonly batchedBoundsArray = new Float32Array(MAX_BATCHED_SUB_INSTANCES * 8);
  private readonly batchedVisibleArray = new Uint32Array(MAX_BATCHED_SUB_INSTANCES);
  readonly batchedBoundsAttr: TslStorageAttribute;
  readonly batchedVisibleAttr: TslStorageAttribute;
  readonly batchedVisibleRead: TslStorageNode;
  readonly batchedCullingActive: TslUniform<number> = uniform(0);
  private batchedSlotCursor = 0;
  private batchedSubInstances: {
    readonly mesh: BatchedMesh;
    readonly instanceId: number;
    readonly localBox: Box3;
    readonly slot: number;
    wasVisible: boolean;
  }[] = [];

  // --- GPU atomic stats buffer ---
  private readonly statsArray = new Uint32Array(GPU_CULL_STATS_WORDS);
  readonly statsAttr: TslStorageAttribute;

  // --- Compute kernels ---
  private readonly resetStatsKernel: TslNode;
  private readonly cullMeshesKernel: TslNode;
  private readonly cullCrowdKernel: TslNode;
  private readonly cullBatchedKernel: TslNode;

  // --- Crowd 3-LOD renderables (GBuffer + SceneDepth) ---
  readonly crowdScene = new Scene();
  private readonly crowdLodGeometries: readonly [BufferGeometry, BufferGeometry, BufferGeometry];
  private readonly crowdLodIndexCounts: readonly [number, number, number];
  private readonly crowdLodMeshes: readonly [Mesh, Mesh, Mesh];
  private readonly crowdGbufferMaterials: readonly [MeshBasicNodeMaterial, MeshBasicNodeMaterial, MeshBasicNodeMaterial];
  private readonly crowdDepthMaterials: readonly [MeshBasicNodeMaterial, MeshBasicNodeMaterial, MeshBasicNodeMaterial];
  private readonly crowdVisMaterials: readonly [MeshBasicNodeMaterial, MeshBasicNodeMaterial, MeshBasicNodeMaterial];

  // --- Uniforms ---
  readonly uniforms: {
    readonly frustum0: TslUniform<Vector4>;
    readonly frustum1: TslUniform<Vector4>;
    readonly frustum2: TslUniform<Vector4>;
    readonly frustum3: TslUniform<Vector4>;
    readonly frustum4: TslUniform<Vector4>;
    readonly frustum5: TslUniform<Vector4>;
    readonly prevViewRow2: TslUniform<Vector4>;
    readonly prevCamWorldPos: TslUniform<Vector3>;
    readonly camWorldPos: TslUniform<Vector3>;
    readonly hizMip0Size: TslUniform<Vector2>;
    readonly nearPlane: TslUniform<number>;
    readonly meshCount: TslUniform<number>;
    readonly crowdCount: TslUniform<number>;
    readonly batchedCount: TslUniform<number>;
    readonly frustumOn: TslUniform<number>;
    readonly occlusionOn: TslUniform<number>;
    readonly lodOn: TslUniform<number>;
    readonly lodBias: TslUniform<number>;
    readonly hizValid: TslUniform<number>;
    readonly lod0IndexCount: TslUniform<number>;
    readonly lod1IndexCount: TslUniform<number>;
    readonly lod2IndexCount: TslUniform<number>;
  };

  private sceneMeshes: CulledSceneMeshEntry[] = [];
  private activeCrowdCount = 0;
  private hizValidState = false;
  private cullingEnabledState = true;
  private frustumOnState = true;
  private occlusionOnState = true;
  private lodOnState = true;
  private lodBiasState = 1.0;
  private localDispatchCount = 0;
  private readonly scratchBox = new Box3();
  private readonly scratchCenter = new Vector3();
  private readonly scratchSize = new Vector3();
  private readonly scratchSphere = new Sphere();
  private readonly scratchInstMat = new Matrix4();
  private readonly scratchInstBox = new Box3();

  constructor(session: RenderSession) {
    this.session = session;

    // 1. Allocate GPU buffers
    this.meshBoundsAttr = new StorageBufferAttribute(this.meshBoundsArray, 4);
    this.meshDrawMetaAttr = new StorageBufferAttribute(this.meshDrawMetaArray, 4, Uint32Array);
    this.meshIndirectAttr = new IndirectStorageBufferAttribute(this.meshIndirectArray, 1, Uint32Array);

    const identity = new Matrix4();
    for (let i = 0; i < MAX_CROWD_INSTANCES; i += 1) {
      writeMat4(this.crowdTransformsArray, i, identity);
      writeMat4(this.crowdPrevTransformsArray, i, identity);
    }
    this.crowdTransformsAttr = new StorageBufferAttribute(this.crowdTransformsArray, 4);
    this.crowdPrevTransformsAttr = new StorageBufferAttribute(this.crowdPrevTransformsArray, 4);
    this.crowdBoundsAttr = new StorageBufferAttribute(this.crowdBoundsArray, 4);
    this.crowdColorsAttr = new StorageBufferAttribute(this.crowdColorsArray, 4);
    this.crowdLodParamsAttr = new StorageBufferAttribute(this.crowdLodParamsArray, 4);
    this.lodVisibleIdsAttr = new StorageBufferAttribute(this.lodVisibleIdsArray, 1, Uint32Array);
    this.lodIndirectAttr = new IndirectStorageBufferAttribute(this.lodIndirectArray, 1, Uint32Array);
    this.statsAttr = new StorageBufferAttribute(this.statsArray, 1, Uint32Array);
    this.batchedBoundsAttr = new StorageBufferAttribute(this.batchedBoundsArray, 4);
    this.batchedVisibleAttr = new StorageBufferAttribute(this.batchedVisibleArray, 1, Uint32Array);

    // 2. Build 3 distinct indexed LOD geometries (LOD0 high, LOD1 medium, LOD2 low)
    const lod0Geo = new SphereGeometry(1, 20, 14);
    const lod1Geo = new IcosahedronGeometry(1, 1);
    const lod2Geo = new OctahedronGeometry(1, 0);
    // Ensure every LOD geometry is indexed so drawIndexedIndirect is uniform across all 3 tiers.
    const ensureIndexed = (geo: BufferGeometry): BufferGeometry => {
      if (geo.index) return geo;
      const count = geo.getAttribute('position').count;
      const idx = new Uint16Array(count);
      for (let i = 0; i < count; i += 1) idx[i] = i;
      geo.setIndex(Array.from(idx));
      return geo;
    };
    this.crowdLodGeometries = [
      ensureIndexed(lod0Geo),
      ensureIndexed(lod1Geo),
      ensureIndexed(lod2Geo),
    ];
    this.crowdLodIndexCounts = [
      this.crowdLodGeometries[0].index!.count,
      this.crowdLodGeometries[1].index!.count,
      this.crowdLodGeometries[2].index!.count,
    ];
    for (let lod = 0; lod < 3; lod += 1) {
      this.lodIndirectArray[lod * 5] = this.crowdLodIndexCounts[lod]!;
      this.lodIndirectArray[lod * 5 + 1] = 0;
      this.lodIndirectArray[lod * 5 + 2] = 0;
      this.lodIndirectArray[lod * 5 + 3] = 0;
      this.lodIndirectArray[lod * 5 + 4] = 0;
    }
    this.lodIndirectAttr.needsUpdate = true;

    // 3. Uniforms
    this.uniforms = {
      frustum0: uniform(new Vector4(1, 0, 0, 1000)),
      frustum1: uniform(new Vector4(-1, 0, 0, 1000)),
      frustum2: uniform(new Vector4(0, 1, 0, 1000)),
      frustum3: uniform(new Vector4(0, -1, 0, 1000)),
      frustum4: uniform(new Vector4(0, 0, -1, 1000)),
      frustum5: uniform(new Vector4(0, 0, 1, 1000)),
      prevViewRow2: uniform(new Vector4(0, 0, 1, 0)),
      prevCamWorldPos: uniform(new Vector3(0, 1.6, 4)),
      camWorldPos: uniform(new Vector3(0, 1.6, 4)),
      hizMip0Size: uniform(new Vector2(Math.ceil(session.platform.width / 2), Math.ceil(session.platform.height / 2))),
      nearPlane: uniform(0.05),
      meshCount: uniform(0),
      crowdCount: uniform(0),
      batchedCount: uniform(0),
      frustumOn: uniform(1),
      occlusionOn: uniform(1),
      lodOn: uniform(1),
      lodBias: uniform(1.0),
      hizValid: uniform(0),
      lod0IndexCount: uniform(this.crowdLodIndexCounts[0]),
      lod1IndexCount: uniform(this.crowdLodIndexCounts[1]),
      lod2IndexCount: uniform(this.crowdLodIndexCounts[2]),
    };

    // 4. Storage node views
    const meshBoundsRead = storage(this.meshBoundsAttr, 'vec4', MAX_CULLED_MESHES * 2).toReadOnly();
    const meshMetaRead = storage(this.meshDrawMetaAttr, 'uvec4', MAX_CULLED_MESHES).toReadOnly();
    const meshIndirectRW = storage(this.meshIndirectAttr, 'uint', MAX_CULLED_MESHES * 5);

    const crowdBoundsRead = storage(this.crowdBoundsAttr, 'vec4', MAX_CROWD_INSTANCES).toReadOnly();
    const crowdLodRead = storage(this.crowdLodParamsAttr, 'vec4', MAX_CROWD_INSTANCES).toReadOnly();
    const lodVisibleRW = storage(this.lodVisibleIdsAttr, 'uint', MAX_CROWD_INSTANCES * 3);
    const lodVisibleRead = storage(this.lodVisibleIdsAttr, 'uint', MAX_CROWD_INSTANCES * 3).toReadOnly();
    const lodIndirectAtomic = storage(this.lodIndirectAttr, 'uint', 15).toAtomic();
    const statsAtomic = storage(this.statsAttr, 'uint', GPU_CULL_STATS_WORDS).toAtomic();
    const batchedBoundsRead = storage(this.batchedBoundsAttr, 'vec4', MAX_BATCHED_SUB_INSTANCES * 2).toReadOnly();
    const batchedVisibleRW = storage(this.batchedVisibleAttr, 'uint', MAX_BATCHED_SUB_INSTANCES);
    this.batchedVisibleRead = storage(this.batchedVisibleAttr, 'uint', MAX_BATCHED_SUB_INSTANCES).toReadOnly();

    const crowdTransformsRead = storage(this.crowdTransformsAttr, 'vec4', MAX_CROWD_INSTANCES * 4).toReadOnly();
    const crowdPrevTransformsRead = storage(this.crowdPrevTransformsAttr, 'vec4', MAX_CROWD_INSTANCES * 4).toReadOnly();
    const crowdColorsRead = storage(this.crowdColorsAttr, 'vec4', MAX_CROWD_INSTANCES).toReadOnly();
    this.crowdColorsRead = crowdColorsRead;
    this.crowdLodRead = crowdLodRead;

    const u = this.uniforms;
    const prevClipRows = session.frameUniforms.prevWorldToClipRows;

    // Helper: 6-plane frustum test on sphere (cx, cy, cz, radius). Returns float 1 if inside, 0 if culled.
    const testFrustumNode = (center: TslNode, radius: TslNode): TslNode => {
      const p4 = vec4(center, float(1));
      const negR = radius.negate();
      const ok0 = step(negR, dot(u.frustum0, p4));
      const ok1 = step(negR, dot(u.frustum1, p4));
      const ok2 = step(negR, dot(u.frustum2, p4));
      const ok3 = step(negR, dot(u.frustum3, p4));
      const ok4 = step(negR, dot(u.frustum4, p4));
      const ok5 = step(negR, dot(u.frustum5, p4));
      return ok0.mul(ok1).mul(ok2).mul(ok3).mul(ok4).mul(ok5);
    };

    // Helper: sample one corner across the 6-level ConservativeHiZ pyramid at integer mipLevel [0..5].
    const hizMips = Array.from({ length: HIZ_MIP_LEVELS }, (_, i) => session.hizPyramid.mipTexture(i));
    const sampleHiZMip = (sampleUV: TslNode, mipLevel: TslNode): TslNode => {
      const clampedUV = clamp(sampleUV, vec2(0.0005), vec2(0.9995));
      const m0 = textureLevel(hizMips[0]!, clampedUV, 0);
      const m1 = textureLevel(hizMips[1]!, clampedUV, 0);
      const m2 = textureLevel(hizMips[2]!, clampedUV, 0);
      const m3 = textureLevel(hizMips[3]!, clampedUV, 0);
      const m4 = textureLevel(hizMips[4]!, clampedUV, 0);
      const m5 = textureLevel(hizMips[5]!, clampedUV, 0);
      const s01 = select(mipLevel.lessThan(0.5), m0, m1);
      const s23 = select(mipLevel.lessThan(2.5), m2, m3);
      const s45 = select(mipLevel.lessThan(4.5), m4, m5);
      const s03 = select(mipLevel.lessThan(1.5), s01, s23);
      return select(mipLevel.lessThan(3.5), s03, s45);
    };

    // Helper: conservative prev-frame Hi-Z occlusion test on AABB (center, halfExtents, radius).
    // Returns float 1 if conservatively occluded, 0 if potentially visible.
    const testHiZOcclusionNode = (
      center: TslNode,
      halfExtents: TslNode,
      radius: TslNode,
      allowOcclusion: TslNode,
    ): TslNode => {
      const occluded = float(0).toVar();
      const canTest = u.occlusionOn.mul(u.hizValid).mul(step(float(0.5), allowOcclusion));
      If(canTest.greaterThan(0.5), () => {
        const camDist = length(center.sub(u.prevCamWorldPos));
        const prevCenterZ = dot(u.prevViewRow2, vec4(center, float(1))).negate();
        const minZ = prevCenterZ.sub(radius);
        If(camDist.greaterThan(radius.mul(1.15)).and(minZ.greaterThan(u.nearPlane.mul(1.5))), () => {
          const minU = float(10.0).toVar();
          const maxU = float(-10.0).toVar();
          const minV = float(10.0).toVar();
          const maxV = float(-10.0).toVar();
          const allWValid = float(1.0).toVar();

          // Project all 8 AABB corners through prevWorldToClipRows
          const signs: readonly [number, number, number][] = [
            [-1, -1, -1], [1, -1, -1], [-1, 1, -1], [1, 1, -1],
            [-1, -1, 1], [1, -1, 1], [-1, 1, 1], [1, 1, 1],
          ];
          for (const [sx, sy, sz] of signs) {
            const corner = vec4(
              center.x.add(halfExtents.x.mul(sx)),
              center.y.add(halfExtents.y.mul(sy)),
              center.z.add(halfExtents.z.mul(sz)),
              float(1),
            );
            const clip = dotMatrixRows(prevClipRows, corner);
            const wOk = step(float(0.001), clip.w);
            allWValid.assign(allWValid.mul(wOk));
            const safeW = select(clip.w.greaterThan(0.001), clip.w, float(1));
            const cu = clip.x.div(safeW).mul(0.5).add(0.5);
            const cv = float(0.5).sub(clip.y.div(safeW).mul(0.5));
            minU.assign(min(minU, cu));
            maxU.assign(max(maxU, cu));
            minV.assign(min(minV, cv));
            maxV.assign(max(maxV, cv));
          }

          const inScreen = allWValid
            .mul(step(float(0.01), minU))
            .mul(step(maxU, float(0.99)))
            .mul(step(float(0.01), minV))
            .mul(step(maxV, float(0.99)));

          If(inScreen.greaterThan(0.5), () => {
            // Pad projected AABB by 1 mip0 texel for grazing silhouette & camera motion safety.
            const padUV = vec2(1, 1).div(max(u.hizMip0Size, vec2(1, 1)));
            const pMinU = clamp(minU.sub(padUV.x), float(0.0005), float(0.9995));
            const pMaxU = clamp(maxU.add(padUV.x), float(0.0005), float(0.9995));
            const pMinV = clamp(minV.sub(padUV.y), float(0.0005), float(0.9995));
            const pMaxV = clamp(maxV.add(padUV.y), float(0.0005), float(0.9995));

            const rectPx = max(
              pMaxU.sub(pMinU).mul(u.hizMip0Size.x),
              pMaxV.sub(pMinV).mul(u.hizMip0Size.y),
            );
            const rawMip = max(ceil(log2(max(rectPx, float(1)))), float(0));
            const mipLevel = rawMip.toVar('hizCullMip');

            // Select exact mip dimensions to verify that the 4 corners span at most a 2x2 block
            // (zero untested interior texels!). If > 1 texel apart, bump up 1 mip level.
            const mSizes = session.hizPyramid.mipSizeUniforms;
            const mipDimsAt = (ml: TslNode): TslNode => {
              const d01 = select(ml.lessThan(0.5), mSizes[0]!, mSizes[1]!);
              const d23 = select(ml.lessThan(2.5), mSizes[2]!, mSizes[3]!);
              const d45 = select(ml.lessThan(4.5), mSizes[4]!, mSizes[5]!);
              const d03 = select(ml.lessThan(1.5), d01, d23);
              return select(ml.lessThan(3.5), d03, d45);
            };

            If(mipLevel.lessThan(float(HIZ_MIP_LEVELS - 0.5)), () => {
              const dims0 = mipDimsAt(mipLevel);
              const spanX0 = floor(pMaxU.mul(dims0.x)).sub(floor(pMinU.mul(dims0.x)));
              const spanY0 = floor(pMaxV.mul(dims0.y)).sub(floor(pMinV.mul(dims0.y)));
              If(max(spanX0, spanY0).greaterThan(1.5), () => {
                mipLevel.assign(mipLevel.add(1));
              });

              If(mipLevel.lessThan(float(HIZ_MIP_LEVELS - 0.5)), () => {
                const dims1 = mipDimsAt(mipLevel);
                const spanX1 = floor(pMaxU.mul(dims1.x)).sub(floor(pMinU.mul(dims1.x)));
                const spanY1 = floor(pMaxV.mul(dims1.y)).sub(floor(pMinV.mul(dims1.y)));
                If(max(spanX1, spanY1).lessThan(1.5), () => {
                  const s00 = sampleHiZMip(vec2(pMinU, pMinV), mipLevel);
                  const s10 = sampleHiZMip(vec2(pMaxU, pMinV), mipLevel);
                  const s01 = sampleHiZMip(vec2(pMinU, pMaxV), mipLevel);
                  const s11 = sampleHiZMip(vec2(pMaxU, pMaxV), mipLevel);

                  // Require 100% solid geometry coverage (tri-state 1.0) in all 4 corner cells so
                  // mixed sky+pillar blocks (0.75) NEVER falsely occlude background geometry.
                  const allSolid = min(min(s00.a, s10.a), min(s01.a, s11.a));
                  const occluderMaxZ = max(max(s00.b, s10.b), max(s01.b, s11.b));
                  const occBias = max(float(0.2), minZ.mul(0.035));
                  const isBehind = step(float(0.95), allSolid)
                    .mul(step(float(0.001), occluderMaxZ))
                    .mul(step(occluderMaxZ.add(occBias), minZ));
                  occluded.assign(isBehind);
                });
              });
            });
          });
        });
      });
      return occluded;
    };

    // ---- Kernel 1: Reset per-frame atomic counters + crowd indirect counts ----
    this.resetStatsKernel = Fn(() => {
      atomicStore(statsAtomic.element(uint(0)), uint(u.meshCount));
      atomicStore(statsAtomic.element(uint(1)), uint(0));
      atomicStore(statsAtomic.element(uint(2)), uint(0));
      atomicStore(statsAtomic.element(uint(3)), uint(0));
      atomicStore(statsAtomic.element(uint(4)), uint(u.crowdCount));
      atomicStore(statsAtomic.element(uint(5)), uint(0));
      atomicStore(statsAtomic.element(uint(6)), uint(0));
      atomicStore(statsAtomic.element(uint(7)), uint(0));
      atomicStore(statsAtomic.element(uint(8)), uint(0));
      atomicStore(statsAtomic.element(uint(9)), uint(0));
      atomicStore(statsAtomic.element(uint(10)), uint(0));
      atomicAdd(statsAtomic.element(uint(11)), uint(1));
      atomicStore(statsAtomic.element(uint(12)), uint(u.batchedCount));
      atomicStore(statsAtomic.element(uint(13)), uint(0));
      atomicStore(statsAtomic.element(uint(14)), uint(0));
      atomicStore(statsAtomic.element(uint(15)), uint(0));

      // Reset 3 LOD drawIndexedIndirect commands: [indexCount, 0, 0, 0, 0]
      atomicStore(lodIndirectAtomic.element(uint(0)), uint(u.lod0IndexCount));
      atomicStore(lodIndirectAtomic.element(uint(1)), uint(0));
      atomicStore(lodIndirectAtomic.element(uint(2)), uint(0));
      atomicStore(lodIndirectAtomic.element(uint(3)), uint(0));
      atomicStore(lodIndirectAtomic.element(uint(4)), uint(0));

      atomicStore(lodIndirectAtomic.element(uint(5)), uint(u.lod1IndexCount));
      atomicStore(lodIndirectAtomic.element(uint(6)), uint(0));
      atomicStore(lodIndirectAtomic.element(uint(7)), uint(0));
      atomicStore(lodIndirectAtomic.element(uint(8)), uint(0));
      atomicStore(lodIndirectAtomic.element(uint(9)), uint(0));

      atomicStore(lodIndirectAtomic.element(uint(10)), uint(u.lod2IndexCount));
      atomicStore(lodIndirectAtomic.element(uint(11)), uint(0));
      atomicStore(lodIndirectAtomic.element(uint(12)), uint(0));
      atomicStore(lodIndirectAtomic.element(uint(13)), uint(0));
      atomicStore(lodIndirectAtomic.element(uint(14)), uint(0));
    })().compute(1, [1]);

    // ---- Kernel 2: Scene-wide opaque mesh frustum + Hi-Z occlusion culling ----
    this.cullMeshesKernel = Fn(() => {
      const idx = instanceIndex;
      If(idx.lessThan(uint(u.meshCount)), () => {
        const b0 = meshBoundsRead.element(idx.mul(uint(2)));
        const b1 = meshBoundsRead.element(idx.mul(uint(2)).add(uint(1)));
        const meta = meshMetaRead.element(idx);

        const center = b0.xyz;
        const radius = b0.w;
        const halfExtents = b1.xyz;
        const allowOcc = b1.w;

        const frustumPass = select(
          u.frustumOn.greaterThan(0.5),
          testFrustumNode(center, radius),
          float(1),
        );

        const base = idx.mul(uint(5));
        meshIndirectRW.element(base).assign(meta.x);
        meshIndirectRW.element(base.add(uint(2))).assign(meta.z);
        meshIndirectRW.element(base.add(uint(3))).assign(meta.w);
        meshIndirectRW.element(base.add(uint(4))).assign(uint(0));

        If(frustumPass.lessThan(0.5), () => {
          meshIndirectRW.element(base.add(uint(1))).assign(uint(0));
          atomicAdd(statsAtomic.element(uint(2)), uint(1));
        }).Else(() => {
          const occluded = testHiZOcclusionNode(center, halfExtents, radius, allowOcc);
          If(occluded.greaterThan(0.5), () => {
            meshIndirectRW.element(base.add(uint(1))).assign(uint(0));
            atomicAdd(statsAtomic.element(uint(3)), uint(1));
          }).Else(() => {
            meshIndirectRW.element(base.add(uint(1))).assign(meta.y);
            atomicAdd(statsAtomic.element(uint(1)), uint(1));
          });
        });
      });
    })().compute(MAX_CULLED_MESHES, [64]);

    // ---- Kernel 2b (§14.5): BatchedMesh per-sub-instance GPU frustum + Hi-Z occlusion culling ----
    this.cullBatchedKernel = Fn(() => {
      const idx = instanceIndex;
      If(idx.lessThan(uint(u.batchedCount)), () => {
        const b0 = batchedBoundsRead.element(idx.mul(uint(2)));
        const b1 = batchedBoundsRead.element(idx.mul(uint(2)).add(uint(1)));
        const center = b0.xyz;
        const radius = b0.w;
        const halfExtents = b1.xyz;
        const allowOcc = b1.w;

        // Skip inactive/deleted sparse BatchedMesh slots (`radius <= 0`) cleanly
        If(radius.lessThanEqual(float(0)), () => {
          batchedVisibleRW.element(idx).assign(uint(0));
        }).Else(() => {
          const frustumPass = select(
            u.frustumOn.greaterThan(0.5),
            testFrustumNode(center, radius),
            float(1),
          );
          If(frustumPass.lessThan(0.5), () => {
            batchedVisibleRW.element(idx).assign(uint(0));
            atomicAdd(statsAtomic.element(uint(14)), uint(1));
          }).Else(() => {
            const occluded = testHiZOcclusionNode(center, halfExtents, radius, allowOcc);
            If(occluded.greaterThan(0.5), () => {
              batchedVisibleRW.element(idx).assign(uint(0));
              atomicAdd(statsAtomic.element(uint(15)), uint(1));
            }).Else(() => {
              batchedVisibleRW.element(idx).assign(uint(1));
              atomicAdd(statsAtomic.element(uint(13)), uint(1));
            });
          });
        });
      });
    })().compute(MAX_BATCHED_SUB_INSTANCES, [64]);

    // ---- Kernel 3: Multi-LOD crowd frustum + Hi-Z occlusion + LOD compaction ----
    this.cullCrowdKernel = Fn(() => {
      const idx = instanceIndex;
      If(idx.lessThan(uint(u.crowdCount)), () => {
        const b = crowdBoundsRead.element(idx);
        const lp = crowdLodRead.element(idx);
        const center = b.xyz;
        const radius = b.w;
        const halfExtents = vec3(radius, radius, radius);

        const frustumPass = select(
          u.frustumOn.greaterThan(0.5),
          testFrustumNode(center, radius),
          float(1),
        );

        If(frustumPass.lessThan(0.5), () => {
          atomicAdd(statsAtomic.element(uint(6)), uint(1));
        }).Else(() => {
          const occluded = testHiZOcclusionNode(center, halfExtents, radius, lp.z);
          If(occluded.greaterThan(0.5), () => {
            atomicAdd(statsAtomic.element(uint(7)), uint(1));
          }).Else(() => {
            atomicAdd(statsAtomic.element(uint(5)), uint(1));
            const dist = length(center.sub(u.camWorldPos)).mul(u.lodBias);
            const useLod = u.lodOn.greaterThan(0.5);

            If(useLod.and(dist.greaterThanEqual(lp.y)), () => {
              // LOD2 (coarse)
              const slot = atomicAdd(lodIndirectAtomic.element(uint(11)), uint(1));
              lodVisibleRW.element(uint(MAX_CROWD_INSTANCES * 2).add(slot)).assign(idx);
              atomicAdd(statsAtomic.element(uint(10)), uint(1));
            }).ElseIf(useLod.and(dist.greaterThanEqual(lp.x)), () => {
              // LOD1 (medium)
              const slot = atomicAdd(lodIndirectAtomic.element(uint(6)), uint(1));
              lodVisibleRW.element(uint(MAX_CROWD_INSTANCES).add(slot)).assign(idx);
              atomicAdd(statsAtomic.element(uint(9)), uint(1));
            }).Else(() => {
              // LOD0 (high detail)
              const slot = atomicAdd(lodIndirectAtomic.element(uint(1)), uint(1));
              lodVisibleRW.element(slot).assign(idx);
              atomicAdd(statsAtomic.element(uint(8)), uint(1));
            });
          });
        });
      });
    })().compute(MAX_CROWD_INSTANCES, [64]);

    // 5. Build 3-tier LOD indirect crowd GBuffer + Depth materials & meshes
    const loadCrowdMat = (buf: TslStorageNode, instId: TslNode): TslNode => {
      const base = instId.mul(uint(4));
      return mat4(
        buf.element(base),
        buf.element(base.add(uint(1))),
        buf.element(base.add(uint(2))),
        buf.element(base.add(uint(3))),
      );
    };

    const buildCrowdMaterials = (lod: 0 | 1 | 2): {
      gbMat: MeshBasicNodeMaterial;
      depthMat: MeshBasicNodeMaterial;
      visMat: MeshBasicNodeMaterial;
    } => {
      const lodOffset = uint(lod * MAX_CROWD_INSTANCES);

      // GBuffer 4-MRT material (single shared vertex storage fetch reused for clip pos + varyings)
      const gbMat = new MeshBasicNodeMaterial();
      gbMat.blending = NoBlending;
      gbMat.depthWrite = true;
      gbMat.depthTest = true;
      gbMat.side = DoubleSide;

      const instIdNode = lodVisibleRead.element(lodOffset.add(instanceIndex));
      const currM = loadCrowdMat(crowdTransformsRead, instIdNode);
      const prevM = loadCrowdMat(crowdPrevTransformsRead, instIdNode);
      const currW = currM.mul(vec4(positionGeometry, float(1)));
      const prevW = prevM.mul(vec4(positionGeometry, float(1)));
      const clipPos = cameraProjectionMatrix.mul(cameraViewMatrix.mul(currW));
      const worldN = normalize(currM.mul(vec4(normalGeometry, float(0))).xyz);
      const viewN = session.envState.worldToViewDir(worldN);
      const colInfo = crowdColorsRead.element(instIdNode);
      const lodParam = crowdLodRead.element(instIdNode);

      const vViewN = varying(viewN, `vCrowdN_${lod}`);
      const vBaseCol = varying(colInfo.rgb, `vCrowdC_${lod}`);
      const vRM = varying(vec2(colInfo.a, lodParam.w), `vCrowdRM2_${lod}`);
      const vStaticClip = varying(dotMatrixRows(prevClipRows, currW), `vCrowdSClip_${lod}`);
      const vTrueClip = varying(dotMatrixRows(prevClipRows, prevW), `vCrowdTClip_${lod}`);

      const safeSW = select(abs(vStaticClip.w).greaterThan(0.0001), vStaticClip.w, float(0.0001));
      const safeTW = select(abs(vTrueClip.w).greaterThan(0.0001), vTrueClip.w, float(0.0001));
      const sNdc = vStaticClip.xyz.div(safeSW);
      const tNdc = vTrueClip.xyz.div(safeTW);
      const sUV = vec2(sNdc.x.mul(0.5).add(0.5), float(0.5).sub(sNdc.y.mul(0.5)));
      const tUV = vec2(tNdc.x.mul(0.5).add(0.5), float(0.5).sub(tNdc.y.mul(0.5)));
      const validClip = step(float(0.001), vStaticClip.w).mul(step(float(0.001), vTrueClip.w));
      const deltaUV = sUV.sub(tUV).mul(validClip);
      const metaPacked = float(packG1Meta({ materialId: 0, dynamicObject: true }));

      assignMaterialNodes(gbMat, {
        vertexNode: clipPos,
        mrtNode: mrt({
          output: vec4(vBaseCol, clamp(vRM.y, float(0), float(1))),
          g1: vec4(octEncode(normalize(vViewN)), clamp(vRM.x, float(0.04), float(1)), metaPacked),
          g2: vec4(float(0), float(0), float(0), float(1)),
          g3: vec4(deltaUV, float(0), float(0)),
        }),
      });

      // 1x linear sceneDepth material
      const depthMat = new MeshBasicNodeMaterial();
      depthMat.blending = NoBlending;
      depthMat.depthWrite = true;
      depthMat.depthTest = true;
      depthMat.side = DoubleSide;
      const depthInstId = lodVisibleRead.element(lodOffset.add(instanceIndex));
      const depthCurrM = loadCrowdMat(crowdTransformsRead, depthInstId);
      const depthCurrView = cameraViewMatrix.mul(depthCurrM.mul(vec4(positionGeometry, float(1))));
      const vDepthZ = varying(depthCurrView.z.negate(), `vCrowdDepthZ_${lod}`);
      assignMaterialNodes(depthMat, {
        vertexNode: cameraProjectionMatrix.mul(depthCurrView),
        colorNode: vec4(
          clamp(vDepthZ.div(session.frameUniforms.depthScale), float(0), float(1)),
          vDepthZ,
          float(1),
          float(1),
        ),
      });

      // §14.5 RG32UI Visibility Buffer crowd material: writes `(CROWD_VIS_DRAW_ID | octN9x9, instId)` (8 B/sample)
      const visMat = new MeshBasicNodeMaterial();
      visMat.blending = NoBlending;
      visMat.depthWrite = true;
      visMat.depthTest = true;
      visMat.side = DoubleSide;
      const visInstId = lodVisibleRead.element(lodOffset.add(instanceIndex));
      const visCurrM = loadCrowdMat(crowdTransformsRead, visInstId);
      const visCurrW = visCurrM.mul(vec4(positionGeometry, float(1)));
      const visClip = cameraProjectionMatrix.mul(cameraViewMatrix.mul(visCurrW));
      const visWorldN = normalize(visCurrM.mul(vec4(normalGeometry, float(0))).xyz);
      const visViewN = session.envState.worldToViewDir(visWorldN);
      const vVisN = varying(visViewN, `vCrowdVisN_${lod}`);
      const vVisInstF = varying(float(visInstId), `vCrowdVisInst_${lod}`);
      const octN = octEncode(normalize(vVisN));
      const qx = uint(clamp(floor(octN.x.mul(0.5).add(0.5).mul(511).add(0.5)), float(0), float(511)));
      const qy = uint(clamp(floor(octN.y.mul(0.5).add(0.5).mul(511).add(0.5)), float(0), float(511)));
      const word0 = bitOr(
        uint(CROWD_VIS_DRAW_ID),
        bitOr(shiftLeft(qx, uint(14)), shiftLeft(qy, uint(23))),
      );
      const word1 = uint(floor(vVisInstF.add(0.5)));
      assignMaterialNodes(visMat, {
        vertexNode: visClip,
        fragmentNode: uvec4(word0, word1, uint(0), uint(0)),
      });

      return { gbMat, depthMat, visMat };
    };

    const m0 = buildCrowdMaterials(0);
    const m1 = buildCrowdMaterials(1);
    const m2 = buildCrowdMaterials(2);
    this.crowdGbufferMaterials = [m0.gbMat, m1.gbMat, m2.gbMat];
    this.crowdDepthMaterials = [m0.depthMat, m1.depthMat, m2.depthMat];
    this.crowdVisMaterials = [m0.visMat, m1.visMat, m2.visMat];

    const mesh0 = new Mesh(this.crowdLodGeometries[0], this.crowdGbufferMaterials[0]);
    const mesh1 = new Mesh(this.crowdLodGeometries[1], this.crowdGbufferMaterials[1]);
    const mesh2 = new Mesh(this.crowdLodGeometries[2], this.crowdGbufferMaterials[2]);
    mesh0.name = 'gpu_cull_crowd_lod0';
    mesh1.name = 'gpu_cull_crowd_lod1';
    mesh2.name = 'gpu_cull_crowd_lod2';
    mesh0.frustumCulled = false;
    mesh1.frustumCulled = false;
    mesh2.frustumCulled = false;
    // Attach drawIndexedIndirect buffer at byte offsets 0, 20, 40 (5 u32 = 20 B per LOD).
    for (let lod = 0; lod < 3; lod += 1) {
      const geo = this.crowdLodGeometries[lod] as unknown as {
        setIndirect(attr: unknown, offset?: number): void;
      };
      geo.setIndirect(this.lodIndirectAttr, lod * 20);
    }
    this.crowdLodMeshes = [mesh0, mesh1, mesh2];
    this.crowdScene.add(mesh0, mesh1, mesh2);
  }

  /** Clear registered scene meshes and crowd instances (called on scene switch). */
  clear(): void {
    this.detachIndirectAfterGBuffer();
    this.sceneMeshes = [];
    this.activeCrowdCount = 0;
    this.batchedSubInstances = [];
    this.batchedSlotCursor = 0;
    this.batchedCullingActive.value = 0;
    this.hizValidState = false;
    this.uniforms.meshCount.value = 0;
    this.uniforms.crowdCount.value = 0;
    this.uniforms.batchedCount.value = 0;
    this.uniforms.hizValid.value = 0;
  }

  /** Invalidate previous-frame Hi-Z occlusion culling (camera cut / resize / scene load). */
  invalidateHiZ(): void {
    this.hizValidState = false;
    this.uniforms.hizValid.value = 0;
  }

  /** Mark `ConservativeHiZ` valid for next frame's occlusion culling after `P04b_HiZ` runs. */
  markHiZValid(): void {
    this.hizValidState = true;
  }

  /** Whether `ConservativeHiZ` is currently valid for occlusion testing. */
  isHiZValid(): boolean {
    return this.hizValidState;
  }

  /** Update culling config switches from `P00_Update`. */
  syncConfig(cfg: {
    readonly enabled: boolean;
    readonly frustumCulling: boolean;
    readonly occlusionCulling: boolean;
    readonly lodEnabled: boolean;
    readonly lodBias: number;
  }): void {
    // Re-enabling GPU culling or Hi-Z occlusion after it was disabled may face a
    // stale ConservativeHiZ from an earlier camera pose; force 1 conservative frame.
    if (
      shouldInvalidateHiZOnToggle(
        this.cullingEnabledState,
        this.occlusionOnState,
        cfg.enabled,
        cfg.occlusionCulling,
      )
    ) {
      this.invalidateHiZ();
    }
    this.cullingEnabledState = cfg.enabled;
    this.frustumOnState = cfg.frustumCulling;
    this.occlusionOnState = cfg.occlusionCulling;
    this.lodOnState = cfg.lodEnabled;
    this.lodBiasState = cfg.lodBias;
    this.uniforms.frustumOn.value = cfg.frustumCulling ? 1 : 0;
    this.uniforms.occlusionOn.value = cfg.occlusionCulling ? 1 : 0;
    this.uniforms.lodOn.value = cfg.lodEnabled ? 1 : 0;
    this.uniforms.lodBias.value = cfg.lodBias;
  }

  /** Sync frustum planes, previous view row, and camera positions from `RenderSession`. */
  syncFrameCamera(params: {
    readonly frustumPlanes: readonly [Vector4, Vector4, Vector4, Vector4, Vector4, Vector4];
    readonly prevViewRow2: Vector4;
    readonly prevCamWorldPos: Vector3;
    readonly camWorldPos: Vector3;
    readonly nearPlane: number;
  }): void {
    this.uniforms.frustum0.value.copy(params.frustumPlanes[0]);
    this.uniforms.frustum1.value.copy(params.frustumPlanes[1]);
    this.uniforms.frustum2.value.copy(params.frustumPlanes[2]);
    this.uniforms.frustum3.value.copy(params.frustumPlanes[3]);
    this.uniforms.frustum4.value.copy(params.frustumPlanes[4]);
    this.uniforms.frustum5.value.copy(params.frustumPlanes[5]);
    this.uniforms.prevViewRow2.value.copy(params.prevViewRow2);
    this.uniforms.prevCamWorldPos.value.copy(params.prevCamWorldPos);
    this.uniforms.camWorldPos.value.copy(params.camWorldPos);
    this.uniforms.nearPlane.value = Math.max(0.01, params.nearPlane);
    this.uniforms.hizMip0Size.value.set(
      Math.max(1, Math.ceil(this.session.platform.width / 2)),
      Math.max(1, Math.ceil(this.session.platform.height / 2)),
    );
    this.uniforms.hizValid.value = this.hizValidState ? 1 : 0;
  }

  /** Register all opaque scene meshes for GPU frustum/Hi-Z indirect culling. */
  rebuildFromScene(opaqueItems: readonly MeshRenderItem[]): void {
    this.detachIndirectAfterGBuffer();
    this.sceneMeshes = [];
    this.batchedSubInstances = [];
    this.batchedSlotCursor = 0;
    this.batchedBoundsArray.fill(0);
    this.batchedVisibleArray.fill(1);
    const usedGeometries = new Set<BufferGeometry>();

    let slot = 0;
    let truncatedCount = 0;
    for (const item of opaqueItems) {
      if (slot >= MAX_CULLED_MESHES) {
        item.mesh.frustumCulled = true;
        truncatedCount += 1;
        continue;
      }
      const mesh = item.mesh;
      const maybeBatched = mesh as unknown as BatchedMesh & {
        isBatchedMesh?: boolean;
        instanceCount?: number;
        getGeometryIdAt?: (id: number) => number;
        getBoundingBoxAt?: (geoId: number, target: Box3) => Box3 | null;
        getVisibleAt?: (id: number) => boolean;
      };
      // §14.5: Enumerate every active BatchedMesh sub-instance into a contiguous
      // slot block `[baseSlot + id]` so `P02_GBuffer` / `P02b_Depth` vertex shaders
      // directly consume GPU `batchedVisibleRead[baseSlot + batchIndirectIndex]`!
      if (maybeBatched.isBatchedMesh) {
        const subCount = Math.max(0, maybeBatched.instanceCount ?? 0);
        const baseSlot = this.batchedSlotCursor;
        (maybeBatched.userData as Record<string, unknown>)['enjinBatchedCullBase'] = baseSlot;
        for (let id = 0; id < subCount && baseSlot + id < MAX_BATCHED_SUB_INSTANCES; id += 1) {
          let localBox = new Box3(new Vector3(-0.5, -0.5, -0.5), new Vector3(0.5, 0.5, 0.5));
          try {
            const geoId = maybeBatched.getGeometryIdAt?.(id);
            if (typeof geoId === 'number' && geoId >= 0) {
              const b = new Box3();
              if (maybeBatched.getBoundingBoxAt?.(geoId, b) && !b.isEmpty()) localBox = b;
            }
          } catch {
            // Skip deleted sparse instance handles cleanly (radius stays 0 -> culled)
            continue;
          }
          const subSlot = baseSlot + id;
          this.batchedSubInstances.push({
            mesh: maybeBatched,
            instanceId: id,
            localBox,
            slot: subSlot,
            wasVisible: maybeBatched.getVisibleAt ? maybeBatched.getVisibleAt(id) : true,
          });
          this.batchedVisibleArray[subSlot] = 1;
        }
        this.batchedSlotCursor = Math.min(MAX_BATCHED_SUB_INSTANCES, baseSlot + subCount);
        continue;
      }

      const geo = mesh.geometry;
      if (!geo || !geo.getAttribute('position')) continue;

      if (!geo.boundingBox) geo.computeBoundingBox();
      if (!geo.boundingSphere) geo.computeBoundingSphere();
      const baseLocalBox = (geo.boundingBox ?? new Box3(new Vector3(-1, -1, -1), new Vector3(1, 1, 1))).clone();
      const localBox = baseLocalBox.clone();
      const localSphere = (geo.boundingSphere ?? new Sphere(new Vector3(), 1)).clone();

      const maybeSkinned = mesh as unknown as SkinnedMesh & { isSkinnedMesh?: boolean };
      const maybeInstanced = mesh as unknown as InstancedMesh & { isInstancedMesh?: boolean };
      const isSkinned = Boolean(maybeSkinned.isSkinnedMesh);
      const isMorph = Boolean(geo.morphAttributes?.['position']?.length);
      const isInstanced = Boolean(maybeInstanced.isInstancedMesh);
      const isDynamic = isSkinned || isMorph || isInstanced || item.desc.flags > 0;

      // For InstancedMesh, compute the union bounding box across all active instances.
      if (isInstanced) {
        const inst = maybeInstanced;
        const m = new Matrix4();
        const union = new Box3();
        const tmp = new Box3();
        const count = Math.max(0, inst.count);
        for (let i = 0; i < count; i += 1) {
          inst.getMatrixAt(i, m);
          tmp.copy(baseLocalBox).applyMatrix4(m);
          union.union(tmp);
        }
        if (!union.isEmpty()) {
          localBox.copy(union);
          union.getBoundingSphere(localSphere);
        }
      }

      // Zero-copy geometry alias when multiple meshes share one BufferGeometry so
      // each mesh gets an independent `indirectOffset` without duplicating VRAM.
      let indirectGeo = geo;
      if (usedGeometries.has(geo)) {
        indirectGeo = createZeroCopyGeometryAlias(geo);
      } else {
        usedGeometries.add(geo);
      }

      const drawCount = geo.index
        ? Math.min(geo.index.count, geo.drawRange.count)
        : Math.min(geo.getAttribute('position').count, geo.drawRange.count);
      const firstIndex = Math.max(0, geo.drawRange.start);
      const baseInstanceCount = isInstanced ? Math.max(0, maybeInstanced.count) : 1;

      const entry: CulledSceneMeshEntry = {
        mesh,
        slot,
        originalGeometry: geo,
        indirectGeometry: indirectGeo,
        originalFrustumCulled: mesh.frustumCulled,
        isDynamic,
        isInstanced,
        allowOcclusion: !isInstanced,
        baseLocalBox,
        localBox,
        localSphere,
        drawCount,
        baseInstanceCount,
        firstIndex,
      };
      this.sceneMeshes.push(entry);

      // Seed GPU metadata + indirect defaults (visible)
      const metaBase = slot * 4;
      this.meshDrawMetaArray[metaBase] = drawCount;
      this.meshDrawMetaArray[metaBase + 1] = baseInstanceCount;
      this.meshDrawMetaArray[metaBase + 2] = firstIndex;
      this.meshDrawMetaArray[metaBase + 3] = 0;

      const indBase = slot * 5;
      this.meshIndirectArray[indBase] = drawCount;
      this.meshIndirectArray[indBase + 1] = baseInstanceCount;
      this.meshIndirectArray[indBase + 2] = firstIndex;
      this.meshIndirectArray[indBase + 3] = 0;
      this.meshIndirectArray[indBase + 4] = 0;

      slot += 1;
    }

    if (truncatedCount > 0) {
      console.warn(
        `[GpuCullingSystem] scene opaque mesh count (${slot + truncatedCount}) exceeds MAX_CULLED_MESHES (${MAX_CULLED_MESHES}); `
        + `${truncatedCount} mesh(es) kept on CPU frustum culling`,
      );
    }

    this.uniforms.meshCount.value = this.sceneMeshes.length;
    this.uniforms.batchedCount.value = this.batchedSlotCursor;
    this.uploadSceneBounds(true);
    this.meshDrawMetaAttr.needsUpdate = true;
    this.meshIndirectAttr.needsUpdate = true;
    this.batchedVisibleAttr.needsUpdate = true;
  }

  /** Upload world-space bounding spheres & half-extents for scene meshes. */
  private uploadSceneBounds(all: boolean): void {
    let boundsDirty = false;
    let metaDirty = false;

    for (const entry of this.sceneMeshes) {
      if (!all && !entry.isDynamic) continue;
      entry.mesh.updateWorldMatrix(true, false);

      // Keep InstancedMesh draw count & union AABB synchronized across runtime
      // spawn/despawn/motion so `drawIndexedIndirect` never uses stale counts or bounds.
      if (entry.isInstanced) {
        const inst = entry.mesh as unknown as InstancedMesh;
        const liveCount = Math.max(0, inst.count);
        if (liveCount !== entry.baseInstanceCount) {
          entry.baseInstanceCount = liveCount;
          this.meshDrawMetaArray[entry.slot * 4 + 1] = liveCount;
          metaDirty = true;
        }
        entry.localBox.makeEmpty();
        for (let i = 0; i < liveCount; i += 1) {
          inst.getMatrixAt(i, this.scratchInstMat);
          this.scratchInstBox.copy(entry.baseLocalBox).applyMatrix4(this.scratchInstMat);
          entry.localBox.union(this.scratchInstBox);
        }
        if (entry.localBox.isEmpty()) {
          entry.localBox.copy(entry.baseLocalBox);
        }
        entry.localBox.getBoundingSphere(entry.localSphere);
      }

      this.scratchBox.copy(entry.localBox).applyMatrix4(entry.mesh.matrixWorld);
      this.scratchBox.getCenter(this.scratchCenter);
      this.scratchBox.getSize(this.scratchSize);
      this.scratchSphere.copy(entry.localSphere).applyMatrix4(entry.mesh.matrixWorld);

      // Inflate skinned/morph/instanced bounds by 1.35x so animating limbs never pop.
      const inflate = entry.isDynamic ? 1.35 : 1.02;
      const hx = Math.max(0.05, this.scratchSize.x * 0.5 * inflate);
      const hy = Math.max(0.05, this.scratchSize.y * 0.5 * inflate);
      const hz = Math.max(0.05, this.scratchSize.z * 0.5 * inflate);
      const radius = Math.max(0.05, Math.hypot(hx, hy, hz), this.scratchSphere.radius * inflate);

      // Extra conservative cap on huge room-enclosing shells (in addition to
      // GPU `camDist > radius*1.15` and `inScreen` checks in `testHiZOcclusionNode`).
      const allowOcc = entry.allowOcclusion && radius < 25 ? 1 : 0;

      const base = entry.slot * 8;
      this.meshBoundsArray[base] = this.scratchCenter.x;
      this.meshBoundsArray[base + 1] = this.scratchCenter.y;
      this.meshBoundsArray[base + 2] = this.scratchCenter.z;
      this.meshBoundsArray[base + 3] = radius;
      this.meshBoundsArray[base + 4] = hx;
      this.meshBoundsArray[base + 5] = hy;
      this.meshBoundsArray[base + 6] = hz;
      this.meshBoundsArray[base + 7] = allowOcc;
      boundsDirty = true;
    }
    if (boundsDirty) this.meshBoundsAttr.needsUpdate = true;
    if (metaDirty) this.meshDrawMetaAttr.needsUpdate = true;

    // §14.5: Update BatchedMesh sub-instance world-space bounds every frame
    if (this.batchedSubInstances.length > 0) {
      for (const sub of this.batchedSubInstances) {
        sub.mesh.updateWorldMatrix(true, false);
        try {
          sub.mesh.getMatrixAt(sub.instanceId, this.scratchInstMat);
        } catch {
          continue;
        }
        this.scratchBox.copy(sub.localBox).applyMatrix4(this.scratchInstMat).applyMatrix4(sub.mesh.matrixWorld);
        this.scratchBox.getCenter(this.scratchCenter);
        this.scratchBox.getSize(this.scratchSize);
        const hx = Math.max(0.05, this.scratchSize.x * 0.55);
        const hy = Math.max(0.05, this.scratchSize.y * 0.55);
        const hz = Math.max(0.05, this.scratchSize.z * 0.55);
        const radius = Math.max(0.05, Math.hypot(hx, hy, hz));
        const base = sub.slot * 8;
        this.batchedBoundsArray[base] = this.scratchCenter.x;
        this.batchedBoundsArray[base + 1] = this.scratchCenter.y;
        this.batchedBoundsArray[base + 2] = this.scratchCenter.z;
        this.batchedBoundsArray[base + 3] = radius;
        this.batchedBoundsArray[base + 4] = hx;
        this.batchedBoundsArray[base + 5] = hy;
        this.batchedBoundsArray[base + 6] = hz;
        this.batchedBoundsArray[base + 7] = radius < 25 ? 1 : 0;
      }
      this.batchedBoundsAttr.needsUpdate = true;
    }
  }

  /** Register or update a scene's multi-LOD GPU-culled instanced crowd. */
  setCrowdInstances(instances: readonly CrowdInstanceSpec[]): void {
    const count = Math.min(instances.length, MAX_CROWD_INSTANCES);
    this.activeCrowdCount = count;
    this.uniforms.crowdCount.value = count;

    for (let i = 0; i < count; i += 1) {
      const spec = instances[i]!;
      writeMat4(this.crowdTransformsArray, i, spec.matrix);
      writeMat4(this.crowdPrevTransformsArray, i, spec.prevMatrix ?? spec.matrix);

      const e = spec.matrix.elements;
      // Extract maximum column scale so rotated/scaled crowd instances keep
      // a conservative world-space bounding sphere.
      const sx = Math.hypot(e[0]!, e[1]!, e[2]!);
      const sy = Math.hypot(e[4]!, e[5]!, e[6]!);
      const sz = Math.hypot(e[8]!, e[9]!, e[10]!);
      const maxScale = Math.max(sx, sy, sz, 1e-4);
      const bBase = i * 4;
      this.crowdBoundsArray[bBase] = e[12]!;
      this.crowdBoundsArray[bBase + 1] = e[13]!;
      this.crowdBoundsArray[bBase + 2] = e[14]!;
      this.crowdBoundsArray[bBase + 3] = Math.max(0.05, spec.radius * maxScale);

      this.crowdColorsArray[bBase] = spec.color[0];
      this.crowdColorsArray[bBase + 1] = spec.color[1];
      this.crowdColorsArray[bBase + 2] = spec.color[2];
      this.crowdColorsArray[bBase + 3] = spec.roughness;

      this.crowdLodParamsArray[bBase] = spec.lod0Distance;
      this.crowdLodParamsArray[bBase + 1] = spec.lod1Distance;
      this.crowdLodParamsArray[bBase + 2] = spec.allowOcclusion === false ? 0 : 1;
      this.crowdLodParamsArray[bBase + 3] = spec.metallic;

      // Default identity visibleIds for direct fallback when culling.enabled=false
      this.lodVisibleIdsArray[i] = i;
    }

    this.crowdTransformsAttr.needsUpdate = true;
    this.crowdPrevTransformsAttr.needsUpdate = true;
    this.crowdBoundsAttr.needsUpdate = true;
    this.crowdColorsAttr.needsUpdate = true;
    this.crowdLodParamsAttr.needsUpdate = true;
    this.lodVisibleIdsAttr.needsUpdate = true;
    this.seedDirectCrowdFallback();
  }

  /** Prepare CPU fallback indirect args (all instances drawn at LOD0) when `culling.enabled = false`. */
  private seedDirectCrowdFallback(): void {
    for (let i = 0; i < this.activeCrowdCount; i += 1) {
      this.lodVisibleIdsArray[i] = i;
    }
    this.lodVisibleIdsAttr.needsUpdate = true;
    this.lodIndirectArray[0] = this.crowdLodIndexCounts[0];
    this.lodIndirectArray[1] = this.activeCrowdCount;
    this.lodIndirectArray[2] = 0;
    this.lodIndirectArray[3] = 0;
    this.lodIndirectArray[4] = 0;
    this.lodIndirectArray[5] = this.crowdLodIndexCounts[1];
    this.lodIndirectArray[6] = 0;
    this.lodIndirectArray[10] = this.crowdLodIndexCounts[2];
    this.lodIndirectArray[11] = 0;
    this.lodIndirectAttr.needsUpdate = true;
  }

  /** Execute `P01c_GpuCull` compute kernels (ZERO CPU readback). */
  dispatch(): void {
    this.uploadSceneBounds(false);
    const gpu = asComputeRenderer(this.session.platform.renderer);
    gpu.compute(this.resetStatsKernel);
    if (this.sceneMeshes.length > 0) {
      gpu.compute(this.cullMeshesKernel);
    }
    if (this.batchedSubInstances.length > 0) {
      gpu.compute(this.cullBatchedKernel);
    }
    if (this.activeCrowdCount > 0) {
      gpu.compute(this.cullCrowdKernel);
    }
    this.localDispatchCount += 1;
  }

  /** §14.5: Synchronize Reversed-Z / Standard-Z depthFunc across GPU-culled crowd materials. */
  setCrowdDepthFunc(depthFunc: number): void {
    for (let lod = 0; lod < 3; lod += 1) {
      const gm = this.crowdGbufferMaterials[lod] as unknown as { depthFunc?: number };
      const dm = this.crowdDepthMaterials[lod] as unknown as { depthFunc?: number };
      const vm = this.crowdVisMaterials[lod] as unknown as { depthFunc?: number };
      if (gm.depthFunc !== depthFunc) gm.depthFunc = depthFunc;
      if (dm.depthFunc !== depthFunc) dm.depthFunc = depthFunc;
      if (vm.depthFunc !== depthFunc) vm.depthFunc = depthFunc;
    }
  }

  /** Bind GPU `drawIndexedIndirect` / `drawIndirect` args to opaque meshes for `P02_GBuffer`. */
  attachIndirectForGBuffer(): void {
    if (!this.cullingEnabledState) {
      if (this.activeCrowdCount > 0) this.seedDirectCrowdFallback();
      return;
    }
    for (const entry of this.sceneMeshes) {
      entry.mesh.geometry = entry.indirectGeometry;
      entry.mesh.frustumCulled = entry.isDynamic ? false : entry.originalFrustumCulled;
      const g = entry.indirectGeometry as unknown as {
        setIndirect(attr: unknown, offset?: number): void;
      };
      g.setIndirect(this.meshIndirectAttr, entry.slot * 20);
    }
    // §14.5: Enable GPU vertex-stage consumption of `batchedVisibleRead` (covering BOTH
    // 6-plane frustum AND Conservative Hi-Z occlusion from `cullBatchedKernel`, ZERO CPU loop!).
    this.batchedCullingActive.value = this.batchedSubInstances.length > 0 ? 1 : 0;
  }

  /** Detach indirect buffers after `P02_GBuffer` so `P01_Shadow` keeps drawing off-screen casters. */
  detachIndirectAfterGBuffer(): void {
    this.batchedCullingActive.value = 0;
    for (const entry of this.sceneMeshes) {
      const g = entry.indirectGeometry as unknown as {
        setIndirect(attr: unknown, offset?: number): void;
      };
      g.setIndirect(null, 0);
      entry.mesh.geometry = entry.originalGeometry;
      entry.mesh.frustumCulled = entry.originalFrustumCulled;
    }
  }

  /** Render the 3-tier GPU-culled indirect crowd into GBuffer ('gbuffer'), sceneDepth ('depth'), or RG32UI Visibility Buffer ('visibility'). */
  renderCrowd(mode: 'gbuffer' | 'depth' | 'visibility'): void {
    if (this.activeCrowdCount <= 0) return;
    for (let lod = 0; lod < 3; lod += 1) {
      this.crowdLodMeshes[lod]!.material = (
        mode === 'gbuffer'
          ? this.crowdGbufferMaterials[lod]!
          : mode === 'visibility'
            ? this.crowdVisMaterials[lod]!
            : this.crowdDepthMaterials[lod]!
      ) as Material;
    }
    const renderer = this.session.platform.renderer;
    const prevAutoClear = renderer.autoClear;
    renderer.autoClear = false;
    renderer.render(this.crowdScene, this.session.platform.camera);
    renderer.autoClear = prevAutoClear;
  }

  /** Asynchronous GPU storage-buffer readback for diagnostics & §7.2 verification harness. */
  async readStats(): Promise<GpuCullingStats> {
    const gpu = asComputeRenderer(this.session.platform.renderer);
    const [statsBuf, lodIndBuf] = await Promise.all([
      gpu.getArrayBufferAsync(this.statsAttr),
      gpu.getArrayBufferAsync(this.lodIndirectAttr),
    ]);
    const st = new Uint32Array(statsBuf);
    const ind = new Uint32Array(lodIndBuf);
    const slice5 = (base: number): readonly [number, number, number, number, number] => [
      ind[base] ?? 0,
      ind[base + 1] ?? 0,
      ind[base + 2] ?? 0,
      ind[base + 3] ?? 0,
      ind[base + 4] ?? 0,
    ];
    return {
      enabled: this.cullingEnabledState,
      frustumCulling: this.frustumOnState,
      occlusionCulling: this.occlusionOnState,
      lodEnabled: this.lodOnState,
      lodBias: this.lodBiasState,
      hizValid: this.hizValidState,
      meshTotal: this.cullingEnabledState ? (st[0] ?? 0) : this.sceneMeshes.length,
      meshVisible: this.cullingEnabledState ? (st[1] ?? 0) : this.sceneMeshes.length,
      meshCulledFrustum: this.cullingEnabledState ? (st[2] ?? 0) : 0,
      meshCulledOcclusion: this.cullingEnabledState ? (st[3] ?? 0) : 0,
      crowdTotal: this.cullingEnabledState ? (st[4] ?? 0) : this.activeCrowdCount,
      crowdVisible: this.cullingEnabledState ? (st[5] ?? 0) : this.activeCrowdCount,
      crowdCulledFrustum: this.cullingEnabledState ? (st[6] ?? 0) : 0,
      crowdCulledOcclusion: this.cullingEnabledState ? (st[7] ?? 0) : 0,
      batchedTotal: this.cullingEnabledState ? (st[12] ?? 0) : this.batchedSubInstances.length,
      batchedVisible: this.cullingEnabledState ? (st[13] ?? 0) : this.batchedSubInstances.length,
      batchedCulledFrustum: this.cullingEnabledState ? (st[14] ?? 0) : 0,
      batchedCulledOcclusion: this.cullingEnabledState ? (st[15] ?? 0) : 0,
      lod0Count: this.cullingEnabledState ? (st[8] ?? 0) : this.activeCrowdCount,
      lod1Count: this.cullingEnabledState ? (st[9] ?? 0) : 0,
      lod2Count: this.cullingEnabledState ? (st[10] ?? 0) : 0,
      dispatchCount: this.localDispatchCount,
      lodIndirectArgs: [slice5(0), slice5(5), slice5(10)],
    };
  }

  dispose(renderer?: WebGPURenderer): void {
    this.clear();
    for (const geo of this.crowdLodGeometries) geo.dispose();
    for (const mat of this.crowdGbufferMaterials) mat.dispose();
    for (const mat of this.crowdDepthMaterials) mat.dispose();
    disposeStorageAttributes(renderer, [
      this.meshBoundsAttr,
      this.meshDrawMetaAttr,
      this.meshIndirectAttr,
      this.crowdTransformsAttr,
      this.crowdPrevTransformsAttr,
      this.crowdBoundsAttr,
      this.crowdColorsAttr,
      this.crowdLodParamsAttr,
      this.lodVisibleIdsAttr,
      this.lodIndirectAttr,
      this.batchedBoundsAttr,
      this.batchedVisibleAttr,
      this.statsAttr,
    ]);
  }
}
