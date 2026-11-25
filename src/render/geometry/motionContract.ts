/**
 * §7.1 Complete Dynamic Geometry Motion Contract (`motion_contract`).
 *
 * Computes perspective-correct per-pixel previous-frame UV motion deltas into
 * unclamped `rg16float` `G3.rg` (and unified reactive history-reset masks into
 * `G1.a` -> `VelocityBuffer.b`) for ALL dynamic geometry classes:
 *   1. Rigid moving meshes (`prevModelWorldMatrix`);
 *   2. Skinned Meshes (`SkinnedMesh`): independent per-character `prevBoneMatrices`
 *      slices in a GPU storage buffer, indexed via per-object `objectGroup`
 *      uniforms so two characters SHARING ONE `MeshBasicNodeMaterial` exhibit
 *      strictly zero velocity crosstalk;
 *   3. Morph Targets (`MorphStressTest`): per-mesh `prevMorphWeights` + cached
 *      per-geometry relative vertex deltas (handles both `morphTargetsRelative`
 *      true and false), applied strictly BEFORE skinning per glTF 2.0 spec;
 *   4. `InstancedMesh` & `BatchedMesh`: stable logical entity-ID slot tracker
 *      preserving exact previous matrices across despawn/compaction and
 *      emitting zero-streak `deltaUV = (0, 0)` + `reactive = 1.0` on newly
 *      spawned or re-bound instances so `P15_TemporalOutput` suppresses ghosting.
 *
 * Exact cancellation identity with `P03_Velocity`:
 *   P03 computes: `cameraMotion = currUV - proj(VP_{t-1} * P_curr)`
 *   P02 writes:   `G3.rg        = proj(VP_{t-1} * P_curr) - proj(VP_{t-1} * P_prev)`
 *   Sum:          `Velocity     = currUV - proj(VP_{t-1} * P_prev)` (exact!).
 */
import {
  Matrix4,
  Vector3,
  Vector4,
  type BatchedMesh,
  type BufferGeometry,
  type InstancedMesh,
  type Mesh,
  type Object3D,
  type SkinnedMesh,
  type WebGPURenderer,
} from 'three/webgpu';
import {
  Fn,
  If,
  Loop,
  StorageBufferAttribute,
  abs,
  attribute,
  batchIndirectIndex,
  disposeStorageAttributes,
  dotMatrixRows,
  float,
  instanceIndex,
  mat4,
  max,
  mix,
  positionGeometry,
  positionWorld,
  reference,
  select,
  step,
  storage,
  uint,
  uniform,
  varying,
  vec2,
  vec3,
  vec4,
  vertexIndex,
  type MatrixRowUniforms,
  type TslNode,
  type TslNodeBuilder,
  type TslStorageAttribute,
  type TslStorageNode,
} from '../../platform/three/tsl.js';

export const MAX_MOTION_BONE_SLOTS = 2048;
export const MAX_MOTION_MORPH_SLOTS = 1024;
export const MAX_MOTION_INSTANCE_SLOTS = 4096;

// ---------------------------------------------------------------------------
// Pure CPU Mathematical Oracles (unit-tested in `chapter7.test.ts`)
// ---------------------------------------------------------------------------

/** Project a world-space 3D point through `VP` into WebGPU top-left UV + clip.w. */
export function projectWorldToUvCpu(
  worldToClip: Matrix4,
  worldPos: Vector3,
): readonly [number, number, number] {
  const c = new Vector4(worldPos.x, worldPos.y, worldPos.z, 1).applyMatrix4(worldToClip);
  const safeW = Math.abs(c.w) > 1e-6 ? c.w : 1e-6;
  const ndcX = c.x / safeW;
  const ndcY = c.y / safeW;
  return [ndcX * 0.5 + 0.5, 0.5 - ndcY * 0.5, c.w];
}

/**
 * Exact object/deformation UV delta written to `G3.rg`:
 *   `deltaUV = uv(VP_{t-1} * P_curr) - uv(VP_{t-1} * P_prev)`
 * Adding `cameraMotion = uv_curr - uv(VP_{t-1} * P_curr)` yields exact
 * `uv_curr - uv(VP_{t-1} * P_prev)` even under simultaneous camera + object motion.
 */
export function computeObjectMotionDeltaUvCpu(
  prevWorldToClip: Matrix4,
  currWorldPos: Vector3,
  prevWorldPos: Vector3,
): readonly [number, number] {
  const [su, sv, sw] = projectWorldToUvCpu(prevWorldToClip, currWorldPos);
  const [pu, pv, pw] = projectWorldToUvCpu(prevWorldToClip, prevWorldPos);
  if (sw <= 1e-3 || pw <= 1e-3) return [0, 0];
  return [su - pu, sv - pv];
}

/** CPU oracle for glTF 2.0 relative (`morphTargetsRelative=true`) or absolute morph deformation. */
export function evalMorphPositionCpu(
  basePos: Vector3,
  targets: readonly Vector3[],
  weights: readonly number[],
  morphTargetsRelative = true,
): Vector3 {
  const n = Math.min(targets.length, weights.length);
  if (morphTargetsRelative) {
    const out = basePos.clone();
    for (let i = 0; i < n; i += 1) {
      const w = weights[i] ?? 0;
      if (w !== 0) out.addScaledVector(targets[i]!, w);
    }
    return out;
  }
  let sumW = 0;
  for (let i = 0; i < n; i += 1) sumW += weights[i] ?? 0;
  const out = basePos.clone().multiplyScalar(1 - sumW);
  for (let i = 0; i < n; i += 1) {
    const w = weights[i] ?? 0;
    if (w !== 0) out.addScaledVector(targets[i]!, w);
  }
  return out;
}

/** CPU oracle for Three.js / glTF 4-bone linear blend skinning. */
export function evalSkinnedPositionCpu(
  localPos: Vector3,
  bindMatrix: Matrix4,
  bindMatrixInverse: Matrix4,
  boneMatrices: readonly Matrix4[],
  skinIndex: readonly [number, number, number, number],
  skinWeight: readonly [number, number, number, number],
): Vector3 {
  const sv = new Vector4(localPos.x, localPos.y, localPos.z, 1).applyMatrix4(bindMatrix);
  const acc = new Vector4(0, 0, 0, 0);
  for (let j = 0; j < 4; j += 1) {
    const w = skinWeight[j] ?? 0;
    if (w === 0) continue;
    const bm = boneMatrices[skinIndex[j] ?? 0];
    if (!bm) continue;
    const t = sv.clone().applyMatrix4(bm);
    acc.x += t.x * w;
    acc.y += t.y * w;
    acc.z += t.z * w;
    acc.w += t.w * w;
  }
  acc.applyMatrix4(bindMatrixInverse);
  return new Vector3(acc.x, acc.y, acc.z);
}

export interface InstanceSlotSample {
  readonly entityId: number;
  readonly matrix: Matrix4;
}

export interface InstanceSlotReconcileResult {
  readonly prevMatrices: Matrix4[];
  readonly reactiveFlags: number[];
  readonly nextByEntityId: Map<number, Matrix4>;
}

/**
 * CPU oracle for stable-identity instance slot reconciliation across
 * spawn, despawn, and array compaction.
 */
export function reconcileInstanceSlotsCpu(
  prevByEntityId: ReadonlyMap<number, Matrix4>,
  currSlots: readonly InstanceSlotSample[],
  forceReset = false,
): InstanceSlotReconcileResult {
  const prevMatrices: Matrix4[] = [];
  const reactiveFlags: number[] = [];
  const nextByEntityId = new Map<number, Matrix4>();

  for (const slot of currSlots) {
    const prior = !forceReset ? prevByEntityId.get(slot.entityId) : undefined;
    if (prior) {
      prevMatrices.push(prior.clone());
      reactiveFlags.push(0);
    } else {
      // Newly spawned or reset: match current matrix so velocity delta == 0,
      // and emit reactive = 1 (except on full scene reset where history is already invalid).
      prevMatrices.push(slot.matrix.clone());
      reactiveFlags.push(forceReset ? 0 : 1);
    }
    nextByEntityId.set(slot.entityId, slot.matrix.clone());
  }
  return { prevMatrices, reactiveFlags, nextByEntityId };
}

// ---------------------------------------------------------------------------
// Per-Geometry Cached Relative Morph Position Delta Storage Buffer
// ---------------------------------------------------------------------------

interface MorphDeltaGpuCache {
  readonly attr: TslStorageAttribute;
  readonly morphCount: number;
  readonly vertexCount: number;
}

function getOrBuildMorphDeltaCache(geometry: BufferGeometry): MorphDeltaGpuCache | null {
  const morphPositions = geometry.morphAttributes?.['position'];
  const posAttr = geometry.getAttribute('position');
  if (!morphPositions || morphPositions.length === 0 || !posAttr) return null;

  const existing = geometry.userData['enjinMorphDeltaCache'] as MorphDeltaGpuCache | undefined;
  if (
    existing
    && existing.morphCount === morphPositions.length
    && existing.vertexCount === posAttr.count
  ) {
    return existing;
  }

  const morphCount = morphPositions.length;
  const vertexCount = posAttr.count;
  const isRelative = geometry.morphTargetsRelative === true;
  const data = new Float32Array(morphCount * vertexCount * 4);

  for (let m = 0; m < morphCount; m += 1) {
    const target = morphPositions[m]!;
    const baseOffset = m * vertexCount * 4;
    for (let v = 0; v < vertexCount; v += 1) {
      const tx = target.getX(v);
      const ty = target.getY(v);
      const tz = target.getZ(v);
      const dx = isRelative ? tx : tx - posAttr.getX(v);
      const dy = isRelative ? ty : ty - posAttr.getY(v);
      const dz = isRelative ? tz : tz - posAttr.getZ(v);
      const dst = baseOffset + v * 4;
      data[dst] = dx;
      data[dst + 1] = dy;
      data[dst + 2] = dz;
      data[dst + 3] = 0;
    }
  }

  const cache: MorphDeltaGpuCache = {
    attr: new StorageBufferAttribute(data, 4),
    morphCount,
    vertexCount,
  };
  geometry.userData['enjinMorphDeltaCache'] = cache;
  return cache;
}

// ---------------------------------------------------------------------------
// DynamicMotionSystem (GPU Storage Owner + Per-Object Tracker)
// ---------------------------------------------------------------------------

export interface DynamicMotionStats {
  readonly trackedObjects: number;
  readonly skinnedCount: number;
  readonly morphCount: number;
  readonly instancedCount: number;
  readonly batchedCount: number;
  readonly rigidDynamicCount: number;
  readonly activeBoneSlots: number;
  readonly activeMorphSlots: number;
  readonly activeInstanceSlots: number;
  readonly reactiveInstanceCount: number;
  readonly framePrepared: number;
  readonly frameCommitted: number;
}

interface TrackedObjectMotion {
  readonly mesh: Mesh;
  readonly kind: 'rigid' | 'skinned' | 'morph' | 'instanced' | 'batched';
  readonly isSkinned: boolean;
  readonly isMorph: boolean;
  readonly isInstanced: boolean;
  readonly isBatched: boolean;
  readonly boneOffset: number;
  readonly boneCount: number;
  readonly morphOffset: number;
  readonly morphCount: number;
  readonly instanceOffset: number;
  readonly instanceCapacity: number;
  readonly prevWorldMatrix: Matrix4;
  /** Latest committed bone matrices (`16 * boneCount` floats) copied to GPU before render. */
  prevBonesCpu: Float32Array | null;
  /** Latest committed morph weights (`morphCount` floats). */
  prevMorphCpu: Float32Array | null;
  /** Stable logical entity-ID -> previous instance local Matrix4. */
  prevByEntityId: Map<number, Matrix4>;
  /** Pending next-frame entity-ID -> current instance local Matrix4 (committed after P02). */
  currByEntityId: Map<number, Matrix4>;
  initialized: boolean;
  objectReactive: number;
  lastReactiveInstances: number;
}

const IDENTITY_MAT4 = new Matrix4();

function writeMat4ToVec4Buffer(dst: Float32Array, matSlot: number, m: Matrix4): void {
  const base = matSlot * 16;
  const e = m.elements;
  for (let i = 0; i < 16; i += 1) dst[base + i] = e[i]!;
}

function readInstanceIds(mesh: Mesh, count: number): number[] {
  const raw = mesh.userData?.['enjinInstanceIds'] as ArrayLike<number> | undefined;
  const out = new Array<number>(count);
  for (let i = 0; i < count; i += 1) {
    const id = raw && i < raw.length ? raw[i] : undefined;
    out[i] = id !== undefined ? id : i;
  }
  return out;
}

export class DynamicMotionSystem {
  readonly prevBonesAttr: TslStorageAttribute;
  readonly prevMorphWeightsAttr: TslStorageAttribute;
  readonly prevInstancesAttr: TslStorageAttribute;
  readonly instanceReactiveAttr: TslStorageAttribute;

  readonly prevBonesRead: TslStorageNode;
  readonly prevMorphWeightsRead: TslStorageNode;
  readonly prevInstancesRead: TslStorageNode;
  readonly instanceReactiveRead: TslStorageNode;

  private readonly prevBonesArray = new Float32Array(MAX_MOTION_BONE_SLOTS * 16);
  private readonly prevMorphArray = new Float32Array(MAX_MOTION_MORPH_SLOTS);
  private readonly prevInstancesArray = new Float32Array(MAX_MOTION_INSTANCE_SLOTS * 16);
  private readonly instanceReactiveArray = new Float32Array(MAX_MOTION_INSTANCE_SLOTS);

  private readonly tracked: TrackedObjectMotion[] = [];
  private readonly byObject = new Map<Object3D, TrackedObjectMotion>();
  private nextBoneSlot = 0;
  private nextMorphSlot = 0;
  private nextInstanceSlot = 0;
  private preparedFrameCount = 0;
  private committedFrameCount = 0;
  private readonly scratchMat = new Matrix4();
  private readonly scratchInstMat = new Matrix4();

  constructor() {
    // Initialize bone and instance slots to identity matrices so an uninitialized
    // read can never produce NaN or collapse vertices to the origin.
    for (let i = 0; i < MAX_MOTION_BONE_SLOTS; i += 1) {
      writeMat4ToVec4Buffer(this.prevBonesArray, i, IDENTITY_MAT4);
    }
    for (let i = 0; i < MAX_MOTION_INSTANCE_SLOTS; i += 1) {
      writeMat4ToVec4Buffer(this.prevInstancesArray, i, IDENTITY_MAT4);
    }

    this.prevBonesAttr = new StorageBufferAttribute(this.prevBonesArray, 4);
    this.prevMorphWeightsAttr = new StorageBufferAttribute(this.prevMorphArray, 1);
    this.prevInstancesAttr = new StorageBufferAttribute(this.prevInstancesArray, 4);
    this.instanceReactiveAttr = new StorageBufferAttribute(this.instanceReactiveArray, 1);

    this.prevBonesRead = storage(
      this.prevBonesAttr,
      'vec4',
      MAX_MOTION_BONE_SLOTS * 4,
    ).toReadOnly();
    this.prevMorphWeightsRead = storage(
      this.prevMorphWeightsAttr,
      'float',
      MAX_MOTION_MORPH_SLOTS,
    ).toReadOnly();
    this.prevInstancesRead = storage(
      this.prevInstancesAttr,
      'vec4',
      MAX_MOTION_INSTANCE_SLOTS * 4,
    ).toReadOnly();
    this.instanceReactiveRead = storage(
      this.instanceReactiveAttr,
      'float',
      MAX_MOTION_INSTANCE_SLOTS,
    ).toReadOnly();
  }

  /** Clear all tracked scene objects (called on scene switch / dispose). */
  clear(): void {
    this.tracked.length = 0;
    this.byObject.clear();
    this.nextBoneSlot = 0;
    this.nextMorphSlot = 0;
    this.nextInstanceSlot = 0;
    for (let i = 0; i < MAX_MOTION_BONE_SLOTS; i += 1) {
      writeMat4ToVec4Buffer(this.prevBonesArray, i, IDENTITY_MAT4);
    }
    for (let i = 0; i < MAX_MOTION_INSTANCE_SLOTS; i += 1) {
      writeMat4ToVec4Buffer(this.prevInstancesArray, i, IDENTITY_MAT4);
    }
    this.instanceReactiveArray.fill(0);
    this.prevMorphArray.fill(0);
    this.prevBonesAttr.needsUpdate = true;
    this.prevMorphWeightsAttr.needsUpdate = true;
    this.prevInstancesAttr.needsUpdate = true;
    this.instanceReactiveAttr.needsUpdate = true;
  }

  /** Register a dynamic mesh (rigid / SkinnedMesh / Morph / InstancedMesh / BatchedMesh). */
  registerMesh(mesh: Mesh, forceRigidDynamic = false): void {
    if (this.byObject.has(mesh)) return;
    const maybeSkinned = mesh as unknown as SkinnedMesh & { isSkinnedMesh?: boolean };
    const maybeInstanced = mesh as unknown as InstancedMesh & { isInstancedMesh?: boolean };
    const maybeBatched = mesh as unknown as BatchedMesh & {
      isBatchedMesh?: boolean;
      maxInstanceCount?: number;
      instanceCount?: number;
    };

    const isSkinned = Boolean(maybeSkinned.isSkinnedMesh && maybeSkinned.skeleton);
    const morphPositions = mesh.geometry?.morphAttributes?.['position'];
    const morphCount = Array.isArray(morphPositions) ? morphPositions.length : 0;
    const isMorph = morphCount > 0;
    const isBatched = Boolean(maybeBatched.isBatchedMesh);
    const isInstanced = !isBatched && Boolean(maybeInstanced.isInstancedMesh);

    if (!isSkinned && !isMorph && !isInstanced && !isBatched && !forceRigidDynamic) {
      return;
    }

    // Validate capacity upfront so an overflowing mesh never partially allocates
    // or aliases slot 0 (which would silently corrupt another object's motion!).
    const boneCount = isSkinned ? maybeSkinned.skeleton.bones.length : 0;
    const instanceCapacity = isInstanced
      ? Math.max(maybeInstanced.count, maybeInstanced.instanceMatrix?.count ?? 0)
      : isBatched
        ? Math.max(maybeBatched.maxInstanceCount ?? 0, maybeBatched.instanceCount ?? 0)
        : 0;

    if (
      (isSkinned && (boneCount <= 0 || this.nextBoneSlot + boneCount > MAX_MOTION_BONE_SLOTS))
      || (isMorph && this.nextMorphSlot + morphCount > MAX_MOTION_MORPH_SLOTS)
      || ((isInstanced || isBatched) && (instanceCapacity <= 0 || this.nextInstanceSlot + instanceCapacity > MAX_MOTION_INSTANCE_SLOTS))
    ) {
      console.warn(
        `[DynamicMotionSystem] capacity exceeded for mesh "${mesh.name || 'unnamed'}" `
        + `(bones ${this.nextBoneSlot}+${boneCount}/${MAX_MOTION_BONE_SLOTS}, `
        + `morphs ${this.nextMorphSlot}+${morphCount}/${MAX_MOTION_MORPH_SLOTS}, `
        + `instances ${this.nextInstanceSlot}+${instanceCapacity}/${MAX_MOTION_INSTANCE_SLOTS})`,
      );
      return;
    }

    let boneOffset = -1;
    if (isSkinned) {
      boneOffset = this.nextBoneSlot;
      this.nextBoneSlot += boneCount;
    }

    let morphOffset = -1;
    if (isMorph) {
      morphOffset = this.nextMorphSlot;
      this.nextMorphSlot += morphCount;
      getOrBuildMorphDeltaCache(mesh.geometry);
    }

    let instanceOffset = -1;
    if (isInstanced || isBatched) {
      instanceOffset = this.nextInstanceSlot;
      this.nextInstanceSlot += instanceCapacity;
    }

    mesh.updateWorldMatrix(true, false);
    const entry: TrackedObjectMotion = {
      mesh,
      kind: isSkinned
        ? 'skinned'
        : isMorph
          ? 'morph'
          : isBatched
            ? 'batched'
            : isInstanced
              ? 'instanced'
              : 'rigid',
      isSkinned,
      isMorph,
      isInstanced,
      isBatched,
      boneOffset,
      boneCount,
      morphOffset,
      morphCount,
      instanceOffset,
      instanceCapacity,
      prevWorldMatrix: mesh.matrixWorld.clone(),
      prevBonesCpu: boneCount > 0 ? new Float32Array(boneCount * 16) : null,
      prevMorphCpu: morphCount > 0 ? new Float32Array(morphCount) : null,
      prevByEntityId: new Map(),
      currByEntityId: new Map(),
      initialized: false,
      objectReactive: 0,
      lastReactiveInstances: 0,
    };

    this.tracked.push(entry);
    this.byObject.set(mesh, entry);
  }

  /** Assign stable logical entity IDs for an `InstancedMesh` or `BatchedMesh`. */
  setInstanceIds(mesh: Mesh, ids: readonly number[]): void {
    mesh.userData['enjinInstanceIds'] = [...ids];
  }

  /** Reset previous-frame transforms on scene load or camera cut (never on lighting edits). */
  resetHistory(): void {
    for (const entry of this.tracked) {
      entry.initialized = false;
      entry.prevByEntityId.clear();
      entry.currByEntityId.clear();
      entry.objectReactive = 0;
      entry.lastReactiveInstances = 0;
    }
  }

  /**
   * Prepare GPU previous-frame buffers for the upcoming frame `t` BEFORE `P02_GBuffer`.
   *
   * - Updates current `matrixWorld` & `skeleton.update()` on tracked meshes;
   * - Uploads previous-frame bone matrices and previous-frame morph weights;
   * - Reconciles `InstancedMesh` / `BatchedMesh` logical entity IDs against the
   *   committed `prevByEntityId` map (zero spike across compaction, reactive=1 on spawn).
   */
  prepareFrame(historyCut = false): void {
    this.preparedFrameCount += 1;
    let bonesDirty = false;
    let morphDirty = false;
    let instDirty = false;

    for (const entry of this.tracked) {
      const { mesh } = entry;
      // SkinnedMesh bones are children of the mesh (or scene root) so we must update
      // descendant matrices before calling `skeleton.update()` so boneMatrices match
      // the exact pose rendered in this frame.
      mesh.updateWorldMatrix(true, entry.isSkinned);
      const resetThis = historyCut || !entry.initialized;

      // 1. World matrix
      if (resetThis) {
        entry.prevWorldMatrix.copy(mesh.matrixWorld);
        entry.objectReactive = 0;
      }

      // 2. SkinnedMesh: ensure current skeleton is up-to-date, upload PREVIOUS frame's bones
      if (entry.isSkinned && entry.boneOffset >= 0 && entry.prevBonesCpu) {
        const skinned = mesh as unknown as SkinnedMesh;
        skinned.skeleton.update();
        if (resetThis && skinned.skeleton.boneMatrices) {
          entry.prevBonesCpu.set(skinned.skeleton.boneMatrices);
        }
        this.prevBonesArray.set(entry.prevBonesCpu, entry.boneOffset * 16);
        bonesDirty = true;
      }

      // 3. Morph Targets: upload PREVIOUS frame's morphTargetInfluences
      if (entry.isMorph && entry.morphOffset >= 0 && entry.prevMorphCpu) {
        const influences = mesh.morphTargetInfluences ?? [];
        if (resetThis) {
          for (let i = 0; i < entry.morphCount; i += 1) {
            entry.prevMorphCpu[i] = influences[i] ?? 0;
          }
        }
        for (let i = 0; i < entry.morphCount; i += 1) {
          this.prevMorphArray[entry.morphOffset + i] = entry.prevMorphCpu[i] ?? 0;
        }
        morphDirty = true;
      }

      // 4. InstancedMesh / BatchedMesh: reconcile logical entity IDs
      // For InstancedMesh, draw slot is dense [0..count-1].
      // For BatchedMesh, `batchIndirectIndex` indexes sparse instance handles in [0..capacity-1],
      // so we iterate across the full capacity and skip inactive/deleted handles cleanly.
      if ((entry.isInstanced || entry.isBatched) && entry.instanceOffset >= 0) {
        const slotLimit = entry.isInstanced
          ? Math.min((mesh as unknown as InstancedMesh).count, entry.instanceCapacity)
          : entry.instanceCapacity;
        const ids = readInstanceIds(mesh, entry.instanceCapacity);
        entry.currByEntityId.clear();
        let reactiveCount = 0;

        const batchedLike = entry.isBatched
          ? (mesh as unknown as BatchedMesh & {
              _instanceInfo?: ReadonlyArray<{ readonly active?: boolean } | undefined>;
              instanceCount?: number;
            })
          : null;

        for (let i = 0; i < entry.instanceCapacity; i += 1) {
          const gpuSlot = entry.instanceOffset + i;
          let slotActive = i < slotLimit;
          if (batchedLike && slotActive) {
            const info = batchedLike._instanceInfo;
            if (Array.isArray(info)) {
              slotActive = Boolean(info[i]?.active);
            } else {
              slotActive = i < (batchedLike.instanceCount ?? slotLimit);
            }
          }

          if (!slotActive) {
            writeMat4ToVec4Buffer(this.prevInstancesArray, gpuSlot, IDENTITY_MAT4);
            this.instanceReactiveArray[gpuSlot] = 0;
            continue;
          }

          if (entry.isInstanced) {
            (mesh as unknown as InstancedMesh).getMatrixAt(i, this.scratchInstMat);
          } else {
            try {
              (mesh as unknown as BatchedMesh).getMatrixAt(i, this.scratchInstMat);
            } catch {
              writeMat4ToVec4Buffer(this.prevInstancesArray, gpuSlot, IDENTITY_MAT4);
              this.instanceReactiveArray[gpuSlot] = 0;
              continue;
            }
          }
          const entityId = ids[i]!;
          const prior = !resetThis ? entry.prevByEntityId.get(entityId) : undefined;
          if (prior) {
            writeMat4ToVec4Buffer(this.prevInstancesArray, gpuSlot, prior);
            this.instanceReactiveArray[gpuSlot] = 0;
          } else {
            writeMat4ToVec4Buffer(this.prevInstancesArray, gpuSlot, this.scratchInstMat);
            const r = resetThis ? 0 : 1;
            this.instanceReactiveArray[gpuSlot] = r;
            if (r > 0) reactiveCount += 1;
          }
          entry.currByEntityId.set(entityId, this.scratchInstMat.clone());
        }

        entry.lastReactiveInstances = reactiveCount;
        instDirty = true;
      }
    }

    if (bonesDirty) this.prevBonesAttr.needsUpdate = true;
    if (morphDirty) this.prevMorphWeightsAttr.needsUpdate = true;
    if (instDirty) {
      this.prevInstancesAttr.needsUpdate = true;
      this.instanceReactiveAttr.needsUpdate = true;
    }
  }

  /**
   * Commit frame `t` transforms as frame `t+1`'s previous state (called right
   * AFTER `P02_GBuffer` finishes rendering frame `t`).
   */
  commitFrame(): void {
    this.committedFrameCount += 1;
    for (const entry of this.tracked) {
      const { mesh } = entry;
      entry.prevWorldMatrix.copy(mesh.matrixWorld);
      entry.objectReactive = 0;

      if (entry.isSkinned && entry.prevBonesCpu) {
        const skinned = mesh as unknown as SkinnedMesh;
        mesh.updateWorldMatrix(true, true);
        skinned.skeleton.update();
        if (skinned.skeleton.boneMatrices) {
          entry.prevBonesCpu.set(skinned.skeleton.boneMatrices);
        }
      }

      if (entry.isMorph && entry.prevMorphCpu) {
        const influences = mesh.morphTargetInfluences ?? [];
        for (let i = 0; i < entry.morphCount; i += 1) {
          entry.prevMorphCpu[i] = influences[i] ?? 0;
        }
      }

      if (entry.isInstanced || entry.isBatched) {
        entry.prevByEntityId.clear();
        for (const [id, m] of entry.currByEntityId) {
          entry.prevByEntityId.set(id, m.clone());
        }
      }

      entry.initialized = true;
    }
  }

  /** Per-object uniform helper: previous world matrix (identity/curr for untracked static meshes). */
  getPrevWorldMatrix(object: unknown): Matrix4 {
    const obj = object as Object3D | undefined;
    const entry = obj ? this.byObject.get(obj) : undefined;
    if (entry) return entry.prevWorldMatrix;
    if (obj?.matrixWorld) return obj.matrixWorld;
    return this.scratchMat.identity();
  }

  /**
   * Per-object uniform helper: fills `vec4(boneOffset, morphOffset, instOffset, flags)`
   * where `flags`: bit 0 = hasDynamicMotion, bit 1 = objectReactive.
   */
  fillMotionHeader(object: unknown, target: Vector4): void {
    const obj = object as Object3D | undefined;
    const entry = obj ? this.byObject.get(obj) : undefined;
    if (!entry) {
      target.set(0, 0, 0, 0);
      return;
    }
    const flags = 1 + (entry.objectReactive > 0.5 ? 2 : 0);
    target.set(
      Math.max(0, entry.boneOffset),
      Math.max(0, entry.morphOffset),
      Math.max(0, entry.instanceOffset),
      flags,
    );
  }

  /**
   * Build the TSL vertex+fragment dynamic motion evaluation node for `P02_GBuffer`.
   *
   * Returns `vec3(deltaUV.x, deltaUV.y, reactive)` where:
   *  - `deltaUV` is perspective-exact `uv(VP_{t-1} * P_curr) - uv(VP_{t-1} * P_prev)`;
   *  - `reactive` is `1.0` when an instance spawned / swapped slot this frame, else `0.0`.
   *
   * Uses Three.js r187 per-object `objectGroup` uniforms via `onObjectUpdate`, so
   * multiple characters/meshes SHARING ONE `MeshBasicNodeMaterial` remain 100% isolated.
   */
  buildDynamicMotionNode(prevWorldToClipRows: MatrixRowUniforms): TslNode {
    const prevModelWorld = uniform(new Matrix4()).onObjectUpdate(({ object }, self) => {
      self.value.copy(this.getPrevWorldMatrix(object));
    });
    const motionHeader = uniform(new Vector4(0, 0, 0, 0)).onObjectUpdate(({ object }, self) => {
      this.fillMotionHeader(object, self.value);
    });

    const loadMat4FromStorage = (buf: TslStorageNode, matSlot: TslNode): TslNode => {
      const base = matSlot.mul(uint(4));
      return mat4(
        buf.element(base),
        buf.element(base.add(uint(1))),
        buf.element(base.add(uint(2))),
        buf.element(base.add(uint(3))),
      );
    };

    const evalFn = Fn((builder: TslNodeBuilder) => {
      const obj = builder.object as (Mesh & {
        isSkinnedMesh?: boolean;
        isInstancedMesh?: boolean;
        isBatchedMesh?: boolean;
      }) | undefined;
      const geo = builder.geometry as BufferGeometry | undefined;

      const isSkinned = Boolean(obj?.isSkinnedMesh);
      const isBatched = Boolean(obj?.isBatchedMesh);
      const isInstanced = !isBatched && Boolean(obj?.isInstancedMesh);
      const morphCache = geo ? getOrBuildMorphDeltaCache(geo) : null;

      // Encapsulate ALL vertex-stage imperative mutations (.toVar / Loop / If / .assign)
      // inside a vertex Fn() BEFORE wrapping in `varying(...)` so Three.js TSL emits
      // morph, skinning, and instancing inside the VERTEX shader (never dropped into
      // the fragment flow stack!).
      const computePrevVertexData = Fn(() => {
        const prevLocal = positionGeometry.toVar();

        if (morphCache) {
          const morphDeltaRead = storage(
            morphCache.attr,
            'vec4',
            morphCache.morphCount * morphCache.vertexCount,
          ).toReadOnly();
          const morphBase = uint(motionHeader.y);
          const vCount = uint(morphCache.vertexCount);
          Loop(morphCache.morphCount, ({ i }) => {
            const prevW = this.prevMorphWeightsRead.element(morphBase.add(uint(i)));
            If(abs(prevW).greaterThan(0.000001), () => {
              const delta = morphDeltaRead.element(uint(i).mul(vCount).add(vertexIndex)).xyz;
              prevLocal.addAssign(delta.mul(prevW));
            });
          });
        }

        if (isSkinned) {
          const skinIndexNode = attribute('skinIndex', 'uvec4');
          const skinWeightNode = attribute('skinWeight', 'vec4');
          const bindMatrixNode = reference('bindMatrix', 'mat4');
          const bindMatrixInverseNode = reference('bindMatrixInverse', 'mat4');
          const boneBase = uint(motionHeader.x);

          const bm0 = loadMat4FromStorage(this.prevBonesRead, boneBase.add(skinIndexNode.x));
          const bm1 = loadMat4FromStorage(this.prevBonesRead, boneBase.add(skinIndexNode.y));
          const bm2 = loadMat4FromStorage(this.prevBonesRead, boneBase.add(skinIndexNode.z));
          const bm3 = loadMat4FromStorage(this.prevBonesRead, boneBase.add(skinIndexNode.w));

          const skinVertex = bindMatrixNode.mul(vec4(prevLocal, float(1)));
          const skinned = bm0.mul(skinVertex).mul(skinWeightNode.x)
            .add(bm1.mul(skinVertex).mul(skinWeightNode.y))
            .add(bm2.mul(skinVertex).mul(skinWeightNode.z))
            .add(bm3.mul(skinVertex).mul(skinWeightNode.w));
          prevLocal.assign(bindMatrixInverseNode.mul(skinned).xyz);
        }

        const instReactive = float(0).toVar();
        if (isInstanced || isBatched) {
          const instBase = uint(motionHeader.z);
          const drawSlot = isBatched ? uint(batchIndirectIndex) : instanceIndex;
          const fullSlot = instBase.add(drawSlot);
          const prevInstMat = loadMat4FromStorage(this.prevInstancesRead, fullSlot);
          prevLocal.assign(prevInstMat.mul(vec4(prevLocal, float(1))).xyz);
          instReactive.assign(this.instanceReactiveRead.element(fullSlot));
        }

        const prevWorldPos = prevModelWorld.mul(vec4(prevLocal, float(1))).xyz;
        const objReactive = step(float(1.5), motionHeader.w);
        const totalReactive = max(objReactive, instReactive);
        return vec4(prevWorldPos, totalReactive);
      });

      const vPrevWorldReactive = varying(computePrevVertexData(), 'vEnjinPrevWorldReactive');
      const vHasDyn = varying(step(float(0.5), motionHeader.w), 'vEnjinHasDyn');

      // Fragment-stage projection of BOTH exact rasterized `positionWorld` (guaranteed
      // post-morph/skin/instance/batch from Three.js setupPosition) and `vPrevWorldReactive.xyz`
      // through `prevWorldToClipRows` (`P_{t-1} * V_{t-1}`), yielding bit-exact zero
      // delta when curr === prev and perspective-exact signed UV velocity when moving.
      const staticPrevClip = dotMatrixRows(prevWorldToClipRows, vec4(positionWorld, float(1)));
      const truePrevClip = dotMatrixRows(prevWorldToClipRows, vec4(vPrevWorldReactive.xyz, float(1)));

      const safeSW = select(
        abs(staticPrevClip.w).greaterThan(0.0001),
        staticPrevClip.w,
        float(0.0001),
      );
      const safeTW = select(
        abs(truePrevClip.w).greaterThan(0.0001),
        truePrevClip.w,
        float(0.0001),
      );
      const staticNdc = staticPrevClip.xyz.div(safeSW);
      const trueNdc = truePrevClip.xyz.div(safeTW);
      const staticUV = vec2(staticNdc.x.mul(0.5).add(0.5), float(0.5).sub(staticNdc.y.mul(0.5)));
      const trueUV = vec2(trueNdc.x.mul(0.5).add(0.5), float(0.5).sub(trueNdc.y.mul(0.5)));

      const validClip = step(float(0.001), staticPrevClip.w).mul(step(float(0.001), truePrevClip.w));
      const reactive = step(float(0.5), vPrevWorldReactive.w).mul(step(float(0.5), vHasDyn));
      const active = step(float(0.5), vHasDyn).mul(float(1).sub(reactive)).mul(validClip);
      const deltaUV = mix(vec2(0, 0), staticUV.sub(trueUV), active);

      return vec3(deltaUV, reactive);
    });

    return evalFn.once()();
  }

  getStats(): DynamicMotionStats {
    let skinnedCount = 0;
    let morphCount = 0;
    let instancedCount = 0;
    let batchedCount = 0;
    let rigidDynamicCount = 0;
    let reactiveInstanceCount = 0;
    for (const e of this.tracked) {
      if (e.isSkinned) skinnedCount += 1;
      if (e.isMorph) morphCount += 1;
      if (e.isInstanced) instancedCount += 1;
      if (e.isBatched) batchedCount += 1;
      if (e.kind === 'rigid') rigidDynamicCount += 1;
      reactiveInstanceCount += e.lastReactiveInstances;
    }
    return {
      trackedObjects: this.tracked.length,
      skinnedCount,
      morphCount,
      instancedCount,
      batchedCount,
      rigidDynamicCount,
      activeBoneSlots: this.nextBoneSlot,
      activeMorphSlots: this.nextMorphSlot,
      activeInstanceSlots: this.nextInstanceSlot,
      reactiveInstanceCount,
      framePrepared: this.preparedFrameCount,
      frameCommitted: this.committedFrameCount,
    };
  }

  dispose(renderer?: WebGPURenderer): void {
    this.clear();
    disposeStorageAttributes(renderer, [
      this.prevBonesAttr,
      this.prevMorphWeightsAttr,
      this.prevInstancesAttr,
      this.instanceReactiveAttr,
    ]);
  }
}
