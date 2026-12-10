/**
 * §6.5 / §14.5 Clustered Depth-Projected OBB Decals (`P02c_DecalCluster` + `P03_Decal` · M4).
 *
 * Stores up to `MAX_DECALS = 256` oriented bounding box (OBB) decals in a
 * read-only WebGPU storage buffer (`8 x vec4` per decal) plus a world-space
 * bounding sphere table (`vec4(centerWorld, circumRadius)`) consumed by
 * `P02c_DecalCluster` (`16×9×8` frustum clusters, max 32 decals/cluster).
 *
 *  - d0..d2: invWorldMatrix rows 0..2 (transforms worldPos -> local box [-0.5, 0.5]^3)
 *  - d3: (albedo.r, albedo.g, albedo.b, opacity)
 *  - d4: (roughness, metallic, normalStrength, patternCode)
 *  - d5: (projAxisWorld.x, projAxisWorld.y, projAxisWorld.z, angleFadeMinDot)
 *  - d6: (tangentWorld.x, tangentWorld.y, tangentWorld.z, blendRoughMetalMask)
 *  - d7: (bitangentWorld.x, bitangentWorld.y, bitangentWorld.z, reactiveStrength)
 *
 * `patternCode`:
 *  - 0 = solid / soft-edged badge
 *  - 1 = concentric target / hazard ring decal (clear visual & normal bump test)
 *  - 2 = diagonal caution stripes decal
 */
import { Euler, Matrix4, Quaternion, Vector3, type WebGPURenderer } from 'three/webgpu';
import {
  Fn,
  If,
  Loop,
  StorageBufferAttribute,
  asComputeRenderer,
  clamp,
  disposeStorageAttributes,
  dot,
  exp,
  float,
  floor,
  localId,
  log,
  max,
  min,
  storage,
  uint,
  uniform,
  vec2,
  vec3,
  workgroupId,
  type TslNode,
  type TslStorageAttribute,
  type TslStorageNode,
  type TslUniform,
} from '../../platform/three/tsl.js';
import type { LocalSignal } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';

export const MAX_DECALS = 256;
export const DECAL_STRIDE_VEC4 = 8;
export const DECAL_CLUSTER_X = 16;
export const DECAL_CLUSTER_Y = 9;
export const DECAL_CLUSTER_Z = 8;
export const DECAL_CLUSTER_COUNT = DECAL_CLUSTER_X * DECAL_CLUSTER_Y * DECAL_CLUSTER_Z;
export const MAX_DECALS_PER_CLUSTER = 32;
export const DECAL_CLUSTER_SIGNAL: LocalSignal = 'mat:DecalClusterGrid';

export interface DecalSpec {
  readonly id: string;
  readonly position: readonly [number, number, number];
  /** Euler XYZ rotation in radians. Local +Y is the default projection normal. */
  readonly rotation?: readonly [number, number, number] | undefined;
  /** Full box extents (width, projectionDepth, length) in metres. */
  readonly size: readonly [number, number, number];
  readonly albedo: readonly [number, number, number];
  readonly opacity: number;
  readonly roughness: number;
  readonly metallic?: number | undefined;
  readonly normalStrength?: number | undefined;
  readonly pattern?: 'solid' | 'ring' | 'stripes' | undefined;
  readonly angleFadeMinDot?: number | undefined;
  readonly reactiveStrength?: number | undefined;
}

export interface DecalDatabaseStats {
  readonly count: number;
  readonly maxCapacity: number;
  readonly revision: number;
  readonly clusteredEnabled: boolean;
  readonly clusterGrid: readonly [number, number, number];
}

function patternCode(p: DecalSpec['pattern']): number {
  if (p === 'ring') return 1;
  if (p === 'stripes') return 2;
  return 0;
}

/**
 * Pure CPU oracle matching `P02c_DecalCluster` world->view offset transform:
 * `camWorldRow0..2` store the ROWS of `camera.matrixWorld` (`R`), so world -> view
 * multiplies by the transpose COLUMNS (`R^T * rel`), NOT `R * rel`.
 */
export function transformWorldToViewOffsetCpu(
  rel: readonly [number, number, number],
  row0: readonly [number, number, number],
  row1: readonly [number, number, number],
  row2: readonly [number, number, number],
): readonly [number, number, number] {
  return [
    rel[0] * row0[0] + rel[1] * row1[0] + rel[2] * row2[0],
    rel[0] * row0[1] + rel[1] * row1[1] + rel[2] * row2[1],
    rel[0] * row0[2] + rel[1] * row1[2] + rel[2] * row2[2],
  ];
}

export class DecalDatabase {
  readonly data = new Float32Array(MAX_DECALS * DECAL_STRIDE_VEC4 * 4);
  readonly boundsData = new Float32Array(MAX_DECALS * 4);
  readonly attribute: TslStorageAttribute;
  readonly boundsAttribute: TslStorageAttribute;
  readonly bufferRead: TslStorageNode;
  readonly boundsRead: TslStorageNode;
  readonly countUniform: TslUniform<number>;
  /** §14.5 Clustered OBB Decal grid (`16×9×8` clusters, max `32` decals/cluster). */
  readonly clusterCountsAttr: TslStorageAttribute;
  readonly clusterIndicesAttr: TslStorageAttribute;
  readonly clusterCountsRead: TslStorageNode;
  readonly clusterIndicesRead: TslStorageNode;

  private clusterKernel: TslNode | null = null;
  private specs: DecalSpec[] = [];
  private revisionCounter = 1;

  constructor() {
    this.attribute = new StorageBufferAttribute(this.data, 4);
    this.boundsAttribute = new StorageBufferAttribute(this.boundsData, 4);
    this.bufferRead = storage(
      this.attribute,
      'vec4',
      MAX_DECALS * DECAL_STRIDE_VEC4,
    ).toReadOnly();
    this.boundsRead = storage(
      this.boundsAttribute,
      'vec4',
      MAX_DECALS,
    ).toReadOnly();
    this.countUniform = uniform(0);

    this.clusterCountsAttr = new StorageBufferAttribute(
      DECAL_CLUSTER_COUNT,
      1,
      Uint32Array,
    ) as TslStorageAttribute;
    this.clusterIndicesAttr = new StorageBufferAttribute(
      DECAL_CLUSTER_COUNT * MAX_DECALS_PER_CLUSTER,
      1,
      Uint32Array,
    ) as TslStorageAttribute;
    this.clusterCountsRead = storage(this.clusterCountsAttr, 'uint', DECAL_CLUSTER_COUNT).toReadOnly();
    this.clusterIndicesRead = storage(
      this.clusterIndicesAttr,
      'uint',
      DECAL_CLUSTER_COUNT * MAX_DECALS_PER_CLUSTER,
    ).toReadOnly();
  }

  /** Build & dispatch `P02c_DecalCluster` compute pass culling up to 256 OBB decals per 3D frustum cluster. */
  dispatchClusters(session: RenderSession): void {
    if (!this.clusterKernel) {
      const f = session.frameUniforms;
      const countsRW = storage(this.clusterCountsAttr, 'uint', DECAL_CLUSTER_COUNT);
      const indicesRW = storage(this.clusterIndicesAttr, 'uint', DECAL_CLUSTER_COUNT * MAX_DECALS_PER_CLUSTER);

      this.clusterKernel = Fn(() => {
        const cx = workgroupId.x.mul(uint(4)).add(localId.x);
        const cy = workgroupId.y.mul(uint(4)).add(localId.y);
        const cz = workgroupId.z.mul(uint(2)).add(localId.z);
        If(
          cx.lessThan(uint(DECAL_CLUSTER_X))
            .and(cy.lessThan(uint(DECAL_CLUSTER_Y)))
            .and(cz.lessThan(uint(DECAL_CLUSTER_Z))),
          () => {
            const clusterId = cz.mul(uint(DECAL_CLUSTER_X * DECAL_CLUSTER_Y))
              .add(cy.mul(uint(DECAL_CLUSTER_X)))
              .add(cx);
            const near = max(f.camNear, float(0.05));
            const far = max(f.camFar, near.add(1.0));
            const logRatio = log(far.div(near));
            const z0 = near.mul(exp(float(cz).div(float(DECAL_CLUSTER_Z)).mul(logRatio)));
            const z1 = near.mul(exp(float(cz.add(uint(1))).div(float(DECAL_CLUSTER_Z)).mul(logRatio)));

            const u0 = float(cx).div(float(DECAL_CLUSTER_X)).mul(2).sub(1);
            const u1 = float(cx.add(uint(1))).div(float(DECAL_CLUSTER_X)).mul(2).sub(1);
            // WebGPU UV top-left -> NDC Y (+1 at top, -1 at bottom)
            const vTop = float(1).sub(float(cy).div(float(DECAL_CLUSTER_Y)).mul(2));
            const vBot = float(1).sub(float(cy.add(uint(1))).div(float(DECAL_CLUSTER_Y)).mul(2));

            const halfH0 = z0.mul(f.camTanHalfFov);
            const halfW0 = halfH0.mul(f.camAspect);
            const halfH1 = z1.mul(f.camTanHalfFov);
            const halfW1 = halfH1.mul(f.camAspect);

            const minX = min(min(u0.mul(halfW0), u1.mul(halfW0)), min(u0.mul(halfW1), u1.mul(halfW1)));
            const maxX = max(max(u0.mul(halfW0), u1.mul(halfW0)), max(u0.mul(halfW1), u1.mul(halfW1)));
            const minY = min(min(vBot.mul(halfH0), vTop.mul(halfH0)), min(vBot.mul(halfH1), vTop.mul(halfH1)));
            const maxY = max(max(vBot.mul(halfH0), vTop.mul(halfH0)), max(vBot.mul(halfH1), vTop.mul(halfH1)));
            const aabbMin = vec3(minX, minY, z1.negate());
            const aabbMax = vec3(maxX, maxY, z0.negate());

            const baseOut = clusterId.mul(uint(MAX_DECALS_PER_CLUSTER));
            const found = uint(0).toVar('dcFound');
            const total = uint(clamp(this.countUniform, float(0), float(MAX_DECALS)));

            Loop({ start: uint(0), end: total, type: 'uint', condition: '<', name: 'di' }, ({ di }) => {
              If(found.lessThan(uint(MAX_DECALS_PER_CLUSTER)), () => {
                const bs = this.boundsRead.element(di);
                // Transform decal center world -> view using camera world matrix transpose (R^T * rel:
                // camWorldRow0..2 hold rows of camera.matrixWorld, so world->view dots against COLUMNS).
                const camWorldPos = vec3(
                  f.camWorldRow0.w,
                  f.camWorldRow1.w,
                  f.camWorldRow2.w,
                );
                const rel = bs.xyz.sub(camWorldPos).toVar();
                const r0 = f.camWorldRow0;
                const r1 = f.camWorldRow1;
                const r2 = f.camWorldRow2;
                const cView = vec3(
                  rel.x.mul(r0.x).add(rel.y.mul(r1.x)).add(rel.z.mul(r2.x)),
                  rel.x.mul(r0.y).add(rel.y.mul(r1.y)).add(rel.z.mul(r2.y)),
                  rel.x.mul(r0.z).add(rel.y.mul(r1.z)).add(rel.z.mul(r2.z)),
                ).toVar();
                // Sphere-AABB squared distance check
                const clampedP = clamp(cView, aabbMin, aabbMax);
                const delta = cView.sub(clampedP);
                const distSq = dot(delta, delta);
                const r = bs.w;
                If(distSq.lessThanEqual(r.mul(r)), () => {
                  indicesRW.element(baseOut.add(found)).assign(di);
                  found.addAssign(uint(1));
                });
              });
            });
            countsRW.element(clusterId).assign(found);
          },
        );
        return float(0);
      })().computeKernel([4, 4, 2]);
    }

    const gpu = asComputeRenderer(session.platform.renderer);
    gpu.compute(this.clusterKernel, [
      Math.ceil(DECAL_CLUSTER_X / 4),
      Math.ceil(DECAL_CLUSTER_Y / 4),
      Math.ceil(DECAL_CLUSTER_Z / 2),
    ]);
  }

  /** TSL helper mapping `(screenUV, linearViewZ)` -> decal cluster ID `0..1151`. */
  clusterIndexTsl(session: RenderSession, screenUV: TslNode, viewZ: TslNode): TslNode {
    const f = session.frameUniforms;
    const near = max(f.camNear, float(0.05));
    const far = max(f.camFar, near.add(1.0));
    const zNorm = clamp(log(max(viewZ, near).div(near)).div(max(log(far.div(near)), float(1e-4))), float(0), float(0.9999));
    const cx = clamp(floor(screenUV.x.mul(DECAL_CLUSTER_X)), float(0), float(DECAL_CLUSTER_X - 1));
    const cy = clamp(floor(screenUV.y.mul(DECAL_CLUSTER_Y)), float(0), float(DECAL_CLUSTER_Y - 1));
    const cz = clamp(floor(zNorm.mul(DECAL_CLUSTER_Z)), float(0), float(DECAL_CLUSTER_Z - 1));
    return uint(cz.mul(DECAL_CLUSTER_X * DECAL_CLUSTER_Y).add(cy.mul(DECAL_CLUSTER_X)).add(cx));
  }

  get count(): number {
    return this.specs.length;
  }

  get revision(): number {
    return this.revisionCounter;
  }

  clear(): void {
    if (this.specs.length === 0) return;
    this.specs = [];
    this.data.fill(0);
    this.boundsData.fill(0);
    this.countUniform.value = 0;
    this.revisionCounter += 1;
    this.attribute.needsUpdate = true;
    this.boundsAttribute.needsUpdate = true;
  }

  setDecals(decals: readonly DecalSpec[]): void {
    this.specs = decals.slice(0, MAX_DECALS);
    this.data.fill(0);
    this.boundsData.fill(0);

    const pos = new Vector3();
    const euler = new Euler();
    const quat = new Quaternion();
    const scale = new Vector3();
    const world = new Matrix4();
    const invWorld = new Matrix4();
    const axisX = new Vector3();
    const axisY = new Vector3();
    const axisZ = new Vector3();

    for (let i = 0; i < this.specs.length; i += 1) {
      const s = this.specs[i]!;
      pos.set(s.position[0], s.position[1], s.position[2]);
      const rot = s.rotation ?? [0, 0, 0];
      euler.set(rot[0], rot[1], rot[2], 'XYZ');
      quat.setFromEuler(euler);
      scale.set(
        Math.max(0.01, s.size[0]),
        Math.max(0.01, s.size[1]),
        Math.max(0.01, s.size[2]),
      );
      world.compose(pos, quat, scale);
      invWorld.copy(world).invert();

      // Three Matrix4 stores column-major elements `e[col*4 + row]`.
      const e = invWorld.elements;
      const base = i * DECAL_STRIDE_VEC4 * 4;
      // Row 0..2 of invWorld
      this.data[base + 0] = e[0]!; this.data[base + 1] = e[4]!; this.data[base + 2] = e[8]!; this.data[base + 3] = e[12]!;
      this.data[base + 4] = e[1]!; this.data[base + 5] = e[5]!; this.data[base + 6] = e[9]!; this.data[base + 7] = e[13]!;
      this.data[base + 8] = e[2]!; this.data[base + 9] = e[6]!; this.data[base + 10] = e[10]!; this.data[base + 11] = e[14]!;

      // d3: albedo.rgb, opacity
      this.data[base + 12] = s.albedo[0];
      this.data[base + 13] = s.albedo[1];
      this.data[base + 14] = s.albedo[2];
      this.data[base + 15] = Math.max(0, Math.min(1, s.opacity));

      // d4: roughness, metallic, normalStrength, patternCode
      this.data[base + 16] = Math.max(0.04, Math.min(1, s.roughness));
      this.data[base + 17] = Math.max(0, Math.min(1, s.metallic ?? 0));
      this.data[base + 18] = Math.max(0, Math.min(2, s.normalStrength ?? 0.5));
      this.data[base + 19] = patternCode(s.pattern);

      // World basis axes of the decal box (+Y is projection normal, +X/+Z are tangent/bitangent)
      axisX.set(1, 0, 0).applyQuaternion(quat).normalize();
      axisY.set(0, 1, 0).applyQuaternion(quat).normalize();
      axisZ.set(0, 0, 1).applyQuaternion(quat).normalize();

      // d5: projAxisWorld, angleFadeMinDot
      this.data[base + 20] = axisY.x;
      this.data[base + 21] = axisY.y;
      this.data[base + 22] = axisY.z;
      this.data[base + 23] = Math.max(-1, Math.min(0.95, s.angleFadeMinDot ?? 0.25));

      // d6: tangentWorld, blendRoughMetalMask (1 = write roughness/metallic)
      this.data[base + 24] = axisX.x;
      this.data[base + 25] = axisX.y;
      this.data[base + 26] = axisX.z;
      this.data[base + 27] = 1;

      // d7: bitangentWorld, reactiveStrength
      this.data[base + 28] = axisZ.x;
      this.data[base + 29] = axisZ.y;
      this.data[base + 30] = axisZ.z;
      this.data[base + 31] = Math.max(0, Math.min(1, s.reactiveStrength ?? 1));

      // World-space bounding sphere for P02c_DecalCluster
      const bsOff = i * 4;
      this.boundsData[bsOff] = pos.x;
      this.boundsData[bsOff + 1] = pos.y;
      this.boundsData[bsOff + 2] = pos.z;
      this.boundsData[bsOff + 3] = 0.5 * Math.hypot(scale.x, scale.y, scale.z) * 1.05;
    }

    this.countUniform.value = this.specs.length;
    this.revisionCounter += 1;
    this.attribute.needsUpdate = true;
    this.boundsAttribute.needsUpdate = true;
  }

  getStats(): DecalDatabaseStats {
    return {
      count: this.specs.length,
      maxCapacity: MAX_DECALS,
      revision: this.revisionCounter,
      clusteredEnabled: true,
      clusterGrid: [DECAL_CLUSTER_X, DECAL_CLUSTER_Y, DECAL_CLUSTER_Z],
    };
  }

  dispose(renderer?: WebGPURenderer): void {
    disposeStorageAttributes(renderer, [
      this.attribute,
      this.boundsAttribute,
      this.clusterCountsAttr,
      this.clusterIndicesAttr,
    ]);
    this.specs.length = 0;
  }
}

/** CPU oracle for OBB decal containment, angle fade and reactive mask. */
export function evaluateDecalCpu(
  decal: DecalSpec,
  worldPos: readonly [number, number, number],
  worldNormal: readonly [number, number, number],
): { readonly inside: boolean; readonly alpha: number; readonly reactive: number; readonly uv: [number, number] } {
  const pos = new Vector3(decal.position[0], decal.position[1], decal.position[2]);
  const rot = decal.rotation ?? [0, 0, 0];
  const quat = new Quaternion().setFromEuler(new Euler(rot[0], rot[1], rot[2], 'XYZ'));
  const scale = new Vector3(
    Math.max(0.01, decal.size[0]),
    Math.max(0.01, decal.size[1]),
    Math.max(0.01, decal.size[2]),
  );
  const invWorld = new Matrix4().compose(pos, quat, scale).invert();
  const local = new Vector3(worldPos[0], worldPos[1], worldPos[2]).applyMatrix4(invWorld);

  if (Math.abs(local.x) > 0.5 || Math.abs(local.y) > 0.5 || Math.abs(local.z) > 0.5) {
    return { inside: false, alpha: 0, reactive: 0, uv: [0, 0] };
  }

  const projAxis = new Vector3(0, 1, 0).applyQuaternion(quat).normalize();
  const cosA = worldNormal[0] * projAxis.x + worldNormal[1] * projAxis.y + worldNormal[2] * projAxis.z;
  const minDot = decal.angleFadeMinDot ?? 0.25;
  const angleFade = Math.max(0, Math.min(1, (cosA - minDot) / Math.max(1 - minDot, 0.05)));
  const edgeX = Math.max(0, Math.min(1, (0.5 - Math.abs(local.x)) / 0.08));
  const edgeZ = Math.max(0, Math.min(1, (0.5 - Math.abs(local.z)) / 0.08));
  const alpha = decal.opacity * angleFade * edgeX * edgeZ;
  const reactive = alpha > 0.01 ? (decal.reactiveStrength ?? 1) * alpha : 0;
  return {
    inside: true,
    alpha,
    reactive,
    uv: [local.x + 0.5, local.z + 0.5],
  };
}
