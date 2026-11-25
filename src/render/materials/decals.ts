/**
 * §6.5 Depth-Projected OBB Decals (`P03_Decal` · M4).
 *
 * Stores up to `MAX_DECALS = 16` oriented bounding box (OBB) decals in a
 * read-only WebGPU storage buffer (`8 x vec4` per decal):
 *  - d0: invWorldMatrix row 0 (transforms worldPos -> local box [-0.5, 0.5]^3)
 *  - d1: invWorldMatrix row 1
 *  - d2: invWorldMatrix row 2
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
  StorageBufferAttribute,
  disposeStorageAttributes,
  storage,
  uniform,
  type TslStorageAttribute,
  type TslStorageNode,
  type TslUniform,
} from '../../platform/three/tsl.js';

export const MAX_DECALS = 16;
export const DECAL_STRIDE_VEC4 = 8;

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
  readonly revision: number;
}

function patternCode(p: DecalSpec['pattern']): number {
  if (p === 'ring') return 1;
  if (p === 'stripes') return 2;
  return 0;
}

export class DecalDatabase {
  readonly data = new Float32Array(MAX_DECALS * DECAL_STRIDE_VEC4 * 4);
  readonly attribute: TslStorageAttribute;
  readonly bufferRead: TslStorageNode;
  readonly countUniform: TslUniform<number>;

  private specs: DecalSpec[] = [];
  private revisionCounter = 1;

  constructor() {
    this.attribute = new StorageBufferAttribute(this.data, 4);
    this.bufferRead = storage(
      this.attribute,
      'vec4',
      MAX_DECALS * DECAL_STRIDE_VEC4,
    ).toReadOnly();
    this.countUniform = uniform(0);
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
    this.countUniform.value = 0;
    this.revisionCounter += 1;
    this.attribute.needsUpdate = true;
  }

  setDecals(decals: readonly DecalSpec[]): void {
    this.specs = decals.slice(0, MAX_DECALS);
    this.data.fill(0);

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
    }

    this.countUniform.value = this.specs.length;
    this.revisionCounter += 1;
    this.attribute.needsUpdate = true;
  }

  getStats(): DecalDatabaseStats {
    return {
      count: this.specs.length,
      revision: this.revisionCounter,
    };
  }

  dispose(renderer?: WebGPURenderer): void {
    disposeStorageAttributes(renderer, [this.attribute]);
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
