import { describe, expect, it } from 'vitest';
import {
  BatchedMesh,
  BoxGeometry,
  InstancedMesh,
  Matrix4,
  Mesh,
  MeshBasicNodeMaterial,
  PerspectiveCamera,
  Quaternion,
  Vector3,
  Vector4,
} from 'three/webgpu';
import { extractWebGpuFrustumPlanes } from '../../platform/three/frameMatrices.js';
import {
  DynamicMotionSystem,
  MAX_MOTION_INSTANCE_SLOTS,
  computeObjectMotionDeltaUvCpu,
  evalMorphPositionCpu,
  evalSkinnedPositionCpu,
  projectWorldToUvCpu,
  reconcileInstanceSlotsCpu,
} from './motionContract.js';
import {
  selectDistanceLodCpu,
  shouldInvalidateHiZOnToggle,
  testHiZOcclusionCpu,
  testSphereFrustumCpu,
} from './gpuCulling.js';
import type { HiZCell, HiZMipDimension } from '../reflection/hizPyramid.js';

function makeCamera(pos: [number, number, number], target: [number, number, number]): PerspectiveCamera {
  const cam = new PerspectiveCamera(54, 16 / 9, 0.1, 100);
  cam.position.set(pos[0], pos[1], pos[2]);
  cam.lookAt(target[0], target[1], target[2]);
  cam.updateProjectionMatrix();
  cam.updateMatrixWorld(true);
  return cam;
}

describe('§7.1 Dynamic Geometry Motion Contract (CPU Oracles)', () => {
  it('cancels cameraMotion + objectDeltaUV exactly without double-counting when both camera and object move', () => {
    const prevCam = makeCamera([0, 1.8, 6.0], [0, 1.2, 0]);
    const currCam = makeCamera([0.35, 1.85, 5.75], [0.1, 1.2, 0]);

    const prevVP = new Matrix4().multiplyMatrices(prevCam.projectionMatrix, prevCam.matrixWorldInverse);
    const currVP = new Matrix4().multiplyMatrices(currCam.projectionMatrix, currCam.matrixWorldInverse);

    const prevWorld = new Vector3(-0.6, 1.1, 0.4);
    const currWorld = new Vector3(-0.25, 1.28, 0.25);

    const currUV = projectWorldToUvCpu(currVP, currWorld)!;
    const truePrevUV = projectWorldToUvCpu(prevVP, prevWorld)!;
    const staticPrevUV = projectWorldToUvCpu(prevVP, currWorld)!;

    // P03_Velocity cameraMotion = currUV - uv(VP_{t-1} * P_curr)
    const camMotionX = currUV[0] - staticPrevUV[0];
    const camMotionY = currUV[1] - staticPrevUV[1];
    // P02_GBuffer G3.rg deltaUV = uv(VP_{t-1} * P_curr) - uv(VP_{t-1} * P_prev)
    const [dx, dy] = computeObjectMotionDeltaUvCpu(prevVP, currWorld, prevWorld);

    // Sum must equal exact ground-truth screen velocity currUV - truePrevUV!
    expect(camMotionX + dx).toBeCloseTo(currUV[0] - truePrevUV[0], 6);
    expect(camMotionY + dy).toBeCloseTo(currUV[1] - truePrevUV[1], 6);

    // Static object under moving camera produces strictly zero object deltaUV
    const [sdx, sdy] = computeObjectMotionDeltaUvCpu(prevVP, currWorld, currWorld);
    expect(sdx).toBe(0);
    expect(sdy).toBe(0);
  });

  it('evaluates relative and absolute 8-target morph deformation accurately', () => {
    const base = new Vector3(1, 2, 3);
    const deltas = [
      new Vector3(0.5, 0, 0),
      new Vector3(0, -0.4, 0),
      new Vector3(0, 0, 0.8),
      new Vector3(0.1, 0.2, -0.1),
    ];
    const weights = [0.5, 0.25, 1.0, 0.5];

    const rel = evalMorphPositionCpu(base, deltas, weights, true);
    expect(rel.x).toBeCloseTo(1 + 0.25 + 0.05, 6);
    expect(rel.y).toBeCloseTo(2 - 0.1 + 0.1, 6);
    expect(rel.z).toBeCloseTo(3 + 0.8 - 0.05, 6);

    const absTargets = [new Vector3(3, 2, 3), new Vector3(1, 6, 3)];
    const abs = evalMorphPositionCpu(base, absTargets, [0.25, 0.5], false);
    // (1 - 0.75)*(1,2,3) + 0.25*(3,2,3) + 0.5*(1,6,3) = (1.5, 4.0, 3.0)
    expect(abs.x).toBeCloseTo(1.5, 6);
    expect(abs.y).toBeCloseTo(4.0, 6);
    expect(abs.z).toBeCloseTo(3.0, 6);
  });

  it('evaluates multi-bone skeletal skinning and isolates two independent skeletons', () => {
    const bindMat = new Matrix4().makeTranslation(0, 0.5, 0);
    const bindInv = bindMat.clone().invert();
    const boneA0 = new Matrix4().makeRotationY(Math.PI / 4);
    const boneA1 = new Matrix4().makeTranslation(0.4, 0.2, 0);
    const boneB0 = new Matrix4().identity();
    const boneB1 = new Matrix4().identity();

    const p = new Vector3(0.2, 0.3, 0.1);
    const skinnedA = evalSkinnedPositionCpu(
      p,
      bindMat,
      bindInv,
      [boneA0, boneA1],
      [0, 1, 0, 0],
      [0.6, 0.4, 0, 0],
    );
    const skinnedB = evalSkinnedPositionCpu(
      p,
      bindMat,
      bindInv,
      [boneB0, boneB1],
      [0, 1, 0, 0],
      [0.6, 0.4, 0, 0],
    );

    // Identity skeleton preserves rest position
    expect(skinnedB.distanceTo(p)).toBeLessThan(1e-6);
    // Active skeleton moves vertex cleanly
    expect(skinnedA.distanceTo(p)).toBeGreaterThan(0.15);
  });

  it('tracks logical entityIds across Instanced/Batched array compaction with Reactive spawn reset', () => {
    const prevByEntity = new Map<number, Matrix4>([
      [100, new Matrix4().makeTranslation(0, 0, 0)],
      [101, new Matrix4().makeTranslation(1, 0, 0)],
      [102, new Matrix4().makeTranslation(2, 0, 0)],
      [103, new Matrix4().makeTranslation(3, 0, 0)],
    ]);

    // Delete entityId=101, compact 102 & 103 down by 1 index, and spawn brand-new entityId=999
    const currentSlots = [
      { entityId: 100, matrix: new Matrix4().makeTranslation(0.1, 0, 0) },
      { entityId: 102, matrix: new Matrix4().makeTranslation(2.1, 0, 0) },
      { entityId: 103, matrix: new Matrix4().makeTranslation(3.1, 0, 0) },
      { entityId: 999, matrix: new Matrix4().makeTranslation(5.0, 1.0, 0) },
    ];

    const res = reconcileInstanceSlotsCpu(prevByEntity, currentSlots, false);
    // Survivors match their OWN prior matrix despite slot index shifting!
    expect(res.reactiveFlags[0]).toBe(0);
    expect(res.prevMatrices[0]!.elements[12]).toBeCloseTo(0, 6);
    expect(res.reactiveFlags[1]).toBe(0);
    expect(res.prevMatrices[1]!.elements[12]).toBeCloseTo(2, 6);
    expect(res.reactiveFlags[2]).toBe(0);
    expect(res.prevMatrices[2]!.elements[12]).toBeCloseTo(3, 6);
    // Newly spawned entity gets reactive=1 and prevMatrix=currMatrix (zero fake trail velocity!)
    expect(res.reactiveFlags[3]).toBe(1);
    expect(res.prevMatrices[3]!.elements[12]).toBeCloseTo(5.0, 6);
    expect(res.prevMatrices[3]!.elements[13]).toBeCloseTo(1.0, 6);
  });
});

describe('§7.2 GPU Frustum Culling, ConservativeHiZ Occlusion & Distance LOD (CPU Oracles)', () => {
  it('extracts WebGPU [0,1] frustum planes and culls out-of-frustum spheres accurately', () => {
    const cam = makeCamera([0, 1.6, 5.0], [0, 1.6, 0.0]);
    const vp = new Matrix4().multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse);
    const planes = extractWebGpuFrustumPlanes(vp);
    expect(planes).toHaveLength(6);

    // Center in front of camera (z = 0, dist = 5m): visible
    expect(testSphereFrustumCpu(planes, 0, 1.6, 0, 0.5)).toBe(true);
    // Behind camera (z = +10): culled
    expect(testSphereFrustumCpu(planes, 0, 1.6, 10, 0.5)).toBe(false);
    // Far past far plane (z = -150, dist = 155m > 100m): culled
    expect(testSphereFrustumCpu(planes, 0, 1.6, -150, 0.5)).toBe(false);
    // Far left outside frustum (x = -20 at z = 0): culled
    expect(testSphereFrustumCpu(planes, -20, 1.6, 0, 0.5)).toBe(false);
    // Straddling near plane (z = 4.95, radius = 0.5): conservatively visible
    expect(testSphereFrustumCpu(planes, 0, 1.6, 4.95, 0.5)).toBe(true);
  });

  it('conservatively occlusion-culls objects behind solid Hi-Z occluders without false culls', () => {
    const cam = makeCamera([0, 2.0, 7.0], [0, 1.5, -3.0]);
    const prevVP = new Matrix4().multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse);
    const ve = cam.matrixWorldInverse.elements;
    const prevViewRow2 = new Vector4(ve[2]!, ve[6]!, ve[10]!, ve[14]!);

    // Construct a synthetic 6-level Hi-Z pyramid where the central screen band
    // has a solid occluder wall at depth z = 10.5m (corresponding to world z ≈ -3.5m)
    // and the upper sky region has `hasGeometry = 0`.
    const dims: HiZMipDimension[] = [
      { level: 0, width: 64, height: 36 },
      { level: 1, width: 32, height: 18 },
      { level: 2, width: 16, height: 9 },
      { level: 3, width: 8, height: 5 },
      { level: 4, width: 4, height: 3 },
      { level: 5, width: 2, height: 2 },
    ];
    const mips: HiZCell[][] = dims.map((d) => {
      const cells: HiZCell[] = [];
      for (let y = 0; y < d.height; y += 1) {
        for (let x = 0; x < d.width; x += 1) {
          const u = (x + 0.5) / d.width;
          const v = (y + 0.5) / d.height;
          const inWall = u > 0.25 && u < 0.75 && v > 0.30 && v < 0.85;
          cells.push(inWall
            ? { maxNormDepth: 0.25, minZ: 10.2, maxZ: 10.8, hasGeometry: 1 }
            : { maxNormDepth: 0, minZ: 0, maxZ: 0, hasGeometry: 0 });
        }
      }
      return cells;
    });

    // 1. Object completely behind wall at z = -9.0 (distance ~16m >> wall maxZ 10.8m): OCCLUDED!
    const behind = testHiZOcclusionCpu({
      prevWorldToClip: prevVP,
      prevViewRow2,
      prevCamWorldPos: cam.position,
      nearPlane: cam.near,
      mips,
      dims,
      center: new Vector3(0, 1.2, -9.0),
      halfExtents: new Vector3(0.3, 0.3, 0.3),
      radius: 0.52,
    });
    expect(behind.occluded).toBe(true);

    // 2. Object in FRONT of wall at z = 1.0 (distance ~6m < wall maxZ 10.8m): VISIBLE!
    const front = testHiZOcclusionCpu({
      prevWorldToClip: prevVP,
      prevViewRow2,
      prevCamWorldPos: cam.position,
      nearPlane: cam.near,
      mips,
      dims,
      center: new Vector3(0, 1.2, 1.0),
      halfExtents: new Vector3(0.3, 0.3, 0.3),
      radius: 0.52,
    });
    expect(front.occluded).toBe(false);

    // 3. Object peeking into sky region (`hasGeometry = 0`): CONSERVATIVELY VISIBLE!
    const peeking = testHiZOcclusionCpu({
      prevWorldToClip: prevVP,
      prevViewRow2,
      prevCamWorldPos: cam.position,
      nearPlane: cam.near,
      mips,
      dims,
      center: new Vector3(0, 4.5, -9.0),
      halfExtents: new Vector3(0.3, 0.3, 0.3),
      radius: 0.52,
    });
    expect(peeking.occluded).toBe(false);

    // 4. Camera inside bounding sphere: NEVER culled!
    const enclosing = testHiZOcclusionCpu({
      prevWorldToClip: prevVP,
      prevViewRow2,
      prevCamWorldPos: cam.position,
      nearPlane: cam.near,
      mips,
      dims,
      center: cam.position.clone().add(new Vector3(0, 0, -0.5)),
      halfExtents: new Vector3(2, 2, 2),
      radius: 3.5,
    });
    expect(enclosing.occluded).toBe(false);
  });

  it('selects distance LOD monotonically and respects lodEnabled & lodBias', () => {
    expect(selectDistanceLodCpu(8, 1.0, 12.5, 20.0, true)).toBe(0);
    expect(selectDistanceLodCpu(15, 1.0, 12.5, 20.0, true)).toBe(1);
    expect(selectDistanceLodCpu(24, 1.0, 12.5, 20.0, true)).toBe(2);

    // Increasing lodBias shifts medium instances into coarser LOD2
    expect(selectDistanceLodCpu(15, 1.6, 12.5, 20.0, true)).toBe(2);
    // Decreasing lodBias keeps medium instances at high-detail LOD0
    expect(selectDistanceLodCpu(15, 0.5, 12.5, 20.0, true)).toBe(0);
    // Disabling LOD forces all instances to LOD0
    expect(selectDistanceLodCpu(28, 2.0, 12.5, 20.0, false)).toBe(0);
  });
});

describe('§7 Review Hardening: DynamicMotionSystem & GpuCullingSystem lifecycle contracts', () => {
  it('clears byObject on DynamicMotionSystem.clear() so reused meshes re-register cleanly', () => {
    const motion = new DynamicMotionSystem();
    const mesh = new Mesh(new BoxGeometry(1, 1, 1), new MeshBasicNodeMaterial());
    motion.registerMesh(mesh, true);
    expect(motion.getStats().trackedObjects).toBe(1);

    motion.clear();
    expect(motion.getStats().trackedObjects).toBe(0);

    motion.registerMesh(mesh, true);
    expect(motion.getStats().trackedObjects).toBe(1);
    expect(motion.getStats().rigidDynamicCount).toBe(1);
  });

  it('refuses capacity-overflowing InstancedMesh registration without aliasing slot 0', () => {
    const motion = new DynamicMotionSystem();
    const mat = new MeshBasicNodeMaterial();
    const small = new InstancedMesh(new BoxGeometry(0.5, 0.5, 0.5), mat, 4);
    motion.registerMesh(small);
    expect(motion.getStats().trackedObjects).toBe(1);
    expect(motion.getStats().activeInstanceSlots).toBe(4);

    const overflow = new InstancedMesh(
      new BoxGeometry(0.5, 0.5, 0.5),
      mat,
      MAX_MOTION_INSTANCE_SLOTS,
    );
    motion.registerMesh(overflow);
    expect(motion.getStats().trackedObjects).toBe(1);
    expect(motion.getStats().activeInstanceSlots).toBe(4);
  });

  it('keeps sparse BatchedMesh instance handles aligned to their exact GPU slots after deleteInstance', () => {
    const motion = new DynamicMotionSystem();
    const batched = new BatchedMesh(4, 24 * 4, 36 * 4, new MeshBasicNodeMaterial());
    const box = new BoxGeometry(0.4, 0.4, 0.4);
    const geoId = batched.addGeometry(box);
    const id0 = batched.addInstance(geoId);
    const id1 = batched.addInstance(geoId);
    const id2 = batched.addInstance(geoId);

    batched.setMatrixAt(id0, new Matrix4().makeTranslation(1, 0, 0));
    batched.setMatrixAt(id1, new Matrix4().makeTranslation(2, 0, 0));
    batched.setMatrixAt(id2, new Matrix4().makeTranslation(3, 0, 0));
    batched.userData['enjinInstanceIds'] = [10, 20, 30];

    motion.registerMesh(batched);
    motion.prepareFrame(true);
    motion.commitFrame();

    // Delete middle handle `id1` and move `id2` to x = 5: sparse handle `id2` must keep its
    // exact slot (`id2`) and remember prev x = 3 (not reactive!)
    batched.deleteInstance(id1);
    batched.setMatrixAt(id2, new Matrix4().makeTranslation(5, 0, 0));
    motion.prepareFrame(false);

    expect(motion.getStats().reactiveInstanceCount).toBe(0);
    const prevArr = motion.prevInstancesAttr.array as Float32Array;
    const slot2Base = id2 * 16;
    expect(prevArr[slot2Base + 12]).toBeCloseTo(3, 5);
    const slot1Base = id1 * 16;
    // Deleted handle slot is reset to identity (translation x = 0)
    expect(prevArr[slot1Base + 12]).toBeCloseTo(0, 5);
  });

  it('flags Hi-Z invalidation whenever culling.enabled or occlusionCulling toggles false -> true', () => {
    // Re-enabling occlusion culling -> must invalidate
    expect(shouldInvalidateHiZOnToggle(true, false, true, true)).toBe(true);
    // Re-enabling master culling switch -> must invalidate
    expect(shouldInvalidateHiZOnToggle(false, true, true, true)).toBe(true);
    // Turning off -> no invalidation needed
    expect(shouldInvalidateHiZOnToggle(true, true, true, false)).toBe(false);
    expect(shouldInvalidateHiZOnToggle(true, true, false, true)).toBe(false);
    // Steady state -> no invalidation
    expect(shouldInvalidateHiZOnToggle(true, true, true, true)).toBe(false);
    expect(shouldInvalidateHiZOnToggle(false, false, false, false)).toBe(false);
  });
});
