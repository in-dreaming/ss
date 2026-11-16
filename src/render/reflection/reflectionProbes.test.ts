import { describe, expect, it } from 'vitest';
import {
  defaultSceneReflectionProbes,
  intersectParallaxProbeCpu,
  mirrorPointAcrossHorizontalPlaneCpu,
  octDecodeCpu,
  octEncodeCpu,
  type ReflectionProbeSpec,
  type Vec3,
} from './reflectionProbes.js';

describe('§5.3 Box/Sphere Parallax-Corrected Reflection Probes & Planar Mirror math', () => {
  it('octahedral encode/decode recovers unit directions across all 8 octants and poles', () => {
    const dirs: readonly Vec3[] = [
      [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
      [0.57735, 0.57735, 0.57735],
      [-0.57735, 0.57735, -0.57735],
      [0.3, -0.8, -0.519615],
      [-0.7, -0.2, 0.685565],
    ];
    for (const raw of dirs) {
      const len = Math.hypot(raw[0], raw[1], raw[2]);
      const d: Vec3 = [raw[0] / len, raw[1] / len, raw[2] / len];
      const decoded = octDecodeCpu(octEncodeCpu(d));
      expect(decoded[0]).toBeCloseTo(d[0], 5);
      expect(decoded[1]).toBeCloseTo(d[1], 5);
      expect(decoded[2]).toBeCloseTo(d[2], 5);
    }
  });

  it('Box PCC resolves distinct left-wall vs right-wall lookup directions for the same reflection vector', () => {
    // T01 Cornell Box: width 4m (x in [-2, +2]), height 3m (y in [0, 3]), depth 4m (z in [-2, +2]).
    const boxProbe: ReflectionProbeSpec = {
      id: 'cornell_box',
      shape: 'box',
      center: [0, 1.5, 0],
      halfExtents: [2, 1.5, 2],
      capturePosition: [0, 1.5, 0],
      blendDistance: 0.15,
    };

    // Two floor points at x = -1.6 (near left red wall) and x = +1.6 (near right green wall)
    // share the EXACT SAME reflection ray pointing slightly forward and up (0, 0.6, -0.8).
    // An infinite skybox would sample the identical direction [0, 0.6, -0.8] for both!
    // Box PCC intersects the room box at (-1.6, ..., -2) vs (+1.6, ..., -2), steering the
    // corrected lookup strongly toward -X on the left and +X on the right!
    const ray: Vec3 = [0, 0.6, -0.8];
    const leftHit = intersectParallaxProbeCpu(boxProbe, [-1.6, 0.05, 0.5], ray);
    const rightHit = intersectParallaxProbeCpu(boxProbe, [1.6, 0.05, 0.5], ray);

    expect(leftHit.hit).toBe(true);
    expect(rightHit.hit).toBe(true);
    expect(leftHit.correctedDirWorld[0]).toBeLessThan(-0.45);
    expect(rightHit.correctedDirWorld[0]).toBeGreaterThan(0.45);

    // Points outside the box return hit=false and weight=0.
    const outside = intersectParallaxProbeCpu(boxProbe, [3.2, 1.5, 0], ray);
    expect(outside.hit).toBe(false);
    expect(outside.weight).toBe(0);
  });

  it('supports yaw-rotated Box OBBs and Sphere parallax probes with smooth boundary fade', () => {
    const rotatedBox: ReflectionProbeSpec = {
      id: 'rot_box',
      shape: 'box',
      center: [0, 1, 0],
      halfExtents: [4, 2, 1],
      yawRadians: Math.PI / 2, // rotated 90 deg: world Z half-extent becomes 4, world X becomes 1!
      blendDistance: 0.2,
    };
    const insideRotated = intersectParallaxProbeCpu(rotatedBox, [0, 1, 3.0], [0, 0, 1]);
    const outsideRotated = intersectParallaxProbeCpu(rotatedBox, [2.0, 1, 0], [1, 0, 0]);
    expect(insideRotated.hit).toBe(true);
    expect(insideRotated.hitPointWorld[2]).toBeCloseTo(4.0, 5);
    expect(outsideRotated.hit).toBe(false);

    const sphereProbe: ReflectionProbeSpec = {
      id: 'dome',
      shape: 'sphere',
      center: [0, 2, -5],
      halfExtents: [3, 3, 3],
      capturePosition: [0, 1.5, -5],
      blendDistance: 0.25,
    };
    const sphCenter = intersectParallaxProbeCpu(sphereProbe, [0, 2, -5], [1, 0, 0]);
    const sphEdge = intersectParallaxProbeCpu(sphereProbe, [2.7, 2, -5], [1, 0, 0]);
    expect(sphCenter.hit).toBe(true);
    expect(sphCenter.hitPointWorld[0]).toBeCloseTo(3.0, 5);
    expect(sphEdge.weight).toBeGreaterThan(0);
    expect(sphEdge.weight).toBeLessThan(sphCenter.weight);
  });

  it('keeps planar mirror points fixed on the plane and generates per-scene Box+Sphere defaults', () => {
    expect(mirrorPointAcrossHorizontalPlaneCpu([3.4, 0.02, -3.5], 0.02))
      .toEqual([3.4, 0.02, -3.5]);
    expect(mirrorPointAcrossHorizontalPlaneCpu([0, 2.02, 4], 0.02)[1])
      .toBeCloseTo(-1.98, 6);

    const t05Probes = defaultSceneReflectionProbes('t05_lighting_lab', [0, 1.2, -8], 18);
    expect(t05Probes.some((p) => p.shape === 'box')).toBe(true);
    expect(t05Probes.some((p) => p.shape === 'sphere')).toBe(true);
  });
});
