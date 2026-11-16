import { Matrix4, PerspectiveCamera, WebGPUCoordinateSystem } from 'three/webgpu';
import { describe, expect, it } from 'vitest';
import {
  reprojectVirtualReflectionUvCpu,
  rgbToYCoCgCpu,
  specularHistoryAlphaFromMaxFrames,
  varianceClipYCoCgCpu,
  virtualReflectedPointViewCpu,
  ycocgToRgbCpu,
  type Vec3Tuple,
  type Vec4Tuple,
} from './specularResolve.js';

function prevRowsForCameraTranslation(dxWorld: number): readonly [Vec4Tuple, Vec4Tuple, Vec4Tuple, Vec4Tuple] {
  const prevCam = new PerspectiveCamera(60, 16 / 9, 0.05, 1000);
  prevCam.coordinateSystem = WebGPUCoordinateSystem;
  prevCam.position.set(0, 2, 0);
  prevCam.lookAt(0, 2, -10);
  prevCam.updateMatrixWorld(true);
  prevCam.updateProjectionMatrix();

  const curCam = new PerspectiveCamera(60, 16 / 9, 0.05, 1000);
  curCam.coordinateSystem = WebGPUCoordinateSystem;
  curCam.position.set(dxWorld, 2, 0);
  curCam.lookAt(dxWorld, 2, -10);
  curCam.updateMatrixWorld(true);
  curCam.updateProjectionMatrix();

  const prevView = prevCam.matrixWorld.clone().invert();
  const prevVP = new Matrix4()
    .multiplyMatrices(curCam.projectionMatrix, prevView)
    .multiply(curCam.matrixWorld);
  const e = prevVP.elements;
  return [
    [e[0], e[4], e[8], e[12]],
    [e[1], e[5], e[9], e[13]],
    [e[2], e[6], e[10], e[14]],
    [e[3], e[7], e[11], e[15]],
  ];
}

describe('§5.2 P09_SpecularResolve math & temporal invariants', () => {
  it('RGB <-> YCoCg transform is an exact bijection', () => {
    const samples: readonly Vec3Tuple[] = [
      [0, 0, 0],
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
      [3.4, 1.15, 0.28],
    ];
    for (const c of samples) {
      const round = ycocgToRgbCpu(rgbToYCoCgCpu(c));
      expect(round[0]).toBeCloseTo(c[0], 9);
      expect(round[1]).toBeCloseTo(c[1], 9);
      expect(round[2]).toBeCloseTo(c[2], 9);
    }
  });

  it('virtual reflected-point reprojection tracks optical path depth (|P_surf| + hitDist) instead of surface depth', () => {
    // Camera translates +0.6 m sideways. Pixel at screen centre sees a mirror 4 m away
    // reflecting an object 8 m behind the mirror (optical virtual depth = 12 m).
    const rows = prevRowsForCameraTranslation(0.6);
    const surfacePos: Vec3Tuple = [0, 0, -4];

    const surfaceOnly = reprojectVirtualReflectionUvCpu(surfacePos, 0, rows);
    const virtualHit = reprojectVirtualReflectionUvCpu(surfacePos, 8, rows);

    expect(surfaceOnly.valid).toBe(true);
    expect(virtualHit.valid).toBe(true);

    // At 12 m virtual depth, screen-UV parallax shift from centre (0.5) must be EXACTLY 1/3
    // of the 4 m mirror surface shift! Using surface velocity would miss by 2/3 of the motion.
    const shiftSurface = Math.abs(surfaceOnly.uv[0] - 0.5);
    const shiftVirtual = Math.abs(virtualHit.uv[0] - 0.5);
    expect(shiftSurface / shiftVirtual).toBeCloseTo(12 / 4, 5);

    const vp = virtualReflectedPointViewCpu([0, 0, -4], 8);
    expect(vp).toEqual([0, 0, -12]);
  });

  it('Salvi YCoCg variance clipping preserves valid history and clamps ghost outliers without negative RGB', () => {
    const neighborhood: readonly Vec3Tuple[] = [
      [0.20, 0.18, 0.16], [0.22, 0.19, 0.17], [0.19, 0.17, 0.15],
      [0.21, 0.18, 0.16], [0.20, 0.18, 0.16], [0.23, 0.20, 0.18],
      [0.18, 0.16, 0.14], [0.21, 0.19, 0.17], [0.20, 0.18, 0.16],
    ];
    // An in-distribution history sample passes through unchanged.
    const validHist: Vec3Tuple = [0.205, 0.182, 0.162];
    const kept = varianceClipYCoCgCpu(validHist, neighborhood, 1.25);
    expect(kept[0]).toBeCloseTo(validHist[0], 6);
    expect(kept[1]).toBeCloseTo(validHist[1], 6);
    expect(kept[2]).toBeCloseTo(validHist[2], 6);

    // A bright red disocclusion ghost [4.5, 0.05, 0.05] is pulled tightly back to the local neighborhood.
    const ghost: Vec3Tuple = [4.5, 0.05, 0.05];
    const clipped = varianceClipYCoCgCpu(ghost, neighborhood, 1.25);
    expect(clipped[0]).toBeLessThan(0.28);
    expect(clipped[0]).toBeGreaterThanOrEqual(0);
    expect(clipped[1]).toBeGreaterThanOrEqual(0);
    expect(clipped[2]).toBeGreaterThanOrEqual(0);
  });

  it('maps reflection.historyMaxFrames (0..64) monotonically with exact zero at 0', () => {
    expect(specularHistoryAlphaFromMaxFrames(0)).toBe(0);
    const a1 = specularHistoryAlphaFromMaxFrames(1);
    const a4 = specularHistoryAlphaFromMaxFrames(4);
    const a16 = specularHistoryAlphaFromMaxFrames(16);
    const a64 = specularHistoryAlphaFromMaxFrames(64);
    expect(a1).toBeCloseTo(0.5, 6);
    expect(a4).toBeCloseTo(0.8, 6);
    expect(a16).toBeGreaterThan(a4);
    expect(a64).toBeGreaterThanOrEqual(a16);
    expect(a64).toBeLessThanOrEqual(0.95);
  });
});
