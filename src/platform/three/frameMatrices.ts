import {
  Color,
  Matrix4,
  OrthographicCamera,
  Vector3,
  Vector4,
  WebGPUCoordinateSystem,
  type PerspectiveCamera,
} from 'three/webgpu';

export const SHADOW_MAP_SIZE = 2048;

/** Row-major extraction of a three Matrix4 (column-major `elements`). */
export function matrixRows(matrix: Matrix4): [Vector4, Vector4, Vector4, Vector4] {
  const e = matrix.elements;
  return [
    new Vector4(e[0], e[4], e[8], e[12]),
    new Vector4(e[1], e[5], e[9], e[13]),
    new Vector4(e[2], e[6], e[10], e[14]),
    new Vector4(e[3], e[7], e[11], e[15]),
  ];
}

export interface ShadowFrustumSnapshot {
  readonly shadowFar: number;
  readonly shadowFilterRadius: number;
  readonly shadowNormalBias: number;
  readonly fogBaseHeight: number;
  readonly lightDirection: Vector3;
}

/**
 * Encapsulates directional light orthographic shadow camera fitting and bias
 * calibration across small rooms (T01) and large courtyard scenes (San Miguel, Bistro).
 */
export class ShadowFrustumController {
  readonly camera: OrthographicCamera;
  readonly defaultLightDir = new Vector3(0.4, 0.8, 0.3).normalize();
  readonly defaultLightColor = new Color(1, 0.96, 0.9);
  readonly defaultLightIntensity = 2.0;

  private readonly center = new Vector3(0, 1.5, 0);
  private readonly focusCenter = new Vector3(0, 1.5, 0);
  private radius = 10;
  private focusRadius = 10;
  private readonly activeLightDir = new Vector3(0.4, 0.8, 0.3).normalize();
  private shadowFar = 200;
  private shadowFilterRadius = 2.0;
  private shadowNormalBias = 0.035;

  constructor() {
    this.camera = new OrthographicCamera(-10, 10, 10, -10, 0.1, 200);
    this.camera.coordinateSystem = WebGPUCoordinateSystem;
    this.camera.updateProjectionMatrix();
    this.camera.layers.set(0);
  }

  fitFrustum(
    center: readonly [number, number, number],
    radius: number,
    lightDirection: readonly [number, number, number],
    focusCenter?: readonly [number, number, number],
    focusRadius?: number,
  ): ShadowFrustumSnapshot {
    this.center.set(center[0], center[1], center[2]);
    const fc = focusCenter ?? center;
    this.focusCenter.set(fc[0], fc[1], fc[2]);
    this.radius = Math.max(1, radius * 1.15);
    this.focusRadius = Math.max(1, focusRadius ?? radius * 1.15);
    this.defaultLightDir.set(lightDirection[0], lightDirection[1], lightDirection[2]).normalize();
    return this.applyDirection(this.defaultLightDir);
  }

  updateLightDirection(lightDirection: readonly [number, number, number]): ShadowFrustumSnapshot | null {
    const dir = new Vector3(lightDirection[0], lightDirection[1], lightDirection[2]);
    if (dir.lengthSq() < 1e-8) return null;
    dir.normalize();
    if (dir.distanceToSquared(this.activeLightDir) <= 1e-6) return null;
    return this.applyDirection(dir);
  }

  restoreDefaultDirection(): ShadowFrustumSnapshot | null {
    if (this.defaultLightDir.distanceToSquared(this.activeLightDir) <= 1e-6) return null;
    return this.applyDirection(this.defaultLightDir);
  }

  private applyDirection(dir: Vector3): ShadowFrustumSnapshot {
    const r = Math.max(1, this.focusRadius);
    const far = Math.max(20, this.radius * 3.5);
    this.camera.coordinateSystem = WebGPUCoordinateSystem;
    this.camera.left = -r;
    this.camera.right = r;
    this.camera.top = r;
    this.camera.bottom = -r;
    this.camera.near = 0.05;
    this.camera.far = far;
    this.camera.position.copy(this.focusCenter).addScaledVector(dir, far * 0.5);
    this.camera.lookAt(this.focusCenter);
    this.camera.updateMatrixWorld(true);
    this.camera.updateProjectionMatrix();

    this.shadowFar = far;
    this.shadowFilterRadius = r <= 6 ? 2.6 : 1.35;
    this.shadowNormalBias = Math.min(0.12, Math.max(0.012, (2 * r / SHADOW_MAP_SIZE) * 1.5));
    this.activeLightDir.copy(dir);

    return {
      shadowFar: this.shadowFar,
      shadowFilterRadius: this.shadowFilterRadius,
      shadowNormalBias: this.shadowNormalBias,
      fogBaseHeight: this.focusCenter.y,
      lightDirection: this.activeLightDir,
    };
  }
}

export interface FrameMatrixResult {
  readonly lightRows: [Vector4, Vector4, Vector4, Vector4];
  readonly prevRows: [Vector4, Vector4, Vector4, Vector4];
  readonly camWorldRows: [Vector4, Vector4, Vector4, Vector4];
  readonly camWorldPos: Vector3;
  readonly cameraMotionUV: [number, number];
  readonly lightDirectionView: Vector3;
  readonly camTanHalfFov: number;
  readonly camAspect: number;
}

/**
 * Tracks previous-frame camera world transforms and derives view-space light,
 * reprojection and world-rotation row vectors each frame.
 */
export class FrameMatrixTracker {
  private readonly previousCameraWorld = new Matrix4();
  private readonly scratchA = new Matrix4();
  private readonly scratchB = new Matrix4();

  constructor(initialCamera: PerspectiveCamera) {
    this.previousCameraWorld.copy(initialCamera.matrixWorld);
  }

  reset(camera: PerspectiveCamera): void {
    camera.updateMatrixWorld(true);
    this.previousCameraWorld.copy(camera.matrixWorld);
  }

  update(
    camera: PerspectiveCamera,
    shadowCamera: OrthographicCamera,
    worldLightDirection: Vector3,
  ): FrameMatrixResult {
    camera.coordinateSystem = WebGPUCoordinateSystem;
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld(true);

    const lightVP = this.scratchA
      .multiplyMatrices(shadowCamera.projectionMatrix, shadowCamera.matrixWorldInverse)
      .multiply(camera.matrixWorld);
    const lightRows = matrixRows(lightVP);

    const prevView = this.scratchB.copy(this.previousCameraWorld).invert();
    const prevVP = this.scratchA
      .multiplyMatrices(camera.projectionMatrix, prevView)
      .multiply(camera.matrixWorld);
    const prevRows = matrixRows(prevVP);

    const curPos = new Vector3().setFromMatrixPosition(camera.matrixWorld);
    const prevPos = new Vector3().setFromMatrixPosition(this.previousCameraWorld);
    const deltaWorld = curPos.clone().sub(prevPos);
    const viewRotInv = this.scratchB.extractRotation(camera.matrixWorld).invert();
    deltaWorld.applyMatrix4(viewRotInv);
    const cameraMotionUV: [number, number] = [-deltaWorld.x, deltaWorld.y];

    this.previousCameraWorld.copy(camera.matrixWorld);

    const camWorldRows = matrixRows(camera.matrixWorld);
    const viewOfCamera = this.scratchB.copy(camera.matrixWorld).invert();
    const lightDirectionView = worldLightDirection.clone().transformDirection(viewOfCamera);

    return {
      lightRows,
      prevRows,
      camWorldRows,
      camWorldPos: curPos,
      cameraMotionUV,
      lightDirectionView,
      camTanHalfFov: Math.tan((camera.fov * Math.PI) / 360),
      camAspect: camera.aspect,
    };
  }
}
