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

/** Row-major extraction of a three Matrix4 into 4 pre-allocated Vector4s (zero GC). */
export function matrixRowsInto(
  matrix: Matrix4,
  out: [Vector4, Vector4, Vector4, Vector4],
): [Vector4, Vector4, Vector4, Vector4] {
  const e = matrix.elements;
  out[0].set(e[0]!, e[4]!, e[8]!, e[12]!);
  out[1].set(e[1]!, e[5]!, e[9]!, e[13]!);
  out[2].set(e[2]!, e[6]!, e[10]!, e[14]!);
  out[3].set(e[3]!, e[7]!, e[11]!, e[15]!);
  return out;
}

/** Row-major extraction of a three Matrix4 (column-major `elements`). */
export function matrixRows(matrix: Matrix4): [Vector4, Vector4, Vector4, Vector4] {
  return matrixRowsInto(matrix, [new Vector4(), new Vector4(), new Vector4(), new Vector4()]);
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
  private shadowFilterRadius = 1.25;
  private shadowNormalBias = 0.025;

  get sceneFocusCenter(): Readonly<Vector3> {
    return this.focusCenter;
  }

  get sceneFocusRadius(): number {
    return this.focusRadius;
  }

  get sceneRadius(): number {
    return this.radius;
  }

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
    this.shadowFilterRadius = 1.15;
    this.shadowNormalBias = Math.min(0.08, Math.max(0.010, (2 * r / SHADOW_MAP_SIZE) * 1.4));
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

/** Extract the 6 normalized inward-pointing world-space frustum planes into pre-allocated Vector4s (zero GC). */
export function extractWebGpuFrustumPlanesInto(
  vp: Matrix4,
  out: [Vector4, Vector4, Vector4, Vector4, Vector4, Vector4],
  rowScratch?: [Vector4, Vector4, Vector4, Vector4],
): [Vector4, Vector4, Vector4, Vector4, Vector4, Vector4] {
  const rows = rowScratch
    ? matrixRowsInto(vp, rowScratch)
    : matrixRows(vp);
  const [r0, r1, r2, r3] = rows;
  const setNorm = (dst: Vector4, x: number, y: number, z: number, w: number): void => {
    const inv = 1 / Math.max(Math.hypot(x, y, z), 1e-8);
    dst.set(x * inv, y * inv, z * inv, w * inv);
  };
  // Left:   w + x >= 0
  setNorm(out[0], r3.x + r0.x, r3.y + r0.y, r3.z + r0.z, r3.w + r0.w);
  // Right:  w - x >= 0
  setNorm(out[1], r3.x - r0.x, r3.y - r0.y, r3.z - r0.z, r3.w - r0.w);
  // Bottom: w + y >= 0
  setNorm(out[2], r3.x + r1.x, r3.y + r1.y, r3.z + r1.z, r3.w + r1.w);
  // Top:    w - y >= 0
  setNorm(out[3], r3.x - r1.x, r3.y - r1.y, r3.z - r1.z, r3.w - r1.w);
  // Near (WebGPU z >= 0): row2
  setNorm(out[4], r2.x, r2.y, r2.z, r2.w);
  // Far  (WebGPU w - z >= 0): row3 - row2
  setNorm(out[5], r3.x - r2.x, r3.y - r2.y, r3.z - r2.z, r3.w - r2.w);
  return out;
}

/** Extract the 6 normalized inward-pointing world-space frustum planes for WebGPU [0,1] NDC. */
export function extractWebGpuFrustumPlanes(
  vp: Matrix4,
): [Vector4, Vector4, Vector4, Vector4, Vector4, Vector4] {
  return extractWebGpuFrustumPlanesInto(vp, [
    new Vector4(),
    new Vector4(),
    new Vector4(),
    new Vector4(),
    new Vector4(),
    new Vector4(),
  ]);
}

export interface FrameMatrixResult {
  readonly lightRows: [Vector4, Vector4, Vector4, Vector4];
  readonly prevRows: [Vector4, Vector4, Vector4, Vector4];
  /** §7.1: previous-frame world->clip rows (`P_{t-1} * V_{t-1}`) for exact per-vertex motion vectors & Hi-Z culling. */
  readonly prevWorldToClipRows: [Vector4, Vector4, Vector4, Vector4];
  /** §7.2: current-frame world->clip rows (`P_t * V_t`). */
  readonly currWorldToClipRows: [Vector4, Vector4, Vector4, Vector4];
  /** §7.2: 6 normalized inward world-space frustum planes (WebGPU [0,1] Z) for GPU compute culling. */
  readonly frustumPlanes: [Vector4, Vector4, Vector4, Vector4, Vector4, Vector4];
  /** §4.3: previous-frame world->view rows (top 3 rows of prevCameraWorld^-1) for 3D Froxel & Hi-Z reprojection. */
  readonly prevViewRows: [Vector4, Vector4, Vector4];
  readonly prevCamWorldPos: Vector3;
  readonly prevCamTanHalfFov: number;
  readonly prevCamAspect: number;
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
  private readonly previousProjectionMatrix = new Matrix4();
  private previousTanHalfFov = Math.tan((60 * Math.PI) / 360);
  private previousAspect = 16 / 9;
  private readonly scratchA = new Matrix4();
  private readonly scratchB = new Matrix4();
  private readonly scratchC = new Matrix4();
  // Pre-allocated per-frame scratch buffers so `update()` produces zero heap GC.
  private readonly lightRowsBuf: [Vector4, Vector4, Vector4, Vector4] = [new Vector4(), new Vector4(), new Vector4(), new Vector4()];
  private readonly prevViewAllBuf: [Vector4, Vector4, Vector4, Vector4] = [new Vector4(), new Vector4(), new Vector4(), new Vector4()];
  private readonly prevViewRowsBuf: [Vector4, Vector4, Vector4] = [this.prevViewAllBuf[0], this.prevViewAllBuf[1], this.prevViewAllBuf[2]];
  private readonly prevWorldToClipRowsBuf: [Vector4, Vector4, Vector4, Vector4] = [new Vector4(), new Vector4(), new Vector4(), new Vector4()];
  private readonly prevRowsBuf: [Vector4, Vector4, Vector4, Vector4] = [new Vector4(), new Vector4(), new Vector4(), new Vector4()];
  private readonly currWorldToClipRowsBuf: [Vector4, Vector4, Vector4, Vector4] = [new Vector4(), new Vector4(), new Vector4(), new Vector4()];
  private readonly camWorldRowsBuf: [Vector4, Vector4, Vector4, Vector4] = [new Vector4(), new Vector4(), new Vector4(), new Vector4()];
  private readonly frustumRowScratch: [Vector4, Vector4, Vector4, Vector4] = [new Vector4(), new Vector4(), new Vector4(), new Vector4()];
  private readonly frustumPlanesBuf: [Vector4, Vector4, Vector4, Vector4, Vector4, Vector4] = [
    new Vector4(), new Vector4(), new Vector4(), new Vector4(), new Vector4(), new Vector4(),
  ];
  private readonly curPosBuf = new Vector3();
  private readonly prevPosBuf = new Vector3();
  private readonly deltaWorldBuf = new Vector3();
  private readonly lightDirViewBuf = new Vector3();
  private readonly cameraMotionUVBuf: [number, number] = [0, 0];

  constructor(initialCamera: PerspectiveCamera) {
    initialCamera.coordinateSystem = WebGPUCoordinateSystem;
    initialCamera.updateProjectionMatrix();
    initialCamera.updateMatrixWorld(true);
    this.previousCameraWorld.copy(initialCamera.matrixWorld);
    this.previousProjectionMatrix.copy(initialCamera.projectionMatrix);
    this.previousTanHalfFov = Math.tan((initialCamera.fov * Math.PI) / 360);
    this.previousAspect = initialCamera.aspect;
  }

  reset(camera: PerspectiveCamera): void {
    camera.coordinateSystem = WebGPUCoordinateSystem;
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld(true);
    this.previousCameraWorld.copy(camera.matrixWorld);
    this.previousProjectionMatrix.copy(camera.projectionMatrix);
    this.previousTanHalfFov = Math.tan((camera.fov * Math.PI) / 360);
    this.previousAspect = camera.aspect;
  }

  update(
    camera: PerspectiveCamera,
    shadowCamera: OrthographicCamera,
    worldLightDirection: Vector3,
    guardScale: readonly [number, number] = [1, 1],
    jitterUV: readonly [number, number] = [0, 0],
  ): FrameMatrixResult {
    camera.coordinateSystem = WebGPUCoordinateSystem;
    camera.updateProjectionMatrix();
    const sx = Math.max(0.5, Math.min(1, guardScale[0]));
    const sy = Math.max(0.5, Math.min(1, guardScale[1]));
    if (sx < 0.999999 || sy < 0.999999) {
      // §2.6 Guard band: expand the internal raster frustum by 1/guardScale so
      // P02_GBuffer / P05 / P06_Source genuinely rasterise and shade off-screen
      // border geometry around the visible [edge, 1 - edge] viewport inset.
      camera.projectionMatrix.elements[0]! *= sx;
      camera.projectionMatrix.elements[5]! *= sy;
      camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
    }
    camera.updateMatrixWorld(true);

    const lightVP = this.scratchA
      .multiplyMatrices(shadowCamera.projectionMatrix, shadowCamera.matrixWorldInverse)
      .multiply(camera.matrixWorld);
    const lightRows = matrixRowsInto(lightVP, this.lightRowsBuf);

    const prevView = this.scratchB.copy(this.previousCameraWorld).invert();
    matrixRowsInto(prevView, this.prevViewAllBuf);
    const prevViewRows = this.prevViewRowsBuf;
    // §8.1: Exact UNJITTERED previous & current world->clip matrices so G3.rg
    // object motion and P03_Velocity camera motion experience ZERO fake jitter.
    const prevWorldToClip = this.scratchC.multiplyMatrices(this.previousProjectionMatrix, prevView);
    const prevWorldToClipRows = matrixRowsInto(prevWorldToClip, this.prevWorldToClipRowsBuf);
    const prevVP = this.scratchA.multiplyMatrices(prevWorldToClip, camera.matrixWorld);
    const prevRows = matrixRowsInto(prevVP, this.prevRowsBuf);

    const viewOfCamera = this.scratchB.copy(camera.matrixWorld).invert();
    const currWorldToClip = this.scratchA.multiplyMatrices(camera.projectionMatrix, viewOfCamera);
    const currWorldToClipRows = matrixRowsInto(currWorldToClip, this.currWorldToClipRowsBuf);
    const frustumPlanes = extractWebGpuFrustumPlanesInto(
      currWorldToClip,
      this.frustumPlanesBuf,
      this.frustumRowScratch,
    );

    const curPos = this.curPosBuf.setFromMatrixPosition(camera.matrixWorld);
    const prevPos = this.prevPosBuf.setFromMatrixPosition(this.previousCameraWorld);
    const prevTanHalfFov = this.previousTanHalfFov;
    const prevAspect = this.previousAspect;
    const deltaWorld = this.deltaWorldBuf.copy(curPos).sub(prevPos);
    const viewRotInv = this.scratchC.extractRotation(camera.matrixWorld).invert();
    deltaWorld.applyMatrix4(viewRotInv);
    this.cameraMotionUVBuf[0] = -deltaWorld.x;
    this.cameraMotionUVBuf[1] = deltaWorld.y;

    const baseTanHalfFov = Math.tan((camera.fov * Math.PI) / 360);
    const camTanHalfFov = baseTanHalfFov / sy;
    const camAspect = camera.aspect * (sy / sx);

    this.previousCameraWorld.copy(camera.matrixWorld);
    // Persist the UNJITTERED projection matrix for next frame's reprojection.
    this.previousProjectionMatrix.copy(camera.projectionMatrix);
    this.previousTanHalfFov = camTanHalfFov;
    this.previousAspect = camAspect;

    // §8.1: Inject Halton(2, 3) sub-pixel jitter STRICTLY into the raster
    // projection matrix AFTER unjittered reprojection matrices are captured.
    // Because clip.w = -view.z, shifting screenUV by (+jx, +jy) requires
    // P[8] -= 2*jx and P[9] += 2*jy.
    const jx = jitterUV[0];
    const jy = jitterUV[1];
    if (Math.abs(jx) > 1e-9 || Math.abs(jy) > 1e-9) {
      camera.projectionMatrix.elements[8]! -= 2 * jx;
      camera.projectionMatrix.elements[9]! += 2 * jy;
      camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
    }

    const camWorldRows = matrixRowsInto(camera.matrixWorld, this.camWorldRowsBuf);
    const lightDirectionView = this.lightDirViewBuf.copy(worldLightDirection).transformDirection(viewOfCamera);

    return {
      lightRows,
      prevRows,
      prevWorldToClipRows,
      currWorldToClipRows,
      frustumPlanes,
      prevViewRows,
      prevCamWorldPos: prevPos,
      prevCamTanHalfFov: prevTanHalfFov,
      prevCamAspect: prevAspect,
      camWorldRows,
      camWorldPos: curPos,
      cameraMotionUV: this.cameraMotionUVBuf,
      lightDirectionView,
      camTanHalfFov,
      camAspect,
    };
  }
}
