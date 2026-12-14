import * as THREE from 'three';

// Both Reconstruction and the photograph use top-left image coordinates.
// Positive depth measures camera Z. Three's optical axis points along local -Z.
export function createCalibration(model, depthZ) {
  const { width, height, fx, fy, cx, cy } = model;
  const matrix = model.cameraToWorld.flat();
  if (![width, height, fx, fy].every(n => Number.isFinite(n) && n > 0) ||
      ![cx, cy].every(Number.isFinite) || matrix.length !== 16 || !matrix.every(Number.isFinite)) {
    throw new Error('垭口相机参数无效');
  }
  const camera = new THREE.PerspectiveCamera(THREE.MathUtils.radToDeg(2 * Math.atan(height / (2 * fy))), width / height, .04, 200);
  const transform = new THREE.Matrix4().set(...matrix);
  transform.decompose(camera.position, camera.quaternion, camera.scale);
  camera.updateMatrixWorld();
  const n = camera.near;
  camera.projectionMatrix.makePerspective(-cx*n/fx, (width-cx)*n/fx, cy*n/fy, -(height-cy)*n/fy, n, camera.far);
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
  function pointAtDepth(u, v, z, out = new THREE.Vector3()) {
    return out.set((u * width - cx) * z / fx, (cy - v * height) * z / fy, -z).applyMatrix4(transform);
  }
  function groundAt(u, v, out = new THREE.Vector3()) {
    pointAtDepth(u, v, 1, out).sub(camera.position);
    if (out.y >= -1e-7) return null;
    return out.multiplyScalar(-camera.position.y / out.y).add(camera.position);
  }
  return { model, camera, depthZ, pointAtDepth, groundAt };
}

export async function loadPassCalibration(plate) {
  const url = new URL('./calibration/camera.json', import.meta.url);
  const response = await fetch(url);
  if (!response.ok) throw new Error('无法读取垭口重建相机');
  const model = await response.json();
  if (plate.naturalWidth !== model.width || plate.naturalHeight !== model.height) throw new Error('相机标定与底图尺寸不同');
  const data = await fetch(new URL(model.depth.file, url));
  if (!data.ok) throw new Error('无法读取垭口重建深度');
  const depthZ = new Float32Array(await data.arrayBuffer());
  if (depthZ.length !== model.depth.width * model.depth.height) throw new Error('深度图尺寸不匹配');
  return createCalibration(model, depthZ);
}
