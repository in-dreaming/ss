import * as THREE from 'three';

export function calibrateSun(calibration) {
  const { camera, pointAtDepth, groundAt, model } = calibration;
  const { referenceSize:[w,h], foot:base, top, shadowTip } = model.shadowLandmarks;
  const groundPoint = ([x,y]) => groundAt(x / w, y / h);
  const foot = groundPoint(base), tip = groundPoint(shadowTip);
  const ray = pointAtDepth(top[0] / w, top[1] / h, 1).sub(camera.position);
  // Intersect the summit bearing with the vertical axis through the base.
  // Least squares in XZ also handles a rolled camera.
  const t = ((foot.x-camera.position.x)*ray.x + (foot.z-camera.position.z)*ray.z) /
            (ray.x*ray.x + ray.z*ray.z);
  const height = camera.position.y + t*ray.y - foot.y;
  const cast = tip.sub(foot).setY(0).divideScalar(height);
  return { referenceSize:[w,h], referencePixels:model.shadowLandmarks, height, castPerMeter:cast.toArray(),
    elevationDeg:THREE.MathUtils.radToDeg(Math.atan2(1,cast.length())) };
}

export async function loadCairnNormals() {
  try {
    const config = await fetch(new URL('./perception/mani-normal.json', import.meta.url));
    if (!config.ok) throw new Error('无法读取玛尼堆法线的相机坐标');
    const { uvRect } = await config.json();
    if (uvRect?.length !== 4 || !uvRect.every(Number.isFinite) || uvRect[2] <= uvRect[0] || uvRect[3] <= uvRect[1]) {
      throw new Error('玛尼堆法线的裁切坐标无效');
    }
    const texture = await new THREE.TextureLoader().loadAsync(new URL('./perception/mani-normal.png', import.meta.url).href);
    texture.colorSpace = THREE.NoColorSpace;
    return { texture, uvRect: new THREE.Vector4(...uvRect) };
  } catch (error) {
    console.warn('使用玛尼堆几何法线', error);
    const texture = new THREE.DataTexture(new Uint8Array([128, 128, 255, 0]), 1, 1, THREE.RGBAFormat);
    texture.needsUpdate = true;
    return { texture, uvRect: new THREE.Vector4(0, 0, 1, 1) };
  }
}
