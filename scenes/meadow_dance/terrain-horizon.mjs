import * as THREE from 'three';

export async function loadTerrainHorizon({model, depthZ}) {
  const url = new URL('./calibration/terrain-horizon.json', import.meta.url);
  const metadata = await fetch(url);
  if (!metadata.ok) throw Error('无法读取远地形地平线标定');
  const {file, width, height, layers, angleMaxDeg, minDepth, azimuthConvention, depthSha256} = await metadata.json();
  if (![width,height,layers].every(n => Number.isInteger(n) && n > 0) ||
      !(angleMaxDeg > 0 && angleMaxDeg <= 90 && minDepth > 0) ||
      azimuthConvention !== 'atan2(worldZ,worldX)') throw Error('远地形地平线标定无效');
  if (depthSha256 !== model.depth.sha256) throw Error('远地形与当前相机深度标定不符');
  const response = await fetch(new URL(file, url));
  if (!response.ok) throw Error('无法读取远地形地平线纹理');
  const bytes = new Uint8Array(await response.arrayBuffer());
  if (bytes.length !== width * height * layers) throw Error('远地形地平线纹理尺寸不符');
  // Layers increase in azimuth from +X toward +Z. Each starts at the top
  // left of the registered plate. Bilinear taps within a layer are in degrees.
  const horizon = new THREE.DataArrayTexture(bytes, width, height, layers);
  horizon.format = THREE.RedFormat;
  horizon.minFilter = horizon.magFilter = THREE.LinearFilter;
  horizon.needsUpdate = true;

  // Keep the original depth silhouette when gating the coarser horizon map.
  // A valid exposed summit and an invalid/near ray can both have zero horizon.
  const mask = Uint8Array.from(depthZ, z => Number.isFinite(z) && z > minDepth ? 255 : 0);
  const farMask = new THREE.DataTexture(mask, model.depth.width, model.depth.height, THREE.RedFormat);
  farMask.needsUpdate = true;
  return {horizon, farMask, layers, angleMaxDeg};
}
