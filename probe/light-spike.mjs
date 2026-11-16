/**
 * Minimal M1 feasibility spike (not a product file).
 *
 * Proves the four GPU links the multi-light work needs on three r187 WebGPU:
 *   CPU Float32Array -> read-only storage buffer
 *   -> compute kernel (read A, write B)
 *   -> fragment shader reading B via a dynamic index
 *   -> getArrayBufferAsync() readback.
 */
import * as THREE from 'three/webgpu';
import {
  Fn, storage, instanceIndex, vec4, uv, floor, uint,
} from 'three/tsl';

const result = { ok: false, stage: 'start' };
window.__LIGHT_SPIKE = result;

try {
  const renderer = new THREE.WebGPURenderer({ antialias: false });
  renderer.setSize(256, 64);
  document.body.appendChild(renderer.domElement);
  await renderer.init();
  result.stage = 'renderer';
  result.backend = renderer.backend.isWebGPUBackend === true ? 'webgpu' : 'webgl';

  const A = new Float32Array(8 * 4);
  for (let i = 0; i < 8; i += 1) {
    A[i * 4] = i / 8;
    A[i * 4 + 1] = 0.25;
    A[i * 4 + 2] = 0.5;
    A[i * 4 + 3] = 1;
  }
  const aAttr = new THREE.StorageBufferAttribute(A, 4);
  const aRead = storage(aAttr, 'vec4', 8).toReadOnly();

  const bAttr = new THREE.StorageBufferAttribute(8, 4);
  const bWrite = storage(bAttr, 'vec4', 8);
  const bRead = storage(bAttr, 'vec4', 8).toReadOnly();

  const kernel = Fn(() => {
    bWrite.element(instanceIndex).assign(aRead.element(instanceIndex).mul(2));
  })().compute(8);
  await renderer.computeAsync(kernel);
  result.stage = 'compute';

  const material = new THREE.MeshBasicNodeMaterial();
  const index = uint(floor(uv().x.mul(8)));
  material.fragmentNode = vec4(bRead.element(index).rgb, 1);
  const quad = new THREE.QuadMesh(material);
  const target = new THREE.RenderTarget(256, 64);
  renderer.setRenderTarget(target);
  quad.render(renderer);
  renderer.setRenderTarget(null);
  result.stage = 'render';

  const buffer = await renderer.getArrayBufferAsync(bAttr);
  const values = new Float32Array(buffer);
  result.b = Array.from(values.slice(0, 8));
  result.stage = 'readback';

  // Render-target A/B: left and right halves read different storage elements.
  const pixels = await renderer.readRenderTargetPixelsAsync(target, 0, 0, 256, 64);
  const at = (x, y) => Array.from(pixels.slice((y * 256 + x) * 4, (y * 256 + x) * 4 + 4));
  result.pixelLeft = at(10, 30);
  result.pixelRight = at(220, 30);
  result.pixelDelta = Math.abs(result.pixelLeft[0] - result.pixelRight[0]);

  result.ok = result.backend === 'webgpu'
    && Math.abs(result.b[0] - 0) < 1e-6
    && Math.abs(result.b[1] - 0.5) < 1e-6
    && Math.abs(result.b[4] - 0.25) < 1e-6
    && Math.abs(result.b[5] - 0.5) < 1e-6
    && result.pixelDelta > 20;
  document.querySelector('#out').textContent = JSON.stringify(result);
} catch (error) {
  result.error = String(error?.stack ?? error);
  document.querySelector('#out').textContent = JSON.stringify(result);
}
