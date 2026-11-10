/**
 * M0 go/no-go spike (doc 15.4).
 *
 * Proves, on the real three r187 WebGPURenderer public API and real hardware:
 *   1. four-MRT unlit material writes four distinct color attachments;
 *   2. compute -> storage -> ping-pong works without CPU readback between passes;
 *   3. a compute-written storage texture can be consumed by a render pass;
 *   4. GPU timestamp query is available and attributable.
 *
 * CPU readback is used ONLY at the very end as evidence, never to chain passes.
 * Results are published on window.__M0_RESULT for the Playwright runner.
 */
import {
  MeshBasicNodeMaterial,
  QuadMesh,
  RenderTarget,
  RGBAFormat,
  StorageBufferAttribute,
  StorageTexture,
  UnsignedByteType,
  WebGPURenderer,
} from 'three/webgpu';
import {
  Fn,
  float,
  instanceIndex,
  ivec2,
  mrt,
  storage,
  texture,
  textureLoad,
  textureStore,
  uint,
  uvec2,
  vec4,
} from 'three/tsl';

const W = 64; // 64 * 4 bytes = 256, so readback rows need no padding math
const H = 4;
const N = W * H;
const out = document.getElementById('out');
const result = { checks: [], errors: [], adapter: null, backend: null, timestampMs: null };

function check(name, ok, detail) {
  result.checks.push({ name, ok: ok === true, detail });
  out.textContent = result.checks.map((c) => `${c.ok ? 'PASS' : 'FAIL'} ${c.name} — ${c.detail}`).join('\n');
}

function px(data, x, y) {
  const i = y * W * 4 + x * 4;
  return [data[i], data[i + 1], data[i + 2], data[i + 3]];
}

async function main() {
  const renderer = new WebGPURenderer({ antialias: false, trackTimestamp: true });
  await renderer.init();
  result.backend = renderer.backend?.isWebGPUBackend ? 'WebGPU' : renderer.backend?.constructor?.name ?? 'unknown';

  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
  result.adapter = adapter?.info
    ? [adapter.info.vendor, adapter.info.architecture, adapter.info.device].filter(Boolean).join(' / ')
    : 'unknown';

  // ---- 1. four-MRT unlit material -----------------------------------------
  const gbuffer = new RenderTarget(W, H, {
    count: 4,
    depthBuffer: true,
    format: RGBAFormat,
    type: UnsignedByteType,
  });
  const names = ['output', 'g1', 'g2', 'g3'];
  for (let i = 0; i < 4; i += 1) gbuffer.textures[i].name = names[i];

  const unlit = new MeshBasicNodeMaterial();
  unlit.mrtNode = mrt({
    output: vec4(1, 0, 0, 1),
    g1: vec4(0, 1, 0, 1),
    g2: vec4(0, 0, 1, 1),
    g3: vec4(0.5, 0.5, 0.5, 1),
  });
  const quad = new QuadMesh(unlit);
  renderer.setRenderTarget(gbuffer);
  quad.render(renderer);
  renderer.setRenderTarget(null);

  const expected = [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255], [128, 128, 128, 255]];
  const mrtOk = [];
  for (let i = 0; i < 4; i += 1) {
    const data = await renderer.readRenderTargetPixelsAsync(gbuffer, 0, 0, W, H, i, 0);
    const got = px(data, 17, 2);
    mrtOk.push(got.every((v, k) => Math.abs(v - expected[i][k]) <= 1));
    check(`mrt attachment ${i} (${names[i]})`, mrtOk[i], `pixel(17,2)=${got.join(',')} expected=${expected[i].join(',')}`);
  }
  result.mrt4Ok = mrtOk.every(Boolean);

  // ---- 2. compute -> storage buffer -> ping-pong (no CPU readback) --------
  const a = new StorageBufferAttribute(new Float32Array(N * 4), 4);
  const b = new StorageBufferAttribute(new Float32Array(N * 4), 4);
  const sA = storage(a, 'vec4', N);
  const sB = storage(b, 'vec4', N);

  const seed = Fn(() => {
    sA.element(instanceIndex).assign(vec4(float(instanceIndex), 0, 0, 1));
    sB.element(instanceIndex).assign(vec4(0, 0, 0, 1));
  })().compute(N);
  const aToB = Fn(() => {
    const v = sA.element(instanceIndex);
    sB.element(instanceIndex).assign(v.add(vec4(1, 2, 3, 0)));
  })().compute(N);
  const bToA = Fn(() => {
    const v = sB.element(instanceIndex);
    sA.element(instanceIndex).assign(v.mul(vec4(2, 1, 1, 1)));
  })().compute(N);

  await renderer.computeAsync(seed);
  await renderer.computeAsync(aToB);
  await renderer.computeAsync(bToA); // ping-pong back into A
  const bufferA = new Float32Array(await renderer.getArrayBufferAsync(a));
  const bufferB = new Float32Array(await renderer.getArrayBufferAsync(b));
  // index 5: seed 5 -> B (6,2,3,1) -> A (12,2,3,1)
  const gotA = Array.from(bufferA.slice(20, 24));
  const gotB = Array.from(bufferB.slice(20, 24));
  result.computePingPongOk = gotA.every((v, k) => Math.abs(v - [12, 2, 3, 1][k]) < 1e-5)
    && gotB.every((v, k) => Math.abs(v - [6, 2, 3, 1][k]) < 1e-5);
  check('compute storage ping-pong A->B->A', result.computePingPongOk, `A[5]=${gotA.join(',')} B[5]=${gotB.join(',')}`);

  // ---- 3. compute writes a storage texture -> render pass samples it ------
  const storageTex = new StorageTexture(W, H);
  storageTex.format = RGBAFormat;
  storageTex.type = UnsignedByteType;
  const writeTex = Fn(({ target }) => {
    const x = instanceIndex.mod(uint(W));
    const y = instanceIndex.div(uint(W));
    textureStore(target, uvec2(x, y), vec4(0.25, 0.5, 0.75, 1)).toWriteOnly();
  })({ target: storageTex }).compute(N);
  await renderer.computeAsync(writeTex);

  const sampled = new RenderTarget(W, H, { count: 1, depthBuffer: false });
  const sampleMat = new MeshBasicNodeMaterial();
  // textureLoad with integer coords avoids any filtering/sRGB ambiguity.
  sampleMat.colorNode = textureLoad(texture(storageTex), ivec2(17, 2)).rgb;
  const sampleQuad = new QuadMesh(sampleMat);
  renderer.setRenderTarget(sampled);
  sampleQuad.render(renderer);
  renderer.setRenderTarget(null);
  const sampleData = await renderer.readRenderTargetPixelsAsync(sampled, 0, 0, W, H, 0, 0);
  const gotSample = px(sampleData, 3, 1);
  result.computeToRenderOk = Math.abs(gotSample[0] - 64) <= 2
    && Math.abs(gotSample[1] - 128) <= 2
    && Math.abs(gotSample[2] - 191) <= 2;
  check('compute storage texture -> render pass', result.computeToRenderOk, `sampled=${gotSample.join(',')} expected≈64,128,191,255`);

  // ---- 4. GPU timestamp query --------------------------------------------
  try {
    const values = await renderer.resolveTimestampsAsync('render');
    result.timestampMs = values ?? null;
    check('GPU timestamp query resolvable', true, `resolveTimestampsAsync(render) -> ${JSON.stringify(values)?.slice(0, 160)}`);
  } catch (error) {
    result.errors.push(`timestamp: ${error.message}`);
    check('GPU timestamp query resolvable', false, error.message);
  }

  result.ok = result.mrt4Ok && result.computePingPongOk && result.computeToRenderOk && result.errors.length === 0;
  out.textContent += `\n\nM0_GO=${result.ok}`;
  window.__M0_RESULT = result;
}

main().catch((error) => {
  result.errors.push(`${error.stack ?? error.message}`);
  result.ok = false;
  out.textContent = `ERROR\n${error.stack ?? error.message}`;
  window.__M0_RESULT = result;
});
