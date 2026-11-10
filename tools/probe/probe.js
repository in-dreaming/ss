const LIMIT_KEYS = [
  'maxTextureDimension1D', 'maxTextureDimension2D', 'maxTextureDimension3D',
  'maxTextureArrayLayers', 'maxBindGroups', 'maxBindingsPerBindGroup',
  'maxDynamicUniformBuffersPerPipelineLayout', 'maxDynamicStorageBuffersPerPipelineLayout',
  'maxSampledTexturesPerShaderStage', 'maxSamplersPerShaderStage',
  'maxStorageBuffersPerShaderStage', 'maxStorageTexturesPerShaderStage',
  'maxUniformBuffersPerShaderStage', 'maxUniformBufferBindingSize',
  'maxStorageBufferBindingSize', 'maxVertexBuffers', 'maxVertexAttributes',
  'maxVertexBufferArrayStride', 'maxInterStageShaderVariables',
  'maxColorAttachments', 'maxColorAttachmentBytesPerSample',
  'maxComputeWorkgroupStorageSize', 'maxComputeInvocationsPerWorkgroup',
  'maxComputeWorkgroupSizeX', 'maxComputeWorkgroupSizeY', 'maxComputeWorkgroupSizeZ',
  'maxComputeWorkgroupsPerDimension', 'minUniformBufferOffsetAlignment',
  'minStorageBufferOffsetAlignment', 'maxBufferSize',
];

const MRT_WGSL = `
struct FSOut {
  @location(0) g0: vec4<f32>,
  @location(1) g1: vec4<f32>,
  @location(2) g2: vec4<f32>,
  @location(3) g3: vec2<f32>,
};
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
  var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
  return vec4<f32>(p[i], 0.0, 1.0);
}
@fragment fn fs() -> FSOut {
  var o: FSOut;
  o.g0 = vec4<f32>(1.0, 0.0, 0.0, 1.0);
  o.g1 = vec4<f32>(0.0, 1.0, 0.0, 1.0);
  o.g2 = vec4<f32>(0.0, 0.0, 1.0, 1.0);
  o.g3 = vec2<f32>(0.5, 0.5);
  return o;
}
`;

const WRITE_WGSL = `
@group(0) @binding(0) var dst: texture_storage_2d<rgba8unorm, write>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  textureStore(dst, vec2<i32>(i32(id.x), i32(id.y)), vec4<f32>(0.5, 0.25, 0.75, 1.0));
}
`;

const COPY_WGSL = `
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<rgba8unorm, write>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let value = textureLoad(src, vec2<i32>(i32(id.x), i32(id.y)), 0);
  textureStore(dst, vec2<i32>(i32(id.x), i32(id.y)), value);
}
`;

/** Bytes per sample of each colour attachment format used by the M0 MRT probe. */
const FORMAT_BYTES = { rgba8unorm: 4, rgba16float: 8, rg16float: 4 };
const READBACK_BYTES_PER_ROW = 256; // WebGPU requires a multiple of 256

/** Copy a rgba8unorm texture back to the CPU and return a pixel accessor. */
async function readPixels(device, texture, width, height, bytesPerPixel) {
  const buffer = device.createBuffer({
    size: READBACK_BYTES_PER_ROW * height,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const encoder = device.createCommandEncoder();
  encoder.copyTextureToBuffer(
    { texture },
    { buffer, bytesPerRow: READBACK_BYTES_PER_ROW, rowsPerImage: height },
    { width, height, depthOrArrayLayers: 1 },
  );
  device.queue.submit([encoder.finish()]);
  await buffer.mapAsync(GPUMapMode.READ);
  const bytes = new Uint8Array(buffer.getMappedRange().slice(0));
  buffer.unmap();
  buffer.destroy();
  return (x, y) => Array.from(bytes.slice(
    y * READBACK_BYTES_PER_ROW + x * bytesPerPixel,
    y * READBACK_BYTES_PER_ROW + (x + 1) * bytesPerPixel,
  ));
}

function closeRGBA(actual, expected, tolerance) {
  return actual.length === expected.length && actual.every((value, i) => Math.abs(value - expected[i]) <= tolerance);
}

const result = {
  schemaVersion: 4,
  capturedAtUTC: new Date().toISOString(),
  browser: 'unknown',
  userAgent: navigator.userAgent,
  OS: navigator.userAgentData?.platform ?? navigator.platform ?? 'unknown',
  webgpuAvailable: false,
  adapterInfo: null,
  features: [],
  limits: {},
  maxColorAttachments: 0,
  maxColorAttachmentBytesPerSample: 0,
  maxStorageTexturesPerShaderStage: 0,
  timestampQuery: false,
  timestampQueryValid: false,
  shaderF16: false,
  float32Filterable: false,
  mrt4PipelineCreated: false,
  mrt4ColorBytesPerSample: 0,
  mrt4ReadbackOk: false,
  computeStorageTextureOk: false,
  computeReadbackOk: false,
  mipStorageViewOk: false,
  preferredCanvasFormat: '',
  launchFlags: [],
  launchFlagsScope: 'probe_only',
  benchmarkLaunchFlags: [],
  benchmarkLaunchFlagsVerified: false,
  errors: [],
};

const out = document.getElementById('out');
const addError = (label, error) => {
  const message = error?.message ?? String(error);
  result.errors.push(`${label}: ${message}`);
};

async function experiment(device, label, fn) {
  device.pushErrorScope('validation');
  try {
    await fn();
    const error = await device.popErrorScope();
    if (error) addError(label, error);
    return error === null;
  } catch (error) {
    await device.popErrorScope().catch(() => {});
    addError(label, error);
    return false;
  }
}

async function main() {
  const chrome = /Chrome\/([\d.]+)/.exec(navigator.userAgent);
  result.browser = chrome ? `Chrome ${chrome[1]}` : 'unknown';
  if (!navigator.gpu) {
    addError('navigator.gpu', 'WebGPU is not exposed by this browser');
    return;
  }
  result.preferredCanvasFormat = navigator.gpu.getPreferredCanvasFormat();

  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) {
    addError('requestAdapter', 'no GPU adapter available');
    return;
  }
  result.webgpuAvailable = true;
  const info = adapter.info ?? (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : null);
  result.adapterInfo = {
    vendor: info?.vendor ?? '',
    architecture: info?.architecture ?? '',
    device: info?.device ?? '',
    description: info?.description ?? '',
  };
  result.features = Array.from(adapter.features).sort();
  for (const key of LIMIT_KEYS) {
    const value = adapter.limits[key];
    if (typeof value === 'number' || typeof value === 'boolean' || typeof value === 'string') {
      result.limits[key] = value;
    }
  }
  result.maxColorAttachments = Number(adapter.limits.maxColorAttachments ?? 8);
  result.maxColorAttachmentBytesPerSample = Number(adapter.limits.maxColorAttachmentBytesPerSample ?? 32);
  result.maxStorageTexturesPerShaderStage = Number(adapter.limits.maxStorageTexturesPerShaderStage ?? 4);
  result.shaderF16 = adapter.features.has('shader-f16');
  result.float32Filterable = adapter.features.has('float32-filterable');
  result.timestampQuery = adapter.features.has('timestamp-query');

  let device;
  try {
    device = await adapter.requestDevice({ requiredFeatures: result.timestampQuery ? ['timestamp-query'] : [] });
  } catch (error) {
    addError('requestDevice(timestamp-query)', error);
    result.timestampQuery = false;
    device = await adapter.requestDevice();
  }
  device.addEventListener('uncapturederror', (event) => addError('uncaptured', event.error));

  const formats = ['rgba8unorm', 'rgba16float', 'rgba16float', 'rg16float'];
  result.mrt4ColorBytesPerSample = formats.reduce((total, format) => total + FORMAT_BYTES[format], 0);
  const colorTextures = formats.map((format) => device.createTexture({
    size: [8, 8], format,
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
  }));
  const depthTexture = device.createTexture({
    size: [8, 8], format: 'depth32float', usage: GPUTextureUsage.RENDER_ATTACHMENT,
  });
  const module = device.createShaderModule({ code: MRT_WGSL });

  result.mrt4PipelineCreated = await experiment(device, '4-MRT pipeline', async () => {
    const pipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: formats.map((format) => ({ format })) },
      primitive: { topology: 'triangle-list' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
    });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: colorTextures.map((texture) => ({
        view: texture.createView(),
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
        loadOp: 'clear', storeOp: 'store',
      })),
      depthStencilAttachment: {
        view: depthTexture.createView(),
        depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store',
      },
    });
    pass.setPipeline(pipeline);
    pass.draw(3);
    pass.end();
    device.queue.submit([encoder.finish()]);
    // Let submitted work finish so validation/uncaptured errors surface before
    // the error scope is popped; otherwise "true" can be reported too early.
    await device.queue.onSubmittedWorkDone();
  });

  // P1.5: "pipeline created" is not "rendered correctly". Read attachment 0 back.
  if (result.mrt4PipelineCreated) {
    result.mrt4ReadbackOk = await experiment(device, '4-MRT pixel readback', async () => {
      const at = await readPixels(device, colorTextures[0], 8, 8, 4);
      const pixel = at(0, 0);
      if (!closeRGBA(pixel, [255, 0, 0, 255], 2)) {
        throw new Error(`MRT attachment 0 pixel is [${pixel.join(', ')}], expected opaque red`);
      }
    });
  }

  const writePipeline = device.createComputePipeline({
    layout: 'auto', compute: { module: device.createShaderModule({ code: WRITE_WGSL }), entryPoint: 'main' },
  });
  const copyPipeline = device.createComputePipeline({
    layout: 'auto', compute: { module: device.createShaderModule({ code: COPY_WGSL }), entryPoint: 'main' },
  });
  const texA = device.createTexture({
    size: [4, 4], format: 'rgba8unorm',
    usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
  });
  const texB = device.createTexture({
    size: [4, 4], format: 'rgba8unorm',
    usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
  });
  const writeBindGroup = device.createBindGroup({
    layout: writePipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: texA.createView() }],
  });
  const copyBindGroup = device.createBindGroup({
    layout: copyPipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: texA.createView() }, { binding: 1, resource: texB.createView() }],
  });

  result.computeStorageTextureOk = await experiment(device, 'compute ping-pong', async () => {
    const encoder = device.createCommandEncoder();
    const first = encoder.beginComputePass();
    first.setPipeline(writePipeline);
    first.setBindGroup(0, writeBindGroup);
    first.dispatchWorkgroups(4, 4);
    first.end();
    const second = encoder.beginComputePass();
    second.setPipeline(copyPipeline);
    second.setBindGroup(0, copyBindGroup);
    second.dispatchWorkgroups(4, 4);
    second.end();
    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone();
  });

  // P1.5: verify the write -> sampled read -> storage write chain actually
  // produced the expected texels, not just that the dispatch was accepted.
  if (result.computeStorageTextureOk) {
    result.computeReadbackOk = await experiment(device, 'compute ping-pong readback', async () => {
      const at = await readPixels(device, texB, 4, 4, 4);
      for (let y = 0; y < 4; y += 1) {
        for (let x = 0; x < 4; x += 1) {
          const pixel = at(x, y);
          if (!closeRGBA(pixel, [128, 64, 191, 255], 3)) {
            throw new Error(`texB(${x},${y}) is [${pixel.join(', ')}], expected the copied value [128, 64, 191, 255]`);
          }
        }
      }
    });
  }

  result.mipStorageViewOk = await experiment(device, 'mip storage view', async () => {
    const mipTexture = device.createTexture({
      size: [8, 8], format: 'rgba8unorm', mipLevelCount: 2,
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    const mipView = mipTexture.createView({ baseMipLevel: 1, mipLevelCount: 1 });
    const bindGroup = device.createBindGroup({
      layout: writePipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: mipView }],
    });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(writePipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(4, 4);
    pass.end();
    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone();
  });

  if (result.timestampQuery) {
    try {
      const querySet = device.createQuerySet({ type: 'timestamp', count: 2 });
      const resolveBuffer = device.createBuffer({
        size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
      });
      const readBuffer = device.createBuffer({
        size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass({
        timestampWrites: { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 },
      });
      pass.setPipeline(writePipeline);
      pass.setBindGroup(0, writeBindGroup);
      pass.dispatchWorkgroups(4, 4);
      pass.end();
      encoder.resolveQuerySet(querySet, 0, 2, resolveBuffer, 0);
      encoder.copyBufferToBuffer(resolveBuffer, 0, readBuffer, 0, 16);
      device.queue.submit([encoder.finish()]);
      await readBuffer.mapAsync(GPUMapMode.READ);
      const values = new BigUint64Array(readBuffer.getMappedRange().slice(0));
      result.timestampQueryValid = values[1] >= values[0] && values[1] > 0n;
      readBuffer.unmap();
    } catch (error) {
      addError('timestamp-query', error);
    }
  }
}

try {
  await main();
} catch (error) {
  addError('probe', error);
}
window.__PROBE_RESULT__ = result;
window.__PROBE_DONE__ = true;
out.textContent = JSON.stringify(result, null, 2);
