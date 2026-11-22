import { FloatType, HalfFloatType, RGFormat, RedFormat, type RenderTarget, type WebGPURenderer } from 'three/webgpu';
import type { SignalStats } from '../../runtime/types.js';

/** IEEE 754 binary16 -> JS number (GPU readback of HalfFloat render targets). */
export function decodeF16(bits: number): number {
  const sign = (bits & 0x8000) !== 0 ? -1 : 1;
  const exponent = (bits >> 10) & 0x1f;
  const mantissa = bits & 0x3ff;
  if (exponent === 0) return sign * 2 ** -14 * (mantissa / 1024);
  if (exponent === 31) return mantissa !== 0 ? Number.NaN : sign * Number.POSITIVE_INFINITY;
  return sign * 2 ** (exponent - 15) * (1 + mantissa / 1024);
}

const round5 = (x: number): number => Math.round(x * 100000) / 100000;

/** Analytical stats for constant semantic fallback signals when a pass is skipped. */
export function constantSignalStats(
  signal: string,
  width: number,
  height: number,
  rgba: readonly [number, number, number, number],
): SignalStats {
  const mean: [number, number, number, number] = [
    round5(rgba[0]),
    round5(rgba[1]),
    round5(rgba[2]),
    round5(rgba[3]),
  ];
  return {
    signal,
    width,
    height,
    mean,
    min: [...mean],
    max: [...mean],
    nanCount: 0,
    infCount: 0,
    zeroAlphaFraction: rgba[3] === 0 ? 1 : 0,
  };
}

interface DecodedPixelView {
  readonly f32: Float32Array | null;
  readonly f16: Uint16Array | null;
  readonly u8: Uint8Array | null;
  readonly channels: number;
}

function decodePixelBuffer(
  buffer: unknown,
  tex: RenderTarget['textures'][number] | undefined,
): DecodedPixelView {
  const isFloat = buffer instanceof Float32Array
    || (tex?.type === FloatType && !(buffer instanceof Uint8Array) && !(buffer instanceof Uint16Array));
  const f32 = isFloat && ArrayBuffer.isView(buffer)
    ? new Float32Array(buffer.buffer, buffer.byteOffset, Math.floor(buffer.byteLength / 4))
    : null;
  const isHalf = !isFloat && (buffer instanceof Uint16Array
    || (tex?.type === HalfFloatType && !(buffer instanceof Uint8Array)));
  const f16 = isHalf && ArrayBuffer.isView(buffer)
    ? new Uint16Array(buffer.buffer, buffer.byteOffset, Math.floor(buffer.byteLength / 2))
    : null;
  const u8 = !isFloat && !isHalf && ArrayBuffer.isView(buffer)
    ? new Uint8Array(buffer.buffer, buffer.byteOffset, buffer.byteLength)
    : null;
  const channels = tex?.format === RGFormat ? 2 : (tex?.format === RedFormat ? 1 : 4);
  return { f32, f16, u8, channels };
}

/**
 * Copy a render target back to the CPU and reduce it to compact statistics.
 * UNORM8 targets are normalised to 0..1 so GBuffer depth and HDR transmittance
 * are comparable. Strictly read-only: no renderer state is changed.
 */
export async function readRenderTargetStats(
  renderer: WebGPURenderer,
  target: RenderTarget,
  signal: string,
  attachmentIndex = 0,
): Promise<SignalStats> {
  const w = target.width;
  const h = target.height;
  const buffer = await renderer.readRenderTargetPixelsAsync(target, 0, 0, w, h, attachmentIndex);
  const tex = target.textures[attachmentIndex] ?? target.textures[0];
  const { f32, f16, u8, channels } = decodePixelBuffer(buffer, tex);
  const mean: [number, number, number, number] = [0, 0, 0, 0];
  const lo: [number, number, number, number] = [Infinity, Infinity, Infinity, Infinity];
  const hi: [number, number, number, number] = [-Infinity, -Infinity, -Infinity, -Infinity];
  let nanCount = 0;
  let infCount = 0;
  let zeroAlpha = 0;
  const pixels = w * h;

  for (let i = 0; i < pixels; i += 1) {
    for (let c = 0 as 0 | 1 | 2 | 3; c < 4; c = (c + 1) as 0 | 1 | 2 | 3) {
      let v = 0;
      if (c < channels) {
        const k = i * channels + c;
        if (f32) v = f32[k] ?? 0;
        else if (f16) v = decodeF16(f16[k] ?? 0);
        else if (u8) v = (u8[k] ?? 0) / 255;
      }
      if (Number.isNaN(v)) {
        nanCount += 1;
        continue;
      }
      if (!Number.isFinite(v)) {
        infCount += 1;
        continue;
      }
      mean[c] += v;
      if (v < lo[c]) lo[c] = v;
      if (v > hi[c]) hi[c] = v;
      if (c === 3 && v === 0) zeroAlpha += 1;
    }
  }

  const safePixels = Math.max(1, pixels);
  return {
    signal,
    width: w,
    height: h,
    mean: [
      round5(mean[0] / safePixels),
      round5(mean[1] / safePixels),
      round5(mean[2] / safePixels),
      round5(mean[3] / safePixels),
    ],
    min: [round5(lo[0]), round5(lo[1]), round5(lo[2]), round5(lo[3])],
    max: [round5(hi[0]), round5(hi[1]), round5(hi[2]), round5(hi[3])],
    nanCount,
    infCount,
    zeroAlphaFraction: round5(zeroAlpha / safePixels),
  };
}

export interface LinearHdrReadback {
  readonly signal: string;
  readonly width: number;
  readonly height: number;
  /** Packed RGBA linear Float32 values (length = width * height * 4), top-left origin. */
  readonly data: Float32Array;
}

/**
 * §9.3: Read back full-resolution linear RGBA Float32 pixels from a RenderTarget
 * (decoding HalfFloat / UNORM8 transparently with zero tone-mapping or clamping).
 */
export async function readRenderTargetFloat32(
  renderer: WebGPURenderer,
  target: RenderTarget,
  signal: string,
  attachmentIndex = 0,
): Promise<LinearHdrReadback> {
  const w = target.width;
  const h = target.height;
  const buffer = await renderer.readRenderTargetPixelsAsync(target, 0, 0, w, h, attachmentIndex);
  const tex = target.textures[attachmentIndex] ?? target.textures[0];
  const { f32, f16, u8, channels } = decodePixelBuffer(buffer, tex);
  const pixels = w * h;
  const out = new Float32Array(pixels * 4);

  for (let i = 0; i < pixels; i += 1) {
    const base = i * 4;
    for (let c = 0; c < 4; c += 1) {
      let v = c === 3 ? 1 : 0;
      if (c < channels) {
        const k = i * channels + c;
        if (f32) v = f32[k] ?? 0;
        else if (f16) v = decodeF16(f16[k] ?? 0);
        else if (u8) v = (u8[k] ?? 0) / 255;
      }
      out[base + c] = Number.isFinite(v) ? v : 0;
    }
  }
  return { signal, width: w, height: h, data: out };
}
