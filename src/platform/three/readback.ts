import { HalfFloatType, type RenderTarget, type WebGPURenderer } from 'three/webgpu';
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
  const isHalf = buffer instanceof Uint16Array
    || (tex?.type === HalfFloatType && !(buffer instanceof Uint8Array));
  const f16 = isHalf && ArrayBuffer.isView(buffer)
    ? new Uint16Array(buffer.buffer, buffer.byteOffset, Math.floor(buffer.byteLength / 2))
    : null;
  const u8 = !isHalf && ArrayBuffer.isView(buffer)
    ? new Uint8Array(buffer.buffer, buffer.byteOffset, buffer.byteLength)
    : null;

  const mean: [number, number, number, number] = [0, 0, 0, 0];
  const lo: [number, number, number, number] = [Infinity, Infinity, Infinity, Infinity];
  const hi: [number, number, number, number] = [-Infinity, -Infinity, -Infinity, -Infinity];
  let nanCount = 0;
  let infCount = 0;
  let zeroAlpha = 0;
  const pixels = w * h;

  for (let i = 0; i < pixels; i += 1) {
    for (let c = 0 as 0 | 1 | 2 | 3; c < 4; c = (c + 1) as 0 | 1 | 2 | 3) {
      const k = i * 4 + c;
      let v = 0;
      if (f16) v = decodeF16(f16[k] ?? 0);
      else if (u8) v = (u8[k] ?? 0) / 255;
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
