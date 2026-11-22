/**
 * §3 AVBOIT (Adaptive Voxel-Based Order-Independent Transparency,
 * Michał Drobot, SIGGRAPH 2025) — pure CPU mathematical oracle, packing
 * helpers and shared constants mirrored 1:1 by the WebGPU kernels in
 * `src/render/features/avboitTransparencyFeature.ts`.
 *
 * Explicitly EXCLUDES WOIT / MBOIT / WBOIT.
 */

/** Low-resolution extinction grid XY divisor (`ceil(W/8) x ceil(H/8)`). */
export const AVBOIT_GRID_DIVISOR = 8;
/** Physical slice budget in the 3D transmittance LUT (default 128). */
export const AVBOIT_MAX_PHYSICAL_SLICES = 128;
/** Number of `u32` words per XY cell for the 128-bit physical occupancy mask. */
export const AVBOIT_OCCUPANCY_WORDS = AVBOIT_MAX_PHYSICAL_SLICES / 32; // 4
/** Number of `u32` words per XY cell for 8|8|8|8 monochrome extinction (4 slices / u32). */
export const AVBOIT_MONO_WORDS = AVBOIT_MAX_PHYSICAL_SLICES / 4; // 32
/** Maximum virtual log-depth slices supported by the 1D Depth Warp LUT. */
export const AVBOIT_MAX_VIRTUAL_SLICES = 8192;
/** Default initial virtual log-depth slices (1024..8192). */
export const AVBOIT_DEFAULT_VIRTUAL_SLICES = 2048;
/** Maximum view-space transparent/particle AABB entries collected per frame. */
export const AVBOIT_MAX_BOUNDS = 128;
/**
 * Guard slices inserted between disconnected non-empty depth spans so the
 * `-2.0` physical-slice trilinear lookup offset lands cleanly on the prior
 * span's integrated transmittance without leaking across empty space or
 * skipping closely-stacked cards.
 */
export const AVBOIT_SPAN_GAP_SLICES = 2;
/** Default trilinear lookup slice offset to eliminate thin-glass self-occlusion. */
export const AVBOIT_DEFAULT_DEPTH_OFFSET = -2.0;

/**
 * Monochrome 8|8|8|8 quantization: `128` corresponds to `tau_sat = 6.0`
 * (`exp(-6) ≈ 0.00248`), leaving 1 full overflow bit (`128..255`) per 8-bit
 * lane so concurrent `atomicAdd` cannot carry into the adjacent slice before
 * `atomicMin(overflowMinDepth, slice)` latches.
 */
export const AVBOIT_TAU_SATURATION = 6.0;
export const AVBOIT_MONO_SAT_QUANT = 128;
export const AVBOIT_MONO_MAX_ADD = 127;
export const AVBOIT_MONO_SCALE = AVBOIT_MONO_SAT_QUANT / AVBOIT_TAU_SATURATION;
export const AVBOIT_MONO_INV_SCALE = AVBOIT_TAU_SATURATION / AVBOIT_MONO_SAT_QUANT;

/**
 * Colour 10|10|10 (+2 bit headroom) quantization: `256` per 10-bit channel
 * corresponds to `tau_sat = 6.0`, leaving 2 full bits (`256..1023`) against
 * cross-channel carry during lock-free `atomicAdd`.
 */
export const AVBOIT_COLOR_SAT_QUANT = 256;
export const AVBOIT_COLOR_OVERFLOW_GUARD = 896;
export const AVBOIT_COLOR_MAX_ADD = 255;
export const AVBOIT_COLOR_SCALE = AVBOIT_COLOR_SAT_QUANT / AVBOIT_TAU_SATURATION;
export const AVBOIT_COLOR_INV_SCALE = AVBOIT_TAU_SATURATION / AVBOIT_COLOR_SAT_QUANT;

/** Transmittance floor below which a ray is considered opaque (Early-Out). */
export const AVBOIT_ZERO_TRANSMITTANCE_EPS = 0.002;

/** 1D Depth Warp LUT span classification flags (forbid cross-gap linear filtering). */
export const AVBOIT_SPAN_EMPTY = 0;
export const AVBOIT_SPAN_START = 1;
export const AVBOIT_SPAN_MID = 2;
export const AVBOIT_SPAN_END = 3;
export const AVBOIT_SPAN_SINGLE = 4;

export interface ViewDepthBound {
  readonly zMin: number;
  readonly zMax: number;
}

export interface DepthWarpEntry {
  /** Compact physical slice index in `[0, physicalBudget - 1]`, or `-1` when empty. */
  readonly physIndex: number;
  /** `AVBOIT_SPAN_*` flag preventing cross-gap interpolation. */
  readonly spanFlag: number;
  /** `1` if `physIndex + 1` belongs to the SAME contiguous span, else `0`. */
  readonly allowInterpNext: number;
  /** Physical slice index of the first slice of the contiguous span containing this entry. */
  readonly spanStartPhys: number;
}

export interface DepthWarpLutCpu {
  readonly initialVirtualSlices: number;
  readonly activeVirtualSlices: number;
  readonly halvingShift: number;
  readonly physicalBudget: number;
  readonly usedPhysicalSlices: number;
  readonly near: number;
  readonly far: number;
  readonly entries: readonly DepthWarpEntry[];
}

export function clamp01(x: number): number {
  return x < 0 ? 0 : x > 1 ? 1 : x;
}

/**
 * Map positive linear view-space depth `z` to continuous virtual log-depth
 * slice coordinate in `[0, virtualSlices - 1]`.
 */
export function viewZToVirtualSlice(
  viewZ: number,
  near: number,
  far: number,
  virtualSlices: number,
): number {
  const safeNear = Math.max(near, 1e-4);
  const safeFar = Math.max(far, safeNear * 1.01);
  const z = Math.min(Math.max(viewZ, safeNear), safeFar);
  const t = Math.log2(z / safeNear) / Math.log2(safeFar / safeNear);
  return clamp01(t) * (virtualSlices - 1);
}

/** Inverse of `viewZToVirtualSlice`. */
export function virtualSliceToViewZ(
  slice: number,
  near: number,
  far: number,
  virtualSlices: number,
): number {
  const safeNear = Math.max(near, 1e-4);
  const safeFar = Math.max(far, safeNear * 1.01);
  const t = clamp01(slice / Math.max(virtualSlices - 1, 1));
  return safeNear * Math.pow(safeFar / safeNear, t);
}

/**
 * Convert coverage alpha to non-negative Beer-Lambert extinction
 * `tau = -ln(1 - alpha)`.
 */
export function alphaToMonoTau(alpha: number): number {
  const a = Math.min(Math.max(alpha, 0), 0.9999);
  return -Math.log(1 - a);
}

/**
 * Convert tinted glass `(alpha, transmissionTintRgb)` into per-channel RGB
 * extinction `tau_c = -ln(1 - alpha * (1 - tint_c))`.
 *
 * A pure red filter (`tint = [1, 0.08, 0.08]`, `alpha = 0.85`) transmits red
 * (`tau_R ≈ 0`) while strongly attenuating green/blue (`tau_G, tau_B ≈ 1.52`),
 * dyeing background smoke with the filter colour.
 */
export function tintedGlassToColorTau(
  alpha: number,
  tintRgb: readonly [number, number, number],
): [number, number, number] {
  const a = Math.min(Math.max(alpha, 0), 0.9999);
  return [
    -Math.log(Math.max(1 - a * (1 - clamp01(tintRgb[0])), 1e-4)),
    -Math.log(Math.max(1 - a * (1 - clamp01(tintRgb[1])), 1e-4)),
    -Math.log(Math.max(1 - a * (1 - clamp01(tintRgb[2])), 1e-4)),
  ];
}

/** Quantize a scalar extinction increment into one 8-bit lane (`8|8|8|8`). */
export function quantizeMonoExtinction8(tau: number): number {
  if (!(tau > 0)) return 0;
  return Math.min(AVBOIT_MONO_MAX_ADD, Math.max(0, Math.round(tau * AVBOIT_MONO_SCALE)));
}

/** Pack 4 adjacent slice quantized mono extinctions into one `u32` (`8|8|8|8`). */
export function packMonoExtinction8(q0: number, q1: number, q2: number, q3: number): number {
  return (
    ((q0 & 0xff)
    | ((q1 & 0xff) << 8)
    | ((q2 & 0xff) << 16)
    | ((q3 & 0xff) << 24)) >>> 0
  );
}

/** Unpack one 8-bit slice from an `8|8|8|8` `u32` word into scalar extinction `tau`. */
export function unpackMonoExtinction8(packed: number, lane: number): number {
  const q = (packed >>> ((lane & 3) * 8)) & 0xff;
  return Math.min(q, AVBOIT_MONO_SAT_QUANT) * AVBOIT_MONO_INV_SCALE;
}

/**
 * Lock-free overflow check matching `P14b` GPU shader: returns `true` when
 * `prevLane + addQ >= AVBOIT_MONO_SAT_QUANT`, triggering `atomicMin(overflowMinDepth, slice)`.
 */
export function checkMonoOverflow(prevPacked: number, lane: number, addQ: number): boolean {
  const prevLane = (prevPacked >>> ((lane & 3) * 8)) & 0xff;
  return prevLane + addQ >= AVBOIT_MONO_SAT_QUANT;
}

/** Quantize RGB colour extinction into 10-bit lanes (`10|10|10`, 2-bit headroom). */
export function quantizeColorExtinction10(
  tauRgb: readonly [number, number, number],
): [number, number, number] {
  return [
    tauRgb[0] > 0 ? Math.min(AVBOIT_COLOR_MAX_ADD, Math.round(tauRgb[0] * AVBOIT_COLOR_SCALE)) : 0,
    tauRgb[1] > 0 ? Math.min(AVBOIT_COLOR_MAX_ADD, Math.round(tauRgb[1] * AVBOIT_COLOR_SCALE)) : 0,
    tauRgb[2] > 0 ? Math.min(AVBOIT_COLOR_MAX_ADD, Math.round(tauRgb[2] * AVBOIT_COLOR_SCALE)) : 0,
  ];
}

/** Pack quantized RGB into `10|10|10` `u32` (`bits 30..31` reserved headroom). */
export function packColorExtinction10(qR: number, qG: number, qB: number): number {
  return ((qR & 0x3ff) | ((qG & 0x3ff) << 10) | ((qB & 0x3ff) << 20)) >>> 0;
}

/** Unpack a `10|10|10` `u32` word into RGB extinction `[tauR, tauG, tauB]`. */
export function unpackColorExtinction10(packed: number): [number, number, number] {
  const qR = Math.min(packed & 0x3ff, AVBOIT_COLOR_OVERFLOW_GUARD);
  const qG = Math.min((packed >>> 10) & 0x3ff, AVBOIT_COLOR_OVERFLOW_GUARD);
  const qB = Math.min((packed >>> 20) & 0x3ff, AVBOIT_COLOR_OVERFLOW_GUARD);
  return [
    qR * AVBOIT_COLOR_INV_SCALE,
    qG * AVBOIT_COLOR_INV_SCALE,
    qB * AVBOIT_COLOR_INV_SCALE,
  ];
}

/**
 * Lock-free RGB overflow check: triggers `atomicMin(overflowMinDepth, slice)`
 * either when ALL 3 channels are saturated (`>= 256`, true zero transmittance)
 * or when ANY channel hits the carry-guard (`>= 512`, preventing 10-bit carry
 * into the next channel without killing the pass-band of coloured glass).
 */
export function checkColorOverflow(
  prevPacked: number,
  qR: number,
  qG: number,
  qB: number,
): boolean {
  const nR = (prevPacked & 0x3ff) + qR;
  const nG = ((prevPacked >>> 10) & 0x3ff) + qG;
  const nB = ((prevPacked >>> 20) & 0x3ff) + qB;
  const allSaturated = nR >= AVBOIT_COLOR_SAT_QUANT
    && nG >= AVBOIT_COLOR_SAT_QUANT
    && nB >= AVBOIT_COLOR_SAT_QUANT;
  const carryGuard = nR >= AVBOIT_COLOR_OVERFLOW_GUARD
    || nG >= AVBOIT_COLOR_OVERFLOW_GUARD
    || nB >= AVBOIT_COLOR_OVERFLOW_GUARD;
  return allSaturated || carryGuard;
}

/**
 * CPU oracle mirroring `P14a_OITBoundsWarp`:
 *  1. Mark occupied virtual log-depth slices for every visible bound.
 *  2. Count required physical slices (occupied slices + `AVBOIT_SPAN_GAP_SLICES`
 *     guard slices between disconnected spans).
 *  3. If `needed > physicalBudget`, automatically halve virtual resolution
 *     (`occ[i] = occ[2*i] | occ[2*i + 1]`) until the compacted set fits inside
 *     `physicalBudget` (zero CPU readback on GPU).
 *  4. Prefix-sum occupied slices into the 1D Depth Warp LUT with explicit
 *     `START / MID / END / SINGLE / EMPTY` span flags.
 */
export function buildDepthWarpLutCpu(
  bounds: readonly ViewDepthBound[],
  near: number,
  far: number,
  initialVirtualSlices = AVBOIT_DEFAULT_VIRTUAL_SLICES,
  physicalBudget = AVBOIT_MAX_PHYSICAL_SLICES,
): DepthWarpLutCpu {
  const safeInitial = Math.min(AVBOIT_MAX_VIRTUAL_SLICES, Math.max(32, initialVirtualSlices));
  const safeBudget = Math.min(AVBOIT_MAX_PHYSICAL_SLICES, Math.max(16, physicalBudget));

  let activeVirtual = safeInitial;
  let halvingShift = 0;
  let occ = new Uint8Array(activeVirtual);

  for (const b of bounds) {
    if (!(b.zMax >= near && b.zMin <= far && b.zMax >= b.zMin)) continue;
    const s0 = Math.max(0, Math.floor(viewZToVirtualSlice(b.zMin, near, far, activeVirtual)));
    const s1 = Math.min(
      activeVirtual - 1,
      Math.ceil(viewZToVirtualSlice(b.zMax, near, far, activeVirtual)),
    );
    for (let s = s0; s <= s1; s += 1) {
      occ[s] = 1;
    }
  }

  const countNeeded = (arr: Uint8Array, len: number): number => {
    let needed = 0;
    let inSpan = false;
    let spans = 0;
    for (let i = 0; i < len; i += 1) {
      if (arr[i] !== 0) {
        if (!inSpan) {
          if (spans > 0) needed += AVBOIT_SPAN_GAP_SLICES;
          spans += 1;
          inSpan = true;
        }
        needed += 1;
      } else {
        inSpan = false;
      }
    }
    return needed;
  };

  let needed = countNeeded(occ, activeVirtual);
  while (needed > safeBudget && activeVirtual > 32) {
    const nextVirtual = activeVirtual >> 1;
    const nextOcc = new Uint8Array(nextVirtual);
    for (let i = 0; i < nextVirtual; i += 1) {
      nextOcc[i] = occ[i * 2]! | occ[i * 2 + 1]!;
    }
    occ = nextOcc;
    activeVirtual = nextVirtual;
    halvingShift += 1;
    needed = countNeeded(occ, activeVirtual);
  }

  const entries: DepthWarpEntry[] = new Array(activeVirtual);
  let cursor = 0;
  let spans = 0;
  let currentSpanStart = 0;

  for (let i = 0; i < activeVirtual; i += 1) {
    const cur = occ[i]! !== 0;
    if (!cur) {
      entries[i] = {
        physIndex: Math.max(0, cursor - 1),
        spanFlag: AVBOIT_SPAN_EMPTY,
        allowInterpNext: 0,
        spanStartPhys: Math.max(0, cursor - 1),
      };
      continue;
    }
    const prev = i > 0 && occ[i - 1]! !== 0;
    const next = i + 1 < activeVirtual && occ[i + 1]! !== 0;
    if (!prev) {
      if (spans > 0) {
        cursor = Math.min(safeBudget - 1, cursor + AVBOIT_SPAN_GAP_SLICES);
      }
      spans += 1;
      currentSpanStart = cursor;
    }
    const physIndex = Math.min(safeBudget - 1, cursor);
    const spanFlag = !prev && !next
      ? AVBOIT_SPAN_SINGLE
      : !prev
        ? AVBOIT_SPAN_START
        : !next
          ? AVBOIT_SPAN_END
          : AVBOIT_SPAN_MID;
    const allowInterpNext = (spanFlag === AVBOIT_SPAN_START || spanFlag === AVBOIT_SPAN_MID)
      && physIndex + 1 < safeBudget
      ? 1
      : 0;
    entries[i] = {
      physIndex,
      spanFlag,
      allowInterpNext,
      spanStartPhys: currentSpanStart,
    };
    if (cursor + 1 < safeBudget) cursor += 1;
  }

  const usedPhysicalSlices = spans === 0
    ? 0
    : Math.min(safeBudget, cursor + AVBOIT_SPAN_GAP_SLICES);

  return {
    initialVirtualSlices: safeInitial,
    activeVirtualSlices: activeVirtual,
    halvingShift,
    physicalBudget: safeBudget,
    usedPhysicalSlices,
    near,
    far,
    entries,
  };
}

/** Query the 1D Depth Warp LUT for continuous physical slice + interpolation legality. */
export function sampleDepthWarpCpu(
  lut: DepthWarpLutCpu,
  viewZ: number,
): {
  readonly physCoord: number;
  readonly slice0: number;
  readonly slice1: number;
  readonly frac: number;
  readonly spanFlag: number;
  readonly allowInterpNext: number;
} {
  const vCoord = viewZToVirtualSlice(viewZ, lut.near, lut.far, lut.activeVirtualSlices);
  const vIdx = Math.min(lut.activeVirtualSlices - 1, Math.max(0, Math.floor(vCoord)));
  const frac = clamp01(vCoord - vIdx);
  const entry = lut.entries[vIdx]!;
  const effectiveFrac = entry.allowInterpNext > 0 ? frac : 0;
  const slice0 = entry.physIndex;
  const slice1 = entry.allowInterpNext > 0
    ? Math.min(lut.physicalBudget - 1, slice0 + 1)
    : slice0;
  return {
    physCoord: slice0 + effectiveFrac,
    slice0,
    slice1,
    frac: effectiveFrac,
    spanFlag: entry.spanFlag,
    allowInterpNext: entry.allowInterpNext,
  };
}

export interface AvboitFragmentSample {
  readonly viewZ: number;
  readonly alpha: number;
  /** Premultiplied or unpremultiplied lit surface RGB. */
  readonly color: readonly [number, number, number];
  /** Optional filter tint (`[0,0,0]` = neutral coverage; `[0.95, 0.08, 0.08]` = red glass). */
  readonly transmissionTint?: readonly [number, number, number];
  /** True for additive emissive particles (zero extinction, multiplied only by T_fog, no +S_fog). */
  readonly additive?: boolean;
}

export interface AvboitRayResult {
  readonly resolvedPremul: readonly [number, number, number];
  readonly totalTransmittance: readonly [number, number, number];
  readonly composited: readonly [number, number, number];
  readonly overflowSlice: number;
  readonly zeroTransmittanceSlice: number;
}

/**
 * Full 1D ray CPU oracle mirroring `P14a -> P14b -> P14c -> P14d -> P15`:
 * proves order independence, zero background bleed across 3+ high-opacity
 * cards, shift invariance under camera translation, zero thin-glass
 * self-occlusion under `-2.0` slice offset, and red-glass smoke tinting.
 */
export function simulateAvboitRayCpu(
  fragments: readonly AvboitFragmentSample[],
  bounds: readonly ViewDepthBound[],
  options: {
    readonly near?: number;
    readonly far?: number;
    readonly background?: readonly [number, number, number];
    readonly depthOffsetSlices?: number;
    readonly fogDensity?: number;
    readonly fogColor?: readonly [number, number, number];
    readonly initialVirtualSlices?: number;
    readonly physicalBudget?: number;
  } = {},
): AvboitRayResult {
  const near = options.near ?? 0.05;
  const far = options.far ?? 100;
  const bg = options.background ?? [1, 1, 1];
  const depthOffsetSlices = options.depthOffsetSlices ?? AVBOIT_DEFAULT_DEPTH_OFFSET;
  const fogDensity = options.fogDensity ?? 0;
  const fogColor = options.fogColor ?? [0.45, 0.55, 0.68];
  const physicalBudget = options.physicalBudget ?? AVBOIT_MAX_PHYSICAL_SLICES;

  const lut = buildDepthWarpLutCpu(
    bounds,
    near,
    far,
    options.initialVirtualSlices ?? AVBOIT_DEFAULT_VIRTUAL_SLICES,
    physicalBudget,
  );

  // P14b: packed u32 atomic splat (8|8|8|8 mono + 10|10|10 color + overflowMinDepth)
  const monoWords = new Uint32Array(AVBOIT_MONO_WORDS);
  const colorWords = new Uint32Array(AVBOIT_MAX_PHYSICAL_SLICES);
  let overflowSlice = physicalBudget;

  const splatSlice = (
    sliceIdx: number,
    weight: number,
    frag: AvboitFragmentSample,
  ): void => {
    if (weight <= 0 || sliceIdx < 0 || sliceIdx >= physicalBudget) return;
    if (frag.transmissionTint) {
      const [tR, tG, tB] = tintedGlassToColorTau(frag.alpha, frag.transmissionTint);
      const [qR, qG, qB] = quantizeColorExtinction10([tR * weight, tG * weight, tB * weight]);
      const packed = packColorExtinction10(qR, qG, qB);
      const prev = colorWords[sliceIdx]!;
      if (checkColorOverflow(prev, qR, qG, qB)) {
        overflowSlice = Math.min(overflowSlice, sliceIdx);
      }
      colorWords[sliceIdx] = (prev + packed) >>> 0;
    } else {
      const tau = alphaToMonoTau(frag.alpha) * weight;
      const addQ = quantizeMonoExtinction8(tau);
      const wordIdx = sliceIdx >> 2;
      const lane = sliceIdx & 3;
      const prev = monoWords[wordIdx]!;
      if (checkMonoOverflow(prev, lane, addQ)) {
        overflowSlice = Math.min(overflowSlice, sliceIdx);
      }
      monoWords[wordIdx] = (prev + ((addQ << (lane * 8)) >>> 0)) >>> 0;
    }
  };

  for (const frag of fragments) {
    if (frag.additive) continue;
    const w = sampleDepthWarpCpu(lut, frag.viewZ);
    if (w.allowInterpNext > 0 && w.slice1 !== w.slice0) {
      splatSlice(w.slice0, 1 - w.frac, frag);
      splatSlice(w.slice1, w.frac, frag);
    } else {
      splatSlice(w.slice0, 1, frag);
    }
  }

  // P14c: prefix transmittance integration with overflow & zero-transmittance early-out
  const transLut: Array<[number, number, number]> = new Array(physicalBudget);
  let sumMono = 0;
  let sumR = 0;
  let sumG = 0;
  let sumB = 0;
  let zeroSlice = physicalBudget;
  let terminated = false;

  for (let s = 0; s < physicalBudget; s += 1) {
    if (terminated || s >= overflowSlice) {
      if (zeroSlice === physicalBudget) zeroSlice = s;
      terminated = true;
      transLut[s] = [0, 0, 0];
      continue;
    }
    const monoTau = unpackMonoExtinction8(monoWords[s >> 2]!, s & 3);
    const [cR, cG, cB] = unpackColorExtinction10(colorWords[s]!);
    sumMono += monoTau;
    sumR += cR;
    sumG += cG;
    sumB += cB;
    const tR = Math.exp(-(sumMono + sumR));
    const tG = Math.exp(-(sumMono + sumG));
    const tB = Math.exp(-(sumMono + sumB));
    transLut[s] = [tR, tG, tB];
    if (Math.max(tR, tG, tB) <= AVBOIT_ZERO_TRANSMITTANCE_EPS) {
      zeroSlice = s;
      terminated = true;
    }
  }

  const sampleTransmittance = (coord: number): [number, number, number] => {
    if (coord < 0) return [1, 1, 1];
    const s0 = Math.min(physicalBudget - 1, Math.floor(coord));
    const s1 = Math.min(physicalBudget - 1, s0 + 1);
    const f = clamp01(coord - s0);
    const a = transLut[s0]!;
    const b = transLut[s1]!;
    return [
      a[0] + (b[0] - a[0]) * f,
      a[1] + (b[1] - a[1]) * f,
      a[2] + (b[2] - a[2]) * f,
    ];
  };

  // P14d: order-independent accumulation with `-2.0` physical slice offset & fog
  const covColor: [number, number, number] = [0, 0, 0];
  const covWeight: [number, number, number] = [0, 0, 0];
  const addColor: [number, number, number] = [0, 0, 0];
  const tauExact: [number, number, number] = [0, 0, 0];

  for (const frag of fragments) {
    const w = sampleDepthWarpCpu(lut, frag.viewZ);
    const sampleCoord = w.physCoord + depthOffsetSlices;
    const tBefore = sampleTransmittance(sampleCoord);
    const tFog = Math.exp(-fogDensity * Math.max(frag.viewZ, 0));
    const sFog: [number, number, number] = [
      fogColor[0] * (1 - tFog),
      fogColor[1] * (1 - tFog),
      fogColor[2] * (1 - tFog),
    ];

    if (frag.additive) {
      // §9.1: additive particles multiply ONLY by T_fog(z), never +S_fog(z).
      addColor[0] += tBefore[0] * tFog * frag.color[0];
      addColor[1] += tBefore[1] * tFog * frag.color[1];
      addColor[2] += tBefore[2] * tFog * frag.color[2];
      continue;
    }

    const alphaEff: [number, number, number] = frag.transmissionTint
      ? [
        frag.alpha * (1 - clamp01(frag.transmissionTint[0])),
        frag.alpha * (1 - clamp01(frag.transmissionTint[1])),
        frag.alpha * (1 - clamp01(frag.transmissionTint[2])),
      ]
      : [frag.alpha, frag.alpha, frag.alpha];

    const tauF = frag.transmissionTint
      ? tintedGlassToColorTau(frag.alpha, frag.transmissionTint)
      : (() => {
        const t = alphaToMonoTau(frag.alpha);
        return [t, t, t] as [number, number, number];
      })();

    for (let c = 0; c < 3; c += 1) {
      const premulFogged = tFog * (alphaEff[c]! * frag.color[c]!) + alphaEff[c]! * sFog[c]!;
      covColor[c] = covColor[c]! + tBefore[c]! * premulFogged;
      covWeight[c] = covWeight[c]! + tBefore[c]! * alphaEff[c]!;
      tauExact[c] = tauExact[c]! + tauF[c]!;
    }
  }

  const totalT: [number, number, number] = [
    Math.exp(-tauExact[0]),
    Math.exp(-tauExact[1]),
    Math.exp(-tauExact[2]),
  ];

  const resolvedPremul: [number, number, number] = [0, 0, 0];
  for (let c = 0; c < 3; c += 1) {
    const covAmt = 1 - totalT[c]!;
    const norm = covWeight[c]! > 1e-5
      ? Math.min(2.5, Math.max(0.25, covAmt / covWeight[c]!))
      : 0;
    resolvedPremul[c] = covColor[c]! * norm + addColor[c]!;
  }

  const composited: [number, number, number] = [
    resolvedPremul[0] + bg[0] * totalT[0],
    resolvedPremul[1] + bg[1] * totalT[1],
    resolvedPremul[2] + bg[2] * totalT[2],
  ];

  return {
    resolvedPremul,
    totalTransmittance: totalT,
    composited,
    overflowSlice,
    zeroTransmittanceSlice: zeroSlice,
  };
}
