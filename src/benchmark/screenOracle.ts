/**
 * §14.5 (Doc §13.2) — High-Sample Deterministic `Screen Oracle` (64–256 spp)
 * & Error Decomposition Utility.
 *
 * Evaluates a converged deterministic high-sample screen-space solver under the
 * **exact same GBuffer, `sceneDepth`, `SourceRadiance`, and `missPolicy`** as the
 * real-time transport pipeline, decomposing total reference error into two
 * orthogonal diagnostic buckets:
 *   1. `screenInfoDeficitSmape = SMAPE(ScreenOracle, CyclesRef)`
 *      -> Irreducible information loss caused by off-screen / occluded geometry
 *         absent from the current-frame GBuffer;
 *   2. `estimatorDenoiseSmape = SMAPE(Realtime, ScreenOracle)`
 *      -> Reducible estimator variance & spatiotemporal denoiser bias!
 */
import type { RendererConfig } from '../contracts/renderer-config.js';
import type { RenderSession } from '../render/session/RenderSession.js';
import { readRenderTargetFloat32 } from '../platform/three/readback.js';

export interface ScreenOracleDecomposition {
  readonly totalSmape: number | null;
  readonly screenInfoDeficitSmape: number | null;
  readonly estimatorDenoiseSmape: number;
  /** Fraction of combined error attributable to screen information deficit (`[0, 1]`). */
  readonly screenDeficitShare: number | null;
  readonly realtimeMeanLuma: number;
  readonly oracleMeanLuma: number;
  readonly cyclesMeanLuma: number | null;
  readonly sampleCount: number;
}

export interface ScreenOracleRunResult extends ScreenOracleDecomposition {
  readonly samplesPerPixel: number;
  readonly batches: number;
  readonly width: number;
  readonly height: number;
  readonly missPolicy: RendererConfig['transport']['missPolicy'];
  readonly inputMode: RendererConfig['inputMode'];
  /** Convergence check: SMAPE between first half and full oracle accumulation. */
  readonly convergenceHalfSmape: number;
  /** Independence proof: SMAPE between raw batch 0 and batch 1 (`> 0` proves distinct stochastic strata). */
  readonly interBatchDiffSmape: number;
}

const LUMA_R = 0.2126;
const LUMA_G = 0.7152;
const LUMA_B = 0.0722;

/**
 * Pure float64 symmetric mean absolute percentage error (SMAPE) over RGBA
 * float32/number buffers (ignores alpha; clamps negative values to 0).
 */
export function computeRgbaSmape(
  a: ArrayLike<number>,
  b: ArrayLike<number>,
  eps = 0.01,
): number {
  const n = Math.min(a.length, b.length);
  const pixels = Math.floor(n / 4);
  if (pixels <= 0) return 0;
  let sum = 0;
  for (let i = 0; i < pixels; i += 1) {
    const o = i * 4;
    for (let c = 0; c < 3; c += 1) {
      const va = Math.max(0, Number.isFinite(a[o + c]!) ? a[o + c]! : 0);
      const vb = Math.max(0, Number.isFinite(b[o + c]!) ? b[o + c]! : 0);
      sum += (2 * Math.abs(va - vb)) / (va + vb + eps);
    }
  }
  return sum / (pixels * 3);
}

/** Mean Rec.709 luminance of an RGBA float buffer. */
export function computeRgbaMeanLuma(buf: ArrayLike<number>): number {
  const pixels = Math.floor(buf.length / 4);
  if (pixels <= 0) return 0;
  let sum = 0;
  for (let i = 0; i < pixels; i += 1) {
    const o = i * 4;
    const r = Math.max(0, Number.isFinite(buf[o]!) ? buf[o]! : 0);
    const g = Math.max(0, Number.isFinite(buf[o + 1]!) ? buf[o + 1]! : 0);
    const b = Math.max(0, Number.isFinite(buf[o + 2]!) ? buf[o + 2]! : 0);
    sum += r * LUMA_R + g * LUMA_G + b * LUMA_B;
  }
  return sum / pixels;
}

/**
 * Pure CPU oracle implementing Doc §13.2 error decomposition:
 *  - `totalSmape = SMAPE(realtime, cyclesRef)`
 *  - `screenInfoDeficitSmape = SMAPE(screenOracle, cyclesRef)`
 *  - `estimatorDenoiseSmape = SMAPE(realtime, screenOracle)`
 */
export function decomposeScreenOracleErrorCpu(params: {
  readonly realtimeRgba: ArrayLike<number>;
  readonly oracleRgba: ArrayLike<number>;
  readonly cyclesRgba?: ArrayLike<number> | null;
  readonly sampleCount?: number;
}): ScreenOracleDecomposition {
  const estimatorDenoiseSmape = computeRgbaSmape(params.realtimeRgba, params.oracleRgba);
  const realtimeMeanLuma = computeRgbaMeanLuma(params.realtimeRgba);
  const oracleMeanLuma = computeRgbaMeanLuma(params.oracleRgba);

  let totalSmape: number | null = null;
  let screenInfoDeficitSmape: number | null = null;
  let screenDeficitShare: number | null = null;
  let cyclesMeanLuma: number | null = null;

  if (params.cyclesRgba && params.cyclesRgba.length >= 4) {
    totalSmape = computeRgbaSmape(params.realtimeRgba, params.cyclesRgba);
    screenInfoDeficitSmape = computeRgbaSmape(params.oracleRgba, params.cyclesRgba);
    cyclesMeanLuma = computeRgbaMeanLuma(params.cyclesRgba);
    const denom = screenInfoDeficitSmape + estimatorDenoiseSmape;
    screenDeficitShare = denom > 1e-6 ? screenInfoDeficitSmape / denom : 0;
  }

  return {
    totalSmape,
    screenInfoDeficitSmape,
    estimatorDenoiseSmape,
    screenDeficitShare,
    realtimeMeanLuma,
    oracleMeanLuma,
    cyclesMeanLuma,
    sampleCount: params.sampleCount ?? 64,
  };
}

/**
 * Run a deterministic multi-batch high-sample `Screen Oracle` (64–256 spp)
 * directly on the live GPU session under the identical GBuffer, `sceneDepth`,
 * `SourceRadiance`, and `missPolicy`, accumulating unbiased independent batches
 * and returning the Doc §13.2 error decomposition against the 1-frame real-time
 * output (and optional linear Cycles reference buffer).
 */
/** Bilinearly resample a top-left RGBA float buffer when comparing differing resolutions. */
export function resampleRgbaFloat32(
  src: ArrayLike<number>,
  srcW: number,
  srcH: number,
  dstW: number,
  dstH: number,
): Float32Array {
  const out = new Float32Array(dstW * dstH * 4);
  if (srcW <= 0 || srcH <= 0 || dstW <= 0 || dstH <= 0) return out;
  for (let y = 0; y < dstH; y += 1) {
    const sy = Math.min(srcH - 1, Math.max(0, ((y + 0.5) / dstH) * srcH - 0.5));
    const y0 = Math.floor(sy);
    const y1 = Math.min(srcH - 1, y0 + 1);
    const fy = sy - y0;
    for (let x = 0; x < dstW; x += 1) {
      const sx = Math.min(srcW - 1, Math.max(0, ((x + 0.5) / dstW) * srcW - 0.5));
      const x0 = Math.floor(sx);
      const x1 = Math.min(srcW - 1, x0 + 1);
      const fx = sx - x0;
      const o00 = (y0 * srcW + x0) * 4;
      const o10 = (y0 * srcW + x1) * 4;
      const o01 = (y1 * srcW + x0) * 4;
      const o11 = (y1 * srcW + x1) * 4;
      const dst = (y * dstW + x) * 4;
      for (let c = 0; c < 4; c += 1) {
        const v0 = (src[o00 + c] ?? 0) * (1 - fx) + (src[o10 + c] ?? 0) * fx;
        const v1 = (src[o01 + c] ?? 0) * (1 - fx) + (src[o11 + c] ?? 0) * fx;
        out[dst + c] = v0 * (1 - fy) + v1 * fy;
      }
    }
  }
  return out;
}

export async function runGpuScreenOracle(params: {
  readonly session: RenderSession;
  readonly config: RendererConfig;
  readonly stepFrame: () => Promise<void> | void;
  /** Temporarily override `config.transport.historyMaxFrames` during raw oracle accumulation so batches are strictly independent. */
  readonly setHistoryMaxFrames?: (frames: number) => void;
  /** Advance the runtime/InputSource deterministic seed frame (keeping camera jitter at [0,0] while advancing `f.frame`!). */
  readonly setBatchSeed?: (batchIndex: number, seedFrame: number) => void;
  readonly samplesPerPixel?: number;
  readonly cyclesReferenceRgba?: Float32Array | null;
  readonly cyclesWidth?: number;
  readonly cyclesHeight?: number;
}): Promise<ScreenOracleRunResult> {
  const { session, config, stepFrame, setHistoryMaxFrames, setBatchSeed } = params;
  const targetSpp = Math.max(64, Math.min(256, Math.round(params.samplesPerPixel ?? 64)));
  // Accumulate >= 16 genuinely independent raw pre-denoiser transport batches (`DirectionalRadiance`
  // from P07a_Transport with temporal history disabled and per-batch golden-ratio/R2 strata) so
  // `estimatorDenoiseSmape` honestly captures BOTH single-frame Monte Carlo variance AND P07b denoiser bias!
  const samplesPerBatch = config.transport.backend === 'ssilvb' ? 4 : 4;
  const batches = Math.max(16, Math.ceil(targetSpp / samplesPerBatch));
  const actualSpp = batches * samplesPerBatch;

  const realtimeTarget = session.pool.resolve('IndirectDiffuseIrradiance');
  const w = realtimeTarget.width;
  const h = realtimeTarget.height;

  // 1. Capture normal 1-frame real-time denoised IndirectDiffuseIrradiance baseline
  await stepFrame();
  const realtimeRead = await readRenderTargetFloat32(
    session.platform.renderer,
    realtimeTarget,
    'IndirectDiffuseIrradiance',
  );
  const realtimeRgba = realtimeRead.data;

  // 2. Disable temporal history and accumulate `batches` (>= 16) independent raw pre-denoiser
  //    `DirectionalRadiance` passes under identical GBuffer, SceneDepth, SourceRadiance & missPolicy.
  const rawTarget = session.pool.resolve('DirectionalRadiance');
  const rw = rawTarget.width;
  const rh = rawTarget.height;
  const prevDeterministic = session.deterministicCapture;
  const prevHistMax = config.transport.historyMaxFrames;
  const prevOracleRot = session.oracleRotationOffset;
  const prevOracleRad = session.oracleRadialOffset;
  session.deterministicCapture = false;
  setHistoryMaxFrames?.(0);
  session.invalidateLightingHistory();

  const rawAccum = new Float64Array(rw * rh * 4);
  const rawHalfAccum = new Float64Array(rw * rh * 4);
  const halfBatches = Math.max(1, Math.floor(batches / 2));
  let batch0Rgba: Float32Array | null = null;
  let batch1Rgba: Float32Array | null = null;

  try {
    for (let b = 0; b < batches; b += 1) {
      // Advance deterministic low-discrepancy R2 / golden-ratio strata & frame seed so EVERY batch
      // traces genuinely independent rotated hemisphere slices and radial offsets across all backends
      // (`ssilvb`, `ss_restir`, `radiance_cascades`) while keeping camera jitter strictly [0, 0]!
      const seed = 1000 + b * 17;
      session.oracleRotationOffset = ((b * 0.61803398875) % 1.0) * (Math.PI * 2);
      session.oracleRadialOffset = (b * 0.7548776662466927) % 1.0;
      setBatchSeed?.(b, seed);
      session.frameUniforms.frame.value = seed;
      if (config.transport.multiBounce) {
        session.invalidateLightingHistory();
      }
      await stepFrame();
      const sampleRead = await readRenderTargetFloat32(
        session.platform.renderer,
        rawTarget,
        'DirectionalRadiance',
        0,
      );
      const sampleRgba = sampleRead.data;
      if (b === 0) batch0Rgba = new Float32Array(sampleRgba);
      else if (b === 1) batch1Rgba = new Float32Array(sampleRgba);
      for (let i = 0; i < rawAccum.length; i += 1) {
        const v = Number.isFinite(sampleRgba[i]!) ? sampleRgba[i]! : 0;
        rawAccum[i]! += v;
        if (b < halfBatches) rawHalfAccum[i]! += v;
      }
    }
  } finally {
    setHistoryMaxFrames?.(prevHistMax);
    session.oracleRotationOffset = prevOracleRot;
    session.oracleRadialOffset = prevOracleRad;
    session.deterministicCapture = prevDeterministic;
    session.invalidateLightingHistory();
  }

  const interBatchDiffSmape = batch0Rgba && batch1Rgba
    ? computeRgbaSmape(batch0Rgba, batch1Rgba)
    : 0;

  const rawOracle = new Float32Array(rawAccum.length);
  const rawHalfOracle = new Float32Array(rawAccum.length);
  for (let i = 0; i < rawAccum.length; i += 1) {
    rawOracle[i] = rawAccum[i]! / batches;
    rawHalfOracle[i] = rawHalfAccum[i]! / halfBatches;
  }

  const oracleRgba = (rw !== w || rh !== h)
    ? resampleRgbaFloat32(rawOracle, rw, rh, w, h)
    : rawOracle;
  const halfOracleRgba = (rw !== w || rh !== h)
    ? resampleRgbaFloat32(rawHalfOracle, rw, rh, w, h)
    : rawHalfOracle;

  const convergenceHalfSmape = computeRgbaSmape(halfOracleRgba, oracleRgba);
  const alignedCycles = params.cyclesReferenceRgba && params.cyclesWidth && params.cyclesHeight
    && (params.cyclesWidth !== w || params.cyclesHeight !== h)
    ? resampleRgbaFloat32(params.cyclesReferenceRgba, params.cyclesWidth, params.cyclesHeight, w, h)
    : (params.cyclesReferenceRgba ?? null);
  const decomp = decomposeScreenOracleErrorCpu({
    realtimeRgba,
    oracleRgba,
    cyclesRgba: alignedCycles,
    sampleCount: actualSpp,
  });

  return {
    ...decomp,
    samplesPerPixel: actualSpp,
    batches,
    width: w,
    height: h,
    missPolicy: config.transport.missPolicy,
    inputMode: config.inputMode,
    convergenceHalfSmape,
    interBatchDiffSmape,
  };
}
