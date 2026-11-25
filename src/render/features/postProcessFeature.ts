/**
 * §8.2 — Scene-Linear HDR Post-Processing Feature (`P16a`–`P16d`).
 *
 * Strictly executes in Scene-Linear HDR AFTER `P15_TemporalOutput` and BEFORE
 * `P17_Present` (the sole ACES + Gamma output transform), never feeding back
 * into `SourceRadiance` (T14 isolation invariant):
 *
 *  - `P16a_AutoExposure`: real WebGPU Compute 64-bin log2-luminance histogram
 *    (`array<atomic<u32>, 64>` via `atomicAdd`), `[10%, 95%]` percentile trim,
 *    and asymmetric eye adaptation (`exposureState` storage buffer);
 *  - `P16b_MotionBlur`: Jimenez 8×8 `TileMaxVel` → 3×3 `NeighborMaxVel`
 *    dilation → 9-tap McGuire depth-aware bidirectional reconstruction blur;
 *  - `P16c_DepthOfField`: thin-lens physical signed CoC (modulated by 1x
 *    `sceneDepth` & `oit:Transmittance`) + 13-tap Vogel foreground/background
 *    layered bokeh (preventing sharp foreground bleed onto background) +
 *    next-frame importance feedback (`post:ImportanceFeedback`);
 *  - `P16d_PostCompose`: dedicated 4-level Karis anti-firefly 13-tap
 *    downsample + 3×3 Tent upsample Bloom pyramid (strictly decoupled from
 *    `P13_FSSS`) + Auto-Exposure gain compose into `post:PostHDR`.
 *
 * When all four post toggles (`autoExposure`, `bloom`, `depthOfField`,
 * `motionBlur`) are false, `RenderGraph.compile()` prunes all four passes and
 * aliases `post:PostHDR` directly to `FinalHDR` at ZERO GPU cost.
 */
import { Vector2, type RenderTarget } from 'three/webgpu';
import {
  Fn,
  If,
  abs,
  asComputeRenderer,
  atomicAdd,
  atomicStore,
  clamp,
  dot,
  exp,
  float,
  floor,
  instanceIndex,
  length,
  log2,
  makeFullscreenMaterial,
  max,
  min,
  mix,
  mod,
  pow,
  select,
  step,
  storage,
  StorageBufferAttribute,
  texture,
  textureLevel,
  uint,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
  type TslNode,
  type TslStorageAttribute,
  type TslUniform,
} from '../../platform/three/tsl.js';
import { makeRenderTarget } from '../../platform/three/createPlatform.js';
import type { FrameContext, LocalSignal, PassExecutor, RenderPassSpec, SignalFallbackPolicy } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import {
  AUTO_EXPOSURE_BINS,
  AUTO_EXPOSURE_LOG2_RANGE,
  AUTO_EXPOSURE_MIN_LOG2,
} from '../post/postMath.js';
import { OIT_TRANSMITTANCE_SIGNAL } from './avboitTransparencyFeature.js';
import { makePassSpec, type RenderFeature } from './types.js';

export const POST_AUTO_EXPOSURE_SIGNAL: LocalSignal = 'post:AutoExposure';
export const POST_MOTION_BLUR_SIGNAL: LocalSignal = 'post:MotionBlurHDR';
export const POST_DOF_SIGNAL: LocalSignal = 'post:DofHDR';
export const POST_HDR_SIGNAL: LocalSignal = 'post:PostHDR';
export const POST_IMPORTANCE_SIGNAL: LocalSignal = 'post:ImportanceFeedback';

export const POST_LOCAL_SIGNALS: readonly LocalSignal[] = [
  POST_AUTO_EXPOSURE_SIGNAL,
  POST_MOTION_BLUR_SIGNAL,
  POST_DOF_SIGNAL,
  POST_HDR_SIGNAL,
  POST_IMPORTANCE_SIGNAL,
];

export const POST_SIGNAL_FALLBACKS: Readonly<Record<string, SignalFallbackPolicy>> = {
  [POST_AUTO_EXPOSURE_SIGNAL]: 'white',
  [POST_MOTION_BLUR_SIGNAL]: { passthrough: 'FinalHDR' },
  [POST_DOF_SIGNAL]: { passthrough: POST_MOTION_BLUR_SIGNAL },
  [POST_HDR_SIGNAL]: { passthrough: 'FinalHDR' },
  [POST_IMPORTANCE_SIGNAL]: 'white',
};

const ANY_POST_CONDITION: RenderPassSpec['condition'] = {
  kind: 'anyOf',
  conditions: [
    { kind: 'flag', path: 'post.autoExposure', equals: true },
    { kind: 'flag', path: 'post.bloom', equals: true },
    { kind: 'flag', path: 'post.depthOfField', equals: true },
    { kind: 'flag', path: 'post.motionBlur', equals: true },
  ],
};

export function buildPostProcessPassSpecs(includeOit = true): readonly RenderPassSpec[] {
  return [
    makePassSpec(
      'P16a_AutoExposure',
      'P16a AutoExposure · Compute 64-bin log2 luminance histogram + trimmed percentile eye adaptation',
      'post',
      'M3',
      ['FinalHDR'],
      [POST_AUTO_EXPOSURE_SIGNAL],
      'post',
      {
        usage: 'storage',
        extent: 'render',
        colorDomain: 'scene_linear',
        condition: { kind: 'flag', path: 'post.autoExposure', equals: true },
      },
    ),
    makePassSpec(
      'P16b_MotionBlur',
      'P16b MotionBlur · Jimenez TileMaxVel → NeighborMaxVel → depth-aware bidirectional blur',
      'post',
      'M3',
      ['FinalHDR', 'VelocityBuffer', 'GBufferDepth'],
      [POST_MOTION_BLUR_SIGNAL],
      'post',
      {
        colorDomain: 'scene_linear',
        condition: { kind: 'flag', path: 'post.motionBlur', equals: true },
      },
    ),
    makePassSpec(
      'P16c_DepthOfField',
      'P16c DepthOfField · thin-lens physical CoC foreground/background layered bokeh (with AVBOIT optical depth)',
      'post',
      'M3',
      [POST_MOTION_BLUR_SIGNAL, 'GBufferDepth'],
      [POST_DOF_SIGNAL],
      'post',
      {
        colorDomain: 'scene_linear',
        optionalReads: includeOit ? [OIT_TRANSMITTANCE_SIGNAL] : [],
        condition: { kind: 'flag', path: 'post.depthOfField', equals: true },
      },
    ),
    makePassSpec(
      'P16d_PostCompose',
      'P16d PostCompose · Karis 13-tap Bloom pyramid + AutoExposure linear HDR compose + importance feedback',
      'post',
      'M3',
      [POST_DOF_SIGNAL],
      [POST_HDR_SIGNAL, POST_IMPORTANCE_SIGNAL],
      'post',
      {
        colorDomain: 'scene_linear',
        optionalReads: includeOit
          ? [POST_AUTO_EXPOSURE_SIGNAL, 'GBufferDepth', 'VelocityBuffer', OIT_TRANSMITTANCE_SIGNAL]
          : [POST_AUTO_EXPOSURE_SIGNAL, 'GBufferDepth', 'VelocityBuffer'],
        condition: ANY_POST_CONDITION,
      },
    ),
  ];
}

export const POST_PROCESS_PASS_SPECS: readonly RenderPassSpec[] = buildPostProcessPassSpecs(true);

export interface AutoExposureGpuStats {
  readonly enabled: boolean;
  readonly bins: readonly number[];
  readonly totalSamples: number;
  readonly activePixels: number;
  readonly nonZeroBins: number;
  readonly adaptedExposure: number;
  readonly targetExposure: number;
  readonly avgLuminance: number;
}

export interface PostProcessUniforms {
  readonly autoExposureOn: TslUniform<number>;
  readonly bloomOn: TslUniform<number>;
  readonly bloomThreshold: TslUniform<number>;
  readonly bloomKnee: TslUniform<number>;
  readonly bloomIntensity: TslUniform<number>;
  readonly dofOn: TslUniform<number>;
  readonly dofFocusDistance: TslUniform<number>;
  readonly dofAperture: TslUniform<number>;
  readonly dofMaxCocPx: TslUniform<number>;
  readonly motionBlurOn: TslUniform<number>;
  readonly motionBlurScale: TslUniform<number>;
  readonly motionBlurMaxPx: TslUniform<number>;
  readonly keyValue: TslUniform<number>;
  readonly adaptDt: TslUniform<number>;
}

export interface PostProcessFeature extends RenderFeature {
  readonly uniforms: PostProcessUniforms;
  /** §8.2 Live GPU adapted exposure multiplier (`1.0` when `autoExposure` off) for skybox parity in `P17_Present`. */
  readonly adaptedExposureGain: TslNode;
  readAutoExposureStats(): Promise<AutoExposureGpuStats>;
}

// 13-tap Golden-Angle Vogel disk offsets inside unit disk for smooth layered bokeh.
const VOGEL_DISK_13: readonly (readonly [number, number])[] = (() => {
  const golden = 2.399963229728653;
  const pts: Array<readonly [number, number]> = [[0, 0]];
  for (let i = 1; i <= 12; i += 1) {
    const r = Math.sqrt((i - 0.5) / 12);
    const a = i * golden;
    pts.push([Math.cos(a) * r, Math.sin(a) * r]);
  }
  return pts;
})();

const HIST_GRID_W = 128;
const HIST_GRID_H = 72;
const HIST_SAMPLE_COUNT = HIST_GRID_W * HIST_GRID_H;

export function createPostProcessFeature(
  session: RenderSession,
  includeOit = true,
): PostProcessFeature {
  const uniforms: PostProcessUniforms = {
    autoExposureOn: uniform(0),
    bloomOn: uniform(0),
    bloomThreshold: uniform(0.85),
    bloomKnee: uniform(0.45),
    bloomIntensity: uniform(0.32),
    dofOn: uniform(0),
    dofFocusDistance: uniform(3.5),
    dofAperture: uniform(2.0),
    dofMaxCocPx: uniform(16),
    motionBlurOn: uniform(0),
    motionBlurScale: uniform(1.0),
    motionBlurMaxPx: uniform(24),
    keyValue: uniform(0.24),
    adaptDt: uniform(1 / 30),
  };

  session.registerUniforms({
    postAutoExposureOn: uniforms.autoExposureOn,
    postBloomOn: uniforms.bloomOn,
    postBloomThreshold: uniforms.bloomThreshold,
    postBloomKnee: uniforms.bloomKnee,
    postBloomIntensity: uniforms.bloomIntensity,
    postDofOn: uniforms.dofOn,
    postDofFocusDistance: uniforms.dofFocusDistance,
    postDofAperture: uniforms.dofAperture,
    postDofMaxCocPx: uniforms.dofMaxCocPx,
    postMotionBlurOn: uniforms.motionBlurOn,
    postMotionBlurScale: uniforms.motionBlurScale,
    postMotionBlurMaxPx: uniforms.motionBlurMaxPx,
  });

  // Ensure display-tier post targets & quarter-res importance feedback exist in pool.
  session.ensureLocalSignalTarget(POST_MOTION_BLUR_SIGNAL, 'display', { hdr: true });
  session.ensureLocalSignalTarget(POST_DOF_SIGNAL, 'display', { hdr: true });
  session.ensureLocalSignalTarget(POST_HDR_SIGNAL, 'display', { hdr: true });
  session.ensureLocalSignalTarget(POST_IMPORTANCE_SIGNAL, 'quarter', { hdr: true });

  // --- P16a Auto Exposure GPU Compute Storage Buffers -----------------------
  const histogramAttr = new StorageBufferAttribute(AUTO_EXPOSURE_BINS, 1, Uint32Array) as TslStorageAttribute;
  // vec4(adaptedExposure, targetExposure, avgLuminance, activePixels)
  const exposureStateInit = new Float32Array([1.0, 1.0, 0.24, 0.0]);
  const exposureStateAttr = new StorageBufferAttribute(exposureStateInit, 4) as TslStorageAttribute;

  const histogramAtomic = storage(histogramAttr, 'uint', AUTO_EXPOSURE_BINS).toAtomic();
  const histogramRead = storage(histogramAttr, 'uint', AUTO_EXPOSURE_BINS).toReadOnly();
  const exposureStateWrite = storage(exposureStateAttr, 'vec4', 1);
  const exposureStateRead = storage(exposureStateAttr, 'vec4', 1).toReadOnly();

  const clearHistogramKernel = Fn(() => {
    If(instanceIndex.lessThan(uint(AUTO_EXPOSURE_BINS)), () => {
      atomicStore(histogramAtomic.element(instanceIndex), uint(0));
    });
    return float(0);
  })().compute(AUTO_EXPOSURE_BINS, [64]);

  const buildHistogramKernel = Fn(() => {
    If(instanceIndex.lessThan(uint(HIST_SAMPLE_COUNT)), () => {
      const idx = float(instanceIndex);
      const gx = mod(idx, float(HIST_GRID_W));
      const gy = floor(idx.div(float(HIST_GRID_W)));
      const sampleUV = vec2(gx.add(0.5).div(HIST_GRID_W), gy.add(0.5).div(HIST_GRID_H));
      // §8.2 Exposure Rescaling Contract: undo manual `f.exposure (= 2^EV)` before
      // metering the histogram so Auto Exposure adapts strictly to true scene
      // radiance while `exposureEV` acts as an additive EV bias (never cancelled out).
      const exposedCol = session.sampleSignalLevel('FinalHDR', sampleUV, 0).rgb;
      const col = exposedCol.div(max(session.frameUniforms.exposure, float(1e-4)));
      const luma = max(dot(col, vec3(0.2126, 0.7152, 0.0722)), float(0));
      const logL = log2(max(luma, float(1e-4)));
      const norm = clamp(
        logL.sub(AUTO_EXPOSURE_MIN_LOG2).div(AUTO_EXPOSURE_LOG2_RANGE),
        float(0),
        float(1),
      );
      const nonZeroBin = uint(clamp(floor(norm.mul(AUTO_EXPOSURE_BINS - 2).add(1)), 1, AUTO_EXPOSURE_BINS - 1));
      const bin = select(luma.lessThan(1e-4), uint(0), nonZeroBin);
      atomicAdd(histogramAtomic.element(bin), uint(1));
    });
    return float(0);
  })().compute(HIST_SAMPLE_COUNT, [64]);

  const adaptExposureKernel = Fn(() => {
    If(instanceIndex.equal(uint(0)), () => {
      const activeTotal = float(0).toVar('aeActive');
      for (let i = 1; i < AUTO_EXPOSURE_BINS; i += 1) {
        activeTotal.addAssign(float(histogramRead.element(uint(i))));
      }
      const lowCut = activeTotal.mul(0.10);
      const highCut = activeTotal.mul(0.95);
      const running = float(0).toVar('aeRun');
      const logSum = float(0).toVar('aeLogSum');
      const wSum = float(0).toVar('aeWSum');

      for (let i = 1; i < AUTO_EXPOSURE_BINS; i += 1) {
        const c = float(histogramRead.element(uint(i))).toVar();
        const binStart = running.toVar();
        const binEnd = binStart.add(c).toVar();
        const lo = max(binStart, lowCut);
        const hi = min(binEnd, highCut);
        const keep = max(hi.sub(lo), float(0));
        const binNorm = Math.min(1, (i - 0.5) / (AUTO_EXPOSURE_BINS - 2));
        const binLog2 = AUTO_EXPOSURE_MIN_LOG2 + binNorm * AUTO_EXPOSURE_LOG2_RANGE;
        logSum.addAssign(keep.mul(binLog2));
        wSum.addAssign(keep);
        running.assign(binEnd);
      }

      const hasPixels = step(float(1), activeTotal);
      const avgLog2 = select(wSum.greaterThan(0.5), logSum.div(max(wSum, float(1))), float(-2.0));
      const avgLuma = select(hasPixels.greaterThan(0.5), pow(float(2), avgLog2), uniforms.keyValue);
      const targetExp = clamp(uniforms.keyValue.div(max(avgLuma, float(0.005))), float(0.15), float(6.0));
      const prevState = exposureStateWrite.element(uint(0));
      const prevExp = select(prevState.x.greaterThan(0.01), prevState.x, float(1.0));
      const rate = select(targetExp.lessThan(prevExp), float(3.0), float(1.2));
      const adaptFactor = float(1).sub(exp(uniforms.adaptDt.mul(rate).negate()));
      const nextExp = mix(prevExp, targetExp, adaptFactor);
      exposureStateWrite.element(uint(0)).assign(vec4(nextExp, targetExp, avgLuma, activeTotal));
    });
    return float(0);
  })().compute(1, [1]);

  let lastAutoExposureActive = false;
  let hasDispatchedAutoExposure = false;

  // --- Dedicated Bloom 4-level HDR Pyramid (decoupled from P13_FSSS) --------
  const [dispW, dispH] = session.resolutionTiers.displaySize;
  const makeBloomLevel = (w: number, h: number, divisor: number): RenderTarget =>
    makeRenderTarget(Math.max(2, Math.ceil(w / divisor)), Math.max(2, Math.ceil(h / divisor)), { hdr: true });

  const bloomDown: [RenderTarget, RenderTarget, RenderTarget, RenderTarget] = [
    makeBloomLevel(dispW, dispH, 2),
    makeBloomLevel(dispW, dispH, 4),
    makeBloomLevel(dispW, dispH, 8),
    makeBloomLevel(dispW, dispH, 16),
  ];
  const bloomUp: [RenderTarget, RenderTarget, RenderTarget] = [
    makeBloomLevel(dispW, dispH, 8),
    makeBloomLevel(dispW, dispH, 4),
    makeBloomLevel(dispW, dispH, 2),
  ];
  // Dynamic inverse-resolution uniforms for every Bloom mip so window/display
  // resize keeps every 13-tap downsample and 3×3 Tent upsample step exact.
  const bloomDownInvU: [TslUniform<Vector2>, TslUniform<Vector2>, TslUniform<Vector2>, TslUniform<Vector2>] = [
    uniform(new Vector2(1 / Math.max(2, bloomDown[0].width), 1 / Math.max(2, bloomDown[0].height))),
    uniform(new Vector2(1 / Math.max(2, bloomDown[1].width), 1 / Math.max(2, bloomDown[1].height))),
    uniform(new Vector2(1 / Math.max(2, bloomDown[2].width), 1 / Math.max(2, bloomDown[2].height))),
    uniform(new Vector2(1 / Math.max(2, bloomDown[3].width), 1 / Math.max(2, bloomDown[3].height))),
  ];
  const bloomUpInvU: [TslUniform<Vector2>, TslUniform<Vector2>, TslUniform<Vector2>] = [
    uniform(new Vector2(1 / Math.max(2, bloomUp[0].width), 1 / Math.max(2, bloomUp[0].height))),
    uniform(new Vector2(1 / Math.max(2, bloomUp[1].width), 1 / Math.max(2, bloomUp[1].height))),
    uniform(new Vector2(1 / Math.max(2, bloomUp[2].width), 1 / Math.max(2, bloomUp[2].height))),
  ];

  // --- Motion Blur Tile Max / Neighbor Max RTs (1/8 display grid) -----------
  const tileMaxRT = makeRenderTarget(Math.max(2, Math.ceil(dispW / 8)), Math.max(2, Math.ceil(dispH / 8)), { hdr: true });
  const neighborMaxRT = makeRenderTarget(Math.max(2, Math.ceil(dispW / 8)), Math.max(2, Math.ceil(dispH / 8)), { hdr: true });
  const tileResU = uniform(new Vector2(tileMaxRT.width, tileMaxRT.height));

  session.onResize(() => {
    const [dw, dh] = session.resolutionTiers.displaySize;
    const divs = [2, 4, 8, 16] as const;
    for (let i = 0; i < 4; i += 1) {
      const bw = Math.max(2, Math.ceil(dw / divs[i]!));
      const bh = Math.max(2, Math.ceil(dh / divs[i]!));
      bloomDown[i]!.setSize(bw, bh);
      bloomDownInvU[i]!.value.set(1 / bw, 1 / bh);
    }
    const upDivs = [8, 4, 2] as const;
    for (let i = 0; i < 3; i += 1) {
      const uw = Math.max(2, Math.ceil(dw / upDivs[i]!));
      const uh = Math.max(2, Math.ceil(dh / upDivs[i]!));
      bloomUp[i]!.setSize(uw, uh);
      bloomUpInvU[i]!.value.set(1 / uw, 1 / uh);
    }
    const tw = Math.max(2, Math.ceil(dw / 8));
    const th = Math.max(2, Math.ceil(dh / 8));
    tileMaxRT.setSize(tw, th);
    neighborMaxRT.setSize(tw, th);
    tileResU.value.set(tw, th);
  });

  const adaptedExposureGain = mix(
    float(1.0),
    clamp(exposureStateRead.element(uint(0)).x, float(0.15), float(6.0)),
    uniforms.autoExposureOn,
  );

  return {
    id: 'post_process',
    passes: buildPostProcessPassSpecs(includeOit),
    uniforms,
    adaptedExposureGain,
    update(ctx: FrameContext<RenderSession>): void {
      const p = ctx.config.post;
      uniforms.autoExposureOn.value = p.autoExposure ? 1 : 0;
      uniforms.bloomOn.value = p.bloom ? 1 : 0;
      uniforms.dofOn.value = p.depthOfField ? 1 : 0;
      uniforms.motionBlurOn.value = p.motionBlur ? 1 : 0;
      // Faster deterministic adaptation step during capture or normal 60Hz ticks
      uniforms.adaptDt.value = session.deterministicCapture ? 0.5 : (1 / 60);
      lastAutoExposureActive = p.autoExposure;
    },
    async readAutoExposureStats(): Promise<AutoExposureGpuStats> {
      if (!hasDispatchedAutoExposure) {
        return {
          enabled: lastAutoExposureActive,
          bins: new Array<number>(AUTO_EXPOSURE_BINS).fill(0),
          totalSamples: 0,
          activePixels: 0,
          nonZeroBins: 0,
          adaptedExposure: 1.0,
          targetExposure: 1.0,
          avgLuminance: 0.24,
        };
      }
      const renderer = asComputeRenderer(session.platform.renderer);
      const rawBins = new Uint32Array(await renderer.getArrayBufferAsync(histogramAttr));
      const rawState = new Float32Array(await renderer.getArrayBufferAsync(exposureStateAttr));
      const bins: number[] = [];
      let totalSamples = 0;
      let nonZeroBins = 0;
      for (let i = 0; i < AUTO_EXPOSURE_BINS; i += 1) {
        const v = rawBins[i] ?? 0;
        bins.push(v);
        totalSamples += v;
        if (v > 0) nonZeroBins += 1;
      }
      return {
        enabled: lastAutoExposureActive,
        bins,
        totalSamples,
        activePixels: rawState[3] ?? 0,
        nonZeroBins,
        adaptedExposure: rawState[0] ?? 1.0,
        targetExposure: rawState[1] ?? 1.0,
        avgLuminance: rawState[2] ?? 0.24,
      };
    },
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();
      const f = session.frameUniforms;
      const luma = (c: TslNode): TslNode => max(dot(c, vec3(0.2126, 0.7152, 0.0722)), float(0));

      // --- P16a_AutoExposure Executor ---------------------------------------
      executors.set('P16a_AutoExposure', () => {
        const computeRenderer = asComputeRenderer(session.platform.renderer);
        computeRenderer.compute(clearHistogramKernel);
        computeRenderer.compute(buildHistogramKernel);
        computeRenderer.compute(adaptExposureKernel);
        hasDispatchedAutoExposure = true;
      });

      // --- P16b_MotionBlur Materials & Executor -----------------------------
      const tileMaxMat = makeFullscreenMaterial(() => Fn(() => {
        // `tileMaxRT` lives on the `displaySize / 8` grid: step by `1 / displayResolution`
        // across `{-3, -1, +1, +3}` display pixels to span the exact 8×8 display tile
        // even under dynamic resolution scaling (`renderScale < 1`).
        const invDisp = vec2(1, 1).div(max(f.displayResolution, vec2(1, 1)));
        const bestVel = vec2(0, 0).toVar('mbTileVel');
        const bestLen = float(0).toVar('mbTileLen');
        for (const oy of [-3, -1, 1, 3] as const) {
          for (const ox of [-3, -1, 1, 3] as const) {
            const tapUV = clamp(uv().add(vec2(ox, oy).mul(invDisp)), vec2(0.001), vec2(0.999));
            const v = session.sampleSignalLevel('VelocityBuffer', tapUV, 0).rg;
            const lenSq = dot(v, v);
            If(lenSq.greaterThan(bestLen), () => {
              bestLen.assign(lenSq);
              bestVel.assign(v);
            });
          }
        }
        const speedPx = length(bestVel.mul(f.displayResolution));
        return vec4(bestVel.x, bestVel.y, speedPx, 1);
      })());

      const neighborMaxMat = makeFullscreenMaterial(() => Fn(() => {
        const invTile = vec2(1, 1).div(max(tileResU, vec2(1, 1)));
        const bestVel = vec2(0, 0).toVar('mbNeighVel');
        const bestLen = float(0).toVar('mbNeighLen');
        for (let oy = -1; oy <= 1; oy += 1) {
          for (let ox = -1; ox <= 1; ox += 1) {
            const tapUV = clamp(uv().add(vec2(ox, oy).mul(invTile)), vec2(0.001), vec2(0.999));
            const s = textureLevel(tileMaxRT.textures[0]!, tapUV, 0);
            const lenSq = dot(s.rg, s.rg);
            If(lenSq.greaterThan(bestLen), () => {
              bestLen.assign(lenSq);
              bestVel.assign(s.rg);
            });
          }
        }
        const speedPx = length(bestVel.mul(f.displayResolution));
        return vec4(bestVel.x, bestVel.y, speedPx, 1);
      })());

      const motionBlurReconstructMat = makeFullscreenMaterial(() => Fn(() => {
        const centerCol = session.sampleSignalLevel('FinalHDR', uv(), 0).rgb;
        const centerVel = session.sampleSignalLevel('VelocityBuffer', uv(), 0).rg;
        const centerZ = max(session.viewPositionAt(uv()).z, float(0.05));
        const neighVel = textureLevel(neighborMaxRT.textures[0]!, uv(), 0).rg;
        const scaledVel = neighVel.mul(uniforms.motionBlurScale);
        const speedPx = length(scaledVel.mul(f.displayResolution));
        const clampedSpeed = min(speedPx, uniforms.motionBlurMaxPx);
        const dirScale = clampedSpeed.div(max(speedPx, float(1e-4)));
        const blurVec = scaledVel.mul(dirScale);

        const sumCol = centerCol.mul(1.0).toVar('mbSumCol');
        const sumW = float(1.0).toVar('mbSumW');
        const centerSpeedPx = length(centerVel.mul(f.displayResolution));

        If(clampedSpeed.greaterThan(0.5), () => {
          const steps = [-1.0, -0.75, -0.5, -0.25, 0.25, 0.5, 0.75, 1.0] as const;
          for (const t of steps) {
            const tapUV = clamp(uv().add(blurVec.mul(t * 0.5)), vec2(0.001), vec2(0.999));
            const tapCol = session.sampleSignalLevel('FinalHDR', tapUV, 0).rgb;
            const tapZ = max(session.viewPositionAt(tapUV).z, float(0.05));
            const tapVel = session.sampleSignalLevel('VelocityBuffer', tapUV, 0).rg;
            const tapSpeedPx = length(tapVel.mul(f.displayResolution));
            const distPx = abs(float(t * 0.5)).mul(clampedSpeed);

            // McGuire soft depth comparison (foreground bleeds onto background, not vice versa)
            const fgDepth = clamp(float(1).sub(tapZ.sub(centerZ).div(0.08)), 0, 1);
            const bgDepth = clamp(float(1).sub(centerZ.sub(tapZ).div(0.08)), 0, 1);
            const tapCov = clamp(float(1).sub(distPx.div(max(tapSpeedPx, float(0.5)))), 0, 1);
            const centerCov = clamp(float(1).sub(distPx.div(max(centerSpeedPx, float(0.5)))), 0, 1);
            const w = fgDepth.mul(tapCov).add(bgDepth.mul(centerCov)).add(float(0.15).mul(tapCov).mul(centerCov));
            sumCol.addAssign(tapCol.mul(w));
            sumW.addAssign(w);
          }
        });

        const outRgb = sumCol.div(max(sumW, float(1e-4)));
        return max(vec4(outRgb, clamp(clampedSpeed.div(max(uniforms.motionBlurMaxPx, float(1))), 0, 1)), vec4(0));
      })());

      executors.set('P16b_MotionBlur', () => {
        const renderer = session.platform.renderer;
        const quad = session.platform.quad;

        quad.material = tileMaxMat;
        renderer.setRenderTarget(tileMaxRT);
        quad.render(renderer);

        quad.material = neighborMaxMat;
        renderer.setRenderTarget(neighborMaxRT);
        quad.render(renderer);

        session.clearSignalOverride(POST_MOTION_BLUR_SIGNAL);
        const outTarget = session.pool.current(POST_MOTION_BLUR_SIGNAL);
        quad.material = motionBlurReconstructMat;
        renderer.setRenderTarget(outTarget);
        quad.render(renderer);
        renderer.setRenderTarget(null);
        session.pool.swap(POST_MOTION_BLUR_SIGNAL);
      });

      // --- P16c_DepthOfField Materials & Executor ---------------------------
      const computeSignedCocPx = (coord: TslNode): { readonly coc: TslNode; readonly z: TslNode } => {
        const vp = session.viewPositionAt(coord);
        // §8.2: Sky / infinity pixels (`geom < 0.5`) evaluate far-infinity physical
        // defocus (`z = 1000 m`) instead of snapping CoC to 0, while AVBOIT
        // transparent layers contribute real optical depth `tau = -ln(T)` & layer depth.
        const opaqueZ = select(vp.geom.greaterThan(0.5), max(vp.z, float(0.05)), float(1000));
        let effZ: TslNode = opaqueZ;
        if (includeOit) {
          const oitSample = session.sampleSignalLevel(OIT_TRANSMITTANCE_SIGNAL, coord, 0);
          const meanTrans = clamp(dot(oitSample.rgb, vec3(0.3333)), float(1e-4), float(1));
          // Optical depth tau = -ln(T) = -log2(T) * ln(2); thicker glass/smoke
          // pulls effective focus depth toward the transparent layer depth `oitSample.a`.
          const opticalDepth = log2(meanTrans).negate().mul(0.693147);
          const oitWeight = clamp(float(1).sub(exp(opticalDepth.negate())), 0, 1)
            .mul(step(float(0.05), oitSample.a));
          effZ = mix(opaqueZ, max(oitSample.a, float(0.05)), oitWeight);
        }
        const s1 = max(uniforms.dofFocusDistance, float(0.25));
        const focal = float(0.050); // 50mm full-frame lens
        const sensorH = float(0.024);
        const cocMeters = focal.mul(focal)
          .div(max(uniforms.dofAperture.mul(max(s1.sub(focal), float(0.05))), float(0.01)))
          .mul(effZ.sub(s1).div(effZ));
        const rawCocPx = cocMeters.div(sensorH).mul(f.displayResolution.y);
        const clamped = clamp(rawCocPx, uniforms.dofMaxCocPx.negate(), uniforms.dofMaxCocPx);
        return { coc: clamped, z: effZ };
      };

      const dofMaterial = makeFullscreenMaterial(() => Fn(() => {
        const centerColor = session.sampleSignalLevel(POST_MOTION_BLUR_SIGNAL, uv(), 0).rgb;
        const centerInfo = computeSignedCocPx(uv());
        const centerCoc = centerInfo.coc;
        const centerAbsCoc = abs(centerCoc);
        const centerZ = centerInfo.z;
        const invDisp = vec2(1, 1).div(max(f.displayResolution, vec2(1, 1)));

        const bgSum = centerColor.mul(1.0).toVar('dofBgSum');
        const bgW = float(1.0).toVar('dofBgW');
        const fgSum = vec3(0, 0, 0).toVar('dofFgSum');
        const fgW = float(0).toVar('dofFgW');
        const fgAlphaAccum = float(0).toVar('dofFgAlpha');

        const searchRadius = max(centerAbsCoc, uniforms.dofMaxCocPx.mul(0.55));
        for (let i = 1; i < VOGEL_DISK_13.length; i += 1) {
          const [ox, oy] = VOGEL_DISK_13[i]!;
          const tapUV = clamp(
            uv().add(vec2(ox, oy).mul(searchRadius).mul(invDisp)),
            vec2(0.001),
            vec2(0.999),
          );
          const tapColor = session.sampleSignalLevel(POST_MOTION_BLUR_SIGNAL, tapUV, 0).rgb;
          const tapInfo = computeSignedCocPx(tapUV);
          const tapCoc = tapInfo.coc;
          const tapAbsCoc = abs(tapCoc);
          const tapDistPx = length(vec2(ox, oy)).mul(searchRadius);

          // Background layer: strictly reject sharp foreground occluders (`tapZ < centerZ - 0.05`)
          // so sharp foreground objects NEVER bleed halos into blurred backgrounds.
          const isBgTap = step(centerZ.sub(0.05), tapInfo.z);
          const bgReach = clamp(float(1).sub(tapDistPx.div(max(min(centerAbsCoc, tapAbsCoc), float(0.5)))), 0, 1);
          const wBg = isBgTap.mul(bgReach).mul(step(float(0.4), centerAbsCoc));
          bgSum.addAssign(tapColor.mul(wBg));
          bgW.addAssign(wBg);

          // Foreground layer: near out-of-focus surfaces (`tapCoc < -0.5`) can
          // softly spill over farther sharp/blurred surfaces.
          const isNearFg = step(float(0.5), tapCoc.negate()).mul(step(tapInfo.z, centerZ.add(0.05)));
          const fgReach = clamp(float(1).sub(tapDistPx.div(max(tapAbsCoc, float(0.5)))), 0, 1);
          const wFg = isNearFg.mul(fgReach);
          fgSum.addAssign(tapColor.mul(wFg));
          fgW.addAssign(wFg);
          fgAlphaAccum.addAssign(wFg.mul(0.22));
        }

        const bgCol = bgSum.div(max(bgW, float(1e-4)));
        const fgCol = select(fgW.greaterThan(0.001), fgSum.div(max(fgW, float(1e-4))), bgCol);
        const fgBlend = clamp(fgAlphaAccum, 0, 0.92);
        const outRgb = mix(bgCol, fgCol, fgBlend);
        const normCoc = clamp(centerAbsCoc.div(max(uniforms.dofMaxCocPx, float(1))), 0, 1);
        return max(vec4(outRgb, normCoc), vec4(0));
      })());

      const importanceFeedbackMat = makeFullscreenMaterial(() => Fn(() => {
        const cocNorm = clamp(abs(computeSignedCocPx(uv()).coc).div(max(uniforms.dofMaxCocPx, float(1))), 0, 1)
          .mul(uniforms.dofOn);
        const vel = session.sampleSignalLevel('VelocityBuffer', uv(), 0).rg;
        const speedNorm = clamp(length(vel.mul(f.displayResolution)).div(max(uniforms.motionBlurMaxPx, float(1))), 0, 1)
          .mul(uniforms.motionBlurOn);
        const blurLevel = max(cocNorm, speedNorm);
        // Priority in [0.35, 1.0]: sharp regions keep 1.0 full secondary sampling priority.
        const importance = clamp(float(1).sub(blurLevel.mul(0.65)), 0.35, 1.0);
        return vec4(importance, cocNorm, speedNorm, 1);
      })());

      executors.set('P16c_DepthOfField', () => {
        const renderer = session.platform.renderer;
        const quad = session.platform.quad;

        session.clearSignalOverride(POST_DOF_SIGNAL);
        const dofTarget = session.pool.current(POST_DOF_SIGNAL);
        quad.material = dofMaterial;
        renderer.setRenderTarget(dofTarget);
        quad.render(renderer);
        renderer.setRenderTarget(null);
        session.pool.swap(POST_DOF_SIGNAL);
      });

      // --- P16d_PostCompose: Karis 13-tap Bloom + AutoExposure Compose ------
      const karisPrefilterTap = (rgb: TslNode): { readonly color: TslNode; readonly weight: TslNode } => {
        const br = max(rgb.r, max(rgb.g, rgb.b));
        const soft = clamp(br.sub(uniforms.bloomThreshold).add(uniforms.bloomKnee), float(0), uniforms.bloomKnee.mul(2));
        const softContrib = soft.mul(soft).div(max(uniforms.bloomKnee.mul(4), float(1e-4)));
        const contrib = max(softContrib, br.sub(uniforms.bloomThreshold)).div(max(br, float(1e-4)));
        const filtered = max(rgb.mul(contrib), vec3(0));
        const karisW = float(1).div(float(1).add(luma(filtered)));
        return { color: filtered.mul(karisW), weight: karisW };
      };

      const bloomPrefilterMat = makeFullscreenMaterial(() => Fn(() => {
        const inv = vec2(1, 1).div(max(f.displayResolution, vec2(1, 1)));
        const offsets = [
          [-1, -1], [1, -1], [-1, 1], [1, 1], [0, 0],
        ] as const;
        let colSum = vec3(0, 0, 0);
        let wSum = float(0);
        for (const [ox, oy] of offsets) {
          const tapUV = clamp(uv().add(vec2(ox, oy).mul(inv)), vec2(0.001), vec2(0.999));
          // Apply adaptedExposureGain BEFORE Bloom threshold so dark scenes brightened
          // by Auto Exposure still bloom properly and bright scenes darkened by AE
          // never trigger false full-screen bloom.
          const s = session.sampleSignalLevel(POST_DOF_SIGNAL, tapUV, 0).rgb.mul(adaptedExposureGain);
          const k = karisPrefilterTap(s);
          colSum = colSum.add(k.color);
          wSum = wSum.add(k.weight);
        }
        return max(vec4(colSum.div(max(wSum, float(1e-4))), 1), vec4(0));
      })());

      // Jimenez 2014 13-tap dual-box downsample (dynamic resize-safe invSize uniform).
      const buildDownsample13TapMat = (srcRT: RenderTarget, invU: TslUniform<Vector2>) => makeFullscreenMaterial(() => Fn(() => {
        const srcTex = srcRT.textures[0]!;
        const fetch = (ox: number, oy: number) =>
          textureLevel(srcTex, clamp(uv().add(vec2(ox, oy).mul(invU)), vec2(0.001), vec2(0.999)), 0).rgb;

        const a = fetch(-2, 2); const b = fetch(0, 2); const c = fetch(2, 2);
        const d = fetch(-1, 1); const e = fetch(1, 1);
        const f0 = fetch(-2, 0); const g = fetch(0, 0); const h = fetch(2, 0);
        const i = fetch(-1, -1); const j = fetch(1, -1);
        const k = fetch(-2, -2); const l = fetch(0, -2); const m = fetch(2, -2);

        const c0 = d.add(e).add(i).add(j).mul(0.5 * 0.25);
        const c1 = a.add(b).add(f0).add(g).mul(0.125 * 0.25);
        const c2 = b.add(c).add(g).add(h).mul(0.125 * 0.25);
        const c3 = f0.add(g).add(k).add(l).mul(0.125 * 0.25);
        const c4 = g.add(h).add(l).add(m).mul(0.125 * 0.25);
        return max(vec4(c0.add(c1).add(c2).add(c3).add(c4), 1), vec4(0));
      })());

      // 3×3 Tent upsample filter combining coarser mip with current-level downsample.
      const buildTentUpsampleMat = (
        coarseRT: RenderTarget,
        fineRT: RenderTarget,
        coarseInvU: TslUniform<Vector2>,
      ) =>
        makeFullscreenMaterial(() => Fn(() => {
          const coarseTex = coarseRT.textures[0]!;
          const fineTex = fineRT.textures[0]!;
          const tap = (ox: number, oy: number, w: number) =>
            textureLevel(coarseTex, clamp(uv().add(vec2(ox, oy).mul(coarseInvU)), vec2(0.001), vec2(0.999)), 0).rgb.mul(w);
          const tent = tap(-1, 1, 1).add(tap(0, 1, 2)).add(tap(1, 1, 1))
            .add(tap(-1, 0, 2)).add(tap(0, 0, 4)).add(tap(1, 0, 2))
            .add(tap(-1, -1, 1)).add(tap(0, -1, 2)).add(tap(1, -1, 1))
            .mul(1 / 16);
          const fine = textureLevel(fineTex, uv(), 0).rgb;
          return max(vec4(fine.add(tent.mul(0.85)), 1), vec4(0));
        })());

      const bloomDown1Mat = buildDownsample13TapMat(bloomDown[0], bloomDownInvU[0]);
      const bloomDown2Mat = buildDownsample13TapMat(bloomDown[1], bloomDownInvU[1]);
      const bloomDown3Mat = buildDownsample13TapMat(bloomDown[2], bloomDownInvU[2]);
      const bloomUp0Mat = buildTentUpsampleMat(bloomDown[3], bloomDown[2], bloomDownInvU[3]);
      const bloomUp1Mat = buildTentUpsampleMat(bloomUp[0], bloomDown[1], bloomUpInvU[0]);
      const bloomUp2Mat = buildTentUpsampleMat(bloomUp[1], bloomDown[0], bloomUpInvU[1]);

      const postComposeMat = makeFullscreenMaterial(() => Fn(() => {
        const baseHdr = max(session.sampleSignalLevel(POST_DOF_SIGNAL, uv(), 0).rgb, vec3(0));
        const baseExposed = baseHdr.mul(adaptedExposureGain);
        const bloomSample = textureLevel(bloomUp[2].textures[0]!, uv(), 0).rgb;
        // `bloomSample` is already in adapted-exposure HDR space from `bloomPrefilterMat`.
        const withBloom = baseExposed.add(bloomSample.mul(uniforms.bloomIntensity).mul(uniforms.bloomOn));
        // Output stays strictly in Scene-Linear HDR; P17_Present performs the sole ACES + Gamma.
        return max(vec4(withBloom, 1), vec4(0));
      })());

      session.onDispose(() => {
        tileMaxRT.dispose();
        neighborMaxRT.dispose();
        for (const rt of bloomDown) rt.dispose();
        for (const rt of bloomUp) rt.dispose();
        tileMaxMat.dispose();
        neighborMaxMat.dispose();
        motionBlurReconstructMat.dispose();
        dofMaterial.dispose();
        importanceFeedbackMat.dispose();
        bloomPrefilterMat.dispose();
        bloomDown1Mat.dispose();
        bloomDown2Mat.dispose();
        bloomDown3Mat.dispose();
        bloomUp0Mat.dispose();
        bloomUp1Mat.dispose();
        bloomUp2Mat.dispose();
        postComposeMat.dispose();
      });

      executors.set('P16d_PostCompose', (ctx) => {
        const renderer = session.platform.renderer;
        const quad = session.platform.quad;

        if (ctx.config.post.bloom) {
          quad.material = bloomPrefilterMat;
          renderer.setRenderTarget(bloomDown[0]);
          quad.render(renderer);

          quad.material = bloomDown1Mat;
          renderer.setRenderTarget(bloomDown[1]);
          quad.render(renderer);

          quad.material = bloomDown2Mat;
          renderer.setRenderTarget(bloomDown[2]);
          quad.render(renderer);

          quad.material = bloomDown3Mat;
          renderer.setRenderTarget(bloomDown[3]);
          quad.render(renderer);

          quad.material = bloomUp0Mat;
          renderer.setRenderTarget(bloomUp[0]);
          quad.render(renderer);

          quad.material = bloomUp1Mat;
          renderer.setRenderTarget(bloomUp[1]);
          quad.render(renderer);

          quad.material = bloomUp2Mat;
          renderer.setRenderTarget(bloomUp[2]);
          quad.render(renderer);
        }

        session.clearSignalOverride(POST_HDR_SIGNAL);
        const outTarget = session.pool.current(POST_HDR_SIGNAL);
        quad.material = postComposeMat;
        renderer.setRenderTarget(outTarget);
        quad.render(renderer);

        // §8.2 Next-frame importance feedback: unified motion + CoC priority map
        // written whenever ANY post pass is active (works for MotionBlur-only,
        // DOF-only, or combined) and consumed by P04f & P15 on the next frame.
        session.clearSignalOverride(POST_IMPORTANCE_SIGNAL);
        const impTarget = session.pool.current(POST_IMPORTANCE_SIGNAL);
        quad.material = importanceFeedbackMat;
        renderer.setRenderTarget(impTarget);
        quad.render(renderer);
        renderer.setRenderTarget(null);
        session.pool.swap(POST_HDR_SIGNAL);
        session.pool.swap(POST_IMPORTANCE_SIGNAL);
      });

      return executors;
    },
  };
}
