/**
 * §8.2 & §13.2–§13.3 — Modular Scene-Linear HDR Domain A Post-Processing Stack
 * (`P16a`–`P16g`) & Domain B `32³` GPU 3D LUT Bake (`P16h_ColorLutBake`).
 *
 * Strictly executes in Scene-Linear HDR AFTER `P15_TemporalOutput` and BEFORE
 * `P17_Present` (the SOLE Domain B Output Transform), never feeding back into
 * `SourceRadiance` (T14 isolation invariant):
 *
 *  - `P16a_AutoExposure`: Compute 64-bin log2 histogram (`atomicAdd`) with
 *    optional center-weighted Gaussian metering, configurable `[lowPct, highPct]`
 *    percentile trim, AE Lock, and asymmetric eye adaptation;
 *  - `P16b_MotionBlur`: Jimenez 8×8 `TileMaxVel` → 3×3 `NeighborMaxVel` →
 *    McGuire depth-aware bidirectional blur with configurable film shutter angle
 *    (`90°/180°/360°`), static-center anti-leak, and camera/object blend weight;
 *  - `P16c_DepthOfField`: Half-res separated FG/BG + 5×5 Dilated Near-Field CoC
 *    + thin-lens signed CoC (modulated by 1x `sceneDepth` & `oit:Transmittance`)
 *    + polygonal N-gon aperture blades (0/6/7/8) + Cat's-Eye optical vignetting
 *    + Karis highlight firefly guard;
 *  - `P16d_PostCompose`: 4-level Karis anti-firefly 13-tap + 3×3 Tent OR
 *    Dual-Kawase fast Bloom pyramid, additive OR energy-conserving scatter mode,
 *    mip weight curve, procedural Lens Dirt modulation, AE gain apply, and
 *    next-frame `post:ImportanceFeedback`;
 *  - `P16e_LensFlare`: Polygonal Ghosts (2–8) + Radial Halo (reusing `bloomDown[1]`
 *    prefiltered bright mip with edge fade), Anamorphic horizontal streak blur,
 *    and 4–8-blade Aperture Starburst/Glare;
 *  - `P16f_Halation`: High-luminance thresholded 2-pass separable asymmetric
 *    physical RGB film halation (wide Red, medium Green, minimal Blue);
 *  - `P16g_LocalToneMap`: Lightweight Mertens 3-exposure fusion (`-span/0/+span EV`)
 *    with 3-level Gaussian log-gain pyramid (zero HDR halos);
 *  - `P16h_ColorLutBake`: Dirty-cached `32×32×32` `RGBA16F` Compute 3D LUT baking
 *    full ACEScct/linear parametric grading + Tone Mapper + optional `.cube` LUT
 *    (zero steady-state compute dispatch when unchanged).
 *
 * Every individual pass is conditionally pruned at ZERO GPU cost when disabled,
 * aliasing transitively via `POST_SIGNAL_FALLBACKS` passthroughs.
 */
import { Vector2, Vector3, type RenderTarget } from 'three/webgpu';
import {
  Fn,
  If,
  abs,
  asComputeRenderer,
  atomicAdd,
  atomicStore,
  clamp,
  cos,
  disposeStorageAttributes,
  dot,
  dotMatrixRows,
  exp,
  exp2,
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
  sin,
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
  type TslTextureNode,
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
import { createProceduralLensDirtTexture } from '../post/domainAPost.js';
import { ColorLutBakeSystem, type ColorLutBakeStats } from '../post/colorLutBake.js';
import { OIT_TRANSMITTANCE_SIGNAL } from './avboitTransparencyFeature.js';
import { makePassSpec, type RenderFeature } from './types.js';

export const POST_AUTO_EXPOSURE_SIGNAL: LocalSignal = 'post:AutoExposure';
export const POST_MOTION_BLUR_SIGNAL: LocalSignal = 'post:MotionBlurHDR';
export const POST_DOF_SIGNAL: LocalSignal = 'post:DofHDR';
export const POST_BLOOM_SIGNAL: LocalSignal = 'post:BloomHDR';
export const POST_LENS_FLARE_SIGNAL: LocalSignal = 'post:LensFlareHDR';
export const POST_HALATION_SIGNAL: LocalSignal = 'post:HalationHDR';
export const POST_HDR_SIGNAL: LocalSignal = 'post:PostHDR';
export const POST_COLOR_LUT_SIGNAL: LocalSignal = 'post:ColorLutData';
export const POST_IMPORTANCE_SIGNAL: LocalSignal = 'post:ImportanceFeedback';

export const POST_LOCAL_SIGNALS: readonly LocalSignal[] = [
  POST_AUTO_EXPOSURE_SIGNAL,
  POST_MOTION_BLUR_SIGNAL,
  POST_DOF_SIGNAL,
  POST_BLOOM_SIGNAL,
  POST_LENS_FLARE_SIGNAL,
  POST_HALATION_SIGNAL,
  POST_HDR_SIGNAL,
  POST_COLOR_LUT_SIGNAL,
  POST_IMPORTANCE_SIGNAL,
];

export const POST_SIGNAL_FALLBACKS: Readonly<Record<string, SignalFallbackPolicy>> = {
  [POST_AUTO_EXPOSURE_SIGNAL]: 'white',
  [POST_MOTION_BLUR_SIGNAL]: { passthrough: 'FinalHDR' },
  [POST_DOF_SIGNAL]: { passthrough: POST_MOTION_BLUR_SIGNAL },
  [POST_BLOOM_SIGNAL]: { passthrough: POST_DOF_SIGNAL },
  [POST_LENS_FLARE_SIGNAL]: { passthrough: POST_BLOOM_SIGNAL },
  [POST_HALATION_SIGNAL]: { passthrough: POST_LENS_FLARE_SIGNAL },
  [POST_HDR_SIGNAL]: { passthrough: POST_HALATION_SIGNAL },
  [POST_COLOR_LUT_SIGNAL]: 'white',
  [POST_IMPORTANCE_SIGNAL]: 'white',
};

const ANY_CORE_POST_CONDITION: RenderPassSpec['condition'] = {
  kind: 'anyOf',
  conditions: [
    { kind: 'flag', path: 'post.autoExposure', equals: true },
    { kind: 'flag', path: 'post.bloom', equals: true },
    { kind: 'flag', path: 'post.depthOfField', equals: true },
    { kind: 'flag', path: 'post.motionBlur', equals: true },
  ],
};

const ANY_LENS_FLARE_CONDITION: RenderPassSpec['condition'] = {
  kind: 'anyOf',
  conditions: [
    { kind: 'flag', path: 'post.lensFlare', equals: true },
    { kind: 'flag', path: 'post.anamorphicStreak', equals: true },
    { kind: 'flag', path: 'post.starburst', equals: true },
  ],
};

export function buildPostProcessPassSpecs(includeOit = true): readonly RenderPassSpec[] {
  return [
    makePassSpec(
      'P16a_AutoExposure',
      'P16a AutoExposure · Compute 64-bin log2 luminance histogram (center-weighted / AE Lock / custom trim)',
      'post',
      'M3',
      ['FinalHDR'],
      [POST_AUTO_EXPOSURE_SIGNAL],
      'post',
      {
        usage: 'storage',
        extent: 'render',
        colorDomain: 'scene_linear',
        requiresFeatures: ['post_auto_exposure'],
        condition: { kind: 'flag', path: 'post.autoExposure', equals: true },
      },
    ),
    makePassSpec(
      'P16b_MotionBlur',
      'P16b MotionBlur · Jimenez TileMaxVel/NeighborMaxVel + shutter-angle depth-aware reconstruction',
      'post',
      'M3',
      ['FinalHDR', 'VelocityBuffer', 'GBufferDepth'],
      [POST_MOTION_BLUR_SIGNAL],
      'post',
      {
        colorDomain: 'scene_linear',
        requiresFeatures: ['post_motion_blur'],
        condition: { kind: 'flag', path: 'post.motionBlur', equals: true },
      },
    ),
    makePassSpec(
      'P16c_DepthOfField',
      'P16c DepthOfField · Half-res dilated near-field CoC + polygonal/cat-eye layered bokeh',
      'post',
      'M3',
      [POST_MOTION_BLUR_SIGNAL, 'GBufferDepth'],
      [POST_DOF_SIGNAL],
      'post',
      {
        colorDomain: 'scene_linear',
        optionalReads: includeOit ? [OIT_TRANSMITTANCE_SIGNAL] : [],
        requiresFeatures: ['post_dof'],
        condition: { kind: 'flag', path: 'post.depthOfField', equals: true },
      },
    ),
    makePassSpec(
      'P16d_PostCompose',
      'P16d Bloom & Compose · Karis/Kawase HDR Bloom (additive/scatter) + Lens Dirt + AE gain + Importance',
      'post',
      'M3',
      [POST_DOF_SIGNAL],
      [POST_BLOOM_SIGNAL, POST_IMPORTANCE_SIGNAL],
      'post',
      {
        colorDomain: 'scene_linear',
        optionalReads: includeOit
          ? [POST_AUTO_EXPOSURE_SIGNAL, 'GBufferDepth', 'VelocityBuffer', OIT_TRANSMITTANCE_SIGNAL]
          : [POST_AUTO_EXPOSURE_SIGNAL, 'GBufferDepth', 'VelocityBuffer'],
        condition: ANY_CORE_POST_CONDITION,
      },
    ),
    makePassSpec(
      'P16e_LensFlare',
      'P16e LensFlare · Polygonal Ghosts + Radial Halo + Anamorphic Streak + 4-8-blade Aperture Starburst',
      'post',
      'M5',
      [POST_BLOOM_SIGNAL],
      [POST_LENS_FLARE_SIGNAL],
      'post',
      {
        colorDomain: 'scene_linear',
        requiresFeatures: ['post_lens_flare_glare'],
        condition: ANY_LENS_FLARE_CONDITION,
      },
    ),
    makePassSpec(
      'P16f_Halation',
      'P16f Halation · Physical asymmetric RGB film-base light scatter (wide R, mid G, minimal B)',
      'post',
      'M5',
      [POST_LENS_FLARE_SIGNAL],
      [POST_HALATION_SIGNAL],
      'post',
      {
        colorDomain: 'scene_linear',
        requiresFeatures: ['post_halation_lens_dirt'],
        condition: { kind: 'flag', path: 'post.halation', equals: true },
      },
    ),
    makePassSpec(
      'P16g_LocalToneMap',
      'P16g LocalToneMap · Mertens 3-exposure fusion multi-scale local contrast compression (Scene-Linear HDR)',
      'post',
      'M5',
      [POST_HALATION_SIGNAL],
      [POST_HDR_SIGNAL],
      'post',
      {
        colorDomain: 'scene_linear',
        requiresFeatures: ['post_local_tonemap'],
        condition: { kind: 'flag', path: 'post.localToneMap', equals: true },
      },
    ),
    makePassSpec(
      'P16h_ColorLutBake',
      'P16h ColorLutBake · Dirty-cached 32^3 RGBA16F Compute 3D LUT (ACEScct Grading + .cube + ToneMapper)',
      'post',
      'M5',
      [],
      [POST_COLOR_LUT_SIGNAL],
      'post',
      {
        usage: 'storage',
        extent: 'render',
        colorDomain: 'scene_linear',
        requiresFeatures: ['post_color_grading_3dlut'],
        condition: { kind: 'flag', path: 'post.colorGrading', equals: true },
      },
    ),
  ];
}

export const POST_PROCESS_PASS_SPECS: readonly RenderPassSpec[] = buildPostProcessPassSpecs(true);

export interface AutoExposureGpuStats {
  readonly enabled: boolean;
  readonly centerWeighted: boolean;
  readonly locked: boolean;
  readonly lowPercent: number;
  readonly highPercent: number;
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
  readonly aeCenterWeighted: TslUniform<number>;
  readonly aeLock: TslUniform<number>;
  readonly aeLowPercent: TslUniform<number>;
  readonly aeHighPercent: TslUniform<number>;
  readonly bloomOn: TslUniform<number>;
  readonly bloomThreshold: TslUniform<number>;
  readonly bloomKnee: TslUniform<number>;
  readonly bloomIntensity: TslUniform<number>;
  readonly bloomScatterMode: TslUniform<number>;
  readonly bloomScatter: TslUniform<number>;
  readonly bloomMipWeightCurve: TslUniform<number>;
  readonly lensDirtIntensity: TslUniform<number>;
  readonly dofOn: TslUniform<number>;
  readonly dofFocusDistance: TslUniform<number>;
  readonly dofAperture: TslUniform<number>;
  readonly dofMaxCocPx: TslUniform<number>;
  readonly dofApertureBlades: TslUniform<number>;
  readonly dofCatsEye: TslUniform<number>;
  readonly dofFireflyGuard: TslUniform<number>;
  readonly oitTransmittanceAvailable: TslUniform<number>;
  readonly motionBlurOn: TslUniform<number>;
  readonly motionBlurScale: TslUniform<number>;
  readonly motionBlurMaxPx: TslUniform<number>;
  readonly motionBlurCameraWeight: TslUniform<number>;
  readonly lensFlareOn: TslUniform<number>;
  readonly lensFlareIntensity: TslUniform<number>;
  readonly lensFlareGhosts: TslUniform<number>;
  readonly lensFlareHaloRadius: TslUniform<number>;
  readonly anamorphicOn: TslUniform<number>;
  readonly anamorphicIntensity: TslUniform<number>;
  readonly anamorphicTint: TslUniform<Vector3>;
  readonly starburstOn: TslUniform<number>;
  readonly starburstBlades: TslUniform<number>;
  readonly starburstIntensity: TslUniform<number>;
  readonly halationIntensity: TslUniform<number>;
  readonly halationThreshold: TslUniform<number>;
  readonly halationRadius: TslUniform<number>;
  readonly localToneMapStrength: TslUniform<number>;
  readonly localToneMapSpanEv: TslUniform<number>;
  readonly keyValue: TslUniform<number>;
  readonly adaptDt: TslUniform<number>;
}

export interface PostProcessFeature extends RenderFeature {
  readonly uniforms: PostProcessUniforms;
  /** §8.2 Live GPU adapted exposure multiplier (`1.0` when `autoExposure` off) for skybox parity in `P17_Present`. */
  readonly adaptedExposureGain: TslNode;
  /** §13.3.2 Shared `32³` dirty-cached GPU 3D LUT bake engine consumed by `P17_Present`. */
  readonly colorLut: ColorLutBakeSystem;
  readAutoExposureStats(): Promise<AutoExposureGpuStats>;
  readColorLutStats(): Promise<ColorLutBakeStats>;
  setExternalCubeLut(cubeText: string | null): { readonly title: string; readonly size: number } | null;
}

// 13-tap Golden-Angle Vogel disk offsets inside unit disk for smooth layered bokeh.
const VOGEL_DISK_13: readonly (readonly [number, number, number])[] = (() => {
  const golden = 2.399963229728653;
  const pts: Array<readonly [number, number, number]> = [[0, 0, 0]];
  for (let i = 1; i <= 12; i += 1) {
    const r = Math.sqrt((i - 0.5) / 12);
    const a = i * golden;
    pts.push([Math.cos(a) * r, Math.sin(a) * r, a]);
  }
  return pts;
})();

const HIST_GRID_W = 128;
const HIST_GRID_H = 72;
const HIST_SAMPLE_COUNT = HIST_GRID_W * HIST_GRID_H;
// Lower 64 slots = unweighted sample counts (preserving exact totalSamples = 128*72);
// Upper 64 slots = Gaussian center-weighted counts for center-weighted metering!
const HIST_BUFFER_WORDS = AUTO_EXPOSURE_BINS * 2;

export function createPostProcessFeature(
  session: RenderSession,
  includeOit = true,
): PostProcessFeature {
  const uniforms: PostProcessUniforms = {
    autoExposureOn: uniform(0),
    aeCenterWeighted: uniform(1),
    aeLock: uniform(0),
    aeLowPercent: uniform(0.10),
    aeHighPercent: uniform(0.95),
    bloomOn: uniform(0),
    bloomThreshold: uniform(0.85),
    bloomKnee: uniform(0.45),
    bloomIntensity: uniform(0.32),
    bloomScatterMode: uniform(0),
    bloomScatter: uniform(0.28),
    bloomMipWeightCurve: uniform(0),
    lensDirtIntensity: uniform(0),
    dofOn: uniform(0),
    dofFocusDistance: uniform(3.5),
    dofAperture: uniform(2.0),
    dofMaxCocPx: uniform(16),
    dofApertureBlades: uniform(0),
    dofCatsEye: uniform(0),
    dofFireflyGuard: uniform(0.5),
    oitTransmittanceAvailable: uniform(includeOit ? 1 : 0),
    motionBlurOn: uniform(0),
    motionBlurScale: uniform(1.0),
    motionBlurMaxPx: uniform(24),
    motionBlurCameraWeight: uniform(1.0),
    lensFlareOn: uniform(0),
    lensFlareIntensity: uniform(0.45),
    lensFlareGhosts: uniform(5),
    lensFlareHaloRadius: uniform(0.48),
    anamorphicOn: uniform(0),
    anamorphicIntensity: uniform(0.4),
    anamorphicTint: uniform(new Vector3(0.55, 0.78, 1.0)),
    starburstOn: uniform(0),
    starburstBlades: uniform(6),
    starburstIntensity: uniform(0.35),
    halationIntensity: uniform(0.45),
    halationThreshold: uniform(1.2),
    halationRadius: uniform(1.5),
    localToneMapStrength: uniform(0.55),
    localToneMapSpanEv: uniform(2.0),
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

  // Ensure all display-tier Domain A targets & quarter-res importance feedback exist in pool.
  session.ensureLocalSignalTarget(POST_MOTION_BLUR_SIGNAL, 'display', { hdr: true });
  session.ensureLocalSignalTarget(POST_DOF_SIGNAL, 'display', { hdr: true });
  session.ensureLocalSignalTarget(POST_BLOOM_SIGNAL, 'display', { hdr: true });
  session.ensureLocalSignalTarget(POST_LENS_FLARE_SIGNAL, 'display', { hdr: true });
  session.ensureLocalSignalTarget(POST_HALATION_SIGNAL, 'display', { hdr: true });
  session.ensureLocalSignalTarget(POST_HDR_SIGNAL, 'display', { hdr: true });
  session.ensureLocalSignalTarget(POST_IMPORTANCE_SIGNAL, 'quarter', { hdr: true });

  const colorLut = new ColorLutBakeSystem();
  const lensDirtTex = createProceduralLensDirtTexture(256);

  // --- P16a Auto Exposure GPU Compute Storage Buffers -----------------------
  const histogramAttr = new StorageBufferAttribute(HIST_BUFFER_WORDS, 1, Uint32Array) as TslStorageAttribute;
  // vec4(adaptedExposure, targetExposure, avgLuminance, activePixels)
  const exposureStateInit = new Float32Array([1.0, 1.0, 0.24, 0.0]);
  const exposureStateAttr = new StorageBufferAttribute(exposureStateInit, 4) as TslStorageAttribute;

  const histogramAtomic = storage(histogramAttr, 'uint', HIST_BUFFER_WORDS).toAtomic();
  const histogramRead = storage(histogramAttr, 'uint', HIST_BUFFER_WORDS).toReadOnly();
  const exposureStateWrite = storage(exposureStateAttr, 'vec4', 1);
  const exposureStateRead = storage(exposureStateAttr, 'vec4', 1).toReadOnly();

  const clearHistogramKernel = Fn(() => {
    If(instanceIndex.lessThan(uint(HIST_BUFFER_WORDS)), () => {
      atomicStore(histogramAtomic.element(instanceIndex), uint(0));
    });
    return float(0);
  })().compute(HIST_BUFFER_WORDS, [64]);

  const buildHistogramKernel = Fn(() => {
    If(instanceIndex.lessThan(uint(HIST_SAMPLE_COUNT)), () => {
      const idx = float(instanceIndex);
      const gx = mod(idx, float(HIST_GRID_W));
      const gy = floor(idx.div(float(HIST_GRID_W)));
      const sampleUV = vec2(gx.add(0.5).div(HIST_GRID_W), gy.add(0.5).div(HIST_GRID_H));
      // Undo manual `f.exposure (= 2^EV)` before metering so EV acts as true compensation.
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
      // Slot [0..63]: exact unweighted sample histogram (totalSamples === 128*72).
      atomicAdd(histogramAtomic.element(bin), uint(1));
      // Slot [64..127]: Gaussian center-weighted metering histogram (~5x center priority).
      const dC = sampleUV.sub(vec2(0.5, 0.5));
      const centerW = uint(floor(exp(dot(dC, dC).negate().div(0.14)).mul(4.0).add(1.5)));
      atomicAdd(histogramAtomic.element(bin.add(uint(AUTO_EXPOSURE_BINS))), centerW);
    });
    return float(0);
  })().compute(HIST_SAMPLE_COUNT, [64]);

  const adaptExposureKernel = Fn(() => {
    If(instanceIndex.equal(uint(0)), () => {
      const binOffset = select(
        uniforms.aeCenterWeighted.greaterThan(0.5),
        uint(AUTO_EXPOSURE_BINS),
        uint(0),
      );
      const activeTotal = float(0).toVar('aeActive');
      for (let i = 1; i < AUTO_EXPOSURE_BINS; i += 1) {
        activeTotal.addAssign(float(histogramRead.element(uint(i).add(binOffset))));
      }
      const lowCut = activeTotal.mul(clamp(uniforms.aeLowPercent, float(0), float(0.49)));
      const highCut = activeTotal.mul(clamp(uniforms.aeHighPercent, float(0.51), float(1.0)));
      const running = float(0).toVar('aeRun');
      const logSum = float(0).toVar('aeLogSum');
      const wSum = float(0).toVar('aeWSum');

      for (let i = 1; i < AUTO_EXPOSURE_BINS; i += 1) {
        const c = float(histogramRead.element(uint(i).add(binOffset))).toVar();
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
      const adapted = mix(prevExp, targetExp, adaptFactor);
      // §13.2.3 AE Lock: freeze adapted exposure when `aeLock` is enabled.
      const nextExp = select(uniforms.aeLock.greaterThan(0.5), prevExp, adapted);
      exposureStateWrite.element(uint(0)).assign(vec4(nextExp, targetExp, avgLuma, activeTotal));
    });
    return float(0);
  })().compute(1, [1]);

  let lastAutoExposureActive = false;
  let lastAeCenterWeighted = true;
  let lastAeLock = false;
  let lastAeLow = 0.10;
  let lastAeHigh = 0.95;
  let hasDispatchedAutoExposure = false;
  let lastBloomRanFrame = -1;
  let lastBloomFastKawase = false;

  // --- Dedicated Bloom 4-level HDR Pyramid (decoupled from P13_FSSS) --------
  const [dispW, dispH] = session.resolutionTiers.physicalDisplaySize;
  const makeScaledRT = (w: number, h: number, divisor: number): RenderTarget =>
    makeRenderTarget(Math.max(2, Math.ceil(w / divisor)), Math.max(2, Math.ceil(h / divisor)), { hdr: true });

  const bloomDown: [RenderTarget, RenderTarget, RenderTarget, RenderTarget] = [
    makeScaledRT(dispW, dispH, 2),
    makeScaledRT(dispW, dispH, 4),
    makeScaledRT(dispW, dispH, 8),
    makeScaledRT(dispW, dispH, 16),
  ];
  const bloomUp: [RenderTarget, RenderTarget, RenderTarget] = [
    makeScaledRT(dispW, dispH, 8),
    makeScaledRT(dispW, dispH, 4),
    makeScaledRT(dispW, dispH, 2),
  ];
  const bloomDownInvU: [TslUniform<Vector2>, TslUniform<Vector2>, TslUniform<Vector2>, TslUniform<Vector2>] = [
    uniform(new Vector2(1 / bloomDown[0].width, 1 / bloomDown[0].height)),
    uniform(new Vector2(1 / bloomDown[1].width, 1 / bloomDown[1].height)),
    uniform(new Vector2(1 / bloomDown[2].width, 1 / bloomDown[2].height)),
    uniform(new Vector2(1 / bloomDown[3].width, 1 / bloomDown[3].height)),
  ];
  const bloomUpInvU: [TslUniform<Vector2>, TslUniform<Vector2>, TslUniform<Vector2>] = [
    uniform(new Vector2(1 / bloomUp[0].width, 1 / bloomUp[0].height)),
    uniform(new Vector2(1 / bloomUp[1].width, 1 / bloomUp[1].height)),
    uniform(new Vector2(1 / bloomUp[2].width, 1 / bloomUp[2].height)),
  ];

  // --- Motion Blur Tile Max / Neighbor Max RTs (1/8 display grid) -----------
  const tileMaxRT = makeScaledRT(dispW, dispH, 8);
  const neighborMaxRT = makeScaledRT(dispW, dispH, 8);
  const tileResU = uniform(new Vector2(tileMaxRT.width, tileMaxRT.height));

  // --- §13.2.3 DOF Half-Res Separated CoC & Dilated Near-Field RTs ----------
  const dofCocHalfRT = makeScaledRT(dispW, dispH, 2);
  const dofNearDilateRT = makeScaledRT(dispW, dispH, 2);
  const dofHalfInvU = uniform(new Vector2(1 / dofCocHalfRT.width, 1 / dofCocHalfRT.height));

  // --- §13.2.1 Lens Flare / Anamorphic / Starburst Quarter-Res RTs ----------
  const flareQuarterRT = makeScaledRT(dispW, dispH, 4);
  const flareStreakRT = makeScaledRT(dispW, dispH, 4);
  const flareQuarterInvU = uniform(new Vector2(1 / flareQuarterRT.width, 1 / flareQuarterRT.height));

  // --- §13.2.2 Physical RGB Halation Quarter-Res RTs ------------------------
  const halationExtractRT = makeScaledRT(dispW, dispH, 4);
  const halationHorizRT = makeScaledRT(dispW, dispH, 4);
  const halationVertRT = makeScaledRT(dispW, dispH, 4);

  // --- §13.2.4 Mertens Exposure Fusion Local Tone Mapping Pyramid -----------
  const ltmEvHalfRT = makeScaledRT(dispW, dispH, 2);
  const ltmEvQuarterRT = makeScaledRT(dispW, dispH, 4);
  const ltmEvEighthRT = makeScaledRT(dispW, dispH, 8);
  const ltmHalfInvU = uniform(new Vector2(1 / ltmEvHalfRT.width, 1 / ltmEvHalfRT.height));
  const ltmQuarterInvU = uniform(new Vector2(1 / ltmEvQuarterRT.width, 1 / ltmEvQuarterRT.height));

  session.onResize(() => {
    const [dw, dh] = session.resolutionTiers.physicalDisplaySize;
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

    const hw = Math.max(2, Math.ceil(dw / 2));
    const hh = Math.max(2, Math.ceil(dh / 2));
    dofCocHalfRT.setSize(hw, hh);
    dofNearDilateRT.setSize(hw, hh);
    dofHalfInvU.value.set(1 / hw, 1 / hh);
    ltmEvHalfRT.setSize(hw, hh);
    ltmHalfInvU.value.set(1 / hw, 1 / hh);

    const qw = Math.max(2, Math.ceil(dw / 4));
    const qh = Math.max(2, Math.ceil(dh / 4));
    flareQuarterRT.setSize(qw, qh);
    flareStreakRT.setSize(qw, qh);
    flareQuarterInvU.value.set(1 / qw, 1 / qh);
    halationExtractRT.setSize(qw, qh);
    halationHorizRT.setSize(qw, qh);
    halationVertRT.setSize(qw, qh);
    ltmEvQuarterRT.setSize(qw, qh);
    ltmQuarterInvU.value.set(1 / qw, 1 / qh);

    ltmEvEighthRT.setSize(tw, th);
  });

  const adaptedExposureGain = mix(
    float(1.0),
    clamp(exposureStateRead.element(uint(0)).x, float(0.15), float(6.0)),
    uniforms.autoExposureOn,
  );

  let cachedExecutors: ReadonlyMap<string, PassExecutor<RenderSession>> | null = null;

  return {
    id: 'post_process',
    passes: buildPostProcessPassSpecs(includeOit),
    uniforms,
    adaptedExposureGain,
    colorLut,
    update(ctx: FrameContext<RenderSession>): void {
      const p = ctx.config.post;
      uniforms.autoExposureOn.value = p.autoExposure ? 1 : 0;
      uniforms.aeCenterWeighted.value = p.aeCenterWeighted ? 1 : 0;
      uniforms.aeLock.value = p.aeLock ? 1 : 0;
      uniforms.aeLowPercent.value = p.aeLowPercent;
      uniforms.aeHighPercent.value = p.aeHighPercent;

      uniforms.bloomOn.value = p.bloom ? 1 : 0;
      uniforms.bloomThreshold.value = p.bloomThreshold;
      uniforms.bloomIntensity.value = p.bloomIntensity;
      uniforms.bloomScatterMode.value = p.bloomBlendMode === 'scatter' ? 1 : 0;
      uniforms.bloomScatter.value = p.bloomScatter;
      uniforms.bloomMipWeightCurve.value = p.bloomMipWeightCurve;
      uniforms.lensDirtIntensity.value = p.lensDirtIntensity;
      lastBloomFastKawase = p.bloomFastKawase;

      uniforms.dofOn.value = p.depthOfField ? 1 : 0;
      uniforms.dofFocusDistance.value = p.dofFocusDistance;
      uniforms.dofAperture.value = p.dofApertureFStop;
      uniforms.dofApertureBlades.value = p.dofApertureBlades;
      uniforms.dofCatsEye.value = p.dofCatsEye;
      uniforms.dofFireflyGuard.value = p.dofFireflyGuard;
      const hasOitPass = ctx.compiledGraph?.passes.some((pass) => pass.id === 'P14d_OITAccumulateResolve') ?? includeOit;
      uniforms.oitTransmittanceAvailable.value = hasOitPass ? 1 : 0;

      uniforms.motionBlurOn.value = p.motionBlur ? 1 : 0;
      // 180° canonical cinema shutter -> scale 1.0; 90° -> 0.5; 360° -> 2.0
      uniforms.motionBlurScale.value = p.motionBlurShutterAngle / 180.0;
      uniforms.motionBlurCameraWeight.value = p.motionBlurCameraWeight;

      uniforms.lensFlareOn.value = p.lensFlare ? 1 : 0;
      uniforms.lensFlareIntensity.value = p.lensFlareIntensity;
      uniforms.lensFlareGhosts.value = p.lensFlareGhosts;
      uniforms.lensFlareHaloRadius.value = p.lensFlareHaloRadius;
      uniforms.anamorphicOn.value = p.anamorphicStreak ? 1 : 0;
      uniforms.anamorphicIntensity.value = p.anamorphicIntensity;
      uniforms.anamorphicTint.value.set(p.anamorphicTint[0], p.anamorphicTint[1], p.anamorphicTint[2]);
      uniforms.starburstOn.value = p.starburst ? 1 : 0;
      uniforms.starburstBlades.value = p.starburstBlades;
      uniforms.starburstIntensity.value = p.starburstIntensity;

      uniforms.halationIntensity.value = p.halationIntensity;
      uniforms.halationThreshold.value = p.halationThreshold;
      uniforms.halationRadius.value = p.halationRadius;

      uniforms.localToneMapStrength.value = p.localToneMapStrength;
      uniforms.localToneMapSpanEv.value = p.localToneMapExposureSpan;

      uniforms.adaptDt.value = session.deterministicCapture ? 0.5 : (1 / 60);
      lastAutoExposureActive = p.autoExposure;
      lastAeCenterWeighted = p.aeCenterWeighted;
      lastAeLock = p.aeLock;
      lastAeLow = p.aeLowPercent;
      lastAeHigh = p.aeHighPercent;

      // Keep Domain B toneMapper & grading uniforms always synced for P16h / P17
      colorLut.syncConfig(p);
    },
    async readAutoExposureStats(): Promise<AutoExposureGpuStats> {
      if (!hasDispatchedAutoExposure) {
        return {
          enabled: lastAutoExposureActive,
          centerWeighted: lastAeCenterWeighted,
          locked: lastAeLock,
          lowPercent: lastAeLow,
          highPercent: lastAeHigh,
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
        centerWeighted: lastAeCenterWeighted,
        locked: lastAeLock,
        lowPercent: lastAeLow,
        highPercent: lastAeHigh,
        bins,
        totalSamples,
        activePixels: rawState[3] ?? 0,
        nonZeroBins,
        adaptedExposure: rawState[0] ?? 1.0,
        targetExposure: rawState[1] ?? 1.0,
        avgLuminance: rawState[2] ?? 0.24,
      };
    },
    async readColorLutStats(): Promise<ColorLutBakeStats> {
      return colorLut.readStats(session.platform.renderer);
    },
    setExternalCubeLut(cubeText: string | null) {
      return colorLut.setExternalCubeLut(cubeText);
    },
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      if (cachedExecutors) return cachedExecutors;
      const executors = new Map<string, PassExecutor<RenderSession>>();
      const f = session.frameUniforms;
      const luma = (c: TslNode): TslNode => max(dot(c, vec3(0.2126, 0.7152, 0.0722)), float(0));

      // Exact per-pixel depth-reprojected camera velocity matching P03_Velocity bit-for-bit,
      // so `motionBlurCameraWeight = 0` cleanly strips camera translation + rotation at all depths
      // while preserving object velocity and guaranteeing zero phantom velocity on sky pixels.
      const computePixelCameraMotion = (sampleCoord: TslNode): {
        readonly camVel: TslNode;
        readonly viewZ: TslNode;
      } => {
        const sd = textureLevel(session.sceneDepth.textures[0]!, sampleCoord, 0);
        const z = sd.g;
        const hasGeom = step(float(0.5), sd.a.mul(100000));
        const unjittered = sampleCoord.sub(f.jitter);
        const ndc = vec2(unjittered.x.mul(2).sub(1), float(1).sub(unjittered.y.mul(2)));
        const pos = vec4(
          ndc.x.mul(f.camTanHalfFov).mul(f.camAspect).mul(z),
          ndc.y.mul(f.camTanHalfFov).mul(z),
          z.mul(-1),
          1,
        );
        const clip = dotMatrixRows(f.prevRows, pos);
        const safeW = mix(float(0.0001), clip.w, step(float(0.0001), abs(clip.w)));
        const prevNdc = clip.xyz.div(safeW);
        const prevUV = vec2(prevNdc.x.mul(0.5).add(0.5), float(0.5).sub(prevNdc.y.mul(0.5)));
        const valid = step(float(0), clip.w)
          .mul(step(float(0), prevUV.x)).mul(step(prevUV.x, float(1)))
          .mul(step(float(0), prevUV.y)).mul(step(prevUV.y, float(1)));
        return {
          camVel: unjittered.sub(prevUV).mul(valid).mul(hasGeom),
          viewZ: sd.g,
        };
      };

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
        const invDisp = vec2(1, 1).div(max(f.displayResolution, vec2(1, 1)));
        const bestVel = vec2(0, 0).toVar('mbTileVel');
        const bestLen = float(0).toVar('mbTileLen');
        const camRem = float(1).sub(uniforms.motionBlurCameraWeight);
        for (const oy of [-3, -1, 1, 3] as const) {
          for (const ox of [-3, -1, 1, 3] as const) {
            const tapUV = clamp(uv().add(vec2(ox, oy).mul(invDisp)), vec2(0.001), vec2(0.999));
            const rawV = session.sampleSignalLevel('VelocityBuffer', tapUV, 0).rg;
            const { camVel } = computePixelCameraMotion(tapUV);
            const v = rawV.sub(camVel.mul(camRem));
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

      const motionBlurMat = makeFullscreenMaterial(() => Fn(() => {
        const centerCol = session.sampleSignal('FinalHDR', uv()).rgb;
        const camRem = float(1).sub(uniforms.motionBlurCameraWeight);
        const centerMotion = computePixelCameraMotion(uv());
        const centerVel = session.sampleSignalLevel('VelocityBuffer', uv(), 0).rg
          .sub(centerMotion.camVel.mul(camRem));
        const centerDepth = centerMotion.viewZ;
        const neigh = textureLevel(neighborMaxRT.textures[0]!, uv(), 0);
        const maxVelUV = neigh.rg;
        const maxSpeedPx = length(maxVelUV.mul(f.displayResolution)).mul(uniforms.motionBlurScale);
        const clampedSpeed = min(maxSpeedPx, uniforms.motionBlurMaxPx);
        const dirUV = select(
          maxSpeedPx.greaterThan(0.5),
          maxVelUV.mul(clampedSpeed.div(max(maxSpeedPx, float(1e-4)))),
          vec2(0, 0),
        );
        const centerSpeedPx = length(centerVel.mul(f.displayResolution)).mul(uniforms.motionBlurScale);
        // §13.2.3 Static-center anti-leak: crisp static pixels heavily reject distant moving backgrounds
        const staticCenterBoost = select(centerSpeedPx.lessThan(0.4), float(2.5), float(1.0));
        const sumCol = centerCol.mul(staticCenterBoost).toVar('mbSum');
        const sumW = staticCenterBoost.toVar('mbW');

        for (const t of [-0.9, -0.675, -0.45, -0.225, 0.225, 0.45, 0.675, 0.9] as const) {
          const sampleUV = clamp(uv().add(dirUV.mul(t)), vec2(0.001), vec2(0.999));
          const tapCol = session.sampleSignalLevel('FinalHDR', sampleUV, 0).rgb;
          const tapMotion = computePixelCameraMotion(sampleUV);
          const tapVel = session.sampleSignalLevel('VelocityBuffer', sampleUV, 0).rg
            .sub(tapMotion.camVel.mul(camRem));
          const tapSpeedPx = length(tapVel.mul(f.displayResolution)).mul(uniforms.motionBlurScale);
          const tapDepth = tapMotion.viewZ;
          const distPx = abs(float(t)).mul(clampedSpeed);

          // McGuire soft depth comparison + strict anti-leak for static foreground occluders
          const fg = clamp(float(1).sub(tapDepth.sub(centerDepth).div(0.08)), float(0), float(1));
          const bg = clamp(float(1).sub(centerDepth.sub(tapDepth).div(0.08)), float(0), float(1));
          const cylinderTap = clamp(float(1).sub(distPx.div(max(tapSpeedPx, float(0.5)))), float(0), float(1));
          const cylinderCen = clamp(float(1).sub(distPx.div(max(centerSpeedPx, float(0.5)))), float(0), float(1));
          const w = fg.mul(cylinderTap)
            .add(bg.mul(cylinderCen))
            .add(cylinderTap.mul(cylinderCen).mul(fg).mul(bg).mul(2));
          const activeW = select(clampedSpeed.greaterThan(0.5), w, float(0));
          sumCol.addAssign(tapCol.mul(activeW));
          sumW.addAssign(activeW);
        }

        const blurred = sumCol.div(max(sumW, float(1e-4)));
        const speedNorm = clamp(max(centerSpeedPx, clampedSpeed.mul(0.5)).div(max(uniforms.motionBlurMaxPx, float(1))), float(0), float(1));
        return vec4(blurred, speedNorm);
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

        quad.material = motionBlurMat;
        renderer.setRenderTarget(session.pool.current(POST_MOTION_BLUR_SIGNAL));
        quad.render(renderer);
      });

      // --- P16c_DepthOfField (§13.2.3 Dilated Near-Field CoC + Polygonal/Cat's-Eye Bokeh) ---
      const computeSignedCoc = (sampleCoord: TslNode): TslNode => {
        const depthSample = textureLevel(session.sceneDepth.textures[0]!, sampleCoord, 0);
        const z = max(depthSample.g, float(0.05));
        const hasGeom = clamp(depthSample.a.mul(100000), float(0), float(1));
        const s1 = max(uniforms.dofFocusDistance, float(0.2));
        const focal = float(0.050);
        const fStop = max(uniforms.dofAperture, float(1.0));
        const sensorH = float(0.024);
        const oitSample = includeOit
          ? float(0.85).add(session.sampleSignalLevel(OIT_TRANSMITTANCE_SIGNAL, sampleCoord, 0).r.mul(0.15))
          : float(1.0);
        const oitMod = mix(float(1.0), oitSample, uniforms.oitTransmittanceAvailable);
        const cocM = focal.mul(focal)
          .div(fStop.mul(max(s1.sub(focal), float(0.05))))
          .mul(z.sub(s1).div(z));
        const rawCocPx = cocM.div(sensorH).mul(f.displayResolution.y).mul(oitMod);
        return clamp(
          select(hasGeom.greaterThan(0.5), rawCocPx, uniforms.dofMaxCocPx.mul(0.75)),
          uniforms.dofMaxCocPx.negate(),
          uniforms.dofMaxCocPx,
        );
      };

      // Sub-pass 1: Half-res CoC & prefiltered FG/BG separation
      const dofCocHalfMat = makeFullscreenMaterial(() => Fn(() => {
        const col = session.sampleSignalLevel(POST_MOTION_BLUR_SIGNAL, uv(), 0).rgb;
        const coc = computeSignedCoc(uv());
        // Store rgb = color, a = signed CoC in px (< 0 near FG, > 0 far BG)
        return vec4(col, coc);
      })());

      // Sub-pass 2: Half-res 5×5 Near-Field CoC Max Dilation (eliminates FG silhouette cutoff halos!)
      const dofNearDilateMat = makeFullscreenMaterial(() => Fn(() => {
        const maxNearCoc = float(0).toVar('dofMaxNear');
        const nearColSum = vec3(0).toVar('dofNearCol');
        const nearWSum = float(0).toVar('dofNearW');
        for (let oy = -2; oy <= 2; oy += 1) {
          for (let ox = -2; ox <= 2; ox += 1) {
            // 3.0 half-res px stride covers ±6 half-res (±12 full-res) px near-field CoC silhouette dilation
            const tapUV = clamp(uv().add(vec2(ox, oy).mul(dofHalfInvU).mul(3.0)), vec2(0.001), vec2(0.999));
            const s = textureLevel(dofCocHalfRT.textures[0]!, tapUV, 0);
            const nearMag = max(s.a.negate(), float(0));
            maxNearCoc.assign(max(maxNearCoc, nearMag));
            const w = step(float(0.5), nearMag).mul(nearMag);
            nearColSum.addAssign(s.rgb.mul(w));
            nearWSum.addAssign(w);
          }
        }
        const avgNear = nearColSum.div(max(nearWSum, float(1e-4)));
        return vec4(avgNear, maxNearCoc);
      })());

      // Sub-pass 3: Full-res Layered Polygonal + Cat's-Eye + Firefly-Guarded Bokeh Resolve
      const dofMat = makeFullscreenMaterial(() => Fn(() => {
        const centerCol = session.sampleSignal(POST_MOTION_BLUR_SIGNAL, uv()).rgb;
        const centerCoc = computeSignedCoc(uv());
        const dilatedNear = textureLevel(dofNearDilateRT.textures[0]!, uv(), 0);
        const nearDilatedCoc = dilatedNear.a;
        const absCenter = abs(centerCoc);
        const effectiveRadius = max(absCenter, nearDilatedCoc);
        const invDisp = vec2(1, 1).div(max(f.displayResolution, vec2(1, 1)));

        // Screen-radial vector for Cat's-Eye optical edge vignetting
        const screenDelta = uv().sub(vec2(0.5, 0.5)).mul(2.0);
        const edgeDist = clamp(length(screenDelta), float(0), float(1.4));
        const radialDir = screenDelta.div(max(edgeDist, float(1e-4)));

        const bgSum = vec3(0).toVar('dofBgSum');
        const bgW = float(0).toVar('dofBgW');
        const fgSum = vec3(0).toVar('dofFgSum');
        const fgW = float(0).toVar('dofFgW');

        const blades = uniforms.dofApertureBlades;
        const hasBlades = blades.greaterThan(2.5);
        const sector = float(Math.PI * 2).div(max(blades, float(6)));
        const halfSector = sector.mul(0.5);

        for (const [dx, dy, angle] of VOGEL_DISK_13) {
          // §13.2.3 Polygonal N-gon aperture modulation
          const wrapped = mod(float(angle), sector).sub(halfSector);
          const polyScale = select(
            hasBlades,
            cos(halfSector).div(max(cos(wrapped), float(0.25))),
            float(1.0),
          );
          const offsetPx = vec2(dx, dy).mul(polyScale).mul(effectiveRadius);
          const sampleUV = clamp(uv().add(offsetPx.mul(invDisp)), vec2(0.001), vec2(0.999));
          const tapCol = session.sampleSignalLevel(POST_MOTION_BLUR_SIGNAL, sampleUV, 0).rgb;
          const tapCoc = computeSignedCoc(sampleUV);

          // §13.2.3 Cat's-Eye optical vignetting clips radial edge side of bokeh disk
          const sampleRadialDot = dot(vec2(dx, dy), radialDir);
          const catsEyeClip = float(1.0).sub(
            clamp(
              sampleRadialDot.sub(float(1.0).sub(uniforms.dofCatsEye.mul(edgeDist).mul(0.9))).mul(4.0),
              float(0),
              float(1),
            ),
          );
          const catWeight = mix(float(1.0), max(catsEyeClip, float(0.05)), step(float(0.01), uniforms.dofCatsEye));

          // §13.2.3 Karis highlight firefly suppression
          const tapLuma = luma(tapCol);
          const fireflyW = float(1.0).div(float(1.0).add(tapLuma.mul(uniforms.dofFireflyGuard).mul(0.35)));
          const tapDistPx = length(offsetPx);

          // Near foreground layer (tapCoc < 0 and tap's CoC disk reaches center pixel)
          const isNear = step(tapCoc, float(-0.35));
          const nearReach = clamp(float(1.0).sub(tapDistPx.div(max(abs(tapCoc), float(0.5)))), float(0), float(1));
          const wNear = isNear.mul(max(nearReach, float(0.15))).mul(catWeight).mul(fireflyW);
          fgSum.addAssign(tapCol.mul(wNear));
          fgW.addAssign(wNear);

          // Background layer: reject sharp foreground taps from bleeding into far blur
          const bgAllowed = select(tapCoc.greaterThanEqual(centerCoc.sub(0.5)), float(1), float(0));
          const tapAbs = abs(tapCoc);
          const bgReach = clamp(float(1.0).sub(tapDistPx.div(max(absCenter, float(0.5)))), float(0), float(1));
          const wBg = bgAllowed.mul(clamp(tapAbs.div(max(absCenter, float(0.5))), float(0.15), float(1.0)))
            .mul(max(bgReach, float(0.1)))
            .mul(catWeight)
            .mul(fireflyW);
          bgSum.addAssign(tapCol.mul(wBg));
          bgW.addAssign(wBg);
        }

        const bgCol = select(bgW.greaterThan(1e-4), bgSum.div(max(bgW, float(1e-4))), centerCol);
        const fgCol = select(fgW.greaterThan(1e-4), fgSum.div(max(fgW, float(1e-4))), dilatedNear.rgb);
        const fgAlpha = clamp(
          max(fgW.div(float(VOGEL_DISK_13.length)), nearDilatedCoc.div(max(uniforms.dofMaxCocPx, float(1))).mul(0.65))
            .mul(step(float(0.5), nearDilatedCoc)),
          float(0),
          float(1),
        );
        const outCol = mix(bgCol, fgCol, fgAlpha);
        const sharpBlend = clamp(effectiveRadius.sub(0.45).div(1.2), float(0), float(1));
        const finalCol = mix(centerCol, outCol, sharpBlend);
        const cocNorm = clamp(effectiveRadius.div(max(uniforms.dofMaxCocPx, float(1))), float(0), float(1));
        return vec4(finalCol, cocNorm);
      })());

      executors.set('P16c_DepthOfField', () => {
        const renderer = session.platform.renderer;
        const quad = session.platform.quad;
        quad.material = dofCocHalfMat;
        renderer.setRenderTarget(dofCocHalfRT);
        quad.render(renderer);

        quad.material = dofNearDilateMat;
        renderer.setRenderTarget(dofNearDilateRT);
        quad.render(renderer);

        quad.material = dofMat;
        renderer.setRenderTarget(session.pool.current(POST_DOF_SIGNAL));
        quad.render(renderer);
      });

      // --- P16d_PostCompose: Bloom (Jimenez 13-tap OR Dual-Kawase) + Lens Dirt + AE Gain ---
      const softKneeExtract = (col: TslNode): TslNode => {
        const br = max(col.r, max(col.g, col.b));
        const knee = max(uniforms.bloomKnee, float(1e-4));
        const soft = clamp(br.sub(uniforms.bloomThreshold).add(knee), float(0), knee.mul(2));
        const softContrib = soft.mul(soft).div(knee.mul(4));
        const contrib = max(softContrib, br.sub(uniforms.bloomThreshold)).div(max(br, float(1e-5)));
        return max(col.mul(contrib), vec3(0));
      };

      const bloomPrefilterMat = makeFullscreenMaterial(() => Fn(() => {
        const inv = vec2(1, 1).div(max(f.displayResolution, vec2(1, 1)));
        const offsets = [
          [-1, -1], [1, -1], [-1, 1], [1, 1],
          [-2, 0], [2, 0], [0, -2], [0, 2],
          [0, 0],
        ] as const;
        const acc = vec3(0).toVar('bpAcc');
        const wAcc = float(0).toVar('bpW');
        for (const [ox, oy] of offsets) {
          const tapUV = clamp(uv().add(vec2(ox, oy).mul(inv)), vec2(0.001), vec2(0.999));
          const raw = session.sampleSignalLevel(POST_DOF_SIGNAL, tapUV, 0).rgb.mul(adaptedExposureGain);
          const filtered = softKneeExtract(raw);
          const karisW = float(1).div(float(1).add(luma(filtered)));
          acc.addAssign(filtered.mul(karisW));
          wAcc.addAssign(karisW);
        }
        return vec4(acc.div(max(wAcc, float(1e-5))), 1);
      })());

      // Jimenez 13-tap dual-box downsample
      const makeJimenezDownMat = (srcRT: RenderTarget, srcInvU: TslUniform<Vector2>) => makeFullscreenMaterial(() => Fn(() => {
        const tex = srcRT.textures[0]!;
        const s = (ox: number, oy: number): TslNode =>
          textureLevel(tex, clamp(uv().add(vec2(ox, oy).mul(srcInvU)), vec2(0.001), vec2(0.999)), 0).rgb;
        const a = s(-2, 2); const b = s(0, 2); const c = s(2, 2);
        const d = s(-2, 0); const e = s(0, 0); const f0 = s(2, 0);
        const g = s(-2, -2); const h = s(0, -2); const i = s(2, -2);
        const j = s(-1, 1); const k = s(1, 1);
        const l = s(-1, -1); const m = s(1, -1);
        const out = e.mul(0.125)
          .add(a.add(c).add(g).add(i).mul(0.03125))
          .add(b.add(d).add(f0).add(h).mul(0.0625))
          .add(j.add(k).add(l).add(m).mul(0.125));
        return vec4(max(out, vec3(0)), 1);
      })());

      // §13.2.3 Dual-Kawase fast 5-tap downsample
      const makeKawaseDownMat = (srcRT: RenderTarget, srcInvU: TslUniform<Vector2>) => makeFullscreenMaterial(() => Fn(() => {
        const tex = srcRT.textures[0]!;
        const s = (ox: number, oy: number): TslNode =>
          textureLevel(tex, clamp(uv().add(vec2(ox, oy).mul(srcInvU)), vec2(0.001), vec2(0.999)), 0).rgb;
        const out = s(0, 0).mul(0.5)
          .add(s(-1, -1).add(s(1, -1)).add(s(-1, 1)).add(s(1, 1)).mul(0.125));
        return vec4(max(out, vec3(0)), 1);
      })());

      // 3×3 Tent upsample with configurable mip weight curve
      const makeTentUpMat = (
        lowRT: RenderTarget,
        highRT: RenderTarget,
        lowInvU: TslUniform<Vector2>,
        mipBiasSign: number,
      ) => makeFullscreenMaterial(() => Fn(() => {
        const texLow = lowRT.textures[0]!;
        const s = (ox: number, oy: number): TslNode =>
          textureLevel(texLow, clamp(uv().add(vec2(ox, oy).mul(lowInvU)), vec2(0.001), vec2(0.999)), 0).rgb;
        const tent = s(-1, 1).add(s(1, 1)).add(s(-1, -1)).add(s(1, -1))
          .add(s(0, 1).add(s(0, -1)).add(s(-1, 0)).add(s(1, 0)).mul(2))
          .add(s(0, 0).mul(4))
          .div(16);
        const high = textureLevel(highRT.textures[0]!, uv(), 0).rgb;
        // Shift weight toward wider outer mips when `bloomMipWeightCurve > 0`, tighter inner mips when `< 0`
        const lowWeight = clamp(float(1.0).add(uniforms.bloomMipWeightCurve.mul(mipBiasSign * 0.45)), float(0.25), float(1.75));
        const highWeight = clamp(float(1.0).sub(uniforms.bloomMipWeightCurve.mul(mipBiasSign * 0.35)), float(0.25), float(1.75));
        return vec4(high.mul(highWeight).add(tent.mul(lowWeight)).div(highWeight.add(lowWeight).mul(0.5)), 1);
      })());

      // §13.2.3 Dual-Kawase fast 8-tap upsample
      const makeKawaseUpMat = (
        lowRT: RenderTarget,
        highRT: RenderTarget,
        lowInvU: TslUniform<Vector2>,
      ) => makeFullscreenMaterial(() => Fn(() => {
        const texLow = lowRT.textures[0]!;
        const s = (ox: number, oy: number): TslNode =>
          textureLevel(texLow, clamp(uv().add(vec2(ox, oy).mul(lowInvU)), vec2(0.001), vec2(0.999)), 0).rgb;
        const up = s(-2, 0).add(s(2, 0)).add(s(0, -2)).add(s(0, 2))
          .add(s(-1, -1).add(s(1, -1)).add(s(-1, 1)).add(s(1, 1)).mul(2))
          .div(12);
        const high = textureLevel(highRT.textures[0]!, uv(), 0).rgb;
        return vec4(high.add(up).mul(0.65), 1);
      })());

      const bloomDownMats = [
        makeJimenezDownMat(bloomDown[0], bloomDownInvU[0]),
        makeJimenezDownMat(bloomDown[1], bloomDownInvU[1]),
        makeJimenezDownMat(bloomDown[2], bloomDownInvU[2]),
      ] as const;
      const bloomDownKawaseMats = [
        makeKawaseDownMat(bloomDown[0], bloomDownInvU[0]),
        makeKawaseDownMat(bloomDown[1], bloomDownInvU[1]),
        makeKawaseDownMat(bloomDown[2], bloomDownInvU[2]),
      ] as const;
      const bloomUpMats = [
        makeTentUpMat(bloomDown[3], bloomDown[2], bloomDownInvU[3], 1.0),
        makeTentUpMat(bloomUp[0], bloomDown[1], bloomUpInvU[0], 0.65),
        makeTentUpMat(bloomUp[1], bloomDown[0], bloomUpInvU[1], 0.35),
      ] as const;
      const bloomUpKawaseMats = [
        makeKawaseUpMat(bloomDown[3], bloomDown[2], bloomDownInvU[3]),
        makeKawaseUpMat(bloomUp[0], bloomDown[1], bloomUpInvU[0]),
        makeKawaseUpMat(bloomUp[1], bloomDown[0], bloomUpInvU[1]),
      ] as const;

      const postComposeMat = makeFullscreenMaterial(() => Fn(() => {
        const base = session.sampleSignal(POST_DOF_SIGNAL, uv());
        const exposed = max(base.rgb.mul(adaptedExposureGain), vec3(0));
        const bloomSample = max(textureLevel(bloomUp[2].textures[0]!, uv(), 0).rgb, vec3(0));
        const dirtSample = texture(lensDirtTex, uv()).rgb;
        const dirtContrib = bloomSample.mul(dirtSample).mul(uniforms.lensDirtIntensity).mul(uniforms.bloomOn);

        // Additive mode (Ch.8 default) vs Energy-Conserving Scatter mode (`lerp(base, bloom, scatter)`)
        const additiveOut = exposed.add(bloomSample.mul(uniforms.bloomIntensity).mul(uniforms.bloomOn));
        const scatterOut = mix(
          exposed,
          bloomSample.mul(max(uniforms.bloomIntensity.mul(2.5), float(0.5))),
          clamp(uniforms.bloomScatter, float(0), float(0.95)).mul(uniforms.bloomOn),
        );
        const combined = mix(additiveOut, scatterOut, uniforms.bloomScatterMode).add(dirtContrib);
        return vec4(max(combined, vec3(0)), 1);
      })());

      const importanceFeedbackMat = makeFullscreenMaterial(() => Fn(() => {
        const dofCocNorm = clamp(abs(computeSignedCoc(uv())).div(max(uniforms.dofMaxCocPx, float(1))), float(0), float(1))
          .mul(uniforms.dofOn);
        const camRem = float(1).sub(uniforms.motionBlurCameraWeight);
        const { camVel } = computePixelCameraMotion(uv());
        const vel = session.sampleSignalLevel('VelocityBuffer', uv(), 0).rg
          .sub(camVel.mul(camRem));
        const mbSpeedNorm = clamp(
          length(vel.mul(f.displayResolution)).mul(uniforms.motionBlurScale).div(max(uniforms.motionBlurMaxPx, float(1))),
          float(0),
          float(1),
        ).mul(uniforms.motionBlurOn);
        const blurLevel = clamp(max(dofCocNorm, mbSpeedNorm), float(0), float(1));
        const importance = clamp(float(1).sub(blurLevel.mul(0.65)), float(0.35), float(1.0));
        return vec4(importance, dofCocNorm, mbSpeedNorm, 1);
      })());

      executors.set('P16d_PostCompose', (ctx) => {
        const renderer = session.platform.renderer;
        const quad = session.platform.quad;

        if (uniforms.bloomOn.value > 0.5) {
          quad.material = bloomPrefilterMat;
          renderer.setRenderTarget(bloomDown[0]);
          quad.render(renderer);

          const downs = lastBloomFastKawase ? bloomDownKawaseMats : bloomDownMats;
          const ups = lastBloomFastKawase ? bloomUpKawaseMats : bloomUpMats;
          for (let i = 0; i < 3; i += 1) {
            quad.material = downs[i]!;
            renderer.setRenderTarget(bloomDown[i + 1]!);
            quad.render(renderer);
          }
          for (let i = 0; i < 3; i += 1) {
            quad.material = ups[i]!;
            renderer.setRenderTarget(bloomUp[i]!);
            quad.render(renderer);
          }
          lastBloomRanFrame = ctx.frameIndex;
        }

        quad.material = postComposeMat;
        renderer.setRenderTarget(session.pool.current(POST_BLOOM_SIGNAL));
        quad.render(renderer);

        quad.material = importanceFeedbackMat;
        renderer.setRenderTarget(session.pool.current(POST_IMPORTANCE_SIGNAL));
        quad.render(renderer);
      });

      // --- §13.2.1 P16e_LensFlare (Ghosts + Halo + Anamorphic Streak + Starburst) ---
      // Standalone quarter-res bright extractor (used ONLY when Bloom did not already populate bloomDown[1])
      const flareBrightExtractMat = makeFullscreenMaterial(() => Fn(() => {
        const raw = session.sampleSignalLevel(POST_BLOOM_SIGNAL, uv(), 0).rgb;
        const br = max(raw.r, max(raw.g, raw.b));
        const excess = max(br.sub(max(uniforms.bloomThreshold, float(0.65))), float(0));
        const col = raw.mul(excess.div(max(br, float(1e-4))));
        const karis = float(1).div(float(1).add(luma(col).mul(0.25)));
        return vec4(max(col.mul(karis), vec3(0)), 1);
      })());

      // Wide horizontal Anamorphic Streak + Diffraction Starburst in quarter-res
      const flareBrightTexNodes: TslTextureNode[] = [];
      const sampleFlareBright = (coord: TslNode): TslTextureNode => {
        const node = textureLevel(bloomDown[1].textures[0]!, coord, 0);
        flareBrightTexNodes.push(node);
        return node;
      };

      const flareStreakMat = makeFullscreenMaterial(() => Fn(() => {
        const invQ = flareQuarterInvU;
        const streakAcc = vec3(0).toVar('lfStreak');
        const starAcc = vec3(0).toVar('lfStar');

        // 1. Wide horizontal Anamorphic Streak (13-tap exponential horizontal flare)
        const hTaps = [-14, -11, -8, -5, -3, -1.5, 0, 1.5, 3, 5, 8, 11, 14] as const;
        for (const dx of hTaps) {
          const tapUV = clamp(uv().add(vec2(dx * 2.2, 0).mul(invQ)), vec2(0.002), vec2(0.998));
          const w = Math.exp(-Math.abs(dx) * 0.22);
          streakAcc.addAssign(sampleFlareBright(tapUV).rgb.mul(w));
        }
        const streakCol = streakAcc.div(4.2).mul(uniforms.anamorphicTint).mul(uniforms.anamorphicIntensity).mul(uniforms.anamorphicOn);

        // 2. 4–8-blade Aperture Diffraction Starburst spikes:
        //    even N blades -> N/2 bidirectional axes (N spikes: 4/6/8);
        //    odd  N blades -> N bidirectional axes (2N spikes: 10 for 5-blade, 14 for 7-blade).
        const blades = clamp(floor(uniforms.starburstBlades.add(0.5)), float(4), float(8));
        const isOdd = mod(blades, float(2)).greaterThan(0.5);
        const numAxes = select(isOdd, blades, blades.mul(0.5));
        const angleStep = float(Math.PI).div(max(numAxes, float(2)));
        const aspectRatio = f.displayResolution.y.div(max(f.displayResolution.x, float(1)));
        const starSum = vec3(0).toVar('lfStarDyn');
        for (let k = 0; k < 7; k += 1) {
          const axisActive = step(float(k).add(0.5), numAxes);
          If(axisActive.greaterThan(0.5), () => {
            const ang = angleStep.mul(k);
            const dir = vec2(cos(ang), sin(ang)).mul(vec2(aspectRatio, float(1)));
            for (const d of [-10, -6, -3, 3, 6, 10] as const) {
              const tapUV = clamp(uv().add(dir.mul(d * 1.6).mul(invQ)), vec2(0.002), vec2(0.998));
              const w = Math.exp(-Math.abs(d) * 0.24);
              // Subtle spectral prism tint along starburst rays
              const prism = vec3(
                1.0 + 0.22 * Math.sin(d * 0.5),
                1.0,
                1.0 - 0.22 * Math.sin(d * 0.5),
              );
              starSum.addAssign(sampleFlareBright(tapUV).rgb.mul(prism).mul(w));
            }
          });
        }
        starAcc.assign(starSum.div(numAxes.mul(1.75)));
        const starCol = starAcc.mul(uniforms.starburstIntensity).mul(uniforms.starburstOn);

        return vec4(max(streakCol.add(starCol), vec3(0)), 1);
      })());

      // Full-res Polygonal Ghosts + Chromatic Radial Halo + Streak/Starburst Compose
      const lensFlareComposeMat = makeFullscreenMaterial(() => Fn(() => {
        const base = session.sampleSignal(POST_BLOOM_SIGNAL, uv()).rgb;
        const flippedUV = vec2(1, 1).sub(uv());
        const ghostVec = vec2(0.5, 0.5).sub(flippedUV).mul(0.32);

        // 1. Polygonal Chromatic Ghosts (full 2..8 schema range) along optical axis with smooth screen-edge fade
        const ghostSum = vec3(0).toVar('lfGhost');
        for (let g = 1; g <= 8; g += 1) {
          const active = step(float(g), uniforms.lensFlareGhosts.add(0.5));
          const offset = ghostVec.mul(g);
          const sampleBase = flippedUV.add(offset);
          const dCenter = length(sampleBase.sub(vec2(0.5, 0.5)));
          const edgeFade = pow(clamp(float(1).sub(dCenter.div(0.75)), float(0), float(1)), float(2.2));
          // Chromatic RGB ghost dispersion along radial vector
          const dispDir = normalizeOrZero(offset);
          const rTap = sampleFlareBright(clamp(sampleBase.add(dispDir.mul(0.009)), vec2(0.002), vec2(0.998))).r;
          const gTap = sampleFlareBright(clamp(sampleBase, vec2(0.002), vec2(0.998))).g;
          const bTap = sampleFlareBright(clamp(sampleBase.sub(dispDir.mul(0.009)), vec2(0.002), vec2(0.998))).b;
          // Distinct optical coating tints per ghost element
          const tint = g % 3 === 0
            ? vec3(0.7, 1.05, 1.2)
            : g % 3 === 1
              ? vec3(1.15, 0.92, 0.72)
              : vec3(0.85, 1.1, 0.9);
          ghostSum.addAssign(vec3(rTap, gTap, bTap).mul(tint).mul(edgeFade).mul(active));
        }

        // 2. Chromatic Radial Halo ring at `lensFlareHaloRadius`
        const toCenter = vec2(0.5, 0.5).sub(flippedUV);
        const haloDir = normalizeOrZero(toCenter);
        const haloVec = haloDir.mul(uniforms.lensFlareHaloRadius);
        const haloDist = abs(length(toCenter).sub(uniforms.lensFlareHaloRadius));
        const haloMask = pow(clamp(float(1).sub(haloDist.div(0.18)), float(0), float(1)), float(3.0));
        const haloUV = flippedUV.add(haloVec);
        const hR = sampleFlareBright(clamp(haloUV.add(haloDir.mul(0.012)), vec2(0.002), vec2(0.998))).r;
        const hG = sampleFlareBright(clamp(haloUV, vec2(0.002), vec2(0.998))).g;
        const hB = sampleFlareBright(clamp(haloUV.sub(haloDir.mul(0.012)), vec2(0.002), vec2(0.998))).b;
        const haloCol = vec3(hR, hG, hB).mul(haloMask).mul(0.55);

        const flareCol = ghostSum.mul(0.32).add(haloCol).mul(uniforms.lensFlareIntensity).mul(uniforms.lensFlareOn);
        const streakStar = textureLevel(flareStreakRT.textures[0]!, uv(), 0).rgb;
        return vec4(max(base.add(flareCol).add(streakStar), vec3(0)), 1);
      })());

      executors.set('P16e_LensFlare', (ctx) => {
        const renderer = session.platform.renderer;
        const quad = session.platform.quad;

        // Reuse `bloomDown[1]` directly when Bloom already populated it this frame!
        let brightTex = bloomDown[1].textures[0]!;
        if (lastBloomRanFrame !== ctx.frameIndex) {
          quad.material = flareBrightExtractMat;
          renderer.setRenderTarget(flareQuarterRT);
          quad.render(renderer);
          brightTex = flareQuarterRT.textures[0]!;
        }
        for (const node of flareBrightTexNodes) node.value = brightTex;

        quad.material = flareStreakMat;
        renderer.setRenderTarget(flareStreakRT);
        quad.render(renderer);

        quad.material = lensFlareComposeMat;
        renderer.setRenderTarget(session.pool.current(POST_LENS_FLARE_SIGNAL));
        quad.render(renderer);
      });

      // --- §13.2.2 P16f_Halation (Physical Asymmetric RGB Film Halation) ---
      const halationExtractMat = makeFullscreenMaterial(() => Fn(() => {
        const col = session.sampleSignalLevel(POST_LENS_FLARE_SIGNAL, uv(), 0).rgb;
        const lum = luma(col);
        const knee = float(0.4);
        const soft = clamp(lum.sub(uniforms.halationThreshold).add(knee), float(0), knee.mul(2));
        const excess = max(soft.mul(soft).div(knee.mul(4)), lum.sub(uniforms.halationThreshold));
        const scale = excess.div(max(lum, float(1e-4)));
        // Film emulsion anti-halation backing reflects primarily long-wavelength Red,
        // moderate Green, and minimal Blue!
        const halBase = col.mul(scale).mul(vec3(1.0, 0.34, 0.04));
        return vec4(max(halBase, vec3(0)), 1);
      })());

      const makeHalationBlurMat = (srcRT: RenderTarget, axis: readonly [number, number]) => makeFullscreenMaterial(() => Fn(() => {
        const tex = srcRT.textures[0]!;
        const stepVec = vec2(axis[0], axis[1]).mul(flareQuarterInvU).mul(uniforms.halationRadius);
        const taps = [-5, -3.5, -2, -1, 0, 1, 2, 3.5, 5] as const;
        const rAcc = float(0).toVar('halR');
        const gAcc = float(0).toVar('halG');
        const bAcc = float(0).toVar('halB');
        const wR = float(0).toVar('halWR');
        const wG = float(0).toVar('halWG');
        const wB = float(0).toVar('halWB');
        for (const t of taps) {
          const wGauss = Math.exp(-0.14 * t * t);
          // Asymmetric RGB spread radii: Red 1.0x wide, Green 0.45x mid, Blue 0.08x tight
          const uvR = clamp(uv().add(stepVec.mul(t * 2.1)), vec2(0.002), vec2(0.998));
          const uvG = clamp(uv().add(stepVec.mul(t * 0.95)), vec2(0.002), vec2(0.998));
          const uvB = clamp(uv().add(stepVec.mul(t * 0.18)), vec2(0.002), vec2(0.998));
          rAcc.addAssign(textureLevel(tex, uvR, 0).r.mul(wGauss));
          gAcc.addAssign(textureLevel(tex, uvG, 0).g.mul(wGauss));
          bAcc.addAssign(textureLevel(tex, uvB, 0).b.mul(wGauss));
          wR.addAssign(wGauss);
          wG.addAssign(wGauss);
          wB.addAssign(wGauss);
        }
        return vec4(rAcc.div(wR), gAcc.div(wG), bAcc.div(wB), 1);
      })());

      const halationHorizMat = makeHalationBlurMat(halationExtractRT, [1, 0]);
      const halationVertMat = makeHalationBlurMat(halationHorizRT, [0, 1]);

      const halationComposeMat = makeFullscreenMaterial(() => Fn(() => {
        const base = session.sampleSignal(POST_LENS_FLARE_SIGNAL, uv()).rgb;
        const hal = max(textureLevel(halationVertRT.textures[0]!, uv(), 0).rgb, vec3(0));
        return vec4(max(base.add(hal.mul(uniforms.halationIntensity)), vec3(0)), 1);
      })());

      executors.set('P16f_Halation', () => {
        const renderer = session.platform.renderer;
        const quad = session.platform.quad;
        quad.material = halationExtractMat;
        renderer.setRenderTarget(halationExtractRT);
        quad.render(renderer);

        quad.material = halationHorizMat;
        renderer.setRenderTarget(halationHorizRT);
        quad.render(renderer);

        quad.material = halationVertMat;
        renderer.setRenderTarget(halationVertRT);
        quad.render(renderer);

        quad.material = halationComposeMat;
        renderer.setRenderTarget(session.pool.current(POST_HALATION_SIGNAL));
        quad.render(renderer);
      });

      // --- §13.2.4 P16g_LocalToneMap (Mertens 3-Exposure Fusion Pyramid in Scene-Linear HDR) ---
      const mertensWeightTsl = (rgb: TslNode, evShift: TslNode, contrastHint: TslNode): TslNode => {
        const g = exp2(evShift);
        const e = rgb.mul(g).div(vec3(1).add(rgb.mul(g)));
        const diff = e.sub(vec3(0.5));
        const wellExp = exp(dot(diff, diff).negate().div(3 * 2 * 0.22 * 0.22));
        const mean = e.r.add(e.g).add(e.b).div(3);
        const sd = e.sub(vec3(mean));
        const sat = pow(max(dot(sd, sd).div(3), float(1e-6)), float(0.5));
        return max(wellExp.mul(float(0.25).add(contrastHint)).mul(float(0.25).add(sat)), float(1e-4));
      };

      // Level 0 (1/2 res): compute 3-exposure Mertens target log2 exposure gain
      const ltmInitMat = makeFullscreenMaterial(() => Fn(() => {
        const c = max(session.sampleSignalLevel(POST_HALATION_SIGNAL, uv(), 0).rgb, vec3(0));
        const lC = luma(c);
        const lN = luma(max(session.sampleSignalLevel(POST_HALATION_SIGNAL, clamp(uv().add(vec2(0, ltmHalfInvU.y)), vec2(0.001), vec2(0.999)), 0).rgb, vec3(0)));
        const lS = luma(max(session.sampleSignalLevel(POST_HALATION_SIGNAL, clamp(uv().sub(vec2(0, ltmHalfInvU.y)), vec2(0.001), vec2(0.999)), 0).rgb, vec3(0)));
        const lE = luma(max(session.sampleSignalLevel(POST_HALATION_SIGNAL, clamp(uv().add(vec2(ltmHalfInvU.x, 0)), vec2(0.001), vec2(0.999)), 0).rgb, vec3(0)));
        const lW = luma(max(session.sampleSignalLevel(POST_HALATION_SIGNAL, clamp(uv().sub(vec2(ltmHalfInvU.x, 0)), vec2(0.001), vec2(0.999)), 0).rgb, vec3(0)));
        const laplacian = clamp(abs(lC.mul(4).sub(lN.add(lS).add(lE).add(lW))).div(max(lC, float(0.1))), float(0), float(2));

        const span = uniforms.localToneMapSpanEv;
        const wNeg = mertensWeightTsl(c, span.negate(), laplacian);
        const wMid = mertensWeightTsl(c, float(0), laplacian);
        const wPos = mertensWeightTsl(c, span, laplacian);
        const evTarget = span.negate().mul(wNeg).add(span.mul(wPos)).div(max(wNeg.add(wMid).add(wPos), float(1e-4)));
        return vec4(evTarget, lC, laplacian, 1);
      })());

      const makeLtmGaussianDownMat = (srcRT: RenderTarget, invU: TslUniform<Vector2>) => makeFullscreenMaterial(() => Fn(() => {
        const tex = srcRT.textures[0]!;
        const s = (ox: number, oy: number): TslNode =>
          textureLevel(tex, clamp(uv().add(vec2(ox, oy).mul(invU)), vec2(0.002), vec2(0.998)), 0);
        const avg = s(0, 0).mul(4)
          .add(s(-1, 0).add(s(1, 0)).add(s(0, -1)).add(s(0, 1)).mul(2))
          .add(s(-1, -1).add(s(1, -1)).add(s(-1, 1)).add(s(1, 1)))
          .div(16);
        return avg;
      })());

      const ltmDown1Mat = makeLtmGaussianDownMat(ltmEvHalfRT, ltmHalfInvU);
      const ltmDown2Mat = makeLtmGaussianDownMat(ltmEvQuarterRT, ltmQuarterInvU);

      // Multi-scale halo-free log-gain fusion compose back to full-res Scene-Linear HDR
      const ltmComposeMat = makeFullscreenMaterial(() => Fn(() => {
        const base = max(session.sampleSignal(POST_HALATION_SIGNAL, uv()).rgb, vec3(0));
        const ev0 = textureLevel(ltmEvHalfRT.textures[0]!, uv(), 0).r;
        const ev1 = textureLevel(ltmEvQuarterRT.textures[0]!, uv(), 0).r;
        const ev2 = textureLevel(ltmEvEighthRT.textures[0]!, uv(), 0).r;
        // Multi-scale weighted fusion: coarse pyramid suppresses halos, fine preserves local detail
        const fusedEv = ev2.mul(0.55).add(ev1.mul(0.30)).add(ev0.mul(0.15));
        const targetGain = clamp(exp2(fusedEv), float(0.12), float(8.0));
        const gain = mix(float(1.0), targetGain, uniforms.localToneMapStrength);
        return vec4(max(base.mul(gain), vec3(0)), 1);
      })());

      executors.set('P16g_LocalToneMap', () => {
        const renderer = session.platform.renderer;
        const quad = session.platform.quad;
        quad.material = ltmInitMat;
        renderer.setRenderTarget(ltmEvHalfRT);
        quad.render(renderer);

        quad.material = ltmDown1Mat;
        renderer.setRenderTarget(ltmEvQuarterRT);
        quad.render(renderer);

        quad.material = ltmDown2Mat;
        renderer.setRenderTarget(ltmEvEighthRT);
        quad.render(renderer);

        quad.material = ltmComposeMat;
        renderer.setRenderTarget(session.pool.current(POST_HDR_SIGNAL));
        quad.render(renderer);
      });

      // --- §13.3.2 P16h_ColorLutBake (Dirty-Cached 32^3 Compute LUT) ---
      executors.set('P16h_ColorLutBake', (ctx) => {
        colorLut.executeBakeIfDirty(session.platform.renderer, ctx.config.post);
      });

      session.onDispose(() => {
        tileMaxMat.dispose();
        neighborMaxMat.dispose();
        motionBlurMat.dispose();
        dofCocHalfMat.dispose();
        dofNearDilateMat.dispose();
        dofMat.dispose();
        bloomPrefilterMat.dispose();
        for (const m of bloomDownMats) m.dispose();
        for (const m of bloomDownKawaseMats) m.dispose();
        for (const m of bloomUpMats) m.dispose();
        for (const m of bloomUpKawaseMats) m.dispose();
        postComposeMat.dispose();
        importanceFeedbackMat.dispose();
        flareBrightExtractMat.dispose();
        flareStreakMat.dispose();
        lensFlareComposeMat.dispose();
        halationExtractMat.dispose();
        halationHorizMat.dispose();
        halationVertMat.dispose();
        halationComposeMat.dispose();
        ltmInitMat.dispose();
        ltmDown1Mat.dispose();
        ltmDown2Mat.dispose();
        ltmComposeMat.dispose();
        for (const rt of bloomDown) rt.dispose();
        for (const rt of bloomUp) rt.dispose();
        tileMaxRT.dispose();
        neighborMaxRT.dispose();
        dofCocHalfRT.dispose();
        dofNearDilateRT.dispose();
        flareQuarterRT.dispose();
        flareStreakRT.dispose();
        halationExtractRT.dispose();
        halationHorizRT.dispose();
        halationVertRT.dispose();
        ltmEvHalfRT.dispose();
        ltmEvQuarterRT.dispose();
        ltmEvEighthRT.dispose();
        lensDirtTex.dispose();
        colorLut.dispose(session.platform.renderer);
        disposeStorageAttributes(session.platform.renderer, [
          histogramAttr,
          exposureStateAttr,
        ]);
      });

      cachedExecutors = executors;
      return executors;
    },
  };
}

function normalizeOrZero(v: TslNode): TslNode {
  const len = length(v);
  return select(len.greaterThan(1e-5), v.div(max(len, float(1e-5))), vec2(1, 0));
}
