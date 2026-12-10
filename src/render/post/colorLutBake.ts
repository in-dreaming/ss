/**
 * §13.3.2 — `P16h_ColorLutBake`: Dirty-Cached 32×32×32 `RGBA16F` WebGPU Compute 3D LUT Engine.
 *
 * When parametric Color Grading, Tone Mapper selection, or an imported Adobe/Resolve `.cube`
 * LUT changes, dispatches ONE `[4, 4, 4]` Compute pass to bake the entire:
 *   `Scene-Linear (ACEScct parameterized) -> Bradford WB -> Exposure -> ChannelMixer ->
 *    Pivot Contrast -> Lift/Gamma/Gain -> SMH/SplitToning -> Sat/Vibrance ->
 *    Active Tone Mapper -> Optional .cube 3D LUT (exact Tetrahedral lookup)`
 * into a `32×32×32` `RGBA16F` `Storage3DTexture`.
 *
 * Steady-state frames perform ZERO compute dispatches (`dirtyHash` match).
 * `P17_Present` samples the baked 3D LUT via EITHER:
 *  - Hardware Trilinear (`texture3DLevel`), OR
 *  - Exact 6-Tetrahedra 4-Vertex Barycentric Tetrahedral Interpolation (`lutInterpolation === 'tetrahedral'`).
 */
import {
  ClampToEdgeWrapping,
  HalfFloatType,
  LinearFilter,
  RGBAFormat,
  Storage3DTexture,
  Vector3,
  type WebGPURenderer,
} from 'three/webgpu';
import {
  Fn,
  If,
  StorageBufferAttribute,
  asComputeRenderer,
  clamp,
  disposeStorageAttributes,
  dot,
  exp2,
  float,
  floor,
  globalId,
  max,
  min,
  mix,
  pow,
  select,
  storage,
  storageTexture3D,
  texture3DLevel,
  uint,
  uniform,
  uvec3,
  vec3,
  vec4,
  type TslNode,
  type TslStorageAttribute,
  type TslUniform,
} from '../../platform/three/tsl.js';
import type { RendererConfig } from '../../contracts/index.js';
import {
  TONE_MAPPER_CODES,
  acescctNormToLinearTsl,
  computeBradfordWhiteBalanceMatrixCpu,
  evaluateToneMapperTsl,
  linearToAcescctNormTsl,
  type ToneMapperId,
} from './colorScience.js';
import {
  EXTERNAL_LUT_GPU_DIM,
  EXTERNAL_LUT_GPU_TEXELS,
  fillIdentityCubeLut33,
  packCubeLutToGpu33,
  parseCubeLut,
  type ParsedCubeLut,
} from './cubeLutParser.js';

export const BAKED_LUT_DIM = 32;

export interface ColorLutBakeStats {
  readonly lutSize: number;
  readonly bakeCount: number;
  readonly skippedSteadyFrames: number;
  readonly active: boolean;
  readonly interpolationMode: 'trilinear' | 'tetrahedral';
  readonly toneMapper: ToneMapperId;
  readonly externalLutLoaded: boolean;
  readonly externalLutTitle: string | null;
  readonly externalLutSourceSize: number | null;
  /** GPU compute probe readback of baked LUT at linear 0.18 mid-gray, pure red [2,0,0], pure blue [0,0,2]. */
  readonly probeMidGray: readonly [number, number, number];
  readonly probeRed2: readonly [number, number, number];
  readonly probeBlue2: readonly [number, number, number];
}

function makeLutStorage3D(): Storage3DTexture {
  const tex = new Storage3DTexture(BAKED_LUT_DIM, BAKED_LUT_DIM, BAKED_LUT_DIM);
  tex.type = HalfFloatType;
  tex.format = RGBAFormat;
  tex.minFilter = LinearFilter;
  tex.magFilter = LinearFilter;
  tex.wrapS = ClampToEdgeWrapping;
  tex.wrapT = ClampToEdgeWrapping;
  tex.wrapR = ClampToEdgeWrapping;
  tex.generateMipmaps = false;
  tex.name = 'P16h_BakedColorLut32';
  return tex;
}

function smoothstepScalarTsl(e0: TslNode, e1: TslNode, x: TslNode): TslNode {
  const t = clamp(x.sub(e0).div(max(e1.sub(e0), float(1e-5))), float(0), float(1));
  return t.mul(t).mul(float(3).sub(t.mul(2)));
}

export class ColorLutBakeSystem {
  readonly lut3d: Storage3DTexture;
  private readonly extLutArray: Float32Array;
  private readonly extLutAttr: TslStorageAttribute;
  private readonly probeAttr: TslStorageAttribute;
  private readonly bakeKernel: TslNode;
  private readonly probeKernel: TslNode;

  readonly uniforms: {
    readonly lutEnabled: TslUniform<number>;
    readonly tetrahedralMode: TslUniform<number>;
    readonly toneMapperCode: TslUniform<number>;
    readonly gradingOn: TslUniform<number>;
    readonly wbRow0: TslUniform<Vector3>;
    readonly wbRow1: TslUniform<Vector3>;
    readonly wbRow2: TslUniform<Vector3>;
    readonly exposureTrim: TslUniform<number>;
    readonly contrast: TslUniform<number>;
    readonly contrastPivot: TslUniform<number>;
    readonly saturation: TslUniform<number>;
    readonly vibrance: TslUniform<number>;
    readonly lift: TslUniform<Vector3>;
    readonly gamma: TslUniform<Vector3>;
    readonly gain: TslUniform<Vector3>;
    readonly shadowTint: TslUniform<Vector3>;
    readonly midtoneTint: TslUniform<Vector3>;
    readonly highlightTint: TslUniform<Vector3>;
    readonly splitToneBalance: TslUniform<number>;
    readonly mixerR: TslUniform<Vector3>;
    readonly mixerG: TslUniform<Vector3>;
    readonly mixerB: TslUniform<Vector3>;
    readonly extLutOn: TslUniform<number>;
    readonly extLutIntensity: TslUniform<number>;
  };

  private dirtyHash = '';
  private extRevision = 0;
  private externalLut: ParsedCubeLut | null = null;
  private bakeCount = 0;
  private skippedSteadyFrames = 0;
  private lastToneMapper: ToneMapperId = 'aces_fitted';
  private lastInterp: 'trilinear' | 'tetrahedral' = 'tetrahedral';
  private lastActive = false;

  constructor() {
    this.lut3d = makeLutStorage3D();
    this.extLutArray = fillIdentityCubeLut33();
    this.extLutAttr = new StorageBufferAttribute(this.extLutArray, 4, Float32Array);
    this.probeAttr = new StorageBufferAttribute(new Float32Array(12), 4, Float32Array);

    this.uniforms = {
      lutEnabled: uniform(0),
      tetrahedralMode: uniform(1),
      toneMapperCode: uniform(0),
      gradingOn: uniform(0),
      wbRow0: uniform(new Vector3(1, 0, 0)),
      wbRow1: uniform(new Vector3(0, 1, 0)),
      wbRow2: uniform(new Vector3(0, 0, 1)),
      exposureTrim: uniform(0),
      contrast: uniform(1),
      contrastPivot: uniform(0.18),
      saturation: uniform(1),
      vibrance: uniform(0),
      lift: uniform(new Vector3(0, 0, 0)),
      gamma: uniform(new Vector3(1, 1, 1)),
      gain: uniform(new Vector3(1, 1, 1)),
      shadowTint: uniform(new Vector3(1, 1, 1)),
      midtoneTint: uniform(new Vector3(1, 1, 1)),
      highlightTint: uniform(new Vector3(1, 1, 1)),
      splitToneBalance: uniform(0),
      mixerR: uniform(new Vector3(1, 0, 0)),
      mixerG: uniform(new Vector3(0, 1, 0)),
      mixerB: uniform(new Vector3(0, 0, 1)),
      extLutOn: uniform(0),
      extLutIntensity: uniform(1),
    };

    this.bakeKernel = this.buildBakeKernel();
    this.probeKernel = this.buildProbeKernel();
  }

  get hasExternalLut(): boolean {
    return this.externalLut !== null;
  }

  get externalLutMeta(): { readonly title: string; readonly size: number } | null {
    if (!this.externalLut) return null;
    return { title: this.externalLut.title, size: this.externalLut.size };
  }

  /**
   * Load and upload an Adobe/Resolve `.cube` 3D LUT string (`null` clears external LUT).
   * Marks the baked `32³` LUT dirty so `P16h_ColorLutBake` re-bakes on the next frame.
   */
  setExternalCubeLut(cubeText: string | null): { readonly title: string; readonly size: number } | null {
    if (cubeText === null) {
      this.externalLut = null;
      fillIdentityCubeLut33(this.extLutArray);
      this.extLutAttr.needsUpdate = true;
      this.extRevision += 1;
      this.dirtyHash = '';
      return null;
    }
    const parsed = parseCubeLut(cubeText);
    this.externalLut = parsed;
    packCubeLutToGpu33(parsed, this.extLutArray);
    this.extLutAttr.needsUpdate = true;
    this.extRevision += 1;
    this.dirtyHash = '';
    return { title: parsed.title, size: parsed.size };
  }

  /** Sync per-frame Domain B uniforms from `config.post` (always runs before P16h / P17). */
  syncConfig(post: RendererConfig['post']): { readonly shouldUseLut: boolean; readonly hash: string } {
    const u = this.uniforms;
    const shouldUseLut = post.colorGrading || this.externalLut !== null;
    this.lastActive = shouldUseLut;
    this.lastToneMapper = post.toneMapper;
    this.lastInterp = post.lutInterpolation;

    u.lutEnabled.value = shouldUseLut ? 1 : 0;
    u.tetrahedralMode.value = post.lutInterpolation === 'tetrahedral' ? 1 : 0;
    u.toneMapperCode.value = TONE_MAPPER_CODES[post.toneMapper];
    u.gradingOn.value = post.colorGrading ? 1 : 0;
    u.extLutOn.value = this.externalLut !== null ? 1 : 0;
    u.extLutIntensity.value = post.lutIntensity;

    const wb = computeBradfordWhiteBalanceMatrixCpu(post.whiteBalanceTemp, post.whiteBalanceTint);
    u.wbRow0.value.set(wb[0][0], wb[0][1], wb[0][2]);
    u.wbRow1.value.set(wb[1][0], wb[1][1], wb[1][2]);
    u.wbRow2.value.set(wb[2][0], wb[2][1], wb[2][2]);

    u.exposureTrim.value = post.gradingExposureTrim;
    u.contrast.value = post.contrast;
    u.contrastPivot.value = post.contrastPivot;
    u.saturation.value = post.saturation;
    u.vibrance.value = post.vibrance;
    u.lift.value.set(post.lift[0], post.lift[1], post.lift[2]);
    u.gamma.value.set(post.gamma[0], post.gamma[1], post.gamma[2]);
    u.gain.value.set(post.gain[0], post.gain[1], post.gain[2]);
    u.shadowTint.value.set(post.shadowTint[0], post.shadowTint[1], post.shadowTint[2]);
    u.midtoneTint.value.set(post.midtoneTint[0], post.midtoneTint[1], post.midtoneTint[2]);
    u.highlightTint.value.set(post.highlightTint[0], post.highlightTint[1], post.highlightTint[2]);
    u.splitToneBalance.value = post.splitToneBalance;
    u.mixerR.value.set(post.channelMixerR[0], post.channelMixerR[1], post.channelMixerR[2]);
    u.mixerG.value.set(post.channelMixerG[0], post.channelMixerG[1], post.channelMixerG[2]);
    u.mixerB.value.set(post.channelMixerB[0], post.channelMixerB[1], post.channelMixerB[2]);

    const hash = [
      post.toneMapper,
      post.colorGrading ? 1 : 0,
      post.whiteBalanceTemp.toFixed(1),
      post.whiteBalanceTint.toFixed(4),
      post.gradingExposureTrim.toFixed(4),
      post.contrast.toFixed(4),
      post.contrastPivot.toFixed(4),
      post.saturation.toFixed(4),
      post.vibrance.toFixed(4),
      post.lift.join(','),
      post.gamma.join(','),
      post.gain.join(','),
      post.shadowTint.join(','),
      post.midtoneTint.join(','),
      post.highlightTint.join(','),
      post.splitToneBalance.toFixed(4),
      post.channelMixerR.join(','),
      post.channelMixerG.join(','),
      post.channelMixerB.join(','),
      post.lutIntensity.toFixed(4),
      this.extRevision,
    ].join('|');

    return { shouldUseLut, hash };
  }

  /**
   * Execute the `P16h_ColorLutBake` `[4, 4, 4]` Compute dispatch ONLY when dirty.
   * Returns `true` if GPU bake ran this frame, `false` on zero-cost steady-state cache hit.
   */
  executeBakeIfDirty(renderer: WebGPURenderer, post: RendererConfig['post']): boolean {
    const { shouldUseLut, hash } = this.syncConfig(post);
    if (!shouldUseLut) return false;
    if (hash === this.dirtyHash) {
      this.skippedSteadyFrames += 1;
      return false;
    }
    const groups = Math.ceil(BAKED_LUT_DIM / 4);
    asComputeRenderer(renderer).compute(this.bakeKernel, [groups, groups, groups]);
    this.dirtyHash = hash;
    this.bakeCount += 1;
    return true;
  }

  /**
   * Build the Domain B output transform TSL node for `P17_Present`.
   * When `lutEnabled > 0.5`, performs a single 3D LUT lookup (hardware Trilinear OR
   * exact 4-vertex Tetrahedral barycentric interpolation); otherwise evaluates the
   * selected analytic Tone Mapper directly. Returns display-linear `[0, 1]` before OETF.
   */
  evaluateDomainBLinearTsl(linearRgb: TslNode): TslNode {
    const u = this.uniforms;
    return Fn(() => {
      const rgb = linearRgb.toVar();
      const outColor = vec3(0).toVar();

      If(u.lutEnabled.greaterThan(0.5), () => {
        const lutCoord = linearToAcescctNormTsl(rgb).toVar();
        const dim = BAKED_LUT_DIM;
        const halfTex = 0.5 / dim;
        const scaleTex = (dim - 1) / dim;

        If(u.tetrahedralMode.greaterThan(0.5), () => {
          // Exact 6-Tetrahedra 4-Vertex Barycentric Tetrahedral lookup along R=G=B diagonal
          const scaled = lutCoord.mul(dim - 1).toVar();
          const i0 = min(floor(scaled), vec3(dim - 1)).toVar();
          const i1 = min(i0.add(1), vec3(dim - 1)).toVar();
          const f = scaled.sub(i0).toVar();
          const fr = f.x;
          const fg = f.y;
          const fb = f.z;

          const pA = vec3(i0.x, i0.y, i0.z).toVar();
          const pB = vec3(i1.x, i1.y, i1.z).toVar();
          const w0 = float(0).toVar();
          const wA = float(0).toVar();
          const wB = float(0).toVar();
          const w1 = float(0).toVar();

          // Case 1 (r>=g>=b): A=(1,0,0), B=(1,1,0), w=(1-r, r-g, g-b, b)
          // Case 2 (r>=b>g):  A=(1,0,0), B=(1,0,1), w=(1-r, r-b, b-g, g)
          // Case 3 (b>r>=g):  A=(0,0,1), B=(1,0,1), w=(1-b, b-r, r-g, g)
          // Case 4 (b>g>r):   A=(0,0,1), B=(0,1,1), w=(1-b, b-g, g-r, r)
          // Case 5 (g>=b>r):  A=(0,1,0), B=(0,1,1), w=(1-g, g-b, b-r, r)
          // Case 6 (g>r>=b):  A=(0,1,0), B=(1,1,0), w=(1-g, g-r, r-b, b)
          If(fr.greaterThanEqual(fg), () => {
            If(fg.greaterThanEqual(fb), () => {
              pA.assign(vec3(i1.x, i0.y, i0.z));
              pB.assign(vec3(i1.x, i1.y, i0.z));
              w0.assign(float(1).sub(fr)); wA.assign(fr.sub(fg)); wB.assign(fg.sub(fb)); w1.assign(fb);
            }).Else(() => {
              If(fr.greaterThanEqual(fb), () => {
                pA.assign(vec3(i1.x, i0.y, i0.z));
                pB.assign(vec3(i1.x, i0.y, i1.z));
                w0.assign(float(1).sub(fr)); wA.assign(fr.sub(fb)); wB.assign(fb.sub(fg)); w1.assign(fg);
              }).Else(() => {
                pA.assign(vec3(i0.x, i0.y, i1.z));
                pB.assign(vec3(i1.x, i0.y, i1.z));
                w0.assign(float(1).sub(fb)); wA.assign(fb.sub(fr)); wB.assign(fr.sub(fg)); w1.assign(fg);
              });
            });
          }).Else(() => {
            If(fg.greaterThanEqual(fb), () => {
              If(fr.greaterThanEqual(fb), () => {
                pA.assign(vec3(i0.x, i1.y, i0.z));
                pB.assign(vec3(i1.x, i1.y, i0.z));
                w0.assign(float(1).sub(fg)); wA.assign(fg.sub(fr)); wB.assign(fr.sub(fb)); w1.assign(fb);
              }).Else(() => {
                pA.assign(vec3(i0.x, i1.y, i0.z));
                pB.assign(vec3(i0.x, i1.y, i1.z));
                w0.assign(float(1).sub(fg)); wA.assign(fg.sub(fb)); wB.assign(fb.sub(fr)); w1.assign(fr);
              });
            }).Else(() => {
              pA.assign(vec3(i0.x, i0.y, i1.z));
              pB.assign(vec3(i0.x, i1.y, i1.z));
              w0.assign(float(1).sub(fb)); wA.assign(fb.sub(fg)); wB.assign(fg.sub(fr)); w1.assign(fr);
            });
          });

          const c000 = texture3DLevel(this.lut3d, i0.add(0.5).div(dim), 0).rgb;
          const cA = texture3DLevel(this.lut3d, pA.add(0.5).div(dim), 0).rgb;
          const cB = texture3DLevel(this.lut3d, pB.add(0.5).div(dim), 0).rgb;
          const c111 = texture3DLevel(this.lut3d, i1.add(0.5).div(dim), 0).rgb;
          outColor.assign(clamp(c000.mul(w0).add(cA.mul(wA)).add(cB.mul(wB)).add(c111.mul(w1)), vec3(0), vec3(1)));
        }).Else(() => {
          // Hardware Trilinear lookup (exact texel-center remapping `(0.5 + u*(N-1)) / N`)
          const triUv = lutCoord.mul(scaleTex).add(halfTex);
          outColor.assign(clamp(texture3DLevel(this.lut3d, triUv, 0).rgb, vec3(0), vec3(1)));
        });
      }).Else(() => {
        outColor.assign(evaluateToneMapperTsl(rgb, u.toneMapperCode));
      });

      return outColor;
    })();
  }

  /** Async GPU readback probing 3 canonical points inside the baked `32³` `Storage3DTexture`. */
  async readStats(renderer: WebGPURenderer): Promise<ColorLutBakeStats> {
    const gpu = asComputeRenderer(renderer);
    let mid: [number, number, number] = [0, 0, 0];
    let red: [number, number, number] = [0, 0, 0];
    let blue: [number, number, number] = [0, 0, 0];
    if (this.bakeCount > 0) {
      await gpu.computeAsync(this.probeKernel, [1, 1, 1]);
      const buf = new Float32Array(await gpu.getArrayBufferAsync(this.probeAttr));
      mid = [buf[0] ?? 0, buf[1] ?? 0, buf[2] ?? 0];
      red = [buf[4] ?? 0, buf[5] ?? 0, buf[6] ?? 0];
      blue = [buf[8] ?? 0, buf[9] ?? 0, buf[10] ?? 0];
    }
    return {
      lutSize: BAKED_LUT_DIM,
      bakeCount: this.bakeCount,
      skippedSteadyFrames: this.skippedSteadyFrames,
      active: this.lastActive,
      interpolationMode: this.lastInterp,
      toneMapper: this.lastToneMapper,
      externalLutLoaded: this.externalLut !== null,
      externalLutTitle: this.externalLut?.title ?? null,
      externalLutSourceSize: this.externalLut?.size ?? null,
      probeMidGray: mid,
      probeRed2: red,
      probeBlue2: blue,
    };
  }

  dispose(renderer?: WebGPURenderer): void {
    this.lut3d.dispose();
    disposeStorageAttributes(renderer, [this.extLutAttr, this.probeAttr]);
  }

  private buildBakeKernel(): TslNode {
    const outTex = storageTexture3D(this.lut3d).toWriteOnly();
    const extRead = storage(this.extLutAttr, 'vec4', EXTERNAL_LUT_GPU_TEXELS).toReadOnly();
    const u = this.uniforms;
    const extDim = EXTERNAL_LUT_GPU_DIM;

    const sampleExtVertex = (rx: TslNode, gy: TslNode, bz: TslNode): TslNode => {
      const idx = uint(bz.mul(extDim).add(gy).mul(extDim).add(rx));
      return extRead.element(idx).rgb;
    };

    return Fn(() => {
      const x = globalId.x;
      const y = globalId.y;
      const z = globalId.z;
      If(
        x.lessThan(uint(BAKED_LUT_DIM))
          .and(y.lessThan(uint(BAKED_LUT_DIM)))
          .and(z.lessThan(uint(BAKED_LUT_DIM))),
        () => {
          const normCoord = vec3(float(x), float(y), float(z)).div(float(BAKED_LUT_DIM - 1));
          const linIn = acescctNormToLinearTsl(normCoord);

          // Parametric Color Grading (only applied when gradingOn > 0.5)
          const wbRgb = max(
            vec3(dot(linIn, u.wbRow0), dot(linIn, u.wbRow1), dot(linIn, u.wbRow2)),
            vec3(0),
          );
          const expRgb = wbRgb.mul(exp2(u.exposureTrim));
          const mixRgb = max(
            vec3(dot(expRgb, u.mixerR), dot(expRgb, u.mixerG), dot(expRgb, u.mixerB)),
            vec3(0),
          );
          const pivot = max(u.contrastPivot, float(0.01));
          const contrastRgb = pow(max(mixRgb.div(pivot), vec3(0)), vec3(u.contrast)).mul(pivot);
          const lggRgb = pow(
            max(contrastRgb.mul(u.gain).add(u.lift), vec3(0)),
            vec3(1).div(max(u.gamma, vec3(0.1))),
          );

          const luma1 = dot(lggRgb, vec3(0.2126, 0.7152, 0.0722));
          const bal = clamp(u.splitToneBalance, float(-1), float(1)).mul(0.2);
          const wShadow = float(1).sub(smoothstepScalarTsl(float(0), max(float(0.05), bal.add(0.35)), luma1));
          const wHigh = smoothstepScalarTsl(max(float(0.05), bal.add(0.25)), float(0.95), luma1);
          const wMid = max(float(0), float(1).sub(wShadow).sub(wHigh));
          const smhTint = u.shadowTint.mul(wShadow).add(u.midtoneTint.mul(wMid)).add(u.highlightTint.mul(wHigh));
          const smhRgb = lggRgb.mul(smhTint);

          const luma2 = dot(smhRgb, vec3(0.2126, 0.7152, 0.0722));
          const maxC = max(smhRgb.r, max(smhRgb.g, smhRgb.b));
          const minC = min(smhRgb.r, min(smhRgb.g, smhRgb.b));
          const chroma = select(maxC.greaterThan(1e-5), maxC.sub(minC).div(max(maxC, float(1e-5))), float(0));
          const effSat = max(float(0), u.saturation.add(u.vibrance.mul(float(1).sub(chroma))));
          const gradedRgb = max(mix(vec3(luma2), smhRgb, effSat), vec3(0));

          const preTm = select(u.gradingOn.greaterThan(0.5), gradedRgb, linIn);

          // Single Domain B Tone Mapper
          const tmLin = evaluateToneMapperTsl(preTm, u.toneMapperCode);

          // Optional Adobe/Resolve .cube 3D LUT in display-encoded sRGB [0, 1]
          const srgbIn = pow(clamp(tmLin, vec3(0), vec3(1)), vec3(1 / 2.2));
          const eScaled = srgbIn.mul(extDim - 1);
          const e0 = min(floor(eScaled), vec3(extDim - 1));
          const e1 = min(e0.add(1), vec3(extDim - 1));
          const ef = eScaled.sub(e0);
          const r0 = uint(e0.x); const g0 = uint(e0.y); const b0 = uint(e0.z);
          const r1 = uint(e1.x); const g1 = uint(e1.y); const b1 = uint(e1.z);

          // Exact 6-tetrahedra evaluation of external .cube LUT
          const erGeG = ef.x.greaterThanEqual(ef.y);
          const egGeB = ef.y.greaterThanEqual(ef.z);
          const erGeB = ef.x.greaterThanEqual(ef.z);
          const c000 = sampleExtVertex(r0, g0, b0);
          const c111 = sampleExtVertex(r1, g1, b1);

          const eAx = select(erGeG, select(egGeB.or(erGeB), r1, r0), r0);
          const eAy = select(erGeG, g0, select(egGeB, g1, g0));
          const eAz = select(erGeG, select(egGeB.or(erGeB), b0, b1), select(egGeB, b0, b1));
          const eBx = select(erGeG, r1, select(erGeB, r1, r0));
          const eBy = select(erGeG, select(egGeB, g1, g0), g1);
          const eBz = select(erGeG, select(egGeB, b0, b1), select(erGeB, b0, b1));
          const cA = sampleExtVertex(eAx, eAy, eAz);
          const cB = sampleExtVertex(eBx, eBy, eBz);

          const ew0 = select(
            erGeG,
            select(egGeB.or(erGeB), float(1).sub(ef.x), float(1).sub(ef.z)),
            select(egGeB, float(1).sub(ef.y), float(1).sub(ef.z)),
          );
          const ewA = select(
            erGeG,
            select(egGeB, ef.x.sub(ef.y), select(erGeB, ef.x.sub(ef.z), ef.z.sub(ef.x))),
            select(egGeB, select(erGeB, ef.y.sub(ef.x), ef.y.sub(ef.z)), ef.z.sub(ef.y)),
          );
          const ewB = select(
            erGeG,
            select(egGeB, ef.y.sub(ef.z), select(erGeB, ef.z.sub(ef.y), ef.x.sub(ef.y))),
            select(egGeB, select(erGeB, ef.x.sub(ef.z), ef.z.sub(ef.x)), ef.y.sub(ef.x)),
          );
          const ew1 = select(
            erGeG,
            select(egGeB, ef.z, ef.y),
            select(egGeB, select(erGeB, ef.z, ef.x), ef.x),
          );

          const extSrgb = clamp(c000.mul(ew0).add(cA.mul(ewA)).add(cB.mul(ewB)).add(c111.mul(ew1)), vec3(0), vec3(1));
          const extLin = pow(extSrgb, vec3(2.2));
          const finalLin = mix(tmLin, extLin, u.extLutOn.mul(u.extLutIntensity));

          outTex.store(uvec3(x, y, z), vec4(clamp(finalLin, vec3(0), vec3(1)), float(1)));
        },
      );
    })().computeKernel([4, 4, 4]);
  }

  private buildProbeKernel(): TslNode {
    const outBuf = storage(this.probeAttr, 'vec4', 3);
    return Fn(() => {
      If(globalId.x.equal(uint(0)), () => {
        const s0 = this.evaluateDomainBLinearTsl(vec3(0.18, 0.18, 0.18));
        const s1 = this.evaluateDomainBLinearTsl(vec3(2.0, 0.0, 0.0));
        const s2 = this.evaluateDomainBLinearTsl(vec3(0.0, 0.0, 2.0));
        outBuf.element(uint(0)).assign(vec4(s0, float(1)));
        outBuf.element(uint(1)).assign(vec4(s1, float(1)));
        outBuf.element(uint(2)).assign(vec4(s2, float(1)));
      });
    })().computeKernel([1, 1, 1]);
  }
}
