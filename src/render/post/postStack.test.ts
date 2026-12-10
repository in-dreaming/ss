import { describe, expect, it } from 'vitest';
import {
  DEFAULT_RENDERER_CONFIG,
  FEATURE_MATRIX_P1,
  applyScientificNeutralPost,
  isScientificNeutralPost,
  parseConfig,
} from '../../contracts/index.js';
import { DEFERRED_LOCAL_SIGNALS, DEFERRED_SIGNAL_FALLBACKS } from '../pipelines/deferredScreenSpace.js';
import { DEFERRED_PASSES } from '../pipelines/passSpecs.js';
import { RenderGraph, validateCompiledPlan } from '../graph/RenderGraph.js';
import { classifyPassToLogicGroup } from '../graph/gpuTimestamps.js';
import {
  acescctNormToLinearScalarCpu,
  computeBradfordWhiteBalanceMatrixCpu,
  evaluateColorGradingCpu,
  evaluateToneMapperCpu,
  extractColorGradingParams,
  linearToAcescctNormScalarCpu,
  linearToDisplayOetfCpu,
  type ToneMapperId,
} from './colorScience.js';
import {
  EXTERNAL_LUT_GPU_DIM,
  EXTERNAL_LUT_GPU_TEXELS,
  generateCubeLutText,
  packCubeLutToGpu33,
  parseCubeLut,
  sampleCubeLutTetrahedralCpu,
} from './cubeLutParser.js';
import {
  autoExposureCenterWeightCpu,
  createProceduralLensDirtTexture,
  halationPrefilterCpu,
  mertensLocalGainCpu,
  polygonalApertureScaleCpu,
  scatterBloomCombineCpu,
} from './domainAPost.js';
import {
  bayer4x4ThresholdCpu,
  brownConradyDistortUvCpu,
  casSharpenCpu,
  createSmaaAreaTexture,
  createSmaaSearchTexture,
  physicalCos4VignetteCpu,
  smaaOrthogonalAreaCpu,
  triangularPdfNoiseCpu,
} from './smaaLuts.js';
import { POST_PRESETS, applyPostPreset } from './postPresets.js';

function makeDeferredGraph(): RenderGraph {
  return new RenderGraph('deferred_screen_space', DEFERRED_PASSES, {
    localSignals: [...DEFERRED_LOCAL_SIGNALS],
    signalFallbacks: DEFERRED_SIGNAL_FALLBACKS,
  });
}

describe('Chapter 13 — Modular 3-Domain PostProcessStack (§13.1–§13.5)', () => {
  describe('§13.1 Three-domain RenderGraph contracts, pruning & presets', () => {
    it('passes static validation, prunes all 14 post passes to 0 cost when neutral, and keeps outputTransformCount === 1', () => {
      const g = makeDeferredGraph();
      expect(g.validate()).toEqual([]);

      const neutral = applyScientificNeutralPost(DEFAULT_RENDERER_CONFIG);
      expect(isScientificNeutralPost(neutral)).toBe(true);
      const offPlan = g.compile(neutral, { matrix: FEATURE_MATRIX_P1 });
      expect(validateCompiledPlan(offPlan)).toEqual([]);
      expect(offPlan.outputTransformPassIds).toEqual(['P17_Present']);

      const postPassIds = [
        'P16a_AutoExposure', 'P16b_MotionBlur', 'P16c_DepthOfField', 'P16d_PostCompose',
        'P16e_LensFlare', 'P16f_Halation', 'P16g_LocalToneMap', 'P16h_ColorLutBake',
        'P17a_Sharpen', 'P17b_Smaa', 'P17c_LensOptics', 'P17d_Stylized', 'P17e_DisplayFinish',
        'P18b_ColorScopes',
      ];
      for (const id of postPassIds) {
        expect(offPlan.passes.some((p) => p.id === id), `${id} should be pruned when off`).toBe(false);
        expect(classifyPassToLogicGroup(id, 'post')).toBe('TAA+Post');
      }
    });

    it('orders Domain A (P16a-h) < Domain B (P17_Present) < Domain C (P17a-e, P18b) when ALL features are ON', () => {
      const g = makeDeferredGraph();
      const allOn = parseConfig({
        ...DEFAULT_RENDERER_CONFIG,
        post: {
          ...DEFAULT_RENDERER_CONFIG.post,
          autoExposure: true,
          motionBlur: true,
          depthOfField: true,
          bloom: true,
          lensFlare: true,
          anamorphicStreak: true,
          starburst: true,
          halation: true,
          localToneMap: true,
          colorGrading: true,
          toneMapper: 'agx_punchy',
          sharpen: true,
          smaa: true,
          lensDistortion: true,
          chromaticAberration: true,
          vignette: true,
          filmGrain: true,
          dithering: true,
          outline: true,
          kuwahara: true,
          retro: true,
          colorScopes: 'all',
        },
      });
      expect(isScientificNeutralPost(allOn)).toBe(false);
      const compiled = g.compile(allOn, { matrix: FEATURE_MATRIX_P1 });
      expect(validateCompiledPlan(compiled)).toEqual([]);
      expect(compiled.outputTransformPassIds).toEqual(['P17_Present']);

      const ord = (id: string): number => {
        const p = compiled.passes.find((entry) => entry.id === id);
        expect(p, `missing active pass ${id}`).toBeDefined();
        return p!.order;
      };
      // Domain A strict chain
      expect(ord('P16b_MotionBlur')).toBeLessThan(ord('P16c_DepthOfField'));
      expect(ord('P16c_DepthOfField')).toBeLessThan(ord('P16d_PostCompose'));
      expect(ord('P16d_PostCompose')).toBeLessThan(ord('P16e_LensFlare'));
      expect(ord('P16e_LensFlare')).toBeLessThan(ord('P16f_Halation'));
      expect(ord('P16f_Halation')).toBeLessThan(ord('P16g_LocalToneMap'));
      expect(ord('P16g_LocalToneMap')).toBeLessThan(ord('P17_Present'));
      expect(ord('P16h_ColorLutBake')).toBeLessThan(ord('P17_Present'));
      // Domain B -> Domain C strict chain
      expect(ord('P17_Present')).toBeLessThan(ord('P17a_Sharpen'));
      expect(ord('P17a_Sharpen')).toBeLessThan(ord('P17b_Smaa'));
      expect(ord('P17b_Smaa')).toBeLessThan(ord('P17c_LensOptics'));
      expect(ord('P17c_LensOptics')).toBeLessThan(ord('P17d_Stylized'));
      expect(ord('P17d_Stylized')).toBeLessThan(ord('P17e_DisplayFinish'));
      expect(ord('P17e_DisplayFinish')).toBeLessThan(ord('P18b_ColorScopes'));
      expect(ord('P18b_ColorScopes')).toBeLessThan(ord('P18_Metrics'));
    });

    it('validates all 5 canonical §13.5.2 Post presets cleanly under strict schemaVersion 4', () => {
      const g = makeDeferredGraph();
      expect(POST_PRESETS.length).toBe(5);
      for (const preset of POST_PRESETS) {
        const cfg = applyPostPreset(DEFAULT_RENDERER_CONFIG, preset.id);
        expect(parseConfig(cfg)).toEqual(cfg);
        expect(cfg.schemaVersion).toBe(4);
        expect(cfg.post.outputTransformCount).toBe(1);
        const plan = g.compile(cfg, { matrix: FEATURE_MATRIX_P1 });
        expect(validateCompiledPlan(plan)).toEqual([]);
        expect(plan.outputTransformPassIds).toEqual(['P17_Present']);
        if (preset.id === 'scientific_neutral') {
          expect(isScientificNeutralPost(cfg)).toBe(true);
        } else {
          expect(isScientificNeutralPost(cfg)).toBe(false);
        }
      }
    });
  });

  describe('§13.2 Domain A optical physics oracles', () => {
    it('weights center pixels higher in center-weighted AE metering and preserves uniform mode', () => {
      const centerW = autoExposureCenterWeightCpu(0.5, 0.5, true);
      const cornerW = autoExposureCenterWeightCpu(0.0, 0.0, true);
      expect(centerW).toBeGreaterThan(cornerW * 4);
      expect(autoExposureCenterWeightCpu(0.5, 0.5, false)).toBe(1);
      expect(autoExposureCenterWeightCpu(0.0, 0.0, false)).toBe(1);
    });

    it('modulates polygonal aperture blades (6/7/8) cleanly and conserves energy in scatter bloom', () => {
      expect(polygonalApertureScaleCpu(0.3, 0)).toBe(1);
      const hexCorner = polygonalApertureScaleCpu(0, 6);
      const hexFlat = polygonalApertureScaleCpu(Math.PI / 6, 6);
      expect(hexFlat).toBeCloseTo(Math.cos(Math.PI / 6), 5);
      expect(hexCorner).toBeCloseTo(1.0, 5);

      const base = [0.6, 0.4, 0.2] as const;
      const same = scatterBloomCombineCpu(base, base, 0.35);
      expect(same[0]).toBeCloseTo(base[0], 10);
      expect(same[1]).toBeCloseTo(base[1], 10);
      expect(same[2]).toBeCloseTo(base[2], 10);
    });

    it('creates deterministic procedural Lens Dirt, asymmetric RGB Halation, and Mertens local gain', () => {
      const dirtA = createProceduralLensDirtTexture(64);
      const dirtB = createProceduralLensDirtTexture(64);
      expect(dirtA.image.data).toEqual(dirtB.image.data);
      const bytes = dirtA.image.data as Uint8Array;
      let nonZero = 0;
      for (let i = 0; i < bytes.length; i += 4) {
        if ((bytes[i] ?? 0) > 5) nonZero += 1;
      }
      expect(nonZero).toBeGreaterThan(64);
      dirtA.dispose();
      dirtB.dispose();

      // Physical Halation: Red >> Green >> Blue above threshold, strictly zero below threshold
      expect(halationPrefilterCpu([0.5, 0.5, 0.5], 1.2)).toEqual([0, 0, 0]);
      const hal = halationPrefilterCpu([4.0, 4.0, 4.0], 1.0);
      expect(hal[0]).toBeGreaterThan(hal[1] * 2.5);
      expect(hal[1]).toBeGreaterThan(hal[2] * 5.0);

      // Mertens Local Tone Map lifts dark shadows and compresses extreme highlights
      const darkGain = mertensLocalGainCpu([0.04, 0.04, 0.04], 2.0, 0.8);
      const brightGain = mertensLocalGainCpu([8.0, 8.0, 8.0], 2.0, 0.8);
      expect(darkGain).toBeGreaterThan(1.3);
      expect(brightGain).toBeLessThan(0.75);
    });
  });

  describe('§13.3 Domain B Tone Mappers, ACEScct, Bradford WB, Grading & .cube 3D LUT', () => {
    it('evaluates all 7 Tone Mappers monotonically inside [0, 1] with AgX highlight desaturation and PBR Neutral fidelity', () => {
      const modes: readonly ToneMapperId[] = [
        'aces_fitted', 'agx', 'agx_punchy', 'pbr_neutral', 'gt_uchimura', 'reinhard_extended', 'linear_clamp',
      ];
      for (const mode of modes) {
        const black = evaluateToneMapperCpu([0, 0, 0], mode);
        const mid = evaluateToneMapperCpu([0.18, 0.18, 0.18], mode);
        const high = evaluateToneMapperCpu([4.0, 4.0, 4.0], mode);
        const peak = evaluateToneMapperCpu([25.0, 25.0, 25.0], mode);
        expect(black[0], `${mode} black`).toBeGreaterThanOrEqual(0);
        expect(black[0], `${mode} black <= 0.02`).toBeLessThan(0.02);
        expect(mid[0], `${mode} mid > black`).toBeGreaterThan(black[0]);
        expect(high[0], `${mode} high > mid`).toBeGreaterThan(mid[0]);
        expect(peak[0], `${mode} peak <= 1`).toBeLessThanOrEqual(1.0);
      }

      // Khronos PBR Neutral preserves mid-tone chroma hue without shift below startCompression (0.76)
      const pbrRed = evaluateToneMapperCpu([0.5, 0.15, 0.10], 'pbr_neutral');
      expect(pbrRed[0]).toBeCloseTo(0.46, 2);
      expect(pbrRed[1]).toBeCloseTo(0.11, 2);

      // AgX smoothly desaturates ultra-bright pure blue [0, 0, 12] toward white (non-zero R & G inset)
      // whereas pure per-channel ACES clamps R=0, G=0 completely!
      const acesBrightBlue = evaluateToneMapperCpu([0, 0, 12], 'aces_fitted');
      const agxBrightBlue = evaluateToneMapperCpu([0, 0, 12], 'agx');
      expect(acesBrightBlue[0]).toBe(0);
      expect(agxBrightBlue[2]).toBeGreaterThan(agxBrightBlue[0]);
      expect(agxBrightBlue[0]).toBeGreaterThan(0.05);
      expect(agxBrightBlue[1]).toBeGreaterThan(0.05);
      expect(linearToDisplayOetfCpu([1, 0, 0.25])[0]).toBeCloseTo(1, 6);
    });

    it('roundtrips ACEScct log codec accurately and preserves identity grading / Bradford 6500K WB', () => {
      for (const lin of [0, 0.001, 0.0078125, 0.18, 1.0, 8.5, 64.0, 180.0]) {
        const u = linearToAcescctNormScalarCpu(lin);
        expect(u).toBeGreaterThanOrEqual(0);
        expect(u).toBeLessThanOrEqual(1);
        const back = acescctNormToLinearScalarCpu(u);
        expect(Math.abs(back - lin)).toBeLessThan(Math.max(1e-6, lin * 1e-6));
      }

      const idWb = computeBradfordWhiteBalanceMatrixCpu(6500, 0);
      expect(idWb[0][0]).toBeCloseTo(1, 10);
      expect(idWb[1][1]).toBeCloseTo(1, 10);
      expect(idWb[2][2]).toBeCloseTo(1, 10);

      // Warmer Kelvin (> 6500K) warms white [1,1,1] (R > B); cooler (< 6500K) cools white (B > R)
      const warmMat = computeBradfordWhiteBalanceMatrixCpu(9000, 0);
      const warmW = [
        warmMat[0][0] + warmMat[0][1] + warmMat[0][2],
        warmMat[1][0] + warmMat[1][1] + warmMat[1][2],
        warmMat[2][0] + warmMat[2][1] + warmMat[2][2],
      ];
      expect(warmW[0]!).toBeGreaterThan(warmW[2]! * 1.15);

      const coolMat = computeBradfordWhiteBalanceMatrixCpu(3800, 0);
      const coolW = [
        coolMat[0][0] + coolMat[0][1] + coolMat[0][2],
        coolMat[1][0] + coolMat[1][1] + coolMat[1][2],
        coolMat[2][0] + coolMat[2][1] + coolMat[2][2],
      ];
      expect(coolW[2]!).toBeGreaterThan(coolW[0]! * 1.15);

      // Default grading parameters are exact identity
      const neutralParams = extractColorGradingParams(DEFAULT_RENDERER_CONFIG.post);
      const sample = [0.42, 0.19, 0.77] as const;
      const graded = evaluateColorGradingCpu(sample, neutralParams);
      expect(graded[0]).toBeCloseTo(sample[0], 6);
      expect(graded[1]).toBeCloseTo(sample[1], 6);
      expect(graded[2]).toBeCloseTo(sample[2], 6);
    });

    it('parses 17³ and 33³ Adobe/Resolve .cube LUTs, packs to GPU 33³, and interpolates tetrahedrally on all 6 simplices', () => {
      const idText17 = generateCubeLutText('Identity 17', 17, (r, g, b) => [r, g, b]);
      const parsed17 = parseCubeLut(idText17);
      expect(parsed17.title).toBe('Identity 17');
      expect(parsed17.size).toBe(17);

      // Test all 6 simplex orderings of (r, g, b) on identity LUT -> exact identity!
      const probes: readonly (readonly [number, number, number])[] = [
        [0.82, 0.51, 0.19], // r > g > b
        [0.82, 0.19, 0.51], // r > b > g
        [0.51, 0.19, 0.82], // b > r > g
        [0.19, 0.51, 0.82], // b > g > r
        [0.19, 0.82, 0.51], // g > b > r
        [0.51, 0.82, 0.19], // g > r > b
        [0.43, 0.43, 0.43], // exact achromatic gray diagonal
      ];
      for (const p of probes) {
        const out = sampleCubeLutTetrahedralCpu(parsed17, p);
        expect(out[0]).toBeCloseTo(p[0], 5);
        expect(out[1]).toBeCloseTo(p[1], 5);
        expect(out[2]).toBeCloseTo(p[2], 5);
      }

      // Non-trivial stylized 33³ .cube LUT (warm sepia channel swap)
      const warmText33 = generateCubeLutText('Warm Film', 33, (r, g, b) => [
        Math.min(1, r * 1.12 + 0.03),
        g * 0.96,
        b * 0.78,
      ]);
      const parsed33 = parseCubeLut(warmText33);
      expect(parsed33.size).toBe(33);
      const packed = packCubeLutToGpu33(parsed33);
      expect(packed.length).toBe(EXTERNAL_LUT_GPU_TEXELS * 4);
      expect(EXTERNAL_LUT_GPU_DIM).toBe(33);

      // Rejects malformed / 1D .cube files cleanly
      expect(() => parseCubeLut('LUT_1D_SIZE 32\n0 0 0')).toThrow(/1D/);
      expect(() => parseCubeLut('LUT_3D_SIZE 17\n0 0 0\n')).toThrow(/Expected 4913/);
    });
  });

  describe('§13.4 Domain C oracles (CAS, SMAA AreaTex/SearchTex, Brown-Conrady, Cos^4, Dither)', () => {
    it('keeps FidelityFX CAS strictly inside neighborhood bounds (zero halo ringing)', () => {
      // High-contrast step edge [0, 1] -> CAS must NEVER overshoot > 1 or undershoot < 0
      const sharp = casSharpenCpu([0.9, 0.9, 0.9], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0], 1.0);
      expect(sharp[0]).toBeGreaterThanOrEqual(0);
      expect(sharp[0]).toBeLessThanOrEqual(1);
      // Isolated peak cannot overshoot above local neighborhood max (strict zero ringing!)
      const peakClamped = casSharpenCpu([0.62, 0.62, 0.62], [0.45, 0.45, 0.45], [0.45, 0.45, 0.45], [0.45, 0.45, 0.45], [0.45, 0.45, 0.45], 0.8);
      expect(peakClamped[0]).toBeCloseTo(0.62, 6);
      // Interior contrast edge gets crisp contrast lift strictly inside [localMin, localMax]
      const interiorLift = casSharpenCpu([0.62, 0.62, 0.62], [0.40, 0.40, 0.40], [0.40, 0.40, 0.40], [0.40, 0.40, 0.40], [0.85, 0.85, 0.85], 0.8);
      expect(interiorLift[0]).toBeGreaterThan(0.62);
      expect(interiorLift[0]).toBeLessThanOrEqual(0.85);
    });

    it('generates valid SMAA AreaTex & SearchTex with exact geometric edge weights and odd/even symmetry', () => {
      // Straight edge (0,0) -> zero blend; Z-edge (1,3) -> non-zero symmetric weights <= 0.5
      expect(smaaOrthogonalAreaCpu(0, 0, 2, 2)).toEqual([0, 0]);
      const zCorner = smaaOrthogonalAreaCpu(1, 3, 0, 4);
      expect(zCorner[0]).toBeGreaterThan(0.2);
      expect(zCorner[0]).toBeLessThanOrEqual(0.5);

      // Exact left/right L-shape mirror symmetry across both even and odd segment lengths
      for (const [l, r] of [[0, 3], [1, 1], [1, 2], [2, 4]] as const) {
        const leftL = smaaOrthogonalAreaCpu(1, 0, l, r);
        const rightL = smaaOrthogonalAreaCpu(0, 1, r, l);
        expect(leftL[0]).toBeCloseTo(rightL[0], 6);
        expect(leftL[1]).toBeCloseTo(rightL[1], 6);
      }
      // Midpoint of odd 3-pixel L-shape (l=1, r=1) integrates fractional half-pixel overlap
      expect(smaaOrthogonalAreaCpu(1, 0, 1, 1)[0]).toBeGreaterThan(0.03);

      const areaTex = createSmaaAreaTexture();
      const searchTex = createSmaaSearchTexture();
      expect(areaTex.image.width).toBe(80);
      expect(areaTex.image.height).toBe(80);
      expect(searchTex.image.width).toBe(66);
      expect(searchTex.image.height).toBe(33);

      // SearchTex exact same-axis decoding: (0,0)->0, (0,1)->0 (never jumps gap!), (1,0)->1, (1,1)->2
      const sData = searchTex.image.data as Uint8Array;
      const sampleSearch = (eNear: number, eFar: number, rightHalf: number): number => {
        const x = rightHalf * 33 + Math.round(eNear * 32);
        const y = Math.round(eFar * 32);
        return Math.round(((sData[(y * 66 + x) * 4] ?? 0) / 255) * 2);
      };
      for (const half of [0, 1]) {
        expect(sampleSearch(0, 0, half)).toBe(0);
        expect(sampleSearch(0, 1, half)).toBe(0);
        expect(sampleSearch(1, 0, half)).toBe(1);
        expect(sampleSearch(1, 1, half)).toBe(2);
      }

      areaTex.dispose();
      searchTex.dispose();
    });

    it('enforces static T14 SourceRadiance decoupling (no post:ImportanceFeedback upstream of P06_Source) and AgX Punchy post-outset contrast', () => {
      const svPass = DEFERRED_PASSES.find((p) => p.id === 'P04f_SharedVisibility');
      expect(svPass).toBeDefined();
      expect(svPass?.historyReads ?? []).not.toContain('post:ImportanceFeedback');

      // AgX Punchy applies power 1.35 + Rec.709 saturation 1.4 AFTER AgX outset:
      // darker mid-shadows & higher chroma saturation than base AgX
      const agxMid = evaluateToneMapperCpu([0.18, 0.12, 0.08], 'agx');
      const punchyMid = evaluateToneMapperCpu([0.18, 0.12, 0.08], 'agx_punchy');
      const chroma = (c: readonly [number, number, number]) => Math.max(...c) - Math.min(...c);
      expect(punchyMid[0]).toBeLessThan(agxMid[0]);
      expect(chroma(punchyMid) / Math.max(punchyMid[0], 1e-4)).toBeGreaterThan(
        chroma(agxMid) / Math.max(agxMid[0], 1e-4),
      );
    });

    it('keeps Brown-Conrady auto-zoom strictly inside [0,1]^2 and verifies Cos^4 vignette & Triangular Blue-Noise', () => {
      for (const k1 of [0.25, -0.25, 0.4]) {
        for (const [u, v] of [[0, 0], [1, 0], [0, 1], [1, 1], [0.5, 0], [0.5, 0.5]] as const) {
          const [du, dv] = brownConradyDistortUvCpu(u, v, k1, 0.04, true);
          expect(du).toBeGreaterThanOrEqual(-1e-6);
          expect(du).toBeLessThanOrEqual(1 + 1e-6);
          expect(dv).toBeGreaterThanOrEqual(-1e-6);
          expect(dv).toBeLessThanOrEqual(1 + 1e-6);
        }
      }
      // Center pixel invariant
      expect(brownConradyDistortUvCpu(0.5, 0.5, 0.3, 0.05, true)).toEqual([0.5, 0.5]);

      // Physical cos^4 vignette: exact 1.0 at center, strictly darker at corners
      expect(physicalCos4VignetteCpu(0.5, 0.5, 0.5, 16 / 9, 1.0)).toBeCloseTo(1.0, 10);
      expect(physicalCos4VignetteCpu(0.0, 0.0, 0.5, 16 / 9, 1.0)).toBeLessThan(0.5);

      // Triangular-PDF noise symmetric around 0 in [-1, 1]
      expect(triangularPdfNoiseCpu(0)).toBeCloseTo(-1, 6);
      expect(triangularPdfNoiseCpu(0.5)).toBeCloseTo(0, 6);
      expect(triangularPdfNoiseCpu(1)).toBeCloseTo(1, 6);

      // 4×4 Bayer matrix has 16 unique values in (0, 1)
      const vals = new Set<number>();
      for (let y = 0; y < 4; y += 1) {
        for (let x = 0; x < 4; x += 1) {
          const t = bayer4x4ThresholdCpu(x, y);
          expect(t).toBeGreaterThan(0);
          expect(t).toBeLessThan(1);
          vals.add(Math.round(t * 10000));
        }
      }
      expect(vals.size).toBe(16);
    });
  });
});
