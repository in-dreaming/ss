/**
 * §13.5.2 — Canonical One-Click PostProcess Stack Presets.
 *
 * Five curated presets spanning scientific accuracy, filmic cinema,
 * anamorphic sci-fi neon, neutral PBR material evaluation, and architectural
 * NPR line-art. Every preset produces a strictly validated `RendererConfig`
 * preserving `schemaVersion: 4` and `outputTransformCount: 1`.
 */
import {
  DEFAULT_RENDERER_CONFIG,
  applyScientificNeutralPost,
  type RendererConfig,
} from '../../contracts/index.js';

export type PostPresetId =
  | 'scientific_neutral'
  | 'cinematic_filmic'
  | 'anamorphic_neon'
  | 'clean_hdr_showcase'
  | 'architectural_outline';

export interface PostPresetMeta {
  readonly id: PostPresetId;
  readonly label: string;
  readonly description: string;
}

export const POST_PRESETS: readonly PostPresetMeta[] = [
  {
    id: 'scientific_neutral',
    label: 'Scientific Neutral',
    description: 'Zero artistic/optical post-processing, canonical ACES Fitted single output transform for numerical & ABBA benchmarking.',
  },
  {
    id: 'cinematic_filmic',
    label: 'Cinematic Filmic (AgX + Halation + Grain)',
    description: 'AgX Punchy filmic curve, subtle scatter Bloom + physical RGB Film Halation, warm/cool Split Toning, physical cos^4 Vignette, Silver-Halide Film Grain & Blue-Noise Dithering.',
  },
  {
    id: 'anamorphic_neon',
    label: 'Anamorphic Neon',
    description: 'AgX + high-energy Bloom & Lens Dirt + Cyan Anamorphic Horizontal Streaks + Polygonal Lens Flare + 6-blade Starburst + Spectral Chromatic Aberration + CAS.',
  },
  {
    id: 'clean_hdr_showcase',
    label: 'Clean HDR Showcase (PBR Neutral)',
    description: 'Khronos PBR Neutral hue-preserving tone mapper + gentle Local Tone Mapping + subtle Scatter Bloom + SMAA 1x + CAS Sharpening + Blue-Noise Dithering.',
  },
  {
    id: 'architectural_outline',
    label: 'Architectural Outline',
    description: 'GT Uchimura tonal roll-off + Depth/OctNormal/MaterialId crisp Sobel contour lines + subtle CAS + SMAA 1x for architectural & CAD visualization.',
  },
];

/** Apply one of the 5 §13.5.2 presets cleanly onto a `RendererConfig`. */
export function applyPostPreset(
  config: RendererConfig,
  presetId: PostPresetId,
): RendererConfig {
  const basePost = {
    ...DEFAULT_RENDERER_CONFIG.post,
    taa: config.post.taa,
    exposureEV: config.post.exposureEV,
    outputTransformCount: 1,
  };

  switch (presetId) {
    case 'scientific_neutral':
      return applyScientificNeutralPost(config, { keepTaa: true });

    case 'cinematic_filmic':
      return {
        ...config,
        post: {
          ...basePost,
          bloom: true,
          bloomBlendMode: 'scatter',
          bloomScatter: 0.22,
          bloomIntensity: 0.42,
          bloomThreshold: 0.95,
          halation: true,
          halationIntensity: 0.55,
          halationThreshold: 1.0,
          halationRadius: 1.7,
          toneMapper: 'agx_punchy',
          colorGrading: true,
          lutInterpolation: 'tetrahedral',
          whiteBalanceTemp: 6200,
          contrast: 1.08,
          saturation: 1.04,
          vibrance: 0.08,
          shadowTint: [0.95, 0.98, 1.06],
          highlightTint: [1.05, 1.01, 0.95],
          splitToneBalance: 0.05,
          vignette: true,
          vignetteIntensity: 0.55,
          vignettePhysicalCos4: true,
          filmGrain: true,
          filmGrainIntensity: 0.055,
          filmGrainSize: 1.25,
          dithering: true,
        },
      };

    case 'anamorphic_neon':
      return {
        ...config,
        post: {
          ...basePost,
          bloom: true,
          bloomBlendMode: 'additive',
          bloomIntensity: 0.55,
          bloomThreshold: 0.85,
          lensDirtIntensity: 0.45,
          lensFlare: true,
          lensFlareIntensity: 0.55,
          lensFlareGhosts: 5,
          lensFlareHaloRadius: 0.46,
          anamorphicStreak: true,
          anamorphicIntensity: 0.65,
          anamorphicTint: [0.42, 0.78, 1.15],
          starburst: true,
          starburstBlades: 6,
          starburstIntensity: 0.4,
          toneMapper: 'agx',
          colorGrading: true,
          lutInterpolation: 'tetrahedral',
          contrast: 1.12,
          saturation: 1.12,
          vibrance: 0.15,
          sharpen: true,
          sharpenStrength: 0.45,
          chromaticAberration: true,
          chromaticAberrationStrength: 0.55,
          vignette: true,
          vignetteIntensity: 0.48,
          dithering: true,
        },
      };

    case 'clean_hdr_showcase':
      return {
        ...config,
        post: {
          ...basePost,
          bloom: true,
          bloomBlendMode: 'scatter',
          bloomScatter: 0.16,
          bloomIntensity: 0.25,
          bloomThreshold: 1.25,
          localToneMap: true,
          localToneMapStrength: 0.35,
          localToneMapExposureSpan: 1.6,
          toneMapper: 'pbr_neutral',
          sharpen: true,
          sharpenStrength: 0.35,
          smaa: true,
          dithering: true,
        },
      };

    case 'architectural_outline':
      return {
        ...config,
        post: {
          ...basePost,
          toneMapper: 'gt_uchimura',
          sharpen: true,
          sharpenStrength: 0.3,
          smaa: true,
          outline: true,
          outlineStrength: 0.88,
          outlineColor: [0.05, 0.06, 0.09],
          outlineDepthThreshold: 0.05,
          outlineNormalThreshold: 0.32,
          dithering: true,
        },
      };
  }
}
