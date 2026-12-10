import type { FeatureMatrix } from './feature-matrix.js';
import type { RendererConfig } from './renderer-config.js';

/**
 * v2.0 Architecture Redlines & Continuity Baseline Contracts (`docs/todo_features2.md` §0).
 *
 * Encodes the four non-negotiable v2.0 redlines as machine-checkable invariants:
 *  1. Unified RenderGraph & semantic signal discipline (no global `SceneColor`,
 *     explicit conditional fallbacks, preserved `AOFilteredDepth` vs `ConservativeHiZ`
 *     separation, zero-cost pruning when toggles are off).
 *  2. Three-domain post-processing separation (`scene_linear` -> single `output_transform`
 *     -> `display_referred`), `T14` feedback isolation into `SourceRadiance`/upstream
 *     passes, and one-click scientific neutral mode for numerical evaluation.
 *  3. Strict input-mode / comparison-mode honesty (`strict_screen` vs `expanded_inputs`
 *     vs `presentation`).
 *  4. Negative-list exclusion of banned architectural tracks (WOIT/MBOIT, static SDF
 *     AO/GI, full-screen neural denoisers).
 */

export const POST_COLOR_DOMAINS = [
  'scene_linear',
  'output_transform',
  'display_referred',
  'analysis',
] as const;
export type PostColorDomain = (typeof POST_COLOR_DOMAINS)[number];

export const PASS_COLOR_DOMAINS = [
  'geometry',
  'transport',
  ...POST_COLOR_DOMAINS,
] as const;
export type PassColorDomain = (typeof PASS_COLOR_DOMAINS)[number];

/**
 * Upstream rendering stages protected by the `T14` post-processing feedback
 * isolation invariant: no post/present/display_post radiance signal may feed
 * back into these stages (neither same-frame nor cross-frame `historyReads`).
 */
export const T14_UPSTREAM_PROTECTED_STAGES = new Set<string>([
  'shadow',
  'gbuffer',
  'velocity',
  'decal',
  'hierarchy',
  'cull',
  'direct',
  'forward',
  'source',
  'transport',
  'diffuse',
  'reflection',
  'specular',
  'compose',
  'medium',
  'fog',
  'fsss',
  'transparency',
]);

/**
 * Explicit whitelist of non-radiance scheduling metadata that post-processing
 * may expose via cross-frame `historyReads` (never carrying post radiance).
 */
export const T14_ALLOWED_POST_FEEDBACK_SIGNALS = new Set<string>([
  'post:ImportanceFeedback',
]);

/**
 * Explicit regex banning any global or local signal named `SceneColor`
 * (case-insensitive) across all RenderGraph pipelines.
 */
export const FORBIDDEN_GLOBAL_SCENE_COLOR_RE = /^(?:[^:]+:)?scenecolor$/i;

export function isForbiddenSceneColorSignal(signal: string): boolean {
  return FORBIDDEN_GLOBAL_SCENE_COLOR_RE.test(signal.trim());
}

export interface ForbiddenArchitectureRule {
  readonly id: string;
  readonly category: 'oit' | 'sdf_ao_gi' | 'neural_fullscreen';
  readonly pattern: RegExp;
  readonly reason: string;
}

/**
 * §0.2.4 Negative-list of explicitly rejected architectures in v2.0.
 */
export const V2_FORBIDDEN_ARCHITECTURES: readonly ForbiddenArchitectureRule[] = [
  {
    id: 'woit_mboit_wboit',
    category: 'oit',
    pattern: /(?:^|[^a-z0-9])(woit|mboit|wboit|weighted_blended_oit)(?:$|[^a-z0-9])/i,
    reason: 'Transparency OIT is uniquely converged to AVBOIT (adaptive visibility buffer); WOIT/MBOIT/WBOIT are banned.',
  },
  {
    id: 'static_sdf_ao_gi',
    category: 'sdf_ao_gi',
    pattern: /(?:^|[^a-z0-9])(dp_nns|static_sdf_ao|static_sdf_gi|baked_sdf_ao|baked_sdf_gi|dfao)(?:$|[^a-z0-9])/i,
    reason: 'Static pre-baked SDF AO/GI violates strict_screen and breaks open meshes, foliage, and skinned geometry.',
  },
  {
    id: 'neural_fullscreen_inference',
    category: 'neural_fullscreen',
    pattern: /(?:^|[^a-z0-9])(neural_hair_gaa|unet_denoiser|transformer_denoiser|neural_fullscreen_denoiser)(?:$|[^a-z0-9])/i,
    reason: 'Full-screen neural denoisers/inference lack universal WebGPU tensor-core acceleration and are out of scope.',
  },
];

export interface V2GuardrailViolation {
  readonly code: 'FORBIDDEN_ARCHITECTURE';
  readonly ruleId: string;
  readonly category: ForbiddenArchitectureRule['category'];
  readonly target: string;
  readonly message: string;
}

/**
 * Checks a set of feature ids, pass ids, or backend names against the v2.0
 * negative-list architecture redlines.
 */
export function findForbiddenArchitectureViolations(
  identifiers: readonly string[],
): V2GuardrailViolation[] {
  const violations: V2GuardrailViolation[] = [];
  for (const raw of identifiers) {
    const target = raw.trim();
    if (!target) continue;
    for (const rule of V2_FORBIDDEN_ARCHITECTURES) {
      if (rule.pattern.test(target)) {
        violations.push({
          code: 'FORBIDDEN_ARCHITECTURE',
          ruleId: rule.id,
          category: rule.category,
          target,
          message: `${target} violates v2.0 redline (${rule.id}): ${rule.reason}`,
        });
      }
    }
  }
  return violations;
}

/**
 * Validates that a FeatureMatrix does not introduce any negative-listed v2.0
 * architectures as supported/planned features.
 */
export function validateFeatureMatrixV2Guardrails(
  matrix: FeatureMatrix,
): V2GuardrailViolation[] {
  const activeIds = matrix.features
    .filter((entry) => entry.status !== 'unsupported' && entry.status !== 'unavailable')
    .map((entry) => entry.id);
  return findForbiddenArchitectureViolations(activeIds);
}

/**
 * §0.2.2 / §13.1 Scientific Neutral Post-Processing check:
 * Returns true iff all artistic/optical/stylized post-processing switches
 * across Domain A, Domain B grading, and Domain C (including Scopes) are
 * disabled (zero optical/stylized distortion before numerical Cycles / Oracle
 * error comparison), tone mapper is canonical `aces_fitted`, and exactly one
 * output transform is configured.
 */
export function isScientificNeutralPost(config: RendererConfig): boolean {
  const p = config.post;
  return (
    p.autoExposure === false
    && p.bloom === false
    && p.depthOfField === false
    && p.motionBlur === false
    && p.lensFlare === false
    && p.anamorphicStreak === false
    && p.starburst === false
    && p.halation === false
    && p.localToneMap === false
    && p.colorGrading === false
    && p.toneMapper === 'aces_fitted'
    && p.sharpen === false
    && p.smaa === false
    && p.lensDistortion === false
    && p.chromaticAberration === false
    && p.vignette === false
    && p.filmGrain === false
    && p.dithering === false
    && p.outline === false
    && p.kuwahara === false
    && p.retro === false
    && p.colorScopes === 'off'
    && p.outputTransformCount === 1
  );
}

export interface ScientificNeutralOptions {
  /** Preserve current `post.taa` setting when true (default: true). */
  readonly keepTaa?: boolean;
}

/**
 * §0.2.2 / §13.1 One-click switch to scientific neutral post-processing for
 * unbiased numerical evaluation & ABBA benchmarking. Preserves `schemaVersion: 4`
 * strict contract shape with zero unknown keys.
 */
export function applyScientificNeutralPost(
  config: RendererConfig,
  options: ScientificNeutralOptions = {},
): RendererConfig {
  const keepTaa = options.keepTaa ?? true;
  return {
    ...config,
    post: {
      ...config.post,
      taa: keepTaa ? config.post.taa : false,
      autoExposure: false,
      bloom: false,
      depthOfField: false,
      motionBlur: false,
      lensDirtIntensity: 0,
      lensFlare: false,
      anamorphicStreak: false,
      starburst: false,
      halation: false,
      localToneMap: false,
      toneMapper: 'aces_fitted',
      colorGrading: false,
      sharpen: false,
      smaa: false,
      lensDistortion: false,
      chromaticAberration: false,
      vignette: false,
      filmGrain: false,
      dithering: false,
      outline: false,
      kuwahara: false,
      retro: false,
      colorScopes: 'off',
      outputTransformCount: 1,
    },
  };
}

/**
 * §0.1 Documented v2.0 quantitative targets anchored against the v1.0 baseline.
 */
export const V2_PERFORMANCE_TARGETS = {
  /** Doc §13.1 target: Arm C GPU P95 at least 15% faster than Arm A. */
  armCVsArmAGpuP95DeltaPctTarget: -15.0,
  /** v2.0 target: Arm C CPU P95 must not regress slower than Arm A. */
  armCVsArmACpuP95DeltaPctTarget: 0.0,
  /** T14 hard redline: SourceRadiance diff with vs without post must be bit-exact 0. */
  t14SourceRadianceMaxAbsDiff: 0,
  /** Domain B hard redline: every compiled plan must have exactly 1 output transform. */
  requiredOutputTransformCount: 1,
} as const;

export interface V2BaselineArmMetrics {
  readonly armId: 'A' | 'B' | 'C' | 'D';
  readonly pipelineId: string;
  readonly passCount: number;
  readonly gpuP50Ms: number | null;
  readonly gpuP95Ms: number | null;
  readonly cpuP50Ms: number;
  readonly cpuP95Ms: number;
}

export interface V2BaselineSnapshot {
  readonly schemaVersion: 1;
  readonly capturedAtUTC: string;
  readonly v1GoSignal: boolean;
  readonly v1ChaptersCompleted: string;
  readonly v1BenchSource: string;
  readonly arms: readonly V2BaselineArmMetrics[];
  readonly armCVsArmA: {
    readonly gpuP95DeltaPct: number | null;
    readonly cpuP95DeltaPct: number;
    readonly meetsDoc13GpuTarget: boolean;
    readonly meetsV2CpuTarget: boolean;
  };
  readonly t01ReferenceMetrics: Readonly<Record<string, { readonly smape: number; readonly ssim: number }>>;
  readonly knownGaps: readonly {
    readonly id: string;
    readonly severity: 'high' | 'medium';
    readonly summary: string;
    readonly targetChapter: string;
  }[];
  readonly guardrailsVerified: {
    readonly staticGraphValidationClean: boolean;
    readonly pipelinesChecked: readonly string[];
    readonly negativeListClean: boolean;
    readonly scientificNeutralPrunesAllPost: boolean;
    readonly t14GpuSourceRadianceDiff: number;
    readonly webgpuValidationErrors: number;
  };
}
