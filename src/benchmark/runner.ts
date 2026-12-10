import {
  applyScientificNeutralPost,
  type ComparisonMode,
  type RendererConfig,
  type ResultRecord,
} from '../contracts/index.js';
import { percentiles } from './export.js';

export type BenchmarkArmId = 'A' | 'B' | 'C' | 'D';
export type BenchmarkOrdering = 'ABBA' | 'fixed_seed_random';
export type BenchmarkHistoryStart = 'cold' | 'warm';

export interface ArmProfile {
  readonly id: BenchmarkArmId;
  readonly label: string;
  readonly comparisonMode: ComparisonMode;
  readonly pipelineId: string;
  readonly applyToConfig: (base: RendererConfig) => RendererConfig;
}

/**
 * Normalize optional Ch11/Ch12/Ch14/interactive toggles so Arms A/B/C/D are
 * compared on an apples-to-apples canonical screen-space baseline (1-cascade PCF,
 * half-res deterministic Hi-Z SSR, no extra volumetric fog / AVBOIT / atmosphere
 * / weather passes that Arm A does not compute).
 */
function normalizeCanonicalBenchmarkBase(base: RendererConfig): RendererConfig {
  return {
    ...base,
    lighting: {
      ...base.lighting,
      contactShadows: false,
      shadowCascades: 1,
      shadowFilter: 'pcf',
      screenShadowMode: 'contact',
      shadowBlockerHierarchy: false,
      shadowDenoiser: 'off',
      directMode: 'clustered',
      pointShadowBackend: 'cubemap_6face',
      areaLightShadows: false,
    },
    transport: {
      ...base.transport,
      scale: 0.5,
      rcGuiding: false,
      sharcCache: false,
    },
    reflection: {
      ...base.reflection,
      scale: 0.5,
      historyMaxFrames: 4,
      tracingMode: 'deterministic',
      coneFiltering: false,
      localRayReuse: false,
    },
    fog: {
      ...base.fog,
      mode: 'off',
      selfShadowing: false,
      reflectionFog: false,
    },
    fsss: {
      ...base.fsss,
      enabled: false,
      variant: 'off',
    },
    transparency: {
      ...base.transparency,
      mode: 'baseline',
      particles: false,
      particlePreset: 'off',
    },
    materials: {
      ...base.materials,
      caustics: false,
    },
    atmosphere: {
      ...base.atmosphere,
      enabled: false,
    },
    weather: {
      ...base.weather,
      enabled: false,
    },
  };
}

/**
 * Doc §13.1 Four Comparison Arms:
 *   - Arm A (`independent`): Three.js official SSGINode + SSRNode + TRAANode baseline
 *   - Arm B (`shared_infrastructure`): Shared 4-MRT GBuffer / Hi-Z / Clusters, independent XeGTAO
 *   - Arm C (`shared_representation`): Unified shared u32 SSILVB visibility bitmask + SH2 + Hi-Z SSR
 *   - Arm D (`expanded_inputs`): Arm C + Guard Band (16px) + Second Depth Layer (reported separately)
 */
export const ARM_PROFILES: Readonly<Record<BenchmarkArmId, ArmProfile>> = {
  A: {
    id: 'A',
    label: 'Arm A · Independent (Three.js SSGINode + SSRNode + TRAANode)',
    comparisonMode: 'independent',
    pipelineId: 'three_independent_baseline',
    applyToConfig: (rawBase) => {
      const base = normalizeCanonicalBenchmarkBase(rawBase);
      return applyScientificNeutralPost({
        ...base,
        pipelineId: 'three_independent_baseline',
        inputMode: 'strict_screen',
        comparisonMode: 'independent',
        lighting: {
          ...base.lighting,
          environmentDiffuse: false,
          environmentSpecular: false,
          aoBackend: 'shared_ssilvb',
        },
        transport: {
          ...base.transport,
          backend: 'ssilvb',
          missPolicy: 'zero_with_confidence',
          deepLayer: false,
          guardBandPixels: 0,
        },
        reflection: {
          ...base.reflection,
          enabled: true,
          fallback: 'none',
          planarReflection: false,
        },
      });
    },
  },
  B: {
    id: 'B',
    label: 'Arm B · Shared infrastructure (Deferred GBuffer + XeGTAO)',
    comparisonMode: 'shared_infrastructure',
    pipelineId: 'deferred_screen_space',
    applyToConfig: (rawBase) => {
      const base = normalizeCanonicalBenchmarkBase(rawBase);
      return applyScientificNeutralPost({
        ...base,
        pipelineId: 'deferred_screen_space',
        inputMode: 'strict_screen',
        comparisonMode: 'shared_infrastructure',
        lighting: {
          ...base.lighting,
          environmentDiffuse: false,
          environmentSpecular: false,
          aoBackend: 'xegtao',
        },
        transport: {
          ...base.transport,
          backend: 'ssilvb',
          missPolicy: 'zero_with_confidence',
          deepLayer: false,
          guardBandPixels: 0,
        },
        reflection: {
          ...base.reflection,
          enabled: true,
          fallback: 'none',
          planarReflection: false,
        },
      });
    },
  },
  C: {
    id: 'C',
    label: 'Arm C · Shared representation (Unified u32 SSILVB + Hi-Z SSR)',
    comparisonMode: 'shared_representation',
    pipelineId: 'deferred_screen_space',
    applyToConfig: (rawBase) => {
      const base = normalizeCanonicalBenchmarkBase(rawBase);
      return applyScientificNeutralPost({
        ...base,
        pipelineId: 'deferred_screen_space',
        inputMode: 'strict_screen',
        comparisonMode: 'shared_representation',
        lighting: {
          ...base.lighting,
          environmentDiffuse: false,
          environmentSpecular: false,
          aoBackend: 'shared_ssilvb',
        },
        transport: {
          ...base.transport,
          backend: 'ssilvb',
          missPolicy: 'zero_with_confidence',
          deepLayer: false,
          guardBandPixels: 0,
        },
        reflection: {
          ...base.reflection,
          enabled: true,
          fallback: 'none',
          planarReflection: false,
        },
      });
    },
  },
  D: {
    id: 'D',
    label: 'Arm D · Expanded inputs (Guard Band 16px + Second Depth Layer)',
    comparisonMode: 'expanded_inputs',
    pipelineId: 'deferred_screen_space',
    applyToConfig: (rawBase) => {
      const base = normalizeCanonicalBenchmarkBase(rawBase);
      return applyScientificNeutralPost({
        ...base,
        pipelineId: 'deferred_screen_space',
        inputMode: 'presentation',
        comparisonMode: 'expanded_inputs',
        lighting: {
          ...base.lighting,
          aoBackend: 'shared_ssilvb',
        },
        transport: {
          ...base.transport,
          backend: 'ssilvb',
          deepLayer: true,
          guardBandPixels: 16,
        },
        reflection: {
          ...base.reflection,
          enabled: true,
        },
      });
    },
  },
};

/** Deterministic Mulberry32 PRNG keyed by `config.benchmark.seed` (Doc §13.3). */
function mulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface BenchmarkScheduleStep {
  readonly stepIndex: number;
  readonly repeatIndex: number;
  readonly arm: BenchmarkArmId;
}

/**
 * Build a deterministic multi-arm benchmark execution schedule (Doc §13.3):
 *  - `ABBA`: interleaves forward and mirrored passes (`[A, B, ..., B, A]`) per repeat
 *    to cancel thermal throttling / clock drift linearly across arms.
 *  - `fixed_seed_random`: deterministic Fisher-Yates permutation per repeat driven
 *    solely by `seed` (default `36449` / `0x8E61`).
 */
export function buildBenchmarkSchedule(
  arms: readonly BenchmarkArmId[],
  repeats: number,
  ordering: BenchmarkOrdering,
  seed: number,
): readonly BenchmarkScheduleStep[] {
  if (arms.length === 0 || repeats <= 0) return [];
  const steps: BenchmarkScheduleStep[] = [];
  const rng = mulberry32(seed);

  for (let r = 0; r < repeats; r += 1) {
    let order: BenchmarkArmId[];
    if (ordering === 'ABBA') {
      // Every repeat executes a full palindromic block ([...arms, ...arms.reverse()])
      // so linear thermal/clock drift cancels symmetrically for ALL repeats >= 1
      // (e.g. r=1 -> ACCA (4), r=2 -> ACCAACCA (8), r=3 -> ACCAACCAACCA (12)).
      order = arms.length >= 2 ? [...arms, ...[...arms].reverse()] : [...arms];
    } else {
      order = [...arms];
      for (let i = order.length - 1; i > 0; i -= 1) {
        const j = Math.floor(rng() * (i + 1));
        const tmp = order[i]!;
        order[i] = order[j]!;
        order[j] = tmp;
      }
    }
    for (const arm of order) {
      steps.push({ stepIndex: steps.length, repeatIndex: r, arm });
    }
  }
  return steps;
}

export interface BenchmarkSuiteArmSummary {
  readonly arm: BenchmarkArmId;
  readonly label: string;
  readonly pipelineId: string;
  readonly comparisonMode: ComparisonMode;
  readonly runCount: number;
  readonly totalSamples: number;
  readonly cpuMs: { p50: number | null; p95: number | null; p99: number | null };
  readonly gpuMs: { p50: number | null; p95: number | null; p99: number | null };
  readonly presentationIntervalMs: { p50: number | null; p95: number | null; p99: number | null };
}

export interface BenchmarkSuiteResult {
  readonly suiteId: string;
  readonly timestampUTC: string;
  readonly ordering: BenchmarkOrdering;
  readonly seed: number;
  readonly repeats: number;
  readonly historyStart: BenchmarkHistoryStart;
  readonly warmupFrames: number;
  readonly historyPreRollFrames: number;
  readonly measureStartFrame: number;
  readonly captureFrames: number;
  readonly schedule: readonly BenchmarkScheduleStep[];
  readonly runs: readonly {
    readonly stepIndex: number;
    readonly repeatIndex: number;
    readonly arm: BenchmarkArmId;
    readonly record: ResultRecord;
  }[];
  readonly arms: readonly BenchmarkSuiteArmSummary[];
  /** Relative P95 CPU/GPU change of Arm C vs Arm A (negative = Arm C faster). */
  readonly armCvsArmA: {
    readonly cpuP95DeltaPct: number | null;
    readonly gpuP95DeltaPct: number | null;
  };
}

export function summarizeBenchmarkSuite(input: {
  readonly suiteId: string;
  readonly ordering: BenchmarkOrdering;
  readonly seed: number;
  readonly repeats: number;
  readonly historyStart: BenchmarkHistoryStart;
  readonly warmupFrames: number;
  readonly historyPreRollFrames: number;
  readonly measureStartFrame: number;
  readonly captureFrames: number;
  readonly schedule: readonly BenchmarkScheduleStep[];
  readonly runs: readonly {
    readonly stepIndex: number;
    readonly repeatIndex: number;
    readonly arm: BenchmarkArmId;
    readonly record: ResultRecord;
    readonly rawCpuMs: readonly number[];
    readonly rawGpuMs: readonly number[];
    readonly rawPresentationMs: readonly number[];
  }[];
}): BenchmarkSuiteResult {
  const armOrder = [...new Set(input.runs.map((r) => r.arm))];
  const arms: BenchmarkSuiteArmSummary[] = armOrder.map((arm) => {
    const matching = input.runs.filter((r) => r.arm === arm);
    const allCpu = matching.flatMap((r) => r.rawCpuMs);
    const allGpu = matching.flatMap((r) => r.rawGpuMs);
    const allPres = matching.flatMap((r) => r.rawPresentationMs);
    const profile = ARM_PROFILES[arm];
    return {
      arm,
      label: profile.label,
      pipelineId: profile.pipelineId,
      comparisonMode: profile.comparisonMode,
      runCount: matching.length,
      totalSamples: allCpu.length,
      cpuMs: percentiles(allCpu),
      gpuMs: percentiles(allGpu),
      presentationIntervalMs: percentiles(allPres),
    };
  });

  const armA = arms.find((a) => a.arm === 'A');
  const armC = arms.find((a) => a.arm === 'C');
  const pctDelta = (baseVal: number | null, nextVal: number | null): number | null => {
    if (baseVal === null || nextVal === null || baseVal <= 0) return null;
    return Math.round(((nextVal - baseVal) / baseVal) * 10000) / 100;
  };

  return {
    suiteId: input.suiteId,
    timestampUTC: new Date().toISOString(),
    ordering: input.ordering,
    seed: input.seed,
    repeats: input.repeats,
    historyStart: input.historyStart,
    warmupFrames: input.warmupFrames,
    historyPreRollFrames: input.historyPreRollFrames,
    measureStartFrame: input.measureStartFrame,
    captureFrames: input.captureFrames,
    schedule: input.schedule,
    runs: input.runs.map(({ stepIndex, repeatIndex, arm, record }) => ({
      stepIndex,
      repeatIndex,
      arm,
      record,
    })),
    arms,
    armCvsArmA: {
      cpuP95DeltaPct: pctDelta(armA?.cpuMs.p95 ?? null, armC?.cpuMs.p95 ?? null),
      gpuP95DeltaPct: pctDelta(armA?.gpuMs.p95 ?? null, armC?.gpuMs.p95 ?? null),
    },
  };
}
