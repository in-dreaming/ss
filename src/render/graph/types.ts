import type {
  FrameSignal,
  HistoryState,
  InputMode,
  Milestone,
  PassColorDomain,
  RendererConfig,
  ReplayFrame,
  SignalContract,
} from '../../contracts/index.js';

/**
 * P2/P3 render-graph vocabulary (doc 15.1 / 15.2 / 5.1).
 *
 * The graph is deliberately backend-agnostic and JSON-serialisable: a pass
 * declares WHAT it reads/writes, its extent, usage and timing group, but never
 * reaches into a global SceneColor. Executors and material adapters are
 * supplied separately by a pipeline definition, so the same graph core serves
 * deferred screen-space, forward baselines, experimental cascades, and (later)
 * native-webgpu without changing its logic.
 */
export type Extent = 'render' | 'half' | 'quarter' | 'froxel' | 'display';
export type Usage = 'color' | 'depth' | 'storage' | 'sample';
export type QualityProfile = 'strict_screen' | 'presentation' | 'both';

/**
 * Pipeline-local transient signal (`<namespace>:<name>`, e.g. `'fwd:SceneHDR'`).
 * Allows heterogeneous pipelines to declare private intermediate targets
 * without polluting the frozen cross-pipeline `FRAME_SIGNALS` contract.
 */
export type LocalSignal = `${string}:${string}`;
export type GraphSignal = FrameSignal | LocalSignal;

/** Semantic fallback bound when a signal's producer pass is disabled by `compile()`. */
export type SignalFallbackPolicy =
  | 'zero'
  | 'white'
  | 'identity_fog'
  | { readonly passthrough: GraphSignal };

export type PassStage =
  | 'update' | 'prepass' | 'cull' | 'shadow' | 'gbuffer' | 'velocity' | 'decal'
  | 'hierarchy' | 'direct' | 'forward' | 'source' | 'transport' | 'diffuse'
  | 'reflection' | 'specular' | 'compose' | 'medium' | 'fog' | 'fsss'
  | 'transparency' | 'temporal' | 'post' | 'present' | 'display_post' | 'metrics';

/** Declarative condition: no functions in a spec, so compiled plans stay JSON-safe. */
export type PassCondition =
  | { kind: 'always' }
  | { kind: 'flag'; path: string; equals: boolean | number | string }
  | { kind: 'notEquals'; path: string; value: boolean | number | string }
  | { kind: 'milestoneAtMost'; milestone: Milestone }
  | { kind: 'allOf'; conditions: readonly PassCondition[] }
  | { kind: 'anyOf'; conditions: readonly PassCondition[] };

export interface RenderPassSpec {
  /** Stable id, e.g. 'P02_GBuffer'. */
  id: string;
  label: string;
  stage: PassStage;
  milestone: Milestone;
  /** Strictly required same-frame semantic signals. Missing producer disables this pass. */
  reads: readonly GraphSignal[];
  /**
   * Optional same-frame signals backed by a registered fallback policy.
   * Ordered after their producer when active, but survive when producer is disabled.
   */
  optionalReads?: readonly GraphSignal[] | undefined;
  /**
   * Explicit cross-frame (t-1) history signals consumed by this pass.
   * Validated for producer existence without creating same-frame topological cycles.
   */
  historyReads?: readonly GraphSignal[] | undefined;
  writes: readonly GraphSignal[];
  extent: Extent;
  usage: Usage;
  timingGroup: string;
  qualityProfile: QualityProfile;
  condition?: PassCondition | undefined;
  /** Feature-matrix ids. An unsupported feature disables the pass explicitly. */
  requiresFeatures?: readonly string[] | undefined;
  /** True when this pass consumes the previous frame of a signal. */
  usesHistory?: boolean | undefined;
  /**
   * v2.0 three-domain post-processing separation (§0.2.2):
   * - `scene_linear` (Domain A): pre-tonemap linear HDR optics/grading
   * - `output_transform` (Domain B): sole ACES/AgX + OETF pass (exactly 1 per plan)
   * - `display_referred` (Domain C): post-tonemap display-space film/stylization
   * - `analysis`: non-visual diagnostics/metrics
   */
  colorDomain?: PassColorDomain | undefined;
  /** Marks the unique Output Transform pass (Domain B). Must appear exactly once in any full pipeline. */
  isOutputTransform?: boolean | undefined;
}

export interface ResourceLifetime {
  signal: GraphSignal;
  producedBy: string;
  consumedBy: readonly string[];
  /** Consumers that read the previous frame (t-1) of this signal. */
  historyConsumedBy?: readonly string[] | undefined;
  firstUse: number;
  lastUse: number;
  extent: Extent;
  /** True when the resource must survive across frames and cannot be transiently aliased. */
  persistent?: boolean | undefined;
  /** AOFilteredDepth and ConservativeHiZ must never share a resource id. */
  aliasGroup: string;
}

export interface CompiledPass extends RenderPassSpec {
  order: number;
}

export interface SignalFallbackBinding {
  readonly signal: GraphSignal;
  readonly policy: SignalFallbackPolicy;
}

export interface CompiledGraph {
  pipelineId: string;
  schemaVersion: number;
  configHash: string;
  inputMode: InputMode;
  passes: readonly CompiledPass[];
  resources: readonly ResourceLifetime[];
  fallbacks: readonly SignalFallbackBinding[];
  timingGroups: readonly string[];
  disabled: readonly { id: string; reason: string }[];
  /** Reasons a milestone's gate is not fully satisfied. */
  gateNotes: readonly string[];
  /** Active Domain-B Output Transform pass ids (must have length 1 for any full pipeline). */
  outputTransformPassIds: readonly string[];
}

export interface PassTiming {
  passId: string;
  timingGroup: string;
  cpuSubmitMs: number;
  /** Only populated when the backend can attribute GPU time to this pass. */
  gpuMs: number | null;
}

export interface FrameTiming {
  frameIndex: number;
  passes: readonly PassTiming[];
  gpuTotalMs: number | null;
  cpuFrameMs: number;
}

export interface TimingRecorder {
  begin(passId: string, timingGroup: string): () => void;
  finish(frame: Omit<FrameTiming, 'passes'>): FrameTiming;
}

/**
 * Per-frame context handed to a pass executor. `resources` is the pipeline's
 * own typed session/bundle; the graph never inspects it.
 */
export interface FrameContext<TResources = unknown> {
  frameIndex: number;
  history: HistoryState;
  config: RendererConfig;
  replayFrame: ReplayFrame;
  debugSignal: GraphSignal | null;
  resources: TResources;
  timing: TimingRecorder;
  /** Signals declared by the compiled graph, for consistency assertions. */
  signals: readonly SignalContract[];
  /** Active compiled plan for dynamic fallback/alias resolution. */
  compiledGraph?: CompiledGraph | undefined;
}

export type PassExecutor<TResources = unknown> = (
  ctx: FrameContext<TResources>,
) => void | Promise<void>;

/** Pipeline-owned material set for a single scene mesh (hidesMRT/shadow/depth details). */
export interface AdaptedMeshMaterials {
  readonly main: unknown;
  readonly shadow?: unknown;
  readonly depth?: unknown;
  readonly motionUniform?: { readonly value: { set(x: number, y: number): void } } | undefined;
  dispose(): void;
}

/** Seam between pipeline-agnostic SceneLoader and pipeline-specific shading models. */
export interface PipelineMaterialAdapter<TSurfaceDesc = unknown> {
  readonly id: string;
  adaptSurface(desc: TSurfaceDesc): AdaptedMeshMaterials;
}

export interface PipelineDefinition<TResources = unknown, TSurfaceDesc = unknown> {
  id: string;
  label: string;
  description: string;
  milestones: readonly Milestone[];
  passes: readonly RenderPassSpec[];
  /** Optional pipeline-private transient signal names (`<ns>:<name>`). */
  localSignals?: readonly LocalSignal[] | undefined;
  /** Semantic fallback policies for signals whose producer pass can be disabled. */
  signalFallbacks?: Readonly<Record<string, SignalFallbackPolicy>> | undefined;
  /** Optional milestone ceiling override for experimental (M4/M5) pipelines. */
  milestoneCeiling?: Milestone | undefined;
  /** Returns executors keyed by pass id. */
  executors(): Map<string, PassExecutor<TResources>>;
  /** Optional material adapter so switching pipelines re-binds scene meshes cleanly. */
  materialAdapter?: PipelineMaterialAdapter<TSurfaceDesc> | undefined;
  /** Optional hook invoked when this pipeline becomes active on the shared session. */
  activate?(): void;
}

export function hasSignal(spec: RenderPassSpec, signal: GraphSignal): boolean {
  return spec.reads.includes(signal)
    || (spec.optionalReads?.includes(signal) ?? false)
    || (spec.historyReads?.includes(signal) ?? false)
    || spec.writes.includes(signal);
}
