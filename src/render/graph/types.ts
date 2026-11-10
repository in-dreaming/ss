import type {
  FrameSignal,
  HistoryState,
  InputMode,
  Milestone,
  RendererConfig,
  ReplayFrame,
  SignalContract,
} from '../../contracts/index.js';

/**
 * P2 render-graph vocabulary (doc 15.1 / 15.2 / 5.1).
 *
 * The graph is deliberately backend-agnostic and JSON-serialisable: a pass
 * declares WHAT it reads/writes, its extent, usage and timing group, but never
 * reaches into a global SceneColor. Executors are supplied separately by a
 * pipeline definition, so the same graph can be compiled for three-webgpu and
 * (later) native-webgpu without changing its logic.
 */
export type Extent = 'render' | 'half' | 'quarter' | 'froxel' | 'display';
export type Usage = 'color' | 'depth' | 'storage' | 'sample';
export type QualityProfile = 'strict_screen' | 'presentation' | 'both';

export type PassStage =
  | 'update' | 'shadow' | 'gbuffer' | 'velocity' | 'decal' | 'hierarchy' | 'direct' | 'source'
  | 'transport' | 'diffuse' | 'reflection' | 'specular' | 'compose' | 'medium'
  | 'fog' | 'fsss' | 'transparency' | 'temporal' | 'post' | 'present' | 'metrics';

/** Declarative condition: no functions in a spec, so compiled plans stay JSON-safe. */
export type PassCondition =
  | { kind: 'always' }
  | { kind: 'flag'; path: string; equals: boolean | number | string }
  | { kind: 'milestoneAtMost'; milestone: Milestone }
  | { kind: 'allOf'; conditions: readonly PassCondition[] }
  | { kind: 'anyOf'; conditions: readonly PassCondition[] };

export interface RenderPassSpec {
  /** Stable id, e.g. 'P02_GBuffer'. */
  id: string;
  label: string;
  stage: PassStage;
  milestone: Milestone;
  /** Semantic FrameSignals only. Never an arbitrary texture name. */
  reads: readonly FrameSignal[];
  writes: readonly FrameSignal[];
  extent: Extent;
  usage: Usage;
  timingGroup: string;
  qualityProfile: QualityProfile;
  condition?: PassCondition;
  /** Feature-matrix ids. An unsupported feature disables the pass explicitly. */
  requiresFeatures?: readonly string[];
  /** True when this pass consumes the previous frame of a signal. */
  usesHistory?: boolean;
}

export interface ResourceLifetime {
  signal: FrameSignal;
  producedBy: string;
  consumedBy: readonly string[];
  firstUse: number;
  lastUse: number;
  extent: Extent;
  /** AOFilteredDepth and ConservativeHiZ must never share a resource id. */
  aliasGroup: string;
}

export interface CompiledPass extends RenderPassSpec {
  order: number;
}

export interface CompiledGraph {
  pipelineId: string;
  schemaVersion: number;
  configHash: string;
  inputMode: InputMode;
  passes: readonly CompiledPass[];
  resources: readonly ResourceLifetime[];
  timingGroups: readonly string[];
  disabled: readonly { id: string; reason: string }[];
  /** Reasons a milestone's gate is not fully satisfied. */
  gateNotes: readonly string[];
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
 * own typed bundle (three RenderTargets, TSL nodes, uniforms...); the graph
 * never inspects it.
 */
export interface FrameContext<TResources = unknown> {
  frameIndex: number;
  history: HistoryState;
  config: RendererConfig;
  replayFrame: ReplayFrame;
  debugSignal: FrameSignal | null;
  resources: TResources;
  timing: TimingRecorder;
  /** Signals declared by the compiled graph, for consistency assertions. */
  signals: readonly SignalContract[];
}

export type PassExecutor<TResources = unknown> = (
  ctx: FrameContext<TResources>,
) => void | Promise<void>;

export interface PipelineDefinition<TResources = unknown> {
  id: string;
  label: string;
  description: string;
  milestones: readonly Milestone[];
  passes: readonly RenderPassSpec[];
  /** Returns executors keyed by pass id. */
  executors(): Map<string, PassExecutor<TResources>>;
}

export function hasSignal(spec: RenderPassSpec, signal: FrameSignal): boolean {
  return spec.reads.includes(signal) || spec.writes.includes(signal);
}
