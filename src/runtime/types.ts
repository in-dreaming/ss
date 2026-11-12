import type {
  FeatureMatrix,
  FrameSignal,
  InputMode,
  RendererConfig,
  ResultRecord,
} from '../contracts/index.js';
import type { CompiledGraph, FrameTiming } from '../render/graph/types.js';
import type { InputSourceMode } from '../core/InputSource.js';

export interface BlockerSummary {
  code: string;
  severity: string;
  message: string;
}

export interface RegisteredPipelineSummary {
  readonly id: string;
  readonly label: string;
  readonly description: string;
  readonly milestones: readonly string[];
  readonly passCount: number;
}

/**
 * P3: selectable anti-aliasing modes. TAA is deliberately NOT part of this set.
 * Note: three r187's WebGPU backend clamps sample counts to 1 or 4
 * (`WebGPUUtils.getSampleCount`), so a 2x MSAA mode cannot be honoured and is
 * not offered rather than being silently downgraded.
 */
export type AntialiasingMode = 'off' | 'msaa4' | 'fxaa' | 'msaa4+fxaa';

export interface AntialiasingState {
  mode: AntialiasingMode;
  msaaSamples: number;
  fxaaEnabled: boolean;
  /** Human-readable explanation of why TAA is not offered here. */
  taaNote: string;
}

/** P3: live camera state. `orbitEnabled` is true only in `live` input mode. */
export interface CameraState {
  position: [number, number, number];
  target: [number, number, number];
  fovDegrees: number;
  near: number;
  far: number;
  orbitEnabled: boolean;
  control: 'orbit';
}

export interface RuntimeStatus {
  phase: 'idle' | 'initialising' | 'ready' | 'error';
  backend: string;
  adapter: string;
  webgpuAvailable: boolean;
  deviceLost: boolean;
  error: string | null;
  frameIndex: number;
  fps: number;
  gpuFrameMs: number | null;
  paused: boolean;
  sceneId: string;
  pipelineId: string;
  /** Dynamically populated list of pipelines registered in `PipelineRegistry`. */
  pipelines: readonly RegisteredPipelineSummary[];
  /** InputSourceMode of the render loop: live / replay / scripted. */
  inputMode: InputSourceMode;
  /** RendererConfig.inputMode quality profile: strict_screen / presentation / ... */
  configInputMode: InputMode;
  /** Honest note about registered pipelines and active pipeline status. */
  pipelineNote: string;
  debugSignal: FrameSignal | null;
  configHash: string;
  graph: CompiledGraph | null;
  lastTiming: FrameTiming | null;
  readiness: Record<string, string>;
  blockers: readonly BlockerSummary[];
  featureMatrix: FeatureMatrix | null;
  environmentPresetId: string | null;
  environmentChannels: {
    background: boolean;
    diffuseIrradiance: boolean;
    specularRadiance: boolean;
    giMissFallback: boolean;
  } | null;
  camera: CameraState;
  antialiasing: AntialiasingState;
  sceneLoading: boolean;
  sceneLoadMessage: string | null;
  log: readonly string[];
}

/**
 * Compact GPU readback statistics for a semantic signal. Used by numerical
 * regression harnesses: alpha channels carry real data in this pipeline
 * (transmittance, confidence, sky sentinel), so a silent 1.0 overwrite is a
 * correctness bug that a screenshot alone cannot reliably detect.
 */
export interface SignalStats {
  signal: string;
  width: number;
  height: number;
  /** Mean of RGBA in linear scene units (UNORM textures normalised to 0..1). */
  mean: [number, number, number, number];
  min: [number, number, number, number];
  max: [number, number, number, number];
  nanCount: number;
  infCount: number;
  zeroAlphaFraction: number;
}

/**
 * The single public surface consumed by the React DOM HUD. React never owns
 * the render loop or the three scene graph: it calls commands and renders the
 * status snapshot emitted by the runtime.
 */
export interface RuntimeApi {
  start(): Promise<void>;
  setConfig(next: RendererConfig): void;
  getConfig(): RendererConfig;
  setScene(sceneId: string): Promise<void>;
  setInputMode(mode: InputSourceMode): void;
  setPipeline(pipelineId: string): void;
  setDebugSignal(signal: FrameSignal | null): void;
  setEnvironmentPreset(presetId: string): Promise<void>;
  setPaused(paused: boolean): void;
  stepFrame(): void;
  runBenchmark(arm: 'A' | 'B' | 'C' | 'D', frames?: number): Promise<ResultRecord>;
  exportResult(): Promise<void>;
  captureImage(): Promise<string>;
  /** Read-only GPU introspection for numerical regression (never mutates state). */
  readSignalStats(signal: FrameSignal | 'GBuffer' | 'FroxelInject' | 'History' | 'GIHistory'): Promise<SignalStats>;
  setAntialiasing(mode: AntialiasingMode): void;
  resetCamera(): void;
  setOrbitEnabled(enabled: boolean): void;
  status(): RuntimeStatus;
  subscribe(listener: (status: RuntimeStatus) => void): () => void;
  dispose(): void;
}

export interface RuntimeOptions {
  canvasHost: HTMLElement;
  sceneIndexUrl?: string;
  environmentIndexUrl?: string;
  capabilityProbeUrl?: string;
  verificationUrl?: string;
  featureMatrix: FeatureMatrix;
  initialConfig: RendererConfig;
}
