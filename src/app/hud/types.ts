import type { ScreenOracleRunResult } from '../../benchmark/screenOracle.js';
import type { FeatureMatrix, RendererConfig } from '../../contracts/index.js';
import type { BenchmarkArmId } from '../../benchmark/runner.js';
import type { PostPresetId } from '../../render/post/postPresets.js';
import type { RuntimeStatus, SplitScreenState } from '../../runtime/types.js';

export type PageId = 'overview' | 'scene' | 'render' | 'graph' | 'diagnostics' | 'benchmark';

export interface DropdownOption {
  readonly value: string;
  readonly label: string;
  readonly disabled?: boolean;
}

export interface SceneOption {
  readonly sceneId: string;
  readonly displayName: string;
  readonly tier: string;
  readonly description: string;
  readonly loadPolicy: string;
  readonly enabled: boolean;
}

export interface EnvironmentOption {
  readonly presetId: string;
  readonly label: string;
  readonly description: string;
  readonly status: string;
  readonly kind: string;
}

export interface BlockerRow {
  readonly code: string;
  readonly severity: string;
  readonly message: string;
  /** Extra string-valued fields from the verification report, for the L3 drawer. */
  readonly extra: Readonly<Record<string, string>>;
}

export interface VerificationData {
  readonly readiness: Readonly<Record<string, string>>;
  readonly blockers: readonly BlockerRow[];
}

/** L3 detail selection. Discriminated so no optional props are needed. */
export type Detail =
  | { kind: 'pass'; passId: string }
  | { kind: 'resource'; signal: string; producer: string; consumer: string }
  | { kind: 'disabled'; id: string; reason: string }
  | { kind: 'feature'; featureId: string }
  | { kind: 'blocker'; index: number }
  | { kind: 'log'; index: number; line: string };

export interface MenuState {
  readonly open: string | null;
  readonly toggle: (id: string) => void;
  readonly close: () => void;
}

export interface HudActions {
  readonly onSceneSelect: (value: string) => void;
  readonly onLightRigSelect: (value: string) => void;
  readonly onPipelineSelect: (value: string) => void;
  readonly onInputSourceSelect: (value: string) => void;
  readonly onEnvironmentSelect: (value: string) => void;
  readonly onDebugSelect: (value: string) => void;
  readonly onAntialiasing: (value: string) => void;
  readonly onResetCamera: () => void;
  readonly onOrbitToggle: (next: boolean) => void;
  readonly onTogglePause: () => void;
  readonly onStep: () => void;
  readonly onConfigPatch: (path: readonly string[], value: unknown) => void;
  readonly onConfigReset: () => void;
  readonly onScientificNeutralPost: () => void;
  readonly onApplyPostPreset: (presetId: PostPresetId) => void;
  readonly onLoadCubeLut: (cubeText: string | null) => void;
  readonly onApplyRainyNightPreset: () => void;
  readonly onBenchmark: (arm: 'A' | 'B' | 'C' | 'D') => void;
  readonly onBenchmarkSuite: (arms: readonly BenchmarkArmId[]) => void;
  readonly onDeterministicCapture: (enabled: boolean) => void;
  readonly onSplitScreenPatch: (
    patch: Partial<Pick<SplitScreenState, 'enabled' | 'splitPosition' | 'rightPipelineId' | 'rightMode'>>,
  ) => void;
  readonly onRefreshSplitCompare: () => void;
  readonly onRunScreenOracle: (spp?: number) => void;
  readonly onExport: () => void;
  readonly onCapture: () => void;
}

/** Everything a page needs. Built once per render in App. */
export interface PageCtx {
  readonly s: RuntimeStatus;
  readonly config: RendererConfig;
  readonly scenes: readonly SceneOption[];
  readonly environments: readonly EnvironmentOption[];
  readonly verification: VerificationData | null;
  readonly matrix: FeatureMatrix;
  readonly readiness: Readonly<Record<string, string>>;
  readonly blockers: readonly BlockerRow[];
  readonly logs: readonly string[];
  readonly selectedScene: string;
  readonly selectedLightRig: string;
  readonly selectedPipeline: string;
  readonly selectedInputSource: string;
  readonly selectedEnvironment: string;
  readonly selectedDebug: string;
  readonly capture: string | null;
  readonly screenOracle: ScreenOracleRunResult | null;
  readonly screenOracleRunning: boolean;
  readonly configError: string | null;
  readonly actionError: string | null;
  readonly actions: HudActions;
  readonly menu: MenuState;
  readonly openDetail: (detail: Detail) => void;
}
