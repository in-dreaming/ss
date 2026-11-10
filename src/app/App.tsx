import { useEffect, useRef, useState } from 'react';
import type { ReactNode } from 'react';
import type { RuntimeApi, RuntimeStatus } from '../runtime/types.js';
import type {
  FeatureMatrix,
  FeatureStatus,
  FrameSignal,
  RendererConfig,
} from '../contracts/index.js';
import {
  DEFAULT_RENDERER_CONFIG,
  FRAME_SIGNALS,
  deepMerge,
  parseConfig,
} from '../contracts/index.js';
import { FEATURE_MATRIX_P1 } from '../contracts/feature-matrix.js';
import type { CompiledGraph, FrameTiming } from '../render/graph/types.js';
import { createRuntime } from '../runtime/createRuntime.js';

/* ------------------------------------------------------------------ *
 * Local view types
 * ------------------------------------------------------------------ */

interface DropdownOption {
  readonly value: string;
  readonly label: string;
  readonly disabled?: boolean;
}

interface DropdownProps {
  readonly id: string;
  readonly label: string;
  readonly value: string;
  readonly options: readonly DropdownOption[];
  readonly openMenu: string | null;
  readonly onToggle: (id: string) => void;
  readonly onClose: () => void;
  readonly onSelect: (value: string) => void;
}

interface SceneOption {
  readonly sceneId: string;
  readonly displayName: string;
}

interface EnvironmentOption {
  readonly presetId: string;
  readonly label: string;
}

interface BlockerRow {
  readonly code: string;
  readonly severity: string;
  readonly message: string;
}

interface VerificationData {
  readonly readiness: Record<string, string>;
  readonly blockers: readonly BlockerRow[];
}

const EMPTY_STATUS: RuntimeStatus = {
  phase: 'idle',
  backend: '—',
  adapter: '—',
  webgpuAvailable: false,
  deviceLost: false,
  error: null,
  frameIndex: 0,
  fps: 0,
  gpuFrameMs: null,
  paused: false,
  sceneId: 't01_color_bounce_box',
  pipelineId: 'deferred_screen_space',
  inputMode: 'live',
  debugSignal: null,
  configHash: '—',
  graph: null,
  lastTiming: null,
  readiness: {},
  blockers: [],
  featureMatrix: null,
  environmentPresetId: null,
  environmentChannels: null,
  log: [],
};

/* ------------------------------------------------------------------ *
 * Static dropdown options
 * ------------------------------------------------------------------ */

const PIPELINE_OPTIONS: readonly DropdownOption[] = [
  { value: 'deferred_screen_space', label: 'deferred_screen_space（统一屏幕空间）' },
];

const INPUT_SOURCE_OPTIONS: readonly DropdownOption[] = [
  { value: 'live', label: 'live（实时）' },
  { value: 'replay', label: 'replay（回放）' },
  { value: 'scripted', label: 'scripted（脚本）' },
];

const CONFIG_INPUT_MODE_OPTIONS: readonly DropdownOption[] = [
  { value: 'strict_screen', label: 'strict_screen' },
  { value: 'screen_projection', label: 'screen_projection' },
  { value: 'presentation', label: 'presentation' },
  { value: 'reference', label: 'reference' },
];

const COMPARISON_MODE_OPTIONS: readonly DropdownOption[] = [
  { value: 'independent', label: 'independent' },
  { value: 'shared_infrastructure', label: 'shared_infrastructure' },
  { value: 'shared_representation', label: 'shared_representation' },
  { value: 'expanded_inputs', label: 'expanded_inputs' },
];

const TRANSPORT_BACKEND_OPTIONS: readonly DropdownOption[] = [
  { value: 'none', label: 'none' },
  { value: 'ssilvb', label: 'ssilvb' },
  { value: 'radiance_cascades', label: 'radiance_cascades' },
];

const FOG_MODE_OPTIONS: readonly DropdownOption[] = [
  { value: 'off', label: 'off' },
  { value: 'analytic', label: 'analytic' },
  { value: 'froxel', label: 'froxel' },
];

const AO_BACKEND_OPTIONS: readonly DropdownOption[] = [
  { value: 'none', label: 'none' },
  { value: 'xegtao', label: 'xegtao' },
  { value: 'shared_ssilvb', label: 'shared_ssilvb' },
];

const SHADOW_FILTER_OPTIONS: readonly DropdownOption[] = [
  { value: 'hard', label: 'hard' },
  { value: 'pcf', label: 'pcf' },
  { value: 'pcss', label: 'pcss' },
];

const DEBUG_OPTIONS: readonly DropdownOption[] = [
  { value: '__final__', label: '最终输出（Final）' },
  ...FRAME_SIGNALS.map((signal): DropdownOption => ({ value: signal, label: signal })),
];

/* ------------------------------------------------------------------ *
 * Helpers
 * ------------------------------------------------------------------ */

function asRecord(value: unknown): Record<string, unknown> | null {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

async function fetchJson(url: string): Promise<unknown> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  return (await response.json()) as unknown;
}

function toSceneOptions(data: unknown): { options: SceneOption[]; defaultId: string } {
  const root = asRecord(data);
  const scenes = root?.['scenes'];
  const options: SceneOption[] = [];
  if (Array.isArray(scenes)) {
    for (const entry of scenes) {
      const rec = asRecord(entry);
      const sceneId = rec?.['sceneId'];
      const displayName = rec?.['displayName'];
      if (typeof sceneId === 'string' && typeof displayName === 'string') {
        options.push({ sceneId, displayName });
      }
    }
  }
  const def = root?.['defaultStartupSceneId'];
  return { options, defaultId: typeof def === 'string' ? def : '' };
}

function toEnvironmentOptions(data: unknown): { options: EnvironmentOption[]; defaultId: string } {
  const root = asRecord(data);
  const assets = root?.['assets'];
  const options: EnvironmentOption[] = [];
  if (Array.isArray(assets)) {
    for (const entry of assets) {
      const rec = asRecord(entry);
      const id = rec?.['id'];
      const desc = rec?.['description'];
      const status = rec?.['status'];
      if (typeof id === 'string') {
        const suffix = typeof status === 'string' && status !== 'available' ? `（${status}）` : '';
        const label = `${id}${typeof desc === 'string' ? ` — ${desc}` : ''}${suffix}`;
        options.push({ presetId: id, label });
      }
    }
  }
  const def = root?.['defaultPresetId'];
  return { options, defaultId: typeof def === 'string' ? def : '' };
}

function toVerification(data: unknown): VerificationData {
  const root = asRecord(data);
  const readiness: Record<string, string> = {};
  const ready = asRecord(root?.['readiness']);
  if (ready) {
    for (const [key, value] of Object.entries(ready)) {
      if (typeof value === 'string') readiness[key] = value;
    }
  }
  const rawBlockers = root?.['blockers'];
  const blockers: BlockerRow[] = [];
  if (Array.isArray(rawBlockers)) {
    for (const entry of rawBlockers) {
      const rec = asRecord(entry);
      const code = rec?.['code'];
      const severity = rec?.['severity'];
      const message = rec?.['message'];
      blockers.push({
        code: typeof code === 'string' ? code : '',
        severity: typeof severity === 'string' ? severity : '',
        message: typeof message === 'string' ? message : '',
      });
    }
  }
  return { readiness, blockers };
}

/** Build a nested patch object from a path, e.g. ['transport','backend'] -> { transport: { backend: v } }. */
function buildPatch(path: readonly string[], value: unknown): Record<string, unknown> {
  const result: Record<string, unknown> = {};
  let cursor: Record<string, unknown> = result;
  for (let i = 0; i < path.length - 1; i += 1) {
    const key = path[i]!;
    const child: Record<string, unknown> = {};
    cursor[key] = child;
    cursor = child;
  }
  cursor[path[path.length - 1]!] = value;
  return result;
}

function featureLabel(status: FeatureStatus): string {
  switch (status) {
    case 'supported': return '支持';
    case 'planned': return '未实现';
    case 'unsupported': return '不支持';
    case 'unavailable': return '不可用';
    default: return status;
  }
}

function featureClass(status: FeatureStatus): string {
  switch (status) {
    case 'supported': return 'supported';
    case 'planned': return 'planned';
    case 'unsupported': return 'unsupported';
    case 'unavailable': return 'unsupported';
    default: return '';
  }
}

/* ------------------------------------------------------------------ *
 * Presentational components
 * ------------------------------------------------------------------ */

function Card({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="card">
      <h2 className="card-title">{title}</h2>
      {children}
    </section>
  );
}

function Badge({ tone, text }: { tone: string; text: string }) {
  return <span className={`badge ${tone}`}>{text}</span>;
}

function Stat({ label, value, tone }: { label: string; value: string; tone?: string }) {
  return (
    <div className="stat">
      <span className="stat-label">{label}</span>
      <span className={tone ? `stat-value ${tone}` : 'stat-value'}>{value}</span>
    </div>
  );
}

/** Custom DOM listbox: a button + an absolutely positioned menu. No native <select>. */
function Dropdown(props: DropdownProps) {
  const { id, label, value, options, openMenu, onToggle, onClose, onSelect } = props;
  const open = openMenu === id;
  const current = options.find((option) => option.value === value);
  return (
    <div className="dropdown">
      <span className="field-label">{label}</span>
      <button
        type="button"
        className={`dropdown-button ${open ? 'open' : ''}`}
        aria-haspopup="listbox"
        aria-expanded={open}
        onClick={() => (open ? onClose() : onToggle(id))}
      >
        <span>{current?.label ?? (value || '—')}</span>
        <span className="caret">▾</span>
      </button>
      {open && (
        <div className="dropdown-menu" role="listbox">
          {options.map((option) => (
            <button
              type="button"
              key={option.value}
              role="option"
              aria-selected={option.value === value}
              disabled={option.disabled ?? false}
              className={`dropdown-option ${option.value === value ? 'selected' : ''}`}
              onClick={() => {
                onSelect(option.value);
                onClose();
              }}
            >
              {option.label}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

function Slider({ label, value, min, max, step, onChange }: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (next: number) => void;
}) {
  return (
    <div className="control-row">
      <label className="control-label">
        {label}<span className="control-value">{value}</span>
      </label>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(event) => onChange(Number(event.currentTarget.value))}
      />
    </div>
  );
}

function Toggle({ label, checked, onChange }: {
  label: string;
  checked: boolean;
  onChange: (next: boolean) => void;
}) {
  return (
    <label className="control-row toggle-row">
      <span className="control-label">{label}</span>
      <input
        type="checkbox"
        checked={checked}
        onChange={(event) => onChange(event.currentTarget.checked)}
      />
    </label>
  );
}

function PassGraphView({ graph }: { graph: CompiledGraph }) {
  return (
    <div>
      <div className="meta-line">
        pipeline: {graph.pipelineId} · schemaVersion: {graph.schemaVersion} · inputMode: {graph.inputMode} · configHash: {graph.configHash}
      </div>
      <div className="table-wrap">
        <table className="table">
          <thead>
            <tr>
              <th>pass id</th><th>stage</th><th>milestone</th><th>timingGroup</th><th>reads</th><th>writes</th>
            </tr>
          </thead>
          <tbody>
            {graph.passes.map((pass) => (
              <tr key={pass.id}>
                <td className="code">{pass.id}</td>
                <td>{pass.stage}</td>
                <td>{pass.milestone}</td>
                <td>{pass.timingGroup}</td>
                <td>{pass.reads.join(', ') || '—'}</td>
                <td>{pass.writes.join(', ') || '—'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="sub-title">禁用的 Pass（{graph.disabled.length}）</div>
      {graph.disabled.length === 0 ? (
        <p className="muted">无</p>
      ) : (
        <ul className="disabled-list">
          {graph.disabled.map((entry) => (
            <li key={entry.id}>
              <span className="code">{entry.id}</span>
              {' — '}<span className="unsupported">disabled reason</span>: {entry.reason}
            </li>
          ))}
        </ul>
      )}
      <div className="sub-title">gateNotes</div>
      {graph.gateNotes.length === 0 ? (
        <p className="muted">无</p>
      ) : (
        <ul className="note-list">
          {graph.gateNotes.map((note, index) => <li key={index}>{note}</li>)}
        </ul>
      )}
    </div>
  );
}

function TimingView({ timing }: { timing: FrameTiming }) {
  return (
    <div>
      <div className="meta-line">
        frameIndex: {timing.frameIndex} · cpuFrameMs: {timing.cpuFrameMs.toFixed(2)} · gpuTotalMs: {timing.gpuTotalMs === null ? 'N/A' : timing.gpuTotalMs.toFixed(2)}
      </div>
      <div className="table-wrap">
        <table className="table">
          <thead>
            <tr><th>passId</th><th>timingGroup</th><th>cpuSubmitMs</th><th>gpuMs</th></tr>
          </thead>
          <tbody>
            {timing.passes.map((pass) => (
              <tr key={pass.passId}>
                <td className="code">{pass.passId}</td>
                <td>{pass.timingGroup}</td>
                <td>{pass.cpuSubmitMs.toFixed(3)}</td>
                <td>{pass.gpuMs === null ? 'N/A' : pass.gpuMs.toFixed(3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function FeatureMatrixView({ matrix }: { matrix: FeatureMatrix }) {
  return (
    <div>
      <div className="meta-line">
        backend: {matrix.backend} · threeRevision: {matrix.threeRevision} · features: {matrix.features.length}
      </div>
      <ul className="feature-list">
        {matrix.features.map((feature) => (
          <li key={feature.id} className="feature-row">
            <span className="code">{feature.id}</span>
            <Badge tone="subtle" text={feature.milestone} />
            <Badge tone={featureClass(feature.status)} text={featureLabel(feature.status)} />
            <div className="feature-reason">{feature.reason ?? '—'}</div>
          </li>
        ))}
      </ul>
      <p className="hint">unsupported = 不支持，planned = 未实现。此表为状态快照，非可用开关。</p>
    </div>
  );
}

function ChannelRow({ name, on }: { name: string; on: boolean }) {
  return (
    <li>
      <span className="code">{name}</span>
      <span className={on ? 'supported' : 'muted'}>{on ? '开 / on' : '关 / off'}</span>
    </li>
  );
}

/* ------------------------------------------------------------------ *
 * App
 * ------------------------------------------------------------------ */

export function App() {
  const canvasHostRef = useRef<HTMLDivElement>(null);
  const runtimeRef = useRef<RuntimeApi | null>(null);

  const [status, setStatus] = useState<RuntimeStatus | null>(null);
  const s = status ?? EMPTY_STATUS;

  const [config, setConfig] = useState<RendererConfig>(DEFAULT_RENDERER_CONFIG);
  const [configError, setConfigError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);

  const [scenes, setScenes] = useState<readonly SceneOption[]>([]);
  const [environments, setEnvironments] = useState<readonly EnvironmentOption[]>([]);
  const [verification, setVerification] = useState<VerificationData | null>(null);

  const [selectedScene, setSelectedScene] = useState<string>('t01_color_bounce_box');
  const [selectedPipeline, setSelectedPipeline] = useState<string>('deferred_screen_space');
  const [selectedInputSource, setSelectedInputSource] = useState<string>('live');
  const [selectedEnvironment, setSelectedEnvironment] = useState<string>('');
  const [selectedDebug, setSelectedDebug] = useState<string>('__final__');

  const [openMenu, setOpenMenu] = useState<string | null>(null);
  const [capture, setCapture] = useState<string | null>(null);

  /* Runtime owns the render loop and the three scene graph. React only
   * subscribes to status snapshots and issues commands. */
  useEffect(() => {
    const host = canvasHostRef.current;
    if (!host) return;
    let disposed = false;
    let unsubscribe: (() => void) | null = null;
    let runtime: RuntimeApi | null = null;
    try {
      const created = createRuntime({
        canvasHost: host,
        sceneIndexUrl: '/scenes/index.json',
        environmentIndexUrl: '/environments/index.json',
        verificationUrl: '/reports/p1/verification.json',
        featureMatrix: FEATURE_MATRIX_P1,
        initialConfig: DEFAULT_RENDERER_CONFIG,
      });
      runtime = created;
      runtimeRef.current = created;
      unsubscribe = created.subscribe((next) => {
        if (!disposed) setStatus(next);
      });
      setStatus(created.status());
      void created.start().catch((err: unknown) => {
        if (!disposed) setActionError(err instanceof Error ? err.message : String(err));
      });
    } catch (err) {
      if (!disposed) setActionError(err instanceof Error ? err.message : String(err));
    }
    return () => {
      disposed = true;
      if (unsubscribe) unsubscribe();
      if (runtime) runtime.dispose();
      runtimeRef.current = null;
    };
  }, []);

  /* Static indices + verification report are fetched by the DOM layer. */
  useEffect(() => {
    let cancelled = false;
    void (async () => {
      try {
        const [sceneData, environmentData, verificationData] = await Promise.all([
          fetchJson('/scenes/index.json'),
          fetchJson('/environments/index.json'),
          fetchJson('/reports/p1/verification.json'),
        ]);
        if (cancelled) return;
        const sceneParsed = toSceneOptions(sceneData);
        const environmentParsed = toEnvironmentOptions(environmentData);
        setScenes(sceneParsed.options);
        setEnvironments(environmentParsed.options);
        setVerification(toVerification(verificationData));
        setSelectedScene((current) => current || sceneParsed.defaultId || sceneParsed.options[0]?.sceneId || '');
        setSelectedEnvironment((current) => current || environmentParsed.defaultId || environmentParsed.options[0]?.presetId || '');
      } catch (err) {
        if (!cancelled) setActionError(err instanceof Error ? err.message : String(err));
      }
    })();
    return () => { cancelled = true; };
  }, []);

  /* Close any open listbox when clicking outside a dropdown. */
  useEffect(() => {
    if (openMenu === null) return;
    const onDocumentMouseDown = (event: MouseEvent): void => {
      const target = event.target;
      if (target instanceof Element && target.closest('.dropdown') !== null) return;
      setOpenMenu(null);
    };
    document.addEventListener('mousedown', onDocumentMouseDown);
    return () => document.removeEventListener('mousedown', onDocumentMouseDown);
  }, [openMenu]);

  const toggleMenu = (id: string): void => setOpenMenu((current) => (current === id ? null : id));
  const closeMenu = (): void => setOpenMenu(null);
  const common = (id: string) => ({ id, openMenu, onToggle: toggleMenu, onClose: closeMenu });

  const applyConfigPatch = (path: readonly string[], value: unknown): void => {
    const patch = buildPatch(path, value);
    const merged = deepMerge(config, patch);
    try {
      const parsed = parseConfig(merged);
      runtimeRef.current?.setConfig(parsed);
      setConfig(parsed);
      setConfigError(null);
    } catch (err) {
      setConfigError(err instanceof Error ? err.message : String(err));
    }
  };

  const invoke = (action: () => Promise<unknown>): void => {
    setActionError(null);
    void action().catch((err: unknown) => {
      setActionError(err instanceof Error ? err.message : String(err));
    });
  };

  const onSceneSelect = (value: string): void => {
    setSelectedScene(value);
    const runtime = runtimeRef.current;
    if (runtime) invoke(() => runtime.setScene(value));
  };

  const onPipelineSelect = (value: string): void => {
    setSelectedPipeline(value);
    runtimeRef.current?.setPipeline(value);
  };

  const onInputSourceSelect = (value: string): void => {
    if (value !== 'live' && value !== 'replay' && value !== 'scripted') return;
    setSelectedInputSource(value);
    runtimeRef.current?.setInputMode(value);
  };

  const onEnvironmentSelect = (value: string): void => {
    setSelectedEnvironment(value);
    const runtime = runtimeRef.current;
    if (runtime) invoke(() => runtime.setEnvironmentPreset(value));
  };

  const onDebugSelect = (value: string): void => {
    setSelectedDebug(value);
    const signal = FRAME_SIGNALS.find((entry) => entry === value);
    runtimeRef.current?.setDebugSignal(signal ?? null);
  };

  const onTogglePause = (): void => {
    runtimeRef.current?.setPaused(!s.paused);
  };

  const onStep = (): void => {
    const runtime = runtimeRef.current;
    if (!runtime) return;
    runtime.setPaused(true);
    runtime.stepFrame();
  };

  const onBenchmark = (arm: 'A' | 'B' | 'C' | 'D'): void => {
    const runtime = runtimeRef.current;
    if (runtime) invoke(() => runtime.runBenchmark(arm));
  };

  const onExport = (): void => {
    const runtime = runtimeRef.current;
    if (runtime) invoke(() => runtime.exportResult());
  };

  const onCapture = (): void => {
    const runtime = runtimeRef.current;
    if (!runtime) return;
    setActionError(null);
    void runtime.captureImage()
      .then((url) => setCapture(url))
      .catch((err: unknown) => {
        setActionError(err instanceof Error ? err.message : String(err));
      });
  };

  const onReset = (): void => {
    const parsed = parseConfig(DEFAULT_RENDERER_CONFIG);
    runtimeRef.current?.setConfig(parsed);
    setConfig(parsed);
    setConfigError(null);
  };

  const sceneOptions: readonly DropdownOption[] = scenes.map((scene) => ({
    value: scene.sceneId,
    label: scene.displayName,
  }));
  const environmentOptions: readonly DropdownOption[] = environments.map((environment) => ({
    value: environment.presetId,
    label: environment.label,
  }));

  const matrix: FeatureMatrix = s.featureMatrix ?? FEATURE_MATRIX_P1;
  const readiness: Record<string, string> = verification?.readiness ?? s.readiness;
  const blockers: ReadonlyArray<{ code: string; severity: string; message: string }> =
    verification?.blockers ?? s.blockers;
  const channels = s.environmentChannels;
  const logs = s.log.slice(-80);

  return (
    <div className="app">
      <aside className="panel">
        <header className="panel-header">
          <h1>Enjin WebGPU</h1>
          <p className="subtitle">统一屏幕空间渲染 · P2 控制面板</p>
        </header>

        <Card title="运行状态">
          <div className="status-grid">
            <Stat label="阶段 phase" value={s.phase} />
            <Stat label="后端 backend" value={s.backend} />
            <Stat label="WebGPU" value={s.webgpuAvailable ? '可用' : '不可用'} tone={s.webgpuAvailable ? 'supported' : 'unsupported'} />
            <Stat label="adapter" value={s.adapter} />
            <Stat label="FPS" value={s.fps.toFixed(1)} />
            <Stat label="GPU ms" value={s.gpuFrameMs === null ? 'N/A' : s.gpuFrameMs.toFixed(2)} />
            <Stat label="frameIndex" value={String(s.frameIndex)} />
            <Stat label="deviceLost" value={s.deviceLost ? '是' : '否'} tone={s.deviceLost ? 'unsupported' : 'supported'} />
            <Stat label="paused" value={s.paused ? '是' : '否'} />
            <Stat label="configHash" value={s.configHash} />
          </div>
          {(s.error || actionError || configError) && (
            <div className="error-box">
              {s.error && <div>运行时错误：{s.error}</div>}
              {actionError && <div>操作错误：{actionError}</div>}
              {configError && <div>配置校验失败（未应用）：{configError}</div>}
            </div>
          )}
          <div className="meta-line">
            sceneId: {s.sceneId} · pipelineId: {s.pipelineId} · inputMode: {s.inputMode} · debugSignal: {s.debugSignal ?? '最终输出'} · envPreset: {s.environmentPresetId ?? '—'}
          </div>
        </Card>

        <Card title="控制">
          <Dropdown {...common('scene')} label="场景" value={selectedScene} options={sceneOptions} onSelect={onSceneSelect} />
          <Dropdown {...common('pipeline')} label="管线" value={selectedPipeline} options={PIPELINE_OPTIONS} onSelect={onPipelineSelect} />
          <Dropdown {...common('inputSource')} label="输入模式（live / replay / scripted）" value={selectedInputSource} options={INPUT_SOURCE_OPTIONS} onSelect={onInputSourceSelect} />
          <Dropdown {...common('environment')} label="环境预设" value={selectedEnvironment} options={environmentOptions} onSelect={onEnvironmentSelect} />
          <Dropdown {...common('debug')} label="Debug View" value={selectedDebug} options={DEBUG_OPTIONS} onSelect={onDebugSelect} />

          <div className="btn-row">
            <button type="button" className="btn" onClick={onTogglePause}>{s.paused ? '继续' : '暂停'}</button>
            <button type="button" className="btn" onClick={onStep}>单帧</button>
          </div>
          <div className="btn-row">
            {(['A', 'B', 'C', 'D'] as const).map((arm) => (
              <button type="button" key={arm} className="btn" onClick={() => onBenchmark(arm)}>Benchmark {arm}</button>
            ))}
          </div>
          <div className="btn-row">
            <button type="button" className="btn" onClick={onExport}>导出结果</button>
            <button type="button" className="btn" onClick={onCapture}>截图</button>
          </div>
          {capture && (
            <div className="capture-box">
              <a href={capture} download="p2-capture.png" target="_blank" rel="noreferrer">下载截图</a>
              <img className="capture-img" src={capture} alt="截图" />
            </div>
          )}
        </Card>

        <Card title="配置编辑（deepMerge + parseConfig 严格校验）">
          <Dropdown {...common('cfg-inputMode')} label="inputMode" value={config.inputMode} options={CONFIG_INPUT_MODE_OPTIONS} onSelect={(value) => applyConfigPatch(['inputMode'], value)} />
          <Dropdown {...common('cfg-comparisonMode')} label="comparisonMode" value={config.comparisonMode} options={COMPARISON_MODE_OPTIONS} onSelect={(value) => applyConfigPatch(['comparisonMode'], value)} />
          <Dropdown {...common('cfg-transport-backend')} label="transport.backend" value={config.transport.backend} options={TRANSPORT_BACKEND_OPTIONS} onSelect={(value) => applyConfigPatch(['transport', 'backend'], value)} />
          <Slider label="transport.scale" value={config.transport.scale} min={0.05} max={1} step={0.05} onChange={(next) => applyConfigPatch(['transport', 'scale'], next)} />
          <Dropdown {...common('cfg-fog-mode')} label="fog.mode" value={config.fog.mode} options={FOG_MODE_OPTIONS} onSelect={(value) => applyConfigPatch(['fog', 'mode'], value)} />
          <Toggle label="fsss.enabled" checked={config.fsss.enabled} onChange={(next) => applyConfigPatch(['fsss', 'enabled'], next)} />
          <Toggle label="post.taa" checked={config.post.taa} onChange={(next) => applyConfigPatch(['post', 'taa'], next)} />
          <Slider label="post.exposureEV" value={config.post.exposureEV} min={-24} max={24} step={0.5} onChange={(next) => applyConfigPatch(['post', 'exposureEV'], next)} />
          <Dropdown {...common('cfg-ao')} label="lighting.aoBackend" value={config.lighting.aoBackend} options={AO_BACKEND_OPTIONS} onSelect={(value) => applyConfigPatch(['lighting', 'aoBackend'], value)} />
          <Dropdown {...common('cfg-shadow')} label="lighting.shadowFilter" value={config.lighting.shadowFilter} options={SHADOW_FILTER_OPTIONS} onSelect={(value) => applyConfigPatch(['lighting', 'shadowFilter'], value)} />
          <div className="btn-row">
            <button type="button" className="btn" onClick={onReset}>恢复默认</button>
          </div>
          {configError && <div className="error-box">解析失败（未应用）：{configError}</div>}
          <p className="hint">backend: {config.backend} · threeRevision: {config.threeRevision} · schemaVersion: {config.schemaVersion}</p>
        </Card>

        <Card title="编译后的 Pass 图">
          {s.graph === null ? <p className="muted">尚无编译图</p> : <PassGraphView graph={s.graph} />}
        </Card>

        <Card title="逐 Pass Timing">
          {s.lastTiming === null ? <p className="muted">尚无逐 pass timing</p> : <TimingView timing={s.lastTiming} />}
        </Card>

        <Card title="Feature Matrix">
          <FeatureMatrixView matrix={matrix} />
        </Card>

        <Card title="Readiness & Blockers（/reports/p1/verification.json）">
          <div className="sub-title">readiness</div>
          <div className="readiness-row">
            {Object.entries(readiness).length === 0 ? (
              <span className="muted">无数据</span>
            ) : Object.entries(readiness).map(([key, value]) => (
              <span key={key} className={`badge ${value === 'ready' ? 'supported' : 'planned'}`}>{key}: {value}</span>
            ))}
          </div>
          <div className="sub-title">blockers（{blockers.length}）</div>
          <ul className="blocker-list">
            {blockers.length === 0 ? (
              <li className="muted">无</li>
            ) : blockers.map((blocker, index) => (
              <li key={index} className="blocker-row">
                <span className={`badge ${blocker.severity === 'error' ? 'unsupported' : 'planned'}`}>{blocker.severity}</span>
                <span className="code">{blocker.code}</span>
                <span>{blocker.message}</span>
              </li>
            ))}
          </ul>
        </Card>

        <Card title="环境三路通道状态">
          <div className="meta-line">当前预设：{s.environmentPresetId ?? '—'}</div>
          {channels === null ? (
            <p className="muted">未加载</p>
          ) : (
            <ul className="channel-list">
              <ChannelRow name="background" on={channels.background} />
              <ChannelRow name="diffuseIrradiance" on={channels.diffuseIrradiance} />
              <ChannelRow name="specularRadiance" on={channels.specularRadiance} />
              <ChannelRow name="giMissFallback" on={channels.giMissFallback} />
            </ul>
          )}
        </Card>

        <Card title="运行日志（最多 80 行）">
          <div className="log">
            {logs.length === 0 ? (
              <div className="muted">暂无日志</div>
            ) : logs.map((line, index) => (
              <div key={index} className="log-line">{line}</div>
            ))}
          </div>
          <div className="meta-line">共 {s.log.length} 行，显示最后 {logs.length} 行（DOM 上限 80）</div>
        </Card>
      </aside>

      <main id="viewport" className="viewport" ref={canvasHostRef} />
    </div>
  );
}
