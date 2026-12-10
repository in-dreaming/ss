import { useCallback, useEffect, useRef, useState } from 'react';
import type { ReactElement } from 'react';
import type { RuntimeApi, RuntimeStatus } from '../runtime/types.js';
import type { PostPresetId } from '../render/post/postPresets.js';
import type { FeatureMatrix, RendererConfig } from '../contracts/index.js';
import {
  DEFAULT_RENDERER_CONFIG,
  FRAME_SIGNALS,
  deepMerge,
  parseConfig,
} from '../contracts/index.js';
import { FEATURE_MATRIX_P1 } from '../contracts/feature-matrix.js';
import type { ScreenOracleRunResult } from '../benchmark/screenOracle.js';
import { createRuntime } from '../runtime/createRuntime.js';
import {
  EMPTY_STATUS,
  FALLBACK_MATRIX,
  PAGE_TABS,
  SHORTCUTS,
  buildPatch,
  fetchJson,
  isAntialiasingMode,
  toEnvironmentOptions,
  toSceneOptions,
  toVerification,
} from './hud/constants.js';

/**
 * Interactive HUD bootstrap: keep `DEFAULT_RENDERER_CONFIG` for harnesses
 * (`strict_screen` / black-room), but start the visual lab in presentation so
 * SSR misses get IBL fill instead of solid black blocks, and so heavy scenes
 * are not forced into the all-zero radiance field.
 */
const INTERACTIVE_RENDERER_CONFIG: RendererConfig = parseConfig({
  ...DEFAULT_RENDERER_CONFIG,
  inputMode: 'presentation',
  lighting: {
    ...DEFAULT_RENDERER_CONFIG.lighting,
    environmentDiffuse: true,
    environmentSpecular: true,
    shadowCascades: 4,
    shadowFilter: 'pcss',
  },
  transport: {
    ...DEFAULT_RENDERER_CONFIG.transport,
    missPolicy: 'environment_fallback',
  },
  reflection: {
    ...DEFAULT_RENDERER_CONFIG.reflection,
    scale: 1,
    fallback: 'environment',
    historyMaxFrames: 8,
  },
  post: {
    ...DEFAULT_RENDERER_CONFIG.post,
    bloom: true,
  },
});
import type {
  BlockerRow,
  Detail,
  EnvironmentOption,
  HudActions,
  MenuState,
  PageCtx,
  PageId,
  SceneOption,
  VerificationData,
} from './hud/types.js';
import { Hint } from './hud/primitives.js';
import { DetailDrawer } from './hud/DetailDrawer.js';
import {
  BenchmarkPage, DiagnosticsPage, GraphPage, OverviewPage, RenderPage, ScenePage,
} from './hud/pages.js';

/* ------------------------------------------------------------------ *
 * L0 status-bar chip
 * ------------------------------------------------------------------ */

function SbChip({ label, value, tone }: {
  label: string; value: string; tone?: string | undefined;
}): ReactElement {
  return (
    <span className="sb-chip">
      <i>{label}</i>
      <b className={tone ? `mono ${tone}` : 'mono'}>{value}</b>
    </span>
  );
}

/* ------------------------------------------------------------------ *
 * App
 * ------------------------------------------------------------------ */

export function App(): ReactElement {
  const canvasHostRef = useRef<HTMLDivElement>(null);
  const runtimeRef = useRef<RuntimeApi | null>(null);

  const [status, setStatus] = useState<RuntimeStatus | null>(null);
  const s = status ?? EMPTY_STATUS;

  const [config, setConfig] = useState<RendererConfig>(INTERACTIVE_RENDERER_CONFIG);
  const [configError, setConfigError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);

  const [scenes, setScenes] = useState<readonly SceneOption[]>([]);
  const [environments, setEnvironments] = useState<readonly EnvironmentOption[]>([]);
  const [verification, setVerification] = useState<VerificationData | null>(null);

  const [selectedScene, setSelectedScene] = useState<string>('t01_color_bounce_box');
  const [selectedLightRig, setSelectedLightRig] = useState<string>('scene_default');
  const [selectedPipeline, setSelectedPipeline] = useState<string>('deferred_screen_space');
  const [selectedInputSource, setSelectedInputSource] = useState<string>('live');
  const [selectedEnvironment, setSelectedEnvironment] = useState<string>('');
  const [selectedDebug, setSelectedDebug] = useState<string>('__final__');

  const [openMenu, setOpenMenu] = useState<string | null>(null);
  const [capture, setCapture] = useState<string | null>(null);
  const [screenOracle, setScreenOracle] = useState<ScreenOracleRunResult | null>(null);
  const [screenOracleRunning, setScreenOracleRunning] = useState(false);

  /* HUD chrome state */
  const [hudVisible, setHudVisible] = useState(true);
  const [hudMinimized, setHudMinimized] = useState(false);
  const [statusCollapsed, setStatusCollapsed] = useState(false);
  const [page, setPage] = useState<PageId>('overview');
  const [helpOpen, setHelpOpen] = useState(false);
  const [detail, setDetail] = useState<Detail | null>(null);

  /* Runtime owns the render loop and the three scene graph. React only
   * subscribes to status snapshots and issues commands. No StrictMode. */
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
        initialConfig: INTERACTIVE_RENDERER_CONFIG,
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

  /* The runtime owns these values. setScene / setInputMode / setEnvironmentPreset
   * are also invoked by replay, benchmarks and the headless harness, so the
   * comboboxes must follow status() rather than being purely local UI state;
   * otherwise the HUD keeps showing e.g. T01 while the renderer draws San
   * Miguel. Selection handlers still set the local value first for instant
   * feedback, and status() corrects it if a command fails or is overridden. */
  useEffect(() => {
    if (!status) return;
    if (status.sceneId) setSelectedScene(status.sceneId);
    if (status.pipelineId) setSelectedPipeline(status.pipelineId);
    if (status.inputMode) setSelectedInputSource(status.inputMode);
    if (status.environmentPresetId) setSelectedEnvironment(status.environmentPresetId);
  }, [status]);

  /* Close any open listbox when clicking outside a dropdown. The menu is
   * portaled to <body>, so both .combobox and .combobox-menu must be exempt. */
  useEffect(() => {
    if (openMenu === null) return;
    const onDocumentMouseDown = (event: MouseEvent): void => {
      const target = event.target;
      if (target instanceof Element
        && (target.closest('.combobox') !== null || target.closest('.combobox-menu') !== null)) return;
      setOpenMenu(null);
    };
    document.addEventListener('mousedown', onDocumentMouseDown);
    return () => document.removeEventListener('mousedown', onDocumentMouseDown);
  }, [openMenu]);

  /* ---------------- commands ---------------- */

  const closeMenu = useCallback((): void => setOpenMenu(null), []);
  const toggleMenu = useCallback((id: string): void => {
    setOpenMenu((current) => (current === id ? null : id));
  }, []);

  const invoke = useCallback((action: () => Promise<unknown>): void => {
    setActionError(null);
    void action().catch((err: unknown) => {
      setActionError(err instanceof Error ? err.message : String(err));
    });
  }, []);

  const onConfigPatch = useCallback((path: readonly string[], value: unknown): void => {
    const merged = deepMerge(config, buildPatch(path, value));
    try {
      const parsed = parseConfig(merged);
      runtimeRef.current?.setConfig(parsed);
      setConfig(parsed);
      setConfigError(null);
    } catch (err) {
      setConfigError(err instanceof Error ? err.message : String(err));
    }
  }, [config]);

  const onConfigReset = useCallback((): void => {
    const parsed = parseConfig(INTERACTIVE_RENDERER_CONFIG);
    runtimeRef.current?.setConfig(parsed);
    setConfig(parsed);
    setConfigError(null);
  }, []);

  const onTogglePause = useCallback((): void => {
    const runtime = runtimeRef.current;
    if (runtime) runtime.setPaused(!runtime.status().paused);
  }, []);

  const onStep = useCallback((): void => {
    const runtime = runtimeRef.current;
    if (!runtime) return;
    runtime.setPaused(true);
    runtime.stepFrame();
  }, []);

  const onSceneSelect = useCallback((value: string): void => {
    setSelectedScene(value);
    setSelectedLightRig('scene_default');
    const runtime = runtimeRef.current;
    if (runtime) invoke(() => runtime.setScene(value));
  }, [invoke]);

  const onLightRigSelect = useCallback((value: string): void => {
    setSelectedLightRig(value);
    const runtime = runtimeRef.current;
    if (!runtime) return;
    if (value === 'stress_1024_lights' || value === 'stress_4096_lights' || value === 'tsm_12_points') {
      runtime.setChapter14LightRig(value);
      setConfig(runtime.getConfig());
      return;
    }
    const preset = value === 'scene_default' ? null : value;
    invoke(() => runtime.setLightRigPreset(preset).then(() => {
      // The preset may patch lighting.maxLights / shadowCascades / etc.
      setConfig(runtime.getConfig());
    }));
  }, [invoke]);

  const onPipelineSelect = useCallback((value: string): void => {
    setSelectedPipeline(value);
    runtimeRef.current?.setPipeline(value);
  }, []);

  const onInputSourceSelect = useCallback((value: string): void => {
    if (value !== 'live' && value !== 'replay' && value !== 'scripted') return;
    setSelectedInputSource(value);
    runtimeRef.current?.setInputMode(value);
  }, []);

  const onEnvironmentSelect = useCallback((value: string): void => {
    setSelectedEnvironment(value);
    const runtime = runtimeRef.current;
    if (runtime) invoke(() => runtime.setEnvironmentPreset(value));
  }, [invoke]);

  const onDebugSelect = useCallback((value: string): void => {
    setSelectedDebug(value);
    if (value === '__final__') {
      runtimeRef.current?.setDebugSignal(null);
      return;
    }
    const signal = FRAME_SIGNALS.find((entry) => entry === value)
      ?? (value.includes(':') ? (value as unknown as typeof FRAME_SIGNALS[number]) : undefined);
    runtimeRef.current?.setDebugSignal(signal ?? null);
  }, []);

  const onAntialiasing = useCallback((value: string): void => {
    if (!isAntialiasingMode(value)) return;
    runtimeRef.current?.setAntialiasing(value);
  }, []);

  const onResetCamera = useCallback((): void => {
    runtimeRef.current?.resetCamera();
  }, []);

  const onOrbitToggle = useCallback((next: boolean): void => {
    runtimeRef.current?.setOrbitEnabled(next);
  }, []);

  const onBenchmark = useCallback((arm: 'A' | 'B' | 'C' | 'D'): void => {
    const runtime = runtimeRef.current;
    if (runtime) invoke(() => runtime.runBenchmark(arm));
  }, [invoke]);

  const onBenchmarkSuite = useCallback((arms: readonly ('A' | 'B' | 'C' | 'D')[]): void => {
    const runtime = runtimeRef.current;
    if (runtime) invoke(() => runtime.runBenchmarkSuite({ arms }));
  }, [invoke]);

  const onDeterministicCapture = useCallback((enabled: boolean): void => {
    runtimeRef.current?.setDeterministicCapture(enabled);
  }, []);

  const onScientificNeutralPost = useCallback((): void => {
    const runtime = runtimeRef.current;
    if (!runtime) return;
    runtime.applyScientificNeutralPost();
    setConfig(runtime.getConfig());
  }, []);

  const onApplyPostPreset = useCallback((presetId: PostPresetId): void => {
    const runtime = runtimeRef.current;
    if (!runtime) return;
    runtime.applyPostPreset(presetId);
    setConfig(runtime.getConfig());
  }, []);

  const onLoadCubeLut = useCallback((cubeText: string | null): void => {
    const runtime = runtimeRef.current;
    if (!runtime) return;
    try {
      setActionError(null);
      runtime.setExternalCubeLut(cubeText);
    } catch (err: unknown) {
      setActionError(err instanceof Error ? err.message : String(err));
    }
  }, []);

  const onApplyRainyNightPreset = useCallback((): void => {
    const runtime = runtimeRef.current;
    if (!runtime) return;
    runtime.applyRainyNightPreset();
    setConfig(runtime.getConfig());
  }, []);

  const onSplitScreenPatch = useCallback(
    (patch: Parameters<HudActions['onSplitScreenPatch']>[0]): void => {
      const runtime = runtimeRef.current;
      if (runtime) invoke(() => runtime.setSplitScreen(patch));
    },
    [invoke],
  );

  const onRefreshSplitCompare = useCallback((): void => {
    const runtime = runtimeRef.current;
    if (runtime) invoke(() => runtime.refreshSplitCompare());
  }, [invoke]);

  const onRunScreenOracle = useCallback((spp = 64): void => {
    const runtime = runtimeRef.current;
    if (!runtime || screenOracleRunning) return;
    setActionError(null);
    setScreenOracleRunning(true);
    void runtime.runScreenOracle({ samplesPerPixel: spp })
      .then((res) => setScreenOracle(res))
      .catch((err: unknown) => {
        setActionError(err instanceof Error ? err.message : String(err));
      })
      .finally(() => setScreenOracleRunning(false));
  }, [screenOracleRunning]);

  const onExport = useCallback((): void => {
    const runtime = runtimeRef.current;
    if (runtime) invoke(() => runtime.exportResult());
  }, [invoke]);

  const onCapture = useCallback((): void => {
    const runtime = runtimeRef.current;
    if (!runtime) return;
    setActionError(null);
    void runtime.captureImage()
      .then((url) => setCapture(url))
      .catch((err: unknown) => {
        setActionError(err instanceof Error ? err.message : String(err));
      });
  }, []);

  const gotoPage = useCallback((next: PageId): void => {
    setPage(next);
    closeMenu();
  }, [closeMenu]);

  const hideHud = useCallback((): void => {
    setHudVisible(false);
    closeMenu();
    setHelpOpen(false);
  }, [closeMenu]);

  /* ---------------- global shortcuts ---------------- */

  useEffect(() => {
    const onKey = (event: KeyboardEvent): void => {
      if (event.key === 'Escape') {
        setDetail(null);
        setHelpOpen(false);
        closeMenu();
        return;
      }
      const target = event.target;
      if (target instanceof HTMLElement) {
        const tag = target.tagName;
        if (tag === 'INPUT' || tag === 'TEXTAREA' || target.isContentEditable) return;
        if (event.key === ' '
          && (tag === 'BUTTON' || target.getAttribute('role') === 'option')) return;
      }
      if (event.ctrlKey || event.metaKey || event.altKey) return;
      switch (event.key) {
        case 'h':
        case 'H':
        case '`':
          setHudVisible((visible) => !visible);
          closeMenu();
          break;
        case '1': gotoPage('overview'); break;
        case '2': gotoPage('scene'); break;
        case '3': gotoPage('render'); break;
        case '4': gotoPage('graph'); break;
        case '5': gotoPage('diagnostics'); break;
        case '6': gotoPage('benchmark'); break;
        case ' ':
          event.preventDefault();
          onTogglePause();
          break;
        case '.': onStep(); break;
        case 'g':
        case 'G': gotoPage('graph'); break;
        case 'f':
        case 'F': gotoPage('overview'); break;
        case '?': setHelpOpen((open) => !open); break;
        default: break;
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [closeMenu, gotoPage, onTogglePause, onStep]);

  /* ---------------- derived view model ---------------- */

  const matrix: FeatureMatrix = s.featureMatrix ?? FALLBACK_MATRIX;
  const readiness: Readonly<Record<string, string>> = verification?.readiness ?? s.readiness;
  const blockers: readonly BlockerRow[] = verification?.blockers ?? s.blockers.map((entry) => ({
    code: entry.code,
    severity: entry.severity,
    message: entry.message,
    extra: {},
  }));
  const logs = s.log.slice(-80);

  const menu: MenuState = { open: openMenu, toggle: toggleMenu, close: closeMenu };
  const actions: HudActions = {
    onSceneSelect,
    onLightRigSelect,
    onPipelineSelect,
    onInputSourceSelect,
    onEnvironmentSelect,
    onDebugSelect,
    onAntialiasing,
    onResetCamera,
    onOrbitToggle,
    onTogglePause,
    onStep,
    onConfigPatch,
    onConfigReset,
    onScientificNeutralPost,
    onApplyPostPreset,
    onLoadCubeLut,
    onApplyRainyNightPreset,
    onBenchmark,
    onBenchmarkSuite,
    onDeterministicCapture,
    onSplitScreenPatch,
    onRefreshSplitCompare,
    onRunScreenOracle,
    onExport,
    onCapture,
  };
  const ctx: PageCtx = {
    s,
    config,
    scenes,
    environments,
    verification,
    matrix,
    readiness,
    blockers,
    logs,
    selectedScene,
    selectedLightRig,
    selectedPipeline,
    selectedInputSource,
    selectedEnvironment,
    selectedDebug,
    capture,
    screenOracle,
    screenOracleRunning,
    configError,
    actionError,
    actions,
    menu,
    openDetail: setDetail,
  };

  let pageElement: ReactElement;
  switch (page) {
    case 'overview': pageElement = <OverviewPage ctx={ctx} />; break;
    case 'scene': pageElement = <ScenePage ctx={ctx} />; break;
    case 'render': pageElement = <RenderPage ctx={ctx} />; break;
    case 'graph': pageElement = <GraphPage ctx={ctx} />; break;
    case 'diagnostics': pageElement = <DiagnosticsPage ctx={ctx} />; break;
    case 'benchmark': pageElement = <BenchmarkPage ctx={ctx} />; break;
    default: pageElement = <OverviewPage ctx={ctx} />; break;
  }
  const pageLabel = PAGE_TABS.find((tab) => tab.id === page)?.label ?? '';

  /* ---------------- L0 status bar ---------------- */

  const statusBar = statusCollapsed ? (
    <div className="status-bar collapsed">
      <button type="button" className="sb-mini" onClick={() => setStatusCollapsed(false)}>
        <span className="sb-dot" /> {s.phase} · {s.fps.toFixed(0)} FPS · 展开状态条
      </button>
    </div>
  ) : (
    <div className="status-bar">
      <SbChip
        label="phase"
        value={s.phase}
        tone={s.phase === 'error' ? 'unsupported' : s.phase === 'ready' ? 'supported' : 'planned'}
      />
      <SbChip label="backend" value={s.backend} />
      <SbChip label="FPS" value={s.fps.toFixed(1)} />
      <SbChip label="GPU ms" value={s.gpuFrameMs === null ? 'N/A' : s.gpuFrameMs.toFixed(2)} />
      <SbChip label="frame" value={String(s.frameIndex)} />
      <SbChip label="scene" value={s.sceneId} />
      <SbChip label="input" value={s.inputMode} />
      <SbChip label="AA" value={s.antialiasing.mode} />
      {s.deterministicCapture && (
        <SbChip label="det" value={`f${s.deterministicSeedFrame}`} tone="supported" />
      )}
      {s.splitScreen.enabled && (
        <SbChip label="split" value={`${Math.round(s.splitScreen.splitPosition * 100)}%`} tone="planned" />
      )}
      <SbChip label="hash" value={s.configHash} />
      <SbChip label="lost" value={s.deviceLost ? '是' : '否'} tone={s.deviceLost ? 'unsupported' : 'supported'} />
      {s.error !== null && <span className="sb-chip sb-error"><i>error</i><b>{s.error}</b></span>}
      {s.sceneLoading && (
        <span className="sb-chip sb-loading">
          <i>loading</i><b>{s.sceneLoadMessage ?? '加载场景中…'}</b>
        </span>
      )}
      <button
        type="button"
        className="sb-toggle"
        title="折叠成迷你胶囊"
        onClick={() => setStatusCollapsed(true)}
      >
        －
      </button>
    </div>
  );

  /* ---------------- L1 main HUD ---------------- */

  const tabs = (
    <header className="hud-tabs">
      {PAGE_TABS.map((tab) => (
        <button
          type="button"
          key={tab.id}
          data-hud-tab={tab.id}
          className={`hud-tab ${page === tab.id ? 'active' : ''}`}
          title={`快捷键 ${tab.key}`}
          onClick={() => gotoPage(tab.id)}
        >
          <span className="tab-key">{tab.key}</span>{tab.label}
        </button>
      ))}
      <div className="hud-tabs-spacer" />
      <button
        type="button"
        className="icon-btn"
        title="快捷键帮助（?）"
        onClick={() => setHelpOpen((open) => !open)}
      >?</button>
      <button
        type="button"
        className="icon-btn"
        title="最小化 HUD"
        onClick={() => { setHudMinimized(true); closeMenu(); }}
      >▁</button>
      <button type="button" className="icon-btn" title="隐藏 HUD（H）" onClick={hideHud}>✕</button>
    </header>
  );

  const onSplitPointerDown = useCallback((event: React.PointerEvent<HTMLDivElement>): void => {
    event.preventDefault();
    event.stopPropagation();
    const el = event.currentTarget;
    el.setPointerCapture(event.pointerId);
    let pendingPos: number | null = null;
    let rafHandle = 0;
    const flush = (): void => {
      rafHandle = 0;
      if (pendingPos === null) return;
      const pos = pendingPos;
      pendingPos = null;
      void runtimeRef.current?.setSplitScreen({ splitPosition: pos });
    };
    const scheduleFromClientX = (clientX: number): void => {
      const w = window.innerWidth || 1;
      pendingPos = Math.min(0.95, Math.max(0.05, clientX / w));
      if (!rafHandle) rafHandle = requestAnimationFrame(flush);
    };
    scheduleFromClientX(event.clientX);
    const onMove = (e: PointerEvent): void => scheduleFromClientX(e.clientX);
    const onUp = (e: PointerEvent): void => {
      if (rafHandle) cancelAnimationFrame(rafHandle);
      flush();
      el.releasePointerCapture(e.pointerId);
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
      window.removeEventListener('pointercancel', onUp);
    };
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    window.addEventListener('pointercancel', onUp);
  }, []);

  return (
    <div className="app">
      <div id="viewport" className="viewport" ref={canvasHostRef} />
      {s.splitScreen.enabled && (
        <div className="split-wipe-overlay" data-split-wipe="">
          <div className="split-wipe-badge left">L · {s.splitScreen.leftLabel}</div>
          <div className="split-wipe-badge right">R · {s.splitScreen.rightLabel}</div>
          <div
            className="split-wipe-handle"
            data-split-handle=""
            style={{ left: `${(s.splitScreen.splitPosition * 100).toFixed(2)}%` }}
            onPointerDown={onSplitPointerDown}
            title="左右拖动分界线对比"
          >
            <div className="split-wipe-line" />
            <div className="split-wipe-knob">⇄</div>
          </div>
        </div>
      )}
      <div className="hud-root" data-hud-root="">
        {!hudVisible && (
          <button type="button" className="hud-restore" onClick={() => setHudVisible(true)}>
            HUD · 按 H 显示
          </button>
        )}
        {hudVisible && (
          <>
            {statusBar}
            {hudMinimized ? (
              <button
                type="button"
                className="hud-minimized-pill"
                onClick={() => setHudMinimized(false)}
              >
                ▣ 展开 HUD · {pageLabel}
              </button>
            ) : (
              <section className={`hud-panel page-${page}`}>
                {tabs}
                <div className="hud-body" key={page}>{pageElement}</div>
                <footer className="hud-footer">
                  <span className="hud-footer-page">{pageLabel}</span>
                  <span>H 隐藏 · 1–6 切页 · Space 暂停 · . 单帧 · G 图 · F 概览 · ? 帮助</span>
                </footer>
              </section>
            )}

            {helpOpen && (
              <div className="help-popover">
                <header className="detail-header">
                  <span className="detail-title">快捷键</span>
                  <button
                    type="button"
                    className="icon-btn"
                    aria-label="关闭帮助"
                    onClick={() => setHelpOpen(false)}
                  >✕</button>
                </header>
                <ul className="shortcut-list">
                  {SHORTCUTS.map((shortcut) => (
                    <li key={shortcut.keys}>
                      <kbd>{shortcut.keys}</kbd><span>{shortcut.label}</span>
                    </li>
                  ))}
                </ul>
                <Hint>
                  焦点在 input / textarea / 自定义下拉搜索框内时不会吞按键；Esc 始终可关闭浮层与菜单。
                </Hint>
              </div>
            )}

            {detail !== null && (
              <DetailDrawer
                detail={detail}
                graph={s.graph}
                timing={s.lastTiming}
                matrix={matrix}
                blockers={blockers}
                onClose={() => setDetail(null)}
              />
            )}
          </>
        )}
      </div>
    </div>
  );
}
