import type { ReactElement } from 'react';
import { Combobox } from '../components/Combobox.js';
import { GraphView } from '../components/GraphView.js';
import type { GraphCallbacks } from '../components/GraphView.js';
import {
  AA_OPTIONS,
  AO_BACKEND_OPTIONS,
  BENCHMARK_ORDERING_OPTIONS,
  COMPARISON_MODE_OPTIONS,
  CONFIG_INPUT_MODE_OPTIONS,
  DEBUG_OPTIONS,
  FSSS_VARIANT_OPTIONS,
  FOG_MODE_OPTIONS,
  FOG_TRANSMITTANCE_OPTIONS,
  HISTORY_START_OPTIONS,
  INERT_CONFIG_NOTE,
  INPUT_SOURCE_OPTIONS,
  LIGHT_RIG_OPTIONS,
  MAX_LIGHTS_OPTIONS,
  MISS_POLICY_OPTIONS,
  PIPELINE_OPTIONS,
  REFLECTION_FALLBACK_OPTIONS,
  SHADOW_CASCADE_OPTIONS,
  SHADOW_FILTER_OPTIONS,
  TRANSPORT_BACKEND_OPTIONS,
  featureClass,
  featureLabel,
  fmtVec3,
  tierLabel,
} from './constants.js';
import {
  Badge, BigStat, BtnRow, ChannelRow, ErrorBox, Hint, MetaLine, Section, Slider, Stat, Toggle,
} from './primitives.js';
import type { DropdownOption, PageCtx } from './types.js';

/* ------------------------------------------------------------------ *
 * Thin Combobox wrapper: one open-menu id for the whole HUD.
 * ------------------------------------------------------------------ */

interface DDProps {
  readonly ctx: PageCtx;
  readonly id: string;
  readonly label: string;
  readonly value: string;
  readonly options: readonly DropdownOption[];
  readonly onSelect: (value: string) => void;
  readonly searchable?: boolean | undefined;
}

function DD({ ctx, id, label, value, options, onSelect, searchable = false }: DDProps): ReactElement {
  return (
    <Combobox
      id={id}
      label={label}
      value={value}
      options={options}
      open={ctx.menu.open === id}
      searchable={searchable}
      onToggle={ctx.menu.toggle}
      onClose={ctx.menu.close}
      onSelect={onSelect}
    />
  );
}

function sceneOptions(ctx: PageCtx): readonly DropdownOption[] {
  return ctx.scenes.map((scene) => ({ value: scene.sceneId, label: scene.displayName }));
}

function environmentOptions(ctx: PageCtx): readonly DropdownOption[] {
  return ctx.environments.map((env) => ({ value: env.presetId, label: env.label }));
}

function pipelineOptions(ctx: PageCtx): readonly DropdownOption[] {
  if (ctx.s.pipelines.length === 0) return PIPELINE_OPTIONS;
  return ctx.s.pipelines.map((p) => ({
    value: p.id,
    label: `${p.id}（${p.label} · ${p.passCount} passes）`,
  }));
}

function debugOptions(ctx: PageCtx): readonly DropdownOption[] {
  const known = new Set<string>(DEBUG_OPTIONS.map((o) => o.value));
  const extra = (ctx.s.graph?.resources ?? [])
    .filter((r) => !known.has(r.signal))
    .map((r): DropdownOption => ({ value: r.signal, label: r.signal }));
  return extra.length > 0 ? [...DEBUG_OPTIONS, ...extra] : DEBUG_OPTIONS;
}

function SceneLoading({ ctx }: { ctx: PageCtx }): ReactElement | null {
  const { s } = ctx;
  if (!s.sceneLoading && s.sceneLoadMessage === null) return null;
  return (
    <div className="loading-box">
      {s.sceneLoading && <><span className="spinner" /> 正在加载场景…</>}
      {s.sceneLoadMessage !== null && <div className="loading-msg">{s.sceneLoadMessage}</div>}
    </div>
  );
}

/* ------------------------------------------------------------------ *
 * Page 1 — 概览
 * ------------------------------------------------------------------ */

export function OverviewPage({ ctx }: { ctx: PageCtx }): ReactElement {
  const { s, actions } = ctx;
  const channels = s.environmentChannels;
  const aa = s.antialiasing;
  return (
    <>
      <div className="big-stats">
        <BigStat label="FPS" value={s.fps.toFixed(1)} sub="帧率" tone={s.fps > 0 ? 'supported' : ''} />
        <BigStat
          label="GPU ms"
          value={s.gpuFrameMs === null ? 'N/A' : s.gpuFrameMs.toFixed(2)}
          sub="整帧 timestamp"
        />
        <BigStat label="frameIndex" value={String(s.frameIndex)} sub="帧号" />
        <BigStat
          label="phase"
          value={s.phase}
          sub={s.paused ? '已暂停' : '运行中'}
          tone={s.phase === 'error' ? 'unsupported' : s.phase === 'ready' ? 'supported' : 'planned'}
        />
      </div>

      {(s.error !== null || ctx.actionError !== null || ctx.configError !== null) && (
        <ErrorBox>
          {s.error !== null && <div>运行时错误：{s.error}</div>}
          {ctx.actionError !== null && <div>操作错误：{ctx.actionError}</div>}
          {ctx.configError !== null && <div>配置校验失败（未应用）：{ctx.configError}</div>}
        </ErrorBox>
      )}
      {s.deviceLost && <ErrorBox><div>WebGPU device lost —— 渲染已中断。</div></ErrorBox>}
      <SceneLoading ctx={ctx} />

      <Section title="快捷控制（场景 / 管线 / 环境 / 输入 / debug）" defaultOpen>
        <DD ctx={ctx} id="ov-scene" label="场景" value={ctx.selectedScene} options={sceneOptions(ctx)} onSelect={actions.onSceneSelect} />
        <DD ctx={ctx} id="ov-pipeline" label="管线" value={ctx.selectedPipeline} options={pipelineOptions(ctx)} onSelect={actions.onPipelineSelect} />
        <DD ctx={ctx} id="ov-env" label="环境预设" value={ctx.selectedEnvironment} options={environmentOptions(ctx)} onSelect={actions.onEnvironmentSelect} />
        <DD ctx={ctx} id="ov-input" label="输入模式" value={ctx.selectedInputSource} options={INPUT_SOURCE_OPTIONS} onSelect={actions.onInputSourceSelect} />
        <DD ctx={ctx} id="ov-debug" label="Debug View" value={ctx.selectedDebug} options={debugOptions(ctx)} onSelect={actions.onDebugSelect} searchable />
        <BtnRow>
          <button type="button" className="btn" onClick={actions.onTogglePause}>
            {s.paused ? '继续' : '暂停'}（Space）
          </button>
          <button type="button" className="btn" onClick={actions.onStep}>单帧（.）</button>
        </BtnRow>
      </Section>

      <Section title="抗锯齿（AA）" defaultOpen badge={aa.mode}>
        <DD ctx={ctx} id="ov-aa" label="模式" value={aa.mode} options={AA_OPTIONS} onSelect={actions.onAntialiasing} />
        <div className="status-grid">
          <Stat label="msaaSamples" value={String(aa.msaaSamples)} />
          <Stat label="fxaaEnabled" value={aa.fxaaEnabled ? '是' : '否'} tone={aa.fxaaEnabled ? 'supported' : ''} />
        </div>
        <Hint>{aa.taaNote}</Hint>
      </Section>

      <Section title="相机" defaultOpen>
        <div className="status-grid">
          <Stat label="position" value={fmtVec3(s.camera.position)} />
          <Stat label="target" value={fmtVec3(s.camera.target)} />
          <Stat label="fov" value={`${s.camera.fovDegrees.toFixed(1)}°`} />
          <Stat label="near / far" value={`${s.camera.near} / ${s.camera.far}`} />
        </div>
        <Toggle
          label="orbit 启用"
          checked={s.camera.orbitEnabled}
          onChange={actions.onOrbitToggle}
          hint="仅 live 模式可用"
        />
        <BtnRow>
          <button type="button" className="btn" onClick={actions.onResetCamera}>重置相机</button>
        </BtnRow>
      </Section>

      <Section title="环境四路通道" defaultOpen badge={s.environmentPresetId ?? '—'}>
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
      </Section>

      <Section title="运行状态明细" defaultOpen={false}>
        <div className="status-grid">
          <Stat label="backend" value={s.backend} />
          <Stat label="adapter" value={s.adapter} />
          <Stat label="WebGPU" value={s.webgpuAvailable ? '可用' : '不可用'} tone={s.webgpuAvailable ? 'supported' : 'unsupported'} />
          <Stat label="deviceLost" value={s.deviceLost ? '是' : '否'} tone={s.deviceLost ? 'unsupported' : 'supported'} />
          <Stat label="sceneId" value={s.sceneId} />
          <Stat label="pipelineId" value={s.pipelineId} />
          <Stat label="inputMode (loop)" value={s.inputMode} />
          <Stat label="configInputMode" value={s.configInputMode} />
          <Stat label="pipeline" value={s.pipelineNote} />
          <Stat label="debugSignal" value={s.debugSignal ?? '最终输出'} />
          <Stat label="configHash" value={s.configHash} />
          <Stat label="AA" value={aa.mode} />
        </div>
      </Section>
    </>
  );
}

/* ------------------------------------------------------------------ *
 * Page 2 — 场景
 * ------------------------------------------------------------------ */

export function ScenePage({ ctx }: { ctx: PageCtx }): ReactElement {
  const { s, actions } = ctx;
  return (
    <>
      <SceneLoading ctx={ctx} />
      {s.error !== null && <ErrorBox>运行时错误：{s.error}</ErrorBox>}

      <Section title="场景列表" defaultOpen badge={`${ctx.scenes.length}`}>
        <DD ctx={ctx} id="sc-scene" label="快速选择" value={ctx.selectedScene} options={sceneOptions(ctx)} onSelect={actions.onSceneSelect} />
        <ul className="entity-list">
          {ctx.scenes.map((scene) => (
            <li key={scene.sceneId} className={`entity-card ${s.sceneId === scene.sceneId ? 'active' : ''}`}>
              <button type="button" className="entity-btn" onClick={() => actions.onSceneSelect(scene.sceneId)}>
                <span className="entity-title">{scene.displayName}</span>
                <Badge tone={scene.tier === 'heavy' ? 'planned' : 'supported'} text={tierLabel(scene.tier)} />
                {s.sceneId === scene.sceneId && <Badge tone="supported" text="当前" />}
              </button>
              <div className="entity-sub code">{scene.sceneId}</div>
              <div className="entity-desc">{scene.description}</div>
              <div className="entity-meta">
                loadPolicy: {scene.loadPolicy} · enabled: {scene.enabled ? 'yes' : 'no'}
              </div>
            </li>
          ))}
        </ul>
        <Hint>
          heavy 场景（San Miguel / Bistro / Sponza）按需加载，可能耗时数秒；
          切换期间顶部状态条会显示加载指示。左键拖动旋转 / 滚轮缩放 / 右键拖动平移 / 中键拖动。
        </Hint>
      </Section>

      <Section title="环境预设" defaultOpen badge={`${ctx.environments.length}`}>
        <DD ctx={ctx} id="sc-env" label="快速选择" value={ctx.selectedEnvironment} options={environmentOptions(ctx)} onSelect={actions.onEnvironmentSelect} />
        <ul className="entity-list">
          {ctx.environments.map((env) => (
            <li key={env.presetId} className={`entity-card ${s.environmentPresetId === env.presetId ? 'active' : ''}`}>
              <button type="button" className="entity-btn" onClick={() => actions.onEnvironmentSelect(env.presetId)}>
                <span className="entity-title code">{env.presetId}</span>
                <Badge tone={env.status === 'available' ? 'supported' : 'unsupported'} text={env.status} />
                {s.environmentPresetId === env.presetId && <Badge tone="supported" text="当前" />}
              </button>
              <div className="entity-desc">{env.description}</div>
              <div className="entity-meta">kind: {env.kind}</div>
            </li>
          ))}
        </ul>
      </Section>

      <Section title="管线与输入模式" defaultOpen>
        <DD ctx={ctx} id="sc-pipeline" label="管线" value={ctx.selectedPipeline} options={pipelineOptions(ctx)} onSelect={actions.onPipelineSelect} />
        <DD ctx={ctx} id="sc-input" label="输入模式（live / replay / scripted）" value={ctx.selectedInputSource} options={INPUT_SOURCE_OPTIONS} onSelect={actions.onInputSourceSelect} />
        <Hint>支持运行时热切换管线（如 deferred_screen_space ↔ forward_pbr_baseline），自动重绑场景材质并重编译 RenderGraph。</Hint>
      </Section>

      <Section title="相机状态与操作" defaultOpen>
        <div className="status-grid">
          <Stat label="position" value={fmtVec3(s.camera.position)} />
          <Stat label="target" value={fmtVec3(s.camera.target)} />
          <Stat label="fov" value={`${s.camera.fovDegrees.toFixed(1)}°`} />
          <Stat label="near / far" value={`${s.camera.near} / ${s.camera.far}`} />
          <Stat label="control" value={s.camera.control} />
          <Stat label="orbitEnabled" value={s.camera.orbitEnabled ? '是' : '否'} tone={s.camera.orbitEnabled ? 'supported' : ''} />
        </div>
        <Toggle label="orbit 开关" checked={s.camera.orbitEnabled} onChange={actions.onOrbitToggle} />
        <BtnRow>
          <button type="button" className="btn" onClick={actions.onResetCamera}>重置相机</button>
        </BtnRow>
        <ul className="op-list">
          <li>左键拖动 —— 旋转</li>
          <li>滚轮 —— 缩放</li>
          <li>右键拖动 —— 平移</li>
          <li>中键拖动 —— 缩放 / 平移（取决于控制器）</li>
        </ul>
      </Section>

      <Section title="Debug View" defaultOpen>
        <DD ctx={ctx} id="sc-debug" label="调试视图" value={ctx.selectedDebug} options={debugOptions(ctx)} onSelect={actions.onDebugSelect} searchable />
        <Hint>选项从 FRAME_SIGNALS 及当前激活管线的局部信号动态生成。选「最终输出（Final）」恢复合成画面。</Hint>
      </Section>
    </>
  );
}

/* ------------------------------------------------------------------ *
 * Page 3 — 渲染（RendererConfig 编辑器）
 * ------------------------------------------------------------------ */

export function RenderPage({ ctx }: { ctx: PageCtx }): ReactElement {
  const { config, s, actions } = ctx;
  const patch = actions.onConfigPatch;
  // R-01/R-04/R-10: fields with no GPU consumer are rendered disabled with an
  // "unsupported" tooltip instead of looking adjustable. The frozen schema
  // keeps them for replay/result compatibility (see wiring-fix.md).
  const INERT = 'unsupported：本轮无 GPU 消费者，见 reports/p2/reviews/wiring-fix.md';
  const dd = (
    id: string, label: string, value: string, options: readonly DropdownOption[],
    path: readonly string[], inert = false,
  ): ReactElement => (
    <DD
      ctx={ctx} id={id} label={inert ? `${label} · unsupported` : label} value={value}
      options={inert ? options.map((o) => ({ ...o, disabled: true })) : options}
      onSelect={(v) => patch(path, v)}
    />
  );
  // DropdownOption.value is a string (Combobox contract), but these config
  // fields are numeric literals in the frozen schema. onConfigPatch does NO
  // coercion, so a raw string would be rejected by parseConfig().
  const ddNum = (
    id: string, label: string, value: number, options: readonly DropdownOption[],
    path: readonly string[],
  ): ReactElement => (
    <DD
      ctx={ctx} id={id} label={label} value={String(value)} options={options}
      onSelect={(v) => patch(path, Number(v))}
    />
  );
  const slider = (
    id: string, label: string, value: number, min: number, max: number, step: number,
    path: readonly string[], format?: ((v: number) => string) | undefined, inert = false,
  ): ReactElement => (
    <Slider
      key={id}
      label={label}
      value={value}
      min={min}
      max={max}
      step={step}
      format={format}
      disabled={inert}
      title={inert ? INERT : undefined}
      onChange={(next) => patch(path, next)}
    />
  );
  const toggle = (
    id: string, label: string, checked: boolean, path: readonly string[],
    hint?: string | undefined, inert = false,
  ): ReactElement => (
    <Toggle
      key={id}
      label={label}
      checked={checked}
      hint={hint}
      disabled={inert}
      title={inert ? INERT : undefined}
      onChange={(next) => patch(path, next)}
    />
  );
  const two = (v: number): string => v.toFixed(2);
  const int = (v: number): string => String(v);

  return (
    <>
      <Hint>每次编辑都走 deepMerge + buildPatch + parseConfig 严格校验；校验失败会显示错误且不应用（保留上一次合法配置）。</Hint>
      {ctx.configError !== null && <ErrorBox>解析失败（未应用）：{ctx.configError}</ErrorBox>}
      <Hint>{INERT_CONFIG_NOTE}</Hint>

      <Section title="全局 / 输入契约" defaultOpen>
        {dd('cfg-inputMode', 'inputMode', config.inputMode, CONFIG_INPUT_MODE_OPTIONS, ['inputMode'])}
        {dd('cfg-comparisonMode', 'comparisonMode', config.comparisonMode, COMPARISON_MODE_OPTIONS, ['comparisonMode'])}
        <MetaLine>backend: {config.backend} · threeRevision: {config.threeRevision} · schemaVersion: {config.schemaVersion}</MetaLine>
      </Section>

      <Section title="抗锯齿模式（独立组）" defaultOpen badge={s.antialiasing.mode}>
        <DD ctx={ctx} id="cfg-aa" label="模式" value={s.antialiasing.mode} options={AA_OPTIONS} onSelect={actions.onAntialiasing} />
        <div className="status-grid">
          <Stat label="msaaSamples" value={String(s.antialiasing.msaaSamples)} />
          <Stat label="fxaaEnabled" value={s.antialiasing.fxaaEnabled ? '是' : '否'} tone={s.antialiasing.fxaaEnabled ? 'supported' : ''} />
        </div>
        <Hint>{s.antialiasing.taaNote}</Hint>
        <Hint>可选模式：off / msaa4 / fxaa / msaa4+fxaa（2× MSAA 不提供：three r187 只支持 1 或 4 采样）。此组调用 api.setAntialiasing()，与下面的 post.taa 配置开关相互独立。</Hint>
      </Section>

      <Section title="lighting" defaultOpen>
        {toggle('cfg-envDiffuse', 'environmentDiffuse', config.lighting.environmentDiffuse, ['lighting', 'environmentDiffuse'])}
        {toggle('cfg-envSpecular', 'environmentSpecular', config.lighting.environmentSpecular, ['lighting', 'environmentSpecular'])}
        {toggle('cfg-shadowMaps', 'shadowMaps', config.lighting.shadowMaps, ['lighting', 'shadowMaps'])}
        {toggle('cfg-contactShadows', 'contactShadows', config.lighting.contactShadows, ['lighting', 'contactShadows'], '屏幕空间接触阴影（并入主太阳可见性，不影响局部灯与自发光）')}
        {dd('cfg-ao', 'aoBackend', config.lighting.aoBackend, AO_BACKEND_OPTIONS, ['lighting', 'aoBackend'])}
        {dd('cfg-shadowFilter', 'shadowFilter', config.lighting.shadowFilter, SHADOW_FILTER_OPTIONS, ['lighting', 'shadowFilter'])}
        {ddNum('cfg-maxLights', 'maxLights', config.lighting.maxLights, MAX_LIGHTS_OPTIONS, ['lighting', 'maxLights'])}
        {toggle('cfg-clusteredCulling', 'clusteredCulling', config.lighting.clusteredCulling, ['lighting', 'clusteredCulling'])}
        {ddNum('cfg-shadowCascades', 'shadowCascades', config.lighting.shadowCascades, SHADOW_CASCADE_OPTIONS, ['lighting', 'shadowCascades'])}
        {slider('cfg-cascadeBlend', 'cascadeBlend', config.lighting.cascadeBlend, 0, 1, 0.05, ['lighting', 'cascadeBlend'], two)}
        {slider('cfg-pcssBlocker', 'pcssBlockerSamples', config.lighting.pcssBlockerSamples, 4, 32, 1, ['lighting', 'pcssBlockerSamples'], int)}
        {slider('cfg-pcssFilter', 'pcssFilterSamples', config.lighting.pcssFilterSamples, 4, 32, 1, ['lighting', 'pcssFilterSamples'], int)}
        {slider('cfg-angularRadius', 'shadowAngularRadius', config.lighting.shadowAngularRadius, 0.001, 0.4, 0.001, ['lighting', 'shadowAngularRadius'], (v) => v.toFixed(4))}
        {slider('cfg-contactDistance', 'contactShadowDistance', config.lighting.contactShadowDistance, 0.1, 4, 0.1, ['lighting', 'contactShadowDistance'], two)}
        {toggle('cfg-ltcAreaLights', 'ltcAreaLights', config.lighting.ltcAreaLights, ['lighting', 'ltcAreaLights'])}
        {toggle('cfg-iesProfiles', 'iesProfiles', config.lighting.iesProfiles, ['lighting', 'iesProfiles'])}
        {toggle('cfg-extendedLightShapes', 'extendedLightShapes', config.lighting.extendedLightShapes, ['lighting', 'extendedLightShapes'], '§1.7 扩展光源：Disk / Tube / Sphere / Hemisphere / Projector Cookie / Textured Quad')}
        {toggle('cfg-clusterHeatmap', 'clusterHeatmap', config.lighting.clusterHeatmap, ['lighting', 'clusterHeatmap'], '§1.8 分簇光源计数热力图 Debug 视图（GPU storage 直读）')}
        {toggle('cfg-areaLightShadows', 'areaLightShadows', config.lighting.areaLightShadows, ['lighting', 'areaLightShadows'], '§1.7 M4：Rect / Disk / Tube 代表性透视阴影槽位 + 各向异性椭圆半影 PCSS')}
        {toggle('cfg-analyticDiskLtc', 'analyticDiskLtc', config.lighting.analyticDiskLtc, ['lighting', 'analyticDiskLtc'], '§1.7 M4：解析 ltc_disk（Heitz & Hill 2017 椭圆锥三次特征根）；关闭时退回 12 边内接多边形作有符号 A/B 对照')}
        {toggle('cfg-cosineSpaceQuadUv', 'cosineSpaceQuadUv', config.lighting.cosineSpaceQuadUv, ['lighting', 'cosineSpaceQuadUv'], '§1.9：LTC 余弦空间 tri_ray 透视反射 UV + 无量纲 LOD + 精确 16 分支地平线裁剪；关闭时退回旧 quadCookie 正交 stamp 作有符号 A/B 对照')}
        {toggle('cfg-dynamicScreenPrefilter', 'dynamicScreenPrefilter', config.lighting.dynamicScreenPrefilter, ['lighting', 'dynamicScreenPrefilter'], '§1.9：P04d 按需 RGBA16F 可分离高斯 LOD0..3 预过滤；关闭时冻结图集，屏幕帧不再影响直接光与 Froxel 同色雾')}
        {slider('cfg-localShadowBudget', 'localShadowBudget', config.lighting.localShadowBudget, 0, 16, 1, ['lighting', 'localShadowBudget'], int)}
        <DD
          ctx={ctx} id="cfg-lightRig" label="灯光 Rig 预设（T05 实验室）"
          value={ctx.selectedLightRig} options={LIGHT_RIG_OPTIONS}
          onSelect={ctx.actions.onLightRigSelect}
        />
        <div className="status-grid">
          <Stat label="lightCount" value={String(s.lightCount)} />
          <Stat label="lightingRevision" value={String(s.lightingRevision)} />
        </div>
        <Hint>预设来自 scenes/light-rigs.json：cluster_stress_* 使用确定性黄金角轨道灯并自动把 lighting.maxLights 提升到 16 / 64 / 256；shadow_pcss_csm 联动 4 级 CSM 与 PCSS。上方所有 lighting.* 控件均有真实 GPU 消费者。</Hint>
      </Section>

      <Section title="transport" defaultOpen>
        {dd('cfg-transport-backend', 'backend', config.transport.backend, TRANSPORT_BACKEND_OPTIONS, ['transport', 'backend'])}
        {slider('cfg-transport-scale', 'scale', config.transport.scale, 0.05, 1, 0.05, ['transport', 'scale'], two)}
        {dd('cfg-missPolicy', 'missPolicy', config.transport.missPolicy, MISS_POLICY_OPTIONS, ['transport', 'missPolicy'], true)}
        {toggle('cfg-multiBounce', 'multiBounce', config.transport.multiBounce, ['transport', 'multiBounce'], undefined, true)}
        {toggle('cfg-deepLayer', 'deepLayer', config.transport.deepLayer, ['transport', 'deepLayer'], undefined, true)}
        {slider('cfg-historyMaxFrames', 'historyMaxFrames', config.transport.historyMaxFrames, 0, 64, 1, ['transport', 'historyMaxFrames'], int, true)}
        {slider('cfg-guardBand', 'guardBandPixels', config.transport.guardBandPixels, 0, 64, 1, ['transport', 'guardBandPixels'], int, true)}
      </Section>

      <Section title="reflection" defaultOpen>
        {toggle('cfg-reflection-enabled', 'enabled', config.reflection.enabled, ['reflection', 'enabled'])}
        {slider('cfg-reflection-scale', 'scale', config.reflection.scale, 0.05, 1, 0.05, ['reflection', 'scale'], two)}
        {toggle('cfg-reflection-hiz', 'hiZTracing', config.reflection.hiZTracing, ['reflection', 'hiZTracing'], '§5.1：7 级 Min/Max ConservativeHiZ 层级跳跃追踪 + 1x 二分细分；关闭时退回 24 步固定采样对照')}
        {toggle('cfg-reflection-virtualReproj', 'virtualReprojection', config.reflection.virtualReprojection, ['reflection', 'virtualReprojection'], '§5.2：利用 Hit Distance 计算虚拟反射点三维重投影，消除平移视差鬼影')}
        {slider('cfg-reflection-history', 'historyMaxFrames', config.reflection.historyMaxFrames, 0, 64, 1, ['reflection', 'historyMaxFrames'], int)}
        {dd('cfg-reflection-fallback', 'fallback', config.reflection.fallback, REFLECTION_FALLBACK_OPTIONS, ['reflection', 'fallback'])}
        {toggle('cfg-reflection-planar', 'planarReflection', config.reflection.planarReflection, ['reflection', 'planarReflection'], '§5.3：镜面/水面镜像相机裁剪反射扩展（仅 presentation / screen_projection 模式允许）')}
        {slider('cfg-reflection-planarHeight', 'planarHeight', config.reflection.planarHeight, -5, 5, 0.02, ['reflection', 'planarHeight'], two)}
      </Section>

      <Section title="fog" defaultOpen>
        {dd('cfg-fog-mode', 'mode', config.fog.mode, FOG_MODE_OPTIONS, ['fog', 'mode'])}
        {slider('cfg-fog-tile', 'tilePixels', config.fog.tilePixels, 4, 64, 1, ['fog', 'tilePixels'], int, true)}
        {slider('cfg-fog-slices', 'depthSlices', config.fog.depthSlices, 8, 128, 1, ['fog', 'depthSlices'], int, true)}
        {slider('cfg-fog-distance', 'maxDistanceMeters', config.fog.maxDistanceMeters, 1, 500, 1, ['fog', 'maxDistanceMeters'], int)}
        {dd('cfg-fog-transmittance', 'transmittance', config.fog.transmittance, FOG_TRANSMITTANCE_OPTIONS, ['fog', 'transmittance'], true)}
        {toggle('cfg-fog-scatter', 'scatterOpticalDepth', config.fog.scatterOpticalDepth, ['fog', 'scatterOpticalDepth'], undefined, true)}
        {toggle('cfg-fog-light-inscatter', 'lightInscatter', config.fog.lightInscatter, ['fog', 'lightInscatter'], '§1.7 P11a 消费 airIndicesRead：按最近点立体角加入面/管/点光源空气内散射')}
        {slider('cfg-fog-history', 'historyMaxFrames', config.fog.historyMaxFrames, 0, 64, 1, ['fog', 'historyMaxFrames'], int, true)}
      </Section>

      <Section title="fsss" defaultOpen>
        {dd('cfg-fsss-variant', 'variant', config.fsss.variant, FSSS_VARIANT_OPTIONS, ['fsss', 'variant'])}
        {toggle('cfg-fsss-enabled', 'enabled', config.fsss.enabled, ['fsss', 'enabled'])}
        {slider('cfg-fsss-scale', 'scale', config.fsss.scale, 0.05, 1, 0.05, ['fsss', 'scale'], two)}
        {slider('cfg-fsss-strength', 'strength', config.fsss.strength, 0, 1, 0.05, ['fsss', 'strength'], two)}
        {slider('cfg-fsss-mip', 'mipLevels', config.fsss.mipLevels, 1, 12, 1, ['fsss', 'mipLevels'], int)}
        {slider('cfg-fsss-spread', 'spreadScreenFraction', config.fsss.spreadScreenFraction, 0, 1, 0.01, ['fsss', 'spreadScreenFraction'], two)}
        {slider('cfg-fsss-optical', 'opticalDepthPower', config.fsss.opticalDepthPower, 0.1, 8, 0.1, ['fsss', 'opticalDepthPower'], (v) => v.toFixed(1))}
        {toggle('cfg-fsss-transparent', 'transparentSources', config.fsss.transparentSources, ['fsss', 'transparentSources'], undefined, true)}
        {slider('cfg-fsss-history', 'historyMaxFrames', config.fsss.historyMaxFrames, 0, 64, 1, ['fsss', 'historyMaxFrames'], int, true)}
      </Section>

      <Section title="post" defaultOpen>
        {toggle('cfg-post-taa', 'taa', config.post.taa, ['post', 'taa'], 'P15 的 short-history 时域消融开关（非独立 TAA 方案）')}
        {toggle('cfg-post-bloom', 'bloom', config.post.bloom, ['post', 'bloom'], undefined, true)}
        {toggle('cfg-post-motionBlur', 'motionBlur', config.post.motionBlur, ['post', 'motionBlur'], undefined, true)}
        {toggle('cfg-post-dof', 'depthOfField', config.post.depthOfField, ['post', 'depthOfField'], undefined, true)}
        {toggle('cfg-post-autoExposure', 'autoExposure', config.post.autoExposure, ['post', 'autoExposure'], undefined, true)}
        {slider('cfg-post-exposure', 'exposureEV', config.post.exposureEV, -24, 24, 0.5, ['post', 'exposureEV'], (v) => v.toFixed(1))}
        {slider('cfg-post-transforms', 'outputTransformCount', config.post.outputTransformCount, 0, 4, 1, ['post', 'outputTransformCount'], int, true)}
        <Hint>post.taa 只是配置契约中的开关，<b>不属于</b>本次可选的 AA 模式（off/msaa4/fxaa/msaa4+fxaa）；TAA 本轮明确不接入。</Hint>
      </Section>

      <Section title="benchmark" defaultOpen={false}>
        {slider('cfg-bench-tick', 'tickRateHz', config.benchmark.tickRateHz, 1, 1000, 1, ['benchmark', 'tickRateHz'], int, true)}
        {slider('cfg-bench-seed', 'seed', config.benchmark.seed, 0, 100000, 1, ['benchmark', 'seed'], int, true)}
        {slider('cfg-bench-repeats', 'repeats', config.benchmark.repeats, 1, 16, 1, ['benchmark', 'repeats'], int, true)}
        {slider('cfg-bench-capture', 'captureFrames', config.benchmark.captureFrames, 1, 5000, 1, ['benchmark', 'captureFrames'], int, true)}
        {slider('cfg-bench-warmup', 'warmupFrames', config.benchmark.warmupFrames, 0, 1000, 1, ['benchmark', 'warmupFrames'], int, true)}
        {slider('cfg-bench-preroll', 'historyPreRollFrames', config.benchmark.historyPreRollFrames, 0, 1000, 1, ['benchmark', 'historyPreRollFrames'], int, true)}
        {slider('cfg-bench-measure', 'measureStartFrame', config.benchmark.measureStartFrame, 0, 1000, 1, ['benchmark', 'measureStartFrame'], int, true)}
        {dd('cfg-bench-ordering', 'ordering', config.benchmark.ordering, BENCHMARK_ORDERING_OPTIONS, ['benchmark', 'ordering'], true)}
        {dd('cfg-bench-historyStart', 'historyStart', config.benchmark.historyStart, HISTORY_START_OPTIONS, ['benchmark', 'historyStart'])}
        {toggle('cfg-bench-images', 'captureImagesDuringTiming', config.benchmark.captureImagesDuringTiming, ['benchmark', 'captureImagesDuringTiming'], undefined, true)}
      </Section>

      <BtnRow>
        <button type="button" className="btn" onClick={actions.onConfigReset}>恢复默认配置</button>
      </BtnRow>
    </>
  );
}

/* ------------------------------------------------------------------ *
 * Page 4 — 图（DAG）
 * ------------------------------------------------------------------ */

export function GraphPage({ ctx }: { ctx: PageCtx }): ReactElement {
  const { s, openDetail } = ctx;
  const callbacks: GraphCallbacks = {
    onSelectPass: (passId) => openDetail({ kind: 'pass', passId }),
    onSelectResource: (signal, producer, consumer) => openDetail({ kind: 'resource', signal, producer, consumer }),
    onSelectDisabled: (id, reason) => openDetail({ kind: 'disabled', id, reason }),
  };
  return (
    <>
      <div className="explain-box">
        <strong>RenderGraph 是声明式 DAG</strong>，不是平铺的 pass 列表：
        <ul>
          <li>compile()：条件过滤 → 依赖拓扑排序 → 资源生命周期推导。</li>
          <li>每个 FrameSignal 有唯一 producer，consumer 可以有多个（扇形出边）。</li>
          <li>运行时按编译后的线性 <span className="code">order</span> 逐个执行 executor，但语义仍是图；边 = 资源 producer → consumer。</li>
          <li>虚线边 = <span className="code">usesHistory</span> 跨帧依赖；节点上的自环 = 该 pass 读取自己上一帧的输出。</li>
        </ul>
      </div>
      {s.graph === null ? (
        <p className="muted">尚无编译图（runtime 尚未 ready）。</p>
      ) : (
        <GraphView graph={s.graph} timing={s.lastTiming} callbacks={callbacks} />
      )}
    </>
  );
}

/* ------------------------------------------------------------------ *
 * Page 5 — 诊断
 * ------------------------------------------------------------------ */

export function DiagnosticsPage({ ctx }: { ctx: PageCtx }): ReactElement {
  const { s, matrix, readiness, blockers, logs, openDetail } = ctx;
  const timing = s.lastTiming;
  return (
    <>
      <Section title="逐 Pass Timing" defaultOpen badge={timing === null ? 'N/A' : `${timing.passes.length} passes`}>
        {timing === null ? (
          <p className="muted">尚无逐 pass timing</p>
        ) : (
          <>
            <MetaLine>
              frameIndex: <b className="mono">{timing.frameIndex}</b> · cpuFrameMs:{' '}
              <b className="mono">{timing.cpuFrameMs.toFixed(2)}</b> · gpuTotalMs:{' '}
              <b className="mono">{timing.gpuTotalMs === null ? 'N/A' : timing.gpuTotalMs.toFixed(2)}</b>
            </MetaLine>
            <div className="table-wrap">
              <table className="table">
                <thead>
                  <tr><th>passId</th><th>timingGroup</th><th>cpuSubmitMs</th><th>gpuMs</th></tr>
                </thead>
                <tbody>
                  {timing.passes.map((pass) => (
                    <tr
                      key={pass.passId}
                      className="clickable-row"
                      onClick={() => openDetail({ kind: 'pass', passId: pass.passId })}
                    >
                      <td className="code">{pass.passId}</td>
                      <td>{pass.timingGroup}</td>
                      <td className="mono">{pass.cpuSubmitMs.toFixed(3)}</td>
                      <td className="mono">{pass.gpuMs === null ? 'N/A' : pass.gpuMs.toFixed(3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <Hint>
              gpuMs 为 null 时显示 N/A：three r187 的公开 API 只提供整帧 timestamp query，
              <b>不提供逐 pass GPU 时间归因</b>，因此不会伪造数值；cpuSubmitMs 为实测 CPU 提交耗时。
              点击行可查看该 pass 的完整信息。
            </Hint>
          </>
        )}
      </Section>

      <Section title="Feature Matrix" defaultOpen badge={`${matrix.features.length}`}>
        <MetaLine>
          backend: {matrix.backend} · threeRevision: {matrix.threeRevision} · schemaVersion: {matrix.schemaVersion}
        </MetaLine>
        <ul className="feature-list">
          {matrix.features.map((feature) => (
            <li
              key={feature.id}
              className="feature-row clickable-row"
              onClick={() => openDetail({ kind: 'feature', featureId: feature.id })}
            >
              <span className="code">{feature.id}</span>
              <Badge tone="subtle" text={feature.milestone} />
              <Badge tone={featureClass(feature.status)} text={featureLabel(feature.status)} />
              <div className="feature-reason">{feature.reason ?? '—'}</div>
            </li>
          ))}
        </ul>
        <Hint>
          supported 绿 / planned 琥珀（未实现）/ unsupported·unavailable 红。
          点击行查看完整 reason。此表为状态快照，非可用开关。
        </Hint>
      </Section>

      <Section title="Readiness" defaultOpen>
        <div className="readiness-row">
          {Object.entries(readiness).length === 0 ? (
            <span className="muted">无数据</span>
          ) : Object.entries(readiness).map(([key, value]) => (
            <span key={key} className={`badge ${value === 'ready' ? 'supported' : 'planned'}`}>
              {key}: {value}
            </span>
          ))}
        </div>
      </Section>

      <Section title="Blockers" defaultOpen badge={`${blockers.length}`}>
        <ul className="blocker-list">
          {blockers.length === 0 ? (
            <li className="muted">无</li>
          ) : blockers.map((blocker, index) => (
            <li
              key={index}
              className="blocker-row clickable-row"
              onClick={() => openDetail({ kind: 'blocker', index })}
            >
              <span className={`badge ${blocker.severity === 'error' ? 'unsupported' : 'planned'}`}>
                {blocker.severity}
              </span>
              <span className="code">{blocker.code}</span>
              <span>{blocker.message}</span>
            </li>
          ))}
        </ul>
        <Hint>点击 blocker 查看详情与附加字段（来自 /reports/p1/verification.json 或 runtime status）。</Hint>
      </Section>

      <Section title="运行日志（DOM 上限 80 行，可展开）" defaultOpen={false}>
        <div className="log">
          {logs.length === 0 ? (
            <div className="muted">暂无日志</div>
          ) : logs.map((line, index) => (
            <div
              key={index}
              className="log-line clickable-row"
              onClick={() => openDetail({ kind: 'log', index, line })}
            >
              {line}
            </div>
          ))}
        </div>
        <MetaLine>
          共 {s.log.length} 行，显示最后 {logs.length} 行（DOM 上限 80）。点击任意行在右侧详情浮层查看完整内容。
        </MetaLine>
        <Hint>日志区使用 scrollbar-gutter: stable，滚动条出现/消失不会造成 HUD 布局抖动。</Hint>
      </Section>
    </>
  );
}

/* ------------------------------------------------------------------ *
 * Page 6 — 基准
 * ------------------------------------------------------------------ */

export function BenchmarkPage({ ctx }: { ctx: PageCtx }): ReactElement {
  const { config, actions, capture } = ctx;
  const bench = config.benchmark;
  return (
    <>
      {ctx.actionError !== null && <ErrorBox>操作错误：{ctx.actionError}</ErrorBox>}

      <Section title="A / B / C / D 基准" defaultOpen>
        <Hint>
          四组对照臂由运行时按 config.benchmark 的顺序策略执行，各自生成 ResultRecord
          （逐帧与逐 pass 统计）。执行期间请保持画面可见，避免后台节流影响计时。
        </Hint>
        <BtnRow>
          {(['A', 'B', 'C', 'D'] as const).map((arm) => (
            <button type="button" key={arm} className="btn" onClick={() => actions.onBenchmark(arm)}>
              Benchmark {arm}
            </button>
          ))}
        </BtnRow>
        <div className="status-grid">
          <Stat label="tickRateHz" value={String(bench.tickRateHz)} />
          <Stat label="seed" value={String(bench.seed)} />
          <Stat label="repeats" value={String(bench.repeats)} />
          <Stat label="ordering" value={bench.ordering} />
          <Stat label="captureFrames" value={String(bench.captureFrames)} />
          <Stat label="historyStart" value={bench.historyStart} />
          <Stat label="warmupFrames" value={String(bench.warmupFrames)} />
          <Stat
            label="captureImagesDuringTiming"
            value={bench.captureImagesDuringTiming ? '是' : '否'}
          />
        </div>
      </Section>

      <Section title="导出结果" defaultOpen>
        <BtnRow>
          <button type="button" className="btn" onClick={actions.onExport}>导出结果</button>
        </BtnRow>
        <Hint>
          exportResult() 将最近一次 benchmark 的 ResultRecord 序列化并下载，包含 frames.csv /
          passStats.csv 与元数据（configHash、backend、featureMatrix 状态、timing、environment）。
          逐 pass GPU 归因不可用时相应字段为 null，不会伪造数值。
        </Hint>
      </Section>

      <Section title="截图" defaultOpen>
        <BtnRow>
          <button type="button" className="btn" onClick={actions.onCapture}>截图</button>
        </BtnRow>
        {capture !== null && (
          <div className="capture-box">
            <a href={capture} download="p2-capture.png" target="_blank" rel="noreferrer">
              下载截图 PNG
            </a>
            <img className="capture-img" src={capture} alt="当前渲染截图" />
          </div>
        )}
        <Hint>captureImage() 返回当前画布的 data URL；预览与下载均在本地完成，不上传任何数据。</Hint>
      </Section>
    </>
  );
}
