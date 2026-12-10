import { DEFAULT_RENDERER_CONFIG, FRAME_SIGNALS } from '../../contracts/index.js';
import type { FeatureStatus } from '../../contracts/index.js';
import { FEATURE_MATRIX_P1 } from '../../contracts/feature-matrix.js';
import type { AntialiasingMode, RuntimeStatus } from '../../runtime/types.js';
import type {
  BlockerRow,
  DropdownOption,
  EnvironmentOption,
  PageId,
  SceneOption,
  VerificationData,
} from './types.js';

/* ------------------------------------------------------------------ *
 * Empty status (all P3 fields included)
 * ------------------------------------------------------------------ */

export const EMPTY_STATUS: RuntimeStatus = {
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
  pipelines: [],
  inputMode: 'live',
  configInputMode: 'strict_screen',
  pipelineNote: 'single registered pipeline; setPipeline() is a no-op',
  debugSignal: null,
  configHash: '—',
  graph: null,
  lastTiming: null,
  readiness: {},
  blockers: [],
  featureMatrix: null,
  environmentPresetId: null,
  environmentChannels: null,
  camera: {
    position: [0, 0, 0],
    target: [0, 0, 0],
    fovDegrees: 60,
    near: 0.05,
    far: 1000,
    orbitEnabled: true,
    control: 'orbit',
  },
  antialiasing: {
    mode: 'off',
    msaaSamples: 1,
    fxaaEnabled: false,
    taaNote: '—',
  },
  lightCount: 0,
  lightingRevision: 0,
  mediumRevision: 0,
  deterministicCapture: false,
  deterministicSeedFrame: 0,
  splitScreen: {
    enabled: false,
    splitPosition: 0.5,
    leftLabel: 'deferred_screen_space',
    rightPipelineId: 'three_independent_baseline',
    rightMode: 'pipeline',
    rightLabel: 'three_independent_baseline',
  },
  benchmarkRunning: false,
  benchmarkProgress: null,
  lastBenchmarkSuite: null,
  sceneLoading: false,
  sceneLoadMessage: null,
  log: [],
};

export const FALLBACK_MATRIX = FEATURE_MATRIX_P1;

/* ------------------------------------------------------------------ *
 * Static dropdown options
 * ------------------------------------------------------------------ */

export const PIPELINE_OPTIONS: readonly DropdownOption[] = [
  { value: 'deferred_screen_space', label: 'deferred_screen_space（Arm C · 统一共享表征）' },
  { value: 'visibility_buffer_deferred', label: 'visibility_buffer_deferred（§14.5 8 B/sample 可见性缓冲实验管线 #4）' },
  { value: 'three_independent_baseline', label: 'three_independent_baseline（Arm A · Three.js 官方 SSGI+SSR+TRAA）' },
  { value: 'forward_pbr_baseline', label: 'forward_pbr_baseline（Forward PBR 基线）' },
];

export const SPLIT_RIGHT_MODE_OPTIONS: readonly DropdownOption[] = [
  { value: 'pipeline', label: 'pipeline（对照另一条注册管线）' },
  { value: 'ablation_no_gi', label: 'ablation_no_gi（同管线关闭 GI）' },
  { value: 'ablation_no_fog', label: 'ablation_no_fog（同管线关闭 Fog）' },
  { value: 'ablation_no_ssr', label: 'ablation_no_ssr（同管线关闭 SSR）' },
  { value: 'ablation_deterministic_ssr', label: 'ablation_deterministic_ssr（§11.1 确定性镜面 vs 随机 GGX VNDF SSSR 分屏）' },
];

export const INPUT_SOURCE_OPTIONS: readonly DropdownOption[] = [
  { value: 'live', label: 'live（实时）' },
  { value: 'replay', label: 'replay（回放）' },
  { value: 'scripted', label: 'scripted（脚本）' },
];

export const CONFIG_INPUT_MODE_OPTIONS: readonly DropdownOption[] = [
  { value: 'strict_screen', label: 'strict_screen' },
  { value: 'screen_projection', label: 'screen_projection' },
  { value: 'presentation', label: 'presentation' },
  { value: 'reference', label: 'reference' },
];

export const COMPARISON_MODE_OPTIONS: readonly DropdownOption[] = [
  { value: 'independent', label: 'independent' },
  { value: 'shared_infrastructure', label: 'shared_infrastructure' },
  { value: 'shared_representation', label: 'shared_representation' },
  { value: 'expanded_inputs', label: 'expanded_inputs' },
];

export const TRANSPORT_BACKEND_OPTIONS: readonly DropdownOption[] = [
  { value: 'none', label: 'none' },
  { value: 'ssilvb', label: 'ssilvb' },
  { value: 'radiance_cascades', label: 'radiance_cascades（RC 三层区间级联 + §11.4 Bilinear Fix）' },
  { value: 'ss_restir', label: 'ss_restir（§11.3 Screen-Space ReSTIR GI 时空蓄水池）' },
];

export const SCREEN_SHADOW_MODE_OPTIONS: readonly DropdownOption[] = [
  { value: 'bend_sss', label: 'bend_sss（§11.2 Bend Studio Compute 光轴扫描线共享内存阴影）' },
  { value: 'contact', label: 'contact（传统短距 16-tap 屏幕接触阴影对照）' },
];

export const REFLECTION_TRACING_MODE_OPTIONS: readonly DropdownOption[] = [
  { value: 'stochastic_vndf', label: 'stochastic_vndf（§11.1 Heitz GGX VNDF 随机粗糙反射 SSSR）' },
  { value: 'deterministic', label: 'deterministic（确定性镜面射线对照）' },
];

export const MISS_POLICY_OPTIONS: readonly DropdownOption[] = [
  { value: 'zero_with_confidence', label: 'zero_with_confidence' },
  { value: 'environment_fallback', label: 'environment_fallback' },
  { value: 'registered_probe', label: 'registered_probe' },
];

export const FOG_MODE_OPTIONS: readonly DropdownOption[] = [
  { value: 'off', label: 'off' },
  { value: 'analytic', label: 'analytic' },
  { value: 'froxel', label: 'froxel' },
];

export const FOG_TRANSMITTANCE_OPTIONS: readonly DropdownOption[] = [
  { value: 'scalar', label: 'scalar' },
  { value: 'rgb', label: 'rgb' },
];

export const AO_BACKEND_OPTIONS: readonly DropdownOption[] = [
  { value: 'none', label: 'none' },
  { value: 'xegtao', label: 'xegtao（独立 XeGTAO 对照基线）' },
  { value: 'shared_ssilvb', label: 'shared_ssilvb' },
];

export const SHADOW_FILTER_OPTIONS: readonly DropdownOption[] = [
  { value: 'hard', label: 'hard' },
  { value: 'pcf', label: 'pcf' },
  { value: 'pcss', label: 'pcss（接触硬化软阴影）' },
];

/** M1 §1.1: frozen light-buffer capacity tiers. */
export const MAX_LIGHTS_OPTIONS: readonly DropdownOption[] = [
  { value: '1', label: '1（legacy 单灯基线）' },
  { value: '16', label: '16' },
  { value: '64', label: '64（默认）' },
  { value: '256', label: '256（分簇上限）' },
  { value: '1024', label: '1024（§14.1 ReSTIR DI 千灯档）' },
  { value: '4096', label: '4096（§14.1 ReSTIR DI 极限档）' },
];

export const DIRECT_LIGHT_MODE_OPTIONS: readonly DropdownOption[] = [
  { value: 'clustered', label: 'clustered（32×32×16 视锥分簇直光）' },
  { value: 'restir_di', label: 'restir_di（§14.1 时空 ReSTIR DI 随机多光源）' },
];

export const SHADOW_DENOISER_OPTIONS: readonly DropdownOption[] = [
  { value: 'off', label: 'off（原始 PCSS/PCF）' },
  { value: 'sigma_lite', label: 'sigma_lite（§14.2 4+4 PCSS + 半影宽度引导时空 À-Trous）' },
];

export const POINT_SHADOW_BACKEND_OPTIONS: readonly DropdownOption[] = [
  { value: 'cubemap_6face', label: 'cubemap_6face（经典 6 面立方体阴影）' },
  { value: 'tetrahedral_4face', label: 'tetrahedral_4face（§14.3 Liao 2010 四面体 4 面阴影 -33% Pass）' },
  { value: 'auto_tiered', label: 'auto_tiered（英雄近灯 6 面 + 中远灯 4 面自动分层）' },
];

export const TSM_PACKING_OPTIONS: readonly DropdownOption[] = [
  { value: 'rect_4tile', label: 'rect_4tile（4 块独立矩形瓦片 · 零裁剪）' },
  { value: 'packed_square_1tile', label: 'packed_square_1tile（4 个 45° 对角三角压缩进 1 块方形瓦片 · 12 盏点光）' },
];

export const DEPTH_CONVENTION_OPTIONS: readonly DropdownOption[] = [
  { value: 'standard', label: 'standard（标准 [0, 1] 深度）' },
  { value: 'reversed', label: 'reversed（§14.5 Reversed-Z [1, 0] 远景高精度深度）' },
];

/** M1 §1.4: 1 = legacy single map, 2-4 = CSM atlas quadrants. */
export const SHADOW_CASCADE_OPTIONS: readonly DropdownOption[] = [
  { value: '1', label: '1（单图）' },
  { value: '2', label: '2 级 CSM' },
  { value: '3', label: '3 级 CSM' },
  { value: '4', label: '4 级 CSM' },
];

/** M1 §1.8: named lighting-lab rig presets (T05). `scene_default` restores the rig. */
export const LIGHT_RIG_OPTIONS: readonly DropdownOption[] = [
  { value: 'scene_default', label: 'scene_default（场景自带 Rig）' },
  { value: 'all_types_showcase', label: 'all_types_showcase（全类型陈列）' },
  { value: 'emissive_proxy_ab', label: 'emissive_proxy_ab（自发光 / 代理 A-B）' },
  { value: 'cluster_heatmap', label: 'cluster_heatmap（分簇热力图）' },
  { value: 'shadow_pcss_csm', label: 'shadow_pcss_csm（PCSS + 4 级 CSM）' },
  { value: 'ltc_ies_ab', label: 'ltc_ies_ab（面光 / IES A-B）' },
  { value: 'dynamic_screen', label: 'dynamic_screen（§1.9 动态彩屏 / 余弦空间倒影）' },
  { value: 'cluster_stress_16', label: 'cluster_stress_16（16 灯）' },
  { value: 'cluster_stress_64', label: 'cluster_stress_64（64 灯）' },
  { value: 'cluster_stress_256', label: 'cluster_stress_256（256 灯）' },
  { value: 'stress_1024_lights', label: 'stress_1024_lights（§14.1 1024 灯 ReSTIR DI 压测）' },
  { value: 'stress_4096_lights', label: 'stress_4096_lights（§14.1 4096 灯 ReSTIR DI 压测）' },
  { value: 'tsm_12_points', label: 'tsm_12_points（§14.3 12 阴影点光 TSM 压测）' },
];

export const REFLECTION_FALLBACK_OPTIONS: readonly DropdownOption[] = [
  { value: 'none', label: 'none' },
  { value: 'environment', label: 'environment' },
  { value: 'probe', label: 'probe' },
];

export const FSSS_VARIANT_OPTIONS: readonly DropdownOption[] = [
  { value: 'off', label: 'off' },
  { value: 'normalized_multiscale_a', label: 'normalized_multiscale_a（FSSS-A）' },
  { value: 'paper_b', label: 'paper_b（Elek 2013 FSSS-B）' },
];

export const TRANSPARENCY_MODE_OPTIONS: readonly DropdownOption[] = [
  { value: 'avboit', label: 'avboit（SIGGRAPH 2025 自适应体素 OIT）' },
  { value: 'baseline', label: 'baseline（单层前向预乘对照）' },
];

export const VIRTUAL_SLICE_OPTIONS: readonly DropdownOption[] = [
  { value: '1024', label: '1024' },
  { value: '2048', label: '2048（默认）' },
  { value: '4096', label: '4096' },
  { value: '8192', label: '8192' },
];

export const PARTICLE_PRESET_OPTIONS: readonly DropdownOption[] = [
  { value: 'off', label: 'off（关闭）' },
  { value: 'smoke', label: 'smoke（烟雾）' },
  { value: 'sparks', label: 'sparks（Additive 火花）' },
  { value: 'rain_snow', label: 'rain_snow（雨雪）' },
  { value: 't09_showcase', label: 't09_showcase（T09 全套烟雾/浓烟/火花/雪）' },
];

export const BENCHMARK_ORDERING_OPTIONS: readonly DropdownOption[] = [
  { value: 'ABBA', label: 'ABBA' },
  { value: 'fixed_seed_random', label: 'fixed_seed_random' },
];

export const HISTORY_START_OPTIONS: readonly DropdownOption[] = [
  { value: 'cold', label: 'cold' },
  { value: 'warm', label: 'warm' },
];

export const AA_OPTIONS: readonly DropdownOption[] = [
  { value: 'off', label: 'off（关闭）' },
  { value: 'msaa4', label: 'msaa4（4× MSAA）' },
  { value: 'fxaa', label: 'fxaa（后处理）' },
  { value: 'msaa4+fxaa', label: 'msaa4+fxaa（组合）' },
];

export const TONE_MAPPER_OPTIONS: readonly DropdownOption[] = [
  { value: 'aces_fitted', label: 'aces_fitted（ACES 默认基准）' },
  { value: 'agx', label: 'agx（Blender AgX 高饱和保色）' },
  { value: 'agx_punchy', label: 'agx_punchy（AgX 电影增强对比）' },
  { value: 'pbr_neutral', label: 'pbr_neutral（Khronos PBR 材质保真）' },
  { value: 'gt_uchimura', label: 'gt_uchimura（Gran Turismo 平滑曲线）' },
  { value: 'reinhard_extended', label: 'reinhard_extended（扩展 Reinhard）' },
  { value: 'linear_clamp', label: 'linear_clamp（线性截断调试）' },
];

export const BLOOM_BLEND_OPTIONS: readonly DropdownOption[] = [
  { value: 'additive', label: 'additive（经典叠加）' },
  { value: 'scatter', label: 'scatter（能量守恒 lerp 散射）' },
];

export const LUT_INTERP_OPTIONS: readonly DropdownOption[] = [
  { value: 'tetrahedral', label: 'tetrahedral（四面体高精度插值）' },
  { value: 'trilinear', label: 'trilinear（三线性硬件查找）' },
];

export const COLOR_SCOPES_OPTIONS: readonly DropdownOption[] = [
  { value: 'off', label: 'off（关闭 · 零开销裁剪）' },
  { value: 'waveform', label: 'waveform（亮度示波器 Waveform）' },
  { value: 'parade', label: 'parade（RGB 分量 Parade）' },
  { value: 'histogram', label: 'histogram（线性+显示双域直方图）' },
  { value: 'false_color', label: 'false_color（IRE 曝光伪彩监看）' },
  { value: 'all', label: 'all（全套示波器三联面板）' },
];

/** Debug view is generated from FRAME_SIGNALS so P3 additions appear automatically. */
export const DEBUG_OPTIONS: readonly DropdownOption[] = [
  { value: '__final__', label: '最终输出（Final）' },
  ...FRAME_SIGNALS.map((signal): DropdownOption => ({ value: signal, label: signal })),
];

/**
 * R-01 / R-04 / R-10 contract honesty: these RendererConfig fields have NO
 * GPU consumer in P3. They are kept in the frozen schemaVersion-4 shape (used
 * by replays/results) but the HUD labels them unsupported. See
 * reports/p2/reviews/wiring-fix.md for the full audit.
 *
 * post.taa is NOT in this list: P15 consumes it as a short-history temporal
 * ablation switch. It stays disabled in the HUD because P3 deliberately does
 * not ship a TAA scheme — that is a scope decision, not a missing consumer.
 */
export const INERT_CONFIG_NOTE = 'remaining metadata-only fields（无独立 GPU 消费者）：'
  + 'reflection.source、'
  + 'fsss.historyMaxFrames、'
  + 'benchmark.{tickRateHz, captureImagesDuringTiming}（§8/§13 已全面接通 post.* 三域后处理栈、resolution.* 三级分辨率解耦及 coordinates.jitterOwner）。'
  + '§2 章节 2 已解除 inert：transport.missPolicy（zero_with_confidence / environment_fallback / registered_probe 三条 GPU 分支）、'
  + 'transport.multiBounce（P06_Source 受控前帧反馈，增益 <1）、'
  + 'transport.historyMaxFrames（P07b 动态历史 alpha）、'
  + 'transport.deepLayer（P04j viewZ > primaryZ 第二深度层 2-MRT 剥离，写入 u32 掩码高 16 bit）、'
  + 'transport.guardBandPixels（外扩内部光栅视锥 + P17 裁剪与外圈置信度衰减）；'
  + 'lighting.aoBackend 现为 none / xegtao（P04g-i 独立 5 级加权深度 Mip + 3 切片地平线积分 + 双边降噪）/ shared_ssilvb；'
  + 'transport.backend 现为 none / ssilvb / radiance_cascades（P07f-i 三层区间级联）。'
  + '注意：strict_screen 仍禁止 deepLayer / guardBandPixels>0 / 非 zero_with_confidence 的 missPolicy / expanded_inputs，验收需切 screen_projection 或 presentation。'
  + '已启用消费：lighting.contactShadows(屏幕空间接触阴影并入主太阳可见性)、post.taa(P15 short-history 时域重投影消融开关，非独立 TAA 方案)、'
  + '§4 体积雾与 FSSS-B 已全部解除 inert：fog.tilePixels / depthSlices（真实 3D Storage3DTexture 动态尺寸）、fog.historyMaxFrames（三维世界坐标重投影 + lightingRevision/mediumRevision 失效重置）、'
  + 'fog.transmittance（scalar / rgb 彩色吸收透射）、fog.scatterOpticalDepth（分离总消光 τ_t 与散射光学厚度 τ_s，纯吸收 σ_s=0 零模糊）、'
  + 'fog.lightInscatter（P11a CSM/Local Shadow Atlas 阴影采样 + HG 相位 + airIndicesRead 空气内散射）、'
  + 'fsss.variant（off / normalized_multiscale_a / paper_b Elek 2013 APSF）、fsss.transparentSources（条件 Pass P14e_FsssTransparent 透明霓虹/发光粒子雾晕）、'
  + 'lighting.analyticDiskLtc（解析三次特征根 ltc_disk，关闭时退回 12 边多边形对照）、'
  + 'lighting.areaLightShadows（面积光透视阴影槽位 + 各向异性 PCSS）、'
  + 'lighting.cosineSpaceQuadUv（P05a/P05b 与 F02 的余弦空间 tri_ray 透视反射 UV + 精确地平线裁剪，关闭时退回正交 quadCookie 作有符号 A/B 对照）、'
  + 'lighting.dynamicScreenPrefilter（P04d 按需 RGBA16F 可分离高斯 LOD0..3 预过滤，关闭时冻结图集）、'
  + 'reflection.hiZTracing / virtualReprojection / historyMaxFrames / fallback=probe / planarReflection / planarHeight（§5.1-§5.3 7 级 Min/Max Hi-Z SSR + P09 独立高光时域解析 + Box/Sphere 视差校正探针 + 镜像平面反射）、'
  + 'materials.transmission / water / skinDiffusion / extendedPbr / hair / decals / pom（§6.1-§6.5 24 B/sample 异构 GBuffer + 八面体法线 + 折射/水面 + Burley 皮肤扩散 + Clearcoat/Sheen/Anisotropy/Iridescence/Hair/Depth Decal/POM）、'
  + 'transparency.mode / physicalSlices / virtualSlices / depthOffsetSlices / earlyOutDepth / particles / particlePreset（§3 AVBOIT 自适应体素无序透明 P14a-d + 确定性 Compute GPU 粒子，明确禁用 WOIT/MBOIT/WBOIT）、'
  + '§11 第二代屏幕空间算法（reflection.tracingMode=stochastic_vndf / roughnessBias / coneFiltering / localRayReuse + P08 2-MRT RayPdf + 5 级可分离高斯锥形滤波；lighting.screenShadowMode=bend_sss 1D 共享内存 Compute 波前阴影 P04m_BendSSS；transport.backend=ss_restir 三 Pass P07j/k/l 屏幕空间 ReSTIR GI；transport.rcBilinearFix / rcGuiding 辐射度级联双线性防漏光与粗级联重要性引导）。'
  + 'post.outputTransformCount≠1 会被 setConfig 直接拒绝。';

/** three r187 only honours 1 or 4 samples; 2x would be silently downgraded. */
export const ANTIALIASING_MODES: readonly AntialiasingMode[] = [
  'off', 'msaa4', 'fxaa', 'msaa4+fxaa',
];

export function isAntialiasingMode(value: string): value is AntialiasingMode {
  return (ANTIALIASING_MODES as readonly string[]).includes(value);
}

/* ------------------------------------------------------------------ *
 * HUD chrome
 * ------------------------------------------------------------------ */

export const PAGE_TABS: readonly { id: PageId; label: string; key: string }[] = [
  { id: 'overview', label: '概览', key: '1' },
  { id: 'scene', label: '场景', key: '2' },
  { id: 'render', label: '渲染', key: '3' },
  { id: 'graph', label: '图', key: '4' },
  { id: 'diagnostics', label: '诊断', key: '5' },
  { id: 'benchmark', label: '基准', key: '6' },
];

export const SHORTCUTS: readonly { keys: string; label: string }[] = [
  { keys: 'H / `', label: '显示 / 隐藏 HUD' },
  { keys: '1 – 6', label: '切换分页' },
  { keys: 'Space', label: '暂停 / 继续' },
  { keys: '.', label: '单帧步进' },
  { keys: 'G', label: '跳到「图」页' },
  { keys: 'F', label: '跳到「概览」页' },
  { keys: '?', label: '显示 / 隐藏本帮助' },
  { keys: 'Esc', label: '关闭浮层 / 下拉' },
];

/* ------------------------------------------------------------------ *
 * Helpers
 * ------------------------------------------------------------------ */

export function asRecord(value: unknown): Record<string, unknown> | null {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

function str(rec: Record<string, unknown> | null, key: string): string {
  const value = rec?.[key];
  return typeof value === 'string' ? value : '';
}

function bool(rec: Record<string, unknown> | null, key: string, fallback: boolean): boolean {
  const value = rec?.[key];
  return typeof value === 'boolean' ? value : fallback;
}

export async function fetchJson(url: string): Promise<unknown> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  return (await response.json()) as unknown;
}

export function toSceneOptions(data: unknown): { options: SceneOption[]; defaultId: string } {
  const root = asRecord(data);
  const scenes = root?.['scenes'];
  const options: SceneOption[] = [];
  if (Array.isArray(scenes)) {
    for (const entry of scenes) {
      const rec = asRecord(entry);
      const sceneId = str(rec, 'sceneId');
      const displayName = str(rec, 'displayName');
      if (sceneId === '' || displayName === '') continue;
      const manifest = str(rec, 'manifestPath');
      options.push({
        sceneId,
        displayName,
        tier: str(rec, 'tier') || '—',
        description: str(rec, 'description') || (manifest !== '' ? `资源：${manifest}` : '—'),
        loadPolicy: str(rec, 'loadPolicy') || '—',
        enabled: bool(rec, 'enabled', true),
      });
    }
  }
  return { options, defaultId: str(root, 'defaultStartupSceneId') };
}

export function toEnvironmentOptions(data: unknown): { options: EnvironmentOption[]; defaultId: string } {
  const root = asRecord(data);
  const assets = root?.['assets'];
  const options: EnvironmentOption[] = [];
  if (Array.isArray(assets)) {
    for (const entry of assets) {
      const rec = asRecord(entry);
      const id = str(rec, 'id');
      if (id === '') continue;
      const description = str(rec, 'description');
      const status = str(rec, 'status');
      const kind = str(rec, 'kind');
      const suffix = status !== '' && status !== 'available' ? `（${status}）` : '';
      options.push({
        presetId: id,
        label: `${id}${description !== '' ? ` — ${description}` : ''}${suffix}`,
        description: description || '—',
        status: status || 'unknown',
        kind: kind || '—',
      });
    }
  }
  return { options, defaultId: str(root, 'defaultPresetId') };
}

export function toVerification(data: unknown): VerificationData {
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
      if (rec === null) {
        blockers.push({ code: '', severity: '', message: '', extra: {} });
        continue;
      }
      const extra: Record<string, string> = {};
      for (const [key, value] of Object.entries(rec)) {
        if (key === 'code' || key === 'severity' || key === 'message') continue;
        if (typeof value === 'string') extra[key] = value;
        else if (Array.isArray(value)) extra[key] = value.map(String).join(', ');
        else if (typeof value === 'number' || typeof value === 'boolean') extra[key] = String(value);
      }
      blockers.push({
        code: str(rec, 'code'),
        severity: str(rec, 'severity'),
        message: str(rec, 'message'),
        extra,
      });
    }
  }
  return { readiness, blockers };
}

/** Build a nested patch object from a path, e.g. ['transport','backend'] -> { transport: { backend: v } }. */
export function buildPatch(path: readonly string[], value: unknown): Record<string, unknown> {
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

export function featureLabel(status: FeatureStatus): string {
  switch (status) {
    case 'supported': return '支持';
    case 'planned': return '未实现';
    case 'unsupported': return '不支持';
    case 'unavailable': return '不可用';
    default: return status;
  }
}

export function featureClass(status: FeatureStatus): string {
  switch (status) {
    case 'supported': return 'supported';
    case 'planned': return 'planned';
    case 'unsupported': return 'unsupported';
    case 'unavailable': return 'unsupported';
    default: return '';
  }
}

export function fmtVec3(v: readonly [number, number, number]): string {
  return `${v[0].toFixed(2)}, ${v[1].toFixed(2)}, ${v[2].toFixed(2)}`;
}

export function tierLabel(tier: string): string {
  if (tier === 'heavy') return '重场景';
  if (tier === 'light') return '轻量';
  return tier;
}

export function truncate(text: string, max: number): string {
  return text.length <= max ? text : `${text.slice(0, Math.max(1, max - 1))}…`;
}

export const DEFAULT_CONFIG = DEFAULT_RENDERER_CONFIG;
