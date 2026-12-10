import { describe, expect, it } from 'vitest';
import {
  DEFAULT_RENDERER_CONFIG,
  FEATURE_MATRIX_P1,
  type FeatureMatrix,
  type RendererConfig,
} from '../../contracts/index.js';
import { DEFERRED_PASSES } from '../pipelines/passSpecs.js';
import { DEFERRED_LOCAL_SIGNALS, DEFERRED_SIGNAL_FALLBACKS } from '../pipelines/deferredScreenSpace.js';
import { AREA_LIGHT_PREFILTER_SIGNAL } from '../features/areaLightPrefilterFeature.js';
import { LIGHT_CULL_SIGNAL } from '../features/lightClusterFeature.js';
import { REFLECTION_LOCAL_SIGNALS } from '../features/reflectionComposeFeature.js';
import { LOCAL_SHADOW_ATLAS_SIGNAL } from '../lighting/shadowAtlas.js';
import { SPECULAR_HISTORY_SIGNAL } from '../reflection/specularResolve.js';
import { RenderGraph, evaluateCondition, fnv1a32 } from './RenderGraph.js';
import { ResourcePool } from './ResourcePool.js';
import { PipelineRegistry } from './PipelineRegistry.js';
import { FrameTimingRecorder, aggregateTiming } from './timing.js';

const graph = () => new RenderGraph('deferred_screen_space', DEFERRED_PASSES, {
  localSignals: [...DEFERRED_LOCAL_SIGNALS],
  signalFallbacks: DEFERRED_SIGNAL_FALLBACKS,
});

/**
 * §2 experimental backends are OFF in DEFAULT_RENDERER_CONFIG by design:
 * XeGTAO (aoBackend=shared_ssilvb), Radiance Cascades (backend=ssilvb) and
 * depth peeling (deepLayer=false). These tests assert the OTHER config axes,
 * so filter the baseline-disabled chapter-2 passes out instead of restating
 * the same 8 ids in every assertion.
 */
const BASELINE_OFF = [
  'P00d_Atmosphere',
  'P01b_ShadowBlockerHiZ',
  'P03b_Wetness',
  'P04g_XeGtaoPrefilter', 'P04h_XeGtaoMain', 'P04i_XeGtaoDenoise',
  'P04j_DepthPeel',
  'P05r_RestirDI_Candidates', 'P05r_RestirDI_Reuse',
  'P05s_SigmaShadow',
  'P07f_RC_Cascade0', 'P07g_RC_Cascade1', 'P07h_RC_Cascade2', 'P07i_RC_Merge',
  'P07j_ReSTIR_Candidates', 'P07k_ReSTIR_Temporal', 'P07l_ReSTIR_Spatial',
  'P07m_SharcUpdate',
  'P14e_FsssTransparent',
  'P14g_Caustics',
  'P16a_AutoExposure', 'P16b_MotionBlur', 'P16c_DepthOfField', 'P16d_PostCompose',
  'P16e_LensFlare', 'P16f_Halation', 'P16g_LocalToneMap', 'P16h_ColorLutBake',
  'P17a_Sharpen', 'P17b_Smaa', 'P17c_LensOptics', 'P17d_Stylized', 'P17e_DisplayFinish',
  'P18b_ColorScopes',
] as const;
const disabledIds = (compiled: ReturnType<ReturnType<typeof graph>['compile']>): string[] =>
  compiled.disabled.map((d) => d.id).filter((id) => !BASELINE_OFF.includes(id as never)).sort();

describe('declarative RenderGraph (P2)', () => {
  it('passes structural validation: one producer per signal, no dead outputs, no cycles', () => {
    const issues = graph().validate();
    expect(issues).toEqual([]);
  });

  it('compiles a deterministic plan for the default config', () => {
    const a = graph().compile(DEFAULT_RENDERER_CONFIG, { matrix: FEATURE_MATRIX_P1 });
    const b = graph().compile(DEFAULT_RENDERER_CONFIG, { matrix: FEATURE_MATRIX_P1 });
    expect(a.configHash).toBe(b.configHash);
    expect(a.passes.map((pass) => pass.id)).toEqual(b.passes.map((pass) => pass.id));
    expect(a.passes.length).toBe(DEFERRED_PASSES.length - BASELINE_OFF.length);
    expect(disabledIds(a)).toEqual([]);
    expect(a.timingGroups).toContain('gbuffer');
    expect(a.timingGroups).toContain('transport');
  });

  it('orders every consumer after its producer', () => {
    const compiled = graph().compile(DEFAULT_RENDERER_CONFIG, { matrix: FEATURE_MATRIX_P1 });
    const order = new Map(compiled.passes.map((pass) => [pass.id, pass.order]));
    for (const pass of compiled.passes) {
      for (const signal of pass.reads) {
        const producer = compiled.resources.find((resource) => resource.signal === signal);
        if (producer && producer.producedBy !== pass.id) {
          expect(order.get(producer.producedBy)!).toBeLessThan(pass.order);
        }
      }
    }
  });

  it('never aliases AOFilteredDepth and ConservativeHiZ', () => {
    const g = graph();
    const compiled = g.compile(DEFAULT_RENDERER_CONFIG, { matrix: FEATURE_MATRIX_P1 });
    const ao = compiled.resources.find((resource) => resource.signal === 'AOFilteredDepth');
    const hiz = compiled.resources.find((resource) => resource.signal === 'ConservativeHiZ');
    expect(ao?.aliasGroup).toBe('SEPARATED:AOFilteredDepth');
    expect(hiz?.aliasGroup).toBe('SEPARATED:ConservativeHiZ');
    expect(ao?.aliasGroup).not.toBe(hiz?.aliasGroup);

    const aliasing = new RenderGraph('bad', [{
      ...DEFERRED_PASSES.find((pass) => pass.id === 'P04a_AODepth')!,
      id: 'BAD_ALIAS',
      writes: ['AOFilteredDepth', 'ConservativeHiZ'],
    }], {
      localSignals: [...DEFERRED_LOCAL_SIGNALS],
      signalFallbacks: DEFERRED_SIGNAL_FALLBACKS,
    });
    expect(aliasing.validate().some((issue) => issue.code === 'DEPTH_ALIAS')).toBe(true);
  });

  it('rejects unknown FrameSignals and duplicate pass ids at registration time', () => {
    const g = new RenderGraph('x');
    expect(() => g.register({ ...DEFERRED_PASSES[0]!, reads: ['NotASignal' as never] })).toThrow(/unknown FrameSignal/);
    g.register(DEFERRED_PASSES[0]!);
    expect(() => g.register(DEFERRED_PASSES[0]!)).toThrow(/duplicate pass id/);
  });

  it('disables passes whose features are unsupported and records gate notes', () => {
    const blocked: FeatureMatrix = {
      ...FEATURE_MATRIX_P1,
      features: FEATURE_MATRIX_P1.features.map((entry) => (
        entry.id === 'ssilvb_ao_diffuse' || entry.id === 'screen_space_reflection'
          ? { ...entry, status: 'unsupported' as const }
          : entry
      )),
    };
    const compiled = graph().compile(DEFAULT_RENDERER_CONFIG, { matrix: blocked });
    expect(compiled.disabled.some((entry) => entry.id === 'P07a_Transport')).toBe(true);
    expect(compiled.disabled.some((entry) => entry.id === 'P08_Specular')).toBe(true);
    expect(compiled.gateNotes.length).toBeGreaterThan(0);
    expect(compiled.passes.length).toBeLessThan(DEFERRED_PASSES.length);
  });

  it('strict_screen excludes presentation-only passes', () => {
    const g = new RenderGraph('profiles', [
      { ...DEFERRED_PASSES[1]!, id: 'STRICT_ONLY', qualityProfile: 'strict_screen', writes: ['SourceRadiance'] },
      { ...DEFERRED_PASSES[1]!, id: 'PRESENT_ONLY', qualityProfile: 'presentation', writes: ['DirectionalRadiance'] },
    ]);
    const strict = g.compile({ ...DEFAULT_RENDERER_CONFIG, inputMode: 'strict_screen' });
    expect(strict.disabled.some((entry) => entry.id === 'PRESENT_ONLY')).toBe(true);
    const presentation = g.compile({ ...DEFAULT_RENDERER_CONFIG, inputMode: 'presentation' });
    expect(presentation.disabled.some((entry) => entry.id === 'STRICT_ONLY')).toBe(true);
  });

  it('configHash changes with any config field and is stable across key order', () => {
    const a: RendererConfig = { ...DEFAULT_RENDERER_CONFIG, post: { ...DEFAULT_RENDERER_CONFIG.post, taa: false } };
    expect(fnv1a32(JSON.stringify(a))).not.toBe(fnv1a32(JSON.stringify(DEFAULT_RENDERER_CONFIG)));
    expect(graph().compile(a).configHash).not.toBe(graph().compile(DEFAULT_RENDERER_CONFIG).configHash);
  });

  it('evaluates declarative conditions without functions in the spec', () => {
    expect(evaluateCondition({ kind: 'flag', path: 'post.taa', equals: true }, DEFAULT_RENDERER_CONFIG)).toBe(true);
    expect(evaluateCondition({ kind: 'flag', path: 'post.taa', equals: false }, DEFAULT_RENDERER_CONFIG)).toBe(false);
    expect(evaluateCondition({ kind: 'milestoneAtMost', milestone: 'M3' }, DEFAULT_RENDERER_CONFIG)).toBe(true);
    expect(evaluateCondition({ kind: 'milestoneAtMost', milestone: 'M5' }, DEFAULT_RENDERER_CONFIG)).toBe(false);
    expect(evaluateCondition({ kind: 'anyOf', conditions: [
      { kind: 'flag', path: 'post.taa', equals: false },
      { kind: 'flag', path: 'fog.mode', equals: 'froxel' },
    ] }, DEFAULT_RENDERER_CONFIG)).toBe(true);
  });

  it('prunes GPU passes on config flags and emits semantic fallbacks without killing downstream present', () => {
    const noShadow = graph().compile({
      ...DEFAULT_RENDERER_CONFIG,
      lighting: { ...DEFAULT_RENDERER_CONFIG.lighting, shadowMaps: false },
    }, { matrix: FEATURE_MATRIX_P1 });
    expect(disabledIds(noShadow)).toEqual(['P01_Shadow', 'P04m_BendSSS']);
    expect(noShadow.fallbacks).toContainEqual({ signal: 'ShadowDepth', policy: 'white' });
    expect(noShadow.fallbacks).toContainEqual({ signal: 'shadow:BendSSS', policy: 'white' });
    expect(noShadow.passes.some((p) => p.id === 'P05a_DirectDiffuse')).toBe(true);
    expect(noShadow.passes.some((p) => p.id === 'P17_Present')).toBe(true);

    // §7.2: P04b_HiZ stays alive while GPU occlusion culling is active; turning
    // off both SSR and occlusion culling prunes P04b_HiZ cleanly.
    const noSsrWithOcc = graph().compile({
      ...DEFAULT_RENDERER_CONFIG,
      reflection: { ...DEFAULT_RENDERER_CONFIG.reflection, enabled: false },
    }, { matrix: FEATURE_MATRIX_P1 });
    expect(disabledIds(noSsrWithOcc)).toEqual([
      'P07c_ReflectionSource',
      'P07d_PlanarReflection',
      'P08_Specular',
      'P09_SpecularResolve',
    ]);
    expect(noSsrWithOcc.passes.some((p) => p.id === 'P04b_HiZ')).toBe(true);

    const noSsr = graph().compile({
      ...DEFAULT_RENDERER_CONFIG,
      reflection: { ...DEFAULT_RENDERER_CONFIG.reflection, enabled: false },
      culling: { ...DEFAULT_RENDERER_CONFIG.culling, occlusionCulling: false },
    }, { matrix: FEATURE_MATRIX_P1 });
    expect(disabledIds(noSsr)).toEqual([
      'P04b_HiZ',
      'P07c_ReflectionSource',
      'P07d_PlanarReflection',
      'P08_Specular',
      'P09_SpecularResolve',
    ]);
    expect(noSsr.fallbacks).toContainEqual({ signal: 'IndirectSpecularRadiance', policy: 'zero' });
    expect(noSsr.passes.some((p) => p.id === 'P10_OpaqueCompose')).toBe(true);

    // §7.2: P01c_GpuCull orders before P02_GBuffer and prunes cleanly when culling.enabled=false
    const cullOnPlan = graph().compile(DEFAULT_RENDERER_CONFIG, { matrix: FEATURE_MATRIX_P1 });
    const p01cOrder = cullOnPlan.passes.find((p) => p.id === 'P01c_GpuCull')!.order;
    const p02Order = cullOnPlan.passes.find((p) => p.id === 'P02_GBuffer')!.order;
    expect(p01cOrder).toBeLessThan(p02Order);
    const gpuCullOff = graph().compile({
      ...DEFAULT_RENDERER_CONFIG,
      culling: { ...DEFAULT_RENDERER_CONFIG.culling, enabled: false },
    }, { matrix: FEATURE_MATRIX_P1 });
    expect(disabledIds(gpuCullOff)).toEqual(['P01c_GpuCull']);
    expect(gpuCullOff.passes.some((p) => p.id === 'P02_GBuffer')).toBe(true);

    const noGi = graph().compile({
      ...DEFAULT_RENDERER_CONFIG,
      transport: { ...DEFAULT_RENDERER_CONFIG.transport, backend: 'none' },
    }, { matrix: FEATURE_MATRIX_P1 });
    expect(disabledIds(noGi)).toEqual([
      'P07a_Transport',
      'P07b_DiffuseResolve',
      'P07e_RoughSpecular',
    ]);
    expect(noGi.fallbacks).toContainEqual({ signal: 'IndirectDiffuseIrradiance', policy: 'zero' });
    expect(noGi.passes.some((p) => p.id === 'P10_OpaqueCompose')).toBe(true);

    const analyticFog = graph().compile({
      ...DEFAULT_RENDERER_CONFIG,
      fog: { ...DEFAULT_RENDERER_CONFIG.fog, mode: 'analytic' },
    }, { matrix: FEATURE_MATRIX_P1 });
    expect(disabledIds(analyticFog)).toEqual(['P11a_Froxel']);
    expect(analyticFog.passes.some((p) => p.id === 'P11_Medium')).toBe(true);

    const fogOff = graph().compile({
      ...DEFAULT_RENDERER_CONFIG,
      fog: { ...DEFAULT_RENDERER_CONFIG.fog, mode: 'off' },
    }, { matrix: FEATURE_MATRIX_P1 });
    expect(disabledIds(fogOff)).toEqual(['P11_Medium', 'P11a_Froxel']);
    expect(fogOff.fallbacks).toContainEqual({ signal: 'FogPrefix', policy: 'identity_fog' });

    const fsssOff = graph().compile({
      ...DEFAULT_RENDERER_CONFIG,
      fsss: { ...DEFAULT_RENDERER_CONFIG.fsss, enabled: false, variant: 'off' },
    }, { matrix: FEATURE_MATRIX_P1 });
    expect(disabledIds(fsssOff)).toEqual(['P13_FSSS']);
    expect(fsssOff.fallbacks).toContainEqual({
      signal: 'FoggedHDR',
      policy: { passthrough: 'OpaqueFogHDR' },
    });

    // §4.5: P14e_FsssTransparent is pruned by default and activates ONLY when
    // fsss.enabled && fsss.transparentSources && variant !== 'off' (supports paper_b).
    const fsssTransOn = graph().compile({
      ...DEFAULT_RENDERER_CONFIG,
      fsss: {
        ...DEFAULT_RENDERER_CONFIG.fsss,
        enabled: true,
        variant: 'paper_b',
        transparentSources: true,
      },
    }, { matrix: FEATURE_MATRIX_P1 });
    expect(fsssTransOn.passes.some((p) => p.id === 'P14e_FsssTransparent')).toBe(true);
    const p14dOrder = fsssTransOn.passes.find((p) => p.id === 'P14d_OITAccumulateResolve')!.order;
    const p14eOrder = fsssTransOn.passes.find((p) => p.id === 'P14e_FsssTransparent')!.order;
    const p15Order = fsssTransOn.passes.find((p) => p.id === 'P15_TemporalOutput')!.order;
    expect(p14dOrder).toBeLessThan(p14eOrder);
    expect(p14eOrder).toBeLessThan(p15Order);
  });

  it('prunes P04c_LightCull when clusteredCulling is off and keeps direct shading alive', () => {
    const cullOff = graph().compile({
      ...DEFAULT_RENDERER_CONFIG,
      lighting: { ...DEFAULT_RENDERER_CONFIG.lighting, clusteredCulling: false },
    }, { matrix: FEATURE_MATRIX_P1 });
    expect(disabledIds(cullOff)).toEqual(['P04c_LightCull']);
    expect(cullOff.fallbacks).toContainEqual({ signal: LIGHT_CULL_SIGNAL, policy: 'zero' });
    // The fused 2-MRT direct-lighting pass still runs: the shader falls back to the full
    // light loop (forEachLight Else branch), which is the deterministic A/B
    // reference used by verify-multi-light.mjs.
    const directPass = cullOff.passes.find((p) => p.id === 'P05a_DirectDiffuse');
    expect(directPass).toBeDefined();
    expect(directPass?.writes).toContain('DirectDiffuseIrradiance');
    expect(directPass?.writes).toContain('DirectSpecularRadiance');
    const cullOn = graph().compile(DEFAULT_RENDERER_CONFIG, { matrix: FEATURE_MATRIX_P1 });
    expect(disabledIds(cullOn)).toEqual([]);
    expect(cullOn.passes.some((p) => p.id === 'P04c_LightCull')).toBe(true);
  });

  it('tracks cross-frame history lifetimes and extends upstream lastUse to P16_HistoryCopy', () => {
    const compiled = graph().compile(DEFAULT_RENDERER_CONFIG, { matrix: FEATURE_MATRIX_P1 });
    const p15 = compiled.passes.find((p) => p.id === 'P15_TemporalOutput')!;
    const p16 = compiled.passes.find((p) => p.id === 'P16_HistoryCopy')!;
    const fogged = compiled.resources.find((r) => r.signal === 'FoggedHDR')!;
    const resolvedOpaque = compiled.resources.find((r) => r.signal === 'temporal:ResolvedOpaque')!;
    const idi = compiled.resources.find((r) => r.signal === 'IndirectDiffuseIrradiance')!;
    const giHist = compiled.resources.find((r) => r.signal === 'GIHistory')!;
    const tempHist = compiled.resources.find((r) => r.signal === 'TemporalHistory')!;

    expect(fogged.lastUse).toBeGreaterThanOrEqual(p15.order);
    expect(resolvedOpaque.lastUse).toBeGreaterThanOrEqual(p16.order);
    expect(idi.lastUse).toBeGreaterThanOrEqual(p16.order);
    expect(giHist.persistent).toBe(true);
    expect(tempHist.persistent).toBe(true);
    expect(giHist.firstUse).toBe(0);
    expect(giHist.lastUse).toBe(compiled.passes.length - 1);

    // §5.2: P08_Specular orders strictly before P09_SpecularResolve, and
    // refl:SpecularHistory is tracked as a persistent cross-frame resource.
    const p08 = compiled.passes.find((p) => p.id === 'P08_Specular')!;
    const p09 = compiled.passes.find((p) => p.id === 'P09_SpecularResolve')!;
    const specHist = compiled.resources.find((r) => r.signal === SPECULAR_HISTORY_SIGNAL)!;
    expect(p08.order).toBeLessThan(p09.order);
    expect(specHist.persistent).toBe(true);
    expect(specHist.historyConsumedBy).toContain('P09_SpecularResolve');
  });

  it('supports pipeline-local transient signals for heterogeneous pipelines (Forward+)', () => {
    const fwdGraph = new RenderGraph(
      'forward_pbr_baseline',
      [
        {
          id: 'F01_Prepass',
          label: 'Prepass',
          stage: 'prepass',
          milestone: 'M1',
          reads: [],
          writes: ['GBufferDepth'],
          extent: 'render',
          usage: 'depth',
          timingGroup: 'gbuffer',
          qualityProfile: 'both',
        },
        {
          id: 'F02_Forward',
          label: 'Forward',
          stage: 'forward',
          milestone: 'M1',
          reads: ['GBufferDepth'],
          writes: ['fwd:OpaqueHDR'],
          extent: 'render',
          usage: 'color',
          timingGroup: 'direct',
          qualityProfile: 'both',
        },
        {
          id: 'F03_Resolve',
          label: 'Resolve',
          stage: 'temporal',
          milestone: 'M1',
          reads: ['fwd:OpaqueHDR'],
          writes: ['FinalHDR'],
          extent: 'render',
          usage: 'color',
          timingGroup: 'temporal',
          qualityProfile: 'both',
        },
      ],
      { localSignals: ['fwd:OpaqueHDR'] },
    );
    expect(fwdGraph.validate()).toEqual([]);
    const compiled = fwdGraph.compile(DEFAULT_RENDERER_CONFIG);
    expect(compiled.passes.map((p) => p.id)).toEqual(['F01_Prepass', 'F02_Forward', 'F03_Resolve']);
    expect(() =>
      fwdGraph.register({
        id: 'BAD_LOCAL',
        label: 'Bad',
        stage: 'post',
        milestone: 'M1',
        reads: ['fwd:Unregistered'],
        writes: ['FinalHDR'],
        extent: 'render',
        usage: 'color',
        timingGroup: 'post',
        qualityProfile: 'both',
      }),
    ).toThrow(/unknown FrameSignal/);
  });

  it('orders and conditionally prunes §6 M4 material passes (P03_Decal, P07s_SkinDiffusion, P14f_TransmissionWater)', () => {
    const g = graph();
    expect(g.validate()).toEqual([]);
    const enabledPlan = g.compile(DEFAULT_RENDERER_CONFIG);
    const activeIds = enabledPlan.passes.map((p) => p.id);
    const idx = (id: string) => activeIds.indexOf(id);
    expect(idx('P02_GBuffer')).toBeGreaterThanOrEqual(0);
    expect(idx('P03_Decal')).toBeGreaterThan(idx('P02_GBuffer'));
    expect(idx('P05a_DirectDiffuse')).toBeGreaterThan(idx('P03_Decal'));
    expect(idx('P07s_SkinDiffusion')).toBeGreaterThan(idx('P05a_DirectDiffuse'));
    expect(idx('P10_OpaqueCompose')).toBeGreaterThan(idx('P07s_SkinDiffusion'));
    expect(idx('P14f_TransmissionWater')).toBeGreaterThan(idx('P10_OpaqueCompose'));
    expect(idx('P15_TemporalOutput')).toBeGreaterThan(idx('P14f_TransmissionWater'));

    const disabledCfg = {
      ...DEFAULT_RENDERER_CONFIG,
      materials: {
        ...DEFAULT_RENDERER_CONFIG.materials,
        decals: false,
        skinDiffusion: false,
        transmission: false,
        water: false,
      },
    };
    const prunedPlan = g.compile(disabledCfg);
    const prunedIds = new Set(prunedPlan.passes.map((p) => p.id));
    expect(prunedIds.has('P03_Decal')).toBe(false);
    expect(prunedIds.has('P07s_SkinDiffusion')).toBe(false);
    expect(prunedIds.has('P14f_TransmissionWater')).toBe(false);
  });
});

describe('ResourcePool / PipelineRegistry / timing', () => {
  it('ping-pongs slots and invalidates history on reset', () => {
    const pool = new ResourcePool<string>();
    pool.register('FinalHDR', 'A', 'B');
    expect(pool.current('FinalHDR')).toBe('A');
    expect(pool.previous('FinalHDR')).toBe('B');
    expect(pool.swap('FinalHDR')).toBe('B');
    pool.advance('FinalHDR', {
      frameId: 1, renderSize: [960, 540], jitterUV: [0, 0], exposureScale: 1,
      cameraRevision: 0, lightingRevision: 0, mediumRevision: 0, resetReason: null,
    });
    expect(pool.validFrames('FinalHDR')).toBe(1);
    pool.advance('FinalHDR', {
      frameId: 2, renderSize: [960, 540], jitterUV: [0, 0], exposureScale: 1,
      cameraRevision: 0, lightingRevision: 0, mediumRevision: 0, resetReason: 'camera_cut',
    });
    expect(pool.validFrames('FinalHDR')).toBe(0);
    expect(pool.snapshot()[0]?.invalidatedBy).toBe('camera_cut');

    pool.setOverride('FinalHDR', 'FALLBACK_ZERO');
    expect(pool.resolve('FinalHDR')).toBe('FALLBACK_ZERO');
    expect(pool.hasOverride('FinalHDR')).toBe(true);
    pool.clearOverrides();
    expect(pool.resolve('FinalHDR')).toBe('B');

    // Zero-copy ping-pong exchange between two single-slot signals
    pool.registerSingle('TemporalHistory', 'HIST_RT');
    pool.registerSingle('ClearOpaqueHDR', 'OPAQUE_RT');
    pool.exchange('ClearOpaqueHDR', 'TemporalHistory');
    expect(pool.current('TemporalHistory')).toBe('OPAQUE_RT');
    expect(pool.current('ClearOpaqueHDR')).toBe('HIST_RT');
  });

  it('validate catches same-frame STAGE_ORDER_VIOLATION and gateNotes covers M4/M5 milestones', () => {
    const g = new RenderGraph('stage_order_test', [], { milestoneCeiling: 'M3' });
    g.register({
      id: 'EarlyConsumer',
      label: 'EarlyConsumer',
      stage: 'direct',
      milestone: 'M1',
      reads: ['FinalHDR'],
      writes: ['DirectDiffuseIrradiance'],
      extent: 'render',
      usage: 'color',
      qualityProfile: 'both',
      usesHistory: false,
      timingGroup: 'direct',
    });
    g.register({
      id: 'LateProducer',
      label: 'LateProducer',
      stage: 'post',
      milestone: 'M4',
      reads: ['DirectDiffuseIrradiance'],
      writes: ['FinalHDR'],
      extent: 'render',
      usage: 'color',
      qualityProfile: 'both',
      usesHistory: false,
      timingGroup: 'post',
      condition: { kind: 'flag', path: 'post.bloom', equals: true },
    });
    const issues = g.validate();
    expect(issues.some((i) => i.code === 'STAGE_ORDER_VIOLATION' && i.passId === 'EarlyConsumer')).toBe(true);

    const compiled = g.compile(DEFAULT_RENDERER_CONFIG);
    expect(compiled.gateNotes.some((n) => n.startsWith('M4:'))).toBe(true);
  });

  it('registry enforces unique pipeline ids', () => {
    const registry = new PipelineRegistry();
    registry.register({ id: 'a', label: 'A', description: '', milestones: ['M0'], passes: [], executors: () => new Map() });
    expect(() => registry.register({ id: 'a', label: 'A2', description: '', milestones: [], passes: [], executors: () => new Map() })).toThrow(/already registered/);
    expect(registry.list()[0]?.passCount).toBe(0);
  });

  it('timing records CPU submit time and leaves per-pass GPU time explicitly null', () => {
    const recorder = new FrameTimingRecorder();
    const end = recorder.begin('P02_GBuffer', 'gbuffer');
    end();
    const frame = recorder.finish({ frameIndex: 0, gpuTotalMs: null, cpuFrameMs: 1.5 });
    expect(frame.passes[0]?.passId).toBe('P02_GBuffer');
    expect(frame.passes[0]?.gpuMs).toBeNull();
    expect(aggregateTiming([frame]).gpuTotalMsMean).toBeNull();
  });
});
