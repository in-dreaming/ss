import { describe, expect, it } from 'vitest';
import {
  DEFAULT_RENDERER_CONFIG,
  FEATURE_MATRIX_P1,
  type FeatureMatrix,
  type RendererConfig,
} from '../../contracts/index.js';
import { DEFERRED_PASSES } from '../pipelines/passSpecs.js';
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
  localSignals: [
    LIGHT_CULL_SIGNAL,
    LOCAL_SHADOW_ATLAS_SIGNAL,
    AREA_LIGHT_PREFILTER_SIGNAL,
    ...REFLECTION_LOCAL_SIGNALS,
  ],
  signalFallbacks: {
    [LIGHT_CULL_SIGNAL]: 'zero',
    [LOCAL_SHADOW_ATLAS_SIGNAL]: 'white',
    [AREA_LIGHT_PREFILTER_SIGNAL]: 'zero',
    ...Object.fromEntries(REFLECTION_LOCAL_SIGNALS.map((s) => [s, 'zero' as const])),
  },
});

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
    expect(a.passes.length).toBe(DEFERRED_PASSES.length);
    expect(a.disabled).toEqual([]);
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
    }]);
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
    expect(noShadow.disabled.map((d) => d.id)).toEqual(['P01_Shadow']);
    expect(noShadow.fallbacks).toContainEqual({ signal: 'ShadowDepth', policy: 'white' });
    expect(noShadow.passes.some((p) => p.id === 'P05a_DirectDiffuse')).toBe(true);
    expect(noShadow.passes.some((p) => p.id === 'P17_Present')).toBe(true);

    const noSsr = graph().compile({
      ...DEFAULT_RENDERER_CONFIG,
      reflection: { ...DEFAULT_RENDERER_CONFIG.reflection, enabled: false },
    }, { matrix: FEATURE_MATRIX_P1 });
    expect(noSsr.disabled.map((d) => d.id).sort()).toEqual([
      'P04b_HiZ',
      'P07c_ReflectionSource',
      'P07d_PlanarReflection',
      'P08_Specular',
      'P09_SpecularResolve',
    ]);
    expect(noSsr.fallbacks).toContainEqual({ signal: 'IndirectSpecularRadiance', policy: 'zero' });
    expect(noSsr.passes.some((p) => p.id === 'P10_OpaqueCompose')).toBe(true);

    const noGi = graph().compile({
      ...DEFAULT_RENDERER_CONFIG,
      transport: { ...DEFAULT_RENDERER_CONFIG.transport, backend: 'none' },
    }, { matrix: FEATURE_MATRIX_P1 });
    expect(noGi.disabled.map((d) => d.id).sort()).toEqual([
      'P07a_Transport',
      'P07b_DiffuseResolve',
    ]);
    expect(noGi.fallbacks).toContainEqual({ signal: 'IndirectDiffuseIrradiance', policy: 'zero' });
    expect(noGi.passes.some((p) => p.id === 'P10_OpaqueCompose')).toBe(true);

    const analyticFog = graph().compile({
      ...DEFAULT_RENDERER_CONFIG,
      fog: { ...DEFAULT_RENDERER_CONFIG.fog, mode: 'analytic' },
    }, { matrix: FEATURE_MATRIX_P1 });
    expect(analyticFog.disabled.map((d) => d.id)).toEqual(['P11a_Froxel']);
    expect(analyticFog.passes.some((p) => p.id === 'P11_Medium')).toBe(true);

    const fogOff = graph().compile({
      ...DEFAULT_RENDERER_CONFIG,
      fog: { ...DEFAULT_RENDERER_CONFIG.fog, mode: 'off' },
    }, { matrix: FEATURE_MATRIX_P1 });
    expect(fogOff.disabled.map((d) => d.id).sort()).toEqual(['P11_Medium', 'P11a_Froxel']);
    expect(fogOff.fallbacks).toContainEqual({ signal: 'FogPrefix', policy: 'identity_fog' });

    const fsssOff = graph().compile({
      ...DEFAULT_RENDERER_CONFIG,
      fsss: { ...DEFAULT_RENDERER_CONFIG.fsss, enabled: false, variant: 'off' },
    }, { matrix: FEATURE_MATRIX_P1 });
    expect(fsssOff.disabled.map((d) => d.id)).toEqual(['P13_FSSS']);
    expect(fsssOff.fallbacks).toContainEqual({
      signal: 'FoggedHDR',
      policy: { passthrough: 'OpaqueFogHDR' },
    });
  });

  it('prunes P04c_LightCull when clusteredCulling is off and keeps direct shading alive', () => {
    const cullOff = graph().compile({
      ...DEFAULT_RENDERER_CONFIG,
      lighting: { ...DEFAULT_RENDERER_CONFIG.lighting, clusteredCulling: false },
    }, { matrix: FEATURE_MATRIX_P1 });
    expect(cullOff.disabled.map((d) => d.id)).toEqual(['P04c_LightCull']);
    expect(cullOff.fallbacks).toContainEqual({ signal: LIGHT_CULL_SIGNAL, policy: 'zero' });
    // The direct-lighting passes still run: the shader falls back to the full
    // light loop (forEachLight Else branch), which is the deterministic A/B
    // reference used by verify-multi-light.mjs.
    expect(cullOff.passes.some((p) => p.id === 'P05a_DirectDiffuse')).toBe(true);
    expect(cullOff.passes.some((p) => p.id === 'P05b_DirectSpecular')).toBe(true);
    const cullOn = graph().compile(DEFAULT_RENDERER_CONFIG, { matrix: FEATURE_MATRIX_P1 });
    expect(cullOn.disabled.map((d) => d.id)).toEqual([]);
    expect(cullOn.passes.some((p) => p.id === 'P04c_LightCull')).toBe(true);
  });

  it('tracks cross-frame history lifetimes and extends upstream lastUse to P16_HistoryCopy', () => {
    const compiled = graph().compile(DEFAULT_RENDERER_CONFIG, { matrix: FEATURE_MATRIX_P1 });
    const p16 = compiled.passes.find((p) => p.id === 'P16_HistoryCopy')!;
    const fogged = compiled.resources.find((r) => r.signal === 'FoggedHDR')!;
    const idi = compiled.resources.find((r) => r.signal === 'IndirectDiffuseIrradiance')!;
    const giHist = compiled.resources.find((r) => r.signal === 'GIHistory')!;
    const tempHist = compiled.resources.find((r) => r.signal === 'TemporalHistory')!;

    expect(fogged.lastUse).toBeGreaterThanOrEqual(p16.order);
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
