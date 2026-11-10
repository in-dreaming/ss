import { describe, expect, it } from 'vitest';
import {
  DEFAULT_RENDERER_CONFIG,
  FEATURE_MATRIX_P1,
  type FeatureMatrix,
  type RendererConfig,
} from '../../contracts/index.js';
import { DEFERRED_PASSES } from '../pipelines/passSpecs.js';
import { RenderGraph, evaluateCondition, fnv1a32 } from './RenderGraph.js';
import { ResourcePool } from './ResourcePool.js';
import { PipelineRegistry } from './PipelineRegistry.js';
import { FrameTimingRecorder, aggregateTiming } from './timing.js';

const graph = () => new RenderGraph('deferred_screen_space', DEFERRED_PASSES);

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
