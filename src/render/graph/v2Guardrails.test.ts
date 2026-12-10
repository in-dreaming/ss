import { describe, expect, it } from 'vitest';
import {
  DEFAULT_RENDERER_CONFIG,
  FEATURE_MATRIX_P1,
  applyScientificNeutralPost,
  findForbiddenArchitectureViolations,
  isScientificNeutralPost,
  parseConfig,
  strictScreenConfigIssues,
  validateCapabilities,
  validateFeatureMatrixV2Guardrails,
  type DeviceCaps,
  type FeatureMatrix,
  type RendererConfig,
} from '../../contracts/index.js';
import { ARM_PROFILES } from '../../benchmark/runner.js';
import { DEFERRED_LOCAL_SIGNALS, DEFERRED_SIGNAL_FALLBACKS } from '../pipelines/deferredScreenSpace.js';
import { DEFERRED_PASSES } from '../pipelines/passSpecs.js';
import { POST_HDR_SIGNAL, POST_IMPORTANCE_SIGNAL } from '../features/postProcessFeature.js';
import { RenderGraph, validateCompiledPlan } from './RenderGraph.js';
import type { RenderPassSpec } from './types.js';

function makeDeferredGraph(): RenderGraph {
  return new RenderGraph('deferred_screen_space', DEFERRED_PASSES, {
    localSignals: [...DEFERRED_LOCAL_SIGNALS],
    signalFallbacks: DEFERRED_SIGNAL_FALLBACKS,
  });
}

describe('v2.0 Architecture Redlines & Guardrails (todo_features2.md §0)', () => {
  describe('§0.2.1 Unified RenderGraph & semantic signal discipline', () => {
    it('bans global and local SceneColor signals at graph construction and pass registration', () => {
      expect(() => new RenderGraph('bad_local', [], { localSignals: ['post:SceneColor'] }))
        .toThrow(/FORBIDDEN_GLOBAL_SCENE_COLOR/);
      expect(() => new RenderGraph('bad_local_ci', [], { localSignals: ['fwd:scenecolor'] }))
        .toThrow(/FORBIDDEN_GLOBAL_SCENE_COLOR/);

      const g = new RenderGraph('bad_pass');
      expect(() => g.register({
        ...DEFERRED_PASSES[0]!,
        id: 'BAD_SCENE_COLOR',
        stage: 'post',
        reads: ['SceneColor' as never],
        writes: ['FinalHDR'],
      })).toThrow(/FORBIDDEN_GLOBAL_SCENE_COLOR/);
    });

    it('rejects conditional passes that write consumed signals without explicit signalFallbacks', () => {
      const g = new RenderGraph(
        'missing_fallback',
        [
          {
            id: 'P_Cond',
            label: 'Conditional Producer',
            stage: 'post',
            milestone: 'M3',
            reads: ['FinalHDR'],
            writes: ['post:MissingFallback'],
            extent: 'render',
            usage: 'color',
            timingGroup: 'post',
            qualityProfile: 'both',
            colorDomain: 'scene_linear',
            condition: { kind: 'flag', path: 'post.bloom', equals: true },
          },
          {
            id: 'P_Present',
            label: 'Present',
            stage: 'present',
            milestone: 'M1',
            reads: ['FinalHDR'],
            optionalReads: ['post:MissingFallback'],
            writes: [],
            extent: 'display',
            usage: 'color',
            timingGroup: 'present',
            qualityProfile: 'both',
            colorDomain: 'output_transform',
            isOutputTransform: true,
          },
        ],
        { localSignals: ['post:MissingFallback'] },
      );

      const issues = g.validate();
      expect(issues.some((i) => i.code === 'UNDECLARED_CONDITIONAL_FALLBACK' && i.passId === 'P_Cond')).toBe(true);
    });

    it('deferred_screen_space passes static validation and compiled-plan validation cleanly across modes', () => {
      const g = makeDeferredGraph();
      expect(g.validate()).toEqual([]);

      const configs: RendererConfig[] = [
        DEFAULT_RENDERER_CONFIG,
        {
          ...DEFAULT_RENDERER_CONFIG,
          post: {
            ...DEFAULT_RENDERER_CONFIG.post,
            autoExposure: true,
            bloom: true,
            depthOfField: true,
            motionBlur: true,
          },
        },
        {
          ...DEFAULT_RENDERER_CONFIG,
          inputMode: 'presentation',
          comparisonMode: 'expanded_inputs',
          transport: {
            ...DEFAULT_RENDERER_CONFIG.transport,
            deepLayer: true,
            guardBandPixels: 16,
          },
        },
      ];

      for (const cfg of configs) {
        const compiled = g.compile(cfg, { matrix: FEATURE_MATRIX_P1 });
        expect(validateCompiledPlan(compiled)).toEqual([]);
        expect(compiled.outputTransformPassIds).toEqual(['P17_Present']);
      }
    });
  });

  describe('§0.2.2 Three-domain post separation, T14 isolation, and scientific neutral mode', () => {
    it('supports valid Domain A -> Domain B -> Domain C ordering and rejects misordered or duplicate output transforms', () => {
      const displayPostPass: RenderPassSpec = {
        id: 'P17b_DisplayGrainVignette',
        label: 'Display-referred film grain + vignette (Domain C)',
        stage: 'display_post',
        milestone: 'M3',
        reads: ['post:ToneMappedLDR'],
        writes: [],
        extent: 'display',
        usage: 'color',
        timingGroup: 'post',
        qualityProfile: 'both',
        colorDomain: 'display_referred',
      };

      const validThreeDomain = new RenderGraph(
        'three_domain_valid',
        [
          {
            id: 'P15_Src',
            label: 'FinalHDR producer',
            stage: 'temporal',
            milestone: 'M1',
            reads: [],
            writes: ['FinalHDR'],
            extent: 'display',
            usage: 'color',
            timingGroup: 'temporal',
            qualityProfile: 'both',
          },
          {
            id: 'P16_DomainA',
            label: 'Domain A Bloom',
            stage: 'post',
            milestone: 'M3',
            reads: ['FinalHDR'],
            writes: ['post:LinearA'],
            extent: 'display',
            usage: 'color',
            timingGroup: 'post',
            qualityProfile: 'both',
            colorDomain: 'scene_linear',
          },
          {
            id: 'P17_DomainB',
            label: 'Domain B Single ACES',
            stage: 'present',
            milestone: 'M1',
            reads: ['post:LinearA'],
            writes: ['post:ToneMappedLDR'],
            extent: 'display',
            usage: 'color',
            timingGroup: 'present',
            qualityProfile: 'both',
            colorDomain: 'output_transform',
            isOutputTransform: true,
          },
          displayPostPass,
        ],
        { localSignals: ['post:LinearA', 'post:ToneMappedLDR'] },
      );

      expect(validThreeDomain.validate()).toEqual([]);
      const compiled = validThreeDomain.compile(DEFAULT_RENDERER_CONFIG);
      expect(validateCompiledPlan(compiled)).toEqual([]);
      const order = new Map(compiled.passes.map((p) => [p.id, p.order]));
      expect(order.get('P16_DomainA')!).toBeLessThan(order.get('P17_DomainB')!);
      expect(order.get('P17_DomainB')!).toBeLessThan(order.get('P17b_DisplayGrainVignette')!);

      // Duplicate Domain B Output Transform must be rejected
      const doubleTonemap = new RenderGraph(
        'double_tonemap',
        [
          ...validThreeDomain.specsSnapshot,
          {
            id: 'P17_SecondACES',
            label: 'Illegal second ACES',
            stage: 'present',
            milestone: 'M1',
            reads: ['FinalHDR'],
            writes: [],
            extent: 'display',
            usage: 'color',
            timingGroup: 'present',
            qualityProfile: 'both',
            colorDomain: 'output_transform',
            isOutputTransform: true,
          },
        ],
        { localSignals: ['post:LinearA', 'post:ToneMappedLDR'] },
      );
      expect(doubleTonemap.validate().some((i) => i.code === 'OUTPUT_TRANSFORM_COUNT_VIOLATION')).toBe(true);
      expect(validateCompiledPlan(doubleTonemap.compile(DEFAULT_RENDERER_CONFIG))
        .some((i) => i.code === 'OUTPUT_TRANSFORM_COUNT_VIOLATION')).toBe(true);

      // Missing Domain B Output Transform in a graph with a present pass must be rejected
      const missingTonemap = new RenderGraph('missing_tonemap', [
        {
          id: 'P15_Src',
          label: 'FinalHDR producer',
          stage: 'temporal',
          milestone: 'M1',
          reads: [],
          writes: ['FinalHDR'],
          extent: 'display',
          usage: 'color',
          timingGroup: 'temporal',
          qualityProfile: 'both',
        },
        {
          id: 'P17_UnmarkedPresent',
          label: 'Present without output transform',
          stage: 'present',
          milestone: 'M1',
          reads: ['FinalHDR'],
          writes: [],
          extent: 'display',
          usage: 'color',
          timingGroup: 'present',
          qualityProfile: 'both',
        },
      ]);
      expect(missingTonemap.validate().some((i) => i.code === 'OUTPUT_TRANSFORM_COUNT_VIOLATION')).toBe(true);

      // Domain A reading Domain C signal (even via historyReads) violates domain order
      const invertedDomain = new RenderGraph(
        'inverted_domain',
        [
          {
            id: 'P15_Src',
            label: 'FinalHDR producer',
            stage: 'temporal',
            milestone: 'M1',
            reads: [],
            writes: ['FinalHDR'],
            extent: 'display',
            usage: 'color',
            timingGroup: 'temporal',
            qualityProfile: 'both',
          },
          {
            id: 'P16_BadDomainA',
            label: 'Domain A reading Domain C',
            stage: 'post',
            milestone: 'M3',
            reads: ['FinalHDR'],
            historyReads: ['post:DisplayOut'],
            usesHistory: true,
            writes: ['post:LinearA'],
            extent: 'display',
            usage: 'color',
            timingGroup: 'post',
            qualityProfile: 'both',
            colorDomain: 'scene_linear',
          },
          {
            id: 'P17_DomainB',
            label: 'Domain B',
            stage: 'present',
            milestone: 'M1',
            reads: ['post:LinearA'],
            writes: ['post:ToneMappedLDR'],
            extent: 'display',
            usage: 'color',
            timingGroup: 'present',
            qualityProfile: 'both',
            colorDomain: 'output_transform',
            isOutputTransform: true,
          },
          {
            id: 'P17b_DomainC',
            label: 'Domain C',
            stage: 'display_post',
            milestone: 'M3',
            reads: ['post:ToneMappedLDR'],
            writes: ['post:DisplayOut'],
            extent: 'display',
            usage: 'color',
            timingGroup: 'post',
            qualityProfile: 'both',
            colorDomain: 'display_referred',
          },
        ],
        { localSignals: ['post:LinearA', 'post:ToneMappedLDR', 'post:DisplayOut'] },
      );
      expect(invertedDomain.validate().some((i) => i.code === 'DOMAIN_ORDER_VIOLATION' && i.passId === 'P16_BadDomainA')).toBe(true);
    });

    it('enforces T14 isolation: rejects post radiance feedback into SourceRadiance while allowing whitelisted non-radiance metadata', () => {
      const poisonedPasses = DEFERRED_PASSES.map((pass) => (
        pass.id === 'P05a_DirectDiffuse'
          ? { ...pass, historyReads: [...(pass.historyReads ?? []), POST_HDR_SIGNAL], usesHistory: true }
          : pass
      ));
      const poisoned = new RenderGraph('t14_violation', poisonedPasses, {
        localSignals: [...DEFERRED_LOCAL_SIGNALS],
        signalFallbacks: DEFERRED_SIGNAL_FALLBACKS,
      });
      const issues = poisoned.validate();
      expect(issues.some((i) => i.code === 'T14_POST_FEEDBACK_VIOLATION' && i.passId === 'P05a_DirectDiffuse')).toBe(true);

      // Whitelisted non-radiance scheduling metadata (`post:ImportanceFeedback`) via historyReads is permitted
      const allowedFeedbackPasses = DEFERRED_PASSES.map((pass) => (
        pass.id === 'P07a_Transport'
          ? { ...pass, historyReads: [...(pass.historyReads ?? []), POST_IMPORTANCE_SIGNAL], usesHistory: true }
          : pass
      ));
      const allowed = new RenderGraph('t14_whitelisted', allowedFeedbackPasses, {
        localSignals: [...DEFERRED_LOCAL_SIGNALS],
        signalFallbacks: DEFERRED_SIGNAL_FALLBACKS,
      });
      expect(allowed.validate().filter((i) => i.code === 'T14_POST_FEEDBACK_VIOLATION')).toEqual([]);
    });

    it('applyScientificNeutralPost disables all artistic post, prunes P16a-d to zero cost, and governs all benchmark arms', () => {
      const stylized: RendererConfig = {
        ...DEFAULT_RENDERER_CONFIG,
        post: {
          ...DEFAULT_RENDERER_CONFIG.post,
          taa: true,
          autoExposure: true,
          bloom: true,
          depthOfField: true,
          motionBlur: true,
          outputTransformCount: 1,
        },
      };
      expect(isScientificNeutralPost(stylized)).toBe(false);

      const neutral = applyScientificNeutralPost(stylized);
      expect(isScientificNeutralPost(neutral)).toBe(true);
      expect(parseConfig(neutral)).toEqual(neutral);
      expect(neutral.post.taa).toBe(true);

      const compiled = makeDeferredGraph().compile(neutral, { matrix: FEATURE_MATRIX_P1 });
      const activeIds = new Set(compiled.passes.map((p) => p.id));
      expect(activeIds.has('P16a_AutoExposure')).toBe(false);
      expect(activeIds.has('P16b_MotionBlur')).toBe(false);
      expect(activeIds.has('P16c_DepthOfField')).toBe(false);
      expect(activeIds.has('P16d_PostCompose')).toBe(false);
      expect(compiled.outputTransformPassIds).toEqual(['P17_Present']);

      // Every ABBA benchmark arm enforces scientific neutral post even if started from stylized config
      for (const arm of ['A', 'B', 'C', 'D'] as const) {
        const armCfg = ARM_PROFILES[arm].applyToConfig(stylized);
        expect(isScientificNeutralPost(armCfg), `Arm ${arm} must be scientific neutral`).toBe(true);
      }
    });
  });

  describe('§0.2.3 & §0.2.4 Input-mode honesty and negative-list architecture exclusion', () => {
    it('strict_screen rejects expanded inputs and presentation fallbacks', () => {
      const caps: DeviceCaps = {
        schemaVersion: 4,
        capturedAtUTC: '2026-11-23T00:00:00.000Z',
        browser: 'Chrome',
        userAgent: 'test',
        OS: 'Windows',
        webgpuAvailable: true,
        adapterInfo: { vendor: 'nvidia', architecture: '', device: '', description: '' },
        features: [],
        limits: {},
        maxColorAttachments: 8,
        maxColorAttachmentBytesPerSample: 32,
        maxStorageTexturesPerShaderStage: 8,
        timestampQuery: true,
        timestampQueryValid: true,
        shaderF16: true,
        float32Filterable: true,
        mrt4PipelineCreated: true,
        mrt4ColorBytesPerSample: 24,
        mrt4ReadbackOk: true,
        computeStorageTextureOk: true,
        computeReadbackOk: true,
        mipStorageViewOk: true,
        preferredCanvasFormat: 'bgra8unorm',
        launchFlags: [],
        launchFlagsScope: 'probe_only',
        benchmarkLaunchFlags: ['--enable-unsafe-webgpu', '--no-sandbox'],
        benchmarkLaunchFlagsVerified: true,
        launchAttempts: [],
        errors: [],
      };
      const badExpanded: RendererConfig = {
        ...DEFAULT_RENDERER_CONFIG,
        inputMode: 'strict_screen',
        comparisonMode: 'expanded_inputs',
        transport: {
          ...DEFAULT_RENDERER_CONFIG.transport,
          deepLayer: true,
          guardBandPixels: 16,
          missPolicy: 'environment_fallback',
        },
        reflection: {
          ...DEFAULT_RENDERER_CONFIG.reflection,
          fallback: 'environment',
          planarReflection: true,
        },
      };
      const capIssues = validateCapabilities(badExpanded, caps);
      expect(capIssues.some((i) => i.code === 'STRICT_SCREEN_VIOLATION')).toBe(true);
      expect(capIssues.some((i) => i.code === 'MISLABELLED_INPUTS')).toBe(true);
      const strictIssues = strictScreenConfigIssues(badExpanded);
      expect(strictIssues.some((i) => i.code === 'STRICT_SCREEN_MISS_POLICY')).toBe(true);
      expect(strictIssues.some((i) => i.code === 'STRICT_SCREEN_REFLECTION_FALLBACK')).toBe(true);
      expect(strictIssues.some((i) => i.code === 'STRICT_SCREEN_PLANAR_REFLECTION')).toBe(true);
    });

    it('rejects banned v2.0 architectures (WOIT/MBOIT, static SDF AO/GI, neural full-screen denoisers)', () => {
      expect(validateFeatureMatrixV2Guardrails(FEATURE_MATRIX_P1)).toEqual([]);

      const bannedSamples = [
        'woit',
        'mboit_transparency',
        'wboit',
        'dp_nns',
        'static_sdf_ao',
        'dfao',
        'neural_hair_gaa',
        'unet_denoiser',
        'transformer_denoiser',
      ];
      const violations = findForbiddenArchitectureViolations(bannedSamples);
      expect(violations.length).toBe(bannedSamples.length);
      expect(new Set(violations.map((v) => v.category))).toEqual(
        new Set(['oit', 'sdf_ao_gi', 'neural_fullscreen']),
      );

      const poisonedMatrix: FeatureMatrix = {
        ...FEATURE_MATRIX_P1,
        features: [
          ...FEATURE_MATRIX_P1.features,
          {
            id: 'mboit_transparency',
            milestone: 'M4',
            status: 'supported',
            reason: 'should be blocked',
          },
        ],
      };
      expect(validateFeatureMatrixV2Guardrails(poisonedMatrix)).toHaveLength(1);

      const bannedGraph = new RenderGraph('woit_experimental', [
        {
          id: 'P14_WOIT_Accum',
          label: 'Forbidden WOIT',
          stage: 'transparency',
          milestone: 'M4',
          reads: [],
          writes: ['FinalHDR'],
          extent: 'render',
          usage: 'color',
          timingGroup: 'transparency',
          qualityProfile: 'both',
        },
      ]);
      expect(bannedGraph.validate().some((i) => i.code === 'FORBIDDEN_ARCHITECTURE')).toBe(true);
    });
  });
});
