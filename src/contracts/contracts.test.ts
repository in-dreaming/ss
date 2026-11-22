import { describe, expect, it } from 'vitest';
import { stableStringify } from './canonical.js';
import { STRICT_CHANNELS, TEST_ENVIRONMENT_INDEX } from './environment-fixture.js';
import { FEATURE_MATRIX_P1 } from './feature-matrix.js';
import { DEFAULT_RENDERER_CONFIG } from './renderer-config.js';
import { sampleReplay } from './replay.js';
import { GBUFFER_BYTE_COST_PER_SAMPLE, GBUFFER_COLOR_BYTES_PER_SAMPLE, validateRegistry } from './resource-registry.js';
import {
  expandConfig,
  parseConfig,
  parseEnvironmentIndex,
  parseFeatureMatrix,
  parseManifest,
  parseProceduralScene,
  parseRegistry,
  parseReplay,
  strictScreenConfigIssues,
  validateCapabilities,
  validateEnvironment,
  validateFeatureSupport,
  type DeviceCaps,
} from './validate.js';

const caps: DeviceCaps = {
  schemaVersion: 4,
  capturedAtUTC: '2026-11-09T04:00:00.000Z',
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

const REPLAY_SPEC = {
  schemaVersion: 4,
  replayId: 't01_fixed',
  tickRateHz: 60,
  seed: 36449,
  frameCount: 600,
  historyStart: 'cold',
  notes: null,
  jitter: { algorithm: 'halton_2_3', seed: 36449 },
  exposure: { mode: 'fixed', exposureEV: 0 },
  camera: [
    { frame: 0, position: [0, 1.5, 3], target: [0, 1.2, 0], fovDegrees: 60, near: 0.1, far: 100, cut: false },
    { frame: 300, position: [0, 1.5, 3], target: [0, 1.2, 0], fovDegrees: 60, near: 0.1, far: 100, cut: true },
  ],
  lights: [
    { frame: 0, lightId: 'key', enabled: false, intensity: 0, position: [0, 2.5, 0], color: [1, 1, 1] },
    { frame: 120, lightId: 'key', enabled: true, intensity: 3, position: [0, 2.5, 0], color: [1, 1, 1] },
    { frame: 240, lightId: 'key', enabled: false, intensity: 0, position: [0, 2.5, 0], color: [1, 1, 1] },
  ],
  animations: [],
  environment: [
    { frame: 0, presetId: 'black', rotationRadians: 0, intensity: 1, exposureEV: 0, channels: STRICT_CHANNELS },
    { frame: 300, presetId: 'constant_1', rotationRadians: 0, intensity: 1, exposureEV: 0, channels: STRICT_CHANNELS },
  ],
  events: [
    { frame: 120, type: 'light_step_on', description: 'measurement frame 0' },
    { frame: 240, type: 'light_step_off', description: 'measurement frame 120' },
    { frame: 300, type: 'camera_cut', description: 'history reset' },
  ],
};

describe('frozen contracts (doc 16)', () => {
  it('rejects unknown keys at the top level and in nested objects', () => {
    expect(() => parseConfig({ ...DEFAULT_RENDERER_CONFIG, mysteryFlag: true })).toThrow(/rejected/);
    expect(() => parseConfig({
      ...DEFAULT_RENDERER_CONFIG,
      resolution: { ...DEFAULT_RENDERER_CONFIG.resolution, surprise: 1 },
    })).toThrow(/rejected/);
  });

  it('rejects out-of-range values', () => {
    expect(() => parseConfig({ ...DEFAULT_RENDERER_CONFIG, transport: { ...DEFAULT_RENDERER_CONFIG.transport, scale: 2 } })).toThrow(/rejected/);
    expect(() => parseConfig({ ...DEFAULT_RENDERER_CONFIG, benchmark: { ...DEFAULT_RENDERER_CONFIG.benchmark, captureFrames: 0 } })).toThrow(/rejected/);
  });

  it('expandConfig returns complete expanded values with no undefined leaves', () => {
    const config = expandConfig({ inputMode: 'strict_screen' });
    expect(config).toEqual(DEFAULT_RENDERER_CONFIG);
    const walk = (value: unknown, path: string): void => {
      if (value === undefined) throw new Error(`undefined leaf at ${path}`);
      if (Array.isArray(value)) return value.forEach((entry, i) => walk(entry, `${path}[${i}]`));
      if (value && typeof value === 'object') {
        for (const [key, entry] of Object.entries(value)) walk(entry, `${path}.${key}`);
      }
    };
    walk(config, 'config');
    expect(() => expandConfig({ totallyUnknown: 1 })).toThrow(/rejected/);
  });

  it('canonical JSON is key-order independent and rejects non-finite numbers', () => {
    expect(stableStringify({ b: 1, a: [2, { d: 3, c: 4 }] })).toBe('{"a":[2,{"c":4,"d":3}],"b":1}');
    expect(stableStringify(-0)).toBe('0');
    expect(() => stableStringify({ x: Number.NaN })).toThrow(/non-finite/);
  });

  it('capability checks refuse impossible configurations and never fabricate GPU time', () => {
    expect(validateCapabilities(DEFAULT_RENDERER_CONFIG, caps).filter((i) => i.severity === 'error')).toHaveLength(0);
    const noTimestamp = validateCapabilities(DEFAULT_RENDERER_CONFIG, { ...caps, timestampQuery: false });
    expect(noTimestamp.some((i) => i.code === 'GPU_TIMING_NA' && i.severity === 'na')).toBe(true);
    const weakMRT = validateCapabilities(DEFAULT_RENDERER_CONFIG, { ...caps, maxColorAttachmentBytesPerSample: 16 });
    expect(weakMRT.some((i) => i.code === 'MRT_BYTE_COST' && i.severity === 'error')).toBe(true);
    // A baseline device with exactly 24 B/sample must be accepted: depth is not
    // billed against maxColorAttachmentBytesPerSample.
    const exactMRT = validateCapabilities(DEFAULT_RENDERER_CONFIG, { ...caps, maxColorAttachmentBytesPerSample: 24 });
    expect(exactMRT.some((i) => i.code === 'MRT_BYTE_COST')).toBe(false);
    const driftedFormats = validateCapabilities(DEFAULT_RENDERER_CONFIG, { ...caps, mrt4ColorBytesPerSample: 32 });
    expect(driftedFormats.some((i) => i.code === 'MRT_FORMAT_DRIFT')).toBe(true);
    expect(GBUFFER_COLOR_BYTES_PER_SAMPLE).toBe(24);
    expect(GBUFFER_BYTE_COST_PER_SAMPLE).toBe(28);
  });

  it('strict_screen forbids extra-view indirect inputs and mislabelled expanded results', () => {
    const withDeepLayer = expandConfig({ transport: { ...DEFAULT_RENDERER_CONFIG.transport, deepLayer: true } });
    expect(validateCapabilities(withDeepLayer, caps).some((i) => i.code === 'STRICT_SCREEN_VIOLATION')).toBe(true);
    const mislabelled = expandConfig({ comparisonMode: 'expanded_inputs' });
    expect(validateCapabilities(mislabelled, caps).some((i) => i.code === 'MISLABELLED_INPUTS')).toBe(true);
  });

  it('AO depth hierarchy and conservative Hi-Z cannot alias', () => {
    const registry = parseRegistry({
      schemaVersion: 4,
      renderSize: [1920, 1080],
      signalSize: [960, 540],
      displaySize: [1920, 1080],
      resources: [
        {
          id: 'depth_hierarchy', signal: 'AOFilteredDepth', domain: 'geometry', format: 'r32float',
          size: [1920, 1080], depthSlices: null, bytes: 8294400, transient: false, pingPong: false, ownerRenderer: 'three-webgpu',
        },
        {
          id: 'depth_hierarchy', signal: 'ConservativeHiZ', domain: 'geometry', format: 'r32float',
          size: [1920, 1080], depthSlices: null, bytes: 8294400, transient: false, pingPong: false, ownerRenderer: 'three-webgpu',
        },
      ],
      passGroups: ['depth_preparation'],
      memoryEstimates: { textureBytes: 0, geometryBytes: 0, renderTargetBytes: 0, totalBytes: 0 },
      gbufferByteCostPerSample: 28,
    });
    expect(validateRegistry(registry).some((i) => i.code === 'DEPTH_HIERARCHY_ALIAS')).toBe(true);
  });

  it('feature matrix declares the chapter-2 GI/AO backends supported with GPU evidence', () => {
    const matrix = parseFeatureMatrix(FEATURE_MATRIX_P1);
    // §2.4 / §2.5 / §2.1 are no longer registered-only slots. A `supported`
    // label is only honest when the reason names the harness that proved it.
    for (const id of ['xegtao', 'radiance_cascades', 'shared_representation',
      'shared_visibility_bitmask', 'rough_specular_gi', 'multi_bounce_gi',
      'guard_band_inputs', 'second_depth_layer', 'registered_probe_miss',
      'dynamic_gi_history']) {
      const entry = matrix.features.find((f) => f.id === id);
      expect(entry?.status, id).toBe('supported');
      expect(entry?.reason, id).toMatch(/verify-gi-transport\.mjs|GPU|SIGNED|readback/i);
    }
    // M1 §1.5 is now backed by tools/p2/verify-multi-light.mjs GPU readback.
    const pcss = matrix.features.find((f) => f.id === 'pcss');
    expect(pcss?.status).toBe('supported');
    expect(pcss?.reason).toMatch(/blocker search/i);
    // §7.1 / §7.2 dynamic geometry motion contract & GPU culling/LOD
    for (const id of ['motion_contract', 'gpu_culling_lod']) {
      const entry = matrix.features.find((f) => f.id === id);
      expect(entry?.status, id).toBe('supported');
      expect(entry?.reason, id).toMatch(/verify-dynamic-geometry\.mjs|drawIndirect|Skinned/i);
    }
  });

  it('replay is fully deterministic and frames 120/240 carry the light step', () => {
    const spec = parseReplay(REPLAY_SPEC);
    const a = sampleReplay(spec, 150);
    const b = sampleReplay(spec, 150);
    expect(a).toEqual(b);
    expect(a.simulationTime).toBeCloseTo(2.5, 12);
    expect(a.lights[0]?.intensity).toBe(3);
    expect(sampleReplay(spec, 250).lights[0]?.intensity).toBe(0);
    expect(sampleReplay(spec, 120).events).toContain('light_step_on');
    expect(sampleReplay(spec, 0).historyReset).toBe(true);
    expect(sampleReplay(spec, 300).resetReason).toBe('camera_cut');
    expect(sampleReplay(spec, 299).camera.position).toEqual(sampleReplay(spec, 0).camera.position);
    expect(() => sampleReplay(spec, 600)).toThrow(RangeError);
  });

  it('replay schema rejects unsorted frames, duplicate keys and out-of-range frames', () => {
    const shuffled = structuredClone(REPLAY_SPEC);
    shuffled.lights = [shuffled.lights[2]!, shuffled.lights[0]!, shuffled.lights[1]!];
    expect(() => parseReplay(shuffled)).toThrow(/sorted by non-decreasing frame/);

    const duplicate = structuredClone(REPLAY_SPEC);
    duplicate.lights = [...duplicate.lights, { ...duplicate.lights[1]! }];
    expect(() => parseReplay(duplicate)).toThrow(/duplicate lights key/);

    const outOfRange = structuredClone(REPLAY_SPEC);
    outOfRange.events = [
      ...outOfRange.events,
      { frame: 600, type: 'history_reset', description: 'outside replay' },
    ];
    expect(() => parseReplay(outOfRange)).toThrow(/outside replay/);
  });

  it('sampleReplay stays order-independent even when the parser is bypassed', () => {
    const spec = parseReplay(REPLAY_SPEC);
    const shuffled = structuredClone(REPLAY_SPEC);
    shuffled.lights = [shuffled.lights[2]!, shuffled.lights[0]!, shuffled.lights[1]!];
    const bypassed = { ...spec, lights: shuffled.lights } as typeof spec;
    expect(sampleReplay(bypassed, 150).lights[0]?.intensity).toBe(3);
    expect(sampleReplay(bypassed, 250).lights[0]?.intensity).toBe(0);
  });

  it('feature guard refuses unsupported config switches and rejects a stale truth table', () => {
    const matrix = parseFeatureMatrix(FEATURE_MATRIX_P1);
    expect(validateFeatureSupport(DEFAULT_RENDERER_CONFIG, matrix).filter((i) => i.severity === 'error')).toHaveLength(0);

    // §2.4 / §2.5 flipped from `unsupported` to `supported`: selecting either
    // backend must now pass the feature guard AND bind to a declared matrix row.
    const xegtao = expandConfig({ lighting: { ...DEFAULT_RENDERER_CONFIG.lighting, aoBackend: 'xegtao' } });
    expect(validateFeatureSupport(xegtao, matrix).filter((i) => i.severity === 'error')).toHaveLength(0);
    const pcss = expandConfig({ lighting: { ...DEFAULT_RENDERER_CONFIG.lighting, shadowFilter: 'pcss' } });
    expect(validateFeatureSupport(pcss, matrix).some((i) => i.code === 'FEATURE_UNSUPPORTED')).toBe(false);
    const cascades = expandConfig({ transport: { ...DEFAULT_RENDERER_CONFIG.transport, backend: 'radiance_cascades' } });
    expect(validateFeatureSupport(cascades, matrix).filter((i) => i.severity === 'error')).toHaveLength(0);
    // Every chapter-2 switch is cross-checked against the truth table.
    const expanded = expandConfig({
      inputMode: 'presentation',
      comparisonMode: 'expanded_inputs',
      transport: {
        ...DEFAULT_RENDERER_CONFIG.transport,
        backend: 'radiance_cascades',
        multiBounce: true,
        deepLayer: true,
        guardBandPixels: 32,
        missPolicy: 'registered_probe',
        historyMaxFrames: 32,
      },
    });
    expect(validateFeatureSupport(expanded, matrix).filter((i) => i.severity === 'error')).toHaveLength(0);
    expect(validateCapabilities(expanded, caps).some((i) => i.code === 'STRICT_SCREEN_VIOLATION')).toBe(false);
    expect(strictScreenConfigIssues(expanded)).toEqual([]);

    const stale = { ...matrix, threeRevision: 'r186' };
    expect(validateFeatureSupport(DEFAULT_RENDERER_CONFIG, stale).some((i) => i.code === 'FEATURE_MATRIX_REVISION_MISMATCH')).toBe(true);

    // §4 volumetric fog + FSSS-B + transparentSources must pass feature validation
    const volCfg = expandConfig({
      fog: {
        ...DEFAULT_RENDERER_CONFIG.fog,
        mode: 'froxel',
        tilePixels: 8,
        depthSlices: 48,
        historyMaxFrames: 8,
        transmittance: 'rgb',
        scatterOpticalDepth: true,
      },
      fsss: {
        ...DEFAULT_RENDERER_CONFIG.fsss,
        enabled: true,
        variant: 'paper_b',
        transparentSources: true,
      },
    });
    expect(validateFeatureSupport(volCfg, matrix).filter((i) => i.severity === 'error')).toHaveLength(0);
  });

  it('scene manifest and procedural scene parsers reject unknown fields', () => {
    const base = {
      schemaVersion: 4, sceneId: 't01', status: 'planned_not_cooked', readiness: 'ready', kind: 'procedural', tier: 'light',
      featureTags: ['T01'],
      source: { url: 'local', assetVersionOrCommit: null, archiveSha256: null, archiveBytes: null, archiveFilename: null, retrievedAtUTC: null, authors: ['Enjin'] },
      license: { spdxExpression: 'CC0-1.0', licenseUrl: 'https://example.org', localNoticePath: null, modifications: 'none', citation: null },
      cooked: { uri: null, sha256: null, converterVersion: null, optionsHash: null, unitScale: 1, upAxis: 'Y', triangleCount: null, materialCount: null, textureBytes: null, geometryBytes: null, transferBytes: null },
      variants: [], profiles: [],
      replay: { uri: null, sha256: null, tickRateHz: 60, seed: 36449, historyStart: 'cold' },
      reference: { rendererVersion: null, sceneHash: null, cameraHash: null, convergenceCriterion: null },
    };
    expect(parseManifest(base).sceneId).toBe('t01');
    expect(() => parseManifest({ ...base, surprise: 1 })).toThrow(/rejected/);
    expect(() => parseProceduralScene({ schemaVersion: 4, objects: [] })).toThrow(/rejected/);
  });

  it('environment index parses and freezes the strict_screen boundary conditions', () => {
    const index = parseEnvironmentIndex(TEST_ENVIRONMENT_INDEX);
    expect(index.assets).toHaveLength(2);
    expect(index.strictScreenPolicy.giMissRadiance).toBe('zero');
    expect(() => parseEnvironmentIndex({ ...TEST_ENVIRONMENT_INDEX, surprise: 1 })).toThrow(/rejected/);
    expect(() => parseEnvironmentIndex({
      ...TEST_ENVIRONMENT_INDEX,
      strictScreenPolicy: { ...TEST_ENVIRONMENT_INDEX.strictScreenPolicy, allowEnvironmentFallback: true },
    })).toThrow(/rejected/);
  });

  it('strict_screen refuses GI miss fallback, IBL mixing and fallback switches (doc 9.4)', () => {
    const index = parseEnvironmentIndex(TEST_ENVIRONMENT_INDEX);
    const strict = index.bindings[0]!;
    expect(validateEnvironment(DEFAULT_RENDERER_CONFIG, index, strict).filter((i) => i.severity === 'error')).toHaveLength(0);

    const withFallback = { ...strict, channels: { ...STRICT_CHANNELS, giMissFallback: true } };
    expect(validateEnvironment(DEFAULT_RENDERER_CONFIG, index, withFallback)
      .some((i) => i.code === 'STRICT_SCREEN_ENV_FALLBACK')).toBe(true);

    const withIbl = { ...strict, channels: { ...STRICT_CHANNELS, diffuseIrradiance: true } };
    expect(validateEnvironment(DEFAULT_RENDERER_CONFIG, index, withIbl)
      .some((i) => i.code === 'STRICT_SCREEN_IBL_MIXED')).toBe(true);

    const badMiss = expandConfig({ transport: { ...DEFAULT_RENDERER_CONFIG.transport, missPolicy: 'environment_fallback' } });
    expect(validateEnvironment(badMiss, index, strict).some((i) => i.code === 'STRICT_SCREEN_MISS_POLICY')).toBe(true);

    const badReflection = expandConfig({ reflection: { ...DEFAULT_RENDERER_CONFIG.reflection, fallback: 'environment' } });
    expect(validateEnvironment(badReflection, index, strict).some((i) => i.code === 'STRICT_SCREEN_REFLECTION_FALLBACK')).toBe(true);

    const badPlanar = expandConfig({ reflection: { ...DEFAULT_RENDERER_CONFIG.reflection, planarReflection: true } });
    expect(validateEnvironment(badPlanar, index, strict).some((i) => i.code === 'STRICT_SCREEN_PLANAR_REFLECTION')).toBe(true);
  });

  it('presentation IBL is allowed only with a presentation binding and a matching config', () => {
    const index = parseEnvironmentIndex(TEST_ENVIRONMENT_INDEX);
    const presentation = index.bindings[1]!;
    const config = expandConfig({
      inputMode: 'presentation',
      lighting: { ...DEFAULT_RENDERER_CONFIG.lighting, environmentDiffuse: true, environmentSpecular: true },
      reflection: { ...DEFAULT_RENDERER_CONFIG.reflection, fallback: 'environment' },
    });
    expect(validateEnvironment(config, index, presentation).filter((i) => i.severity === 'error')).toHaveLength(0);
    expect(validateEnvironment(DEFAULT_RENDERER_CONFIG, index, presentation)
      .some((i) => i.code === 'ENV_BINDING_MODE_MISMATCH')).toBe(true);
  });

  it('replay environment state is frame-driven, ordered and resets history on switch', () => {
    const spec = parseReplay(REPLAY_SPEC);
    expect(sampleReplay(spec, 0).environment?.presetId).toBe('black');
    expect(sampleReplay(spec, 299).environment?.presetId).toBe('black');
    expect(sampleReplay(spec, 300).environment?.presetId).toBe('constant_1');
    expect(sampleReplay(spec, 300).environmentRevision).toBe(2);

    const withSwitch = structuredClone(REPLAY_SPEC);
    withSwitch.events = [...withSwitch.events, { frame: 300, type: 'environment_switch', description: 'switch preset' }];
    const switched = parseReplay(withSwitch);
    expect(sampleReplay(switched, 300).events).toContain('environment_switch');
    expect(sampleReplay(switched, 300).historyReset).toBe(true);

    const shuffled = structuredClone(REPLAY_SPEC);
    shuffled.environment = [shuffled.environment[1]!, shuffled.environment[0]!];
    expect(() => parseReplay(shuffled)).toThrow(/environment must be sorted/);

    const duplicate = structuredClone(REPLAY_SPEC);
    duplicate.environment = [...duplicate.environment, { ...duplicate.environment[0]! }];
    expect(() => parseReplay(duplicate)).toThrow(/duplicate environment key/);
  });
});
