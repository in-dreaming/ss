import { describe, expect, it } from 'vitest';
import { InputSource } from '../core/InputSource.js';
import {
  ndcToUvVelocity,
  uvToNdcVelocity,
} from '../render/features/threeIndependentFeature.js';
import {
  acesGammaScalar,
  computeLinearSmape,
  computeSsim,
  computeStepConvergence,
  evaluateMilestoneGates,
  tonemapLinearRgbaToRgb,
} from './metrics.js';
import {
  ARM_PROFILES,
  buildBenchmarkSchedule,
  summarizeBenchmarkSuite,
} from './runner.js';
import { buildResultRecord } from './export.js';
import { DEFAULT_RENDERER_CONFIG } from '../contracts/index.js';

describe('Chapter 9.1 — Independent Baseline & NDC Velocity Adapter', () => {
  it('converts UV velocity <-> Three.js TRAANode NDC velocity cleanly', () => {
    const uv: readonly [number, number] = [0.025, -0.015];
    const ndc = uvToNdcVelocity(uv);
    expect(ndc[0]).toBeCloseTo(0.05, 8);
    expect(ndc[1]).toBeCloseTo(0.03, 8);
    const back = ndcToUvVelocity(ndc);
    expect(back[0]).toBeCloseTo(uv[0], 8);
    expect(back[1]).toBeCloseTo(uv[1], 8);
  });

  it('maps Arm A to three_independent_baseline and Arm C to deferred_screen_space', () => {
    expect(ARM_PROFILES.A.pipelineId).toBe('three_independent_baseline');
    expect(ARM_PROFILES.A.comparisonMode).toBe('independent');
    expect(ARM_PROFILES.B.comparisonMode).toBe('shared_infrastructure');
    expect(ARM_PROFILES.C.pipelineId).toBe('deferred_screen_space');
    expect(ARM_PROFILES.C.comparisonMode).toBe('shared_representation');
    expect(ARM_PROFILES.D.comparisonMode).toBe('expanded_inputs');
    const cfgD = ARM_PROFILES.D.applyToConfig(DEFAULT_RENDERER_CONFIG);
    expect(cfgD.transport.deepLayer).toBe(true);
    expect(cfgD.transport.guardBandPixels).toBe(16);
  });
});

describe('Chapter 9.2 — Deterministic Capture & Benchmark Scheduling', () => {
  it('freezes jitterUV and frameId seed when deterministicCapture is enabled', () => {
    const input = new InputSource([960, 540]);
    const normalA = input.sample(5);
    const normalB = input.sample(6);
    expect(normalA.history.jitterUV[0]).not.toBe(normalB.history.jitterUV[0]);
    expect(normalA.history.frameId).toBe(5);
    expect(normalB.history.frameId).toBe(6);

    input.setDeterministicCapture(true, 17);
    expect(input.isDeterministicCapture).toBe(true);
    expect(input.deterministicSeedFrame).toBe(17);

    const det1 = input.sample(100);
    const det2 = input.sample(101);
    const det3 = input.sample(250);
    expect(det1.history.jitterUV).toEqual([0, 0]);
    expect(det2.history.jitterUV).toEqual([0, 0]);
    expect(det3.history.jitterUV).toEqual([0, 0]);
    expect(det1.history.frameId).toBe(17);
    expect(det2.history.frameId).toBe(17);
    expect(det3.history.frameId).toBe(17);

    input.setDeterministicCapture(false);
    expect(input.isDeterministicCapture).toBe(false);
    const resumed = input.sample(251);
    expect(resumed.history.frameId).toBe(251);
  });

  it('builds balanced ABBA and reproducible fixed_seed_random schedules', () => {
    const abba1 = buildBenchmarkSchedule(['A', 'C'], 1, 'ABBA', 36449);
    expect(abba1.map((s) => s.arm)).toEqual(['A', 'C', 'C', 'A']);

    const abba2 = buildBenchmarkSchedule(['A', 'C'], 2, 'ABBA', 36449);
    expect(abba2.map((s) => s.arm)).toEqual(['A', 'C', 'C', 'A', 'A', 'C', 'C', 'A']);

    const abba3 = buildBenchmarkSchedule(['A', 'B', 'C'], 3, 'ABBA', 36449);
    expect(abba3.length).toBe(18);
    expect(abba3.slice(0, 6).map((s) => s.arm)).toEqual(['A', 'B', 'C', 'C', 'B', 'A']);
    expect(abba3.slice(12, 18).map((s) => s.arm)).toEqual(['A', 'B', 'C', 'C', 'B', 'A']);

    const rand1 = buildBenchmarkSchedule(['A', 'B', 'C', 'D'], 3, 'fixed_seed_random', 36449);
    const rand2 = buildBenchmarkSchedule(['A', 'B', 'C', 'D'], 3, 'fixed_seed_random', 36449);
    expect(rand1).toEqual(rand2);
    expect(rand1.length).toBe(12);
    for (let r = 0; r < 3; r += 1) {
      const slice = rand1.slice(r * 4, r * 4 + 4).map((s) => s.arm).sort();
      expect(slice).toEqual(['A', 'B', 'C', 'D']);
    }
  });

  it('aggregates multi-arm suite percentiles and Arm C vs Arm A delta', async () => {
    const makeRec = async (arm: 'A' | 'C', cpu: number, gpu: number) =>
      buildResultRecord({
        runId: `test-${arm}`,
        config: DEFAULT_RENDERER_CONFIG,
        sceneJson: {},
        replayJson: {},
        frames: [
          { frameIndex: 0, cpuFrameMs: cpu, gpuTotalMs: gpu, passes: [] },
          { frameIndex: 1, cpuFrameMs: cpu, gpuTotalMs: gpu, passes: [] },
        ],
        presentationIntervalsMs: [16.6, 16.7],
        browser: 'test',
        os: 'test',
        gpu: 'test-gpu',
        actualBackend: 'three-webgpu',
        enabledFeatures: [],
        limits: {},
        sizes: { internal: [960, 540], signal: [240, 135], display: [960, 540] },
        memoryEstimates: { textureBytes: 0, geometryBytes: 0, renderTargetBytes: 0, totalBytes: 0 },
      });

    const schedule = buildBenchmarkSchedule(['A', 'C'], 1, 'ABBA', 36449);
    const runs = await Promise.all(schedule.map(async (step) => ({
      stepIndex: step.stepIndex,
      repeatIndex: step.repeatIndex,
      arm: step.arm,
      record: await makeRec(step.arm as 'A' | 'C', step.arm === 'A' ? 10 : 7, step.arm === 'A' ? 8 : 5),
      rawCpuMs: step.arm === 'A' ? [10, 10] : [7, 7],
      rawGpuMs: step.arm === 'A' ? [8, 8] : [5, 5],
      rawPresentationMs: [16.6, 16.7],
    })));
    const suite = summarizeBenchmarkSuite({
      suiteId: 'suite-test',
      ordering: 'ABBA',
      seed: 36449,
      repeats: 1,
      historyStart: 'cold',
      warmupFrames: 4,
      historyPreRollFrames: 4,
      measureStartFrame: 8,
      captureFrames: 2,
      schedule,
      runs,
    });

    expect(suite.arms.length).toBe(2);
    expect(suite.armCvsArmA.gpuP95DeltaPct).toBeCloseTo(-37.5, 2);
    expect(suite.armCvsArmA.cpuP95DeltaPct).toBeCloseTo(-30.0, 2);
  });
});

describe('Chapter 9.3 — Offline Reference Metrics & Quality Gates', () => {
  it('computes ACES tonemap, dark-region-safe linear SMAPE, and SSIM accurately', () => {
    expect(acesGammaScalar(0)).toBe(0);
    expect(acesGammaScalar(1)).toBeGreaterThan(0.5);
    expect(acesGammaScalar(100)).toBeLessThanOrEqual(1);

    const w = 16;
    const h = 16;
    const ref = new Float32Array(w * h * 4);
    const cand = new Float32Array(w * h * 4);
    for (let y = 0; y < h; y += 1) {
      for (let x = 0; x < w; x += 1) {
        const i = (y * w + x) * 4;
        const v = (x + y) / (w + h);
        ref[i] = v * 0.8;
        ref[i + 1] = v * 0.6;
        ref[i + 2] = v * 0.4;
        ref[i + 3] = 1;
        cand[i] = ref[i]! * 1.05;
        cand[i + 1] = ref[i + 1]! * 0.96;
        cand[i + 2] = ref[i + 2]! * 1.02;
        cand[i + 3] = 1;
      }
    }

    const identicalSmape = computeLinearSmape(ref, ref, { darkRegionEpsilon: 0.01 });
    expect(identicalSmape.smape).toBe(0);

    const deltaSmape = computeLinearSmape(cand, ref, { darkRegionEpsilon: 0.01 });
    expect(deltaSmape.smape).toBeGreaterThan(0.01);
    expect(deltaSmape.smape).toBeLessThan(0.1);

    const refSrgb = tonemapLinearRgbaToRgb(ref, w, h);
    const candSrgb = tonemapLinearRgbaToRgb(cand, w, h);
    expect(computeSsim(refSrgb, refSrgb, w, h).ssim).toBeCloseTo(1, 6);
    expect(computeSsim(candSrgb, refSrgb, w, h).ssim).toBeGreaterThan(0.98);
  });

  it('detects 90% and 95% dynamic step convergence frames', () => {
    // Baseline 0.2 -> Target 1.0 (delta = 0.8):
    // 90% settled => >= 0.92 (index 4 -> frame 5)
    // 95% settled => >= 0.96 (index 6 -> frame 7)
    const series = [0.45, 0.65, 0.78, 0.87, 0.925, 0.955, 0.965, 0.98, 1.0];
    const conv = computeStepConvergence(series, 0.2, 1.0);
    expect(conv.t90Frames).toBe(5);
    expect(conv.t95Frames).toBe(7);
    expect(conv.monotonic).toBe(true);
  });

  it('gates goSignal=true strictly when all M0-M5 quality gates pass', () => {
    const passing = evaluateMilestoneGates([
      { id: 'T00_webgpu', milestone: 'M0', passed: true, note: '0 errors' },
      { id: 'T01_color_bounce_box', milestone: 'M1', passed: true, smape: 0.14, ssim: 0.89, note: 'pass' },
      { id: 'T03_dynamic_step', milestone: 'M2', passed: true, t90Frames: 6, t95Frames: 9, note: 'pass' },
      { id: 'T04_fog_volume', milestone: 'M3', passed: true, smape: 0.12, ssim: 0.91, note: 'pass' },
      { id: 'T05_lighting_lab', milestone: 'M4', passed: true, smape: 0.11, ssim: 0.92, note: 'pass' },
      { id: 'T11_dynamic_geometry_lab', milestone: 'M5', passed: true, smape: 0.13, ssim: 0.9, note: 'pass' },
    ]);
    expect(passing.goSignal).toBe(true);
    expect(passing.gates.M0.status).toBe('passed');
    expect(passing.gates.M1.status).toBe('passed');
    expect(passing.gates.M2.status).toBe('passed');
    expect(passing.gates.M3.status).toBe('passed');
    expect(passing.gates.M4.status).toBe('passed');
    expect(passing.gates.M5.status).toBe('passed');

    const failing = evaluateMilestoneGates([
      { id: 'T00_webgpu', milestone: 'M0', passed: true, note: '0 errors' },
      { id: 'T01_color_bounce_box', milestone: 'M1', passed: false, smape: 0.52, ssim: 0.61, note: 'fail' },
      { id: 'T03_dynamic_step', milestone: 'M2', passed: true, t90Frames: 6, t95Frames: 9, note: 'pass' },
      { id: 'T04_fog_volume', milestone: 'M3', passed: true, smape: 0.12, ssim: 0.91, note: 'pass' },
      { id: 'T05_lighting_lab', milestone: 'M4', passed: true, smape: 0.11, ssim: 0.92, note: 'pass' },
      { id: 'T11_dynamic_geometry_lab', milestone: 'M5', passed: true, smape: 0.13, ssim: 0.9, note: 'pass' },
    ]);
    expect(failing.goSignal).toBe(false);
    expect(failing.gates.M1.status).toBe('failed');
  });
});
