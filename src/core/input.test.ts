import { describe, expect, it } from 'vitest';
import { sampleReplay, type Replay } from '../contracts/index.js';
import { InputSource } from './InputSource.js';
import { percentiles } from '../benchmark/export.js';

const REPLAY: Replay = {
  schemaVersion: 4,
  replayId: 'p2_test',
  tickRateHz: 60,
  seed: 36449,
  frameCount: 600,
  historyStart: 'cold',
  notes: null,
  jitter: { algorithm: 'halton_2_3', seed: 36449 },
  exposure: { mode: 'fixed', exposureEV: 0 },
  camera: [
    { frame: 0, position: [0, 1.6, 4], target: [0, 1.2, 0], fovDegrees: 60, near: 0.05, far: 1000, cut: false },
    { frame: 300, position: [2, 1.6, 3], target: [0, 1.2, 0], fovDegrees: 55, near: 0.05, far: 1000, cut: true },
  ],
  lights: [
    { frame: 120, lightId: 'emissive_panel_moving', enabled: true, intensity: 3, position: [0, 2, 0], color: [1, 1, 1] },
    { frame: 240, lightId: 'emissive_panel_moving', enabled: false, intensity: 0, position: [0, 2, 0], color: [1, 1, 1] },
  ],
  animations: [],
  environment: [],
  events: [
    { frame: 300, type: 'camera_cut', description: 'test cut' },
    { frame: 400, type: 'history_reset', description: 'test reset' },
  ],
};

describe('InputSource (P2)', () => {
  it('replay mode is deterministic and driven only by frameIndex', () => {
    const a = new InputSource([960, 540]);
    a.useReplay(REPLAY);
    const b = new InputSource([960, 540]);
    b.useReplay(REPLAY);
    expect(a.sample(137)).toEqual(b.sample(137));
    expect(a.sample(137).history.jitterUV).toEqual(sampleReplay(REPLAY, 137).jitterUV);
    expect(a.sample(137).replayFrame?.simulationTime).toBe(137 / 60);
  });

  it('frame 0 resets history; camera cuts and explicit resets invalidate it', () => {
    const input = new InputSource([960, 540]);
    input.useReplay(REPLAY);
    expect(input.sample(0).history.resetReason).toBe('first_frame');
    expect(input.sample(1).history.resetReason).toBeNull();
    expect(input.sample(300).history.resetReason).toBe('camera_cut');
    expect(input.sample(400).history.resetReason).toBe('history_reset');
    expect(input.sample(300).history.cameraRevision).toBe(300);
  });

  it('light step at 120/240 changes lightingRevision', () => {
    const input = new InputSource([960, 540]);
    input.useReplay(REPLAY);
    expect(input.sample(119).history.lightingRevision).toBe(0);
    expect(input.sample(120).history.lightingRevision).toBe(1);
    expect(input.sample(240).history.lightingRevision).toBe(0);
  });

  it('live mode uses the external camera and never reads wall-clock time', () => {
    const input = new InputSource([1280, 720]);
    input.setLiveCamera({
      position: [1, 2, 3], target: [0, 0, 0], fovDegrees: 45, near: 0.1, far: 500,
    });
    const first = input.sample(0);
    expect(first.camera.position).toEqual([1, 2, 3]);
    expect(first.history.renderSize).toEqual([1280, 720]);
    expect(first.replayFrame).toBeNull();
    expect(input.sample(1).camera.position).toEqual([1, 2, 3]);
  });

  it('scripted mode cycles deterministically and rejects an empty script', () => {
    const input = new InputSource();
    expect(() => input.useScripted([])).toThrow(/at least one/);
    const camera = { position: [0, 0, 0] as [number, number, number], target: [0, 0, -1] as [number, number, number], fovDegrees: 60, near: 0.1, far: 100 };
    input.useScripted([camera, { ...camera, position: [1, 0, 0] }]);
    expect(input.sample(0).camera.position).toEqual([0, 0, 0]);
    expect(input.sample(1).camera.position).toEqual([1, 0, 0]);
    expect(input.sample(2).camera.position).toEqual([0, 0, 0]);
  });
});

describe('benchmark export helpers', () => {
  it('percentiles handle empty data as null, never zero', () => {
    expect(percentiles([])).toEqual({ p50: null, p95: null, p99: null });
  });

  it('percentiles are computed on sorted values', () => {
    const result = percentiles([5, 1, 3, 2, 4]);
    expect(result.p50).toBe(3);
    expect(result.p95).toBe(5);
  });
});
