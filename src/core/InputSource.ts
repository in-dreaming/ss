import { sampleReplay, type HistoryState, type Replay, type ReplayFrame } from '../contracts/index.js';

export type InputSourceMode = 'live' | 'replay' | 'scripted';

export interface CameraSample {
  position: [number, number, number];
  target: [number, number, number];
  fovDegrees: number;
  near: number;
  far: number;
}

export interface InputFrame {
  frameIndex: number;
  mode: InputSourceMode;
  camera: CameraSample;
  replayFrame: ReplayFrame | null;
  history: HistoryState;
}

const DEFAULT_CAMERA: CameraSample = {
  position: [0, 1.6, 4],
  target: [0, 1.2, 0],
  fovDegrees: 60,
  near: 0.05,
  far: 1000,
};

function halton(index: number, base: number): number {
  let result = 0;
  let fraction = 1 / base;
  let i = index;
  while (i > 0) {
    result += fraction * (i % base);
    i = Math.floor(i / base);
    fraction /= base;
  }
  return result;
}

/**
 * InputSource wraps all camera/exposure input (doc 15.1: controller is an
 * external dependency). `replay` is frame-driven only; `live` is driven by an
 * external controller; `scripted` is a deterministic sequence of camera states.
 * The renderer never reads rAF deltas or wall-clock time for simulation.
 */
export class InputSource {
  private mode: InputSourceMode = 'live';
  private replaySpec: Replay | null = null;
  private liveCamera: CameraSample = { ...DEFAULT_CAMERA };
  private script: readonly CameraSample[] = [];
  private renderSize: [number, number];
  private exposureEV = 0;
  private deterministicCaptureEnabled = false;
  private deterministicSeed = 0;

  constructor(renderSize: [number, number] = [1920, 1080]) {
    this.renderSize = renderSize;
  }

  get currentMode(): InputSourceMode {
    return this.mode;
  }

  get isDeterministicCapture(): boolean {
    return this.deterministicCaptureEnabled;
  }

  get deterministicSeedFrame(): number {
    return this.deterministicSeed;
  }

  /**
   * §9.2 first-class deterministic capture mode:
   * Freezes `jitterUV` to `[0, 0]` and pins the stochastic seed (`history.frameId`)
   * to `seedFrame` while keeping normal rendering active, eliminating the
   * `TEMPORAL_AB_NOISE_FLOOR` across repeated A/B captures.
   */
  setDeterministicCapture(enabled: boolean, seedFrame = 0): void {
    this.deterministicCaptureEnabled = enabled;
    this.deterministicSeed = Math.max(0, Math.floor(seedFrame));
  }

  setRenderSize(size: [number, number]): void {
    this.renderSize = size;
  }

  setLiveCamera(camera: CameraSample): void {
    this.liveCamera = { ...camera, position: [...camera.position], target: [...camera.target] };
  }

  getLiveCamera(): CameraSample {
    return { ...this.liveCamera, position: [...this.liveCamera.position], target: [...this.liveCamera.target] };
  }

  useReplay(spec: Replay): void {
    this.replaySpec = spec;
    this.mode = 'replay';
  }

  useLive(): void {
    this.mode = 'live';
  }

  useScripted(states: readonly CameraSample[]): void {
    if (states.length === 0) throw new Error('scripted input needs at least one camera state');
    this.script = states;
    this.mode = 'scripted';
  }

  /** Deterministic frame sample. No wall-clock input. */
  sample(frameIndex: number): InputFrame {
    const frozen = this.deterministicCaptureEnabled;
    if (this.mode === 'replay' && this.replaySpec) {
      const replayFrame = sampleReplay(this.replaySpec, frameIndex % this.replaySpec.frameCount);
      return {
        frameIndex,
        mode: 'replay',
        camera: { ...replayFrame.camera },
        replayFrame,
        history: {
          frameId: frozen ? this.deterministicSeed : frameIndex,
          renderSize: [...this.renderSize] as [number, number],
          jitterUV: frozen ? [0, 0] : ([...replayFrame.jitterUV] as [number, number]),
          exposureScale: 2 ** (replayFrame.exposureEV ?? this.exposureEV),
          cameraRevision: replayFrame.events.includes('camera_cut') ? frameIndex : 0,
          lightingRevision: replayFrame.environmentRevision
            + replayFrame.lights.filter((light) => light.enabled).length,
          mediumRevision: 0,
          resetReason: replayFrame.resetReason,
        },
      };
    }

    const camera = this.mode === 'scripted'
      ? this.script[frameIndex % this.script.length]!
      : this.liveCamera;
    return {
      frameIndex,
      mode: this.mode,
      camera: { ...camera },
      replayFrame: null,
      history: {
        frameId: frozen ? this.deterministicSeed : frameIndex,
        renderSize: [...this.renderSize] as [number, number],
        jitterUV: frozen
          ? [0, 0]
          : ([halton(frameIndex + 1, 2) - 0.5, halton(frameIndex + 1, 3) - 0.5] as [number, number]),
        exposureScale: 2 ** this.exposureEV,
        cameraRevision: 0,
        lightingRevision: 0,
        mediumRevision: 0,
        resetReason: frameIndex === 0 ? 'first_frame' : null,
      },
    };
  }
}
