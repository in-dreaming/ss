import type { FrameTiming, PassTiming, TimingRecorder } from './types.js';

const now = (): number => (typeof performance !== 'undefined' ? performance.now() : Date.now());

/**
 * CPU submit-time recorder. GPU time is only filled when the backend can
 * attribute a timestamp query to a single pass; three r187 exposes an
 * aggregate `resolveTimestampsAsync()` but no public per-pass query, so
 * per-pass `gpuMs` stays null and is reported as such (no fabricated values).
 */
export class FrameTimingRecorder implements TimingRecorder {
  private readonly passes: PassTiming[] = [];

  begin(passId: string, timingGroup: string): () => void {
    const start = now();
    return () => {
      this.passes.push({
        passId,
        timingGroup,
        cpuSubmitMs: Math.round((now() - start) * 1000) / 1000,
        gpuMs: null,
      });
    };
  }

  finish(frame: Omit<FrameTiming, 'passes'>): FrameTiming {
    const result: FrameTiming = { ...frame, passes: [...this.passes] };
    this.passes.length = 0;
    return result;
  }

  get pending(): readonly PassTiming[] {
    return this.passes;
  }
}

export function aggregateTiming(frames: readonly FrameTiming[]): {
  frames: number;
  cpuFrameMsMean: number;
  gpuTotalMsMean: number | null;
  byGroup: Record<string, { cpuSubmitMsMean: number; gpuMs: number | null }>;
} {
  const groups = new Map<string, number[]>();
  for (const frame of frames) {
    for (const pass of frame.passes) {
      const list = groups.get(pass.timingGroup) ?? [];
      list.push(pass.cpuSubmitMs);
      groups.set(pass.timingGroup, list);
    }
  }
  const mean = (values: readonly number[]): number =>
    values.length === 0 ? 0 : values.reduce((a, b) => a + b, 0) / values.length;
  const gpuValues = frames.map((frame) => frame.gpuTotalMs).filter((value): value is number => value !== null);
  return {
    frames: frames.length,
    cpuFrameMsMean: mean(frames.map((frame) => frame.cpuFrameMs)),
    gpuTotalMsMean: gpuValues.length > 0 ? mean(gpuValues) : null,
    byGroup: Object.fromEntries(
      [...groups.entries()].map(([name, values]) => [name, { cpuSubmitMsMean: mean(values), gpuMs: null }]),
    ),
  };
}
