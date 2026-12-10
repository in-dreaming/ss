import type { FrameTiming, PassTiming, TimingRecorder } from './types.js';
import {
  aggregateLogicGroupTimings,
  type AggregatedGpuTimingReport,
} from './gpuTimestamps.js';

const now = (): number => (typeof performance !== 'undefined' ? performance.now() : Date.now());

/**
 * Per-pass CPU submit + hardware WebGPU timestamp recorder (§10.4).
 * `gpuMs` is filled ONLY from real `WebGPUTimestampQueryPool` nanosecond deltas;
 * when hardware `timestamp-query` is unavailable it remains strictly `null`.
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

  /** Attach real per-pass hardware WebGPU timestamp durations (ms) resolved for this frame. */
  applyPassGpuTimings(passGpuMs: ReadonlyMap<string, number>): void {
    for (let i = 0; i < this.passes.length; i += 1) {
      const p = this.passes[i]!;
      const gpu = passGpuMs.get(p.passId);
      if (gpu !== undefined && Number.isFinite(gpu)) {
        this.passes[i] = { ...p, gpuMs: gpu };
      }
    }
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
  logicGroups: AggregatedGpuTimingReport;
} {
  const cpuGroups = new Map<string, number[]>();
  const gpuGroups = new Map<string, number[]>();
  for (const frame of frames) {
    for (const pass of frame.passes) {
      const cpuList = cpuGroups.get(pass.timingGroup) ?? [];
      cpuList.push(pass.cpuSubmitMs);
      cpuGroups.set(pass.timingGroup, cpuList);
      if (pass.gpuMs !== null && Number.isFinite(pass.gpuMs)) {
        const gpuList = gpuGroups.get(pass.timingGroup) ?? [];
        gpuList.push(pass.gpuMs);
        gpuGroups.set(pass.timingGroup, gpuList);
      }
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
      [...cpuGroups.entries()].map(([name, values]) => {
        const g = gpuGroups.get(name);
        return [name, { cpuSubmitMsMean: mean(values), gpuMs: g && g.length > 0 ? mean(g) : null }];
      }),
    ),
    logicGroups: aggregateLogicGroupTimings(frames),
  };
}
