import {
  stableStringify,
  type ComparisonMode,
  type RendererConfig,
  type ResultRecord,
} from '../contracts/index.js';
import type { FrameTiming } from '../render/graph/types.js';
import { aggregateTiming } from '../render/graph/timing.js';

/** Doc 13.1: the four comparison arms. D is reported separately. */
export const COMPARISON_ARMS: ReadonlyArray<{ id: 'A' | 'B' | 'C' | 'D'; label: string; mode: ComparisonMode }> = [
  { id: 'A', label: 'Independent', mode: 'independent' },
  { id: 'B', label: 'Shared infrastructure', mode: 'shared_infrastructure' },
  { id: 'C', label: 'Shared representation', mode: 'shared_representation' },
  { id: 'D', label: 'Expanded inputs', mode: 'expanded_inputs' },
];

export function percentiles(values: readonly number[]): { p50: number | null; p95: number | null; p99: number | null } {
  if (values.length === 0) return { p50: null, p95: null, p99: null };
  const sorted = [...values].sort((a, b) => a - b);
  // Nearest-rank percentile: the smallest value whose rank is >= q.
  const at = (q: number): number => sorted[Math.max(0, Math.min(sorted.length - 1, Math.ceil(q * sorted.length) - 1))]!;
  return { p50: at(0.5), p95: at(0.95), p99: at(0.99) };
}

async function sha256Hex(text: string): Promise<string> {
  const bytes = new TextEncoder().encode(text);
  const digest = await crypto.subtle.digest('SHA-256', bytes);
  return [...new Uint8Array(digest)].map((byte) => byte.toString(16).padStart(2, '0')).join('');
}

export interface ResultInput {
  runId: string;
  config: RendererConfig;
  sceneJson: unknown;
  replayJson: unknown;
  frames: readonly FrameTiming[];
  browser: string;
  os: string;
  gpu: string | null;
  actualBackend: 'three-webgpu' | 'native-webgpu' | 'webgl2-fallback';
  enabledFeatures: readonly string[];
  limits: Record<string, number | string | boolean>;
  sizes: { internal: [number, number]; signal: [number, number]; display: [number, number] };
  memoryEstimates: { textureBytes: number; geometryBytes: number; renderTargetBytes: number; totalBytes: number };
  qualityMetrics?: Record<string, number | null>;
  exclusions?: Array<{ frameRange: string; reason: string }>;
  notes?: string | null;
  gitCommit?: string | null;
  historyStart?: 'cold' | 'warm';
}

/** Build a doc-16.3 result record. Missing GPU data stays null, never 0. */
export async function buildResultRecord(input: ResultInput): Promise<ResultRecord> {
  const [configHash, sceneHash, replayHash] = await Promise.all([
    sha256Hex(stableStringify(input.config)),
    sha256Hex(stableStringify(input.sceneJson)),
    sha256Hex(stableStringify(input.replayJson)),
  ]);
  const timing = aggregateTiming(input.frames);
  const cpuValues = input.frames.map((frame) => frame.cpuFrameMs);
  const gpuValues = input.frames
    .map((frame) => frame.gpuTotalMs)
    .filter((value): value is number => value !== null);

  const groups = new Map<string, number[]>();
  for (const frame of input.frames) {
    for (const pass of frame.passes) {
      const list = groups.get(pass.timingGroup) ?? [];
      list.push(pass.cpuSubmitMs);
      groups.set(pass.timingGroup, list);
    }
  }

  return {
    schemaVersion: 4,
    runId: input.runId,
    timestampUTC: new Date().toISOString(),
    configHash,
    sceneHash,
    replayHash,
    gitCommit: input.gitCommit ?? null,
    browser: input.browser,
    OS: input.os,
    GPU: input.gpu,
    threeRevision: input.config.threeRevision,
    actualBackend: input.actualBackend,
    enabledFeatures: [...input.enabledFeatures],
    limits: input.limits,
    sizes: input.sizes,
    validSampleCount: input.frames.length,
    cpuMs: percentiles(cpuValues),
    gpuMs: percentiles(gpuValues),
    // Presentation interval is not measured unless explicitly supplied.
    presentationIntervalMs: { p50: null, p95: null, p99: null },
    passGroups: [...groups.entries()].map(([name, values]) => ({
      name,
      cpuMs: percentiles(values),
      gpuMs: { p50: null, p95: null, p99: null },
      validSampleCount: values.length,
    })),
    memoryEstimates: input.memoryEstimates,
    qualityMetrics: input.qualityMetrics ?? {},
    historyStart: input.historyStart ?? 'cold',
    exclusions: input.exclusions ?? [],
    notes: input.notes ?? null,
  };
}

export function framesCsv(frames: readonly FrameTiming[]): string {
  const rows = ['frame,cpuFrameMs,gpuTotalMs'];
  for (const frame of frames) {
    rows.push(`${frame.frameIndex},${frame.cpuFrameMs.toFixed(3)},${frame.gpuTotalMs === null ? '' : frame.gpuTotalMs.toFixed(4)}`);
  }
  return `${rows.join('\n')}\n`;
}

export function passStatsCsv(frames: readonly FrameTiming[]): string {
  const rows = ['group,passes,cpuSubmitMsMean,validFrames,gpuMs'];
  const groups = new Map<string, number[]>();
  for (const frame of frames) {
    for (const pass of frame.passes) {
      const list = groups.get(pass.timingGroup) ?? [];
      list.push(pass.cpuSubmitMs);
      groups.set(pass.timingGroup, list);
    }
  }
  for (const [name, values] of [...groups.entries()].sort(([a], [b]) => a.localeCompare(b))) {
    const mean = values.reduce((a, b) => a + b, 0) / values.length;
    rows.push(`${name},${values.length},${mean.toFixed(4)},${frames.length},`);
  }
  return `${rows.join('\n')}\n`;
}

export function downloadText(filename: string, text: string, mime = 'application/json'): void {
  const url = URL.createObjectURL(new Blob([text], { type: mime }));
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
