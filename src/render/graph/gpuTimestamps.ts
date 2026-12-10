/**
 * §10.4 — Per-Pass & Per-Logic-Group Real WebGPU Hardware GPU Timestamp Profiler.
 *
 * Breaks through `PER_PASS_GPU_TIMING_UNAVAILABLE` by tapping into Three.js r187
 * `WebGPUBackend.timestampQueryPool` (`render` + `compute` pools, enabled via
 * `trackTimestamp: true`). For every pass executed inside `renderFrame`, we
 * capture the exact query UIDs allocated to that pass on both render and compute
 * encoders, resolve both pools at frame end, and sum the real GPU nanosecond
 * deltas `(endTime - startTime) / 1e6` per pass and across the 8 canonical
 * logic groups (`Shadow / GBuffer / Direct / Transport / SSR / Fog+FSSS / AVBOIT / TAA+Post`).
 *
 * Integrity contract:
 *  - When hardware `timestamp-query` is unavailable or fails to resolve, every
 *    `gpuMs` field stays strictly `null` (NEVER fabricated from CPU time).
 *  - On benchmark / sampled frames, stale queries from prior unsampled frames
 *    are drained before pass 0 so a full deferred frame (~35-50 sub-passes)
 *    never overflows the 256-slot query pool mid-frame.
 */
import type { WebGPURenderer } from 'three/webgpu';
import type { FrameTiming } from './types.js';

export const GPU_LOGIC_GROUPS = [
  'Shadow',
  'GBuffer',
  'Direct',
  'Transport',
  'SSR',
  'Fog+FSSS',
  'AVBOIT',
  'TAA+Post',
] as const;

export type GpuLogicGroup = (typeof GPU_LOGIC_GROUPS)[number];

export interface LogicGroupTimingStats {
  readonly group: GpuLogicGroup;
  readonly sampleFrames: number;
  readonly cpuSubmitMsMean: number;
  readonly gpuMsMean: number | null;
  readonly gpuMsP50: number | null;
  readonly gpuMsP95: number | null;
  readonly gpuMsP99: number | null;
}

export interface AggregatedGpuTimingReport {
  readonly frames: number;
  readonly gpuSampleFrames: number;
  readonly perPassGpuAvailable: boolean;
  readonly cpuFrameMsMean: number;
  readonly gpuTotalMsMean: number | null;
  readonly gpuTotalMsP50: number | null;
  readonly gpuTotalMsP95: number | null;
  readonly gpuTotalMsP99: number | null;
  readonly byLogicGroup: Record<GpuLogicGroup, LogicGroupTimingStats>;
}

/** Narrow typed view over Three.js r187 internal `WebGPUTimestampQueryPool`. */
interface ThreeTimestampQueryPool {
  readonly trackTimestamp: boolean;
  readonly isDisposed?: boolean;
  readonly maxQueries: number;
  currentQueryIndex: number;
  readonly queryOffsets: Map<string, number>;
  readonly timestamps: Map<string, number>;
}

interface ThreeBackendWithPools {
  readonly timestampQueryPool?: {
    render?: ThreeTimestampQueryPool;
    compute?: ThreeTimestampQueryPool;
  };
  readonly device?: GPUDevice;
}

/**
 * Deterministic mapping from any pipeline pass ID / timing group (Deferred,
 * Forward, or Arm A Independent) into the 8 canonical §10.4 logic groups.
 */
export function classifyPassToLogicGroup(passId: string, timingGroup = ''): GpuLogicGroup {
  if (
    passId === 'P01_Shadow'
    || passId === 'P00c_GpuCull'
    || passId === 'P04m_BendSSS'
    || timingGroup === 'shadow'
    || timingGroup === 'bend_sss'
    || timingGroup === 'culling'
  ) {
    return 'Shadow';
  }
  if (
    passId === 'P02_GBuffer'
    || passId === 'P03_Decal'
    || passId === 'P03b_Wetness'
    || passId === 'P04b_HiZ'
    || passId === 'I01_DepthPrepass'
    || passId === 'I02_BasePass'
    || passId === 'I03_VelocityNdcAdapter'
    || passId === 'F01_DepthPrepass'
    || timingGroup === 'gbuffer'
    || timingGroup === 'decal'
    || timingGroup === 'weather'
  ) {
    return 'GBuffer';
  }
  if (
    passId === 'P04c_LightCull'
    || passId === 'P04d_AreaLightPrefilter'
    || passId === 'P05a_DirectDiffuse'
    || passId === 'P05b_DirectSpecular'
    || passId === 'P06_Source'
    || passId === 'F02_ForwardShading'
    || timingGroup === 'direct'
    || timingGroup === 'source'
    || timingGroup === 'light_cull'
    || timingGroup === 'area_light_prefilter'
  ) {
    return 'Direct';
  }
  if (
    passId === 'P04k_TemporalGradients'
    || passId === 'P04l_TileClassify'
    || passId === 'P04f_SharedVisibility'
    || passId === 'P04j_DepthPeel'
    || passId === 'P04g_XeGtaoPrefilter'
    || passId === 'P04h_XeGtaoMain'
    || passId === 'P04i_XeGtaoDenoise'
    || passId === 'P04a_AODepth'
    || passId === 'P07a_Transport'
    || passId === 'P07b_DiffuseResolve'
    || passId === 'P07e_RoughSpecular'
    || passId.startsWith('P07f_RC')
    || passId.startsWith('P07g_RC')
    || passId.startsWith('P07h_RC')
    || passId.startsWith('P07i_RC')
    || passId.startsWith('P07j_ReSTIR')
    || passId.startsWith('P07k_ReSTIR')
    || passId.startsWith('P07l_ReSTIR')
    || passId === 'P07s_SkinDiffusion'
    || passId === 'I04_ThreeSSGI'
    || timingGroup === 'transport'
    || timingGroup === 'ss_restir'
    || timingGroup === 'vrrt'
    || timingGroup === 'shared_visibility'
    || timingGroup === 'xegtao'
    || timingGroup === 'radiance_cascades'
    || timingGroup === 'reconstruction'
    || timingGroup === 'rough_specular_gi'
    || timingGroup === 'skin_diffusion'
    || timingGroup === 'hierarchy'
  ) {
    return 'Transport';
  }
  if (
    passId === 'P07c_ReflectionSource'
    || passId === 'P07d_PlanarReflection'
    || passId === 'P08_Specular'
    || passId === 'P09_SpecularResolve'
    || passId === 'P10_OpaqueCompose'
    || passId === 'I05_ThreeSSR'
    || passId === 'I06_IndependentCompose'
    || timingGroup === 'reflection'
    || timingGroup === 'reflection_source'
    || timingGroup === 'planar_reflection'
    || timingGroup === 'specular'
    || timingGroup === 'specular_resolve'
    || timingGroup === 'compose'
  ) {
    return 'SSR';
  }
  if (
    passId === 'P00d_Atmosphere'
    || passId === 'P11a_Froxel'
    || passId === 'P11_Medium'
    || passId === 'P12_FogCompose'
    || passId === 'P13_FSSS'
    || passId === 'P14e_FsssTransparent'
    || passId === 'I07_FoggedPassthrough'
    || passId === 'F03_FoggedPassthrough'
    || timingGroup === 'atmosphere'
    || timingGroup === 'froxel'
    || timingGroup === 'medium'
    || timingGroup === 'fog'
    || timingGroup === 'fsss'
  ) {
    return 'Fog+FSSS';
  }
  if (
    passId === 'P14g_Caustics'
    || passId === 'P14f_TransmissionWater'
    || passId === 'P14a_Particles'
    || passId === 'P14b_OITDepthExtinction'
    || passId === 'P14c_OITColorFilter'
    || passId === 'P14d_OITAccumulateResolve'
    || passId === 'P14_Transparency'
    || timingGroup === 'caustics'
    || timingGroup === 'transparency'
    || timingGroup === 'avboit'
    || timingGroup === 'refraction_water'
  ) {
    return 'AVBOIT';
  }
  return 'TAA+Post';
}

function getPools(renderer: WebGPURenderer): {
  readonly supported: boolean;
  readonly render: ThreeTimestampQueryPool | null;
  readonly compute: ThreeTimestampQueryPool | null;
} {
  const backend = (renderer as unknown as { backend?: ThreeBackendWithPools }).backend;
  const hasFeature = Boolean(backend?.device?.features?.has('timestamp-query'));
  const render = backend?.timestampQueryPool?.render ?? null;
  const compute = backend?.timestampQueryPool?.compute ?? null;
  const supported = hasFeature && Boolean(render?.trackTimestamp || compute?.trackTimestamp);
  return { supported, render, compute };
}

interface CapturedPassQueries {
  readonly passId: string;
  readonly timingGroup: string;
  readonly renderUids: string[];
  readonly computeUids: string[];
}

export interface ResolvedFrameGpuTimestamps {
  readonly available: boolean;
  readonly renderTotalMs: number | null;
  readonly computeTotalMs: number | null;
  readonly totalGpuMs: number | null;
  readonly passGpuMs: ReadonlyMap<string, number>;
  readonly byLogicGroupMs: Readonly<Record<GpuLogicGroup, number>>;
}

/**
 * Stateful per-frame hardware WebGPU timestamp capture & attribution helper.
 * Call `prepareFrame()` -> `beginPass()` / `endPass()` around each pass ->
 * `resolveFrame()` after the pass loop completes.
 */
export class WebGpuPassTimestampProfiler {
  private active = false;
  private readonly captured: CapturedPassQueries[] = [];
  private prevRenderKeys = new Set<string>();
  private prevComputeKeys = new Set<string>();

  async prepareFrame(renderer: WebGPURenderer, enabled: boolean): Promise<boolean> {
    this.captured.length = 0;
    this.active = false;
    if (!enabled) return false;

    const { supported, render, compute } = getPools(renderer);
    if (!supported) return false;

    // Drain any pending queries accumulated during earlier unsampled frames so
    // our measured frame starts cleanly at query offset 0 with full pool headroom.
    try {
      if (render && render.currentQueryIndex > 0) {
        await renderer.resolveTimestampsAsync('render');
      }
      if (compute && compute.currentQueryIndex > 0) {
        await renderer.resolveTimestampsAsync('compute');
      }
    } catch {
      return false;
    }

    this.prevRenderKeys = new Set(render ? render.queryOffsets.keys() : []);
    this.prevComputeKeys = new Set(compute ? compute.queryOffsets.keys() : []);
    this.active = true;
    return true;
  }

  recordPassAfter(renderer: WebGPURenderer, passId: string, timingGroup: string): void {
    if (!this.active) return;
    const { render, compute } = getPools(renderer);
    const renderUids: string[] = [];
    const computeUids: string[] = [];

    if (render) {
      for (const uid of render.queryOffsets.keys()) {
        if (!this.prevRenderKeys.has(uid)) {
          renderUids.push(uid);
          this.prevRenderKeys.add(uid);
        }
      }
    }
    if (compute) {
      for (const uid of compute.queryOffsets.keys()) {
        if (!this.prevComputeKeys.has(uid)) {
          computeUids.push(uid);
          this.prevComputeKeys.add(uid);
        }
      }
    }

    this.captured.push({ passId, timingGroup, renderUids, computeUids });
  }

  async resolveFrame(renderer: WebGPURenderer): Promise<ResolvedFrameGpuTimestamps> {
    const emptyGroups = Object.fromEntries(
      GPU_LOGIC_GROUPS.map((g) => [g, 0]),
    ) as Record<GpuLogicGroup, number>;

    if (!this.active) {
      return {
        available: false,
        renderTotalMs: null,
        computeTotalMs: null,
        totalGpuMs: null,
        passGpuMs: new Map(),
        byLogicGroupMs: emptyGroups,
      };
    }

    const { render, compute } = getPools(renderer);
    try {
      const renderHasWork = Boolean(render && render.currentQueryIndex > 0);
      const computeHasWork = Boolean(compute && compute.currentQueryIndex > 0);

      const renderTotal = renderHasWork
        ? ((await renderer.resolveTimestampsAsync('render')) ?? 0)
        : 0;
      const computeTotal = computeHasWork
        ? ((await renderer.resolveTimestampsAsync('compute')) ?? 0)
        : 0;

      const passGpuMs = new Map<string, number>();
      const byLogicGroupMs: Record<GpuLogicGroup, number> = { ...emptyGroups };
      let attributedSum = 0;

      for (const entry of this.captured) {
        let sum = 0;
        if (render) {
          for (const uid of entry.renderUids) {
            const dur = render.timestamps.get(uid);
            if (typeof dur === 'number' && Number.isFinite(dur) && dur >= 0) {
              sum += dur;
            }
          }
        }
        if (compute) {
          for (const uid of entry.computeUids) {
            const dur = compute.timestamps.get(uid);
            if (typeof dur === 'number' && Number.isFinite(dur) && dur >= 0) {
              sum += dur;
            }
          }
        }
        const rounded = Math.round(sum * 1000) / 1000;
        passGpuMs.set(entry.passId, rounded);
        const group = classifyPassToLogicGroup(entry.passId, entry.timingGroup);
        byLogicGroupMs[group] = Math.round((byLogicGroupMs[group] + rounded) * 1000) / 1000;
        attributedSum += rounded;
      }

      const rawTotal = (Number.isFinite(renderTotal) ? renderTotal : 0)
        + (Number.isFinite(computeTotal) ? computeTotal : 0);
      const totalGpuMs = Math.round(Math.max(attributedSum, rawTotal) * 1000) / 1000;
      this.active = false;
      this.captured.length = 0;

      return {
        available: true,
        renderTotalMs: Math.round((Number.isFinite(renderTotal) ? renderTotal : 0) * 1000) / 1000,
        computeTotalMs: Math.round((Number.isFinite(computeTotal) ? computeTotal : 0) * 1000) / 1000,
        totalGpuMs,
        passGpuMs,
        byLogicGroupMs,
      };
    } catch {
      this.active = false;
      this.captured.length = 0;
      return {
        available: false,
        renderTotalMs: null,
        computeTotalMs: null,
        totalGpuMs: null,
        passGpuMs: new Map(),
        byLogicGroupMs: emptyGroups,
      };
    }
  }
}

function percentile(sorted: readonly number[], p: number): number {
  if (sorted.length === 0) return 0;
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
  return sorted[idx]!;
}

function mean(values: readonly number[]): number {
  if (values.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < values.length; i += 1) sum += values[i]!;
  return sum / values.length;
}

function round3(v: number): number {
  return Math.round(v * 1000) / 1000;
}

/**
 * Pure CPU aggregation of `FrameTiming[]` into the 8 canonical §10.4 logic
 * groups with real hardware GPU P50 / P95 / P99 (strictly `null` if unavailable).
 */
export function aggregateLogicGroupTimings(
  frames: readonly FrameTiming[],
): AggregatedGpuTimingReport {
  const cpuPerGroup = new Map<GpuLogicGroup, number[]>();
  const gpuPerGroup = new Map<GpuLogicGroup, number[]>();
  for (const g of GPU_LOGIC_GROUPS) {
    cpuPerGroup.set(g, []);
    gpuPerGroup.set(g, []);
  }

  let gpuSampleFrames = 0;
  const frameGpuTotals: number[] = [];

  for (const frame of frames) {
    const frameCpu = new Map<GpuLogicGroup, number>();
    const frameGpu = new Map<GpuLogicGroup, number>();
    let hasPerPassGpu = false;

    for (const pass of frame.passes) {
      const group = classifyPassToLogicGroup(pass.passId, pass.timingGroup);
      frameCpu.set(group, (frameCpu.get(group) ?? 0) + pass.cpuSubmitMs);
      if (pass.gpuMs !== null && Number.isFinite(pass.gpuMs)) {
        hasPerPassGpu = true;
        frameGpu.set(group, (frameGpu.get(group) ?? 0) + pass.gpuMs);
      }
    }

    for (const g of GPU_LOGIC_GROUPS) {
      cpuPerGroup.get(g)!.push(frameCpu.get(g) ?? 0);
      if (hasPerPassGpu) {
        gpuPerGroup.get(g)!.push(frameGpu.get(g) ?? 0);
      }
    }

    if (hasPerPassGpu) gpuSampleFrames += 1;
    if (frame.gpuTotalMs !== null && Number.isFinite(frame.gpuTotalMs)) {
      frameGpuTotals.push(frame.gpuTotalMs);
    }
  }

  const sortedTotals = [...frameGpuTotals].sort((a, b) => a - b);
  const byLogicGroup = {} as Record<GpuLogicGroup, LogicGroupTimingStats>;

  for (const g of GPU_LOGIC_GROUPS) {
    const cpuList = cpuPerGroup.get(g)!;
    const gpuList = gpuPerGroup.get(g)!;
    const sortedGpu = [...gpuList].sort((a, b) => a - b);
    byLogicGroup[g] = {
      group: g,
      sampleFrames: gpuList.length,
      cpuSubmitMsMean: round3(mean(cpuList)),
      gpuMsMean: gpuList.length > 0 ? round3(mean(gpuList)) : null,
      gpuMsP50: gpuList.length > 0 ? round3(percentile(sortedGpu, 50)) : null,
      gpuMsP95: gpuList.length > 0 ? round3(percentile(sortedGpu, 95)) : null,
      gpuMsP99: gpuList.length > 0 ? round3(percentile(sortedGpu, 99)) : null,
    };
  }

  return {
    frames: frames.length,
    gpuSampleFrames,
    perPassGpuAvailable: gpuSampleFrames > 0,
    cpuFrameMsMean: round3(mean(frames.map((f) => f.cpuFrameMs))),
    gpuTotalMsMean: sortedTotals.length > 0 ? round3(mean(sortedTotals)) : null,
    gpuTotalMsP50: sortedTotals.length > 0 ? round3(percentile(sortedTotals, 50)) : null,
    gpuTotalMsP95: sortedTotals.length > 0 ? round3(percentile(sortedTotals, 95)) : null,
    gpuTotalMsP99: sortedTotals.length > 0 ? round3(percentile(sortedTotals, 99)) : null,
    byLogicGroup,
  };
}
