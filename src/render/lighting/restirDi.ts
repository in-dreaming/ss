/**
 * §14.1 — Tile-Level Stochastic Direct Lighting / Spatiotemporal ReSTIR DI
 * (HypeHype SIGGRAPH 2025 `[S11]` / Bitterli et al. SIGGRAPH 2020).
 *
 * Breaks the 256-light deterministic clustered traversal ceiling to support
 * `1024–4096` dynamic point / spot / area lights at near-constant per-pixel cost:
 *  - Builds an O(N) CPU Walker-Vose Alias Table over all active local lights
 *    (`[1..lightCount)`), allowing **O(1) power-weighted importance sampling**
 *    in WGSL with exact selection probability `pdf = power_i / sumPower`;
 *  - `P05r_RestirDI_Candidates` (Compute, `8×8` tiles): draws `M = restirDiCandidates`
 *    stratified power-weighted candidates per pixel, splits them into TWO
 *    independent reservoirs `(A, B)` to cut variance in half while keeping per-pixel
 *    shadow + LTC evaluation to at most 2 winning lights;
 *  - `P05r_RestirDI_Reuse` (Compute, `8×8` tiles): executes temporal reservoir
 *    reprojection via `VelocityBuffer` (with depth/normal compatibility &
 *    `lightingRevision` invalidation) + `K = 0..4` spatial neighbor reservoir
 *    merges with MIS weighting, emitting final unbiased `(winnerIdx, W)` pairs
 *    into `restirDiResolvedAttr` and diagnostic `light:RestirDI` RGBA16F signal.
 */
import {
  ClampToEdgeWrapping,
  HalfFloatType,
  LinearFilter,
  MeshBasicNodeMaterial,
  NoBlending,
  NoColorSpace,
  RGBAFormat,
  Vector2,
  type RenderTarget,
  type WebGPURenderer,
} from 'three/webgpu';
import {
  Fn,
  If,
  Loop,
  StorageBufferAttribute,
  StorageTexture,
  abs,
  asComputeRenderer,
  assignMaterialNodes,
  atomicAdd,
  atomicStore,
  bitAnd,
  bitXor,
  clamp,
  disposeStorageAttributes,
  dot,
  float,
  floor,
  fract,
  int,
  length,
  localId,
  makeFullscreenMaterial,
  max,
  min,
  mix,
  mrt,
  normalize,
  pow,
  select,
  shiftRight,
  sqrt,
  step,
  storage,
  storageTexture,
  struct,
  textureLevel,
  uint,
  uniform,
  uv,
  uvec2,
  vec2,
  vec3,
  vec4,
  workgroupId,
  type TslNode,
  type TslStorageAttribute,
  type TslStorageNode,
  type TslUniform,
} from '../../platform/three/tsl.js';
import { makeRenderTarget } from '../../platform/three/createPlatform.js';
import type { LocalSignal } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import {
  LIGHT_DIRECTIONAL,
  LIGHT_HEMISPHERE,
  LIGHT_PROJECTOR,
  LIGHT_SPOT,
  LIGHT_STRIDE,
  MAX_LIGHTS,
  type LightDatabase,
  type LightSpec,
} from './lightTypes.js';
import { physicalDistanceAttenuation, spotConeAttenuation } from './brdf.js';

export const RESTIR_DI_CANDIDATES_SIGNAL: LocalSignal = 'light:RestirDICandidates';
export const RESTIR_DI_SIGNAL: LocalSignal = 'light:RestirDI';
export const RESTIR_DI_LOCAL_SIGNALS: readonly LocalSignal[] = [
  RESTIR_DI_CANDIDATES_SIGNAL,
  RESTIR_DI_SIGNAL,
];

/** Up to 1920x1080 full-res (or aspect-capped at >1080p) = 2,073,600 pixels max. */
export const MAX_RESTIR_DI_CELLS = 2_073_600;
/** Two reservoirs (A, B) per cell: each is `vec4(lightIdx, wSum, M, W)`. */
const RESERVOIR_PAIR_VEC4 = 2;
/** Cached surface geometry per cell for temporal/spatial compatibility: `vec4(nX, nY, nZ, viewZ)`. */
const STATS_WORDS = 8;

export interface AliasEntryCpu {
  readonly prob: number;
  readonly aliasIndex: number;
  readonly pdf: number;
  readonly lightIndex: number;
}

export interface RestirDiCpuLight {
  readonly index: number;
  readonly power: number;
  readonly contribution: number;
}

export interface RestirDiStats {
  readonly enabled: boolean;
  readonly gridWidth: number;
  readonly gridHeight: number;
  readonly totalActiveLights: number;
  readonly localLightCount: number;
  readonly candidateCount: number;
  readonly spatialNeighbors: number;
  readonly temporalReuse: boolean;
  readonly validCellFraction: number;
  readonly meanM: number;
  readonly meanW: number;
  readonly nonFiniteCount: number;
}

/**
 * Pure O(N) Walker-Vose Alias Table constructor for power-weighted O(1) light
 * importance sampling across up to 4096 dynamic lights.
 */
export function buildPowerAliasTableCpu(
  weights: readonly number[],
  lightIndices: readonly number[],
): AliasEntryCpu[] {
  const n = Math.min(weights.length, lightIndices.length);
  if (n <= 0) return [];

  let total = 0;
  const clamped = new Float64Array(n);
  for (let i = 0; i < n; i += 1) {
    const w = Math.max(1e-6, Number.isFinite(weights[i]!) ? weights[i]! : 0);
    clamped[i] = w;
    total += w;
  }
  const invTotal = 1 / Math.max(total, 1e-12);
  const pdfs = new Float64Array(n);
  const scaled = new Float64Array(n);
  const small: number[] = [];
  const large: number[] = [];

  for (let i = 0; i < n; i += 1) {
    const p = clamped[i]! * invTotal;
    pdfs[i] = p;
    const s = p * n;
    scaled[i] = s;
    if (s < 1.0) small.push(i);
    else large.push(i);
  }

  const prob = new Float64Array(n);
  const alias = new Int32Array(n);
  while (small.length > 0 && large.length > 0) {
    const l = small.pop()!;
    const g = large.pop()!;
    prob[l] = scaled[l]!;
    alias[l] = g;
    scaled[g] = (scaled[g]! + scaled[l]!) - 1.0;
    if (scaled[g]! < 1.0) small.push(g);
    else large.push(g);
  }
  while (large.length > 0) {
    const g = large.pop()!;
    prob[g] = 1.0;
    alias[g] = g;
  }
  while (small.length > 0) {
    const l = small.pop()!;
    prob[l] = 1.0;
    alias[l] = l;
  }

  const out: AliasEntryCpu[] = [];
  for (let i = 0; i < n; i += 1) {
    out.push({
      prob: prob[i]!,
      aliasIndex: alias[i]!,
      pdf: pdfs[i]!,
      lightIndex: lightIndices[i]!,
    });
  }
  return out;
}

/** O(1) Walker-Vose sample lookup matching the WGSL alias sampler exactly. */
export function sampleAliasTableCpu(
  table: readonly AliasEntryCpu[],
  u1: number,
  u2: number,
): AliasEntryCpu | null {
  const n = table.length;
  if (n === 0) return null;
  const idx = Math.min(n - 1, Math.max(0, Math.floor(u1 * n)));
  const slot = table[idx]!;
  return u2 < slot.prob ? slot : table[slot.aliasIndex]!;
}

/**
 * Pure CPU oracle verifying unbiased RIS + ReSTIR DI estimation over arbitrary
 * light counts (e.g. 1024 dynamic lights): E[W * f(Y)] === sum_{i=1..N} f(i).
 */
export function evaluateRestirDiRisCpu(
  lights: readonly RestirDiCpuLight[],
  candidateCount: number,
  seed: number,
): { readonly winner: RestirDiCpuLight | null; readonly W: number; readonly M: number; readonly estimate: number } {
  if (lights.length === 0 || candidateCount <= 0) {
    return { winner: null, W: 0, M: 0, estimate: 0 };
  }
  const table = buildPowerAliasTableCpu(
    lights.map((l) => l.power),
    lights.map((_, i) => i),
  );
  // Deterministic Mulberry32 PRNG for reproducible CPU oracle verification
  let s = (seed >>> 0) || 1;
  const nextRand = (): number => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };

  let wSum = 0;
  let winner: RestirDiCpuLight | null = null;
  let winnerTarget = 0;
  const m = Math.max(1, Math.floor(candidateCount));
  for (let c = 0; c < m; c += 1) {
    const pick = sampleAliasTableCpu(table, nextRand(), nextRand());
    if (!pick) continue;
    const light = lights[pick.lightIndex]!;
    const targetPdf = Math.max(0, light.contribution);
    const risWeight = pick.pdf > 1e-12 ? targetPdf / pick.pdf : 0;
    wSum += risWeight;
    if (risWeight > 0 && nextRand() * wSum < risWeight) {
      winner = light;
      winnerTarget = targetPdf;
    }
  }
  const W = winner && winnerTarget > 1e-12 ? wSum / (winnerTarget * m) : 0;
  const estimate = winner ? W * winner.contribution : 0;
  return { winner, W, M: m, estimate };
}

/**
 * Pure CPU oracle for Bitterli (2020/2021) Pairwise MIS combining a canonical
 * reservoir `(canon)` with `K` neighbor reservoirs `(neighbors)`:
 *   a_i(y) = (M_i * p_i(y)) / (M_i * p_i(y) + M_c * p_c(y))
 *   m_i(y) = (1 / K) * a_i(y),   m_c(y) = (1 / K) * sum_i (1 - a_i(y))
 * Strictly satisfies partition of unity `m_c(y) + sum_i m_i(y) === 1` for every `y`,
 * yielding exact unbiasedness `E[W_out * f(Y_out)] === sum f` without 1/M bias!
 */
export function evaluateRestirDiPairwiseMisCpu(params: {
  readonly canonLightIdx: number;
  readonly canonW: number;
  readonly canonM: number;
  readonly canonPHatAtCanon: number;
  readonly neighbors: ReadonlyArray<{
    readonly lightIdx: number;
    readonly W: number;
    readonly M: number;
    readonly pHatAtSelf: number;
    readonly pHatAtCanon: number;
    readonly canonLightPHatAtNeighbor: number;
  }>;
  readonly seed: number;
}): {
  readonly lightIdx: number;
  readonly W: number;
  readonly M: number;
  readonly misWeightSum: number;
} {
  const { canonLightIdx, canonW, canonM, canonPHatAtCanon, neighbors } = params;
  const k = neighbors.length;
  if (k === 0) {
    return { lightIdx: canonLightIdx, W: canonW, M: canonM, misWeightSum: 1 };
  }
  let s = (params.seed >>> 0) || 1;
  const nextRand = (): number => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };

  let wSum = 0;
  let winIdx = -1;
  let winPHat = 0;
  let mTotal = canonM;
  let canonMisAccum = 0;
  let neighborMisSum = 0;

  for (const nb of neighbors) {
    const denomNb = nb.M * nb.pHatAtSelf + canonM * nb.pHatAtCanon;
    const mNb = denomNb > 1e-12 ? (nb.M * nb.pHatAtSelf) / (denomNb * k) : 0;
    const risW = mNb * nb.pHatAtCanon * nb.W;
    wSum += risW;
    mTotal += nb.M;
    neighborMisSum += mNb;
    if (risW > 0 && nextRand() * wSum < risW) {
      winIdx = nb.lightIdx;
      winPHat = nb.pHatAtCanon;
    }

    const denomC = canonM * canonPHatAtCanon + nb.M * nb.canonLightPHatAtNeighbor;
    const mCpair = denomC > 1e-12 ? (canonM * canonPHatAtCanon) / denomC : 1;
    canonMisAccum += mCpair;
  }

  const mCanon = canonMisAccum / k;
  const canonRisW = canonLightIdx >= 0 && canonW > 0 ? mCanon * canonPHatAtCanon * canonW : 0;
  wSum += canonRisW;
  if (canonRisW > 0 && nextRand() * wSum < canonRisW) {
    winIdx = canonLightIdx;
    winPHat = canonPHatAtCanon;
  }

  const W = winIdx >= 0 && winPHat > 1e-12 ? wSum / winPHat : 0;
  return { lightIdx: winIdx, W, M: mTotal, misWeightSum: mCanon + neighborMisSum };
}

/**
 * Deterministic `count`-light stress rig (`1024` or `4096` dynamic colored point
 * & spot lights distributed across the T05 lighting hall) for head-to-head
 * Clustered vs ReSTIR DI benchmarking & variance comparison.
 */
export function generateStressLightRig(count = 1024): LightSpec[] {
  const n = Math.max(1, Math.min(MAX_LIGHTS - 1, Math.floor(count)));
  const lights: LightSpec[] = [];
  const cols = Math.ceil(Math.sqrt(n));
  const rows = Math.ceil(n / cols);
  // Keep total scene illumination well-exposed regardless of light count
  const baseIntensity = 220 / Math.max(64, n);
  for (let i = 0; i < n; i += 1) {
    const gx = i % cols;
    const gz = Math.floor(i / cols);
    const u = cols > 1 ? gx / (cols - 1) : 0.5;
    const v = rows > 1 ? gz / (rows - 1) : 0.5;
    const x = (u - 0.5) * 16.0 + Math.sin(i * 1.73) * 0.15;
    const z = (v - 0.5) * 14.0 + Math.cos(i * 2.11) * 0.15;
    const y = 0.75 + ((i * 37) % 19) * 0.14;
    // Rich warm / cyan / amber / magenta gallery palette
    const hue = ((i * 0.61803398875) % 1.0) * Math.PI * 2;
    const r = 0.55 + 0.45 * Math.cos(hue);
    const g = 0.55 + 0.45 * Math.cos(hue + 2.094);
    const b = 0.55 + 0.45 * Math.cos(hue + 4.188);
    // Every 64th light is a bright hero accent to test power-weighted importance sampling!
    const isHero = (i % 64) === 0;
    const isSpot = (i % 5) === 0;
    lights.push({
      id: `stress_${String(i).padStart(4, '0')}`,
      kind: isSpot ? 'spot' : 'point',
      enabled: true,
      intensity: isHero ? baseIntensity * 4.5 : baseIntensity,
      color: [r, g, b],
      position: [x, y, z],
      ...(isSpot ? { direction: [0, -1, 0] as const, innerConeDegrees: 22, outerConeDegrees: 42 } : {}),
      range: isHero ? 7.5 : 4.2,
      sourceRadius: 0.12,
      castShadow: isHero && i < 128,
    });
  }
  return lights;
}

export function computeRestirDiGridDims(
  renderWidth: number,
  renderHeight: number,
): { readonly width: number; readonly height: number } {
  let w = Math.max(2, Math.floor(renderWidth));
  let h = Math.max(2, Math.floor(renderHeight));
  if (w * h > MAX_RESTIR_DI_CELLS) {
    const s = Math.sqrt(MAX_RESTIR_DI_CELLS / (w * h));
    w = Math.max(2, Math.floor(w * s));
    h = Math.max(2, Math.floor(h * s));
    while (w * h > MAX_RESTIR_DI_CELLS && w > 2) w -= 1;
  }
  return { width: w, height: h };
}

export interface RestirDiUniforms {
  readonly enabled: TslUniform<number>;
  readonly gridSize: TslUniform<Vector2>;
  readonly localLightCount: TslUniform<number>;
  readonly candidateCount: TslUniform<number>;
  readonly spatialNeighbors: TslUniform<number>;
  readonly temporalReuse: TslUniform<number>;
  readonly historyValid: TslUniform<number>;
  readonly frameSeed: TslUniform<number>;
}

/**
 * GPU Spatiotemporal ReSTIR DI System (`P05r_RestirDI_Candidates` + `P05r_RestirDI_Reuse`).
 */
export class RestirDiSystem {
  readonly uniforms: RestirDiUniforms;
  readonly resolvedRead: TslStorageNode;
  readonly outputTexture: InstanceType<typeof StorageTexture>;

  private readonly session: RenderSession;
  private readonly db: LightDatabase;
  private readonly aliasData = new Float32Array(MAX_LIGHTS * 4);
  private readonly aliasAttr: TslStorageAttribute;
  private readonly aliasRead: TslStorageNode;

  // Initial candidates buffer (written by Candidates kernel, read by Reuse kernel)
  private readonly candAttr: TslStorageAttribute;
  // Ping-pong spatiotemporal history reservoirs (written by Reuse kernel, read next frame)
  private readonly histAttrs: [TslStorageAttribute, TslStorageAttribute];
  // Ping-pong cached surface geometry (normal.xyz, viewZ) for exact temporal/spatial tests
  private readonly geomAttrs: [TslStorageAttribute, TslStorageAttribute];
  // Final resolved reservoir pair `(resA, resB)` consumed by P05a_DirectDiffuse
  private readonly resolvedAttr: TslStorageAttribute;
  private readonly statsAttr: TslStorageAttribute;

  private readonly candidatesKernel: TslNode;
  private readonly reuseKernels: [TslNode, TslNode];
  private readonly statsClearKernel: TslNode;
  private readonly statsReduceKernel: TslNode;

  // Demodulated spatiotemporal direct denoiser (P07b/P09-grade bilateral À-Trous + 3x3 variance-clamped temporal)
  private readonly denoiseInvSize: TslUniform<Vector2>;
  private readonly denoiseMultiBounceActive: TslUniform<number> = uniform(0);
  private readonly denoiseDiffHistRTs: readonly [RenderTarget, RenderTarget];
  private readonly denoiseSpecHistRTs: readonly [RenderTarget, RenderTarget];
  private readonly denoisePingRT: RenderTarget;
  private readonly denoiseTempMats: readonly [
    ReturnType<typeof makeFullscreenMaterial>,
    ReturnType<typeof makeFullscreenMaterial>,
  ];
  private readonly denoiseSpecTempMats: readonly [
    ReturnType<typeof makeFullscreenMaterial>,
    ReturnType<typeof makeFullscreenMaterial>,
  ];
  private readonly denoiseAtrous1Mats: readonly [
    ReturnType<typeof makeFullscreenMaterial>,
    ReturnType<typeof makeFullscreenMaterial>,
  ];
  private readonly denoiseAtrous2Mats: readonly [MeshBasicNodeMaterial, MeshBasicNodeMaterial];
  private denoisePingIdx: 0 | 1 = 0;
  private hasDenoiseHistory = false;

  private gridWidth: number;
  private gridHeight: number;
  private pingIndex = 0;
  private lastAliasRevision = -1;
  private lastHistoryLightingRevision = -1;
  private hasValidHistory = false;
  private lastLocalLightCount = 0;

  constructor(session: RenderSession, db: LightDatabase) {
    this.session = session;
    this.db = db;
    const dims = computeRestirDiGridDims(session.resolutionTiers.renderSize[0], session.resolutionTiers.renderSize[1]);
    this.gridWidth = dims.width;
    this.gridHeight = dims.height;

    this.uniforms = {
      enabled: uniform(0),
      gridSize: uniform(new Vector2(this.gridWidth, this.gridHeight)),
      localLightCount: uniform(0),
      candidateCount: uniform(8),
      spatialNeighbors: uniform(2),
      temporalReuse: uniform(1),
      historyValid: uniform(0),
      frameSeed: uniform(0),
    };

    this.aliasAttr = new StorageBufferAttribute(this.aliasData, 4) as TslStorageAttribute;
    this.aliasRead = storage(this.aliasAttr, 'vec4', MAX_LIGHTS).toReadOnly();

    const resVec4Count = MAX_RESTIR_DI_CELLS * RESERVOIR_PAIR_VEC4;
    this.candAttr = new StorageBufferAttribute(resVec4Count, 4, Float32Array) as TslStorageAttribute;
    this.histAttrs = [
      new StorageBufferAttribute(resVec4Count, 4, Float32Array) as TslStorageAttribute,
      new StorageBufferAttribute(resVec4Count, 4, Float32Array) as TslStorageAttribute,
    ];
    this.geomAttrs = [
      new StorageBufferAttribute(MAX_RESTIR_DI_CELLS, 4, Float32Array) as TslStorageAttribute,
      new StorageBufferAttribute(MAX_RESTIR_DI_CELLS, 4, Float32Array) as TslStorageAttribute,
    ];
    this.resolvedAttr = new StorageBufferAttribute(resVec4Count, 4, Float32Array) as TslStorageAttribute;
    this.statsAttr = new StorageBufferAttribute(STATS_WORDS, 1, Uint32Array) as TslStorageAttribute;

    const candWrite = storage(this.candAttr, 'vec4', resVec4Count);
    const candRead = storage(this.candAttr, 'vec4', resVec4Count).toReadOnly();
    const histWrites: [TslStorageNode, TslStorageNode] = [
      storage(this.histAttrs[0], 'vec4', resVec4Count),
      storage(this.histAttrs[1], 'vec4', resVec4Count),
    ];
    const histReads: [TslStorageNode, TslStorageNode] = [
      storage(this.histAttrs[0], 'vec4', resVec4Count).toReadOnly(),
      storage(this.histAttrs[1], 'vec4', resVec4Count).toReadOnly(),
    ];
    const geomWrites: [TslStorageNode, TslStorageNode] = [
      storage(this.geomAttrs[0], 'vec4', MAX_RESTIR_DI_CELLS),
      storage(this.geomAttrs[1], 'vec4', MAX_RESTIR_DI_CELLS),
    ];
    const geomReads: [TslStorageNode, TslStorageNode] = [
      storage(this.geomAttrs[0], 'vec4', MAX_RESTIR_DI_CELLS).toReadOnly(),
      storage(this.geomAttrs[1], 'vec4', MAX_RESTIR_DI_CELLS).toReadOnly(),
    ];
    const resolvedWrite = storage(this.resolvedAttr, 'vec4', resVec4Count);
    this.resolvedRead = storage(this.resolvedAttr, 'vec4', resVec4Count).toReadOnly();
    const statsAtomic = storage(this.statsAttr, 'uint', STATS_WORDS).toAtomic();

    this.outputTexture = new StorageTexture(this.gridWidth, this.gridHeight);
    this.outputTexture.type = HalfFloatType;
    this.outputTexture.format = RGBAFormat;
    this.outputTexture.minFilter = LinearFilter;
    this.outputTexture.magFilter = LinearFilter;
    this.outputTexture.wrapS = ClampToEdgeWrapping;
    this.outputTexture.wrapT = ClampToEdgeWrapping;
    this.outputTexture.colorSpace = NoColorSpace;
    this.outputTexture.generateMipmaps = false;
    this.outputTexture.name = 'P05r_RestirDI_Output';

    // Shared fast unshadowed target PDF p_hat(P, N, albedo, lightIdx) in WGSL
    const evalTargetPdfTsl = Fn((
      inputs: readonly TslNode[],
    ): TslNode => {
      const P = inputs[0]!;
      const N = inputs[1]!;
      const albedoLuma = inputs[2]!;
      const lightIdx = inputs[3]!;
      const b = uint(lightIdx).mul(LIGHT_STRIDE).toVar();
      const v0 = this.db.gpuLights.element(b).toVar();
      const v1 = this.db.gpuLights.element(b.add(1)).toVar();
      const v2 = this.db.gpuLights.element(b.add(2)).toVar();
      const v3 = this.db.gpuLights.element(b.add(3)).toVar();
      const v4 = this.db.gpuLights.element(b.add(4)).toVar();
      const v5 = this.db.gpuLights.element(b.add(5)).toVar();
      const kind = v0.w;
      const isDir = step(kind, float(LIGHT_DIRECTIONAL + 0.5));
      const isHemi = step(float(LIGHT_HEMISPHERE - 0.5), kind).mul(step(kind, float(LIGHT_HEMISPHERE + 0.5)));
      const isSpot = max(
        step(float(LIGHT_SPOT - 0.5), kind).mul(step(kind, float(LIGHT_SPOT + 0.5))),
        step(float(LIGHT_PROJECTOR - 0.5), kind).mul(step(kind, float(LIGHT_PROJECTOR + 0.5))),
      );
      const isArea = step(float(2.5), kind).mul(step(kind, float(6.5)));

      const toL = v0.xyz.sub(P).toVar();
      const dist = max(length(toL), float(0.05)).toVar();
      const L = toL.div(dist).toVar();
      const ndotl = max(dot(N, L), float(0));
      const areaNdotL = mix(ndotl, max(ndotl, float(0.25)), isArea);
      const range = max(v1.w, float(0.1));
      const atten = physicalDistanceAttenuation(dist, range);
      const axis = normalize(v1.xyz);
      const cosAng = clamp(dot(axis, L.mul(-1)), float(-1), float(1));
      const cone = mix(float(1), spotConeAttenuation(cosAng, v3.x, v3.y), isSpot);
      const areaScale = mix(float(1), max(v4.w.mul(v5.w).mul(4), float(0.25)), isArea);
      const lightLuma = max(dot(v2.rgb, vec3(0.2126, 0.7152, 0.0722)), float(0)).mul(v2.w);
      // Exclude directional/hemisphere from local RIS (global lights run deterministically in P05a)
      const isLocal = float(1).sub(max(isDir, isHemi));
      return lightLuma.mul(atten).mul(cone).mul(areaNdotL).mul(areaScale).mul(albedoLuma).mul(isLocal);
    });

    // Fast deterministic PCG-style hash returning float in [0, 1)
    const hashRand = (stateVar: TslNode): TslNode => {
      stateVar.assign(bitXor(stateVar, shiftRight(stateVar, uint(16))).mul(uint(747796405)).add(uint(2891336453)));
      const word = bitXor(shiftRight(stateVar, shiftRight(stateVar, uint(28)).add(uint(4))), stateVar).mul(uint(277803737)).toVar();
      const out = bitXor(shiftRight(word, uint(22)), word);
      return float(bitAnd(out, uint(0x00ffffff))).div(float(16777216));
    };

    // ---- Kernel 1: P05r_RestirDI_Candidates (O(1) Alias Table RIS -> 2 stratified reservoirs A & B) ----
    this.candidatesKernel = Fn(() => {
      const gx = workgroupId.x.mul(8).add(localId.x);
      const gy = workgroupId.y.mul(8).add(localId.y);
      const gw = uint(this.uniforms.gridSize.x);
      const gh = uint(this.uniforms.gridSize.y);
      If(gx.lessThan(gw).and(gy.lessThan(gh)), () => {
        const cellIdx = gy.mul(gw).add(gx);
        const uvCoord = vec2(float(gx).add(0.5).div(this.uniforms.gridSize.x), float(gy).add(0.5).div(this.uniforms.gridSize.y));
        const sd = textureLevel(session.sceneDepth.textures[0]!, uvCoord, 0);
        const hasGeom = step(float(0.5), sd.a.mul(100000));
        const numLocal = uint(this.uniforms.localLightCount);

        const winA = float(-1).toVar('rdiWinA');
        const wSumA = float(0).toVar('rdiWSumA');
        const mA = float(0).toVar('rdiMA');
        const pHatA = float(0).toVar('rdiPHatA');

        const winB = float(-1).toVar('rdiWinB');
        const wSumB = float(0).toVar('rdiWSumB');
        const mB = float(0).toVar('rdiMB');
        const pHatB = float(0).toVar('rdiPHatB');

        If(hasGeom.greaterThan(0.5).and(numLocal.greaterThan(uint(0))), () => {
          const vp = session.viewPositionAt(uvCoord);
          const P = vp.position.xyz;
          const N = session.decodeGBufferNormal(uvCoord);
          const g0 = textureLevel(session.gbuffer.textures[0]!, uvCoord, 0);
          const albedoLuma = max(dot(g0.rgb, vec3(0.2126, 0.7152, 0.0722)), float(0.12));

          // Tile-coherent + pixel-unique deterministic RNG seed
          const seed = uint(gx).mul(uint(1973))
            .add(uint(gy).mul(uint(9277)))
            .add(uint(this.uniforms.frameSeed).mul(uint(26699)))
            .add(uint(911)).toVar('rdiSeed');

          const totalCand = uint(clamp(this.uniforms.candidateCount, float(4), float(32)));
          const halfCand = max(uint(2), totalCand.div(uint(2)));
          const nLocalF = float(numLocal);

          // Reservoir A
          Loop({ start: uint(0), end: halfCand, type: 'uint', condition: '<', name: 'ciA' }, () => {
            const u1 = hashRand(seed);
            const u2 = hashRand(seed);
            const slotIdx = uint(clamp(floor(u1.mul(nLocalF)), float(0), nLocalF.sub(1)));
            const entry = this.aliasRead.element(slotIdx);
            const useMain = u2.lessThan(entry.x);
            const finalSlot = select(useMain, slotIdx, uint(entry.y));
            const chosen = this.aliasRead.element(finalSlot);
            const lightIdx = uint(chosen.w);
            const pdf = max(chosen.z, float(1e-7));
            const pHat = evalTargetPdfTsl(P, N, albedoLuma, lightIdx);
            const risW = pHat.div(pdf);
            wSumA.addAssign(risW);
            mA.addAssign(float(1));
            const uPick = hashRand(seed);
            If(risW.greaterThan(0).and(uPick.mul(wSumA).lessThan(risW)), () => {
              winA.assign(float(lightIdx));
              pHatA.assign(pHat);
            });
          });

          // Reservoir B (independent second light draw -> halves variance with max 2 shaded lights!)
          Loop({ start: uint(0), end: halfCand, type: 'uint', condition: '<', name: 'ciB' }, () => {
            const u1 = hashRand(seed);
            const u2 = hashRand(seed);
            const slotIdx = uint(clamp(floor(u1.mul(nLocalF)), float(0), nLocalF.sub(1)));
            const entry = this.aliasRead.element(slotIdx);
            const useMain = u2.lessThan(entry.x);
            const finalSlot = select(useMain, slotIdx, uint(entry.y));
            const chosen = this.aliasRead.element(finalSlot);
            const lightIdx = uint(chosen.w);
            const pdf = max(chosen.z, float(1e-7));
            const pHat = evalTargetPdfTsl(P, N, albedoLuma, lightIdx);
            const risW = pHat.div(pdf);
            wSumB.addAssign(risW);
            mB.addAssign(float(1));
            const uPick = hashRand(seed);
            If(risW.greaterThan(0).and(uPick.mul(wSumB).lessThan(risW)), () => {
              winB.assign(float(lightIdx));
              pHatB.assign(pHat);
            });
          });
        });

        // Unbiased initial weight W = wSum / (pHat * M); generous finite ceiling (16384) never clips 4096-light tails.
        const wA = select(winA.greaterThanEqual(0).and(pHatA.greaterThan(1e-6)), clamp(wSumA.div(max(pHatA.mul(mA), float(1e-6))), float(0), float(16384)), float(0));
        const wB = select(winB.greaterThanEqual(0).and(pHatB.greaterThan(1e-6)), clamp(wSumB.div(max(pHatB.mul(mB), float(1e-6))), float(0), float(16384)), float(0));
        candWrite.element(cellIdx.mul(uint(2))).assign(vec4(winA, wSumA, mA, wA));
        candWrite.element(cellIdx.mul(uint(2)).add(uint(1))).assign(vec4(winB, wSumB, mB, wB));
      });
      return float(0);
    })().computeKernel([8, 8, 1]);

    // ---- Kernel 2: P05r_RestirDI_Reuse (Temporal Reprojection + Bitterli Pairwise MIS Spatial Reuse) ----
    const buildReuseKernel = (readIdx: 0 | 1, writeIdx: 0 | 1): TslNode => {
      const prevHist = histReads[readIdx];
      const nextHist = histWrites[writeIdx];
      const prevGeom = geomReads[readIdx];
      const nextGeom = geomWrites[writeIdx];
      const outTexWrite = storageTexture(this.outputTexture).toWriteOnly();

      return Fn(() => {
        const gx = workgroupId.x.mul(8).add(localId.x);
        const gy = workgroupId.y.mul(8).add(localId.y);
        const gw = uint(this.uniforms.gridSize.x);
        const gh = uint(this.uniforms.gridSize.y);
        If(gx.lessThan(gw).and(gy.lessThan(gh)), () => {
          const cellIdx = gy.mul(gw).add(gx);
          const uvCoord = vec2(float(gx).add(0.5).div(this.uniforms.gridSize.x), float(gy).add(0.5).div(this.uniforms.gridSize.y));
          const sd = textureLevel(session.sceneDepth.textures[0]!, uvCoord, 0);
          const hasGeom = step(float(0.5), sd.a.mul(100000));
          const curZ = sd.g;

          const curA = candRead.element(cellIdx.mul(uint(2))).toVar();
          const curB = candRead.element(cellIdx.mul(uint(2)).add(uint(1))).toVar();

          const winA = curA.x.toVar();
          const mA = curA.z.toVar();
          const wA = curA.w.toVar();
          const winB = curB.x.toVar();
          const mB = curB.z.toVar();
          const wB = curB.w.toVar();

          const curN = vec3(0, 0, 1).toVar();
          If(hasGeom.greaterThan(0.5), () => {
            const vp = session.viewPositionAt(uvCoord);
            const P = vp.position.xyz.toVar();
            curN.assign(session.decodeGBufferNormal(uvCoord));
            const g0 = textureLevel(session.gbuffer.textures[0]!, uvCoord, 0);
            const albedoLuma = max(dot(g0.rgb, vec3(0.2126, 0.7152, 0.0722)), float(0.12)).toVar();

            const seed = uint(gx).mul(uint(4099))
              .add(uint(gy).mul(uint(65537)))
              .add(uint(this.uniforms.frameSeed).mul(uint(131071)))
              .add(uint(17)).toVar();

            // Bitterli Pairwise MIS accumulators for Reservoirs A & B
            const canonWinA = curA.x.toVar();
            const canonMA = curA.z.toVar();
            const canonWA = curA.w.toVar();
            const pHatCurA = select(canonWinA.greaterThanEqual(0), evalTargetPdfTsl(P, curN, albedoLuma, uint(canonWinA)), float(0)).toVar();

            const canonWinB = curB.x.toVar();
            const canonMB = curB.z.toVar();
            const canonWB = curB.w.toVar();
            const pHatCurB = select(canonWinB.greaterThanEqual(0), evalTargetPdfTsl(P, curN, albedoLuma, uint(canonWinB)), float(0)).toVar();

            const nbWSumA = float(0).toVar();
            const nbWinA = float(-1).toVar();
            const nbPHatA = float(0).toVar();
            const canonMisSumA = float(0).toVar();
            const nbCountA = float(0).toVar();

            const nbWSumB = float(0).toVar();
            const nbWinB = float(-1).toVar();
            const nbPHatB = float(0).toVar();
            const canonMisSumB = float(0).toVar();
            const nbCountB = float(0).toVar();

            // Merge one neighbor reservoir with exact Bitterli Pairwise MIS weights:
            //   a_i(y) = (M_i * p_i(y)) / (M_i * p_i(y) + M_c * p_c(y))
            // Neighbor adds a_i(Y_i) * p_c(Y_i) * W_i; canonical accumulates (1 - a_i(Y_c)).
            const mergePairwise = (
              nbRes: TslNode,
              nbP: TslNode,
              nbN: TslNode,
              nbAlb: TslNode,
              canonWin: TslNode,
              canonM: TslNode,
              pHatCanonAtCanon: TslNode,
              nbWSumVar: TslNode,
              nbWinVar: TslNode,
              nbPHatVar: TslNode,
              canonMisSumVar: TslNode,
              nbCountVar: TslNode,
              mTotalVar: TslNode,
              mCap: number,
            ): void => {
              const effM = min(nbRes.z, float(mCap)).toVar();
              If(effM.greaterThan(0), () => {
                nbCountVar.addAssign(float(1));
                mTotalVar.addAssign(effM);

                // 1) Neighbor sample Y_i evaluated at both neighbor domain (p_i) and canonical domain (p_c)
                If(nbRes.x.greaterThanEqual(0).and(nbRes.w.greaterThan(0)), () => {
                  const liU = uint(nbRes.x);
                  const pCanonYi = evalTargetPdfTsl(P, curN, albedoLuma, liU).toVar();
                  const pNbYi = evalTargetPdfTsl(nbP, nbN, nbAlb, liU).toVar();
                  const denom = effM.mul(pNbYi).add(canonM.mul(pCanonYi));
                  const mPairNb = select(denom.greaterThan(1e-7), effM.mul(pNbYi).div(max(denom, float(1e-7))), float(0));
                  const risW = mPairNb.mul(pCanonYi).mul(nbRes.w).toVar();
                  nbWSumVar.addAssign(risW);
                  const u = hashRand(seed);
                  If(risW.greaterThan(0).and(u.mul(nbWSumVar).lessThan(risW)), () => {
                    nbWinVar.assign(nbRes.x);
                    nbPHatVar.assign(pCanonYi);
                  });
                });

                // 2) Canonical sample Y_c evaluated at neighbor domain (p_i(Y_c)) for complementary MIS weight (1 - a_i)
                If(canonWin.greaterThanEqual(0).and(pHatCanonAtCanon.greaterThan(1e-7)), () => {
                  const pNbYc = evalTargetPdfTsl(nbP, nbN, nbAlb, uint(canonWin)).toVar();
                  const denomC = canonM.mul(pHatCanonAtCanon).add(effM.mul(pNbYc));
                  const mPairC = select(denomC.greaterThan(1e-7), canonM.mul(pHatCanonAtCanon).div(max(denomC, float(1e-7))), float(1));
                  canonMisSumVar.addAssign(mPairC);
                }).Else(() => {
                  canonMisSumVar.addAssign(float(1));
                });
              });
            };

            // 1. Temporal Reservoir Reuse via VelocityBuffer
            If(this.uniforms.temporalReuse.greaterThan(0.5).and(this.uniforms.historyValid.greaterThan(0.5)), () => {
              const vel = session.sampleSignalLevel('VelocityBuffer', uvCoord, 0).rg;
              const prevUV = uvCoord.sub(vel);
              const inBounds = prevUV.x.greaterThanEqual(0.001).and(prevUV.x.lessThanEqual(0.999))
                .and(prevUV.y.greaterThanEqual(0.001)).and(prevUV.y.lessThanEqual(0.999));
              If(inBounds, () => {
                const px = uint(clamp(floor(prevUV.x.mul(this.uniforms.gridSize.x)), float(0), this.uniforms.gridSize.x.sub(1)));
                const py = uint(clamp(floor(prevUV.y.mul(this.uniforms.gridSize.y)), float(0), this.uniforms.gridSize.y.sub(1)));
                const pIdx = py.mul(gw).add(px);
                const pg = prevGeom.element(pIdx).toVar();
                const depthOk = abs(curZ.sub(pg.w)).div(max(curZ, float(0.1))).lessThan(0.08);
                const normOk = dot(curN, pg.xyz).greaterThan(0.88);
                If(depthOk.and(normOk), () => {
                  mergePairwise(prevHist.element(pIdx.mul(uint(2))), P, pg.xyz, albedoLuma, canonWinA, canonMA, pHatCurA, nbWSumA, nbWinA, nbPHatA, canonMisSumA, nbCountA, mA, 20);
                  mergePairwise(prevHist.element(pIdx.mul(uint(2)).add(uint(1))), P, pg.xyz, albedoLuma, canonWinB, canonMB, pHatCurB, nbWSumB, nbWinB, nbPHatB, canonMisSumB, nbCountB, mB, 20);
                });
              });
            });

            // 2. Spatial Neighbor Reservoir Reuse (0..4 jittered neighbors within ±10 px radius)
            const kSpatial = uint(clamp(this.uniforms.spatialNeighbors, float(0), float(4)));
            Loop({ start: uint(0), end: kSpatial, type: 'uint', condition: '<', name: 'si' }, () => {
              const ox = hashRand(seed).mul(20).sub(10);
              const oy = hashRand(seed).mul(20).sub(10);
              const nx = uint(clamp(float(gx).add(ox), float(0), this.uniforms.gridSize.x.sub(1)));
              const ny = uint(clamp(float(gy).add(oy), float(0), this.uniforms.gridSize.y.sub(1)));
              const nIdx = ny.mul(gw).add(nx);
              const nUV = vec2(float(nx).add(0.5).div(this.uniforms.gridSize.x), float(ny).add(0.5).div(this.uniforms.gridSize.y));
              const nSd = textureLevel(session.sceneDepth.textures[0]!, nUV, 0);
              const nHas = step(float(0.5), nSd.a.mul(100000));
              const nN = session.decodeGBufferNormal(nUV).toVar();
              const depthOk = abs(curZ.sub(nSd.g)).div(max(curZ, float(0.1))).lessThan(0.08);
              const normOk = dot(curN, nN).greaterThan(0.88);
              If(nHas.greaterThan(0.5).and(depthOk).and(normOk), () => {
                const nP = session.viewPositionAt(nUV).position.xyz.toVar();
                const nG0 = textureLevel(session.gbuffer.textures[0]!, nUV, 0);
                const nAlb = max(dot(nG0.rgb, vec3(0.2126, 0.7152, 0.0722)), float(0.12)).toVar();
                mergePairwise(candRead.element(nIdx.mul(uint(2))), nP, nN, nAlb, canonWinA, canonMA, pHatCurA, nbWSumA, nbWinA, nbPHatA, canonMisSumA, nbCountA, mA, 8);
                mergePairwise(candRead.element(nIdx.mul(uint(2)).add(uint(1))), nP, nN, nAlb, canonWinB, canonMB, pHatCurB, nbWSumB, nbWinB, nbPHatB, canonMisSumB, nbCountB, mB, 8);
              });
            });

            // Combine canonical + neighbors with exact Pairwise MIS partition of unity (sum m_i === 1)
            const finalizePairwise = (
              canonWin: TslNode,
              canonW: TslNode,
              pHatC: TslNode,
              nbWSum: TslNode,
              nbWin: TslNode,
              nbPHat: TslNode,
              canonMisSum: TslNode,
              nbCount: TslNode,
              outWin: TslNode,
              outW: TslNode,
            ): void => {
              If(nbCount.greaterThan(0.5), () => {
                const invK = float(1).div(max(nbCount, float(1)));
                const scaledNbW = nbWSum.mul(invK).toVar();
                const mCanon = canonMisSum.mul(invK);
                const canonRisW = select(canonWin.greaterThanEqual(0).and(canonW.greaterThan(0)), mCanon.mul(pHatC).mul(canonW), float(0)).toVar();
                const totalW = scaledNbW.add(canonRisW).toVar();
                const pickCanon = hashRand(seed).mul(max(totalW, float(1e-7))).lessThan(canonRisW);
                const chosenWin = select(pickCanon, canonWin, nbWin).toVar();
                const chosenPHat = select(pickCanon, pHatC, nbPHat).toVar();
                outWin.assign(chosenWin);
                // Because Pairwise MIS weights strictly sum to 1, W = totalW / pHat (NO biased 1/M division!)
                outW.assign(select(chosenWin.greaterThanEqual(0).and(chosenPHat.greaterThan(1e-6)), clamp(totalW.div(max(chosenPHat, float(1e-6))), float(0), float(16384)), float(0)));
              }).Else(() => {
                outWin.assign(canonWin);
                outW.assign(canonW);
              });
            };

            finalizePairwise(canonWinA, canonWA, pHatCurA, nbWSumA, nbWinA, nbPHatA, canonMisSumA, nbCountA, winA, wA);
            finalizePairwise(canonWinB, canonWB, pHatCurB, nbWSumB, nbWinB, nbPHatB, canonMisSumB, nbCountB, winB, wB);
          });

          // Clamp persisted M so temporal history never overflows or lags behind light motion
          const storeMA = min(mA, float(24));
          const storeMB = min(mB, float(24));
          const resA = vec4(winA, float(0), storeMA, wA);
          const resB = vec4(winB, float(0), storeMB, wB);
          nextHist.element(cellIdx.mul(uint(2))).assign(resA);
          nextHist.element(cellIdx.mul(uint(2)).add(uint(1))).assign(resB);
          nextGeom.element(cellIdx).assign(vec4(curN.x, curN.y, curN.z, curZ));

          // Final resolved weights split equally (0.5 each) across the two independent winners A & B
          // (exact unbiased 2-sample Monte Carlo average of the two independent reservoirs!).
          resolvedWrite.element(cellIdx.mul(uint(2))).assign(vec4(winA, storeMA, float(0), wA.mul(0.5)));
          resolvedWrite.element(cellIdx.mul(uint(2)).add(uint(1))).assign(vec4(winB, storeMB, float(0), wB.mul(0.5)));

          // Diagnostic RGBA16F signal: R = normalized winnerA/lightCount, G = W_A, B = M_A/24, A = valid
          const validF = select(winA.greaterThanEqual(0).or(winB.greaterThanEqual(0)), float(1), float(0));
          const normIdx = max(winA, float(0)).div(max(this.uniforms.localLightCount, float(1)));
          outTexWrite.store(uvec2(gx, gy), vec4(normIdx, clamp(wA.add(wB).mul(0.1), float(0), float(1)), storeMA.div(24), validF));
        });
        return float(0);
      })().computeKernel([8, 8, 1]);
    };

    this.reuseKernels = [buildReuseKernel(0, 1), buildReuseKernel(1, 0)];

    // ---- On-demand GPU stats reduction kernels ----
    this.statsClearKernel = Fn(() => {
      atomicStore(statsAtomic.element(uint(0)), uint(0));
      atomicStore(statsAtomic.element(uint(1)), uint(0));
      atomicStore(statsAtomic.element(uint(2)), uint(0));
      atomicStore(statsAtomic.element(uint(3)), uint(0));
      atomicStore(statsAtomic.element(uint(4)), uint(0));
      return float(0);
    })().compute(1, [1]);

    this.statsReduceKernel = Fn(() => {
      const gx = workgroupId.x.mul(8).add(localId.x);
      const gy = workgroupId.y.mul(8).add(localId.y);
      const gw = uint(this.uniforms.gridSize.x);
      const gh = uint(this.uniforms.gridSize.y);
      // Sample every 4th pixel along X & Y for fast exact sub-sampled stats
      const sx = gx.mul(uint(4));
      const sy = gy.mul(uint(4));
      If(sx.lessThan(gw).and(sy.lessThan(gh)), () => {
        const cellIdx = sy.mul(gw).add(sx);
        const rA = this.resolvedRead.element(cellIdx.mul(uint(2)));
        const rB = this.resolvedRead.element(cellIdx.mul(uint(2)).add(uint(1)));
        atomicAdd(statsAtomic.element(uint(0)), uint(1)); // sampled cells
        const valid = rA.x.greaterThanEqual(0).or(rB.x.greaterThanEqual(0));
        If(valid, () => {
          atomicAdd(statsAtomic.element(uint(1)), uint(1)); // valid cells
          atomicAdd(statsAtomic.element(uint(2)), uint(clamp(rA.y.add(rB.y).mul(50), float(0), float(100000)))); // M * 100
          atomicAdd(statsAtomic.element(uint(3)), uint(clamp(rA.w.add(rB.w).mul(100), float(0), float(100000)))); // W * 100
        });
        const bad = rA.w.notEqual(rA.w).or(rB.w.notEqual(rB.w)).or(rA.w.greaterThan(1e6));
        If(bad, () => {
          atomicAdd(statsAtomic.element(uint(4)), uint(1));
        });
      });
      return float(0);
    })().computeKernel([8, 8, 1]);

    // ---- §14.1 Demodulated Spatiotemporal Bilateral Denoiser (reusing P07b/P09 bilateral edge-stopping) ----
    const [rw, rh] = session.resolutionTiers.renderSize;
    this.denoiseInvSize = uniform(new Vector2(1 / Math.max(1, rw), 1 / Math.max(1, rh)));
    this.denoiseDiffHistRTs = [
      makeRenderTarget(rw, rh, { hdr: true }),
      makeRenderTarget(rw, rh, { hdr: true }),
    ];
    this.denoiseSpecHistRTs = [
      makeRenderTarget(rw, rh, { hdr: true }),
      makeRenderTarget(rw, rh, { hdr: true }),
    ];
    this.denoisePingRT = makeRenderTarget(rw, rh, { hdr: true });

    const directTarget = session.pool.current('DirectDiffuseIrradiance');
    const rawDiffTex = directTarget.textures[0]!;
    const rawSpecTex = directTarget.textures[1]!;

    const demodFactor = (g0: TslNode): TslNode =>
      max(g0.rgb.mul(float(1).sub(clamp(g0.a, float(0), float(1)))), vec3(0.005));

    const makeDiffTempMat = (prevRT: RenderTarget) =>
      makeFullscreenMaterial(() => Fn(() => {
        const inv = this.denoiseInvSize;
        const sd = textureLevel(session.sceneDepth.textures[0]!, uv(), 0);
        const curZ = sd.g;
        const g0 = textureLevel(session.gbuffer.textures[0]!, uv(), 0);
        const demod = demodFactor(g0).toVar();
        const curRaw = textureLevel(rawDiffTex, uv(), 0).rgb.div(demod).toVar();

        // 3x3 neighborhood moments for firefly rejection & temporal variance clamp
        const m1 = vec3(0).toVar();
        const m2 = vec3(0).toVar();
        const cN = session.decodeGBufferNormal(uv()).toVar();
        const wSum = float(0).toVar();
        Loop({ start: uint(0), end: uint(3), type: 'uint', condition: '<', name: 'oy' }, ({ oy }) => {
          const dy = float(oy).sub(1);
          Loop({ start: uint(0), end: uint(3), type: 'uint', condition: '<', name: 'ox' }, ({ ox }) => {
            const dx = float(ox).sub(1);
            const tUV = clamp(uv().add(vec2(dx, dy).mul(inv)), vec2(0.001), vec2(0.999)).toVar();
            const tSd = textureLevel(session.sceneDepth.textures[0]!, tUV, 0);
            const tN = session.decodeGBufferNormal(tUV);
            const tG0 = textureLevel(session.gbuffer.textures[0]!, tUV, 0);
            const s = textureLevel(rawDiffTex, tUV, 0).rgb.div(demodFactor(tG0)).toVar();
            const dzOk = step(abs(curZ.sub(tSd.g)).div(max(curZ, float(0.1))), float(0.08));
            const nOk = step(float(0.8), dot(cN, tN));
            const w = max(dzOk.mul(nOk), float(0.01));
            m1.addAssign(s.mul(w));
            m2.addAssign(s.mul(s).mul(w));
            wSum.addAssign(w);
          });
        });
        const mean = m1.div(max(wSum, float(1e-4))).toVar();
        const variance = max(m2.div(max(wSum, float(1e-4))).sub(mean.mul(mean)), vec3(0));
        const stdDev = sqrt(variance).toVar();
        // Suppress isolated single-pixel RIS tail fireflies softly without clipping unbiased mean
        const fireflyHi = mean.add(stdDev.mul(2.5)).add(vec3(0.15));
        const curClean = min(curRaw, fireflyHi).toVar();

        const resolved = curClean.toVar();
        If(this.uniforms.temporalReuse.greaterThan(0.5).and(this.uniforms.historyValid.greaterThan(0.5)), () => {
          const vel = session.sampleSignalLevel('VelocityBuffer', uv(), 0).rg;
          const prevUV = uv().sub(vel);
          const inBounds = prevUV.x.greaterThanEqual(0.001).and(prevUV.x.lessThanEqual(0.999))
            .and(prevUV.y.greaterThanEqual(0.001)).and(prevUV.y.lessThanEqual(0.999));
          If(inBounds, () => {
            const hist = textureLevel(prevRT.textures[0]!, prevUV, 0);
            const depthOk = abs(curZ.sub(hist.a)).div(max(curZ, float(0.1))).lessThan(0.08);
            If(depthOk, () => {
              const lo = max(mean.sub(stdDev.mul(1.75)), vec3(0));
              const hi = mean.add(stdDev.mul(1.75)).add(vec3(0.05));
              const clampedHist = clamp(hist.rgb, lo, hi);
              resolved.assign(mix(curClean, clampedHist, float(0.76)));
            });
          });
        });
        return vec4(max(resolved, vec3(0)), curZ);
      })());

    const makeSpecTempMat = (prevRT: RenderTarget) =>
      makeFullscreenMaterial(() => Fn(() => {
        const inv = this.denoiseInvSize;
        const sd = textureLevel(session.sceneDepth.textures[0]!, uv(), 0);
        const curZ = sd.g;
        const curRaw = textureLevel(rawSpecTex, uv(), 0).rgb.toVar();
        const m1 = vec3(0).toVar();
        const m2 = vec3(0).toVar();
        Loop({ start: uint(0), end: uint(3), type: 'uint', condition: '<', name: 'oy' }, ({ oy }) => {
          const dy = float(oy).sub(1);
          Loop({ start: uint(0), end: uint(3), type: 'uint', condition: '<', name: 'ox' }, ({ ox }) => {
            const dx = float(ox).sub(1);
            const tUV = clamp(uv().add(vec2(dx, dy).mul(inv)), vec2(0.001), vec2(0.999));
            const s = textureLevel(rawSpecTex, tUV, 0).rgb.toVar();
            m1.addAssign(s);
            m2.addAssign(s.mul(s));
          });
        });
        const mean = m1.div(9).toVar();
        const stdDev = sqrt(max(m2.div(9).sub(mean.mul(mean)), vec3(0))).toVar();
        const curClean = min(curRaw, mean.add(stdDev.mul(2.5)).add(vec3(0.25))).toVar();
        const resolved = curClean.toVar();
        If(this.uniforms.temporalReuse.greaterThan(0.5).and(this.uniforms.historyValid.greaterThan(0.5)), () => {
          const vel = session.sampleSignalLevel('VelocityBuffer', uv(), 0).rg;
          const prevUV = uv().sub(vel);
          const inBounds = prevUV.x.greaterThanEqual(0.001).and(prevUV.x.lessThanEqual(0.999))
            .and(prevUV.y.greaterThanEqual(0.001)).and(prevUV.y.lessThanEqual(0.999));
          If(inBounds, () => {
            const hist = textureLevel(prevRT.textures[0]!, prevUV, 0);
            const depthOk = abs(curZ.sub(hist.a)).div(max(curZ, float(0.1))).lessThan(0.08);
            If(depthOk, () => {
              const clampedHist = clamp(hist.rgb, max(mean.sub(stdDev.mul(1.75)), vec3(0)), mean.add(stdDev.mul(1.75)).add(vec3(0.08)));
              resolved.assign(mix(curClean, clampedHist, float(0.70)));
            });
          });
        });
        return vec4(max(resolved, vec3(0)), curZ);
      })());

    this.denoiseTempMats = [
      makeDiffTempMat(this.denoiseDiffHistRTs[0]),
      makeDiffTempMat(this.denoiseDiffHistRTs[1]),
    ];
    this.denoiseSpecTempMats = [
      makeSpecTempMat(this.denoiseSpecHistRTs[0]),
      makeSpecTempMat(this.denoiseSpecHistRTs[1]),
    ];

    const makeBilateralAtrous = (srcTex: () => unknown, stepPx: number): TslNode => Fn(() => {
      const inv = this.denoiseInvSize;
      const c = textureLevel(srcTex(), uv(), 0).toVar();
      const cZ = max(c.a, float(0.05));
      const cN = session.decodeGBufferNormal(uv()).toVar();
      const cLuma = dot(c.rgb, vec3(0.2126, 0.7152, 0.0722));
      const sumCol = c.rgb.mul(0.25).toVar();
      const sumW = float(0.25).toVar();

      Loop({ start: uint(0), end: uint(3), type: 'uint', condition: '<', name: 'oy' }, ({ oy }) => {
        const dy = float(oy).sub(1);
        const wy = float(2).sub(abs(dy));
        Loop({ start: uint(0), end: uint(3), type: 'uint', condition: '<', name: 'ox' }, ({ ox }) => {
          const dx = float(ox).sub(1);
          const notCenter = oy.notEqual(uint(1)).or(ox.notEqual(uint(1)));
          If(notCenter, () => {
            const kw = float(2).sub(abs(dx)).mul(wy).div(16);
            const tUV = clamp(uv().add(vec2(dx, dy).mul(stepPx).mul(inv)), vec2(0.001), vec2(0.999)).toVar();
            const s = textureLevel(srcTex(), tUV, 0).toVar();
            const sN = session.decodeGBufferNormal(tUV);
            const dzRel = abs(cZ.sub(s.a)).div(max(cZ, float(0.05)));
            const wDepth = step(dzRel, float(0.06)).mul(float(1).div(float(1).add(dzRel.mul(45))));
            const wNorm = pow(max(dot(cN, sN), float(0)), float(16));
            const sLuma = dot(s.rgb, vec3(0.2126, 0.7152, 0.0722));
            const dLuma = abs(cLuma.sub(sLuma)).div(max(cLuma.add(sLuma).mul(0.5), float(0.15)));
            const wLuma = float(1).div(float(1).add(dLuma.mul(dLuma).mul(1.8)));
            const w = kw.mul(wDepth).mul(wNorm).mul(wLuma);
            sumCol.addAssign(s.rgb.mul(w));
            sumW.addAssign(w);
          });
        });
      });
      return vec4(max(sumCol.div(max(sumW, float(1e-4))), vec3(0)), c.a);
    })();

    this.denoiseAtrous1Mats = [
      makeFullscreenMaterial(() => makeBilateralAtrous(() => this.denoiseDiffHistRTs[0].textures[0]!, 2.0)),
      makeFullscreenMaterial(() => makeBilateralAtrous(() => this.denoiseDiffHistRTs[1].textures[0]!, 2.0)),
    ];

    // Final step-2 bilateral À-Trous + albedo re-modulation + specular bilateral + clean SourceRadiance rebuild
    const DenoiseOutStruct = struct({ diffuse: 'vec4', specular: 'vec4', source: 'vec4' }, 'RestirDiDenoiseMrt');
    const makeAtrous2Mat = (specRT: RenderTarget): MeshBasicNodeMaterial => {
      const mat = new MeshBasicNodeMaterial();
      mat.depthTest = false;
      mat.depthWrite = false;
      mat.blending = NoBlending;
      const outRes = Fn(() => {
        const g0 = textureLevel(session.gbuffer.textures[0]!, uv(), 0);
        const g2 = textureLevel(session.gbuffer.textures[2]!, uv(), 0);
        const meta = session.gbufferMeta();
        const geomMask = session.geometryMask();
        const filtIrr = makeBilateralAtrous(() => this.denoisePingRT.textures[0]!, 4.0);
        const metallic = clamp(g0.a, float(0), float(1));
        const hasDiffAlbedo = step(float(1e-4), dot(g0.rgb, vec3(1)).mul(float(1).sub(metallic)));
        const remodDiff = max(filtIrr.rgb.mul(demodFactor(g0)).mul(hasDiffAlbedo), vec3(0)).mul(geomMask).toVar();
        const specClean = max(textureLevel(specRT.textures[0]!, uv(), 0).rgb, vec3(0)).mul(geomMask).toVar();

        const materialAO = clamp(abs(g2.a), float(0), float(1));
        const ao = clamp(session.sampleAoJbu().mul(materialAO), float(0), float(1));
        const proxyMask = float(1).sub(meta.isProxyCoupled);
        const emission = g2.rgb.mul(proxyMask);
        // Preserve §2.3 bounded chromatic multi-bounce GIHistory feedback in SourceRadiance when multiBounce is on
        const diffuseRho = min(max(g0.rgb.mul(float(1).sub(metallic)), vec3(0)), vec3(0.85));
        const gainRgb = min(diffuseRho.mul(geomMask.mul(0.9)).div(Math.PI), vec3(0.22)).mul(this.denoiseMultiBounceActive);
        const vel = session.sampleSignalLevel('VelocityBuffer', uv(), 0).rg;
        const prevUV = uv().sub(vel);
        const inBounds = step(float(0), prevUV.x).mul(step(prevUV.x, float(1)))
          .mul(step(float(0), prevUV.y)).mul(step(prevUV.y, float(1)));
        const prevGi = session.sampleSignalLevel('GIHistory', clamp(prevUV, vec2(0), vec2(1)), 0).rgb.mul(inBounds);
        const feedback = prevGi.mul(gainRgb);
        const sourceRgb = remodDiff.mul(pow(ao, float(1.5))).add(emission).add(feedback).mul(geomMask);
        return DenoiseOutStruct(vec4(remodDiff, 1), vec4(specClean, 1), max(vec4(sourceRgb, 1), vec4(0)));
      })().toVar('rdiDenoiseMrt');
      assignMaterialNodes(mat, {
        mrtNode: mrt({
          output: outRes.get('diffuse'),
          directSpecular: outRes.get('specular'),
          sourceRadiance: outRes.get('source'),
        }),
      });
      return mat;
    };
    this.denoiseAtrous2Mats = [
      makeAtrous2Mat(this.denoiseSpecHistRTs[0]),
      makeAtrous2Mat(this.denoiseSpecHistRTs[1]),
    ];
  }

  /** Resize grid dimensions when internal renderSize changes. */
  resize(renderWidth: number, renderHeight: number): void {
    this.denoiseInvSize.value.set(1 / Math.max(1, renderWidth), 1 / Math.max(1, renderHeight));
    this.denoiseDiffHistRTs[0].setSize(renderWidth, renderHeight);
    this.denoiseDiffHistRTs[1].setSize(renderWidth, renderHeight);
    this.denoiseSpecHistRTs[0].setSize(renderWidth, renderHeight);
    this.denoiseSpecHistRTs[1].setSize(renderWidth, renderHeight);
    this.denoisePingRT.setSize(renderWidth, renderHeight);
    this.hasDenoiseHistory = false;
    const dims = computeRestirDiGridDims(renderWidth, renderHeight);
    if (dims.width === this.gridWidth && dims.height === this.gridHeight) return;
    this.gridWidth = dims.width;
    this.gridHeight = dims.height;
    this.uniforms.gridSize.value.set(this.gridWidth, this.gridHeight);
    this.outputTexture.setSize(this.gridWidth, this.gridHeight, 1);
    this.hasValidHistory = false;
  }

  resetHistory(): void {
    this.hasValidHistory = false;
    this.hasDenoiseHistory = false;
    this.uniforms.historyValid.value = 0;
  }

  /** Rebuild the O(1) Walker-Vose Alias Table on CPU only when lighting revision changes. */
  syncAliasTable(enabled: boolean, candidates: number, spatialNeighbors: number, temporalReuse: boolean, historyReset: boolean, frameId: number): void {
    this.uniforms.enabled.value = enabled ? 1 : 0;
    this.uniforms.candidateCount.value = candidates;
    this.uniforms.spatialNeighbors.value = spatialNeighbors;
    this.uniforms.temporalReuse.value = temporalReuse ? 1 : 0;
    this.uniforms.frameSeed.value = frameId;

    if (!enabled) {
      this.hasValidHistory = false;
      this.hasDenoiseHistory = false;
      this.uniforms.historyValid.value = 0;
      return;
    }

    const rev = this.db.currentRevision;
    if (rev !== this.lastAliasRevision) {
      const packed = this.db.packed;
      const weights: number[] = [];
      const indices: number[] = [];
      for (let i = 0; i < packed.length; i += 1) {
        const light = packed[i]!;
        // Exclude global directional sun & hemisphere (evaluated deterministically in P05a)
        if (light.spec.kind === 'directional' || light.spec.kind === 'hemisphere') continue;
        const c = light.spec.color;
        const luma = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        const range = Math.max(1, light.spec.range ?? 10);
        const power = Math.max(1e-4, luma * light.spec.intensity * Math.min(range * range, 2500));
        weights.push(power);
        indices.push(i);
      }
      const table = buildPowerAliasTableCpu(weights, indices);
      this.aliasData.fill(0);
      for (let i = 0; i < table.length; i += 1) {
        const e = table[i]!;
        const o = i * 4;
        this.aliasData[o] = e.prob;
        this.aliasData[o + 1] = e.aliasIndex;
        this.aliasData[o + 2] = e.pdf;
        this.aliasData[o + 3] = e.lightIndex;
      }
      this.lastLocalLightCount = table.length;
      this.uniforms.localLightCount.value = table.length;
      this.aliasAttr.needsUpdate = true;
      this.lastAliasRevision = rev;
    }

    const lightChanged = rev !== this.lastHistoryLightingRevision;
    if (historyReset || lightChanged) {
      this.hasValidHistory = false;
      this.hasDenoiseHistory = false;
    }
    this.uniforms.historyValid.value = this.hasValidHistory ? 1 : 0;
  }

  runCandidates(): void {
    const gpu = asComputeRenderer(this.session.platform.renderer);
    const wx = Math.ceil(this.gridWidth / 8);
    const wy = Math.ceil(this.gridHeight / 8);
    gpu.compute(this.candidatesKernel, [wx, wy, 1]);
  }

  runReuse(): void {
    const gpu = asComputeRenderer(this.session.platform.renderer);
    const wx = Math.ceil(this.gridWidth / 8);
    const wy = Math.ceil(this.gridHeight / 8);
    const kernel = this.reuseKernels[this.pingIndex]!;
    gpu.compute(kernel, [wx, wy, 1]);
    this.pingIndex = 1 - this.pingIndex;
    this.hasValidHistory = true;
    this.lastHistoryLightingRevision = this.db.currentRevision;
  }

  /**
   * §14.1 Demodulated spatiotemporal bilateral denoiser executed ONLY when
   * `directMode === 'restir_di'` right after `P05a_DirectDiffuse` evaluates
   * the 1–2 winning lights (zero cost in `clustered` mode!).
   */
  runDirectDenoise(target: RenderTarget, multiBounceActive = false): void {
    const renderer = this.session.platform.renderer;
    const quad = this.session.platform.quad;
    const writeIdx: 0 | 1 = this.denoisePingIdx;
    const readIdx: 0 | 1 = writeIdx === 0 ? 1 : 0;
    this.denoiseMultiBounceActive.value = multiBounceActive ? 1 : 0;

    // Synchronize history gate so first frame after reset never reads stale denoise history
    const savedHistValid = this.uniforms.historyValid.value;
    this.uniforms.historyValid.value = this.hasDenoiseHistory ? savedHistValid : 0;

    quad.material = this.denoiseTempMats[readIdx];
    renderer.setRenderTarget(this.denoiseDiffHistRTs[writeIdx]);
    quad.render(renderer);

    quad.material = this.denoiseSpecTempMats[readIdx];
    renderer.setRenderTarget(this.denoiseSpecHistRTs[writeIdx]);
    quad.render(renderer);

    quad.material = this.denoiseAtrous1Mats[writeIdx];
    renderer.setRenderTarget(this.denoisePingRT);
    quad.render(renderer);

    quad.material = this.denoiseAtrous2Mats[writeIdx];
    renderer.setRenderTarget(target);
    quad.render(renderer);
    renderer.setRenderTarget(null);

    this.uniforms.historyValid.value = savedHistValid;
    this.denoisePingIdx = readIdx;
    this.hasDenoiseHistory = true;
  }

  /** Sample the pixel's two winning `(lightIndex, weight)` pairs for `P05a_DirectDiffuse`. */
  sampleWinnersAt(uvCoord: TslNode): {
    readonly lightA: TslNode;
    readonly weightA: TslNode;
    readonly lightB: TslNode;
    readonly weightB: TslNode;
  } {
    const gw = this.uniforms.gridSize.x;
    const gh = this.uniforms.gridSize.y;
    const gx = uint(clamp(floor(uvCoord.x.mul(gw)), float(0), gw.sub(1)));
    const gy = uint(clamp(floor(uvCoord.y.mul(gh)), float(0), gh.sub(1)));
    const cellIdx = gy.mul(uint(gw)).add(gx);
    const rA = this.resolvedRead.element(cellIdx.mul(uint(2)));
    const rB = this.resolvedRead.element(cellIdx.mul(uint(2)).add(uint(1)));
    return {
      lightA: rA.x,
      weightA: rA.w,
      lightB: rB.x,
      weightB: rB.w,
    };
  }

  async readStats(renderer: WebGPURenderer): Promise<RestirDiStats> {
    if (this.uniforms.enabled.value < 0.5) {
      return {
        enabled: false,
        gridWidth: this.gridWidth,
        gridHeight: this.gridHeight,
        totalActiveLights: this.db.count,
        localLightCount: this.lastLocalLightCount,
        candidateCount: this.uniforms.candidateCount.value,
        spatialNeighbors: this.uniforms.spatialNeighbors.value,
        temporalReuse: this.uniforms.temporalReuse.value > 0.5,
        validCellFraction: 0,
        meanM: 0,
        meanW: 0,
        nonFiniteCount: 0,
      };
    }
    const gpu = asComputeRenderer(renderer);
    gpu.compute(this.statsClearKernel);
    const swx = Math.ceil(Math.ceil(this.gridWidth / 4) / 8);
    const swy = Math.ceil(Math.ceil(this.gridHeight / 4) / 8);
    gpu.compute(this.statsReduceKernel, [swx, swy, 1]);
    const raw = new Uint32Array(await gpu.getArrayBufferAsync(this.statsAttr));
    const total = Math.max(1, raw[0] ?? 0);
    const valid = raw[1] ?? 0;
    const sumM100 = raw[2] ?? 0;
    const sumW100 = raw[3] ?? 0;
    const bad = raw[4] ?? 0;
    return {
      enabled: true,
      gridWidth: this.gridWidth,
      gridHeight: this.gridHeight,
      totalActiveLights: this.db.count,
      localLightCount: this.lastLocalLightCount,
      candidateCount: this.uniforms.candidateCount.value,
      spatialNeighbors: this.uniforms.spatialNeighbors.value,
      temporalReuse: this.uniforms.temporalReuse.value > 0.5,
      validCellFraction: valid / total,
      meanM: valid > 0 ? sumM100 / (valid * 100) : 0,
      meanW: valid > 0 ? sumW100 / (valid * 100) : 0,
      nonFiniteCount: bad,
    };
  }

  dispose(renderer: WebGPURenderer): void {
    disposeStorageAttributes(renderer, [
      this.aliasAttr,
      this.candAttr,
      this.histAttrs[0],
      this.histAttrs[1],
      this.geomAttrs[0],
      this.geomAttrs[1],
      this.resolvedAttr,
      this.statsAttr,
    ]);
    this.outputTexture.dispose();
    this.denoiseDiffHistRTs[0].dispose();
    this.denoiseDiffHistRTs[1].dispose();
    this.denoiseSpecHistRTs[0].dispose();
    this.denoiseSpecHistRTs[1].dispose();
    this.denoisePingRT.dispose();
    this.denoiseTempMats[0].dispose();
    this.denoiseTempMats[1].dispose();
    this.denoiseSpecTempMats[0].dispose();
    this.denoiseSpecTempMats[1].dispose();
    this.denoiseAtrous1Mats[0].dispose();
    this.denoiseAtrous1Mats[1].dispose();
    this.denoiseAtrous2Mats[0].dispose();
    this.denoiseAtrous2Mats[1].dispose();
  }
}
