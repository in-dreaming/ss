/**
 * §11.3 — Screen-Space ReSTIR GI (`transport.backend = 'ss_restir'`, `P07j`–`P07l`).
 *
 * Pure screen-space spatiotemporal reservoir resampling indirect diffuse GI:
 *  - `P07j_ReSTIR_Candidates` (Compute): casts 1 long-range 7-level Min/Max
 *    ConservativeHiZ ray per half-res pixel along a cosine-weighted hemisphere
 *    (or defensive 50/50 RCPG coarse-RC guided mixture when `transport.rcGuiding`
 *    is enabled), honoring `missPolicy` (`zero_with_confidence` /
 *    `environment_fallback` / `registered_probe`) and building compact FP32
 *    world-space reservoirs `(hitPosWorld, W, hitRadiance, M, hitNormalWorld, ageFlags)`.
 *  - `P07k_ReSTIR_Temporal` (Compute): reprojects via `VelocityBuffer`, applies
 *    world-position / normal / depth compatibility rejection & dynamic lighting-
 *    revision invalidation, clamps temporal `M` by `transport.historyMaxFrames`,
 *    and merges via Solid-Angle Jacobian + Bitterli Pairwise MIS.
 *  - `P07l_ReSTIR_Spatial` (Compute): resamples `K = 4` spatially jittered
 *    neighbors with exact Solid-Angle Jacobian determinant correction and
 *    Bitterli Pairwise MIS, executes 1 fast Hi-Z screen visibility reconnection
 *    ray on neighbor-adopted winners (with WIS edge stability), and emits
 *    `restir:ResolvedGI` + signed `restir:ResolvedSH` into `P07a_Transport`.
 *
 * References:
 *  - Ouyang et al. (2021), "ReSTIR GI: Path Resampling for Real-Time Path Tracing", HPG
 *  - Bitterli (2022), "Pairwise MIS for ReSTIR"
 *  - Tokuyoshi (2024), "Weighted Importance Sampling Visibility Reuse", SIGGRAPH Talks
 */
import {
  ClampToEdgeWrapping,
  HalfFloatType,
  LinearFilter,
  NoColorSpace,
  RGBAFormat,
  Vector2,
  type WebGPURenderer,
} from 'three/webgpu';
import {
  Break,
  Fn,
  If,
  Loop,
  StorageBufferAttribute,
  StorageTexture,
  abs,
  asComputeRenderer,
  atan,
  atomicAdd,
  atomicStore,
  bitAnd,
  bitOr,
  bitXor,
  clamp,
  cos,
  cross,
  disposeStorageAttributes,
  dot,
  float,
  floor,
  fract,
  int,
  length,
  localId,
  max,
  min,
  mix,
  normalize,
  select,
  shiftRight,
  sin,
  sqrt,
  step,
  storage,
  storageTexture,
  textureLevel,
  uint,
  uniform,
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
import type { LocalSignal } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import { HIZ_EMPTY_MIN_Z } from '../reflection/hizPyramid.js';
import { MAX_HIZ_HIERARCHY_LEVEL } from '../reflection/ssrRayMarch.js';
import { sampleBlueNoiseR2Tsl } from '../reflection/stochasticSsr.js';
import { RC_CASCADES, cascadeAtlasLayout } from './radianceCascades.js';
import { RC_CASCADE_SIGNALS } from '../features/radianceCascadesFeature.js';

export const RESTIR_CANDIDATES_SIGNAL: LocalSignal = 'restir:Candidates';
export const RESTIR_TEMPORAL_SIGNAL: LocalSignal = 'restir:Temporal';
export const RESTIR_SPATIAL_SIGNAL: LocalSignal = 'restir:Spatial';

export const RESTIR_LOCAL_SIGNALS: readonly LocalSignal[] = [
  RESTIR_CANDIDATES_SIGNAL,
  RESTIR_TEMPORAL_SIGNAL,
  RESTIR_SPATIAL_SIGNAL,
];

/** Maximum cells backed by static storage buffers (`computeRestirGridDims` caps any >1440p viewport cleanly). */
export const MAX_RESTIR_CELLS = 1_048_576;
const RESERVOIR_VEC4_STRIDE = 3;
const GEOM_VEC4_STRIDE = 2;
const MAX_RESTIR_HIZ_STEPS = 48;
const MAX_VIS_HIZ_STEPS = 24;
const SPATIAL_NEIGHBOR_COUNT = 4;
const MAX_JACOBIAN = 4.0;
const RC_GUIDE_BINS = 16;

/**
 * Pure grid-dimension helper ensuring `width * height <= MAX_RESTIR_CELLS` at
 * EVERY resolution (1/2-res up through 2560×1440; aspect-preserving cap at 4K/8K
 * so storage buffers can NEVER overflow out of bounds).
 */
export function computeRestirGridDims(
  renderWidth: number,
  renderHeight: number,
): { readonly width: number; readonly height: number } {
  let w = Math.max(2, Math.ceil(renderWidth / 2));
  let h = Math.max(2, Math.ceil(renderHeight / 2));
  if (w * h > MAX_RESTIR_CELLS) {
    const scale = Math.sqrt(MAX_RESTIR_CELLS / (w * h));
    w = Math.max(2, Math.floor(w * scale));
    h = Math.max(2, Math.floor(h * scale));
    while (w * h > MAX_RESTIR_CELLS && w > 2) w -= 1;
  }
  return { width: w, height: h };
}

/**
 * Pure CPU oracle mapping a 3D shading-hemisphere azimuth bin `binIndex` (in
 * the screen-aligned tangent basis `(T, B, nView)`) to its geometrically matching
 * 2D screen-space `rc:Cascade0` angular bin (`+U = +X_view`, `+V = -Y_view`).
 * Eliminates the 90° floor/ceiling rotation and 180° back-wall Y-flip!
 */
export function projectHemisphereBinToRcScreenBinCpu(
  nView: Vec3Tuple,
  binIndex: number,
  binCount = RC_GUIDE_BINS,
): { readonly rcBin: number; readonly dirView: Vec3Tuple; readonly screenUVDir: readonly [number, number] } {
  const unit3 = (v: Vec3Tuple): Vec3Tuple => {
    const l = Math.hypot(v[0], v[1], v[2]);
    return l > 1e-8 ? [v[0] / l, v[1] / l, v[2] / l] : [0, 0, 1];
  };
  const n = unit3(nView);
  // Screen-aligned orthonormal tangent basis: align T with screen +X (or -Z on ±X side walls),
  // and B = cross(T, n) so on a front-facing back wall (0,0,1), T=(1,0,0) (+U) and B=(0,-1,0) (+V).
  const rawT: Vec3Tuple = Math.abs(n[0]) < 0.95
    ? [1 - n[0] * n[0], -n[0] * n[1], -n[0] * n[2]]
    : [-n[2] * (-n[0]), -n[2] * (-n[1]), -1 - n[2] * (-n[2])];
  const T = unit3(rawT);
  const B: Vec3Tuple = [
    T[1] * n[2] - T[2] * n[1],
    T[2] * n[0] - T[0] * n[2],
    T[0] * n[1] - T[1] * n[0],
  ];
  const phi = ((binIndex + 0.5) * Math.PI * 2) / binCount;
  const c = Math.cos(phi);
  const s = Math.sin(phi);
  const k = Math.SQRT1_2;
  const dirView = unit3([
    (T[0] * c + B[0] * s + n[0]) * k,
    (T[1] * c + B[1] * s + n[1]) * k,
    (T[2] * c + B[2] * s + n[2]) * k,
  ]);
  const du = dirView[0];
  const dv = -dirView[1]; // WebGPU +V points down = -Y_view
  const angle = Math.atan2(dv, du + (Math.abs(du) + Math.abs(dv) < 1e-5 ? 1e-5 : 0));
  const frac = ((angle / (Math.PI * 2)) % 1 + 1) % 1;
  const rcBin = Math.min(binCount - 1, Math.max(0, Math.floor(frac * binCount)));
  return { rcBin, dirView, screenUVDir: [du, dv] };
}

export type Vec3Tuple = readonly [number, number, number];

export interface RestirReservoirCpu {
  readonly hitPos: Vec3Tuple;
  readonly hitNormal: Vec3Tuple;
  readonly hitRadiance: Vec3Tuple;
  readonly W: number;
  readonly M: number;
  readonly age: number;
  readonly isDistant: boolean;
  readonly valid: boolean;
}

export interface RestirShadingPointCpu {
  readonly pos: Vec3Tuple;
  readonly normal: Vec3Tuple;
}

export interface SsRestirStats {
  readonly enabled: boolean;
  readonly gridWidth: number;
  readonly gridHeight: number;
  readonly activeCells: number;
  readonly validHitFraction: number;
  readonly meanM: number;
  readonly meanW: number;
  readonly meanGiLuma: number;
  readonly rcGuidingEnabled: boolean;
  readonly historyValid: boolean;
  readonly temporalCapM: number;
  readonly nonFiniteCount: number;
}

function dot3(a: Vec3Tuple, b: Vec3Tuple): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function sub3(a: Vec3Tuple, b: Vec3Tuple): Vec3Tuple {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function len3(v: Vec3Tuple): number {
  return Math.hypot(v[0], v[1], v[2]);
}

function luma3(c: Vec3Tuple): number {
  return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
}

/**
 * Pure CPU oracle: ReSTIR GI unshadowed target function `p_hat(q, x) = luma(L_x) * cos(theta_q) / pi`.
 * Rejects back-facing emitter surfaces (`cosPhi <= 0.02`) and below-horizon directions.
 */
export function restirTargetPdfCpu(
  q: RestirShadingPointCpu,
  hitPos: Vec3Tuple,
  hitNormal: Vec3Tuple,
  hitRadiance: Vec3Tuple,
  isDistant = false,
): number {
  const diff = sub3(hitPos, q.pos);
  const d = len3(diff);
  if (d <= 1e-5) return 0;
  const omega: Vec3Tuple = [diff[0] / d, diff[1] / d, diff[2] / d];
  const cosQ = dot3(q.normal, omega);
  if (cosQ <= 1e-4) return 0;
  if (!isDistant) {
    const cosX = dot3(hitNormal, [-omega[0], -omega[1], -omega[2]]);
    if (cosX <= 0.02) return 0;
  }
  return Math.max(0, luma3(hitRadiance)) * (cosQ / Math.PI);
}

/**
 * Pure CPU oracle: exact Solid-Angle Jacobian determinant `J_{r -> q} = d(omega_q) / d(omega_r)`:
 *   J_{r -> q} = (cosPhi_q / cosPhi_r) * (|P_x - P_r|^2 / |P_x - P_q|^2)
 * Clamped to `[0, maxJacobian]` and zeroed at grazing/backface singularities to
 * prevent high-curvature or near-contact energy explosion.
 */
export function restirSolidAngleJacobianCpu(
  qPos: Vec3Tuple,
  rPos: Vec3Tuple,
  hitPos: Vec3Tuple,
  hitNormal: Vec3Tuple,
  isDistant = false,
  maxJacobian = MAX_JACOBIAN,
): number {
  if (isDistant) return 1.0;
  const vQ = sub3(qPos, hitPos);
  const vR = sub3(rPos, hitPos);
  const dQ2 = dot3(vQ, vQ);
  const dR2 = dot3(vR, vR);
  if (dQ2 < 2.5e-3 || dR2 < 2.5e-3) return 0;
  const invDQ = 1 / Math.sqrt(dQ2);
  const invDR = 1 / Math.sqrt(dR2);
  const cosPhiQ = dot3(hitNormal, [vQ[0] * invDQ, vQ[1] * invDQ, vQ[2] * invDQ]);
  const cosPhiR = dot3(hitNormal, [vR[0] * invDR, vR[1] * invDR, vR[2] * invDR]);
  if (cosPhiQ <= 0.05 || cosPhiR <= 0.05) return 0;
  const j = (cosPhiQ * dR2) / (cosPhiR * dQ2);
  return Math.min(maxJacobian, Math.max(0, j));
}

/**
 * Pure CPU oracle: Bitterli 2022 Pairwise MIS + Solid-Angle Jacobian reservoir merge.
 * Preserves exact unbiasedness & white-furnace energy conservation (`E[I] === 1.0`)
 * across arbitrary `M_c`, `M_k`, Jacobians `J`, and invalid/rejected neighbors.
 */
export function restirPairwiseMisMergeCpu(
  q: RestirShadingPointCpu,
  center: RestirReservoirCpu,
  neighbors: ReadonlyArray<{ readonly shading: RestirShadingPointCpu; readonly reservoir: RestirReservoirCpu }>,
  rngSequence: readonly number[],
  maxM = 200,
): { readonly reservoir: RestirReservoirCpu; readonly selectedFromNeighbor: boolean } {
  const K = neighbors.length;
  const Mc = Math.max(0, center.M);
  const pCenterSelf = center.valid
    ? restirTargetPdfCpu(q, center.hitPos, center.hitNormal, center.hitRadiance, center.isDistant)
    : 0;

  if (K === 0) {
    return { reservoir: center, selectedFromNeighbor: false };
  }

  let wSum = 0;
  let winner: RestirReservoirCpu = center;
  let winnerPhat = pCenterSelf;
  let selectedFromNeighbor = false;
  let mCenterMis = 0;
  let totalM = Mc;
  const invK = 1 / K;

  for (let k = 0; k < K; k += 1) {
    const entry = neighbors[k]!;
    const rk = entry.reservoir;
    const Mk = Math.max(0, rk.M);

    // Check geometric compatibility (normal similarity)
    const normalAgree = dot3(q.normal, entry.shading.normal) > 0.82;
    if (!normalAgree || Mk <= 0) {
      mCenterMis += invK;
      continue;
    }

    totalM += Mk;

    // 1. Center sample's pairwise MIS term against neighbor k
    const pCAtK = center.valid
      ? restirTargetPdfCpu(entry.shading, center.hitPos, center.hitNormal, center.hitRadiance, center.isDistant)
      : 0;
    const jCtoK = center.valid
      ? restirSolidAngleJacobianCpu(entry.shading.pos, q.pos, center.hitPos, center.hitNormal, center.isDistant)
      : 0;
    const cNum = (Mc * invK) * pCenterSelf;
    const cDen = cNum + Mk * pCAtK * jCtoK;
    mCenterMis += invK * (cDen > 1e-8 ? cNum / cDen : 1);

    // 2. Neighbor k sample shifted into center q's solid-angle domain
    if (!rk.valid || rk.W <= 0) continue;
    const pKAtSelf = restirTargetPdfCpu(entry.shading, rk.hitPos, rk.hitNormal, rk.hitRadiance, rk.isDistant);
    const pKAtQ = restirTargetPdfCpu(q, rk.hitPos, rk.hitNormal, rk.hitRadiance, rk.isDistant);
    const jKtoQ = restirSolidAngleJacobianCpu(q.pos, entry.shading.pos, rk.hitPos, rk.hitNormal, rk.isDistant);
    if (pKAtQ <= 0 || jKtoQ <= 0) continue;

    const shiftedP = pKAtQ * jKtoQ;
    const kNum = Mk * pKAtSelf;
    const kDen = kNum + (Mc * invK) * shiftedP;
    const mK = kDen > 1e-8 ? invK * (kNum / kDen) : 0;
    const wK = mK * shiftedP * rk.W;

    if (wK > 0) {
      wSum += wK;
      const u = rngSequence[k] ?? 0.5;
      if (u * wSum < wK) {
        winner = rk;
        winnerPhat = pKAtQ;
        selectedFromNeighbor = true;
      }
    }
  }

  // Merge center sample with accumulated `mCenterMis`
  const wC = center.valid && center.W > 0 ? mCenterMis * pCenterSelf * center.W : 0;
  if (wC > 0) {
    wSum += wC;
    const uC = rngSequence[K] ?? 0.5;
    if (uC * wSum < wC) {
      winner = center;
      winnerPhat = pCenterSelf;
      selectedFromNeighbor = false;
    }
  }

  const finalW = winnerPhat > 1e-7 && wSum > 0 ? wSum / winnerPhat : 0;
  return {
    reservoir: {
      hitPos: winner.hitPos,
      hitNormal: winner.hitNormal,
      hitRadiance: winner.hitRadiance,
      W: finalW,
      M: Math.min(maxM, totalM),
      age: center.age,
      isDistant: winner.isDistant,
      valid: finalW > 0 && winner.valid,
    },
    selectedFromNeighbor,
  };
}

/**
 * Pure CPU oracle: RCPG-inspired defensive 50/50 mixture importance sampler over
 * a 16-bin coarse Radiance Cascade azimuth distribution.
 * Returns normalized direction in local tangent frame `(tx, ty, nz)` and exact
 * solid-angle PDF `p_mix(omega)` so `w0 = p_hat / p_mix` stays 100% unbiased.
 */
export function sampleRcGuidedHemisphereCpu(
  binLuminances: readonly number[],
  uAzimuth: number,
  uCosSq: number,
  guideWeight = 0.5,
): { readonly localDir: Vec3Tuple; readonly pdfOmega: number; readonly selectedBin: number } {
  const nBins = Math.max(1, binLuminances.length);
  let sumL = 0;
  for (let i = 0; i < nBins; i += 1) sumL += Math.max(0, binLuminances[i]!);

  const gW = sumL > 1e-6 ? Math.min(0.85, Math.max(0, guideWeight)) : 0;
  const u = Math.min(0.999999, Math.max(0, uAzimuth));

  // Build normalized defensive bin probabilities: P_bin(i) = (1 - gW)/N + gW * (L_i / sumL)
  const probs = new Array<number>(nBins);
  for (let i = 0; i < nBins; i += 1) {
    const rcP = sumL > 1e-6 ? Math.max(0, binLuminances[i]!) / sumL : 1 / nBins;
    probs[i] = (1 - gW) / nBins + gW * rcP;
  }

  // Invert discrete CDF
  let cdf = 0;
  let chosen = nBins - 1;
  let binFrac = 0.5;
  for (let i = 0; i < nBins; i += 1) {
    const nextCdf = cdf + probs[i]!;
    if (u <= nextCdf || i === nBins - 1) {
      chosen = i;
      binFrac = probs[i]! > 1e-8 ? Math.min(1, Math.max(0, (u - cdf) / probs[i]!)) : 0.5;
      break;
    }
    cdf = nextCdf;
  }

  // Uniform azimuth inside chosen sector `[chosen, chosen + 1) * (2*pi / N)`
  const sectorSpan = (2 * Math.PI) / nBins;
  const phi = (chosen + binFrac) * sectorSpan;
  const r2 = Math.min(0.9999, Math.max(0.0001, uCosSq));
  const sinTheta = Math.sqrt(r2);
  const cosTheta = Math.sqrt(Math.max(0, 1 - r2));

  // Exact solid-angle PDF:
  //   p(phi) = P_bin(chosen) / (2*pi / N) = P_bin(chosen) * N / (2*pi)
  //   p(theta) = 2 * cosTheta * sinTheta  -> divided by sinTheta gives `2 * cosTheta`
  //   p(omega) = p(phi) * 2 * cosTheta = (P_bin(chosen) * N) * (cosTheta / pi)
  const pdfOmega = probs[chosen]! * nBins * (cosTheta / Math.PI);

  return {
    localDir: [Math.cos(phi) * sinTheta, Math.sin(phi) * sinTheta, cosTheta],
    pdfOmega,
    selectedBin: chosen,
  };
}

/**
 * GPU owner of `P07j_ReSTIR_Candidates` / `P07k_ReSTIR_Temporal` / `P07l_ReSTIR_Spatial`.
 */
export class SsRestirSystem {
  readonly resolvedGiTexture: InstanceType<typeof StorageTexture>;
  readonly resolvedShTexture: InstanceType<typeof StorageTexture>;
  readonly uniforms: {
    readonly enabled: TslUniform<number>;
    readonly gridSize: TslUniform<Vector2>;
    readonly historyValid: TslUniform<number>;
    readonly temporalCapM: TslUniform<number>;
    readonly lightingChanged: TslUniform<number>;
    readonly missPolicy: TslUniform<number>;
    readonly strictOn: TslUniform<number>;
    readonly probeOn: TslUniform<number>;
    readonly rcGuidingOn: TslUniform<number>;
    readonly rcC0ProbeSize: TslUniform<Vector2>;
    readonly rcC0AtlasSize: TslUniform<Vector2>;
    readonly frameSeed: TslUniform<number>;
  };

  private readonly session: RenderSession;
  private readonly candAttr: TslStorageAttribute;
  private readonly histAttrA: TslStorageAttribute;
  private readonly histAttrB: TslStorageAttribute;
  private readonly geomAttrA: TslStorageAttribute;
  private readonly geomAttrB: TslStorageAttribute;
  private readonly statsAttr: TslStorageAttribute;

  private readonly candComputeA: TslNode;
  private readonly candComputeB: TslNode;
  private readonly temporalComputeAB: TslNode;
  private readonly temporalComputeBA: TslNode;
  private readonly spatialComputeB: TslNode;
  private readonly spatialComputeA: TslNode;
  private readonly statsResetCompute: TslNode;
  private readonly statsComputeB: TslNode;
  private readonly statsComputeA: TslNode;

  private gridW: number;
  private gridH: number;
  /** `parity === 0`: current writes into B (reads prev A). `parity === 1`: writes into A (reads prev B). */
  private parity = 0;
  private lastLightingRevision = -1;

  constructor(session: RenderSession) {
    this.session = session;
    const [rw, rh] = session.resolutionTiers.renderSize;
    const initDims = computeRestirGridDims(rw, rh);
    this.gridW = initDims.width;
    this.gridH = initDims.height;

    const makeTex = (name: string) => {
      const t = new StorageTexture(this.gridW, this.gridH);
      t.name = name;
      t.format = RGBAFormat;
      t.type = HalfFloatType;
      t.minFilter = LinearFilter;
      t.magFilter = LinearFilter;
      t.wrapS = ClampToEdgeWrapping;
      t.wrapT = ClampToEdgeWrapping;
      t.colorSpace = NoColorSpace;
      t.generateMipmaps = false;
      return t;
    };

    this.resolvedGiTexture = makeTex('SSReSTIR_ResolvedGI');
    this.resolvedShTexture = makeTex('SSReSTIR_ResolvedSH');

    const initC0 = cascadeAtlasLayout(rw, rh, RC_CASCADES[0]!);
    this.uniforms = {
      enabled: uniform(0),
      gridSize: uniform(new Vector2(this.gridW, this.gridH)),
      historyValid: uniform(0),
      temporalCapM: uniform(16),
      lightingChanged: uniform(0),
      missPolicy: uniform(0),
      strictOn: uniform(1),
      probeOn: uniform(0),
      rcGuidingOn: uniform(0),
      rcC0ProbeSize: uniform(new Vector2(initC0.probeWidth, initC0.probeHeight)),
      rcC0AtlasSize: uniform(new Vector2(initC0.atlasWidth, initC0.atlasHeight)),
      frameSeed: uniform(0),
    };

    session.registerUniforms({
      ssRestirEnabled: this.uniforms.enabled,
      ssRestirHistoryValid: this.uniforms.historyValid,
      ssRestirRcGuidingOn: this.uniforms.rcGuidingOn,
    });

    this.candAttr = new StorageBufferAttribute(new Float32Array(MAX_RESTIR_CELLS * RESERVOIR_VEC4_STRIDE * 4), 4);
    this.histAttrA = new StorageBufferAttribute(new Float32Array(MAX_RESTIR_CELLS * RESERVOIR_VEC4_STRIDE * 4), 4);
    this.histAttrB = new StorageBufferAttribute(new Float32Array(MAX_RESTIR_CELLS * RESERVOIR_VEC4_STRIDE * 4), 4);
    this.geomAttrA = new StorageBufferAttribute(new Float32Array(MAX_RESTIR_CELLS * GEOM_VEC4_STRIDE * 4), 4);
    this.geomAttrB = new StorageBufferAttribute(new Float32Array(MAX_RESTIR_CELLS * GEOM_VEC4_STRIDE * 4), 4);
    this.statsAttr = new StorageBufferAttribute(new Uint32Array(8), 1);

    const candWrite = storage(this.candAttr, 'vec4', MAX_RESTIR_CELLS * RESERVOIR_VEC4_STRIDE);
    const candRead = storage(this.candAttr, 'vec4', MAX_RESTIR_CELLS * RESERVOIR_VEC4_STRIDE).toReadOnly();
    const histWriteA = storage(this.histAttrA, 'vec4', MAX_RESTIR_CELLS * RESERVOIR_VEC4_STRIDE);
    const histReadA = storage(this.histAttrA, 'vec4', MAX_RESTIR_CELLS * RESERVOIR_VEC4_STRIDE).toReadOnly();
    const histWriteB = storage(this.histAttrB, 'vec4', MAX_RESTIR_CELLS * RESERVOIR_VEC4_STRIDE);
    const histReadB = storage(this.histAttrB, 'vec4', MAX_RESTIR_CELLS * RESERVOIR_VEC4_STRIDE).toReadOnly();
    const geomWriteA = storage(this.geomAttrA, 'vec4', MAX_RESTIR_CELLS * GEOM_VEC4_STRIDE);
    const geomReadA = storage(this.geomAttrA, 'vec4', MAX_RESTIR_CELLS * GEOM_VEC4_STRIDE).toReadOnly();
    const geomWriteB = storage(this.geomAttrB, 'vec4', MAX_RESTIR_CELLS * GEOM_VEC4_STRIDE);
    const geomReadB = storage(this.geomAttrB, 'vec4', MAX_RESTIR_CELLS * GEOM_VEC4_STRIDE).toReadOnly();
    const statsAtomic = storage(this.statsAttr, 'uint', 8).toAtomic();

    const giOutWrite = storageTexture(this.resolvedGiTexture).toWriteOnly();
    const shOutWrite = storageTexture(this.resolvedShTexture).toWriteOnly();

    const f = session.frameUniforms;
    const env = session.envState;
    const probes = session.reflectionProbes;
    const pyramid = session.hizPyramid;
    const sceneDepthTex = session.sceneDepth.textures[0]!;
    const u = this.uniforms;
    const luma = (rgb: TslNode) => dot(rgb, vec3(0.2126, 0.7152, 0.0722));

    const projectViewToUV = (posView: TslNode, posZ: TslNode): TslNode => {
      const ndcX = posView.x.div(max(posZ.mul(f.camTanHalfFov).mul(f.camAspect), float(1e-4)));
      const ndcY = posView.y.div(max(posZ.mul(f.camTanHalfFov), float(1e-4)));
      return vec2(ndcX.mul(0.5).add(0.5), float(0.5).sub(ndcY.mul(0.5))).add(f.jitter);
    };

    const viewPosAtUV = (sampleUV: TslNode, sd: TslNode): TslNode => {
      const unjit = sampleUV.sub(f.jitter);
      const ndc = vec2(unjit.x.mul(2).sub(1), float(1).sub(unjit.y.mul(2)));
      const z = max(sd.g, float(0.05));
      return vec3(
        ndc.x.mul(f.camTanHalfFov).mul(f.camAspect).mul(z),
        ndc.y.mul(f.camTanHalfFov).mul(z),
        z.negate(),
      );
    };

    // 32-bit PCG integer hash PRNG for RIS reservoir updates (zero sin-lattice correlation).
    const hash01 = (px: TslNode, py: TslNode, seed: TslNode, salt: number): TslNode => {
      const saltU32 = (Math.imul(salt | 0, 374761393) >>> 0);
      const s0 = bitOr(
        uint(px).mul(uint(1973))
          .add(uint(py).mul(uint(9277)))
          .add(uint(seed).mul(uint(26699)))
          .add(uint(saltU32)),
        uint(1),
      );
      const state = s0.mul(uint(747796405)).add(uint(2891336453));
      const shifted = shiftRight(state, shiftRight(state, uint(28)).add(uint(4)));
      const word = bitXor(shifted, state).mul(uint(277803737));
      const mixed = bitXor(shiftRight(word, uint(22)), word);
      return float(bitAnd(mixed, uint(0x00ffffff))).div(float(16777216.0));
    };

    // Exact target PDF `p_hat(q, x) = luma(L_x) * cosTheta_q / PI` with backface check.
    const evalTargetPdfTsl = (
      qPos: TslNode,
      qN: TslNode,
      hitPos: TslNode,
      hitN: TslNode,
      hitRad: TslNode,
      isDistant: TslNode,
    ): TslNode => {
      const diff = hitPos.sub(qPos);
      const d = length(diff);
      const omega = diff.div(max(d, float(1e-4)));
      const cosQ = max(dot(qN, omega), float(0));
      const cosX = dot(hitN, omega.negate());
      const frontOk = select(isDistant.greaterThan(0.5), float(1), step(float(0.02), cosX));
      return max(luma(hitRad), float(0))
        .mul(cosQ.div(Math.PI))
        .mul(frontOk)
        .mul(step(float(1e-4), d));
    };

    // Exact Solid-Angle Jacobian determinant `J_{r->q}` clamped to `[0, MAX_JACOBIAN]`.
    const evalJacobianTsl = (
      qPos: TslNode,
      rPos: TslNode,
      hitPos: TslNode,
      hitN: TslNode,
      isDistant: TslNode,
    ): TslNode => {
      const vQ = qPos.sub(hitPos);
      const vR = rPos.sub(hitPos);
      const dQ2 = dot(vQ, vQ);
      const dR2 = dot(vR, vR);
      const distOk = step(float(2.5e-3), dQ2).mul(step(float(2.5e-3), dR2));
      const cosPhiQ = dot(hitN, vQ.div(sqrt(max(dQ2, float(1e-5)))));
      const cosPhiR = dot(hitN, vR.div(sqrt(max(dR2, float(1e-5)))));
      const angleOk = step(float(0.05), cosPhiQ).mul(step(float(0.05), cosPhiR));
      const rawJ = cosPhiQ.mul(dR2).div(max(cosPhiR.mul(dQ2), float(1e-5)));
      const localJ = clamp(rawJ, float(0), float(MAX_JACOBIAN)).mul(distOk).mul(angleOk);
      return select(isDistant.greaterThan(0.5), float(1), localJ);
    };

    // Reusable 7-level Min/Max ConservativeHiZ screen ray tracer for candidate & visibility rays.
    const traceHiZRayTsl = (
      rayOriginView: TslNode,
      rayDirView: TslNode,
      maxDist: TslNode,
      maxSteps: number,
      stopBeforeEnd: number,
      startNView: TslNode,
    ) => {
      const hitFound = float(0).toVar('restirHitFound');
      const hitUVOut = vec2(0, 0).toVar('restirHitUV');
      const hitDistOut = float(0).toVar('restirHitDist');

      const z0 = max(rayOriginView.z.negate(), float(0.06));
      const safeDz = max(rayDirView.z, float(0.001));
      const tNear = max(z0.sub(0.08).div(safeDz), float(0.02));
      const segLen = select(rayDirView.z.greaterThan(0.001), min(maxDist, tNear), maxDist);
      const rayEnd = rayOriginView.add(rayDirView.mul(segLen));
      const z1 = max(rayEnd.z.negate(), float(0.06));

      const uv0 = projectViewToUV(rayOriginView, z0);
      const uv1 = projectViewToUV(rayEnd, z1);
      const duv = uv1.sub(uv0);
      const baseRes = max(f.resolution, vec2(1, 1));
      const maxBasePx = baseRes.sub(vec2(1, 1));
      const pixelLen = length(duv.mul(baseRes));

      If(pixelLen.greaterThan(1.5).and(segLen.greaterThan(0.04)), () => {
        const sMax = float(stopBeforeEnd).toVar('restirSMax');
        If(duv.x.greaterThan(1e-6), () => {
          sMax.assign(min(sMax, float(0.996).sub(uv0.x).div(duv.x)));
        }).ElseIf(duv.x.lessThan(-1e-6), () => {
          sMax.assign(min(sMax, float(0.004).sub(uv0.x).div(duv.x)));
        });
        If(duv.y.greaterThan(1e-6), () => {
          sMax.assign(min(sMax, float(0.996).sub(uv0.y).div(duv.y)));
        }).ElseIf(duv.y.lessThan(-1e-6), () => {
          sMax.assign(min(sMax, float(0.004).sub(uv0.y).div(duv.y)));
        });
        sMax.assign(clamp(sMax, float(0), float(stopBeforeEnd)));

        const invZ0 = float(1).div(z0);
        const invZ1 = float(1).div(z1);
        const dInvZ = invZ1.sub(invZ0);
        const zAtS = (sVal: TslNode): TslNode =>
          float(1).div(max(invZ0.add(dInvZ.mul(sVal)), float(1e-4)));

        const epsS = float(0.12).div(max(pixelLen, float(1)));
        const s = min(float(2.0).div(pixelLen), sMax.mul(0.5)).toVar('restirCurS');
        const level = int(2).toVar('restirMip');

        const m0Tex = pyramid.mipTexture(0);
        const m1Tex = pyramid.mipTexture(1);
        const m2Tex = pyramid.mipTexture(2);
        const m3Tex = pyramid.mipTexture(3);
        const m4Tex = pyramid.mipTexture(4);
        const m5Tex = pyramid.mipTexture(5);
        const mSizes = pyramid.mipSizeUniforms;

        Loop({ start: uint(0), end: uint(maxSteps), type: 'uint', condition: '<', name: 'rk' }, () => {
          If(s.greaterThanEqual(sMax).or(hitFound.greaterThan(0.5)), () => {
            Break();
          });

          const curUV = clamp(uv0.add(duv.mul(s)), vec2(0.001), vec2(0.999));
          const basePx = clamp(floor(curUV.mul(baseRes)), vec2(0, 0), maxBasePx);
          const cellSpan = float(1).toVar('rSpan');
          const mipCoord = basePx.toVar('rMipCoord');
          const cellMinZ = float(HIZ_EMPTY_MIN_Z).toVar('rMinZ');
          const cellMaxZ = float(0).toVar('rMaxZ');
          const cellGeom = float(0).toVar('rGeom');

          const fetchMip = (mipTex: unknown, mipSize: TslNode, spanVal: number): void => {
            const span = float(spanVal);
            const mc = floor(basePx.div(span));
            const fetchUV = clamp(mc.add(0.5).div(max(mipSize, vec2(1, 1))), vec2(0.0001), vec2(0.9999));
            const hz = textureLevel(mipTex, fetchUV, 0);
            cellSpan.assign(span);
            mipCoord.assign(mc);
            cellMinZ.assign(hz.g);
            cellMaxZ.assign(hz.b);
            cellGeom.assign(hz.a);
          };

          If(level.equal(int(0)), () => {
            const sd = textureLevel(sceneDepthTex, curUV, 0);
            const g = step(0.5, sd.a);
            cellSpan.assign(float(1));
            mipCoord.assign(basePx);
            cellMinZ.assign(mix(float(HIZ_EMPTY_MIN_Z), sd.g, g));
            cellMaxZ.assign(sd.g.mul(g));
            cellGeom.assign(g);
          }).ElseIf(level.equal(int(1)), () => {
            fetchMip(m0Tex, mSizes[0]!, 2);
          }).ElseIf(level.equal(int(2)), () => {
            fetchMip(m1Tex, mSizes[1]!, 4);
          }).ElseIf(level.equal(int(3)), () => {
            fetchMip(m2Tex, mSizes[2]!, 8);
          }).ElseIf(level.equal(int(4)), () => {
            fetchMip(m3Tex, mSizes[3]!, 16);
          }).ElseIf(level.equal(int(5)), () => {
            fetchMip(m4Tex, mSizes[4]!, 32);
          }).Else(() => {
            fetchMip(m5Tex, mSizes[5]!, 64);
          });

          const nextBX = select(duv.x.greaterThanEqual(0), mipCoord.x.add(1), mipCoord.x)
            .mul(cellSpan).div(baseRes.x);
          const nextBY = select(duv.y.greaterThanEqual(0), mipCoord.y.add(1), mipCoord.y)
            .mul(cellSpan).div(baseRes.y);
          const hasDx = abs(duv.x).greaterThan(1e-6);
          const hasDy = abs(duv.y).greaterThan(1e-6);
          const stepSx = select(hasDx, cellSpan.div(baseRes.x.mul(abs(duv.x))), float(1e6));
          const stepSy = select(hasDy, cellSpan.div(baseRes.y.mul(abs(duv.y))), float(1e6));
          const rawSx = select(hasDx, nextBX.sub(uv0.x).div(duv.x), float(1e6));
          const rawSy = select(hasDy, nextBY.sub(uv0.y).div(duv.y), float(1e6));
          const minAdv = s.add(float(1e-6));
          const sx = select(rawSx.greaterThan(minAdv), rawSx, rawSx.add(stepSx));
          const sy = select(rawSy.greaterThan(minAdv), rawSy, rawSy.add(stepSy));
          const sExitRaw = min(min(sx, sy), sMax);
          const sNext = min(max(sExitRaw, s).add(epsS), sMax);

          const zEnter = zAtS(s);
          const zExit = zAtS(sExitRaw);
          const zRayMin = min(zEnter, zExit);
          const zRayMax = max(zEnter, zExit);
          const backThickness = max(zRayMin.mul(0.035), float(0.12));

          const overlaps = cellGeom.greaterThan(0.5)
            .and(zRayMax.greaterThanEqual(cellMinZ.sub(0.01)))
            .and(zRayMin.lessThanEqual(cellMaxZ.add(backThickness)));

          If(overlaps, () => {
            If(level.greaterThan(int(0)), () => {
              level.subAssign(int(1));
            }).Else(() => {
              const invSurfZ = float(1).div(max(cellMinZ, float(1e-4)));
              const sCross = select(
                abs(dInvZ).greaterThan(1e-7),
                invSurfZ.sub(invZ0).div(dInvZ),
                s.add(sExitRaw).mul(0.5),
              );
              const sRef = clamp(sCross, s, max(s, sExitRaw));
              const candUV = clamp(uv0.add(duv.mul(sRef)), vec2(0.002), vec2(0.998));
              const candSd = textureLevel(sceneDepthTex, candUV, 0);
              const candPos = viewPosAtUV(candUV, candSd);
              const candN = session.decodeGBufferNormalLevel(candUV, 0);
              const toCand = candPos.sub(rayOriginView);
              const candDist = length(toCand);
              const samePlane = dot(candN, startNView).greaterThan(0.95)
                .and(abs(dot(toCand, startNView)).lessThan(0.04));
              If(samePlane.or(candDist.lessThan(0.05)).or(dot(candN, rayDirView).greaterThan(0.35)), () => {
                s.assign(sNext);
              }).Else(() => {
                hitFound.assign(1);
                hitUVOut.assign(candUV);
                hitDistOut.assign(candDist);
                Break();
              });
            });
          }).Else(() => {
            s.assign(sNext);
            level.assign(min(level.add(int(1)), int(MAX_HIZ_HIERARCHY_LEVEL)));
          });
        });
      });

      return { hitFound, hitUV: hitUVOut, hitDist: hitDistOut };
    };

    const c0TileCols = Math.ceil(Math.sqrt(RC_CASCADES[0]!.directions));
    const c0TileRows = Math.ceil(RC_CASCADES[0]!.directions / c0TileCols);

    // --- Pass 1: P07j_ReSTIR_Candidates ---
    const buildCandidatesCompute = (geomWrite: TslStorageNode) => Fn(() => {
      const gx = workgroupId.x.mul(uint(8)).add(localId.x);
      const gy = workgroupId.y.mul(uint(8)).add(localId.y);
      const wU = uint(u.gridSize.x);
      const hU = uint(u.gridSize.y);

      If(gx.lessThan(wU).and(gy.lessThan(hU)), () => {
        const idx = gy.mul(wU).add(gx);
        If(idx.lessThan(uint(MAX_RESTIR_CELLS)), () => {
        const rBase = idx.mul(uint(RESERVOIR_VEC4_STRIDE));
        const gBase = idx.mul(uint(GEOM_VEC4_STRIDE));

        const pxF = float(gx);
        const pyF = float(gy);
        const cellUV = vec2(pxF.add(0.5), pyF.add(0.5)).div(max(u.gridSize, vec2(1, 1)));
        const sd = textureLevel(sceneDepthTex, cellUV, 0);
        const geom = step(float(0.5), sd.a);
        const z = max(sd.g, float(0.05));
        const posView = viewPosAtUV(cellUV, sd);
        const nView = session.decodeGBufferNormalLevel(cellUV, 0);
        const posWorld = env.viewToWorldPos(posView);
        const nWorld = normalize(env.viewToWorldDir(nView));

        // Save current shading geometry for temporal & spatial compatibility tests
        geomWrite.element(gBase).assign(vec4(posWorld, z));
        geomWrite.element(gBase.add(uint(1))).assign(vec4(nWorld, geom));

        const outA = vec4(0, 0, 0, 0).toVar('candOutA');
        const outB = vec4(0, 0, 0, 0).toVar('candOutB');
        const outC = vec4(0, 0, 1, -1).toVar('candOutC');

        If(geom.greaterThan(0.5), () => {
          const xi = sampleBlueNoiseR2Tsl(session.blueNoise64, vec2(pxF, pyF), u.frameSeed);
          const u1 = clamp(xi.x, float(0.0002), float(0.9998));
          const u2 = clamp(xi.y, float(0.0002), float(0.9998));

          // §11.4 Screen-aligned orthonormal tangent basis matching
          // `projectHemisphereBinToRcScreenBinCpu`: T aligns with screen +X (or -Z on
          // ±X side walls) and B = cross(T, nView) aligns with screen +V on back walls.
          const tFromX = vec3(
            float(1).sub(nView.x.mul(nView.x)),
            nView.x.mul(nView.y).negate(),
            nView.x.mul(nView.z).negate(),
          );
          const tFromZ = vec3(
            nView.z.mul(nView.x),
            nView.z.mul(nView.y),
            float(-1).add(nView.z.mul(nView.z)),
          );
          const rawT = select(abs(nView.x).lessThan(0.95), tFromX, tFromZ);
          const tangent = rawT.div(max(length(rawT), float(1e-4)));
          const bitangent = cross(tangent, nView);

          // Sample either standard cosine-weighted hemisphere OR RCPG-inspired
          // 50/50 defensive mixture guided by coarse `rc:Cascade0` angular radiance.
          const rayDirView = vec3(nView).toVar('candRayDir');
          const pdfOmega = float(1 / Math.PI).toVar('candPdfOmega');

          If(u.rcGuidingOn.greaterThan(0.5), () => {
            const probeXY = clamp(
              floor(cellUV.mul(u.rcC0ProbeSize)),
              vec2(0, 0),
              max(u.rcC0ProbeSize.sub(vec2(1, 1)), vec2(0, 0)),
            );
            const sumL = float(0).toVar('rcGuideSum');
            const binWeights = [
              float(0).toVar(), float(0).toVar(), float(0).toVar(), float(0).toVar(),
              float(0).toVar(), float(0).toVar(), float(0).toVar(), float(0).toVar(),
              float(0).toVar(), float(0).toVar(), float(0).toVar(), float(0).toVar(),
              float(0).toVar(), float(0).toVar(), float(0).toVar(), float(0).toVar(),
            ];
            for (let b = 0; b < RC_GUIDE_BINS; b += 1) {
              // Project each 3D hemisphere azimuth bin `b` onto the 2D WebGPU screen UV
              // plane `(du = d.x, dv = -d.y)` and fetch its exact matching `rc:Cascade0` bin!
              const phiMid = ((b + 0.5) * Math.PI * 2) / RC_GUIDE_BINS;
              const dBin = tangent.mul(Math.cos(phiMid))
                .add(bitangent.mul(Math.sin(phiMid)))
                .add(nView);
              const du = dBin.x;
              const dv = dBin.y.negate();
              const safeDu = select(abs(du).add(abs(dv)).lessThan(1e-4), float(1e-4), du);
              const screenFrac = fract(atan(dv, safeDu).div(Math.PI * 2));
              const rcBin = clamp(floor(screenFrac.mul(RC_GUIDE_BINS)), float(0), float(RC_GUIDE_BINS - 1));
              const ty = floor(rcBin.div(c0TileCols));
              const tx = rcBin.sub(ty.mul(c0TileCols));
              const atlasUV = vec2(
                probeXY.x.mul(c0TileCols).add(tx).add(0.5),
                probeXY.y.mul(c0TileRows).add(ty).add(0.5),
              ).div(max(u.rcC0AtlasSize, vec2(1, 1)));
              const rcL = max(luma(session.sampleSignalLevel(RC_CASCADE_SIGNALS[0]!, atlasUV, 0).rgb), float(0));
              binWeights[b]!.assign(rcL);
              sumL.addAssign(rcL);
            }
            const gW = select(sumL.greaterThan(1e-5), float(0.5), float(0));
            const invSumL = float(1).div(max(sumL, float(1e-5)));
            const cdf = float(0).toVar('rcCdf');
            const chosenBin = float(RC_GUIDE_BINS - 1).toVar('rcChosen');
            const chosenProb = float(1 / RC_GUIDE_BINS).toVar('rcChosenP');
            const binFrac = float(0.5).toVar('rcBinFrac');
            const picked = float(0).toVar('rcPicked');
            for (let b = 0; b < RC_GUIDE_BINS; b += 1) {
              const pBin = float(1).sub(gW).div(RC_GUIDE_BINS).add(gW.mul(binWeights[b]!.mul(invSumL)));
              const nextCdf = cdf.add(pBin);
              If(picked.lessThan(0.5).and(u1.lessThanEqual(nextCdf)), () => {
                chosenBin.assign(float(b));
                chosenProb.assign(pBin);
                binFrac.assign(clamp(u1.sub(cdf).div(max(pBin, float(1e-6))), float(0), float(1)));
                picked.assign(1);
              });
              cdf.assign(nextCdf);
            }
            const phi = chosenBin.add(binFrac).mul((2 * Math.PI) / RC_GUIDE_BINS);
            const sinT = sqrt(u2);
            const cosT = sqrt(max(float(1).sub(u2), float(0.0001)));
            const dirV = normalize(
              tangent.mul(cos(phi).mul(sinT))
                .add(bitangent.mul(sin(phi).mul(sinT)))
                .add(nView.mul(cosT)),
            );
            rayDirView.assign(dirV);
            pdfOmega.assign(max(chosenProb.mul(RC_GUIDE_BINS).mul(cosT.div(Math.PI)), float(1e-4)));
          }).Else(() => {
            // Cosine-weighted hemisphere sampling: `pdf(omega) = cosTheta / PI`
            const phi = u1.mul(Math.PI * 2);
            const sinT = sqrt(u2);
            const cosT = sqrt(max(float(1).sub(u2), float(0.0001)));
            const dirV = normalize(
              tangent.mul(cos(phi).mul(sinT))
                .add(bitangent.mul(sin(phi).mul(sinT)))
                .add(nView.mul(cosT)),
            );
            rayDirView.assign(dirV);
            pdfOmega.assign(max(cosT.div(Math.PI), float(1e-4)));
          });

          const startOffset = max(z.mul(0.008), float(0.025));
          const rayStart = posView.add(nView.mul(startOffset));
          const maxDist = clamp(z.mul(2.5), float(6.0), float(28.0));
          const trace = traceHiZRayTsl(rayStart, rayDirView, maxDist, MAX_RESTIR_HIZ_STEPS, 1.0, nView);

          If(trace.hitFound.greaterThan(0.5), () => {
            const hUV = trace.hitUV;
            const hSd = textureLevel(sceneDepthTex, hUV, 0);
            const hPosView = viewPosAtUV(hUV, hSd);
            const hNView = session.decodeGBufferNormalLevel(hUV, 0);
            const hPosWorld = env.viewToWorldPos(hPosView);
            const hNWorld = normalize(env.viewToWorldDir(hNView));
            const baseRad = session.sampleSignalLevel('SourceRadiance', hUV, 0).rgb;
            // Mild 2-tap prefilter using SourceRadiance + mip0 (1/2 res) keeps total
            // compute stage sampled textures at 14 <= 16 (WebGPU baseline limit) while
            // suppressing single-texel fireflies without blurring color bleed.
            const mip0Rad = textureLevel(session.sourcePyramid.mipTargets[0]!.textures[0]!, hUV, 0).rgb;
            const hRad = max(mix(baseRad, mip0Rad, float(0.45)), vec3(0));
            const pHat = evalTargetPdfTsl(posWorld, nWorld, hPosWorld, hNWorld, hRad, float(0));
            const candW = select(
              pHat.greaterThan(1e-6),
              float(1).div(max(pdfOmega, float(1e-4))),
              float(0),
            );
            // Clamp initial weight against extreme near-grazing PDF division spikes
            const safeW = min(candW, float(12.0));
            outA.assign(vec4(hPosWorld, safeW));
            outB.assign(vec4(hRad, float(1)));
            outC.assign(vec4(hNWorld, float(0))); // age = 0, local hit (ageFlags >= 0)
          }).Else(() => {
            // Miss policy: strict_screen stays strictly zero (M=1, W=0 for unbiased averaging);
            // presentation may evaluate environment HDRI or local parallax probes.
            const allowed = float(1).sub(u.strictOn).mul(float(1).sub(f.strictMiss));
            const rayWorld = normalize(env.viewToWorldDir(rayDirView));
            const distHitPos = posWorld.add(rayWorld.mul(100.0));
            const distHitN = rayWorld.negate();

            const missRad = vec3(0, 0, 0).toVar('restirMissRad');
            const sharcAnswered = float(0).toVar('restirSharcHit');
            // §14.4 Arm D SHaRC World-Space Hash Radiance Cache: answer off-screen
            // miss rays first when enabled (strictly gated off in `strict_screen`).
            If(session.sharc.uniforms.enabled.mul(allowed).greaterThan(0.5), () => {
              const sh = session.sharc.queryMissRayTsl(posWorld, rayWorld);
              If(sh.hit.greaterThan(0.5), () => {
                missRad.assign(sh.radiance);
                sharcAnswered.assign(float(1));
              });
            });
            const envPolicy = step(float(0.5), u.missPolicy).mul(step(u.missPolicy, float(1.5)));
            If(sharcAnswered.lessThan(0.5), () => {
              If(envPolicy.mul(env.giMissFallbackOn).mul(allowed).greaterThan(0.5), () => {
                const envRaw = max(env.sampleEnvDirection(rayWorld).rgb.mul(env.envIntensity), vec3(0));
                missRad.assign(envRaw.div(vec3(1).add(envRaw.div(4))));
              });
              If(u.probeOn.mul(allowed).greaterThan(0.5), () => {
                const pcc = probes.evaluateParallaxProbesTsl(posWorld, rayWorld, float(1));
                const pr = max(pcc.radiance, vec3(0));
                missRad.assign(pr.div(vec3(1).add(pr.mul(0.25))));
              });
            });

            const missLuma = luma(missRad);
            const hasMiss = missLuma.greaterThan(1e-5);
            const missW = select(hasMiss, min(float(1).div(max(pdfOmega, float(1e-4))), float(12.0)), float(0));
            outA.assign(vec4(distHitPos, missW));
            outB.assign(vec4(missRad, float(1))); // M = 1 even on zero miss!
            // Encode distant flag in `.w`: +1000.0 + age for distant hit, -1.0 for zero miss
            outC.assign(vec4(distHitN, select(hasMiss, float(1000.0), float(-1.0))));
          });
        });

        candWrite.element(rBase).assign(outA);
        candWrite.element(rBase.add(uint(1))).assign(outB);
        candWrite.element(rBase.add(uint(2))).assign(outC);
        });
      });
    })().computeKernel([8, 8, 1]);

    // --- Pass 2: P07k_ReSTIR_Temporal ---
    const buildTemporalCompute = (
      histPrevRead: TslStorageNode,
      histCurrWrite: TslStorageNode,
      geomCurrRead: TslStorageNode,
      geomPrevRead: TslStorageNode,
    ) => Fn(() => {
      const gx = workgroupId.x.mul(uint(8)).add(localId.x);
      const gy = workgroupId.y.mul(uint(8)).add(localId.y);
      const wU = uint(u.gridSize.x);
      const hU = uint(u.gridSize.y);

      If(gx.lessThan(wU).and(gy.lessThan(hU)), () => {
        const idx = gy.mul(wU).add(gx);
        If(idx.lessThan(uint(MAX_RESTIR_CELLS)), () => {
        const rBase = idx.mul(uint(RESERVOIR_VEC4_STRIDE));
        const gBase = idx.mul(uint(GEOM_VEC4_STRIDE));

        const gCurr0 = geomCurrRead.element(gBase);
        const gCurr1 = geomCurrRead.element(gBase.add(uint(1)));
        const qPos = gCurr0.xyz;
        const qZ = gCurr0.w;
        const qN = gCurr1.xyz;
        const qValid = gCurr1.w;

        const cA = candRead.element(rBase);
        const cB = candRead.element(rBase.add(uint(1)));
        const cC = candRead.element(rBase.add(uint(2)));

        const outA = cA.toVar('tempOutA');
        const outB = cB.toVar('tempOutB');
        const outC = cC.toVar('tempOutC');

        const canReuse = qValid.greaterThan(0.5)
          .and(u.historyValid.greaterThan(0.5))
          .and(u.temporalCapM.greaterThan(0.5));

        If(canReuse, () => {
          const cellUV = vec2(float(gx).add(0.5), float(gy).add(0.5)).div(max(u.gridSize, vec2(1, 1)));
          const vel = session.sampleSignalLevel('VelocityBuffer', cellUV, 0).rg;
          const prevUV = cellUV.sub(vel);
          const inPrev = prevUV.x.greaterThanEqual(0.001)
            .and(prevUV.x.lessThanEqual(0.999))
            .and(prevUV.y.greaterThanEqual(0.001))
            .and(prevUV.y.lessThanEqual(0.999));

          If(inPrev, () => {
            const pCoord = clamp(floor(prevUV.mul(u.gridSize)), vec2(0, 0), max(u.gridSize.sub(vec2(1, 1)), vec2(0, 0)));
            const pIdx = uint(pCoord.y).mul(wU).add(uint(pCoord.x));
            const prBase = pIdx.mul(uint(RESERVOIR_VEC4_STRIDE));
            const pgBase = pIdx.mul(uint(GEOM_VEC4_STRIDE));

            const pg0 = geomPrevRead.element(pgBase);
            const pg1 = geomPrevRead.element(pgBase.add(uint(1)));
            const pPos = pg0.xyz;
            const pZ = pg0.w;
            const pN = pg1.xyz;
            const pGeom = pg1.w;

            const relDepth = abs(pZ.sub(qZ)).div(max(qZ, float(0.1)));
            const worldDist = length(pPos.sub(qPos));
            const normalDot = dot(qN, pN);
            const geomMatch = pGeom.greaterThan(0.5)
              .and(relDepth.lessThan(0.12))
              .and(worldDist.lessThan(max(qZ.mul(0.08), float(0.12))))
              .and(normalDot.greaterThan(0.88));

            If(geomMatch, () => {
              const pA = histPrevRead.element(prBase);
              const pB = histPrevRead.element(prBase.add(uint(1)));
              const pC = histPrevRead.element(prBase.add(uint(2)));

              // Dynamic lighting invalidation: drop temporal history weight aggressively on light edits
              const lightAtten = mix(float(1), float(0.15), u.lightingChanged);
              const prevM = min(pB.w.mul(lightAtten), u.temporalCapM);
              const candM = max(cB.w, float(1));

              const cDist = step(float(500), cC.w);
              const pDist = step(float(500), pC.w);
              const cValid = step(float(-0.5), cC.w).mul(step(float(1e-6), cA.w));
              const pValid = step(float(-0.5), pC.w).mul(step(float(1e-6), pA.w));

              const pHatC = evalTargetPdfTsl(qPos, qN, cA.xyz, cC.xyz, cB.rgb, cDist).mul(cValid);
              const pHatPAtQ = evalTargetPdfTsl(qPos, qN, pA.xyz, pC.xyz, pB.rgb, pDist).mul(pValid);
              const pHatPAtSelf = evalTargetPdfTsl(pPos, pN, pA.xyz, pC.xyz, pB.rgb, pDist).mul(pValid);
              const jPtoQ = evalJacobianTsl(qPos, pPos, pA.xyz, pC.xyz, pDist);
              const pHatCAtP = evalTargetPdfTsl(pPos, pN, cA.xyz, cC.xyz, cB.rgb, cDist).mul(cValid);
              const jCtoP = evalJacobianTsl(pPos, qPos, cA.xyz, cC.xyz, cDist);

              // Pairwise MIS between 1 candidate (M=candM) and 1 temporal history (M=prevM)
              const cNum = candM.mul(pHatC);
              const cDen = cNum.add(prevM.mul(pHatCAtP).mul(jCtoP));
              const mC = select(cDen.greaterThan(1e-7), cNum.div(cDen), float(1));

              const shiftedP = pHatPAtQ.mul(jPtoQ);
              const pNum = prevM.mul(pHatPAtSelf);
              const pDen = pNum.add(candM.mul(shiftedP));
              const mP = select(pDen.greaterThan(1e-7), pNum.div(pDen), float(0));

              const wC = mC.mul(pHatC).mul(cA.w).mul(cValid);
              const wP = mP.mul(shiftedP).mul(pA.w).mul(pValid);
              const wSum = wC.add(wP);
              const totalM = min(candM.add(prevM), max(u.temporalCapM, float(1)));

              const rand = hash01(float(gx), float(gy), u.frameSeed, 11);
              const pickPrev = wP.greaterThan(0).and(rand.mul(max(wSum, float(1e-7))).lessThan(wP));

              const winPos = select(pickPrev, pA.xyz, cA.xyz);
              const winRad = select(pickPrev, pB.rgb, cB.rgb);
              const winN = select(pickPrev, pC.xyz, cC.xyz);
              const winPhat = select(pickPrev, pHatPAtQ, pHatC);
              const winDist = select(pickPrev, pDist, cDist);
              const winValid = select(pickPrev, pValid, cValid);
              const nextW = select(
                winPhat.greaterThan(1e-7).and(wSum.greaterThan(0)),
                min(wSum.div(winPhat), float(20.0)),
                float(0),
              );
              const prevAge = max(select(pDist.greaterThan(0.5), pC.w.sub(1000), pC.w), float(0));
              const nextAge = min(prevAge.add(1), float(64));
              const packedAgeFlags = select(
                winValid.greaterThan(0.5),
                select(winDist.greaterThan(0.5), nextAge.add(1000), nextAge),
                float(-1),
              );

              outA.assign(vec4(winPos, nextW));
              outB.assign(vec4(winRad, totalM));
              outC.assign(vec4(winN, packedAgeFlags));
            });
          });
        });

        histCurrWrite.element(rBase).assign(outA);
        histCurrWrite.element(rBase.add(uint(1))).assign(outB);
        histCurrWrite.element(rBase.add(uint(2))).assign(outC);
        });
      });
    })().computeKernel([8, 8, 1]);

    // --- Pass 3: P07l_ReSTIR_Spatial + Hi-Z Visibility Reconnection + WIS ---
    const buildSpatialCompute = (
      histCurrRead: TslStorageNode,
      geomCurrRead: TslStorageNode,
    ) => Fn(() => {
      const gx = workgroupId.x.mul(uint(8)).add(localId.x);
      const gy = workgroupId.y.mul(uint(8)).add(localId.y);
      const wU = uint(u.gridSize.x);
      const hU = uint(u.gridSize.y);

      If(gx.lessThan(wU).and(gy.lessThan(hU)), () => {
        const idx = gy.mul(wU).add(gx);
        If(idx.lessThan(uint(MAX_RESTIR_CELLS)), () => {
        const rBase = idx.mul(uint(RESERVOIR_VEC4_STRIDE));
        const gBase = idx.mul(uint(GEOM_VEC4_STRIDE));

        const g0 = geomCurrRead.element(gBase);
        const g1 = geomCurrRead.element(gBase.add(uint(1)));
        const qPos = g0.xyz;
        const qZ = g0.w;
        const qN = g1.xyz;
        const qGeom = g1.w;

        const cA = histCurrRead.element(rBase);
        const cB = histCurrRead.element(rBase.add(uint(1)));
        const cC = histCurrRead.element(rBase.add(uint(2)));

        const outGi = vec4(0, 0, 0, 0).toVar('spatOutGi');
        const outSh = vec4(0, 0, 0, Math.PI / 2).toVar('spatOutSh');

        If(qGeom.greaterThan(0.5), () => {
          const pxF = float(gx);
          const pyF = float(gy);
          const cellUV = vec2(pxF.add(0.5), pyF.add(0.5)).div(max(u.gridSize, vec2(1, 1)));
          const cDist = step(float(500), cC.w);
          const cValid = step(float(-0.5), cC.w).mul(step(float(1e-6), cA.w));
          const cAge = max(select(cDist.greaterThan(0.5), cC.w.sub(1000), cC.w), float(0));
          const Mc = max(cB.w, float(1));
          const pCenterSelf = evalTargetPdfTsl(qPos, qN, cA.xyz, cC.xyz, cB.rgb, cDist).mul(cValid);

          const wSum = float(0).toVar('spWSum');
          const mCenterMis = float(0).toVar('spMCenter');
          const winPos = cA.xyz.toVar('spWinPos');
          const winRad = cB.rgb.toVar('spWinRad');
          const winN = cC.xyz.toVar('spWinN');
          const winPhat = pCenterSelf.toVar('spWinPhat');
          const winDist = cDist.toVar('spWinDist');
          const winValid = cValid.toVar('spWinValid');
          const fromNeighbor = float(0).toVar('spFromNb');

          // Adaptive spatial gather radius: wider on fresh/disoccluded pixels, tighter once converged
          const baseRadius = mix(float(16.0), float(8.0), clamp(cAge.div(12.0), float(0), float(1)));
          const rotBase = hash01(pxF, pyF, u.frameSeed, 23).mul(Math.PI * 2);
          const invK = float(1 / SPATIAL_NEIGHBOR_COUNT);
          const maxCoord = max(u.gridSize.sub(vec2(1, 1)), vec2(0, 0));

          for (let nbIdxVal = 0; nbIdxVal < SPATIAL_NEIGHBOR_COUNT; nbIdxVal += 1) {
            const kF = float(nbIdxVal);
            const angle = rotBase.add(float((nbIdxVal * Math.PI * 2) / SPATIAL_NEIGHBOR_COUNT));
            const radFrac = float(Math.sqrt((nbIdxVal + 0.5) / SPATIAL_NEIGHBOR_COUNT));
            const offset = vec2(cos(angle), sin(angle)).mul(baseRadius.mul(radFrac));
            const nbCoord = clamp(floor(vec2(pxF, pyF).add(offset).add(0.5)), vec2(0, 0), maxCoord);
            const nbIdx = uint(nbCoord.y).mul(wU).add(uint(nbCoord.x));
            const nrBase = nbIdx.mul(uint(RESERVOIR_VEC4_STRIDE));
            const ngBase = nbIdx.mul(uint(GEOM_VEC4_STRIDE));

            const ng0 = geomCurrRead.element(ngBase);
            const ng1 = geomCurrRead.element(ngBase.add(uint(1)));
            const rPos = ng0.xyz;
            const rZ = ng0.w;
            const rN = ng1.xyz;
            const rGeom = ng1.w;

            const relZ = abs(rZ.sub(qZ)).div(max(qZ, float(0.1)));
            const compat = rGeom.greaterThan(0.5)
              .and(relZ.lessThan(0.12))
              .and(dot(qN, rN).greaterThan(0.85));

            If(compat, () => {
              const nA = histCurrRead.element(nrBase);
              const nB = histCurrRead.element(nrBase.add(uint(1)));
              const nC = histCurrRead.element(nrBase.add(uint(2)));
              const Mk = max(nB.w, float(0));
              const nDist = step(float(500), nC.w);
              const nValid = step(float(-0.5), nC.w).mul(step(float(1e-6), nA.w));

              // Center sample pairwise MIS contribution
              const pCAtK = evalTargetPdfTsl(rPos, rN, cA.xyz, cC.xyz, cB.rgb, cDist).mul(cValid);
              const jCtoK = evalJacobianTsl(rPos, qPos, cA.xyz, cC.xyz, cDist);
              const cNum = Mc.mul(invK).mul(pCenterSelf);
              const cDen = cNum.add(Mk.mul(pCAtK).mul(jCtoK));
              mCenterMis.assign(mCenterMis.add(invK.mul(select(cDen.greaterThan(1e-7), cNum.div(cDen), float(1)))));

              // Neighbor k sample shifted into center q's domain
              const pKAtSelf = evalTargetPdfTsl(rPos, rN, nA.xyz, nC.xyz, nB.rgb, nDist).mul(nValid);
              const pKAtQ = evalTargetPdfTsl(qPos, qN, nA.xyz, nC.xyz, nB.rgb, nDist).mul(nValid);
              const jKtoQ = evalJacobianTsl(qPos, rPos, nA.xyz, nC.xyz, nDist);
              const shiftedP = pKAtQ.mul(jKtoQ);
              const kNum = Mk.mul(pKAtSelf);
              const kDen = kNum.add(Mc.mul(invK).mul(shiftedP));
              const mK = select(kDen.greaterThan(1e-7), invK.mul(kNum.div(kDen)), float(0));
              const wK = mK.mul(shiftedP).mul(nA.w).mul(nValid);

              If(wK.greaterThan(0), () => {
                wSum.assign(wSum.add(wK));
                const uRand = hash01(pxF.add(kF.mul(13)), pyF.add(kF.mul(7)), u.frameSeed, 41 + nbIdxVal * 7);
                If(uRand.mul(max(wSum, float(1e-7))).lessThan(wK), () => {
                  winPos.assign(nA.xyz);
                  winRad.assign(nB.rgb);
                  winN.assign(nC.xyz);
                  winPhat.assign(pKAtQ);
                  winDist.assign(nDist);
                  winValid.assign(nValid);
                  fromNeighbor.assign(1);
                });
              });
            }).Else(() => {
              mCenterMis.assign(mCenterMis.add(invK));
            });
          }

          // Merge center sample with exact accumulated Pairwise MIS weight `mCenterMis`
          const wC = mCenterMis.mul(pCenterSelf).mul(cA.w).mul(cValid);
          If(wC.greaterThan(0), () => {
            wSum.addAssign(wC);
            const uRandC = hash01(pxF, pyF, u.frameSeed, 67);
            If(uRandC.mul(max(wSum, float(1e-7))).lessThan(wC), () => {
              winPos.assign(cA.xyz);
              winRad.assign(cB.rgb);
              winN.assign(cC.xyz);
              winPhat.assign(pCenterSelf);
              winDist.assign(cDist);
              winValid.assign(cValid);
              fromNeighbor.assign(0);
            });
          });

          const finalW = select(
            winValid.greaterThan(0.5).and(winPhat.greaterThan(1e-7)).and(wSum.greaterThan(0)),
            min(wSum.div(winPhat), float(20.0)),
            float(0),
          ).toVar('spFinalW');

          // Hi-Z Screen Visibility Reconnection on neighbor-adopted local winners
          // (eliminates cross-wall spatial reuse leaks; Tokuyoshi WIS visibility stability).
          If(fromNeighbor.greaterThan(0.5).and(winDist.lessThan(0.5)).and(finalW.greaterThan(1e-5)), () => {
            const sdC = textureLevel(sceneDepthTex, cellUV, 0);
            const posViewC = viewPosAtUV(cellUV, sdC);
            const nViewC = session.decodeGBufferNormalLevel(cellUV, 0);
            const toWinWorld = winPos.sub(qPos);
            const winDist3D = length(toWinWorld);
            If(winDist3D.greaterThan(0.08), () => {
              const dirView = normalize(env.worldToViewDir(toWinWorld.div(winDist3D)));
              const visStart = posViewC.add(nViewC.mul(max(qZ.mul(0.01), float(0.03))));
              const visTrace = traceHiZRayTsl(
                visStart,
                dirView,
                winDist3D,
                MAX_VIS_HIZ_STEPS,
                0.88,
                nViewC,
              );
              // If an occluder sits strictly before `0.88 * winDist3D`, reject this neighbor sample
              If(visTrace.hitFound.greaterThan(0.5).and(visTrace.hitDist.lessThan(winDist3D.mul(0.86))), () => {
                finalW.assign(0);
              });
            });
          });

          // Evaluate final diffuse GI irradiance `L_x * (cosTheta_q / PI) * W` + gentle firefly knee
          const toHit = winPos.sub(qPos);
          const toHitLen = max(length(toHit), float(1e-4));
          const omegaW = toHit.div(toHitLen);
          const cosQ = max(dot(qN, omegaW), float(0));
          const rawGi = max(winRad.mul(cosQ.div(Math.PI)).mul(finalW), vec3(0));
          const peak = max(rawGi.r, max(rawGi.g, rawGi.b));
          const knee = float(2.5).add(max(peak.sub(2.5), float(0)).div(float(1).add(max(peak.sub(2.5), float(0)))));
          const giRgb = select(peak.greaterThan(2.5), rawGi.mul(knee.div(max(peak, float(1e-4)))), rawGi);

          const conf = clamp(select(winValid.greaterThan(0.5), float(1), float(0.5)), float(0), float(1));
          outGi.assign(vec4(giRgb, conf));

          // Emit signed view-space L1 direction for `P07e_RoughSpecular` compatibility
          const omegaView = normalize(env.worldToViewDir(omegaW));
          const nView = session.decodeGBufferNormalLevel(cellUV, 0);
          const tangDir = omegaView.sub(nView.mul(dot(omegaView, nView)));
          const tangLen = length(tangDir);
          const aniso = clamp(luma(giRgb).div(max(luma(giRgb).add(0.15), float(0.15))), float(0), float(0.85))
            .mul(step(float(1e-4), finalW));
          const l1Vec = select(
            tangLen.greaterThan(1e-4),
            tangDir.div(max(tangLen, float(1e-4))).mul(aniso),
            vec3(0, 0, 0),
          );
          const lobeWidth = float(1).sub(aniso).mul(Math.PI / 2);
          outSh.assign(vec4(l1Vec, lobeWidth));
        });

        giOutWrite.store(uvec2(gx, gy), outGi);
        shOutWrite.store(uvec2(gx, gy), outSh);
        });
      });
    })().computeKernel([8, 8, 1]);

    // On-demand parallel atomic GPU diagnostic reduction (ONLY dispatched inside `readStats()`)
    this.statsResetCompute = Fn(() => {
      const i = localId.x;
      If(i.lessThan(uint(8)), () => {
        atomicStore(statsAtomic.element(i), uint(0));
      });
    })().computeKernel([8, 1, 1]);

    const buildStatsCompute = (histCurrRead: TslStorageNode, geomCurrRead: TslStorageNode) => Fn(() => {
      const sx = workgroupId.x.mul(uint(8)).add(localId.x).mul(uint(4));
      const sy = workgroupId.y.mul(uint(8)).add(localId.y).mul(uint(4));
      const wU = uint(u.gridSize.x);
      const hU = uint(u.gridSize.y);

      If(sx.lessThan(wU).and(sy.lessThan(hU)), () => {
        const idx = sy.mul(wU).add(sx);
        If(idx.lessThan(uint(MAX_RESTIR_CELLS)), () => {
        const g1 = geomCurrRead.element(idx.mul(uint(GEOM_VEC4_STRIDE)).add(uint(1)));
        If(g1.w.greaterThan(0.5), () => {
          const rBase = idx.mul(uint(RESERVOIR_VEC4_STRIDE));
          const rA = histCurrRead.element(rBase);
          const rB = histCurrRead.element(rBase.add(uint(1)));
          const rC = histCurrRead.element(rBase.add(uint(2)));
          atomicAdd(statsAtomic.element(uint(0)), uint(1));
          const validHit = step(float(-0.5), rC.w).mul(step(float(1e-6), rA.w));
          atomicAdd(statsAtomic.element(uint(1)), uint(validHit));
          atomicAdd(statsAtomic.element(uint(2)), uint(clamp(rB.w.mul(100), float(0), float(100000))));
          atomicAdd(statsAtomic.element(uint(3)), uint(clamp(rA.w.mul(100), float(0), float(100000))));
          const giTex = textureLevel(
            this.resolvedGiTexture,
            vec2(float(sx).add(0.5), float(sy).add(0.5)).div(max(u.gridSize, vec2(1, 1))),
            0,
          );
          const lum = luma(giTex.rgb);
          const isFiniteOk = lum.greaterThanEqual(0).and(lum.lessThan(1e6));
          atomicAdd(
            statsAtomic.element(uint(4)),
            uint(select(isFiniteOk, clamp(lum.mul(1000), float(0), float(100000)), float(0))),
          );
          atomicAdd(statsAtomic.element(uint(5)), uint(select(isFiniteOk, float(0), float(1))));
        });
        });
      });
    })().computeKernel([8, 8, 1]);

    this.candComputeA = buildCandidatesCompute(geomWriteA);
    this.candComputeB = buildCandidatesCompute(geomWriteB);
    this.temporalComputeAB = buildTemporalCompute(histReadA, histWriteB, geomReadB, geomReadA);
    this.temporalComputeBA = buildTemporalCompute(histReadB, histWriteA, geomReadA, geomReadB);
    this.spatialComputeB = buildSpatialCompute(histReadB, geomReadB);
    this.spatialComputeA = buildSpatialCompute(histReadA, geomReadA);
    this.statsComputeB = buildStatsCompute(histReadB, geomReadB);
    this.statsComputeA = buildStatsCompute(histReadA, geomReadA);

    session.onResetHistory(() => {
      this.uniforms.historyValid.value = 0;
    });
  }

  syncFrame(
    frameIndex: number,
    historyReset: boolean,
    historyMaxFrames: number,
    missPolicyCode: number,
    strictOn: boolean,
    probeOn: boolean,
    rcGuidingOn: boolean,
  ): void {
    const lightingChanged = this.lastLightingRevision >= 0
      && this.session.lightingRevision !== this.lastLightingRevision;
    this.lastLightingRevision = this.session.lightingRevision;
    this.uniforms.lightingChanged.value = lightingChanged ? 1 : 0;
    if (historyReset) this.uniforms.historyValid.value = 0;
    this.uniforms.temporalCapM.value = Math.max(0, Math.min(32, Math.floor(historyMaxFrames)));
    this.uniforms.missPolicy.value = missPolicyCode;
    this.uniforms.strictOn.value = strictOn ? 1 : 0;
    this.uniforms.probeOn.value = probeOn ? 1 : 0;
    this.uniforms.rcGuidingOn.value = rcGuidingOn ? 1 : 0;
    this.uniforms.frameSeed.value = this.session.deterministicCapture
      ? this.session.frameUniforms.frame.value
      : frameIndex;
  }

  private dispatchDims(): [number, number, number] {
    return [
      Math.max(1, Math.ceil(this.gridW / 8)),
      Math.max(1, Math.ceil(this.gridH / 8)),
      1,
    ];
  }

  dispatchCandidates(): void {
    const renderer = asComputeRenderer(this.session.platform.renderer);
    // When `parity === 0`, current frame writes into bank B (and geometry B);
    // when `parity === 1`, current frame writes into bank A (and geometry A).
    renderer.compute(this.parity === 0 ? this.candComputeB : this.candComputeA, this.dispatchDims());
  }

  dispatchTemporal(): void {
    const renderer = asComputeRenderer(this.session.platform.renderer);
    renderer.compute(
      this.parity === 0 ? this.temporalComputeAB : this.temporalComputeBA,
      this.dispatchDims(),
    );
  }

  dispatchSpatial(): void {
    const renderer = asComputeRenderer(this.session.platform.renderer);
    renderer.compute(
      this.parity === 0 ? this.spatialComputeB : this.spatialComputeA,
      this.dispatchDims(),
    );
    // Mark history valid and flip ping-pong parity for the next frame
    this.uniforms.historyValid.value = 1;
    this.parity = 1 - this.parity;
  }

  async readStats(): Promise<SsRestirStats> {
    const renderer = asComputeRenderer(this.session.platform.renderer);
    // Latest completed frame sits in `1 - parity` (since `dispatchSpatial` already flipped parity)
    const lastBankIsB = this.parity === 1;
    const wgX = Math.max(1, Math.ceil(this.gridW / 32));
    const wgY = Math.max(1, Math.ceil(this.gridH / 32));
    renderer.compute(this.statsResetCompute, [1, 1, 1]);
    renderer.compute(lastBankIsB ? this.statsComputeB : this.statsComputeA, [wgX, wgY, 1]);
    const buf = await renderer.getArrayBufferAsync(this.statsAttr);
    const u32 = new Uint32Array(buf);
    const active = Math.max(0, u32[0] ?? 0);
    const hits = u32[1] ?? 0;
    const sumM = (u32[2] ?? 0) / 100;
    const sumW = (u32[3] ?? 0) / 100;
    const sumLuma = (u32[4] ?? 0) / 1000;
    const nonFin = u32[5] ?? 0;
    const denom = Math.max(1, active);
    return {
      enabled: this.uniforms.enabled.value > 0.5,
      gridWidth: this.gridW,
      gridHeight: this.gridH,
      activeCells: active,
      validHitFraction: active > 0 ? hits / denom : 0,
      meanM: active > 0 ? sumM / denom : 0,
      meanW: active > 0 ? sumW / denom : 0,
      meanGiLuma: active > 0 ? sumLuma / denom : 0,
      rcGuidingEnabled: this.uniforms.rcGuidingOn.value > 0.5,
      historyValid: this.uniforms.historyValid.value > 0.5,
      temporalCapM: this.uniforms.temporalCapM.value,
      nonFiniteCount: nonFin,
    };
  }

  resize(renderWidth: number, renderHeight: number): void {
    const { width: w, height: h } = computeRestirGridDims(renderWidth, renderHeight);
    const c0 = cascadeAtlasLayout(renderWidth, renderHeight, RC_CASCADES[0]!);
    this.uniforms.rcC0ProbeSize.value.set(c0.probeWidth, c0.probeHeight);
    this.uniforms.rcC0AtlasSize.value.set(c0.atlasWidth, c0.atlasHeight);
    if (w === this.gridW && h === this.gridH) return;
    this.gridW = w;
    this.gridH = h;
    this.uniforms.gridSize.value.set(w, h);
    this.uniforms.historyValid.value = 0;
    this.resolvedGiTexture.setSize(w, h, 1);
    this.resolvedShTexture.setSize(w, h, 1);
  }

  dispose(renderer?: WebGPURenderer): void {
    this.resolvedGiTexture.dispose();
    this.resolvedShTexture.dispose();
    disposeStorageAttributes(renderer ?? this.session.platform.renderer, [
      this.candAttr,
      this.histAttrA,
      this.histAttrB,
      this.geomAttrA,
      this.geomAttrB,
      this.statsAttr,
    ]);
  }
}
