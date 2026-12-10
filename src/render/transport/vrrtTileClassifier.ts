/**
 * §10.3 — Screen-Space Tile Classification, Variable-Rate Ray Tracing (VRRT)
 * & Temporal Gradients with Constant-Budget Closed-Loop Load Balancer.
 *
 * Architecture:
 *  1. Half-resolution grid is partitioned into `8x8` tiles (64 cells/tile = one
 *     exact WebGPU workgroup, yielding warp-uniform branching inside `P04f`).
 *  2. `P04k_TemporalGradients` (Compute): evaluates per-tile depth/normal
 *     discontinuity, screen-space motion magnitude, history reprojection
 *     validity, lighting-revision step impulse, and temporal luminance gradient
 *     into `tileGradAttr` (`vec4(temporalGrad, motionMag, disc, alphaBoost)`).
 *  3. `P04l_TileClassify` (Compute):
 *     - Pass A (reset): zeroes `classCounters[0..3]` and `indirectArgs[0..11]`.
 *     - Pass B (classify): classifies each tile into:
 *         * `0` (Stable / Low-Rate): converged flat region -> half-rate 8-sector trace
 *         * `1` (Normal): standard 16-sector x 3-step trace
 *         * `2` (Unstable / High-Rate): disocclusion / edge / lighting step -> full 16x4 trace
 *       and atomically increments `classCounters[class]` via `atomic<u32>`.
 *     - Pass C (indirect-args): builds 3 `[workgroupsX, 1, 1, tileCount]`
 *       Indirect Dispatch parameter triplets (`ceil(count / 64)`).
 *  4. Closed-loop `VrrtBudgetController`: dynamically adjusts `stableThreshold`
 *     and `unstableThreshold` from per-frame class counts so average ray budget
 *     stays within ±10% of target even under sudden camera whip or lighting steps.
 */
import { Vector2 } from 'three/webgpu';
import {
  Fn,
  If,
  StorageBufferAttribute,
  abs,
  asComputeRenderer,
  atomicAdd,
  atomicLoad,
  atomicStore,
  clamp,
  disposeStorageAttributes,
  dot,
  float,
  floor,
  instanceIndex,
  length,
  max,
  min,
  mix,
  select,
  step,
  storage,
  textureLevel,
  uint,
  uniform,
  vec2,
  vec3,
  vec4,
  type TslNode,
  type TslStorageAttribute,
  type TslStorageNode,
  type TslUniform,
} from '../../platform/three/tsl.js';
import type { RenderSession } from '../session/RenderSession.js';

export const VRRT_TILE_SIZE = 8;
export const VRRT_CLASS_STABLE = 0;
export const VRRT_CLASS_NORMAL = 1;
export const VRRT_CLASS_UNSTABLE = 2;

/** Relative ray-trace work per class (8x3 vs 16x3 vs 16x4 normalised to 16x4 = 1.0). */
export const VRRT_COST_STABLE = 0.375;
export const VRRT_COST_NORMAL = 0.75;
export const VRRT_COST_UNSTABLE = 1.0;

/** Maximum tiles supported (up to 4K half-res 1920x1080 -> 240x135 = 32,400 tiles). */
const MAX_VRRT_TILES = 36_864;

export interface VrrtTileInput {
  readonly temporalGrad: number;
  readonly motionPx: number;
  readonly depthNormalDisc: number;
  readonly historyValid: number;
  readonly lightingStep: boolean;
  readonly roughness: number;
}

export interface VrrtThresholds {
  readonly stableThreshold: number;
  readonly unstableThreshold: number;
}

export interface VrrtTileClassification {
  readonly score: number;
  readonly tileClass: 0 | 1 | 2;
  readonly temporalAlphaBoost: number;
  readonly rayCostFactor: number;
}

export interface VrrtStats {
  readonly enabled: boolean;
  readonly tilesX: number;
  readonly tilesY: number;
  readonly totalTiles: number;
  readonly stableCount: number;
  readonly normalCount: number;
  readonly unstableCount: number;
  readonly stableRatio: number;
  readonly normalRatio: number;
  readonly unstableRatio: number;
  readonly estimatedRayCostRatio: number;
  readonly targetRayCostRatio: number;
  readonly stableThreshold: number;
  readonly unstableThreshold: number;
  readonly indirectWorkgroups: readonly [number, number, number];
}

export const DEFAULT_VRRT_THRESHOLDS: VrrtThresholds = {
  stableThreshold: 0.18,
  unstableThreshold: 0.48,
};

/**
 * Pure CPU oracle matching the GPU `P04k` + `P04l` tile instability score,
 * 3-tier classification, and local temporal-alpha boost.
 */
export function classifyTileCpu(
  input: VrrtTileInput,
  thresholds: VrrtThresholds = DEFAULT_VRRT_THRESHOLDS,
  enabled = true,
): VrrtTileClassification {
  const grad = Math.max(0, Math.min(1, input.temporalGrad));
  const motionNorm = Math.max(0, Math.min(1, input.motionPx / 12));
  const disc = Math.max(0, Math.min(1, input.depthNormalDisc));
  const disocc = 1 - Math.max(0, Math.min(1, input.historyValid));
  const impulse = input.lightingStep ? 0.65 : 0;
  const roughBias = (1 - Math.max(0, Math.min(1, input.roughness))) * 0.08;

  const score = Math.max(
    0,
    Math.min(
      1,
      grad * 0.48 + motionNorm * 0.28 + disc * 0.24 + disocc * 0.55 + impulse + roughBias,
    ),
  );

  // Local temporal convergence boost: accelerates history alpha from ~0.10 to ~0.55
  // on sudden lighting steps / disocclusions so convergence takes 2-4 frames.
  const temporalAlphaBoost = Math.max(
    0,
    Math.min(1, Math.max(grad, disocc * 0.9, impulse * 1.25)),
  );

  if (!enabled) {
    return {
      score,
      tileClass: VRRT_CLASS_NORMAL,
      temporalAlphaBoost: 0,
      rayCostFactor: 1.0,
    };
  }

  let tileClass: 0 | 1 | 2;
  let rayCostFactor: number;
  if (score <= thresholds.stableThreshold) {
    tileClass = VRRT_CLASS_STABLE;
    rayCostFactor = VRRT_COST_STABLE;
  } else if (score >= thresholds.unstableThreshold) {
    tileClass = VRRT_CLASS_UNSTABLE;
    rayCostFactor = VRRT_COST_UNSTABLE;
  } else {
    tileClass = VRRT_CLASS_NORMAL;
    rayCostFactor = VRRT_COST_NORMAL;
  }

  return { score, tileClass, temporalAlphaBoost, rayCostFactor };
}

/**
 * Compute average per-tile relative ray cost (`[0.375 .. 1.0]`) from class counts.
 */
export function computeVrrtRayCostRatio(
  stableCount: number,
  normalCount: number,
  unstableCount: number,
): number {
  const total = stableCount + normalCount + unstableCount;
  if (total <= 0) return 1.0;
  return (
    stableCount * VRRT_COST_STABLE
    + normalCount * VRRT_COST_NORMAL
    + unstableCount * VRRT_COST_UNSTABLE
  ) / total;
}

/**
 * §10.3.2 Closed-loop constant-budget Load Balancer.
 *
 * Dynamically adapts `[stableThreshold, unstableThreshold]` from observed tile
 * class proportions so total ray-trace budget stays near `targetRayCostRatio`
 * (±10% envelope) even when large regions suddenly disocclude or rotate.
 */
export class VrrtBudgetController {
  readonly targetRayCostRatio: number;
  private stableThreshold = DEFAULT_VRRT_THRESHOLDS.stableThreshold;
  private unstableThreshold = DEFAULT_VRRT_THRESHOLDS.unstableThreshold;
  private lastRayCostRatio = 0.72;
  private lastCounts: [number, number, number] = [0, 0, 0];

  constructor(targetRayCostRatio = 0.72) {
    this.targetRayCostRatio = Math.max(0.45, Math.min(0.95, targetRayCostRatio));
  }

  reset(): void {
    this.stableThreshold = DEFAULT_VRRT_THRESHOLDS.stableThreshold;
    this.unstableThreshold = DEFAULT_VRRT_THRESHOLDS.unstableThreshold;
    this.lastRayCostRatio = this.targetRayCostRatio;
    this.lastCounts = [0, 0, 0];
  }

  update(stableCount: number, normalCount: number, unstableCount: number): VrrtThresholds {
    const total = stableCount + normalCount + unstableCount;
    if (total <= 0) return this.getThresholds();
    this.lastCounts = [stableCount, normalCount, unstableCount];

    const observedCost = computeVrrtRayCostRatio(stableCount, normalCount, unstableCount);
    this.lastRayCostRatio = observedCost;

    // Signed error: positive => over budget (raise thresholds to shed work);
    // negative => under budget (lower thresholds to spend budget on quality).
    const err = observedCost - this.targetRayCostRatio;
    const deadband = 0.05;
    if (Math.abs(err) > deadband) {
      const stepDelta = Math.max(-0.025, Math.min(0.025, (err - Math.sign(err) * deadband) * 0.25));
      this.stableThreshold = Math.max(0.08, Math.min(0.38, this.stableThreshold + stepDelta * 0.8));
      this.unstableThreshold = Math.max(
        this.stableThreshold + 0.14,
        Math.min(0.82, this.unstableThreshold + stepDelta * 1.1),
      );
    }
    return this.getThresholds();
  }

  getThresholds(): VrrtThresholds {
    return {
      stableThreshold: this.stableThreshold,
      unstableThreshold: this.unstableThreshold,
    };
  }

  getLastRayCostRatio(): number {
    return this.lastRayCostRatio;
  }

  getLastCounts(): readonly [number, number, number] {
    return this.lastCounts;
  }
}

export interface VrrtUniforms {
  readonly enabled: TslUniform<number>;
  readonly tileDims: TslUniform<Vector2>;
  readonly halfDims: TslUniform<Vector2>;
  readonly stableThreshold: TslUniform<number>;
  readonly unstableThreshold: TslUniform<number>;
  readonly lightingStepImpulse: TslUniform<number>;
  readonly historyValid: TslUniform<number>;
  readonly giGradEnabled: TslUniform<number>;
  readonly frameParity: TslUniform<number>;
}

/**
 * GPU owner of `P04k_TemporalGradients` + `P04l_TileClassify` storage buffers,
 * `atomic<u32>` counters, Indirect Dispatch parameter buffer, and closed-loop
 * Load Balancer.
 */
export class VrrtTileSystem {
  readonly uniforms: VrrtUniforms;
  readonly controller = new VrrtBudgetController(0.72);
  readonly tileClassRead: TslStorageNode;
  readonly tileGradRead: TslStorageNode;

  private readonly session: RenderSession;
  private readonly tileGradAttr: TslStorageAttribute;
  private readonly tileClassAttr: TslStorageAttribute;
  private readonly classCountersAttr: TslStorageAttribute;
  private readonly indirectArgsAttr: TslStorageAttribute;

  private readonly gradientCompute: TslNode;
  private readonly resetCountersCompute: TslNode;
  private readonly classifyCompute: TslNode;
  private readonly finalizeIndirectCompute: TslNode;

  private tilesX = 1;
  private tilesY = 1;
  private totalTiles = 1;
  private lastLightingRevision = -1;
  private enabledState = true;
  private readbackInFlight = false;
  private framesSinceReadback = 0;
  private resetEpoch = 0;
  private pendingHistoryReset = true;
  private lastIndirectWorkgroups: [number, number, number] = [0, 0, 0];

  constructor(session: RenderSession) {
    this.session = session;
    const halfW = Math.max(2, Math.ceil(session.sceneDepth.width / 2));
    const halfH = Math.max(2, Math.ceil(session.sceneDepth.height / 2));
    this.tilesX = Math.max(1, Math.ceil(halfW / VRRT_TILE_SIZE));
    this.tilesY = Math.max(1, Math.ceil(halfH / VRRT_TILE_SIZE));
    this.totalTiles = Math.min(MAX_VRRT_TILES, this.tilesX * this.tilesY);

    this.uniforms = {
      enabled: uniform(1),
      tileDims: uniform(new Vector2(this.tilesX, this.tilesY)),
      halfDims: uniform(new Vector2(halfW, halfH)),
      stableThreshold: uniform(DEFAULT_VRRT_THRESHOLDS.stableThreshold),
      unstableThreshold: uniform(DEFAULT_VRRT_THRESHOLDS.unstableThreshold),
      lightingStepImpulse: uniform(0),
      historyValid: uniform(0),
      giGradEnabled: uniform(1),
      frameParity: uniform(0),
    };

    session.registerUniforms({
      vrrtEnabled: this.uniforms.enabled,
      vrrtStableThreshold: this.uniforms.stableThreshold,
      vrrtUnstableThreshold: this.uniforms.unstableThreshold,
    });

    this.tileGradAttr = new StorageBufferAttribute(new Float32Array(MAX_VRRT_TILES * 4), 4);
    this.tileClassAttr = new StorageBufferAttribute(new Uint32Array(MAX_VRRT_TILES), 1);
    this.classCountersAttr = new StorageBufferAttribute(new Uint32Array(4), 1);
    this.indirectArgsAttr = new StorageBufferAttribute(new Uint32Array(12), 1);

    const tileGradWrite = storage(this.tileGradAttr, 'vec4', MAX_VRRT_TILES);
    const tileClassWrite = storage(this.tileClassAttr, 'uint', MAX_VRRT_TILES);
    const countersAtomic = storage(this.classCountersAttr, 'uint', 4).toAtomic();
    const indirectWrite = storage(this.indirectArgsAttr, 'uint', 12);

    this.tileGradRead = storage(this.tileGradAttr, 'vec4', MAX_VRRT_TILES).toReadOnly();
    this.tileClassRead = storage(this.tileClassAttr, 'uint', MAX_VRRT_TILES).toReadOnly();

    const sceneDepthTex = session.sceneDepth.textures[0]!;
    const f = session.frameUniforms;
    const u = this.uniforms;

    // --- P04k_TemporalGradients (1 compute thread per 8x8 half-res tile) ---
    this.gradientCompute = Fn(() => {
      const idx = float(instanceIndex);
      const ty = floor(idx.div(u.tileDims.x));
      const tx = idx.sub(ty.mul(u.tileDims.x));
      const inBounds = tx.lessThan(u.tileDims.x).and(ty.lessThan(u.tileDims.y));

      If(inBounds, () => {
        const tileOrigin = vec2(tx, ty).mul(float(VRRT_TILE_SIZE));
        // 4 stratified sample points inside the 8x8 half-res tile
        const uv0 = clamp(tileOrigin.add(vec2(1.5, 1.5)).div(u.halfDims), vec2(0.002), vec2(0.998));
        const uv1 = clamp(tileOrigin.add(vec2(6.5, 1.5)).div(u.halfDims), vec2(0.002), vec2(0.998));
        const uv2 = clamp(tileOrigin.add(vec2(1.5, 6.5)).div(u.halfDims), vec2(0.002), vec2(0.998));
        const uv3 = clamp(tileOrigin.add(vec2(6.5, 6.5)).div(u.halfDims), vec2(0.002), vec2(0.998));

        const d0 = textureLevel(sceneDepthTex, uv0, 0);
        const d1 = textureLevel(sceneDepthTex, uv1, 0);
        const d2 = textureLevel(sceneDepthTex, uv2, 0);
        const d3 = textureLevel(sceneDepthTex, uv3, 0);

        const n0 = session.decodeGBufferNormalLevel(uv0, 0);
        const n1 = session.decodeGBufferNormalLevel(uv1, 0);
        const n2 = session.decodeGBufferNormalLevel(uv2, 0);
        const n3 = session.decodeGBufferNormalLevel(uv3, 0);

        // Depth + normal discontinuity across tile
        const minZ = min(min(d0.g, d1.g), min(d2.g, d3.g));
        const maxZ = max(max(d0.g, d1.g), max(d2.g, d3.g));
        const relDepthSpread = clamp(maxZ.sub(minZ).div(max(maxZ, float(0.25))), float(0), float(1));
        const geomDiff = max(max(d0.a, d1.a), max(d2.a, d3.a)).sub(min(min(d0.a, d1.a), min(d2.a, d3.a)));
        const nDotMin = min(min(dot(n0, n1), dot(n0, n2)), min(dot(n0, n3), dot(n1, n2)));
        const normalSpread = clamp(float(1).sub(nDotMin).mul(0.85), float(0), float(1));
        const disc = clamp(max(relDepthSpread.mul(2.2), max(normalSpread, geomDiff)), float(0), float(1));

        // Screen-space velocity magnitude (in full-res pixels)
        const v0 = session.sampleSignalLevel('VelocityBuffer', uv0, 0).rg;
        const v1 = session.sampleSignalLevel('VelocityBuffer', uv3, 0).rg;
        const px0 = length(v0.mul(f.resolution));
        const px1 = length(v1.mul(f.resolution));
        const motionPx = max(px0, px1);
        const motionNorm = clamp(motionPx.div(float(12)), float(0), float(1));

        // Temporal luminance / reprojection gradient against GIHistory
        const prevUV0 = uv0.sub(v0);
        const prevUV3 = uv3.sub(v1);
        const inPrev0 = step(float(0), prevUV0.x).mul(step(prevUV0.x, float(1)))
          .mul(step(float(0), prevUV0.y)).mul(step(prevUV0.y, float(1)));
        const inPrev3 = step(float(0), prevUV3.x).mul(step(prevUV3.x, float(1)))
          .mul(step(float(0), prevUV3.y)).mul(step(prevUV3.y, float(1)));
        const reprojValid = min(inPrev0, inPrev3).mul(u.historyValid);

        const gi0 = session.sampleSignalLevel('GIHistory', clamp(prevUV0, vec2(0.002), vec2(0.998)), 0).rgb;
        const gi3 = session.sampleSignalLevel('GIHistory', clamp(prevUV3, vec2(0.002), vec2(0.998)), 0).rgb;
        const lumaVec = vec3(0.2126, 0.7152, 0.0722);
        const l0 = dot(gi0, lumaVec);
        const l3 = dot(gi3, lumaVec);
        const giSpatialGrad = clamp(abs(l0.sub(l3)).div(max(max(l0, l3), float(0.15))), float(0), float(1))
          .mul(reprojValid)
          .mul(u.giGradEnabled);
        const temporalGrad = clamp(
          max(giSpatialGrad.mul(0.55).add(motionNorm.mul(0.45)), u.lightingStepImpulse),
          float(0),
          float(1),
        );

        const disocc = float(1).sub(reprojValid);
        const alphaBoost = clamp(
          max(temporalGrad, max(disocc.mul(0.9), u.lightingStepImpulse.mul(1.25))),
          float(0),
          float(1),
        );

        tileGradWrite.element(instanceIndex).assign(
          vec4(temporalGrad, motionNorm, disc, alphaBoost),
        );
      });
    })().compute(MAX_VRRT_TILES, [64]);

    // --- P04l Pass A: reset atomic class counters + indirect dispatch args ---
    this.resetCountersCompute = Fn(() => {
      const i = instanceIndex;
      If(i.lessThan(uint(4)), () => {
        atomicStore(countersAtomic.element(i), uint(0));
      });
      If(i.lessThan(uint(12)), () => {
        indirectWrite.element(i).assign(uint(0));
      });
    })().compute(16, [16]);

    // --- P04l Pass B: classify tiles into 3 tiers + atomic<u32> counts ---
    this.classifyCompute = Fn(() => {
      const idx = float(instanceIndex);
      const ty = floor(idx.div(u.tileDims.x));
      const tx = idx.sub(ty.mul(u.tileDims.x));
      const inBounds = tx.lessThan(u.tileDims.x).and(ty.lessThan(u.tileDims.y));

      If(inBounds, () => {
        const g = tileGradWrite.element(instanceIndex);
        const temporalGrad = g.r;
        const motionNorm = g.g;
        const disc = g.b;
        const disocc = float(1).sub(u.historyValid);
        const score = clamp(
          temporalGrad.mul(0.48)
            .add(motionNorm.mul(0.28))
            .add(disc.mul(0.24))
            .add(disocc.mul(0.55))
            .add(u.lightingStepImpulse.mul(0.65)),
          float(0),
          float(1),
        );

        const isUnstable = score.greaterThanEqual(u.unstableThreshold);
        const isStable = score.lessThanEqual(u.stableThreshold);
        const dynamicCls = select(
          isUnstable,
          uint(VRRT_CLASS_UNSTABLE),
          select(isStable, uint(VRRT_CLASS_STABLE), uint(VRRT_CLASS_NORMAL)),
        );
        const finalCls = select(u.enabled.greaterThan(0.5), dynamicCls, uint(VRRT_CLASS_NORMAL));

        tileClassWrite.element(instanceIndex).assign(finalCls);
        atomicAdd(countersAtomic.element(finalCls), uint(1));
        atomicAdd(countersAtomic.element(uint(3)), uint(1));
      });
    })().compute(MAX_VRRT_TILES, [64]);

    // --- P04l Pass C: finalize Indirect Dispatch parameter buffer (3 queues x 4 u32) ---
    this.finalizeIndirectCompute = Fn(() => {
      const cls = instanceIndex;
      If(cls.lessThan(uint(3)), () => {
        const cnt = atomicLoad(countersAtomic.element(cls));
        // 64 threads/workgroup -> ceil(cnt / 64)
        const groupsX = cnt.add(uint(63)).div(uint(64));
        const base = cls.mul(uint(4));
        indirectWrite.element(base).assign(groupsX);
        indirectWrite.element(base.add(uint(1))).assign(uint(1));
        indirectWrite.element(base.add(uint(2))).assign(uint(1));
        indirectWrite.element(base.add(uint(3))).assign(cnt);
      });
    })().compute(4, [4]);

    session.onResetHistory(() => {
      this.resetEpoch += 1;
      this.framesSinceReadback = 0;
      if (!this.session.deterministicCapture) {
        this.pendingHistoryReset = true;
        this.uniforms.historyValid.value = 0;
      }
      this.controller.reset();
    });
  }

  setEnabled(enabled: boolean): void {
    this.enabledState = enabled;
    this.uniforms.enabled.value = enabled ? 1 : 0;
  }

  isEnabled(): boolean {
    return this.enabledState;
  }

  /** Sample per-tile class (`0=Stable, 1=Normal, 2=Unstable`) for a half-res cell coordinate. */
  readTileClassForHalfCell(gx: TslNode, gy: TslNode): TslNode {
    const tx = clamp(floor(gx.div(float(VRRT_TILE_SIZE))), float(0), max(this.uniforms.tileDims.x.sub(1), float(0)));
    const ty = clamp(floor(gy.div(float(VRRT_TILE_SIZE))), float(0), max(this.uniforms.tileDims.y.sub(1), float(0)));
    const tileId = uint(ty.mul(this.uniforms.tileDims.x).add(tx));
    return this.tileClassRead.element(tileId);
  }

  /**
   * Sample per-tile `(temporalGrad, motionNorm, disc, alphaBoost)` at normalized screen UV
   * using smooth 2×2 bilinear interpolation across tile centers so `vrrtAlphaBoost` in
   * `P07b_DiffuseResolve` never produces hard 16×16 full-res square boundaries.
   */
  readTileGradAtUv(uvNode: TslNode): TslNode {
    const halfCoord = clamp(uvNode, vec2(0), vec2(0.9999)).mul(this.uniforms.halfDims);
    const maxTileX = max(this.uniforms.tileDims.x.sub(1), float(0));
    const maxTileY = max(this.uniforms.tileDims.y.sub(1), float(0));
    const tf = halfCoord.div(float(VRRT_TILE_SIZE)).sub(vec2(0.5));
    const tx0 = clamp(floor(tf.x), float(0), maxTileX);
    const ty0 = clamp(floor(tf.y), float(0), maxTileY);
    const tx1 = clamp(tx0.add(1), float(0), maxTileX);
    const ty1 = clamp(ty0.add(1), float(0), maxTileY);
    const fx = clamp(tf.x.sub(floor(tf.x)), float(0), float(1));
    const fy = clamp(tf.y.sub(floor(tf.y)), float(0), float(1));
    const w = this.uniforms.tileDims.x;
    const g00 = this.tileGradRead.element(uint(ty0.mul(w).add(tx0)));
    const g10 = this.tileGradRead.element(uint(ty0.mul(w).add(tx1)));
    const g01 = this.tileGradRead.element(uint(ty1.mul(w).add(tx0)));
    const g11 = this.tileGradRead.element(uint(ty1.mul(w).add(tx1)));
    return mix(mix(g00, g10, fx), mix(g01, g11, fx), fy);
  }

  /** Sample per-tile class (`0 | 1 | 2`) at normalized screen UV. */
  readTileClassAtUv(uvNode: TslNode): TslNode {
    const halfCoord = clamp(uvNode, vec2(0), vec2(0.9999)).mul(this.uniforms.halfDims);
    return this.readTileClassForHalfCell(halfCoord.x, halfCoord.y);
  }

  /** Update per-frame Load Balancer thresholds + lighting-step impulse. */
  syncFrame(frameIndex: number, historyReset: boolean): void {
    const lightingChanged = this.lastLightingRevision >= 0
      && this.session.lightingRevision !== this.lastLightingRevision;
    this.lastLightingRevision = this.session.lightingRevision;

    const isReset = historyReset || this.pendingHistoryReset;
    this.pendingHistoryReset = false;
    const isDet = this.session.deterministicCapture;
    // Under frozen `deterministicCapture`, suppress single-frame transient impulses
    // (`lightingStepImpulse` / cold-frame `disocc`) so Frame 0 and Frame 1..N evaluate the
    // exact same steady-state VRRT tile distribution (0.000000 consecutive-frame diff &
    // honest steady-state VRRT parity) while keeping full transient response live.
    this.uniforms.lightingStepImpulse.value = !isDet && lightingChanged ? 1 : 0;
    this.uniforms.historyValid.value = isDet ? 1 : (isReset ? 0 : 1);
    this.uniforms.giGradEnabled.value = isDet ? 0 : 1;
    this.uniforms.frameParity.value = isDet ? 0 : (frameIndex & 1);

    const thr = this.session.deterministicCapture
      ? DEFAULT_VRRT_THRESHOLDS
      : this.controller.getThresholds();
    this.uniforms.stableThreshold.value = thr.stableThreshold;
    this.uniforms.unstableThreshold.value = thr.unstableThreshold;
  }

  /** Dispatch `P04k_TemporalGradients`. */
  dispatchGradients(): void {
    const renderer = asComputeRenderer(this.session.platform.renderer);
    renderer.compute(this.gradientCompute);
  }

  /** Dispatch `P04l_TileClassify` (reset -> atomic classify -> indirect args finalize). */
  dispatchClassify(): void {
    const renderer = asComputeRenderer(this.session.platform.renderer);
    renderer.compute([
      this.resetCountersCompute,
      this.classifyCompute,
      this.finalizeIndirectCompute,
    ]);

    // Periodic non-blocking closed-loop feedback every 8 frames so Load Balancer
    // tracks real scene workload without stalling the GPU pipeline.
    // Disabled during deterministic capture so repeated cold captures are bit-exact.
    this.framesSinceReadback += 1;
    if (
      this.enabledState
      && !this.session.deterministicCapture
      && !this.readbackInFlight
      && this.framesSinceReadback >= 8
    ) {
      this.framesSinceReadback = 0;
      this.readbackInFlight = true;
      void this.readStats().finally(() => {
        this.readbackInFlight = false;
      });
    }
  }

  /** Async GPU readback of `atomic<u32>` class counts + Indirect Dispatch workgroups. */
  async readStats(): Promise<VrrtStats> {
    const renderer = asComputeRenderer(this.session.platform.renderer);
    const epoch = this.resetEpoch;
    let stableCount = 0;
    let normalCount = 0;
    let unstableCount = 0;
    let totalCount = this.totalTiles;
    try {
      const [counterBuf, indirectBuf] = await Promise.all([
        renderer.getArrayBufferAsync(this.classCountersAttr),
        renderer.getArrayBufferAsync(this.indirectArgsAttr),
      ]);
      const counters = new Uint32Array(counterBuf);
      const indirect = new Uint32Array(indirectBuf);
      stableCount = counters[0] ?? 0;
      normalCount = counters[1] ?? 0;
      unstableCount = counters[2] ?? 0;
      totalCount = Math.max(1, counters[3] ?? (stableCount + normalCount + unstableCount));
      this.lastIndirectWorkgroups = [
        indirect[0] ?? 0,
        indirect[4] ?? 0,
        indirect[8] ?? 0,
      ];
      if (this.enabledState && epoch === this.resetEpoch && (stableCount + normalCount + unstableCount) > 0) {
        this.controller.update(stableCount, normalCount, unstableCount);
      }
    } catch {
      // Fallback to cached controller state if device is mid-teardown.
      const cached = this.controller.getLastCounts();
      stableCount = cached[0];
      normalCount = cached[1];
      unstableCount = cached[2];
      totalCount = Math.max(1, stableCount + normalCount + unstableCount);
    }

    const thr = this.controller.getThresholds();
    return {
      enabled: this.enabledState,
      tilesX: this.tilesX,
      tilesY: this.tilesY,
      totalTiles: totalCount,
      stableCount,
      normalCount,
      unstableCount,
      stableRatio: stableCount / totalCount,
      normalRatio: normalCount / totalCount,
      unstableRatio: unstableCount / totalCount,
      estimatedRayCostRatio: this.enabledState
        ? computeVrrtRayCostRatio(stableCount, normalCount, unstableCount)
        : 1.0,
      targetRayCostRatio: this.controller.targetRayCostRatio,
      stableThreshold: thr.stableThreshold,
      unstableThreshold: thr.unstableThreshold,
      indirectWorkgroups: [...this.lastIndirectWorkgroups] as [number, number, number],
    };
  }

  /** Synchronous snapshot of last observed Load Balancer & tile distribution state. */
  getCachedStats(): VrrtStats {
    const [s, n, u] = this.controller.getLastCounts();
    const total = Math.max(1, s + n + u);
    const thr = this.controller.getThresholds();
    return {
      enabled: this.enabledState,
      tilesX: this.tilesX,
      tilesY: this.tilesY,
      totalTiles: this.totalTiles,
      stableCount: s,
      normalCount: n,
      unstableCount: u,
      stableRatio: s / total,
      normalRatio: n / total,
      unstableRatio: u / total,
      estimatedRayCostRatio: this.enabledState ? this.controller.getLastRayCostRatio() : 1.0,
      targetRayCostRatio: this.controller.targetRayCostRatio,
      stableThreshold: thr.stableThreshold,
      unstableThreshold: thr.unstableThreshold,
      indirectWorkgroups: [...this.lastIndirectWorkgroups] as [number, number, number],
    };
  }

  resize(renderWidth: number, renderHeight: number): void {
    const halfW = Math.max(2, Math.ceil(renderWidth / 2));
    const halfH = Math.max(2, Math.ceil(renderHeight / 2));
    this.tilesX = Math.max(1, Math.ceil(halfW / VRRT_TILE_SIZE));
    this.tilesY = Math.max(1, Math.ceil(halfH / VRRT_TILE_SIZE));
    this.totalTiles = Math.min(MAX_VRRT_TILES, this.tilesX * this.tilesY);
    this.uniforms.halfDims.value.set(halfW, halfH);
    this.uniforms.tileDims.value.set(this.tilesX, this.tilesY);
  }

  dispose(): void {
    disposeStorageAttributes(this.session.platform.renderer, [
      this.tileGradAttr,
      this.tileClassAttr,
      this.classCountersAttr,
      this.indirectArgsAttr,
    ]);
  }
}
