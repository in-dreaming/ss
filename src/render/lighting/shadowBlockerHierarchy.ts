/**
 * §14.2 — Light-Space Min/Max Blocker Hierarchy (`P01b_ShadowBlockerHiZ` ·
 * `docs/补充.md` §6.2 / NVIDIA GDC08 Soft Shadow Mapping).
 *
 * Strictly separate from the main-camera Conservative Hi-Z pyramid: builds
 * quadrant-safe Min/Max depth hierarchies over `ShadowDepth` (CSM `4096² -> 512² -> 64²`,
 * 64×64 shadow texels per cell = exact `BLOCKER_SEARCH_RADIUS = 0.035` tile
 * footprint) and `light:LocalShadowAtlas` (`1024² -> 64²`, 16×16 texels per
 * cell = strictly inside each `256²` tile so adjacent tiles NEVER bleed).
 *
 * Inside PCSS (`shadowSampling.ts`), querying the 2×2 neighborhood of the
 * light-space Min/Max hierarchy classifies every pixel BEFORE entering the
 * 32-tap blocker/PCF loop:
 *  - `receiver < minD - margin` -> 100% lit Early-Out (0 PCSS taps);
 *  - `receiver > maxD + margin` -> 100% shadowed Early-Out (0 PCSS taps);
 *  - otherwise -> boundary/penumbra pixel enters PCSS.
 */
import {
  ClampToEdgeWrapping,
  HalfFloatType,
  NearestFilter,
  NoColorSpace,
  RGBAFormat,
  Vector3,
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
  atomicAdd,
  atomicStore,
  clamp,
  disposeStorageAttributes,
  float,
  floor,
  localId,
  max,
  min,
  mix,
  normalize,
  select,
  sqrt,
  step,
  storage,
  storageTexture,
  textureLevel,
  uint,
  uniform,
  uvec2,
  vec2,
  vec4,
  workgroupId,
  dot,
  type TslNode,
  type TslStorageAttribute,
  type TslStorageNode,
  type TslUniform,
} from '../../platform/three/tsl.js';
import type { LocalSignal } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import { SHADOW_MAP_SIZE } from '../../platform/three/frameMatrices.js';
import { LOCAL_ATLAS_SIZE } from './shadowAtlas.js';

export const SHADOW_BLOCKER_HIZ_SIGNAL: LocalSignal = 'shadow:BlockerHierarchy';
export const SHADOW_BLOCKER_LOCAL_SIGNALS: readonly LocalSignal[] = [SHADOW_BLOCKER_HIZ_SIGNAL];

/** Level 1 CSM intermediate: `512×512` (exact 8×8 reduction from 4096²; quadrant boundary = 256). */
export const CSM_HIZ_L1_SIZE = 512;
/** Level 2 CSM: `64×64` (exact 8×8 reduction from 512² = 64×64 shadow texels/cell; quadrant boundary = 32). */
export const CSM_HIZ_L2_SIZE = 64;
/** Level 2 Local atlas: `64×64` (exact 16×16 full reduction, 256/256 texels; 16×16 cells per 256² tile). */
export const LOCAL_HIZ_SIZE = 64;
/** Level 3 coarse hierarchy: `16×16` (128² CSM / 64² Local texels per cell; 3×3 block strictly >= 0.0625 UV). */
export const HIZ_L3_SIZE = 16;
/** Level 4 single-cascade CSM hierarchy: `8×8` (256² CSM texels per cell; 3×3 block strictly >= 0.125 UV > 0.12 max PCF). */
export const CSM_HIZ_L4_SIZE = 8;

const CSM_L2_CELLS = CSM_HIZ_L2_SIZE * CSM_HIZ_L2_SIZE;
const LOCAL_L2_CELLS = LOCAL_HIZ_SIZE * LOCAL_HIZ_SIZE;
const L3_CELLS = HIZ_L3_SIZE * HIZ_L3_SIZE;
const L4_CELLS = CSM_HIZ_L4_SIZE * CSM_HIZ_L4_SIZE;

const LOCAL_L2_OFFSET = CSM_L2_CELLS;
const CSM_L3_OFFSET = LOCAL_L2_OFFSET + LOCAL_L2_CELLS;
const LOCAL_L3_OFFSET = CSM_L3_OFFSET + L3_CELLS;
const CSM_L4_OFFSET = LOCAL_L3_OFFSET + L3_CELLS;
const TOTAL_BOUNDS_CELLS = CSM_L4_OFFSET + L4_CELLS;
const STATS_WORDS = 8;

export type BlockerClassification = 'early_lit' | 'early_shadow' | 'penumbra';

export interface ShadowBlockerHiZStats {
  readonly enabled: boolean;
  readonly csmHierarchySize: number;
  readonly localHierarchySize: number;
  readonly earlyOutLitFraction: number;
  readonly earlyOutShadowFraction: number;
  readonly penumbraFraction: number;
  readonly totalEarlyOutFraction: number;
  readonly csmMinDepth: number;
  readonly csmMaxDepth: number;
}

/**
 * Pure CPU oracle verifying conservative Min/Max light-space reduction over an
 * arbitrary 2D shadow tile without ever leaking across quadrant/tile boundaries.
 */
export function buildLightSpaceMinMaxCpu(
  depths: readonly number[],
  width: number,
  height: number,
  blockSize: number,
): { readonly outW: number; readonly outH: number; readonly minVals: Float32Array; readonly maxVals: Float32Array } {
  const outW = Math.max(1, Math.floor(width / blockSize));
  const outH = Math.max(1, Math.floor(height / blockSize));
  const minVals = new Float32Array(outW * outH);
  const maxVals = new Float32Array(outW * outH);
  for (let by = 0; by < outH; by += 1) {
    for (let bx = 0; bx < outW; bx += 1) {
      let mn = 1.0;
      let mx = 0.0;
      for (let oy = 0; oy < blockSize; oy += 1) {
        const sy = Math.min(height - 1, by * blockSize + oy);
        for (let ox = 0; ox < blockSize; ox += 1) {
          const sx = Math.min(width - 1, bx * blockSize + ox);
          const d = depths[sy * width + sx] ?? 1.0;
          if (d < mn) mn = d;
          if (d > mx) mx = d;
        }
      }
      const idx = by * outW + bx;
      minVals[idx] = mn;
      maxVals[idx] = mx;
    }
  }
  return { outW, outH, minVals, maxVals };
}

/**
 * Pure CPU oracle for PCSS Blocker Hierarchy early-out classification:
 * strictly conservative (never misclassifies a mixed penumbra cell as early-out).
 */
export function classifyBlockerHierarchyCellCpu(
  minDepth: number,
  maxDepth: number,
  receiverDepth: number,
  margin = 0.0025,
): BlockerClassification {
  if (receiverDepth < minDepth - margin) return 'early_lit';
  if (receiverDepth > maxDepth + margin) return 'early_shadow';
  return 'penumbra';
}

/**
 * Pure CPU oracle verifying that our 3×3 L3 (`16×16`, cell = `0.0625` UV) or
 * L4 (`8×8`, cell = `0.125` UV) conservative lookup strictly bounds every texel
 * within `±0.12 * tileRect.zw` (covering both `BLOCKER_SEARCH_RADIUS = 0.035`
 * and maximum PCSS filter radius `0.12`) without crossing tile boundaries.
 */
export function sampleConservativeBoundsCpu(
  depths: readonly number[],
  atlasSize: number,
  tileU: number,
  tileV: number,
  tileRect: readonly [number, number, number, number],
): { readonly minD: number; readonly maxD: number; readonly levelSize: number } {
  const [rx, ry, rw, rh] = tileRect;
  const levelSize = rw > 0.75 ? CSM_HIZ_L4_SIZE : HIZ_L3_SIZE;
  const blockSize = Math.max(1, Math.floor(atlasSize / levelSize));
  const reduced = buildLightSpaceMinMaxCpu(depths, atlasSize, atlasSize, blockSize);
  const loX = Math.max(0, Math.floor(rx * levelSize));
  const loY = Math.max(0, Math.floor(ry * levelSize));
  const hiX = Math.min(levelSize - 1, Math.max(loX, Math.floor((rx + rw) * levelSize) - 1));
  const hiY = Math.min(levelSize - 1, Math.max(loY, Math.floor((ry + rh) * levelSize) - 1));
  const cx = Math.min(hiX, Math.max(loX, Math.floor(tileU * levelSize)));
  const cy = Math.min(hiY, Math.max(loY, Math.floor(tileV * levelSize)));

  let minD = 1.0;
  let maxD = 0.0;
  for (let dy = -1; dy <= 1; dy += 1) {
    const yy = Math.min(hiY, Math.max(loY, cy + dy));
    for (let dx = -1; dx <= 1; dx += 1) {
      const xx = Math.min(hiX, Math.max(loX, cx + dx));
      const idx = yy * levelSize + xx;
      const mn = reduced.minVals[idx] ?? 1.0;
      const mx = reduced.maxVals[idx] ?? 0.0;
      if (mn < minD) minD = mn;
      if (mx > maxD) maxD = mx;
    }
  }
  return { minD, maxD, levelSize };
}

export interface ShadowBlockerHiZUniforms {
  readonly enabled: TslUniform<number>;
  readonly sunDirView: TslUniform<Vector3>;
}

/**
 * GPU Light-Space Min/Max Blocker Hierarchy (`P01b_ShadowBlockerHiZ`).
 */
export class ShadowBlockerHierarchySystem {
  readonly uniforms: ShadowBlockerHiZUniforms = {
    enabled: uniform(0),
    sunDirView: uniform(new Vector3(0.4, 0.8, 0.3).normalize()),
  };
  readonly csmL1Tex: InstanceType<typeof StorageTexture>;
  /** Unified 8192×vec2 Min/Max bounds buffer (0..4095 CSM, 4096..8191 Local): 0 extra texture slots! */
  readonly boundsAttr: TslStorageAttribute;
  readonly boundsRO: TslStorageNode;

  private readonly session: RenderSession;
  private readonly csmL1Kernel: TslNode;
  private readonly csmL2Kernel: TslNode;
  private readonly localKernel: TslNode;
  private readonly coarsenL3Kernel: TslNode;
  private readonly coarsenL4Kernel: TslNode;
  private readonly statsAttr: TslStorageAttribute;
  private readonly statsClearKernel: TslNode;
  private readonly statsSampleKernel: TslNode;

  constructor(session: RenderSession) {
    this.session = session;

    const makeTex = (size: number, name: string): InstanceType<typeof StorageTexture> => {
      const tex = new StorageTexture(size, size);
      tex.type = HalfFloatType;
      tex.format = RGBAFormat;
      tex.minFilter = NearestFilter;
      tex.magFilter = NearestFilter;
      tex.wrapS = ClampToEdgeWrapping;
      tex.wrapT = ClampToEdgeWrapping;
      tex.colorSpace = NoColorSpace;
      tex.generateMipmaps = false;
      tex.name = name;
      return tex;
    };

    this.csmL1Tex = makeTex(CSM_HIZ_L1_SIZE, 'P01b_CsmBlockerHiZ_L1');
    this.boundsAttr = new StorageBufferAttribute(TOTAL_BOUNDS_CELLS, 2) as TslStorageAttribute;
    const initBounds = this.boundsAttr.array as Float32Array;
    for (let i = 0; i < TOTAL_BOUNDS_CELLS; i += 1) {
      initBounds[i * 2] = 0;
      initBounds[i * 2 + 1] = 1;
    }
    this.boundsAttr.needsUpdate = true;
    const boundsRW = storage(this.boundsAttr, 'vec2', TOTAL_BOUNDS_CELLS);
    this.boundsRO = storage(this.boundsAttr, 'vec2', TOTAL_BOUNDS_CELLS).toReadOnly();

    const csmL1Write = storageTexture(this.csmL1Tex).toWriteOnly();

    // Pass 1: CSM SHADOW_MAP_SIZE -> CSM_HIZ_L1_SIZE (exact block reduction, strictly inside quadrants)
    const csmL1Block = Math.max(1, Math.round(SHADOW_MAP_SIZE / CSM_HIZ_L1_SIZE));
    this.csmL1Kernel = Fn(() => {
      const gx = workgroupId.x.mul(8).add(localId.x);
      const gy = workgroupId.y.mul(8).add(localId.y);
      If(gx.lessThan(uint(CSM_HIZ_L1_SIZE)).and(gy.lessThan(uint(CSM_HIZ_L1_SIZE))), () => {
        const csmTex = session.pool.current('ShadowDepth').textures[0]!;
        const invSrc = float(1 / SHADOW_MAP_SIZE);
        const minD = float(1.0).toVar('bhzMin1');
        const maxD = float(0.0).toVar('bhzMax1');
        const baseX = float(gx.mul(uint(csmL1Block)));
        const baseY = float(gy.mul(uint(csmL1Block)));
        Loop({ start: uint(0), end: uint(csmL1Block), type: 'uint', condition: '<', name: 'oy' }, ({ oy }) => {
          Loop({ start: uint(0), end: uint(csmL1Block), type: 'uint', condition: '<', name: 'ox' }, ({ ox }) => {
            const tapUV = vec2(baseX.add(float(ox)).add(0.5), baseY.add(float(oy)).add(0.5)).mul(invSrc);
            const d = textureLevel(csmTex, tapUV, 0).r;
            minD.assign(min(minD, d));
            maxD.assign(max(maxD, d));
          });
        });
        csmL1Write.store(uvec2(gx, gy), vec4(minD, maxD, minD.add(maxD).mul(0.5), float(1)));
      });
      return float(0);
    })().computeKernel([8, 8, 1]);

    // Pass 2: CSM CSM_HIZ_L1_SIZE -> 64x64 (exact conservative reduction; quadrant boundary = 32)
    const csmL2Block = Math.max(1, Math.round(CSM_HIZ_L1_SIZE / CSM_HIZ_L2_SIZE));
    this.csmL2Kernel = Fn(() => {
      const gx = workgroupId.x.mul(8).add(localId.x);
      const gy = workgroupId.y.mul(8).add(localId.y);
      If(gx.lessThan(uint(CSM_HIZ_L2_SIZE)).and(gy.lessThan(uint(CSM_HIZ_L2_SIZE))), () => {
        const invL1 = float(1 / CSM_HIZ_L1_SIZE);
        const minD = float(1.0).toVar('bhzMin2');
        const maxD = float(0.0).toVar('bhzMax2');
        const baseX = float(gx.mul(uint(csmL2Block)));
        const baseY = float(gy.mul(uint(csmL2Block)));
        Loop({ start: uint(0), end: uint(csmL2Block), type: 'uint', condition: '<', name: 'oy' }, ({ oy }) => {
          Loop({ start: uint(0), end: uint(csmL2Block), type: 'uint', condition: '<', name: 'ox' }, ({ ox }) => {
            const tapUV = vec2(baseX.add(float(ox)).add(0.5), baseY.add(float(oy)).add(0.5)).mul(invL1);
            const s = textureLevel(this.csmL1Tex, tapUV, 0);
            minD.assign(min(minD, s.r));
            maxD.assign(max(maxD, s.g));
          });
        });
        boundsRW.element(gy.mul(uint(CSM_HIZ_L2_SIZE)).add(gx)).assign(vec2(minD, maxD));
      });
      return float(0);
    })().computeKernel([8, 8, 1]);

    // Pass 3: Local Atlas 1024x1024 -> 64x64 (EXACT full 16x16 = 256/256 texels, zero skipped; strictly inside 256² tiles)
    this.localKernel = Fn(() => {
      const gx = workgroupId.x.mul(8).add(localId.x);
      const gy = workgroupId.y.mul(8).add(localId.y);
      If(gx.lessThan(uint(LOCAL_HIZ_SIZE)).and(gy.lessThan(uint(LOCAL_HIZ_SIZE))), () => {
        const locTex = session.shadowAtlas.localTarget.textures[0]!;
        const invSrc = float(1 / LOCAL_ATLAS_SIZE);
        const minD = float(1.0).toVar('bhzLMin');
        const maxD = float(0.0).toVar('bhzLMax');
        const baseX = float(gx.mul(uint(16)));
        const baseY = float(gy.mul(uint(16)));
        Loop({ start: uint(0), end: uint(16), type: 'uint', condition: '<', name: 'oy' }, ({ oy }) => {
          Loop({ start: uint(0), end: uint(16), type: 'uint', condition: '<', name: 'ox' }, ({ ox }) => {
            const tapUV = vec2(baseX.add(float(ox)).add(0.5), baseY.add(float(oy)).add(0.5)).mul(invSrc);
            const d = textureLevel(locTex, tapUV, 0).r;
            minD.assign(min(minD, d));
            maxD.assign(max(maxD, d));
          });
        });
        boundsRW.element(uint(LOCAL_L2_OFFSET).add(gy.mul(uint(LOCAL_HIZ_SIZE))).add(gx)).assign(vec2(minD, maxD));
      });
      return float(0);
    })().computeKernel([8, 8, 1]);

    // Pass 4: Coarsen 64x64 L2 -> 16x16 L3 (exact 4x4 full reduction for BOTH CSM and Local; strictly quadrant/tile-isolated)
    this.coarsenL3Kernel = Fn(() => {
      const gx = workgroupId.x.mul(8).add(localId.x);
      const gy = workgroupId.y.mul(8).add(localId.y);
      If(gx.lessThan(uint(HIZ_L3_SIZE)).and(gy.lessThan(uint(HIZ_L3_SIZE))), () => {
        const bx = gx.mul(uint(4));
        const by = gy.mul(uint(4));
        const cMin = float(1.0).toVar('bhzC3Min');
        const cMax = float(0.0).toVar('bhzC3Max');
        const lMin = float(1.0).toVar('bhzL3Min');
        const lMax = float(0.0).toVar('bhzL3Max');
        Loop({ start: uint(0), end: uint(4), type: 'uint', condition: '<', name: 'oy' }, ({ oy }) => {
          Loop({ start: uint(0), end: uint(4), type: 'uint', condition: '<', name: 'ox' }, ({ ox }) => {
            const idxL2 = by.add(oy).mul(uint(CSM_HIZ_L2_SIZE)).add(bx.add(ox));
            const cs = boundsRW.element(idxL2).toVar();
            cMin.assign(min(cMin, cs.x));
            cMax.assign(max(cMax, cs.y));
            const ls = boundsRW.element(uint(LOCAL_L2_OFFSET).add(idxL2)).toVar();
            lMin.assign(min(lMin, ls.x));
            lMax.assign(max(lMax, ls.y));
          });
        });
        const idxL3 = gy.mul(uint(HIZ_L3_SIZE)).add(gx);
        boundsRW.element(uint(CSM_L3_OFFSET).add(idxL3)).assign(vec2(cMin, cMax));
        boundsRW.element(uint(LOCAL_L3_OFFSET).add(idxL3)).assign(vec2(lMin, lMax));
      });
      return float(0);
    })().computeKernel([8, 8, 1]);

    // Pass 5: Coarsen 16x16 CSM L3 -> 8x8 CSM L4 (exact 2x2 reduction; 3x3 block strictly covers ±0.125 > 0.12 single-cascade max PCF)
    this.coarsenL4Kernel = Fn(() => {
      const gx = workgroupId.x.mul(8).add(localId.x);
      const gy = workgroupId.y.mul(8).add(localId.y);
      If(gx.lessThan(uint(CSM_HIZ_L4_SIZE)).and(gy.lessThan(uint(CSM_HIZ_L4_SIZE))), () => {
        const bx = gx.mul(uint(2));
        const by = gy.mul(uint(2));
        const cMin = float(1.0).toVar('bhzC4Min');
        const cMax = float(0.0).toVar('bhzC4Max');
        Loop({ start: uint(0), end: uint(2), type: 'uint', condition: '<', name: 'oy' }, ({ oy }) => {
          Loop({ start: uint(0), end: uint(2), type: 'uint', condition: '<', name: 'ox' }, ({ ox }) => {
            const idxL3 = uint(CSM_L3_OFFSET).add(by.add(oy).mul(uint(HIZ_L3_SIZE))).add(bx.add(ox));
            const cs = boundsRW.element(idxL3).toVar();
            cMin.assign(min(cMin, cs.x));
            cMax.assign(max(cMax, cs.y));
          });
        });
        boundsRW.element(uint(CSM_L4_OFFSET).add(gy.mul(uint(CSM_HIZ_L4_SIZE))).add(gx)).assign(vec2(cMin, cMax));
      });
      return float(0);
    })().computeKernel([8, 8, 1]);

    // On-demand GPU stats kernel classifying ACTUAL SCREEN PIXELS via live CSM Min/Max hierarchy
    this.statsAttr = new StorageBufferAttribute(STATS_WORDS, 1, Uint32Array) as TslStorageAttribute;
    const statsAtomic = storage(this.statsAttr, 'uint', STATS_WORDS).toAtomic();

    this.statsClearKernel = Fn(() => {
      for (let i = 0; i < 6; i += 1) {
        atomicStore(statsAtomic.element(uint(i)), uint(0));
      }
      return float(0);
    })().compute(1, [1]);

    this.statsSampleKernel = Fn(() => {
      const gx = workgroupId.x.mul(8).add(localId.x);
      const gy = workgroupId.y.mul(8).add(localId.y);
      If(gx.lessThan(uint(CSM_HIZ_L2_SIZE)).and(gy.lessThan(uint(CSM_HIZ_L2_SIZE))), () => {
        const screenUV = vec2(
          float(gx).add(0.5).div(float(CSM_HIZ_L2_SIZE)),
          float(gy).add(0.5).div(float(CSM_HIZ_L2_SIZE)),
        );
        const vp = session.viewPositionAt(screenUV);
        const hasGeom = step(float(0.5), vp.geom.mul(100000));
        const uAtlas = session.shadowAtlas.uniforms;
        If(hasGeom.greaterThan(0.5).and(uAtlas.shadowOn.greaterThan(0.5)), () => {
          const nView = session.decodeGBufferNormal(screenUV);
          const lView = normalize(this.uniforms.sunDirView);
          const cosTheta = clamp(dot(nView, lView), float(0), float(1));
          const sinTheta = sqrt(max(float(1).sub(cosTheta.mul(cosTheta)), float(0)));
          const splits = uAtlas.cascadeSplits;
          const count = uAtlas.cascadeCount;
          const primary = clamp(
            step(splits.x, vp.z).mul(step(float(1.5), count))
              .add(step(splits.y, vp.z).mul(step(float(2.5), count)))
              .add(step(splits.z, vp.z).mul(step(float(3.5), count))),
            float(0),
            float(3),
          );
          const slotU = uint(primary).toVar();
          const rect = session.shadowAtlas.tileRectTsl(slotU).toVar();
          const params = session.shadowAtlas.slotParamsTsl(slotU).toVar();
          const tileTexels = max(rect.z.div(max(uAtlas.shadowTexel.x, float(1e-6))), float(512));
          const worldTexel = params.z.div(tileTexels);
          const adaptiveNormalBias = max(worldTexel.mul(2.2), uAtlas.shadowNormalBias.mul(0.65));
          const biasedPos = vec4(
            vp.position.xyz.add(nView.mul(adaptiveNormalBias.mul(float(0.30).add(sinTheta.mul(0.70))))),
            1,
          ).toVar();
          const clip = vec4(
            dot(session.shadowAtlas.matrixRowTsl(slotU, 0), biasedPos),
            dot(session.shadowAtlas.matrixRowTsl(slotU, 1), biasedPos),
            dot(session.shadowAtlas.matrixRowTsl(slotU, 2), biasedPos),
            dot(session.shadowAtlas.matrixRowTsl(slotU, 3), biasedPos),
          ).toVar();
          const safeW = mix(float(0.0001), clip.w, step(float(0.0001), abs(clip.w)));
          const ndc = clip.xyz.div(safeW).toVar();
          const baseUV = vec2(ndc.x.mul(0.5).add(0.5), float(0.5).sub(ndc.y.mul(0.5))).toVar();
          const tileUV = rect.xy.add(clamp(baseUV, vec2(0), vec2(1)).mul(rect.zw)).toVar();
          const inside = step(float(0), baseUV.x).mul(step(baseUV.x, float(1)))
            .mul(step(float(0), baseUV.y)).mul(step(baseUV.y, float(1)))
            .mul(step(float(0), ndc.z)).mul(step(ndc.z, float(1)));
          If(inside.greaterThan(0.5), () => {
            const slopeBias = uAtlas.shadowBias.mul(0.85).mul(float(1).add(sinTheta.mul(2.2)));
            const receiver = ndc.z.sub(slopeBias).toVar();
            const bounds = this.sampleConservativeBoundsTsl(tileUV, rect, float(1));
            const margin = float(0.003);
            atomicAdd(statsAtomic.element(uint(0)), uint(1));
            If(receiver.lessThan(bounds.minD.sub(margin)), () => {
              atomicAdd(statsAtomic.element(uint(1)), uint(1)); // real screen pixel: 100% lit early-out
            }).Else(() => {
              If(receiver.greaterThan(bounds.maxD.add(margin)), () => {
                atomicAdd(statsAtomic.element(uint(2)), uint(1)); // real screen pixel: 100% shadowed early-out
              }).Else(() => {
                atomicAdd(statsAtomic.element(uint(3)), uint(1)); // real screen pixel: enters PCSS penumbra
              });
            });
            atomicAdd(statsAtomic.element(uint(4)), uint(clamp(bounds.minD.mul(100000), float(0), float(100000))));
            atomicAdd(statsAtomic.element(uint(5)), uint(clamp(bounds.maxD.mul(100000), float(0), float(100000))));
          });
        });
      });
      return float(0);
    })().computeKernel([8, 8, 1]);
  }

  /**
   * Sample strictly conservative 3×3 Min/Max shadow depth clamped inside
   * `tileRect` from the unified storage buffer (0 extra sampled texture slots!).
   * Uses L4 (`8×8`, min radius `0.125 > 0.12`) for 1-cascade CSM (`rect.z > 0.75`)
   * and L3 (`16×16`, min radius `0.0625 > 0.06` / `0.03`) for multi-cascade CSM
   * and local tiles, strictly covering BOTH `BLOCKER_SEARCH_RADIUS = 0.035 * rect.zw`
   * and maximum PCSS filter radius `0.12 * rect.zw` with zero penumbra clipping.
   */
  sampleConservativeBoundsTsl(
    tileUV: TslNode,
    tileRect: TslNode,
    isDirectional: TslNode,
  ): { readonly minD: TslNode; readonly maxD: TslNode } {
    const useL4 = isDirectional.greaterThan(0.5).and(tileRect.z.greaterThan(0.75));
    const levelSize = select(useL4, float(CSM_HIZ_L4_SIZE), float(HIZ_L3_SIZE)).toVar();
    const baseOffset = select(
      useL4,
      float(CSM_L4_OFFSET),
      mix(float(LOCAL_L3_OFFSET), float(CSM_L3_OFFSET), isDirectional),
    ).toVar();

    const loX = clamp(floor(tileRect.x.mul(levelSize)), float(0), levelSize.sub(1)).toVar();
    const loY = clamp(floor(tileRect.y.mul(levelSize)), float(0), levelSize.sub(1)).toVar();
    const hiX = clamp(max(loX, floor(tileRect.x.add(tileRect.z).mul(levelSize)).sub(1)), float(0), levelSize.sub(1)).toVar();
    const hiY = clamp(max(loY, floor(tileRect.y.add(tileRect.w).mul(levelSize)).sub(1)), float(0), levelSize.sub(1)).toVar();
    const cx = clamp(floor(tileUV.x.mul(levelSize)), loX, hiX).toVar();
    const cy = clamp(floor(tileUV.y.mul(levelSize)), loY, hiY).toVar();

    const minD = float(1.0).toVar();
    const maxD = float(0.0).toVar();
    Loop({ start: uint(0), end: uint(3), type: 'uint', condition: '<', name: 'oy' }, ({ oy }) => {
      const yy = clamp(cy.add(float(oy).sub(1)), loY, hiY).toVar();
      Loop({ start: uint(0), end: uint(3), type: 'uint', condition: '<', name: 'ox' }, ({ ox }) => {
        const xx = clamp(cx.add(float(ox).sub(1)), loX, hiX);
        const idx = uint(baseOffset.add(yy.mul(levelSize)).add(xx));
        const s = this.boundsRO.element(idx).toVar();
        minD.assign(min(minD, s.x));
        maxD.assign(max(maxD, s.y));
      });
    });
    return { minD, maxD };
  }

  run(): void {
    const gpu = asComputeRenderer(this.session.platform.renderer);
    gpu.compute(this.csmL1Kernel, [CSM_HIZ_L1_SIZE / 8, CSM_HIZ_L1_SIZE / 8, 1]);
    gpu.compute(this.csmL2Kernel, [CSM_HIZ_L2_SIZE / 8, CSM_HIZ_L2_SIZE / 8, 1]);
    gpu.compute(this.localKernel, [LOCAL_HIZ_SIZE / 8, LOCAL_HIZ_SIZE / 8, 1]);
    gpu.compute(this.coarsenL3Kernel, [HIZ_L3_SIZE / 8, HIZ_L3_SIZE / 8, 1]);
    gpu.compute(this.coarsenL4Kernel, [1, 1, 1]);
  }

  async readStats(renderer: WebGPURenderer): Promise<ShadowBlockerHiZStats> {
    if (this.uniforms.enabled.value < 0.5) {
      return {
        enabled: false,
        csmHierarchySize: CSM_HIZ_L2_SIZE,
        localHierarchySize: LOCAL_HIZ_SIZE,
        earlyOutLitFraction: 0,
        earlyOutShadowFraction: 0,
        penumbraFraction: 0,
        totalEarlyOutFraction: 0,
        csmMinDepth: 1,
        csmMaxDepth: 1,
      };
    }
    const gpu = asComputeRenderer(renderer);
    gpu.compute(this.statsClearKernel);
    gpu.compute(this.statsSampleKernel, [CSM_HIZ_L2_SIZE / 8, CSM_HIZ_L2_SIZE / 8, 1]);
    const raw = new Uint32Array(await gpu.getArrayBufferAsync(this.statsAttr));
    const total = Math.max(1, raw[0] ?? 0);
    const lit = raw[1] ?? 0;
    const shadow = raw[2] ?? 0;
    const penumbra = raw[3] ?? 0;
    const avgMin = (raw[4] ?? 0) / (total * 100000);
    const avgMax = (raw[5] ?? 0) / (total * 100000);
    return {
      enabled: true,
      csmHierarchySize: CSM_HIZ_L2_SIZE,
      localHierarchySize: LOCAL_HIZ_SIZE,
      earlyOutLitFraction: lit / total,
      earlyOutShadowFraction: shadow / total,
      penumbraFraction: penumbra / total,
      totalEarlyOutFraction: (lit + shadow) / total,
      csmMinDepth: avgMin,
      csmMaxDepth: avgMax,
    };
  }

  dispose(renderer: WebGPURenderer): void {
    disposeStorageAttributes(renderer, [this.statsAttr, this.boundsAttr]);
    this.csmL1Tex.dispose();
  }
}
