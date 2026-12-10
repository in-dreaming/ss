/**
 * §14.4 — Arm D World-Space Hash Radiance Cache (`SHaRC` · `P07m_SharcUpdate` ·
 * NVIDIA RTXGI Spatial Hash Radiance Cache).
 *
 * Strictly dynamic, online world-space spatial hash cache (ZERO static pre-baked
 * SDF or offline scene geometry) operating ONLY in Arm D (`presentation` /
 * `world_cache`, explicitly rejected in `strict_screen` by `STRICT_SCREEN_SHARC_CACHE`):
 *  - Capacity: `262,144` entries (`1 << 18`) in two GPU storage buffers
 *    (`keysAttr: u32[262144]` + `dataAttr: atomic<u32>[262144 * 4]`);
 *  - Distance-LOD voxel quantization `voxelSize = SHARC_BASE_VOXEL * 2^lod`
 *    (`0.25m, 0.5m, 1.0m, 2.0m, 4.0m`) + 6-axis dominant normal separation
 *    so opposite sides of thin walls NEVER light-leak across voxels;
 *  - `P07m_SharcDecay` caps sample weight for smooth temporal convergence,
 *    rapidly adapts to `lightingRevision` changes, and evicts stale entries;
 *  - `P07m_SharcUpdate` injects visible screen surfaces (`SourceRadiance` +
 *    optional multi-bounce `GIHistory`) into BOTH local distance LOD and a
 *    stable world-scale coarse LOD so cached radiance remains queryable even
 *    after the camera pans or rotates 180° away;
 *  - `queryMissRayTsl()` answers off-screen GI miss rays in BOTH `P07a_Transport`
 *    and `P07j_ReSTIR_Candidates` BEFORE falling back to environment/probe/zero,
 *    reducing `indirectMissRoiSmape` on disoccluded / off-screen color-bleed ROIs.
 */
import { Vector2, Vector3, type WebGPURenderer } from 'three/webgpu';
import {
  Break,
  Fn,
  If,
  Loop,
  StorageBufferAttribute,
  abs,
  asComputeRenderer,
  atomicAdd,
  atomicCompareExchange,
  atomicLoad,
  atomicMax,
  atomicStore,
  bitAnd,
  bitOr,
  bitXor,
  clamp,
  disposeStorageAttributes,
  dot,
  exp2,
  float,
  floor,
  int,
  length,
  localId,
  log2,
  max,
  min,
  select,
  shiftRight,
  step,
  storage,
  textureLevel,
  uint,
  uniform,
  vec2,
  vec3,
  workgroupId,
  type TslNode,
  type TslStorageAttribute,
  type TslStorageNode,
  type TslUniform,
} from '../../platform/three/tsl.js';
import type { LocalSignal } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';

export const SHARC_CACHE_SIGNAL: LocalSignal = 'transport:SharcCache';
export const SHARC_LOCAL_SIGNALS: readonly LocalSignal[] = [SHARC_CACHE_SIGNAL];

/** Total hash table capacity (`262,144` entries, power-of-two mask). */
export const SHARC_CAPACITY = 262_144;
export const SHARC_MASK = SHARC_CAPACITY - 1;
/** Finest world-space voxel edge in metres (LOD 0 = 0.25 m). */
export const SHARC_BASE_VOXEL_METERS = 0.25;
/** Distance threshold where LOD steps from 0 -> 1 (metres). */
export const SHARC_LOD_BASE_DIST = 4.0;
/** Maximum LOD level (`0..4` => `0.25m .. 4.0m`). */
export const SHARC_MAX_LOD = 4;
/** Fixed-point radiance multiplier (`1024` units = `1.0` linear radiance). */
export const SHARC_RADIANCE_SCALE = 1024;
/** Linear-probing slot search length on hash collision. */
export const SHARC_LINEAR_PROBE_STEPS = 4;
/** Maximum accumulated sample count before temporal exponential decay. */
export const SHARC_MAX_SAMPLES = 48;
/** Stale-frame eviction threshold. */
export const SHARC_EVICT_AGE = 180;
/** Subsample stride for screen-to-world cache injection (`4×4` pixels per thread). */
const UPDATE_STRIDE = 4;
const STATS_WORDS = 8;

export interface SharcCacheStats {
  readonly enabled: boolean;
  readonly capacity: number;
  readonly occupiedEntries: number;
  readonly occupancyFraction: number;
  readonly totalSamples: number;
  readonly meanCachedLuma: number;
  readonly maxCachedLuma: number;
  readonly frameAgeEvictions: number;
  readonly nonFiniteCount: number;
}

export type Vec3Tuple = readonly [number, number, number];

/**
 * Pure CPU oracle: compute distance-based SHaRC voxel LOD (`0..4`) and cell edge.
 */
export function sharcVoxelLodCpu(
  worldPos: Vec3Tuple,
  camPos: Vec3Tuple,
): { readonly lod: number; readonly voxelSize: number } {
  const dist = Math.hypot(
    worldPos[0] - camPos[0],
    worldPos[1] - camPos[1],
    worldPos[2] - camPos[2],
  );
  const raw = Math.floor(Math.log2(Math.max(dist / SHARC_LOD_BASE_DIST, 1.0)));
  const lod = Math.max(0, Math.min(SHARC_MAX_LOD, raw));
  return { lod, voxelSize: SHARC_BASE_VOXEL_METERS * (1 << lod) };
}

/**
 * Pure CPU oracle: 6-axis dominant normal face index (`0..5`) preventing
 * thin-wall light leaks between front and back faces sharing one voxel cell.
 */
export function sharcNormalAxisCpu(normal: Vec3Tuple): 0 | 1 | 2 | 3 | 4 | 5 {
  const ax = Math.abs(normal[0]);
  const ay = Math.abs(normal[1]);
  const az = Math.abs(normal[2]);
  if (ax >= ay && ax >= az) return normal[0] >= 0 ? 0 : 1;
  if (ay >= ax && ay >= az) return normal[1] >= 0 ? 2 : 3;
  return normal[2] >= 0 ? 4 : 5;
}

/**
 * Pure CPU oracle: deterministic 32-bit PCG-style spatial hash matching the
 * GPU `sharcHashKeyTsl()` bit-for-bit. Returns `{ slot, keyTag }` where
 * `keyTag !== 0` (`0` is reserved for empty slots).
 */
export function sharcHashKeyCpu(
  worldPos: Vec3Tuple,
  worldNormal: Vec3Tuple,
  lod: number,
): { readonly slot: number; readonly keyTag: number; readonly cell: readonly [number, number, number]; readonly normalAxis: number } {
  const clampedLod = Math.max(0, Math.min(SHARC_MAX_LOD, Math.floor(lod)));
  const voxelSize = SHARC_BASE_VOXEL_METERS * (1 << clampedLod);
  const cx = Math.floor(worldPos[0] / voxelSize);
  const cy = Math.floor(worldPos[1] / voxelSize);
  const cz = Math.floor(worldPos[2] / voxelSize);
  const nAxis = sharcNormalAxisCpu(worldNormal);

  // Bias signed integer coords into unsigned 32-bit space
  const ux = (cx + 1_048_576) >>> 0;
  const uy = (cy + 1_048_576) >>> 0;
  const uz = (cz + 1_048_576) >>> 0;
  const meta = ((clampedLod & 7) << 3) | (nAxis & 7);

  let h1 = (Math.imul(ux, 0x27d4eb2d) ^ Math.imul(uy, 0x165667b1) ^ Math.imul(uz, 0x9e3779b1) ^ Math.imul(meta, 0x85ebca6b)) >>> 0;
  h1 = Math.imul(h1 ^ (h1 >>> 16), 0x85ebca6b) >>> 0;
  h1 = Math.imul(h1 ^ (h1 >>> 13), 0xc2b2ae35) >>> 0;
  h1 = (h1 ^ (h1 >>> 16)) >>> 0;

  let h2 = (Math.imul(ux, 0x9e3779b9) ^ Math.imul(uy, 0x85ebca77) ^ Math.imul(uz, 0xc2b2ae3d) ^ Math.imul(meta + 17, 0x27d4eb2f)) >>> 0;
  h2 = Math.imul(h2 ^ (h2 >>> 15), 0x2c1b3c6d) >>> 0;
  h2 = (h2 ^ (h2 >>> 12)) >>> 0;
  const keyTag = (h2 | 1) >>> 0;
  return { slot: h1 & SHARC_MASK, keyTag, cell: [cx, cy, cz], normalAxis: nAxis };
}

export interface SharcCacheUniforms {
  readonly enabled: TslUniform<number>;
  readonly camPosWorld: TslUniform<Vector3>;
  readonly updateGridSize: TslUniform<Vector2>;
  readonly decayFactor: TslUniform<number>;
  readonly multiBounceValid: TslUniform<number>;
  readonly frameIndex: TslUniform<number>;
}

/**
 * GPU Arm D SHaRC World-Space Hash Radiance Cache (`262,144` entries).
 */
export class SharcCacheSystem {
  readonly uniforms: SharcCacheUniforms;
  readonly keysAttr: TslStorageAttribute;
  readonly dataAttr: TslStorageAttribute;

  private readonly session: RenderSession;
  private readonly agesAttr: TslStorageAttribute;
  private readonly keysRO: TslStorageNode;
  private readonly dataRO: TslStorageNode;
  private readonly clearKernel: TslNode;
  private readonly decayKernel: TslNode;
  private readonly updateKernel: TslNode;
  private readonly statsAttr: TslStorageAttribute;
  private readonly statsClearKernel: TslNode;
  private readonly statsSampleKernel: TslNode;

  private lastLightingRevision = -1;
  private pendingClear = true;
  private gridW = 1;
  private gridH = 1;

  constructor(session: RenderSession) {
    this.session = session;
    const [rw, rh] = session.resolutionTiers.renderSize;
    this.gridW = Math.max(1, Math.ceil(rw / UPDATE_STRIDE));
    this.gridH = Math.max(1, Math.ceil(rh / UPDATE_STRIDE));

    this.uniforms = {
      enabled: uniform(0),
      camPosWorld: uniform(new Vector3(0, 0, 0)),
      updateGridSize: uniform(new Vector2(this.gridW, this.gridH)),
      decayFactor: uniform(0),
      multiBounceValid: uniform(0),
      frameIndex: uniform(0),
    };

    this.keysAttr = new StorageBufferAttribute(SHARC_CAPACITY, 1, Uint32Array) as TslStorageAttribute;
    this.dataAttr = new StorageBufferAttribute(SHARC_CAPACITY * 4, 1, Uint32Array) as TslStorageAttribute;
    this.agesAttr = new StorageBufferAttribute(SHARC_CAPACITY, 1, Uint32Array) as TslStorageAttribute;
    this.statsAttr = new StorageBufferAttribute(STATS_WORDS, 1, Uint32Array) as TslStorageAttribute;

    const keysAtomic = storage(this.keysAttr, 'uint', SHARC_CAPACITY).toAtomic();
    const dataAtomic = storage(this.dataAttr, 'uint', SHARC_CAPACITY * 4).toAtomic();
    const agesAtomic = storage(this.agesAttr, 'uint', SHARC_CAPACITY).toAtomic();
    const statsAtomic = storage(this.statsAttr, 'uint', STATS_WORDS).toAtomic();
    this.keysRO = storage(this.keysAttr, 'uint', SHARC_CAPACITY).toReadOnly();
    this.dataRO = storage(this.dataAttr, 'uint', SHARC_CAPACITY * 4).toReadOnly();

    session.onResize(() => {
      const [nrw, nrh] = session.resolutionTiers.renderSize;
      this.gridW = Math.max(1, Math.ceil(nrw / UPDATE_STRIDE));
      this.gridH = Math.max(1, Math.ceil(nrh / UPDATE_STRIDE));
      this.uniforms.updateGridSize.value.set(this.gridW, this.gridH);
    });

    const u = this.uniforms;

    const computeHashTsl = (
      worldPos: TslNode,
      worldNormal: TslNode,
      lodF: TslNode,
    ): { readonly slot: TslNode; readonly keyTag: TslNode } => {
      const wp = worldPos.toVar();
      const wn = worldNormal.toVar();
      const clampedLod = clamp(floor(lodF), float(0), float(SHARC_MAX_LOD)).toVar();
      const voxelSize = float(SHARC_BASE_VOXEL_METERS).mul(exp2(clampedLod));
      const c = floor(wp.div(voxelSize)).toVar();
      const ux = uint(int(c.x).add(int(1_048_576))).toVar();
      const uy = uint(int(c.y).add(int(1_048_576))).toVar();
      const uz = uint(int(c.z).add(int(1_048_576))).toVar();

      const ax = abs(wn.x);
      const ay = abs(wn.y);
      const az = abs(wn.z);
      const isX = step(ay, ax).mul(step(az, ax)).toVar();
      const isY = float(1).sub(isX).mul(step(az, ay)).toVar();
      const isZ = clamp(float(1).sub(isX).sub(isY), float(0), float(1));
      const negX = float(1).sub(step(float(0), wn.x));
      const negY = float(1).sub(step(float(0), wn.y));
      const negZ = float(1).sub(step(float(0), wn.z));
      const nAxisF = isX.mul(negX)
        .add(isY.mul(float(2).add(negY)))
        .add(isZ.mul(float(4).add(negZ)));
      const meta = uint(clampedLod).mul(uint(8)).add(uint(nAxisF)).toVar();

      const h1a = bitXor(
        bitXor(ux.mul(uint(0x27d4eb2d)), uy.mul(uint(0x165667b1))),
        bitXor(uz.mul(uint(0x9e3779b1)), meta.mul(uint(0x85ebca6b))),
      ).toVar();
      const h1b = bitXor(h1a, shiftRight(h1a, uint(16))).mul(uint(0x85ebca6b)).toVar();
      const h1c = bitXor(h1b, shiftRight(h1b, uint(13))).mul(uint(0xc2b2ae35)).toVar();
      const h1 = bitXor(h1c, shiftRight(h1c, uint(16)));

      const h2a = bitXor(
        bitXor(ux.mul(uint(0x9e3779b9)), uy.mul(uint(0x85ebca77))),
        bitXor(uz.mul(uint(0xc2b2ae3d)), meta.add(uint(17)).mul(uint(0x27d4eb2f))),
      ).toVar();
      const h2b = bitXor(h2a, shiftRight(h2a, uint(15))).mul(uint(0x2c1b3c6d)).toVar();
      const h2 = bitOr(bitXor(h2b, shiftRight(h2b, uint(12))), uint(1)).toVar();

      return { slot: bitAnd(h1, uint(SHARC_MASK)).toVar(), keyTag: h2 };
    };

    const insertSampleTsl = (
      worldPos: TslNode,
      worldNormal: TslNode,
      radiance: TslNode,
      lodF: TslNode,
    ): void => {
      const h = computeHashTsl(worldPos, worldNormal, lodF);
      const qR = uint(clamp(radiance.x.mul(SHARC_RADIANCE_SCALE), float(0), float(1_048_575)));
      const qG = uint(clamp(radiance.y.mul(SHARC_RADIANCE_SCALE), float(0), float(1_048_575)));
      const qB = uint(clamp(radiance.z.mul(SHARC_RADIANCE_SCALE), float(0), float(1_048_575)));

      Loop(
        { start: uint(0), end: uint(SHARC_LINEAR_PROBE_STEPS), type: 'uint', condition: '<', name: 'k' },
        ({ k }) => {
          const slotIdx = bitAnd(h.slot.add(k), uint(SHARC_MASK)).toVar();
          // Race-free lock-free CAS (`atomicCompareExchangeWeak`): only ONE thread can
          // transition an empty slot `0u -> h.keyTag`, eliminating concurrent clobbering.
          const prevKey = atomicCompareExchange(keysAtomic.element(slotIdx), uint(0), h.keyTag).toVar();
          If(prevKey.equal(uint(0)).or(prevKey.equal(h.keyTag)), () => {
            const dBase = slotIdx.mul(uint(4)).toVar();
            const curCount = atomicLoad(dataAtomic.element(dBase.add(uint(3))));
            // Stamp last-touched frame for genuine 180-frame age eviction
            atomicStore(agesAtomic.element(slotIdx), uint(u.frameIndex));
            // Cap accumulation so u32 fixed-point sums never wrap around
            If(curCount.lessThan(uint(512)), () => {
              atomicAdd(dataAtomic.element(dBase), qR);
              atomicAdd(dataAtomic.element(dBase.add(uint(1))), qG);
              atomicAdd(dataAtomic.element(dBase.add(uint(2))), qB);
              atomicAdd(dataAtomic.element(dBase.add(uint(3))), uint(1));
            });
            Break();
          });
        },
      );
    };

    // Pass 0: Clear all 262,144 entries (on scene swap or explicit reset)
    this.clearKernel = Fn(() => {
      const idx = workgroupId.x.mul(uint(64)).add(localId.x);
      If(idx.equal(uint(0)), () => {
        atomicStore(statsAtomic.element(uint(6)), uint(0));
      });
      If(idx.lessThan(uint(SHARC_CAPACITY)), () => {
        atomicStore(keysAtomic.element(idx), uint(0));
        atomicStore(agesAtomic.element(idx), uint(0));
        const dBase = idx.mul(uint(4));
        atomicStore(dataAtomic.element(dBase), uint(0));
        atomicStore(dataAtomic.element(dBase.add(uint(1))), uint(0));
        atomicStore(dataAtomic.element(dBase.add(uint(2))), uint(0));
        atomicStore(dataAtomic.element(dBase.add(uint(3))), uint(0));
      });
      return float(0);
    })().computeKernel([64, 1, 1]);

    // Pass 1: Frame-age eviction (> SHARC_EVICT_AGE = 180 frames) + temporal cap + lighting-revision decay
    this.decayKernel = Fn(() => {
      const idx = workgroupId.x.mul(uint(64)).add(localId.x);
      If(idx.lessThan(uint(SHARC_CAPACITY)), () => {
        const key = atomicLoad(keysAtomic.element(idx));
        If(key.notEqual(uint(0)), () => {
          const dBase = idx.mul(uint(4)).toVar();
          const lastFrame = atomicLoad(agesAtomic.element(idx)).toVar();
          const curFrame = uint(u.frameIndex);
          const staleEvict = curFrame.greaterThan(lastFrame)
            .and(curFrame.sub(lastFrame).greaterThan(uint(SHARC_EVICT_AGE)));
          If(staleEvict, () => {
            atomicStore(keysAtomic.element(idx), uint(0));
            atomicStore(agesAtomic.element(idx), uint(0));
            atomicStore(dataAtomic.element(dBase), uint(0));
            atomicStore(dataAtomic.element(dBase.add(uint(1))), uint(0));
            atomicStore(dataAtomic.element(dBase.add(uint(2))), uint(0));
            atomicStore(dataAtomic.element(dBase.add(uint(3))), uint(0));
            atomicAdd(statsAtomic.element(uint(6)), uint(1));
          }).Else(() => {
            const cnt = atomicLoad(dataAtomic.element(dBase.add(uint(3)))).toVar();
            // Fast decay when lighting revision changed (`decayFactor > 0.5`), else soft cap above SHARC_MAX_SAMPLES
            const forceDecay = u.decayFactor.greaterThan(0.5);
            const overCap = cnt.greaterThan(uint(SHARC_MAX_SAMPLES));
            If(forceDecay.or(overCap), () => {
              const rVal = atomicLoad(dataAtomic.element(dBase));
              const gVal = atomicLoad(dataAtomic.element(dBase.add(uint(1))));
              const bVal = atomicLoad(dataAtomic.element(dBase.add(uint(2))));
              const nextCnt = select(forceDecay, shiftRight(cnt, uint(2)), shiftRight(cnt.mul(uint(3)), uint(2))).toVar();
              If(nextCnt.equal(uint(0)), () => {
                atomicStore(keysAtomic.element(idx), uint(0));
                atomicStore(agesAtomic.element(idx), uint(0));
                atomicStore(dataAtomic.element(dBase), uint(0));
                atomicStore(dataAtomic.element(dBase.add(uint(1))), uint(0));
                atomicStore(dataAtomic.element(dBase.add(uint(2))), uint(0));
                atomicStore(dataAtomic.element(dBase.add(uint(3))), uint(0));
              }).Else(() => {
                const nextR = select(forceDecay, shiftRight(rVal, uint(2)), shiftRight(rVal.mul(uint(3)), uint(2)));
                const nextG = select(forceDecay, shiftRight(gVal, uint(2)), shiftRight(gVal.mul(uint(3)), uint(2)));
                const nextB = select(forceDecay, shiftRight(bVal, uint(2)), shiftRight(bVal.mul(uint(3)), uint(2)));
                atomicStore(dataAtomic.element(dBase), nextR);
                atomicStore(dataAtomic.element(dBase.add(uint(1))), nextG);
                atomicStore(dataAtomic.element(dBase.add(uint(2))), nextB);
                atomicStore(dataAtomic.element(dBase.add(uint(3))), nextCnt);
              });
            });
          });
        });
      });
      return float(0);
    })().computeKernel([64, 1, 1]);

    // Pass 2: Inject live visible screen surfaces into world-space SHaRC voxels
    this.updateKernel = Fn(() => {
      const gx = workgroupId.x.mul(uint(8)).add(localId.x);
      const gy = workgroupId.y.mul(uint(8)).add(localId.y);
      const wU = uint(u.updateGridSize.x);
      const hU = uint(u.updateGridSize.y);
      If(gx.lessThan(wU).and(gy.lessThan(hU)), () => {
        const uvCoord = vec2(float(gx).add(0.5), float(gy).add(0.5)).div(max(u.updateGridSize, vec2(1, 1)));
        const vp = session.viewPositionAt(uvCoord);
        const hasGeom = step(float(0.5), vp.geom.mul(100000));
        If(hasGeom.greaterThan(0.5), () => {
          const nView = session.decodeGBufferNormalLevel(uvCoord, 0);
          const worldPos = session.envState.viewToWorldPos(vp.position.xyz);
          const worldNormal = session.envState.viewToWorldDir(nView);
          const srcRad = max(session.sampleSignalLevel('SourceRadiance', uvCoord, 0).rgb, vec3(0));
          // Fold subtle multi-bounce GI history when valid so second-bounce indirect stays warm
          const giHist = max(session.sampleSignalLevel('GIHistory', uvCoord, 0).rgb, vec3(0));
          const g0 = textureLevel(session.gbuffer.textures[0]!, uvCoord, 0);
          const diffuseAlb = min(g0.rgb.mul(float(1).sub(clamp(g0.a, float(0), float(1)))), vec3(0.85));
          const totalRad = min(
            srcRad.add(giHist.mul(diffuseAlb).mul(0.35 / Math.PI).mul(u.multiBounceValid)),
            vec3(32.0),
          );

          const distToCam = length(worldPos.sub(u.camPosWorld));
          const lodF = clamp(
            floor(log2(max(distToCam.div(float(SHARC_LOD_BASE_DIST)), float(1)))),
            float(0),
            float(SHARC_MAX_LOD),
          );
          // Insert into fine distance LOD AND coarse stable LOD 2 (1.0m) so off-screen
          // queries remain well-populated even when looking back from any distance!
          insertSampleTsl(worldPos, worldNormal, totalRad, lodF);
          insertSampleTsl(worldPos, worldNormal, totalRad, float(2));
        });
      });
      return float(0);
    })().computeKernel([8, 8, 1]);

    // On-demand GPU stats readback kernel (preserves word 6 = cumulative frameAgeEvictions)
    this.statsClearKernel = Fn(() => {
      for (let i = 0; i < 6; i += 1) {
        atomicStore(statsAtomic.element(uint(i)), uint(0));
      }
      return float(0);
    })().compute(1, [1]);

    this.statsSampleKernel = Fn(() => {
      const idx = workgroupId.x.mul(uint(64)).add(localId.x);
      If(idx.lessThan(uint(SHARC_CAPACITY)), () => {
        const key = this.keysRO.element(idx);
        If(key.notEqual(uint(0)), () => {
          const dBase = idx.mul(uint(4));
          const cnt = this.dataRO.element(dBase.add(uint(3)));
          If(cnt.greaterThan(uint(0)), () => {
            const invC = float(1).div(max(float(cnt).mul(SHARC_RADIANCE_SCALE), float(1)));
            const r = float(this.dataRO.element(dBase)).mul(invC);
            const g = float(this.dataRO.element(dBase.add(uint(1)))).mul(invC);
            const b = float(this.dataRO.element(dBase.add(uint(2)))).mul(invC);
            const lum = dot(vec3(r, g, b), vec3(0.2126, 0.7152, 0.0722));
            const peakQ = uint(clamp(lum.mul(1000), float(0), float(1_000_000)));
            atomicAdd(statsAtomic.element(uint(0)), uint(1));
            atomicAdd(statsAtomic.element(uint(1)), cnt);
            atomicAdd(statsAtomic.element(uint(2)), peakQ);
            const isBad = select(lum.greaterThanEqual(0).and(lum.lessThan(1e5)), uint(0), uint(1));
            atomicAdd(statsAtomic.element(uint(3)), isBad);
            If(peakQ.greaterThan(uint(50)), () => {
              atomicAdd(statsAtomic.element(uint(4)), uint(1));
            });
            // True hardware atomicMax peak luminance across all occupied voxels!
            atomicMax(statsAtomic.element(uint(5)), peakQ);
          });
        });
      });
      return float(0);
    })().computeKernel([64, 1, 1]);
  }

  /**
   * Read-only TSL lookup of ONE `(worldPos, worldNormal, lod)` voxel from SHaRC.
   * Uses 0 sampled textures and 2 read-only storage buffers (`keysRO`, `dataRO`).
   */
  queryVoxelTsl(
    worldPos: TslNode,
    worldNormal: TslNode,
    lodF: TslNode,
  ): { readonly radiance: TslNode; readonly hit: TslNode } {
    const wp = worldPos.toVar();
    const wn = worldNormal.toVar();
    const clampedLod = clamp(floor(lodF), float(0), float(SHARC_MAX_LOD)).toVar();
    const voxelSize = float(SHARC_BASE_VOXEL_METERS).mul(exp2(clampedLod));
    const c = floor(wp.div(voxelSize)).toVar();
    const ux = uint(int(c.x).add(int(1_048_576))).toVar();
    const uy = uint(int(c.y).add(int(1_048_576))).toVar();
    const uz = uint(int(c.z).add(int(1_048_576))).toVar();

    const ax = abs(wn.x);
    const ay = abs(wn.y);
    const az = abs(wn.z);
    const isX = step(ay, ax).mul(step(az, ax)).toVar();
    const isY = float(1).sub(isX).mul(step(az, ay)).toVar();
    const isZ = clamp(float(1).sub(isX).sub(isY), float(0), float(1));
    const negX = float(1).sub(step(float(0), wn.x));
    const negY = float(1).sub(step(float(0), wn.y));
    const negZ = float(1).sub(step(float(0), wn.z));
    const nAxisF = isX.mul(negX)
      .add(isY.mul(float(2).add(negY)))
      .add(isZ.mul(float(4).add(negZ)));
    const meta = uint(clampedLod).mul(uint(8)).add(uint(nAxisF)).toVar();

    const h1a = bitXor(
      bitXor(ux.mul(uint(0x27d4eb2d)), uy.mul(uint(0x165667b1))),
      bitXor(uz.mul(uint(0x9e3779b1)), meta.mul(uint(0x85ebca6b))),
    ).toVar();
    const h1b = bitXor(h1a, shiftRight(h1a, uint(16))).mul(uint(0x85ebca6b)).toVar();
    const h1c = bitXor(h1b, shiftRight(h1b, uint(13))).mul(uint(0xc2b2ae35)).toVar();
    const h1 = bitXor(h1c, shiftRight(h1c, uint(16)));

    const h2a = bitXor(
      bitXor(ux.mul(uint(0x9e3779b9)), uy.mul(uint(0x85ebca77))),
      bitXor(uz.mul(uint(0xc2b2ae3d)), meta.add(uint(17)).mul(uint(0x27d4eb2f))),
    ).toVar();
    const h2b = bitXor(h2a, shiftRight(h2a, uint(15))).mul(uint(0x2c1b3c6d)).toVar();
    const keyTag = bitOr(bitXor(h2b, shiftRight(h2b, uint(12))), uint(1)).toVar();
    const baseSlot = bitAnd(h1, uint(SHARC_MASK)).toVar();

    const outRad = vec3(0, 0, 0).toVar();
    const outHit = float(0).toVar();

    Loop(
      { start: uint(0), end: uint(SHARC_LINEAR_PROBE_STEPS), type: 'uint', condition: '<', name: 'k' },
      ({ k }) => {
        const slotIdx = bitAnd(baseSlot.add(k), uint(SHARC_MASK)).toVar();
        const key = this.keysRO.element(slotIdx).toVar();
        If(key.equal(keyTag), () => {
          const dBase = slotIdx.mul(uint(4)).toVar();
          const cnt = this.dataRO.element(dBase.add(uint(3))).toVar();
          If(cnt.greaterThan(uint(0)), () => {
            const invC = float(1).div(max(float(cnt).mul(SHARC_RADIANCE_SCALE), float(1))).toVar();
            const r = float(this.dataRO.element(dBase)).mul(invC);
            const g = float(this.dataRO.element(dBase.add(uint(1)))).mul(invC);
            const b = float(this.dataRO.element(dBase.add(uint(2)))).mul(invC);
            outRad.assign(vec3(r, g, b));
            outHit.assign(float(1));
          });
          Break();
        });
        If(key.equal(uint(0)), () => {
          Break();
        });
      },
    );

    return { radiance: outRad, hit: outHit };
  }

  /**
   * Arm D off-screen miss-ray query for `P07a_Transport` & `P07j_ReSTIR_Candidates`:
   * steps along `(originWorld, rayDirWorld)` probing coarse world-space SHaRC
   * cells facing back toward the ray (`-rayDirWorld`) so off-screen walls and
   * behind-camera emitters answer miss rays instead of dropping to black.
   */
  queryMissRayTsl(
    originWorld: TslNode,
    rayDirWorld: TslNode,
  ): { readonly radiance: TslNode; readonly hit: TslNode } {
    const outRad = vec3(0, 0, 0).toVar();
    const outHit = float(0).toVar();

    If(this.uniforms.enabled.greaterThan(0.5), () => {
      const orig = originWorld.toVar();
      const dir = rayDirWorld.toVar();
      const queryNormal = dir.negate().toVar();
      // Single loop over 4 geometric steps (0.9m, 1.8m, 3.6m, 7.2m) emits queryVoxelTsl ONCE in WGSL!
      Loop({ start: uint(0), end: uint(4), type: 'uint', condition: '<', name: 'si' }, ({ si }) => {
        If(outHit.lessThan(0.5), () => {
          const dist = float(0.9).mul(exp2(float(si)));
          const samplePos = orig.add(dir.mul(dist)).toVar();
          const q = this.queryVoxelTsl(samplePos, queryNormal, float(2));
          If(q.hit.greaterThan(0.5), () => {
            // Soft-knee bound matching P07a / P07j miss-policy contract
            const raw = max(q.radiance, vec3(0)).toVar();
            outRad.assign(raw.div(vec3(1).add(raw.mul(0.25))));
            outHit.assign(float(1));
            Break();
          });
        });
      });
    });

    return { radiance: outRad, hit: outHit };
  }

  resetCache(): void {
    this.pendingClear = true;
    this.lastLightingRevision = -1;
  }

  syncAndRun(enabled: boolean, camWorldPos: Vector3, lightingRevision: number, multiBounceValid: boolean, frameIndex: number): void {
    this.uniforms.enabled.value = enabled ? 1 : 0;
    this.uniforms.camPosWorld.value.copy(camWorldPos);
    this.uniforms.multiBounceValid.value = multiBounceValid ? 1 : 0;
    this.uniforms.frameIndex.value = frameIndex;

    if (!enabled) return;

    const gpu = asComputeRenderer(this.session.platform.renderer);
    if (this.pendingClear) {
      gpu.compute(this.clearKernel, [SHARC_CAPACITY / 64, 1, 1]);
      this.pendingClear = false;
    }

    const revChanged = this.lastLightingRevision >= 0 && this.lastLightingRevision !== lightingRevision;
    this.lastLightingRevision = lightingRevision;
    this.uniforms.decayFactor.value = revChanged ? 1 : 0;

    gpu.compute(this.decayKernel, [SHARC_CAPACITY / 64, 1, 1]);
    gpu.compute(this.updateKernel, [
      Math.ceil(this.gridW / 8),
      Math.ceil(this.gridH / 8),
      1,
    ]);
  }

  async readStats(renderer: WebGPURenderer): Promise<SharcCacheStats> {
    if (this.uniforms.enabled.value < 0.5) {
      return {
        enabled: false,
        capacity: SHARC_CAPACITY,
        occupiedEntries: 0,
        occupancyFraction: 0,
        totalSamples: 0,
        meanCachedLuma: 0,
        maxCachedLuma: 0,
        frameAgeEvictions: 0,
        nonFiniteCount: 0,
      };
    }
    const gpu = asComputeRenderer(renderer);
    gpu.compute(this.statsClearKernel);
    gpu.compute(this.statsSampleKernel, [SHARC_CAPACITY / 64, 1, 1]);
    const raw = new Uint32Array(await gpu.getArrayBufferAsync(this.statsAttr));
    const occupied = raw[0] ?? 0;
    const totalSamples = raw[1] ?? 0;
    const lumaSum = (raw[2] ?? 0) / 1000;
    const nonFinite = raw[3] ?? 0;
    const maxCachedLuma = (raw[5] ?? 0) / 1000;
    const frameAgeEvictions = raw[6] ?? 0;
    return {
      enabled: true,
      capacity: SHARC_CAPACITY,
      occupiedEntries: occupied,
      occupancyFraction: occupied / SHARC_CAPACITY,
      totalSamples,
      meanCachedLuma: occupied > 0 ? lumaSum / occupied : 0,
      maxCachedLuma,
      frameAgeEvictions,
      nonFiniteCount: nonFinite,
    };
  }

  dispose(renderer: WebGPURenderer): void {
    disposeStorageAttributes(renderer, [this.keysAttr, this.dataAttr, this.agesAttr, this.statsAttr]);
  }
}
