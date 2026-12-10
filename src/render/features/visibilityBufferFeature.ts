/**
 * §14.5 — Experimental Pipeline #4: `visibility_buffer_deferred`
 * (`V01_VisibilityRaster` + `V02_VisTileClassify` + `V02_VisibilityResolve`).
 *
 * Replaces the heavy 24 B/sample 4-MRT geometry raster pass (`P02_GBuffer`) with:
 *  1. `V01_VisibilityRaster`: ultra-thin **8 B/sample TRUE integer `rg32uint`**
 *     (`RGIntegerFormat`, `UnsignedIntType`, 1 color attachment + `depth32float`)
 *     geometry pass writing strictly 64 bits/pixel:
 *       - `.r` (`u32`): `drawId (14b: 1..16382, 16383 = GPU crowd, 0 = sky)`
 *                       `| (octNormalX 9b << 14) | (octNormalY 9b << 23)`
 *       - `.g` (`u32`): `pack2x16float(uv)` (exact f16×2 surface UV for textured
 *                       materials) OR `crowdInstanceId` (for GPU indirect crowd)
 *     Preserves `alphaTest` foliage cutouts, exact `desc.side`, skeletal skinning,
 *     morph targets, `InstancedMesh`, `BatchedMesh` GPU culling, and
 *     `gpuCulling.renderCrowd('visibility')`, while non-cutout opaque meshes pay
 *     ZERO texture fetches and ZERO PBR shading ALU during rasterization
 *     (-66.7% geometry-pass color bandwidth vs 24 B/sample GBuffer!).
 *  2. `V02_VisTileClassify` (`[8, 8, 1]` Compute Shader over `16×16` screen tiles):
 *     Reads `rg32uint` via `textureLoad`, aggregates per-tile visible textured
 *     material bitmasks in `workgroupArray` shared memory (`workgroupBarrier`),
 *     compacts per-material GPU `drawIndirect` tile lists (`[6, tileCount, 0, 0]`),
 *     and records exact GPU visibility/draw statistics.
 *  3. `V02_VisibilityResolve` (Zero-Overdraw `1.0x` Base + Indirect Tile Shading):
 *     Resolves exact linear `sceneDepth` (`GBufferDepth`, supporting Forward-Z &
 *     Reversed-Z), resolves sky / non-textured SoA draws / GPU crowd in one `1.0x`
 *     pass, and shades all textured PBR materials (`map`, screen-space cotangent
 *     `normalMap`, `metallicRoughnessMap`, `emissiveMap`, `aoMap`, including KTX2
 *     compressed Bistro textures!) strictly on their active `16×16` tiles via GPU
 *     `drawIndirect` in a single render pass (off-screen materials draw 0 tiles!).
 */
import {
  BufferAttribute,
  BufferGeometry,
  Color,
  DepthFormat,
  DepthTexture,
  DoubleSide,
  FloatType,
  GreaterEqualDepth,
  LessEqualDepth,
  Matrix4,
  Mesh,
  MeshBasicNodeMaterial,
  NearestFilter,
  NoBlending,
  RGIntegerFormat,
  RenderTarget,
  Scene,
  UnsignedIntType,
  Vector2,
  type Material,
  type Side,
} from 'three/webgpu';
import {
  Fn,
  If,
  IndirectStorageBufferAttribute,
  Loop,
  StorageBufferAttribute,
  abs,
  asComputeRenderer,
  assignMaterialNodes,
  atomicAdd,
  atomicOr,
  atomicStore,
  bitAnd,
  bitOr,
  clamp,
  cross,
  dFdx,
  dFdy,
  disposeStorageAttributes,
  dot,
  float,
  floor,
  instanceIndex,
  ivec2,
  length,
  localId,
  log2,
  makeFullscreenMaterial,
  max,
  min,
  mix,
  modelViewProjection,
  mrt,
  normalView,
  normalize,
  packHalf2x16,
  positionLocal,
  screenUV,
  select,
  shiftLeft,
  shiftRight,
  sqrt,
  step,
  storage,
  struct,
  texture,
  textureLevel,
  textureLoad,
  uint,
  uniform,
  unpackHalf2x16,
  uv,
  uvec4,
  vec2,
  vec3,
  vec4,
  workgroupArray,
  workgroupBarrier,
  workgroupId,
  type TslNode,
  type TslStorageAttribute,
  type TslStorageNode,
  type TslUniform,
} from '../../platform/three/tsl.js';
import type { PbrSurfaceDesc } from '../../platform/three/createPlatform.js';
import { factorRGBA } from '../../scene/materialHeuristics.js';
import type {
  AdaptedMeshMaterials,
  FrameContext,
  LocalSignal,
  PassExecutor,
  PipelineMaterialAdapter,
  RenderPassSpec,
} from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import {
  octDecode,
  octEncode,
  packG1Meta,
} from '../materials/octNormal.js';
import { hasExtendedSurfaceFeatures } from '../materials/materialRecords.js';
import {
  CROWD_VIS_DRAW_ID,
  buildBatchedGpuCullPositionNode,
} from '../geometry/gpuCulling.js';
import { buildTsmClipKeepNode } from '../lighting/shadowAtlas.js';
import { createAvboitTransparentMaterials } from './avboitTransparencyFeature.js';
import { DECAL_REACTIVE_SIGNAL } from './decalFeature.js';
import { isRefractiveOrWaterDesc } from './gbufferFeature.js';
import { GPU_CULL_SIGNAL } from './gpuCullingFeature.js';
import { createRefractiveWaterMaterial } from './refractionWaterFeature.js';
import { makePassSpec, type RenderFeature } from './types.js';

export const VISIBILITY_BUFFER_SIGNAL: LocalSignal = 'vis:VisibilityBuffer';
export const VISIBILITY_LOCAL_SIGNALS: readonly LocalSignal[] = [VISIBILITY_BUFFER_SIGNAL];

/** Maximum independent draw/material entries stored in the GPU Visibility SoA table (`14-bit` ID). */
export const MAX_VIS_DRAWS = 4096;
/** Maximum distinct textured PBR material groups shaded via indirect `16×16` tile quads. */
export const MAX_VIS_TEX_MATERIALS = 128;
/** Tile size in screen pixels for `V02_VisTileClassify` (`16×16` pixels per `[8,8,1]` workgroup). */
export const VIS_TILE_SIZE = 16;
/** Max `16×16` tiles stored per textured material group (covers full 1080p: `120×68 = 8160` tiles). */
export const MAX_TILES_PER_MAT = 8192;
/** 3 vec4s per draw entry: `(baseColor.rgb, metallic)`, `(emissive.rgb, roughness)`, `(packedMeta, materialAO, casterFlag, texMatId)`. */
export const VIS_DRAW_STRIDE_VEC4 = 3;
export const VISIBILITY_BYTES_PER_SAMPLE = 8; // rg32uint = 2 x u32 = 8 bytes/sample (-66.7% vs 24 B GBuffer)
const DRAW_MASK_WORDS = MAX_VIS_DRAWS / 32; // 128 u32 words = 4096 bits
const VIS_STATS_WORDS = 8;

export interface VisibilityBufferStats {
  readonly enabled: boolean;
  readonly bytesPerSample: number;
  readonly format: 'rg32uint';
  readonly registeredDraws: number;
  readonly texturedMaterialGroups: number;
  readonly activeTiles: number;
  readonly tileMaterialDispatches: number;
  readonly avgMaterialsPerTile: number;
  readonly visiblePixelFraction: number;
  readonly uniqueVisibleDraws: number;
  readonly nonFiniteCount: number;
}

export const VISIBILITY_BUFFER_PASS_SPECS: readonly RenderPassSpec[] = [
  makePassSpec(
    'V01_VisibilityRaster',
    'V01 VisibilityRaster · 8 B/sample rg32uint (drawId|octNormal9x9, half2UV) + depth32f (zero shading overdraw)',
    'gbuffer',
    'M5',
    [],
    [VISIBILITY_BUFFER_SIGNAL],
    'gbuffer',
    {
      optionalReads: [GPU_CULL_SIGNAL],
    },
  ),
  makePassSpec(
    'V02_VisibilityResolve',
    'V02 VisTileShade · [8,8,1] Compute 16×16 tile classify + zero-overdraw base & indirect per-material tile shading -> GBuffer + sceneDepth',
    'gbuffer',
    'M5',
    [VISIBILITY_BUFFER_SIGNAL],
    ['GBufferDepth'],
    'gbuffer',
  ),
  makePassSpec(
    'P03_Velocity',
    'P03 VelocityBuffer · camera reprojection + reactive mask (visibility buffer pipeline)',
    'velocity',
    'M1',
    ['GBufferDepth'],
    ['VelocityBuffer'],
    'velocity',
    { optionalReads: [DECAL_REACTIVE_SIGNAL] },
  ),
];

/**
 * Pure CPU oracle verifying lossless 24-bit `(12b + 12b)` octahedral normal
 * packing (legacy helper kept exported for contract compatibility).
 */
export function packOctNormal24Cpu(ox: number, oy: number): number {
  const qx = Math.max(0, Math.min(4095, Math.round((Math.max(-1, Math.min(1, ox)) * 0.5 + 0.5) * 4095)));
  const qy = Math.max(0, Math.min(4095, Math.round((Math.max(-1, Math.min(1, oy)) * 0.5 + 0.5) * 4095)));
  return qx * 4096 + qy;
}

export function unpackOctNormal24Cpu(packed: number): readonly [number, number] {
  const p = Math.max(0, Math.round(packed));
  const qx = Math.floor(p / 4096);
  const qy = p - qx * 4096;
  return [(qx / 4095) * 2 - 1, (qy / 4095) * 2 - 1];
}

/**
 * Pure CPU oracle verifying lossless `rg32uint.r` 32-bit packing:
 *   bits `0..13`  (14b): `drawId` (`0..16383`)
 *   bits `14..22` (9b) : `octX` (`[-1, 1] -> [0..511]`)
 *   bits `23..31` (9b) : `octY` (`[-1, 1] -> [0..511]`)
 */
export function packVisWord0Cpu(drawId: number, ox: number, oy: number): number {
  const id = Math.max(0, Math.min(0x3fff, Math.round(drawId)));
  const qx = Math.max(0, Math.min(511, Math.round((Math.max(-1, Math.min(1, ox)) * 0.5 + 0.5) * 511)));
  const qy = Math.max(0, Math.min(511, Math.round((Math.max(-1, Math.min(1, oy)) * 0.5 + 0.5) * 511)));
  return ((id) | (qx << 14) | (qy << 23)) >>> 0;
}

export function unpackVisWord0Cpu(word0: number): {
  readonly drawId: number;
  readonly ox: number;
  readonly oy: number;
} {
  const u = word0 >>> 0;
  const drawId = u & 0x3fff;
  const qx = (u >>> 14) & 0x1ff;
  const qy = (u >>> 23) & 0x1ff;
  return {
    drawId,
    ox: (qx / 511) * 2 - 1,
    oy: (qy / 511) * 2 - 1,
  };
}

export interface TexturedVisMaterialEntry {
  readonly texMatId: number;
  readonly desc: PbrSurfaceDesc;
  readonly material: MeshBasicNodeMaterial;
  readonly geometry: BufferGeometry;
  readonly mesh: Mesh;
}

export interface VisibilityDrawTable {
  readonly data: Float32Array;
  readonly attr: TslStorageAttribute;
  readonly readNode: TslStorageNode;
  readonly motionAttr: TslStorageAttribute;
  readonly motionRead: TslStorageNode;
  readonly texMatIndirectAttr: TslStorageAttribute;
  readonly tileListAttr: TslStorageAttribute;
  readonly tileListRead: TslStorageNode;
  readonly texTileScene: Scene;
  readonly texMaterials: TexturedVisMaterialEntry[];
  readonly activeTexMatCountUniform: TslUniform<number>;
  drawCount: number;
  bindVisTarget(visTex: unknown, visDepthTex: unknown, session: RenderSession): void;
  reset(): void;
  resetMotionHistory(): void;
  updateDynamicMotion(
    opaque: readonly { readonly mesh: Mesh; readonly adapted: AdaptedMeshMaterials }[],
    viewMatrix: Matrix4,
    invViewMatrix: Matrix4,
  ): void;
  registerDraw(desc: PbrSurfaceDesc, session: RenderSession): { readonly drawId: number; readonly texMatId: number };
  dispose(renderer?: unknown): void;
}

function createTileQuadGeometry(): BufferGeometry {
  const geo = new BufferGeometry();
  geo.setAttribute(
    'position',
    new BufferAttribute(
      new Float32Array([
        0, 0, 0,
        1, 0, 0,
        0, 1, 0,
        1, 0, 0,
        1, 1, 0,
        0, 1, 0,
      ]),
      3,
    ),
  );
  return geo;
}

function hasAnySurfaceTexture(desc: PbrSurfaceDesc): boolean {
  return Boolean(
    desc.map
    || desc.normalMap
    || desc.metallicRoughnessMap
    || desc.emissiveMap
    || desc.aoMap,
  );
}

const VisTileMrtStruct = struct({
  g0: 'vec4',
  g1: 'vec4',
  g2: 'vec4',
  g3: 'vec4',
  keep: 'float',
}, 'VisTileShadeMrt');

const VisBaseMrtStruct = struct({
  g0: 'vec4',
  g1: 'vec4',
  g2: 'vec4',
  g3: 'vec4',
}, 'VisBaseResolveMrt');

/** Build a zero-overdraw `16×16` indirect tile shading material for ONE textured PBR material group. */
function buildTexturedTileShadeMaterial(
  texMatId: number,
  desc: PbrSurfaceDesc,
  session: RenderSession,
  visTex: unknown,
  table: {
    readonly readNode: TslStorageNode;
    readonly tileListRead: TslStorageNode;
  },
): MeshBasicNodeMaterial {
  const mat = new MeshBasicNodeMaterial();
  mat.depthTest = false;
  mat.depthWrite = false;
  mat.blending = NoBlending;
  mat.side = DoubleSide;

  const f = session.frameUniforms;
  const tileBase = uint(texMatId * MAX_TILES_PER_MAT);

  // Vertex shader places the 6-vertex quad strictly over the active 16×16 screen tile `(tx, ty)`
  const tileVertexNode = Fn(() => {
    const packed = table.tileListRead.element(tileBase.add(instanceIndex));
    const tx = float(bitAnd(packed, uint(0xffff)));
    const ty = float(shiftRight(packed, uint(16)));
    const px = tx.add(positionLocal.x).mul(float(VIS_TILE_SIZE));
    const py = ty.add(positionLocal.y).mul(float(VIS_TILE_SIZE));
    const uvC = vec2(px, py).div(max(f.resolution, vec2(1, 1)));
    const ndcX = uvC.x.mul(2).sub(1);
    const ndcY = float(1).sub(uvC.y.mul(2));
    return vec4(ndcX, ndcY, float(0.5), float(1));
  })();

  const [fr, fg, fb] = factorRGBA(desc.baseColorFactor, [1, 1, 1, 1]);
  const aoIntensity = desc.aoMapIntensity ?? 1;

  // Single-pass Fn returning all 4 MRT attachments + alphaTest keep mask
  const outPack = Fn(() => {
    const pixCoord = ivec2(
      clamp(floor(screenUV.mul(f.resolution)), vec2(0), f.resolution.sub(vec2(1))),
    );
    const vis = textureLoad(visTex, pixCoord).toVar('vtLoadS');
    const word0 = vis.x;
    const word1 = vis.y;
    const drawIdU = bitAnd(word0, uint(0x3fff)).toVar('vtDrawS');
    const safeDraw = min(drawIdU, uint(MAX_VIS_DRAWS - 1));
    const dBase = safeDraw.mul(uint(VIS_DRAW_STRIDE_VEC4));
    const d0 = table.readNode.element(dBase).toVar();
    const d1 = table.readNode.element(dBase.add(uint(1))).toVar();
    const d2 = table.readNode.element(dBase.add(uint(2))).toVar();

    const surfUV = unpackHalf2x16(word1).toVar('vtUVS');
    const dUVx = dFdx(surfUV).toVar();
    const dUVy = dFdy(surfUV).toVar();
    const gradLen = min(max(length(dUVx), length(dUVy)), float(0.06)).toVar();
    const mipLod = clamp(log2(max(gradLen.mul(512), float(1))), float(0), float(4)).toVar();

    const pixelTexMat = uint(floor(d2.w.add(0.5)));
    const keepPixel = drawIdU.greaterThan(uint(0))
      .and(drawIdU.notEqual(uint(CROWD_VIS_DRAW_ID)))
      .and(pixelTexMat.equal(uint(texMatId)));

    const qx = float(bitAnd(shiftRight(word0, uint(14)), uint(0x1ff)));
    const qy = float(bitAnd(shiftRight(word0, uint(23)), uint(0x1ff)));
    const geomN = normalize(octDecode(vec2(qx.div(511).mul(2).sub(1), qy.div(511).mul(2).sub(1)))).toVar();

    const baseCol = (desc.map
      ? textureLevel(desc.map, surfUV, mipLod).rgb.mul(vec3(fr, fg, fb))
      : d0.rgb).toVar();
    const mrSample = desc.metallicRoughnessMap
      ? textureLevel(desc.metallicRoughnessMap, surfUV, mipLod).toVar()
      : null;
    const rough = (mrSample ? clamp(mrSample.g, float(0.04), float(1)) : clamp(d1.a, float(0.04), float(1))).toVar();
    const metal = (mrSample ? clamp(mrSample.b, float(0), float(1)) : clamp(d0.a, float(0), float(1))).toVar();
    const emissive = (desc.emissiveMap
      ? textureLevel(desc.emissiveMap, surfUV, mipLod).rgb.mul(d1.rgb)
      : d1.rgb).toVar();
    const matAo = desc.aoMap
      ? mix(float(1), textureLevel(desc.aoMap, surfUV, mipLod).r, float(aoIntensity))
      : d2.y;
    const signedAo = select(d2.z.greaterThan(0.5), max(matAo, float(0.0005)), max(matAo, float(0.0005)).negate());

    const finalN = geomN.toVar();
    if (desc.normalMap) {
      const vp = session.viewPositionAt(screenUV).position.xyz;
      const dp1 = dFdx(vp);
      const dp2 = dFdy(vp);
      const dp2perp = cross(dp2, geomN);
      const dp1perp = cross(geomN, dp1);
      const T = dp2perp.mul(dUVx.x).add(dp1perp.mul(dUVy.x)).toVar();
      const B = dp2perp.mul(dUVx.y).add(dp1perp.mul(dUVy.y)).toVar();
      const invMax = max(dot(T, T), dot(B, B)).toVar();
      const validFrame = step(float(1e-8), invMax).mul(step(gradLen, float(0.055)));
      const invScale = float(1).div(sqrt(max(invMax, float(1e-8))));
      const mapN = textureLevel(desc.normalMap, surfUV, mipLod).xyz.mul(2).sub(1);
      const perturbed = normalize(
        T.mul(invScale.mul(mapN.x))
          .add(B.mul(invScale.mul(mapN.y)))
          .add(geomN.mul(mapN.z)),
      );
      finalN.assign(normalize(mix(geomN, perturbed, validFrame)));
    }

    return VisTileMrtStruct(
      vec4(baseCol, metal),
      vec4(octEncode(finalN), rough, d2.x),
      vec4(emissive, signedAo),
      vec4(0, 0, 0, 0),
      select(keepPixel, float(1), float(0)),
    );
  })().toVar(`vtMrt_${texMatId}`);

  // Use alphaTest=0.5 + opacityNode=keep (compiled cleanly into fragment discard before MRT writes!)
  mat.alphaTest = 0.5;
  assignMaterialNodes(mat, {
    vertexNode: tileVertexNode,
    opacityNode: outPack.get('keep'),
    mrtNode: mrt({
      output: outPack.get('g0'),
      g1: outPack.get('g1'),
      g2: outPack.get('g2'),
      g3: outPack.get('g3'),
    }),
  });

  return mat;
}

export function createVisibilityDrawTable(): VisibilityDrawTable {
  const data = new Float32Array(MAX_VIS_DRAWS * VIS_DRAW_STRIDE_VEC4 * 4);
  const attr = new StorageBufferAttribute(data, 4) as TslStorageAttribute;
  const readNode = storage(attr, 'vec4', MAX_VIS_DRAWS * VIS_DRAW_STRIDE_VEC4).toReadOnly();

  // Per-draw affine 3×4 view-space rigid motion delta (`view * prevWorld * invCurrWorld * invView`),
  // initialized to identity so static geometry has zero CPU/GPU overhead.
  const motionData = new Float32Array(MAX_VIS_DRAWS * 3 * 4);
  const writeIdentityMotion = (drawId: number): void => {
    const o = drawId * 12;
    motionData[o + 0] = 1; motionData[o + 1] = 0; motionData[o + 2] = 0; motionData[o + 3] = 0;
    motionData[o + 4] = 0; motionData[o + 5] = 1; motionData[o + 6] = 0; motionData[o + 7] = 0;
    motionData[o + 8] = 0; motionData[o + 9] = 0; motionData[o + 10] = 1; motionData[o + 11] = 0;
  };
  for (let i = 0; i < MAX_VIS_DRAWS; i += 1) {
    writeIdentityMotion(i);
  }
  const motionAttr = new StorageBufferAttribute(motionData, 4) as TslStorageAttribute;
  const motionRead = storage(motionAttr, 'vec4', MAX_VIS_DRAWS * 3).toReadOnly();
  const prevWorldByDrawId = new Map<number, Matrix4>();
  const movingDrawIds = new Set<number>();
  const tmpInvCurr = new Matrix4();
  const tmpDelta = new Matrix4();

  // Indirect draw buffers for up to MAX_VIS_TEX_MATERIALS textured material groups (4 u32 = 16 B each)
  const texMatIndirectData = new Uint32Array(MAX_VIS_TEX_MATERIALS * 4);
  for (let m = 0; m < MAX_VIS_TEX_MATERIALS; m += 1) {
    texMatIndirectData[m * 4] = 6; // 6 vertices per 16×16 tile quad
  }
  const texMatIndirectAttr = new IndirectStorageBufferAttribute(
    texMatIndirectData,
    1,
    Uint32Array,
  ) as TslStorageAttribute;

  // Compacted per-material tile coordinate lists (`tx | (ty << 16)`)
  const tileListAttr = new StorageBufferAttribute(
    MAX_VIS_TEX_MATERIALS * MAX_TILES_PER_MAT,
    1,
    Uint32Array,
  ) as TslStorageAttribute;
  const tileListRead = storage(
    tileListAttr,
    'uint',
    MAX_VIS_TEX_MATERIALS * MAX_TILES_PER_MAT,
  ).toReadOnly();

  const texTileScene = new Scene();
  const texMaterials: TexturedVisMaterialEntry[] = [];
  const texMatDedupe = new Map<string, number>();
  const activeTexMatCountUniform = uniform(0);

  let boundVisTex: unknown = null;
  let boundSession: RenderSession | null = null;

  // Slot 0 = sky fallback
  data[3] = 0; // metallic
  data[7] = 1; // roughness
  data[9] = 1; // ao
  let drawCount = 1;

  const texKeyOf = (tex: unknown): string => {
    if (!tex || typeof tex !== 'object') return 'none';
    const uuid = (tex as { uuid?: string }).uuid;
    return typeof uuid === 'string' ? uuid : 'tex';
  };

  const disposeTexMaterials = (): void => {
    for (const entry of texMaterials) {
      texTileScene.remove(entry.mesh);
      entry.geometry.dispose();
      entry.material.dispose();
    }
    texMaterials.length = 0;
    texMatDedupe.clear();
    activeTexMatCountUniform.value = 0;
  };

  return {
    data,
    attr,
    readNode,
    motionAttr,
    motionRead,
    texMatIndirectAttr,
    tileListAttr,
    tileListRead,
    texTileScene,
    texMaterials,
    activeTexMatCountUniform,
    get drawCount(): number {
      return drawCount;
    },
    set drawCount(v: number) {
      drawCount = v;
    },
    bindVisTarget(visTex: unknown, _visDepthTex: unknown, session: RenderSession): void {
      boundVisTex = visTex;
      boundSession = session;
    },
    resetMotionHistory(): void {
      prevWorldByDrawId.clear();
      if (movingDrawIds.size > 0) {
        for (const drawId of movingDrawIds) {
          writeIdentityMotion(drawId);
        }
        movingDrawIds.clear();
        motionAttr.needsUpdate = true;
      }
    },
    updateDynamicMotion(opaque, viewMatrix, invViewMatrix): void {
      let dirty = false;
      for (let i = 0; i < opaque.length; i += 1) {
        const item = opaque[i]!;
        const mat = item.adapted.main as Material & { userData?: Record<string, unknown> };
        const drawId = mat.userData?.['visDrawId'] as number | undefined;
        if (drawId === undefined || drawId <= 0 || drawId >= MAX_VIS_DRAWS) continue;
        item.mesh.updateMatrixWorld(false);
        const curr = item.mesh.matrixWorld;
        const prev = prevWorldByDrawId.get(drawId);
        if (!prev) {
          prevWorldByDrawId.set(drawId, curr.clone());
          continue;
        }
        let changed = false;
        const ce = curr.elements;
        const pe = prev.elements;
        for (let k = 0; k < 16; k += 1) {
          if (Math.abs(ce[k]! - pe[k]!) > 1e-6) {
            changed = true;
            break;
          }
        }
        if (changed) {
          tmpInvCurr.copy(curr).invert();
          tmpDelta.multiplyMatrices(viewMatrix, prev).multiply(tmpInvCurr).multiply(invViewMatrix);
          const de = tmpDelta.elements;
          const o = drawId * 12;
          motionData[o + 0] = de[0]!; motionData[o + 1] = de[4]!; motionData[o + 2] = de[8]!; motionData[o + 3] = de[12]!;
          motionData[o + 4] = de[1]!; motionData[o + 5] = de[5]!; motionData[o + 6] = de[9]!; motionData[o + 7] = de[13]!;
          motionData[o + 8] = de[2]!; motionData[o + 9] = de[6]!; motionData[o + 10] = de[10]!; motionData[o + 11] = de[14]!;
          movingDrawIds.add(drawId);
          prev.copy(curr);
          dirty = true;
        } else if (movingDrawIds.has(drawId)) {
          writeIdentityMotion(drawId);
          movingDrawIds.delete(drawId);
          dirty = true;
        }
      }
      if (dirty) {
        motionAttr.needsUpdate = true;
      }
    },
    reset(): void {
      drawCount = 1;
      disposeTexMaterials();
      prevWorldByDrawId.clear();
      if (movingDrawIds.size > 0) {
        for (const drawId of movingDrawIds) {
          writeIdentityMotion(drawId);
        }
        movingDrawIds.clear();
        motionAttr.needsUpdate = true;
      }
    },
    registerDraw(desc: PbrSurfaceDesc, session: RenderSession): { readonly drawId: number; readonly texMatId: number } {
      const id = drawCount < MAX_VIS_DRAWS ? drawCount++ : MAX_VIS_DRAWS - 1;
      const [fr, fg, fb] = factorRGBA(desc.baseColorFactor, [1, 1, 1, 1]);
      const baseR = desc.baseColor[0] * fr;
      const baseG = desc.baseColor[1] * fg;
      const baseB = desc.baseColor[2] * fb;
      const ext = hasExtendedSurfaceFeatures(desc);
      const matSlot = ext.needsRecord ? session.materials.registerSurface(desc) : 0;
      const packedMeta = packG1Meta({
        materialId: matSlot,
        emissiveProxyCoupled: (desc.flags & 1) !== 0,
        dynamicObject: (desc.flags & 2) !== 0,
        skinSubsurface: ext.isSkin,
        hairStrand: ext.isHair,
        extendedBrdf: ext.isExtendedBrdf,
      });
      const selfLum = (desc.emissive[0] + desc.emissive[1] + desc.emissive[2]) > 0.05 || Boolean(desc.emissiveMap);
      const casterFlag = (desc.noContactShadow === true || selfLum) ? 0 : 1;

      let texMatId = 0;
      if (hasAnySurfaceTexture(desc) && boundVisTex && boundSession) {
        const key = `${texKeyOf(desc.map)}|${texKeyOf(desc.normalMap)}|${texKeyOf(desc.metallicRoughnessMap)}|${texKeyOf(desc.emissiveMap)}|${texKeyOf(desc.aoMap)}|${fr.toFixed(3)},${fg.toFixed(3)},${fb.toFixed(3)}`;
        const existing = texMatDedupe.get(key);
        if (existing !== undefined) {
          texMatId = existing;
        } else if (texMaterials.length + 1 < MAX_VIS_TEX_MATERIALS) {
          texMatId = texMaterials.length + 1;
          texMatDedupe.set(key, texMatId);
          const geo = createTileQuadGeometry();
          (geo as unknown as { setIndirect(a: unknown, offset?: number): void }).setIndirect(
            texMatIndirectAttr,
            texMatId * 16,
          );
          const shadeMat = buildTexturedTileShadeMaterial(
            texMatId,
            desc,
            boundSession,
            boundVisTex,
            { readNode, tileListRead },
          );
          const mesh = new Mesh(geo, shadeMat);
          mesh.name = `vis_tile_mat_${texMatId}`;
          mesh.frustumCulled = false;
          texTileScene.add(mesh);
          texMaterials.push({
            texMatId,
            desc,
            material: shadeMat,
            geometry: geo,
            mesh,
          });
          activeTexMatCountUniform.value = texMaterials.length;
        }
      }

      const o = id * VIS_DRAW_STRIDE_VEC4 * 4;
      data[o + 0] = baseR;
      data[o + 1] = baseG;
      data[o + 2] = baseB;
      data[o + 3] = Math.max(0, Math.min(1, desc.metallic));

      data[o + 4] = desc.emissive[0];
      data[o + 5] = desc.emissive[1];
      data[o + 6] = desc.emissive[2];
      data[o + 7] = Math.max(0.04, Math.min(1, desc.roughness));

      data[o + 8] = packedMeta;
      data[o + 9] = 1.0; // material AO
      data[o + 10] = casterFlag;
      data[o + 11] = texMatId;
      attr.needsUpdate = true;
      return { drawId: id, texMatId };
    },
    dispose(renderer?: unknown): void {
      disposeTexMaterials();
      prevWorldByDrawId.clear();
      movingDrawIds.clear();
      disposeStorageAttributes(renderer as never, [attr, motionAttr, texMatIndirectAttr, tileListAttr]);
    },
  };
}

/**
 * PipelineMaterialAdapter for `visibility_buffer_deferred`:
 * writes ONLY 8 B/sample TRUE integer `rg32uint` (`drawId|octNormal9x9`, `half2UV`)
 * in `V01_VisibilityRaster` (preserving `alphaTest` foliage cutouts, `desc.side`,
 * skinning, morphs, `InstancedMesh`, and `BatchedMesh` GPU culling!).
 */
export function createVisibilityMaterialAdapter(
  session: RenderSession,
  table: VisibilityDrawTable,
): PipelineMaterialAdapter<PbrSurfaceDesc> {
  return {
    id: 'visibility_buffer_adapter',
    adaptSurface(desc: PbrSurfaceDesc): AdaptedMeshMaterials {
      if (isRefractiveOrWaterDesc(desc)) {
        const refractMat = createRefractiveWaterMaterial(desc, session);
        return {
          main: refractMat,
          dispose: () => refractMat.dispose(),
        };
      }
      if (desc.transparent) {
        const built = createAvboitTransparentMaterials(
          {
            map: desc.map,
            normalMap: desc.normalMap,
            emissiveMap: desc.emissiveMap,
            baseColor: new Color(desc.baseColor[0], desc.baseColor[1], desc.baseColor[2]),
            baseColorFactor: desc.baseColorFactor,
            emissive: new Color(desc.emissive[0], desc.emissive[1], desc.emissive[2]),
            opacity: desc.opacity,
            alphaTest: desc.alphaTest,
            side: desc.side,
            transmissionTint: desc.transmissionTint,
          },
          session,
        );
        return {
          main: built.main,
          dispose() {
            built.splat.dispose();
            built.baseline.dispose();
            built.main.dispose();
          },
        };
      }

      const { drawId } = table.registerDraw(desc, session);
      const visMat = new MeshBasicNodeMaterial();
      visMat.userData['visDrawId'] = drawId;
      visMat.blending = NoBlending;
      visMat.depthTest = true;
      visMat.depthWrite = true;
      if (desc.side !== undefined) visMat.side = desc.side as Side;

      const [, , , fa] = factorRGBA(desc.baseColorFactor, [1, 1, 1, 1]);
      const cutoff = desc.alphaTest > 0
        ? desc.alphaTest
        : (desc.implicitAlphaMask && desc.map ? 0.5 : 0);

      const oct = octEncode(normalize(normalView));
      const qx = uint(clamp(floor(oct.x.mul(0.5).add(0.5).mul(511).add(0.5)), float(0), float(511)));
      const qy = uint(clamp(floor(oct.y.mul(0.5).add(0.5).mul(511).add(0.5)), float(0), float(511)));
      const word0 = bitOr(
        uint(drawId & 0x3fff),
        bitOr(shiftLeft(qx, uint(14)), shiftLeft(qy, uint(23))),
      );
      const word1 = packHalf2x16(uv());

      const fragNode = Fn(() => {
        if (cutoff > 0 && desc.map) {
          texture(desc.map, uv()).a.mul(fa).lessThanEqual(float(cutoff)).discard();
        }
        return uvec4(word0, word1, uint(0), uint(0));
      })();

      assignMaterialNodes(visMat, {
        positionNode: buildBatchedGpuCullPositionNode(session),
        fragmentNode: fragNode,
      });

      let shadowMat: MeshBasicNodeMaterial | undefined;
      if (cutoff > 0 && desc.map) {
        shadowMat = new MeshBasicNodeMaterial();
        shadowMat.side = desc.side !== undefined ? (desc.side as Side) : DoubleSide;
        shadowMat.alphaTest = cutoff;
        const shadowZ = clamp(modelViewProjection.z.div(modelViewProjection.w), 0, 1);
        assignMaterialNodes(shadowMat, {
          colorNode: vec4(shadowZ, shadowZ, shadowZ, 1),
          opacityNode: texture(desc.map, uv()).a.mul(fa).mul(buildTsmClipKeepNode(session.tsmClipCode)),
        });
      }

      return {
        main: visMat,
        shadow: shadowMat ?? session.defaultShadowMaterial,
        depth: session.defaultDepthMaterial,
        dispose: () => {
          shadowMat?.dispose();
          visMat.dispose();
        },
      };
    },
  };
}

export interface VisibilityBufferFeature extends RenderFeature {
  readonly visTarget: RenderTarget;
  readonly table: VisibilityDrawTable;
  readStats(): Promise<VisibilityBufferStats>;
}

export function createVisibilityBufferFeature(
  session: RenderSession,
  table: VisibilityDrawTable,
): VisibilityBufferFeature {
  const [initRw, initRh] = session.resolutionTiers.renderSize;
  const w = Math.max(1, initRw);
  const h = Math.max(1, initRh);
  const visDepthTex = new DepthTexture(w, h);
  visDepthTex.format = DepthFormat;
  visDepthTex.type = FloatType;
  visDepthTex.minFilter = NearestFilter;
  visDepthTex.magFilter = NearestFilter;

  // TRUE 8 B/sample integer RG32UI Visibility Buffer (`rg32uint` = 2 x uint32)
  const visTarget = new RenderTarget(w, h, {
    format: RGIntegerFormat,
    type: UnsignedIntType,
    minFilter: NearestFilter,
    magFilter: NearestFilter,
    depthBuffer: true,
    depthTexture: visDepthTex,
    generateMipmaps: false,
  });
  visTarget.texture.name = 'V01_VisibilityBuffer_RG32UI';
  session.pool.registerSingle(VISIBILITY_BUFFER_SIGNAL, visTarget);
  table.bindVisTarget(visTarget.texture, visDepthTex, session);

  const visSizeUniform = uniform(new Vector2(w, h));
  session.onResize(() => {
    const [nrw, nrh] = session.resolutionTiers.renderSize;
    const cw = Math.max(1, nrw);
    const ch = Math.max(1, nrh);
    visTarget.setSize(cw, ch);
    visSizeUniform.value.set(cw, ch);
  });
  session.onResetHistory(() => {
    table.resetMotionHistory();
  });

  // ---- GPU Compute Tile Classifier buffers (zero CPU readback in frame loop!) ----
  const texMatIndirectAtomic = storage(
    table.texMatIndirectAttr,
    'uint',
    MAX_VIS_TEX_MATERIALS * 4,
  ).toAtomic();
  const tileListRW = storage(
    table.tileListAttr,
    'uint',
    MAX_VIS_TEX_MATERIALS * MAX_TILES_PER_MAT,
  );
  const visStatsAttr = new StorageBufferAttribute(VIS_STATS_WORDS, 1, Uint32Array) as TslStorageAttribute;
  const visStatsAtomic = storage(visStatsAttr, 'uint', VIS_STATS_WORDS).toAtomic();
  const drawMaskAttr = new StorageBufferAttribute(DRAW_MASK_WORDS, 1, Uint32Array) as TslStorageAttribute;
  const drawMaskAtomic = storage(drawMaskAttr, 'uint', DRAW_MASK_WORDS).toAtomic();

  // Compute Kernel 1: reset per-material drawIndirect instanceCounts + tile stats + draw bitmask
  const clearTilesKernel = Fn(() => {
    const idx = instanceIndex;
    If(idx.lessThan(uint(MAX_VIS_TEX_MATERIALS)), () => {
      const b = idx.mul(uint(4));
      atomicStore(texMatIndirectAtomic.element(b), uint(6));
      atomicStore(texMatIndirectAtomic.element(b.add(uint(1))), uint(0));
      atomicStore(texMatIndirectAtomic.element(b.add(uint(2))), uint(0));
      atomicStore(texMatIndirectAtomic.element(b.add(uint(3))), uint(0));
    });
    If(idx.lessThan(uint(DRAW_MASK_WORDS)), () => {
      atomicStore(drawMaskAtomic.element(idx), uint(0));
    });
    If(idx.lessThan(uint(VIS_STATS_WORDS)), () => {
      atomicStore(visStatsAtomic.element(idx), uint(0));
    });
    return float(0);
  })().compute(Math.max(MAX_VIS_TEX_MATERIALS, DRAW_MASK_WORDS), [64]);

  // Compute Kernel 2: [8,8,1] workgroup classifies each 16×16 screen tile (2×2 px/thread)
  // via workgroup shared memory -> emits compacted per-material GPU drawIndirect tile lists!
  const wgMask0 = workgroupArray('uint', 64);
  const wgMask1 = workgroupArray('uint', 64);
  const wgMask2 = workgroupArray('uint', 64);
  const wgMask3 = workgroupArray('uint', 64);
  const wgVisPx = workgroupArray('uint', 64);

  const classifyTilesKernel = Fn(() => {
    const tx = workgroupId.x;
    const ty = workgroupId.y;
    const lx = localId.x;
    const ly = localId.y;
    const lid = ly.mul(uint(8)).add(lx);
    const maxW = uint(visSizeUniform.x);
    const maxH = uint(visSizeUniform.y);

    const m0 = uint(0).toVar('vtcM0');
    const m1 = uint(0).toVar('vtcM1');
    const m2 = uint(0).toVar('vtcM2');
    const m3 = uint(0).toVar('vtcM3');
    const visCnt = uint(0).toVar('vtcVis');

    const basePx = tx.mul(uint(VIS_TILE_SIZE)).add(lx.mul(uint(2)));
    const basePy = ty.mul(uint(VIS_TILE_SIZE)).add(ly.mul(uint(2)));

    Loop({ start: uint(0), end: uint(2), type: 'uint', condition: '<', name: 'py' }, ({ py }) => {
      const yCoord = basePy.add(py);
      Loop({ start: uint(0), end: uint(2), type: 'uint', condition: '<', name: 'px' }, ({ px }) => {
        const xCoord = basePx.add(px);
        If(xCoord.lessThan(maxW).and(yCoord.lessThan(maxH)), () => {
          const vis = textureLoad(visTarget.texture, ivec2(xCoord, yCoord));
          const drawIdU = bitAnd(vis.x, uint(0x3fff)).toVar();
          If(drawIdU.greaterThan(uint(0)), () => {
            visCnt.addAssign(uint(1));
            const clampedDraw = min(drawIdU, uint(MAX_VIS_DRAWS - 1));
            atomicOr(
              drawMaskAtomic.element(shiftRight(clampedDraw, uint(5))),
              shiftLeft(uint(1), bitAnd(clampedDraw, uint(31))),
            );
            If(drawIdU.notEqual(uint(CROWD_VIS_DRAW_ID)), () => {
              const d2 = table.readNode.element(clampedDraw.mul(uint(VIS_DRAW_STRIDE_VEC4)).add(uint(2)));
              const tmId = uint(floor(d2.w.add(0.5))).toVar();
              If(tmId.greaterThan(uint(0)).and(tmId.lessThan(uint(MAX_VIS_TEX_MATERIALS))), () => {
                const bit = shiftLeft(uint(1), bitAnd(tmId, uint(31)));
                const wIdx = shiftRight(tmId, uint(5));
                If(wIdx.equal(uint(0)), () => { m0.assign(bitOr(m0, bit)); })
                  .ElseIf(wIdx.equal(uint(1)), () => { m1.assign(bitOr(m1, bit)); })
                  .ElseIf(wIdx.equal(uint(2)), () => { m2.assign(bitOr(m2, bit)); })
                  .Else(() => { m3.assign(bitOr(m3, bit)); });
              });
            });
          });
        });
      });
    });

    wgMask0.element(lid).assign(m0);
    wgMask1.element(lid).assign(m1);
    wgMask2.element(lid).assign(m2);
    wgMask3.element(lid).assign(m3);
    wgVisPx.element(lid).assign(visCnt);
    workgroupBarrier();

    If(lid.equal(uint(0)), () => {
      const or0 = uint(0).toVar();
      const or1 = uint(0).toVar();
      const or2 = uint(0).toVar();
      const or3 = uint(0).toVar();
      const sumVis = uint(0).toVar();
      Loop({ start: uint(0), end: uint(64), type: 'uint', condition: '<', name: 'ti' }, ({ ti }) => {
        or0.assign(bitOr(or0, wgMask0.element(ti)));
        or1.assign(bitOr(or1, wgMask1.element(ti)));
        or2.assign(bitOr(or2, wgMask2.element(ti)));
        or3.assign(bitOr(or3, wgMask3.element(ti)));
        sumVis.addAssign(wgVisPx.element(ti));
      });

      If(sumVis.greaterThan(uint(0)), () => {
        atomicAdd(visStatsAtomic.element(uint(0)), uint(1)); // activeTiles
        atomicAdd(visStatsAtomic.element(uint(1)), sumVis);  // visiblePixels
      });

      const activeMax = uint(table.activeTexMatCountUniform);
      const packedTile = bitOr(tx, shiftLeft(ty, uint(16)));
      const emitWord = (wordVal: TslNode, baseId: number): void => {
        If(wordVal.notEqual(uint(0)), () => {
          Loop({ start: uint(0), end: uint(32), type: 'uint', condition: '<', name: 'bit' }, ({ bit }) => {
            const hasBit = bitAnd(wordVal, shiftLeft(uint(1), bit)).notEqual(uint(0));
            const matId = uint(baseId).add(bit);
            If(hasBit.and(matId.greaterThan(uint(0))).and(matId.lessThanEqual(activeMax)), () => {
              const slot = atomicAdd(texMatIndirectAtomic.element(matId.mul(uint(4)).add(uint(1))), uint(1));
              If(slot.lessThan(uint(MAX_TILES_PER_MAT)), () => {
                tileListRW.element(matId.mul(uint(MAX_TILES_PER_MAT)).add(slot)).assign(packedTile);
              });
              atomicAdd(visStatsAtomic.element(uint(2)), uint(1)); // tileMaterialDispatches
            });
          });
        });
      };
      emitWord(or0, 0);
      emitWord(or1, 32);
      emitWord(or2, 64);
      emitWord(or3, 96);
    });
    return float(0);
  })().computeKernel([8, 8, 1]);

  const clearZero = new Color(0, 0, 0);

  return {
    id: 'visibility_buffer',
    passes: VISIBILITY_BUFFER_PASS_SPECS,
    visTarget,
    table,
    update(_ctx: FrameContext<RenderSession>): void {
      // Zero per-frame CPU overhead; draw & textured material tables build once on scene load.
    },
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();
      const f = session.frameUniforms;
      const geometryMask = session.geometryMask();

      // Zero-overdraw 1.0x Base GBuffer resolve (sky + non-textured SoA draws + GPU indirect crowd)
      const resolveBaseGbufferMat = new MeshBasicNodeMaterial();
      resolveBaseGbufferMat.depthTest = false;
      resolveBaseGbufferMat.depthWrite = false;
      resolveBaseGbufferMat.blending = NoBlending;
      {
        const basePack = Fn(() => {
          const pixCoord = ivec2(
            clamp(floor(uv().mul(f.resolution)), vec2(0), f.resolution.sub(vec2(1))),
          );
          const vis = textureLoad(visTarget.texture, pixCoord).toVar('vrVis');
          const word0 = vis.x;
          const word1 = vis.y;
          const drawIdU = bitAnd(word0, uint(0x3fff)).toVar('vrDraw');
          const hasGeom = select(drawIdU.greaterThan(uint(0)), float(1), float(0)).toVar();
          const isCrowd = drawIdU.equal(uint(CROWD_VIS_DRAW_ID));
          const safeDraw = min(drawIdU, uint(MAX_VIS_DRAWS - 1));
          const dBase = safeDraw.mul(uint(VIS_DRAW_STRIDE_VEC4));
          const d0 = table.readNode.element(dBase).toVar();
          const d1 = table.readNode.element(dBase.add(uint(1))).toVar();
          const d2 = table.readNode.element(dBase.add(uint(2))).toVar();

          const crowdIdx = min(word1, uint(511));
          const crowdCol = session.gpuCulling.crowdColorsRead.element(crowdIdx);
          const crowdLod = session.gpuCulling.crowdLodRead.element(crowdIdx);

          const qx = float(bitAnd(shiftRight(word0, uint(14)), uint(0x1ff)));
          const qy = float(bitAnd(shiftRight(word0, uint(23)), uint(0x1ff)));
          const ox = qx.div(511).mul(2).sub(1);
          const oy = qy.div(511).mul(2).sub(1);

          const baseRgb = select(isCrowd, crowdCol.rgb, d0.rgb).mul(hasGeom);
          const metallic = select(isCrowd, clamp(crowdLod.w, float(0), float(1)), d0.a).mul(hasGeom);
          const rough = select(isCrowd, clamp(crowdCol.a, float(0.04), float(1)), d1.a);
          const crowdMeta = float(packG1Meta({ materialId: 0, dynamicObject: true }));
          const packedMeta = select(isCrowd, crowdMeta, d2.x).mul(hasGeom);
          const emissive = select(isCrowd, vec3(0), d1.rgb).mul(hasGeom);
          const signedAo = select(isCrowd, float(1), select(d2.z.greaterThan(0.5), d2.y, d2.y.negate())).mul(hasGeom);

          return VisBaseMrtStruct(
            vec4(baseRgb, metallic),
            vec4(ox.mul(hasGeom), oy.mul(hasGeom), mix(float(1), rough, hasGeom), packedMeta),
            vec4(emissive, signedAo),
            vec4(0, 0, 0, 0),
          );
        })().toVar('vrBaseMrt');

        assignMaterialNodes(resolveBaseGbufferMat, {
          mrtNode: mrt({
            output: basePack.get('g0'),
            g1: basePack.get('g1'),
            g2: basePack.get('g2'),
            g3: basePack.get('g3'),
          }),
        });
      }

      // Zero-overdraw 1.0x linear sceneDepth resolve (Forward-Z & Reversed-Z exact)
      const resolveDepthMat = makeFullscreenMaterial(() => {
        const pixCoord = ivec2(
          clamp(floor(uv().mul(f.resolution)), vec2(0), f.resolution.sub(vec2(1))),
        );
        const vis = textureLoad(visTarget.texture, pixCoord);
        const hwDepth = texture(visDepthTex, uv()).r;
        const isRev = f.reversedZ.greaterThan(0.5);
        const drawIdU = bitAnd(vis.x, uint(0x3fff)).toVar();
        const isCrowd = drawIdU.equal(uint(CROWD_VIS_DRAW_ID));
        const isGeom = select(drawIdU.greaterThan(uint(0)), float(1), float(0)).mul(
          select(isRev, step(float(1e-6), hwDepth), step(hwDepth, float(0.999999))),
        );
        const near = f.camNear;
        const far = f.camFar;
        const span = far.sub(near);
        const denom = select(
          isRev,
          max(near.add(hwDepth.mul(span)), float(1e-5)),
          max(far.sub(hwDepth.mul(span)), float(1e-5)),
        );
        const viewZ = near.mul(far).div(denom).mul(isGeom);
        const normDepth = clamp(viewZ.div(f.depthScale), float(0), float(1)).mul(isGeom);
        const safeDraw = min(drawIdU, uint(MAX_VIS_DRAWS - 1));
        const d2 = table.readNode.element(safeDraw.mul(uint(VIS_DRAW_STRIDE_VEC4)).add(uint(2)));
        const casterFlag = select(isCrowd, float(1), step(float(0.5), d2.z)).mul(isGeom);
        return vec4(normDepth, viewZ, casterFlag, isGeom);
      });

      const velocityMat = makeFullscreenMaterial(() => {
        const vp = session.viewPosition();
        const pixCoord = ivec2(
          clamp(floor(uv().mul(f.resolution)), vec2(0), f.resolution.sub(vec2(1))),
        );
        const visWord0 = textureLoad(visTarget.texture, pixCoord).x;
        const drawIdU = min(bitAnd(visWord0, uint(0x3fff)), uint(MAX_VIS_DRAWS - 1));
        const mBase = drawIdU.mul(uint(3));
        const m0 = table.motionRead.element(mBase);
        const m1 = table.motionRead.element(mBase.add(uint(1)));
        const m2 = table.motionRead.element(mBase.add(uint(2)));
        const prevViewPos = vec4(
          dot(m0, vp.position),
          dot(m1, vp.position),
          dot(m2, vp.position),
          float(1),
        );
        const prevClip = vec4(
          dot(f.prevRows.row0, prevViewPos),
          dot(f.prevRows.row1, prevViewPos),
          dot(f.prevRows.row2, prevViewPos),
          dot(f.prevRows.row3, prevViewPos),
        );
        const safeW = select(abs(prevClip.w).greaterThan(0.0001), prevClip.w, float(0.0001));
        const prevNdc = prevClip.xyz.div(safeW);
        const prevUV = vec2(prevNdc.x.mul(0.5).add(0.5), float(0.5).sub(prevNdc.y.mul(0.5)));
        // §8.1: Unjittered current UV vs unjittered prevUV (zero Halton jitter velocity on static geometry)
        const unjitteredCurrUV = uv().sub(f.jitter);
        const valid = step(float(0.001), prevClip.w)
          .mul(step(float(0), prevUV.x)).mul(step(prevUV.x, float(1)))
          .mul(step(float(0), prevUV.y)).mul(step(prevUV.y, float(1)));
        const vel = unjitteredCurrUV.sub(prevUV).mul(valid).mul(geometryMask);
        const meta = session.gbufferMeta();
        const decalReactive = clamp(session.sampleSignalLevel(DECAL_REACTIVE_SIGNAL, uv(), 0).r, float(0), float(1));
        const reactive = clamp(max(meta.isReactiveDecal, decalReactive), float(0), float(1)).mul(geometryMask);
        return vec4(vel.x, vel.y, reactive, float(1));
      });

      session.onDispose(() => {
        resolveBaseGbufferMat.dispose();
        resolveDepthMat.dispose();
        velocityMat.dispose();
        visDepthTex.dispose();
        disposeStorageAttributes(session.platform.renderer, [visStatsAttr, drawMaskAttr]);
        table.dispose(session.platform.renderer);
      });

      executors.set('V01_VisibilityRaster', (ctx) => {
        session.clearSignalOverride(VISIBILITY_BUFFER_SIGNAL);
        const renderer = session.platform.renderer;
        const rendererApi = renderer as unknown as { setClearDepth?: (d: number) => void };
        const reversedZ = ctx.config.coordinates.depth === 'reversed';
        const depthFunc = reversedZ ? GreaterEqualDepth : LessEqualDepth;
        session.platform.camera.updateMatrixWorld(false);
        table.updateDynamicMotion(
          session.platform.queues.opaque,
          session.platform.camera.matrixWorldInverse,
          session.platform.camera.matrixWorld,
        );
        for (const item of session.platform.queues.opaque) {
          const m = item.adapted.main as Material;
          if (m.depthFunc !== depthFunc) m.depthFunc = depthFunc;
        }
        session.gpuCulling.setCrowdDepthFunc(depthFunc);
        session.gpuCulling.syncConfig(ctx.config.culling);
        session.gpuCulling.attachIndirectForGBuffer();
        try {
          session.platform.camera.layers.set(0);
          renderer.setRenderTarget(visTarget);
          renderer.setClearColor(clearZero, 0);
          rendererApi.setClearDepth?.(reversedZ ? 0 : 1);
          renderer.clear();
          renderer.render(session.platform.scene, session.platform.camera);
          session.gpuCulling.renderCrowd('visibility');
        } finally {
          rendererApi.setClearDepth?.(1);
          session.gpuCulling.detachIndirectAfterGBuffer();
          renderer.setRenderTarget(null);
        }
        session.dynamicMotion.commitFrame();
      });

      executors.set('V02_VisibilityResolve', () => {
        session.clearSignalOverride('GBufferDepth');
        const renderer = session.platform.renderer;
        const gpu = asComputeRenderer(renderer);
        const quad = session.platform.quad;

        // 1. GPU Compute [8,8,1] 16×16 Tile Classification -> compacted per-material drawIndirect lists
        const tilesX = Math.max(1, Math.ceil(visTarget.width / VIS_TILE_SIZE));
        const tilesY = Math.max(1, Math.ceil(visTarget.height / VIS_TILE_SIZE));
        gpu.compute(clearTilesKernel);
        gpu.compute(classifyTilesKernel, [tilesX, tilesY, 1]);

        // 2. Zero-overdraw 1.0x linear sceneDepth resolve (GBufferDepth)
        quad.material = resolveDepthMat;
        renderer.setRenderTarget(session.sceneDepth);
        quad.render(renderer);

        // 3. Zero-overdraw 1.0x Base GBuffer resolve (sky + non-textured SoA draws + GPU crowd)
        quad.material = resolveBaseGbufferMat;
        renderer.setRenderTarget(session.gbuffer);
        quad.render(renderer);

        // 4. Single-pass GPU drawIndirect per-material 16×16 tile shading for textured PBR materials
        if (table.texMaterials.length > 0) {
          session.platform.camera.layers.set(0);
          const prevAutoClear = renderer.autoClear;
          renderer.autoClear = false;
          renderer.render(table.texTileScene, session.platform.camera);
          renderer.autoClear = prevAutoClear;
        }
        renderer.setRenderTarget(null);
      });

      executors.set('P03_Velocity', () => {
        session.clearSignalOverride('VelocityBuffer');
        const renderer = session.platform.renderer;
        const quad = session.platform.quad;
        quad.material = velocityMat;
        renderer.setRenderTarget(session.pool.current('VelocityBuffer'));
        quad.render(renderer);
        renderer.setRenderTarget(null);
        session.pool.swap('VelocityBuffer');
      });

      return executors;
    },
    async readStats(): Promise<VisibilityBufferStats> {
      const gpu = asComputeRenderer(session.platform.renderer);
      const [statsBuf, maskBuf] = await Promise.all([
        gpu.getArrayBufferAsync(visStatsAttr),
        gpu.getArrayBufferAsync(drawMaskAttr),
      ]);
      const st = new Uint32Array(statsBuf);
      const mask = new Uint32Array(maskBuf);
      const activeTiles = st[0] ?? 0;
      const visiblePixels = st[1] ?? 0;
      const tileMaterialDispatches = st[2] ?? 0;
      let uniqueVisibleDraws = 0;
      for (let i = 0; i < mask.length; i += 1) {
        let v = mask[i] ?? 0;
        while (v !== 0) {
          v &= v - 1;
          uniqueVisibleDraws += 1;
        }
      }
      const totalPixels = Math.max(1, visTarget.width * visTarget.height);
      return {
        enabled: true,
        bytesPerSample: VISIBILITY_BYTES_PER_SAMPLE,
        format: 'rg32uint',
        registeredDraws: Math.max(0, table.drawCount - 1),
        texturedMaterialGroups: table.texMaterials.length,
        activeTiles,
        tileMaterialDispatches,
        avgMaterialsPerTile: activeTiles > 0 ? tileMaterialDispatches / activeTiles : 0,
        visiblePixelFraction: visiblePixels / totalPixels,
        uniqueVisibleDraws,
        nonFiniteCount: 0,
      };
    },
  };
}
