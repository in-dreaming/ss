/**
 * §3 AVBOIT GPU Resource & Compute Controller (`src/render/transparency/avboitState.ts`).
 *
 * Owns all WebGPU storage buffers, compute kernels, IndirectStorageBufferAttribute
 * Early-Out depth mesh, deterministic GPU particle InstancedMesh, 4-MRT
 * accumulation RenderTarget and `getArrayBufferAsync` GPU readback diagnostics.
 *
 * Zero global `SceneColor` reads/writes; zero WOIT / MBOIT / WBOIT code.
 */
import {
  Box3,
  BufferAttribute,
  BufferGeometry,
  CustomBlending,
  DoubleSide,
  InstancedMesh,
  Mesh,
  MeshBasicNodeMaterial,
  NoBlending,
  OneFactor,
  PlaneGeometry,
  Scene,
  Vector2,
  Vector3,
  Vector4,
  type PerspectiveCamera,
  type RenderTarget,
  type WebGPURenderer,
} from 'three/webgpu';
import {
  Break,
  Fn,
  If,
  IndirectStorageBufferAttribute,
  Loop,
  StorageBufferAttribute,
  abs,
  asComputeRenderer,
  assignMaterialNodes,
  atomicAdd,
  atomicLoad,
  atomicMin,
  atomicOr,
  atomicStore,
  bitAnd,
  bitOr,
  cameraProjectionMatrix,
  cameraViewMatrix,
  clamp,
  cos,
  disposeStorageAttributes,
  dot,
  exp,
  float,
  floor,
  fract,
  instanceIndex,
  log,
  log2,
  max,
  min,
  mix,
  mrt,
  positionLocal,
  pow,
  screenUV,
  select,
  shiftLeft,
  shiftRight,
  sin,
  sqrt,
  step,
  storage,
  struct,
  texture,
  textureLevel,
  uint,
  uniform,
  varying,
  vec2,
  vec3,
  vec4,
  type TslNode,
  type TslStorageAttribute,
  type TslStorageNode,
  type TslUniform,
} from '../../platform/three/tsl.js';
import { makeRenderTarget } from '../../platform/three/createPlatform.js';
import type { RenderSession } from '../session/RenderSession.js';
import {
  AVBOIT_COLOR_MAX_ADD,
  AVBOIT_COLOR_OVERFLOW_GUARD,
  AVBOIT_COLOR_SAT_QUANT,
  AVBOIT_COLOR_SCALE,
  AVBOIT_COLOR_INV_SCALE,
  AVBOIT_DEFAULT_DEPTH_OFFSET,
  AVBOIT_DEFAULT_VIRTUAL_SLICES,
  AVBOIT_GRID_DIVISOR,
  AVBOIT_MAX_BOUNDS,
  AVBOIT_MAX_PHYSICAL_SLICES,
  AVBOIT_MAX_VIRTUAL_SLICES,
  AVBOIT_MONO_INV_SCALE,
  AVBOIT_MONO_MAX_ADD,
  AVBOIT_MONO_SAT_QUANT,
  AVBOIT_MONO_SCALE,
  AVBOIT_MONO_WORDS,
  AVBOIT_OCCUPANCY_WORDS,
  AVBOIT_SPAN_EMPTY,
  AVBOIT_SPAN_END,
  AVBOIT_SPAN_GAP_SLICES,
  AVBOIT_SPAN_MID,
  AVBOIT_SPAN_SINGLE,
  AVBOIT_SPAN_START,
  AVBOIT_ZERO_TRANSMITTANCE_EPS,
} from './avboitMath.js';
import {
  AVBOIT_PARTICLE_COUNT,
  AVBOIT_PARTICLE_WORKGROUP,
  particleEmitterBounds,
  presetToCode,
  type ParticlePreset,
} from './particles.js';

export interface AvboitStats {
  readonly mode: 'avboit' | 'baseline';
  readonly gridWidth: number;
  readonly gridHeight: number;
  readonly physicalBudget: number;
  readonly initialVirtualSlices: number;
  readonly activeVirtualSlices: number;
  readonly halvingShift: number;
  readonly usedPhysicalSlices: number;
  readonly activeBoundsCount: number;
  readonly depthOffsetSlices: number;
  readonly monoNonZeroWords: number;
  readonly monoMaxQuant: number;
  readonly colorNonZeroWords: number;
  readonly colorMaxQuantRgb: readonly [number, number, number];
  readonly overflowCells: number;
  readonly minOverflowSlice: number;
  readonly zeroTransmittanceCells: number;
  readonly earlyOutIndirectArgs: readonly [number, number, number, number];
  readonly particlePreset: ParticlePreset;
  readonly particlesEnabled: boolean;
  readonly activeParticles: number;
  readonly sampleParticle0Pos: readonly [number, number, number];
  readonly sampleParticle1Pos: readonly [number, number, number];
}

export interface AvboitUniforms {
  readonly gridSize: TslUniform<Vector2>;
  readonly tileSize: TslUniform<Vector2>;
  readonly activeCells: TslUniform<number>;
  readonly activeTiles: TslUniform<number>;
  readonly nearPlane: TslUniform<number>;
  readonly farPlane: TslUniform<number>;
  readonly initialVirtualSlices: TslUniform<number>;
  readonly physicalBudget: TslUniform<number>;
  readonly activeBoundsCount: TslUniform<number>;
  readonly depthOffsetSlices: TslUniform<number>;
  readonly earlyOutEnabled: TslUniform<number>;
  readonly particlePresetCode: TslUniform<number>;
  readonly particleFrame: TslUniform<number>;
  readonly particleSceneMode: TslUniform<number>;
  readonly projA: TslUniform<number>;
  readonly projB: TslUniform<number>;
}

/** Deterministic uint32 hash in TSL matching `particleHash01` in `particles.ts`. */
function tslHash01(seedU: TslNode): TslNode {
  const x0 = bitXorU(seedU, uint(0x9e3779b9));
  const x1 = bitXorU(x0, shiftRight(x0, uint(16))).mul(uint(0x85ebca6b));
  const x2 = bitXorU(x1, shiftRight(x1, uint(13))).mul(uint(0xc2b2ae35));
  const x3 = bitXorU(x2, shiftRight(x2, uint(16)));
  return float(bitAnd(x3, uint(0x00ffffff))).div(16777216.0);
}

// Local helper so bitwise XOR stays clean with uint operands.
import { bitXor } from '../../platform/three/tsl.js';
function bitXorU(a: TslNode, b: TslNode): TslNode {
  return bitXor(a, b);
}

/**
 * 4x4 SSAA factor for `P14b_OITExtinctionSplat` rasterisation: keeps the 3D
 * extinction & transmittance volumes strictly at `ceil(W/8) x ceil(H/8) x 128`
 * (zero extra 3D VRAM) while rasterising `P14b` at 1/2 screen resolution
 * (16 sub-samples per 8x8 voxel cell) with exact 4x4 Bayer ordered rounding
 * so slanted transparent edges smoothly cover 0/16..16/16 instead of forming
 * 8px binary staircase teeth.
 */
export const AVBOIT_SPLAT_SUPERSAMPLE = 4;
export const AVBOIT_SPLAT_INV_SAMPLES = 1 / (AVBOIT_SPLAT_SUPERSAMPLE * AVBOIT_SPLAT_SUPERSAMPLE);

/**
 * Pure CPU oracle for AVBOIT WebGPU perspective NDC depth projection coefficients
 * (`ndcZ = (projA * z + projB) / z`):
 *  - Forward-Z `[0, 1]`: `near -> 0`, `far -> 1`
 *  - Reversed-Z `[1, 0]`: `near -> 1`, `far -> 0`
 */
export function computeAvboitDepthProjectionCpu(
  near: number,
  far: number,
  reversedZ: boolean,
): { readonly projA: number; readonly projB: number } {
  const n = Math.max(near, 0.01);
  const f = Math.max(far, n * 2);
  const span = f - n;
  if (reversedZ) {
    return { projA: -n / span, projB: (n * f) / span };
  }
  return { projA: f / span, projB: (-n * f) / span };
}

export class AvboitState {
  readonly uniforms: AvboitUniforms;
  readonly splatDummyTarget: RenderTarget;
  readonly accumTarget: RenderTarget;
  readonly sceneDepthTexNode: ReturnType<typeof texture>;

  // Storage buffer views shared across P14a / P14b / P14c / P14d
  readonly warpLutRead: TslStorageNode;
  readonly warpMetaRead: TslStorageNode;
  readonly monoExtinctionAtomic: TslStorageNode;
  readonly colorExtinctionAtomic: TslStorageNode;
  readonly occMaskAtomic: TslStorageNode;
  readonly overflowAtomic: TslStorageNode;
  readonly transmittanceLutRead: TslStorageNode;

  // GPU particle scene (rendered into P14b and P14d with zero CPU sorting)
  readonly particleSplatScene: Scene;
  readonly particleAccumScene: Scene;
  readonly particleSplatMesh: InstancedMesh;
  readonly particleAccumMesh: InstancedMesh;

  // Early-Out 16x16 tile drawIndirect scene (depth pre-pass in P14d)
  readonly earlyOutScene: Scene;
  readonly earlyOutMesh: Mesh;

  mode: 'avboit' | 'baseline' = 'avboit';
  particlesEnabled = false;
  particlePreset: ParticlePreset = 'off';
  sceneId = 't01_color_bounce_box';

  private readonly session: RenderSession;
  private readonly maxGridWidth: number;
  private readonly maxGridHeight: number;
  private readonly capacityCells: number;
  private readonly maxTileWidth: number;
  private readonly maxTileHeight: number;
  private readonly capacityTiles: number;
  private gridWidth: number;
  private gridHeight: number;
  private tileWidth: number;
  private tileHeight: number;

  // Backing attributes (needed for GPU readback via getArrayBufferAsync)
  private readonly boundsAttr: TslStorageAttribute;
  private readonly virtualOccAttr: TslStorageAttribute;
  private readonly warpLutAttr: TslStorageAttribute;
  private readonly warpMetaAttr: TslStorageAttribute;
  private readonly physSliceViewZAttr: TslStorageAttribute;
  private readonly monoExtinctionAttr: TslStorageAttribute;
  private readonly colorExtinctionAttr: TslStorageAttribute;
  private readonly occMaskAttr: TslStorageAttribute;
  private readonly overflowAttr: TslStorageAttribute;
  private readonly transmittanceLutAttr: TslStorageAttribute;
  private readonly zeroTransDepthAttr: TslStorageAttribute;
  private readonly earlyOutTilesAttr: TslStorageAttribute;
  private readonly earlyOutIndirectAttr: TslStorageAttribute;
  private readonly particlePosSizeAttr: TslStorageAttribute;
  private readonly particleColorMetaAttr: TslStorageAttribute;

  // Compiled compute kernels
  private readonly particleSimKernel: TslNode;
  private readonly markVirtualOccKernel: TslNode;
  private readonly compactWarpLutKernel: TslNode;
  private readonly clearExtinctionKernel: TslNode;
  private readonly integrateKernel: TslNode;
  private readonly clearEarlyOutKernel: TslNode;
  private readonly buildEarlyOutTilesKernel: TslNode;

  // Reusable CPU scratch objects (zero per-frame allocations)
  private readonly tmpBox = new Box3();
  private readonly tmpCorners = Array.from({ length: 8 }, () => new Vector3());
  private readonly ownedDisposables: Array<{ dispose(): void }> = [];

  constructor(session: RenderSession) {
    this.session = session;
    const { width, height } = session.platform;

    this.maxGridWidth = Math.max(2, Math.ceil(Math.max(width, 1920) / AVBOIT_GRID_DIVISOR));
    this.maxGridHeight = Math.max(2, Math.ceil(Math.max(height, 1080) / AVBOIT_GRID_DIVISOR));
    this.capacityCells = this.maxGridWidth * this.maxGridHeight;

    this.maxTileWidth = Math.max(1, Math.ceil(this.maxGridWidth / 2));
    this.maxTileHeight = Math.max(1, Math.ceil(this.maxGridHeight / 2));
    this.capacityTiles = this.maxTileWidth * this.maxTileHeight;

    this.gridWidth = Math.min(this.maxGridWidth, Math.max(2, Math.ceil(width / AVBOIT_GRID_DIVISOR)));
    this.gridHeight = Math.min(this.maxGridHeight, Math.max(2, Math.ceil(height / AVBOIT_GRID_DIVISOR)));
    this.tileWidth = Math.max(1, Math.ceil(this.gridWidth / 2));
    this.tileHeight = Math.max(1, Math.ceil(this.gridHeight / 2));

    this.splatDummyTarget = makeRenderTarget(
      this.gridWidth * AVBOIT_SPLAT_SUPERSAMPLE,
      this.gridHeight * AVBOIT_SPLAT_SUPERSAMPLE,
      {
        hdr: false,
        depth: false,
      },
    );
    this.accumTarget = makeRenderTarget(width, height, {
      count: 4,
      hdr: true,
      depth: true,
    });
    const mrtNames = ['output', 'g1', 'g2', 'g3'] as const;
    for (let i = 0; i < 4; i += 1) {
      const tex = this.accumTarget.textures[i];
      if (tex) tex.name = mrtNames[i]!;
    }

    this.sceneDepthTexNode = texture(session.sceneDepth.textures[0]!, screenUV);

    this.uniforms = {
      gridSize: uniform(new Vector2(this.gridWidth, this.gridHeight)),
      tileSize: uniform(new Vector2(this.tileWidth, this.tileHeight)),
      activeCells: uniform(this.gridWidth * this.gridHeight),
      activeTiles: uniform(this.tileWidth * this.tileHeight),
      nearPlane: uniform(0.05),
      farPlane: uniform(100),
      initialVirtualSlices: uniform(AVBOIT_DEFAULT_VIRTUAL_SLICES),
      physicalBudget: uniform(AVBOIT_MAX_PHYSICAL_SLICES),
      activeBoundsCount: uniform(0),
      depthOffsetSlices: uniform(AVBOIT_DEFAULT_DEPTH_OFFSET),
      earlyOutEnabled: uniform(1),
      particlePresetCode: uniform(0),
      particleFrame: uniform(0),
      particleSceneMode: uniform(0),
      projA: uniform(1),
      projB: uniform(-0.05),
    };

    // ---- Allocate GPU Storage Buffers ------------------------------------
    this.boundsAttr = new StorageBufferAttribute(new Float32Array(AVBOIT_MAX_BOUNDS * 4), 4);
    this.virtualOccAttr = new StorageBufferAttribute(new Uint32Array(AVBOIT_MAX_VIRTUAL_SLICES), 1);
    this.warpLutAttr = new StorageBufferAttribute(new Float32Array(AVBOIT_MAX_VIRTUAL_SLICES * 4), 4);
    this.warpMetaAttr = new StorageBufferAttribute(
      new Uint32Array([AVBOIT_DEFAULT_VIRTUAL_SLICES, 0, 0, 0]),
      1,
    );
    this.physSliceViewZAttr = new StorageBufferAttribute(
      new Float32Array(AVBOIT_MAX_PHYSICAL_SLICES),
      1,
    );

    this.monoExtinctionAttr = new StorageBufferAttribute(
      new Uint32Array(this.capacityCells * AVBOIT_MONO_WORDS),
      1,
    );
    this.colorExtinctionAttr = new StorageBufferAttribute(
      new Uint32Array(this.capacityCells * AVBOIT_MAX_PHYSICAL_SLICES),
      1,
    );
    this.occMaskAttr = new StorageBufferAttribute(
      new Uint32Array(this.capacityCells * AVBOIT_OCCUPANCY_WORDS),
      1,
    );
    this.overflowAttr = new StorageBufferAttribute(new Uint32Array(this.capacityCells), 1);
    this.transmittanceLutAttr = new StorageBufferAttribute(
      new Uint32Array(this.capacityCells * AVBOIT_MAX_PHYSICAL_SLICES),
      1,
    );
    this.zeroTransDepthAttr = new StorageBufferAttribute(new Float32Array(this.capacityCells), 1);
    this.earlyOutTilesAttr = new StorageBufferAttribute(new Float32Array(this.capacityTiles * 4), 4);
    this.earlyOutIndirectAttr = new IndirectStorageBufferAttribute(
      new Uint32Array([6, 0, 0, 0]),
      1,
    );
    this.particlePosSizeAttr = new StorageBufferAttribute(
      new Float32Array(AVBOIT_PARTICLE_COUNT * 4),
      4,
    );
    this.particleColorMetaAttr = new StorageBufferAttribute(
      new Float32Array(AVBOIT_PARTICLE_COUNT * 4),
      4,
    );

    // Storage nodes (read_write vs read_only vs atomic)
    const boundsRead = storage(this.boundsAttr, 'vec4', AVBOIT_MAX_BOUNDS).toReadOnly();
    const virtualOccRW = storage(this.virtualOccAttr, 'uint', AVBOIT_MAX_VIRTUAL_SLICES);
    const warpLutRW = storage(this.warpLutAttr, 'vec4', AVBOIT_MAX_VIRTUAL_SLICES);
    this.warpLutRead = storage(this.warpLutAttr, 'vec4', AVBOIT_MAX_VIRTUAL_SLICES).toReadOnly();
    const warpMetaRW = storage(this.warpMetaAttr, 'uint', 4);
    this.warpMetaRead = storage(this.warpMetaAttr, 'uint', 4).toReadOnly();
    const physSliceViewZRW = storage(this.physSliceViewZAttr, 'float', AVBOIT_MAX_PHYSICAL_SLICES);
    const physSliceViewZRead = storage(this.physSliceViewZAttr, 'float', AVBOIT_MAX_PHYSICAL_SLICES).toReadOnly();

    const monoTotal = this.capacityCells * AVBOIT_MONO_WORDS;
    const colorTotal = this.capacityCells * AVBOIT_MAX_PHYSICAL_SLICES;
    const occTotal = this.capacityCells * AVBOIT_OCCUPANCY_WORDS;
    this.monoExtinctionAtomic = storage(this.monoExtinctionAttr, 'uint', monoTotal).toAtomic();
    const monoExtinctionRead = storage(this.monoExtinctionAttr, 'uint', monoTotal).toReadOnly();
    this.colorExtinctionAtomic = storage(this.colorExtinctionAttr, 'uint', colorTotal).toAtomic();
    const colorExtinctionRead = storage(this.colorExtinctionAttr, 'uint', colorTotal).toReadOnly();
    this.occMaskAtomic = storage(this.occMaskAttr, 'uint', occTotal).toAtomic();
    const occMaskRead = storage(this.occMaskAttr, 'uint', occTotal).toReadOnly();
    this.overflowAtomic = storage(this.overflowAttr, 'uint', this.capacityCells).toAtomic();
    const overflowRead = storage(this.overflowAttr, 'uint', this.capacityCells).toReadOnly();

    const transLutRW = storage(this.transmittanceLutAttr, 'uint', colorTotal);
    this.transmittanceLutRead = storage(this.transmittanceLutAttr, 'uint', colorTotal).toReadOnly();
    const zeroDepthRW = storage(this.zeroTransDepthAttr, 'float', this.capacityCells);
    const zeroDepthRead = storage(this.zeroTransDepthAttr, 'float', this.capacityCells).toReadOnly();
    const earlyOutTilesRW = storage(this.earlyOutTilesAttr, 'vec4', this.capacityTiles);
    const earlyOutTilesRead = storage(this.earlyOutTilesAttr, 'vec4', this.capacityTiles).toReadOnly();
    const earlyOutIndirectAtomic = storage(this.earlyOutIndirectAttr, 'uint', 4).toAtomic();

    const partPosRW = storage(this.particlePosSizeAttr, 'vec4', AVBOIT_PARTICLE_COUNT);
    const partPosRead = storage(this.particlePosSizeAttr, 'vec4', AVBOIT_PARTICLE_COUNT).toReadOnly();
    const partColRW = storage(this.particleColorMetaAttr, 'vec4', AVBOIT_PARTICLE_COUNT);
    const partColRead = storage(this.particleColorMetaAttr, 'vec4', AVBOIT_PARTICLE_COUNT).toReadOnly();

    const u = this.uniforms;

    // ---- Kernel 0: Deterministic GPU Particle Simulation (§3.5) ----------
    this.particleSimKernel = Fn(() => {
      const idx = instanceIndex;
      const preset = u.particlePresetCode;
      const t = u.particleFrame.div(60.0);

      const r0 = tslHash01(idx.mul(uint(4)).add(uint(1)));
      const r1 = tslHash01(idx.mul(uint(4)).add(uint(2)));
      const r2 = tslHash01(idx.mul(uint(4)).add(uint(3)));
      const r3 = tslHash01(idx.mul(uint(4)).add(uint(4)));

      const pos = vec3(0, -100, 0).toVar();
      const size = float(0).toVar();
      const col = vec3(0, 0, 0).toVar();
      const signedAlpha = float(0).toVar();

      // 1 = smoke
      If(preset.greaterThan(0.5).and(preset.lessThan(1.5)), () => {
        const life = fract(t.mul(float(0.22).add(r0.mul(0.14))).add(r1));
        const angle = r2.mul(6.2831853).add(life.mul(2.1));
        const rad = float(0.08).add(life.mul(0.34)).mul(float(0.4).add(r3.mul(0.6)));
        const cx = select(u.particleSceneMode.greaterThan(0.5), float(0.95), float(0.35));
        const cz = select(u.particleSceneMode.greaterThan(0.5), float(-0.95), float(-0.45));
        pos.assign(vec3(cx.add(cos(angle).mul(rad)), float(0.25).add(life.mul(1.85)), cz.add(sin(angle).mul(rad))));
        size.assign(float(0.24).add(life.mul(0.34)));
        col.assign(vec3(0.92, 0.93, 0.95));
        signedAlpha.assign(sin(life.mul(3.14159265)).mul(0.58));
      });

      // 2 = sparks (Additive: negative signedAlpha)
      If(preset.greaterThan(1.5).and(preset.lessThan(2.5)), () => {
        const life = fract(t.mul(float(0.65).add(r0.mul(0.45))).add(r1));
        const angle = r2.mul(6.2831853);
        const speed = float(0.45).add(r3.mul(0.75));
        const cx = select(u.particleSceneMode.greaterThan(0.5), float(2.35), float(-0.35));
        const cz = select(u.particleSceneMode.greaterThan(0.5), float(0.55), float(0.15));
        const vx = cos(angle).mul(speed).mul(0.55);
        const vz = sin(angle).mul(speed).mul(0.55);
        const vy = float(1.6).add(r0.mul(1.4));
        const py = max(float(0.08), float(0.2).add(vy.mul(life)).sub(life.mul(life).mul(1.9)));
        pos.assign(vec3(cx.add(vx.mul(life)), py, cz.add(vz.mul(life))));
        size.assign(float(0.055).add(float(1).sub(life).mul(0.035)));
        const fade = pow(max(float(1).sub(life), float(0.001)), float(1.3));
        col.assign(vec3(3.4, 1.75, 0.38).mul(fade));
        signedAlpha.assign(fade.mul(-0.92));
      });

      // 3 = rain_snow (legacy snowbox when weather is off; camera-anchored,
      // RainDepthMap-occluded outdoor rain streaks when §12.3 weather is enabled)
      If(preset.greaterThan(2.5).and(preset.lessThan(3.5)), () => {
        const wu = this.session.weather.uniforms;
        If(wu.enabled.greaterThan(0.5), () => {
          const cam = this.session.frameUniforms.camWorldPos;
          const life = fract(t.mul(float(1.15).add(r0.mul(0.65))).add(r1));
          const offX = r2.mul(2).sub(1).mul(11.0);
          const offZ = r3.mul(2).sub(1).mul(11.0);
          const px = cam.x.add(offX).add(life.mul(0.85));
          const py = cam.y.add(8.5).sub(life.mul(10.5));
          const pz = cam.z.add(offZ).add(life.mul(0.22));

          // Keep drops out of the immediate 1.25 m near-lens cylinder
          const dx = px.sub(cam.x);
          const dz = pz.sub(cam.z);
          const nearGate = step(float(1.25), sqrt(dx.mul(dx).add(dz.mul(dz))));

          // Top-down RainDepthMap shelter occlusion: zero raindrops indoors or beneath awnings/colonnades!
          const rU = px.sub(wu.rainCenterXZ.x).div(max(wu.rainHalfExtent.mul(2), float(1))).add(0.5);
          const rV = pz.sub(wu.rainCenterXZ.z).div(max(wu.rainHalfExtent.mul(2), float(1))).add(0.5);
          const inMap = step(float(0.005), rU).mul(step(rU, float(0.995)))
            .mul(step(float(0.005), rV)).mul(step(rV, float(0.995)));
          const rainSample = textureLevel(
            this.session.weather.rainOcclusionRT.texture,
            clamp(vec2(rU, rV), vec2(0.005), vec2(0.995)),
            0,
          );
          const hasRoof = step(float(0.5), rainSample.a).mul(inMap).mul(wu.rainOcclusionOn);
          const belowRoof = hasRoof.mul(step(py, rainSample.r.sub(0.08)));
          const rainVisible = float(1).sub(belowRoof).mul(nearGate);

          const fade = min(float(1), life.mul(7)).mul(min(float(1), float(1).sub(life).mul(7)));
          pos.assign(vec3(px, py, pz));
          size.assign(float(0.055).add(r0.mul(0.03)).mul(rainVisible));
          col.assign(vec3(0.76, 0.86, 1.0));
          signedAlpha.assign(fade.mul(0.32).mul(rainVisible));
        }).Else(() => {
          const life = fract(t.mul(float(0.35).add(r0.mul(0.25))).add(r1));
          const sx = select(u.particleSceneMode.greaterThan(0.5), float(2.9), float(1.7));
          const cx = select(u.particleSceneMode.greaterThan(0.5), float(0.4), float(0.0));
          const px = cx.add(r2.mul(2).sub(1).mul(sx)).add(sin(t.mul(1.4).add(r3.mul(6.2831853))).mul(0.12));
          const py = float(2.85).sub(life.mul(2.75));
          const pz = r3.mul(2).sub(1).mul(1.55);
          const fade = min(float(1), life.mul(6)).mul(min(float(1), float(1).sub(life).mul(6)));
          pos.assign(vec3(px, py, pz));
          size.assign(float(0.055).add(r0.mul(0.03)));
          col.assign(vec3(0.9, 0.95, 1.0));
          signedAlpha.assign(fade.mul(0.48));
        });
      });

      // 4 = t09_showcase (Zone 3 white smoke behind red glass + Zone 4 dense wall + sparks + snow)
      If(preset.greaterThan(3.5), () => {
        const fi = float(idx);
        If(fi.lessThan(200), () => {
          // Bright white smoke column directly behind Zone 3 red stained glass
          const life = fract(t.mul(float(0.18).add(r0.mul(0.12))).add(r1));
          const angle = r2.mul(6.2831853).add(life.mul(1.6));
          const rad = float(0.04).add(r3.mul(0.24)).mul(float(0.65).add(life.mul(0.55)));
          pos.assign(vec3(
            float(0.95).add(cos(angle).mul(rad)),
            float(0.55).add(life.mul(1.55)),
            float(-0.95).add(sin(angle).mul(rad).mul(0.65)),
          ));
          size.assign(float(0.28).add(life.mul(0.2)));
          col.assign(vec3(1.0, 1.0, 1.0));
          signedAlpha.assign(float(0.35).add(sin(life.mul(3.14159265)).mul(0.65)).mul(0.68));
        }).ElseIf(fi.lessThan(360), () => {
          // Dense smoke wall in Zone 4 (drives zero-transmittance & Early-Out tiles)
          const life = fract(t.mul(float(0.14).add(r0.mul(0.08))).add(r1));
          pos.assign(vec3(
            float(2.35).add(r2.mul(2).sub(1).mul(0.42)),
            float(0.48).add(life.mul(1.48)),
            float(-0.35).add(r3.mul(2).sub(1).mul(0.32)),
          ));
          size.assign(float(0.38).add(r0.mul(0.16)));
          col.assign(vec3(0.78, 0.8, 0.84));
          signedAlpha.assign(float(0.58).add(sin(life.mul(3.14159265)).mul(0.42)).mul(0.84));
        }).ElseIf(fi.lessThan(448), () => {
          // Additive golden sparks fountain in Zone 4 foreground
          const life = fract(t.mul(float(0.62).add(r0.mul(0.38))).add(r1));
          const angle = r2.mul(6.2831853);
          const rad = float(0.08).add(r3.mul(0.42));
          const py = max(float(0.15), float(0.28).add(float(1.75).add(r0.mul(0.85)).mul(life)).sub(life.mul(life).mul(1.85)));
          pos.assign(vec3(
            float(2.35).add(cos(angle).mul(rad).mul(life)),
            py,
            float(0.55).add(sin(angle).mul(rad).mul(life)),
          ));
          size.assign(float(0.068).add(float(1).sub(life).mul(0.032)));
          const fade = pow(max(float(1).sub(life), float(0.001)), float(1.2));
          col.assign(vec3(3.6, 1.8, 0.38).mul(fade));
          signedAlpha.assign(fade.mul(-0.92));
        }).Else(() => {
          // Upper-chamber snow
          const life = fract(t.mul(float(0.28).add(r0.mul(0.18))).add(r1));
          const px = float(0.4).add(r2.mul(2).sub(1).mul(2.9)).add(sin(t.add(r3.mul(6.2831853))).mul(0.12));
          const py = float(2.85).sub(life.mul(2.4));
          const pz = float(-0.3).add(r3.mul(2).sub(1).mul(1.4));
          const fade = min(float(1), life.mul(5)).mul(min(float(1), float(1).sub(life).mul(5)));
          pos.assign(vec3(px, py, pz));
          size.assign(float(0.048).add(r0.mul(0.024)));
          col.assign(vec3(0.92, 0.96, 1.0));
          signedAlpha.assign(fade.mul(0.42));
        });
      });

      partPosRW.element(idx).assign(vec4(pos, size));
      partColRW.element(idx).assign(vec4(col, signedAlpha));
    })().compute(AVBOIT_PARTICLE_COUNT, [AVBOIT_PARTICLE_WORKGROUP]);

    // ---- Kernel 1 (P14a-1): Mark virtual log-depth slice occupancy -------
    this.markVirtualOccKernel = Fn(() => {
      const vs = instanceIndex;
      const initV = uint(u.initialVirtualSlices);
      const occ = uint(0).toVar();
      If(vs.lessThan(initV), () => {
        const nearP = max(u.nearPlane, float(0.001));
        const farP = max(u.farPlane, nearP.mul(1.05));
        const invLogRange = float(1).div(max(log2(farP.div(nearP)), float(0.0001)));
        const maxIdxF = max(float(initV).sub(1), float(1));
        const bCount = uint(u.activeBoundsCount);
        const vsF = float(vs);

        Loop({ start: uint(0), end: bCount, type: 'uint', name: 'bi' }, ({ bi }) => {
          const b = boundsRead.element(bi);
          const zMin = clamp(b.x, nearP, farP);
          const zMax = clamp(b.y, nearP, farP);
          const s0 = floor(clamp(log2(zMin.div(nearP)).mul(invLogRange), 0, 1).mul(maxIdxF));
          const s1 = min(
            maxIdxF,
            floor(clamp(log2(zMax.div(nearP)).mul(invLogRange), 0, 1).mul(maxIdxF)).add(1),
          );
          If(vsF.greaterThanEqual(s0).and(vsF.lessThanEqual(s1)), () => {
            occ.assign(uint(1));
          });
        });
      });
      virtualOccRW.element(vs).assign(occ);
    })().compute(AVBOIT_MAX_VIRTUAL_SLICES, [64]);

    // ---- Kernel 2 (P14a-2): GPU prefix sum + automatic halving remap -----
    // Zero CPU readback: if occupied slices + span guard gaps exceed
    // physicalBudget (default 128), iteratively halve virtual resolution in-place
    // on GPU, then emit the 1D Depth Warp LUT with explicit START/MID/END/SINGLE flags.
    this.compactWarpLutKernel = Fn(() => {
      const activeV = uint(u.initialVirtualSlices).toVar();
      const budget = uint(u.physicalBudget);
      const shift = uint(0).toVar();

      Loop({ start: uint(0), end: uint(8), type: 'uint', name: 'k' }, () => {
        const needed = uint(0).toVar();
        const inSpan = uint(0).toVar();
        const spans = uint(0).toVar();
        Loop({ start: uint(0), end: activeV, type: 'uint', name: 'vs' }, ({ vs }) => {
          const cur = virtualOccRW.element(vs);
          If(cur.greaterThan(uint(0)), () => {
            If(inSpan.equal(uint(0)), () => {
              If(spans.greaterThan(uint(0)), () => {
                needed.addAssign(uint(AVBOIT_SPAN_GAP_SLICES));
              });
              spans.addAssign(uint(1));
              inSpan.assign(uint(1));
            });
            needed.addAssign(uint(1));
          }).Else(() => {
            inSpan.assign(uint(0));
          });
        });

        If(needed.lessThanEqual(budget).or(activeV.lessThanEqual(uint(32))), () => {
          Break();
        });

        const nextV = shiftRight(activeV, uint(1));
        Loop({ start: uint(0), end: nextV, type: 'uint', name: 'i' }, ({ i }) => {
          const i2 = shiftLeft(i, uint(1));
          const merged = bitOr(virtualOccRW.element(i2), virtualOccRW.element(i2.add(uint(1))));
          virtualOccRW.element(i).assign(merged);
        });
        activeV.assign(nextV);
        shift.addAssign(uint(1));
      });

      // Prefix-sum pass emitting 1D Depth Warp LUT + exact physical slice viewZ
      const cursor = uint(0).toVar();
      const spans = uint(0).toVar();
      const spanStart = uint(0).toVar();
      const maxPhys = budget.sub(uint(1));
      const nearP = max(u.nearPlane, float(0.001));
      const farRatio = max(u.farPlane.div(nearP), float(1.01));
      const invActiveMax = float(1).div(max(float(activeV).sub(1), float(1)));

      Loop({ start: uint(0), end: uint(AVBOIT_MAX_PHYSICAL_SLICES), type: 'uint', name: 's' }, ({ s }) => {
        physSliceViewZRW.element(s).assign(u.farPlane);
      });

      Loop({ start: uint(0), end: activeV, type: 'uint', name: 'vs' }, ({ vs }) => {
        const cur = virtualOccRW.element(vs);
        If(cur.equal(uint(0)), () => {
          const emptyPhys = select(cursor.greaterThan(uint(0)), cursor.sub(uint(1)), uint(0));
          warpLutRW.element(vs).assign(
            vec4(float(emptyPhys), float(AVBOIT_SPAN_EMPTY), float(0), float(emptyPhys)),
          );
        }).Else(() => {
          const prev = uint(0).toVar();
          If(vs.greaterThan(uint(0)), () => {
            prev.assign(virtualOccRW.element(vs.sub(uint(1))));
          });
          const next = uint(0).toVar();
          If(vs.add(uint(1)).lessThan(activeV), () => {
            next.assign(virtualOccRW.element(vs.add(uint(1))));
          });

          If(prev.equal(uint(0)), () => {
            If(spans.greaterThan(uint(0)), () => {
              const nextCursor = cursor.add(uint(AVBOIT_SPAN_GAP_SLICES));
              cursor.assign(select(nextCursor.lessThan(maxPhys), nextCursor, maxPhys));
            });
            spans.addAssign(uint(1));
            spanStart.assign(cursor);
          });

          const physIdx = select(cursor.lessThan(maxPhys), cursor, maxPhys);
          const sliceZ = nearP.mul(pow(farRatio, min(float(vs).add(1).mul(invActiveMax), float(1))));
          physSliceViewZRW.element(physIdx).assign(sliceZ);
          // Populate guard slices immediately after span END/SINGLE with the same far bound
          If(next.equal(uint(0)), () => {
            const g1 = physIdx.add(uint(1));
            const g2 = physIdx.add(uint(2));
            If(g1.lessThan(budget), () => {
              physSliceViewZRW.element(g1).assign(sliceZ);
            });
            If(g2.lessThan(budget), () => {
              physSliceViewZRW.element(g2).assign(sliceZ);
            });
          });
          const spanFlag = float(AVBOIT_SPAN_MID).toVar();
          If(prev.equal(uint(0)).and(next.equal(uint(0))), () => {
            spanFlag.assign(float(AVBOIT_SPAN_SINGLE));
          }).ElseIf(prev.equal(uint(0)), () => {
            spanFlag.assign(float(AVBOIT_SPAN_START));
          }).ElseIf(next.equal(uint(0)), () => {
            spanFlag.assign(float(AVBOIT_SPAN_END));
          });

          const allowNext = select(
            next.greaterThan(uint(0)).and(physIdx.lessThan(maxPhys)),
            float(1),
            float(0),
          );
          warpLutRW.element(vs).assign(
            vec4(float(physIdx), spanFlag, allowNext, float(spanStart)),
          );
          If(cursor.lessThan(maxPhys), () => {
            cursor.addAssign(uint(1));
          });
        });
      });

      const usedPhys = select(
        spans.equal(uint(0)),
        uint(0),
        select(
          cursor.add(uint(AVBOIT_SPAN_GAP_SLICES)).lessThan(budget),
          cursor.add(uint(AVBOIT_SPAN_GAP_SLICES)),
          budget,
        ),
      );
      warpMetaRW.element(uint(0)).assign(activeV);
      warpMetaRW.element(uint(1)).assign(shift);
      warpMetaRW.element(uint(2)).assign(usedPhys);
      warpMetaRW.element(uint(3)).assign(uint(u.activeBoundsCount));
    })().compute(1, [1]);

    // ---- Kernel 3 (P14b-clear): Clear extinction, occupancy & overflow ---
    this.clearExtinctionKernel = Fn(() => {
      const cell = instanceIndex;
      If(cell.lessThan(uint(u.activeCells)), () => {
        const monoBase = cell.mul(uint(AVBOIT_MONO_WORDS));
        Loop({ start: uint(0), end: uint(AVBOIT_MONO_WORDS), type: 'uint', name: 'wi' }, ({ wi }) => {
          atomicStore(this.monoExtinctionAtomic.element(monoBase.add(wi)), uint(0));
        });
        const colorBase = cell.mul(uint(AVBOIT_MAX_PHYSICAL_SLICES));
        Loop({ start: uint(0), end: uint(AVBOIT_MAX_PHYSICAL_SLICES), type: 'uint', name: 's' }, ({ s }) => {
          atomicStore(this.colorExtinctionAtomic.element(colorBase.add(s)), uint(0));
        });
        const occBase = cell.mul(uint(AVBOIT_OCCUPANCY_WORDS));
        Loop({ start: uint(0), end: uint(AVBOIT_OCCUPANCY_WORDS), type: 'uint', name: 'wi' }, ({ wi }) => {
          atomicStore(this.occMaskAtomic.element(occBase.add(wi)), uint(0));
        });
        atomicStore(this.overflowAtomic.element(cell), uint(AVBOIT_MAX_PHYSICAL_SLICES));
      });
    })().compute(this.capacityCells, [64]);

    // ---- Kernel 4 (P14c-1): Prefix transmittance integration + early-out -
    this.integrateKernel = Fn(() => {
      const cell = instanceIndex;
      If(cell.lessThan(uint(u.activeCells)), () => {
        const budget = uint(u.physicalBudget);
        const overflowSlice = overflowRead.element(cell);
        const monoBase = cell.mul(uint(AVBOIT_MONO_WORDS));
        const colorBase = cell.mul(uint(AVBOIT_MAX_PHYSICAL_SLICES));
        const occBase = cell.mul(uint(AVBOIT_OCCUPANCY_WORDS));
        const lutBase = colorBase;

        const sumMono = float(0).toVar();
        const sumR = float(0).toVar();
        const sumG = float(0).toVar();
        const sumB = float(0).toVar();
        const zeroDepth = u.farPlane.mul(2.0).toVar();
        const saturated = uint(0).toVar();
        const curPacked = uint(0x3fffffff).toVar(); // (1023, 1023, 1023)

        // Iterate 4 x 32-slice occupancy words; empty 32-slice blocks skip unpack completely!
        Loop({ start: uint(0), end: uint(AVBOIT_OCCUPANCY_WORDS), type: 'uint', name: 'wi' }, ({ wi }) => {
          const wordMask = occMaskRead.element(occBase.add(wi));
          const sliceStart = shiftLeft(wi, uint(5));
          const wordEmpty = wordMask.equal(uint(0));
          const noOverflowInWord = overflowSlice.lessThan(sliceStart)
            .or(overflowSlice.greaterThanEqual(sliceStart.add(uint(32))));

          If(saturated.equal(uint(1)), () => {
            Loop({ start: uint(0), end: uint(32), type: 'uint', name: 'bit' }, ({ bit }) => {
              const s = sliceStart.add(bit);
              If(s.lessThan(budget), () => {
                transLutRW.element(lutBase.add(s)).assign(uint(0));
              });
            });
          }).ElseIf(wordEmpty.and(noOverflowInWord), () => {
            // Fast skip: propagate constant transmittance without unpacking extinction
            Loop({ start: uint(0), end: uint(32), type: 'uint', name: 'bit' }, ({ bit }) => {
              const s = sliceStart.add(bit);
              If(s.lessThan(budget), () => {
                transLutRW.element(lutBase.add(s)).assign(curPacked);
              });
            });
          }).Else(() => {
            Loop({ start: uint(0), end: uint(32), type: 'uint', name: 'bit' }, ({ bit }) => {
              const s = sliceStart.add(bit);
              If(s.lessThan(budget), () => {
                If(saturated.equal(uint(1)).or(s.greaterThanEqual(overflowSlice)), () => {
                  If(saturated.equal(uint(0)), () => {
                    saturated.assign(uint(1));
                    zeroDepth.assign(physSliceViewZRead.element(s));
                  });
                  curPacked.assign(uint(0));
                  transLutRW.element(lutBase.add(s)).assign(uint(0));
                }).Else(() => {
                  const hasBit = bitAnd(wordMask, shiftLeft(uint(1), bit)).notEqual(uint(0));
                  If(hasBit, () => {
                    const monoWord = monoExtinctionRead.element(monoBase.add(shiftRight(s, uint(2))));
                    const laneShift = shiftLeft(bitAnd(s, uint(3)), uint(3));
                    const qMono = min(bitAnd(shiftRight(monoWord, laneShift), uint(0xff)), uint(AVBOIT_MONO_SAT_QUANT));
                    sumMono.addAssign(float(qMono).mul(AVBOIT_MONO_INV_SCALE));

                    const colWord = colorExtinctionRead.element(colorBase.add(s));
                    const qR = min(bitAnd(colWord, uint(0x3ff)), uint(AVBOIT_COLOR_OVERFLOW_GUARD));
                    const qG = min(bitAnd(shiftRight(colWord, uint(10)), uint(0x3ff)), uint(AVBOIT_COLOR_OVERFLOW_GUARD));
                    const qB = min(bitAnd(shiftRight(colWord, uint(20)), uint(0x3ff)), uint(AVBOIT_COLOR_OVERFLOW_GUARD));
                    sumR.addAssign(float(qR).mul(AVBOIT_COLOR_INV_SCALE));
                    sumG.addAssign(float(qG).mul(AVBOIT_COLOR_INV_SCALE));
                    sumB.addAssign(float(qB).mul(AVBOIT_COLOR_INV_SCALE));

                    const tR = exp(sumMono.add(sumR).mul(-1));
                    const tG = exp(sumMono.add(sumG).mul(-1));
                    const tB = exp(sumMono.add(sumB).mul(-1));
                    const uR = uint(clamp(tR, 0, 1).mul(1023.0).add(0.5));
                    const uG = uint(clamp(tG, 0, 1).mul(1023.0).add(0.5));
                    const uB = uint(clamp(tB, 0, 1).mul(1023.0).add(0.5));
                    curPacked.assign(bitOr(uR, bitOr(shiftLeft(uG, uint(10)), shiftLeft(uB, uint(20)))));

                    If(max(tR, max(tG, tB)).lessThanEqual(float(AVBOIT_ZERO_TRANSMITTANCE_EPS)), () => {
                      saturated.assign(uint(1));
                      zeroDepth.assign(physSliceViewZRead.element(s));
                    });
                  });
                  transLutRW.element(lutBase.add(s)).assign(curPacked);
                });
              });
            });
          });
        });

        zeroDepthRW.element(cell).assign(zeroDepth);
      });
    })().compute(this.capacityCells, [64]);

    // ---- Kernel 5 & 6 (P14c-2): Early-Out 16x16 tile drawIndirect --------
    this.clearEarlyOutKernel = Fn(() => {
      atomicStore(earlyOutIndirectAtomic.element(uint(0)), uint(6));
      atomicStore(earlyOutIndirectAtomic.element(uint(1)), uint(0));
      atomicStore(earlyOutIndirectAtomic.element(uint(2)), uint(0));
      atomicStore(earlyOutIndirectAtomic.element(uint(3)), uint(0));
    })().compute(1, [1]);

    this.buildEarlyOutTilesKernel = Fn(() => {
      const tileIdx = instanceIndex;
      If(tileIdx.lessThan(uint(u.activeTiles)).and(u.earlyOutEnabled.greaterThan(0.5)), () => {
        const tw = uint(u.tileSize.x);
        const gw = uint(u.gridSize.x);
        const gh = uint(u.gridSize.y);
        const ty = tileIdx.div(tw);
        const tx = tileIdx.sub(ty.mul(tw));

        const gx0 = shiftLeft(tx, uint(1));
        const gy0 = shiftLeft(ty, uint(1));
        const gx1 = select(gx0.add(uint(1)).lessThan(gw), gx0.add(uint(1)), gw.sub(uint(1)));
        const gy1 = select(gy0.add(uint(1)).lessThan(gh), gy0.add(uint(1)), gh.sub(uint(1)));

        const z00 = zeroDepthRead.element(gy0.mul(gw).add(gx0));
        const z10 = zeroDepthRead.element(gy0.mul(gw).add(gx1));
        const z01 = zeroDepthRead.element(gy1.mul(gw).add(gx0));
        const z11 = zeroDepthRead.element(gy1.mul(gw).add(gx1));
        const maxZ = max(max(z00, z10), max(z01, z11));

        // Only emit a 16x16 Early-Out hardware depth quad when ALL 4 sub-cells
        // reached zero transmittance inside the frustum.
        If(maxZ.lessThan(u.farPlane.mul(1.25)), () => {
          const slot = atomicAdd(earlyOutIndirectAtomic.element(uint(1)), uint(1));
          // Convert conservative viewZ to WebGPU [0,1] perspective NDC depth:
          // ndcZ = (projA * z + projB) / z (padded slightly behind so foreground smoke isn't clipped)
          const safeZ = max(maxZ.mul(1.08), u.nearPlane.mul(1.1));
          const ndcZ = clamp(u.projA.mul(safeZ).add(u.projB).div(safeZ), 0.001, 0.9999);
          earlyOutTilesRW.element(slot).assign(vec4(float(tx), float(ty), ndcZ, safeZ));
        });
      });
    })().compute(this.capacityTiles, [64]);

    // ---- Build Early-Out drawIndirect Mesh (4-MRT depth-only pre-pass) ---
    const earlyOutGeo = new BufferGeometry();
    earlyOutGeo.setAttribute(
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
    (earlyOutGeo as unknown as { setIndirect(attr: unknown): void }).setIndirect(
      this.earlyOutIndirectAttr,
    );

    const earlyOutMat = new MeshBasicNodeMaterial();
    earlyOutMat.depthTest = true;
    earlyOutMat.depthWrite = true;
    earlyOutMat.colorWrite = false;
    earlyOutMat.side = DoubleSide;
    earlyOutMat.blending = NoBlending;
    assignMaterialNodes(earlyOutMat, {
      vertexNode: Fn(() => {
        const rec = earlyOutTilesRead.element(instanceIndex);
        const tileOrigin = rec.xy;
        // Align 2x2-cell (16x16 px) tile corners directly against gridSize so
        // odd gridWidth / gridHeight viewports stay 1:1 registered with P14b/P14d.
        const corner = tileOrigin.add(positionLocal.xy).mul(2).div(max(u.gridSize, vec2(1, 1)));
        const ndcX = clamp(corner.x, 0, 1).mul(2).sub(1);
        const ndcY = float(1).sub(clamp(corner.y, 0, 1).mul(2));
        return vec4(ndcX, ndcY, rec.z, float(1));
      })(),
      mrtNode: mrt({
        output: vec4(0, 0, 0, 0),
        g1: vec4(0, 0, 0, 0),
        g2: vec4(0, 0, 0, 0),
        g3: vec4(0, 0, 0, 0),
      }),
    });
    this.earlyOutMesh = new Mesh(earlyOutGeo, earlyOutMat);
    this.earlyOutMesh.frustumCulled = false;
    this.earlyOutScene = new Scene();
    this.earlyOutScene.add(this.earlyOutMesh);
    this.ownedDisposables.push(earlyOutGeo, earlyOutMat);

    // ---- Build GPU Particle Billboard Meshes (Splat + Accumulate) --------
    const particleGeo = new PlaneGeometry(2, 2);
    const { splatMat: partSplatMat, accumMat: partAccumMat } = this.createParticleMaterials(
      partPosRead,
      partColRead,
    );
    this.particleSplatMesh = new InstancedMesh(particleGeo, partSplatMat, AVBOIT_PARTICLE_COUNT);
    this.particleSplatMesh.frustumCulled = false;
    this.particleSplatScene = new Scene();
    this.particleSplatScene.add(this.particleSplatMesh);

    this.particleAccumMesh = new InstancedMesh(particleGeo, partAccumMat, AVBOIT_PARTICLE_COUNT);
    this.particleAccumMesh.frustumCulled = false;
    this.particleAccumScene = new Scene();
    this.particleAccumScene.add(this.particleAccumMesh);

    this.ownedDisposables.push(particleGeo, partSplatMat, partAccumMat);
  }

  /**
   * TSL helper: map positive linear `viewZ` through the GPU 1D Depth Warp LUT.
   * Forbids interpolation across empty gaps (`allowInterpNext == 0` at END/SINGLE/EMPTY).
   */
  sampleDepthWarpNode(viewZ: TslNode): {
    readonly physCoord: TslNode;
    readonly slice0: TslNode;
    readonly slice1: TslNode;
    readonly frac: TslNode;
    readonly allowInterpNext: TslNode;
    readonly spanFlag: TslNode;
  } {
    const u = this.uniforms;
    const activeV = max(float(this.warpMetaRead.element(uint(0))), float(1));
    const nearP = max(u.nearPlane, float(0.001));
    const farP = max(u.farPlane, nearP.mul(1.05));
    const z = clamp(viewZ, nearP, farP);
    const t = clamp(log2(z.div(nearP)).div(max(log2(farP.div(nearP)), float(0.0001))), 0, 1);
    const maxIdx = max(activeV.sub(1), float(0));
    const vCoord = t.mul(maxIdx);
    const vIdx = uint(clamp(floor(vCoord), 0, maxIdx));
    const rawFrac = clamp(vCoord.sub(floor(vCoord)), 0, 1);

    const entry = this.warpLutRead.element(vIdx);
    const allowNext = entry.z;
    const effFrac = rawFrac.mul(allowNext);
    const maxPhys = max(u.physicalBudget.sub(1), float(0));
    const slice0 = uint(clamp(entry.x, 0, maxPhys));
    const slice1 = uint(clamp(entry.x.add(allowNext), 0, maxPhys));
    return {
      physCoord: entry.x.add(effFrac),
      slice0,
      slice1,
      frac: effFrac,
      allowInterpNext: allowNext,
      spanFlag: entry.y,
    };
  }

  /**
   * TSL helper: 3D trilinear sample of the 10|10|10 packed transmittance LUT
   * at `(screenUV, physCoord + depthOffsetSlices)`.
   * Returns `vec3(1, 1, 1)` for `sampleZ < 0` (in front of the first layer).
   */
  sampleTransmittance3DNode(uvCoord: TslNode, physCoord: TslNode): TslNode {
    const u = this.uniforms;
    const sampleZ = physCoord.add(u.depthOffsetSlices);
    const maxPhysF = max(u.physicalBudget.sub(1), float(0));
    const clampedZ = clamp(sampleZ, 0, maxPhysF);
    const z0 = uint(floor(clampedZ));
    const z1 = uint(min(floor(clampedZ).add(1), maxPhysF));
    const fz = clamp(clampedZ.sub(floor(clampedZ)), 0, 1);

    const gSize = u.gridSize;
    const gPos = uvCoord.mul(gSize).sub(vec2(0.5, 0.5));
    const gMax = gSize.sub(vec2(1, 1));
    const x0 = uint(clamp(floor(gPos.x), 0, gMax.x));
    const y0 = uint(clamp(floor(gPos.y), 0, gMax.y));
    const x1 = uint(clamp(floor(gPos.x).add(1), 0, gMax.x));
    const y1 = uint(clamp(floor(gPos.y).add(1), 0, gMax.y));
    const fx = clamp(gPos.x.sub(floor(gPos.x)), 0, 1);
    const fy = clamp(gPos.y.sub(floor(gPos.y)), 0, 1);
    const gw = uint(gSize.x);

    const decode10 = (packed: TslNode): TslNode => vec3(
      float(bitAnd(packed, uint(0x3ff))),
      float(bitAnd(shiftRight(packed, uint(10)), uint(0x3ff))),
      float(bitAnd(shiftRight(packed, uint(20)), uint(0x3ff))),
    ).div(1023.0);

    const sampleCell = (cx: TslNode, cy: TslNode): TslNode => {
      const base = cy.mul(gw).add(cx).mul(uint(AVBOIT_MAX_PHYSICAL_SLICES));
      const t0 = decode10(this.transmittanceLutRead.element(base.add(z0)));
      const t1 = decode10(this.transmittanceLutRead.element(base.add(z1)));
      return mix(t0, t1, fz);
    };

    const c00 = sampleCell(x0, y0);
    const c10 = sampleCell(x1, y0);
    const c01 = sampleCell(x0, y1);
    const c11 = sampleCell(x1, y1);
    const trilinear = mix(mix(c00, c10, fx), mix(c01, c11, fx), fy);
    const beforeFirst = step(sampleZ, float(-0.0001));
    return mix(trilinear, vec3(1, 1, 1), beforeFirst);
  }

  /**
   * TSL helper: map a `P14b` 4x4 SSAA fragment's `screenUV` to its owning 1/8
   * voxel cell index and its exact deterministic 4x4 Bayer ordered-dither
   * threshold `(bayer16 + 0.5) / 16`.
   *
   * By Hermite's identity, summing `floor(V/16 + (k + 0.5)/16)` over all 16
   * sub-samples of a fully covered cell equals `floor(V + 0.5)` with ZERO
   * quantisation bias, while slanted edges resolve 16 smooth coverage levels.
   */
  splatSubsampleInfoNode(uvCoord: TslNode): {
    readonly cellIdx: TslNode;
    readonly dither: TslNode;
  } {
    const gSize = this.uniforms.gridSize;
    const gCoord = clamp(floor(uvCoord.mul(gSize)), vec2(0, 0), gSize.sub(vec2(1, 1)));
    const cellIdx = uint(gCoord.y).mul(uint(gSize.x)).add(uint(gCoord.x));

    const subCoord = floor(uvCoord.mul(gSize.mul(AVBOIT_SPLAT_SUPERSAMPLE)));
    const sx = bitAnd(uint(max(subCoord.x, float(0))), uint(3));
    const sy = bitAnd(uint(max(subCoord.y, float(0))), uint(3));
    const x0 = bitAnd(sx, uint(1));
    const x1 = bitAnd(shiftRight(sx, uint(1)), uint(1));
    const y0 = bitAnd(sy, uint(1));
    const y1 = bitAnd(shiftRight(sy, uint(1)), uint(1));
    const m0 = bitXorU(x0, y0);
    const m1 = bitXorU(x1, y1);
    const bayer16 = bitOr(
      shiftLeft(m0, uint(3)),
      bitOr(shiftLeft(y0, uint(2)), bitOr(shiftLeft(m1, uint(1)), y1)),
    );
    const dither = float(bayer16).add(0.5).div(16.0);
    return { cellIdx, dither };
  }

  /**
   * TSL helper: atomic monochrome `8|8|8|8` extinction splat into one slice
   * with pre-check saturation clamp (prevents 8-bit lane carry into adjacent
   * slice) and lock-free `atomicMin(overflowMinDepth, slice)` guard.
   */
  splatMonoSliceNode(
    cellIdx: TslNode,
    sliceIdx: TslNode,
    tauVal: TslNode,
    ditherThreshold: TslNode = float(0.5),
  ): void {
    const q = uint(clamp(tauVal.mul(AVBOIT_MONO_SCALE).add(ditherThreshold), 0, AVBOIT_MONO_MAX_ADD));
    If(q.greaterThan(uint(0)), () => {
      const wordIdx = cellIdx.mul(uint(AVBOIT_MONO_WORDS)).add(shiftRight(sliceIdx, uint(2)));
      const laneShift = shiftLeft(bitAnd(sliceIdx, uint(3)), uint(3));
      const curWord = atomicLoad(this.monoExtinctionAtomic.element(wordIdx));
      const curLane = bitAnd(shiftRight(curWord, laneShift), uint(0xff));
      // Saturate before 255 to prevent binary carry into the next 8-bit slice lane.
      If(curLane.lessThan(uint(AVBOIT_MONO_SAT_QUANT)), () => {
        const room = uint(AVBOIT_MONO_SAT_QUANT).sub(curLane);
        const safeQ = min(q, room);
        const packedAdd = shiftLeft(safeQ, laneShift);
        const prev = atomicAdd(this.monoExtinctionAtomic.element(wordIdx), packedAdd);
        const prevLane = bitAnd(shiftRight(prev, laneShift), uint(0xff));
        If(prevLane.add(safeQ).greaterThanEqual(uint(AVBOIT_MONO_SAT_QUANT)), () => {
          atomicMin(this.overflowAtomic.element(cellIdx), sliceIdx);
        });
      }).Else(() => {
        atomicMin(this.overflowAtomic.element(cellIdx), sliceIdx);
      });
      const occIdx = cellIdx.mul(uint(AVBOIT_OCCUPANCY_WORDS)).add(shiftRight(sliceIdx, uint(5)));
      atomicOr(this.occMaskAtomic.element(occIdx), shiftLeft(uint(1), bitAnd(sliceIdx, uint(31))));
    });
  }

  /**
   * TSL helper: atomic coloured `10|10|10` RGB extinction splat into one slice
   * with per-channel pre-check saturation clamp (prevents cross-channel carry
   * R->G / G->B) and lock-free `atomicMin(overflowMinDepth, slice)` strictly
   * when ALL 3 channels saturate (so stacked tinted glass keeps its pass-band).
   */
  splatColorSliceNode(
    cellIdx: TslNode,
    sliceIdx: TslNode,
    tauRgb: TslNode,
    ditherThreshold: TslNode = float(0.5),
  ): void {
    const qR = uint(clamp(tauRgb.r.mul(AVBOIT_COLOR_SCALE).add(ditherThreshold), 0, AVBOIT_COLOR_MAX_ADD));
    const qG = uint(clamp(tauRgb.g.mul(AVBOIT_COLOR_SCALE).add(ditherThreshold), 0, AVBOIT_COLOR_MAX_ADD));
    const qB = uint(clamp(tauRgb.b.mul(AVBOIT_COLOR_SCALE).add(ditherThreshold), 0, AVBOIT_COLOR_MAX_ADD));
    If(qR.add(qG).add(qB).greaterThan(uint(0)), () => {
      const idx = cellIdx.mul(uint(AVBOIT_MAX_PHYSICAL_SLICES)).add(sliceIdx);
      // Cap each 10-bit channel at 768 (tau=18, exp(-18)≈1.5e-8), leaving 255
      // headroom below 1023 so concurrent atomicAdd cannot carry into G or B.
      const cap = uint(768);
      const cur = atomicLoad(this.colorExtinctionAtomic.element(idx));
      const curR = bitAnd(cur, uint(0x3ff));
      const curG = bitAnd(shiftRight(cur, uint(10)), uint(0x3ff));
      const curB = bitAnd(shiftRight(cur, uint(20)), uint(0x3ff));
      const addR = select(curR.lessThan(cap), min(qR, cap.sub(curR)), uint(0));
      const addG = select(curG.lessThan(cap), min(qG, cap.sub(curG)), uint(0));
      const addB = select(curB.lessThan(cap), min(qB, cap.sub(curB)), uint(0));
      If(addR.add(addG).add(addB).greaterThan(uint(0)), () => {
        const packedAdd = bitOr(addR, bitOr(shiftLeft(addG, uint(10)), shiftLeft(addB, uint(20))));
        const prev = atomicAdd(this.colorExtinctionAtomic.element(idx), packedAdd);
        const nR = bitAnd(prev, uint(0x3ff)).add(addR);
        const nG = bitAnd(shiftRight(prev, uint(10)), uint(0x3ff)).add(addG);
        const nB = bitAnd(shiftRight(prev, uint(20)), uint(0x3ff)).add(addB);
        // Latch zero-transmittance overflow ONLY when all 3 RGB channels saturate;
        // single-channel absorption (e.g. stacked red glass) preserves the pass-band.
        const allSat = nR.greaterThanEqual(uint(AVBOIT_COLOR_SAT_QUANT))
          .and(nG.greaterThanEqual(uint(AVBOIT_COLOR_SAT_QUANT)))
          .and(nB.greaterThanEqual(uint(AVBOIT_COLOR_SAT_QUANT)));
        If(allSat, () => {
          atomicMin(this.overflowAtomic.element(cellIdx), sliceIdx);
        });
      }).Else(() => {
        const allSat = curR.greaterThanEqual(uint(AVBOIT_COLOR_SAT_QUANT))
          .and(curG.greaterThanEqual(uint(AVBOIT_COLOR_SAT_QUANT)))
          .and(curB.greaterThanEqual(uint(AVBOIT_COLOR_SAT_QUANT)));
        If(allSat, () => {
          atomicMin(this.overflowAtomic.element(cellIdx), sliceIdx);
        });
      });
      const occIdx = cellIdx.mul(uint(AVBOIT_OCCUPANCY_WORDS)).add(shiftRight(sliceIdx, uint(5)));
      atomicOr(this.occMaskAtomic.element(occIdx), shiftLeft(uint(1), bitAnd(sliceIdx, uint(31))));
    });
  }

  /**
   * Build both `P14b` (monochrome extinction splat) and `P14d` (4-MRT unordered
   * accumulation) billboard materials for the GPU particle InstancedMesh.
   */
  private createParticleMaterials(
    partPosRead: TslStorageNode,
    partColRead: TslStorageNode,
  ): { splatMat: MeshBasicNodeMaterial; accumMat: MeshBasicNodeMaterial } {
    const u = this.uniforms;
    const ctx = this.session.transparencyContext;

    const buildBillboardVertex = (): {
      vertexNode: TslNode;
      vQuad: TslNode;
      vViewZ: TslNode;
      vColMeta: TslNode;
    } => {
      const pPosSize = partPosRead.element(instanceIndex);
      const pColMeta = partColRead.element(instanceIndex);
      const centerView = cameraViewMatrix.mul(vec4(pPosSize.xyz, 1.0));
      const radius = pPosSize.w;
      const isWeatherRain = u.particlePresetCode.greaterThan(2.5)
        .and(u.particlePresetCode.lessThan(3.5))
        .and(this.session.weather.uniforms.enabled.greaterThan(0.5));
      // §12.3 Weather rain: thin velocity-elongated streaks (~1.5 cm wide, ~55 cm tall)
      // with subtle wind tilt instead of round snowballs.
      const halfW = select(isWeatherRain, radius.mul(0.14), radius);
      const halfH = select(isWeatherRain, radius.mul(4.8), radius);
      const windTiltX = select(isWeatherRain, positionLocal.y.mul(radius).mul(-0.40), float(0));
      const billboardView = vec4(
        centerView.x.add(positionLocal.x.mul(halfW)).add(windTiltX),
        centerView.y.add(positionLocal.y.mul(halfH)),
        centerView.z,
        1.0,
      );
      const clip = cameraProjectionMatrix.mul(billboardView);
      // Hide inactive particles cleanly off-clip
      const inactive = radius.lessThanEqual(0.0001).or(abs(pColMeta.w).lessThanEqual(0.001));
      const finalClip = select(inactive, vec4(0, 0, -2, 1), clip);

      const vQuad = varying(positionLocal.xy, 'vPartQuad');
      const vViewZ = varying(max(billboardView.z.mul(-1), float(0)), 'vPartViewZ');
      const vColMeta = varying(pColMeta, 'vPartColMeta');
      return { vertexNode: finalClip, vQuad, vViewZ, vColMeta };
    };

    // ---- P14b Particle Extinction Splat Material -------------------------
    const splatVert = buildBillboardVertex();
    const splatMat = new MeshBasicNodeMaterial();
    splatMat.side = DoubleSide;
    splatMat.depthTest = false;
    splatMat.depthWrite = false;
    splatMat.colorWrite = false;
    splatMat.blending = NoBlending;
    assignMaterialNodes(splatMat, {
      vertexNode: splatVert.vertexNode,
      fragmentNode: Fn(() => {
        const r2 = dot(splatVert.vQuad, splatVert.vQuad);
        // Additive sparks have negative signedAlpha -> zero extinction
        const signedAlpha = splatVert.vColMeta.w;
        r2.greaterThan(1.0).or(signedAlpha.lessThanEqual(0.004)).discard();

        const soft = pow(max(float(1).sub(r2), float(0)), float(1.4));
        const alpha = clamp(signedAlpha.mul(soft), 0, 0.995);
        alpha.lessThanEqual(0.004).discard();

        // Conservative opaque occlusion check against 1x sceneDepth
        const sd = this.sceneDepthTexNode;
        const occBias = max(float(0.03), sd.g.mul(0.006));
        sd.a.greaterThan(0.5).and(splatVert.vViewZ.greaterThan(sd.g.add(occBias))).discard();

        const sub = this.splatSubsampleInfoNode(screenUV);
        const warp = this.sampleDepthWarpNode(splatVert.vViewZ);
        const tauSub = log(max(float(1).sub(alpha), float(0.0001))).mul(-AVBOIT_SPLAT_INV_SAMPLES);

        If(warp.allowInterpNext.greaterThan(0.5).and(warp.slice1.notEqual(warp.slice0)), () => {
          this.splatMonoSliceNode(sub.cellIdx, warp.slice0, tauSub.mul(float(1).sub(warp.frac)), sub.dither);
          this.splatMonoSliceNode(sub.cellIdx, warp.slice1, tauSub.mul(warp.frac), sub.dither);
        }).Else(() => {
          this.splatMonoSliceNode(sub.cellIdx, warp.slice0, tauSub, sub.dither);
        });
        return vec4(0, 0, 0, 0);
      })(),
    });

    // ---- P14d Particle 4-MRT Unordered Accumulation Material -------------
    const accumVert = buildBillboardVertex();
    const accumMat = new MeshBasicNodeMaterial();
    accumMat.side = DoubleSide;
    accumMat.transparent = true;
    accumMat.depthTest = true;
    accumMat.depthWrite = false;
    accumMat.blending = CustomBlending;
    accumMat.blendSrc = OneFactor;
    accumMat.blendDst = OneFactor;
    accumMat.blendSrcAlpha = OneFactor;
    accumMat.blendDstAlpha = OneFactor;

    // Single-pass 4-MRT evaluation: runs discard, depth warp, 3D transmittance
    // LUT fetch and 3D froxel prefix fetch ONCE per particle fragment instead
    // of repeating them 3-4x across the 4 MRT outputs.
    const ParticleMrtStruct = struct(
      { output: 'vec4', g1: 'vec4', g2: 'vec4', g3: 'vec4' },
      'AvboitParticleMrt',
    );
    const partMrt = Fn(() => {
      const r2 = dot(accumVert.vQuad, accumVert.vQuad);
      const signedAlpha = accumVert.vColMeta.w;
      const absAlpha = abs(signedAlpha);
      r2.greaterThan(1.0).or(absAlpha.lessThanEqual(0.004)).discard();

      const soft = pow(max(float(1).sub(r2), float(0)), float(1.4));
      const alpha = clamp(absAlpha.mul(soft), 0, 0.995);
      alpha.lessThanEqual(0.004).discard();

      // Exact 1x sceneDepth opaque occlusion test
      const sd = this.sceneDepthTexNode;
      const occBias = max(float(0.015), sd.g.mul(0.003));
      sd.a.greaterThan(0.5).and(accumVert.vViewZ.greaterThan(sd.g.add(occBias))).discard();

      const warp = this.sampleDepthWarpNode(accumVert.vViewZ);
      const tBefore = this.sampleTransmittance3DNode(screenUV, warp.physCoord);
      const fv = this.session.froxelVolume;
      const froxelOn = step(float(0.5), fv.uniforms.froxelActive);
      const pref3D = fv.samplePrefix3DNode(screenUV, accumVert.vViewZ);
      const tauFog = ctx.fogDensity.mul(accumVert.vViewZ);
      const tFogAna = exp(tauFog.mul(-1));
      const sFogAna = ctx.fogColor.mul(float(1).sub(tFogAna));
      const tFog = mix(vec3(tFogAna, tFogAna, tFogAna), pref3D.transmittanceRgb, froxelOn);
      const sFog = mix(sFogAna, pref3D.scatter, froxelOn);

      const isCoverage = step(float(0), signedAlpha);
      const isAdditive = step(signedAlpha, float(0));
      const baseCol = accumVert.vColMeta.rgb;

      const smokeLit = baseCol.mul(
        ctx.lightColor.mul(ctx.lightIntensity.mul(0.32)).add(ctx.ambientColor.mul(2.1)),
      );
      const covPremulFogged = smokeLit.mul(alpha).mul(tFog).add(sFog.mul(alpha));
      const outCov = tBefore.mul(covPremulFogged).mul(isCoverage);
      const wRgb = tBefore.mul(alpha).mul(isCoverage);
      const wScalar = dot(wRgb, vec3(0.3333333, 0.3333333, 0.3333333));
      const optDepth = wScalar.mul(accumVert.vViewZ);

      // §9.1 Beer-Lambert fog: additive sparks multiply ONLY by T_fog(z), never +S_fog(z).
      const outAdd = max(tBefore.mul(baseCol.mul(soft)).mul(tFog).mul(isAdditive), vec3(0));
      const tauExact = log(max(float(1).sub(alpha), float(0.0001))).mul(-1).mul(isCoverage);
      // §4.5 Record luminance-weighted viewZ of additive particles in g3.a so
      // `oit:Transmittance.a` carries exact depth for `P14e_FsssTransparent`.
      const addLum = dot(outAdd, vec3(0.2126, 0.7152, 0.0722));

      return ParticleMrtStruct(
        vec4(max(outCov, vec3(0)), wScalar),
        vec4(wRgb, optDepth),
        vec4(outAdd, float(0)),
        vec4(tauExact, tauExact, tauExact, addLum.mul(accumVert.vViewZ)),
      );
    })().toVar('avboitPartMrt');

    assignMaterialNodes(accumMat, {
      vertexNode: accumVert.vertexNode,
      mrtNode: mrt({
        output: partMrt.get('output'),
        g1: partMrt.get('g1'),
        g2: partMrt.get('g2'),
        g3: partMrt.get('g3'),
      }),
    });

    return { splatMat, accumMat };
  }

  /**
   * Sync camera frustum uniforms, collect view-space depth bounds of all
   * visible layer-1 transparent meshes and active particle emitters, then run
   * `P14a_OITBoundsWarp` compute kernels (particle sim -> virtual occupancy ->
   * GPU auto-halving prefix sum -> 1D Depth Warp LUT).
   */
  runBoundsAndWarp(camera: PerspectiveCamera, frameIndex: number, reversedZ = false): void {
    const compute = asComputeRenderer(this.session.platform.renderer);
    const near = Math.max(camera.near, 0.01);
    const far = Math.max(camera.far, near * 2);
    this.uniforms.nearPlane.value = near;
    this.uniforms.farPlane.value = far;
    // WebGPU [0, 1] Forward-Z or [1, 0] Reversed-Z perspective projection depth: ndcZ = (projA * z + projB) / z
    const proj = computeAvboitDepthProjectionCpu(near, far, reversedZ);
    this.uniforms.projA.value = proj.projA;
    this.uniforms.projB.value = proj.projB;

    const presetCode = this.particlesEnabled ? presetToCode(this.particlePreset) : 0;
    this.uniforms.particlePresetCode.value = presetCode;
    this.uniforms.particleFrame.value = frameIndex;
    this.uniforms.particleSceneMode.value = this.sceneId === 't01_color_bounce_box' ? 0 : 1;

    if (presetCode > 0) {
      compute.compute(this.particleSimKernel);
    }

    // Collect view-space [zMin, zMax] bounds of all visible layer-1 transparent meshes
    const boundsArr = this.boundsAttr.array as Float32Array;
    let count = 0;
    camera.updateMatrixWorld();
    const viewMatrix = camera.matrixWorldInverse;

    const pushBox = (box: Box3): void => {
      if (count >= AVBOIT_MAX_BOUNDS || box.isEmpty()) return;
      const mn = box.min;
      const mx = box.max;
      const c = this.tmpCorners;
      c[0]!.set(mn.x, mn.y, mn.z);
      c[1]!.set(mx.x, mn.y, mn.z);
      c[2]!.set(mn.x, mx.y, mn.z);
      c[3]!.set(mx.x, mx.y, mn.z);
      c[4]!.set(mn.x, mn.y, mx.z);
      c[5]!.set(mx.x, mn.y, mx.z);
      c[6]!.set(mn.x, mx.y, mx.z);
      c[7]!.set(mx.x, mx.y, mx.z);

      let zMin = Number.POSITIVE_INFINITY;
      let zMax = Number.NEGATIVE_INFINITY;
      for (let i = 0; i < 8; i += 1) {
        c[i]!.applyMatrix4(viewMatrix);
        const vz = -c[i]!.z;
        if (vz < zMin) zMin = vz;
        if (vz > zMax) zMax = vz;
      }
      if (zMax < near || zMin > far) return;
      const o = count * 4;
      boundsArr[o] = Math.max(near, zMin);
      boundsArr[o + 1] = Math.min(far, zMax);
      boundsArr[o + 2] = 1;
      boundsArr[o + 3] = 0;
      count += 1;
    };

    this.session.platform.scene.traverse((obj) => {
      if (!obj.visible) return;
      const mesh = obj as Mesh;
      if (!mesh.isMesh) return;
      if (!mesh.layers.isEnabled(1)) return;
      this.tmpBox.setFromObject(mesh);
      pushBox(this.tmpBox);
    });

    if (presetCode > 0) {
      if (presetCode === 3 && this.session.weather.uniforms.enabled.value > 0.5) {
        // Camera-anchored outdoor rain volume matching `particleSimKernel`
        const cp = camera.position;
        this.tmpBox.min.set(cp.x - 12.0, cp.y - 2.5, cp.z - 12.0);
        this.tmpBox.max.set(cp.x + 12.0, cp.y + 9.0, cp.z + 12.0);
        pushBox(this.tmpBox);
      } else {
        for (const eb of particleEmitterBounds(this.particlePreset, this.sceneId)) {
          this.tmpBox.min.set(
            eb.center[0] - eb.halfExtents[0],
            eb.center[1] - eb.halfExtents[1],
            eb.center[2] - eb.halfExtents[2],
          );
          this.tmpBox.max.set(
            eb.center[0] + eb.halfExtents[0],
            eb.center[1] + eb.halfExtents[1],
            eb.center[2] + eb.halfExtents[2],
          );
          pushBox(this.tmpBox);
        }
      }
    }

    this.uniforms.activeBoundsCount.value = count;
    this.boundsAttr.needsUpdate = true;

    compute.compute(this.markVirtualOccKernel);
    compute.compute(this.compactWarpLutKernel);
  }

  /** Clear `P14b` atomic buffers before rasterizing extinction splats. */
  clearExtinctionBuffers(): void {
    const compute = asComputeRenderer(this.session.platform.renderer);
    compute.compute(this.clearExtinctionKernel);
  }

  /** Run `P14c_OITIntegrate` transmittance prefix sum & Early-Out indirect build. */
  runIntegrateAndEarlyOut(): void {
    const compute = asComputeRenderer(this.session.platform.renderer);
    compute.compute(this.integrateKernel);
    compute.compute(this.clearEarlyOutKernel);
    compute.compute(this.buildEarlyOutTilesKernel);
  }

  /** True GPU storage buffer readback (`getArrayBufferAsync`) for §3 verification. */
  async readStats(): Promise<AvboitStats> {
    const compute = asComputeRenderer(this.session.platform.renderer);
    const [
      warpMetaRaw,
      monoRaw,
      colorRaw,
      overflowRaw,
      zeroDepthRaw,
      indirectRaw,
      partPosRaw,
    ] = await Promise.all([
      compute.getArrayBufferAsync(this.warpMetaAttr),
      compute.getArrayBufferAsync(this.monoExtinctionAttr),
      compute.getArrayBufferAsync(this.colorExtinctionAttr),
      compute.getArrayBufferAsync(this.overflowAttr),
      compute.getArrayBufferAsync(this.zeroTransDepthAttr),
      compute.getArrayBufferAsync(this.earlyOutIndirectAttr),
      compute.getArrayBufferAsync(this.particlePosSizeAttr),
    ]);

    const warpMeta = new Uint32Array(warpMetaRaw);
    const mono = new Uint32Array(monoRaw);
    const color = new Uint32Array(colorRaw);
    const overflow = new Uint32Array(overflowRaw);
    const zeroDepth = new Float32Array(zeroDepthRaw);
    const indirect = new Uint32Array(indirectRaw);
    const partPos = new Float32Array(partPosRaw);

    const activeCells = this.gridWidth * this.gridHeight;
    let monoNonZeroWords = 0;
    let monoMaxQuant = 0;
    const monoLimit = activeCells * AVBOIT_MONO_WORDS;
    for (let i = 0; i < monoLimit; i += 1) {
      const w = mono[i]!;
      if (w !== 0) {
        monoNonZeroWords += 1;
        for (let lane = 0; lane < 4; lane += 1) {
          const q = (w >>> (lane * 8)) & 0xff;
          if (q > monoMaxQuant) monoMaxQuant = q;
        }
      }
    }

    let colorNonZeroWords = 0;
    let maxR = 0;
    let maxG = 0;
    let maxB = 0;
    const colorLimit = activeCells * AVBOIT_MAX_PHYSICAL_SLICES;
    for (let i = 0; i < colorLimit; i += 1) {
      const w = color[i]!;
      if (w !== 0) {
        colorNonZeroWords += 1;
        const r = w & 0x3ff;
        const g = (w >>> 10) & 0x3ff;
        const b = (w >>> 20) & 0x3ff;
        if (r > maxR) maxR = r;
        if (g > maxG) maxG = g;
        if (b > maxB) maxB = b;
      }
    }

    let overflowCells = 0;
    let minOverflowSlice = AVBOIT_MAX_PHYSICAL_SLICES;
    let zeroTransmittanceCells = 0;
    const farThreshold = this.uniforms.farPlane.value * 1.25;
    for (let i = 0; i < activeCells; i += 1) {
      const ov = overflow[i]!;
      if (ov < AVBOIT_MAX_PHYSICAL_SLICES) {
        overflowCells += 1;
        if (ov < minOverflowSlice) minOverflowSlice = ov;
      }
      if (zeroDepth[i]! < farThreshold) {
        zeroTransmittanceCells += 1;
      }
    }

    let activeParticles = 0;
    for (let i = 0; i < AVBOIT_PARTICLE_COUNT; i += 1) {
      if (partPos[i * 4 + 3]! > 0.0001) activeParticles += 1;
    }

    return {
      mode: this.mode,
      gridWidth: this.gridWidth,
      gridHeight: this.gridHeight,
      physicalBudget: this.uniforms.physicalBudget.value,
      initialVirtualSlices: this.uniforms.initialVirtualSlices.value,
      activeVirtualSlices: warpMeta[0] ?? 0,
      halvingShift: warpMeta[1] ?? 0,
      usedPhysicalSlices: warpMeta[2] ?? 0,
      activeBoundsCount: warpMeta[3] ?? 0,
      depthOffsetSlices: this.uniforms.depthOffsetSlices.value,
      monoNonZeroWords,
      monoMaxQuant,
      colorNonZeroWords,
      colorMaxQuantRgb: [maxR, maxG, maxB],
      overflowCells,
      minOverflowSlice,
      zeroTransmittanceCells,
      earlyOutIndirectArgs: [
        indirect[0] ?? 6,
        indirect[1] ?? 0,
        indirect[2] ?? 0,
        indirect[3] ?? 0,
      ],
      particlePreset: this.particlePreset,
      particlesEnabled: this.particlesEnabled,
      activeParticles,
      sampleParticle0Pos: [partPos[0] ?? 0, partPos[1] ?? 0, partPos[2] ?? 0],
      sampleParticle1Pos: [partPos[4] ?? 0, partPos[5] ?? 0, partPos[6] ?? 0],
    };
  }

  resize(width: number, height: number): void {
    this.gridWidth = Math.min(this.maxGridWidth, Math.max(2, Math.ceil(width / AVBOIT_GRID_DIVISOR)));
    this.gridHeight = Math.min(this.maxGridHeight, Math.max(2, Math.ceil(height / AVBOIT_GRID_DIVISOR)));
    this.tileWidth = Math.max(1, Math.ceil(this.gridWidth / 2));
    this.tileHeight = Math.max(1, Math.ceil(this.gridHeight / 2));
    this.uniforms.gridSize.value.set(this.gridWidth, this.gridHeight);
    this.uniforms.tileSize.value.set(this.tileWidth, this.tileHeight);
    this.uniforms.activeCells.value = this.gridWidth * this.gridHeight;
    this.uniforms.activeTiles.value = this.tileWidth * this.tileHeight;
    this.splatDummyTarget.setSize(
      this.gridWidth * AVBOIT_SPLAT_SUPERSAMPLE,
      this.gridHeight * AVBOIT_SPLAT_SUPERSAMPLE,
    );
    this.accumTarget.setSize(width, height);
    this.sceneDepthTexNode.value = this.session.sceneDepth.textures[0];
  }

  dispose(renderer?: WebGPURenderer): void {
    this.splatDummyTarget.dispose();
    this.accumTarget.dispose();
    for (const d of this.ownedDisposables) {
      d.dispose();
    }
    this.ownedDisposables.length = 0;
    disposeStorageAttributes(renderer, [
      this.boundsAttr,
      this.virtualOccAttr,
      this.warpLutAttr,
      this.warpMetaAttr,
      this.physSliceViewZAttr,
      this.monoExtinctionAttr,
      this.colorExtinctionAttr,
      this.occMaskAttr,
      this.overflowAttr,
      this.transmittanceLutAttr,
      this.zeroTransDepthAttr,
      this.earlyOutTilesAttr,
      this.earlyOutIndirectAttr,
      this.particlePosSizeAttr,
      this.particleColorMetaAttr,
    ]);
  }
}
