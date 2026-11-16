/**
 * Narrow, strictly-typed facade over `three/tsl` and `MeshBasicNodeMaterial`.
 *
 * Isolating `@types/three`'s combinatorial `Node<T>` generics behind this single
 * 95-line boundary allows 100% of platform, scene, feature, pipeline and
 * runtime modules to compile under strict TypeScript with ZERO `@ts-nocheck`.
 */
import { MeshBasicNodeMaterial, NoBlending, Vector4 } from 'three/webgpu';
import * as rawTsl from 'three/tsl';

export type TslInput = TslNode | number | boolean;

export interface TslNode {
  readonly x: TslNode;
  readonly y: TslNode;
  readonly z: TslNode;
  readonly w: TslNode;
  readonly r: TslNode;
  readonly g: TslNode;
  readonly b: TslNode;
  readonly a: TslNode;
  readonly rg: TslNode;
  readonly rgb: TslNode;
  readonly xyz: TslNode;
  readonly xy: TslNode;
  readonly zw: TslNode;
  readonly gba: TslNode;
  add(other: TslInput): TslNode;
  sub(other: TslInput): TslNode;
  mul(other: TslInput): TslNode;
  div(other: TslInput): TslNode;
  greaterThan(other: TslInput): TslNode;
  lessThanEqual(other: TslInput): TslNode;
  and(other: TslInput): TslNode;
  or(other: TslInput): TslNode;
  discard(): TslNode;
  // --- M1 multi-light additions (all verified on three r187 WebGPU) ---
  /** Dynamic index into a storage/uniform-array buffer. */
  element(index: TslInput): TslNode;
  /** Mutable shader variable (required before assign inside Fn/Loop/If). */
  toVar(name?: string): TslNode;
  toConst(name?: string): TslNode;
  assign(other: TslInput): TslNode;
  addAssign(other: TslInput): TslNode;
  subAssign(other: TslInput): TslNode;
  equal(other: TslInput): TslNode;
  notEqual(other: TslInput): TslNode;
  lessThan(other: TslInput): TslNode;
  greaterThanEqual(other: TslInput): TslNode;
  oneMinus(): TslNode;
  negate(): TslNode;
  length(): TslNode;
  lengthSq(): TslNode;
  cross(other: TslInput): TslNode;
  level(mip: TslInput): TslTextureNode;
  load(coords: TslInput): TslTextureNode;
  /** Compile a Fn() result into a compute kernel. */
  compute(count: TslInput, workgroupSize?: readonly number[]): TslNode;
}

export interface TslUniform<T = unknown> extends TslNode {
  value: T;
}

export interface TslTextureNode extends TslNode {
  value: unknown;
  /** Select a layer of a texture_2d_array (three r187 TextureNode.depth()). */
  depth(index: TslInput): TslTextureNode;
}

export interface TslStorageNode extends TslNode {
  toReadOnly(): TslStorageNode;
  toAtomic(): TslStorageNode;
}

export interface TslStorageAttribute {
  readonly array: Float32Array | Uint32Array;
  readonly itemSize: number;
  readonly count: number;
  needsUpdate: boolean;
}

/** Narrow view of WebGPURenderer's compute/readback surface (not in @types/three). */
export interface ComputeCapableRenderer {
  compute(nodes: TslNode | readonly TslNode[]): void;
  computeAsync(nodes: TslNode | readonly TslNode[]): Promise<void>;
  getArrayBufferAsync(attribute: TslStorageAttribute): Promise<ArrayBuffer>;
}

const tsl = rawTsl as unknown as {
  Fn: (builder: () => TslNode) => () => TslNode;
  abs: (x: TslInput) => TslNode;
  acos: (x: TslInput) => TslNode;
  atan: (y: TslInput, x: TslInput) => TslNode;
  clamp: (x: TslInput, lo: TslInput, hi: TslInput) => TslNode;
  color: (value: unknown) => TslNode;
  cos: (x: TslInput) => TslNode;
  dot: (a: TslInput, b: TslInput) => TslNode;
  exp: (x: TslInput) => TslNode;
  exp2: (x: TslInput) => TslNode;
  log2: (x: TslInput) => TslNode;
  float: (x: TslInput) => TslNode;
  floor: (x: TslInput) => TslNode;
  fract: (x: TslInput) => TslNode;
  max: (a: TslInput, b: TslInput) => TslNode;
  min: (a: TslInput, b: TslInput) => TslNode;
  mix: (a: TslInput, b: TslInput, t: TslInput) => TslNode;
  mod: (a: TslInput, b: TslInput) => TslNode;
  sign: (x: TslInput) => TslNode;
  int: (x: TslInput) => TslNode;
  uint: (x: TslInput) => TslNode;
  select: (cond: TslInput, a: TslInput, b: TslInput) => TslNode;
  cross: (a: TslInput, b: TslInput) => TslNode;
  length: (v: TslInput) => TslNode;
  lengthSq: (v: TslInput) => TslNode;
  modelViewProjection: TslNode;
  mrt: (outputs: Record<string, TslNode>) => unknown;
  normalMap: (node: TslNode) => TslNode;
  normalView: TslNode;
  normalWorld: TslNode;
  normalize: (v: TslInput) => TslNode;
  positionView: TslNode;
  positionWorld: TslNode;
  pow: (base: TslInput, exponent: TslInput) => TslNode;
  reflect: (incident: TslInput, normal: TslInput) => TslNode;
  screenUV: TslNode;
  sin: (x: TslInput) => TslNode;
  sqrt: (x: TslInput) => TslNode;
  step: (edge: TslInput, x: TslInput) => TslNode;
  texture: (tex: unknown, coords?: TslInput) => TslTextureNode;
  textureLoad: (tex: unknown, coords: TslInput) => TslTextureNode;
  textureLevel: (tex: unknown, coords: TslInput, level: TslInput) => TslTextureNode;
  uniform: <T>(initial: T) => TslUniform<T>;
  uv: () => TslNode;
  vec2: (...args: TslInput[]) => TslNode;
  vec3: (...args: TslInput[]) => TslNode;
  vec4: (...args: TslInput[]) => TslNode;
  // Compute / storage (M1 light database + clustered culling).
  storage: (value: TslStorageAttribute, type: string | null, count: number) => TslStorageNode;
  instancedArray: (count: number, type: string) => TslStorageNode;
  StorageBufferAttribute: new (
    countOrArray: number | Float32Array | Uint32Array,
    itemSize: number,
    typeClass?: Float32ArrayConstructor | Uint32ArrayConstructor,
  ) => TslStorageAttribute;
  atomicAdd: (node: TslNode, value: TslInput) => TslNode;
  atomicStore: (node: TslNode, value: TslInput) => TslNode;
  atomicLoad: (node: TslNode) => TslNode;
  instanceIndex: TslNode;
  workgroupId: TslNode;
  Loop: {
    (params: LoopParams | number, body: (vars: LoopVars) => void): void;
    (p1: LoopParams | number, p2: LoopParams | number, body: (vars: LoopVars) => void): void;
  };
  If: (cond: TslInput, body: () => void) => TslConditional;
  Break: () => void;
  Continue: () => void;
};

export interface TslConditional {
  Else(body: () => void): TslConditional;
  ElseIf(cond: TslInput, body: () => void): TslConditional;
}

export interface LoopParams {
  readonly start?: TslInput;
  readonly end: TslInput;
  readonly type?: 'int' | 'uint' | 'float';
  readonly condition?: '<' | '<=' | '>' | '>=';
  readonly name?: string;
  readonly update?: string;
}

/** Named loop variables used by this project (keeps strict TS index checks happy). */
export interface LoopVars {
  readonly i: TslNode;
  readonly j: TslNode;
  readonly k: TslNode;
  readonly li: TslNode;
  /** §1.7 P11a air-light-list loop. */
  readonly ail: TslNode;
  readonly sx: TslNode;
  readonly sy: TslNode;
  readonly s: TslNode;
  readonly bin: TslNode;
}

export const Fn = tsl.Fn;
export const abs = tsl.abs;
export const acos = tsl.acos;
export const atan = tsl.atan;
export const clamp = tsl.clamp;
export const color = tsl.color;
export const cos = tsl.cos;
export const dot = tsl.dot;
export const exp = tsl.exp;
export const exp2 = tsl.exp2;
export const log2 = tsl.log2;
export const float = tsl.float;
export const int = tsl.int;
export const uint = tsl.uint;
export const mod = tsl.mod;
export const sign = tsl.sign;
export const select = tsl.select;
export const cross = tsl.cross;
export const length = tsl.length;
export const lengthSq = tsl.lengthSq;
export const floor = tsl.floor;
export const fract = tsl.fract;
export const max = tsl.max;
export const min = tsl.min;
export const mix = tsl.mix;
export const modelViewProjection = tsl.modelViewProjection;
export const mrt = tsl.mrt;
export const normalMap = tsl.normalMap;
export const normalView = tsl.normalView;
export const normalWorld = tsl.normalWorld;
export const normalize = tsl.normalize;
export const positionView = tsl.positionView;
export const positionWorld = tsl.positionWorld;
export const pow = tsl.pow;
export const reflect = tsl.reflect;
export const screenUV = tsl.screenUV;
export const sin = tsl.sin;
export const sqrt = tsl.sqrt;
export const step = tsl.step;
export const texture = tsl.texture;
export const textureLoad = tsl.textureLoad;
export const textureLevel = tsl.textureLevel;
export const uniform = tsl.uniform;
export const uv = tsl.uv;
export const vec2 = tsl.vec2;
export const vec3 = tsl.vec3;
export const vec4 = tsl.vec4;

// Compute / storage surface (three r187 public API, verified by probe/light-spike.mjs).
export const storage = tsl.storage;
export const instancedArray = tsl.instancedArray;
export const StorageBufferAttribute = tsl.StorageBufferAttribute;
export const atomicAdd = tsl.atomicAdd;
export const atomicStore = tsl.atomicStore;
export const atomicLoad = tsl.atomicLoad;
export const instanceIndex = tsl.instanceIndex;
export const workgroupId = tsl.workgroupId;
export const Loop = tsl.Loop;
export const If = tsl.If;
export const Break = tsl.Break;
export const Continue = tsl.Continue;

/** Cast a WebGPURenderer to the compute/readback surface @types/three omits. */
export function asComputeRenderer(renderer: unknown): ComputeCapableRenderer {
  return renderer as unknown as ComputeCapableRenderer;
}

export function encodeNormal(node: TslNode): TslNode {
  return node.mul(0.5).add(0.5);
}

export function decodeNormal(node: TslNode): TslNode {
  return node.mul(2).sub(1);
}

/** ACES approximation + linear->sRGB. Exactly one output transform exists. */
export function acesGamma(c: TslNode): TslNode {
  const x = max(c, vec3(0));
  const aces = clamp(
    x.mul(float(2).mul(x).add(0.03))
      .div(x.mul(float(2).mul(x).add(0.59)).add(0.14)),
    vec3(0),
    vec3(1),
  );
  return pow(aces, vec3(1 / 2.2));
}

export interface MatrixRowUniforms {
  readonly row0: TslUniform<Vector4>;
  readonly row1: TslUniform<Vector4>;
  readonly row2: TslUniform<Vector4>;
  readonly row3: TslUniform<Vector4>;
}

export function dotMatrixRows(rows: MatrixRowUniforms, position: TslNode): TslNode {
  return vec4(
    dot(rows.row0, position),
    dot(rows.row1, position),
    dot(rows.row2, position),
    dot(rows.row3, position),
  );
}

/**
 * Build a fullscreen material once; its texture nodes stay stable or rebind via `.value`.
 * Uses `fragmentNode` + `NoBlending` so signed negatives (VelocityBuffer) and
 * semantic alpha channels (FogPrefix.a, IndirectSpecularRadiance.a) are written
 * verbatim without three r187 `colorNode` `.max(0)` / `a=1` overwrites.
 */
export function makeFullscreenMaterial(build: () => TslNode): MeshBasicNodeMaterial {
  const material = new MeshBasicNodeMaterial();
  material.depthTest = false;
  material.depthWrite = false;
  material.blending = NoBlending;
  (material as unknown as { fragmentNode: TslNode }).fragmentNode = build();
  return material;
}

/** Typed helper for assigning NodeMaterial node slots without `any` in feature files. */
export interface NodeMaterialSlots {
  colorNode?: TslNode;
  opacityNode?: TslNode;
  fragmentNode?: TslNode;
  /** Explicit fragment depth output (used by the shadow-atlas tile clear quad). */
  depthNode?: TslNode;
  mrtNode?: unknown;
}

export function assignMaterialNodes(material: MeshBasicNodeMaterial, slots: NodeMaterialSlots): void {
  const target = material as unknown as Record<string, unknown>;
  if (slots.colorNode !== undefined) target['colorNode'] = slots.colorNode;
  if (slots.opacityNode !== undefined) target['opacityNode'] = slots.opacityNode;
  if (slots.fragmentNode !== undefined) target['fragmentNode'] = slots.fragmentNode;
  if (slots.depthNode !== undefined) target['depthNode'] = slots.depthNode;
  if (slots.mrtNode !== undefined) target['mrtNode'] = slots.mrtNode;
}
