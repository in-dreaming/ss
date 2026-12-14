/**
 * Narrow, strictly-typed facade over `three/tsl` and `MeshBasicNodeMaterial`.
 *
 * Isolating `@types/three`'s combinatorial `Node<T>` generics behind this single
 * 95-line boundary allows 100% of platform, scene, feature, pipeline and
 * runtime modules to compile under strict TypeScript with ZERO `@ts-nocheck`.
 */
import {
  StorageTexture as RawStorageTexture,
  DataTexture,
  IndirectStorageBufferAttribute as RawIndirectStorageBufferAttribute,
  LinearFilter,
  MeshBasicNodeMaterial,
  NoBlending,
  RGBAFormat,
  UnsignedByteType,
  Vector4,
  type WebGPURenderer,
} from 'three/webgpu';
export { DataTexture, LinearFilter, RGBAFormat, UnsignedByteType };
export const StorageTexture = RawStorageTexture;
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
  /** Access a named member of a TSL StructNode. */
  get(member: string): TslNode;
  /** Compile a Fn() result into a fixed-count compute kernel. */
  compute(count: TslInput, workgroupSize?: readonly number[]): TslNode;
  /** Compile a Fn() result into a dynamically dispatched compute kernel (`renderer.compute(node, [wx, wy, wz])`). */
  computeKernel(workgroupSize?: readonly number[]): TslNode;
}

export interface TslUniform<T = unknown> extends TslNode {
  value: T;
  onObjectUpdate(
    callback: (frame: { readonly object: unknown; readonly camera?: unknown }, self: TslUniform<T>) => void,
  ): TslUniform<T>;
}

/** Narrow view of three's NodeBuilder passed to `Fn((builder) => ...)`. */
export interface TslNodeBuilder {
  readonly object?: unknown;
  readonly geometry?: unknown;
  readonly material?: unknown;
}

export interface TslFnCallable {
  (...args: TslInput[]): TslNode;
  once(subBuilds?: readonly string[]): () => TslNode;
}

export interface TslTextureNode extends TslNode {
  value: unknown;
  /** Select a layer of a texture_2d_array (three r187 TextureNode.depth()). */
  depth(index: TslInput): TslTextureNode;
}

export interface TslStorageTextureNode extends TslTextureNode {
  toReadOnly(): TslStorageTextureNode;
  toWriteOnly(): TslStorageTextureNode;
  store(coords: TslInput, value: TslInput): TslNode;
}

export interface TslStorageTexture3DNode extends TslTextureNode {
  toReadOnly(): TslStorageTexture3DNode;
  toWriteOnly(): TslStorageTexture3DNode;
  store(coords: TslInput, value: TslInput): TslNode;
}

export interface TslWorkgroupArrayNode extends TslNode {
  element(index: TslInput): TslNode;
  setName(name: string): TslWorkgroupArrayNode;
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
  compute(
    nodes: TslNode | readonly TslNode[],
    dispatchSize?: number | readonly number[] | TslStorageAttribute,
  ): void;
  computeAsync(
    nodes: TslNode | readonly TslNode[],
    dispatchSize?: number | readonly number[] | TslStorageAttribute,
  ): Promise<void>;
  getArrayBufferAsync(attribute: TslStorageAttribute): Promise<ArrayBuffer>;
}

const tsl = rawTsl as unknown as {
  Fn: {
    (builder: (b: TslNodeBuilder) => TslNode | void): TslFnCallable;
    (builder: (inputs: readonly TslNode[], b: TslNodeBuilder) => TslNode | void): TslFnCallable;
  };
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
  /** §2.1 WGSL integer bit ops (three r187 `OperatorNode` proxies). */
  bitAnd: (a: TslInput, b: TslInput) => TslNode;
  bitOr: (a: TslInput, b: TslInput) => TslNode;
  bitXor: (a: TslInput, b: TslInput) => TslNode;
  bitNot: (a: TslInput) => TslNode;
  shiftLeft: (a: TslInput, b: TslInput) => TslNode;
  shiftRight: (a: TslInput, b: TslInput) => TslNode;
  select: (cond: TslInput, a: TslInput, b: TslInput) => TslNode;
  cross: (a: TslInput, b: TslInput) => TslNode;
  length: (v: TslInput) => TslNode;
  lengthSq: (v: TslInput) => TslNode;
  log: (x: TslInput) => TslNode;
  ceil: (x: TslInput) => TslNode;
  cameraViewMatrix: TslNode;
  cameraProjectionMatrix: TslNode;
  varying: (node: TslNode, name?: string) => TslNode;
  Discard: (cond?: TslInput) => TslNode;
  modelViewProjection: TslNode;
  mrt: (outputs: Record<string, TslNode>) => unknown;
  struct: (membersLayout: Record<string, string>, name?: string) => (...params: TslInput[]) => TslNode;
  normalMap: (node: TslNode, scale?: TslNode) => TslNode;
  normalView: TslNode;
  instanceColor: TslNode;
  normalWorld: TslNode;
  normalGeometry: TslNode;
  tangentView: TslNode;
  bitangentView: TslNode;
  dFdx: (v: TslInput) => TslNode;
  dFdy: (v: TslInput) => TslNode;
  normalize: (v: TslInput) => TslNode;
  positionGeometry: TslNode;
  positionLocal: TslNode;
  positionView: TslNode;
  positionWorld: TslNode;
  modelWorldMatrix: TslNode;
  batchIndirectIndex: TslNode;
  attribute: (name: string, nodeType?: string) => TslNode;
  reference: (name: string, nodeType?: string, object?: unknown) => TslNode;
  mat4: (...args: TslInput[]) => TslNode;
  pow: (base: TslInput, exponent: TslInput) => TslNode;
  reflect: (incident: TslInput, normal: TslInput) => TslNode;
  screenCoordinate: TslNode;
  screenUV: TslNode;
  viewportCoordinate: TslNode;
  sin: (x: TslInput) => TslNode;
  sqrt: (x: TslInput) => TslNode;
  step: (edge: TslInput, x: TslInput) => TslNode;
  texture: (tex: unknown, coords?: TslInput) => TslTextureNode;
  textureLoad: (tex: unknown, coords: TslInput) => TslTextureNode;
  textureLevel: (tex: unknown, coords: TslInput, level: TslInput) => TslTextureNode;
  texture3D: (tex: unknown, coords?: TslInput) => TslTextureNode;
  texture3DLoad: (tex: unknown, coords: TslInput) => TslTextureNode;
  texture3DLevel: (tex: unknown, coords: TslInput, level: TslInput) => TslTextureNode;
  storageTexture: (tex: unknown, coords?: TslInput, storeVal?: TslInput) => TslStorageTextureNode;
  storageTexture3D: (tex: unknown, coords?: TslInput, storeVal?: TslInput) => TslStorageTexture3DNode;
  passTexture: (pass: unknown, tex: unknown) => TslTextureNode;
  convertToTexture: (node: TslNode) => TslTextureNode;
  uniform: <T>(initial: T) => TslUniform<T>;
  uv: () => TslNode;
  vec2: (...args: TslInput[]) => TslNode;
  vec3: (...args: TslInput[]) => TslNode;
  vec4: (...args: TslInput[]) => TslNode;
  ivec2: (...args: TslInput[]) => TslNode;
  uvec2: (...args: TslInput[]) => TslNode;
  ivec3: (...args: TslInput[]) => TslNode;
  uvec3: (...args: TslInput[]) => TslNode;
  uvec4: (...args: TslInput[]) => TslNode;
  packHalf2x16: (v: TslInput) => TslNode;
  unpackHalf2x16: (u: TslInput) => TslNode;
  // Compute / storage (M1 light database + clustered culling + §3 AVBOIT + §11 BendSSS / ReSTIR).
  storage: (value: TslStorageAttribute, type: string | null, count: number) => TslStorageNode;
  workgroupArray: (type: string, count: number) => TslWorkgroupArrayNode;
  instancedArray: (count: number, type: string) => TslStorageNode;
  StorageBufferAttribute: new (
    countOrArray: number | Float32Array | Uint32Array,
    itemSize: number,
    typeClass?: Float32ArrayConstructor | Uint32ArrayConstructor,
  ) => TslStorageAttribute;
  atomicAdd: (node: TslNode, value: TslInput) => TslNode;
  atomicMin: (node: TslNode, value: TslInput) => TslNode;
  atomicMax: (node: TslNode, value: TslInput) => TslNode;
  atomicOr: (node: TslNode, value: TslInput) => TslNode;
  atomicAnd: (node: TslNode, value: TslInput) => TslNode;
  atomicStore: (node: TslNode, value: TslInput) => TslNode;
  atomicLoad: (node: TslNode) => TslNode;
  workgroupBarrier: () => TslNode;
  storageBarrier: () => TslNode;
  instanceIndex: TslNode;
  vertexIndex: TslNode;
  workgroupId: TslNode;
  localId: TslNode;
  globalId: TslNode;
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
  /** §3 AVBOIT bounds / virtual-slice / word loops. */
  readonly bi: TslNode;
  readonly vs: TslNode;
  readonly wi: TslNode;
  readonly bit: TslNode;
  /** §4 Froxel 3D volume / local fog volume / slice integration loops. */
  readonly vi: TslNode;
  readonly fz: TslNode;
  /** §11 BendSSS scanline + SS-ReSTIR neighbor/HiZ loops. */
  readonly si: TslNode;
  readonly nb: TslNode;
  readonly rk: TslNode;
  /** §14 Blocker Hi-Z, ReSTIR DI & Clustered Decals loops. */
  readonly ox: TslNode;
  readonly oy: TslNode;
  readonly ci: TslNode;
  readonly di: TslNode;
  readonly ciA: TslNode;
  readonly ciB: TslNode;
  readonly ni: TslNode;
  readonly mi: TslNode;
  readonly ti: TslNode;
  readonly px: TslNode;
  readonly py: TslNode;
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
export const bitAnd = tsl.bitAnd;
export const bitOr = tsl.bitOr;
export const bitXor = tsl.bitXor;
export const bitNot = tsl.bitNot;
export const shiftLeft = tsl.shiftLeft;
export const shiftRight = tsl.shiftRight;
export const mod = tsl.mod;
export const sign = tsl.sign;
export const select = tsl.select;
export const cross = tsl.cross;
export const length = tsl.length;
export const lengthSq = tsl.lengthSq;
export const log = tsl.log;
export const ceil = tsl.ceil;
export const cameraViewMatrix = tsl.cameraViewMatrix;
export const cameraProjectionMatrix = tsl.cameraProjectionMatrix;
export const varying = tsl.varying;
export const Discard = tsl.Discard;
export const floor = tsl.floor;
export const fract = tsl.fract;
export const max = tsl.max;
export const min = tsl.min;
export const mix = tsl.mix;
export const modelViewProjection = tsl.modelViewProjection;
export const mrt = tsl.mrt;
export const struct = tsl.struct;
export const normalMap = tsl.normalMap;
export const normalView = tsl.normalView;
export const normalWorld = tsl.normalWorld;
export const normalGeometry = tsl.normalGeometry;
export const tangentView = tsl.tangentView;
export const bitangentView = tsl.bitangentView;
export const dFdx = tsl.dFdx;
export const dFdy = tsl.dFdy;
export const normalize = tsl.normalize;
export const positionGeometry = tsl.positionGeometry;
export const positionLocal = tsl.positionLocal;
export const positionView = tsl.positionView;
export const positionWorld = tsl.positionWorld;
export const modelWorldMatrix = tsl.modelWorldMatrix;
export const batchIndirectIndex = tsl.batchIndirectIndex;
export const attribute = tsl.attribute;
export const instanceColor = tsl.instanceColor;
export const reference = tsl.reference;
export const mat4 = tsl.mat4;
export const pow = tsl.pow;
export const reflect = tsl.reflect;
export const screenCoordinate = tsl.screenCoordinate;
export const screenUV = tsl.screenUV;
export const viewportCoordinate = tsl.viewportCoordinate;
export const sin = tsl.sin;
export const sqrt = tsl.sqrt;
export const step = tsl.step;
export const texture = tsl.texture;
export const textureLoad = tsl.textureLoad;
export const textureLevel = tsl.textureLevel;
export const texture3D = tsl.texture3D;
export const texture3DLoad = tsl.texture3DLoad;
export const texture3DLevel = tsl.texture3DLevel;
export const storageTexture = tsl.storageTexture;
export const storageTexture3D = tsl.storageTexture3D;
export const passTexture = tsl.passTexture;
export const convertToTexture = tsl.convertToTexture;
export const uniform = tsl.uniform;
export const uv = tsl.uv;
export const vec2 = tsl.vec2;
export const vec3 = tsl.vec3;
export const vec4 = tsl.vec4;
export const ivec2 = tsl.ivec2;
export const uvec2 = tsl.uvec2;
export const ivec3 = tsl.ivec3;
export const uvec3 = tsl.uvec3;
export const uvec4 = tsl.uvec4;
export const packHalf2x16 = tsl.packHalf2x16;
export const unpackHalf2x16 = tsl.unpackHalf2x16;

// Compute / storage surface (three r187 public API, verified by probe/light-spike.mjs).
export const storage = tsl.storage;
export const workgroupArray = tsl.workgroupArray;
export const instancedArray = tsl.instancedArray;
export const StorageBufferAttribute = tsl.StorageBufferAttribute;
export const IndirectStorageBufferAttribute = RawIndirectStorageBufferAttribute as unknown as new (
  countOrArray: number | Float32Array | Uint32Array,
  itemSize: number,
  typeClass?: Float32ArrayConstructor | Uint32ArrayConstructor,
) => TslStorageAttribute;
export const atomicAdd = tsl.atomicAdd;
export const atomicMin = tsl.atomicMin;
export const atomicMax = tsl.atomicMax;
export const atomicOr = tsl.atomicOr;
export const atomicAnd = tsl.atomicAnd;
export const atomicStore = tsl.atomicStore;
export const atomicLoad = tsl.atomicLoad;

/**
 * Native WGSL `atomicCompareExchangeWeak(&ptr, compare, value).old_value`
 * lock-free CAS node (returns the prior `u32` value atomically).
 */
const RawAtomicFunctionNode = (rawTsl as unknown as {
  AtomicFunctionNode: new (
    method: string,
    pointerNode: unknown,
    valueNode: unknown,
  ) => {
    pointerNode: unknown;
    valueNode: unknown;
    getNodeType(builder: unknown): string;
    getInputType(builder: unknown): string;
    generate(builder: unknown): string;
  };
}).AtomicFunctionNode;

class AtomicCompareExchangeNode extends RawAtomicFunctionNode {
  readonly compareNode: unknown;

  constructor(pointerNode: unknown, compareNode: unknown, valueNode: unknown) {
    super('atomicCompareExchangeWeak', pointerNode, valueNode);
    this.compareNode = compareNode;
  }

  override generate(builder: {
    getNodeType?: unknown;
    getVarFromNode: (node: unknown, name: null, type: string, a: undefined, b: boolean, c: boolean) => unknown;
    getPropertyName: (v: unknown) => string;
    generateLetStatement: (type: string, name: string) => string;
    addLineFlowCode: (code: string, node: unknown) => void;
  }): string {
    const type = this.getNodeType(builder);
    const inputType = this.getInputType(builder);
    const ptr = `&${(this.pointerNode as { build: (b: unknown, t: string) => string }).build(builder, inputType)}`;
    const cmp = (this.compareNode as { build: (b: unknown, t: string) => string }).build(builder, inputType);
    const val = (this.valueNode as { build: (b: unknown, t: string) => string }).build(builder, inputType);
    const snippet = `atomicCompareExchangeWeak( ${ptr}, ${cmp}, ${val} ).old_value`;
    const nodeVar = builder.getVarFromNode(this, null, type, undefined, true, true);
    const propertyName = builder.getPropertyName(nodeVar);
    builder.addLineFlowCode(`${builder.generateLetStatement(type, propertyName)} = ${snippet}`, this);
    return propertyName;
  }
}

const atomicCasProxy = (rawTsl.nodeProxy as unknown as (
  ctor: typeof AtomicCompareExchangeNode,
) => (ptr: TslNode, cmp: TslInput, val: TslInput) => TslNode & { toStack(): TslNode })(
  AtomicCompareExchangeNode,
);

export function atomicCompareExchange(
  pointerNode: TslNode,
  compareNode: TslInput,
  valueNode: TslInput,
): TslNode {
  return atomicCasProxy(pointerNode, compareNode, valueNode).toStack();
}
export const workgroupBarrier = tsl.workgroupBarrier;
export const storageBarrier = tsl.storageBarrier;
export const instanceIndex = tsl.instanceIndex;
export const vertexIndex = tsl.vertexIndex;
export const workgroupId = tsl.workgroupId;
export const localId = tsl.localId;
export const globalId = tsl.globalId;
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
  positionNode?: TslNode;
  vertexNode?: TslNode;
  /** Explicit fragment depth output (used by the shadow-atlas tile clear quad & AVBOIT Early-Out). */
  depthNode?: TslNode;
  mrtNode?: unknown;
}

export function assignMaterialNodes(material: MeshBasicNodeMaterial, slots: NodeMaterialSlots): void {
  const target = material as unknown as Record<string, unknown>;
  if (slots.colorNode !== undefined) target['colorNode'] = slots.colorNode;
  if (slots.opacityNode !== undefined) target['opacityNode'] = slots.opacityNode;
  if (slots.fragmentNode !== undefined) target['fragmentNode'] = slots.fragmentNode;
  if (slots.positionNode !== undefined) target['positionNode'] = slots.positionNode;
  if (slots.vertexNode !== undefined) target['vertexNode'] = slots.vertexNode;
  if (slots.depthNode !== undefined) target['depthNode'] = slots.depthNode;
  if (slots.mrtNode !== undefined) target['mrtNode'] = slots.mrtNode;
}

/**
 * Best-effort GPU buffer release for `StorageBufferAttribute`s on tear-down.
 * Three.js WebGPU backend tracks storage buffers in a weak/backend cache keyed
 * by attribute object; calling `backend.delete(attr)` (when present) and
 * clearing `needsUpdate` avoids leaking GPUBuffers across runtime recreations.
 */
export function disposeStorageAttributes(
  renderer: WebGPURenderer | undefined,
  attrs: readonly (TslStorageAttribute | null | undefined)[],
): void {
  const backend = renderer?.backend as unknown as {
    delete?: (obj: unknown) => void;
    destroyAttribute?: (obj: unknown) => void;
  } | undefined;
  for (const attr of attrs) {
    if (!attr) continue;
    attr.needsUpdate = false;
    try {
      const disposable = attr as unknown as { dispose?: () => void };
      if (typeof disposable.dispose === 'function') {
        disposable.dispose();
      }
      if (typeof backend?.destroyAttribute === 'function') {
        backend.destroyAttribute(attr);
      } else if (typeof backend?.delete === 'function') {
        backend.delete(attr);
      }
    } catch {
      /* backend may already be disposed or attribute never uploaded */
    }
  }
}
