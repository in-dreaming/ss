import { Vector2, Vector4, type WebGPURenderer } from 'three/webgpu';
import {
  Fn,
  If,
  Loop,
  StorageBufferAttribute,
  abs,
  asComputeRenderer,
  atomicMax,
  atomicMin,
  atomicStore,
  ceil,
  clamp,
  disposeStorageAttributes,
  dot,
  exp2,
  float,
  floor,
  instanceIndex,
  int,
  log2,
  max,
  min,
  mix,
  mod,
  normalize,
  select,
  sqrt,
  step,
  storage,
  textureLevel,
  uint,
  uniform,
  vec2,
  vec3,
  type TslNode,
  type TslStorageAttribute,
  type TslStorageNode,
  type TslUniform,
} from '../../platform/three/tsl.js';
import type { RenderSession } from '../session/RenderSession.js';
import { LIGHT_STRIDE, MAX_LIGHTS, type LightDatabase } from './lightTypes.js';

export const CLUSTER_TILE_PX = 32;
export const CLUSTER_SLICES = 16;
/** Sized to the full 256-light budget: never silently drop a contributing light. */
export const MAX_LIGHTS_PER_CLUSTER = 256;
export const CLUSTER_NEAR = 0.05;
/** Default cluster far; `run()` widens it to the live camera far for heavy scenes. */
export const CLUSTER_FAR = 120;

export interface ClusterUniforms {
  /** ALLOCATED grid, never mutated by resize. Tiles stretch to cover the canvas. */
  readonly tiles: TslUniform<Vector2>;
  readonly resolution: TslUniform<Vector2>;
  /** Exact pixel count covered by one tile on each axis (ceil(canvas/tiles)). */
  readonly tileSteps: TslUniform<Vector2>;
  readonly tanHalfFov: TslUniform<number>;
  readonly aspect: TslUniform<number>;
  readonly near: TslUniform<number>;
  readonly far: TslUniform<number>;
  readonly count: TslUniform<number>;
  readonly enabled: TslUniform<number>;
}

function makeUintAttribute(words: number): TslStorageAttribute {
  return new StorageBufferAttribute(words, 1, Uint32Array) as TslStorageAttribute;
}

/** 16.16 fixed-point view-Z quantisation for lock-free parallel tile min/max reduction (~0.015 mm, up to 65535 m). */
const TILE_DEPTH_QUANT_SCALE = 65536;
const TILE_DEPTH_SENTINEL = 0xffffffff;
const TILE_DEPTH_VALID_CAP = 0x7fffff00;
const TILE_REDUCE_STRIDE = 8;
const TILE_REDUCE_LANES = TILE_REDUCE_STRIDE * TILE_REDUCE_STRIDE;

/**
 * The allocated cluster grid is FIXED; a tile simply covers
 * `ceil(canvasDimension / gridDimension)` pixels. This is the whole resize
 * contract: reversible on shrink->restore, and unbounded on growth (no
 * clamping of the right/bottom half of the screen onto the last tile).
 * Kept pure so it can be unit-tested without a WebGPU session.
 */
export function clusterTileSteps(
  width: number, height: number, tilesX: number, tilesY: number,
): [number, number] {
  return [
    Math.max(1, Math.ceil(width / Math.max(1, tilesX))),
    Math.max(1, Math.ceil(height / Math.max(1, tilesY))),
  ];
}

/**
 * GPU clustered-light index tables (todo §1.2 / scheme §6.4).
 *
 * One compute invocation per (32x32 screen tile x 16 logarithmic depth slices)
 * writes two tables:
 *  - opaque table: clipped by the tile's opaque min/max view depth, used by
 *    deferred P05a/P05b and forward F02 surface shading;
 *  - air table: NOT clipped by opaque depth, reserved for volumetric fog and
 *    the AVBOIT forward-air lookup. A light that only illuminates air in front
 *    of the visible surface must survive here.
 */
export class LightClusterResources {
  readonly uniforms: ClusterUniforms;
  readonly countsRead: TslStorageNode;
  readonly indicesRead: TslStorageNode;
  readonly airCountsRead: TslStorageNode;
  readonly airIndicesRead: TslStorageNode;
  readonly countsAttribute: TslStorageAttribute;
  readonly indicesAttribute: TslStorageAttribute;
  readonly airCountsAttribute: TslStorageAttribute;
  readonly airIndicesAttribute: TslStorageAttribute;
  /** Exact per-tile opaque min/max view depth, produced by the reduction pass. */
  readonly tileDepthAttribute: TslStorageAttribute;

  private readonly session: RenderSession;
  private readonly db: LightDatabase;
  private readonly kernel: TslNode;
  private readonly depthClearKernel: TslNode;
  private readonly depthKernel: TslNode;
  private readonly clusterCount: number;
  private readonly tileCount: number;
  private readonly tilesX: number;
  private readonly tilesY: number;

  constructor(session: RenderSession, db: LightDatabase) {
    this.session = session;
    this.db = db;
    const w = session.platform.width;
    const h = session.platform.height;
    const tilesX = Math.ceil(w / CLUSTER_TILE_PX);
    const tilesY = Math.ceil(h / CLUSTER_TILE_PX);
    this.tilesX = tilesX;
    this.tilesY = tilesY;
    this.tileCount = tilesX * tilesY;
    this.clusterCount = this.tileCount * CLUSTER_SLICES;

    const words = this.clusterCount * MAX_LIGHTS_PER_CLUSTER;
    this.countsAttribute = makeUintAttribute(this.clusterCount);
    this.indicesAttribute = makeUintAttribute(words);
    this.airCountsAttribute = makeUintAttribute(this.clusterCount);
    this.airIndicesAttribute = makeUintAttribute(words);
    this.tileDepthAttribute = makeUintAttribute(this.tileCount * 2);

    const countsWrite = storage(this.countsAttribute, 'uint', this.clusterCount);
    const indicesWrite = storage(this.indicesAttribute, 'uint', words);
    const airCountsWrite = storage(this.airCountsAttribute, 'uint', this.clusterCount);
    const airIndicesWrite = storage(this.airIndicesAttribute, 'uint', words);
    const tileDepthAtomic = storage(this.tileDepthAttribute, 'uint', this.tileCount * 2).toAtomic();
    const tileDepthRead = storage(this.tileDepthAttribute, 'uint', this.tileCount * 2).toReadOnly();
    this.countsRead = storage(this.countsAttribute, 'uint', this.clusterCount).toReadOnly();
    this.indicesRead = storage(this.indicesAttribute, 'uint', words).toReadOnly();
    this.airCountsRead = storage(this.airCountsAttribute, 'uint', this.clusterCount).toReadOnly();
    this.airIndicesRead = storage(this.airIndicesAttribute, 'uint', words).toReadOnly();

    this.uniforms = {
      tiles: uniform(new Vector2(tilesX, tilesY)),
      resolution: uniform(new Vector2(w, h)),
      tileSteps: uniform(new Vector2(...clusterTileSteps(w, h, tilesX, tilesY))),
      tanHalfFov: uniform(Math.tan((60 * Math.PI) / 360)),
      aspect: uniform(w / h),
      near: uniform(CLUSTER_NEAR),
      far: uniform(CLUSTER_FAR),
      count: uniform(this.clusterCount),
      enabled: uniform(1),
    };
    session.registerUniforms({
      clusterTiles: this.uniforms.tiles,
      clusterResolution: this.uniforms.resolution,
      clusterTileSteps: this.uniforms.tileSteps,
      clusterTanHalfFov: this.uniforms.tanHalfFov,
      clusterAspect: this.uniforms.aspect,
      clusterNear: this.uniforms.near,
      clusterFar: this.uniforms.far,
      clusterCountUniform: this.uniforms.count,
      clusterEnabled: this.uniforms.enabled,
      clusterDepthTexel: uniform(new Vector4(w, h, CLUSTER_TILE_PX, CLUSTER_SLICES)),
    });

    this.depthClearKernel = this.buildDepthClearKernel(tileDepthAtomic);
    this.depthKernel = this.buildDepthKernel(tileDepthAtomic);
    this.kernel = this.buildKernel(
      this.clusterCount,
      countsWrite,
      indicesWrite,
      airCountsWrite,
      airIndicesWrite,
      tileDepthRead,
    );
  }

  get count(): number {
    return this.clusterCount;
  }

  /**
   * Cluster id for a fullscreen fragment, matching the compute layout exactly.
   * The allocated grid is FIXED; tiles stretch over the whole canvas via
   * normalised UV division, so a resize (up OR down) can never push fragments
   * outside the grid and clamp them onto the wrong tile.
   */
  clusterIdAt(uvNode: TslNode, viewZ: TslNode): TslNode {
    const u = this.uniforms;
    const tile = floor(uvNode.mul(u.tiles));
    const tileX = clamp(tile.x, float(0), u.tiles.x.sub(1));
    const tileY = clamp(tile.y, float(0), u.tiles.y.sub(1));
    const z = max(viewZ, u.near);
    const norm = log2(z.div(u.near)).div(log2(u.far.div(u.near)));
    const slice = clamp(floor(norm.mul(CLUSTER_SLICES)), float(0), float(CLUSTER_SLICES - 1));
    return tileY.mul(u.tiles.x).add(tileX).mul(CLUSTER_SLICES).add(slice);
  }

  /**
   * Two ordered compute dispatches per frame: (1) exact per-tile opaque depth
   * min/max reduction, (2) tile x slice light-list build reading that exact
   * range. Separate passes give an implicit WebGPU storage-buffer barrier.
   */
  run(): void {
    const u = this.uniforms;
    const cam = this.session.platform.camera;
    u.tanHalfFov.value = this.session.frameUniforms.camTanHalfFov.value;
    u.aspect.value = this.session.frameUniforms.camAspect.value;
    u.near.value = Math.max(CLUSTER_NEAR, cam.near);
    // Heavy scenes declare camera.far up to 1000 m; a fixed 120 m would clamp
    // every distant fragment into the last slice and shared one light list.
    u.far.value = Math.min(4000, Math.max(CLUSTER_FAR, cam.far));
    const renderer = asComputeRenderer(this.session.platform.renderer);
    renderer.compute(this.depthClearKernel);
    renderer.compute(this.depthKernel);
    renderer.compute(this.kernel);
  }

  /** CPU readback of the opaque/air counts, used by the verification harness. */
  async readCounts(): Promise<{ opaque: Uint32Array; air: Uint32Array }> {
    const renderer = asComputeRenderer(this.session.platform.renderer);
    return {
      opaque: new Uint32Array(await renderer.getArrayBufferAsync(this.countsAttribute)),
      air: new Uint32Array(await renderer.getArrayBufferAsync(this.airCountsAttribute)),
    };
  }

  async readIndices(): Promise<Uint32Array> {
    const renderer = asComputeRenderer(this.session.platform.renderer);
    return new Uint32Array(await renderer.getArrayBufferAsync(this.indicesAttribute));
  }

  /**
   * Iterate the lights affecting this fragment. `body` receives the light index
   * into the storage light buffer. With clustered culling off every active light
   * is visited, providing a deterministic A/B reference for the culled path.
   */
  forEachLight(uvNode: TslNode, viewZ: TslNode, body: (lightIndex: TslNode) => void): void {
    const clusterId = uint(this.clusterIdAt(uvNode, viewZ));
    If(this.uniforms.enabled.greaterThan(0.5), () => {
      const n = uint(min(
        float(this.countsRead.element(clusterId)),
        float(MAX_LIGHTS_PER_CLUSTER),
      ));
      Loop({ start: uint(0), end: n, type: 'uint', condition: '<', name: 'k' }, ({ k }) => {
        body(this.indicesRead.element(clusterId.mul(MAX_LIGHTS_PER_CLUSTER).add(k)));
      });
    }).Else(() => {
      Loop({ start: uint(0), end: this.db.lightCount, type: 'uint', condition: '<', name: 'li' }, ({ li }) => {
        body(li);
      });
    });
  }

  /** Public helper exposing the exact cluster id + count + base index for single-loop direct lighting. */
  clusterRangeAt(uvNode: TslNode, viewZ: TslNode): {
    readonly count: TslNode;
    readonly base: TslNode;
  } {
    const clusterId = uint(this.clusterIdAt(uvNode, viewZ));
    const count = uint(min(
      float(this.countsRead.element(clusterId)),
      float(MAX_LIGHTS_PER_CLUSTER),
    ));
    return {
      count,
      base: clusterId.mul(uint(MAX_LIGHTS_PER_CLUSTER)),
    };
  }

  /** Storage-buffer vec4 accessor for a light slot. */
  lightField(lightIndex: TslNode, slot: number): TslNode {
    return this.db.gpuLights.element(uint(lightIndex).mul(LIGHT_STRIDE).add(slot));
  }

  /**
   * Resize is now REVERSIBLE and cannot overflow: the storage buffers and the
   * dispatch size stay at the allocated grid, while each tile simply covers
   * `ceil(canvas/tiles)` pixels. Shrinking then restoring the window returns
   * exactly the original layout (the old `Math.min` made it irreversible), and
   * growing beyond the startup resolution no longer clamps the right/bottom
   * half of the screen onto the last tile.
   */
  resize(width: number, height: number): void {
    this.uniforms.resolution.value.set(width, height);
    this.uniforms.aspect.value = width / height;
    this.uniforms.tileSteps.value.set(
      ...clusterTileSteps(width, height, this.tilesX, this.tilesY),
    );
    this.uniforms.count.value = this.clusterCount;
  }

  /** Reset per-tile quantized depth min/max sentinels prior to parallel reduction. */
  private buildDepthClearKernel(tileDepthAtomic: TslStorageNode): TslNode {
    return Fn(() => {
      const base = uint(instanceIndex).mul(2);
      atomicStore(tileDepthAtomic.element(base), uint(TILE_DEPTH_SENTINEL));
      atomicStore(tileDepthAtomic.element(base.add(1)), uint(0));
      return float(0);
    })().compute(this.tileCount, [64]);
  }

  /**
   * Exact per-tile opaque depth min/max reduction with 64-way (8x8) parallelism.
   *
   * 64 invocations per tile cooperatively scan every pixel centre at an 8x8
   * stride (64x shorter per-thread loop than serial tile scans even at 4K),
   * reduce locally in registers, then publish 16.16 fixed-point min/max via
   * one `atomicMin`/`atomicMax` pair per lane — zero missed thin geometry.
   */
  private buildDepthKernel(tileDepthAtomic: TslStorageNode): TslNode {
    const u = this.uniforms;
    const depthTex = this.session.sceneDepth.textures[0]!;
    return Fn(() => {
      const gid = float(instanceIndex);
      const tid = floor(gid.div(TILE_REDUCE_LANES));
      const lane = mod(gid, float(TILE_REDUCE_LANES));
      const lx = int(mod(lane, float(TILE_REDUCE_STRIDE)));
      const ly = int(floor(lane.div(TILE_REDUCE_STRIDE)));
      const tx = mod(tid, u.tiles.x);
      const ty = floor(tid.div(u.tiles.x));

      const stepsX = int(u.tileSteps.x);
      const stepsY = int(u.tileSteps.y);
      const itersX = int(ceil(u.tileSteps.x.div(TILE_REDUCE_STRIDE)));
      const itersY = int(ceil(u.tileSteps.y.div(TILE_REDUCE_STRIDE)));

      const localMinZ = float(1e9).toVar('localMinZ');
      const localMaxZ = float(0).toVar('localMaxZ');
      const lastUV = vec2(1, 1).sub(vec2(0.5, 0.5).div(u.resolution));

      Loop({ start: 0, end: itersY, type: 'int', condition: '<', name: 'sy' }, ({ sy }) => {
        const py = sy.mul(TILE_REDUCE_STRIDE).add(ly);
        If(py.lessThan(stepsY), () => {
          Loop({ start: 0, end: itersX, type: 'int', condition: '<', name: 'sx' }, ({ sx }) => {
            const px = sx.mul(TILE_REDUCE_STRIDE).add(lx);
            If(px.lessThan(stepsX), () => {
              const uv = min(
                vec2(
                  tx.add(float(px).add(0.5).div(u.tileSteps.x)),
                  ty.add(float(py).add(0.5).div(u.tileSteps.y)),
                ).div(u.tiles),
                lastUV,
              );
              const s = textureLevel(depthTex, uv, 0);
              If(s.a.greaterThan(0.5), () => {
                localMinZ.assign(min(localMinZ, s.g));
                localMaxZ.assign(max(localMaxZ, s.g));
              });
            });
          });
        });
      });

      If(localMinZ.lessThan(float(1e8)), () => {
        const base = uint(tid).mul(2);
        const minQ = uint(clamp(localMinZ.mul(TILE_DEPTH_QUANT_SCALE), 0, TILE_DEPTH_VALID_CAP));
        const maxQ = uint(clamp(localMaxZ.mul(TILE_DEPTH_QUANT_SCALE), 0, TILE_DEPTH_VALID_CAP));
        atomicMin(tileDepthAtomic.element(base), minQ);
        atomicMax(tileDepthAtomic.element(base.add(1)), maxQ);
      });
      return float(0);
    })().compute(this.tileCount * TILE_REDUCE_LANES, [TILE_REDUCE_LANES]);
  }

  private buildKernel(
    count: number,
    countsWrite: TslStorageNode,
    indicesWrite: TslStorageNode,
    airCountsWrite: TslStorageNode,
    airIndicesWrite: TslStorageNode,
    tileDepthRead: TslStorageNode,
  ): TslNode {
    const u = this.uniforms;
    const lights = this.db.gpuLights;

    return Fn(() => {
      const cid = float(instanceIndex);
      const slice = uint(mod(cid, float(CLUSTER_SLICES)));
      const tileId = floor(cid.div(CLUSTER_SLICES));
      const tx = mod(tileId, u.tiles.x);
      const ty = floor(tileId.div(u.tiles.x));

      const logRange = log2(u.far.div(u.near));
      const z0 = u.near.mul(exp2(logRange.mul(float(slice).div(CLUSTER_SLICES))));
      const z1 = u.near.mul(exp2(logRange.mul(float(slice).add(1).div(CLUSTER_SLICES))));

      // Conservative tile AABB in view space (WebGPU top-left UV). The grid is
      // fixed, so tile corners are normalised UV fractions of the whole canvas.
      const uv0 = vec2(tx, ty).div(u.tiles);
      const uv1 = vec2(tx.add(1), ty.add(1)).div(u.tiles);
      const corner = (coord: TslNode, z: TslNode): TslNode => {
        const ndc = vec2(coord.x.mul(2).sub(1), float(1).sub(coord.y.mul(2)));
        return vec3(
          ndc.x.mul(u.tanHalfFov).mul(u.aspect).mul(z),
          ndc.y.mul(u.tanHalfFov).mul(z),
          z.mul(-1),
        );
      };
      const c00 = corner(vec2(uv0.x, uv0.y), z0);
      const c10 = corner(vec2(uv1.x, uv0.y), z0);
      const c01 = corner(vec2(uv0.x, uv1.y), z0);
      const c11 = corner(vec2(uv1.x, uv1.y), z0);
      const f00 = corner(vec2(uv0.x, uv0.y), z1);
      const f10 = corner(vec2(uv1.x, uv0.y), z1);
      const f01 = corner(vec2(uv0.x, uv1.y), z1);
      const f11 = corner(vec2(uv1.x, uv1.y), z1);
      const pad = z1.sub(z0).mul(0.5).add(0.05);
      const aabbMin = min(min(min(c00, c10), min(c01, c11)), min(min(f00, f10), min(f01, f11)))
        .sub(vec3(pad));
      const aabbMax = max(max(max(c00, c10), max(c01, c11)), max(max(f00, f10), max(f01, f11)))
        .add(vec3(pad));

      // EXACT opaque depth range for this tile, produced by the 64-way parallel
      // reduction pass. Decoded from 16.16 fixed-point uint32 sentinels.
      const depthBase = uint(tileId).mul(2);
      const minQ = tileDepthRead.element(depthBase);
      const maxQ = tileDepthRead.element(depthBase.add(1));
      const hasGeom = select(minQ.lessThan(uint(TILE_DEPTH_SENTINEL)), float(1), float(0));
      const minZ = float(minQ).div(TILE_DEPTH_QUANT_SCALE);
      const maxZ = float(maxQ).div(TILE_DEPTH_QUANT_SCALE);
      const overlap = mix(
        float(1),
        step(z0.sub(pad), maxZ).mul(step(minZ, z1.add(pad))),
        hasGeom,
      );

      const opaqueCount = uint(0).toVar('opaqueCount');
      const airCount = uint(0).toVar('airCount');
      const base = uint(instanceIndex).mul(MAX_LIGHTS_PER_CLUSTER);

      Loop({ start: uint(0), end: this.db.lightCount, type: 'uint', condition: '<', name: 'li' }, ({ li }) => {
        const b = uint(li).mul(LIGHT_STRIDE);
        const v0 = lights.element(b);
        const v1 = lights.element(b.add(1));
        const v3 = lights.element(b.add(3));
        const v4 = lights.element(b.add(4));
        const v5 = lights.element(b.add(5));
        const v6 = lights.element(b.add(6));
        const centre = v0.xyz;
        const kind = v0.w;
        const range = max(v1.w, float(0.01));
        const axis = normalize(v1.xyz);
        const near = (code: number): TslNode =>
          step(float(code - 0.5), kind).mul(step(kind, float(code + 0.5)));
        const isDirectional = step(kind, float(0.5));
        const isHemisphere = near(7);
        const isGlobal = max(isDirectional, isHemisphere);
        const isSpot = max(near(2), near(8)); // spot + projector cookie frustum
        const isPlane = max(near(3), near(4)); // single-sided rect / disk
        const isTube = near(6);

        // §1.7 GEOMETRY-SPECIALISED CONSERVATIVE BOUNDS.
        // Every bound below only ever ADDS potential tiles; none may remove a
        // tile a light can actually reach. Regression is asserted on GPU by
        // comparing culled vs full-loop direct radiance.
        const cosOuter = clamp(v3.x, float(-1), float(1));
        const c2 = cosOuter.mul(cosOuter);
        // Narrow spot / projector: tight enclosing sphere of the truncated cone
        // with centre at P + a*(R*cos(theta)/2). Max over t in [0,R] of
        // |X-Q|^2 is R^2*max(0.25c^2, 1-0.75c^2) (convex in t -> endpoints).
        const coneCentre = centre.add(axis.mul(range.mul(cosOuter).mul(0.5)));
        const coneRadius = range.mul(sqrt(max(c2.mul(0.25), float(1).sub(c2.mul(0.75)))));
        // Rect / disk: the emitter is a disc of half-extents (v4.w, v5.w), so
        // the influence sphere must be expanded by its diagonal.
        const planeRadius = range.add(sqrt(
          v4.w.mul(v4.w).add(v5.w.mul(v5.w)),
        ));
        // Tube: bounding sphere of the inflated capsule [P0,P1] + range + r.
        const tubeRadius = range.add(v4.w).add(max(v3.z, float(0)));

        const boundCentre = mix(centre, coneCentre, isSpot);
        // Kinds are mutually exclusive, so chained mixes are an exact select.
        let boundRadius = mix(range, planeRadius, isPlane);
        boundRadius = mix(boundRadius, coneRadius, isSpot);
        boundRadius = mix(boundRadius, tubeRadius, isTube);
        const delta = max(aabbMin.sub(boundCentre), max(boundCentre.sub(aabbMax), vec3(0)));
        const distSq = dot(delta, delta);
        const sphereHit = step(distSq, boundRadius.mul(boundRadius));

        // Single-sided area emitters: reject clusters entirely BEHIND the plane.
        // Support point of the tile AABB along the emission axis gives the
        // maximum dot(P - centre, axis) over the whole cluster.
        const support = mix(aabbMin, aabbMax, step(float(0), axis));
        const maxFrontDot = dot(support.sub(centre), axis);
        const twoSided = mod(floor(v6.w.div(2)), 2);
        const frontHit = max(step(float(-0.05), maxFrontDot), twoSided);
        const planeHit = mix(float(1), frontHit, isPlane);

        // Tube end slabs: reject tiles wholly beyond either cap.
        const aabbCentre = aabbMin.add(aabbMax).mul(0.5);
        const aabbExtent = aabbMax.sub(aabbMin).mul(0.5);
        const proj = dot(aabbCentre.sub(centre), axis);
        const projRadius = dot(abs(aabbExtent), abs(axis));
        const tubeSlab = step(proj.sub(projRadius), tubeRadius)
          .mul(step(tubeRadius.negate(), proj.add(projRadius)));
        const tubeHit = mix(float(1), tubeSlab, isTube);

        const hit = max(sphereHit.mul(planeHit).mul(tubeHit), isGlobal);

        If(hit.greaterThan(0.5), () => {
          If(airCount.lessThan(uint(MAX_LIGHTS_PER_CLUSTER)), () => {
            airIndicesWrite.element(base.add(airCount)).assign(uint(li));
            airCount.addAssign(uint(1));
          });
          If(overlap.greaterThan(0.5), () => {
            If(opaqueCount.lessThan(uint(MAX_LIGHTS_PER_CLUSTER)), () => {
              indicesWrite.element(base.add(opaqueCount)).assign(uint(li));
              opaqueCount.addAssign(uint(1));
            });
          });
        });
      });

      countsWrite.element(uint(instanceIndex)).assign(opaqueCount);
      airCountsWrite.element(uint(instanceIndex)).assign(airCount);
      return float(0);
    })().compute(count, [64]);
  }

  dispose(renderer?: WebGPURenderer): void {
    disposeStorageAttributes(renderer, [
      this.countsAttribute,
      this.indicesAttribute,
      this.airCountsAttribute,
      this.airIndicesAttribute,
      this.tileDepthAttribute,
    ]);
  }
}
