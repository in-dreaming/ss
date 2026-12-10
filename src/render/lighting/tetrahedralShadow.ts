/**
 * §14.3 — Liao (2010 · GPU Pro) Tetrahedral Shadow Mapping (TSM) for
 * Omnidirectional Point Lights: 4 Linear Perspective Faces Covering 4π sr.
 *
 * Eliminates the 6-face CubeMap shadow bottleneck (-33% shadow render passes
 * and 0 non-linear Dual-Paraboloid triangle-bending leaks):
 *  - Four regular-tetrahedron unit face normals `n_0..3` (`dot(n_i, n_j) = -1/3`);
 *  - Exact off-center asymmetric perspective projection per face:
 *      FOV_X = 2 * atan(sqrt(6)) ≈ 135.58°
 *      top   = atan(2*sqrt(2))   ≈ 70.53°, bottom = atan(sqrt(2)) ≈ 54.74°
 *      FOV_Y ≈ 125.26°;
 *  - Branchless 4-dot-product shader face selection: `argmax_{i in 0..3}(dot(d, n_i))`;
 *  - Two atlas packing tiers:
 *      1. `rect_4tile`: 4 standard 256² tiles (0 clipping overhead, 12 tiles -> 3 point lights);
 *      2. `packed_square_1tile`: 4 orientation-preserving (+0.5 det) 2D affine warps
 *         packing all 4 triangular faces seamlessly into ONE 256² square tile along
 *         its 45° diagonals (100% tile area utilization, 12 tiles -> up to 12 point lights!).
 */
import {
  Matrix4,
  PerspectiveCamera,
  Vector3,
  WebGPUCoordinateSystem,
} from 'three/webgpu';
import {
  Fn,
  abs,
  clamp,
  dot,
  float,
  max,
  min,
  mix,
  select,
  step,
  vec2,
  vec3,
  type TslNode,
} from '../../platform/three/tsl.js';

const INV_SQRT3 = 1 / Math.sqrt(3);
const SQRT_2_3 = Math.sqrt(2 / 3);
const SQRT6 = Math.sqrt(6);
const SQRT2 = Math.sqrt(2);

/** Exact Liao 2010 TSM angular constants (radians & degrees). */
export const TSM_FOV_X_RAD = 2 * Math.atan(SQRT6);          // ≈ 2.3664 rad (135.5847°)
export const TSM_TOP_ANGLE_RAD = Math.atan(2 * SQRT2);      // ≈ 1.2310 rad (70.5288°)
export const TSM_BOTTOM_ANGLE_RAD = Math.atan(SQRT2);       // ≈ 0.9553 rad (54.7356°)
export const TSM_FOV_Y_RAD = TSM_TOP_ANGLE_RAD + TSM_BOTTOM_ANGLE_RAD; // ≈ 125.2644°

export type Vec3Tuple = readonly [number, number, number];

export interface TsmFaceBasis {
  readonly face: 0 | 1 | 2 | 3;
  /** Outward unit face normal (camera forward = +normal, camera -Z = +normal). */
  readonly normal: Vec3Tuple;
  /** Camera +X right basis vector. */
  readonly right: Vec3Tuple;
  /** Camera +Y up basis vector (points toward the 70.53° apex). */
  readonly up: Vec3Tuple;
  /** Quadrant clip code in `packed_square_1tile` mode (1=top, 2=bottom, 3=right, 4=left). */
  readonly clipCode: 1 | 2 | 3 | 4;
}

/**
 * Exact right-handed orthonormal camera frames for the 4 faces of a regular
 * tetrahedron centered at the light origin (`dot(n_i, n_j) === -1/3` for all i != j).
 */
export const TSM_FACES: readonly [TsmFaceBasis, TsmFaceBasis, TsmFaceBasis, TsmFaceBasis] = [
  {
    face: 0,
    normal: [0, -INV_SQRT3, SQRT_2_3],
    right: [-1, 0, 0],
    up: [0, SQRT_2_3, INV_SQRT3],
    clipCode: 1, // Top diagonal quadrant: ndcY >= |ndcX|
  },
  {
    face: 1,
    normal: [0, -INV_SQRT3, -SQRT_2_3],
    right: [1, 0, 0],
    up: [0, SQRT_2_3, -INV_SQRT3],
    clipCode: 2, // Bottom diagonal quadrant: -ndcY >= |ndcX|
  },
  {
    face: 2,
    normal: [SQRT_2_3, INV_SQRT3, 0],
    right: [0, 0, -1],
    up: [INV_SQRT3, -SQRT_2_3, 0],
    clipCode: 3, // Right diagonal quadrant: ndcX >= |ndcY|
  },
  {
    face: 3,
    normal: [-SQRT_2_3, INV_SQRT3, 0],
    right: [0, 0, 1],
    up: [-INV_SQRT3, -SQRT_2_3, 0],
    clipCode: 4, // Left diagonal quadrant: -ndcX >= |ndcY|
  },
] as const;

/**
 * Slot mode codes packed into `shadowAtlas.slotShapes.w` for local point lights:
 *  - `0`: standard 6-face cubemap (or spot/area single-tile)
 *  - `1`: TSM 4-face rectangular tiles (`rect_4tile`)
 *  - `2`: TSM 4-face packed into 1 square tile (`packed_square_1tile`, face 0..3 in `slotShapes.z - 10`)
 */
export const POINT_SHADOW_MODE_CUBE6 = 0;
export const POINT_SHADOW_MODE_TSM_RECT = 1;
export const POINT_SHADOW_MODE_TSM_PACKED = 2;

export type TsmPackingMode = 'rect_4tile' | 'packed_square_1tile';
export type PointShadowBackendMode = 'cubemap_6face' | 'tetrahedral_4face' | 'auto_tiered';

/**
 * Pure CPU oracle: branchless 4-dot-product TSM face selection `argmax(dot(d, n_i))`.
 */
export function selectTsmFaceCpu(dir: Vec3Tuple): 0 | 1 | 2 | 3 {
  let bestFace: 0 | 1 | 2 | 3 = 0;
  let bestDot = -Infinity;
  for (let i = 0; i < 4; i += 1) {
    const n = TSM_FACES[i]!.normal;
    const d = dir[0] * n[0] + dir[1] * n[1] + dir[2] * n[2];
    if (d > bestDot) {
      bestDot = d;
      bestFace = i as 0 | 1 | 2 | 3;
    }
  }
  return bestFace;
}

/**
 * Orientation-preserving (+0.5 determinant) 4×4 NDC affine warp mapping the
 * triangular face `{apex=(0,+1), base=(-1,-1),(+1,-1)}` onto one of the 4
 * 45°-diagonal right triangles filling 100% of a single square tile `[-1, 1]²`.
 */
export function makeTsmPackedWarpMatrix(face: 0 | 1 | 2 | 3): Matrix4 {
  const m = new Matrix4();
  switch (face) {
    case 0: // Top quadrant (y' >= |x'|): x' = -x, y' = 0.5 - 0.5*y
      m.set(
        -1, 0, 0, 0,
        0, -0.5, 0, 0.5,
        0, 0, 1, 0,
        0, 0, 0, 1,
      );
      break;
    case 1: // Bottom quadrant (-y' >= |x'|): x' = +x, y' = -0.5 + 0.5*y
      m.set(
        1, 0, 0, 0,
        0, 0.5, 0, -0.5,
        0, 0, 1, 0,
        0, 0, 0, 1,
      );
      break;
    case 2: // Right quadrant (x' >= |y'|): x' = 0.5 - 0.5*y, y' = +x
      m.set(
        0, -0.5, 0, 0.5,
        1, 0, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1,
      );
      break;
    case 3: // Left quadrant (-x' >= |y'|): x' = -0.5 + 0.5*y, y' = -x
      m.set(
        0, 0.5, 0, -0.5,
        -1, 0, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1,
      );
      break;
  }
  return m;
}

/**
 * Configure a `PerspectiveCamera` with exact Liao 2010 TSM camera orientation
 * and off-center asymmetric WebGPU `[0, 1]` perspective projection matrix
 * (optionally left-multiplied by the packed diagonal warp for `packed_square_1tile`).
 */
export function configureTsmCamera(
  camera: PerspectiveCamera,
  lightPos: Vector3,
  face: 0 | 1 | 2 | 3,
  near: number,
  far: number,
  packing: TsmPackingMode,
): void {
  const basis = TSM_FACES[face]!;
  camera.coordinateSystem = WebGPUCoordinateSystem;
  camera.near = near;
  camera.far = far;
  camera.position.copy(lightPos);

  // Build exact right-handed camera world matrix: col0 = right, col1 = up, col2 = -normal, col3 = lightPos
  const worldMat = new Matrix4().set(
    basis.right[0], basis.up[0], -basis.normal[0], lightPos.x,
    basis.right[1], basis.up[1], -basis.normal[1], lightPos.y,
    basis.right[2], basis.up[2], -basis.normal[2], lightPos.z,
    0, 0, 0, 1,
  );
  camera.matrixWorld.copy(worldMat);
  camera.matrixWorldInverse.copy(worldMat).invert();
  camera.quaternion.setFromRotationMatrix(worldMat);
  camera.matrix.copy(worldMat);
  camera.matrixAutoUpdate = false;

  // Tiny 1.2% guard margin in rect_4tile mode prevents PCF boundary misses;
  // exact 1.0 in packed_square_1tile keeps the 4 diagonal triangles flush with zero overlap.
  const guard = packing === 'rect_4tile' ? 1.012 : 1.0;
  const left = -SQRT6 * near * guard;
  const right = SQRT6 * near * guard;
  const top = 2 * SQRT2 * near * guard;
  const bottom = -SQRT2 * near * guard;

  camera.projectionMatrix.makePerspective(
    left,
    right,
    top,
    bottom,
    near,
    far,
    WebGPUCoordinateSystem,
  );
  if (packing === 'packed_square_1tile') {
    camera.projectionMatrix.premultiply(makeTsmPackedWarpMatrix(face));
  }
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
}

/**
 * Pure CPU oracle: project a world-space point relative to a point light through
 * its selected TSM face matrix, returning `(face, ndcX, ndcY, ndcZ, insideTriangle)`
 * so unit tests can sweep 10,000 Fibonacci directions and verify 100% 4π coverage!
 */
export function projectDirectionTsmCpu(
  dir: Vec3Tuple,
  distance: number,
  near: number,
  far: number,
  packing: TsmPackingMode,
): {
  readonly face: 0 | 1 | 2 | 3;
  readonly ndcX: number;
  readonly ndcY: number;
  readonly ndcZ: number;
  readonly inBounds: boolean;
  readonly inDiagonalQuadrant: boolean;
} {
  const len = Math.hypot(dir[0], dir[1], dir[2]) || 1;
  const uDir: Vec3Tuple = [dir[0] / len, dir[1] / len, dir[2] / len];
  const face = selectTsmFaceCpu(uDir);
  const cam = new PerspectiveCamera();
  configureTsmCamera(cam, new Vector3(0, 0, 0), face, near, far, packing);
  const p = new Vector3(uDir[0] * distance, uDir[1] * distance, uDir[2] * distance);
  p.applyMatrix4(cam.matrixWorldInverse).applyMatrix4(cam.projectionMatrix);
  const inBounds = p.x >= -1.0001 && p.x <= 1.0001
    && p.y >= -1.0001 && p.y <= 1.0001
    && p.z >= 0 && p.z <= 1;

  let inDiagonalQuadrant = true;
  if (packing === 'packed_square_1tile') {
    const eps = 1e-4;
    if (face === 0) inDiagonalQuadrant = p.y >= Math.abs(p.x) - eps;
    else if (face === 1) inDiagonalQuadrant = -p.y >= Math.abs(p.x) - eps;
    else if (face === 2) inDiagonalQuadrant = p.x >= Math.abs(p.y) - eps;
    else inDiagonalQuadrant = -p.x >= Math.abs(p.y) - eps;
  }
  return { face, ndcX: p.x, ndcY: p.y, ndcZ: p.z, inBounds, inDiagonalQuadrant };
}

/**
 * TSL branchless 4-dot-product TSM face selector (`0..3`) for world-space
 * `light -> receiver` direction `d`. Shared by surface shadows (`buildLocalShadowVisibility`)
 * AND volumetric God Rays (`sampleVolumetricLocalShadow`)!
 */
export function selectTsmFaceTsl(d: TslNode): TslNode {
  return Fn(() => {
    const dv = d.toVar();
    const d0 = dot(dv, vec3(...TSM_FACES[0].normal)).toVar();
    const d1 = dot(dv, vec3(...TSM_FACES[1].normal)).toVar();
    const d2 = dot(dv, vec3(...TSM_FACES[2].normal)).toVar();
    const d3 = dot(dv, vec3(...TSM_FACES[3].normal)).toVar();

    const pick1 = d1.greaterThan(d0);
    const best01 = select(pick1, d1, d0).toVar();
    const face01 = select(pick1, float(1), float(0)).toVar();

    const pick3 = d3.greaterThan(d2);
    const best23 = select(pick3, d3, d2).toVar();
    const face23 = select(pick3, float(3), float(2)).toVar();

    return select(best23.greaterThan(best01), face23, face01);
  })();
}

/**
 * TSL 45°-diagonal triangle clamp protecting `packed_square_1tile` PCF taps
 * from bleeding across adjacent diagonal face boundaries inside the shared tile.
 *
 * `tileUV` is in atlas UV space; `rect = (u0, v0, w, h)` is the shared square tile;
 * `face` is `0..3` (0=top in NDC -> low V in WebGPU top-left UV, 1=bottom -> high V,
 * 2=right -> high U, 3=left -> low U).
 */
export function clampUvToTsmQuadrantTsl(
  tapUV: TslNode,
  rect: TslNode,
  halfTexel: TslNode,
  face: TslNode,
): TslNode {
  return Fn(() => {
    const r = rect.toVar();
    const f = face.toVar();
    // Convert atlas UV to local square-tile NDC `(nx, ny) in [-1, 1]^2` (+Y = top)
    const localUV = tapUV.sub(r.xy).div(max(r.zw, vec2(1e-5))).toVar();
    const nx = localUV.x.mul(2).sub(1).toVar();
    const ny = float(1).sub(localUV.y.mul(2)).toVar();
    const margin = max(halfTexel.x.div(max(r.z, float(1e-5))).mul(3.0), float(0.012)).toVar();
    const bound = float(1).sub(margin).toVar();

    // Face 0 (Top: ny >= |nx| + margin)
    const ny0 = clamp(ny, margin, bound).toVar();
    const lim0 = ny0.sub(margin).toVar();
    const nx0 = clamp(nx, lim0.negate(), lim0);

    // Face 1 (Bottom: -ny >= |nx| + margin)
    const ny1 = clamp(ny, bound.negate(), margin.negate()).toVar();
    const lim1 = ny1.negate().sub(margin).toVar();
    const nx1 = clamp(nx, lim1.negate(), lim1);

    // Face 2 (Right: nx >= |ny| + margin)
    const nx2 = clamp(nx, margin, bound).toVar();
    const lim2 = nx2.sub(margin).toVar();
    const ny2 = clamp(ny, lim2.negate(), lim2);

    // Face 3 (Left: -nx >= |ny| + margin)
    const nx3 = clamp(nx, bound.negate(), margin.negate()).toVar();
    const lim3 = nx3.negate().sub(margin).toVar();
    const ny3 = clamp(ny, lim3.negate(), lim3);

    const is0 = step(f, float(0.5)).toVar();
    const is1 = step(float(0.5), f).mul(step(f, float(1.5))).toVar();
    const is2 = step(float(1.5), f).mul(step(f, float(2.5))).toVar();
    const is3 = step(float(2.5), f).toVar();

    const cnx = nx0.mul(is0).add(nx1.mul(is1)).add(nx2.mul(is2)).add(nx3.mul(is3)).toVar();
    const cny = ny0.mul(is0).add(ny1.mul(is1)).add(ny2.mul(is2)).add(ny3.mul(is3)).toVar();
    const cLocal = vec2(cnx.mul(0.5).add(0.5), float(0.5).sub(cny.mul(0.5)));
    return r.xy.add(clamp(cLocal, vec2(0.002), vec2(0.998)).mul(r.zw));
  })();
}
