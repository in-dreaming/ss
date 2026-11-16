/**
 * §1.9 — textured quad shading in LTC COSINE SPACE.
 *
 * Replaces the legacy view-space orthogonal `quadCookie()` stamp with:
 *   - `L_k = M^-1 R^T (C_k - P)` for BOTH lobes (identity for diffuse,
 *     fitted inverse-LTC matrix for specular);
 *   - exact 16-config Sutherland-Hodgman z=0 horizon clipping (no Hill
 *     clipped-sphere approximation) so grazing/straddling screens get the
 *     precise polygon form factor;
 *   - `LTCGI_tri_ray` two-triangle barycentric UV cast from the origin along
 *     `RN = (L1-L0) x (L3-L0)`, computed BEFORE clipping;
 *   - the strictly dimensionless `d_tilde` LOD, trilinear between LOD cells,
 *     with a roughness lower bound and a forced LOD1 when LOD0's UV leaves
 *     the screen rectangle;
 *   - 12.5% inset premultiplied-alpha sampling of the `P04d` RGBA16F screen
 *     pyramid: the transparent border IS the falloff, so no `step` box and no
 *     ClampToEdge streak survive. A SECOND analytic border must NOT be applied
 *     on top of the dynamic pyramid — grazing floor reflections legitimately
 *     have cosine-space v near 0, and double-gating zeroed them entirely. Only
 *     the legacy 8-bit static cookie atlas keeps its smoothstep border.
 *   - diffuse uses the LOD3 spatial mean at the cell CENTRE (LTCGI / LV_Apply),
 *     NOT the perspective UV: a textured emitter's diffuse spill is the screen
 *     average, while only the specular lobe resolves the perspective image.
 *
 * `twoSided` is handled by `abs(form factor)` + an explicit facing mask, which
 * is equivalent to reversing the polygon winding on the back face.
 */
import {
  clamp,
  cross,
  dot,
  float,
  floor,
  max,
  min,
  mix,
  normalize,
  step,
  textureLevel,
  vec2,
  vec3,
  type TslNode,
  type TslTextureNode,
} from '../../platform/three/tsl.js';
import {
  areaLightWindow,
  edgeVectorFormFactor,
  ltcFresnelWeights,
} from './brdf.js';
import {
  SCREEN_COOKIE_OFFSET,
  SCREEN_MAX_LOD,
  SCREEN_TILES,
  screenCellUv,
} from './areaLightPrefilter.js';
import {
  COOKIE_LOD_LEVELS,
  COOKIE_TILE_SIZE,
  COOKIE_TILES,
} from './cookieAtlas.js';
import {
  clipQuadToHorizonTsl,
  cosineLodTsl,
  cosinePlaneNormalTsl,
  cosineQuadUvTsl,
  exactHorizonFormFactorTsl,
  insetUvTsl,
  outsideScreenTsl,
  smoothBorderTsl,
  type QuadVerts,
} from './ltcCosineUv.js';

export interface CosineTexturedQuadArgs {
  readonly N: TslNode;
  readonly V: TslNode;
  readonly P: TslNode;
  readonly albedo: TslNode;
  readonly metallic: TslNode;
  readonly roughness: TslNode;
  readonly t1: TslTextureNode;
  readonly t2: TslTextureNode;
  /** Four view-space corners, wound so cross(C1-C0, C3-C0) = +emission axis. */
  readonly corners: QuadVerts;
  /** Emission-side normal (cross(C1-C0, C3-C0)). */
  readonly lightNormal: TslNode;
  /** colour * intensity * cone * IES * visibility — NO 1/d^2, NO NdotL. */
  readonly radiance: TslNode;
  /** Closest-point distance on the emitter rectangle. */
  readonly distance: TslNode;
  readonly range: TslNode;
  readonly twoSided: TslNode;
  /** §1.9: 1 when the emitter is a 3-vertex triangle (`corners[2] = corners[1]`). */
  readonly isTri?: TslNode;
  /** v7: (cookieTexIndex, cookieMaxLod, aspect, penumbraSoftness). */
  readonly cookie: TslNode;
  /** Legacy 8-bit CPU Gaussian cookie atlas. */
  readonly cookieTexture: unknown;
  /** §1.9 P04d RGBA16F dynamic screen pyramid. */
  readonly screenTexture: unknown;
}

export interface CosineTexturedQuadResult {
  readonly diffuse: TslNode;
  readonly specular: TslNode;
}

/** Static cookie atlas LOD cell (explicit LOD cells, no hardware mip chain). */
function staticCell(
  tex: unknown, tile: TslNode, lod: TslNode, uvNode: TslNode,
): TslNode {
  const pad = float(1 / (COOKIE_TILE_SIZE * 2)).add(lod.div(COOKIE_TILE_SIZE));
  const cu = clamp(uvNode.x, pad, float(1).sub(pad));
  const cv = clamp(uvNode.y, pad, float(1).sub(pad));
  const atlasUV = vec2(
    tile.add(cu).div(COOKIE_TILES),
    lod.add(cv).div(COOKIE_LOD_LEVELS),
  );
  return textureLevel(tex, atlasUV, 0).rgb;
}

/** §1.9 dynamic screen cell: premultiplied-alpha inset border pyramid. */
function screenCell(
  tex: unknown, tile: TslNode, lod: TslNode, uvNode: TslNode,
): TslNode {
  const ruv = insetUvTsl(uvNode);
  return textureLevel(tex, screenCellUv(tile, lod, ruv.x, ruv.y), 0).rgb;
}

/**
 * Trilinear LOD blending (LTCGI_trilinear) with an analytic smooth border.
 * `sample(low)` / `sample(low+1)` are mixed by `high - lod`, so an integer LOD
 * selects exactly that cell and a fractional LOD interpolates continuously.
 */
function sampleTrilinear(
  args: CosineTexturedQuadArgs,
  lod: TslNode,
  uvNode: TslNode,
  maxLod: TslNode,
  dynamic: TslNode,
  staticTile: TslNode,
  screenTile: TslNode,
  isTri: TslNode,
): TslNode {
  // The DYNAMIC screen pyramid already carries a 12.5% PREMULTIPLIED-ALPHA
  // inset border: `screenCell()` maps uv=[0,1] -> ruv=[0.125,0.875] and the
  // Gaussian pyramid fades the transparent surround continuously. Adding a
  // second analytic `smoothBorderTsl` on top double-gates the reflection and
  // kills every grazing floor pixel whose cosine-space v lands near 0 (the
  // physically correct mirrored image of a vertical screen). Only the legacy
  // 8-bit static cookie atlas needs the extra analytic falloff.
  const cellAt = (level: TslNode): TslNode => {
    const stat = staticCell(args.cookieTexture, staticTile, level, uvNode)
      .mul(smoothBorderTsl(uvNode, isTri));
    const screen = screenCell(args.screenTexture, screenTile, level, uvNode);
    return mix(stat, screen, dynamic);
  };
  const low = floor(lod);
  const high = min(low.add(1), maxLod);
  const amount = clamp(high.sub(lod), float(0), float(1));
  return mix(cellAt(high), cellAt(low), amount);
}

/**
 * LTCGI / LV_Apply diffuse term: the coarsest LOD is the SPATIAL MEAN of the
 * whole screen, so it must be sampled at the cell centre — NOT at the
 * perspective `tri_ray` UV. Using uvD there (as the original port did) put
 * floor receivers far outside the quad, multiplied by the border gate and
 * silently zeroed ALL diffuse spill from the dynamic screen.
 */
function sampleMeanColour(
  args: CosineTexturedQuadArgs,
  maxLod: TslNode,
  dynamic: TslNode,
  staticTile: TslNode,
  screenTile: TslNode,
): TslNode {
  const centre = vec2(0.5, 0.5);
  return mix(
    staticCell(args.cookieTexture, staticTile, maxLod, centre),
    screenCell(args.screenTexture, screenTile, maxLod, centre),
    dynamic,
  );
}

export function cosineTexturedQuad(
  args: CosineTexturedQuadArgs,
): CosineTexturedQuadResult {
  const { N, V, P, t1 } = args;
  const T1 = normalize(V.sub(N.mul(dot(V, N))).add(vec3(1e-5, 0, 0)));
  const T2 = cross(N, T1).negate();
  const basis = (p: TslNode): TslNode => vec3(dot(p, T1), dot(p, T2), dot(p, N));
  const fitted = (p: TslNode): TslNode => {
    const l = basis(p);
    return vec3(
      t1.x.mul(l.x).add(t1.z.mul(l.z)),
      l.y,
      t1.y.mul(l.x).add(t1.w.mul(l.z)),
    );
  };

  const Ld = args.corners.map((c) => basis(c.sub(P))) as unknown as QuadVerts;
  const Ls = args.corners.map((c) => fitted(c.sub(P))) as unknown as QuadVerts;

  // Exact 16-config z=0 horizon clip for BOTH lobes. This removes the Hill
  // clipped-sphere error for wide / grazing screens.
  const edgeZ = (a: TslNode, b: TslNode): TslNode => edgeVectorFormFactor(a, b).z;
  const formD = exactHorizonFormFactorTsl(clipQuadToHorizonTsl(Ld), edgeZ);
  const formS = exactHorizonFormFactorTsl(clipQuadToHorizonTsl(Ls), edgeZ);

  const front = step(0, dot(args.lightNormal, P.sub(args.corners[0])));
  const flip = float(1).sub(front).mul(args.twoSided);
  const facing = max(front, flip);
  const scale = areaLightWindow(args.distance, args.range).mul(facing);
  const weights = ltcFresnelWeights(args.t2, args.albedo, args.metallic);

  // Specular UV is computed on the UNCLIPPED cosine-space quad
  // (LTCGI_calculateUV). The diffuse lobe uses the LOD3 MEAN, not a UV.
  const tri = args.isTri ?? float(0);
  const uvS = cosineQuadUvTsl(Ls, tri);
  const RNs = cosinePlaneNormalTsl(Ls);

  const dynamic = step(float(SCREEN_COOKIE_OFFSET - 0.5), args.cookie.x);
  const staticTile = clamp(args.cookie.x, float(0), float(COOKIE_TILES - 1));
  const screenTile = clamp(
    args.cookie.x.sub(SCREEN_COOKIE_OFFSET), float(0), float(SCREEN_TILES - 1),
  );
  const maxLod = mix(float(COOKIE_LOD_LEVELS - 1), float(SCREEN_MAX_LOD), dynamic);

  // Specular LOD: dimensionless d_tilde + roughness floor + LOD0-outside bump.
  const lodRaw = cosineLodTsl(RNs, Ls[0], args.roughness, maxLod);
  const lodS = clamp(max(lodRaw, outsideScreenTsl(uvS, tri)), float(0), maxLod);

  // Diffuse follows LTCGI / LV_Apply: the coarsest prefiltered radiation mean,
  // sampled at the LOD3 cell centre with NO perspective UV / border gate.
  const colourD = sampleMeanColour(args, maxLod, dynamic, staticTile, screenTile);
  const colourS = sampleTrilinear(
    args, lodS, uvS, maxLod, dynamic, staticTile, screenTile, tri,
  );

  return {
    diffuse: args.radiance.mul(weights.diffuse).mul(formD).mul(scale).mul(colourD),
    specular: args.radiance.mul(weights.specular).mul(formS).mul(scale).mul(colourS),
  };
}

/** Exported for the P11a Froxel coupling: screen tile index from v7. */
export function dynamicScreenTile(cookieX: TslNode): TslNode {
  return clamp(cookieX.sub(SCREEN_COOKIE_OFFSET), float(0), float(SCREEN_TILES - 1));
}

export function isDynamicScreen(cookieX: TslNode): TslNode {
  return step(float(SCREEN_COOKIE_OFFSET - 0.5), cookieX);
}

