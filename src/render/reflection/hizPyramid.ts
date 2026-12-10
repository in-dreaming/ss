/**
 * §5.1 — True multi-level Min/Max Conservative Hi-Z depth pyramid (`P04b_HiZ`).
 *
 * Builds 6 conservative mip levels (`1/2, 1/4, 1/8, 1/16, 1/32, 1/64` of the
 * `1x sceneDepth` resolution, forming a 7-level hierarchy `L0..L6` from `1x`
 * down to `1/64x`).
 *
 * Channel contract for every `RGBA16F` (`NearestFilter`) mip target:
 *   - `.r`: conservative MAX normalised view depth (`max(z / depthScale)` on
 *           geometry pixels, `0` on pure sky);
 *   - `.g`: conservative MIN linear view depth `minZ` in metres (`HIZ_EMPTY_MIN_Z`
 *           sentinel on pure-sky blocks so sky NEVER pulls `minZ` to `0`);
 *   - `.b`: conservative MAX linear view depth `maxZ` in metres (`0` on pure
 *           sky, giving an exact `[minZ, maxZ]` slab per cell);
 *   - `.a`: `1` if ANY descendant texel in the cell contains opaque geometry,
 *           `0` if the entire cell is sky.
 *
 * Odd-dimension conservativeness: every level uses `dst = max(1, ceil(src / 2))`
 * so `2 * dst >= src` holds for ALL integers `src >= 1`. Clamping the `2x2`
 * child coords with `min(2*d + offset, src - 1)` guarantees 100% coverage of
 * the last row/column on odd viewports (e.g. `1319`, `540 -> 270 -> 135`) with
 * zero dropped 1-px silhouettes.
 *
 * Separate `RenderTarget` objects per mip avoid WebGPU subresource read/write
 * conflicts (`TEXTURE_BINDING | RENDER_ATTACHMENT` in one pass) and re-size in
 * place without changing `Texture` object identities (zero shader rebuilds).
 */
import {
  ClampToEdgeWrapping,
  HalfFloatType,
  MeshBasicNodeMaterial,
  NearestFilter,
  NoBlending,
  NoColorSpace,
  RGBAFormat,
  RenderTarget,
  Vector2,
  type WebGPURenderer,
} from 'three/webgpu';
import {
  Fn,
  abs,
  assignMaterialNodes,
  float,
  floor,
  makeFullscreenMaterial,
  max,
  min,
  mix,
  mrt,
  step,
  struct,
  textureLevel,
  uniform,
  uv,
  vec2,
  vec4,
  type TslNode,
  type TslUniform,
} from '../../platform/three/tsl.js';
import { readRenderTargetStats } from '../../platform/three/readback.js';
import type { SignalStats } from '../../runtime/types.js';

/** Number of reduced Hi-Z mip levels (`1/2 .. 1/64`). Level 0 in ray march is `1x sceneDepth`. */
export const HIZ_MIP_LEVELS = 6;

/** Exact power-of-two HalfFloat sentinel (`2^14`) for empty sky `minZ` cells. */
export const HIZ_EMPTY_MIN_Z = 16384;

export interface HiZMipDimension {
  readonly level: number;
  readonly width: number;
  readonly height: number;
}

export interface HiZCell {
  readonly maxNormDepth: number;
  readonly minZ: number;
  readonly maxZ: number;
  readonly hasGeometry: number;
}

export interface SourceDepthSample {
  readonly normDepth: number;
  readonly viewZ: number;
  readonly geom: number;
}

export interface HiZPyramidStats {
  readonly levels: readonly (SignalStats & { readonly mipLevel: number })[];
}

/** Exact conservative `ceil(dim / 2)` mip ladder for arbitrary odd/even dimensions. */
export function computeHiZMipDimensions(
  baseWidth: number,
  baseHeight: number,
  levels = HIZ_MIP_LEVELS,
): HiZMipDimension[] {
  const out: HiZMipDimension[] = [];
  let w = Math.max(1, Math.floor(baseWidth));
  let h = Math.max(1, Math.floor(baseHeight));
  for (let level = 0; level < levels; level += 1) {
    w = Math.max(1, Math.ceil(w / 2));
    h = Math.max(1, Math.ceil(h / 2));
    out.push({ level, width: w, height: h });
  }
  return out;
}

/**
 * Pure CPU reference of the exact GPU conservative Min/Max pyramid reduction.
 * Used by `hizPyramid.test.ts` to verify odd-resolution edge coverage, 1-px thin
 * occluder preservation across all 6 levels, and sky-sentinel isolation.
 */
export function buildHiZPyramidCpu(
  base: readonly SourceDepthSample[],
  baseWidth: number,
  baseHeight: number,
  levels = HIZ_MIP_LEVELS,
): { readonly dims: readonly HiZMipDimension[]; readonly mips: readonly (readonly HiZCell[])[] } {
  const dims = computeHiZMipDimensions(baseWidth, baseHeight, levels);
  const mips: HiZCell[][] = [];

  let srcW = Math.max(1, Math.floor(baseWidth));
  let srcH = Math.max(1, Math.floor(baseHeight));

  for (let level = 0; level < dims.length; level += 1) {
    const { width: dstW, height: dstH } = dims[level]!;
    const dst: HiZCell[] = new Array(dstW * dstH);

    for (let dy = 0; dy < dstH; dy += 1) {
      for (let dx = 0; dx < dstW; dx += 1) {
        let maxNorm = 0;
        let minZ = HIZ_EMPTY_MIN_Z;
        let maxZ = 0;
        let anyGeom = 0;
        let allGeom = 1;

        for (let oy = 0; oy <= 1; oy += 1) {
          const sy = Math.min(dy * 2 + oy, srcH - 1);
          for (let ox = 0; ox <= 1; ox += 1) {
            const sx = Math.min(dx * 2 + ox, srcW - 1);
            if (level === 0) {
              const s = base[sy * srcW + sx] ?? { normDepth: 0, viewZ: 0, geom: 0 };
              if (s.geom > 0.5) {
                maxNorm = Math.max(maxNorm, s.normDepth);
                minZ = Math.min(minZ, s.viewZ);
                maxZ = Math.max(maxZ, s.viewZ);
                anyGeom = 1;
              } else {
                allGeom = 0;
              }
            } else {
              const prev = mips[level - 1]![sy * srcW + sx]!;
              maxNorm = Math.max(maxNorm, prev.maxNormDepth);
              minZ = Math.min(minZ, prev.minZ);
              maxZ = Math.max(maxZ, prev.maxZ);
              if (prev.hasGeometry > 0.5) anyGeom = 1;
              if (prev.hasGeometry < 0.95) allGeom = 0;
            }
          }
        }

        // Tri-state conservative coverage encoding:
        //   0.0  = pure sky (no geometry in cell)
        //   0.75 = mixed (some geometry, some sky; >0.5 for SSR ray hits, <0.95 so Hi-Z occlusion never falsely culls)
        //   1.0  = 100% solid geometry coverage (safe for conservative Hi-Z occlusion culling)
        const hasGeom = anyGeom === 0 ? 0 : (allGeom === 1 ? 1 : 0.75);

        dst[dy * dstW + dx] = {
          maxNormDepth: maxNorm,
          minZ,
          maxZ,
          hasGeometry: hasGeom,
        };
      }
    }

    mips.push(dst);
    srcW = dstW;
    srcH = dstH;
  }

  return { dims, mips };
}

function makeNearestHalfTarget(width: number, height: number, name: string): RenderTarget {
  const rt = new RenderTarget(Math.max(1, width), Math.max(1, height), {
    count: 1,
    depthBuffer: false,
    format: RGBAFormat,
    type: HalfFloatType,
    minFilter: NearestFilter,
    magFilter: NearestFilter,
    generateMipmaps: false,
  });
  const tex = rt.textures[0];
  if (tex) {
    tex.name = name;
    tex.wrapS = ClampToEdgeWrapping;
    tex.wrapT = ClampToEdgeWrapping;
    tex.colorSpace = NoColorSpace;
  }
  return rt;
}

function makeSharedDepthL0Target(width: number, height: number): RenderTarget {
  const rt = new RenderTarget(Math.max(1, width), Math.max(1, height), {
    count: 2,
    depthBuffer: false,
    format: RGBAFormat,
    type: HalfFloatType,
    minFilter: NearestFilter,
    magFilter: NearestFilter,
    generateMipmaps: false,
  });
  const names = ['output', 'xegtaoL0'] as const;
  for (let i = 0; i < 2; i += 1) {
    const tex = rt.textures[i];
    if (tex) {
      tex.name = names[i]!;
      tex.wrapS = ClampToEdgeWrapping;
      tex.wrapT = ClampToEdgeWrapping;
      tex.colorSpace = NoColorSpace;
    }
  }
  return rt;
}

export class ConservativeHiZPyramid {
  readonly mipTargets: readonly RenderTarget[];
  readonly mipSizeUniforms: readonly TslUniform<Vector2>[];
  private readonly baseSizeUniform: TslUniform<Vector2>;
  private readonly sharedL0Material: MeshBasicNodeMaterial;
  private readonly reduceMaterials: readonly ReturnType<typeof makeFullscreenMaterial>[];
  private readonly exportMaterial: ReturnType<typeof makeFullscreenMaterial>;

  constructor(baseWidth: number, baseHeight: number, sceneDepthTarget: RenderTarget) {
    const dims = computeHiZMipDimensions(baseWidth, baseHeight, HIZ_MIP_LEVELS);
    this.baseSizeUniform = uniform(new Vector2(baseWidth, baseHeight));
    // §10.2 Mip 0 is a 2-MRT target (16 B/sample):
    //   #0 `output`   -> Conservative Min/Max Hi-Z L0 (for SSR & GPU culling)
    //   #1 `xegtaoL0` -> Depth-Similarity Weighted XeGTAO L0 (strictly isolated!)
    // One 2x2 fetch of `1x sceneDepth` serves both pyramids without aliasing.
    this.mipTargets = dims.map((d) =>
      d.level === 0
        ? makeSharedDepthL0Target(d.width, d.height)
        : makeNearestHalfTarget(d.width, d.height, `ConservativeHiZ_Mip${d.level}`),
    );
    this.mipSizeUniforms = dims.map((d) => uniform(new Vector2(d.width, d.height)));

    // Shared 2-MRT L0 reduction material: single 2x2 `1x sceneDepth` read -> #0 HiZ L0 + #1 XeGTAO L0
    const DepthL0MrtStruct = struct({ hizL0: 'vec4', xegtaoL0: 'vec4' }, 'SharedDepthL0Mrt');
    this.sharedL0Material = new MeshBasicNodeMaterial();
    this.sharedL0Material.depthTest = false;
    this.sharedL0Material.depthWrite = false;
    this.sharedL0Material.blending = NoBlending;
    {
      const dstSize0 = this.mipSizeUniforms[0]!;
      const srcSize0 = this.baseSizeUniform;
      const depthTex = sceneDepthTarget.textures[0]!;
      const l0Res = Fn(() => {
        const dstCoord = floor(uv().mul(dstSize0));
        const baseSrc = dstCoord.mul(2);
        const maxCoord = max(srcSize0.sub(vec2(1, 1)), vec2(0, 0));
        const fetchRaw = (ox: number, oy: number) => {
          const c = min(baseSrc.add(vec2(ox, oy)), maxCoord);
          return textureLevel(depthTex, c.add(vec2(0.5, 0.5)).div(srcSize0), 0);
        };
        const r00 = fetchRaw(0, 0);
        const r10 = fetchRaw(1, 0);
        const r01 = fetchRaw(0, 1);
        const r11 = fetchRaw(1, 1);

        // Attachment #0: Conservative Min/Max Hi-Z L0
        const g00 = step(float(0.5), r00.a);
        const g10 = step(float(0.5), r10.a);
        const g01 = step(float(0.5), r01.a);
        const g11 = step(float(0.5), r11.a);
        const maxNorm = max(max(r00.r.mul(g00), r10.r.mul(g10)), max(r01.r.mul(g01), r11.r.mul(g11)));
        const minZ = min(
          min(mix(float(HIZ_EMPTY_MIN_Z), r00.g, g00), mix(float(HIZ_EMPTY_MIN_Z), r10.g, g10)),
          min(mix(float(HIZ_EMPTY_MIN_Z), r01.g, g01), mix(float(HIZ_EMPTY_MIN_Z), r11.g, g11)),
        );
        const maxZ = max(max(r00.g.mul(g00), r10.g.mul(g10)), max(r01.g.mul(g01), r11.g.mul(g11)));
        const anyGeom = step(float(0.5), max(max(g00, g10), max(g01, g11)));
        const allGeom = step(float(0.95), min(min(g00, g10), min(g01, g11)));
        const coverage = anyGeom.mul(mix(float(0.75), float(1.0), allGeom));
        const hizL0 = vec4(maxNorm, minZ, maxZ, coverage);

        // Attachment #1: Depth-Similarity Weighted XeGTAO L0 (strictly separate channel semantics)
        const geomCount = max(g00.add(g10).add(g01).add(g11), float(0.0001));
        const centre = r00.g.mul(g00).add(r10.g.mul(g10)).add(r01.g.mul(g01)).add(r11.g.mul(g11)).div(geomCount);
        const radius = max(centre.mul(0.35), float(0.05));
        const weight = (z: TslNode, g: TslNode) => {
          const d = abs(z.sub(centre));
          const falloff = max(float(0), float(1).sub(d.div(radius)));
          return falloff.mul(falloff).mul(g);
        };
        const w00 = weight(r00.g, g00);
        const w10 = weight(r10.g, g10);
        const w01 = weight(r01.g, g01);
        const w11 = weight(r11.g, g11);
        const wsum = max(w00.add(w10).add(w01).add(w11), float(0.0001));
        const wZ = r00.g.mul(w00).add(r10.g.mul(w10)).add(r01.g.mul(w01)).add(r11.g.mul(w11)).div(wsum);
        const wNorm = r00.r.mul(w00).add(r10.r.mul(w10)).add(r01.r.mul(w01)).add(r11.r.mul(w11)).div(wsum);
        const xegtaoL0 = vec4(wZ, wNorm, wsum.div(4), anyGeom);

        return DepthL0MrtStruct(hizL0, xegtaoL0);
      })().toVar('sharedDepthL0Mrt');
      assignMaterialNodes(this.sharedL0Material, {
        mrtNode: mrt({
          output: l0Res.get('hizL0'),
          xegtaoL0: l0Res.get('xegtaoL0'),
        }),
      });
    }

    const materials: ReturnType<typeof makeFullscreenMaterial>[] = [];
    for (let level = 0; level < HIZ_MIP_LEVELS; level += 1) {
      if (level === 0) {
        materials.push(this.sharedL0Material);
        continue;
      }
      const dstSize = this.mipSizeUniforms[level]!;
      const srcSize = this.mipSizeUniforms[level - 1]!;
      const srcTex = this.mipTargets[level - 1]!.textures[0]!;
      const fromBase = false;

      materials.push(
        makeFullscreenMaterial(() => {
          const dstCoord = floor(uv().mul(dstSize));
          const baseSrc = dstCoord.mul(2);
          const maxCoord = max(srcSize.sub(vec2(1, 1)), vec2(0, 0));

          const fetchChild = (ox: number, oy: number): {
            norm: TslNode;
            minZ: TslNode;
            maxZ: TslNode;
            geom: TslNode;
          } => {
            const c = min(baseSrc.add(vec2(ox, oy)), maxCoord);
            const sampleUV = c.add(vec2(0.5, 0.5)).div(srcSize);
            const raw = textureLevel(srcTex, sampleUV, 0);
            if (fromBase) {
              const g = step(0.5, raw.a);
              return {
                norm: raw.r.mul(g),
                minZ: mix(float(HIZ_EMPTY_MIN_Z), raw.g, g),
                maxZ: raw.g.mul(g),
                geom: g,
              };
            }
            return {
              norm: raw.r,
              minZ: raw.g,
              maxZ: raw.b,
              geom: raw.a,
            };
          };

          const s00 = fetchChild(0, 0);
          const s10 = fetchChild(1, 0);
          const s01 = fetchChild(0, 1);
          const s11 = fetchChild(1, 1);

          const maxNorm = max(max(s00.norm, s10.norm), max(s01.norm, s11.norm));
          const minZ = min(min(s00.minZ, s10.minZ), min(s01.minZ, s11.minZ));
          const maxZ = max(max(s00.maxZ, s10.maxZ), max(s01.maxZ, s11.maxZ));
          const anyGeom = step(float(0.5), max(max(s00.geom, s10.geom), max(s01.geom, s11.geom)));
          const allGeom = step(float(0.95), min(min(s00.geom, s10.geom), min(s01.geom, s11.geom)));
          // Tri-state coverage: 0.0 = pure sky, 0.75 = mixed sky+geom, 1.0 = 100% solid geom.
          const coverage = anyGeom.mul(mix(float(0.75), float(1.0), allGeom));
          return vec4(maxNorm, minZ, maxZ, coverage);
        }),
      );
    }
    this.reduceMaterials = materials;

    // Export into the pooled quarter-res `ConservativeHiZ` FrameSignal:
    //  .r = multi-scale conservative max normalised depth (max of 1/4 mip1 & 1/16 mip3,
    //       preserving the monotone hierarchy lift contract over AOFilteredDepth.r);
    //  .g = 1/4-res conservative minZ (metres);
    //  .b = 1/4-res conservative maxZ (metres);
    //  .a = 1.0 (channel contract asserted by verify-render.mjs).
    const mip1Tex = this.mipTargets[1]!.textures[0]!;
    const mip3Tex = this.mipTargets[3]!.textures[0]!;
    this.exportMaterial = makeFullscreenMaterial(() => {
      const m1 = textureLevel(mip1Tex, uv(), 0);
      const m3 = textureLevel(mip3Tex, uv(), 0);
      return vec4(max(m1.r, m3.r), m1.g, m1.b, float(1));
    });
  }

  mipTexture(level: number): unknown {
    return this.mipTargets[Math.max(0, Math.min(HIZ_MIP_LEVELS - 1, level))]!.textures[0];
  }

  /** Shared L0 XeGTAO weighted-depth texture (attachment #1, strictly isolated from Hi-Z #0). */
  sharedXeGtaoL0Texture(): unknown {
    return this.mipTargets[0]!.textures[1];
  }

  /** Run ONLY the shared 2-MRT L0 `1x sceneDepth` reduction (writing both Hi-Z L0 & XeGTAO L0). */
  buildSharedL0(
    renderer: WebGPURenderer,
    quad: { material: unknown; render(r: WebGPURenderer): void },
  ): void {
    quad.material = this.sharedL0Material;
    renderer.setRenderTarget(this.mipTargets[0]!);
    quad.render(renderer);
    renderer.setRenderTarget(null);
  }

  /** Execute conservative Min/Max reductions (skipping L0 if already built this frame) + export. */
  build(
    renderer: WebGPURenderer,
    quad: { material: unknown; render(r: WebGPURenderer): void },
    conservativeHiZTarget: RenderTarget,
    skipL0 = false,
  ): void {
    const startLevel = skipL0 ? 1 : 0;
    for (let level = startLevel; level < HIZ_MIP_LEVELS; level += 1) {
      quad.material = this.reduceMaterials[level]!;
      renderer.setRenderTarget(this.mipTargets[level]!);
      quad.render(renderer);
    }
    quad.material = this.exportMaterial;
    renderer.setRenderTarget(conservativeHiZTarget);
    quad.render(renderer);
    renderer.setRenderTarget(null);
  }

  resize(baseWidth: number, baseHeight: number): void {
    this.baseSizeUniform.value.set(baseWidth, baseHeight);
    const dims = computeHiZMipDimensions(baseWidth, baseHeight, HIZ_MIP_LEVELS);
    for (let level = 0; level < HIZ_MIP_LEVELS; level += 1) {
      const d = dims[level]!;
      this.mipTargets[level]!.setSize(d.width, d.height);
      this.mipSizeUniforms[level]!.value.set(d.width, d.height);
    }
  }

  async readStats(renderer: WebGPURenderer): Promise<HiZPyramidStats> {
    const levels: Array<SignalStats & { readonly mipLevel: number }> = [];
    for (let level = 0; level < HIZ_MIP_LEVELS; level += 1) {
      const st = await readRenderTargetStats(
        renderer,
        this.mipTargets[level]!,
        `ConservativeHiZ:mip${level}`,
      );
      levels.push({ ...st, mipLevel: level });
    }
    return { levels };
  }

  dispose(): void {
    for (const rt of this.mipTargets) rt.dispose();
    for (const mat of this.reduceMaterials) mat.dispose();
    this.exportMaterial.dispose();
  }
}
