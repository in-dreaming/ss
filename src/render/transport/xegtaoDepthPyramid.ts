/**
 * §2.4 — XeGTAO weighted depth prefilter chain (5 mips, NOT Conservative Hi-Z).
 *
 * Each level is a depth-similarity WEIGHTED AVERAGE of the 2x2 children, with
 * the local mean depth as the similarity centre. This is deliberately separate
 * from `ConservativeHiZPyramid` (Min/Max for SSR): docs/补充.md §2 forbids
 * reusing one chain for the other.
 */
import {
  ClampToEdgeWrapping,
  HalfFloatType,
  NearestFilter,
  NoColorSpace,
  RGBAFormat,
  RenderTarget,
  Vector2,
  type WebGPURenderer,
} from 'three/webgpu';
import {
  abs,
  float,
  floor,
  makeFullscreenMaterial,
  max,
  min,
  step,
  textureLevel,
  uniform,
  uv,
  vec2,
  vec4,
  type TslNode,
  type TslUniform,
} from '../../platform/three/tsl.js';
import {
  XEGTAO_MIP_LEVELS,
  computeXeGtaoMipDimensions,
} from './xegtao.js';

function makeMipTarget(width: number, height: number, name: string): RenderTarget {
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

export class XegtaoDepthPyramid {
  readonly mipTargets: readonly RenderTarget[];
  private readonly sharedL0Texture: unknown | null;
  private readonly baseSize: TslUniform<Vector2>;
  private readonly mipSizes: TslUniform<Vector2>[];
  private readonly reduceMaterials: ReturnType<typeof makeFullscreenMaterial>[];
  private readonly exportMaterial: ReturnType<typeof makeFullscreenMaterial>;

  constructor(
    baseWidth: number,
    baseHeight: number,
    sceneDepthTarget: RenderTarget,
    sharedL0Texture: unknown | null = null,
  ) {
    this.sharedL0Texture = sharedL0Texture;
    const dims = computeXeGtaoMipDimensions(baseWidth, baseHeight, XEGTAO_MIP_LEVELS);
    this.baseSize = uniform(new Vector2(baseWidth, baseHeight));
    this.mipSizes = dims.map((d) => uniform(new Vector2(d.width, d.height)));
    this.mipTargets = dims.map((d) =>
      makeMipTarget(d.width, d.height, `XeGTAO_DepthMip${d.level}`),
    );

    const depthTex = sceneDepthTarget.textures[0]!;
    this.reduceMaterials = [];
    for (let level = 0; level < XEGTAO_MIP_LEVELS; level += 1) {
      const dstSize = this.mipSizes[level]!;
      const srcSize = level === 0 ? this.baseSize : this.mipSizes[level - 1]!;
      const srcTex = level === 0
        ? depthTex
        : level === 1 && this.sharedL0Texture
          ? this.sharedL0Texture
          : this.mipTargets[level - 1]!.textures[0]!;
      const fromBase = level === 0;

      this.reduceMaterials.push(makeFullscreenMaterial(() => {
        const dst = floor(uv().mul(dstSize));
        const baseCoord = dst.mul(2);
        const maxCoord = max(srcSize.sub(vec2(1, 1)), vec2(0, 0));
        const fetch = (ox: number, oy: number) => {
          const c = min(baseCoord.add(vec2(ox, oy)), maxCoord);
          const s = textureLevel(srcTex, c.add(vec2(0.5, 0.5)).div(srcSize), 0);
          return fromBase
            ? vec4(s.g, s.r, s.a, step(0.5, s.a))
            : s;
        };
        const s00 = fetch(0, 0);
        const s10 = fetch(1, 0);
        const s01 = fetch(0, 1);
        const s11 = fetch(1, 1);
        // Channel contract: .r = weighted viewZ, .g = weighted normDepth,
        // .b = geometry fraction, .a = any-geometry flag.
        // Compute the similarity centre from GEOMETRY taps only (mirrors CPU
        // `weightedDepthMip` so sky sentinels never bias silhouette edges).
        const geomCount = max(s00.a.add(s10.a).add(s01.a).add(s11.a), float(0.0001));
        const centre = s00.r.mul(s00.a)
          .add(s10.r.mul(s10.a))
          .add(s01.r.mul(s01.a))
          .add(s11.r.mul(s11.a))
          .div(geomCount);
        const radius = max(centre.mul(0.35), float(0.05));
        const weight = (s: TslNode) => {
          const d = abs(s.r.sub(centre));
          const falloff = max(float(0), float(1).sub(d.div(radius)));
          return falloff.mul(falloff).mul(s.a);
        };
        const w00 = weight(s00);
        const w10 = weight(s10);
        const w01 = weight(s01);
        const w11 = weight(s11);
        const wsum = max(w00.add(w10).add(w01).add(w11), float(0.0001));
        const weighted = (channel: 'r' | 'g') => s00[channel].mul(w00)
          .add(s10[channel].mul(w10)).add(s01[channel].mul(w01)).add(s11[channel].mul(w11)).div(wsum);
        const geom = max(max(s00.a, s10.a), max(s01.a, s11.a));
        return vec4(weighted('r'), weighted('g'), wsum.div(4), geom);
      }));
    }
    this.exportMaterial = makeFullscreenMaterial(() => textureLevel(this.mipTexture(3), uv(), 0));
  }

  mipTexture(level: number): unknown {
    const i = Math.max(0, Math.min(XEGTAO_MIP_LEVELS - 1, level));
    if (i === 0 && this.sharedL0Texture) return this.sharedL0Texture;
    return this.mipTargets[i]!.textures[0];
  }

  /**
   * Build weighted mips (skipping L0 when shared 2-MRT depth L0 already ran)
   * and export mip 3 into the declared `gi:XegtaoDepth` semantic signal.
   */
  build(
    renderer: WebGPURenderer,
    quad: { material: unknown; render(r: WebGPURenderer): void },
    exportTarget: RenderTarget,
    skipL0 = false,
  ): void {
    const startLevel = skipL0 && this.sharedL0Texture ? 1 : 0;
    for (let level = startLevel; level < XEGTAO_MIP_LEVELS; level += 1) {
      quad.material = this.reduceMaterials[level]!;
      renderer.setRenderTarget(this.mipTargets[level]!);
      quad.render(renderer);
    }
    quad.material = this.exportMaterial;
    renderer.setRenderTarget(exportTarget);
    quad.render(renderer);
    renderer.setRenderTarget(null);
  }

  resize(baseWidth: number, baseHeight: number): void {
    this.baseSize.value.set(baseWidth, baseHeight);
    const dims = computeXeGtaoMipDimensions(baseWidth, baseHeight, XEGTAO_MIP_LEVELS);
    for (let i = 0; i < dims.length; i += 1) {
      const d = dims[i]!;
      this.mipSizes[i]!.value.set(d.width, d.height);
      this.mipTargets[i]!.setSize(d.width, d.height);
    }
  }

  dispose(): void {
    for (const rt of this.mipTargets) rt.dispose();
    for (const mat of this.reduceMaterials) mat.dispose();
    this.exportMaterial.dispose();
  }
}
