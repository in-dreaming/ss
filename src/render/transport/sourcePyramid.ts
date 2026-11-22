/**
 * 7-level isotropic Tent/Gaussian `SourceRadiance` mip pyramid (`1/2 .. 1/128`)
 * (`doc §5.1 P06_Source`: "SourceRadiance 及所需的受边界保护层级").
 *
 * Nyquist anti-ghosting guarantee:
 * Gathering discrete sector taps at screen offset `r_px` from sharp or lightly
 * blurred `SourceRadiance` violates Nyquist (`kernel_sigma < r_px`), turning
 * every bright rectangle, sphere or divider into 16 shifted semi-transparent
 * ghost copies. Spanning 7 full octaves (`1/2 .. 1/128`) and sampling at
 * `lod = log2(1.35 * r_px)` guarantees `kernel_width >= r_px` at EVERY distance,
 * band-limiting shifted copies into a smooth, noise-free cosine irradiance lobe.
 */
import {
  ClampToEdgeWrapping,
  HalfFloatType,
  LinearFilter,
  NoColorSpace,
  RGBAFormat,
  RenderTarget,
  Vector2,
  type WebGPURenderer,
} from 'three/webgpu';
import {
  clamp,
  float,
  log2,
  makeFullscreenMaterial,
  max,
  mix,
  texture,
  textureLevel,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
  type TslNode,
  type TslTextureNode,
  type TslUniform,
} from '../../platform/three/tsl.js';

export const SOURCE_MIP_LEVELS = 7;

function makeLinearHdrMip(width: number, height: number, name: string): RenderTarget {
  const rt = new RenderTarget(Math.max(1, width), Math.max(1, height), {
    count: 1,
    depthBuffer: false,
    format: RGBAFormat,
    type: HalfFloatType,
    minFilter: LinearFilter,
    magFilter: LinearFilter,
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

function computePyramidSizes(baseW: number, baseH: number): Array<{ width: number; height: number }> {
  const out: Array<{ width: number; height: number }> = [];
  let w = baseW;
  let h = baseH;
  for (let i = 0; i < SOURCE_MIP_LEVELS; i += 1) {
    w = Math.max(1, Math.ceil(w / 2));
    h = Math.max(1, Math.ceil(h / 2));
    out.push({ width: w, height: h });
  }
  return out;
}

// 13-tap Jiménez dual-filter / wide Tent kernel (smoothly isotropic, zero boxy ringing).
const WIDE_TENT_TAPS: ReadonlyArray<readonly [number, number, number]> = [
  [0, 0, 4],
  [-1, 0, 2], [1, 0, 2], [0, -1, 2], [0, 1, 2],
  [-1, -1, 1], [1, -1, 1], [-1, 1, 1], [1, 1, 1],
  [-2, 0, 0.5], [2, 0, 0.5], [0, -2, 0.5], [0, 2, 0.5],
];

export class SourceRadiancePyramid {
  readonly mipTargets: readonly RenderTarget[];
  private readonly srcTexelSizes: TslUniform<Vector2>[];
  private readonly level0InputNodes: TslTextureNode[];
  private readonly downsampleMaterials: ReturnType<typeof makeFullscreenMaterial>[];

  constructor(baseWidth: number, baseHeight: number, initialSourceTarget: RenderTarget, gbuffer0Tex: unknown) {
    const dims = computePyramidSizes(baseWidth, baseHeight);
    this.mipTargets = dims.map((d, i) => makeLinearHdrMip(d.width, d.height, `SourceRadiance_Mip${i}`));
    this.srcTexelSizes = [];
    this.level0InputNodes = [];
    this.downsampleMaterials = [];

    const baseTex = initialSourceTarget.textures[0]!;
    for (let level = 0; level < SOURCE_MIP_LEVELS; level += 1) {
      const srcW = level === 0 ? baseWidth : dims[level - 1]!.width;
      const srcH = level === 0 ? baseHeight : dims[level - 1]!.height;
      const texelSize = uniform(new Vector2(1 / Math.max(1, srcW), 1 / Math.max(1, srcH)));
      this.srcTexelSizes.push(texelSize);

      const srcTex = level === 0 ? baseTex : this.mipTargets[level - 1]!.textures[0]!;
      const fromBase = level === 0;
      const levelNodes: TslTextureNode[] = [];

      this.downsampleMaterials.push(makeFullscreenMaterial(() => {
        let rgbSum = vec3(0, 0, 0);
        let covSum = float(0);
        let kSum = float(0);
        for (const [ox, oy, kw] of WIDE_TENT_TAPS) {
          const p = clamp(uv().add(vec2(ox, oy).mul(texelSize)), vec2(0.002), vec2(0.998));
          const node = texture(srcTex, p);
          if (fromBase) levelNodes.push(node);
          const geom = fromBase
            ? clamp(texture(gbuffer0Tex, p).a.mul(100000), 0, 1)
            : clamp(node.a, 0, 1);
          rgbSum = rgbSum.add(node.rgb.mul(float(kw)));
          covSum = covSum.add(geom.mul(float(kw)));
          kSum = kSum.add(float(kw));
        }
        const invK = float(1).div(max(kSum, float(1)));
        return vec4(max(rgbSum.mul(invK), vec3(0)), clamp(covSum.mul(invK), 0, 1));
      }));

      if (fromBase) this.level0InputNodes.push(...levelNodes);
    }
  }

  /** Build all 7 smooth prefiltered mip levels from the resolved `SourceRadiance` RT. */
  build(
    renderer: WebGPURenderer,
    quad: { material: unknown; render(r: WebGPURenderer): void },
    sourceTarget: RenderTarget,
  ): void {
    const srcTex = sourceTarget.textures[0];
    for (const node of this.level0InputNodes) {
      node.value = srcTex;
    }
    for (let level = 0; level < SOURCE_MIP_LEVELS; level += 1) {
      quad.material = this.downsampleMaterials[level]!;
      renderer.setRenderTarget(this.mipTargets[level]!);
      quad.render(renderer);
    }
    renderer.setRenderTarget(null);
  }

  /**
   * Trilinear cone sample across `LOD 0 (base)` and `Mip 0..6 (1/2 .. 1/128)`.
   * `coneDiameterPx` is the required Nyquist filter footprint in full-res pixels.
   */
  sampleCone(baseSample: TslNode, sampleUV: TslNode, coneDiameterPx: TslNode): TslNode {
    const clampedUV = clamp(sampleUV, vec2(0.004), vec2(0.996));
    const lod = clamp(log2(max(coneDiameterPx, float(1))), float(0), float(SOURCE_MIP_LEVELS));
    let acc = baseSample;
    for (let i = 0; i < SOURCE_MIP_LEVELS; i += 1) {
      const mipRgb = textureLevel(this.mipTargets[i]!.textures[0]!, clampedUV, 0).rgb;
      acc = mix(acc, mipRgb, clamp(lod.sub(i), 0, 1));
    }
    return acc;
  }

  resize(baseWidth: number, baseHeight: number): void {
    const dims = computePyramidSizes(baseWidth, baseHeight);
    for (let i = 0; i < SOURCE_MIP_LEVELS; i += 1) {
      const srcW = i === 0 ? baseWidth : dims[i - 1]!.width;
      const srcH = i === 0 ? baseHeight : dims[i - 1]!.height;
      this.srcTexelSizes[i]!.value.set(1 / Math.max(1, srcW), 1 / Math.max(1, srcH));
      this.mipTargets[i]!.setSize(dims[i]!.width, dims[i]!.height);
    }
  }

  dispose(): void {
    for (const rt of this.mipTargets) rt.dispose();
    for (const mat of this.downsampleMaterials) mat.dispose();
  }
}
