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
  Fn,
  If,
  clamp,
  float,
  floor,
  fract,
  log2,
  makeFullscreenMaterial,
  max,
  min,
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

// §10.2 5-tap hardware-bilinear Dual-Kawase / Tent kernel (each diagonal tap
// exploits hardware LinearFilter over 2x2 texels -> 16-texel isotropic footprint
// in 5 fetches instead of 13, cutting pyramid L0-L6 texture bandwidth by ~65%).
const DUAL_TENT_TAPS: ReadonlyArray<readonly [number, number, number]> = [
  [0, 0, 2],
  [-1, -1, 1],
  [1, -1, 1],
  [-1, 1, 1],
  [1, 1, 1],
];

export class SourceRadiancePyramid {
  readonly mipTargets: readonly RenderTarget[];
  private readonly srcTexelSizes: TslUniform<Vector2>[];
  private readonly level0InputNodes: TslTextureNode[];
  private readonly downsampleMaterials: ReturnType<typeof makeFullscreenMaterial>[];

  constructor(
    baseWidth: number,
    baseHeight: number,
    initialSourceTarget: RenderTarget,
    gbuffer0Tex: unknown,
    sourceAttachmentIndex = 0,
  ) {
    const dims = computePyramidSizes(baseWidth, baseHeight);
    this.mipTargets = dims.map((d, i) => makeLinearHdrMip(d.width, d.height, `SourceRadiance_Mip${i}`));
    this.srcTexelSizes = [];
    this.level0InputNodes = [];
    this.downsampleMaterials = [];

    const baseTex = initialSourceTarget.textures[sourceAttachmentIndex] ?? initialSourceTarget.textures[0]!;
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
        const centerGeom = fromBase
          ? clamp(texture(gbuffer0Tex, uv()).a.mul(100000), 0, 1)
          : float(0);
        for (const [ox, oy, kw] of DUAL_TENT_TAPS) {
          const p = clamp(uv().add(vec2(ox, oy).mul(texelSize)), vec2(0.002), vec2(0.998));
          const node = texture(srcTex, p);
          if (fromBase) levelNodes.push(node);
          const geom = fromBase ? centerGeom : clamp(node.a, 0, 1);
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
    sourceAttachmentIndex = 0,
  ): void {
    const srcTex = sourceTarget.textures[sourceAttachmentIndex] ?? sourceTarget.textures[0];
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
   *
   * Samples ONLY the 2 bracketing mip levels (`floor(lod)` and `ceil(lod)`)
   * instead of unconditionally fetching all 7 levels per bin (~75% bandwidth reduction).
   */
  sampleCone(baseSample: TslNode, sampleUV: TslNode, coneDiameterPx: TslNode): TslNode {
    return Fn(() => {
      const clampedUV = clamp(sampleUV, vec2(0.004), vec2(0.996));
      const lod = clamp(log2(max(coneDiameterPx, float(1))), float(0), float(SOURCE_MIP_LEVELS));
      const lod0 = floor(lod);
      const lod1 = min(lod0.add(1), float(SOURCE_MIP_LEVELS));
      const f = fract(lod);

      const fetchLevel = (levelNode: TslNode, varName: string): TslNode => {
        const out = vec3(baseSample).toVar(varName);
        // Binary-tree dispatch over 0..SOURCE_MIP_LEVELS so each call executes
        // at most ONE explicit-LOD texture fetch (0 fetches when level == 0).
        If(levelNode.greaterThan(0.5), () => {
          If(levelNode.lessThan(3.5), () => {
            If(levelNode.lessThan(1.5), () => {
              out.assign(textureLevel(this.mipTargets[0]!.textures[0]!, clampedUV, 0).rgb);
            }).Else(() => {
              If(levelNode.lessThan(2.5), () => {
                out.assign(textureLevel(this.mipTargets[1]!.textures[0]!, clampedUV, 0).rgb);
              }).Else(() => {
                out.assign(textureLevel(this.mipTargets[2]!.textures[0]!, clampedUV, 0).rgb);
              });
            });
          }).Else(() => {
            If(levelNode.lessThan(5.5), () => {
              If(levelNode.lessThan(4.5), () => {
                out.assign(textureLevel(this.mipTargets[3]!.textures[0]!, clampedUV, 0).rgb);
              }).Else(() => {
                out.assign(textureLevel(this.mipTargets[4]!.textures[0]!, clampedUV, 0).rgb);
              });
            }).Else(() => {
              If(levelNode.lessThan(6.5), () => {
                out.assign(textureLevel(this.mipTargets[5]!.textures[0]!, clampedUV, 0).rgb);
              }).Else(() => {
                out.assign(textureLevel(this.mipTargets[6]!.textures[0]!, clampedUV, 0).rgb);
              });
            });
          });
        });
        return out;
      };

      const c0 = fetchLevel(lod0, 'coneMip0');
      const c1 = fetchLevel(lod1, 'coneMip1');
      return mix(c0, c1, f);
    })();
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
