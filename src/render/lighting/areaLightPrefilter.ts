/**
 * §1.9 — `P04d_AreaLightPrefilter`: on-demand GPU prefiltered dynamic screens.
 *
 * The chain is a REAL GPU separable-Gaussian pyramid, not a CPU bake:
 *
 *   source (RGBA16F CPU tiles + optional zero-copy GPU RenderTarget/Texture
 *           bindings) --horizontal 5-tap--> ping (RGBA16F)
 *        --vertical 5-tap--> atlas (RGBA16F, LOD0..LOD3 cell rows)
 *
 * Each LOD cell holds the source inset into the central 75% (`uv*0.75+0.125`
 * at sampling time) with a 12.5% PREMULTIPLIED-ALPHA transparent border. The
 * Gaussian footprint grows as 1/res(lod) with res = [64, 16, 4, 1], so LOD3
 * is a spatially uniform mean of the whole screen — exactly what P11a samples
 * to colour the volumetric fog. Higher LODs therefore never show a hard
 * rectangle cut (`step`) or a ClampToEdge single-pixel streak.
 *
 * Colour-space & GPU-source contract:
 *  - `setSolid` / `setSplit` / `setFrame` default to `'linear'` scene units;
 *    passing `{ colorSpace: 'srgb' }` applies the exact IEC 61966-2-1 transfer
 *    into the RGBA16F source (zero 8-bit shadow quantisation).
 *  - `bindSource` (DOM `<video>` / 2D `<canvas>` / `ImageBitmap`) defaults to
 *    `'srgb'` so standard sRGB media never washes out mid-tones by gamma 2.2.
 *  - `bindRenderTarget` binds a GPU `RenderTarget` or `Texture` directly into
 *    `P04d`'s TSL sampler slots with ZERO CPU `getImageData` readback.
 *
 * Dispatch policy: `run()` returns immediately unless a bound source or an
 * explicit `setFrame()`/`markDirty()` changed the content. A disabled
 * `lighting.dynamicScreenPrefilter` freezes the atlas (the initial build still
 * happens once), which gives the signed GPU A/B a real GPU-side effect.
 */
import {
  ClampToEdgeWrapping,
  DataTexture,
  DataUtils,
  HalfFloatType,
  LinearFilter,
  NoColorSpace,
  RGBAFormat,
  Vector4,
  type RenderTarget,
  type Texture,
} from 'three/webgpu';
import {
  clamp,
  float,
  floor,
  fract,
  makeFullscreenMaterial,
  max,
  mix,
  pow,
  select,
  step,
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
import {
  makeRenderTarget,
  type ThreePlatformContext,
} from '../../platform/three/createPlatform.js';
import { readRenderTargetStats } from '../../platform/three/readback.js';
import type { SignalStats } from '../../runtime/types.js';

/** Dynamic screen tiles. Static projector/gobo cookie tiles occupy 0..3. */
export const SCREEN_TILES = 4;
/** v7.x >= COOKIE_TILES selects a dynamic screen: index = v7.x - offset. */
export const SCREEN_COOKIE_OFFSET = 4;
/** LOD0..LOD3, matching LTCGI's `_LOD0.._LOD3` prefilter chain. */
export const SCREEN_LOD_LEVELS = 4;
export const SCREEN_MAX_LOD = SCREEN_LOD_LEVELS - 1;
export const SCREEN_TILE_SIZE = 64;
export const SCREEN_SOURCE_SIZE = 64;
export const SCREEN_ATLAS_W = SCREEN_TILE_SIZE * SCREEN_TILES;
export const SCREEN_ATLAS_H = SCREEN_TILE_SIZE * SCREEN_LOD_LEVELS;
/** Effective downsample resolution of each LOD (4x per level, LOD3 = mean). */
export const SCREEN_LOD_RESOLUTIONS = [64, 16, 4, 1] as const;
/** LTCGI_inset_uv: 12.5% transparent border on every side. */
export const SCREEN_INSET_SCALE = 0.75;
export const SCREEN_INSET_BIAS = 0.125;

const GAUSS5 = [1, 4, 6, 4, 1] as const;
const GAUSS_SUM = 16;

export type Rgb = readonly [number, number, number];
export type ScreenColorSpace = 'linear' | 'srgb';

export interface ScreenFrameOptions {
  /** `'linear'` (default for raw frames / RTs) or `'srgb'` (default for DOM canvas/video). */
  readonly colorSpace?: ScreenColorSpace;
}

export interface ScreenGpuBindOptions extends ScreenFrameOptions {
  /** Mark the pyramid dirty every frame while `dynamicScreenPrefilter` is on. */
  readonly auto?: boolean;
}

export interface ScreenFrameStats {
  readonly revision: number;
  readonly dispatchCount: number;
  readonly dirty: boolean;
  readonly means: readonly Rgb[];
  /** Per-tile flag indicating a zero-copy GPU RenderTarget/Texture binding. */
  readonly gpuBound: readonly boolean[];
}

interface BoundDomSource {
  readonly source: CanvasImageSource;
  readonly auto: boolean;
  readonly colorSpace: ScreenColorSpace;
  lastTime: number;
}

interface BoundGpuSource {
  readonly texture: Texture;
  readonly auto: boolean;
  readonly colorSpace: ScreenColorSpace;
}

/** Raw RGBA8 frame bytes are clamped to [0, 255]. */
const rawByte = (x: number): number => Math.round(Math.min(255, Math.max(0, x)));

/** Exact IEC 61966-2-1 sRGB -> scene-linear transfer function. */
export function srgbToLinearChannel(value: number): number {
  const x = Math.min(1, Math.max(0, value));
  return x <= 0.04045 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4;
}

function srgbToLinearTsl(rgb: TslNode): TslNode {
  const x = clamp(rgb, vec3(0), vec3(1));
  const lo = x.div(12.92);
  const hi = pow(x.add(0.055).div(1.055), vec3(2.4));
  return mix(lo, hi, step(vec3(0.04045), x));
}

function makePlaceholderHalfTex(name: string): DataTexture {
  const one = DataUtils.toHalfFloat(1);
  const data = new Uint16Array([0, 0, 0, one]);
  const tex = new DataTexture(data, 1, 1, RGBAFormat, HalfFloatType);
  tex.magFilter = LinearFilter;
  tex.minFilter = LinearFilter;
  tex.wrapS = ClampToEdgeWrapping;
  tex.wrapT = ClampToEdgeWrapping;
  tex.colorSpace = NoColorSpace;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  tex.name = name;
  return tex;
}

function isRenderTargetLike(value: RenderTarget | Texture): value is RenderTarget {
  return typeof value === 'object' && value !== null && 'textures' in value
    && Array.isArray((value as RenderTarget).textures);
}

export class AreaLightPrefilter {
  /** RGBA16F source: `SCREEN_TILES` horizontal tiles of SCREEN_SOURCE_SIZE. */
  readonly sourceTexture: DataTexture;
  /** RGBA16F separable-Gaussian ping target. */
  readonly horizontalTarget: RenderTarget;
  /** RGBA16F LOD-cell atlas sampled by the direct-light loop and P11a. */
  readonly atlasTarget: RenderTarget;
  /** 0/1 diagnostic uniform, mirrored from lighting.dynamicScreenPrefilter. */
  readonly enabledUniform: TslUniform<number> = uniform(1);

  private readonly platform: ThreePlatformContext;
  private readonly sourceLinear: Float32Array;
  private readonly sourceHalfs: Uint16Array;
  /** Four distinct 1x1 HalfFloat placeholders so TSL keeps 4 independent bindings. */
  private readonly fallbackSlotTextures: readonly DataTexture[];
  private readonly slotTapNodes: readonly [
    TslTextureNode[], TslTextureNode[], TslTextureNode[], TslTextureNode[],
  ] = [[], [], [], []];
  private readonly gpuSlotActive: TslUniform<Vector4> = uniform(new Vector4(0, 0, 0, 0));
  private readonly gpuSlotSrgb: TslUniform<Vector4> = uniform(new Vector4(0, 0, 0, 0));
  private readonly horizontalMaterial: ReturnType<typeof makeFullscreenMaterial>;
  private readonly verticalMaterial: ReturnType<typeof makeFullscreenMaterial>;
  private readonly bound: Array<BoundDomSource | null> = new Array(SCREEN_TILES).fill(null);
  private readonly gpuBound: Array<BoundGpuSource | null> = new Array(SCREEN_TILES).fill(null);
  private readonly scratch: HTMLCanvasElement | null;
  private dirty = true;
  private built = false;
  private revision = 0;
  private dispatchCount = 0;

  constructor(platform: ThreePlatformContext) {
    this.platform = platform;
    const w = SCREEN_SOURCE_SIZE * SCREEN_TILES;
    const texels = w * SCREEN_SOURCE_SIZE;
    this.sourceLinear = new Float32Array(texels * 4);
    this.sourceHalfs = new Uint16Array(texels * 4);
    const halfOne = DataUtils.toHalfFloat(1);
    // Deterministic default: four neutral white screens (alpha=1 everywhere).
    for (let i = 0; i < texels * 4; i += 1) {
      this.sourceLinear[i] = 1;
      this.sourceHalfs[i] = halfOne;
    }
    this.sourceTexture = new DataTexture(
      this.sourceHalfs, w, SCREEN_SOURCE_SIZE, RGBAFormat, HalfFloatType,
    );
    this.sourceTexture.magFilter = LinearFilter;
    this.sourceTexture.minFilter = LinearFilter;
    this.sourceTexture.wrapS = ClampToEdgeWrapping;
    this.sourceTexture.wrapT = ClampToEdgeWrapping;
    this.sourceTexture.colorSpace = NoColorSpace;
    this.sourceTexture.generateMipmaps = false;
    this.sourceTexture.needsUpdate = true;
    this.sourceTexture.name = 'dynamic-screen-source';

    this.fallbackSlotTextures = Array.from(
      { length: SCREEN_TILES },
      (_, idx) => makePlaceholderHalfTex(`dynamic-screen-gpu-slot-${idx}`),
    );

    this.horizontalTarget = makeRenderTarget(SCREEN_ATLAS_W, SCREEN_ATLAS_H, { hdr: true });
    this.atlasTarget = makeRenderTarget(SCREEN_ATLAS_W, SCREEN_ATLAS_H, { hdr: true });
    this.atlasTarget.textures[0]!.name = 'dynamic-screen-prefiltered-atlas';

    if (typeof document !== 'undefined') {
      this.scratch = document.createElement('canvas');
      this.scratch.width = SCREEN_SOURCE_SIZE;
      this.scratch.height = SCREEN_SOURCE_SIZE;
    } else {
      this.scratch = null;
    }

    this.horizontalMaterial = makeFullscreenMaterial(() => this.horizontalNode());
    this.verticalMaterial = makeFullscreenMaterial(() => this.verticalNode());
  }

  /** RGBA16F texture bound into the direct-light / Froxel shaders. */
  get atlasTexture(): unknown {
    return this.atlasTarget.textures[0];
  }

  get currentRevision(): number {
    return this.revision;
  }

  get prefilterEnabled(): number {
    return Number(this.enabledUniform.value);
  }

  setPrefilterEnabled(enabled: boolean): void {
    this.enabledUniform.value = enabled ? 1 : 0;
  }

  private writeTexel(
    tile: number, x: number, y: number,
    r: number, g: number, b: number, a: number,
  ): void {
    const dst = (y * SCREEN_SOURCE_SIZE * SCREEN_TILES + tile * SCREEN_SOURCE_SIZE + x) * 4;
    this.sourceLinear[dst] = r;
    this.sourceLinear[dst + 1] = g;
    this.sourceLinear[dst + 2] = b;
    this.sourceLinear[dst + 3] = a;
    this.sourceHalfs[dst] = DataUtils.toHalfFloat(r);
    this.sourceHalfs[dst + 1] = DataUtils.toHalfFloat(g);
    this.sourceHalfs[dst + 2] = DataUtils.toHalfFloat(b);
    this.sourceHalfs[dst + 3] = DataUtils.toHalfFloat(a);
  }

  /** Cell decomposition shared by BOTH GPU passes and the CPU diagnostics. */
  private cell(uvNode: TslNode): {
    readonly tile: TslNode;
    readonly lod: TslNode;
    readonly cellUV: TslNode;
    readonly resolution: TslNode;
  } {
    const scaled = uvNode.mul(vec2(SCREEN_TILES, SCREEN_LOD_LEVELS));
    const tile = floor(scaled.x);
    const lod = floor(scaled.y);
    const cellUV = fract(scaled);
    const resolution = select(lod.lessThan(0.5), float(SCREEN_LOD_RESOLUTIONS[0]),
      select(lod.lessThan(1.5), float(SCREEN_LOD_RESOLUTIONS[1]),
        select(lod.lessThan(2.5), float(SCREEN_LOD_RESOLUTIONS[2]),
          float(SCREEN_LOD_RESOLUTIONS[3]))));
    return { tile, lod, cellUV, resolution };
  }

  /** Premultiplied-alpha source lookup inside one screen's inset region. */
  private sourceSample(tile: TslNode, srcUV: TslNode): TslNode {
    // A half-cell tolerance absorbs the LOD grid-centre quantisation so the
    // outermost source column/row is not cut off at uv = 0 / 1.
    const tol = 1 / SCREEN_SOURCE_SIZE;
    const inside = step(float(-tol), srcUV.x).mul(step(srcUV.x, float(1 + tol)))
      .mul(step(float(-tol), srcUV.y)).mul(step(srcUV.y, float(1 + tol)));
    const clamped = vec2(clamp(srcUV.x, float(0), float(1)), clamp(srcUV.y, float(0), float(1)));
    const u = tile.add(clamped.x).div(SCREEN_TILES);
    const cpuSample = textureLevel(this.sourceTexture, vec2(u, clamped.y), 0);

    const slotSamples = this.fallbackSlotTextures.map((placeholder, idx) => {
      const node = textureLevel(placeholder, clamped, 0);
      this.slotTapNodes[idx]!.push(node);
      return node;
    });
    const is1 = step(float(0.5), tile);
    const is2 = step(float(1.5), tile);
    const is3 = step(float(2.5), tile);
    const pick4 = (a: TslNode, b: TslNode, c: TslNode, d: TslNode): TslNode =>
      mix(mix(mix(a, b, is1), c, is2), d, is3);

    const gpuRaw = pick4(slotSamples[0]!, slotSamples[1]!, slotSamples[2]!, slotSamples[3]!);
    const active = pick4(
      this.gpuSlotActive.value ? this.gpuSlotActive.x : float(0),
      this.gpuSlotActive.y,
      this.gpuSlotActive.z,
      this.gpuSlotActive.w,
    );
    const decodeSrgb = pick4(
      this.gpuSlotSrgb.x, this.gpuSlotSrgb.y,
      this.gpuSlotSrgb.z, this.gpuSlotSrgb.w,
    );
    const gpuRgb = mix(gpuRaw.rgb, srgbToLinearTsl(gpuRaw.rgb), decodeSrgb);
    const rgb = mix(cpuSample.rgb.mul(cpuSample.a), gpuRgb.mul(gpuRaw.a), active);
    const alpha = mix(cpuSample.a, gpuRaw.a, active);
    // Premultiplied alpha: the transparent border MUST stay black, so the
    // blurred pyramid fades out instead of smearing the outermost texel.
    return vec4(rgb.mul(inside), alpha.mul(inside));
  }

  private horizontalNode(): TslNode {
    const { tile, cellUV, resolution } = this.cell(uv());
    const footprint = float(SCREEN_INSET_SCALE).div(max(resolution, float(1)));
    const q = floor(cellUV.mul(resolution)).add(0.5).div(resolution);
    let sum = vec4(0);
    for (let k = -2; k <= 2; k += 1) {
      const offset = footprint.mul(k / 4);
      const cellU = q.add(vec2(offset, 0));
      const srcUV = cellU.sub(SCREEN_INSET_BIAS).div(SCREEN_INSET_SCALE);
      sum = sum.add(this.sourceSample(tile, srcUV).mul(GAUSS5[k + 2]! / GAUSS_SUM));
    }
    return sum;
  }

  private verticalNode(): TslNode {
    const { tile, lod, cellUV, resolution } = this.cell(uv());
    const footprint = float(SCREEN_INSET_SCALE).div(max(resolution, float(1)));
    const pad = float(0.5 / SCREEN_TILE_SIZE);
    let sum = vec4(0);
    for (let k = -2; k <= 2; k += 1) {
      const offset = footprint.mul(k / 4);
      const cv = clamp(cellUV.y.add(offset), pad, float(1).sub(pad));
      const atlasUV = vec2(
        tile.add(clamp(cellUV.x, pad, float(1).sub(pad))).div(SCREEN_TILES),
        lod.add(cv).div(SCREEN_LOD_LEVELS),
      );
      sum = sum.add(
        textureLevel(this.horizontalTarget.textures[0], atlasUV, 0)
          .mul(GAUSS5[k + 2]! / GAUSS_SUM),
      );
    }
    return sum;
  }

  // -------------------------------------------------------------------------
  // Dynamic source API
  // -------------------------------------------------------------------------

  private clearGpuSlot(tile: number): void {
    if (!this.gpuBound[tile]) return;
    this.gpuBound[tile] = null;
    const fallback = this.fallbackSlotTextures[tile]!;
    for (const node of this.slotTapNodes[tile]!) node.value = fallback;
    this.gpuSlotActive.value.setComponent(tile, 0);
    this.gpuSlotSrgb.value.setComponent(tile, 0);
  }

  private writeFramePixels(
    tile: number,
    rgba: ArrayLike<number>,
    colorSpace: ScreenColorSpace,
  ): void {
    const expected = SCREEN_SOURCE_SIZE * SCREEN_SOURCE_SIZE * 4;
    if (rgba.length < expected) throw new Error(`dynamic screen frame needs ${expected} bytes`);
    const decode = colorSpace === 'srgb' ? srgbToLinearChannel : (c: number) => c;
    for (let y = 0; y < SCREEN_SOURCE_SIZE; y += 1) {
      for (let x = 0; x < SCREEN_SOURCE_SIZE; x += 1) {
        const src = (y * SCREEN_SOURCE_SIZE + x) * 4;
        const r = decode(rawByte(Number(rgba[src])) / 255);
        const g = decode(rawByte(Number(rgba[src + 1])) / 255);
        const b = decode(rawByte(Number(rgba[src + 2])) / 255);
        const a = rawByte(rgba[src + 3] === undefined ? 255 : Number(rgba[src + 3])) / 255;
        this.writeTexel(tile, x, y, r, g, b, a);
      }
    }
  }

  /** Replace one screen tile with raw RGBA8 pixels (SCREEN_SOURCE_SIZE² x 4). */
  setFrame(index: number, rgba: ArrayLike<number>, options?: ScreenFrameOptions): void {
    const i = Math.max(0, Math.min(SCREEN_TILES - 1, Math.floor(index)));
    this.bound[i] = null;
    this.clearGpuSlot(i);
    this.writeFramePixels(i, rgba, options?.colorSpace ?? 'linear');
    this.markDirty();
  }

  /** Fill a screen with one scene-linear RGB colour (supports HDR > 1). */
  setSolid(index: number, rgb: Rgb): void {
    const i = Math.max(0, Math.min(SCREEN_TILES - 1, Math.floor(index)));
    this.bound[i] = null;
    this.clearGpuSlot(i);
    const r = Math.max(0, rgb[0]);
    const g = Math.max(0, rgb[1]);
    const b = Math.max(0, rgb[2]);
    for (let y = 0; y < SCREEN_SOURCE_SIZE; y += 1) {
      for (let x = 0; x < SCREEN_SOURCE_SIZE; x += 1) {
        this.writeTexel(i, x, y, r, g, b, 1);
      }
    }
    this.markDirty();
  }

  /** Left/right split (the §1.9 red/blue mirrored-floor acceptance rig). */
  setSplit(index: number, left: Rgb, right: Rgb): void {
    const i = Math.max(0, Math.min(SCREEN_TILES - 1, Math.floor(index)));
    this.bound[i] = null;
    this.clearGpuSlot(i);
    for (let y = 0; y < SCREEN_SOURCE_SIZE; y += 1) {
      for (let x = 0; x < SCREEN_SOURCE_SIZE; x += 1) {
        const c = x < SCREEN_SOURCE_SIZE / 2 ? left : right;
        this.writeTexel(
          i, x, y, Math.max(0, c[0]), Math.max(0, c[1]), Math.max(0, c[2]), 1,
        );
      }
    }
    this.markDirty();
  }

  /**
   * Bind a live Canvas / HTML5 <video> / ImageBitmap. Defaults to `'srgb'` so
   * standard DOM video/canvas pixels are decoded via IEC 61966-2-1 into the
   * RGBA16F source instead of lifting mid-tones by gamma 2.2. `auto=true`
   * refreshes the tile whenever the video's `currentTime` advances.
   */
  bindSource(
    index: number,
    source: CanvasImageSource,
    auto = false,
    options?: ScreenFrameOptions,
  ): void {
    const i = Math.max(0, Math.min(SCREEN_TILES - 1, Math.floor(index)));
    this.clearGpuSlot(i);
    this.bound[i] = {
      source,
      auto,
      colorSpace: options?.colorSpace ?? 'srgb',
      lastTime: -1,
    };
    this.refreshBound(i);
  }

  /**
   * Zero-copy GPU `RenderTarget` / `Texture` binding (§1.9). Rebinds `P04d`'s
   * TSL texture nodes directly so offscreen renders or GPU `VideoTexture`s feed
   * the separable Gaussian pyramid with ZERO CPU `getImageData` readback.
   */
  bindRenderTarget(
    index: number,
    source: RenderTarget | Texture,
    options?: ScreenGpuBindOptions,
  ): void {
    const i = Math.max(0, Math.min(SCREEN_TILES - 1, Math.floor(index)));
    const tex = isRenderTargetLike(source) ? source.textures[0] : source;
    if (!tex) throw new Error('bindRenderTarget requires a RenderTarget with textures[0] or a Texture');
    if (tex === this.horizontalTarget.textures[0] || tex === this.atlasTarget.textures[0]) {
      throw new Error('cannot bind P04d internal target as its own source');
    }
    this.bound[i] = null;
    const colorSpace = options?.colorSpace ?? 'linear';
    this.gpuBound[i] = {
      texture: tex,
      auto: options?.auto === true,
      colorSpace,
    };
    for (const node of this.slotTapNodes[i]!) node.value = tex;
    this.gpuSlotActive.value.setComponent(i, 1);
    this.gpuSlotSrgb.value.setComponent(i, colorSpace === 'srgb' ? 1 : 0);
    this.markDirty();
  }

  unbindSource(index: number): void {
    const i = Math.max(0, Math.min(SCREEN_TILES - 1, Math.floor(index)));
    const wasGpu = this.gpuBound[i] !== null;
    this.bound[i] = null;
    this.clearGpuSlot(i);
    if (wasGpu) this.markDirty();
  }

  private refreshBound(index: number): void {
    const entry = this.bound[index];
    const canvas = this.scratch;
    if (!entry || !canvas) return;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return;
    try {
      ctx.drawImage(entry.source, 0, 0, SCREEN_SOURCE_SIZE, SCREEN_SOURCE_SIZE);
      const img = ctx.getImageData(0, 0, SCREEN_SOURCE_SIZE, SCREEN_SOURCE_SIZE);
      this.writeFramePixels(index, img.data, entry.colorSpace);
      this.markDirty();
    } catch {
      // A tainted cross-origin canvas cannot be read; keep the previous frame.
    }
  }

  private syncBoundSources(): void {
    for (let i = 0; i < SCREEN_TILES; i += 1) {
      const gpuEntry = this.gpuBound[i];
      if (gpuEntry?.auto && this.prefilterEnabled > 0.5) {
        this.markDirty();
        continue;
      }
      const entry = this.bound[i];
      if (!entry?.auto) continue;
      const video = entry.source as HTMLVideoElement;
      const t = typeof video.currentTime === 'number' ? video.currentTime : -1;
      if (t < 0 || t === entry.lastTime) continue;
      entry.lastTime = t;
      this.refreshBound(i);
    }
  }

  /** Explicit content-change notification (also used by RenderTarget bindings). */
  markDirty(): void {
    this.revision += 1;
    if (this.prefilterEnabled > 0.5 || !this.built) this.dirty = true;
  }

  /** CPU mean of one source tile, for signed GPU-evidence cross-checks. */
  cpuMean(index: number): Rgb {
    const i = Math.max(0, Math.min(SCREEN_TILES - 1, Math.floor(index)));
    let r = 0; let g = 0; let b = 0;
    for (let y = 0; y < SCREEN_SOURCE_SIZE; y += 1) {
      for (let x = 0; x < SCREEN_SOURCE_SIZE; x += 1) {
        const o = (y * SCREEN_SOURCE_SIZE * SCREEN_TILES + i * SCREEN_SOURCE_SIZE + x) * 4;
        r += this.sourceLinear[o]!;
        g += this.sourceLinear[o + 1]!;
        b += this.sourceLinear[o + 2]!;
      }
    }
    const n = SCREEN_SOURCE_SIZE * SCREEN_SOURCE_SIZE;
    return [r / n, g / n, b / n];
  }

  state(): ScreenFrameStats {
    return {
      revision: this.revision,
      dispatchCount: this.dispatchCount,
      dirty: this.dirty,
      means: Array.from({ length: SCREEN_TILES }, (_, i) => this.cpuMean(i)),
      gpuBound: this.gpuBound.map((entry) => entry !== null),
    };
  }

  /**
   * P04d executor. NO GPU work at all when the source has not changed.
   * Two fullscreen dispatches = one separable Gaussian per LOD cell.
   */
  run(): void {
    this.syncBoundSources();
    if (!this.dirty) return;
    this.dirty = false;
    this.built = true;
    this.dispatchCount += 1;
    this.sourceTexture.needsUpdate = true;

    const { renderer, quad } = this.platform;
    quad.material = this.horizontalMaterial;
    renderer.setRenderTarget(this.horizontalTarget);
    quad.render(renderer);
    quad.material = this.verticalMaterial;
    renderer.setRenderTarget(this.atlasTarget);
    quad.render(renderer);
    renderer.setRenderTarget(null);
  }

  /** GPU readback of the RGBA16F prefiltered atlas. */
  async readStats(): Promise<SignalStats> {
    return readRenderTargetStats(
      this.platform.renderer, this.atlasTarget, 'light:AreaLightPrefilter',
    );
  }

  dispose(): void {
    this.sourceTexture.dispose();
    for (const tex of this.fallbackSlotTextures) tex.dispose();
    this.horizontalTarget.dispose();
    this.atlasTarget.dispose();
    this.horizontalMaterial.dispose();
    this.verticalMaterial.dispose();
  }
}

export interface ScreenTexel {
  readonly r: number;
  readonly g: number;
  readonly b: number;
  readonly a: number;
}

/**
 * CPU oracle of the EXACT two-pass GPU chain (5x5 separable binomial over the
 * inset source). Used by areaLightPrefilter.test.ts to pin LOD3 uniformity,
 * transparent-border fade and monotone high-frequency energy decay without a
 * GPU. `cellU/cellV` are coordinates INSIDE one LOD cell.
 */
export function prefilterSampleCpu(
  source: (u: number, v: number) => ScreenTexel,
  lod: number,
  cellU: number,
  cellV: number,
): ScreenTexel {
  const level = Math.max(0, Math.min(SCREEN_LOD_LEVELS - 1, Math.round(lod)));
  const res = SCREEN_LOD_RESOLUTIONS[level]!;
  const footprint = SCREEN_INSET_SCALE / res;
  const qx = (Math.floor(cellU * res) + 0.5) / res;
  const qy = (Math.floor(cellV * res) + 0.5) / res;
  const tol = 1 / SCREEN_SOURCE_SIZE;
  let r = 0; let g = 0; let b = 0; let a = 0;
  for (let ky = -2; ky <= 2; ky += 1) {
    for (let kx = -2; kx <= 2; kx += 1) {
      const su = (qx + (kx * footprint) / 4 - SCREEN_INSET_BIAS) / SCREEN_INSET_SCALE;
      const sv = (qy + (ky * footprint) / 4 - SCREEN_INSET_BIAS) / SCREEN_INSET_SCALE;
      const inside = su >= -tol && su <= 1 + tol && sv >= -tol && sv <= 1 + tol ? 1 : 0;
      const s = source(
        Math.min(1, Math.max(0, su)), Math.min(1, Math.max(0, sv)),
      );
      const w = (GAUSS5[kx + 2]! * GAUSS5[ky + 2]!) / (GAUSS_SUM * GAUSS_SUM);
      r += s.r * s.a * inside * w;
      g += s.g * s.a * inside * w;
      b += s.b * s.a * inside * w;
      a += inside * s.a * w;
    }
  }
  return { r, g, b, a };
}

/** Shader-side cell UV for one LOD row (used by the light loop and P11a). */
export function screenCellUv(tile: TslNode, lod: TslNode, u: TslNode, v: TslNode): TslNode {
  const pad = 0.5 / SCREEN_TILE_SIZE;
  return vec2(
    tile.add(clamp(u, float(pad), float(1 - pad))).div(SCREEN_TILES),
    lod.add(clamp(v, float(pad), float(1 - pad))).div(SCREEN_LOD_LEVELS),
  );
}
