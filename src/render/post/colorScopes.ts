/**
 * §13.5.1 — `P18b_ColorScopes`: Real-Time WebGPU Compute Color Scopes & IRE False Color.
 *
 * Pruned at ZERO GPU cost when `config.post.colorScopes === 'off'`.
 * When enabled (`'waveform' | 'parade' | 'histogram' | 'false_color' | 'all'`),
 * dispatches two lightweight Compute kernels (`clear` + `accumulate` over a
 * `256×144` dual-domain sampling grid) building:
 *  - `waveformBuf` (`256 cols × 128 vertical IRE bins × 4 channels [R, G, B, Luma]`):
 *    real GPU Luminance Waveform & 3-channel RGB Parade;
 *  - `histBuf` (`2 domains × 64 bins × 4 channels`):
 *    real **Dual-Domain Exposure Histogram** (Scene-Linear HDR `[-8..+8 EV]` with
 *    active Auto Exposure `[aeLowPercent, aeHighPercent]` trim markers + Display sRGB `[0..1]`);
 * and composites calibrated broadcast IRE graticules or cinema False Color IRE directly
 * onto the swapchain.
 */
import type { WebGPURenderer } from 'three/webgpu';
import {
  Fn,
  If,
  StorageBufferAttribute,
  abs,
  asComputeRenderer,
  atomicAdd,
  atomicStore,
  clamp,
  disposeStorageAttributes,
  dot,
  float,
  floor,
  instanceIndex,
  log2,
  makeFullscreenMaterial,
  max,
  mix,
  mod,
  select,
  step,
  storage,
  uint,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
  type TslNode,
  type TslStorageAttribute,
  type TslUniform,
} from '../../platform/three/tsl.js';
import type { RendererConfig } from '../../contracts/index.js';
import type { RenderSession } from '../session/RenderSession.js';
import type { LocalSignal } from '../graph/types.js';
import { AUTO_EXPOSURE_LOG2_RANGE, AUTO_EXPOSURE_MIN_LOG2 } from './postMath.js';

export type ColorScopesMode = RendererConfig['post']['colorScopes'];

export const SCOPE_COLS = 256;
export const SCOPE_ROWS = 128;
export const SCOPE_SAMPLE_W = 256;
export const SCOPE_SAMPLE_H = 144;
export const SCOPE_SAMPLES = SCOPE_SAMPLE_W * SCOPE_SAMPLE_H;
export const SCOPE_HIST_BINS = 64;
// Waveform buffer: [row][col][ch] where ch in {0:R, 1:G, 2:B, 3:Luma}
export const SCOPE_WAVEFORM_WORDS = SCOPE_COLS * SCOPE_ROWS * 4;
// Dual-domain histogram: domain 0 = Linear HDR (64*4), domain 1 = Display sRGB (64*4)
export const SCOPE_HIST_WORDS = 2 * SCOPE_HIST_BINS * 4;

export const COLOR_SCOPES_MODE_CODES: Readonly<Record<ColorScopesMode, number>> = {
  off: 0,
  waveform: 1,
  parade: 2,
  histogram: 3,
  false_color: 4,
  all: 5,
};

export interface ColorScopesGpuStats {
  readonly mode: ColorScopesMode;
  readonly dispatched: boolean;
  readonly totalSamples: number;
  readonly linearHistTotal: number;
  readonly displayHistTotal: number;
  readonly linearNonZeroBins: number;
  readonly displayNonZeroBins: number;
  readonly waveformNonZeroColumns: number;
  readonly waveformPeakDensity: number;
  readonly clippedHighlightPct: number;
  readonly crushedShadowPct: number;
  readonly aeLowNormX: number;
  readonly aeHighNormX: number;
  readonly linearLumaBins: readonly number[];
  readonly displayLumaBins: readonly number[];
}

export class ColorScopesSystem {
  private readonly waveformAttr: TslStorageAttribute;
  private readonly histAttr: TslStorageAttribute;
  private readonly scopeMetaAttr: TslStorageAttribute;
  private readonly clearWaveKernel: TslNode;
  private readonly clearHistKernel: TslNode;
  private readonly accumKernel: TslNode;
  private readonly aeBoundsKernel: TslNode;
  readonly overlayMaterial: ReturnType<typeof makeFullscreenMaterial>;

  readonly uniforms: {
    readonly modeCode: TslUniform<number>;
    readonly aeLowPercent: TslUniform<number>;
    readonly aeHighPercent: TslUniform<number>;
  };

  private lastMode: ColorScopesMode = 'off';
  private dispatched = false;

  constructor(
    session: RenderSession,
    displaySignal: LocalSignal,
    linearSignal: LocalSignal,
  ) {
    this.waveformAttr = new StorageBufferAttribute(SCOPE_WAVEFORM_WORDS, 1, Uint32Array) as TslStorageAttribute;
    this.histAttr = new StorageBufferAttribute(SCOPE_HIST_WORDS, 1, Uint32Array) as TslStorageAttribute;
    this.scopeMetaAttr = new StorageBufferAttribute(new Float32Array([0.1, 0.95, 0, 1]), 4, Float32Array) as TslStorageAttribute;

    this.uniforms = {
      modeCode: uniform(0),
      aeLowPercent: uniform(0.10),
      aeHighPercent: uniform(0.95),
    };

    const waveAtomic = storage(this.waveformAttr, 'uint', SCOPE_WAVEFORM_WORDS).toAtomic();
    const waveRead = storage(this.waveformAttr, 'uint', SCOPE_WAVEFORM_WORDS).toReadOnly();
    const histAtomic = storage(this.histAttr, 'uint', SCOPE_HIST_WORDS).toAtomic();
    const histRead = storage(this.histAttr, 'uint', SCOPE_HIST_WORDS).toReadOnly();
    const scopeMetaWrite = storage(this.scopeMetaAttr, 'vec4', 1);
    const scopeMetaRead = storage(this.scopeMetaAttr, 'vec4', 1).toReadOnly();

    this.clearWaveKernel = Fn(() => {
      If(instanceIndex.lessThan(uint(SCOPE_WAVEFORM_WORDS)), () => {
        atomicStore(waveAtomic.element(instanceIndex), uint(0));
      });
      return float(0);
    })().compute(SCOPE_WAVEFORM_WORDS, [256]);

    this.clearHistKernel = Fn(() => {
      If(instanceIndex.lessThan(uint(SCOPE_HIST_WORDS)), () => {
        atomicStore(histAtomic.element(instanceIndex), uint(0));
      });
      return float(0);
    })().compute(SCOPE_HIST_WORDS, [64]);

    this.accumKernel = Fn(() => {
      If(instanceIndex.lessThan(uint(SCOPE_SAMPLES)), () => {
        const idx = float(instanceIndex);
        const gx = mod(idx, float(SCOPE_SAMPLE_W));
        const gy = floor(idx.div(float(SCOPE_SAMPLE_W)));
        const sampleUV = vec2(gx.add(0.5).div(SCOPE_SAMPLE_W), gy.add(0.5).div(SCOPE_SAMPLE_H));

        // 1. Display-referred sample -> Waveform / RGB Parade + Display Histogram
        const disp = clamp(session.sampleSignalLevel(displaySignal, sampleUV, 0).rgb, vec3(0), vec3(1));
        const dLuma = clamp(dot(disp, vec3(0.2126, 0.7152, 0.0722)), float(0), float(1));
        const col = uint(clamp(floor(gx), float(0), float(SCOPE_COLS - 1)));

        const addWave = (val: TslNode, ch: number): void => {
          const row = uint(clamp(floor(val.mul(SCOPE_ROWS - 1).add(0.5)), float(0), float(SCOPE_ROWS - 1)));
          const wIdx = row.mul(uint(SCOPE_COLS)).add(col).mul(uint(4)).add(uint(ch));
          atomicAdd(waveAtomic.element(wIdx), uint(1));
        };
        addWave(disp.r, 0);
        addWave(disp.g, 1);
        addWave(disp.b, 2);
        addWave(dLuma, 3);

        const addDispHist = (val: TslNode, ch: number): void => {
          const b = uint(clamp(floor(val.mul(SCOPE_HIST_BINS - 1).add(0.5)), float(0), float(SCOPE_HIST_BINS - 1)));
          const hIdx = uint(SCOPE_HIST_BINS * 4).add(b.mul(uint(4))).add(uint(ch));
          atomicAdd(histAtomic.element(hIdx), uint(1));
        };
        addDispHist(disp.r, 0);
        addDispHist(disp.g, 1);
        addDispHist(disp.b, 2);
        addDispHist(dLuma, 3);

        // 2. Scene-Linear HDR sample -> Linear Log2 Exposure Histogram ([-8..+8 EV])
        const lin = max(session.sampleSignalLevel(linearSignal, sampleUV, 0).rgb, vec3(0));
        const lLuma = max(dot(lin, vec3(0.2126, 0.7152, 0.0722)), float(0));
        const toLogBin = (val: TslNode): TslNode => {
          const lv = log2(max(val, float(1e-4)));
          const norm = clamp(lv.sub(AUTO_EXPOSURE_MIN_LOG2).div(AUTO_EXPOSURE_LOG2_RANGE), float(0), float(1));
          return uint(clamp(floor(norm.mul(SCOPE_HIST_BINS - 1).add(0.5)), float(0), float(SCOPE_HIST_BINS - 1)));
        };
        atomicAdd(histAtomic.element(toLogBin(lin.r).mul(uint(4)).add(uint(0))), uint(1));
        atomicAdd(histAtomic.element(toLogBin(lin.g).mul(uint(4)).add(uint(1))), uint(1));
        atomicAdd(histAtomic.element(toLogBin(lin.b).mul(uint(4)).add(uint(2))), uint(1));
        atomicAdd(histAtomic.element(toLogBin(lLuma).mul(uint(4)).add(uint(3))), uint(1));
      });
      return float(0);
    })().compute(SCOPE_SAMPLES, [64]);

    // Walk the 64-bin linear luminance CDF to locate the true empirical X positions of [aeLowPercent, aeHighPercent]
    this.aeBoundsKernel = Fn(() => {
      If(instanceIndex.equal(uint(0)), () => {
        const total = float(0).toVar('scTotal');
        for (let b = 1; b < SCOPE_HIST_BINS; b += 1) {
          total.addAssign(float(histRead.element(uint(b * 4 + 3))));
        }
        const safeTotal = max(total, float(1));
        const loTarget = safeTotal.mul(clamp(this.uniforms.aeLowPercent, float(0), float(0.49)));
        const hiTarget = safeTotal.mul(clamp(this.uniforms.aeHighPercent, float(0.51), float(1.0)));
        const run = float(0).toVar('scRun');
        const loPos = float(0.1).toVar('scLo');
        const hiPos = float(0.95).toVar('scHi');
        const foundLo = float(0).toVar('scFoundLo');
        const foundHi = float(0).toVar('scFoundHi');
        for (let b = 1; b < SCOPE_HIST_BINS; b += 1) {
          const c = float(histRead.element(uint(b * 4 + 3)));
          run.addAssign(c);
          const xBin = float(b + 0.5).div(SCOPE_HIST_BINS);
          If(foundLo.lessThan(0.5).and(run.greaterThanEqual(loTarget)), () => {
            loPos.assign(xBin);
            foundLo.assign(float(1));
          });
          If(foundHi.lessThan(0.5).and(run.greaterThanEqual(hiTarget)), () => {
            hiPos.assign(xBin);
            foundHi.assign(float(1));
          });
        }
        scopeMetaWrite.element(uint(0)).assign(vec4(loPos, hiPos, total, float(1)));
      });
      return float(0);
    })().compute(1, [1]);

    // Broadcast cinema IRE False Color palette (0..100 IRE)
    const evalFalseColor = (ire: TslNode): TslNode => {
      let c = vec3(0.32, 0.05, 0.52); // 0–5 IRE: Purple (crushed black)
      c = select(ire.greaterThanEqual(0.05), vec3(0.05, 0.16, 0.78), c); // 5–15: Deep Blue
      c = select(ire.greaterThanEqual(0.15), vec3(0.08, 0.56, 0.74), c); // 15–35: Teal
      c = select(ire.greaterThanEqual(0.35), vec3(0.16, 0.78, 0.24), c); // 35–48: Green (18% middle gray)
      c = select(ire.greaterThanEqual(0.48), vec3(0.95, 0.58, 0.72), c); // 48–58: Pink (skin tone)
      c = select(ire.greaterThanEqual(0.58), vec3(0.68, 0.70, 0.72), c); // 58–80: Neutral Gray
      c = select(ire.greaterThanEqual(0.80), vec3(0.98, 0.86, 0.12), c); // 80–94: Yellow (high key)
      c = select(ire.greaterThanEqual(0.94), vec3(0.98, 0.12, 0.10), c); // 94–100: Red (clip warning)
      return c;
    };

    const drawWaveformPanel = (localUV: TslNode, isParade: TslNode): TslNode => {
      // WebGPU QuadMesh UV has y=0 at top, y=1 at bottom; flip so 0 IRE is bottom & 100 IRE is top!
      const yIre = float(1).sub(localUV.y);
      const yRow = uint(clamp(floor(yIre.mul(SCOPE_ROWS - 1)), float(0), float(SCOPE_ROWS - 1)));
      // Graticule at 25, 50, 75 IRE
      const grat = step(abs(yIre.sub(0.25)), float(0.008))
        .add(step(abs(yIre.sub(0.50)), float(0.008)))
        .add(step(abs(yIre.sub(0.75)), float(0.008)));
      const bg = vec3(0.04, 0.05, 0.07).add(vec3(0.14, 0.16, 0.20).mul(clamp(grat, float(0), float(1))));

      // Luma Waveform
      const wCol = uint(clamp(floor(localUV.x.mul(SCOPE_COLS - 1)), float(0), float(SCOPE_COLS - 1)));
      const lCount = float(waveRead.element(yRow.mul(uint(SCOPE_COLS)).add(wCol).mul(uint(4)).add(uint(3))));
      const lBright = clamp(log2(lCount.add(1)).div(4.5), float(0), float(1));
      const waveTrace = bg.add(vec3(0.25, 0.95, 0.55).mul(lBright));

      // 3-Column RGB Parade
      const band = floor(clamp(localUV.x.mul(3), float(0), float(2.999)));
      const subX = clamp(localUV.x.mul(3).sub(band), float(0), float(1));
      const pCol = uint(clamp(floor(subX.mul(SCOPE_COLS - 1)), float(0), float(SCOPE_COLS - 1)));
      const chIdx = uint(band);
      const pCount = float(waveRead.element(yRow.mul(uint(SCOPE_COLS)).add(pCol).mul(uint(4)).add(chIdx)));
      const pBright = clamp(log2(pCount.add(1)).div(4.5), float(0), float(1));
      const chColor = select(
        band.lessThan(0.5),
        vec3(1.0, 0.22, 0.18),
        select(band.lessThan(1.5), vec3(0.18, 0.98, 0.28), vec3(0.22, 0.52, 1.0)),
      );
      const sepLine = step(abs(localUV.x.sub(1 / 3)), float(0.004)).add(step(abs(localUV.x.sub(2 / 3)), float(0.004)));
      const paradeTrace = bg.add(chColor.mul(pBright)).add(vec3(0.2, 0.22, 0.28).mul(clamp(sepLine, float(0), float(1))));

      return select(isParade.greaterThan(0.5), paradeTrace, waveTrace);
    };

    const drawDualHistogramPanel = (localUV: TslNode): TslNode => {
      // Top half (localUV.y < 0.5) = Linear HDR Log2 Histogram (with AE [lowPct, highPct] cyan markers);
      // Bottom half (localUV.y >= 0.5) = Display sRGB Histogram; bars grow UPWARD from each half's bottom!
      const isLinearHalf = localUV.y.lessThan(0.5);
      const subYUp = select(
        isLinearHalf,
        float(1).sub(localUV.y.mul(2)),
        float(1).sub(localUV.y.sub(0.5).mul(2)),
      );
      const bin = uint(clamp(floor(localUV.x.mul(SCOPE_HIST_BINS - 1)), float(0), float(SCOPE_HIST_BINS - 1)));
      const baseOff = select(isLinearHalf, uint(0), uint(SCOPE_HIST_BINS * 4));

      const normH = (ch: number): TslNode => {
        const cnt = float(histRead.element(baseOff.add(bin.mul(uint(4))).add(uint(ch))));
        return clamp(log2(cnt.add(1)).div(11.5), float(0), float(1));
      };
      const hR = step(subYUp, normH(0));
      const hG = step(subYUp, normH(1));
      const hB = step(subYUp, normH(2));
      const hL = step(subYUp, normH(3));

      const bg = vec3(0.04, 0.05, 0.07);
      const bars = vec3(hR.mul(0.85), hG.mul(0.85), hB.mul(0.85)).add(vec3(0.25).mul(hL));
      const midSplit = step(abs(localUV.y.sub(0.5)), float(0.012));

      // Vertical cyan markers at the empirical CDF positions of Auto Exposure [aeLowPercent, aeHighPercent].
      // Use `mix` (not `add`) so markers remain razor-sharp bright cyan even across solid white bars!
      const aeBounds = scopeMetaRead.element(uint(0));
      const aeLoMark = step(abs(localUV.x.sub(aeBounds.x)), float(0.007)).mul(select(isLinearHalf, float(1), float(0)));
      const aeHiMark = step(abs(localUV.x.sub(aeBounds.y)), float(0.007)).mul(select(isLinearHalf, float(1), float(0)));
      const markerMask = clamp(aeLoMark.add(aeHiMark), float(0), float(1));
      const baseHist = clamp(bg.add(bars).add(vec3(0.28, 0.32, 0.40).mul(midSplit)), vec3(0), vec3(1));

      return mix(baseHist, vec3(0.05, 0.94, 1.0), markerMask.mul(0.92));
    };

    const u = this.uniforms;
    this.overlayMaterial = makeFullscreenMaterial(() => Fn(() => {
      const base = clamp(session.sampleSignal(displaySignal, uv()).rgb, vec3(0), vec3(1));
      const luma = clamp(dot(base, vec3(0.2126, 0.7152, 0.0722)), float(0), float(1));
      const m = u.modeCode;

      // Mode 4: False Color IRE + bottom calibrated legend strip (`uv().y > 0.955`)
      const inLegend = uv().y.greaterThan(0.955).and(uv().x.greaterThan(0.12)).and(uv().x.lessThan(0.88));
      const legendX = clamp(uv().x.sub(0.12).div(0.76), float(0), float(1));
      const fcImg = evalFalseColor(luma);
      const fcOut = select(inLegend, evalFalseColor(legendX), fcImg);

      // Single-panel overlay rect: bottom-right [0.58..0.98] x [0.64..0.97]
      const inSingle = uv().x.greaterThan(0.58).and(uv().x.lessThan(0.98))
        .and(uv().y.greaterThan(0.64)).and(uv().y.lessThan(0.97));
      const singleUV = clamp(
        vec2(uv().x.sub(0.58).div(0.40), uv().y.sub(0.64).div(0.33)),
        vec2(0),
        vec2(1),
      );
      const waveSingle = drawWaveformPanel(singleUV, float(0));
      const paradeSingle = drawWaveformPanel(singleUV, float(1));
      const histSingle = drawDualHistogramPanel(singleUV);

      // Mode 5 ('all'): 3 side-by-side panels across the bottom [0.02..0.98] x [0.68..0.97]
      const inStrip = uv().y.greaterThan(0.68).and(uv().y.lessThan(0.97))
        .and(uv().x.greaterThan(0.02)).and(uv().x.lessThan(0.98));
      const stripX = clamp(uv().x.sub(0.02).div(0.96), float(0), float(1));
      const stripY = clamp(uv().y.sub(0.68).div(0.29), float(0), float(1));
      const panelIdx = floor(clamp(stripX.mul(3), float(0), float(2.999)));
      const panelUV = vec2(clamp(stripX.mul(3).sub(panelIdx), float(0), float(1)), stripY);
      const allPanel = select(
        panelIdx.lessThan(0.5),
        drawWaveformPanel(panelUV, float(0)),
        select(
          panelIdx.lessThan(1.5),
          drawWaveformPanel(panelUV, float(1)),
          drawDualHistogramPanel(panelUV),
        ),
      );

      let outCol = base;
      outCol = select(m.greaterThan(0.5).and(m.lessThan(1.5)).and(inSingle), mix(base, waveSingle, float(0.88)), outCol);
      outCol = select(m.greaterThan(1.5).and(m.lessThan(2.5)).and(inSingle), mix(base, paradeSingle, float(0.88)), outCol);
      outCol = select(m.greaterThan(2.5).and(m.lessThan(3.5)).and(inSingle), mix(base, histSingle, float(0.88)), outCol);
      outCol = select(m.greaterThan(3.5).and(m.lessThan(4.5)), fcOut, outCol);
      outCol = select(m.greaterThan(4.5).and(inStrip), mix(base, allPanel, float(0.90)), outCol);
      return vec4(clamp(outCol, vec3(0), vec3(1)), 1);
    })());
  }

  syncConfig(post: RendererConfig['post']): void {
    this.lastMode = post.colorScopes;
    this.uniforms.modeCode.value = COLOR_SCOPES_MODE_CODES[post.colorScopes];
    this.uniforms.aeLowPercent.value = post.aeLowPercent;
    this.uniforms.aeHighPercent.value = post.aeHighPercent;
  }

  execute(session: RenderSession, post: RendererConfig['post']): void {
    this.syncConfig(post);
    const renderer = session.platform.renderer;
    const gpu = asComputeRenderer(renderer);
    gpu.compute(this.clearWaveKernel);
    gpu.compute(this.clearHistKernel);
    gpu.compute(this.accumKernel);
    gpu.compute(this.aeBoundsKernel);
    this.dispatched = true;

    session.platform.quad.material = this.overlayMaterial;
    renderer.setRenderTarget(null);
    session.platform.quad.render(renderer);
  }

  async readStats(renderer: WebGPURenderer): Promise<ColorScopesGpuStats> {
    if (!this.dispatched) {
      return {
        mode: this.lastMode,
        dispatched: false,
        totalSamples: 0,
        linearHistTotal: 0,
        displayHistTotal: 0,
        linearNonZeroBins: 0,
        displayNonZeroBins: 0,
        waveformNonZeroColumns: 0,
        waveformPeakDensity: 0,
        clippedHighlightPct: 0,
        crushedShadowPct: 0,
        aeLowNormX: 0.1,
        aeHighNormX: 0.95,
        linearLumaBins: new Array<number>(SCOPE_HIST_BINS).fill(0),
        displayLumaBins: new Array<number>(SCOPE_HIST_BINS).fill(0),
      };
    }
    const gpu = asComputeRenderer(renderer);
    const [rawWave, rawHist, rawMeta] = await Promise.all([
      gpu.getArrayBufferAsync(this.waveformAttr).then((b) => new Uint32Array(b)),
      gpu.getArrayBufferAsync(this.histAttr).then((b) => new Uint32Array(b)),
      gpu.getArrayBufferAsync(this.scopeMetaAttr).then((b) => new Float32Array(b)),
    ]);

    const linearLumaBins: number[] = [];
    const displayLumaBins: number[] = [];
    let linearHistTotal = 0;
    let displayHistTotal = 0;
    let linearNonZeroBins = 0;
    let displayNonZeroBins = 0;
    for (let b = 0; b < SCOPE_HIST_BINS; b += 1) {
      const lv = rawHist[b * 4 + 3] ?? 0;
      const dv = rawHist[(SCOPE_HIST_BINS + b) * 4 + 3] ?? 0;
      linearLumaBins.push(lv);
      displayLumaBins.push(dv);
      linearHistTotal += lv;
      displayHistTotal += dv;
      if (lv > 0) linearNonZeroBins += 1;
      if (dv > 0) displayNonZeroBins += 1;
    }

    let clippedCount = 0;
    let crushedCount = 0;
    for (let b = SCOPE_HIST_BINS - 3; b < SCOPE_HIST_BINS; b += 1) {
      clippedCount += displayLumaBins[b] ?? 0;
    }
    for (let b = 0; b < 3; b += 1) {
      crushedCount += displayLumaBins[b] ?? 0;
    }

    let waveformNonZeroColumns = 0;
    let waveformPeakDensity = 0;
    for (let col = 0; col < SCOPE_COLS; col += 1) {
      let colSum = 0;
      for (let row = 0; row < SCOPE_ROWS; row += 1) {
        const v = rawWave[(row * SCOPE_COLS + col) * 4 + 3] ?? 0;
        colSum += v;
        if (v > waveformPeakDensity) waveformPeakDensity = v;
      }
      if (colSum > 0) waveformNonZeroColumns += 1;
    }

    return {
      mode: this.lastMode,
      dispatched: this.dispatched,
      totalSamples: SCOPE_SAMPLES,
      linearHistTotal,
      displayHistTotal,
      linearNonZeroBins,
      displayNonZeroBins,
      waveformNonZeroColumns,
      waveformPeakDensity,
      clippedHighlightPct: displayHistTotal > 0 ? (clippedCount / displayHistTotal) * 100 : 0,
      crushedShadowPct: displayHistTotal > 0 ? (crushedCount / displayHistTotal) * 100 : 0,
      aeLowNormX: rawMeta[0] ?? 0.1,
      aeHighNormX: rawMeta[1] ?? 0.95,
      linearLumaBins,
      displayLumaBins,
    };
  }

  dispose(renderer?: WebGPURenderer): void {
    this.overlayMaterial.dispose();
    disposeStorageAttributes(renderer, [this.waveformAttr, this.histAttr, this.scopeMetaAttr]);
  }
}
