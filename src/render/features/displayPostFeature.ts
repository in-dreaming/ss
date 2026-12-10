/**
 * §13.4 & §13.5.1 — Domain C Display-Referred Post-Processing Feature
 * (`P17a_Sharpen`, `P17b_Smaa`, `P17c_LensOptics`, `P17d_Stylized`,
 *  `P17e_DisplayFinish`, and `P18b_ColorScopes`).
 *
 * Strictly executes in `stage: 'display_post'` / `colorDomain: 'display_referred'`
 * AFTER the single Domain B Output Transform (`P17_Present`), never feeding back
 * into Domain A or upstream radiance signals.
 *
 * When ALL Domain C features & Color Scopes are disabled (e.g. `DEFAULT_RENDERER_CONFIG`
 * or `scientificNeutral`), ALL 6 passes are pruned to ZERO GPU cost and `P17_Present`
 * outputs directly to the swapchain (`null`).
 */
import { Vector3 } from 'three/webgpu';
import {
  Fn,
  If,
  abs,
  atan,
  clamp,
  cos,
  dot,
  float,
  floor,
  fract,
  length,
  makeFullscreenMaterial,
  max,
  min,
  mix,
  mod,
  pow,
  select,
  sin,
  sqrt,
  step,
  texture,
  textureLevel,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
  type TslNode,
  type TslTextureNode,
} from '../../platform/three/tsl.js';
import { makeRenderTarget } from '../../platform/three/createPlatform.js';
import type { FrameContext, LocalSignal, PassExecutor, RenderPassSpec, SignalFallbackPolicy } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import { octDecode, unpackG1MetaTsl } from '../materials/octNormal.js';
import {
  SMAA_AREATEX_MAX_DISTANCE,
  createSmaaAreaTexture,
  createSmaaSearchTexture,
} from '../post/smaaLuts.js';
import { ColorScopesSystem, type ColorScopesGpuStats } from '../post/colorScopes.js';
import { POST_AUTO_EXPOSURE_SIGNAL, POST_HDR_SIGNAL } from './postProcessFeature.js';
import { makePassSpec, type RenderFeature } from './types.js';

export const POST_DISPLAY_LDR_SIGNAL: LocalSignal = 'post:DisplayLDR';
export const POST_SHARPEN_SIGNAL: LocalSignal = 'post:SharpenLDR';
export const POST_SMAA_SIGNAL: LocalSignal = 'post:SmaaLDR';
export const POST_OPTICS_SIGNAL: LocalSignal = 'post:OpticsLDR';
export const POST_STYLIZED_SIGNAL: LocalSignal = 'post:StylizedLDR';
export const POST_FINAL_DISPLAY_SIGNAL: LocalSignal = 'post:FinalDisplayLDR';

export const DISPLAY_POST_LOCAL_SIGNALS: readonly LocalSignal[] = [
  POST_DISPLAY_LDR_SIGNAL,
  POST_SHARPEN_SIGNAL,
  POST_SMAA_SIGNAL,
  POST_OPTICS_SIGNAL,
  POST_STYLIZED_SIGNAL,
  POST_FINAL_DISPLAY_SIGNAL,
];

export const DISPLAY_POST_SIGNAL_FALLBACKS: Readonly<Record<string, SignalFallbackPolicy>> = {
  [POST_DISPLAY_LDR_SIGNAL]: 'zero',
  [POST_SHARPEN_SIGNAL]: { passthrough: POST_DISPLAY_LDR_SIGNAL },
  [POST_SMAA_SIGNAL]: { passthrough: POST_SHARPEN_SIGNAL },
  [POST_OPTICS_SIGNAL]: { passthrough: POST_SMAA_SIGNAL },
  [POST_STYLIZED_SIGNAL]: { passthrough: POST_OPTICS_SIGNAL },
  [POST_FINAL_DISPLAY_SIGNAL]: { passthrough: POST_STYLIZED_SIGNAL },
};

const ANY_OPTICS_CONDITION: RenderPassSpec['condition'] = {
  kind: 'anyOf',
  conditions: [
    { kind: 'flag', path: 'post.lensDistortion', equals: true },
    { kind: 'flag', path: 'post.chromaticAberration', equals: true },
  ],
};

const ANY_STYLIZED_CONDITION: RenderPassSpec['condition'] = {
  kind: 'anyOf',
  conditions: [
    { kind: 'flag', path: 'post.outline', equals: true },
    { kind: 'flag', path: 'post.kuwahara', equals: true },
    { kind: 'flag', path: 'post.retro', equals: true },
  ],
};

/** P17e runs whenever ANY Domain C imaging effect is active (presenting to swapchain or FinalDisplayLDR). */
const ANY_DISPLAY_IMAGE_POST_CONDITION: RenderPassSpec['condition'] = {
  kind: 'anyOf',
  conditions: [
    { kind: 'flag', path: 'post.sharpen', equals: true },
    { kind: 'flag', path: 'post.smaa', equals: true },
    { kind: 'flag', path: 'post.lensDistortion', equals: true },
    { kind: 'flag', path: 'post.chromaticAberration', equals: true },
    { kind: 'flag', path: 'post.outline', equals: true },
    { kind: 'flag', path: 'post.kuwahara', equals: true },
    { kind: 'flag', path: 'post.retro', equals: true },
    { kind: 'flag', path: 'post.vignette', equals: true },
    { kind: 'flag', path: 'post.filmGrain', equals: true },
    { kind: 'flag', path: 'post.dithering', equals: true },
  ],
};

export function buildDisplayPostPassSpecs(_includeGBufferOutline = true): readonly RenderPassSpec[] {
  return [
    makePassSpec(
      'P17a_Sharpen',
      'P17a Sharpen · AMD FidelityFX CAS/RCAS 5-tap contrast-adaptive sharpening (Domain C)',
      'display_post',
      'M5',
      [POST_DISPLAY_LDR_SIGNAL],
      [POST_SHARPEN_SIGNAL],
      'post',
      {
        extent: 'display',
        colorDomain: 'display_referred',
        requiresFeatures: ['post_cas_sharpen'],
        condition: { kind: 'flag', path: 'post.sharpen', equals: true },
      },
    ),
    makePassSpec(
      'P17b_Smaa',
      'P17b SMAA 1x · 3-pass Luma/Depth Edge Detect -> AreaTex/SearchTex Blend Weights -> Neighborhood Blend',
      'display_post',
      'M5',
      [POST_SHARPEN_SIGNAL],
      [POST_SMAA_SIGNAL],
      'post',
      {
        extent: 'display',
        colorDomain: 'display_referred',
        optionalReads: ['GBufferDepth'],
        requiresFeatures: ['post_smaa_1x'],
        condition: { kind: 'flag', path: 'post.smaa', equals: true },
      },
    ),
    makePassSpec(
      'P17c_LensOptics',
      'P17c LensOptics · Brown-Conrady distortion (auto-zoom) + 5-step continuous spectral Chromatic Aberration',
      'display_post',
      'M5',
      [POST_SMAA_SIGNAL],
      [POST_OPTICS_SIGNAL],
      'post',
      {
        extent: 'display',
        colorDomain: 'display_referred',
        requiresFeatures: ['post_lens_optics_film'],
        condition: ANY_OPTICS_CONDITION,
      },
    ),
    makePassSpec(
      'P17d_Stylized',
      'P17d Stylized · Depth/OctNormal/MaterialId Sobel Outline + Anisotropic Kuwahara + Ordered-Dither CRT Retro',
      'display_post',
      'M5',
      [POST_OPTICS_SIGNAL],
      [POST_STYLIZED_SIGNAL],
      'post',
      {
        extent: 'display',
        colorDomain: 'display_referred',
        optionalReads: ['GBufferDepth', 'VelocityBuffer'],
        requiresFeatures: ['post_stylized_filters'],
        condition: ANY_STYLIZED_CONDITION,
      },
    ),
    makePassSpec(
      'P17e_DisplayFinish',
      'P17e DisplayFinish · Physical cos^4 Vignette + Deterministic Silver-Halide Film Grain + Triangular Blue-Noise Dither',
      'display_post',
      'M5',
      [POST_STYLIZED_SIGNAL],
      [POST_FINAL_DISPLAY_SIGNAL],
      'post',
      {
        extent: 'display',
        colorDomain: 'display_referred',
        condition: ANY_DISPLAY_IMAGE_POST_CONDITION,
      },
    ),
    makePassSpec(
      'P18b_ColorScopes',
      'P18b ColorScopes · WebGPU Compute RGB Parade / Waveform / Dual-Domain Exposure Histogram & IRE False Color',
      'display_post',
      'M5',
      [POST_FINAL_DISPLAY_SIGNAL, 'FinalHDR'],
      [],
      'post',
      {
        extent: 'display',
        colorDomain: 'display_referred',
        optionalReads: [POST_HDR_SIGNAL, POST_AUTO_EXPOSURE_SIGNAL],
        requiresFeatures: ['post_gpu_color_scopes'],
        condition: { kind: 'notEquals', path: 'post.colorScopes', value: 'off' },
      },
    ),
  ];
}

export const DISPLAY_POST_PASS_SPECS: readonly RenderPassSpec[] = buildDisplayPostPassSpecs(true);

export interface DisplayPostFeature extends RenderFeature {
  readColorScopesStats(): Promise<ColorScopesGpuStats>;
}

export function createDisplayPostFeature(
  session: RenderSession,
  includeGBufferOutline = true,
): DisplayPostFeature {
  // Display-tier Domain C targets (RGBA16F keeps precision across CAS/SMAA/Optics until final dither)
  session.ensureLocalSignalTarget(POST_DISPLAY_LDR_SIGNAL, 'display', { hdr: true });
  session.ensureLocalSignalTarget(POST_SHARPEN_SIGNAL, 'display', { hdr: true });
  session.ensureLocalSignalTarget(POST_SMAA_SIGNAL, 'display', { hdr: true });
  session.ensureLocalSignalTarget(POST_OPTICS_SIGNAL, 'display', { hdr: true });
  session.ensureLocalSignalTarget(POST_STYLIZED_SIGNAL, 'display', { hdr: true });
  session.ensureLocalSignalTarget(POST_FINAL_DISPLAY_SIGNAL, 'display', { hdr: true });

  const [dispW, dispH] = session.resolutionTiers.physicalDisplaySize;
  const smaaEdgesRT = makeRenderTarget(dispW, dispH, { hdr: false });
  const smaaWeightsRT = makeRenderTarget(dispW, dispH, { hdr: false });
  // Temporal outline stabilization targets (display-tier RGBA16F ping-pong; executed
  // ONLY inside P17d_Stylized when `outline && taa && !deterministicCapture`).
  const outlineRawRT = makeRenderTarget(dispW, dispH, { hdr: true });
  const outlineHistRTs = [
    makeRenderTarget(dispW, dispH, { hdr: true }),
    makeRenderTarget(dispW, dispH, { hdr: true }),
  ] as const;
  let outlineHistReadIdx = 0;
  let outlineHistoryValidFlag = false;
  let prevOutlineKey = '';
  const smaaAreaTex = createSmaaAreaTexture();
  const smaaSearchTex = createSmaaSearchTexture();
  const colorScopes = new ColorScopesSystem(session, POST_FINAL_DISPLAY_SIGNAL, POST_HDR_SIGNAL);

  session.onResize(() => {
    const [dw, dh] = session.resolutionTiers.physicalDisplaySize;
    smaaEdgesRT.setSize(dw, dh);
    smaaWeightsRT.setSize(dw, dh);
    outlineRawRT.setSize(dw, dh);
    outlineHistRTs[0].setSize(dw, dh);
    outlineHistRTs[1].setSize(dw, dh);
    outlineHistoryValidFlag = false;
  });

  session.onResetHistory(() => {
    outlineHistoryValidFlag = false;
  });

  const u = {
    sharpenStrength: uniform(0.5),
    smaaEdgeThreshold: uniform(0.08),
    smaaDepthEdge: uniform(1),
    distortionOn: uniform(0),
    distortionK1: uniform(0.15),
    distortionK2: uniform(0.03),
    distortionAutoZoom: uniform(1),
    caOn: uniform(0),
    caStrength: uniform(0.45),
    outlineOn: uniform(0),
    outlineStrength: uniform(0.85),
    outlineColor: uniform(new Vector3(0.06, 0.07, 0.09)),
    outlineDepthThresh: uniform(0.06),
    outlineNormalThresh: uniform(0.35),
    outlineTemporalOn: uniform(0),
    outlineHistoryValid: uniform(0),
    gbufferOutlineAvailable: uniform(includeGBufferOutline ? 1 : 0),
    kuwaharaOn: uniform(0),
    kuwaharaRadius: uniform(3),
    retroOn: uniform(0),
    retroLevels: uniform(8),
    retroScanlines: uniform(0.35),
    retroPixelSize: uniform(2),
    vignetteOn: uniform(0),
    vignetteIntensity: uniform(0.45),
    vignettePhysical: uniform(1),
    vignetteSmoothness: uniform(0.55),
    grainOn: uniform(0),
    grainIntensity: uniform(0.06),
    grainSize: uniform(1.2),
    ditherOn: uniform(0),
  };

  let cachedExecutors: ReadonlyMap<string, PassExecutor<RenderSession>> | null = null;

  return {
    id: 'display_post',
    passes: buildDisplayPostPassSpecs(includeGBufferOutline),
    update(ctx: FrameContext<RenderSession>): void {
      const p = ctx.config.post;
      const hasGBuffer = ctx.compiledGraph?.passes.some(
        (pass) => pass.id === 'P02_GBuffer' || pass.id === 'V02_VisibilityResolve',
      ) ?? includeGBufferOutline;
      const liveTaaJitter = p.taa && !session.deterministicCapture;
      if (ctx.history.resetReason !== null) {
        outlineHistoryValidFlag = false;
      }
      const outlineKey = `${p.outline}|${p.outlineDepthThreshold}|${p.outlineNormalThreshold}|${liveTaaJitter}|${hasGBuffer}`;
      if (outlineKey !== prevOutlineKey) {
        outlineHistoryValidFlag = false;
        prevOutlineKey = outlineKey;
      }
      u.gbufferOutlineAvailable.value = hasGBuffer ? 1 : 0;
      u.sharpenStrength.value = p.sharpenStrength;
      u.smaaEdgeThreshold.value = p.smaaEdgeThreshold;
      // Avoid injecting single-frame jittered depth discontinuities into SMAA when TAA jitter is active.
      u.smaaDepthEdge.value = (p.smaaDepthEdge && !liveTaaJitter) ? 1 : 0;
      u.distortionOn.value = p.lensDistortion ? 1 : 0;
      u.distortionK1.value = p.lensDistortionK1;
      u.distortionK2.value = p.lensDistortionK2;
      u.distortionAutoZoom.value = p.lensDistortionAutoZoom ? 1 : 0;
      u.caOn.value = p.chromaticAberration ? 1 : 0;
      u.caStrength.value = p.chromaticAberrationStrength;
      u.outlineOn.value = p.outline ? 1 : 0;
      u.outlineStrength.value = p.outlineStrength;
      u.outlineColor.value.set(p.outlineColor[0], p.outlineColor[1], p.outlineColor[2]);
      u.outlineDepthThresh.value = p.outlineDepthThreshold;
      u.outlineNormalThresh.value = p.outlineNormalThreshold;
      u.outlineTemporalOn.value = (p.outline && liveTaaJitter) ? 1 : 0;
      u.outlineHistoryValid.value = outlineHistoryValidFlag ? 1 : 0;
      u.kuwaharaOn.value = p.kuwahara ? 1 : 0;
      u.kuwaharaRadius.value = p.kuwaharaRadius;
      u.retroOn.value = p.retro ? 1 : 0;
      u.retroLevels.value = p.retroColorLevels;
      u.retroScanlines.value = p.retroScanlines;
      u.retroPixelSize.value = p.retroPixelSize;
      u.vignetteOn.value = p.vignette ? 1 : 0;
      u.vignetteIntensity.value = p.vignetteIntensity;
      u.vignettePhysical.value = p.vignettePhysicalCos4 ? 1 : 0;
      u.vignetteSmoothness.value = p.vignetteSmoothness;
      u.grainOn.value = p.filmGrain ? 1 : 0;
      u.grainIntensity.value = p.filmGrainIntensity;
      u.grainSize.value = p.filmGrainSize;
      u.ditherOn.value = p.dithering ? 1 : 0;
      colorScopes.syncConfig(p);
    },
    readColorScopesStats(): Promise<ColorScopesGpuStats> {
      return colorScopes.readStats(session.platform.renderer);
    },
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      if (cachedExecutors) return cachedExecutors;
      const executors = new Map<string, PassExecutor<RenderSession>>();
      const f = session.frameUniforms;
      const invDisp = (): TslNode => vec2(1, 1).div(max(f.displayResolution, vec2(1, 1)));
      const invRender = (): TslNode => vec2(1, 1).div(max(f.resolution, vec2(1, 1)));
      const displayToGbufUV = (dispUV: TslNode): TslNode => vec2(
        float(0.5).add(dispUV.x.sub(0.5).mul(f.guardScale.x)),
        float(0.5).add(dispUV.y.sub(0.5).mul(f.guardScale.y)),
      );
      const luma = (c: TslNode): TslNode => dot(c, vec3(0.2126, 0.7152, 0.0722));
      const bypassForDiagnostics = (ctx: FrameContext<RenderSession>): boolean =>
        ctx.debugSignal !== null
        || ctx.config.lighting.clusterHeatmap
        || session.splitState.enabled.value > 0.5;

      // =====================================================================
      // §13.4.1 P17a_Sharpen — AMD FidelityFX CAS / RCAS (Zero Ringing Halos)
      // =====================================================================
      const casMat = makeFullscreenMaterial(() => Fn(() => {
        const px = invDisp();
        const c = clamp(session.sampleSignalLevel(POST_DISPLAY_LDR_SIGNAL, uv(), 0).rgb, vec3(0), vec3(1));
        const n = clamp(session.sampleSignalLevel(POST_DISPLAY_LDR_SIGNAL, clamp(uv().add(vec2(0, px.y)), vec2(0.0005), vec2(0.9995)), 0).rgb, vec3(0), vec3(1));
        const s = clamp(session.sampleSignalLevel(POST_DISPLAY_LDR_SIGNAL, clamp(uv().sub(vec2(0, px.y)), vec2(0.0005), vec2(0.9995)), 0).rgb, vec3(0), vec3(1));
        const e = clamp(session.sampleSignalLevel(POST_DISPLAY_LDR_SIGNAL, clamp(uv().add(vec2(px.x, 0)), vec2(0.0005), vec2(0.9995)), 0).rgb, vec3(0), vec3(1));
        const w = clamp(session.sampleSignalLevel(POST_DISPLAY_LDR_SIGNAL, clamp(uv().sub(vec2(px.x, 0)), vec2(0.0005), vec2(0.9995)), 0).rgb, vec3(0), vec3(1));

        const lC = luma(c);
        const lN = luma(n);
        const lS = luma(s);
        const lE = luma(e);
        const lW = luma(w);
        const minL = min(lC, min(min(lN, lS), min(lE, lW)));
        const maxL = max(lC, max(max(lN, lS), max(lE, lW)));
        const dMin = min(minL, float(1).sub(maxL));
        const amp = sqrt(clamp(dMin.div(max(maxL, float(1e-4))), float(0), float(1)));
        const peak = float(-0.125).sub(u.sharpenStrength.mul(0.075));
        const lobe = amp.mul(peak);
        const rawSharp = c.add(n.add(s).add(e).add(w).mul(lobe)).div(float(1).add(lobe.mul(4)));

        // Strict per-channel neighborhood clamp guarantees ZERO ringing halos!
        const minRgb = min(c, min(min(n, s), min(e, w)));
        const maxRgb = max(c, max(max(n, s), max(e, w)));
        return vec4(clamp(rawSharp, minRgb, maxRgb), 1);
      })());

      executors.set('P17a_Sharpen', (ctx) => {
        if (bypassForDiagnostics(ctx)) return;
        session.platform.quad.material = casMat;
        session.platform.renderer.setRenderTarget(session.pool.current(POST_SHARPEN_SIGNAL));
        session.platform.quad.render(session.platform.renderer);
      });

      // =====================================================================
      // §13.4.2 P17b_Smaa — Full 3-Pass SMAA 1x (Luma/Color+Depth -> AreaTex/SearchTex -> Blend)
      // =====================================================================
      const smaaEdgeMat = makeFullscreenMaterial(() => Fn(() => {
        const px = invDisp();
        const c = session.sampleSignalLevel(POST_SHARPEN_SIGNAL, uv(), 0).rgb;
        const cL = session.sampleSignalLevel(POST_SHARPEN_SIGNAL, clamp(uv().sub(vec2(px.x, 0)), vec2(0.0005), vec2(0.9995)), 0).rgb;
        const cT = session.sampleSignalLevel(POST_SHARPEN_SIGNAL, clamp(uv().sub(vec2(0, px.y)), vec2(0.0005), vec2(0.9995)), 0).rgb;
        const cR = session.sampleSignalLevel(POST_SHARPEN_SIGNAL, clamp(uv().add(vec2(px.x, 0)), vec2(0.0005), vec2(0.9995)), 0).rgb;
        const cB = session.sampleSignalLevel(POST_SHARPEN_SIGNAL, clamp(uv().add(vec2(0, px.y)), vec2(0.0005), vec2(0.9995)), 0).rgb;

        const maxCh = (d: TslNode): TslNode => max(d.r, max(d.g, d.b));
        const dL = max(abs(luma(c).sub(luma(cL))), maxCh(abs(c.sub(cL))).mul(0.85));
        const dT = max(abs(luma(c).sub(luma(cT))), maxCh(abs(c.sub(cT))).mul(0.85));
        const dR = max(abs(luma(c).sub(luma(cR))), maxCh(abs(c.sub(cR))).mul(0.85));
        const dB = max(abs(luma(c).sub(luma(cB))), maxCh(abs(c.sub(cB))).mul(0.85));

        const localMax = max(max(dL, dT), max(dR, dB));
        let edgeH = step(u.smaaEdgeThreshold, dL).mul(step(localMax.mul(0.5), dL));
        let edgeV = step(u.smaaEdgeThreshold, dT).mul(step(localMax.mul(0.5), dT));

        // Optional 1x sceneDepth discontinuity edge augmentation (guard-band aligned)
        const gUv = displayToGbufUV(uv());
        const gPx = invRender();
        const zC = textureLevel(session.sceneDepth.textures[0]!, gUv, 0).r;
        const zL = textureLevel(session.sceneDepth.textures[0]!, clamp(gUv.sub(vec2(gPx.x, 0)), vec2(0.0005), vec2(0.9995)), 0).r;
        const zT = textureLevel(session.sceneDepth.textures[0]!, clamp(gUv.sub(vec2(0, gPx.y)), vec2(0.0005), vec2(0.9995)), 0).r;
        const dzL = step(float(0.02), abs(zC.sub(zL)).div(max(zC, float(0.05)))).mul(u.smaaDepthEdge);
        const dzT = step(float(0.02), abs(zC.sub(zT)).div(max(zC, float(0.05)))).mul(u.smaaDepthEdge);
        edgeH = max(edgeH, dzL);
        edgeV = max(edgeV, dzT);

        return vec4(edgeH, edgeV, 0, 1);
      })());

      const smaaWeightMat = makeFullscreenMaterial(() => Fn(() => {
        const px = invDisp();
        const edgeTex = smaaEdgesRT.textures[0]!;
        const e = textureLevel(edgeTex, uv(), 0).rg;
        const weights = vec4(0, 0, 0, 0).toVar('smaaW');

        const lookupArea = (d1: TslNode, d2: TslNode, e1: TslNode, e2: TslNode): TslNode => {
          const s1 = clamp(sqrt(max(d1, float(0)).div(SMAA_AREATEX_MAX_DISTANCE)), float(0), float(1));
          const s2 = clamp(sqrt(max(d2, float(0)).div(SMAA_AREATEX_MAX_DISTANCE)), float(0), float(1));
          const tileX = clamp(floor(e1.add(0.5)), float(0), float(4));
          const tileY = clamp(floor(e2.add(0.5)), float(0), float(4));
          const uArea = tileX.mul(16).add(s1.mul(15)).add(0.5).div(80);
          const vArea = tileY.mul(16).add(s2.mul(15)).add(0.5).div(80);
          // AreaTex stores area*2 in [0,1]; multiply by 0.5 back to exact [0, 0.5] sub-pixel blend
          return textureLevel(smaaAreaTex, vec2(uArea, vArea), 0).rg.mul(0.5);
        };

        const searchEndDelta = (eA: TslNode, eB: TslNode, rightHalf: number): TslNode => {
          const sx = clamp(eA, float(0), float(1)).mul(32).add(rightHalf * 33).add(0.5).div(66);
          const sy = clamp(eB, float(0), float(1)).mul(32).add(0.5).div(33);
          return textureLevel(smaaSearchTex, vec2(sx, sy), 0).r.mul(2);
        };

        // Horizontal edge (e.g > 0.5): search left & right up to 16 px
        If(e.y.greaterThan(0.5), () => {
          const dLeft = float(0).toVar('smaaDL');
          const dRight = float(0).toVar('smaaDR');
          const activeL = float(1).toVar('smaaActL');
          const activeR = float(1).toVar('smaaActR');
          for (let stepIdx = 1; stepIdx <= 8; stepIdx += 1) {
            const pL = clamp(uv().sub(vec2(px.x.mul(stepIdx * 2 - 0.5), 0)), vec2(0.0005), vec2(0.9995));
            const sL = textureLevel(edgeTex, pL, 0).g;
            const contL = step(float(0.825), sL).mul(activeL);
            dLeft.addAssign(contL.mul(2));
            activeL.assign(contL);

            const pR = clamp(uv().add(vec2(px.x.mul(stepIdx * 2 - 0.5), 0)), vec2(0.0005), vec2(0.9995));
            const sR = textureLevel(edgeTex, pR, 0).g;
            const contR = step(float(0.825), sR).mul(activeR);
            dRight.addAssign(contR.mul(2));
            activeR.assign(contR);
          }
          // Refine exact single-pixel endpoint via SearchTex using two consecutive same-axis (.g) taps
          // immediately beyond the last confirmed 2-pixel bilinear step (dLeft / dRight).
          const eNearL = textureLevel(edgeTex, clamp(uv().sub(vec2(px.x.mul(dLeft.add(1)), 0)), vec2(0.0005), vec2(0.9995)), 0).g;
          const eFarL = textureLevel(edgeTex, clamp(uv().sub(vec2(px.x.mul(dLeft.add(2)), 0)), vec2(0.0005), vec2(0.9995)), 0).g;
          const eNearR = textureLevel(edgeTex, clamp(uv().add(vec2(px.x.mul(dRight.add(1)), 0)), vec2(0.0005), vec2(0.9995)), 0).g;
          const eFarR = textureLevel(edgeTex, clamp(uv().add(vec2(px.x.mul(dRight.add(2)), 0)), vec2(0.0005), vec2(0.9995)), 0).g;
          const fineL = searchEndDelta(eNearL, eFarL, 0);
          const fineR = searchEndDelta(eNearR, eFarR, 1);
          const totalL = min(dLeft.add(fineL), float(SMAA_AREATEX_MAX_DISTANCE));
          const totalR = min(dRight.add(fineR), float(SMAA_AREATEX_MAX_DISTANCE));

          // Compute exact refined segment endpoints AFTER adding SearchTex refinement deltas
          const leftEndUV = clamp(uv().sub(vec2(px.x.mul(totalL), 0)), vec2(0.0005), vec2(0.9995));
          const rightEndUV = clamp(uv().add(vec2(px.x.mul(totalR.add(1)), 0)), vec2(0.0005), vec2(0.9995));

          // Sample crossing vertical edges (.r = left pixel border) above & below the horizontal edge
          const cLTop = textureLevel(edgeTex, clamp(leftEndUV.sub(vec2(0, px.y)), vec2(0.0005), vec2(0.9995)), 0).r;
          const cLBot = textureLevel(edgeTex, leftEndUV, 0).r;
          const cRTop = textureLevel(edgeTex, clamp(rightEndUV.sub(vec2(0, px.y)), vec2(0.0005), vec2(0.9995)), 0).r;
          const cRBot = textureLevel(edgeTex, rightEndUV, 0).r;
          const e1Code = step(float(0.5), cLTop).add(step(float(0.5), cLBot).mul(3));
          const e2Code = step(float(0.5), cRTop).add(step(float(0.5), cRBot).mul(3));
          const areaH = lookupArea(totalL, totalR, e1Code, e2Code);
          weights.x.assign(areaH.x);
          weights.y.assign(areaH.y);
        });

        // Vertical edge (e.r > 0.5): search up & down up to 16 px
        If(e.x.greaterThan(0.5), () => {
          const dUp = float(0).toVar('smaaDU');
          const dDown = float(0).toVar('smaaDD');
          const activeU = float(1).toVar('smaaActU');
          const activeD = float(1).toVar('smaaActD');
          for (let stepIdx = 1; stepIdx <= 8; stepIdx += 1) {
            const pU = clamp(uv().sub(vec2(0, px.y.mul(stepIdx * 2 - 0.5))), vec2(0.0005), vec2(0.9995));
            const sU = textureLevel(edgeTex, pU, 0).r;
            const contU = step(float(0.825), sU).mul(activeU);
            dUp.addAssign(contU.mul(2));
            activeU.assign(contU);

            const pD = clamp(uv().add(vec2(0, px.y.mul(stepIdx * 2 - 0.5))), vec2(0.0005), vec2(0.9995));
            const sD = textureLevel(edgeTex, pD, 0).r;
            const contD = step(float(0.825), sD).mul(activeD);
            dDown.addAssign(contD.mul(2));
            activeD.assign(contD);
          }
          // Refine exact single-pixel endpoint via SearchTex using two consecutive same-axis (.r) taps
          const eNearU = textureLevel(edgeTex, clamp(uv().sub(vec2(0, px.y.mul(dUp.add(1)))), vec2(0.0005), vec2(0.9995)), 0).r;
          const eFarU = textureLevel(edgeTex, clamp(uv().sub(vec2(0, px.y.mul(dUp.add(2)))), vec2(0.0005), vec2(0.9995)), 0).r;
          const eNearD = textureLevel(edgeTex, clamp(uv().add(vec2(0, px.y.mul(dDown.add(1)))), vec2(0.0005), vec2(0.9995)), 0).r;
          const eFarD = textureLevel(edgeTex, clamp(uv().add(vec2(0, px.y.mul(dDown.add(2)))), vec2(0.0005), vec2(0.9995)), 0).r;
          const fineU = searchEndDelta(eNearU, eFarU, 0);
          const fineD = searchEndDelta(eNearD, eFarD, 1);
          const totalU = min(dUp.add(fineU), float(SMAA_AREATEX_MAX_DISTANCE));
          const totalD = min(dDown.add(fineD), float(SMAA_AREATEX_MAX_DISTANCE));

          // Compute exact refined segment endpoints AFTER adding SearchTex refinement deltas
          const upEndUV = clamp(uv().sub(vec2(0, px.y.mul(totalU))), vec2(0.0005), vec2(0.9995));
          const downEndUV = clamp(uv().add(vec2(0, px.y.mul(totalD.add(1)))), vec2(0.0005), vec2(0.9995));

          // Sample crossing horizontal edges (.g = top pixel border) left & right of the vertical edge
          const cULeft = textureLevel(edgeTex, clamp(upEndUV.sub(vec2(px.x, 0)), vec2(0.0005), vec2(0.9995)), 0).g;
          const cURight = textureLevel(edgeTex, upEndUV, 0).g;
          const cDLeft = textureLevel(edgeTex, clamp(downEndUV.sub(vec2(px.x, 0)), vec2(0.0005), vec2(0.9995)), 0).g;
          const cDRight = textureLevel(edgeTex, downEndUV, 0).g;
          const e1Code = step(float(0.5), cULeft).add(step(float(0.5), cURight).mul(3));
          const e2Code = step(float(0.5), cDLeft).add(step(float(0.5), cDRight).mul(3));
          const areaV = lookupArea(totalU, totalD, e1Code, e2Code);
          weights.z.assign(areaV.x);
          weights.w.assign(areaV.y);
        });

        return weights;
      })());

      const smaaBlendMat = makeFullscreenMaterial(() => Fn(() => {
        const px = invDisp();
        const wTex = smaaWeightsRT.textures[0]!;
        const wC = textureLevel(wTex, uv(), 0);
        // weights = [aTop (extends -y into pixel above), aBot (extends +y into self),
        //            aLeft (extends -x into pixel to left), aRight (extends +x into self)]
        // So pixel (x, y) pulls from:
        //   +x (right neighbor):  neighbor(x+1, y).z (aLeft)
        //   +y (bottom neighbor): neighbor(x, y+1).x (aTop)
        //   -x (left neighbor):   self.w (aRight)
        //   -y (top neighbor):    self.y (aBot)
        const wRight = textureLevel(wTex, clamp(uv().add(vec2(px.x, 0)), vec2(0.0005), vec2(0.9995)), 0).z;
        const wBottom = textureLevel(wTex, clamp(uv().add(vec2(0, px.y)), vec2(0.0005), vec2(0.9995)), 0).x;

        // Combine [right (+x), bottom (+y), left (-x), top (-y)] neighborhood blend weights
        const a = vec4(wRight, wBottom, wC.w, wC.y);
        const maxW = max(max(a.x, a.y), max(a.z, a.w));
        const centerCol = session.sampleSignalLevel(POST_SHARPEN_SIGNAL, uv(), 0).rgb;

        const isHoriz = max(a.x, a.z).greaterThan(max(a.y, a.w));
        const blendH = vec2(a.x, a.z);
        const blendV = vec2(a.y, a.w);
        const bw = select(isHoriz, blendH, blendV);
        const bwSum = max(bw.x.add(bw.y), float(1e-4));
        const normW = bw.div(bwSum);
        const axis = select(isHoriz, vec2(px.x, 0), vec2(0, px.y));
        const colPos = session.sampleSignalLevel(POST_SHARPEN_SIGNAL, clamp(uv().add(axis.mul(bw.x)), vec2(0.0005), vec2(0.9995)), 0).rgb;
        const colNeg = session.sampleSignalLevel(POST_SHARPEN_SIGNAL, clamp(uv().sub(axis.mul(bw.y)), vec2(0.0005), vec2(0.9995)), 0).rgb;
        const blended = colPos.mul(normW.x).add(colNeg.mul(normW.y));

        return vec4(select(maxW.greaterThan(1e-4), blended, centerCol), 1);
      })());

      executors.set('P17b_Smaa', (ctx) => {
        if (bypassForDiagnostics(ctx)) return;
        const renderer = session.platform.renderer;
        const quad = session.platform.quad;
        quad.material = smaaEdgeMat;
        renderer.setRenderTarget(smaaEdgesRT);
        quad.render(renderer);

        quad.material = smaaWeightMat;
        renderer.setRenderTarget(smaaWeightsRT);
        quad.render(renderer);

        quad.material = smaaBlendMat;
        renderer.setRenderTarget(session.pool.current(POST_SMAA_SIGNAL));
        quad.render(renderer);
      });

      // =====================================================================
      // §13.4.3 P17c_LensOptics — Brown-Conrady Distortion (Auto-Zoom) + 5-Step Spectral CA
      // =====================================================================
      const warpDistortionUV = (coord: TslNode): TslNode => {
        const p = coord.mul(2).sub(1);
        const cornerScale = float(1).add(u.distortionK1.mul(2)).add(u.distortionK2.mul(4));
        const edgeScale = float(1).add(u.distortionK1).add(u.distortionK2);
        const maxExpand = max(float(1), max(cornerScale, edgeScale));
        const zoom = select(u.distortionAutoZoom.greaterThan(0.5), float(1).div(maxExpand), float(1));
        const pZoom = p.mul(zoom);
        const r2 = dot(pZoom, pZoom);
        const distFactor = float(1).add(u.distortionK1.mul(r2)).add(u.distortionK2.mul(r2).mul(r2));
        const distUV = pZoom.mul(distFactor).mul(0.5).add(0.5);
        return select(u.distortionOn.greaterThan(0.5), distUV, coord);
      };

      const opticsMat = makeFullscreenMaterial(() => Fn(() => {
        const baseUV = warpDistortionUV(uv());
        const inBounds = baseUV.x.greaterThanEqual(0).and(baseUV.x.lessThanEqual(1))
          .and(baseUV.y.greaterThanEqual(0)).and(baseUV.y.lessThanEqual(1));

        // 5-step continuous spectral Chromatic Aberration (Red -> Yellow -> Green -> Cyan -> Blue)
        // Exact white-preserving spectral weights summing to [1, 1, 1]:
        const radial = baseUV.sub(vec2(0.5, 0.5));
        const caVec = radial.mul(dot(radial, radial)).mul(u.caStrength).mul(0.055).mul(u.caOn);
        const s0 = session.sampleSignalLevel(POST_SMAA_SIGNAL, clamp(baseUV.add(caVec.mul(1.0)), vec2(0.0005), vec2(0.9995)), 0).rgb;
        const s1 = session.sampleSignalLevel(POST_SMAA_SIGNAL, clamp(baseUV.add(caVec.mul(0.5)), vec2(0.0005), vec2(0.9995)), 0).rgb;
        const s2 = session.sampleSignalLevel(POST_SMAA_SIGNAL, clamp(baseUV, vec2(0.0005), vec2(0.9995)), 0).rgb;
        const s3 = session.sampleSignalLevel(POST_SMAA_SIGNAL, clamp(baseUV.sub(caVec.mul(0.5)), vec2(0.0005), vec2(0.9995)), 0).rgb;
        const s4 = session.sampleSignalLevel(POST_SMAA_SIGNAL, clamp(baseUV.sub(caVec.mul(1.0)), vec2(0.0005), vec2(0.9995)), 0).rgb;
        const spectral = vec3(
          s0.r.mul(1.0).add(s1.r.mul(0.5)).div(1.5),
          s1.g.mul(0.5).add(s2.g.mul(1.0)).add(s3.g.mul(0.5)).div(2.0),
          s3.b.mul(0.5).add(s4.b.mul(1.0)).div(1.5),
        );
        const col = select(u.caOn.greaterThan(0.5), spectral, s2);
        return vec4(select(inBounds, clamp(col, vec3(0), vec3(1)), vec3(0)), 1);
      })());

      executors.set('P17c_LensOptics', (ctx) => {
        if (bypassForDiagnostics(ctx)) return;
        session.platform.quad.material = opticsMat;
        session.platform.renderer.setRenderTarget(session.pool.current(POST_OPTICS_SIGNAL));
        session.platform.quad.render(session.platform.renderer);
      });

      // =====================================================================
      // §13.4.5 P17d_Stylized — Depth+OctNormal+MaterialId Outline / Anisotropic Kuwahara / Retro
      // =====================================================================
      const computeRawOutlineSample = (dispUV: TslNode): {
        readonly rawEdge: TslNode;
        readonly viewZ: TslNode;
        readonly hasGeom: TslNode;
      } => {
        // Apply the same Brown-Conrady auto-zoom UV warp when lensDistortion is active so
        // GBuffer outlines align pixel-for-pixel with the distorted color image from P17c.
        const gUv = clamp(displayToGbufUV(warpDistortionUV(dispUV)), vec2(0.001), vec2(0.999));
        const gPx = invRender();
        const depthTex = session.sceneDepth.textures[0]!;
        const g1Tex = session.gbuffer.textures[1]!;

        const sdC = textureLevel(depthTex, gUv, 0);
        const zC = sdC.r;
        const zL = textureLevel(depthTex, clamp(gUv.sub(vec2(gPx.x, 0)), vec2(0.001), vec2(0.999)), 0).r;
        const zR = textureLevel(depthTex, clamp(gUv.add(vec2(gPx.x, 0)), vec2(0.001), vec2(0.999)), 0).r;
        const zU = textureLevel(depthTex, clamp(gUv.sub(vec2(0, gPx.y)), vec2(0.001), vec2(0.999)), 0).r;
        const zD = textureLevel(depthTex, clamp(gUv.add(vec2(0, gPx.y)), vec2(0.001), vec2(0.999)), 0).r;
        const depthGrad = max(abs(zR.sub(zL)), abs(zD.sub(zU))).div(max(zC, float(0.05)));
        const depthEdge = clamp(
          depthGrad.sub(u.outlineDepthThresh).div(max(u.outlineDepthThresh, float(0.01))),
          float(0),
          float(1),
        );

        const g1C = textureLevel(g1Tex, gUv, 0);
        const g1R = textureLevel(g1Tex, clamp(gUv.add(vec2(gPx.x, 0)), vec2(0.001), vec2(0.999)), 0);
        const g1D = textureLevel(g1Tex, clamp(gUv.add(vec2(0, gPx.y)), vec2(0.001), vec2(0.999)), 0);
        const nC = octDecode(g1C.rg);
        const nR = octDecode(g1R.rg);
        const nD = octDecode(g1D.rg);
        const normGrad = max(length(nC.sub(nR)), length(nC.sub(nD)));
        const normEdge = clamp(
          normGrad.sub(u.outlineNormalThresh).div(max(u.outlineNormalThresh, float(0.05))),
          float(0),
          float(1),
        ).mul(u.gbufferOutlineAvailable);

        // Exact 11-bit MaterialId discontinuity outline (gated when pipeline has no GBuffer)
        const idC = unpackG1MetaTsl(g1C.a).materialId;
        const idR = unpackG1MetaTsl(g1R.a).materialId;
        const idD = unpackG1MetaTsl(g1D.a).materialId;
        const matEdge = max(
          step(float(0.5), abs(idC.sub(idR))),
          step(float(0.5), abs(idC.sub(idD))),
        ).mul(0.85).mul(u.gbufferOutlineAvailable);

        const hasGeom = clamp(sdC.a.mul(100000), float(0), float(1));
        const rawEdge = clamp(max(max(depthEdge, normEdge), matEdge), float(0), float(1)).mul(hasGeom);
        return { rawEdge, viewZ: sdC.g, hasGeom };
      };

      // Subpass A (TAA active only): rasterize instantaneous raw outline mask + linear viewZ.
      const outlineRawMat = makeFullscreenMaterial(() => Fn(() => {
        const s = computeRawOutlineSample(uv());
        return vec4(s.rawEdge, s.viewZ, s.hasGeom, 1);
      })());

      // Subpass B (TAA active only): velocity-reprojected, 3×3 neighborhood-clamped temporal
      // outline accumulator — eliminates ±0.5 px Halton jitter and sub-pixel anti-aliases lines.
      const OUTLINE_3X3: readonly (readonly [number, number])[] = [
        [-1, -1], [0, -1], [1, -1],
        [-1,  0], [0,  0], [1,  0],
        [-1,  1], [0,  1], [1,  1],
      ];
      const makeOutlineTemporalMat = (histReadTex: (typeof outlineHistRTs)[0]['textures'][0]) =>
        makeFullscreenMaterial(() => Fn(() => {
          const px = invDisp();
          const rawTex = outlineRawRT.textures[0]!;
          const rawCenter = textureLevel(rawTex, uv(), 0);
          const rawEdge = rawCenter.r;

          // 3×3 min/max edge clamp (zero ghosting behind moving edges) + closest-depth velocity dilation
          const minEdge = float(1).toVar('olMinE');
          const maxEdge = float(0).toVar('olMaxE');
          const maxGeom = float(0).toVar('olMaxG');
          const bestZ = float(1e6).toVar('olBestZ');
          const bestDispUV = uv().toVar('olBestUV');
          for (const [ox, oy] of OUTLINE_3X3) {
            const tapUV = clamp(uv().add(vec2(ox, oy).mul(px)), vec2(0.0005), vec2(0.9995));
            const tap = textureLevel(rawTex, tapUV, 0);
            minEdge.assign(min(minEdge, tap.r));
            maxEdge.assign(max(maxEdge, tap.r));
            maxGeom.assign(max(maxGeom, tap.b));
            const tapValid = tap.b.greaterThan(0.5).and(tap.g.greaterThan(0.001)).and(tap.g.lessThan(bestZ));
            If(tapValid, () => {
              bestZ.assign(tap.g);
              bestDispUV.assign(tapUV);
            });
          }

          const velGbufUV = clamp(displayToGbufUV(bestDispUV), vec2(0.0005), vec2(0.9995));
          const velSample = session.pool.has('VelocityBuffer')
            ? session.sampleSignalLevel('VelocityBuffer', velGbufUV, 0)
            : vec4(0, 0, 0, 1);
          const velDisplay = velSample.rg.div(max(f.guardScale, vec2(0.05, 0.05)));
          const velReactive = clamp(velSample.b, float(0), float(1));

          const rawHistUV = uv().sub(velDisplay);
          const inBounds = step(0, rawHistUV.x).mul(step(rawHistUV.x, 1))
            .mul(step(0, rawHistUV.y)).mul(step(rawHistUV.y, 1));
          const histUV = clamp(rawHistUV, vec2(0.0005), vec2(0.9995));

          const histTexNode = textureLevel(histReadTex!, histUV, 0);
          const histEdge = clamp(histTexNode.r, float(0), float(1));
          const prevCount = max(histTexNode.g, float(0));

          const speedPx = length(velDisplay.mul(f.displayResolution));
          const camSpeedPx = length(f.cameraMotionUV.mul(f.displayResolution));
          const effectiveSpeedPx = max(speedPx, camSpeedPx);
          const isOpenSky = float(1).sub(clamp(maxGeom, float(0), float(1)));
          const isValid = u.outlineHistoryValid.mul(inBounds);
          const moveBlend = clamp(
            effectiveSpeedPx.mul(8.0).add(velReactive.mul(4.0)).add(isOpenSky),
            float(0),
            float(1),
          );
          const motionFactor = clamp(effectiveSpeedPx.mul(0.25).add(velReactive), float(0), float(1));
          // Apply full 3×3 anti-ghosting clamp under any motion/reactive event or open sky, while
          // letting strictly stationary sub-pixel-thin edges retain smooth 16-phase Halton coverage.
          const clampedHistEdge = mix(histEdge, clamp(histEdge, minEdge, maxEdge), moveBlend);
          const maxCap = mix(float(48.0), mix(float(5.0), float(1.5), motionFactor), moveBlend);
          const nextCount = select(isValid.greaterThan(0.5), min(prevCount.add(1), maxCap), float(1.0));
          const alpha = float(1.0).div(max(nextCount, float(1.0)));
          const resolvedEdge = mix(clampedHistEdge, rawEdge, alpha);

          return vec4(clamp(resolvedEdge, float(0), float(1)), nextCount, 0, 1);
        })());
      const outlineTemporalMats = [
        makeOutlineTemporalMat(outlineHistRTs[0].textures[0]!),
        makeOutlineTemporalMat(outlineHistRTs[1].textures[0]!),
      ] as const;

      const outlineResolvedNode: TslTextureNode = textureLevel(outlineHistRTs[0].textures[0]!, uv(), 0);

      const stylizedMat = makeFullscreenMaterial(() => Fn(() => {
        const px = invDisp();
        const base = clamp(session.sampleSignalLevel(POST_OPTICS_SIGNAL, uv(), 0).rgb, vec3(0), vec3(1));
        const col = base.toVar('styCol');

        // 1. Anisotropic Structure-Tensor Kuwahara Painterly Filter (when enabled)
        If(u.kuwaharaOn.greaterThan(0.5), () => {
          // Local 3×3 Sobel Structure Tensor for dominant edge orientation
          const lTL = luma(session.sampleSignalLevel(POST_OPTICS_SIGNAL, clamp(uv().add(vec2(-1, -1).mul(px)), vec2(0.001), vec2(0.999)), 0).rgb);
          const lT  = luma(session.sampleSignalLevel(POST_OPTICS_SIGNAL, clamp(uv().add(vec2( 0, -1).mul(px)), vec2(0.001), vec2(0.999)), 0).rgb);
          const lTR = luma(session.sampleSignalLevel(POST_OPTICS_SIGNAL, clamp(uv().add(vec2( 1, -1).mul(px)), vec2(0.001), vec2(0.999)), 0).rgb);
          const lL  = luma(session.sampleSignalLevel(POST_OPTICS_SIGNAL, clamp(uv().add(vec2(-1,  0).mul(px)), vec2(0.001), vec2(0.999)), 0).rgb);
          const lR  = luma(session.sampleSignalLevel(POST_OPTICS_SIGNAL, clamp(uv().add(vec2( 1,  0).mul(px)), vec2(0.001), vec2(0.999)), 0).rgb);
          const lBL = luma(session.sampleSignalLevel(POST_OPTICS_SIGNAL, clamp(uv().add(vec2(-1,  1).mul(px)), vec2(0.001), vec2(0.999)), 0).rgb);
          const lB  = luma(session.sampleSignalLevel(POST_OPTICS_SIGNAL, clamp(uv().add(vec2( 0,  1).mul(px)), vec2(0.001), vec2(0.999)), 0).rgb);
          const lBR = luma(session.sampleSignalLevel(POST_OPTICS_SIGNAL, clamp(uv().add(vec2( 1,  1).mul(px)), vec2(0.001), vec2(0.999)), 0).rgb);

          const gx = lTR.add(lR.mul(2)).add(lBR).sub(lTL.add(lL.mul(2)).add(lBL));
          const gy = lBL.add(lB.mul(2)).add(lBR).sub(lTL.add(lT.mul(2)).add(lTR));
          const jxx = gx.mul(gx);
          const jyy = gy.mul(gy);
          const jxy = gx.mul(gy);
          const phi = atan(jxy.mul(2), jxx.sub(jyy).add(1e-5)).mul(0.5);
          const cosP = cos(phi);
          const sinP = sin(phi);
          const radScale = u.kuwaharaRadius.mul(0.5);

          // 4 oriented quadrants aligned with edge tangent; inverse-variance weighted painterly blend
          const kNum = vec3(0).toVar('kuwNum');
          const kDen = float(0).toVar('kuwDen');
          const quadrants = [
            [-1, -1], [1, -1], [-1, 1], [1, 1],
          ] as const;
          for (const [qx, qy] of quadrants) {
            const mSum = vec3(0).toVar();
            const m2Sum = vec3(0).toVar();
            for (const oy of [0.35, 1.0, 1.65] as const) {
              for (const ox of [0.35, 1.0, 1.65] as const) {
                // Elongate along tangent (anisotropic brushstroke)
                const lx = float(qx * ox).mul(radScale).mul(1.25);
                const ly = float(qy * oy).mul(radScale).mul(0.8);
                const rot = vec2(lx.mul(cosP).sub(ly.mul(sinP)), lx.mul(sinP).add(ly.mul(cosP)));
                const tapUV = clamp(uv().add(rot.mul(px)), vec2(0.001), vec2(0.999));
                const sCol = clamp(session.sampleSignalLevel(POST_OPTICS_SIGNAL, tapUV, 0).rgb, vec3(0), vec3(1));
                mSum.addAssign(sCol);
                m2Sum.addAssign(sCol.mul(sCol));
              }
            }
            const mean = mSum.div(9);
            const variance = max(m2Sum.div(9).sub(mean.mul(mean)), vec3(0));
            const sigma2 = variance.r.add(variance.g).add(variance.b);
            const wq = float(1).div(float(1).add(pow(sigma2.mul(180), float(2))));
            kNum.addAssign(mean.mul(wq));
            kDen.addAssign(wq);
          }
          col.assign(kNum.div(max(kDen, float(1e-5))));
        });

        // 2. Depth + OctNormal + MaterialId Sobel/Roberts Outline (temporally stabilized under TAA)
        If(u.outlineOn.greaterThan(0.5), () => {
          const edgeVal = select(
            u.outlineTemporalOn.greaterThan(0.5),
            clamp(outlineResolvedNode.r, float(0), float(1)),
            computeRawOutlineSample(uv()).rawEdge,
          );
          const edgeMask = clamp(edgeVal.mul(u.outlineStrength), float(0), float(1));
          col.assign(mix(col, u.outlineColor, edgeMask));
        });

        // 3. Retro Pixelation + 4×4 Bayer Ordered Dither + CRT Scanlines (when enabled)
        If(u.retroOn.greaterThan(0.5), () => {
          const pSize = max(u.retroPixelSize, float(1));
          const pixCoord = floor(uv().mul(f.displayResolution).div(pSize));
          const quantUV = clamp(pixCoord.add(0.5).mul(pSize).div(max(f.displayResolution, vec2(1, 1))), vec2(0.001), vec2(0.999));
          const srcRet = select(
            pSize.greaterThan(1.5).and(u.kuwaharaOn.lessThan(0.5)).and(u.outlineOn.lessThan(0.5)),
            clamp(session.sampleSignalLevel(POST_OPTICS_SIGNAL, quantUV, 0).rgb, vec3(0), vec3(1)),
            col,
          );
          // 4×4 Bayer matrix ordered threshold in [0, 1)
          const bx = mod(pixCoord.x, float(4));
          const by = mod(pixCoord.y, float(4));
          const b0 = mod(bx, float(2)).mul(2).add(mod(by, float(2)));
          const b1 = floor(bx.div(2)).mul(2).add(floor(by.div(2)));
          // Standard recursive Bayer approximation (exact 16 distinct ranks in [0..15]/16)
          const bayerVal = select(b0.equal(0), float(0), select(b0.equal(1), float(12), select(b0.equal(2), float(8), float(4))))
            .add(select(b1.equal(0), float(0), select(b1.equal(1), float(3), select(b1.equal(2), float(2), float(1)))))
            .add(0.5)
            .div(16);

          const levels = max(u.retroLevels, float(2));
          const dithered = floor(clamp(srcRet.mul(levels).add(bayerVal.sub(0.5)), vec3(0), vec3(levels.sub(1e-4)))).div(levels.sub(1));
          // Soft horizontal CRT scanlines
          const scanWave = sin(uv().y.mul(f.displayResolution.y).mul(Math.PI)).mul(0.5).add(0.5);
          const scanMod = mix(float(1), float(0.65).add(scanWave.mul(0.35)), u.retroScanlines);
          col.assign(clamp(dithered.mul(scanMod), vec3(0), vec3(1)));
        });

        return vec4(clamp(col, vec3(0), vec3(1)), 1);
      })());

      executors.set('P17d_Stylized', (ctx) => {
        if (bypassForDiagnostics(ctx)) return;
        const renderer = session.platform.renderer;
        const quad = session.platform.quad;
        if (u.outlineOn.value > 0.5 && u.outlineTemporalOn.value > 0.5) {
          quad.material = outlineRawMat;
          renderer.setRenderTarget(outlineRawRT);
          quad.render(renderer);

          const writeIdx = 1 - outlineHistReadIdx;
          const writeRT = outlineHistRTs[writeIdx]!;
          quad.material = outlineTemporalMats[outlineHistReadIdx]!;
          renderer.setRenderTarget(writeRT);
          quad.render(renderer);

          outlineHistReadIdx = writeIdx;
          outlineHistoryValidFlag = true;
          outlineResolvedNode.value = writeRT.textures[0]!;
        }
        quad.material = stylizedMat;
        renderer.setRenderTarget(session.pool.current(POST_STYLIZED_SIGNAL));
        quad.render(renderer);
      });

      // =====================================================================
      // §13.4.4 P17e_DisplayFinish — Physical cos^4 Vignette + Silver-Halide Film Grain + Blue-Noise Dither
      // =====================================================================
      const finishMat = makeFullscreenMaterial(() => Fn(() => {
        const src = clamp(session.sampleSignal(POST_STYLIZED_SIGNAL, uv()).rgb, vec3(0), vec3(1));
        const col = src.toVar('finCol');

        // 1. Physical cos^4(theta) optical vignette OR artistic radial vignette
        If(u.vignetteOn.greaterThan(0.5), () => {
          const p = uv().mul(2).sub(1);
          const nx = p.x.mul(f.camTanHalfFov).mul(f.camAspect);
          const ny = p.y.mul(f.camTanHalfFov);
          const cos2 = float(1).div(float(1).add(nx.mul(nx)).add(ny.mul(ny)));
          const physFactor = pow(cos2.mul(cos2), max(u.vignetteIntensity, float(0)));

          const r = length(p.mul(vec2(1, 0.85)));
          const smooth = max(u.vignetteSmoothness, float(0.08));
          const artT = clamp(r.sub(float(1.15).sub(smooth)).div(smooth), float(0), float(1));
          const artFactor = float(1).sub(artT.mul(artT).mul(float(3).sub(artT.mul(2))).mul(clamp(u.vignetteIntensity.mul(0.55), float(0), float(0.95))));

          const vig = select(u.vignettePhysical.greaterThan(0.5), physFactor, artFactor);
          col.assign(col.mul(clamp(vig, float(0), float(1))));
        });

        // 2. Silver-Halide Animated Film Grain (deterministic under deterministicCapture via f.frame!)
        If(u.grainOn.greaterThan(0.5), () => {
          const grainCoord = uv().mul(f.displayResolution).div(max(u.grainSize, float(0.5)));
          const frameSeed = mod(f.frame, float(1024));
          const blueUV = fract(grainCoord.add(vec2(frameSeed.mul(0.75487766), frameSeed.mul(0.56984029)).mul(64)).div(64));
          const bn = texture(session.blueNoise64, blueUV).rgb;
          // Zero-mean signed grain with subtle luminance-bell response (strongest in midtones like silver halide)
          const signedGrain = bn.sub(vec3(0.5)).mul(2);
          const lum = luma(col);
          const midWeight = float(0.35).add(float(0.65).mul(float(4).mul(lum).mul(float(1).sub(lum))));
          col.assign(clamp(col.add(signedGrain.mul(u.grainIntensity).mul(midWeight)), vec3(0), vec3(1)));
        });

        // 3. Triangular-PDF Blue-Noise Dithering (±0.5 LSB before 8-bit sRGB quantization)
        If(u.ditherOn.greaterThan(0.5), () => {
          const pixCoord = uv().mul(f.displayResolution);
          const bnUV = fract(pixCoord.div(64));
          const bn = texture(session.blueNoise64, bnUV).rgb;
          const triCh = (v: TslNode): TslNode => {
            const c = clamp(v, float(0), float(1));
            const lo = sqrt(c.mul(2)).sub(1);
            const hi = float(1).sub(sqrt(max(float(2).sub(c.mul(2)), float(0))));
            return select(c.lessThan(0.5), lo, hi);
          };
          const triNoise = vec3(triCh(bn.r), triCh(bn.g), triCh(bn.b));
          col.assign(clamp(col.add(triNoise.mul(0.5 / 255)), vec3(0), vec3(1)));
        });

        return vec4(clamp(col, vec3(0), vec3(1)), 1);
      })());

      executors.set('P17e_DisplayFinish', (ctx) => {
        if (bypassForDiagnostics(ctx)) return;
        const scopesActive = ctx.compiledGraph?.passes.some((p) => p.id === 'P18b_ColorScopes') ?? false;
        session.platform.quad.material = finishMat;
        // Write into `post:FinalDisplayLDR` when Scopes need to analyze it, else straight to swapchain!
        session.platform.renderer.setRenderTarget(
          scopesActive ? session.pool.current(POST_FINAL_DISPLAY_SIGNAL) : null,
        );
        session.platform.quad.render(session.platform.renderer);
      });

      // =====================================================================
      // §13.5.1 P18b_ColorScopes — WebGPU Compute Parade/Waveform/Dual-Histogram & IRE False Color
      // =====================================================================
      executors.set('P18b_ColorScopes', (ctx) => {
        if (bypassForDiagnostics(ctx)) return;
        colorScopes.execute(session, ctx.config.post);
      });

      session.onDispose(() => {
        casMat.dispose();
        smaaEdgeMat.dispose();
        smaaWeightMat.dispose();
        smaaBlendMat.dispose();
        opticsMat.dispose();
        outlineRawMat.dispose();
        outlineTemporalMats[0].dispose();
        outlineTemporalMats[1].dispose();
        stylizedMat.dispose();
        finishMat.dispose();
        smaaEdgesRT.dispose();
        smaaWeightsRT.dispose();
        outlineRawRT.dispose();
        outlineHistRTs[0].dispose();
        outlineHistRTs[1].dispose();
        smaaAreaTex.dispose();
        smaaSearchTex.dispose();
        colorScopes.dispose(session.platform.renderer);
      });

      cachedExecutors = executors;
      return executors;
    },
  };
}
