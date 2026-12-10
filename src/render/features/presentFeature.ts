import {
  abs,
  acesGamma,
  clamp,
  dot,
  float,
  floor,
  fract,
  log2,
  makeFullscreenMaterial,
  max,
  min,
  mix,
  screenUV,
  step,
  texture,
  uint,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
  type TslNode,
  type TslUniform,
} from '../../platform/three/tsl.js';
import type { FrameContext, PassExecutor, RenderPassSpec } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import { CLUSTER_SLICES } from '../lighting/lightClusters.js';
import { ATMOSPHERE_LUTS_SIGNAL } from './atmosphereFeature.js';
import { POST_DISPLAY_LDR_SIGNAL } from './displayPostFeature.js';
import { LIGHT_CULL_SIGNAL } from './lightClusterFeature.js';
import { POST_COLOR_LUT_SIGNAL, POST_HDR_SIGNAL } from './postProcessFeature.js';
import { REFRACTION_HDR_SIGNAL } from './refractionWaterFeature.js';
import { linearToDisplayOetfTsl } from '../post/colorScience.js';
import type { ColorLutBakeSystem } from '../post/colorLutBake.js';
import { makePassSpec, type RenderFeature } from './types.js';

export function buildPresentPassSpecs(
  includeRefraction = true,
  includePost = true,
  includeAtmosphere = false,
  includeDisplayPost = includePost,
): readonly RenderPassSpec[] {
  const optionalReads: Array<
    | typeof POST_HDR_SIGNAL
    | typeof POST_COLOR_LUT_SIGNAL
    | typeof LIGHT_CULL_SIGNAL
    | 'TemporalHistory'
    | 'TransparentAccum'
    | typeof REFRACTION_HDR_SIGNAL
    | typeof ATMOSPHERE_LUTS_SIGNAL
  > = [];
  if (includePost) optionalReads.push(POST_HDR_SIGNAL, POST_COLOR_LUT_SIGNAL, 'TemporalHistory');
  optionalReads.push(LIGHT_CULL_SIGNAL, 'TransparentAccum');
  if (includeRefraction) optionalReads.push(REFRACTION_HDR_SIGNAL);
  if (includeAtmosphere) optionalReads.push(ATMOSPHERE_LUTS_SIGNAL);
  return [
    makePassSpec(
      'P17_Present',
      'P17 Present · single Domain B output transform (7 ToneMappers / 32^3 LUT + OETF) + sky + FXAA/Split/Heatmap',
      'present', 'M1', ['FinalHDR'], includeDisplayPost ? [POST_DISPLAY_LDR_SIGNAL] : [], 'present',
      {
        optionalReads,
        colorDomain: 'output_transform',
        isOutputTransform: true,
      },
    ),
    makePassSpec(
      'P18_Metrics',
      'P18 Metrics · history pool + timing bookkeeping',
      'metrics', 'M0', ['FinalHDR'], [], 'metrics',
      { colorDomain: 'analysis' },
    ),
  ];
}

export const PRESENT_PASS_SPECS: readonly RenderPassSpec[] = buildPresentPassSpecs(true, true, true, true);

const ALPHA_DEBUG_SIGNALS = new Set<string>([
  'FogPrefix',
  'IndirectSpecularRadiance',
  'FoggedHDR',
  'TransparentAccum',
]);

export interface PresentFeatureUniforms {
  readonly fxaaOn: TslUniform<number>;
  readonly fxaaStrength: TslUniform<number>;
  readonly showBackground: TslUniform<number>;
  readonly debugGain: TslUniform<number>;
  readonly debugOn: TslUniform<number>;
  readonly debugShowAlpha: TslUniform<number>;
  readonly debugAbs: TslUniform<number>;
  /** §1.8 cluster light-count heatmap debug view (GPU storage readback in-shader). */
  readonly heatmapOn: TslUniform<number>;
}

export function createPresentFeature(
  session: RenderSession,
  customGeometryMask?: TslNode,
  includeRefraction = true,
  includePost = true,
  adaptedExposureGain?: TslNode,
  includeAtmosphere = false,
  colorLut?: ColorLutBakeSystem,
): RenderFeature & { readonly uniforms: PresentFeatureUniforms } {
  const uniforms: PresentFeatureUniforms = {
    fxaaOn: uniform(0),
    fxaaStrength: uniform(0.75),
    showBackground: uniform(1),
    debugGain: uniform(1),
    debugOn: uniform(0),
    debugShowAlpha: uniform(0),
    debugAbs: uniform(0),
    heatmapOn: uniform(0),
  };

  session.registerUniforms({
    fxaaOn: uniforms.fxaaOn,
    fxaaStrength: uniforms.fxaaStrength,
    showBackground: uniforms.showBackground,
    debugGain: uniforms.debugGain,
    debugOn: uniforms.debugOn,
    debugShowAlpha: uniforms.debugShowAlpha,
    debugAbs: uniforms.debugAbs,
    heatmapOn: uniforms.heatmapOn,
  });
  session.onFxaaChange((enabled) => {
    uniforms.fxaaOn.value = enabled ? 1 : 0;
  });

  return {
    id: 'present_metrics',
    passes: buildPresentPassSpecs(includeRefraction, includePost, includeAtmosphere, includePost),
    uniforms,
    update(ctx: FrameContext<RenderSession>): void {
      session.setActivePresentCapabilities(includePost, includeRefraction);
      const channels = ctx.replayFrame?.environment?.channels ?? null;
      session.envState.envBackgroundOn.value = channels?.background ? 1 : 0;
      const heatmap = ctx.config.lighting.clusterHeatmap ? 1 : 0;
      uniforms.heatmapOn.value = heatmap;
      // The heatmap owns the whole frame when enabled; it must not be tinted
      // by a previously selected per-signal debug view.
      uniforms.debugOn.value = heatmap ? 0 : (ctx.debugSignal !== null ? 1 : 0);
      uniforms.debugAbs.value = ctx.debugSignal === 'VelocityBuffer' ? 1 : 0;
      uniforms.debugShowAlpha.value = ctx.debugSignal !== null && ALPHA_DEBUG_SIGNALS.has(ctx.debugSignal)
        ? 1
        : 0;
    },
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();
      const f = session.frameUniforms;
      const env = session.envState;

      const presentSource0 = session.pool.current('FinalHDR').textures[0]!;
      // §2.6 Guard band: when `guardScale < 1`, the internal buffers cover an
      // expanded frustum; final presentation crops cleanly back to the exact
      // visible [edge, 1 - edge] inset (while raw debug / heatmap views still
      // inspect the full internal buffer).
      const insetUV = vec2(
        float(0.5).add(uv().x.sub(0.5).mul(f.guardScale.x)),
        float(0.5).add(uv().y.sub(0.5).mul(f.guardScale.y)),
      );
      const fxaaTexel = vec2(1, 1).div(max(f.displayResolution, vec2(1, 1))).mul(f.guardScale);
      const luma = (c: TslNode): TslNode => dot(c, vec3(0.299, 0.587, 0.114));
      const skyAutoGain = adaptedExposureGain ?? float(1);

      const useTemporalSkyCoverage = !customGeometryMask && includePost && session.pool.has('TemporalHistory');
      const buildDepthGeomMask = (sampleCoord: TslNode): TslNode => {
        // Use temporally-resolved opaque coverage from `TemporalHistory.a` (written by
        // P15_TemporalOutput / swapped by P16_HistoryCopy) so object-to-sky silhouettes
        // are smoothly anti-aliased instead of binary-flickering with single-frame Halton jitter.
        const defaultGeomMask = useTemporalSkyCoverage
          ? clamp(session.sampleSignalLevel('TemporalHistory', sampleCoord, 0).a, float(0), float(1))
          : clamp(texture(session.sceneDepth.textures[0]!, sampleCoord).a.mul(100000), 0, 1);
        const baseGeomMask = customGeometryMask ?? defaultGeomMask;
        const transCov = clamp(session.sampleSignal('TransparentAccum', sampleCoord).a, float(0), float(1));
        const refractCov = includeRefraction
          ? clamp(session.sampleSignal(REFRACTION_HDR_SIGNAL, sampleCoord).a, float(0), float(1))
          : float(0);
        return max(baseGeomMask, max(transCov, refractCov));
      };

      // §12.2 When Hillaire 2020 physical atmosphere is enabled, Sky-View LUT replaces
      // static skybox background cleanly BEFORE the single ACES+Gamma output transform.
      const presentRayView = vec3(
        insetUV.x.mul(2).sub(1).mul(f.camTanHalfFov).mul(f.camAspect),
        float(1).sub(insetUV.y.mul(2)).mul(f.camTanHalfFov),
        float(-1),
      );
      const presentRayWorld = env.viewToWorldDir(presentRayView);
      const atmosSkyLinear = includeAtmosphere
        ? max(
            session.atmosphere.sampleSkyViewTsl(presentRayWorld).mul(f.exposure).mul(skyAutoGain),
            vec3(0),
          )
        : vec3(0);
      const atmosOn = includeAtmosphere ? session.atmosphere.uniforms.enabled : float(0);
      const hdriSkyLinear = max(
        env.envMissTexNode.rgb.mul(env.envIntensity).mul(f.exposure).mul(skyAutoGain),
        vec3(0),
      );
      const applyDomainB = (linearRgb: TslNode): TslNode => (
        colorLut
          ? linearToDisplayOetfTsl(colorLut.evaluateDomainBLinearTsl(linearRgb))
          : acesGamma(linearRgb)
      );
      const skyLinear = mix(hdriSkyLinear, atmosSkyLinear, atmosOn);
      const skyBgActive = max(env.envBackgroundOn, atmosOn);
      const combineLinearSky = (sceneRgb: TslNode, mask: TslNode): TslNode => {
        const clampedScene = max(sceneRgb, vec3(0));
        if (useTemporalSkyCoverage) {
          // `FinalHDR` / `PostHDR` foreground radiance is premultiplied by opaque coverage
          // (`0` on sky sub-samples); premultiplied OVER (`fg + (1 - cov) * sky`) produces
          // exact halo-free, jitter-free anti-aliased sky silhouettes.
          const skyWeight = float(1).sub(mask).mul(skyBgActive).mul(uniforms.showBackground);
          return clampedScene.add(skyLinear.mul(skyWeight));
        }
        return mix(
          clampedScene,
          mix(clampedScene, skyLinear, skyBgActive),
          float(1).sub(mask).mul(uniforms.showBackground),
        );
      };
      // 1. Default lightweight plain present (1 HDR fetch + SINGLE Domain B Output Transform).
      const plainCenter = texture(presentSource0, insetUV);
      const plainMask = buildDepthGeomMask(insetUV);
      const plainPresentMaterial = makeFullscreenMaterial(() =>
        vec4(applyDomainB(combineLinearSky(plainCenter.rgb.mul(uniforms.debugGain), plainMask)), 1),
      );

      // 2. FXAA 3.11 edge-aligned present (only bound when fxaaOn && normal present).
      // Composite linear sky (premultiplied OVER when TemporalHistory.a is active) BEFORE
      // Domain B on every FXAA tap so foreground-sky silhouettes never double-attenuate
      // (`cov² * fg`) or blend against a black uncomposited sky.
      const fxaaNodes: ReturnType<typeof texture>[] = [];
      const sampleFxaaLdr = (coord: TslNode): TslNode => {
        const src = texture(presentSource0, coord);
        fxaaNodes.push(src);
        return applyDomainB(
          combineLinearSky(src.rgb.mul(uniforms.debugGain), buildDepthGeomMask(coord)),
        );
      };
      const fxaaC0 = sampleFxaaLdr(insetUV);
      const cNW = sampleFxaaLdr(insetUV.add(vec2(-1, -1).mul(fxaaTexel)));
      const cNE = sampleFxaaLdr(insetUV.add(vec2(1, -1).mul(fxaaTexel)));
      const cSW = sampleFxaaLdr(insetUV.add(vec2(-1, 1).mul(fxaaTexel)));
      const cSE = sampleFxaaLdr(insetUV.add(vec2(1, 1).mul(fxaaTexel)));
      const lM = luma(fxaaC0);
      const lNW = luma(cNW);
      const lNE = luma(cNE);
      const lSW = luma(cSW);
      const lSE = luma(cSE);
      const lMin = min(lM, min(min(lNW, lNE), min(lSW, lSE)));
      const lMax = max(lM, max(max(lNW, lNE), max(lSW, lSE)));
      const lRange = lMax.sub(lMin);
      const rawDirX = lSW.add(lSE).sub(lNW.add(lNE));
      const rawDirY = lNW.add(lSW).sub(lNE.add(lSE));
      const dirReduce = max(lNW.add(lNE).add(lSW).add(lSE).mul(0.25 * 0.125), float(1 / 128));
      const rcpDirMin = float(1).div(min(abs(rawDirX), abs(rawDirY)).add(dirReduce));
      const edgeDir = clamp(
        vec2(rawDirX, rawDirY).mul(rcpDirMin),
        vec2(-6, -6),
        vec2(6, 6),
      ).mul(fxaaTexel);
      const rgbA = sampleFxaaLdr(insetUV.add(edgeDir.mul(-0.1666667)))
        .add(sampleFxaaLdr(insetUV.add(edgeDir.mul(0.1666667))))
        .mul(0.5);
      const rgbB = rgbA.mul(0.5).add(
        sampleFxaaLdr(insetUV.add(edgeDir.mul(-0.5)))
          .add(sampleFxaaLdr(insetUV.add(edgeDir.mul(0.5))))
          .mul(0.25),
      );
      const lB = luma(rgbB);
      const bInBounds = step(lMin, lB).mul(step(lB, lMax));
      const fxaaCandidate = mix(rgbA, rgbB, bInBounds);
      const edgeThreshold = max(float(0.025), lMax.mul(0.08));
      const edgeWeight = clamp(
        lRange.sub(edgeThreshold).div(max(edgeThreshold, float(0.01))).mul(uniforms.fxaaStrength),
        0,
        1,
      );
      const fxaaPresentMaterial = makeFullscreenMaterial(() =>
        vec4(mix(fxaaC0, fxaaCandidate, edgeWeight), 1),
      );

      // 3. §9.2 GPU Split-Screen Wipe present (linear HDR blend BEFORE single Domain B transform).
      const splitCenter = texture(presentSource0, insetUV);
      const splitMask = buildDepthGeomMask(insetUV);
      const leftLinearWithSky = combineLinearSky(splitCenter.rgb.mul(uniforms.debugGain), splitMask);
      const splitRightLinear = max(
        texture(session.splitCompareTarget.textures[0]!, insetUV).rgb.mul(uniforms.debugGain),
        vec3(0),
      );
      const onRightHalf = step(session.splitState.splitPos, uv().x);
      const splitLinearCombined = mix(leftLinearWithSky, splitRightLinear, onRightHalf);
      const splitToneMapped = applyDomainB(splitLinearCombined);
      const dividerLine = step(abs(uv().x.sub(session.splitState.splitPos)), session.splitState.dividerWidth);
      const splitPresentMaterial = makeFullscreenMaterial(() =>
        vec4(mix(splitToneMapped, vec3(0.45, 0.72, 1.0), dividerLine.mul(0.9)), 1),
      );

      // 4. Raw per-signal debug view (no guard-band crop, no ACES/FXAA/Cluster).
      const debugCenter = texture(presentSource0, uv());
      const debugSrcRgb = mix(debugCenter.rgb, abs(debugCenter.rgb), uniforms.debugAbs);
      const debugLinear = clamp(debugSrcRgb.mul(uniforms.debugGain), vec3(0), vec3(1));
      const debugAlpha = vec3(clamp(debugCenter.a.mul(uniforms.debugGain), 0, 1));
      const debugPresentMaterial = makeFullscreenMaterial(() =>
        vec4(mix(debugLinear, debugAlpha, uniforms.debugShowAlpha), 1),
      );

      // 5. §1.8 Cluster light-count heatmap view (only binds cluster storage buffers when active).
      const cu = session.clusters.uniforms;
      const tileF = floor(screenUV.mul(cu.tiles));
      const tileId = tileF.y.mul(cu.tiles.x).add(tileF.x);
      const viewDepth = session.viewPosition().z;
      const logRange = max(log2(cu.far.div(cu.near)), float(0.001));
      const depthSlice = clamp(
        floor(log2(max(viewDepth, cu.near)).sub(log2(cu.near)).div(logRange).mul(CLUSTER_SLICES)),
        float(0), float(CLUSTER_SLICES - 1),
      );
      const clusterId = uint(tileId.mul(CLUSTER_SLICES).add(depthSlice));
      const opaqueN = float(session.clusters.countsRead.element(clusterId));
      const airN = float(session.clusters.airCountsRead.element(clusterId));
      const density = clamp(opaqueN.div(16), float(0), float(1));
      const heat = mix(
        mix(vec3(0.03, 0.10, 0.42), vec3(0.10, 0.84, 0.38), clamp(density.mul(2), 0, 1)),
        vec3(1.0, 0.18, 0.06),
        clamp(density.mul(2).sub(1), 0, 1),
      );
      const airOnly = step(opaqueN, float(0.5)).mul(step(float(0.5), airN));
      const inTile = fract(screenUV.mul(cu.tiles));
      const grid = step(float(0.97), max(inTile.x, inTile.y)).mul(0.35);
      const heatmap = mix(
        mix(heat, vec3(0.85, 0.20, 0.90), airOnly.mul(0.65)),
        vec3(1), grid,
      );
      const heatmapPresentMaterial = makeFullscreenMaterial(() => vec4(heatmap, 1));

      session.onDispose(() => {
        plainPresentMaterial.dispose();
        fxaaPresentMaterial.dispose();
        splitPresentMaterial.dispose();
        debugPresentMaterial.dispose();
        heatmapPresentMaterial.dispose();
      });

      executors.set('P17_Present', (ctx) => {
        session.setActivePresentCapabilities(includePost, includeRefraction);
        session.activeDebugSignal = ctx.debugSignal ?? 'FinalHDR';
        uniforms.showBackground.value = ctx.debugSignal === null ? 1 : 0;
        uniforms.debugGain.value = ctx.debugSignal === 'VelocityBuffer' ? 16 : 1;
        // §13.3.2: Ensure external .cube LUT is baked even when `colorGrading` flag is false.
        if (colorLut && colorLut.hasExternalLut) {
          colorLut.executeBakeIfDirty(session.platform.renderer, ctx.config.post);
        }
        // §8.2: Read scene-linear `post:PostHDR` on normal present (zero-cost
        // passthrough alias to `FinalHDR` when all post toggles are disabled).
        const tex = includePost && ctx.debugSignal === null && session.pool.has(POST_HDR_SIGNAL)
          ? session.pool.resolve(POST_HDR_SIGNAL).textures[0]!
          : session.debugTexture(ctx.debugSignal);

        let isDiagnosticView = false;
        if (uniforms.heatmapOn.value > 0.5) {
          session.platform.quad.material = heatmapPresentMaterial;
          isDiagnosticView = true;
        } else if (uniforms.debugOn.value > 0.5) {
          debugCenter.value = tex;
          session.platform.quad.material = debugPresentMaterial;
          isDiagnosticView = true;
        } else if (session.splitState.enabled.value > 0.5) {
          splitCenter.value = tex;
          session.platform.quad.material = splitPresentMaterial;
          isDiagnosticView = true;
        } else if (uniforms.fxaaOn.value > 0.5) {
          for (const node of fxaaNodes) node.value = tex;
          session.platform.quad.material = fxaaPresentMaterial;
        } else {
          plainCenter.value = tex;
          session.platform.quad.material = plainPresentMaterial;
        }
        // §13.1: Output directly to swapchain (zero extra blit) when ALL Domain C passes are pruned!
        const hasActiveDomainC = includePost
          && !isDiagnosticView
          && session.pool.has(POST_DISPLAY_LDR_SIGNAL)
          && (ctx.compiledGraph?.passes.some((p) => p.stage === 'display_post') ?? false);
        session.platform.renderer.setRenderTarget(
          hasActiveDomainC ? session.pool.current(POST_DISPLAY_LDR_SIGNAL) : null,
        );
        session.platform.quad.render(session.platform.renderer);
      });

      // Pure bookkeeping pass: history GPU copies now live in P16_HistoryCopy!
      executors.set('P18_Metrics', (ctx) => {
        for (const resource of ctx.compiledGraph?.resources ?? []) {
          if (session.pool.has(resource.signal)) {
            session.pool.advance(resource.signal, ctx.history);
          }
        }
      });

      return executors;
    },
  };
}
