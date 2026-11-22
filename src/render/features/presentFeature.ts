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
import { LIGHT_CULL_SIGNAL } from './lightClusterFeature.js';
import { POST_HDR_SIGNAL } from './postProcessFeature.js';
import { REFRACTION_HDR_SIGNAL } from './refractionWaterFeature.js';
import { makePassSpec, type RenderFeature } from './types.js';

export function buildPresentPassSpecs(
  includeRefraction = true,
  includePost = true,
): readonly RenderPassSpec[] {
  const optionalReads: Array<typeof POST_HDR_SIGNAL | typeof LIGHT_CULL_SIGNAL | 'TransparentAccum' | typeof REFRACTION_HDR_SIGNAL> = [];
  if (includePost) optionalReads.push(POST_HDR_SIGNAL);
  optionalReads.push(LIGHT_CULL_SIGNAL, 'TransparentAccum');
  if (includeRefraction) optionalReads.push(REFRACTION_HDR_SIGNAL);
  return [
    makePassSpec(
      'P17_Present',
      'P17 Present · one output transform + optional FXAA + §1.8 cluster heatmap debug view',
      'present', 'M1', ['FinalHDR'], [], 'present',
      { optionalReads },
    ),
    makePassSpec('P18_Metrics', 'P18 Metrics · history pool + timing bookkeeping', 'metrics', 'M0', ['FinalHDR'], [], 'metrics'),
  ];
}

export const PRESENT_PASS_SPECS: readonly RenderPassSpec[] = buildPresentPassSpecs(true);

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
    passes: buildPresentPassSpecs(includeRefraction, includePost),
    uniforms,
    update(ctx: FrameContext<RenderSession>): void {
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
      const rawViewGate = clamp(max(uniforms.debugOn, uniforms.heatmapOn), 0, 1);
      const displayUV = mix(insetUV, uv(), rawViewGate);
      const fxaaTexel = vec2(1, 1).div(max(f.displayResolution, vec2(1, 1))).mul(f.guardScale);
      // Directional FXAA 3.11-style edge-aligned filter: samples the 4 diagonal
      // corners to estimate the local edge tangent direction, then blends along
      // that tangent (both 0.5-texel inner and 1.5-texel span taps) only where
      // contrast exceeds the edge threshold — eliminating 1px staircase jaggies
      // on oblique card/beam silhouettes without blurring flat interiors.
      const fxaaCenter = texture(presentSource0, displayUV);
      const fxaaNW = texture(presentSource0, displayUV.add(vec2(-1, -1).mul(fxaaTexel)));
      const fxaaNE = texture(presentSource0, displayUV.add(vec2(1, -1).mul(fxaaTexel)));
      const fxaaSW = texture(presentSource0, displayUV.add(vec2(-1, 1).mul(fxaaTexel)));
      const fxaaSE = texture(presentSource0, displayUV.add(vec2(1, 1).mul(fxaaTexel)));

      const luma = (c: TslNode): TslNode => dot(c, vec3(0.299, 0.587, 0.114));
      const cM = acesGamma(fxaaCenter.rgb.mul(uniforms.debugGain));
      const cNW = acesGamma(fxaaNW.rgb.mul(uniforms.debugGain));
      const cNE = acesGamma(fxaaNE.rgb.mul(uniforms.debugGain));
      const cSW = acesGamma(fxaaSW.rgb.mul(uniforms.debugGain));
      const cSE = acesGamma(fxaaSE.rgb.mul(uniforms.debugGain));

      const lM = luma(cM);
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

      const tapA0 = texture(presentSource0, displayUV.add(edgeDir.mul(-0.1666667)));
      const tapA1 = texture(presentSource0, displayUV.add(edgeDir.mul(0.1666667)));
      const tapB0 = texture(presentSource0, displayUV.add(edgeDir.mul(-0.5)));
      const tapB1 = texture(presentSource0, displayUV.add(edgeDir.mul(0.5)));
      const rgbA = acesGamma(tapA0.rgb.mul(uniforms.debugGain))
        .add(acesGamma(tapA1.rgb.mul(uniforms.debugGain)))
        .mul(0.5);
      const rgbB = rgbA.mul(0.5).add(
        acesGamma(tapB0.rgb.mul(uniforms.debugGain))
          .add(acesGamma(tapB1.rgb.mul(uniforms.debugGain)))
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
      const fxaaNodes = [fxaaCenter, fxaaNW, fxaaNE, fxaaSW, fxaaSE, tapA0, tapA1, tapB0, tapB1] as const;

      // Defaults to 1x fp16 sceneDepth.a sky sentinel (G0.a now holds metallic).
      // Also preserve Layer-1 transparents and Layer-2 refractive glass/water
      // in front of HDRI skyboxes so `skyLdr` never overwrites them!
      const defaultGeomMask = clamp(texture(session.sceneDepth.textures[0]!, displayUV).a.mul(100000), 0, 1);
      const baseGeomMask = customGeometryMask ?? defaultGeomMask;
      const transCov = step(float(0.004), session.sampleSignal('TransparentAccum', displayUV).a);
      const refractCov = includeRefraction
        ? step(float(0.004), session.sampleSignal(REFRACTION_HDR_SIGNAL, displayUV).a)
        : float(0);
      const depthGeomMask = max(baseGeomMask, max(transCov, refractCov));

      const skyAutoGain = adaptedExposureGain ?? float(1);
      const skyLinear = max(
        env.envMissTexNode.rgb.mul(env.envIntensity).mul(f.exposure).mul(skyAutoGain),
        vec3(0),
      );
      const skyLdr = acesGamma(skyLinear);
      const withBackground = (c: TslNode): TslNode =>
        mix(
          c,
          mix(c, skyLdr, env.envBackgroundOn),
          float(1).sub(depthGeomMask).mul(uniforms.showBackground),
        );

      const plainLdr = withBackground(cM);
      const fxaaLdr = withBackground(mix(cM, fxaaCandidate, edgeWeight));
      const fxaaGate = uniforms.fxaaOn.mul(float(1).sub(uniforms.debugOn));
      const baseNormalOutput = mix(plainLdr, fxaaLdr, fxaaGate);

      // §9.2 GPU Split-Screen Wipe: mix left live linear HDR (with sky) and right
      // cached linear HDR (`splitCompareTarget`) in scene-linear HDR BEFORE the
      // single `acesGamma` output transform, then draw the 2px accent divider line.
      const leftLinearWithSky = mix(
        max(fxaaCenter.rgb.mul(uniforms.debugGain), vec3(0)),
        mix(max(fxaaCenter.rgb.mul(uniforms.debugGain), vec3(0)), skyLinear, env.envBackgroundOn),
        float(1).sub(depthGeomMask).mul(uniforms.showBackground),
      );
      const splitRightLinear = max(
        texture(session.splitCompareTarget.textures[0]!, displayUV).rgb.mul(uniforms.debugGain),
        vec3(0),
      );
      const onRightHalf = step(session.splitState.splitPos, uv().x);
      const splitLinearCombined = mix(leftLinearWithSky, splitRightLinear, onRightHalf);
      const splitToneMapped = acesGamma(splitLinearCombined);
      const dividerLine = step(abs(uv().x.sub(session.splitState.splitPos)), session.splitState.dividerWidth);
      const splitWithLine = mix(splitToneMapped, vec3(0.45, 0.72, 1.0), dividerLine.mul(0.9));
      const splitActive = session.splitState.enabled.mul(float(1).sub(uniforms.debugOn));
      const normalOutput = mix(baseNormalOutput, splitWithLine, splitActive);

      const debugCenter = fxaaCenter;
      const debugSrcRgb = mix(debugCenter.rgb, abs(debugCenter.rgb), uniforms.debugAbs);
      const debugLinear = clamp(debugSrcRgb.mul(uniforms.debugGain), vec3(0), vec3(1));
      const debugAlpha = vec3(clamp(debugCenter.a.mul(uniforms.debugGain), 0, 1));
      const debugOutput = mix(debugLinear, debugAlpha, uniforms.debugShowAlpha);

      // §1.8 cluster light-count heatmap. This reads the SAME opaque/air count
      // storage buffers the culling compute pass wrote (GPU -> GPU, no CPU
      // round trip), maps the pixel to its (tile, logarithmic depth slice) and
      // renders a blue -> green -> red density ramp. Air-only clusters are
      // tinted magenta so a culled-vs-full mismatch is visible at a glance.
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
      const presentMaterial = makeFullscreenMaterial(
        () => vec4(mix(
          mix(normalOutput, debugOutput, uniforms.debugOn),
          heatmap,
          uniforms.heatmapOn,
        ), 1),
      );
      session.onDispose(() => {
        presentMaterial.dispose();
      });

      executors.set('P17_Present', (ctx) => {
        uniforms.showBackground.value = ctx.debugSignal === null ? 1 : 0;
        uniforms.debugGain.value = ctx.debugSignal === 'VelocityBuffer' ? 16 : 1;
        // §8.2: Read scene-linear `post:PostHDR` on normal present (zero-cost
        // passthrough alias to `FinalHDR` when all post toggles are disabled).
        const sourceTarget = includePost && ctx.debugSignal === null && session.pool.has(POST_HDR_SIGNAL)
          ? session.pool.resolve(POST_HDR_SIGNAL)
          : session.debugTarget(ctx.debugSignal);
        const tex = sourceTarget.textures[0];
        for (const node of fxaaNodes) node.value = tex;
        session.platform.quad.material = presentMaterial;
        session.platform.renderer.setRenderTarget(null);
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
