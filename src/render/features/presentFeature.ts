import {
  abs,
  acesGamma,
  clamp,
  dot,
  float,
  makeFullscreenMaterial,
  max,
  min,
  mix,
  step,
  texture,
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
import { makePassSpec, type RenderFeature } from './types.js';

export const PRESENT_PASS_SPECS: readonly RenderPassSpec[] = [
  makePassSpec('P17_Present', 'P17 Present · one output transform + optional FXAA', 'present', 'M1', ['FinalHDR'], [], 'present'),
  makePassSpec('P18_Metrics', 'P18 Metrics · history pool + timing bookkeeping', 'metrics', 'M0', ['FinalHDR'], [], 'metrics'),
];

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
}

export function createPresentFeature(
  session: RenderSession,
  customGeometryMask?: TslNode,
): RenderFeature & { readonly uniforms: PresentFeatureUniforms } {
  const uniforms: PresentFeatureUniforms = {
    fxaaOn: uniform(0),
    fxaaStrength: uniform(0.75),
    showBackground: uniform(1),
    debugGain: uniform(1),
    debugOn: uniform(0),
    debugShowAlpha: uniform(0),
    debugAbs: uniform(0),
  };

  session.registerUniforms({
    fxaaOn: uniforms.fxaaOn,
    fxaaStrength: uniforms.fxaaStrength,
    showBackground: uniforms.showBackground,
    debugGain: uniforms.debugGain,
    debugOn: uniforms.debugOn,
    debugShowAlpha: uniforms.debugShowAlpha,
    debugAbs: uniforms.debugAbs,
  });
  session.onFxaaChange((enabled) => {
    uniforms.fxaaOn.value = enabled ? 1 : 0;
  });

  return {
    id: 'present_metrics',
    passes: PRESENT_PASS_SPECS,
    uniforms,
    update(ctx: FrameContext<RenderSession>): void {
      const channels = ctx.replayFrame?.environment?.channels ?? null;
      session.envState.envBackgroundOn.value = channels?.background ? 1 : 0;
      uniforms.debugOn.value = ctx.debugSignal !== null ? 1 : 0;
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
      const fxaaTexel = vec2(1, 1).div(f.resolution);
      const fxaaNodes = [
        texture(presentSource0, uv()),
        texture(presentSource0, uv().add(vec2(-1, 0).mul(fxaaTexel))),
        texture(presentSource0, uv().add(vec2(1, 0).mul(fxaaTexel))),
        texture(presentSource0, uv().add(vec2(0, -1).mul(fxaaTexel))),
        texture(presentSource0, uv().add(vec2(0, 1).mul(fxaaTexel))),
      ] as const;

      // Defaults to G0.a sky sentinel in Deferred; customisable (e.g. sceneDepth.a) in Forward.
      const depthGeomMask = customGeometryMask ?? session.geometryMask();

      const skyLdr = acesGamma(
        max(env.envMissTexNode.rgb.mul(env.envIntensity).mul(f.exposure), vec3(0)),
      );
      const withBackground = (c: TslNode): TslNode =>
        mix(
          c,
          mix(c, skyLdr, env.envBackgroundOn),
          float(1).sub(depthGeomMask).mul(uniforms.showBackground),
        );

      const taps = fxaaNodes.map((node) => acesGamma(node.rgb.mul(uniforms.debugGain)));
      const luma = (c: TslNode): TslNode => dot(c, vec3(0.299, 0.587, 0.114));
      const lumaMin = min(min(luma(taps[1]!), luma(taps[2]!)), min(luma(taps[3]!), luma(taps[4]!)));
      const lumaMax = max(max(luma(taps[1]!), luma(taps[2]!)), max(luma(taps[3]!), luma(taps[4]!)));
      const contrast = lumaMax.sub(lumaMin);
      const blurred = taps[1]!.add(taps[2]!).add(taps[3]!).add(taps[4]!).add(taps[0]!).div(5);
      const edge = clamp(contrast.mul(4).mul(uniforms.fxaaStrength), 0, 1).mul(step(0.02, contrast));
      const plainLdr = withBackground(taps[0]!);
      const fxaaLdr = withBackground(mix(taps[0]!, blurred, edge));
      const fxaaGate = uniforms.fxaaOn.mul(float(1).sub(uniforms.debugOn));
      const normalOutput = mix(plainLdr, fxaaLdr, fxaaGate);

      const debugCenter = fxaaNodes[0];
      const debugSrcRgb = mix(debugCenter.rgb, abs(debugCenter.rgb), uniforms.debugAbs);
      const debugLinear = clamp(debugSrcRgb.mul(uniforms.debugGain), vec3(0), vec3(1));
      const debugAlpha = vec3(clamp(debugCenter.a.mul(uniforms.debugGain), 0, 1));
      const debugOutput = mix(debugLinear, debugAlpha, uniforms.debugShowAlpha);
      const presentMaterial = makeFullscreenMaterial(
        () => vec4(mix(normalOutput, debugOutput, uniforms.debugOn), 1),
      );

      executors.set('P17_Present', (ctx) => {
        uniforms.showBackground.value = ctx.debugSignal === null ? 1 : 0;
        uniforms.debugGain.value = ctx.debugSignal === 'VelocityBuffer' ? 16 : 1;
        const tex = session.debugTarget(ctx.debugSignal).textures[0];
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
