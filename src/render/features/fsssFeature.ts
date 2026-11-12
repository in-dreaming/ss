import {
  abs,
  clamp,
  float,
  makeFullscreenMaterial,
  max,
  mix,
  pow,
  step,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
  type TslUniform,
} from '../../platform/three/tsl.js';
import type { FrameContext, PassExecutor, RenderPassSpec } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import { makePassSpec, type RenderFeature } from './types.js';

export const FSSS_PASS_SPEC: RenderPassSpec = makePassSpec(
  'P13_FSSS',
  'P13 FSSS-A · depth-guided bilateral optical-depth scatter',
  'fsss',
  'M3',
  ['OpaqueFogHDR', 'AOFilteredDepth', 'GBufferDepth'],
  ['FoggedHDR'],
  'fsss',
  {
    optionalReads: ['FogPrefix'],
    condition: {
      kind: 'anyOf',
      conditions: [
        { kind: 'flag', path: 'fsss.variant', equals: 'normalized_multiscale_a' },
        { kind: 'flag', path: 'fsss.variant', equals: 'paper_b' },
      ],
    },
  },
);

export interface FsssFeatureUniforms {
  readonly fsssStrength: TslUniform<number>;
  readonly fsssSpread: TslUniform<number>;
  readonly fsssScale: TslUniform<number>;
  readonly fsssMipLevels: TslUniform<number>;
  readonly fsssOpticalDepthPower: TslUniform<number>;
}

/**
 * Independent P13 FSSS-A feature (separated from P12_FogCompose).
 *
 * Architectural win:
 *  - When `fsss.variant === 'off'`, `RenderGraph.compile()` disables `P13_FSSS`
 *    completely and binds `FoggedHDR` -> `OpaqueFogHDR` via passthrough fallback.
 *  - When `fsss.enabled === false` or `strength <= 0`, `P13_FSSS` aliases
 *    `FoggedHDR` directly to `OpaqueFogHDR` in `ResourcePool` — zero draw calls
 *    and zero 20-tap GPU texture bandwidth!
 */
export function createFsssFeature(
  session: RenderSession,
): RenderFeature & { readonly uniforms: FsssFeatureUniforms } {
  const uniforms: FsssFeatureUniforms = {
    fsssStrength: uniform(0),
    fsssSpread: uniform(0.02),
    fsssScale: uniform(0.25),
    fsssMipLevels: uniform(5),
    fsssOpticalDepthPower: uniform(1),
  };

  session.registerUniforms({
    fsssStrength: uniforms.fsssStrength,
    fsssSpread: uniforms.fsssSpread,
    fsssScale: uniforms.fsssScale,
    fsssMipLevels: uniforms.fsssMipLevels,
    fsssOpticalDepthPower: uniforms.fsssOpticalDepthPower,
  });

  return {
    id: 'fsss_a',
    passes: [FSSS_PASS_SPEC],
    uniforms,
    update(ctx: FrameContext<RenderSession>): void {
      uniforms.fsssStrength.value = ctx.config.fsss.enabled && ctx.config.fsss.variant !== 'off'
        ? ctx.config.fsss.strength
        : 0;
      uniforms.fsssSpread.value = ctx.config.fsss.spreadScreenFraction;
      uniforms.fsssScale.value = ctx.config.fsss.scale;
      uniforms.fsssMipLevels.value = ctx.config.fsss.mipLevels;
      uniforms.fsssOpticalDepthPower.value = ctx.config.fsss.opticalDepthPower;
    },
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();
      const geometryMask = session.geometryMask();

      const scatterMaterial = makeFullscreenMaterial(() => {
        const fogged = session.sampleSignal('OpaqueFogHDR').rgb;
        const prefix = session.sampleSignal('FogPrefix');
        const centerDepth = session.sampleSignal('AOFilteredDepth').r;
        const transmittance = mix(float(1), prefix.a, geometryMask);
        const tau = float(1).sub(transmittance);
        const odFactor = pow(max(tau, float(0)), uniforms.fsssOpticalDepthPower);
        const radius = uniforms.fsssSpread.mul(odFactor).mul(float(0.5).add(uniforms.fsssScale));

        let blurred = vec3(0, 0, 0);
        let wsum = float(0);
        for (let s = 0; s < 5; s += 1) {
          const stride = Math.pow(2, s);
          const active = step(float(s), max(uniforms.fsssMipLevels.sub(1), float(0)));
          const baseW = float(1 / (s + 1)).mul(active);
          for (let k = 0; k < 4; k += 1) {
            const angle = k * 1.5707963 + s * 0.3926991;
            const offset = vec2(Math.cos(angle), Math.sin(angle)).mul(radius.mul(stride));
            const tapUV = clamp(uv().add(offset), vec2(0.001), vec2(0.999));
            const tapDepth = session.sampleSignal('AOFilteredDepth', tapUV).r;
            const depthWeight = mix(
              float(1),
              clamp(float(1).sub(abs(tapDepth.sub(centerDepth)).mul(25)), 0.05, 1),
              step(float(0.0001), radius),
            );
            const w = baseW.mul(depthWeight);
            const c = session.sampleSignal('OpaqueFogHDR', tapUV).rgb;
            blurred = blurred.add(c.mul(w));
            wsum = wsum.add(w);
          }
        }
        const diffuse = blurred.div(max(wsum, float(0.0001)));
        return max(vec4(mix(fogged, diffuse, clamp(uniforms.fsssStrength, 0, 1)), 1), vec4(0));
      });

      executors.set('P13_FSSS', (ctx) => {
        if (!ctx.config.fsss.enabled || ctx.config.fsss.variant === 'off' || ctx.config.fsss.strength <= 0) {
          // Skip all 20 bilateral texture taps when FSSS is off: zero-copy alias!
          session.aliasSignal('FoggedHDR', 'OpaqueFogHDR');
          return;
        }
        session.clearSignalOverride('FoggedHDR');
        const target = session.pool.current('FoggedHDR');
        session.platform.quad.material = scatterMaterial;
        session.platform.renderer.setRenderTarget(target);
        session.platform.quad.render(session.platform.renderer);
        session.platform.renderer.setRenderTarget(null);
        session.pool.swap('FoggedHDR');
      });

      return executors;
    },
  };
}
