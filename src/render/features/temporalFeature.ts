import {
  clamp,
  float,
  makeFullscreenMaterial,
  max,
  min,
  mix,
  step,
  uniform,
  uv,
  vec2,
  vec4,
  type TslUniform,
} from '../../platform/three/tsl.js';
import type { FrameContext, PassExecutor, RenderPassSpec } from '../graph/types.js';
import { SPECULAR_HISTORY_SIGNAL } from '../reflection/specularResolve.js';
import type { RenderSession } from '../session/RenderSession.js';
import { makePassSpec, type RenderFeature } from './types.js';

export function buildTemporalPassSpecs(includeGiHistory = true): readonly RenderPassSpec[] {
  return [
    makePassSpec(
      'P15_TemporalOutput',
      'P15 TemporalOutput + velocity reprojection + transparency composite',
      'temporal',
      'M1',
      ['FoggedHDR', 'VelocityBuffer'],
      ['FinalHDR'],
      'temporal',
      {
        optionalReads: ['TransparentAccum'],
        historyReads: ['TemporalHistory'],
        usesHistory: true,
      },
    ),
    makePassSpec(
      'P16_HistoryCopy',
      'P16 HistoryCopy · persist unit-correct linear Temporal / GI / Specular histories',
      'post',
      'M1',
      ['FoggedHDR'],
      includeGiHistory
        ? ['TemporalHistory', 'GIHistory', SPECULAR_HISTORY_SIGNAL]
        : ['TemporalHistory'],
      'temporal',
      includeGiHistory
        ? { optionalReads: ['IndirectDiffuseIrradiance', 'IndirectSpecularRadiance'] }
        : {},
    ),
  ];
}

export const TEMPORAL_PASS_SPECS: readonly RenderPassSpec[] = buildTemporalPassSpecs(true);

export interface TemporalFeatureUniforms {
  readonly taaOn: TslUniform<number>;
  readonly historyValid: TslUniform<number>;
}

export function createTemporalFeature(
  session: RenderSession,
  initialTaa: boolean,
  includeGiHistory = true,
): RenderFeature & { readonly uniforms: TemporalFeatureUniforms } {
  const uniforms: TemporalFeatureUniforms = {
    taaOn: uniform(initialTaa ? 1 : 0),
    historyValid: uniform(0),
  };

  session.registerUniforms({
    taaOn: uniforms.taaOn,
    historyValid: uniforms.historyValid,
  });
  session.onResetHistory(() => {
    uniforms.historyValid.value = 0;
  });

  return {
    id: 'temporal_output',
    passes: buildTemporalPassSpecs(includeGiHistory),
    uniforms,
    update(ctx: FrameContext<RenderSession>): void {
      if (ctx.history.resetReason !== null) {
        uniforms.historyValid.value = 0;
      }
      uniforms.taaOn.value = ctx.config.post.taa ? 1 : 0;
    },
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();
      const f = session.frameUniforms;

      executors.set(
        'P15_TemporalOutput',
        session.writeSignalPass('FinalHDR', () => {
          const fogged = session.sampleSignal('FoggedHDR').rgb;
          const velocity = session.sampleSignal('VelocityBuffer').rg;
          const texel = vec2(1, 1).div(f.resolution);
          const rawHistoryUV = uv().sub(velocity).add(f.jitter.mul(texel));
          const inBounds = step(0, rawHistoryUV.x).mul(step(rawHistoryUV.x, 1))
            .mul(step(0, rawHistoryUV.y)).mul(step(rawHistoryUV.y, 1));
          const historyUV = clamp(rawHistoryUV, vec2(0), vec2(1));
          const previous = session.sampleSignal('TemporalHistory', historyUV).rgb;

          const n0 = session.sampleSignal('FoggedHDR', uv().add(vec2(texel.x, 0))).rgb;
          const n1 = session.sampleSignal('FoggedHDR', uv().add(vec2(texel.x.mul(-1), 0))).rgb;
          const n2 = session.sampleSignal('FoggedHDR', uv().add(vec2(0, texel.y))).rgb;
          const n3 = session.sampleSignal('FoggedHDR', uv().add(vec2(0, texel.y.mul(-1)))).rgb;
          const lo = min(min(min(n0, n1), min(n2, n3)), fogged);
          const hi = max(max(max(n0, n1), max(n2, n3)), fogged);
          const clamped = clamp(previous, lo, hi);

          const accum = session.sampleSignal('TransparentAccum');
          const transSuppress = float(1).sub(clamp(accum.a, 0, 1));
          const taaWeight = float(0.35)
            .mul(uniforms.taaOn)
            .mul(uniforms.historyValid)
            .mul(inBounds)
            .mul(transSuppress);
          const temporal = mix(fogged, clamped, taaWeight);
          const composited = accum.rgb.add(temporal.mul(float(1).sub(clamp(accum.a, 0, 1))));
          return max(vec4(composited.mul(f.exposure), 1), vec4(0));
        }),
      );

      const historyMaterial = makeFullscreenMaterial(
        () => vec4(session.sampleSignal('FoggedHDR').rgb, 1),
      );
      const giHistoryMaterial = includeGiHistory
        ? makeFullscreenMaterial(() => vec4(session.sampleSignal('IndirectDiffuseIrradiance').rgb, 1))
        : null;
      const specHistoryMaterial = includeGiHistory
        ? makeFullscreenMaterial(() => session.sampleSignal('IndirectSpecularRadiance'))
        : null;

      executors.set('P16_HistoryCopy', () => {
        session.clearSignalOverride('TemporalHistory');
        session.platform.quad.material = historyMaterial;
        session.platform.renderer.setRenderTarget(session.pool.current('TemporalHistory'));
        session.platform.quad.render(session.platform.renderer);
        session.pool.swap('TemporalHistory');
        uniforms.historyValid.value = 1;

        if (includeGiHistory && giHistoryMaterial && specHistoryMaterial) {
          session.clearSignalOverride('GIHistory');
          session.platform.quad.material = giHistoryMaterial;
          session.platform.renderer.setRenderTarget(session.pool.current('GIHistory'));
          session.platform.quad.render(session.platform.renderer);
          session.pool.swap('GIHistory');
          if (session.allUniforms['giHistoryValid']) {
            session.allUniforms['giHistoryValid'].value = 1;
          }

          session.clearSignalOverride(SPECULAR_HISTORY_SIGNAL);
          session.platform.quad.material = specHistoryMaterial;
          session.platform.renderer.setRenderTarget(session.pool.current(SPECULAR_HISTORY_SIGNAL));
          session.platform.quad.render(session.platform.renderer);
          session.pool.swap(SPECULAR_HISTORY_SIGNAL);
          if (session.allUniforms['specHistoryValid']) {
            session.allUniforms['specHistoryValid'].value = 1;
          }
        }
        session.platform.renderer.setRenderTarget(null);
      });

      return executors;
    },
  };
}
