import {
  abs,
  clamp,
  cos,
  decodeNormal,
  dot,
  float,
  floor,
  fract,
  max,
  mix,
  normalize,
  pow,
  sin,
  sqrt,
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

export const TRANSPORT_PASS_SPECS: readonly RenderPassSpec[] = [
  makePassSpec(
    'P07a_Transport',
    'P07a Shared screen transport (SSILVB)',
    'transport',
    'M2',
    ['SourceRadiance', 'GBufferDepth', 'AOFilteredDepth'],
    ['DirectionalRadiance'],
    'transport',
    {
      requiresFeatures: ['ssilvb_ao_diffuse'],
      condition: {
        kind: 'anyOf',
        conditions: [
          { kind: 'flag', path: 'transport.backend', equals: 'ssilvb' },
          { kind: 'flag', path: 'transport.backend', equals: 'radiance_cascades' },
        ],
      },
    },
  ),
  makePassSpec(
    'P07b_DiffuseResolve',
    'P07b Diffuse resolve / short history',
    'diffuse',
    'M2',
    ['DirectionalRadiance', 'AOFilteredDepth', 'GBufferDepth', 'VelocityBuffer'],
    ['IndirectDiffuseIrradiance'],
    'reconstruction',
    {
      historyReads: ['GIHistory'],
      usesHistory: true,
    },
  ),
];

export interface TransportFeatureUniforms {
  readonly giStrength: TslUniform<number>;
  readonly giHistoryValid: TslUniform<number>;
}

export function createSsilvbTransportFeature(
  session: RenderSession,
): RenderFeature & { readonly uniforms: TransportFeatureUniforms } {
  const uniforms: TransportFeatureUniforms = {
    giStrength: uniform(1),
    giHistoryValid: uniform(0),
  };

  session.registerUniforms({
    giStrength: uniforms.giStrength,
    giHistoryValid: uniforms.giHistoryValid,
  });
  session.onResetHistory(() => {
    uniforms.giHistoryValid.value = 0;
  });

  return {
    id: 'ssilvb_transport',
    passes: TRANSPORT_PASS_SPECS,
    uniforms,
    update(ctx: FrameContext<RenderSession>): void {
      if (ctx.history.resetReason !== null) {
        uniforms.giHistoryValid.value = 0;
      }
      uniforms.giStrength.value = ctx.config.transport.backend === 'none'
        ? 0
        : ctx.config.transport.scale * 2;
      const strict = ctx.config.inputMode === 'strict_screen';
      const channels = ctx.replayFrame?.environment?.channels ?? null;
      session.envState.giMissFallbackOn.value = !strict && Boolean(channels?.giMissFallback) ? 1 : 0;
    },
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();
      const geometryMask = session.geometryMask();
      const f = session.frameUniforms;
      const env = session.envState;
      const envAllowed = float(1).sub(f.strictMiss);

      const pixelCoord = floor(uv().mul(f.resolution));
      const ign = fract(
        float(52.9829189).mul(
          fract(
            pixelCoord.x.mul(0.06711056)
              .add(pixelCoord.y.mul(0.00583715))
              .add(f.frame.mul(0.75487766)),
          ),
        ),
      );

      executors.set(
        'P07a_Transport',
        session.writeSignalPass('DirectionalRadiance', () => {
          const cVp = session.viewPosition();
          const centerPos = cVp.position.xyz;
          const n = normalize(decodeNormal(session.gbufferSample(1).rgb));
          const depth = session.sampleSignal('AOFilteredDepth').r;
          const radius = clamp(float(0.28).add(depth.mul(0.20)), 0.18, 0.45);
          const phase = ign.mul(6.2831853).add(f.jitter.x.mul(1.3)).add(f.jitter.y.mul(0.7));
          const radialJitter = fract(ign.mul(1.6180339).add(f.jitter.y.mul(0.5)));
          const texel = vec2(1, 1).div(f.resolution);
          const maxWorldRange = max(cVp.z.mul(1.35), float(4.2));
          let accum = vec3(0, 0, 0);
          let missFraction = float(0);
          for (let i = 0; i < 12; i += 1) {
            const angle = float(i * 2.399963).add(phase);
            const r = radius.mul(float(i).add(radialJitter).add(0.25).div(12.25));
            const offset = vec2(cos(angle), sin(angle)).mul(r).add(f.jitter.mul(texel));
            const tapUV = clamp(uv().add(offset), vec2(0.002), vec2(0.998));
            const sVp = session.viewPositionAt(tapUV);
            const tapN = normalize(decodeNormal(session.gbufferSample(1, tapUV).rgb));
            const diff = sVp.position.xyz.sub(centerPos);
            const dist = sqrt(max(dot(diff, diff), float(0.0025)));
            const dir = diff.div(dist);
            const cosRecv = max(dot(n, dir), float(0));
            const cosEmit = max(dot(tapN, dir.mul(-1)), float(0));
            const radiosityW = cosRecv.mul(cosEmit).mul(4.5);
            const localW = clamp(float(1).sub(abs(sVp.normDepth.sub(depth)).mul(14)), 0, 1)
              .mul(clamp(dot(n, tapN), 0.1, 1))
              .mul(0.35);
            const rangeAtten = clamp(float(1).sub(dist.div(maxWorldRange)), 0, 1);
            const rawRadiance = session.sampleSignal('SourceRadiance', tapUV).rgb;
            const clampedRadiance = rawRadiance.div(vec3(1).add(rawRadiance.mul(0.45)));
            const weight = radiosityW.add(localW).mul(rangeAtten).mul(sVp.geom);
            accum = accum.add(clampedRadiance.mul(weight));
            missFraction = missFraction.add(float(1).sub(sVp.geom));
          }
          const gi = accum.div(12).mul(uniforms.giStrength);
          const envMissRaw = max(env.envMissTexNode.rgb.mul(env.envIntensity), vec3(0));
          const envMiss = envMissRaw.div(vec3(1).add(envMissRaw));
          const miss = envMiss.mul(env.giMissFallbackOn).mul(envAllowed).mul(missFraction.div(12));
          return max(vec4(gi.add(miss).mul(geometryMask), 1), vec4(0));
        }),
      );

      executors.set(
        'P07b_DiffuseResolve',
        session.writeSignalPass('IndirectDiffuseIrradiance', () => {
          const texel = vec2(1, 1).div(f.resolution);
          const centerDepth = session.sampleSignal('AOFilteredDepth').r;
          const centerN = normalize(decodeNormal(session.gbufferSample(1).rgb));
          let spatial = session.sampleSignal('DirectionalRadiance').rgb.mul(2);
          let sw = float(2);
          const crossOffsets = [
            [1.5, 0], [-1.5, 0], [0, 1.5], [0, -1.5],
            [1.5, 1.5], [-1.5, -1.5], [1.5, -1.5], [-1.5, 1.5],
          ] as const;
          for (const [ox, oy] of crossOffsets) {
            const p = clamp(uv().add(vec2(ox, oy).mul(texel)), vec2(0.001), vec2(0.999));
            const td = session.sampleSignal('AOFilteredDepth', p).r;
            const tn = normalize(decodeNormal(session.gbufferSample(1, p).rgb));
            const w = clamp(float(1).sub(abs(td.sub(centerDepth)).mul(50)), 0, 1)
              .mul(pow(max(dot(centerN, tn), float(0)), 4));
            spatial = spatial.add(session.sampleSignal('DirectionalRadiance', p).rgb.mul(w));
            sw = sw.add(w);
          }
          const noisy = spatial.div(max(sw, float(0.001)));
          const velocity = session.sampleSignal('VelocityBuffer').rg;
          const rawUV = uv().sub(velocity).add(f.jitter.mul(texel));
          const inBounds = step(0, rawUV.x).mul(step(rawUV.x, 1))
            .mul(step(0, rawUV.y)).mul(step(rawUV.y, 1));
          const historyUV = clamp(rawUV, vec2(0), vec2(1));
          const previous = session.sampleSignal('GIHistory', historyUV).rgb;
          const historyWeight = clamp(uniforms.giStrength.mul(0.35), 0, 0.6)
            .mul(uniforms.giHistoryValid)
            .mul(inBounds);
          return max(vec4(mix(noisy, previous, historyWeight).mul(geometryMask), 1), vec4(0));
        }),
      );

      return executors;
    },
  };
}
