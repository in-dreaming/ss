import {
  clamp,
  decodeNormal,
  dot,
  float,
  fract,
  max,
  min,
  mix,
  normalize,
  pow,
  reflect,
  step,
  texture,
  uniform,
  vec2,
  vec3,
  vec4,
  type TslUniform,
} from '../../platform/three/tsl.js';
import type { FrameContext, PassExecutor, RenderPassSpec } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import { makePassSpec, type RenderFeature } from './types.js';

export const REFLECTION_COMPOSE_PASS_SPECS: readonly RenderPassSpec[] = [
  makePassSpec(
    'P07c_ReflectionSource',
    'P07c ReflectionSourceHDR (no SSR feedback)',
    'reflection',
    'M2',
    ['DirectDiffuseIrradiance', 'DirectSpecularRadiance', 'GBufferDepth'],
    ['ReflectionSourceHDR'],
    'reflection_source',
    {
      optionalReads: ['IndirectDiffuseIrradiance'],
      condition: { kind: 'flag', path: 'reflection.enabled', equals: true },
    },
  ),
  makePassSpec(
    'P08_Specular',
    'P08 SSR + specular resolve',
    'specular',
    'M2',
    ['ReflectionSourceHDR', 'ConservativeHiZ', 'GBufferDepth'],
    ['IndirectSpecularRadiance'],
    'specular',
    {
      requiresFeatures: ['screen_space_reflection'],
      condition: { kind: 'flag', path: 'reflection.enabled', equals: true },
    },
  ),
  makePassSpec(
    'P10_OpaqueCompose',
    'P10 ClearOpaqueHDR',
    'compose',
    'M2',
    ['DirectDiffuseIrradiance', 'DirectSpecularRadiance', 'AOFilteredDepth', 'GBufferDepth'],
    ['ClearOpaqueHDR'],
    'compose',
    {
      optionalReads: ['IndirectDiffuseIrradiance', 'IndirectSpecularRadiance'],
    },
  ),
];

export interface ReflectionFeatureUniforms {
  readonly ssrStrength: TslUniform<number>;
  readonly reflectionFallback: TslUniform<number>;
}

export function createReflectionComposeFeature(
  session: RenderSession,
): RenderFeature & { readonly uniforms: ReflectionFeatureUniforms } {
  const uniforms: ReflectionFeatureUniforms = {
    ssrStrength: uniform(1),
    reflectionFallback: uniform(0),
  };

  session.registerUniforms({
    ssrStrength: uniforms.ssrStrength,
    reflectionFallback: uniforms.reflectionFallback,
  });

  return {
    id: 'reflection_compose',
    passes: REFLECTION_COMPOSE_PASS_SPECS,
    uniforms,
    update(ctx: FrameContext<RenderSession>): void {
      uniforms.ssrStrength.value = ctx.config.reflection.enabled
        ? ctx.config.reflection.scale * 2
        : 0;
      uniforms.reflectionFallback.value = ctx.config.reflection.fallback === 'environment'
        ? 1
        : ctx.config.reflection.fallback === 'probe'
          ? 2
          : 0;

      const strict = ctx.config.inputMode === 'strict_screen';
      const channels = ctx.replayFrame?.environment?.channels ?? null;
      session.envState.envDiffuseOn.value = !strict
        && Boolean(channels?.diffuseIrradiance)
        && ctx.config.lighting.environmentDiffuse
        ? 1
        : 0;
      session.envState.envSpecularOn.value = !strict
        && Boolean(channels?.specularRadiance)
        && ctx.config.lighting.environmentSpecular
        ? 1
        : 0;
      if (ctx.replayFrame?.environment) {
        session.envState.envIntensity.value = ctx.replayFrame.environment.intensity;
        session.envState.envRotation.value = ctx.replayFrame.environment.rotationRadians;
      }

      const amb = session.envState.envDiffuseOn.value > 0.5
        ? Math.min(0.45, 0.14 + session.envState.envIntensity.value * 0.18)
        : 0.08;
      session.transparencyContext.ambientColor.value.setRGB(amb * 0.95, amb * 0.98, amb * 1.05);
    },
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();
      const geometryMask = session.geometryMask();
      const f = session.frameUniforms;
      const env = session.envState;
      const envAllowed = float(1).sub(f.strictMiss);

      executors.set(
        'P07c_ReflectionSource',
        session.writeSignalPass('ReflectionSourceHDR', () => {
          const direct = session.sampleSignal('DirectDiffuseIrradiance').rgb;
          const spec = session.sampleSignal('DirectSpecularRadiance').rgb;
          const gi = session.sampleSignal('IndirectDiffuseIrradiance').rgb;
          const albedo = session.gbufferSample(0).rgb;
          const metallic = session.gbufferSample(2).a;
          const emission = session.gbufferSample(2).rgb;
          const envRaw = max(env.envTexNode.rgb.mul(env.envIntensity), vec3(0));
          const envAvg = envRaw.div(vec3(1).add(envRaw.div(4)));
          const envDiffuse = envAvg.mul(albedo).mul(float(1).sub(metallic))
            .mul(env.envDiffuseOn).mul(envAllowed);
          const indirect = gi.mul(albedo).mul(float(1).sub(metallic));
          return max(
            vec4(direct.add(spec).add(indirect).add(envDiffuse).add(emission).mul(geometryMask), 1),
            vec4(0),
          );
        }),
      );

      executors.set(
        'P08_Specular',
        session.writeSignalPass('IndirectSpecularRadiance', () => {
          const cVp = session.viewPosition();
          const origin = cVp.position.xyz;
          const n = normalize(decodeNormal(session.gbufferSample(1).rgb));
          const roughness = session.gbufferSample(1).a;
          const metallic = session.gbufferSample(2).a;
          const viewRay = normalize(origin);
          const reflDir = normalize(reflect(viewRay, n));
          const stepPhase = fract(f.frame.mul(0.6180339).add(f.jitter.x.mul(0.5).add(0.5)));
          const maxDist = clamp(cVp.z.mul(1.25), 2.2, 26);
          const startOffset = max(cVp.z.mul(0.025), float(0.07));
          const rayStart = origin.add(n.mul(startOffset));
          const thickness = max(cVp.z.mul(0.08), float(0.26));

          let hitColor = vec3(0, 0, 0);
          let hitWeight = float(0);
          let maxConf = float(0);
          const forwardOk = clamp(float(0.65).sub(reflDir.z).mul(3), 0, 1);
          const sceneDepthTex = session.sceneDepth.textures[0]!;

          for (let i = 1; i <= 24; i += 1) {
            const normI = float(i - 0.5).add(stepPhase.sub(0.5).mul(0.85)).div(24);
            const fracT = clamp(normI.mul(float(0.35).add(normI.mul(0.65))), 0.015, 1);
            const rayPos = rayStart.add(reflDir.mul(maxDist.mul(fracT)));
            const rayZ = max(rayPos.z.mul(-1), float(0.05));
            const rayNdcX = rayPos.x.div(rayZ.mul(f.camTanHalfFov).mul(f.camAspect));
            const rayNdcY = rayPos.y.div(rayZ.mul(f.camTanHalfFov));
            const p = vec2(rayNdcX.mul(0.5).add(0.5), float(0.5).sub(rayNdcY.mul(0.5)));
            const inScreen = step(0.005, p.x).mul(step(p.x, 0.995))
              .mul(step(0.005, p.y)).mul(step(p.y, 0.995));
            const edgeFade = clamp(
              min(min(p.x, float(1).sub(p.x)), min(p.y, float(1).sub(p.y))).mul(10),
              0,
              1,
            );
            const clampedP = clamp(p, vec2(0.001), vec2(0.999));
            const surf = texture(sceneDepthTex, clampedP);
            const surfZ = surf.g;
            const pen = rayZ.sub(surfZ);
            const localThick = thickness.mul(float(1).add(fracT.mul(1.5)));
            const enterSlab = clamp(pen.add(0.03).div(0.06), 0, 1);
            const exitSlab = clamp(float(1).sub(pen.div(localThick)), 0, 1);
            const hitStep = enterSlab.mul(exitSlab).mul(surf.a).mul(inScreen).mul(forwardOk);
            const firstHit = hitStep.mul(clamp(float(1).sub(maxConf.mul(2.5)), 0, 1));
            const radiance = session.sampleSignal('ReflectionSourceHDR', clampedP).rgb;
            hitColor = hitColor.add(radiance.mul(firstHit));
            hitWeight = hitWeight.add(firstHit);
            maxConf = max(maxConf, hitStep.mul(edgeFade));
          }
          const resolvedHit = hitColor.div(max(hitWeight, float(0.0001)));
          const gloss = clamp(float(1).sub(roughness.mul(0.85)), 0, 1);
          const cosV = clamp(dot(n, viewRay.mul(-1)), 0, 1);
          const fresnel = mix(float(0.04), float(1), metallic).add(
            float(1).sub(mix(float(0.04), float(1), metallic)).mul(pow(float(1).sub(cosV), 5)),
          ).mul(gloss);
          const conf = clamp(hitWeight.mul(1.5), 0, 1).mul(maxConf).mul(gloss);
          const ssrConfidence = clamp(conf.mul(clamp(uniforms.ssrStrength, 0, 1)), 0, 1).mul(geometryMask);
          return max(
            vec4(
              resolvedHit.mul(fresnel).mul(uniforms.ssrStrength).mul(ssrConfidence).mul(geometryMask),
              ssrConfidence,
            ),
            vec4(0),
          );
        }),
      );

      executors.set(
        'P10_OpaqueCompose',
        session.writeSignalPass('ClearOpaqueHDR', () => {
          const directDiffuse = session.sampleSignal('DirectDiffuseIrradiance').rgb;
          const directSpecular = session.sampleSignal('DirectSpecularRadiance').rgb;
          const giIncoming = session.sampleSignal('IndirectDiffuseIrradiance').rgb;
          const ssr = session.sampleSignal('IndirectSpecularRadiance');
          const ssrRadiance = ssr.rgb;
          const ssrConfidence = clamp(ssr.a, 0, 1);
          const emission = session.gbufferSample(2).rgb;
          const albedo = session.gbufferSample(0).rgb;
          const metallic = session.gbufferSample(2).a;
          const roughness = session.gbufferSample(1).a;
          const ao = clamp(session.sampleSignal('AOFilteredDepth').a, 0, 1);
          const diffuse = directDiffuse.add(
            giIncoming.mul(albedo).mul(float(1).sub(metallic)),
          );
          const envDiffRaw = max(env.envTexNode.rgb.mul(env.envIntensity), vec3(0));
          const envDiffAvg = envDiffRaw.div(vec3(1).add(envDiffRaw.div(4)));
          const envReflRaw = max(env.envReflTexNode.rgb.mul(env.envIntensity), vec3(0));
          const envReflAvg = envReflRaw.div(vec3(1).add(envReflRaw.div(6)));
          const envSpecSample = mix(envReflAvg, envDiffAvg, clamp(roughness.mul(roughness), 0, 1));
          const envDiffuse = envDiffAvg.mul(albedo).mul(float(1).sub(metallic)).mul(ao)
            .mul(env.envDiffuseOn).mul(envAllowed);
          const envSpecular = envSpecSample.mul(mix(0.04, 1, metallic))
            .mul(float(1).sub(roughness.mul(0.7))).mul(ao)
            .mul(env.envSpecularOn).mul(envAllowed);
          const fallbackOn = step(0.5, uniforms.reflectionFallback);
          const missEnv = envSpecSample.mul(mix(0.04, 1, metallic))
            .mul(float(1).sub(roughness.mul(0.7))).mul(ao).mul(envAllowed);
          const missProbe = envDiffAvg.mul(albedo).mul(0.25).mul(ao).mul(envAllowed);
          const fallbackRadiance = mix(missEnv, missProbe, step(1.5, uniforms.reflectionFallback))
            .mul(fallbackOn);
          const specular = ssrRadiance.add(
            envSpecular.add(fallbackRadiance).mul(float(1).sub(ssrConfidence)),
          );
          return max(
            vec4(
              diffuse.add(directSpecular).add(specular).add(emission).add(envDiffuse).mul(geometryMask),
              1,
            ),
            vec4(0),
          );
        }),
      );

      return executors;
    },
  };
}
