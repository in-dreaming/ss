import { Color, Vector3 } from 'three/webgpu';
import {
  clamp,
  decodeNormal,
  dot,
  float,
  max,
  mix,
  normalize,
  pow,
  uniform,
  vec4,
  type TslUniform,
} from '../../platform/three/tsl.js';
import type { FrameContext, PassExecutor, RenderPassSpec } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import type { ShadowFeature } from './shadowFeature.js';
import { makePassSpec, type RenderFeature } from './types.js';

export const DIRECT_LIGHTING_PASS_SPECS: readonly RenderPassSpec[] = [
  makePassSpec(
    'P05a_DirectDiffuse',
    'P05a Direct diffuse irradiance + 3x3 shadow PCF',
    'direct',
    'M1',
    ['GBufferDepth'],
    ['DirectDiffuseIrradiance'],
    'direct',
    { optionalReads: ['ShadowDepth'] },
  ),
  makePassSpec(
    'P05b_DirectSpecular',
    'P05b Direct specular radiance + 3x3 shadow PCF',
    'direct',
    'M1',
    ['GBufferDepth'],
    ['DirectSpecularRadiance'],
    'direct',
    { optionalReads: ['ShadowDepth'] },
  ),
  makePassSpec(
    'P06_Source',
    'P06 SourceRadiance (contact before GI)',
    'source',
    'M2',
    ['DirectDiffuseIrradiance', 'AOFilteredDepth', 'GBufferDepth'],
    ['SourceRadiance'],
    'source',
  ),
];

export interface DirectLightingUniforms {
  readonly lightDirection: TslUniform<Vector3>;
  readonly lightDirectionView: TslUniform<Vector3>;
  readonly lightColor: TslUniform<Color>;
  readonly lightIntensity: TslUniform<number>;
}

export interface DirectLightingFeature extends RenderFeature {
  readonly uniforms: DirectLightingUniforms;
  update(ctx: FrameContext<RenderSession>): void;
  syncShadowSnapshot(snap: {
    shadowFar: number;
    shadowFilterRadius: number;
    shadowNormalBias: number;
    fogBaseHeight: number;
    lightDirection: Vector3;
  }): void;
}

export function createDirectLightingFeature(
  session: RenderSession,
  shadowFeature: ShadowFeature,
): DirectLightingFeature {
  const uniforms: DirectLightingUniforms = {
    lightDirection: uniform(new Vector3(0.4, 0.8, 0.3).normalize()),
    lightDirectionView: uniform(new Vector3(0.4, 0.8, 0.3).normalize()),
    lightColor: uniform(new Color(1, 0.96, 0.9)),
    lightIntensity: uniform(2.0),
  };

  session.registerUniforms({
    lightDirection: uniforms.lightDirection,
    lightDirectionView: uniforms.lightDirectionView,
    lightColor: uniforms.lightColor,
    lightIntensity: uniforms.lightIntensity,
  });

  session.onShadowFrustumChange((snap) => {
    shadowFeature.uniforms.shadowFar.value = snap.shadowFar;
    shadowFeature.uniforms.shadowFilterRadius.value = snap.shadowFilterRadius;
    shadowFeature.uniforms.shadowNormalBias.value = snap.shadowNormalBias;
    uniforms.lightDirection.value.copy(snap.lightDirection);
  });

  const syncShadowSnapshot = (snap: {
    shadowFar: number;
    shadowFilterRadius: number;
    shadowNormalBias: number;
    fogBaseHeight: number;
    lightDirection: Vector3;
  }): void => {
    session.notifyShadowFrustum(snap);
  };

  return {
    id: 'direct_lighting',
    passes: DIRECT_LIGHTING_PASS_SPECS,
    uniforms,
    syncShadowSnapshot,
    update(ctx: FrameContext<RenderSession>): void {
      const replayLights = ctx.replayFrame?.lights ?? [];
      if (replayLights.length > 0) {
        const light = replayLights.find((entry) => entry.enabled);
        if (light) {
          uniforms.lightIntensity.value = light.intensity;
          uniforms.lightColor.value = new Color(light.color[0], light.color[1], light.color[2]);
          const snap = session.shadowFrustum.updateLightDirection(light.position);
          if (snap) syncShadowSnapshot(snap);
        } else {
          uniforms.lightIntensity.value = 0;
        }
      } else {
        uniforms.lightIntensity.value = session.shadowFrustum.defaultLightIntensity;
        uniforms.lightColor.value.copy(session.shadowFrustum.defaultLightColor);
        const snap = session.shadowFrustum.restoreDefaultDirection();
        if (snap) syncShadowSnapshot(snap);
      }

      session.transparencyContext.lightColor.value.copy(uniforms.lightColor.value);
      session.transparencyContext.lightIntensity.value = uniforms.lightIntensity.value;
    },
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();
      const geometryMask = session.geometryMask();

      executors.set(
        'P05a_DirectDiffuse',
        session.writeSignalPass('DirectDiffuseIrradiance', () => {
          const albedo = session.gbufferSample(0).rgb;
          const n = normalize(decodeNormal(session.gbufferSample(1).rgb));
          const metallic = session.gbufferSample(2).a;
          const ndl = max(dot(n, normalize(uniforms.lightDirectionView)), 0);
          const diffuse = albedo
            .mul(uniforms.lightColor)
            .mul(uniforms.lightIntensity)
            .mul(ndl)
            .mul(float(1).sub(metallic))
            .div(Math.PI);
          const vis = shadowFeature.buildShadowVisibility(uniforms.lightDirectionView);
          return max(vec4(diffuse.mul(vis).mul(geometryMask), 1), vec4(0));
        }),
      );

      executors.set(
        'P05b_DirectSpecular',
        session.writeSignalPass('DirectSpecularRadiance', () => {
          const { position } = session.viewPosition();
          const n = normalize(decodeNormal(session.gbufferSample(1).rgb));
          const roughness = session.gbufferSample(1).a;
          const metallic = session.gbufferSample(2).a;
          const l = normalize(uniforms.lightDirectionView);
          const v = normalize(position.xyz.mul(-1));
          const h = normalize(l.add(v));
          const specPower = pow(float(2).div(max(roughness.mul(roughness), 0.02)), 2);
          const spec = pow(max(dot(n, h), 0), specPower).mul(mix(0.04, 1, metallic));
          const vis = shadowFeature.buildShadowVisibility(uniforms.lightDirectionView);
          return max(
            vec4(uniforms.lightColor, 1)
              .mul(spec)
              .mul(uniforms.lightIntensity)
              .div(Math.PI)
              .mul(vis)
              .mul(geometryMask),
            vec4(0),
          );
        }),
      );

      executors.set(
        'P06_Source',
        session.writeSignalPass('SourceRadiance', () => {
          const direct = session.sampleSignal('DirectDiffuseIrradiance').rgb;
          const emission = session.gbufferSample(2).rgb;
          const ao = clamp(session.sampleSignal('AOFilteredDepth').a, 0, 1);
          const occlusion = pow(ao, 1.5);
          return max(vec4(direct.add(emission).mul(occlusion).mul(geometryMask), 1), vec4(0));
        }),
      );

      return executors;
    },
  };
}
