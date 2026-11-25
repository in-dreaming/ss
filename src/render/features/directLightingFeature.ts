import { Color, MeshBasicNodeMaterial, NoBlending, Vector3 } from 'three/webgpu';
import {
  Fn,
  abs,
  assignMaterialNodes,
  clamp,
  dFdx,
  dFdy,
  dot,
  float,
  max,
  min,
  mrt,
  normalize,
  pow,
  screenUV,
  sqrt,
  step,
  struct,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
  type TslUniform,
} from '../../platform/three/tsl.js';
import { accumulateDirectLights } from '../lighting/directLightLoop.js';
import { makeSun } from '../lighting/lightTypes.js';
import { LOCAL_SHADOW_ATLAS_SIGNAL } from '../lighting/shadowAtlas.js';
import type { FrameContext, PassExecutor, RenderPassSpec } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import type { ShadowFeature } from './shadowFeature.js';
import { AREA_LIGHT_PREFILTER_SIGNAL } from './areaLightPrefilterFeature.js';
import { DECAL_REACTIVE_SIGNAL } from './decalFeature.js';
import { LIGHT_CULL_SIGNAL } from './lightClusterFeature.js';
import { SHARED_VISIBILITY_SIGNAL } from '../transport/sharedVisibility.js';
import {
  MULTI_BOUNCE_MAX_ALBEDO,
  MULTI_BOUNCE_MAX_CONFIDENCE,
  MULTI_BOUNCE_MAX_GAIN,
} from '../transport/multiBounce.js';
import { makePassSpec, type RenderFeature } from './types.js';

export const DIRECT_LIGHTING_PASS_SPECS: readonly RenderPassSpec[] = [
  makePassSpec(
    'P05a_DirectDiffuse',
    'P05a Direct lighting (2-MRT diffuse + specular) · clustered multi-light GGX + LTC',
    'direct',
    'M1',
    ['GBufferDepth', 'AOFilteredDepth'],
    ['DirectDiffuseIrradiance', 'DirectSpecularRadiance'],
    'direct',
    { optionalReads: ['ShadowDepth', LOCAL_SHADOW_ATLAS_SIGNAL, LIGHT_CULL_SIGNAL, AREA_LIGHT_PREFILTER_SIGNAL, DECAL_REACTIVE_SIGNAL] },
  ),
  makePassSpec(
    'P06_Source',
    'P06 SourceRadiance (contact shadow before GI)',
    'source',
    'M2',
    ['DirectDiffuseIrradiance', 'AOFilteredDepth', 'GBufferDepth', 'VelocityBuffer'],
    ['SourceRadiance'],
    'source',
    {
      optionalReads: ['ShadowDepth', LOCAL_SHADOW_ATLAS_SIGNAL, SHARED_VISIBILITY_SIGNAL],
      historyReads: ['GIHistory'],
      usesHistory: true,
    },
  ),
];

export interface DirectLightingUniforms {
  readonly lightDirection: TslUniform<Vector3>;
  readonly lightDirectionView: TslUniform<Vector3>;
  readonly lightColor: TslUniform<Color>;
  readonly lightIntensity: TslUniform<number>;
  readonly ltcEnabled: TslUniform<number>;
  readonly iesEnabled: TslUniform<number>;
  /** §1.7 extended emitter gate (shared by deferred P05a/b and forward F02). */
  readonly shapesEnabled: TslUniform<number>;
  /** §1.7 M4 analytic ltc_disk gate (shared by deferred P05a/b and forward F02). */
  readonly analyticDiskEnabled: TslUniform<number>;
  /** §1.9 cosine-space textured quad gate (shared by deferred and forward). */
  readonly cosineQuadEnabled: TslUniform<number>;
  /** §2.3 controlled multi-bounce feedback gate + history validity. */
  readonly multiBounceOn: TslUniform<number>;
  readonly multiBounceHistoryValid: TslUniform<number>;
  /** §6.5 extended PBR (Clearcoat/Sheen/Anisotropy/Iridescence) & Hair gates. */
  readonly extendedPbrEnabled: TslUniform<number>;
  readonly hairEnabled: TslUniform<number>;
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
    ltcEnabled: uniform(1),
    iesEnabled: uniform(1),
    shapesEnabled: uniform(1),
    analyticDiskEnabled: uniform(1),
    cosineQuadEnabled: uniform(1),
    multiBounceOn: uniform(0),
    multiBounceHistoryValid: uniform(0),
    extendedPbrEnabled: uniform(1),
    hairEnabled: uniform(1),
  };

  session.registerUniforms({
    lightDirection: uniforms.lightDirection,
    lightDirectionView: uniforms.lightDirectionView,
    lightColor: uniforms.lightColor,
    lightIntensity: uniforms.lightIntensity,
    ltcEnabled: uniforms.ltcEnabled,
    iesEnabled: uniforms.iesEnabled,
    shapesEnabled: uniforms.shapesEnabled,
    analyticDiskEnabled: uniforms.analyticDiskEnabled,
    cosineQuadEnabled: uniforms.cosineQuadEnabled,
    multiBounceOn: uniforms.multiBounceOn,
    multiBounceHistoryValid: uniforms.multiBounceHistoryValid,
    extendedPbrEnabled: uniforms.extendedPbrEnabled,
    hairEnabled: uniforms.hairEnabled,
  });

  session.onResetHistory(() => {
    // A camera/disocclusion/lighting-revision reset must drop the feedback,
    // otherwise a light-off step would keep re-injecting stale energy.
    uniforms.multiBounceHistoryValid.value = 0;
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
      // Legacy single-sun replay path still drives the primary directional
      // light. Only a DIRECTIONAL replay state may do that: picking the first
      // enabled light would turn a point light's world position into a ghost
      // sun direction (and double-bill the sun alongside the real point).
      const replayLights = ctx.replayFrame?.lights ?? [];
      if (replayLights.length > 0) {
        const light = replayLights.find(
          (entry) => entry.enabled
            && (entry.type === undefined || entry.type === 'directional'),
        );
        if (light) {
          uniforms.lightIntensity.value = light.intensity;
          uniforms.lightColor.value = new Color(light.color[0], light.color[1], light.color[2]);
          const snap = session.shadowFrustum.updateLightDirection(light.position);
          if (snap) syncShadowSnapshot(snap);
        } else {
          // A multi-light replay with NO directional state is a local-light
          // only scene. The sun must be dark, not synthesised from a point
          // light's position (the old `find(entry => enabled)` bug).
          uniforms.lightIntensity.value = 0;
        }
      } else {
        uniforms.lightIntensity.value = session.shadowFrustum.defaultLightIntensity;
        uniforms.lightColor.value.copy(session.shadowFrustum.defaultLightColor);
        const snap = session.shadowFrustum.restoreDefaultDirection();
        if (snap) syncShadowSnapshot(snap);
      }

      uniforms.ltcEnabled.value = ctx.config.lighting.ltcAreaLights ? 1 : 0;
      uniforms.iesEnabled.value = ctx.config.lighting.iesProfiles ? 1 : 0;
      uniforms.shapesEnabled.value = ctx.config.lighting.extendedLightShapes ? 1 : 0;
      uniforms.analyticDiskEnabled.value = ctx.config.lighting.analyticDiskLtc ? 1 : 0;
      uniforms.cosineQuadEnabled.value = ctx.config.lighting.cosineSpaceQuadUv ? 1 : 0;
      uniforms.multiBounceOn.value = ctx.config.transport.multiBounce ? 1 : 0;
      uniforms.extendedPbrEnabled.value = ctx.config.materials.extendedPbr ? 1 : 0;
      uniforms.hairEnabled.value = ctx.config.materials.hair ? 1 : 0;
      if (ctx.history.resetReason === null) uniforms.multiBounceHistoryValid.value = 1;

      const d = uniforms.lightDirection.value;
      const c = uniforms.lightColor.value;
      const sun = makeSun(
        [d.x, d.y, d.z],
        [c.r, c.g, c.b],
        uniforms.lightIntensity.value,
        ctx.config.lighting.shadowAngularRadius,
        ctx.config.lighting.shadowMaps,
      );
      // §1.4: allocate CSM + local shadow slots BEFORE the light buffer is
      // packed (v3.w carries the slot index) and before the depth maps render.
      session.shadowAtlas.update(ctx, sun);
      const revision = session.lights.update(
        session.platform.camera,
        sun,
        ctx.replayFrame,
        session.shadowSlots,
        ctx.config.lighting.maxLights,
      );
      if (revision.changed) session.invalidateLightingHistory();

      session.transparencyContext.lightColor.value.copy(uniforms.lightColor.value);
      session.transparencyContext.lightIntensity.value = uniforms.lightIntensity.value;
    },
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();
      const geometryMask = session.geometryMask();
      const f = session.frameUniforms;
      const field = session.sharedVisibility;
      const ltcEnabled = uniforms.ltcEnabled;
      const iesEnabled = uniforms.iesEnabled;
      const shapesEnabled = uniforms.shapesEnabled;
      const analyticDiskEnabled = uniforms.analyticDiskEnabled;
      const cosineQuadEnabled = uniforms.cosineQuadEnabled;

      const surfaceInputs = () => {
        const { position, z } = session.viewPosition();
        const g0 = session.gbufferSample(0);
        const g1 = session.gbufferSample(1);
        const g2 = session.gbufferSample(2);
        const meta = session.gbufferMeta();
        const nView = session.decodeGBufferNormal();
        // §8.1 Specular AA (Tokuyoshi / Kaplanyan normal-derivative variance):
        // widens high-frequency hair-strand specular roughness prior to shading
        // to suppress sub-pixel hair shimmer alongside TAA reactive protection.
        const dndx = dFdx(nView);
        const dndy = dFdy(nView);
        const normalVariance = min(
          dot(dndx, dndx).add(dot(dndy, dndy)).mul(0.25),
          float(0.18),
        );
        const baseRough = clamp(g1.b, 0.04, 1);
        const aaRoughness = sqrt(
          clamp(baseRough.mul(baseRough).add(normalVariance.mul(meta.isHair)), 0.0016, 1),
        );
        return {
          P: position.xyz,
          N: nView,
          V: normalize(position.xyz.mul(-1)),
          albedo: g0.rgb,
          roughness: aaRoughness,
          metallic: g0.a,
          screenUV,
          viewZ: z,
          surfaceMask: geometryMask,
          sunVisibility: shadowFeature.buildShadowVisibility(uniforms.lightDirectionView),
          ltcEnabled,
          iesEnabled,
          shapesEnabled,
          analyticDiskEnabled,
          cosineQuadEnabled,
          ao: clamp(session.sampleAoJbu().mul(clamp(abs(g2.a), 0, 1)), 0, 1),
          materialId: meta.materialId,
          isExtendedBrdf: meta.isExtendedBrdf,
          isHair: meta.isHair,
          extendedPbrEnabled: uniforms.extendedPbrEnabled,
          hairEnabled: uniforms.hairEnabled,
        };
      };

      // Single-pass 2-MRT direct lighting: runs `accumulateDirectLights()` ONCE
      // per fragment and writes both `DirectDiffuseIrradiance` (attachment #0)
      // and `DirectSpecularRadiance` (attachment #1), halving direct-light GPU cost.
      const DirectMrtStruct = struct({ diffuse: 'vec4', specular: 'vec4' }, 'DirectLightingMrt');
      const directLightingMaterial = new MeshBasicNodeMaterial();
      directLightingMaterial.depthTest = false;
      directLightingMaterial.depthWrite = false;
      directLightingMaterial.blending = NoBlending;
      {
        const directRes = Fn(() => {
          const result = accumulateDirectLights(session, surfaceInputs());
          return DirectMrtStruct(vec4(result.diffuse, 1), vec4(result.specular, 1));
        })().toVar('directMrt');
        assignMaterialNodes(directLightingMaterial, {
          mrtNode: mrt({
            output: directRes.get('diffuse'),
            directSpecular: directRes.get('specular'),
          }),
        });
      }
      session.onDispose(() => {
        directLightingMaterial.dispose();
      });

      executors.set('P05a_DirectDiffuse', () => {
        session.clearSignalOverride('DirectDiffuseIrradiance');
        session.clearSignalOverride('DirectSpecularRadiance');
        const target = session.pool.current('DirectDiffuseIrradiance');
        session.platform.quad.material = directLightingMaterial;
        session.platform.renderer.setRenderTarget(target);
        session.platform.quad.render(session.platform.renderer);
        session.platform.renderer.setRenderTarget(null);
      });

      const writeSourceBase = session.writeSignalPass('SourceRadiance', () => {
        const direct = session.sampleSignal('DirectDiffuseIrradiance').rgb;
        // §1.7 / §6.1 FLAG_EMISSIVE_PROXY_COUPLED (G1.a bit 5): marks a small,
        // bright emissive fixture whose energy is carried by an analytic proxy
        // light. Its G2 emission stays visible to the camera / bloom but is
        // MASKED here so P06_Source never double-bills it into SSILVB/SSR.
        const meta = session.gbufferMeta();
        const proxyMask = float(1).sub(meta.isProxyCoupled);
        const g2 = session.gbufferSample(2);
        const emission = g2.rgb.mul(proxyMask);
        const materialAO = clamp(abs(g2.a), 0, 1);
        const ao = clamp(session.sampleAoJbu().mul(materialAO), 0, 1);
        const occlusion = pow(ao, 1.5);
        // NO contact term here. Screen-space contact shadow is folded into
        // the sun visibility by shadowSampling.buildSunShadowVisibility, so
        // it already reached `direct` (P05a/P05b) and forward F02. Applying
        // it again would double-darken direct light AND dim emissive
        // surfaces, which must never receive a shadow.

        // §2.3 controlled chromatic multi-bounce feedback:
        // L_source = L_e + E_direct_occluded + (rho_rgb * (1 - metallic) / pi) * w_valid * E_indirect,t-1.
        // Every RGB channel gain is strictly bounded by MULTI_BOUNCE_MAX_GAIN
        // (< 0.22), preserving surface colour absorption across bounces and
        // excluding metallic surfaces without any per-frame hard clamp.
        // Emissive radiance `L_e` and already-occluded GI feedback are NOT
        // multiplied by local AO (`doc §6.2`).
        const g0 = session.gbufferSample(0);
        const albedo = g0.rgb;
        const metallic = clamp(g0.a, 0, 1);
        const diffuseRho = min(
          max(albedo.mul(float(1).sub(metallic)), vec3(0)),
          vec3(MULTI_BOUNCE_MAX_ALBEDO),
        );
        const validity = min(
          clamp(field.readField1(uv()).z, 0, 1),
          float(MULTI_BOUNCE_MAX_CONFIDENCE),
        );
        const gainRgb = min(
          diffuseRho.mul(validity).div(Math.PI),
          vec3(MULTI_BOUNCE_MAX_GAIN),
        ).mul(uniforms.multiBounceOn).mul(uniforms.multiBounceHistoryValid);
        const velocity = session.sampleSignal('VelocityBuffer').rg;
        const rawUV = uv().sub(velocity);
        const inBounds = step(0, rawUV.x).mul(step(rawUV.x, 1))
          .mul(step(0, rawUV.y)).mul(step(rawUV.y, 1));
        const previous = session
          .sampleSignal('GIHistory', clamp(rawUV, vec2(0), vec2(1)))
          .rgb.mul(inBounds);
        const feedback = previous.mul(gainRgb);
        const sourceRgb = direct.mul(occlusion).add(emission).add(feedback);
        return max(
          vec4(sourceRgb.mul(geometryMask), 1),
          vec4(0),
        );
      });

      executors.set('P06_Source', () => {
        writeSourceBase();
        // Build the 4-level Tent-filtered SourceRadiance mip chain (`doc §5.1 P06`)
        // so P07a / RC cone gathers never pinhole-project sharp rectangular ghosts.
        session.sourcePyramid.build(
          session.platform.renderer,
          session.platform.quad,
          session.pool.resolve('SourceRadiance'),
        );
      });

      return executors;
    },
  };
}
