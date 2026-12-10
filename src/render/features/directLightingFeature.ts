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
  mix,
  mrt,
  normalize,
  pow,
  screenUV,
  sqrt,
  step,
  struct,
  textureLevel,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
  type TslTextureNode,
  type TslUniform,
} from '../../platform/three/tsl.js';
import { accumulateDirectLights } from '../lighting/directLightLoop.js';
import { makeSun } from '../lighting/lightTypes.js';
import { LOCAL_SHADOW_ATLAS_SIGNAL } from '../lighting/shadowAtlas.js';
import { RESTIR_DI_SIGNAL } from '../lighting/restirDi.js';
import { SHADOW_BLOCKER_HIZ_SIGNAL } from '../lighting/shadowBlockerHierarchy.js';
import { SIGMA_SHADOW_SIGNAL } from '../lighting/sigmaShadow.js';
import type { FrameContext, PassExecutor, RenderPassSpec } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import type { ShadowFeature } from './shadowFeature.js';
import { AREA_LIGHT_PREFILTER_SIGNAL } from './areaLightPrefilterFeature.js';
import { DECAL_REACTIVE_SIGNAL } from './decalFeature.js';
import { LIGHT_CULL_SIGNAL } from './lightClusterFeature.js';
import { SHARED_VISIBILITY_SIGNAL } from '../transport/sharedVisibility.js';
import { BEND_SSS_SIGNAL } from '../lighting/bendSss.js';
import { CAUSTICS_MAP_SIGNAL } from '../materials/causticsNewton.js';
import { WEATHER_WETNESS_SIGNAL } from '../materials/weatherWetness.js';
import {
  MULTI_BOUNCE_MAX_ALBEDO,
  MULTI_BOUNCE_MAX_CONFIDENCE,
  MULTI_BOUNCE_MAX_GAIN,
} from '../transport/multiBounce.js';
import { makePassSpec, type RenderFeature } from './types.js';

export const DIRECT_LIGHTING_PASS_SPECS: readonly RenderPassSpec[] = [
  makePassSpec(
    'P05a_DirectDiffuse',
    'P05a+P06 Fused Direct & SourceRadiance (3-MRT diffuse + specular + source + pyramid)',
    'direct',
    'M1',
    ['GBufferDepth', 'AOFilteredDepth', 'VelocityBuffer'],
    ['DirectDiffuseIrradiance', 'DirectSpecularRadiance', 'SourceRadiance'],
    'direct',
    {
      optionalReads: [
        'ShadowDepth',
        LOCAL_SHADOW_ATLAS_SIGNAL,
        SHADOW_BLOCKER_HIZ_SIGNAL,
        SIGMA_SHADOW_SIGNAL,
        RESTIR_DI_SIGNAL,
        LIGHT_CULL_SIGNAL,
        AREA_LIGHT_PREFILTER_SIGNAL,
        DECAL_REACTIVE_SIGNAL,
        WEATHER_WETNESS_SIGNAL,
        SHARED_VISIBILITY_SIGNAL,
        BEND_SSS_SIGNAL,
        CAUSTICS_MAP_SIGNAL,
      ],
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
  /** §14.1 ReSTIR DI direct-lighting evaluation gate. */
  readonly restirDiEnabled: TslUniform<number>;
  /** §14.2 SIGMA-lite resolved sun-shadow denoiser gate. */
  readonly sigmaShadowEnabled: TslUniform<number>;
}

export interface DirectLightingFeature extends RenderFeature {
  readonly uniforms: DirectLightingUniforms;
  update(ctx: FrameContext<RenderSession>, includeAtmosphere?: boolean): void;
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
    restirDiEnabled: uniform(0),
    sigmaShadowEnabled: uniform(0),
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
    restirDiEnabled: uniforms.restirDiEnabled,
    sigmaShadowEnabled: uniforms.sigmaShadowEnabled,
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
    update(ctx: FrameContext<RenderSession>, includeAtmosphere = true): void {
      if (!includeAtmosphere) {
        // Non-atmosphere baselines (`forward_pbr_baseline`, `three_independent_baseline`)
        // must never inherit deferred physical-atmosphere TOD sun, Dynamic Sky IBL, or
        // atmosphere sky background even when `config.atmosphere.enabled` is true.
        session.atmosphere.uniforms.enabled.value = 0;
        session.atmosphere.uniforms.aerialOn.value = 0;
        session.atmosphere.uniforms.dynamicIblOn.value = 0;
        const fallbackTex = session.envState.textureRef.value;
        session.envState.envTexNode.value = fallbackTex;
        session.envState.envReflTexNode.value = fallbackTex;
        session.envState.envRotationMask.value = 1;
      }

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
      } else if (includeAtmosphere && ctx.config.atmosphere.enabled) {
        // §12.2 Hillaire 2020 TOD drives primary sun direction, physical transmitted
        // sun color temperature & intensity, and live shadow frustum orientation!
        const tod = session.atmosphere.syncConfig(ctx.config);
        uniforms.lightIntensity.value = tod.sunIntensity;
        uniforms.lightColor.value.setRGB(tod.sunColor[0], tod.sunColor[1], tod.sunColor[2]);
        const snap = session.shadowFrustum.updateLightDirection([
          tod.sunDirection[0],
          Math.max(tod.sunDirection[1], 0.06),
          tod.sunDirection[2],
        ]);
        if (snap) syncShadowSnapshot(snap);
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
      uniforms.restirDiEnabled.value = ctx.config.lighting.directMode === 'restir_di' ? 1 : 0;
      uniforms.sigmaShadowEnabled.value = (ctx.config.lighting.shadowDenoiser === 'sigma_lite' && ctx.config.lighting.shadowMaps) ? 1 : 0;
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
      const ltcEnabled = uniforms.ltcEnabled;
      const iesEnabled = uniforms.iesEnabled;
      const shapesEnabled = uniforms.shapesEnabled;
      const analyticDiskEnabled = uniforms.analyticDiskEnabled;
      const cosineQuadEnabled = uniforms.cosineQuadEnabled;

      // Multiplex BendSSS and SIGMA_SHADOW_SIGNAL through a single TextureNode so
      // P05a_DirectDiffuse stays strictly <= 16 sampled textures (WebGPU baseline).
      const sunAuxTexNode: TslTextureNode = textureLevel(session.bendSss.outputTexture, uv(), 0);

      // §10.2 Fused single-pass 3-MRT direct lighting + SourceRadiance (24 B/sample):
      // reads GBuffer + AO JBU ONCE, runs `accumulateDirectLights()` ONCE, and writes
      // `DirectDiffuseIrradiance` (#0), `DirectSpecularRadiance` (#1), and
      // `SourceRadiance` (#2) in a single fullscreen pass (eliminating P06_Source pass).
      const DirectMrtStruct = struct(
        { diffuse: 'vec4', specular: 'vec4', source: 'vec4' },
        'DirectSourceMrt',
      );
      const directLightingMaterial = new MeshBasicNodeMaterial();
      directLightingMaterial.depthTest = false;
      directLightingMaterial.depthWrite = false;
      directLightingMaterial.blending = NoBlending;
      {
        const directRes = Fn(() => {
          const { position, z } = session.viewPosition();
          const g0 = session.gbufferSample(0);
          const g1 = session.gbufferSample(1);
          const g2 = session.gbufferSample(2);
          const meta = session.gbufferMeta();
          const nView = session.decodeGBufferNormal();
          // §8.1 Specular AA (Tokuyoshi / Kaplanyan normal-derivative variance)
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
          const materialAO = clamp(abs(g2.a), 0, 1);
          const ao = clamp(session.sampleAoJbu().mul(materialAO), 0, 1);
          const worldPos = session.envState.viewToWorldPos(position.xyz);
          const worldN = session.envState.viewToWorldDir(nView);
          const sunCausticMod = session.caustics.sampleCausticsModTsl(worldPos, worldN);

          const result = accumulateDirectLights(session, {
            P: position.xyz,
            N: nView,
            V: normalize(position.xyz.mul(-1)),
            albedo: g0.rgb,
            roughness: aaRoughness,
            metallic: g0.a,
            screenUV,
            viewZ: z,
            surfaceMask: geometryMask,
            sunVisibility: shadowFeature.buildShadowVisibility(
              uniforms.lightDirectionView,
              undefined,
              undefined,
              {
                sunAuxTexNode,
                sigmaShadowEnabled: uniforms.sigmaShadowEnabled,
              },
            ),
            ltcEnabled,
            iesEnabled,
            shapesEnabled,
            analyticDiskEnabled,
            cosineQuadEnabled,
            ao,
            materialId: meta.materialId,
            isExtendedBrdf: meta.isExtendedBrdf,
            isHair: meta.isHair,
            extendedPbrEnabled: uniforms.extendedPbrEnabled,
            hairEnabled: uniforms.hairEnabled,
            sunCausticMod,
            restirDiEnabled: uniforms.restirDiEnabled,
          });

          // §1.7 / §6.1 FLAG_EMISSIVE_PROXY_COUPLED masks G2 emission from SourceRadiance
          const proxyMask = float(1).sub(meta.isProxyCoupled);
          const emission = g2.rgb.mul(proxyMask);
          const occlusion = pow(ao, 1.5);

          // §2.3 controlled chromatic multi-bounce feedback (strictly < 1 gain).
          // Guard-band confidence is computed directly in registers from `uv()` &
          // `guardScale` (keeping fragment storage-buffer count <= 8 WebGPU baseline).
          const metallic = clamp(g0.a, 0, 1);
          const diffuseRho = min(
            max(g0.rgb.mul(float(1).sub(metallic)), vec3(0)),
            vec3(MULTI_BOUNCE_MAX_ALBEDO),
          );
          const edgeX = float(1).sub(f.guardScale.x).mul(0.5);
          const edgeY = float(1).sub(f.guardScale.y).mul(0.5);
          const bandX = clamp(
            min(uv().x, float(1).sub(uv().x)).div(max(edgeX, float(0.0005))),
            0,
            1,
          );
          const bandY = clamp(
            min(uv().y, float(1).sub(uv().y)).div(max(edgeY, float(0.0005))),
            0,
            1,
          );
          const guardConf = mix(
            float(1),
            min(bandX, bandY),
            step(float(0.0005), max(edgeX, edgeY)),
          );
          const validity = min(
            guardConf.mul(geometryMask),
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
          const sourceRgb = result.diffuse.mul(occlusion).add(emission).add(feedback);

          return DirectMrtStruct(
            vec4(result.diffuse, 1),
            vec4(result.specular, 1),
            max(vec4(sourceRgb.mul(geometryMask), 1), vec4(0)),
          );
        })().toVar('directSourceMrt');
        assignMaterialNodes(directLightingMaterial, {
          mrtNode: mrt({
            output: directRes.get('diffuse'),
            directSpecular: directRes.get('specular'),
            sourceRadiance: directRes.get('source'),
          }),
        });
      }
      session.onDispose(() => {
        directLightingMaterial.dispose();
      });

      executors.set('P05a_DirectDiffuse', () => {
        session.clearSignalOverride('DirectDiffuseIrradiance');
        session.clearSignalOverride('DirectSpecularRadiance');
        session.clearSignalOverride('SourceRadiance');
        // Bind SIGMA-lite resolved visibility when active, else BendSSS wave-scanline texture.
        sunAuxTexNode.value = uniforms.sigmaShadowEnabled.value > 0.5
          ? session.pool.current(SIGMA_SHADOW_SIGNAL).textures[0]!
          : session.bendSss.outputTexture;
        const target = session.pool.current('DirectDiffuseIrradiance');
        session.platform.quad.material = directLightingMaterial;
        session.platform.renderer.setRenderTarget(target);
        session.platform.quad.render(session.platform.renderer);
        session.platform.renderer.setRenderTarget(null);
        // §14.1 When ReSTIR DI is active, run demodulated spatiotemporal bilateral
        // denoising (P07b/P09-grade edge-stopping) before building SourceRadiance mip chain.
        if (uniforms.restirDiEnabled.value > 0.5) {
          session.restirDi.runDirectDenoise(
            target,
            uniforms.multiBounceOn.value > 0.5 && uniforms.multiBounceHistoryValid.value > 0.5,
          );
        }
        // Build the 7-level Tent-filtered SourceRadiance mip chain directly from
        // attachment #2 (`sourceRadiance`) so P07a / RC cone gathers stay ghost-free.
        session.sourcePyramid.build(
          session.platform.renderer,
          session.platform.quad,
          session.pool.resolve('SourceRadiance'),
          2,
        );
      });

      return executors;
    },
  };
}
