import { Color, Vector3 } from 'three/webgpu';
import {
  Fn,
  If,
  abs,
  clamp,
  dot,
  dotMatrixRows,
  float,
  max,
  mix,
  normalize,
  pow,
  reflect,
  select,
  sqrt,
  step,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
  type TslNode,
  type TslUniform,
} from '../../platform/three/tsl.js';
import type { FrameContext, LocalSignal, PassExecutor, RenderPassSpec } from '../graph/types.js';
import {
  PLANAR_REFLECTION_SIGNAL,
  REFLECTION_PROBE_ATLAS_SIGNAL,
} from '../reflection/reflectionProbes.js';
import {
  SPECULAR_HISTORY_SIGNAL,
  SSR_HIT_BUFFER_SIGNAL,
  buildSpecularResolveNode,
  specularHistoryAlphaFromMaxFrames,
} from '../reflection/specularResolve.js';
import {
  SSR_RAY_PDF_SIGNAL,
  buildSsrHitTraceMrtMaterial,
} from '../reflection/ssrRayMarch.js';
import { evalIridescenceFresnelTsl } from '../materials/extendedBrdf.js';
import type { RenderSession } from '../session/RenderSession.js';
import { SHARED_VISIBILITY_SIGNAL } from '../transport/sharedVisibility.js';
import {
  coneConeSpecularOcclusionTsl,
  jimenezMultiBounceAoTsl,
} from '../transport/specularOcclusion.js';
import { SKIN_DIFFUSED_SIGNAL } from './skinDiffusionFeature.js';
import { ATMOSPHERE_LUTS_SIGNAL } from './atmosphereFeature.js';
import { WEATHER_WETNESS_SIGNAL } from '../materials/weatherWetness.js';
import { ROUGH_SPECULAR_SIGNAL, ssrWeightNode } from './ssilvbTransportFeature.js';
import { XEGTAO_AO_SIGNAL } from './xegtaoFeature.js';
import { makePassSpec, type RenderFeature } from './types.js';

export const REFLECTION_LOCAL_SIGNALS: readonly LocalSignal[] = [
  SSR_HIT_BUFFER_SIGNAL,
  SSR_RAY_PDF_SIGNAL,
  SPECULAR_HISTORY_SIGNAL,
  REFLECTION_PROBE_ATLAS_SIGNAL,
  PLANAR_REFLECTION_SIGNAL,
];

export const REFLECTION_COMPOSE_PASS_SPECS: readonly RenderPassSpec[] = [
  makePassSpec(
    'P04e_ReflectionProbe',
    'P04e ReflectionProbe · on-demand 6-face Box/Sphere PCC octahedral LOD0..4 atlas',
    'cull',
    'M4',
    [],
    [REFLECTION_PROBE_ATLAS_SIGNAL],
    'reflection_probe',
    {
      usage: 'storage',
      extent: 'render',
    },
  ),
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
    'P07d_PlanarReflection',
    'P07d PlanarReflection · optional mirror/water clipped camera pass',
    'reflection',
    'M4',
    ['GBufferDepth'],
    [PLANAR_REFLECTION_SIGNAL],
    'planar_reflection',
    {
      extent: 'half',
      condition: { kind: 'flag', path: 'reflection.enabled', equals: true },
    },
  ),
  makePassSpec(
    'P08_Specular',
    'P08 Specular · 7-level Min/Max ConservativeHiZ + Stochastic GGX VNDF SSSR (2-MRT HitBuffer + RayPdf)',
    'specular',
    'M2',
    ['ConservativeHiZ', 'GBufferDepth'],
    [SSR_HIT_BUFFER_SIGNAL, SSR_RAY_PDF_SIGNAL],
    'specular',
    {
      optionalReads: [WEATHER_WETNESS_SIGNAL],
      requiresFeatures: ['screen_space_reflection'],
      condition: { kind: 'flag', path: 'reflection.enabled', equals: true },
    },
  ),
  makePassSpec(
    'P09_SpecularResolve',
    'P09 SpecularResolve · 3x3 BRDF-weighted neighbor ray reuse + 5-level cone mip + virtual reprojection + YCoCg clip',
    'specular',
    'M2',
    [SSR_HIT_BUFFER_SIGNAL, SSR_RAY_PDF_SIGNAL, 'ReflectionSourceHDR', 'GBufferDepth', 'VelocityBuffer'],
    ['IndirectSpecularRadiance'],
    'specular_resolve',
    {
      requiresFeatures: ['screen_space_reflection'],
      historyReads: [SPECULAR_HISTORY_SIGNAL],
      usesHistory: true,
      condition: { kind: 'flag', path: 'reflection.enabled', equals: true },
    },
  ),
  makePassSpec(
    'P10_OpaqueCompose',
    'P10 ClearOpaqueHDR · SSR + Planar + Box/Sphere PCC Probe / IBL compose',
    'compose',
    'M2',
    ['DirectDiffuseIrradiance', 'DirectSpecularRadiance', 'AOFilteredDepth', 'GBufferDepth'],
    ['ClearOpaqueHDR'],
    'compose',
    {
      optionalReads: [
        'IndirectDiffuseIrradiance',
        'IndirectSpecularRadiance',
        REFLECTION_PROBE_ATLAS_SIGNAL,
        PLANAR_REFLECTION_SIGNAL,
        // §2.2 wide SH2 lobe; 'zero' fallback when the transport backend is off.
        ROUGH_SPECULAR_SIGNAL,
        // §6.4 skin subsurface diffused irradiance; 'zero' fallback when skin is off/absent.
        SKIN_DIFFUSED_SIGNAL,
        // §10.1 Bent-normal & cone-spread inputs from active AO backend for Cone-Cone Specular Occlusion.
        SHARED_VISIBILITY_SIGNAL,
        XEGTAO_AO_SIGNAL,
        // §12.2 Dynamic Hillaire Sky IBL (pruned at zero cost when atmosphere is off).
        ATMOSPHERE_LUTS_SIGNAL,
      ],
    },
  ),
];

export interface ReflectionFeatureUniforms {
  readonly ssrStrength: TslUniform<number>;
  readonly reflectionFallback: TslUniform<number>;
  readonly ssrHiZEnabled: TslUniform<number>;
  /** §11.1: 1 = Stochastic GGX VNDF SSSR; 0 = deterministic mirror control. */
  readonly ssrStochasticOn: TslUniform<number>;
  /** §11.1: GGX VNDF radial truncation bias `[0, 0.5]`. */
  readonly ssrRoughnessBias: TslUniform<number>;
  /** §11.1: 1 = 5-level separable Gaussian cone-filtered ReflectionSourceHDR lookup. */
  readonly ssrConeFilteringOn: TslUniform<number>;
  /** §11.1: 1 = 3x3 BRDF-weighted neighbor ray reuse in P09. */
  readonly ssrLocalRayReuseOn: TslUniform<number>;
  /** §12.4: 1 = reflection-path fog integration along `refl:HitBuffer.b` (`hitDistance`) in P09. */
  readonly reflectionFogOn: TslUniform<number>;
  readonly specHistoryAlpha: TslUniform<number>;
  readonly specHistoryValid: TslUniform<number>;
  readonly virtualReprojectOn: TslUniform<number>;
  /** §10.1 Gate for Cone-Cone Bent-Normal Specular Occlusion (1 = on, 0 = legacy scalar AO). */
  readonly specularOcclusionOn: TslUniform<number>;
  /** §10.1 Gate for Jimenez 2016 chromatic Multi-Bounce AO on diffuse IBL (1 = on, 0 = legacy scalar AO). */
  readonly multiBounceAoOn: TslUniform<number>;
  /** Active AO backend selector for bent-normal source: 0 = none, 1 = shared_ssilvb, 2 = xegtao. */
  readonly aoBackendMode: TslUniform<number>;
  /** 1 when `P07a_Transport` already integrated diffuse sky IBL via `environment_fallback` (prevents 2x diffuse sky wash). */
  readonly giHasEnvMiss: TslUniform<number>;
}

export function createReflectionComposeFeature(
  session: RenderSession,
): RenderFeature & { readonly uniforms: ReflectionFeatureUniforms } {
  const uniforms: ReflectionFeatureUniforms = {
    ssrStrength: uniform(1),
    reflectionFallback: uniform(0),
    ssrHiZEnabled: uniform(1),
    ssrStochasticOn: uniform(1),
    ssrRoughnessBias: uniform(0.15),
    ssrConeFilteringOn: uniform(1),
    ssrLocalRayReuseOn: uniform(1),
    reflectionFogOn: uniform(1),
    specHistoryAlpha: uniform(specularHistoryAlphaFromMaxFrames(4)),
    specHistoryValid: uniform(0),
    virtualReprojectOn: uniform(1),
    specularOcclusionOn: uniform(1),
    multiBounceAoOn: uniform(1),
    aoBackendMode: uniform(1),
    giHasEnvMiss: uniform(0),
  };

  session.registerUniforms({
    ssrStrength: uniforms.ssrStrength,
    reflectionFallback: uniforms.reflectionFallback,
    ssrHiZEnabled: uniforms.ssrHiZEnabled,
    ssrStochasticOn: uniforms.ssrStochasticOn,
    ssrRoughnessBias: uniforms.ssrRoughnessBias,
    ssrConeFilteringOn: uniforms.ssrConeFilteringOn,
    ssrLocalRayReuseOn: uniforms.ssrLocalRayReuseOn,
    reflectionFogOn: uniforms.reflectionFogOn,
    specHistoryAlpha: uniforms.specHistoryAlpha,
    specHistoryValid: uniforms.specHistoryValid,
    virtualReprojectOn: uniforms.virtualReprojectOn,
    specularOcclusionOn: uniforms.specularOcclusionOn,
    multiBounceAoOn: uniforms.multiBounceAoOn,
    aoBackendMode: uniforms.aoBackendMode,
    giHasEnvMiss: uniforms.giHasEnvMiss,
  });
  session.onResetHistory(() => {
    uniforms.specHistoryValid.value = 0;
  });

  const fallbackSunDir = new Vector3(0.4, 0.8, 0.3).normalize();
  const fallbackSunColor = new Color(1, 0.96, 0.9);
  const readSunState = (): { dir: Vector3; color: Color; intensity: number } => {
    const dir = (session.allUniforms['lightDirection']?.value as Vector3 | undefined) ?? fallbackSunDir;
    const color = (session.allUniforms['lightColor']?.value as Color | undefined) ?? fallbackSunColor;
    const intensity = Number(session.allUniforms['lightIntensity']?.value ?? 2);
    return { dir, color, intensity };
  };

  return {
    id: 'reflection_compose',
    passes: REFLECTION_COMPOSE_PASS_SPECS,
    uniforms,
    update(ctx: FrameContext<RenderSession>): void {
      if (ctx.history.resetReason !== null) {
        uniforms.specHistoryValid.value = 0;
      }
      const rCfg = ctx.config.reflection;
      // Physical reflectance gain is 1.0 regardless of tracing resolution scale
      // (`rCfg.scale` only sets the hit-buffer resolution, never attenuates energy).
      uniforms.ssrStrength.value = rCfg.enabled ? 1 : 0;
      uniforms.ssrHiZEnabled.value = rCfg.hiZTracing ? 1 : 0;
      uniforms.ssrStochasticOn.value = rCfg.tracingMode === 'stochastic_vndf' ? 1 : 0;
      uniforms.ssrRoughnessBias.value = rCfg.roughnessBias;
      uniforms.ssrConeFilteringOn.value = rCfg.coneFiltering ? 1 : 0;
      uniforms.ssrLocalRayReuseOn.value = rCfg.localRayReuse ? 1 : 0;
      uniforms.reflectionFogOn.value = ctx.config.fog.reflectionFog && ctx.config.fog.mode !== 'off' ? 1 : 0;
      uniforms.virtualReprojectOn.value = rCfg.virtualReprojection ? 1 : 0;
      uniforms.specHistoryAlpha.value = specularHistoryAlphaFromMaxFrames(rCfg.historyMaxFrames);
      uniforms.reflectionFallback.value = rCfg.fallback === 'environment'
        ? 1
        : rCfg.fallback === 'probe'
          ? 2
          : 0;
      uniforms.aoBackendMode.value = ctx.config.lighting.aoBackend === 'xegtao'
        ? 2
        : ctx.config.lighting.aoBackend === 'shared_ssilvb'
          ? 1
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
      uniforms.giHasEnvMiss.value = !strict
        && Boolean(channels?.giMissFallback)
        && ctx.config.transport.backend !== 'none'
        && ctx.config.transport.missPolicy === 'environment_fallback'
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
      const probes = session.reflectionProbes;
      const envAllowed = float(1).sub(f.strictMiss);

      executors.set('P04e_ReflectionProbe', (ctx) => {
        const active = ctx.config.inputMode !== 'strict_screen'
          && (ctx.config.reflection.fallback === 'probe'
            || ctx.config.transport.missPolicy === 'registered_probe');
        const sun = readSunState();
        probes.runProbeCapture(active, sun.dir, sun.color, sun.intensity);
      });

      const baseReflSourceExec = session.writeSignalPass('ReflectionSourceHDR', () => {
        const direct = session.sampleSignal('DirectDiffuseIrradiance').rgb;
        const spec = session.sampleSignal('DirectSpecularRadiance').rgb;
        const gi = session.sampleSignal('IndirectDiffuseIrradiance').rgb;
        const g0 = session.gbufferSample(0);
        const albedo = g0.rgb;
        const metallic = g0.a;
        const emission = session.gbufferSample(2).rgb;
        const envRaw = max(env.envTexNode.rgb.mul(env.envIntensity), vec3(0));
        const envAvg = envRaw.div(vec3(1).add(envRaw.div(4)));
        // Avoid double-counting diffuse sky IBL in ReflectionSourceHDR when
        // `P07a_Transport` already integrated `envMiss` into `gi`.
        const envDiffuse = envAvg.mul(albedo).mul(float(1).sub(metallic))
          .mul(env.envDiffuseOn).mul(float(1).sub(uniforms.giHasEnvMiss)).mul(envAllowed);
        const indirect = gi.mul(albedo).mul(float(1).sub(metallic));
        return max(
          vec4(direct.add(spec).add(indirect).add(envDiffuse).add(emission).mul(geometryMask), 1),
          vec4(0),
        );
      });
      executors.set('P07c_ReflectionSource', (ctx) => {
        baseReflSourceExec();
        if (ctx.config.reflection.coneFiltering) {
          session.reflectionPyramid.build(
            session.platform.renderer,
            session.platform.quad,
            session.pool.resolve('ReflectionSourceHDR'),
          );
        }
      });

      executors.set('P07d_PlanarReflection', (ctx) => {
        const active = ctx.config.inputMode !== 'strict_screen'
          && ctx.config.reflection.enabled
          && ctx.config.reflection.planarReflection;
        const sun = readSunState();
        probes.runPlanarReflection(
          active,
          ctx.config.reflection.planarHeight,
          sun.dir,
          sun.color,
          sun.intensity,
        );
      });

      const ssrTraceMrtMat = buildSsrHitTraceMrtMaterial(session, {
        ssrStrength: uniforms.ssrStrength,
        hiZEnabled: uniforms.ssrHiZEnabled,
        stochasticOn: uniforms.ssrStochasticOn,
        roughnessBias: uniforms.ssrRoughnessBias,
      });
      session.onDispose(() => {
        ssrTraceMrtMat.dispose();
      });

      executors.set('P08_Specular', () => {
        session.clearSignalOverride(SSR_HIT_BUFFER_SIGNAL);
        session.clearSignalOverride(SSR_RAY_PDF_SIGNAL);
        const target = session.pool.current(SSR_HIT_BUFFER_SIGNAL);
        session.platform.quad.material = ssrTraceMrtMat;
        session.platform.renderer.setRenderTarget(target);
        session.platform.quad.render(session.platform.renderer);
        session.platform.renderer.setRenderTarget(null);
      });

      executors.set(
        'P09_SpecularResolve',
        session.writeSignalPass(
          'IndirectSpecularRadiance',
          buildSpecularResolveNode(session, {
            ssrStrength: uniforms.ssrStrength,
            specHistoryAlpha: uniforms.specHistoryAlpha,
            specHistoryValid: uniforms.specHistoryValid,
            virtualReprojectOn: uniforms.virtualReprojectOn,
            stochasticOn: uniforms.ssrStochasticOn,
            roughnessBias: uniforms.ssrRoughnessBias,
            coneFilteringOn: uniforms.ssrConeFilteringOn,
            localRayReuseOn: uniforms.ssrLocalRayReuseOn,
            reflectionFogOn: uniforms.reflectionFogOn,
          }),
        ),
      );

      executors.set(
        'P10_OpaqueCompose',
        session.writeSignalPass('ClearOpaqueHDR', () => {
          const directDiffuseNode = session.sampleSignal('DirectDiffuseIrradiance');
          const directSpecularNode = session.sampleSignal('DirectSpecularRadiance');
          const giIncomingNode = session.sampleSignal('IndirectDiffuseIrradiance');
          const ssrNode = session.sampleSignal('IndirectSpecularRadiance');
          const aoJbuNode = session.sampleAoJbu();
          const roughSpecNode = session.sampleSignal(ROUGH_SPECULAR_SIGNAL);
          const skinSampleNode = session.sampleSignal(SKIN_DIFFUSED_SIGNAL);
          const sharedField0Node = session.sharedVisibility.readField0(uv());
          const sharedField1Node = session.sharedVisibility.readField1(uv());
          const xegtaoSampleNode = session.sampleSignal(XEGTAO_AO_SIGNAL);
          const g0Node = session.gbufferSample(0);
          const g1Node = session.gbufferSample(1);
          const g2Node = session.gbufferSample(2);
          const meta = session.gbufferMeta();
          const cVp = session.viewPosition();
          const nView = session.decodeGBufferNormal();

          return Fn(() => {
          const directDiffuse = directDiffuseNode.rgb;
          const directSpecular = directSpecularNode.rgb;
          const giIncoming = giIncomingNode.rgb;
          const ssr = ssrNode;
          const ssrRadiance = ssr.rgb;
          const ssrConfidence = clamp(ssr.a, 0, 1);
          const g0 = g0Node;
          const g1 = g1Node;
          const g2 = g2Node;
          const emission = g2.rgb;
          const albedo = g0.rgb;
          const metallic = g0.a;
          const roughness = g1.b;
          const materialAO = clamp(abs(g2.a), 0, 1);
          const ao = clamp(aoJbuNode.mul(materialAO), 0, 1);

          const viewRay = normalize(cVp.position.xyz);
          const reflView = normalize(reflect(viewRay, nView));
          const worldPos = env.viewToWorldPos(cVp.position.xyz);
          const worldN = env.viewToWorldDir(nView);
          const reflWorld = env.viewToWorldDir(reflView);

          // §10.1 Cross-bilateral 5-tap denoised Bent-Normal extraction from active AO backend:
          // `P04f_SharedVisibility` stores raw half-res IGN-jittered `bentNormal` in `field0.yz`.
          // A depth- & validity-weighted 5-tap cross filter removes half-res IGN noise before
          // feeding `coneConeSpecularOcclusionTsl`, preventing black speckles on glossy floors!
          const halfTexel = vec2(1, 1).div(max(session.sharedVisibility.uniforms.grid, vec2(2, 2)));
          const bentSignZ = select(nView.z.lessThan(float(0)), float(-1), float(1));
          const decodeSharedBent = (f0: TslNode): TslNode => {
            const bxy = vec2(f0.y, f0.z);
            const bz = sqrt(max(float(1).sub(dot(bxy, bxy)), float(0.0001))).mul(bentSignZ);
            return normalize(vec3(bxy.x, bxy.y, bz));
          };
          const centerDepthZ = max(cVp.z, float(0.05));
          const depthTol = max(centerDepthZ.mul(0.08), float(0.04));
          const sampleBentTap = (offsetX: number, offsetY: number, baseW: number) => {
            const tapUv = clamp(
              uv().add(vec2(offsetX, offsetY).mul(halfTexel)),
              vec2(0.001),
              vec2(0.999),
            );
            const tf0 = offsetX === 0 && offsetY === 0
              ? sharedField0Node
              : session.sharedVisibility.readField0(tapUv);
            const tf1 = offsetX === 0 && offsetY === 0
              ? sharedField1Node
              : session.sharedVisibility.readField1(tapUv);
            const tf2 = session.sharedVisibility.readField2(tapUv);
            const tb = decodeSharedBent(tf0);
            const dz = abs(tf2.g.sub(centerDepthZ)).div(depthTol);
            const dw = float(1).div(float(1).add(dz.mul(dz).mul(4)));
            const valid = step(float(0.5), tf1.a).mul(step(float(0), dot(tb, nView)));
            const w = dw.mul(valid).mul(baseW);
            return { vec: tb.mul(w), w };
          };
          const btC = sampleBentTap(0, 0, 2.0);
          const btL = sampleBentTap(-1, 0, 1.0);
          const btR = sampleBentTap(1, 0, 1.0);
          const btU = sampleBentTap(0, -1, 1.0);
          const btD = sampleBentTap(0, 1, 1.0);
          const btUL = sampleBentTap(-2, -2, 0.5);
          const btUR = sampleBentTap(2, -2, 0.5);
          const btDL = sampleBentTap(-2, 2, 0.5);
          const btDR = sampleBentTap(2, 2, 0.5);
          const bentSum = btC.vec.add(btL.vec).add(btR.vec).add(btU.vec).add(btD.vec)
            .add(btUL.vec).add(btUR.vec).add(btDL.vec).add(btDR.vec);
          const bentWSum = btC.w.add(btL.w).add(btR.w).add(btU.w).add(btD.w)
            .add(btUL.w).add(btUR.w).add(btDL.w).add(btDR.w);
          const sharedBent = select(
            bentWSum.greaterThan(float(0.001)),
            normalize(bentSum.div(max(bentWSum, float(0.001)))),
            nView,
          );

          const xegBentVec = vec3(xegtaoSampleNode.g, xegtaoSampleNode.b, xegtaoSampleNode.a);
          const xegBentRaw = normalize(xegBentVec.add(vec3(0, 0, 0.0001)));
          const xegBentValid = step(float(0.01), dot(xegBentVec, xegBentVec))
            .mul(step(float(0), dot(xegBentRaw, nView)));
          const xegBent = normalize(mix(nView, xegBentRaw, xegBentValid));

          const useXegBent = step(float(1.5), uniforms.aoBackendMode);
          const hasAoBackend = step(float(0.5), uniforms.aoBackendMode);
          const rawActiveBent = select(
            hasAoBackend.greaterThan(0.5),
            normalize(mix(sharedBent, xegBent, useXegBent)),
            nView,
          );
          // Smoothly ramp bent-normal deviation from clean full-res `nView` proportional
          // to actual occlusion `(1 - ao)` so open / lightly occluded glossy planes keep
          // rock-solid reflection stability while deep crevices adopt the bent direction.
          const bentTiltWeight = clamp(float(1).sub(ao).mul(1.8), float(0), float(1));
          const activeBentView = normalize(mix(nView, rawActiveBent, bentTiltWeight));

          // §10.1 Jimenez 2016 chromatic Multi-Bounce AO for diffuse IBL (never double-multiplies GI)
          const mbAo = jimenezMultiBounceAoTsl(ao, albedo);
          const diffuseAo = mix(vec3(ao), mbAo, uniforms.multiBounceAoOn.mul(hasAoBackend));

          // §10.1 Oat & Sander Cone-Cone Specular Occlusion for indirect specular fallback/probes
          const coneSpecOcc = coneConeSpecularOcclusionTsl(
            ao,
            roughness,
            nView,
            activeBentView,
            reflView,
          );
          const specOcc = mix(ao, coneSpecOcc, uniforms.specularOcclusionOn.mul(hasAoBackend));

          const F0 = mix(vec3(0.04), albedo, metallic);
          const cosV = clamp(dot(nView, viewRay.negate()), 0, 1);
          const specFresnel = F0.add(vec3(1).sub(F0).mul(pow(float(1).sub(cosV), 5)));

          // --- §5.3 Optional Planar Mirror/Water Reflection ---------------
          const planarRad = vec3(0).toVar('composePlanarRad');
          const planarConf = float(0).toVar('composePlanarConf');
          If(probes.planarOnUniform.mul(envAllowed).greaterThan(0.5), () => {
            const planeDist = abs(worldPos.y.sub(probes.planarHeightUniform));
            const smoothPlaneMask = clamp(float(1).sub(planeDist.div(0.14)), 0, 1)
              .mul(step(float(0.88), worldN.y))
              .mul(clamp(float(1).sub(roughness.mul(2.2)), 0, 1))
              .mul(cVp.geom);
            If(smoothPlaneMask.greaterThan(0.001), () => {
              // Perturb in view space by horizontal world-normal ripple for water/rough mirrors.
              const rippleOffset = vec3(worldN.x.mul(0.30), float(0), worldN.z.mul(0.30));
              const perturbedView = vec4(cVp.position.xyz.add(rippleOffset), 1);
              const pClip = dotMatrixRows(probes.planarRows, perturbedView);
              const pSafeW = mix(float(0.0001), pClip.w, step(float(0.0001), abs(pClip.w)));
              const pNdc = pClip.xyz.div(pSafeW);
              const pUV = vec2(pNdc.x.mul(0.5).add(0.5), float(0.5).sub(pNdc.y.mul(0.5)));
              const inPlanar = step(0.002, pUV.x).mul(step(pUV.x, 0.998))
                .mul(step(0.002, pUV.y)).mul(step(pUV.y, 0.998))
                .mul(step(float(0.001), pClip.w));
              const pSample = session.sampleSignalLevel(
                PLANAR_REFLECTION_SIGNAL,
                clamp(pUV, vec2(0.002), vec2(0.998)),
                0,
              );
              const pHit = clamp(pSample.a, 0, 1).mul(inPlanar).mul(smoothPlaneMask);
              const pGloss = clamp(float(1).sub(roughness.mul(0.85)), 0, 1);
              planarConf.assign(pHit);
              planarRad.assign(pSample.rgb.mul(specFresnel).mul(pGloss).mul(pHit));
            });
          });

          const primarySpecRad = mix(ssrRadiance, planarRad, planarConf);
          const primarySpecConf = max(ssrConfidence, planarConf);

          // --- §5.3 Box/Sphere Parallax-Corrected Probe / Environment -----
          const rawDiffuse = directDiffuse.add(
            giIncoming.mul(albedo).mul(float(1).sub(metallic)),
          );
          // §6.4 Screen-space Burley skin diffusion replaces ONLY diffuse
          // irradiance on skin pixels; directSpecular and indirect specular
          // remain completely unblurred and sharp!
          const skinSample = skinSampleNode;
          const skinGate = session.allUniforms['skinDiffusionEnabled'] ?? float(1);
          const useSkin = meta.isSkin.mul(skinGate).mul(step(float(0.5), skinSample.a));
          const diffuse = mix(rawDiffuse, skinSample.rgb, useSkin);
          // §12.2 Dynamic Hillaire 2020 Sky IBL rebinds `envTexNode` / `envReflTexNode`
          // in-place (ZERO extra texture bindings -> stays strictly <= 16 WebGPU baseline!)
          const atmosIblOn = session.atmosphere.uniforms.dynamicIblOn.mul(envAllowed);
          const effEnvInt = mix(env.envIntensity, float(1.0), atmosIblOn);
          const envDiffRaw = max(env.envTexNode.rgb.mul(effEnvInt), vec3(0));
          const envDiffAvg = envDiffRaw.div(vec3(1).add(envDiffRaw.div(4)));
          const envReflRaw = max(env.envReflTexNode.rgb.mul(effEnvInt), vec3(0));
          const envReflAvg = envReflRaw.div(vec3(1).add(envReflRaw.div(6)));
          const envSpecSample = mix(envReflAvg, envDiffAvg, clamp(roughness.mul(roughness), 0, 1));
          const diffIblActive = max(env.envDiffuseOn, atmosIblOn);
          const specIblActive = max(env.envSpecularOn, atmosIblOn);
          // Single-source diffuse sky IBL (ZERO double-counting between P07a_Transport
          // `environment_fallback` and P10 `envDiffuse`):
          //  - When `giHasEnvMiss == 0`: full `diffuseAo` sky fill in P10.
          //  - When `giHasEnvMiss == 1`: P07a already integrated horizon-occluded
          //    single-bounce sky into `giIncoming`; P10 adds only the Jimenez
          //    multi-bounce chromatic excess `max(diffuseAo - ao, 0)` so shaded
          //    interiors/courtyards keep deep contrast and colored bounce!
          const residualDiffuseAo = mix(
            diffuseAo,
            max(diffuseAo.sub(vec3(ao)), vec3(0)),
            uniforms.giHasEnvMiss,
          );
          const envDiffuse = envDiffAvg.mul(albedo).mul(float(1).sub(metallic)).mul(residualDiffuseAo)
            .mul(diffIblActive).mul(envAllowed);
          // Energy-conserving roughness attenuation: rough metals still reflect
          // diffuse-convolved environment irradiance (`envDiffAvg * F0`) rather
          // than collapsing to dark charcoal at roughness -> 1.
          const envSpecRoughAtten = mix(
            float(1).sub(roughness.mul(0.7)),
            float(1).sub(roughness.mul(0.25)),
            metallic,
          );
          const missEnv = envSpecSample.mul(specFresnel)
            .mul(envSpecRoughAtten).mul(specOcc).mul(envAllowed);
          const envSpecular = missEnv.mul(specIblActive);

          const fallbackOn = step(0.5, uniforms.reflectionFallback);
          const isProbeFallback = step(1.5, uniforms.reflectionFallback);

          const missProbe = vec3(0).toVar('composeMissProbe');
          If(isProbeFallback.mul(envAllowed).greaterThan(0.5), () => {
            const pcc = probes.evaluateParallaxProbesTsl(worldPos, reflWorld, roughness);
            const probeSpec = pcc.radiance.mul(specFresnel)
              .mul(mix(float(1).sub(roughness.mul(0.65)), float(1).sub(roughness.mul(0.25)), metallic))
              .mul(specOcc);
            // Outside all local probe volumes, smoothly hand off to sky IBL if enabled.
            missProbe.assign(
              probeSpec.add(missEnv.mul(specIblActive).mul(float(1).sub(pcc.weight))),
            );
          });

          // Single-source unresolved indirect specular fallback (ZERO double-counting
          // between `envSpecular` and `missEnv` / `missProbe`):
          //   fallback == 'probe'       -> missProbe (includes outside-volume sky hand-off)
          //   fallback == 'environment' -> missEnv   (single 1x copy of sky IBL)
          //   fallback == 'none'        -> envSpecular (only if lighting.environmentSpecular is on)
          const unresolvedFallback = mix(
            envSpecular,
            mix(missEnv, missProbe, isProbeFallback),
            fallbackOn,
          );
          // §2.2: continuous roughness hand-off between screen-space sharp SSR /
          // planar reflection and the SH2 wide indirect lobe (`ssrWeightNode`
          // is 1 below r=0.12 and 0 above r=0.48, C1 smooth). Off-screen IBL and
          // local parallax probes fill ONLY the unresolved screen-space miss
          // `(1 - screenSpecConf)` so rough metals/dielectrics never lose their
          // environment / probe specular when `ssrW -> 0` or `backend = 'none'`.
          const roughSpecSample = roughSpecNode;
          const roughSpec = roughSpecSample.rgb;
          const roughSpecConf = clamp(roughSpecSample.a, 0, 1);
          // §11.1: Stochastic GGX VNDF SSSR faithfully resolves glossy reflections
          // across roughness 0.15–0.55; widen its C1 handoff to SH2 rough specular
          // (`0.38..0.68`) while keeping legacy `0.12..0.48` for deterministic A/B.
          const detSsrW = ssrWeightNode(roughness);
          const stochT = clamp(roughness.sub(0.38).div(0.30), 0, 1);
          const stochSsrW = float(1).sub(stochT.mul(stochT).mul(float(3).sub(stochT.mul(2))));
          const ssrW = mix(detSsrW, stochSsrW, uniforms.ssrStochasticOn);
          const screenSpecRad = mix(roughSpec, primarySpecRad, ssrW);
          const screenSpecConf = clamp(mix(roughSpecConf, primarySpecConf, ssrW), 0, 1);
          const baseSpecular = screenSpecRad.add(
            unresolvedFallback.mul(float(1).sub(screenSpecConf)),
          );

          // §6.5 Indirect Extended PBR lobes (Iridescence, Sheen, Clearcoat) with
          // strict energy conservation when extended PBR is active.
          const finalDiffuse = diffuse.add(envDiffuse).toVar('composeFinalDiff');
          const finalSpecular = baseSpecular.toVar('composeFinalSpec');
          const extGate = session.allUniforms['extendedPbrEnabled'] ?? float(1);
          If(meta.isExtendedBrdf.mul(extGate).greaterThan(0.5), () => {
            const matRec = session.materials.readRecordTsl(meta.materialId);
            const cc = clamp(matRec.m0.x, float(0), float(1));
            const ccRough = clamp(matRec.m0.y, float(0.03), float(1));
            const sheen = clamp(matRec.m0.z, float(0), float(1));
            const sheenColor = clamp(matRec.m1.xyz, vec3(0), vec3(1));
            const irid = clamp(matRec.m2.y, float(0), float(1));
            const iridIOR = max(matRec.m2.z, float(1.05));
            const iridThick = max(matRec.m2.w, float(50));

            // Indirect Iridescence thin-film Fresnel tint over indirect specular
            If(irid.greaterThan(0.001), () => {
              const iridF = evalIridescenceFresnelTsl(cosV, iridIOR, iridThick, F0);
              const fresnelRatio = iridF.div(max(specFresnel, vec3(0.02)));
              // Also lift grazing thin-film specular reflection using GI/studio irradiance
              const grazingFilm = iridF.mul(max(giIncoming, vec3(0.18))).mul(ao).mul(0.55);
              finalSpecular.assign(
                mix(finalSpecular, finalSpecular.mul(clamp(fresnelRatio, vec3(0.25), vec3(2.8))).add(grazingFilm), irid),
              );
            });

            // Indirect Sheen grazing velvet lift (energy-conserving albedo scaling)
            If(sheen.greaterThan(0.001), () => {
              const grazing = pow(float(1).sub(cosV), 3);
              const sheenAmb = max(giIncoming, vec3(0.12)).mul(sheenColor).mul(sheen).mul(grazing).mul(ao).mul(0.5);
              const sheenScale = clamp(float(1).sub(sheen.mul(grazing).mul(0.35)), float(0.45), float(1));
              finalDiffuse.assign(finalDiffuse.mul(sheenScale).add(sheenAmb));
            });

            // Indirect Clearcoat dielectric lobe (F0 = 0.04) + base attenuation
            If(cc.greaterThan(0.001), () => {
              const fCc = float(0.04).add(float(0.96).mul(pow(float(1).sub(cosV), 5)));
              const ccCoatRefl = mix(envReflAvg, envDiffAvg, clamp(ccRough.mul(ccRough), 0, 1));
              const ccIndirect = max(primarySpecRad, ccCoatRefl.mul(envAllowed))
                .mul(fCc).mul(cc).mul(specOcc);
              const atten = float(1).sub(cc.mul(fCc));
              finalDiffuse.assign(finalDiffuse.mul(atten));
              finalSpecular.assign(finalSpecular.mul(atten).add(ccIndirect));
            });
          });

          return max(
            vec4(
              finalDiffuse.add(directSpecular).add(finalSpecular).add(emission).mul(geometryMask),
              1,
            ),
            vec4(0),
          );
        })();
        }),
      );

      return executors;
    },
  };
}
