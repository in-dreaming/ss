/**
 * §6.4 Profile-Based Separable Skin Subsurface Scattering (`P07s_SkinDiffusion` · M4 · T13).
 *
 * Strictly positioned AFTER `P07b_DiffuseResolve` and BEFORE `P10_OpaqueCompose`:
 *  - Diffuses ONLY the unfogged diffuse radiance (`DirectDiffuseIrradiance +
 *    IndirectDiffuseIrradiance * albedo * (1 - metallic)`), leaving direct &
 *    indirect specular 100% crisp and unblurred.
 *  - Two separable 11-tap passes (Horizontal -> Vertical) with Burley 2015
 *    normalized RGB diffusion weights (Red widest > Green > Blue).
 *  - Strict `isSkin && tapMaterialId == centerMaterialId` + bilateral depth wall
 *    guarantees ZERO colour bleeding across non-skin boundaries or silhouettes.
 *  - Thin-ear / slab backlit translucency using physical thickness (`ShadowDepth`
 *    receiver-vs-blocker depth delta blended with `MaterialRecord.subsurfaceThickness`).
 *  - Zero GPU cost when `materials.skinDiffusion = false` (graph-pruned) or when
 *    no skin material exists in the active scene (early-out binding zero fallback).
 */
import {
  Fn,
  If,
  abs,
  clamp,
  dot,
  dotMatrixRows,
  exp,
  float,
  makeFullscreenMaterial,
  max,
  mix,
  normalize,
  pow,
  step,
  texture,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
} from '../../platform/three/tsl.js';
import { makeRenderTarget } from '../../platform/three/createPlatform.js';
import type { LocalSignal, PassExecutor, RenderPassSpec } from '../graph/types.js';
import { LIGHT_DIRECTIONAL, LIGHT_HEMISPHERE, LIGHT_POINT, LIGHT_SPOT } from '../lighting/lightTypes.js';
import { physicalDistanceAttenuation } from '../lighting/brdf.js';
import type { RenderSession } from '../session/RenderSession.js';
import { LIGHT_CULL_SIGNAL } from './lightClusterFeature.js';
import { SKIN_DIFFUSION_KERNEL } from '../materials/skinDiffusion.js';
import { makePassSpec, type RenderFeature } from './types.js';

/** Full-res RGBA16F diffused skin irradiance + valid skin mask in `.a`. */
export const SKIN_DIFFUSED_SIGNAL: LocalSignal = 'mat:SkinDiffusedIrradiance';
export const SKIN_DIFFUSION_LOCAL_SIGNALS: readonly LocalSignal[] = [SKIN_DIFFUSED_SIGNAL];

export const SKIN_DIFFUSION_PASS_SPECS: readonly RenderPassSpec[] = [
  makePassSpec(
    'P07s_SkinDiffusion',
    'P07s SkinDiffusion · separable 11-tap RGB Burley SSS + backlit thin-ear translucency',
    'diffuse',
    'M4',
    ['DirectDiffuseIrradiance', 'GBufferDepth'],
    [SKIN_DIFFUSED_SIGNAL],
    'transport',
    {
      optionalReads: ['IndirectDiffuseIrradiance', 'ShadowDepth', LIGHT_CULL_SIGNAL],
      requiresFeatures: ['skin_diffusion'],
      condition: { kind: 'flag', path: 'materials.skinDiffusion', equals: true },
    },
  ),
];

export function createSkinDiffusionFeature(session: RenderSession): RenderFeature {
  session.ensureLocalSignalTarget(SKIN_DIFFUSED_SIGNAL, 'render', { hdr: true });
  const skinDiffusionEnabled = uniform(0);
  session.registerUniforms({ skinDiffusionEnabled });

  const horizScratch = makeRenderTarget(
    session.platform.width,
    session.platform.height,
    { hdr: true },
  );
  session.onResize((w, h) => horizScratch.setSize(w, h));
  session.onDispose(() => horizScratch.dispose());

  return {
    id: 'skin_diffusion',
    passes: SKIN_DIFFUSION_PASS_SPECS,
    update(ctx) {
      skinDiffusionEnabled.value = (ctx.config.materials.skinDiffusion && session.materials.hasSkin) ? 1 : 0;
    },
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();
      const f = session.frameUniforms;

      const computeScreenStep = (
        worldRadius: ReturnType<typeof float>,
        viewZ: ReturnType<typeof float>,
        axis: 'x' | 'y',
      ) => {
        const uvSpan = axis === 'x'
          ? worldRadius.div(max(f.camTanHalfFov.mul(f.camAspect).mul(viewZ).mul(2), float(0.05)))
          : worldRadius.div(max(f.camTanHalfFov.mul(viewZ).mul(2), float(0.05)));
        // Clamp kernel half-width to <= 28 pixels so close-up terminators show
        // smooth, band-free Burley RGB scatter.
        const maxUv = float(28).div(axis === 'x' ? f.resolution.x : f.resolution.y);
        return clamp(uvSpan, float(0.0005), maxUv);
      };

      const readTotalDiffuseAt = (sampleUV: ReturnType<typeof uv>) => {
        const directDiff = session.sampleSignal('DirectDiffuseIrradiance', sampleUV).rgb;
        const giIn = session.sampleSignal('IndirectDiffuseIrradiance', sampleUV).rgb;
        const g0 = session.gbufferSample(0, sampleUV);
        return directDiff.add(giIn.mul(g0.rgb).mul(float(1).sub(g0.a)));
      };

      // --- Pass 1: Horizontal separable Burley diffusion --------------------
      const horizMat = makeFullscreenMaterial(() => {
        const vp = session.viewPosition();
        const centerZ = max(vp.z, float(0.05));
        const meta = session.gbufferMeta();
        const isSkin = meta.isSkin.mul(vp.geom);
        const rec = session.materials.readRecordTsl(meta.materialId);
        // Scale world subsurface radius for screen-space visibility (default ~0.03..0.09m)
        const worldRadius = max(rec.m3.x.mul(2.4), float(0.025));
        const stepU = computeScreenStep(worldRadius, centerZ, 'x');

        let acc = vec3(0, 0, 0);
        let wSum = vec3(0, 0, 0);
        for (const tap of SKIN_DIFFUSION_KERNEL) {
          const tapUV = clamp(uv().add(vec2(stepU.mul(tap.offset), float(0))), vec2(0.001), vec2(0.999));
          const tapMeta = session.gbufferMeta(tapUV);
          const tapVp = session.viewPositionAt(tapUV);
          // Strict profile wall: ZERO cross-material bleeding into/from non-skin or other profiles!
          const sameId = step(abs(tapMeta.materialId.sub(meta.materialId)), float(0.25));
          const sameSkin = tapMeta.isSkin.mul(tapVp.geom).mul(sameId);
          const depthSim = exp(abs(tapVp.z.sub(centerZ)).mul(-8));
          const gate = sameSkin.mul(depthSim);
          const wRgb = vec3(tap.weight[0], tap.weight[1], tap.weight[2]).mul(gate);
          const sampleDiff = readTotalDiffuseAt(tapUV);
          acc = acc.add(sampleDiff.mul(wRgb));
          wSum = wSum.add(wRgb);
        }
        const centerDiff = readTotalDiffuseAt(uv());
        const diffusedH = acc.div(max(wSum, vec3(1e-5)));
        return vec4(mix(centerDiff, diffusedH, isSkin), isSkin);
      });

      // --- Pass 2: Vertical separable Burley diffusion + Backlit Ear Translucency
      const vertMat = makeFullscreenMaterial(() => Fn(() => {
        const vp = session.viewPosition();
        const centerZ = max(vp.z, float(0.05));
        const meta = session.gbufferMeta();
        const isSkin = meta.isSkin.mul(vp.geom);
        const rec = session.materials.readRecordTsl(meta.materialId);
        const worldRadius = max(rec.m3.x.mul(2.4), float(0.025));
        const stepV = computeScreenStep(worldRadius, centerZ, 'y');

        let acc = vec3(0, 0, 0);
        let wSum = vec3(0, 0, 0);
        for (const tap of SKIN_DIFFUSION_KERNEL) {
          const tapUV = clamp(uv().add(vec2(float(0), stepV.mul(tap.offset))), vec2(0.001), vec2(0.999));
          const tapMeta = session.gbufferMeta(tapUV);
          const tapVp = session.viewPositionAt(tapUV);
          const sameId = step(abs(tapMeta.materialId.sub(meta.materialId)), float(0.25));
          const sameSkin = tapMeta.isSkin.mul(tapVp.geom).mul(sameId);
          const depthSim = exp(abs(tapVp.z.sub(centerZ)).mul(-8));
          const gate = sameSkin.mul(depthSim);
          const wRgb = vec3(tap.weight[0], tap.weight[1], tap.weight[2]).mul(gate);
          const sampleH = texture(horizScratch.textures[0]!, tapUV).rgb;
          acc = acc.add(sampleH.mul(wRgb));
          wSum = wSum.add(wRgb);
        }
        const centerH = texture(horizScratch.textures[0]!, uv()).rgb;
        const diffusedV = acc.div(max(wSum, vec3(1e-5)));

        // --- Backlit Thin-Ear / Slab Subsurface Translucency (ShadowDepth + Clustered Lights)
        // Uses physical material thickness (`rec.m3.y`), optionally refined by
        // receiver-vs-blocker ShadowDepth delta, and evaluates ALL nearby
        // directional/point/spot lights (e.g. `mat_skin_backlight` behind the ear)
        // so thick heads stay natural while thin ears glow warm crimson when backlit!
        const backlitAccum = vec3(0).toVar('skinBacklitAccum');
        If(isSkin.greaterThan(0.5), () => {
          const nView = session.decodeGBufferNormal();
          const V = normalize(vp.position.xyz.negate());
          const albedo = session.gbufferSample(0).rgb;

          // Estimate sun-space shadow thickness when ShadowDepth is active
          const lClip = dotMatrixRows(f.lightRows, vec4(vp.position.xyz, 1));
          const lNdc = lClip.xyz.div(max(abs(lClip.w), float(0.0001)));
          const lUV = vec2(lNdc.x.mul(0.5).add(0.5), float(0.5).sub(lNdc.y.mul(0.5)));
          const inShadowMap = step(float(0.005), lUV.x).mul(step(lUV.x, float(0.995)))
            .mul(step(float(0.005), lUV.y)).mul(step(lUV.y, float(0.995)))
            .mul(step(float(0), lNdc.z)).mul(step(lNdc.z, float(1)));
          const blockerDepth = session.sampleSignal('ShadowDepth', clamp(lUV, vec2(0.005), vec2(0.995))).r;
          const shadowFar = session.allUniforms['shadowFar'] ?? float(20);
          const shadowDeltaMeters = max(lNdc.z.sub(blockerDepth), float(0)).mul(shadowFar);
          const baseThickness = max(rec.m3.y, float(0.01));
          // Blend material thickness with shadow-derived thickness on shadowed regions
          const sunThickness = max(baseThickness, shadowDeltaMeters.mul(inShadowMap).mul(step(float(0.002), shadowDeltaMeters)));
          const mfpR = float(0.085);
          const mfpG = float(0.028);
          const mfpB = float(0.014);

          const clusters = session.clusters;
          clusters.forEachLight(uv(), centerZ, (li) => {
            const v0 = clusters.lightField(li, 0);
            const v1 = clusters.lightField(li, 1);
            const v2 = clusters.lightField(li, 2);
            const kind = v0.w;
            const isDir = step(kind, float(LIGHT_DIRECTIONAL + 0.5));
            const isHemi = step(float(LIGHT_HEMISPHERE - 0.5), kind).mul(step(kind, float(LIGHT_HEMISPHERE + 0.5)));
            const isLocal = step(float(LIGHT_POINT - 0.5), kind).mul(step(kind, float(LIGHT_SPOT + 0.5)));
            const eligible = max(isDir, isLocal).mul(float(1).sub(isHemi));
            If(eligible.greaterThan(0.5), () => {
              const toLight = v0.xyz.sub(vp.position.xyz);
              const dist = max(toLight.length(), float(0.05));
              const L = normalize(mix(toLight.div(dist), normalize(v1.xyz), isDir));
              const atten = mix(physicalDistanceAttenuation(dist, v1.w), float(1), isDir);
              const lightRad = v2.rgb.mul(v2.w).mul(atten);

              const Hback = normalize(L.add(nView.mul(0.35)));
              const vDotNegH = clamp(dot(V, Hback.negate()), float(0), float(1));
              const backPhase = pow(vDotNegH, 2.4).mul(0.8).add(0.2);
              const ndotl = dot(nView, L);
              const backWrap = clamp(float(0.45).sub(ndotl.mul(0.75)), float(0), float(1));
              const effThick = mix(baseThickness, sunThickness, isDir);
              const transmitRgb = vec3(
                exp(effThick.div(mfpR.negate())),
                exp(effThick.div(mfpG.negate())),
                exp(effThick.div(mfpB.negate())),
              );
              backlitAccum.addAssign(
                lightRad.mul(transmitRgb).mul(backPhase).mul(backWrap).mul(albedo).mul(0.35),
              );
            });
          });
        });

        const finalRgb = max(mix(centerH, diffusedV.add(backlitAccum), isSkin), vec3(0));
        return vec4(finalRgb, isSkin);
      })());

      session.onDispose(() => {
        horizMat.dispose();
        vertMat.dispose();
      });

      executors.set('P07s_SkinDiffusion', () => {
        if (!session.materials.hasSkin) {
          session.bindZeroFallback(SKIN_DIFFUSED_SIGNAL);
          return;
        }
        session.clearSignalOverride(SKIN_DIFFUSED_SIGNAL);
        const renderer = session.platform.renderer;
        const quad = session.platform.quad;

        quad.material = horizMat;
        renderer.setRenderTarget(horizScratch);
        quad.render(renderer);

        quad.material = vertMat;
        renderer.setRenderTarget(session.pool.current(SKIN_DIFFUSED_SIGNAL));
        quad.render(renderer);
        session.pool.swap(SKIN_DIFFUSED_SIGNAL);

        renderer.setRenderTarget(null);
      });

      return executors;
    },
  };
}
