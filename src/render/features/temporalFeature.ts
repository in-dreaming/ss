/**
 * §8.1 — Production Temporal Anti-Aliasing & Temporal Upsampling (`P15_TemporalOutput`)
 * and cross-frame history persistence (`P16_HistoryCopy`).
 *
 * Features:
 *  - Halton(2, 3) sub-pixel projection jitter (injected once in `FrameMatrixTracker`,
 *    frozen to `[0, 0]` under `deterministicCapture`);
 *  - 5-tap Catmull-Rom sharpening history filter (`sampleCatmullRom5TapTsl`);
 *  - Karis luminance pre-weighted 3×3 YCoCg variance clipping (`clipYCoCgVarianceTsl`);
 *  - Reprojected motion-vector difference `ΔV_i = ||V_i - Π(V_{i-1})||` disocclusion
 *    & acceleration rejection via `temporal:PrevVelocity`;
 *  - Unified Reactive Mask fusing `VelocityBuffer.b`, `mat:DecalReactive`,
 *    `TransparentAccum.a`, `mat:RefractionHDR.a`, and `FLAG_HAIR_STRAND` motion guard;
 *  - True IIR multi-frame accumulation into `TemporalHistory` (opaque-only,
 *    pre-exposure) and TAAU sub-pixel reconstruction when `renderSize < displaySize`.
 */
import {
  Fn,
  clamp,
  float,
  length,
  makeFullscreenMaterial,
  max,
  min,
  mix,
  step,
  textureLevel,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
  type TslNode,
  type TslUniform,
} from '../../platform/three/tsl.js';
import type { FrameContext, PassExecutor, RenderPassSpec } from '../graph/types.js';
import { SPECULAR_HISTORY_SIGNAL } from '../reflection/specularResolve.js';
import {
  PREV_VELOCITY_SIGNAL,
  RESOLVED_OPAQUE_SIGNAL,
  clipYCoCgVarianceTsl,
  karisTonemapTsl,
  karisUntonemapTsl,
  rgbToYCoCgTsl,
  sampleCatmullRom5TapTsl,
  velocityDisocclusionTsl,
} from '../reconstruction/taa.js';
import type { RenderSession } from '../session/RenderSession.js';
import { OIT_TRANSMITTANCE_SIGNAL } from './avboitTransparencyFeature.js';
import { DECAL_REACTIVE_SIGNAL } from './decalFeature.js';
import { FSSS_TRANSPARENT_SCATTER_SIGNAL } from './fsssFeature.js';
import { POST_IMPORTANCE_SIGNAL } from './postProcessFeature.js';
import { REFRACTION_HDR_SIGNAL } from './refractionWaterFeature.js';
import { makePassSpec, type RenderFeature } from './types.js';

export const TEMPORAL_LOCAL_SIGNALS = [
  PREV_VELOCITY_SIGNAL,
  RESOLVED_OPAQUE_SIGNAL,
] as const;

export function buildTemporalPassSpecs(includeGiHistory = true): readonly RenderPassSpec[] {
  return [
    makePassSpec(
      'P15_TemporalOutput',
      'P15 TemporalOutput · TAA/TAAU (Catmull-Rom 5-tap + YCoCg 3×3 + ΔV disocclusion + reactive) & transparency composite',
      'temporal',
      'M1',
      includeGiHistory
        ? ['FoggedHDR', 'VelocityBuffer', 'GBufferDepth']
        : ['FoggedHDR', 'VelocityBuffer'],
      [RESOLVED_OPAQUE_SIGNAL, 'FinalHDR'],
      'temporal',
      {
        optionalReads: includeGiHistory
          ? [
              'TransparentAccum',
              OIT_TRANSMITTANCE_SIGNAL,
              FSSS_TRANSPARENT_SCATTER_SIGNAL,
              DECAL_REACTIVE_SIGNAL,
              REFRACTION_HDR_SIGNAL,
            ]
          : ['TransparentAccum'],
        historyReads: ['TemporalHistory', PREV_VELOCITY_SIGNAL, POST_IMPORTANCE_SIGNAL],
        usesHistory: true,
      },
    ),
    makePassSpec(
      'P16_HistoryCopy',
      'P16 HistoryCopy · persist unit-correct linear Temporal / PrevVelocity / GI / Specular histories',
      'temporal',
      'M1',
      [RESOLVED_OPAQUE_SIGNAL, 'VelocityBuffer'],
      includeGiHistory
        ? ['TemporalHistory', PREV_VELOCITY_SIGNAL, 'GIHistory', SPECULAR_HISTORY_SIGNAL]
        : ['TemporalHistory', PREV_VELOCITY_SIGNAL],
      'temporal',
      {
        colorDomain: 'transport',
        ...(includeGiHistory
          ? { optionalReads: ['IndirectDiffuseIrradiance', 'IndirectSpecularRadiance'] }
          : {}),
      },
    ),
  ];
}

export const TEMPORAL_PASS_SPECS: readonly RenderPassSpec[] = buildTemporalPassSpecs(true);

export interface TemporalFeatureUniforms {
  readonly taaOn: TslUniform<number>;
  readonly historyValid: TslUniform<number>;
}

const NEIGHBOR_3X3_OFFSETS = [
  [-1, -1], [0, -1], [1, -1],
  [-1, 0],  [0, 0],  [1, 0],
  [-1, 1],  [0, 1],  [1, 1],
] as const;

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

  // Allocate cross-frame previous-velocity history (`renderSize`) and display-tier
  // pre-exposure opaque TAA output (`displaySize`) so `TemporalHistory` stays free
  // of exposure scaling and semi-transparent overlays.
  session.ensureLocalSignalTarget(PREV_VELOCITY_SIGNAL, 'render', { hdr: true });
  session.ensureLocalSignalTarget(RESOLVED_OPAQUE_SIGNAL, 'display', { hdr: true });

  let prevOverlayModeKey = '';

  return {
    id: 'temporal_output',
    passes: buildTemporalPassSpecs(includeGiHistory),
    uniforms,
    update(ctx: FrameContext<RenderSession>): void {
      if (ctx.history.resetReason !== null) {
        uniforms.historyValid.value = 0;
      }
      // Flush TAA opaque history (leaving GI/Specular/Froxel histories intact)
      // when discrete fog/FSSS presentation modes switch so A/B toggles do not
      // ghost previous FSSS halos across frames.
      const fog = ctx.config.fog;
      const fsss = ctx.config.fsss;
      const overlayModeKey = `${fog.mode}|${fog.transmittance}|${fog.scatterOpticalDepth}|${fsss.enabled}|${fsss.variant}`;
      if (prevOverlayModeKey !== '' && overlayModeKey !== prevOverlayModeKey) {
        uniforms.historyValid.value = 0;
      }
      prevOverlayModeKey = overlayModeKey;
      uniforms.taaOn.value = ctx.config.post.taa ? 1 : 0;
    },
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();
      const f = session.frameUniforms;

      // Stage A: Opaque TAA / TAAU resolve (unexposed scene-linear HDR at displaySize).
      const resolveOpaqueMaterial = makeFullscreenMaterial(() => Fn(() => {
        const renderTexel = vec2(1, 1).div(max(f.resolution, vec2(1, 1)));
        // §8.1: Sample `FoggedHDR` at the exact same pixel-aligned `uv()` as
        // `VelocityBuffer`, `GBuffer`, `TransparentAccum`, and `DecalReactive`
        // (zero ±0.5 px mask misalignment, zero bilinear unjitter blur). Sub-pixel
        // Halton phases accumulate across display-tier `TemporalHistory`.
        const fogged = session.sampleSignal('FoggedHDR', uv()).rgb;

        const velSample = session.sampleSignal('VelocityBuffer', uv());
        const velocity = velSample.rg;
        const velocityReactive = clamp(velSample.b, 0, 1);

        const rawHistoryUV = uv().sub(velocity);
        const inBounds = step(0, rawHistoryUV.x).mul(step(rawHistoryUV.x, 1))
          .mul(step(0, rawHistoryUV.y)).mul(step(rawHistoryUV.y, 1));
        const historyUV = clamp(rawHistoryUV, vec2(0.0005), vec2(0.9995));

        // 5-tap Catmull-Rom sharpening fetch on display-tier `TemporalHistory`,
        // plus temporally accumulated opaque coverage in `.a` for anti-aliased sky compositing.
        const histRgb = sampleCatmullRom5TapTsl(
          (c) => session.sampleSignalLevel('TemporalHistory', c, 0),
          historyUV,
          f.displayResolution,
        );
        const histCov = clamp(
          session.sampleSignalLevel('TemporalHistory', historyUV, 0).a,
          float(0),
          float(1),
        );
        const sceneDepthTex = session.sceneDepth.textures[0]!;
        const currGeomCov = clamp(
          textureLevel(sceneDepthTex, uv(), 0).a.mul(100000),
          float(0),
          float(1),
        );

        // 3×3 Karis-weighted YCoCg variance moments from render-tier `FoggedHDR`
        // + 3×3 opaque coverage min/max bounds for ghost-free temporal sky masking.
        let m1 = vec3(0, 0, 0);
        let m2 = vec3(0, 0, 0);
        let minCov: TslNode = float(1);
        let maxCov: TslNode = float(0);
        for (const [ox, oy] of NEIGHBOR_3X3_OFFSETS) {
          const tapUV = clamp(
            uv().add(vec2(ox, oy).mul(renderTexel)),
            vec2(0.0005),
            vec2(0.9995),
          );
          const tapRgb = session.sampleSignalLevel('FoggedHDR', tapUV, 0).rgb;
          const tapYcc = rgbToYCoCgTsl(karisTonemapTsl(tapRgb));
          m1 = m1.add(tapYcc);
          m2 = m2.add(tapYcc.mul(tapYcc));
          const tapCov = clamp(
            textureLevel(sceneDepthTex, tapUV, 0).a.mul(100000),
            float(0),
            float(1),
          );
          minCov = min(minCov, tapCov);
          maxCov = max(maxCov, tapCov);
        }

        // §8.1 Reprojected motion-vector delta `ΔV_i = ||V_i - Π(V_{i-1})||`
        // disocclusion & acceleration detection (informed by NeuralHairGAA).
        const prevVelReproj = session.sampleSignalLevel(PREV_VELOCITY_SIGNAL, historyUV, 0).rg;
        const disoccFactor = velocityDisocclusionTsl(velocity, prevVelReproj, f.resolution);
        const speedPx = length(velocity.mul(f.resolution));

        // §8.2 Next-frame importance feedback from previous frame's DOF / MotionBlur:
        // sharp in-focus regions stay at 1.0 full sharpness, heavily blurred regions
        // relax variance gamma slightly for smooth temporal stability.
        const importancePrev = session.pool.has(POST_IMPORTANCE_SIGNAL)
          ? clamp(session.sampleSignalLevel(POST_IMPORTANCE_SIGNAL, uv(), 0).r, 0.35, 1.0)
          : float(1.0);
        const motionTighten = clamp(speedPx.mul(0.08).add(disoccFactor.mul(0.65)), 0, 1);
        const gamma = mix(float(1.35), float(0.85), motionTighten).mul(
          mix(float(1.12), float(1.0), importancePrev),
        );

        const currentTone = karisTonemapTsl(fogged);
        const historyTone = karisTonemapTsl(histRgb);
        const clippedTone = clipYCoCgVarianceTsl(historyTone, m1, m2, gamma);

        // Unified Reactive Mask: velocity reactive + decal reactive + transparent/refract
        // coverage + `FLAG_HAIR_STRAND` motion guard.
        const accum = session.sampleSignal('TransparentAccum', uv());
        const refract = includeGiHistory
          ? session.sampleSignal(REFRACTION_HDR_SIGNAL, uv())
          : vec4(0, 0, 0, 0);
        const decalReactive = includeGiHistory
          ? clamp(session.sampleSignal(DECAL_REACTIVE_SIGNAL, uv()).r, 0, 1)
          : float(0);
        const isHair = includeGiHistory ? session.gbufferMeta(uv()).isHair : float(0);
        const hairReactive = isHair.mul(clamp(speedPx.sub(0.15).mul(0.55), 0, 0.85));

        const combinedReactive = clamp(
          max(
            max(velocityReactive, decalReactive),
            max(max(accum.a.mul(2.5), refract.a.mul(2.5)), hairReactive),
          ),
          0,
          1,
        );

        // Higher convergence weight on strictly stationary pixels (0.95) when live Halton
        // jitter is active suppresses 60 Hz edge shimmer while dropping back immediately under
        // motion (and preserving fast 0.86 convergence when jitter === [0, 0] under deterministicCapture).
        const isTaau = step(f.renderScale, float(0.99));
        const motionBaseWeight = mix(float(0.86), float(0.91), isTaau);
        const hasJitter = step(float(1e-7), length(f.jitter));
        const stationaryFactor = clamp(float(1).sub(speedPx.mul(4.0)), float(0), float(1))
          .mul(float(1).sub(disoccFactor))
          .mul(hasJitter);
        const baseWeight = mix(motionBaseWeight, float(0.95), stationaryFactor);
        const disoccAtten = float(1).sub(disoccFactor.mul(0.85));
        const reactiveAtten = float(1).sub(combinedReactive.mul(0.95));
        const speedAtten = clamp(float(1).sub(speedPx.mul(0.015)), 0.55, 1);

        const taaWeight = clamp(
          baseWeight
            .mul(uniforms.taaOn)
            .mul(uniforms.historyValid)
            .mul(inBounds)
            .mul(disoccAtten)
            .mul(reactiveAtten)
            .mul(speedAtten),
          0,
          0.95,
        );

        const blendedTone = mix(currentTone, clippedTone, taaWeight);
        const temporal = karisUntonemapTsl(blendedTone);
        const clampedHistCov = clamp(histCov, minCov, maxCov);
        const resolvedGeomCov = mix(currGeomCov, clampedHistCov, taaWeight);
        // Output `.a = resolvedGeomCov` (temporally anti-aliased opaque coverage for P17_Present sky compositing).
        return max(vec4(temporal, resolvedGeomCov), vec4(0));
      })());

      // Stage B: Composite Layer-2 refraction, AVBOIT transparency, and transparent
      // FSSS halo over the resolved opaque HDR, then apply frame exposure into `FinalHDR`.
      const compositeFinalMaterial = makeFullscreenMaterial(() => {
        const temporal = session.sampleSignal(RESOLVED_OPAQUE_SIGNAL).rgb;
        const accum = session.sampleSignal('TransparentAccum');
        const refract = includeGiHistory
          ? session.sampleSignal(REFRACTION_HDR_SIGNAL)
          : vec4(0, 0, 0, 0);
        const withRefract = mix(temporal, refract.rgb, clamp(refract.a, 0, 1));
        const bgTrans = includeGiHistory
          ? clamp(session.sampleSignal(OIT_TRANSMITTANCE_SIGNAL).rgb, 0, 1)
          : float(1).sub(clamp(accum.a, 0, 1));
        const transFsssHalo = includeGiHistory
          ? max(session.sampleSignal(FSSS_TRANSPARENT_SCATTER_SIGNAL).rgb, 0)
          : float(0);
        const composited = accum.rgb.add(withRefract.mul(bgTrans)).add(transFsssHalo);
        return max(vec4(composited.mul(f.exposure), 1), vec4(0));
      });

      const prevVelocityMaterial = makeFullscreenMaterial(
        () => session.sampleSignal('VelocityBuffer'),
      );
      const giHistoryMaterial = includeGiHistory
        ? makeFullscreenMaterial(() => session.sampleSignal('IndirectDiffuseIrradiance'))
        : null;
      const specHistoryMaterial = includeGiHistory
        ? makeFullscreenMaterial(() => session.sampleSignal('IndirectSpecularRadiance'))
        : null;

      session.onDispose(() => {
        resolveOpaqueMaterial.dispose();
        compositeFinalMaterial.dispose();
        prevVelocityMaterial.dispose();
        giHistoryMaterial?.dispose();
        specHistoryMaterial?.dispose();
      });

      executors.set('P15_TemporalOutput', () => {
        const renderer = session.platform.renderer;
        const quad = session.platform.quad;

        session.clearSignalOverride(RESOLVED_OPAQUE_SIGNAL);
        quad.material = resolveOpaqueMaterial;
        renderer.setRenderTarget(session.pool.current(RESOLVED_OPAQUE_SIGNAL));
        quad.render(renderer);
        session.pool.swap(RESOLVED_OPAQUE_SIGNAL);

        session.clearSignalOverride('FinalHDR');
        quad.material = compositeFinalMaterial;
        renderer.setRenderTarget(session.pool.current('FinalHDR'));
        quad.render(renderer);
        renderer.setRenderTarget(null);
        session.pool.swap('FinalHDR');
      });

      executors.set('P16_HistoryCopy', () => {
        const renderer = session.platform.renderer;
        const quad = session.platform.quad;

        // Zero-copy ping-pong: swap the display-tier `temporal:ResolvedOpaque` RT
        // directly into `TemporalHistory` without a fullscreen RGBA16F blit pass.
        session.clearSignalOverride('TemporalHistory');
        session.clearSignalOverride(RESOLVED_OPAQUE_SIGNAL);
        session.swapSignalTargets(RESOLVED_OPAQUE_SIGNAL, 'TemporalHistory');

        session.clearSignalOverride(PREV_VELOCITY_SIGNAL);
        quad.material = prevVelocityMaterial;
        renderer.setRenderTarget(session.pool.current(PREV_VELOCITY_SIGNAL));
        quad.render(renderer);
        session.pool.swap(PREV_VELOCITY_SIGNAL);

        uniforms.historyValid.value = 1;

        if (includeGiHistory && giHistoryMaterial && specHistoryMaterial) {
          session.clearSignalOverride('GIHistory');
          quad.material = giHistoryMaterial;
          renderer.setRenderTarget(session.pool.current('GIHistory'));
          quad.render(renderer);
          session.pool.swap('GIHistory');
          if (session.allUniforms['giHistoryValid']) {
            session.allUniforms['giHistoryValid'].value = 1;
          }

          session.clearSignalOverride(SPECULAR_HISTORY_SIGNAL);
          quad.material = specHistoryMaterial;
          renderer.setRenderTarget(session.pool.current(SPECULAR_HISTORY_SIGNAL));
          quad.render(renderer);
          session.pool.swap(SPECULAR_HISTORY_SIGNAL);
          if (session.allUniforms['specHistoryValid']) {
            session.allUniforms['specHistoryValid'].value = 1;
          }
        }
        renderer.setRenderTarget(null);
      });

      return executors;
    },
  };
}
