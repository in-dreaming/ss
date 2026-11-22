import {
  Fn,
  abs,
  clamp,
  dot,
  exp,
  float,
  makeFullscreenMaterial,
  max,
  min,
  mix,
  pow,
  select,
  sqrt,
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
import { makeRenderTarget } from '../../platform/three/createPlatform.js';
import type { FrameContext, LocalSignal, PassExecutor, RenderPassSpec } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import { REC709_LUMA } from '../fog/froxelMath.js';
import { OIT_TRANSMITTANCE_SIGNAL } from './avboitTransparencyFeature.js';
import { FOG_TRANSMITTANCE_TAUS_SIGNAL } from './froxelFogFeature.js';
import { makePassSpec, type RenderFeature } from './types.js';

/**
 * §4.5 Pipeline-local RGBA16F signal emitted by `P14e_FsssTransparent`:
 *   `.rgb` = depth-guided multi-scale fog scatter halo from transparent
 *            emissive ribbons & additive GPU particles (`fsss.transparentSources`)
 *   `.a`   = normalized halo energy indicator
 *
 * Pruned completely (zero GPU cost, falls back to `BlackRGBA`) whenever
 * `fsss.transparentSources === false` or FSSS is disabled.
 */
export const FSSS_TRANSPARENT_SCATTER_SIGNAL: LocalSignal = 'fsss:TransparentScatter';

export const FSSS_LOCAL_SIGNALS: readonly LocalSignal[] = [
  FSSS_TRANSPARENT_SCATTER_SIGNAL,
] as const;

export const FSSS_PASS_SPEC: RenderPassSpec = makePassSpec(
  'P13_FSSS',
  'P13 FSSS · depth-guided bilateral optical-depth scatter (FSSS-A / Elek 2013 FSSS-B)',
  'fsss',
  'M3',
  ['OpaqueFogHDR', 'AOFilteredDepth', 'GBufferDepth'],
  ['FoggedHDR'],
  'fsss',
  {
    optionalReads: ['FogPrefix', FOG_TRANSMITTANCE_TAUS_SIGNAL],
    condition: {
      kind: 'anyOf',
      conditions: [
        { kind: 'flag', path: 'fsss.variant', equals: 'normalized_multiscale_a' },
        { kind: 'flag', path: 'fsss.variant', equals: 'paper_b' },
      ],
    },
  },
);

export const FSSS_TRANSPARENT_PASS_SPEC: RenderPassSpec = makePassSpec(
  'P14e_FsssTransparent',
  'P14e FSSS Transparent Sources · fog glow halo from transparent emissives & particles',
  'transparency',
  'M4',
  ['TransparentAccum', 'AOFilteredDepth'],
  [FSSS_TRANSPARENT_SCATTER_SIGNAL],
  'fsss',
  {
    optionalReads: [OIT_TRANSMITTANCE_SIGNAL, 'FogPrefix', FOG_TRANSMITTANCE_TAUS_SIGNAL, 'FroxelGrid'],
    condition: {
      kind: 'allOf',
      conditions: [
        { kind: 'flag', path: 'fsss.enabled', equals: true },
        { kind: 'flag', path: 'fsss.transparentSources', equals: true },
        {
          kind: 'anyOf',
          conditions: [
            { kind: 'flag', path: 'fsss.variant', equals: 'normalized_multiscale_a' },
            { kind: 'flag', path: 'fsss.variant', equals: 'paper_b' },
          ],
        },
      ],
    },
  },
);

export const FSSS_PASS_SPECS: readonly RenderPassSpec[] = [
  FSSS_PASS_SPEC,
  FSSS_TRANSPARENT_PASS_SPEC,
] as const;

export interface FsssFeatureUniforms {
  readonly fsssStrength: TslUniform<number>;
  readonly fsssSpread: TslUniform<number>;
  readonly fsssScale: TslUniform<number>;
  readonly fsssMipLevels: TslUniform<number>;
  readonly fsssOpticalDepthPower: TslUniform<number>;
  readonly fsssScatterOdOnly: TslUniform<number>;
  readonly fsssPhaseG: TslUniform<number>;
  readonly fsssAlbedoLuma: TslUniform<number>;
  readonly fsssFogActive: TslUniform<number>;
  readonly fsssFroxelOn: TslUniform<number>;
  readonly fsssPaperBOn: TslUniform<number>;
}

/**
 * Independent P13 FSSS (FSSS-A & Elek et al. 2013 FSSS-B) + P14e Transparent
 * Emissive Sources feature.
 *
 * Architectural wins:
 *  - Separated scattering optical depth `tau_s` (`fog:TransmittanceTauS.a`):
 *    when `fog.scatterOpticalDepth === true`, pure-absorption media (`sigma_s = 0`)
 *    have `tau_s === 0` and produce STRICTLY ZERO blur.
 *  - Dual precompiled materials (`scatterAMaterial` and `paperBMaterial`):
 *    switching `fsss.variant` between `normalized_multiscale_a` and `paper_b`
 *    requires zero shader recompilation.
 *  - `P14e_FsssTransparent` is conditionally compiled by `RenderGraph` only
 *    when `fsss.transparentSources === true`; otherwise it is pruned to zero cost.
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
    fsssScatterOdOnly: uniform(1),
    fsssPhaseG: uniform(0.45),
    fsssAlbedoLuma: uniform(0.85),
    fsssFogActive: uniform(1),
    fsssFroxelOn: uniform(1),
    fsssPaperBOn: uniform(0),
  };

  session.ensureLocalSignalTarget(FSSS_TRANSPARENT_SCATTER_SIGNAL, 'render', { hdr: true });

  session.registerUniforms({
    fsssStrength: uniforms.fsssStrength,
    fsssSpread: uniforms.fsssSpread,
    fsssScale: uniforms.fsssScale,
    fsssMipLevels: uniforms.fsssMipLevels,
    fsssOpticalDepthPower: uniforms.fsssOpticalDepthPower,
    fsssScatterOdOnly: uniforms.fsssScatterOdOnly,
    fsssPhaseG: uniforms.fsssPhaseG,
    fsssAlbedoLuma: uniforms.fsssAlbedoLuma,
    fsssFogActive: uniforms.fsssFogActive,
    fsssFroxelOn: uniforms.fsssFroxelOn,
    fsssPaperBOn: uniforms.fsssPaperBOn,
  });

  return {
    id: 'fsss_a',
    passes: FSSS_PASS_SPECS,
    uniforms,
    update(ctx: FrameContext<RenderSession>): void {
      const fsss = ctx.config.fsss;
      const fog = ctx.config.fog;
      const gMed = session.froxelVolume.currentGlobalMedium;
      const albedoLuma =
        gMed.albedo[0] * REC709_LUMA[0] +
        gMed.albedo[1] * REC709_LUMA[1] +
        gMed.albedo[2] * REC709_LUMA[2];

      uniforms.fsssStrength.value = fsss.enabled && fsss.variant !== 'off' ? fsss.strength : 0;
      uniforms.fsssSpread.value = fsss.spreadScreenFraction;
      uniforms.fsssScale.value = fsss.scale;
      uniforms.fsssMipLevels.value = fsss.mipLevels;
      uniforms.fsssOpticalDepthPower.value = fsss.opticalDepthPower;
      uniforms.fsssScatterOdOnly.value = fog.scatterOpticalDepth ? 1 : 0;
      uniforms.fsssPhaseG.value = Math.min(0.92, Math.max(-0.75, gMed.phaseG));
      uniforms.fsssAlbedoLuma.value = Math.min(1, Math.max(0, albedoLuma));
      uniforms.fsssFogActive.value = fog.mode === 'off' ? 0 : 1;
      uniforms.fsssFroxelOn.value = fog.mode === 'froxel' ? 1 : 0;
      uniforms.fsssPaperBOn.value = fsss.variant === 'paper_b' ? 1 : 0;
    },
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();
      const geometryMask = session.geometryMask();
      const fv = session.froxelVolume;
      const lumaVec = vec3(REC709_LUMA[0], REC709_LUMA[1], REC709_LUMA[2]);

      /**
       * Helper: compute effective optical depth `tau` at `sampleUV`:
       *  - When `fog.scatterOpticalDepth === true`: returns separated `tau_s`
       *    from `fog:TransmittanceTauS.a` (strictly 0 when `sigma_s == 0`!).
       *  - When `fog.scatterOpticalDepth === false`: returns total extinction
       *    optical depth `-ln(max(T_lum, 1e-4))` for signed A/B comparison.
       */
      const sampleEffectiveTau = (sampleUV?: TslNode, mask?: TslNode): TslNode => {
        const transTau = sampleUV
          ? session.sampleSignal(FOG_TRANSMITTANCE_TAUS_SIGNAL, sampleUV)
          : session.sampleSignal(FOG_TRANSMITTANCE_TAUS_SIGNAL);
        const prefix = sampleUV
          ? session.sampleSignal('FogPrefix', sampleUV)
          : session.sampleSignal('FogPrefix');
        const tauS = max(transTau.a, float(0));
        const oneMinusT = clamp(float(1).sub(prefix.a), 0, 0.9999);
        // Approximate total optical depth monotonic with 1 - T_lum
        const tauTotal = oneMinusT.div(max(float(1).sub(oneMinusT.mul(0.55)), float(0.05)));
        const rawTau = mix(tauTotal, tauS, uniforms.fsssScatterOdOnly);
        const gated = mask ? rawTau.mul(mask) : rawTau;
        return gated.mul(uniforms.fsssFogActive);
      };

      // ---- 1. FSSS-A (`normalized_multiscale_a`) -------------------------
      const scatterAMaterial = makeFullscreenMaterial(() => Fn(() => {
        const fogged = session.sampleSignal('OpaqueFogHDR').rgb;
        const centerDepth = session.sampleSignal('AOFilteredDepth').r;
        const tauEff = sampleEffectiveTau(undefined, geometryMask);
        const hasScatter = step(float(1e-5), tauEff);
        const scatFrac = clamp(float(1).sub(exp(tauEff.mul(-1))), 0, 1);
        const odFactor = pow(max(scatFrac, float(0)), uniforms.fsssOpticalDepthPower);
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
        const blendAmt = clamp(uniforms.fsssStrength, 0, 1).mul(hasScatter);
        return max(vec4(mix(fogged, diffuse, blendAmt), 1), vec4(0));
      })());

      // ---- 2. FSSS-B (`paper_b`, Elek et al. 2013 APSF) ------------------
      // Physically-based atmospheric PSF parameterized by (tau_s, phaseG):
      //  - 32-tap Golden-Angle Vogel spiral sampling a continuous 2-component
      //    Elek et al. 2013 APSF Gaussian mixture (sharp forward core + broad
      //    multiple-scattering wing driven by sigma_theta(tau_s, g)), avoiding
      //    discrete ring ghost copies.
      //  - True metric asymmetric depth-aware foreground protection (Elek §4.2):
      //    reads linear viewZ in METERS from 1x sceneDepth so distant bright
      //    emitters behind a closer dark occluder (`tapZ > centerZ`) hit a
      //    strict exponential occlusion wall (`exp(-dzBehindMeters * 14.0)`),
      //    sealing foreground pillars from bleed regardless of scene depthScale.
      const paperBMaterial = makeFullscreenMaterial(() => Fn(() => {
        const fogged = session.sampleSignal('OpaqueFogHDR').rgb;
        const centerVp = session.viewPosition();
        const centerZ = centerVp.z;
        const tauCenter = sampleEffectiveTau(undefined, geometryMask);
        const hasScatter = step(float(1e-5), tauCenter);

        const q = clamp(uniforms.fsssPhaseG, -0.75, 0.92);
        const mu = float(1).sub(q); // 0.08..1.75 (smaller = sharper forward peak)
        const tauPow = pow(max(tauCenter, float(0)), max(uniforms.fsssOpticalDepthPower, float(0.25)));
        const sigmaTheta = clamp(
          sqrt(max(tauPow, float(0)))
            .mul(float(0.18).add(mu.mul(0.46)))
            .mul(float(1).add(tauPow.mul(0.28))),
          0,
          1.25,
        );
        const maxR = clamp(
          uniforms.fsssSpread.mul(sigmaTheta).mul(float(1.45).add(uniforms.fsssScale.mul(2.1))),
          0,
          0.095,
        );
        const aspect = max(session.frameUniforms.camAspect, float(0.5));
        const invAspect = float(1).div(aspect);

        // Elek 2013 2-component radial APSF widths (normalised radial u in 0..1)
        const forwardBias = clamp(q, 0, 0.92);
        const coreSigma = float(0.22).add(mu.mul(0.12));
        const wingSigma = float(0.52).add(min(tauPow, float(1.5)).mul(0.22));
        const coreAmp = float(0.55).add(forwardBias.mul(0.55));
        const wingAmp = float(0.45).add(min(tauPow, float(1.5)).mul(0.65)).mul(float(1).sub(forwardBias.mul(0.35)));

        // Center anchor weight prevents division collapse on sharp foreground edges
        const centerAnchor = float(0.42).add(forwardBias.mul(0.48));
        let psfAccum = fogged.mul(centerAnchor);
        let psfWeight = centerAnchor;

        const TAPS = 32;
        const GOLDEN_ANGLE = 2.399963229728653;
        const activeScale = clamp(uniforms.fsssMipLevels.div(5), 0.25, 1.5);
        for (let i = 0; i < TAPS; i += 1) {
          const uLin = Math.sqrt((i + 0.5) / TAPS);
          const rNorm = Math.pow(uLin, 1.2);
          const angle = i * GOLDEN_ANGLE;
          const dx = Math.cos(angle) * rNorm;
          const dy = Math.sin(angle) * rNorm;
          const offset = vec2(float(dx).mul(invAspect), float(dy)).mul(maxR.mul(activeScale));
          const tapUV = clamp(uv().add(offset), vec2(0.001), vec2(0.999));

          const tapVp = session.viewPositionAt(tapUV);
          const tapZ = tapVp.z;
          const tapTau = sampleEffectiveTau(tapUV);

          // Elek 2013 radial APSF weight (core + wing Gaussian mixture)
          const u2 = float(rNorm * rNorm);
          const gCore = exp(u2.div(coreSigma.mul(coreSigma).mul(2)).mul(-1)).mul(coreAmp);
          const gWing = exp(u2.div(wingSigma.mul(wingSigma).mul(2)).mul(-1)).mul(wingAmp);
          const apsfW = gCore.add(gWing);

          // Metric asymmetric foreground-protection depth wall (in meters):
          //  - Tap BEHIND center (`tapZ > centerZ`): hard wall `exp(-dz * 16)`
          //    so distant neon at z=8m NEVER leaks onto a foreground pillar at z=3.5m.
          //  - Tap at SAME depth (`|dz| < 0.5m`): full weight (~1.0) -> rich halo on backdrop.
          //  - Tap IN FRONT (`tapZ < centerZ`): bounded by tap scattering optical depth.
          const dzBehind = max(tapZ.sub(centerZ).sub(0.18), float(0));
          const dzFront = max(centerZ.sub(tapZ).sub(0.18), float(0));
          const behindWall = exp(dzBehind.mul(-16.0));
          const frontWall = exp(dzFront.mul(-2.5)).mul(clamp(tapTau.mul(1.8), 0.12, 1));
          const asymDepthW = select(
            tapZ.greaterThan(centerZ),
            behindWall,
            frontWall,
          ).mul(tapVp.geom);

          const tapScatGate = clamp(float(1).sub(exp(tapTau.mul(-2.4))), 0, 1);
          const w = apsfW.mul(asymDepthW).mul(tapScatGate);
          const c = session.sampleSignal('OpaqueFogHDR', tapUV).rgb;
          psfAccum = psfAccum.add(c.mul(w));
          psfWeight = psfWeight.add(w);
        }

        const psfColor = psfAccum.div(max(psfWeight, float(0.0001)));
        const scatEnergy = clamp(
          float(1).sub(exp(tauCenter.mul(max(uniforms.fsssAlbedoLuma, float(0.15))).mul(-1.55))),
          0,
          0.95,
        );
        const blendAmt = clamp(uniforms.fsssStrength, 0, 1).mul(scatEnergy).mul(hasScatter);
        return max(vec4(mix(fogged, psfColor, blendAmt), 1), vec4(0));
      })());

      // ---- 3. P14e_FsssTransparent (`fsss.transparentSources = true`) ----
      // Three-pass anti-aliased separable volumetric glow (Quarter-Res 4x4 box
      // prefilter -> Quarter-Res H Gaussian -> Full-Res V Gaussian with per-pixel
      // opaque occluder protection) for silky-smooth, zero-banding halos around
      // transparent neon ribbons & additive GPU sparks.
      const qtrW = Math.max(2, Math.ceil(session.platform.width / 4));
      const qtrH = Math.max(2, Math.ceil(session.platform.height / 4));
      const transScatterQ = makeRenderTarget(qtrW, qtrH, { hdr: true });
      const transScatterH = makeRenderTarget(qtrW, qtrH, { hdr: true });
      session.onResize((w, h) => {
        const nw = Math.max(2, Math.ceil(w / 4));
        const nh = Math.max(2, Math.ceil(h / 4));
        transScatterQ.setSize(nw, nh);
        transScatterH.setSize(nw, nh);
      });

      const GAUSS_OFFSETS = [-6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6] as const;
      const GAUSS_SIGMA = 3.0;
      const BOX_OFFSETS: readonly [number, number][] = [
        [-1, -1],
        [1, -1],
        [-1, 1],
        [1, 1],
      ];

      // Pass 0 (Quarter-Res 4x4 bilinear prefilter): weight emitters by metric tau_s(z)
      const transPrefilterMaterial = makeFullscreenMaterial(() => Fn(() => {
        const texel = vec2(1, 1).div(max(session.frameUniforms.resolution, vec2(1, 1)));
        const gDensity = max(fv.uniforms.globalDensity, float(0));
        const gAlbedoLuma = max(uniforms.fsssAlbedoLuma, float(0));

        let accRgb = vec3(0, 0, 0);
        let accDepth = float(0);
        let accLumW = float(0);

        for (const [ox, oy] of BOX_OFFSETS) {
          const tapUV = clamp(uv().add(texel.mul(vec2(ox, oy))), vec2(0.001), vec2(0.999));
          const tapAccum = session.sampleSignal('TransparentAccum', tapUV).rgb;
          const tapDepth = session.sampleSignal(OIT_TRANSMITTANCE_SIGNAL, tapUV).a;
          const tapLum = dot(tapAccum, lumaVec);
          const hasSource = step(float(0.002), tapLum).mul(step(float(0.01), tapDepth));

          const froxelTauS = fv.samplePrefix3DNode(tapUV, tapDepth).tauS;
          const analyticTauS = gDensity.mul(gAlbedoLuma).mul(tapDepth);
          const tapTauS = mix(analyticTauS, froxelTauS, uniforms.fsssFroxelOn)
            .mul(uniforms.fsssFogActive);
          const tapTauFallback = clamp(
            float(1).sub(exp(gDensity.mul(tapDepth).mul(-1))),
            0,
            1,
          ).mul(uniforms.fsssFogActive);
          const tapEffTau = mix(tapTauFallback, tapTauS, uniforms.fsssScatterOdOnly);
          const scatFactor = clamp(float(1).sub(exp(tapEffTau.mul(-2.2))), 0, 1);

          const w = hasSource.mul(scatFactor);
          accRgb = accRgb.add(tapAccum.mul(w).mul(0.25));
          accDepth = accDepth.add(tapDepth.mul(tapLum).mul(w));
          accLumW = accLumW.add(tapLum.mul(w));
        }

        const repDepth = select(
          accLumW.greaterThan(0.0001),
          accDepth.div(max(accLumW, float(0.0001))),
          float(0),
        );
        return max(vec4(accRgb, repDepth), vec4(0));
      })());

      // Pass 1 (Quarter-Res Horizontal): sub-Nyquist 13-tap Gaussian blur (zero banding)
      const transBlurHMaterial = makeFullscreenMaterial(() => Fn(() => {
        const qTexelX = float(4).div(max(session.frameUniforms.resolution.x, float(1)));
        const q = clamp(uniforms.fsssPhaseG, -0.75, 0.92);
        const mu = float(1).sub(q);
        const radiusMul = clamp(
          float(0.85).add(mu.mul(0.35)).mul(float(0.8).add(uniforms.fsssScale.mul(0.7))),
          0.6,
          1.45,
        );
        const stepX = qTexelX.mul(radiusMul);

        let accRgb = vec3(0, 0, 0);
        let accDepth = float(0);
        let accLumW = float(0);
        let wSum = float(0);

        for (const k of GAUSS_OFFSETS) {
          const gw = Math.exp(-(k * k) / (2 * GAUSS_SIGMA * GAUSS_SIGMA));
          const tapUV = clamp(uv().add(vec2(stepX.mul(k), float(0))), vec2(0.001), vec2(0.999));
          const tapSample = textureLevel(transScatterQ.textures[0]!, tapUV, 0);
          const tapLum = dot(tapSample.rgb, lumaVec);
          const w = float(gw);
          accRgb = accRgb.add(tapSample.rgb.mul(w));
          accDepth = accDepth.add(tapSample.a.mul(tapLum).mul(w));
          accLumW = accLumW.add(tapLum.mul(w));
          wSum = wSum.add(w);
        }

        const outRgb = accRgb.div(max(wSum, float(0.0001)));
        const repDepth = select(
          accLumW.greaterThan(0.0001),
          accDepth.div(max(accLumW, float(0.0001))),
          float(0),
        );
        return max(vec4(outRgb, repDepth), vec4(0));
      })());

      // Pass 2 (Full-Res Vertical): sub-Nyquist 13-tap Gaussian gather + opaque foreground occlusion
      const transBlurVMaterial = makeFullscreenMaterial(() => Fn(() => {
        const centerVp = session.viewPosition();
        const centerOpaqueZ = centerVp.z; // METERS
        const centerOpaqueGeom = centerVp.geom;
        const qTexelY = float(4).div(max(session.frameUniforms.resolution.y, float(1)));
        const q = clamp(uniforms.fsssPhaseG, -0.75, 0.92);
        const mu = float(1).sub(q);
        const radiusMul = clamp(
          float(0.85).add(mu.mul(0.35)).mul(float(0.8).add(uniforms.fsssScale.mul(0.7))),
          0.6,
          1.45,
        );
        const stepY = qTexelY.mul(radiusMul);

        let accRgb = vec3(0, 0, 0);
        let wSum = float(0);

        for (const k of GAUSS_OFFSETS) {
          const gw = Math.exp(-(k * k) / (2 * GAUSS_SIGMA * GAUSS_SIGMA));
          const tapUV = clamp(uv().add(vec2(float(0), stepY.mul(k))), vec2(0.001), vec2(0.999));
          const hSample = textureLevel(transScatterH.textures[0]!, tapUV, 0);
          const tapDepth = hSample.a;
          const dzOccluded = max(tapDepth.sub(centerOpaqueZ).sub(0.25), float(0));
          const occVis = mix(float(1), exp(dzOccluded.mul(-12.0)), centerOpaqueGeom.mul(step(float(0.01), tapDepth)));
          accRgb = accRgb.add(hSample.rgb.mul(float(gw)).mul(occVis));
          wSum = wSum.add(float(gw));
        }

        const normHalo = accRgb.div(max(wSum, float(0.0001)));
        const strength = clamp(uniforms.fsssStrength, 0, 1);
        const outHalo = normHalo.mul(strength).mul(float(1.15).add(uniforms.fsssPaperBOn.mul(0.25)));
        const haloLuma = clamp(dot(outHalo, lumaVec), 0, 1);
        return max(vec4(outHalo, haloLuma), vec4(0));
      })());

      session.onDispose(() => {
        scatterAMaterial.dispose();
        paperBMaterial.dispose();
        transPrefilterMaterial.dispose();
        transBlurHMaterial.dispose();
        transBlurVMaterial.dispose();
        transScatterQ.dispose();
        transScatterH.dispose();
      });

      executors.set('P13_FSSS', (ctx) => {
        if (!ctx.config.fsss.enabled || ctx.config.fsss.variant === 'off' || ctx.config.fsss.strength <= 0) {
          // Skip all bilateral texture taps when FSSS is off: zero-copy alias!
          session.aliasSignal('FoggedHDR', 'OpaqueFogHDR');
          return;
        }
        session.clearSignalOverride('FoggedHDR');
        const target = session.pool.current('FoggedHDR');
        session.platform.quad.material =
          ctx.config.fsss.variant === 'paper_b' ? paperBMaterial : scatterAMaterial;
        session.platform.renderer.setRenderTarget(target);
        session.platform.quad.render(session.platform.renderer);
        session.platform.renderer.setRenderTarget(null);
        session.pool.swap('FoggedHDR');
      });

      executors.set('P14e_FsssTransparent', (ctx) => {
        if (
          !ctx.config.fsss.enabled
          || !ctx.config.fsss.transparentSources
          || ctx.config.fsss.variant === 'off'
          || ctx.config.fsss.strength <= 0
          || ctx.config.fog.mode === 'off'
        ) {
          session.bindZeroFallback(FSSS_TRANSPARENT_SCATTER_SIGNAL);
          return;
        }
        session.clearSignalOverride(FSSS_TRANSPARENT_SCATTER_SIGNAL);
        const renderer = session.platform.renderer;
        session.platform.quad.material = transPrefilterMaterial;
        renderer.setRenderTarget(transScatterQ);
        session.platform.quad.render(renderer);

        session.platform.quad.material = transBlurHMaterial;
        renderer.setRenderTarget(transScatterH);
        session.platform.quad.render(renderer);

        const target = session.pool.current(FSSS_TRANSPARENT_SCATTER_SIGNAL);
        session.platform.quad.material = transBlurVMaterial;
        renderer.setRenderTarget(target);
        session.platform.quad.render(renderer);
        renderer.setRenderTarget(null);
        session.pool.swap(FSSS_TRANSPARENT_SCATTER_SIGNAL);
      });

      return executors;
    },
  };
}
