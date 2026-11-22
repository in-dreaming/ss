import { Color, type Vector3 } from 'three/webgpu';
import {
  Fn,
  abs,
  clamp,
  dot,
  exp,
  float,
  floor,
  fract,
  makeFullscreenMaterial,
  max,
  min,
  mix,
  normalize,
  select,
  sqrt,
  step,
  texture3DLevel,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
  type TslNode,
  type TslUniform,
} from '../../platform/three/tsl.js';
import type { FrameContext, GraphSignal, LocalSignal, PassExecutor, RenderPassSpec } from '../graph/types.js';
import {
  FROXEL_COLS,
  FROXEL_ROWS,
  FROXEL_SLICES,
  type RenderSession,
} from '../session/RenderSession.js';
import { REC709_LUMA } from '../fog/froxelMath.js';
import { AREA_LIGHT_PREFILTER_SIGNAL } from './areaLightPrefilterFeature.js';
import { LIGHT_CULL_SIGNAL } from './lightClusterFeature.js';
import { LOCAL_SHADOW_ATLAS_SIGNAL } from '../lighting/shadowAtlas.js';
import { makePassSpec, type RenderFeature } from './types.js';

/**
 * §4.4 Pipeline-local full-res RGBA16F signal emitted by `P11_Medium`:
 *   `.rgb` = per-channel RGB transmittance `T_rgb = (T_r, T_g, T_b)`
 *   `.a`   = separated scattering optical depth `tau_s = integral sigma_s ds`
 *
 * Separating `tau_s` from total extinction `tau_t` guarantees that pure
 * absorption media (`sigma_a > 0, sigma_s = 0`) yield `tau_s == 0` so FSSS
 * produces strictly ZERO blur.
 */
export const FOG_TRANSMITTANCE_TAUS_SIGNAL: LocalSignal = 'fog:TransmittanceTauS';

export const FOG_LOCAL_SIGNALS: readonly LocalSignal[] = [
  FOG_TRANSMITTANCE_TAUS_SIGNAL,
] as const;

export function buildFogPassSpecs(opaqueInputSignal: GraphSignal = 'ClearOpaqueHDR'): readonly RenderPassSpec[] {
  return [
    makePassSpec(
      'P11a_Froxel',
      'P11a Froxel 3D · inject (CSM/local shadow + HG + local volumes) -> temporal -> RGB prefix',
      'medium',
      'M3',
      [],
      ['FroxelGrid'],
      'froxel',
      {
        extent: 'froxel',
        optionalReads: [
          'ShadowDepth',
          LOCAL_SHADOW_ATLAS_SIGNAL,
          LIGHT_CULL_SIGNAL,
          AREA_LIGHT_PREFILTER_SIGNAL,
        ],
        condition: { kind: 'flag', path: 'fog.mode', equals: 'froxel' },
      },
    ),
    makePassSpec(
      'P11_Medium',
      'P11 Medium / FogPrefix(S, T_lum) + fog:TransmittanceTauS(T_rgb, tau_s) from 3D Froxel',
      'medium',
      'M3',
      ['GBufferDepth'],
      ['FogPrefix', FOG_TRANSMITTANCE_TAUS_SIGNAL],
      'medium',
      {
        optionalReads: ['FroxelGrid'],
        condition: {
          kind: 'anyOf',
          conditions: [
            { kind: 'flag', path: 'fog.mode', equals: 'froxel' },
            { kind: 'flag', path: 'fog.mode', equals: 'analytic' },
          ],
        },
      },
    ),
    makePassSpec(
      'P12_FogCompose',
      'P12 FogCompose · pure OpaqueFogHDR = T_rgb * Clear + S',
      'fog',
      'M3',
      [opaqueInputSignal, 'GBufferDepth'],
      ['OpaqueFogHDR'],
      'fog',
      {
        optionalReads: ['FogPrefix', FOG_TRANSMITTANCE_TAUS_SIGNAL],
      },
    ),
  ];
}

export const FROXEL_FOG_PASS_SPECS: readonly RenderPassSpec[] = buildFogPassSpecs('ClearOpaqueHDR');

export interface FogFeatureUniforms {
  readonly fogDensity: TslUniform<number>;
  readonly fogColor: TslUniform<Color>;
  readonly fogBaseHeight: TslUniform<number>;
  readonly fogFroxelOn: TslUniform<number>;
  readonly fogModeOn: TslUniform<number>;
  readonly fogRgbTransmittanceOn: TslUniform<number>;
  readonly fogMaxDistance: TslUniform<number>;
  /** §1.7: gate the P11a airIndicesRead per-light in-scattering term. */
  readonly fogLightInscatter: TslUniform<number>;
}

export function createFroxelFogFeature(
  session: RenderSession,
  lightDirectionUniform: TslUniform<Vector3>,
  initialMode: string,
  initialMaxDist: number,
  opaqueInputSignal: GraphSignal = 'ClearOpaqueHDR',
): RenderFeature & { readonly uniforms: FogFeatureUniforms } {
  const uniforms: FogFeatureUniforms = {
    fogDensity: uniform(initialMode === 'off' ? 0 : 0.035),
    fogColor: uniform(new Color(0.45, 0.55, 0.68)),
    fogBaseHeight: uniform(1.2),
    fogFroxelOn: uniform(initialMode === 'froxel' ? 1 : 0),
    fogModeOn: uniform(initialMode === 'off' ? 0 : 1),
    fogRgbTransmittanceOn: uniform(0),
    fogMaxDistance: uniform(initialMaxDist),
    fogLightInscatter: uniform(1),
  };

  session.ensureLocalSignalTarget(FOG_TRANSMITTANCE_TAUS_SIGNAL, 'render', { hdr: true });

  session.registerUniforms({
    fogDensity: uniforms.fogDensity,
    fogColor: uniforms.fogColor,
    fogBaseHeight: uniforms.fogBaseHeight,
    fogFroxelOn: uniforms.fogFroxelOn,
    fogModeOn: uniforms.fogModeOn,
    fogRgbTransmittanceOn: uniforms.fogRgbTransmittanceOn,
    fogMaxDistance: uniforms.fogMaxDistance,
    fogLightInscatter: uniforms.fogLightInscatter,
  });
  session.onShadowFrustumChange((snap) => {
    uniforms.fogBaseHeight.value = snap.fogBaseHeight;
    session.froxelVolume.setBaseHeight(snap.fogBaseHeight);
  });

  return {
    id: 'froxel_fog',
    passes: buildFogPassSpecs(opaqueInputSignal),
    uniforms,
    update(ctx: FrameContext<RenderSession>): void {
      const fv = session.froxelVolume;
      const sunCol = session.allUniforms['lightColor']?.value as Color | undefined;
      const sunInt = session.allUniforms['lightIntensity']?.value as number | undefined;
      fv.syncSun(
        lightDirectionUniform.value,
        sunCol ?? new Color(1, 0.96, 0.9),
        typeof sunInt === 'number' ? sunInt : 2.0,
      );
      fv.update(ctx.config, ctx.history.resetReason);

      const gMed = fv.currentGlobalMedium;
      uniforms.fogDensity.value = ctx.config.fog.mode === 'off' ? 0 : gMed.density;
      uniforms.fogColor.value.setRGB(gMed.ambientColor[0], gMed.ambientColor[1], gMed.ambientColor[2]);
      uniforms.fogFroxelOn.value = ctx.config.fog.mode === 'froxel' ? 1 : 0;
      uniforms.fogModeOn.value = ctx.config.fog.mode === 'off' ? 0 : 1;
      uniforms.fogRgbTransmittanceOn.value = ctx.config.fog.transmittance === 'rgb' ? 1 : 0;
      uniforms.fogMaxDistance.value = ctx.config.fog.maxDistanceMeters;
      uniforms.fogLightInscatter.value = ctx.config.fog.lightInscatter ? 1 : 0;

      session.transparencyContext.fogDensity.value = uniforms.fogDensity.value;
      session.transparencyContext.fogColor.value.copy(uniforms.fogColor.value);
    },
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();
      const f = session.frameUniforms;
      const fv = session.froxelVolume;
      const fvu = fv.uniforms;
      const toWorldDir = (v: TslNode): TslNode => session.envState.viewToWorldDir(v);
      const lumaVec = vec3(REC709_LUMA[0], REC709_LUMA[1], REC709_LUMA[2]);
      const froxelSliceDist = (uNorm: TslNode, maxD: TslNode): TslNode =>
        maxD.mul(uNorm).mul(sqrt(max(uNorm, float(0))));

      /**
       * Analytic global height-fog optical depth along a 3D world ray:
       * used both for `fog.mode = 'analytic'` and for far-fog continuation
       * beyond `fog.maxDistanceMeters` (`doc §8.4`). Returns `(tauT_rgb, tauS_luma)`.
       */
      const analyticFarMedium = (
        worldRay: TslNode,
        dStart: TslNode,
        dEnd: TslNode,
      ): { readonly tauTRgb: TslNode; readonly tauSLuma: TslNode; readonly scatter: TslNode } => {
        const kh = max(fvu.heightFalloff, float(0.0001));
        const integralTo = (dist: TslNode): TslNode => {
          const dy0 = clamp(f.camWorldPos.y.sub(fvu.baseHeight), float(-25), float(25));
          const camH = clamp(exp(dy0.mul(kh).mul(-1)), float(0.15), float(1.45));
          const a = clamp(worldRay.y.mul(dist).mul(kh), float(-8), float(8));
          const absA = abs(a);
          const safeA = mix(float(0.002), a, step(float(0.002), absA));
          const expInt = mix(
            float(1).sub(a.mul(0.5)),
            float(1).sub(exp(a.mul(-1))).div(safeA),
            step(float(0.002), absA),
          );
          return max(fvu.globalDensity, float(0))
            .mul(dist)
            .mul(float(0.35).add(float(0.65).mul(camH).mul(expInt)));
        };
        const baseOd = max(integralTo(dEnd).sub(integralTo(dStart)), float(0));
        const gAlb = clamp(fvu.globalAlbedo, vec3(0), vec3(1));
        const tauSRgb = gAlb.mul(baseOd);
        const tauARgb = vec3(1, 1, 1).sub(gAlb).mul(max(fvu.globalAbsorptionWeights, vec3(0))).mul(baseOd);
        const rawTauTRgb = tauARgb.add(tauSRgb);
        const tauTLuma = max(dot(rawTauTRgb, lumaVec), float(0));
        const tauTRgb = mix(vec3(tauTLuma, tauTLuma, tauTLuma), rawTauTRgb, uniforms.fogRgbTransmittanceOn);
        const tauSLuma = max(dot(tauSRgb, lumaVec), float(0));

        const phaseGain = float(1).add(clamp(dot(worldRay, normalize(lightDirectionUniform)), float(-0.5), float(1)).mul(0.22));
        const tRgb = vec3(
          exp(tauTRgb.r.mul(-1)),
          exp(tauTRgb.g.mul(-1)),
          exp(tauTRgb.b.mul(-1)),
        );
        const oneMinusT = max(vec3(1, 1, 1).sub(tRgb), vec3(0));
        const scatter = uniforms.fogColor.mul(phaseGain).mul(gAlb).mul(oneMinusT);
        return { tauTRgb, tauSLuma, scatter };
      };

      // --- 2D Diagnostic Mirrors for `FroxelInject` & `FroxelGrid` ----------
      // Keeps HUD debug inspection and existing `verify-render.mjs` /
      // `verify-multi-light.mjs` readbacks faithfully bound to the live 3D volumes!
      const mirrorInjectMaterial = makeFullscreenMaterial(() => Fn(() => {
        const atlas = uv().mul(vec2(FROXEL_COLS, FROXEL_ROWS));
        const cell = floor(atlas);
        const tile = fract(atlas);
        const sliceIdx = cell.y.mul(FROXEL_COLS).add(cell.x);
        const w = sliceIdx.add(0.5).div(float(FROXEL_SLICES));
        const maxD = max(fvu.maxDistance, float(0.1));
        const d0 = froxelSliceDist(sliceIdx.div(float(FROXEL_SLICES)), maxD);
        const d1 = froxelSliceDist(sliceIdx.add(1).div(float(FROXEL_SLICES)), maxD);
        const ds = max(d1.sub(d0), float(0));

        const uvw = vec3(tile.x, tile.y, w);
        const q = max(texture3DLevel(fv.injectTex3D, uvw, 0).rgb, vec3(0));
        const ext = texture3DLevel(fv.extinctionTex3D, uvw, 0);
        const sigmaTLuma = max(dot(ext.rgb, lumaVec), float(0));
        const tauStep = sigmaTLuma.mul(ds);
        const stepT = exp(tauStep.mul(-1));
        const dS = select(
          sigmaTLuma.greaterThan(float(1e-5)),
          q.mul(float(1).sub(stepT)).div(max(sigmaTLuma, float(1e-5))),
          q.mul(ds),
        );
        return vec4(tauStep, max(dS, vec3(0)));
      })());

      const mirrorGridMaterial = makeFullscreenMaterial(() => Fn(() => {
        const atlas = uv().mul(vec2(FROXEL_COLS, FROXEL_ROWS));
        const cell = floor(atlas);
        const tile = fract(atlas);
        const sliceIdx = cell.y.mul(FROXEL_COLS).add(cell.x);
        const w = sliceIdx.add(0.5).div(float(FROXEL_SLICES));
        const uvw = vec3(tile.x, tile.y, w);
        const prefS = texture3DLevel(fv.prefixScatterTex3D, uvw, 0);
        return vec4(max(prefS.rgb, vec3(0)), clamp(prefS.a, 0, 1));
      })());

      // --- P11_Medium outputs: FogPrefix(S, T_lum) + fog:TransmittanceTauS(T_rgb, tau_s)
      const evalMedium = (): {
        readonly fogPrefix: TslNode;
        readonly transTauS: TslNode;
      } => {
        const cVp = session.viewPosition();
        const pos = cVp.position.xyz;
        const rayDistance = sqrt(max(dot(pos, pos), float(0))).mul(cVp.geom);
        const screenViewRay = normalize(
          vec3(
            uv().x.mul(2).sub(1).mul(f.camTanHalfFov).mul(f.camAspect),
            float(1).sub(uv().y.mul(2)).mul(f.camTanHalfFov),
            float(-1),
          ),
        );
        const rayWorld = toWorldDir(screenViewRay);

        // Analytic path (`fog.mode === 'analytic'`)
        const ana = analyticFarMedium(rayWorld, float(0), rayDistance);
        const anaTRgb = vec3(
          exp(ana.tauTRgb.r.mul(-1)),
          exp(ana.tauTRgb.g.mul(-1)),
          exp(ana.tauTRgb.b.mul(-1)),
        );
        const anaTLuma = clamp(dot(anaTRgb, lumaVec), float(0), float(1));

        // 3D StorageTexture Froxel path (`fog.mode === 'froxel'`) + analytic far continuation
        const maxD = max(uniforms.fogMaxDistance, float(0.1));
        const near = fv.samplePrefix3DNode(uv(), rayDistance);
        const far = analyticFarMedium(rayWorld, maxD, max(rayDistance, maxD));
        const farTRgb = vec3(
          exp(far.tauTRgb.r.mul(-1)),
          exp(far.tauTRgb.g.mul(-1)),
          exp(far.tauTRgb.b.mul(-1)),
        );
        const froxelScatter = near.scatter.add(far.scatter.mul(near.transmittanceRgb));
        const froxelTRgb = near.transmittanceRgb.mul(farTRgb);
        const froxelTLuma = clamp(dot(froxelTRgb, lumaVec), float(0), float(1));
        const froxelTauS = near.tauS.add(far.tauSLuma);

        const outScatter = mix(ana.scatter, froxelScatter, uniforms.fogFroxelOn);
        const outTRgb = mix(anaTRgb, froxelTRgb, uniforms.fogFroxelOn);
        const outTLuma = mix(anaTLuma, froxelTLuma, uniforms.fogFroxelOn);
        const outTauS = mix(ana.tauSLuma, froxelTauS, uniforms.fogFroxelOn);

        return {
          fogPrefix: vec4(max(outScatter, vec3(0)), clamp(outTLuma, 0, 1)),
          transTauS: vec4(clamp(outTRgb, vec3(0), vec3(1)), max(outTauS, float(0))),
        };
      };

      const mediumPrefixMaterial = makeFullscreenMaterial(() => Fn(() => evalMedium().fogPrefix)());
      const mediumTransTauSMaterial = makeFullscreenMaterial(() => Fn(() => evalMedium().transTauS)());

      session.onDispose(() => {
        mirrorInjectMaterial.dispose();
        mirrorGridMaterial.dispose();
        mediumPrefixMaterial.dispose();
        mediumTransTauSMaterial.dispose();
      });

      executors.set('P11a_Froxel', () => {
        session.clearSignalOverride('FroxelGrid');
        // 1. Dispatch the 3 real 3D WebGPU compute kernels (Inject -> Temporal -> Integrate)
        fv.dispatch();

        // 2. Refresh 2D diagnostic slice-atlas views for HUD / regression readback
        session.platform.quad.material = mirrorInjectMaterial;
        session.platform.renderer.setRenderTarget(session.froxelInject);
        session.platform.quad.render(session.platform.renderer);

        session.platform.quad.material = mirrorGridMaterial;
        const gridTarget = session.pool.current('FroxelGrid');
        session.platform.renderer.setRenderTarget(gridTarget);
        session.platform.quad.render(session.platform.renderer);
        session.platform.renderer.setRenderTarget(null);
        session.pool.swap('FroxelGrid');
      });

      executors.set('P11_Medium', () => {
        session.clearSignalOverride('FogPrefix');
        session.clearSignalOverride(FOG_TRANSMITTANCE_TAUS_SIGNAL);
        const renderer = session.platform.renderer;

        session.platform.quad.material = mediumPrefixMaterial;
        renderer.setRenderTarget(session.pool.current('FogPrefix'));
        session.platform.quad.render(renderer);
        session.pool.swap('FogPrefix');

        session.platform.quad.material = mediumTransTauSMaterial;
        renderer.setRenderTarget(session.pool.current(FOG_TRANSMITTANCE_TAUS_SIGNAL));
        session.platform.quad.render(renderer);
        renderer.setRenderTarget(null);
        session.pool.swap(FOG_TRANSMITTANCE_TAUS_SIGNAL);
      });

      // Pure fog composition (no FSSS inside P12): supports both scalar & RGB transmittance!
      executors.set(
        'P12_FogCompose',
        session.writeSignalPass('OpaqueFogHDR', () => {
          const cVp = session.viewPosition();
          const geom = cVp.geom;
          const clear = session.sampleSignal(opaqueInputSignal).rgb;
          const prefix = session.sampleSignal('FogPrefix');
          const transTau = session.sampleSignal(FOG_TRANSMITTANCE_TAUS_SIGNAL);

          const scalarT = vec3(prefix.a, prefix.a, prefix.a);
          const rgbT = clamp(transTau.rgb, vec3(0), vec3(1));
          const activeT = mix(scalarT, rgbT, uniforms.fogRgbTransmittanceOn);
          const trans = mix(vec3(1, 1, 1), activeT, geom.mul(uniforms.fogModeOn));
          const inscatter = prefix.rgb.mul(geom).mul(uniforms.fogModeOn);
          const fogged = clear.mul(trans).add(inscatter);
          const tLuma = clamp(dot(trans, lumaVec), float(0), float(1));
          return max(vec4(fogged, tLuma), vec4(0));
        }),
      );

      return executors;
    },
  };
}
