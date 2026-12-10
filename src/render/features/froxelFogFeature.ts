import { Color, MeshBasicNodeMaterial, NoBlending, type Vector3 } from 'three/webgpu';
import {
  Fn,
  abs,
  assignMaterialNodes,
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
  mrt,
  normalize,
  select,
  sqrt,
  step,
  struct,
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
import { ATMOSPHERE_LUTS_SIGNAL } from './atmosphereFeature.js';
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

export function buildFogPassSpecs(
  opaqueInputSignal: GraphSignal = 'ClearOpaqueHDR',
  emitDiagnosticSignals = true,
  includeAtmosphere = false,
): readonly RenderPassSpec[] {
  const mediumWrites: readonly GraphSignal[] = emitDiagnosticSignals
    ? ['OpaqueFogHDR', 'FogPrefix', FOG_TRANSMITTANCE_TAUS_SIGNAL]
    : ['OpaqueFogHDR'];
  const mediumOptionalReads: GraphSignal[] = includeAtmosphere
    ? ['FroxelGrid', ATMOSPHERE_LUTS_SIGNAL]
    : ['FroxelGrid'];
  const mediumCondition = includeAtmosphere
    ? {
        kind: 'anyOf' as const,
        conditions: [
          { kind: 'flag' as const, path: 'fog.mode', equals: 'froxel' },
          { kind: 'flag' as const, path: 'fog.mode', equals: 'analytic' },
          {
            kind: 'allOf' as const,
            conditions: [
              { kind: 'flag' as const, path: 'atmosphere.enabled', equals: true },
              { kind: 'flag' as const, path: 'atmosphere.aerialPerspective', equals: true },
            ],
          },
        ],
      }
    : {
        kind: 'anyOf' as const,
        conditions: [
          { kind: 'flag' as const, path: 'fog.mode', equals: 'froxel' },
          { kind: 'flag' as const, path: 'fog.mode', equals: 'analytic' },
        ],
      };
  return [
    makePassSpec(
      'P11a_Froxel',
      'P11a Froxel 3D · inject (CSM/local shadow + self-shadow + HG + local volumes) -> temporal -> RGB prefix',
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
      'P11+P12 Fused Medium & FogCompose (3-MRT OpaqueFogHDR + FogPrefix + TransmittanceTauS + Aerial Perspective)',
      'fog',
      'M3',
      [opaqueInputSignal, 'GBufferDepth'],
      mediumWrites,
      'fog',
      {
        optionalReads: mediumOptionalReads,
        condition: mediumCondition,
      },
    ),
  ];
}

export const FROXEL_FOG_PASS_SPECS: readonly RenderPassSpec[] = buildFogPassSpecs('ClearOpaqueHDR', true, true);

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
  emitDiagnosticSignals = true,
  includeAtmosphere = false,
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
    passes: buildFogPassSpecs(opaqueInputSignal, emitDiagnosticSignals, includeAtmosphere),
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
      if (includeAtmosphere && ctx.config.atmosphere.enabled) {
        const tod = session.atmosphere.syncConfig(ctx.config);
        fv.uniforms.ambientColor.value.setRGB(
          tod.fogAmbientColor[0],
          tod.fogAmbientColor[1],
          tod.fogAmbientColor[2],
        );
        uniforms.fogColor.value.setRGB(
          tod.fogAmbientColor[0],
          tod.fogAmbientColor[1],
          tod.fogAmbientColor[2],
        );
      } else {
        uniforms.fogColor.value.setRGB(gMed.ambientColor[0], gMed.ambientColor[1], gMed.ambientColor[2]);
      }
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

      // §10.2 Fused 3-MRT P11_Medium + P12_FogCompose (24 B/sample):
      // Evaluates 3D Froxel + analytic far continuation ONCE per fragment and
      // simultaneously writes:
      //   #0 `output`       -> OpaqueFogHDR  (T_rgb * Clear + S)
      //   #1 `fogPrefix`    -> FogPrefix     (S, T_lum)
      //   #2 `fogTransTauS` -> fog:TransmittanceTauS (T_rgb, tau_s)
      const FogMrtStruct = struct(
        { opaqueFog: 'vec4', fogPrefix: 'vec4', transTauS: 'vec4' },
        'FogMediumComposeMrt',
      );
      const fusedFogMaterial = new MeshBasicNodeMaterial();
      fusedFogMaterial.depthTest = false;
      fusedFogMaterial.depthWrite = false;
      fusedFogMaterial.blending = NoBlending;
      {
        const clearInputNode = session.sampleSignal(opaqueInputSignal);
        const fogRes = Fn(() => {
          const cVp = session.viewPosition();
          const geom = cVp.geom;
          const pos = cVp.position.xyz;
          const rayDistance = sqrt(max(dot(pos, pos), float(0))).mul(geom);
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

          const outScatter = max(mix(ana.scatter, froxelScatter, uniforms.fogFroxelOn), vec3(0));
          const outTRgb = clamp(mix(anaTRgb, froxelTRgb, uniforms.fogFroxelOn), vec3(0), vec3(1));
          const outTLuma = clamp(mix(anaTLuma, froxelTLuma, uniforms.fogFroxelOn), float(0), float(1));
          const outTauS = max(mix(ana.tauSLuma, froxelTauS, uniforms.fogFroxelOn), float(0));

          // Pure fog compose (identical semantics to legacy P12_FogCompose, zero extra pass!)
          const scalarT = vec3(outTLuma, outTLuma, outTLuma);
          const activeT = mix(scalarT, outTRgb, uniforms.fogRgbTransmittanceOn);
          const localTrans = mix(vec3(1, 1, 1), activeT, geom.mul(uniforms.fogModeOn));
          const localInscatter = outScatter.mul(geom).mul(uniforms.fogModeOn);

          // §12.2 Hillaire 2020 3D Aerial Perspective LUT integration (identity when atmosphere off)
          const aerial = includeAtmosphere
            ? session.atmosphere.sampleAerialPerspectiveTsl(uv(), rayDistance)
            : { scatter: vec3(0), transmittance: float(1) };
          const apT = mix(float(1), aerial.transmittance, geom);
          const apS = aerial.scatter.mul(geom);
          const trans = localTrans.mul(apT);
          const inscatter = localInscatter.add(localTrans.mul(apS));
          const fogged = clearInputNode.rgb.mul(trans).add(inscatter);
          const tLuma = clamp(dot(trans, lumaVec), float(0), float(1));

          return FogMrtStruct(
            max(vec4(fogged, tLuma), vec4(0)),
            vec4(inscatter, tLuma),
            vec4(outTRgb.mul(apT), outTauS),
          );
        })().toVar('fogComposeMrt');
        assignMaterialNodes(fusedFogMaterial, {
          mrtNode: mrt({
            output: fogRes.get('opaqueFog'),
            fogPrefix: fogRes.get('fogPrefix'),
            fogTransTauS: fogRes.get('transTauS'),
          }),
        });
      }

      const refreshFroxelDiagnosticMirrors = (): void => {
        session.platform.quad.material = mirrorInjectMaterial;
        session.platform.renderer.setRenderTarget(session.froxelInject);
        session.platform.quad.render(session.platform.renderer);

        session.platform.quad.material = mirrorGridMaterial;
        const gridTarget = session.pool.current('FroxelGrid');
        session.platform.renderer.setRenderTarget(gridTarget);
        session.platform.quad.render(session.platform.renderer);
        session.platform.renderer.setRenderTarget(null);
      };
      session.froxelDiagnosticRefresh = refreshFroxelDiagnosticMirrors;

      session.onDispose(() => {
        if (session.froxelDiagnosticRefresh === refreshFroxelDiagnosticMirrors) {
          session.froxelDiagnosticRefresh = null;
        }
        mirrorInjectMaterial.dispose();
        mirrorGridMaterial.dispose();
        fusedFogMaterial.dispose();
      });

      executors.set('P11a_Froxel', () => {
        session.clearSignalOverride('FroxelGrid');
        // 1. Dispatch the 3 real 3D WebGPU compute kernels (Inject -> Temporal -> Integrate)
        fv.dispatch();

        // 2. §10.2 On-demand 2D diagnostic atlas mirror: only render in live loop when
        // viewing `FroxelGrid` (GPU readbacks also trigger `froxelDiagnosticRefresh()`).
        if (session.activeDebugSignal === 'FroxelGrid') {
          refreshFroxelDiagnosticMirrors();
        }
      });

      executors.set('P11_Medium', () => {
        session.clearSignalOverride('OpaqueFogHDR');
        session.clearSignalOverride('FogPrefix');
        session.clearSignalOverride(FOG_TRANSMITTANCE_TAUS_SIGNAL);
        const renderer = session.platform.renderer;
        session.platform.quad.material = fusedFogMaterial;
        renderer.setRenderTarget(session.pool.current('OpaqueFogHDR'));
        session.platform.quad.render(renderer);
        renderer.setRenderTarget(null);
      });

      return executors;
    },
  };
}
