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
  pow,
  sqrt,
  step,
  texture,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
  type TslNode,
  type TslUniform,
} from '../../platform/three/tsl.js';
import type { FrameContext, GraphSignal, PassExecutor, RenderPassSpec } from '../graph/types.js';
import {
  FROXEL_COLS,
  FROXEL_ROWS,
  FROXEL_SLICES,
  FROXEL_TILE_H,
  FROXEL_TILE_W,
  type RenderSession,
} from '../session/RenderSession.js';
import { accumulateAirLightInscatter } from '../lighting/airLightScatter.js';
import { AREA_LIGHT_PREFILTER_SIGNAL } from './areaLightPrefilterFeature.js';
import { makePassSpec, type RenderFeature } from './types.js';

export function buildFogPassSpecs(opaqueInputSignal: GraphSignal = 'ClearOpaqueHDR'): readonly RenderPassSpec[] {
  return [
    makePassSpec(
      'P11a_Froxel',
      'P11a FroxelGrid · injection + depth prefix integration',
      'medium',
      'M3',
      [],
      ['FroxelGrid'],
      'froxel',
      {
        extent: 'froxel',
        // §1.9: P11a samples the LOD3 mean of the P04d screen pyramid.
        optionalReads: [AREA_LIGHT_PREFILTER_SIGNAL],
        condition: { kind: 'flag', path: 'fog.mode', equals: 'froxel' },
      },
    ),
    makePassSpec(
      'P11_Medium',
      'P11 Medium / FogPrefix(S,T) from FroxelGrid',
      'medium',
      'M3',
      ['GBufferDepth'],
      ['FogPrefix'],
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
      'P12 FogCompose · pure OpaqueFogHDR = T * Clear + S',
      'fog',
      'M3',
      [opaqueInputSignal, 'GBufferDepth'],
      ['OpaqueFogHDR'],
      'fog',
      {
        optionalReads: ['FogPrefix'],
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
    fogMaxDistance: uniform(initialMaxDist),
    fogLightInscatter: uniform(1),
  };

  session.registerUniforms({
    fogDensity: uniforms.fogDensity,
    fogColor: uniforms.fogColor,
    fogBaseHeight: uniforms.fogBaseHeight,
    fogFroxelOn: uniforms.fogFroxelOn,
    fogMaxDistance: uniforms.fogMaxDistance,
    fogLightInscatter: uniforms.fogLightInscatter,
  });
  session.onShadowFrustumChange((snap) => {
    uniforms.fogBaseHeight.value = snap.fogBaseHeight;
  });

  return {
    id: 'froxel_fog',
    passes: buildFogPassSpecs(opaqueInputSignal),
    uniforms,
    update(ctx: FrameContext<RenderSession>): void {
      uniforms.fogDensity.value = ctx.config.fog.mode === 'off' ? 0 : 0.035;
      uniforms.fogFroxelOn.value = ctx.config.fog.mode === 'froxel' ? 1 : 0;
      uniforms.fogMaxDistance.value = ctx.config.fog.maxDistanceMeters;
      uniforms.fogLightInscatter.value = ctx.config.fog.lightInscatter ? 1 : 0;

      session.transparencyContext.fogDensity.value = uniforms.fogDensity.value;
      session.transparencyContext.fogColor.value.copy(uniforms.fogColor.value);
    },
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();
      const f = session.frameUniforms;
      const toWorldDir = (v: TslNode): TslNode => session.envState.viewToWorldDir(v);
      const froxelSliceDist = (uNorm: TslNode, maxD: TslNode): TslNode =>
        maxD.mul(uNorm).mul(sqrt(max(uNorm, float(0))));
      const froxelPhaseGain = (worldRay: TslNode): TslNode =>
        float(1).add(clamp(dot(worldRay, normalize(lightDirectionUniform)), -0.5, 1).mul(0.22));

      const worldRayOpticalDepth = (worldRay: TslNode, dist: TslNode): TslNode => {
        const kh = 0.06;
        const dy0 = clamp(f.camWorldPos.y.sub(uniforms.fogBaseHeight), -25, 25);
        const camH = clamp(exp(dy0.mul(-kh)), 0.15, 1.45);
        const a = clamp(worldRay.y.mul(dist).mul(kh), -8, 8);
        const absA = abs(a);
        const safeA = mix(float(0.002), a, step(float(0.002), absA));
        const expIntegral = mix(
          float(1).sub(a.mul(0.5)),
          float(1).sub(exp(a.mul(-1))).div(safeA),
          step(float(0.002), absA),
        );
        return uniforms.fogDensity.mul(dist).mul(float(0.35).add(float(0.65).mul(camH).mul(expIntegral)));
      };

      const injectMaterial = makeFullscreenMaterial(() => Fn(() => {
        const atlas = uv().mul(vec2(FROXEL_COLS, FROXEL_ROWS));
        const cell = floor(atlas);
        const tile = fract(atlas);
        const slice = cell.y.mul(FROXEL_COLS).add(cell.x);
        const maxD = max(uniforms.fogMaxDistance, float(0.1));
        const d0 = froxelSliceDist(slice.div(FROXEL_SLICES), maxD);
        const d1 = froxelSliceDist(slice.add(1).div(FROXEL_SLICES), maxD);

        const tileRayView = normalize(
          vec3(
            tile.x.mul(2).sub(1).mul(f.camTanHalfFov).mul(f.camAspect),
            float(1).sub(tile.y.mul(2)).mul(f.camTanHalfFov),
            float(-1),
          ),
        );
        const tileRayWorld = toWorldDir(tileRayView);
        const tauStep = max(
          worldRayOpticalDepth(tileRayWorld, d1).sub(worldRayOpticalDepth(tileRayWorld, d0)),
          float(0),
        );
        const phase = froxelPhaseGain(tileRayWorld);

        // §1.7: per-froxel in-scattering from the clustered AIR light table.
        // The froxel atlas is 24 slices over a u^1.5 depth distribution while
        // the culling grid is 16 log slices; clusterIdAt() maps from the actual
        // cell view-space position, so no explicit slice remapping is needed.
        const viewPosition = tileRayView.mul(mix(d0, d1, 0.5));
        const airScatter = accumulateAirLightInscatter(session, {
          screenUV: tile,
          viewPosition,
          rayWorld: tileRayWorld,
          enabled: uniforms.fogLightInscatter,
        });
        const oneMinusT = max(float(1).sub(exp(tauStep.mul(-1))), float(0));
        const dS = uniforms.fogColor.mul(phase).add(airScatter).mul(oneMinusT);
        return vec4(tauStep, dS);
      })());

      const integrateMaterial = makeFullscreenMaterial(() => {
        const atlas = uv().mul(vec2(FROXEL_COLS, FROXEL_ROWS));
        const cell = floor(atlas);
        const tile = fract(atlas);
        const slice = cell.y.mul(FROXEL_COLS).add(cell.x);
        const maxD = max(uniforms.fogMaxDistance, float(0.1));
        const d1 = froxelSliceDist(slice.add(1).div(FROXEL_SLICES), maxD);

        const tileRayView = normalize(
          vec3(
            tile.x.mul(2).sub(1).mul(f.camTanHalfFov).mul(f.camAspect),
            float(1).sub(tile.y.mul(2)).mul(f.camTanHalfFov),
            float(-1),
          ),
        );
        const tileRayWorld = toWorldDir(tileRayView);
        const inj = texture(session.froxelInject.textures[0]!, uv());
        const stepOneMinusT = max(float(1).sub(exp(inj.r.mul(-1))), float(0.00001));
        const mediumColor = mix(
          uniforms.fogColor.mul(froxelPhaseGain(tileRayWorld)),
          inj.gba.div(stepOneMinusT),
          step(float(0.0001), inj.r),
        );
        const tauPrefix = max(worldRayOpticalDepth(tileRayWorld, d1), float(0));
        const T = exp(tauPrefix.mul(-1));
        const S = mediumColor.mul(float(1).sub(T));
        return vec4(S, T);
      });

      executors.set('P11a_Froxel', () => {
        session.clearSignalOverride('FroxelGrid');
        session.platform.quad.material = injectMaterial;
        session.platform.renderer.setRenderTarget(session.froxelInject);
        session.platform.quad.render(session.platform.renderer);

        session.platform.quad.material = integrateMaterial;
        const gridTarget = session.pool.current('FroxelGrid');
        session.platform.renderer.setRenderTarget(gridTarget);
        session.platform.quad.render(session.platform.renderer);
        session.platform.renderer.setRenderTarget(null);
        session.pool.swap('FroxelGrid');
      });

      executors.set(
        'P11_Medium',
        session.writeSignalPass('FogPrefix', () => {
          const cVp = session.viewPosition();
          const pos = cVp.position.xyz;
          const rayDistance = sqrt(max(dot(pos, pos), float(0))).mul(cVp.geom);
          const tau = uniforms.fogDensity.mul(rayDistance);
          const analytic = vec4(
            uniforms.fogColor.mul(float(1).sub(exp(tau.mul(-1)))),
            exp(tau.mul(-1)),
          );

          const maxD = max(uniforms.fogMaxDistance, float(0.1));
          const dNear = min(rayDistance, maxD);
          const normD = clamp(dNear.div(maxD), 0, 1);
          const sCont = mix(
            float(0),
            clamp(pow(max(normD, float(0.000001)), float(1 / 1.5)).mul(FROXEL_SLICES), 0, FROXEL_SLICES),
            step(float(0.000001), normD),
          );
          const m = min(floor(sCont), float(FROXEL_SLICES - 1));
          const uLo = m.div(FROXEL_SLICES);
          const uHi = m.add(1).div(FROXEL_SLICES);
          const dLo = froxelSliceDist(uLo, maxD);
          const dHi = froxelSliceDist(uHi, maxD);
          const tSlice = clamp(dNear.sub(dLo).div(max(dHi.sub(dLo), float(0.0001))), 0, 1);

          const tileLocal = clamp(
            uv(),
            vec2(0.5 / FROXEL_TILE_W, 0.5 / FROXEL_TILE_H),
            vec2(1 - 0.5 / FROXEL_TILE_W, 1 - 0.5 / FROXEL_TILE_H),
          );
          const sampleSlice = (idx: TslNode): TslNode => {
            const r = floor(idx.div(FROXEL_COLS));
            const c = idx.sub(r.mul(FROXEL_COLS));
            const aUV = vec2(c, r).add(tileLocal).div(vec2(FROXEL_COLS, FROXEL_ROWS));
            return session.sampleSignal('FroxelGrid', aUV);
          };
          const rawLo = sampleSlice(max(m.sub(1), float(0)));
          const prefixLo = mix(vec4(0, 0, 0, 1), rawLo, step(0.5, m));
          const prefixHi = sampleSlice(m);
          const nearPrefix = mix(prefixLo, prefixHi, tSlice);

          const screenViewRay = normalize(
            vec3(
              uv().x.mul(2).sub(1).mul(f.camTanHalfFov).mul(f.camAspect),
              float(1).sub(uv().y.mul(2)).mul(f.camTanHalfFov),
              float(-1),
            ),
          );
          const rayWorld = toWorldDir(screenViewRay);
          const tauFar = max(
            worldRayOpticalDepth(rayWorld, max(rayDistance, maxD)).sub(worldRayOpticalDepth(rayWorld, maxD)),
            float(0),
          );
          const tFar = exp(tauFar.mul(-1));
          const sFar = uniforms.fogColor.mul(froxelPhaseGain(rayWorld)).mul(float(1).sub(tFar));
          const froxel = vec4(
            nearPrefix.rgb.add(sFar.mul(nearPrefix.a)),
            nearPrefix.a.mul(tFar),
          );
          return mix(analytic, froxel, uniforms.fogFroxelOn);
        }),
      );

      // Pure fog composition (no hardcoded 20-tap FSSS inside P12!).
      executors.set(
        'P12_FogCompose',
        session.writeSignalPass('OpaqueFogHDR', () => {
          const cVp = session.viewPosition();
          const geom = cVp.geom;
          const clear = session.sampleSignal(opaqueInputSignal).rgb;
          const prefix = session.sampleSignal('FogPrefix');
          const transmittance = mix(float(1), prefix.a, geom);
          const inscatter = prefix.rgb.mul(geom);
          const fogged = clear.mul(transmittance).add(inscatter);
          return max(vec4(fogged, transmittance), vec4(0));
        }),
      );

      return executors;
    },
  };
}
