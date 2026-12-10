import { Vector2, type Material } from 'three/webgpu';
import {
  normalize,
  screenUV,
  uniform,
  vec4,
  type TslNode,
  type TslUniform,
} from '../../platform/three/tsl.js';
import { SHADOW_MAP_SIZE } from '../../platform/three/frameMatrices.js';
import {
  buildContactShadow,
  buildSunShadowVisibility,
} from '../lighting/shadowSampling.js';
import { LOCAL_SHADOW_ATLAS_SIGNAL } from '../lighting/shadowAtlas.js';
import type { FrameContext, PassExecutor, RenderPassSpec } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import { makePassSpec, type RenderFeature } from './types.js';

export const SHADOW_PASS_SPEC: RenderPassSpec = makePassSpec(
  'P01_Shadow',
  'P01 ShadowDepth · CSM + spot/point shadow atlas (M1 §1.4)',
  'shadow',
  'M1',
  [],
  ['ShadowDepth', LOCAL_SHADOW_ATLAS_SIGNAL],
  'shadow',
  {
    condition: { kind: 'flag', path: 'lighting.shadowMaps', equals: true },
  },
);

export interface ShadowFeatureUniforms {
  readonly shadowFar: TslUniform<number>;
  readonly shadowTexel: TslUniform<Vector2>;
  readonly shadowFilterRadius: TslUniform<number>;
  readonly shadowBias: TslUniform<number>;
  readonly shadowNormalBias: TslUniform<number>;
  readonly shadowOn: TslUniform<number>;
  readonly shadowPcf: TslUniform<number>;
}

export interface ShadowFeature extends RenderFeature {
  readonly uniforms: ShadowFeatureUniforms;
  /**
   * CSM + PCSS sun visibility. A forward F02 caller supplies its real vertex
   * position / normal; deferred callers fall back to the 1x sceneDepth and
   * GBuffer normal reconstruction.
   */
  buildShadowVisibility(
    lightDirectionView: TslUniform<unknown>,
    viewPosition?: TslNode,
    normalView?: TslNode,
    options?: {
      readonly includeContactShadow?: boolean;
      readonly sunAuxTexNode?: TslNode;
      readonly sigmaShadowEnabled?: TslNode;
    },
  ): TslNode;
  /**
   * Short-range screen-space contact shadow (§1.5). It is folded into the SUN
   * visibility by buildSunShadowVisibility, so it affects deferred P05a/P05b,
   * the GI source and forward F02 without darkening emissive surfaces.
   */
  buildContactShadow(
    lightDirectionView: TslUniform<unknown>,
    viewPosition?: TslNode,
    normalView?: TslNode,
  ): TslNode;
}

export function createShadowFeature(
  session: RenderSession,
  initialShadowMaps: boolean,
  initialFilter: string,
): ShadowFeature {
  const uniforms: ShadowFeatureUniforms = {
    shadowFar: uniform(200),
    shadowTexel: uniform(new Vector2(1 / SHADOW_MAP_SIZE, 1 / SHADOW_MAP_SIZE)),
    shadowFilterRadius: uniform(2.0),
    shadowBias: uniform(0.0012),
    shadowNormalBias: uniform(0.035),
    shadowOn: uniform(initialShadowMaps ? 1 : 0),
    shadowPcf: uniform(initialFilter === 'hard' ? 0 : 1),
  };

  session.registerUniforms({
    shadowFar: uniforms.shadowFar,
    shadowTexel: uniforms.shadowTexel,
    shadowFilterRadius: uniforms.shadowFilterRadius,
    shadowBias: uniforms.shadowBias,
    shadowNormalBias: uniforms.shadowNormalBias,
    shadowOn: uniforms.shadowOn,
    shadowPcf: uniforms.shadowPcf,
  });

  const buildShadowVisibility = (
    lightDirectionView: TslUniform<unknown>,
    viewPosition?: TslNode,
    normalView?: TslNode,
    options?: {
      readonly includeContactShadow?: boolean;
      readonly sunAuxTexNode?: TslNode;
      readonly sigmaShadowEnabled?: TslNode;
    },
  ): TslNode => {
    const position = viewPosition ?? session.viewPosition().position;
    const nView = normalView ?? session.decodeGBufferNormal();
    return buildSunShadowVisibility(session, position, nView, lightDirectionView, screenUV, options);
  };

  return {
    id: 'shadow',
    passes: [SHADOW_PASS_SPEC],
    uniforms,
    buildShadowVisibility,
    buildContactShadow: (lightDirectionView, viewPosition, normalView) =>
      buildContactShadow(session, lightDirectionView, viewPosition, normalView),
    update(ctx: FrameContext<RenderSession>): void {
      uniforms.shadowOn.value = ctx.config.lighting.shadowMaps ? 1 : 0;
      uniforms.shadowPcf.value = ctx.config.lighting.shadowFilter === 'hard' ? 0 : 1;
    },
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();
      executors.set('P01_Shadow', () => {
        // The atlas owns material swapping, scissored tile viewports and both
        // render targets. See ShadowAtlasController.render() for the r187
        // RenderTarget viewport/scissor semantics.
        session.shadowAtlas.render();
      });
      return executors;
    },
  };
}

/** Helper for the forward adapter, which already has a real view position. */
export function forwardViewPosition(positionView: TslNode): TslNode {
  return vec4(positionView, 1);
}
