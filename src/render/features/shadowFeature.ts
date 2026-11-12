import { Color, Vector2, type Material } from 'three/webgpu';
import {
  abs,
  clamp,
  decodeNormal,
  dot,
  dotMatrixRows,
  float,
  max,
  mix,
  normalize,
  sqrt,
  step,
  texture,
  uniform,
  vec2,
  vec4,
  type TslNode,
  type TslUniform,
} from '../../platform/three/tsl.js';
import { SHADOW_MAP_SIZE } from '../../platform/three/frameMatrices.js';
import type { FrameContext, PassExecutor, RenderPassSpec } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import { makePassSpec, type RenderFeature } from './types.js';

export const SHADOW_PASS_SPEC: RenderPassSpec = makePassSpec(
  'P01_Shadow',
  'P01 ShadowDepth · light-space depth map',
  'shadow',
  'M1',
  [],
  ['ShadowDepth'],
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
  buildShadowVisibility(lightDirectionView: TslUniform<unknown>): TslNode;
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
    shadowPcf: uniform(initialFilter === 'pcf' ? 1 : 0),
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

  const buildShadowVisibility = (lightDirectionView: TslUniform<unknown>): TslNode => {
    const { position } = session.viewPosition();
    const nView = normalize(decodeNormal(session.gbufferSample(1).rgb));
    const lView = normalize(lightDirectionView);
    const cosTheta = clamp(dot(nView, lView), 0, 1);
    const sinTheta = sqrt(max(float(1).sub(cosTheta.mul(cosTheta)), float(0)));
    const biasedPos = vec4(
      position.xyz.add(nView.mul(uniforms.shadowNormalBias.mul(float(0.35).add(sinTheta.mul(0.65))))),
      1,
    );
    const clip = dotMatrixRows(session.frameUniforms.lightRows, biasedPos);
    const safeW = mix(float(0.0001), clip.w, step(float(0.0001), abs(clip.w)));
    const ndc = clip.xyz.div(safeW);
    const sUV = vec2(ndc.x.mul(0.5).add(0.5), float(0.5).sub(ndc.y.mul(0.5)));
    const inside = step(0, sUV.x).mul(step(sUV.x, 1))
      .mul(step(0, sUV.y)).mul(step(sUV.y, 1))
      .mul(step(0, ndc.z)).mul(step(ndc.z, 1));
    const slopeBias = uniforms.shadowBias.mul(float(1).add(sinTheta.mul(1.5)));
    const receiver = ndc.z.sub(slopeBias);
    const shadowTex = session.pool.current('ShadowDepth').textures[0]!;
    const offsets = [
      [-1, -1], [0, -1], [1, -1],
      [-1, 0], [0, 0], [1, 0],
      [-1, 1], [0, 1], [1, 1],
    ] as const;
    let lit = float(0);
    for (const [ox, oy] of offsets) {
      const outer = (ox === 0 && oy === 0) ? 0 : 1;
      const weight = mix(float(1 - outer), float(1), uniforms.shadowPcf);
      const tapCoords = sUV.add(vec2(ox, oy).mul(uniforms.shadowTexel).mul(uniforms.shadowFilterRadius));
      const d = session.sampleSignal('ShadowDepth', tapCoords).r;
      void shadowTex;
      lit = lit.add(step(receiver, d).mul(weight));
    }
    const denom = mix(float(1), float(9), uniforms.shadowPcf);
    const filtered = clamp(lit.div(denom), 0, 1);
    return mix(float(1), mix(float(1), filtered, inside), uniforms.shadowOn);
  };

  return {
    id: 'shadow',
    passes: [SHADOW_PASS_SPEC],
    uniforms,
    buildShadowVisibility,
    update(ctx: FrameContext<RenderSession>): void {
      uniforms.shadowOn.value = ctx.config.lighting.shadowMaps ? 1 : 0;
      uniforms.shadowPcf.value = ctx.config.lighting.shadowFilter === 'pcf' ? 1 : 0;
    },
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();
      const clearWhite = new Color(1, 1, 1);

      executors.set('P01_Shadow', () => {
        session.clearSignalOverride('ShadowDepth');
        const opaque = session.platform.queues.opaque;
        const hiddenMeshes: Array<{ mesh: (typeof opaque)[number]['mesh']; wasVisible: boolean }> = [];

        // Fast flat-queue material swap — zero recursive scene.traverse()!
        for (const item of opaque) {
          if (item.desc.noShadowCast || Boolean(item.mesh.userData?.['noShadowCast'])) {
            hiddenMeshes.push({ mesh: item.mesh, wasVisible: item.mesh.visible });
            item.mesh.visible = false;
            continue;
          }
          item.mesh.material = (item.adapted.shadow ?? session.defaultShadowMaterial) as Material;
        }

        session.platform.camera.layers.set(0);
        session.shadowFrustum.camera.layers.set(0);
        session.platform.renderer.setRenderTarget(session.pool.current('ShadowDepth'));
        session.platform.renderer.setClearColor(clearWhite, 1);
        session.platform.renderer.clear();
        session.platform.renderer.render(session.platform.scene, session.shadowFrustum.camera);
        session.platform.renderer.setRenderTarget(null);

        for (const item of opaque) {
          item.mesh.material = item.adapted.main as Material;
        }
        for (const entry of hiddenMeshes) {
          entry.mesh.visible = entry.wasVisible;
        }
      });

      return executors;
    },
  };
}
