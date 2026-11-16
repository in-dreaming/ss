import {
  clamp,
  decodeNormal,
  dot,
  float,
  makeFullscreenMaterial,
  max,
  mix,
  normalize,
  sqrt,
  uniform,
  uv,
  vec2,
  vec4,
  type TslUniform,
} from '../../platform/three/tsl.js';
import type { FrameContext, PassExecutor, RenderPassSpec } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import { makePassSpec, type RenderFeature } from './types.js';

export const HIERARCHY_PASS_SPECS: readonly RenderPassSpec[] = [
  makePassSpec('P04a_AODepth', 'P04a AOFilteredDepth', 'hierarchy', 'M2', ['GBufferDepth'], ['AOFilteredDepth'], 'hierarchy', {
    extent: 'quarter',
  }),
  makePassSpec(
    'P04b_HiZ',
    'P04b ConservativeHiZ · 6-level Min/Max conservative depth pyramid (1/2..1/64)',
    'hierarchy',
    'M2',
    ['GBufferDepth'],
    ['ConservativeHiZ'],
    'hierarchy',
    {
      extent: 'quarter',
      condition: { kind: 'flag', path: 'reflection.enabled', equals: true },
    },
  ),
];

export function createHierarchyFeature(
  session: RenderSession,
  initialAoBackend: string,
): RenderFeature & { readonly aoOn: TslUniform<number> } {
  const aoOn = uniform(initialAoBackend === 'none' ? 0 : 1);
  session.registerUniforms({ aoOn });

  return {
    id: 'depth_hierarchy',
    passes: HIERARCHY_PASS_SPECS,
    aoOn,
    update(ctx: FrameContext<RenderSession>): void {
      aoOn.value = ctx.config.lighting.aoBackend === 'none' ? 0 : 1;
    },
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();
      const geometryMask = session.geometryMask();
      const uRes = session.frameUniforms.resolution;

      // Full 16-tap view-space horizon AO + filtered depth material.
      const horizonMaterial = makeFullscreenMaterial(() => {
        const texel = vec2(1, 1).div(uRes);
        const cVp = session.viewPosition();
        const center = cVp.normDepth;
        const centerPos = cVp.position.xyz;
        const nView = normalize(decodeNormal(session.gbufferSample(1).rgb));
        const dirs = [
          [1, 0], [-1, 0], [0, 1], [0, -1],
          [0.707, 0.707], [-0.707, 0.707], [0.707, -0.707], [-0.707, -0.707],
        ] as const;
        let occlusion = float(0);
        let depthSum = float(0);
        let w = float(0);
        const aoRadius = clamp(cVp.z.mul(0.18), 0.12, 2.5);
        for (let ring = 1; ring <= 2; ring += 1) {
          for (const [dx, dy] of dirs) {
            const off = vec2(dx, dy).mul(texel).mul(ring * 4);
            const sVp = session.viewPositionAt(uv().add(off));
            const diff = sVp.position.xyz.sub(centerPos);
            const distSq = max(dot(diff, diff), float(0.0004));
            const dist = sqrt(distSq);
            const horizon = max(dot(nView, diff.div(dist)).sub(0.08), float(0));
            const falloff = clamp(float(1).sub(dist.div(aoRadius)), 0, 1);
            occlusion = occlusion.add(horizon.mul(falloff).mul(sVp.geom).mul(1.8));
            depthSum = depthSum.add(mix(center, sVp.normDepth, sVp.geom));
            w = w.add(1);
          }
        }
        const rawAo = clamp(float(1).sub(occlusion.div(w)), 0, 1);
        const aoActive = mix(float(1), rawAo, aoOn);
        const filtered = mix(center, depthSum.div(w), 0.4).mul(geometryMask);
        const aoMasked = mix(float(1), aoActive, geometryMask);
        return vec4(filtered, filtered, filtered, aoMasked);
      });

      // Lightweight depth-only downsample used when lighting.aoBackend === 'none'
      // (skips 16 3D position reconstructions and normal decodes!).
      const depthOnlyMaterial = makeFullscreenMaterial(() => {
        const cVp = session.viewPosition();
        const filtered = cVp.normDepth.mul(geometryMask);
        return vec4(filtered, filtered, filtered, 1);
      });

      executors.set('P04a_AODepth', (ctx) => {
        session.clearSignalOverride('AOFilteredDepth');
        const target = session.pool.current('AOFilteredDepth');
        session.platform.quad.material = ctx.config.lighting.aoBackend === 'none'
          ? depthOnlyMaterial
          : horizonMaterial;
        session.platform.renderer.setRenderTarget(target);
        session.platform.quad.render(session.platform.renderer);
        session.platform.renderer.setRenderTarget(null);
        session.pool.swap('AOFilteredDepth');
      });

      // §5.1: true 6-level (`1/2 .. 1/64`) Min/Max conservative depth pyramid,
      // exporting `(maxNormDepth, minZ, maxZ, 1.0)` into `ConservativeHiZ`.
      executors.set('P04b_HiZ', () => {
        session.clearSignalOverride('ConservativeHiZ');
        const target = session.pool.current('ConservativeHiZ');
        session.hizPyramid.build(
          session.platform.renderer,
          session.platform.quad,
          target,
        );
        session.pool.swap('ConservativeHiZ');
      });

      return executors;
    },
  };
}
