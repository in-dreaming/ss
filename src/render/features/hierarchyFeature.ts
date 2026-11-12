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
  texture,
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
  makePassSpec('P04b_HiZ', 'P04b ConservativeHiZ', 'hierarchy', 'M2', ['GBufferDepth'], ['ConservativeHiZ'], 'hierarchy', {
    extent: 'quarter',
    condition: { kind: 'flag', path: 'reflection.enabled', equals: true },
  }),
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

      executors.set(
        'P04b_HiZ',
        session.writeSignalPass('ConservativeHiZ', () => {
          const texel = vec2(4, 4).div(uRes);
          const depthTex = session.sceneDepth.textures[0]!;
          let hi = texture(depthTex, uv()).r;
          for (let level = 0; level < 3; level += 1) {
            const stride = Math.pow(2, level);
            const px = texel.x.mul(stride);
            const py = texel.y.mul(stride);
            const nx = px.mul(-1);
            const ny = py.mul(-1);
            const d0 = texture(depthTex, uv().add(vec2(px, py))).r;
            const d1 = texture(depthTex, uv().add(vec2(nx, py))).r;
            const d2 = texture(depthTex, uv().add(vec2(px, ny))).r;
            const d3 = texture(depthTex, uv().add(vec2(nx, ny))).r;
            hi = max(hi, max(max(d0, d1), max(d2, d3)));
          }
          return vec4(hi, hi, hi, 1);
        }),
      );

      return executors;
    },
  };
}
