import {
  abs,
  clamp,
  dot,
  exp,
  float,
  makeFullscreenMaterial,
  max,
  mix,
  pow,
  select,
  step,
  uniform,
  uv,
  vec2,
  vec4,
  type TslUniform,
} from '../../platform/three/tsl.js';
import type { FrameContext, PassExecutor, RenderPassSpec } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import {
  SHARED_VISIBILITY_SIGNAL,
  viewPositionFromLinearZ,
} from '../transport/sharedVisibility.js';
import { XEGTAO_AO_SIGNAL } from './xegtaoFeature.js';
import { makePassSpec, type RenderFeature } from './types.js';
import { octEncode } from '../materials/octNormal.js';

export const HIERARCHY_PASS_SPECS: readonly RenderPassSpec[] = [
  makePassSpec(
    'P04a_AODepth',
    'P04a AOFilteredDepth · half-res tangent-plane bilateral resolve from shared visibility / XeGTAO',
    'hierarchy',
    'M2',
    ['GBufferDepth'],
    ['AOFilteredDepth'],
    'hierarchy',
    {
      extent: 'half',
      optionalReads: [SHARED_VISIBILITY_SIGNAL, XEGTAO_AO_SIGNAL],
    },
  ),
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
      condition: {
        kind: 'anyOf',
        conditions: [
          { kind: 'flag', path: 'reflection.enabled', equals: true },
          { kind: 'flag', path: 'transport.backend', equals: 'ss_restir' },
          {
            kind: 'allOf',
            conditions: [
              { kind: 'flag', path: 'culling.enabled', equals: true },
              { kind: 'flag', path: 'culling.occlusionCulling', equals: true },
            ],
          },
        ],
      },
    },
  ),
];

/**
 * §2.1/§2.4: P04a no longer performs a 16-tap horizon search. It RESOLVES
 * the AO/filtered-depth signal from the ONE shared `u32` bitmask trace, or
 * from the independent XeGTAO baseline when `lighting.aoBackend='xegtao'`.
 * Both consumers read the same geometry analysis; no duplicate screen tracing.
 */
export function createHierarchyFeature(
  session: RenderSession,
  initialAoBackend: string,
): RenderFeature & { readonly aoOn: TslUniform<number> } {
  const aoOn = uniform(initialAoBackend === 'none' ? 0 : 1);
  const xegtaoOn = uniform(initialAoBackend === 'xegtao' ? 1 : 0);
  session.registerUniforms({ aoOn, xegtaoOn });

  return {
    id: 'depth_hierarchy',
    passes: HIERARCHY_PASS_SPECS,
    aoOn,
    update(ctx: FrameContext<RenderSession>): void {
      aoOn.value = ctx.config.lighting.aoBackend === 'none' ? 0 : 1;
      xegtaoOn.value = ctx.config.lighting.aoBackend === 'xegtao' ? 1 : 0;
    },
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();
      const geometryMask = session.geometryMask();
      const field = session.sharedVisibility;

      // §8.3: Tangent-plane-aware 3×3 bilateral resolve at 1/2-res (`AOFilteredDepth`
      // upgraded from 1/4-res to 1/2-res to align 1:1 with `SharedVisibilityField`
      // and `gi:XegtaoAO`). Uses `|dot(P_tap - P_center, N_center)|` so slanted
      // walls keep smooth AO while sharp silhouette discontinuities stop bleed.
      const sharedMaterial = makeFullscreenMaterial(() => {
        const f = session.frameUniforms;
        const centerVp = session.viewPosition();
        const centerDepth = centerVp.normDepth;
        const field2Center = field.readField2(uv());
        const guideValid = step(0.5, field2Center.a);
        // Align bilateral center strictly with P04f's exact 2×2 nearest-depth guide
        // representative so silhouette pixels never disagree with `(0, 0)` and drop
        // back to raw unfiltered 1-spp IGN AO noise.
        const centerZ = max(select(guideValid.greaterThan(0.5), field2Center.g, centerVp.z), float(0.05));
        const centerPos = select(
          guideValid.greaterThan(0.5),
          viewPositionFromLinearZ(uv().sub(f.jitter), centerZ, f.camTanHalfFov, f.camAspect),
          centerVp.position.xyz,
        );
        const centerN = select(
          guideValid.greaterThan(0.5),
          field.readGuideNormal(uv()),
          session.decodeGBufferNormal(),
        );
        const halfTexel = vec2(2, 2).div(f.resolution);
        const planeSigma = max(centerZ.mul(0.04), float(0.02));
        // 13-tap tangent-plane cross-bilateral kernel (3×3 core + 4 stride-2 cardinal taps)
        // cleanly integrates half-res IGN AO noise while strictly blocking silhouette bleed.
        const aoTaps = [
          [0, 0, 4.0],
          [1, 0, 2.5], [-1, 0, 2.5], [0, 1, 2.5], [0, -1, 2.5],
          [1, 1, 1.5], [-1, -1, 1.5], [1, -1, 1.5], [-1, 1, 1.5],
          [2, 0, 1.0], [-2, 0, 1.0], [0, 2, 1.0], [0, -2, 1.0],
        ] as const;
        let aoAccum = float(0);
        let aoW = float(0);
        let xegAccum = float(0);
        let xegW = float(0);
        for (const [ox, oy, kw] of aoTaps) {
          const p = clamp(uv().add(vec2(ox, oy).mul(halfTexel)), vec2(0.001), vec2(0.999));
          const f0 = field.readField0(p);
          const f1 = field.readField1(p);
          const f2 = field.readField2(p);
          // §8.3: Sample the co-located normal & nearest depth of the 2×2 guide
          // representative, undoing projection jitter consistently with `centerPos`.
          const tapN = field.readGuideNormal(p);
          const tapPos = viewPositionFromLinearZ(p.sub(f.jitter), max(f2.g, float(0.02)), f.camTanHalfFov, f.camAspect);
          const planeDist = abs(dot(tapPos.sub(centerPos), centerN));
          const relPlane = planeDist.div(planeSigma);
          const planeSim = exp(relPlane.mul(relPlane).negate());
          const normalSim = pow(max(dot(centerN, tapN), float(0)), 8);
          const valid = clamp(f1.a, 0, 1);
          const w = valid.mul(planeSim).mul(normalSim).mul(kw);
          aoAccum = aoAccum.add(clamp(f0.r, 0, 1).mul(w));
          aoW = aoW.add(w);

          // Same tangent-plane bilateral filter for `gi:XegtaoAO` using the shared
          // 2×2 nearest-depth guide & co-located normal (avoiding silhouette halos).
          const xw = step(0.5, f2.a).mul(planeSim).mul(normalSim).mul(kw);
          const xegSample = clamp(session.sampleSignal(XEGTAO_AO_SIGNAL, p).r, 0, 1);
          xegAccum = xegAccum.add(xegSample.mul(xw));
          xegW = xegW.add(xw);
        }
        const centerSharedAo = clamp(field.readField0(uv()).r, 0, 1);
        const sharedAo = select(
          aoW.greaterThan(0.001),
          aoAccum.div(max(aoW, float(0.0001))),
          mix(float(1), centerSharedAo, geometryMask),
        );
        const centerXegAo = clamp(session.sampleSignal(XEGTAO_AO_SIGNAL).r, 0, 1);
        const xegtaoFiltered = select(
          xegW.greaterThan(0.001),
          xegAccum.div(max(xegW, float(0.0001))),
          centerXegAo,
        );
        const xegtaoAo = mix(float(1), xegtaoFiltered, geometryMask);
        const resolvedAo = mix(sharedAo, xegtaoAo, xegtaoOn);
        const ao = mix(float(1), resolvedAo, aoOn);
        // §8.3: Pack the EXACT 2×2 nearest valid geometry representative depth
        // (`f2.g / depthScale`, NEVER blended with background depth across edges)
        // in `.r` AND its co-located octahedral normal in `.gb` (with AO in `.a`)
        // so full-res JBU in P05a/P05b/P06/P10/P07b/P07e fetches (z, normal, ao)
        // in ONE texture read with ZERO extra storage-buffer bindings!
        const guideNormDepth = clamp(field2Center.g.div(max(f.depthScale, float(1))), 0, 1);
        const filtered = select(guideValid.greaterThan(0.5), guideNormDepth, centerDepth.mul(geometryMask));
        const guideOct = select(
          guideValid.greaterThan(0.5),
          octEncode(field.readGuideNormal(uv())),
          octEncode(centerN),
        );
        return vec4(filtered, guideOct.x, guideOct.y, clamp(ao, 0, 1));
      });
      const depthOnlyMaterial = makeFullscreenMaterial(() => {
        const filtered = session.viewPosition().normDepth.mul(geometryMask);
        const centerOct = octEncode(session.decodeGBufferNormal());
        return vec4(filtered, centerOct.x, centerOct.y, float(1));
      });

      session.onDispose(() => {
        sharedMaterial.dispose();
        depthOnlyMaterial.dispose();
      });

      executors.set('P04a_AODepth', (ctx) => {
        session.clearSignalOverride('AOFilteredDepth');
        const target = session.pool.current('AOFilteredDepth');
        session.platform.quad.material = ctx.config.lighting.aoBackend === 'none'
          ? depthOnlyMaterial
          : sharedMaterial;
        session.platform.renderer.setRenderTarget(target);
        session.platform.quad.render(session.platform.renderer);
        session.platform.renderer.setRenderTarget(null);
        session.pool.swap('AOFilteredDepth');
      });

      // §5.1 / §7.2 / §10.2: true 6-level (`1/2 .. 1/64`) Min/Max conservative depth pyramid,
      // skipping L0 if P04g_XeGtaoPrefilter already populated shared 2-MRT depth L0 this frame.
      executors.set('P04b_HiZ', (ctx) => {
        session.clearSignalOverride('ConservativeHiZ');
        const target = session.pool.current('ConservativeHiZ');
        session.hizPyramid.build(
          session.platform.renderer,
          session.platform.quad,
          target,
          session.hizL0BuiltFrame === ctx.frameIndex,
        );
        session.pool.swap('ConservativeHiZ');
        session.gpuCulling.markHiZValid();
      });

      return executors;
    },
  };
}
