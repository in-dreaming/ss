/**
 * §6.5 Depth-Projected OBB Decals (`P03_Decal` · M4).
 *
 * Strictly obeys doc §5.1 & §10.1:
 *  - Ping-pong copies the 4-MRT heterogeneous GBuffer (`G0..G3`) into a
 *    matching 1x snapshot target before projecting OBB decals back into
 *    `session.gbuffer` (zero WebGPU read-write texture aliasing UB).
 *  - Modifies `G0` (BaseColor + Metallic) and `G1` (re-encoded Octahedral view
 *    normal + Roughness + ORs `FLAG_REACTIVE_DECAL` in `G1.a`), while passing
 *    `G2` (HDR Emissive + MaterialAO) and `G3` (float UV velocity) verbatim.
 *  - Writes `mat:DecalReactive` (`RGBA16F`: `.r = reactive`, `.g = coverage`)
 *    consumed by `P15_TemporalOutput` to suppress stale temporal history on
 *    decal-covered pixels.
 *  - Zero GPU cost when `materials.decals = false` (graph-pruned) or when the
 *    active scene declares 0 decals (fast early-out binding zero fallback).
 */
import {
  MeshBasicNodeMaterial,
  NoBlending,
  type RenderTarget,
} from 'three/webgpu';
import {
  Fn,
  If,
  Loop,
  abs,
  assignMaterialNodes,
  clamp,
  cos,
  dot,
  float,
  makeFullscreenMaterial,
  max,
  mix,
  mrt,
  normalize,
  select,
  sin,
  sqrt,
  step,
  texture,
  uint,
  uv,
  vec3,
  vec4,
  type TslNode,
} from '../../platform/three/tsl.js';
import { makeGBufferRenderTarget } from '../../platform/three/createPlatform.js';
import type { LocalSignal, PassExecutor, RenderPassSpec } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import {
  DECAL_CLUSTER_SIGNAL,
  DECAL_STRIDE_VEC4,
  MAX_DECALS_PER_CLUSTER,
} from '../materials/decals.js';
import {
  FLAG_REACTIVE_DECAL,
  octDecode,
  octEncode,
  unpackG1MetaTsl,
} from '../materials/octNormal.js';
import { makePassSpec, type RenderFeature } from './types.js';

/** Full-res RGBA16F decal reactive mask (`.r = reactive`, `.g = coverage`). */
export const DECAL_REACTIVE_SIGNAL: LocalSignal = 'mat:DecalReactive';
export const DECAL_LOCAL_SIGNALS: readonly LocalSignal[] = [
  DECAL_CLUSTER_SIGNAL,
  DECAL_REACTIVE_SIGNAL,
];

export const DECAL_PASS_SPECS: readonly RenderPassSpec[] = [
  makePassSpec(
    'P02c_DecalCluster',
    'P02c DecalCluster · 16×9×8 frustum OBB clustering up to 256 decals (Compute · §14.5)',
    'gbuffer',
    'M4',
    ['GBufferDepth'],
    [DECAL_CLUSTER_SIGNAL],
    'gbuffer',
    {
      usage: 'storage',
      requiresFeatures: ['depth_decals', 'clustered_decals'],
      condition: { kind: 'flag', path: 'materials.decals', equals: true },
    },
  ),
  makePassSpec(
    'P03_Decal',
    'P03 Decal · clustered ping-pong depth-projected OBB decals + reactive mask (<=256 decals)',
    'gbuffer',
    'M4',
    ['GBufferDepth', DECAL_CLUSTER_SIGNAL],
    [DECAL_REACTIVE_SIGNAL],
    'gbuffer',
    {
      requiresFeatures: ['depth_decals'],
      condition: { kind: 'flag', path: 'materials.decals', equals: true },
    },
  ),
];

function evaluateDecalStackTsl(
  session: RenderSession,
  snapG0: TslNode,
  snapG1: TslNode,
  worldPos: TslNode,
  worldN: TslNode,
  screenUV: TslNode,
  viewZ: TslNode,
): {
  readonly outBaseColor: TslNode;
  readonly outMetallic: TslNode;
  readonly outNormalView: TslNode;
  readonly outRoughness: TslNode;
  readonly outMeta: TslNode;
  readonly reactive: TslNode;
  readonly coverage: TslNode;
} {
  const decals = session.decals;

  const baseAlbedo = snapG0.rgb.toVar('decalAlbedo');
  const baseMetal = snapG0.a.toVar('decalMetal');
  const baseRough = snapG1.b.toVar('decalRough');
  const accumWorldN = worldN.toVar('decalWorldN');
  const accumCov = float(0).toVar('decalCov');
  const accumReact = float(0).toVar('decalReact');

  const clusterId = decals.clusterIndexTsl(session, screenUV, viewZ);
  const clusterCount = decals.clusterCountsRead.element(clusterId);
  const clusterBase = clusterId.mul(uint(MAX_DECALS_PER_CLUSTER));
  const worldPos4 = vec4(worldPos, 1);

  Loop({ start: 0, end: clusterCount, type: 'uint', name: 'ci' }, ({ ci }) => {
    const li = decals.clusterIndicesRead.element(clusterBase.add(ci));
    const base = li.mul(DECAL_STRIDE_VEC4);
    const d0 = decals.bufferRead.element(base);
    const d1 = decals.bufferRead.element(base.add(1));
    const d2 = decals.bufferRead.element(base.add(2));
    const d3 = decals.bufferRead.element(base.add(3));
    const d4 = decals.bufferRead.element(base.add(4));
    const d5 = decals.bufferRead.element(base.add(5));
    const d6 = decals.bufferRead.element(base.add(6));
    const d7 = decals.bufferRead.element(base.add(7));

    const lx = dot(d0, worldPos4);
    const ly = dot(d1, worldPos4);
    const lz = dot(d2, worldPos4);
    const inside = step(abs(lx), float(0.5))
      .mul(step(abs(ly), float(0.5)))
      .mul(step(abs(lz), float(0.5)));

    const projAxis = d5.xyz;
    const minDot = d5.w;
    const cosA = dot(worldN, projAxis);
    const angleFade = clamp(cosA.sub(minDot).div(max(float(1).sub(minDot), float(0.05))), float(0), float(1));
    const edgeX = clamp(float(0.5).sub(abs(lx)).div(0.08), float(0), float(1));
    const edgeZ = clamp(float(0.5).sub(abs(lz)).div(0.08), float(0), float(1));

    // Pattern modulation: 0 = solid badge, 1 = concentric ring emblem, 2 = caution stripes
    const pattern = d4.w;
    const rDist = sqrt(lx.mul(lx).add(lz.mul(lz)));
    const ringOuter = step(rDist, float(0.46)).mul(step(float(0.30), rDist));
    const ringInner = step(rDist, float(0.18));
    const ringMask = max(ringOuter, ringInner);
    const stripeWave = step(float(0), sin(lx.add(lz).mul(26)));
    const isRing = step(float(0.5), pattern).mul(step(pattern, float(1.5)));
    const isStripe = step(float(1.5), pattern);
    const patMask = mix(mix(float(1), ringMask, isRing), stripeWave, isStripe);

    const alpha = inside.mul(d3.a).mul(angleFade).mul(edgeX).mul(edgeZ).mul(patMask);

    If(alpha.greaterThan(0.005), () => {
      // Blend albedo, roughness, metallic
      baseAlbedo.assign(mix(baseAlbedo, d3.rgb, alpha));
      baseRough.assign(mix(baseRough, d4.x, alpha.mul(d6.w)));
      baseMetal.assign(mix(baseMetal, d4.y, alpha.mul(d6.w)));

      // Clean pattern-matched physical bevel normal perturbation in decal tangent frame:
      //  - pattern 1 (ring): crisp radial emboss slope at ring borders (no diagonal stripes)
      //  - pattern 2 (stripes): slope across diagonal caution stripe edges
      //  - pattern 0 (solid): subtle outer edge bevel
      const safeR = max(rDist, float(0.001));
      const radX = lx.div(safeR);
      const radZ = lz.div(safeR);
      const ringBevel = sin(rDist.mul(Math.PI * 12)).mul(0.28);
      const stripeBevel = cos(lx.add(lz).mul(26)).mul(0.22);
      const edgeBevelX = lx.mul(0.25);
      const edgeBevelZ = lz.mul(0.25);
      const bU = mix(mix(edgeBevelX, radX.mul(ringBevel), isRing), stripeBevel, isStripe).mul(d4.z);
      const bV = mix(mix(edgeBevelZ, radZ.mul(ringBevel), isRing), stripeBevel, isStripe).mul(d4.z);
      const perturbed = normalize(
        accumWorldN.add(d6.xyz.mul(bU)).add(d7.xyz.mul(bV)),
      );
      accumWorldN.assign(normalize(mix(accumWorldN, perturbed, alpha)));
      accumCov.assign(max(accumCov, alpha));
      accumReact.assign(max(accumReact, alpha.mul(d7.w)));
    });
  });

  // Transform world normal back into view space via TRUE transpose of camWorldRows!
  const outNormalView = session.envState.worldToViewDir(accumWorldN);

  // OR FLAG_REACTIVE_DECAL into packed G1.a while preserving §14.5 Bank 1 negative sign bit (materialId 32..63)!
  const meta = unpackG1MetaTsl(snapG1.a);
  const addReactiveBit = step(float(0.02), accumReact)
    .mul(float(1).sub(meta.isReactiveDecal))
    .mul(FLAG_REACTIVE_DECAL);
  const nextLowBits = meta.packed.add(addReactiveBit);
  const isHighBank = step(snapG1.a, float(-0.5));
  const outMeta = select(isHighBank.greaterThan(0.5), nextLowBits.add(1).negate(), nextLowBits);

  return {
    outBaseColor: baseAlbedo,
    outMetallic: baseMetal,
    outNormalView,
    outRoughness: baseRough,
    outMeta,
    reactive: clamp(accumReact, float(0), float(1)),
    coverage: clamp(accumCov, float(0), float(1)),
  };
}

export function createDecalFeature(session: RenderSession): RenderFeature {
  session.ensureLocalSignalTarget(DECAL_REACTIVE_SIGNAL, 'render', { hdr: true });

  const snapshot: RenderTarget = makeGBufferRenderTarget(
    session.platform.width,
    session.platform.height,
    false,
  );
  session.onResize((w, h) => snapshot.setSize(w, h));
  session.onDispose(() => snapshot.dispose());

  return {
    id: 'depth_decals',
    passes: DECAL_PASS_SPECS,
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();
      const env = session.envState;

      // 1) Blit G0..G3 from session.gbuffer -> ping-pong snapshot
      const copyMat = new MeshBasicNodeMaterial();
      copyMat.depthTest = false;
      copyMat.depthWrite = false;
      copyMat.blending = NoBlending;
      assignMaterialNodes(copyMat, {
        mrtNode: mrt({
          output: texture(session.gbuffer.textures[0]!, uv()),
          g1: texture(session.gbuffer.textures[1]!, uv()),
          g2: texture(session.gbuffer.textures[2]!, uv()),
          g3: texture(session.gbuffer.textures[3]!, uv()),
        }),
      });

      // 2) Project OBB decals reading snapshot + sceneDepth -> write back to session.gbuffer
      const applyMat = new MeshBasicNodeMaterial();
      applyMat.depthTest = false;
      applyMat.depthWrite = false;
      applyMat.blending = NoBlending;
      const buildApply = (mode: 'g0' | 'g1' | 'g2' | 'g3'): TslNode => {
        if (mode === 'g2') return texture(snapshot.textures[2]!, uv());
        if (mode === 'g3') return texture(snapshot.textures[3]!, uv());
        return Fn(() => {
          const snap0 = texture(snapshot.textures[0]!, uv());
          const snap1 = texture(snapshot.textures[1]!, uv());
          const vp = session.viewPosition();
          const worldPos = env.viewToWorldPos(vp.position.xyz);
          const worldN = env.viewToWorldDir(octDecode(snap1.rg));
          const res = evaluateDecalStackTsl(session, snap0, snap1, worldPos, worldN, uv(), vp.z);
          // Only modify pixels actually covered by a decal; non-decal pixels pass
          // through `snap0`/`snap1` verbatim with zero normal re-encoding drift!
          const hasDecal = step(float(0.001), res.coverage).mul(vp.geom);
          if (mode === 'g0') {
            return mix(snap0, vec4(res.outBaseColor, res.outMetallic), hasDecal);
          }
          return mix(snap1, vec4(octEncode(res.outNormalView), res.outRoughness, res.outMeta), hasDecal);
        })();
      };
      assignMaterialNodes(applyMat, {
        mrtNode: mrt({
          output: buildApply('g0'),
          g1: buildApply('g1'),
          g2: buildApply('g2'),
          g3: buildApply('g3'),
        }),
      });

      // 3) Lightweight reactive mask pass (coverage + reactive only, no normal/albedo work)
      const reactiveMat = makeFullscreenMaterial(() => Fn(() => {
        const snap1 = texture(snapshot.textures[1]!, uv());
        const vp = session.viewPosition();
        const worldPos = env.viewToWorldPos(vp.position.xyz);
        const worldN = env.viewToWorldDir(octDecode(snap1.rg));
        const worldPos4 = vec4(worldPos, 1);
        const decals = session.decals;
        const clusterId = decals.clusterIndexTsl(session, uv(), vp.z);
        const clusterCount = decals.clusterCountsRead.element(clusterId);
        const clusterBase = clusterId.mul(uint(MAX_DECALS_PER_CLUSTER));
        const maxCov = float(0).toVar('reactMaxCov');
        const maxReact = float(0).toVar('reactMaxVal');
        Loop({ start: 0, end: clusterCount, type: 'uint', name: 'ci' }, ({ ci }) => {
          const li = decals.clusterIndicesRead.element(clusterBase.add(ci));
          const base = li.mul(DECAL_STRIDE_VEC4);
          const d0 = decals.bufferRead.element(base);
          const d1 = decals.bufferRead.element(base.add(1));
          const d2 = decals.bufferRead.element(base.add(2));
          const d3 = decals.bufferRead.element(base.add(3));
          const d4 = decals.bufferRead.element(base.add(4));
          const d5 = decals.bufferRead.element(base.add(5));
          const d7 = decals.bufferRead.element(base.add(7));
          const lx = dot(d0, worldPos4);
          const ly = dot(d1, worldPos4);
          const lz = dot(d2, worldPos4);
          const inside = step(abs(lx), float(0.5))
            .mul(step(abs(ly), float(0.5)))
            .mul(step(abs(lz), float(0.5)));
          const cosA = dot(worldN, d5.xyz);
          const angleFade = clamp(cosA.sub(d5.w).div(max(float(1).sub(d5.w), float(0.05))), float(0), float(1));
          const edgeX = clamp(float(0.5).sub(abs(lx)).div(0.08), float(0), float(1));
          const edgeZ = clamp(float(0.5).sub(abs(lz)).div(0.08), float(0), float(1));
          const pattern = d4.w;
          const rDist = sqrt(lx.mul(lx).add(lz.mul(lz)));
          const ringMask = max(
            step(rDist, float(0.46)).mul(step(float(0.30), rDist)),
            step(rDist, float(0.18)),
          );
          const stripeWave = step(float(0), sin(lx.add(lz).mul(26)));
          const isRing = step(float(0.5), pattern).mul(step(pattern, float(1.5)));
          const isStripe = step(float(1.5), pattern);
          const patMask = mix(mix(float(1), ringMask, isRing), stripeWave, isStripe);
          const alpha = inside.mul(d3.a).mul(angleFade).mul(edgeX).mul(edgeZ).mul(patMask);
          maxCov.assign(max(maxCov, alpha));
          maxReact.assign(max(maxReact, alpha.mul(d7.w)));
        });
        const geom = vp.geom;
        return vec4(clamp(maxReact, 0, 1).mul(geom), clamp(maxCov, 0, 1).mul(geom), float(0), float(1));
      })());

      session.onDispose(() => {
        copyMat.dispose();
        applyMat.dispose();
        reactiveMat.dispose();
      });

      executors.set('P02c_DecalCluster', () => {
        if (session.decals.count === 0) return;
        session.decals.dispatchClusters(session);
      });

      executors.set('P03_Decal', () => {
        if (session.decals.count === 0) {
          session.bindZeroFallback(DECAL_REACTIVE_SIGNAL);
          return;
        }
        session.clearSignalOverride(DECAL_REACTIVE_SIGNAL);
        const renderer = session.platform.renderer;
        const quad = session.platform.quad;
        const prevAutoClear = renderer.autoClear;
        renderer.autoClear = false;
        try {
          // Step A: copy G0..G3 to ping-pong snapshot
          quad.material = copyMat;
          renderer.setRenderTarget(snapshot);
          quad.render(renderer);

          // Step B: project OBB decals into session.gbuffer (preserving hardware depth)
          quad.material = applyMat;
          renderer.setRenderTarget(session.gbuffer);
          quad.render(renderer);

          // Step C: emit reactive mask signal
          quad.material = reactiveMat;
          renderer.setRenderTarget(session.pool.current(DECAL_REACTIVE_SIGNAL));
          quad.render(renderer);
          session.pool.swap(DECAL_REACTIVE_SIGNAL);
        } finally {
          renderer.setRenderTarget(null);
          renderer.autoClear = prevAutoClear;
        }
      });

      return executors;
    },
  };
}
