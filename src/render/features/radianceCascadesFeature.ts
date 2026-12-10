/**
 * §2.5 — Replaceable Radiance Cascades `TransportFeature` plugin.
 *
 * Three cascades (stride 8/16/32 px, 16/64/256 angular bins) trace ordered
 * 3D view-space distance intervals on screen-space probes. Each interval texel
 * stores `(RGB radiance, transmittance)` in `RGBA16F`. `P07i_RC_Merge` performs
 * `2x2` bilinear cross-probe interpolation guarded by BOTH depth and normal
 * ownership (`ownershipWeight` in `radianceCascades.ts`), falling back to
 * `T = 1` (transparent pass-through, never `T = 0` blackout) when a silhouette
 * rejects a coarse probe, and composes intervals with ordered transport:
 *   L = near.L + near.T * far.L,   T = near.T * far.T.
 */
import { Vector2 } from 'three/webgpu';
import {
  abs,
  clamp,
  cos,
  dot,
  float,
  floor,
  length,
  makeFullscreenMaterial,
  max,
  min,
  mix,
  normalize,
  sin,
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
import { viewPositionFromSample } from '../transport/sharedVisibility.js';
import {
  RC_CASCADES,
  advanceProbeAnchorPhaseCpu,
  cascadeAtlasLayout,
  type CascadeAtlasLayout,
  type CascadeLevel,
} from '../transport/radianceCascades.js';
import { makePassSpec, type RenderFeature } from './types.js';

export const RC_CASCADE_SIGNALS: readonly LocalSignal[] = [
  'rc:Cascade0',
  'rc:Cascade1',
  'rc:Cascade2',
];
export const RC_MERGED_SIGNAL: LocalSignal = 'rc:Merged';
export const RC_LOCAL_SIGNALS: readonly LocalSignal[] = [
  ...RC_CASCADE_SIGNALS,
  RC_MERGED_SIGNAL,
];

const RC_CONDITION: RenderPassSpec['condition'] = {
  kind: 'flag',
  path: 'transport.backend',
  equals: 'radiance_cascades',
};

/**
 * §11.4: Cascade 0 runs for full Radiance Cascades AND (when `transport.rcGuiding`
 * is enabled) as a lightweight 16-bin angular importance prior for `ss_restir`.
 * Pruned at ZERO GPU cost otherwise.
 */
const RC_CASCADE0_CONDITION: RenderPassSpec['condition'] = {
  kind: 'anyOf',
  conditions: [
    RC_CONDITION,
    {
      kind: 'allOf',
      conditions: [
        { kind: 'flag', path: 'transport.backend', equals: 'ss_restir' },
        { kind: 'flag', path: 'transport.rcGuiding', equals: true },
      ],
    },
  ],
};

const RC_CASCADE_PASS_IDS = ['P07f_RC_Cascade0', 'P07g_RC_Cascade1', 'P07h_RC_Cascade2'] as const;

export const RADIANCE_CASCADES_PASS_SPECS: readonly RenderPassSpec[] = [
  ...RC_CASCADES.map((level, i) => makePassSpec(
    RC_CASCADE_PASS_IDS[i]!,
    `${RC_CASCADE_PASS_IDS[i]} RadianceCascades C${i} · stride ${level.stride}px / ${level.directions} dirs / [${level.near}, ${level.far}] m`,
    'transport',
    'M5',
    ['SourceRadiance', 'GBufferDepth'],
    [RC_CASCADE_SIGNALS[i]!],
    'radiance_cascades',
    { extent: 'render', condition: i === 0 ? RC_CASCADE0_CONDITION : RC_CONDITION },
  )),
  makePassSpec(
    'P07i_RC_Merge',
    'P07i RadianceCascades Merge · §11.4 Bilinear Fix + depth/normal probe ownership + ordered L/T merge',
    'transport',
    'M5',
    [...RC_CASCADE_SIGNALS, 'SourceRadiance', 'GBufferDepth'],
    [RC_MERGED_SIGNAL],
    'radiance_cascades',
    { extent: 'render', condition: RC_CONDITION },
  ),
];

/** 8 equi-spaced angular cones per cascade for hemisphere gather in merge. */
const MERGE_DIRECTIONS = 8;

interface CascadeLayoutUniforms {
  readonly atlasSize: TslUniform<Vector2>;
  readonly probeGrid: TslUniform<Vector2>;
  /** §11.4: camera-motion sub-probe anchor phase in `[-0.5, 0.5)` cell units. */
  readonly anchorPhase: TslUniform<Vector2>;
  layout: CascadeAtlasLayout;
}

export function createRadianceCascadesFeature(session: RenderSession): RenderFeature {
  const f = session.frameUniforms;
  const [width, height] = session.resolutionTiers.renderSize;

  const layoutStates: CascadeLayoutUniforms[] = RC_CASCADES.map((level) => {
    const layout = cascadeAtlasLayout(width, height, level);
    return {
      atlasSize: uniform(new Vector2(layout.atlasWidth, layout.atlasHeight)),
      probeGrid: uniform(new Vector2(layout.probeWidth, layout.probeHeight)),
      anchorPhase: uniform(new Vector2(0, 0)),
      layout,
    };
  });

  for (let i = 0; i < RC_CASCADES.length; i += 1) {
    const layout = layoutStates[i]!.layout;
    if (!session.pool.has(RC_CASCADE_SIGNALS[i]!)) {
      session.pool.registerSingle(
        RC_CASCADE_SIGNALS[i]!,
        makeRenderTarget(layout.atlasWidth, layout.atlasHeight, { hdr: true }),
      );
    }
  }
  session.ensureLocalSignalTarget(RC_MERGED_SIGNAL, 'render', { hdr: true });

  const depthTex = session.sceneDepth.textures[0]!;
  const rotation = uniform(0);
  const bilinearFixOn = uniform(1);
  session.registerUniforms({
    rcRotation: rotation,
    rcBilinearFixOn: bilinearFixOn,
  });

  session.onResetHistory(() => {
    for (const st of layoutStates) st.anchorPhase.value.set(0, 0);
  });

  session.onResize((w, h) => {
    for (let i = 0; i < RC_CASCADES.length; i += 1) {
      const next = cascadeAtlasLayout(w, h, RC_CASCADES[i]!);
      const state = layoutStates[i]!;
      state.layout = next;
      state.atlasSize.value.set(next.atlasWidth, next.atlasHeight);
      state.probeGrid.value.set(next.probeWidth, next.probeHeight);
      state.anchorPhase.value.set(0, 0);
      session.pool.current(RC_CASCADE_SIGNALS[i]!).setSize(next.atlasWidth, next.atlasHeight);
    }
  });

  const cascadeMaterials = RC_CASCADES.map((level, i) =>
    buildCascadeMaterial(level, layoutStates[i]!));

  const mergeMaterial = buildMergeMaterial(layoutStates);

  session.onDispose(() => {
    for (const mat of cascadeMaterials) mat.dispose();
    mergeMaterial.dispose();
  });

  const anchorPhaseXDiag = uniform(0);
  const anchorPhaseYDiag = uniform(0);
  session.registerUniforms({
    rcC0AnchorPhaseX: anchorPhaseXDiag,
    rcC0AnchorPhaseY: anchorPhaseYDiag,
  });

  return {
    id: 'radiance_cascades_backend',
    passes: RADIANCE_CASCADES_PASS_SPECS,
    update(ctx: FrameContext<RenderSession>): void {
      // Frame-invariant angular basis so single-frame A/A' captures are deterministic.
      rotation.value = 0;
      const fixEnabled = ctx.config.transport.rcBilinearFix;
      bilinearFixOn.value = fixEnabled ? 1 : 0;
      const resetPhase = !fixEnabled || session.deterministicCapture || ctx.history.resetReason !== null;
      const camMotion = f.cameraMotionUV.value;
      for (const st of layoutStates) {
        const [nx, ny] = advanceProbeAnchorPhaseCpu(
          [st.anchorPhase.value.x, st.anchorPhase.value.y],
          [camMotion.x, camMotion.y],
          st.layout.probeWidth,
          st.layout.probeHeight,
          resetPhase,
        );
        st.anchorPhase.value.set(nx, ny);
      }
      anchorPhaseXDiag.value = layoutStates[0]!.anchorPhase.value.x;
      anchorPhaseYDiag.value = layoutStates[0]!.anchorPhase.value.y;
    },
    createExecutors(): ReadonlyMap<string, PassExecutor<RenderSession>> {
      const executors = new Map<string, PassExecutor<RenderSession>>();
      for (let i = 0; i < RC_CASCADES.length; i += 1) {
        const id = RC_CASCADE_PASS_IDS_AT(i);
        const signal = RC_CASCADE_SIGNALS[i]!;
        const material = cascadeMaterials[i]!;
        executors.set(id, () => {
          session.clearSignalOverride(signal);
          session.platform.quad.material = material;
          session.platform.renderer.setRenderTarget(session.pool.current(signal));
          session.platform.quad.render(session.platform.renderer);
          session.platform.renderer.setRenderTarget(null);
          session.pool.swap(signal);
        });
      }
      executors.set('P07i_RC_Merge', () => {
        session.clearSignalOverride(RC_MERGED_SIGNAL);
        session.platform.quad.material = mergeMaterial;
        session.platform.renderer.setRenderTarget(session.pool.current(RC_MERGED_SIGNAL));
        session.platform.quad.render(session.platform.renderer);
        session.platform.renderer.setRenderTarget(null);
        session.pool.swap(RC_MERGED_SIGNAL);
      });
      return executors;
    },
  };

  function RC_CASCADE_PASS_IDS_AT(index: number): string {
    return RADIANCE_CASCADES_PASS_SPECS[index]!.id;
  }

  function probeUvPerMetre(probeZ: TslNode): TslNode {
    return vec2(
      float(1).div(max(f.camTanHalfFov.mul(f.camAspect).mul(probeZ).mul(2), float(0.0001))),
      float(1).div(max(f.camTanHalfFov.mul(probeZ).mul(2), float(0.0001))),
    );
  }

  /**
   * §11.4 Shared 4-tap trimmed-mean stabilized probe depth helper used identically
   * in BOTH `P07f-h` (probe ray origins) and `P07i_RC_Merge` (corner ownership weights)
   * so sub-probe camera translation never creates trace-vs-merge depth disagreement.
   */
  function sampleStableProbeDepthTsl(probeUV: TslNode, probeGrid: TslNode): TslNode {
    const sdCenter = textureLevel(depthTex, probeUV, 0);
    const subOff = vec2(0.25, 0.25).div(max(probeGrid, vec2(1, 1)));
    const sd0 = textureLevel(depthTex, clamp(probeUV.add(vec2(subOff.x.negate(), subOff.y.negate())), vec2(0.002), vec2(0.998)), 0);
    const sd1 = textureLevel(depthTex, clamp(probeUV.add(vec2(subOff.x, subOff.y.negate())), vec2(0.002), vec2(0.998)), 0);
    const sd2 = textureLevel(depthTex, clamp(probeUV.add(vec2(subOff.x.negate(), subOff.y)), vec2(0.002), vec2(0.998)), 0);
    const sd3 = textureLevel(depthTex, clamp(probeUV.add(vec2(subOff.x, subOff.y)), vec2(0.002), vec2(0.998)), 0);
    const zMin4 = min(min(sd0.g, sd1.g), min(sd2.g, sd3.g));
    const zMax4 = max(max(sd0.g, sd1.g), max(sd2.g, sd3.g));
    const zMed4 = sd0.g.add(sd1.g).add(sd2.g).add(sd3.g).sub(zMin4).sub(zMax4).mul(0.5);
    const all4Geom = step(0.5, min(min(sd0.a, sd1.a), min(sd2.a, sd3.a)));
    const stableZ = mix(sdCenter.g, zMed4, all4Geom.mul(bilinearFixOn));
    return vec4(sdCenter.r, stableZ, sdCenter.b, sdCenter.a);
  }

  function buildCascadeMaterial(level: CascadeLevel, state: CascadeLayoutUniforms) {
    const tileCols = float(state.layout.tileCols);
    const tileRows = float(state.layout.tileRows);
    const texel = floor(uv().mul(state.atlasSize));
    const probeX = floor(texel.x.div(tileCols));
    const probeY = floor(texel.y.div(tileRows));
    const tx = min(texel.x.sub(probeX.mul(tileCols)), tileCols.sub(1));
    const ty = min(texel.y.sub(probeY.mul(tileRows)), tileRows.sub(1));
    const bin = ty.mul(tileCols).add(tx);
    const valid = step(bin, float(level.directions - 1))
      .mul(step(probeX, state.probeGrid.x.sub(0.5)))
      .mul(step(probeY, state.probeGrid.y.sub(0.5)));

    const probeUV = clamp(
      vec2(probeX.add(0.5), probeY.add(0.5)).add(state.anchorPhase).div(state.probeGrid),
      vec2(0.002),
      vec2(0.998),
    );
    const sd = sampleStableProbeDepthTsl(probeUV, state.probeGrid);
    const probeZ = max(sd.g, float(0.05));
    const geom = step(0.5, sd.a);
    const probePos = viewPositionFromSample(probeUV, sd, f.camTanHalfFov, f.camAspect);
    const probeN = session.decodeGBufferNormalLevel(probeUV, 0);

    const angle = bin.add(0.5).mul((2 * Math.PI) / level.directions).add(rotation);
    const dir2 = vec2(cos(angle), sin(angle));
    const uvPerM = probeUvPerMetre(probeZ);
    const stepMetres = (level.far - level.near) / level.steps;

    let L = vec3(0, 0, 0);
    let T = float(1);
    for (let s = 1; s <= level.steps; s += 1) {
      const d = level.near + stepMetres * s;
      const deltaUV = dir2.mul(d).mul(uvPerM);
      // Ray-box clip against [0.002, 0.998]^2 so long intervals (e.g. C2 6..24m
      // inside a 4m room) preserve exact ray direction `dir2` up to the farthest
      // visible boundary instead of bending along clamped axes or dropping to 0.
      const safeDx = max(abs(deltaUV.x), float(0.00001));
      const safeDy = max(abs(deltaUV.y), float(0.00001));
      const txMax = max(
         float(0.998).sub(probeUV.x).mul(step(0, deltaUV.x))
          .add(probeUV.x.sub(0.002).mul(float(1).sub(step(0, deltaUV.x)))),
        float(0),
      ).div(safeDx);
      const tyMax = max(
        float(0.998).sub(probeUV.y).mul(step(0, deltaUV.y))
          .add(probeUV.y.sub(0.002).mul(float(1).sub(step(0, deltaUV.y)))),
        float(0),
      ).div(safeDy);
      const tRay = clamp(min(float(1), min(txMax, tyMax)), 0, 1);
      const tapUV = clamp(probeUV.add(deltaUV.mul(tRay)), vec2(0.002), vec2(0.998));
      const reachWeight = float(0.35).add(tRay.mul(0.65));

      // Rebindable cone-filtered lookup (`ResourcePool`-safe + coarse mip prefilter
      // proportional to interval distance so C1/C2 never project sharp rectangular ghosts).
      const baseSrc = session.sampleSignalLevel('SourceRadiance', tapUV, 0).rgb;
      const conePx = max(length(tapUV.sub(probeUV).mul(f.resolution)).mul(1.4), float(2 + level.index * 6));
      const src = session.sourcePyramid.sampleCone(baseSrc, tapUV, conePx);
      const hit = textureLevel(depthTex, tapUV, 0);
      const hitGeom = step(0.5, hit.a).mul(reachWeight);
      const hitPos = viewPositionFromSample(tapUV, hit, f.camTanHalfFov, f.camAspect);
      const hitN = session.decodeGBufferNormalLevel(tapUV, 0);
      const diff = hitPos.sub(probePos);
      const dist = max(length(diff), float(0.02));
      const omega = diff.div(dist);
      // 3D two-cosine radiosity check: coplanar flat taps (`cosElev <= 0.04`)
      // and same-facing/back-facing surfaces (`cosEmit <= 0.04`) transfer ZERO
      // radiance, preventing emitters from stamping shifted copies onto their own wall.
      const cosElev = dot(omega, probeN);
      const cosEmit = dot(omega.negate(), hitN);
      const elev = clamp(cosElev.sub(0.04).div(0.96), 0, 1);
      const emit = clamp(cosEmit.sub(0.04).div(0.96), 0, 1);
      const inInterval = clamp(
        float(1).sub(dist.div(max(float(level.far * 1.5), float(0.1)))),
        0.15,
        1,
      );
      const hitWeight = hitGeom.mul(elev).mul(inInterval);
      const gatherW = hitGeom.mul(elev).mul(emit).mul(inInterval).mul(1.65);
      L = L.add(src.mul(T).mul(gatherW).mul(1.25 / level.steps));
      T = T.mul(float(1).sub(hitWeight.mul(0.50)));
    }
    const confidence = valid.mul(geom);
    return makeFullscreenMaterial(() => vec4(
      L.mul(confidence),
      mix(float(1), T, confidence),
    ));
  }

  function buildMergeMaterial(states: readonly CascadeLayoutUniforms[]) {
    const sd = textureLevel(depthTex, uv(), 0);
    const surfaceZ = max(sd.g, float(0.05));
    const surfaceGeom = step(0.5, sd.a);
    const surfaceN = session.decodeGBufferNormalLevel(uv(), 0);

    let L = vec3(0, 0, 0);
    let T = float(1);
    let confidence = float(1);

    for (let i = 0; i < states.length; i += 1) {
      const state = states[i]!;
      const signal = RC_CASCADE_SIGNALS[i]!;
      const tileCols = state.layout.tileCols;
      const tileRows = state.layout.tileRows;
      const directions = state.layout.directions;
      const ownershipRadius = 0.22 + i * 0.08;

      // Continuous probe-grid coordinate shifted by the sub-probe camera anchor phase.
      const gridCoord = uv().mul(state.probeGrid).sub(vec2(0.5)).sub(state.anchorPhase);
      const baseP = floor(gridCoord);
      const fracP = clamp(gridCoord.sub(baseP), vec2(0), vec2(1));
      const maxProbe = max(state.probeGrid.sub(vec2(1)), vec2(0));

      let sumL = vec3(0, 0, 0);
      let sumT = float(0);
      let ownSum = float(0);

      for (const [ox, oy] of [[0, 0], [1, 0], [0, 1], [1, 1]] as const) {
        const bx = ox === 1 ? fracP.x : float(1).sub(fracP.x);
        const by = oy === 1 ? fracP.y : float(1).sub(fracP.y);
        const biW = bx.mul(by);
        const pXY = clamp(baseP.add(vec2(ox, oy)), vec2(0), maxProbe);
        const probeUV = clamp(
          pXY.add(vec2(0.5)).add(state.anchorPhase).div(state.probeGrid),
          vec2(0.002),
          vec2(0.998),
        );

        const probeSd = sampleStableProbeDepthTsl(probeUV, state.probeGrid);
        const probeZ = max(probeSd.g, float(0.05));
        const probeGeom = step(0.5, probeSd.a);
        const probeN = session.decodeGBufferNormalLevel(probeUV, 0);

        // Cross-probe ownership mirrors `ownershipWeight()` in `radianceCascades.ts`
        // (depth similarity AND normal compatibility).
        const rel = abs(probeZ.sub(surfaceZ)).div(max(max(probeZ, surfaceZ), float(0.0001)));
        const depthOwn = clamp(float(1).sub(rel.div(ownershipRadius)), 0, 1);
        const normalOwn = clamp(dot(surfaceN, probeN).add(0.25), 0, 1);
        const own = biW.mul(depthOwn).mul(normalOwn).mul(probeGeom);

        // §11.4 Radiance Cascades Bilinear Fix:
        // Before accepting corner probe `pXY`'s coarse radiance, trace a 3-step
        // connecting segment from `uv()` -> `probeUV` over `1x sceneDepth`. Any
        // foreground thin wall / occluder intersecting the connecting chord drops
        // `connT -> 0` (eliminating cross-wall light leaks!) and contributes its
        // own front-facing `SourceRadiance` `connL` BEFORE bilinear blending.
        let connL = vec3(0, 0, 0);
        let connT = float(1);
        const invSurfZ = float(1).div(surfaceZ);
        const invProbeZ = float(1).div(probeZ);
        for (const tFrac of [0.25, 0.5, 0.75] as const) {
          const midUV = clamp(mix(uv(), probeUV, float(tFrac)), vec2(0.002), vec2(0.998));
          const midSd = textureLevel(depthTex, midUV, 0);
          const midGeom = step(float(0.5), midSd.a);
          const zChord = float(1).div(max(mix(invSurfZ, invProbeZ, float(tFrac)), float(1e-4)));
          const midTol = max(float(0.03), zChord.mul(0.018));
          // Wall lies strictly in front of the connecting chord (`midZ < zChord - midTol`)
          const wallDelta = zChord.sub(midSd.g).sub(midTol);
          const wallBlock = clamp(wallDelta.div(max(midTol.mul(2.5), float(0.04))), float(0), float(1))
            .mul(midGeom)
            .mul(bilinearFixOn);
          const wallSrc = session.sampleSignalLevel('SourceRadiance', midUV, 0).rgb;
          const midN = session.decodeGBufferNormalLevel(midUV, 0);
          const facingWall = clamp(dot(midN, surfaceN).add(0.35), float(0), float(1));
          connL = connL.add(wallSrc.mul(connT).mul(wallBlock).mul(facingWall).mul(0.35));
          connT = connT.mul(float(1).sub(wallBlock.mul(0.92)));
        }

        let pL = vec3(0, 0, 0);
        let pT = float(0);
        for (let d = 0; d < MERGE_DIRECTIONS; d += 1) {
          // Stagger angular sub-bins across cascades to sample denser coarse cones.
          const frac = (d + 0.5 + i * 0.25) / MERGE_DIRECTIONS;
          const bin = Math.floor(directions * (frac % 1)) % directions;
          const tx = bin % tileCols;
          const ty = Math.floor(bin / tileCols);
          const atlasUV = vec2(
            pXY.x.mul(tileCols).add(tx + 0.5),
            pXY.y.mul(tileRows).add(ty + 0.5),
          ).div(state.atlasSize);
          const sample = session.sampleSignalLevel(signal, atlasUV, 0);
          pL = pL.add(sample.rgb);
          pT = pT.add(sample.a);
        }
        pL = pL.div(MERGE_DIRECTIONS);
        pT = pT.div(MERGE_DIRECTIONS);

        // Pre-merge connecting segment with corner probe BEFORE bilinear averaging!
        const cornerL = connL.add(pL.mul(connT));
        const cornerT = connT.mul(pT);

        sumL = sumL.add(cornerL.mul(own));
        sumT = sumT.add(cornerT.mul(own));
        ownSum = ownSum.add(own);
      }

      // When ALL 2x2 probes are rejected across a silhouette (`ownSum -> 0`),
      // `nearL -> 0` (no foreground bleed) AND `nearT -> 1` (transparent
      // pass-through so rejected near probes never zero `T` and kill far cascades).
      const validBlend = clamp(ownSum.div(0.15), 0, 1);
      const safeOwn = max(ownSum, float(0.0001));
      const nearL = sumL.div(safeOwn).mul(validBlend);
      const nearT = mix(float(1), clamp(sumT.div(safeOwn), 0, 1), validBlend);

      // Ordered interval merge: L = L + T * farL ; T = T * farT.
      L = L.add(nearL.mul(T));
      T = T.mul(nearT);
      confidence = confidence.mul(mix(float(0.25), float(1), validBlend));
    }
    return makeFullscreenMaterial(() => vec4(
      L.mul(surfaceGeom),
      T.mul(confidence).mul(surfaceGeom),
    ));
  }
}
