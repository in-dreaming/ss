import {
  Fn,
  If,
  Loop,
  abs,
  clamp,
  cos,
  dot,
  float,
  floor,
  fract,
  length,
  max,
  min,
  mix,
  mod,
  normalize,
  select,
  sin,
  sqrt,
  step,
  textureLevel,
  uint,
  vec2,
  vec4,
  type TslNode,
  type TslTextureNode,
} from '../../platform/three/tsl.js';
import { SHADOW_MAP_SIZE } from '../../platform/three/frameMatrices.js';
import type { RenderSession } from '../session/RenderSession.js';
import type { ShadowAtlasUniforms } from './shadowAtlas.js';
import { blendBendSssWithPcssTsl } from './bendSss.js';
import {
  clampUvToTsmQuadrantTsl,
  selectTsmFaceTsl,
} from './tetrahedralShadow.js';

/**
 * M1 §1.5 shader core.
 *
 * PCSS (Fernando 2005 / docs/补充.md §三):
 *   1. Poisson-rotated Vogel-disk Blocker Search inside the selected atlas tile;
 *   2. penumbra estimate
 *        directional  R_p = (z_r - z_b) * tan(theta)      <- light-view depth
 *                           ORIGIN INVARIANT (difference only)
 *        finite light R_p = R_L * (z_r - z_b) / z_b       <- absolute light depth
 *      with z = depthOrigin + d*(far-near);
 *   3. variable-radius rotated-disk PCF.
 *
 * `depthOrigin` is a diagnostic uniform: shifting it must NOT change the
 * directional result but MUST change the finite-source result. That invariant
 * is asserted by tools/p2/verify-multi-light.mjs on real GPU readback.
 */

const GOLDEN_ANGLE = 2.399963229728653;
const BLOCKER_SEARCH_RADIUS = 0.035;
const CONTACT_STEPS = 16;

interface SlotProjection {
  readonly clip: TslNode;
  readonly rect: TslNode;
  readonly params: TslNode;
  /** §1.7 M4: (axisX, axisY, shapeCode, 0) elliptical PCSS kernel scale. */
  readonly shape: TslNode;
  readonly tileUV: TslNode;
  readonly receiver: TslNode;
  readonly inside: TslNode;
}

/** Dynamic storage-buffer indexing: slot -> 4 matrix rows + rect + params + shape. */
function projectIntoSlot(
  session: RenderSession,
  slot: TslNode,
  viewPosition: TslNode,
): SlotProjection {
  const atlas = session.shadowAtlas;
  const slotU = uint(slot).toVar();
  const vp = viewPosition.toVar();
  const row0 = atlas.matrixRowTsl(slotU, 0);
  const row1 = atlas.matrixRowTsl(slotU, 1);
  const row2 = atlas.matrixRowTsl(slotU, 2);
  const row3 = atlas.matrixRowTsl(slotU, 3);
  const clip = vec4(
    dot(row0, vp),
    dot(row1, vp),
    dot(row2, vp),
    dot(row3, vp),
  ).toVar();
  const rect = atlas.tileRectTsl(slotU).toVar();
  const params = atlas.slotParamsTsl(slotU).toVar();
  const shape = atlas.slotShapesTsl(slotU).toVar();
  const safeW = mix(float(0.0001), clip.w, step(float(0.0001), abs(clip.w)));
  const ndc = clip.xyz.div(safeW).toVar();
  // three r187 WebGPU framebuffer origin is top-left, so flip Y once here.
  const baseUV = vec2(ndc.x.mul(0.5).add(0.5), float(0.5).sub(ndc.y.mul(0.5))).toVar();
  const tileUV = rect.xy.add(clamp(baseUV, 0, 1).mul(rect.zw)).toVar();
  const inside = step(0, baseUV.x).mul(step(baseUV.x, 1))
    .mul(step(0, baseUV.y)).mul(step(baseUV.y, 1))
    .mul(step(0, ndc.z)).mul(step(ndc.z, 1)).toVar();
  return { clip, rect, params, shape, tileUV, receiver: ndc.z.toVar(), inside };
}

/** Clamp a tap to the slot's atlas tile (or 45° diagonal quadrant for packed TSM) so adjacent faces never bleed. */
function depthAt(
  shadowTexture: unknown,
  tapUV: TslNode,
  rect: TslNode,
  halfTexel: TslNode,
  slotShape?: TslNode,
): TslNode {
  const lo = rect.xy.add(halfTexel);
  const hi = rect.xy.add(rect.zw).sub(halfTexel);
  const rectClamped = clamp(tapUV, lo, hi).toVar();
  const finalUV = slotShape
    ? select(
      slotShape.w.greaterThan(1.5),
      clampUvToTsmQuadrantTsl(rectClamped, rect, halfTexel, clamp(slotShape.z.sub(10), float(0), float(3))),
      rectClamped,
    )
    : rectClamped;
  // Explicit level 0: this runs inside the per-light loop whose trip count is
  // a per-pixel cluster count, i.e. NON-UNIFORM control flow. `texture()` would
  // lower to textureSample and fail WGSL uniformity analysis on standard
  // WebGPU. Neither atlas has a mip chain.
  return textureLevel(shadowTexture, finalUV, 0).r;
}

/**
 * True Percentage-Closer Bilinear comparison (compare-BEFORE-interpolate):
 * evaluates `step(receiver, d)` at the four surrounding exact texel centres and
 * bilinearly blends the visibility results, eliminating stair-step texel teeth
 * without hardware `float32-filterable` or bogus filter-before-compare halos.
 */
function bilinearCompare(
  shadowTexture: unknown,
  tapUV: TslNode,
  atlasTexel: TslNode,
  rect: TslNode,
  halfTexel: TslNode,
  receiver: TslNode,
  slotShape?: TslNode,
): TslNode {
  const atlasSize = float(1).div(max(atlasTexel, vec2(1e-6)));
  const texelCoord = tapUV.mul(atlasSize).sub(vec2(0.5)).toVar();
  const baseTexel = floor(texelCoord);
  const f = fract(texelCoord).toVar();
  const uv00 = baseTexel.add(vec2(0.5, 0.5)).mul(atlasTexel).toVar();
  const c00 = step(receiver, depthAt(shadowTexture, uv00, rect, halfTexel, slotShape));
  const c10 = step(receiver, depthAt(shadowTexture, uv00.add(vec2(atlasTexel.x, 0)), rect, halfTexel, slotShape));
  const c01 = step(receiver, depthAt(shadowTexture, uv00.add(vec2(0, atlasTexel.y)), rect, halfTexel, slotShape));
  const c11 = step(receiver, depthAt(shadowTexture, uv00.add(atlasTexel), rect, halfTexel, slotShape));
  return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

interface SampleArgs {
  readonly session: RenderSession;
  readonly shadowTexture: unknown;
  readonly slot: TslNode;
  readonly viewPosition: TslNode;
  readonly bias: TslNode;
  readonly rotation: TslNode;
  readonly halfTexel: TslNode;
  readonly isDirectional: TslNode;
  /** True only for local atlas slots (which may host packed TSM diagonal tiles); false for directional CSM. */
  readonly allowTsmQuadrant?: boolean;
}

/**
 * Hard / 3x3 PCF / PCSS visibility for ONE dynamic atlas slot. Both CSM and
 * local spot/point slots go through this exact code path; only the penumbra
 * model differs.
 */
function sampleSlotVisibility(args: SampleArgs): TslNode {
  const { session, shadowTexture, slot, viewPosition, bias, rotation, halfTexel } = args;
  const u: ShadowAtlasUniforms = session.shadowAtlas.uniforms;
  const outVis = float(1).toVar();

  // Uniform-gated fast path: skip projection and all texture fetches when shadows are off.
  If(u.shadowOn.greaterThan(0.5), () => {
    const p = projectIntoSlot(session, slot, viewPosition);
    const receiver = p.receiver.sub(bias).toVar();
    const atlasTexel = halfTexel.mul(2).toVar();
    const tsmShape = args.allowTsmQuadrant ? p.shape : undefined;
    // §1.7 M4: a rectangular / elliptical / tubular emitter produces a longer
    // penumbra along its LONG half-axis. axisX*axisY == 1 keeps the Vogel-disk
    // AREA (and therefore total shadow energy) unchanged; only its shape is
    // stretched. Gated on a uniform so hard/pcf and the legacy spot path are
    // bit-identical when areaLightShadows is off.
    const shapeXY = mix(p.shape.xy, u.areaAnisoOverride, u.areaAnisoOverrideOn);
    const aniso = mix(vec2(1, 1), shapeXY, u.areaPcssOn).toVar();

    const filtered = float(1).toVar();

    // Uniform-gated rungs: Hard (1 tap) vs 3x3 binomial Tent PCF (36 taps) vs
    // PCSS (blocker search + variable filter). Because `u.pcssOn` and
    // `u.shadowPcf` are frame-uniform, there is zero warp divergence and
    // PCSS/Hard never pay for the 36-tap PCF kernel!
    If(u.pcssOn.greaterThan(0.5), () => {
      // §14.2 Light-Space Min/Max Blocker Hierarchy Early-Out: skip the entire
      // blocker search + variable PCF loop when receiver is strictly in front of
      // minD (100% lit) or strictly behind maxD (100% shadowed) inside the 2x2 cell block.
      const didEarlyOut = float(0).toVar();
      const bhzGate = session.shadowBlockerHiZ.uniforms.enabled.greaterThan(0.5)
        .and(p.shape.w.lessThan(1.5))
        .and(args.isDirectional.greaterThan(0.5).or(u.areaPcssOn.lessThan(0.5)));
      If(bhzGate, () => {
        const bounds = session.shadowBlockerHiZ.sampleConservativeBoundsTsl(
          p.tileUV,
          p.rect,
          args.isDirectional,
        );
        const margin = float(0.003);
        If(receiver.lessThan(bounds.minD.sub(margin)), () => {
          filtered.assign(float(1));
          didEarlyOut.assign(float(1));
        }).Else(() => {
          If(receiver.greaterThan(bounds.maxD.add(margin)), () => {
            filtered.assign(float(0));
            didEarlyOut.assign(float(1));
          });
        });
      });

      If(didEarlyOut.lessThan(0.5), () => {
        const blockerSum = float(0).toVar();
        const blockerCount = float(0).toVar();
        Loop(
          { start: uint(0), end: u.blockerSamples, type: 'uint', condition: '<', name: 's' },
          ({ s }) => {
            const i = float(s);
            const theta = i.mul(GOLDEN_ANGLE).add(rotation);
            // BLOCKER_SEARCH_RADIUS is a fraction of ONE TILE, not of the whole
            // atlas. Scale by rect.zw or a 256px local tile searches 14% of the
            // 1024px atlas instead of 3.5%.
            const r = sqrt(i.add(0.5).div(max(u.blockerSamples, float(1))))
              .mul(BLOCKER_SEARCH_RADIUS)
              .mul(p.rect.zw);
            const offset = vec2(cos(theta), sin(theta)).mul(r).mul(aniso);
            const d = depthAt(shadowTexture, p.tileUV.add(offset), p.rect, halfTexel, tsmShape);
            const blocker = step(d, receiver);
            blockerSum.addAssign(d.mul(blocker));
            blockerCount.addAssign(blocker);
          },
        );

        const avgBlocker = blockerSum.div(max(blockerCount, float(1e-4)));
        const hasBlocker = step(float(0.5), blockerCount);

        // PCSS needs LINEAR light-view distance, not the raw NDC depth stored in
        // the atlas. Decode both projections:
        //   ortho:       z = near + ndc*(far-near)
        //   perspective: z = near*far / (far - ndc*(far-near))
        const near = p.params.x;
        const far = p.params.y;
        const span = max(far.sub(near), float(0.001));
        const linearDepth = (ndc: TslNode): TslNode => mix(
          near.mul(far).div(max(far.sub(ndc.mul(span)), float(0.001))),
          near.add(ndc.mul(span)),
          args.isDirectional,
        );
        const zReceiver = u.depthOrigin.add(linearDepth(p.receiver));
        const zBlocker = u.depthOrigin.add(linearDepth(avgBlocker));
        const dz = max(zReceiver.sub(zBlocker), float(0));
        const tanTheta = sin(u.angularRadius).div(max(cos(u.angularRadius), float(1e-3)));

        // Finite source: R_p = R_L (z_r - z_b)/z_b.
        // Directional:   R_p = (z_r - z_b) tan(theta), origin-invariant.
        const penumbra = mix(
          p.params.w.mul(dz).div(max(zBlocker, float(0.01))),
          dz.mul(tanTheta),
          args.isDirectional,
        );
        const worldToUV = mix(
          zReceiver.mul(max(p.params.z, float(0.001))),
          max(p.params.z, float(0.001)),
          args.isDirectional,
        );
        const radiusTile = clamp(penumbra.div(max(worldToUV, float(0.001))), 0, 0.12)
          .mul(hasBlocker);
        const radiusUV = radiusTile.mul(p.rect.zw).toVar();

        const filterLit = float(0).toVar();
        // Smooth anti-aliasing floor (1.65 shadow texels) prevents small physical sun
        // penumbras (< 1 texel) from collapsing all Vogel taps onto a single stair-stepped
        // texel while still letting true wider physical penumbras expand seamlessly.
        const minFilterUV = atlasTexel.mul(1.65);
        const filterRad = max(radiusUV, minFilterUV).toVar();
        Loop(
          { start: uint(0), end: u.filterSamples, type: 'uint', condition: '<', name: 's' },
          ({ s }) => {
            const i = float(s);
            const theta = i.mul(GOLDEN_ANGLE).add(rotation).add(1.7);
            const r = sqrt(i.add(0.5).div(max(u.filterSamples, float(1))))
              .mul(filterRad);
            const offset = vec2(cos(theta), sin(theta)).mul(r).mul(aniso);
            filterLit.addAssign(
              bilinearCompare(shadowTexture, p.tileUV.add(offset), atlasTexel, p.rect, halfTexel, receiver, tsmShape),
            );
          },
        );
        filtered.assign(clamp(filterLit.div(max(u.filterSamples, float(1))), 0, 1));
      });
    }).Else(() => {
      If(u.shadowPcf.greaterThan(0.5), () => {
        // --- Rung 1: contiguous 3x3 binomial Tent over sub-texel bilinear PCF ---
        // Rolled 2D loop (`ox, oy in {-1, 0, 1}`, weight `(2 - |ox|)*(2 - |oy|) / 16`)
        // gives exact bit-identical 3x3 binomial Tent without 9x WGSL code bloat.
        const pcfLit = float(0).toVar();
        const pcfStep = atlasTexel.mul(clamp(u.shadowFilterRadius, 0.85, 1.35)).toVar();
        Loop({ start: uint(0), end: uint(3), type: 'uint', condition: '<', name: 'oy' }, ({ oy }) => {
          const dy = float(oy).sub(1);
          const wy = float(2).sub(abs(dy));
          Loop({ start: uint(0), end: uint(3), type: 'uint', condition: '<', name: 'ox' }, ({ ox }) => {
            const dx = float(ox).sub(1);
            const kw = float(2).sub(abs(dx)).mul(wy);
            const tap = p.tileUV.add(vec2(dx, dy).mul(pcfStep));
            pcfLit.addAssign(
              bilinearCompare(shadowTexture, tap, atlasTexel, p.rect, halfTexel, receiver, tsmShape).mul(kw),
            );
          });
        });
        filtered.assign(clamp(pcfLit.div(16), 0, 1));
      }).Else(() => {
        // --- Rung 0: hard compare at the centre tap ---
        const centre = depthAt(shadowTexture, p.tileUV, p.rect, halfTexel, tsmShape);
        filtered.assign(step(receiver, centre));
      });
    });

    outVis.assign(mix(float(1), filtered, p.inside));
  });

  return outVis;
}

/**
 * Interleaved Gradient Noise (Jimenez) per-pixel rotation for Poisson/Vogel disks.
 * Adds golden-ratio temporal phase strictly when live TAA jitter is active (so TAA
 * supersamples soft penumbras across 16 phases while deterministicCapture / taa=false
 * remain 100% static).
 */
function diskRotation(session: RenderSession, screenUV: TslNode, resolution: TslNode): TslNode {
  const f = session.frameUniforms;
  const hasTaaJitter = step(float(1e-7), length(f.jitter));
  const framePhase = mod(f.frame, float(64)).mul(5.588238).mul(hasTaaJitter);
  const pixel = floor(screenUV.mul(resolution)).add(vec2(framePhase, framePhase.mul(0.75487766)));
  const ign = fract(float(52.9829189).mul(fract(dot(pixel, vec2(0.06711056, 0.00583715)))));
  return ign.mul(6.2831853);
}

/** Pick two candidate cascades and a smooth cross-cascade blend weight. */
function cascadeSelection(
  session: RenderSession,
  viewZ: TslNode,
): { readonly primary: TslNode; readonly secondary: TslNode; readonly blend: TslNode } {
  const u = session.shadowAtlas.uniforms;
  const splits = u.cascadeSplits;
  const count = u.cascadeCount;
  const active1 = step(float(1.5), count);
  const active2 = step(float(2.5), count);
  const active3 = step(float(3.5), count);
  const c1 = step(splits.x, viewZ).mul(active1);
  const c2 = step(splits.y, viewZ).mul(active2);
  const c3 = step(splits.z, viewZ).mul(active3);
  const primary = clamp(c1.add(c2).add(c3), 0, 3);
  const secondary = min(primary.add(active1), count.sub(1));

  // Select the FAR split and the NEAR split of the CURRENT (primary) cascade.
  const sel1 = step(0.5, primary);
  const sel2 = step(1.5, primary);
  const splitI = mix(mix(splits.x, splits.y, sel1), splits.z, sel2);
  const prevI = mix(mix(u.cascadeNear, splits.x, sel1), splits.y, sel2);
  const bandI = max(splitI.sub(prevI).mul(u.cascadeBlend), float(0.1));

  // Blend ONLY in the last `bandI` metres before splitI, and never on the
  // final cascade. The old implementation computed w1/w2/w3 for ALL splits
  // and took max(): with 4 cascades w3 === 1 at every near pixel, so blend
  // was permanently 1 and the highest-resolution cascade 0/1 was discarded.
  // Its direction was also inverted (deep inside a cascade it selected the
  // coarser secondary).
  const notLast = step(primary.add(1), count.sub(1));
  const blend = clamp(float(1).sub(splitI.sub(viewZ).div(bandI)), 0, 1)
    .mul(active1)
    .mul(notLast);
  return { primary, secondary, blend };
}

/**
 * §6.4 CSM-aware sun shadow thickness in metres (`receiverZ - blockerZ`),
 * properly projecting into the active 1..4 cascade tile of `ShadowDepth`
 * instead of assuming a single full-atlas frustum.
 */
export function sampleSunShadowThicknessMeters(
  session: RenderSession,
  viewPosition: TslNode,
): TslNode {
  const u = session.shadowAtlas.uniforms;
  const selection = cascadeSelection(session, viewPosition.z.mul(-1));
  const p = projectIntoSlot(session, selection.primary, viewPosition);
  const csmTexture = session.pool.current('ShadowDepth').textures[0]!;
  const halfTexel = u.shadowTexel.mul(0.5);
  const blockerNdc = depthAt(csmTexture, p.tileUV, p.rect, halfTexel);
  const span = max(p.params.y.sub(p.params.x), float(0.001));
  const deltaMeters = max(p.receiver.sub(blockerNdc), float(0)).mul(span);
  return deltaMeters.mul(p.inside).mul(u.shadowOn);
}

/**
 * Directional sun visibility with 1-4 cascades + PCSS. Shared by deferred
 * P05a/P05b and forward F02 so both pipelines see exactly the same shadows.
 */
export function buildSunShadowVisibility(
  session: RenderSession,
  viewPosition: TslNode,
  normalView: TslNode,
  lightDirectionView: TslNode,
  screenUV: TslNode,
  options?: {
    readonly includeContactShadow?: boolean;
    /** Optional multiplexed TextureNode (serves SIGMA_SHADOW_SIGNAL when SIGMA is on, BendSSS when off) to stay <= 16 sampled textures. */
    readonly sunAuxTexNode?: TslNode;
    readonly sigmaShadowEnabled?: TslNode;
  },
): TslNode {
  const includeContactShadow = options?.includeContactShadow ?? true;
  return Fn(() => {
    const outSunVis = float(1).toVar('sunVisResult');
    const auxTex = options?.sunAuxTexNode;
    const sigmaGate = options?.sigmaShadowEnabled;
    if (auxTex && sigmaGate) {
      If(sigmaGate.greaterThan(0.5), () => {
        // §14.2 SIGMA-lite resolved sun visibility (already includes 4+4 PCSS + Blocker Early-Out + BendSSS + À-Trous)
        outSunVis.assign(clamp(auxTex.r, float(0), float(1)));
      }).Else(() => {
        const u = session.shadowAtlas.uniforms;
        const lView = normalize(lightDirectionView);
        const cosTheta = clamp(dot(normalView, lView), 0, 1);
        const sinTheta = sqrt(max(float(1).sub(cosTheta.mul(cosTheta)), float(0)));
        const selection = cascadeSelection(session, viewPosition.z.mul(-1));
        const primarySlotU = uint(selection.primary);
        const primaryParams = session.shadowAtlas.slotParamsTsl(primarySlotU);
        const primaryRect = session.shadowAtlas.tileRectTsl(primarySlotU);
        const tileTexels = max(primaryRect.z.div(max(u.shadowTexel.x, float(1e-6))), float(512));
        const worldTexel = primaryParams.z.div(tileTexels);
        const adaptiveNormalBias = max(worldTexel.mul(2.2), u.shadowNormalBias.mul(0.65));
        const biased = vec4(
          viewPosition.xyz.add(
            normalView.mul(adaptiveNormalBias.mul(float(0.30).add(sinTheta.mul(0.70)))),
          ),
          1,
        );
        const slopeBias = u.shadowBias.mul(0.85).mul(float(1).add(sinTheta.mul(2.2)));
        const rotation = diskRotation(session, screenUV, u.resolution);
        const halfTexel = u.shadowTexel.mul(0.5);
        const csmTexture = session.pool.current('ShadowDepth').textures[0]!;
        const directional = float(1);

        const visA = sampleSlotVisibility({
          session,
          shadowTexture: csmTexture,
          slot: selection.primary,
          viewPosition: biased,
          bias: slopeBias,
          rotation,
          halfTexel,
          isDirectional: directional,
        });
        const visB = float(1).toVar('cascadeSecondaryVisibility');
        If(u.cascadeCount.greaterThan(1.5), () => {
          visB.assign(sampleSlotVisibility({
            session,
            shadowTexture: csmTexture,
            slot: selection.secondary,
            viewPosition: biased,
            bias: slopeBias,
            rotation,
            halfTexel,
            isDirectional: directional,
          }));
        });
        const shadowVis = clamp(mix(visA, visB, selection.blend), 0, 1);
        if (!includeContactShadow) {
          outSunVis.assign(shadowVis);
        } else {
          If(session.bendSss.uniforms.enabled.greaterThan(0.5), () => {
            outSunVis.assign(blendBendSssWithPcssTsl(shadowVis, options.sunAuxTexNode!));
          }).Else(() => {
            const contact = buildContactShadow(session, lView, viewPosition, normalView);
            outSunVis.assign(shadowVis.mul(contact));
          });
        }
      });
      return outSunVis;
    }

    const u = session.shadowAtlas.uniforms;
    const lView = normalize(lightDirectionView);
    const cosTheta = clamp(dot(normalView, lView), 0, 1);
    const sinTheta = sqrt(max(float(1).sub(cosTheta.mul(cosTheta)), float(0)));
    const selection = cascadeSelection(session, viewPosition.z.mul(-1));
    // Scale normal offset to the ACTUAL cascade world-texel size so tight near
    // cascades stay razor-grounded with zero Peter-Panning or fp32 acne.
    const primarySlotU = uint(selection.primary);
    const primaryParams = session.shadowAtlas.slotParamsTsl(primarySlotU);
    const primaryRect = session.shadowAtlas.tileRectTsl(primarySlotU);
    const tileTexels = max(primaryRect.z.div(max(u.shadowTexel.x, float(1e-6))), float(512));
    const worldTexel = primaryParams.z.div(tileTexels);
    const adaptiveNormalBias = max(worldTexel.mul(2.2), u.shadowNormalBias.mul(0.65));
    const biased = vec4(
      viewPosition.xyz.add(
        normalView.mul(adaptiveNormalBias.mul(float(0.30).add(sinTheta.mul(0.70)))),
      ),
      1,
    );
    // Absorbs 8-bit G1 normal quantization on grazing lit walls without Peter-Panning.
    const slopeBias = u.shadowBias.mul(0.85).mul(float(1).add(sinTheta.mul(2.2)));
    const rotation = diskRotation(session, screenUV, u.resolution);
    const halfTexel = u.shadowTexel.mul(0.5);
    const csmTexture = session.pool.current('ShadowDepth').textures[0]!;
    const directional = float(1);

    const visA = sampleSlotVisibility({
      session,
      shadowTexture: csmTexture,
      slot: selection.primary,
      viewPosition: biased,
      bias: slopeBias,
      rotation,
      halfTexel,
      isDirectional: directional,
    });
    // With a single cascade there is no secondary to blend into. Skipping this
    // second full CSM/PCSS evaluation halves the sun-shadow cost in the
    // default configuration.
    const visB = float(1).toVar('cascadeSecondaryVisibility');
    If(u.cascadeCount.greaterThan(1.5), () => {
      visB.assign(sampleSlotVisibility({
        session,
        shadowTexture: csmTexture,
        slot: selection.secondary,
        viewPosition: biased,
        bias: slopeBias,
        rotation,
        halfTexel,
        isDirectional: directional,
      }));
    });
    const shadowVis = clamp(mix(visA, visB, selection.blend), 0, 1);
    if (!includeContactShadow) {
      return shadowVis;
    }
    const combinedVis = shadowVis.toVar('sunCombinedVis');
    If(session.bendSss.uniforms.enabled.greaterThan(0.5), () => {
      const bendSample = textureLevel(session.bendSss.outputTexture, screenUV, 0);
      combinedVis.assign(blendBendSssWithPcssTsl(shadowVis, bendSample));
    }).Else(() => {
      const contact = buildContactShadow(session, lView, viewPosition, normalView);
      combinedVis.assign(shadowVis.mul(contact));
    });
    return combinedVis;
  })();
}

/**
 * Local spot / point shadow visibility (todo §1.4). Point lights pick the
 * cube face whose forward axis matches the light->receiver direction; the
 * projection itself is read from the same storage matrix slot.
 */
export function buildLocalShadowVisibility(
  session: RenderSession,
  viewPosition: TslNode,
  normalView: TslNode,
  surfaceToLight: TslNode,
  shadowSlot: TslNode,
  isPoint: TslNode,
  screenUV: TslNode,
): TslNode {
  return Fn(() => {
    const u = session.shadowAtlas.uniforms;
    // Lights without an atlas slot (shadowSlot = -1) take the cheap path:
    // no storage lookup, no blocker search, no variable-kernel PCF.
    const visibility = float(1).toVar();
    If(shadowSlot.greaterThanEqual(0), () => {
      // Rotate light->receiver direction into world space, then pick either
      // 6-face cubemap (`pointMode === 0`) or branchless 4-dot Liao 2010 TSM
      // (`pointMode >= 1`: `rect_4tile` or `packed_square_1tile`).
      const d = session.envState.viewToWorldDir(surfaceToLight.mul(-1));
      const basePointMode = session.shadowAtlas.slotShapesTsl(uint(shadowSlot)).w;
      const ax = abs(d.x);
      const ay = abs(d.y);
      const az = abs(d.z);
      const isX = step(ay, ax).mul(step(az, ax));
      const isY = float(1).sub(isX).mul(step(az, ay));
      const isZ = clamp(float(1).sub(isX).sub(isY), 0, 1);
      const cubeFace = isX.mul(mix(float(0), float(1), step(d.x, 0)))
        .add(isY.mul(mix(float(2), float(3), step(d.y, 0))))
        .add(isZ.mul(mix(float(4), float(5), step(d.z, 0))));
      const tsmFace = selectTsmFaceTsl(d);
      const face = select(basePointMode.greaterThan(0.5), tsmFace, cubeFace);
      const slot = shadowSlot.add(face.mul(isPoint));
      const cosTheta = clamp(dot(normalView, surfaceToLight), 0, 1);
      const sinTheta = sqrt(max(float(1).sub(cosTheta.mul(cosTheta)), float(0)));
      const biased = vec4(
        viewPosition.xyz.add(
          normalView.mul(u.shadowNormalBias.mul(0.5).mul(float(0.35).add(sinTheta.mul(0.65)))),
        ),
        1,
      );
      visibility.assign(sampleSlotVisibility({
        session,
        shadowTexture: session.shadowAtlas.localTarget.textures[0]!,
        slot,
        viewPosition: biased,
        bias: u.shadowBias.mul(float(1).add(sinTheta.mul(1.5))),
        rotation: diskRotation(session, screenUV, u.resolution),
        halfTexel: u.localAtlasTexel.mul(0.5),
        isDirectional: float(0),
        allowTsmQuadrant: true,
      }));
    });
    return visibility;
  })();
}

/**
 * §1.5 screen-space contact shadows: short, fine-grained march along the
 * light direction over `1x sceneDepth`, evaluated BEFORE P06_Source so thin
 * geometry (chair legs, rods, leaves) cannot leak light into the GI source.
 */
export function buildContactShadow(
  session: RenderSession,
  lightDirectionView: TslNode,
  viewPosition?: TslNode,
  normalView?: TslNode,
): TslNode {
  return Fn(() => {
    const u = session.shadowAtlas.uniforms;
    const f = session.frameUniforms;
    const reconstructed = session.viewPosition();
    // Deferred fullscreen passes reconstruct from GBuffer/sceneDepth; forward
    // F02 supplies its real vertex position and normal (its GBuffer is not
    // written, so reading gbufferSample(1) there would be garbage).
    const position = viewPosition ?? reconstructed.position;
    const geom = viewPosition ? float(1) : reconstructed.geom;
    const nView = normalView ?? session.decodeGBufferNormal();
    const L = normalize(lightDirectionView);
    const facing = step(0.05, clamp(dot(nView, L), 0, 1));
    const depthTexture = session.sceneDepth.textures[0]!;

    // Noise-free 16-step soft-window transmittance march:
    // DirectDiffuseIrradiance has NO downstream spatial denoiser, so injecting
    // per-pixel IGN here produces visible stipple grain. Instead, a 16-step
    // continuous C1 thickness window (`enterW * exitW`) accumulated smoothly via
    // transmittance (`trans *= 1 - stepOcc`) eliminates BOTH the 8 hard contour
    // stripes AND any dither grain!
    const trans = float(1).toVar('contactTransmittance');
    // Uniform-branch skip when contactShadows is disabled + early-out on backfacing/sky pixels.
    If(u.contactOn.greaterThan(0.5).and(facing.greaterThan(0.5)).and(geom.greaterThan(0.5)), () => {
    Loop(
      { start: uint(0), end: uint(CONTACT_STEPS), type: 'uint', condition: '<', name: 'k' },
      ({ k }) => {
        const uStep = float(k).add(0.5).div(CONTACT_STEPS);
        const t = uStep.mul(u.contactDistance);
        const q = position.xyz.add(L.mul(t));
        const z = max(q.z.mul(-1), float(0.01));
        const ndc = vec2(
          q.x.div(max(z.mul(f.camTanHalfFov).mul(f.camAspect), float(1e-4))),
          q.y.div(max(z.mul(f.camTanHalfFov), float(1e-4))),
        );
        const sampleUV = vec2(ndc.x.mul(0.5).add(0.5), float(0.5).sub(ndc.y.mul(0.5)));
        // Snap to exact texel centre so hardware LinearFilter on sceneDepth NEVER
        // blends foreground & background depths across silhouette edges into
        // phantom mid-depths (which project stair-stepped ghost hairlines onto
        // distant walls) or mixes `noShadowCast` (sd.b=0) with wall texels.
        const depthRes = max(f.resolution, vec2(1, 1));
        const snappedUV = floor(sampleUV.mul(depthRes)).add(0.5).div(depthRes);
        const sd: TslTextureNode = textureLevel(depthTexture, snappedUV, 0);
        const inScreen = step(0.001, sampleUV.x).mul(step(sampleUV.x, 0.999))
          .mul(step(0.001, sampleUV.y)).mul(step(sampleUV.y, 0.999));

        const gap = z.sub(sd.g);
        const minGap = max(float(0.015), z.mul(0.0035));
        const maxGap = min(u.contactThickness, t.mul(1.35).add(0.05));
        const enterW = clamp(gap.sub(minGap).div(max(minGap, float(0.015))), 0, 1);
        const exitW = clamp(
          float(1).sub(gap.sub(maxGap.mul(0.50)).div(max(maxGap.mul(0.50), float(0.03)))),
          0,
          1,
        );
        const falloff = clamp(float(1).sub(uStep), 0, 1);
        // `sd.b` is the shadowCasterMask (`0` on `noShadowCast` roofs & emissive
        // panels so they NEVER stripe the back wall with screen contact shadows!).
        const casterMask = step(0.5, sd.a).mul(step(0.5, sd.b));
        const stepOcc = enterW.mul(exitW).mul(casterMask).mul(inScreen).mul(falloff).mul(0.80);
        trans.assign(trans.mul(float(1).sub(stepOcc)));
      },
    );
    });
    const occlusion = clamp(float(1).sub(trans), 0, 1);
    const visibility = float(1).sub(occlusion.mul(0.92).mul(facing).mul(geom));
    return mix(float(1), visibility, u.contactOn.mul(u.shadowOn));
  })();
}

/** Atlas UV size of one cascade (diagnostic, exported for verify harness). */
export const SHADOW_ATLAS_SIZE = SHADOW_MAP_SIZE;

/**
 * §4.1 Volumetric sun shadow visibility for `P11a_Froxel` (God Rays / Tyndall
 * light shafts). Samples the active directional CSM cascade at the 3D froxel
 * view-space point with bilinear percentage-closer comparison (no surface
 * normal bias since air has no surface normal). Gated by `lighting.shadowMaps`.
 */
export function sampleVolumetricSunShadow(
  session: RenderSession,
  viewPosition: TslNode,
): TslNode {
  return Fn(() => {
    const u = session.shadowAtlas.uniforms;
    const viewZ = max(viewPosition.z.mul(-1), float(0.05));
    const sel = cascadeSelection(session, viewZ);
    const csmTexture = session.pool.current('ShadowDepth').textures[0]!;
    const halfTexel = u.shadowTexel.mul(0.5);
    const atlasTexel = u.shadowTexel;
    const bias = max(u.shadowBias.mul(2.2), float(0.0022));

    const pA = projectIntoSlot(session, sel.primary, vec4(viewPosition.xyz, 1));
    const visA = mix(
      float(1),
      bilinearCompare(csmTexture, pA.tileUV, atlasTexel, pA.rect, halfTexel, pA.receiver.sub(bias)),
      pA.inside,
    );

    const visB = float(1).toVar('volSunVisB');
    If(u.cascadeCount.greaterThan(1.5).and(sel.blend.greaterThan(0.001)), () => {
      const pB = projectIntoSlot(session, sel.secondary, vec4(viewPosition.xyz, 1));
      visB.assign(mix(
        float(1),
        bilinearCompare(csmTexture, pB.tileUV, atlasTexel, pB.rect, halfTexel, pB.receiver.sub(bias)),
        pB.inside,
      ));
    });

    const vis = clamp(mix(visA, visB, sel.blend), 0, 1);
    return mix(float(1), vis, u.shadowOn);
  })();
}

/**
 * §4.1 Volumetric local spot/point shadow visibility for `P11a_Froxel`
 * (`airLightScatter.ts`). Samples `light:LocalShadowAtlas` at a 3D froxel
 * centre; point lights pick the world-space cube face identically to surface
 * shading so shadowed beams never slide when the camera rotates.
 */
export function sampleVolumetricLocalShadow(
  session: RenderSession,
  viewPosition: TslNode,
  voxelToLightView: TslNode,
  shadowSlot: TslNode,
  isPoint: TslNode,
): TslNode {
  return Fn(() => {
    const u = session.shadowAtlas.uniforms;
    const vis = float(1).toVar('volLocalVis');
    If(shadowSlot.greaterThanEqual(0).and(u.shadowOn.greaterThan(0.5)), () => {
      const d = session.envState.viewToWorldDir(voxelToLightView.mul(-1));
      const basePointMode = session.shadowAtlas.slotShapesTsl(uint(shadowSlot)).w;
      const ax = abs(d.x);
      const ay = abs(d.y);
      const az = abs(d.z);
      const isX = step(ay, ax).mul(step(az, ax));
      const isY = float(1).sub(isX).mul(step(az, ay));
      const isZ = clamp(float(1).sub(isX).sub(isY), 0, 1);
      const cubeFace = isX.mul(mix(float(0), float(1), step(d.x, 0)))
        .add(isY.mul(mix(float(2), float(3), step(d.y, 0))))
        .add(isZ.mul(mix(float(4), float(5), step(d.z, 0))));
      const tsmFace = selectTsmFaceTsl(d);
      const face = select(basePointMode.greaterThan(0.5), tsmFace, cubeFace);
      const slot = shadowSlot.add(face.mul(isPoint));
      const p = projectIntoSlot(session, slot, vec4(viewPosition.xyz, 1));
      const halfTexel = u.localAtlasTexel.mul(0.5);
      const bias = max(u.shadowBias.mul(2.5), float(0.003));
      const lit = bilinearCompare(
        session.shadowAtlas.localTarget.textures[0]!,
        p.tileUV,
        u.localAtlasTexel,
        p.rect,
        halfTexel,
        p.receiver.sub(bias),
        p.shape,
      );
      vis.assign(mix(float(1), lit, p.inside));
    });
    return vis;
  })();
}
