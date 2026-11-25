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
  max,
  min,
  mix,
  normalize,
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

/** Dynamic storage-buffer indexing: slot -> 4 matrix rows + rect + params. */
function projectIntoSlot(
  session: RenderSession,
  slot: TslNode,
  viewPosition: TslNode,
): SlotProjection {
  const atlas = session.shadowAtlas;
  const base = uint(slot).mul(uint(4));
  const row0 = atlas.matrices.element(base);
  const row1 = atlas.matrices.element(base.add(uint(1)));
  const row2 = atlas.matrices.element(base.add(uint(2)));
  const row3 = atlas.matrices.element(base.add(uint(3)));
  const clip = vec4(
    dot(row0, viewPosition),
    dot(row1, viewPosition),
    dot(row2, viewPosition),
    dot(row3, viewPosition),
  );
  const rect = atlas.tileRects.element(uint(slot));
  const params = atlas.slotParams.element(uint(slot));
  const shape = atlas.slotShapes.element(uint(slot));
  const safeW = mix(float(0.0001), clip.w, step(float(0.0001), abs(clip.w)));
  const ndc = clip.xyz.div(safeW);
  // three r187 WebGPU framebuffer origin is top-left, so flip Y once here.
  const baseUV = vec2(ndc.x.mul(0.5).add(0.5), float(0.5).sub(ndc.y.mul(0.5)));
  const tileUV = rect.xy.add(clamp(baseUV, 0, 1).mul(rect.zw));
  const inside = step(0, baseUV.x).mul(step(baseUV.x, 1))
    .mul(step(0, baseUV.y)).mul(step(baseUV.y, 1))
    .mul(step(0, ndc.z)).mul(step(ndc.z, 1));
  return { clip, rect, params, shape, tileUV, receiver: ndc.z, inside };
}

/** Clamp a tap to the slot's atlas tile so adjacent tiles never bleed in. */
function depthAt(
  shadowTexture: unknown,
  tapUV: TslNode,
  rect: TslNode,
  halfTexel: TslNode,
): TslNode {
  const lo = rect.xy.add(halfTexel);
  const hi = rect.xy.add(rect.zw).sub(halfTexel);
  // Explicit level 0: this runs inside the per-light loop whose trip count is
  // a per-pixel cluster count, i.e. NON-UNIFORM control flow. `texture()` would
  // lower to textureSample and fail WGSL uniformity analysis on standard
  // WebGPU. Neither atlas has a mip chain.
  return textureLevel(shadowTexture, clamp(tapUV, lo, hi), 0).r;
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
): TslNode {
  const atlasSize = float(1).div(max(atlasTexel, vec2(1e-6)));
  const texelCoord = tapUV.mul(atlasSize).sub(vec2(0.5));
  const baseTexel = floor(texelCoord);
  const f = fract(texelCoord);
  const uv00 = baseTexel.add(vec2(0.5, 0.5)).mul(atlasTexel);
  const c00 = step(receiver, depthAt(shadowTexture, uv00, rect, halfTexel));
  const c10 = step(receiver, depthAt(shadowTexture, uv00.add(vec2(atlasTexel.x, 0)), rect, halfTexel));
  const c01 = step(receiver, depthAt(shadowTexture, uv00.add(vec2(0, atlasTexel.y)), rect, halfTexel));
  const c11 = step(receiver, depthAt(shadowTexture, uv00.add(atlasTexel), rect, halfTexel));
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
}

/**
 * Hard / 3x3 PCF / PCSS visibility for ONE dynamic atlas slot. Both CSM and
 * local spot/point slots go through this exact code path; only the penumbra
 * model differs.
 */
function sampleSlotVisibility(args: SampleArgs): TslNode {
  const { session, shadowTexture, slot, viewPosition, bias, rotation, halfTexel } = args;
  const u: ShadowAtlasUniforms = session.shadowAtlas.uniforms;
  const outVis = float(1).toVar('slotVis');

  // Uniform-gated fast path: skip projection and all texture fetches when shadows are off.
  If(u.shadowOn.greaterThan(0.5), () => {
    const p = projectIntoSlot(session, slot, viewPosition);
    const receiver = p.receiver.sub(bias);
    const atlasTexel = halfTexel.mul(2);
    // §1.7 M4: a rectangular / elliptical / tubular emitter produces a longer
    // penumbra along its LONG half-axis. axisX*axisY == 1 keeps the Vogel-disk
    // AREA (and therefore total shadow energy) unchanged; only its shape is
    // stretched. Gated on a uniform so hard/pcf and the legacy spot path are
    // bit-identical when areaLightShadows is off.
    const shapeXY = mix(p.shape.xy, u.areaAnisoOverride, u.areaAnisoOverrideOn);
    const aniso = mix(vec2(1, 1), shapeXY, u.areaPcssOn);

    const filtered = float(1).toVar('slotFiltered');

    // Uniform-gated rungs: Hard (1 tap) vs 3x3 binomial Tent PCF (36 taps) vs
    // PCSS (blocker search + variable filter). Because `u.pcssOn` and
    // `u.shadowPcf` are frame-uniform, there is zero warp divergence and
    // PCSS/Hard never pay for the 36-tap PCF kernel!
    If(u.pcssOn.greaterThan(0.5), () => {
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
          const d = depthAt(shadowTexture, p.tileUV.add(offset), p.rect, halfTexel);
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
      const radiusUV = radiusTile.mul(p.rect.zw);

      const filterLit = float(0).toVar();
      Loop(
        { start: uint(0), end: u.filterSamples, type: 'uint', condition: '<', name: 's' },
        ({ s }) => {
          const i = float(s);
          const theta = i.mul(GOLDEN_ANGLE).add(rotation).add(1.7);
          const r = sqrt(i.add(0.5).div(max(u.filterSamples, float(1))))
            .mul(max(radiusUV, halfTexel.x));
          const offset = vec2(cos(theta), sin(theta)).mul(r).mul(aniso);
          filterLit.addAssign(
            bilinearCompare(shadowTexture, p.tileUV.add(offset), atlasTexel, p.rect, halfTexel, receiver),
          );
        },
      );
      filtered.assign(clamp(filterLit.div(max(u.filterSamples, float(1))), 0, 1));
    }).Else(() => {
      If(u.shadowPcf.greaterThan(0.5), () => {
        // --- Rung 1: contiguous 3x3 binomial Tent over sub-texel bilinear PCF ---
        let pcfLit = float(0);
        const pcfStep = atlasTexel.mul(clamp(u.shadowFilterRadius, 0.85, 1.35));
        const tentOffsets = [
          [-1, -1, 1], [0, -1, 2], [1, -1, 1],
          [-1, 0, 2], [0, 0, 4], [1, 0, 2],
          [-1, 1, 1], [0, 1, 2], [1, 1, 1],
        ] as const;
        for (const [ox, oy, kw] of tentOffsets) {
          const tap = p.tileUV.add(vec2(ox, oy).mul(pcfStep));
          pcfLit = pcfLit.add(
            bilinearCompare(shadowTexture, tap, atlasTexel, p.rect, halfTexel, receiver).mul(kw),
          );
        }
        filtered.assign(clamp(pcfLit.div(16), 0, 1));
      }).Else(() => {
        // --- Rung 0: hard compare at the centre tap ---
        const centre = depthAt(shadowTexture, p.tileUV, p.rect, halfTexel);
        filtered.assign(step(receiver, centre));
      });
    });

    outVis.assign(mix(float(1), filtered, p.inside));
  });

  return outVis;
}

/** Stable per-pixel rotation for the Poisson/Vogel disks. */
function diskRotation(screenUV: TslNode, resolution: TslNode): TslNode {
  const pixel = screenUV.mul(resolution);
  return fract(sin(dot(pixel, vec2(12.9898, 78.233))).mul(43758.5453)).mul(6.2831853);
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
  options?: { readonly includeContactShadow?: boolean },
): TslNode {
  const includeContactShadow = options?.includeContactShadow ?? true;
  return Fn(() => {
    const u = session.shadowAtlas.uniforms;
    const lView = normalize(lightDirectionView);
    const cosTheta = clamp(dot(normalView, lView), 0, 1);
    const sinTheta = sqrt(max(float(1).sub(cosTheta.mul(cosTheta)), float(0)));
    const selection = cascadeSelection(session, viewPosition.z.mul(-1));
    // Scale normal offset to the ACTUAL cascade world-texel size so tight near
    // cascades stay razor-grounded with zero Peter-Panning or fp32 acne.
    const primaryParams = session.shadowAtlas.slotParams.element(uint(selection.primary));
    const primaryRect = session.shadowAtlas.tileRects.element(uint(selection.primary));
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
    const rotation = diskRotation(screenUV, u.resolution);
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
    // §1.5: screen-space contact shadow belongs to the SUN's visibility, not
    // to P06_Source. Folding it in here makes it affect deferred P05a/P05b,
    // the GI source (through DirectDiffuseIrradiance) AND forward F02, while
    // leaving emissive surfaces and local lights untouched. Transparent
    // surfaces opt out since they do not populate opaque 1x sceneDepth.
    if (!includeContactShadow) {
      return shadowVis;
    }
    const contact = buildContactShadow(session, lView, viewPosition, normalView);
    return shadowVis.mul(contact);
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
      // The six point-light cameras are oriented along WORLD +-X/+-Y/+-Z
      // (see ShadowAtlasController.buildLocal), but `surfaceToLight` is a
      // VIEW-space vector. Selecting the cube face in view space makes point
      // shadows slide or vanish as soon as the camera rotates. Rotate the
      // light->receiver direction back into world space first.
      const d = session.envState.viewToWorldDir(surfaceToLight.mul(-1));
      const ax = abs(d.x);
      const ay = abs(d.y);
      const az = abs(d.z);
      const isX = step(ay, ax).mul(step(az, ax));
      const isY = float(1).sub(isX).mul(step(az, ay));
      const isZ = clamp(float(1).sub(isX).sub(isY), 0, 1);
      const face = isX.mul(mix(float(0), float(1), step(d.x, 0)))
        .add(isY.mul(mix(float(2), float(3), step(d.y, 0))))
        .add(isZ.mul(mix(float(4), float(5), step(d.z, 0))));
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
        rotation: diskRotation(screenUV, u.resolution),
        halfTexel: u.localAtlasTexel.mul(0.5),
        isDirectional: float(0),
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
      const ax = abs(d.x);
      const ay = abs(d.y);
      const az = abs(d.z);
      const isX = step(ay, ax).mul(step(az, ax));
      const isY = float(1).sub(isX).mul(step(az, ay));
      const isZ = clamp(float(1).sub(isX).sub(isY), 0, 1);
      const face = isX.mul(mix(float(0), float(1), step(d.x, 0)))
        .add(isY.mul(mix(float(2), float(3), step(d.y, 0))))
        .add(isZ.mul(mix(float(4), float(5), step(d.z, 0))));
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
      );
      vis.assign(mix(float(1), lit, p.inside));
    });
    return vis;
  })();
}
