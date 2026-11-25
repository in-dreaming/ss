/**
 * §5.2 — Dedicated Specular Temporal Resolve (`P09_SpecularResolve`).
 *
 * Consumes `refl:HitBuffer = (hitUV.x, hitUV.y, hitDistance, hitConfidence)` from
 * `P08_Specular` and `ReflectionSourceHDR` from `P07c` to produce `IndirectSpecularRadiance`:
 *
 *  1. Virtual reflected-point reprojection: under camera translation, a reflected
 *     object at optical path `d_virtual = |P_surface| + hitDistance` moves across
 *     the mirror with parallax proportional to `1 / d_virtual`, NOT the mirror
 *     surface's own `VelocityBuffer` (`1 / |P_surface|`). Reprojecting the 3D
 *     virtual point `normalize(P_surface) * d_virtual` with `prevRows` (plus any
 *     per-object `G3.rg` motion at `hitUV`) eliminates mirror parallax ghosting.
 *  2. Bilateral roughness spatial reuse: smooth mirrors (`roughness < 0.08`)
 *     preserve razor-sharp 1-px hits, while glossy surfaces (`roughness > 0.1`)
 *     gather a normal/depth-weighted 3x3 neighborhood of traced hits.
 *  3. Salvi 2016 YCoCg 3x3 variance clipping (ray-towards-mean AABB clip):
 *     bounds `refl:SpecularHistory` inside `[mu - gamma*sigma, mu + gamma*sigma]`
 *     without chroma hue shifts.
 *  4. Live `reflection.historyMaxFrames` (`0..64`) horizon control: `0` disables
 *     temporal history completely (`alpha = 0`); `N >= 1` sets `alpha = min(0.95, 1 - 1/(N+1))`.
 */
import {
  Fn,
  abs,
  clamp,
  dot,
  dotMatrixRows,
  float,
  floor,
  max,
  min,
  mix,
  normalize,
  pow,
  sqrt,
  step,
  uv,
  vec2,
  vec3,
  vec4,
  type TslNode,
  type TslUniform,
} from '../../platform/three/tsl.js';
import type { LocalSignal } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import {
  hitDistanceFilterRadiusTsl,
  reblurAntiLagFactorTsl,
} from '../reconstruction/reblurLite.js';

export const SSR_HIT_BUFFER_SIGNAL: LocalSignal = 'refl:HitBuffer';
export const SPECULAR_HISTORY_SIGNAL: LocalSignal = 'refl:SpecularHistory';

export type Vec3Tuple = readonly [number, number, number];
export type Vec4Tuple = readonly [number, number, number, number];

/** Map `reflection.historyMaxFrames` (`0..64`) to exponential history blend weight. */
export function specularHistoryAlphaFromMaxFrames(historyMaxFrames: number): number {
  const n = Math.max(0, Math.floor(historyMaxFrames));
  if (n <= 0) return 0;
  return Math.min(0.95, 1 - 1 / (n + 1));
}

export function rgbToYCoCgCpu(rgb: Vec3Tuple): Vec3Tuple {
  const [r, g, b] = rgb;
  const y = 0.25 * r + 0.5 * g + 0.25 * b;
  const co = 0.5 * (r - b);
  const cg = 0.5 * g - 0.25 * (r + b);
  return [y, co, cg];
}

export function ycocgToRgbCpu(ycocg: Vec3Tuple): Vec3Tuple {
  const [y, co, cg] = ycocg;
  const tmp = y - cg;
  return [tmp + co, y + cg, tmp - co];
}

/** Reconstruct the 3D virtual reflected image point along the camera sightline. */
export function virtualReflectedPointViewCpu(
  surfacePosView: Vec3Tuple,
  hitDistance: number,
): Vec3Tuple {
  const dSurf = Math.hypot(surfacePosView[0], surfacePosView[1], surfacePosView[2]);
  if (dSurf < 1e-6) return [0, 0, -Math.max(hitDistance, 0.05)];
  const dVirtual = dSurf + Math.max(0, hitDistance);
  const scale = dVirtual / dSurf;
  return [
    surfacePosView[0] * scale,
    surfacePosView[1] * scale,
    surfacePosView[2] * scale,
  ];
}

/** Reproject the 3D virtual reflected point into previous-frame screen UV. */
export function reprojectVirtualReflectionUvCpu(
  surfacePosView: Vec3Tuple,
  hitDistance: number,
  prevRows: readonly [Vec4Tuple, Vec4Tuple, Vec4Tuple, Vec4Tuple],
): { readonly uv: readonly [number, number]; readonly valid: boolean } {
  const vp = virtualReflectedPointViewCpu(surfacePosView, hitDistance);
  const dotRow = (r: Vec4Tuple): number =>
    r[0] * vp[0] + r[1] * vp[1] + r[2] * vp[2] + r[3];
  const cx = dotRow(prevRows[0]);
  const cy = dotRow(prevRows[1]);
  const cw = dotRow(prevRows[3]);
  if (cw <= 1e-4) return { uv: [0.5, 0.5], valid: false };
  const u = (cx / cw) * 0.5 + 0.5;
  const v = 0.5 - (cy / cw) * 0.5;
  return {
    uv: [u, v],
    valid: u >= 0 && u <= 1 && v >= 0 && v <= 1,
  };
}

/**
 * Salvi 2016 YCoCg 3x3 variance clipping (ray-towards-mean box intersection),
 * CPU reference twin of `clipYCoCgTowardsMeanTsl`.
 */
export function varianceClipYCoCgCpu(
  historyRgb: Vec3Tuple,
  neighborhoodRgbs: readonly Vec3Tuple[],
  gamma = 1.25,
): Vec3Tuple {
  if (neighborhoodRgbs.length === 0) return historyRgb;
  let m1x = 0; let m1y = 0; let m1z = 0;
  let m2x = 0; let m2y = 0; let m2z = 0;
  for (const sample of neighborhoodRgbs) {
    const [y, co, cg] = rgbToYCoCgCpu(sample);
    m1x += y; m1y += co; m1z += cg;
    m2x += y * y; m2y += co * co; m2z += cg * cg;
  }
  const invN = 1 / neighborhoodRgbs.length;
  const mu: Vec3Tuple = [m1x * invN, m1y * invN, m1z * invN];
  const sigma: Vec3Tuple = [
    Math.sqrt(Math.max(m2x * invN - mu[0] * mu[0], 0)),
    Math.sqrt(Math.max(m2y * invN - mu[1] * mu[1], 0)),
    Math.sqrt(Math.max(m2z * invN - mu[2] * mu[2], 0)),
  ];
  const ext: Vec3Tuple = [
    Math.max(sigma[0] * gamma, 1e-5),
    Math.max(sigma[1] * gamma, 1e-5),
    Math.max(sigma[2] * gamma, 1e-5),
  ];
  const histY = rgbToYCoCgCpu(historyRgb);
  const delta: Vec3Tuple = [histY[0] - mu[0], histY[1] - mu[1], histY[2] - mu[2]];
  const unitX = Math.abs(delta[0]) / ext[0];
  const unitY = Math.abs(delta[1]) / ext[1];
  const unitZ = Math.abs(delta[2]) / ext[2];
  const maxUnit = Math.max(unitX, unitY, unitZ);
  const clippedY: Vec3Tuple = maxUnit > 1
    ? [mu[0] + delta[0] / maxUnit, mu[1] + delta[1] / maxUnit, mu[2] + delta[2] / maxUnit]
    : histY;
  const rgb = ycocgToRgbCpu(clippedY);
  return [Math.max(0, rgb[0]), Math.max(0, rgb[1]), Math.max(0, rgb[2])];
}

function rgbToYCoCgTsl(rgb: TslNode): TslNode {
  const y = rgb.r.mul(0.25).add(rgb.g.mul(0.5)).add(rgb.b.mul(0.25));
  const co = rgb.r.sub(rgb.b).mul(0.5);
  const cg = rgb.g.mul(0.5).sub(rgb.r.add(rgb.b).mul(0.25));
  return vec3(y, co, cg);
}

function ycocgToRgbTsl(ycocg: TslNode): TslNode {
  const tmp = ycocg.x.sub(ycocg.z);
  return vec3(tmp.add(ycocg.y), ycocg.x.add(ycocg.z), tmp.sub(ycocg.y));
}

function clipYCoCgTowardsMeanTsl(
  histRgb: TslNode,
  mu: TslNode,
  sigma: TslNode,
  gamma: TslNode,
): TslNode {
  const ext = max(sigma.mul(gamma), vec3(1e-5));
  const histY = rgbToYCoCgTsl(histRgb);
  const delta = histY.sub(mu);
  const units = abs(delta).div(ext);
  const maxUnit = max(max(units.x, units.y), max(units.z, float(1)));
  const clippedY = mu.add(delta.div(maxUnit));
  return max(ycocgToRgbTsl(clippedY), vec3(0));
}

export interface SpecularResolveUniforms {
  readonly ssrStrength: TslUniform<number>;
  readonly specHistoryAlpha: TslUniform<number>;
  readonly specHistoryValid: TslUniform<number>;
  readonly virtualReprojectOn: TslUniform<number>;
}

const NEIGHBOR_OFFSETS = [
  [0, 0],
  [1, 0], [-1, 0], [0, 1], [0, -1],
  [1, 1], [-1, 1], [1, -1], [-1, -1],
] as const;

export function buildSpecularResolveNode(
  session: RenderSession,
  uniforms: SpecularResolveUniforms,
): () => TslNode {
  const f = session.frameUniforms;
  const geometryMask = session.geometryMask();

  return () => Fn(() => {
    const texel = vec2(1, 1).div(f.resolution);
    const cVp = session.viewPosition();
    const origin = cVp.position.xyz;
    const centerDepth = cVp.normDepth;
    const n = session.decodeGBufferNormal();
    const albedo = session.gbufferSample(0).rgb;
    const roughness = session.gbufferSample(1).b;
    const metallic = session.gbufferSample(0).a;

    const viewDir = normalize(origin);
    const cosV = clamp(dot(n, viewDir.negate()), 0, 1);
    const F0 = mix(vec3(0.04), albedo, metallic);
    const gloss = clamp(float(1).sub(roughness.mul(0.88)), 0, 1);
    const fresnel = F0.add(vec3(1).sub(F0).mul(pow(float(1).sub(cosV), 5))).mul(gloss);

    // §8.3 / §8.4: NEVER blindly bilinearly filter `refl:HitBuffer` (averaging a
    // valid hit UV with a miss `(0, 0)` fabricates garbage UVs). Instead, snap
    // discrete lookups for neighbors AND perform a hit-confidence / depth-aware
    // 2x2 bilateral hit-UV upsample for the primary center pixel when
    // `reflection.scale < 1`, eliminating 2x2 blocky aliasing on smooth mirror floors.
    const hitGrid = max(f.reflectionSignalResolution, vec2(2, 2));
    const invHitGrid = vec2(1, 1).div(hitGrid);
    const sampleHitAtTexel = (texelIdx: TslNode): TslNode => {
      const clampedIdx = clamp(texelIdx, vec2(0, 0), hitGrid.sub(vec2(1, 1)));
      const snapped = clampedIdx.add(0.5).div(hitGrid);
      return session.sampleSignalLevel(SSR_HIT_BUFFER_SIGNAL, snapped, 0);
    };
    const sampleHitNearest = (coord: TslNode): TslNode =>
      sampleHitAtTexel(floor(coord.mul(hitGrid)));

    // 2x2 hit-validity & hit-distance-aware bilateral upsample of `refl:HitBuffer`
    // at `uv()` so smooth mirrors (`roughness < 0.08`) reflect full-res contours.
    const sampleHitBilateralCenter = (): TslNode => {
      const fCoord = uv().mul(hitGrid).sub(0.5);
      const baseIdx = floor(fCoord);
      const frac = clamp(fCoord.sub(baseIdx), vec2(0, 0), vec2(1, 1));
      const h00 = sampleHitAtTexel(baseIdx);
      const h10 = sampleHitAtTexel(baseIdx.add(vec2(1, 0)));
      const h01 = sampleHitAtTexel(baseIdx.add(vec2(0, 1)));
      const h11 = sampleHitAtTexel(baseIdx.add(vec2(1, 1)));

      const uv00 = clamp(baseIdx.add(0.5).mul(invHitGrid), vec2(0.001), vec2(0.999));
      const uv10 = clamp(baseIdx.add(vec2(1.5, 0.5)).mul(invHitGrid), vec2(0.001), vec2(0.999));
      const uv01 = clamp(baseIdx.add(vec2(0.5, 1.5)).mul(invHitGrid), vec2(0.001), vec2(0.999));
      const uv11 = clamp(baseIdx.add(vec2(1.5, 1.5)).mul(invHitGrid), vec2(0.001), vec2(0.999));

      const geomWeight = (tapUV: TslNode): TslNode => {
        const tapN = session.decodeGBufferNormal(tapUV);
        const tapZ = session.viewPositionAt(tapUV).z;
        const nw = pow(max(dot(n, tapN), float(0)), 8);
        // Flat-top relative-depth plateau (< 1.5% depth delta -> weight 1.0) so
        // sloped mirror floors stay completely ripple-free while true silhouettes cut sharply.
        const relDz = abs(tapZ.sub(cVp.z)).div(max(cVp.z, float(0.25)));
        const dw = clamp(float(1).sub(max(relDz.sub(0.015), float(0)).mul(25)), 0, 1);
        return nw.mul(dw);
      };

      const b00 = float(1).sub(frac.x).mul(float(1).sub(frac.y)).mul(geomWeight(uv00));
      const b10 = frac.x.mul(float(1).sub(frac.y)).mul(geomWeight(uv10));
      const b01 = float(1).sub(frac.x).mul(frac.y).mul(geomWeight(uv01));
      const b11 = frac.x.mul(frac.y).mul(geomWeight(uv11));

      // Anchor distance on the nearest valid tap so foreground/background hits never blend UVs.
      const nearestHit = sampleHitNearest(uv());
      const refDist = nearestHit.b;
      const distTol = max(refDist.mul(0.18), float(0.25));
      const validHit = (h: TslNode): TslNode => {
        const hasHit = step(0.05, h.a);
        const distAgree = step(abs(h.b.sub(refDist)), distTol);
        return hasHit.mul(mix(float(1), distAgree, step(0.05, nearestHit.a)));
      };

      const w00 = b00.mul(validHit(h00));
      const w10 = b10.mul(validHit(h10));
      const w01 = b01.mul(validHit(h01));
      const w11 = b11.mul(validHit(h11));
      const hitWSum = w00.add(w10).add(w01).add(w11);
      const geomWSum = max(b00.add(b10).add(b01).add(b11), float(1e-4));

      const blendedUV = h00.rg.mul(w00).add(h10.rg.mul(w10)).add(h01.rg.mul(w01)).add(h11.rg.mul(w11))
        .div(max(hitWSum, float(1e-4)));
      const blendedDist = h00.b.mul(w00).add(h10.b.mul(w10)).add(h01.b.mul(w01)).add(h11.b.mul(w11))
        .div(max(hitWSum, float(1e-4)));
      // Smoothly anti-alias confidence across 2x2 valid/miss silhouettes (never corrupting UV!).
      const blendedConf = h00.a.mul(b00).add(h10.a.mul(b10)).add(h01.a.mul(b01)).add(h11.a.mul(b11))
        .div(geomWSum);

      const useBlended = step(1e-4, hitWSum);
      return vec4(
        mix(nearestHit.rg, blendedUV, useBlended),
        mix(nearestHit.b, blendedDist, useBlended),
        mix(nearestHit.a, blendedConf, useBlended),
      );
    };

    // §8.4 REBLUR-lite: Hit-distance-guided spatial kernel scaling.
    // Pre-read center hit distance so contact reflections (`hitDistance → 0`)
    // collapse spatial reuse toward 0 px and stay crisp even on glossy floors.
    const centerHitPre = sampleHitBilateralCenter();
    const spatialSpread = hitDistanceFilterRadiusTsl(centerHitPre.b, roughness, 2.5);

    let spatialColor = vec3(0);
    let spatialConf = float(0);
    let spatialHitDist = float(0);
    let hitDistWeight = float(0);
    let spatialWeightSum = float(0);

    let m1 = vec3(0);
    let m2 = vec3(0);
    let confM1 = float(0);
    let confM2 = float(0);

    let centerHitUV = vec2(0.5, 0.5);
    let centerConf = float(0);
    let minNormalDot = float(1);

    for (let i = 0; i < NEIGHBOR_OFFSETS.length; i += 1) {
      const [ox, oy] = NEIGHBOR_OFFSETS[i]!;
      const isCenter = i === 0;
      const varianceUV = clamp(
        uv().add(vec2(ox, oy).mul(texel)),
        vec2(0.001),
        vec2(0.999),
      );
      const spatialUV = isCenter
        ? uv()
        : clamp(
            uv().add(vec2(ox, oy).mul(texel).mul(spatialSpread)),
            vec2(0.001),
            vec2(0.999),
          );

      // Variance neighborhood uses the smooth bilateral center hit at i === 0 and
      // discrete nearest hits for the 8 surrounding taps.
      const vHit = isCenter ? centerHitPre : sampleHitNearest(varianceUV);
      const vConf = clamp(vHit.a, 0, 1);
      const vSrc = session.sampleSignalLevel('ReflectionSourceHDR', clamp(vHit.rg, vec2(0.001), vec2(0.999)), 0).rgb;
      const vSpec = vSrc.mul(fresnel).mul(uniforms.ssrStrength).mul(vConf);
      const ycc = rgbToYCoCgTsl(vSpec);
      m1 = m1.add(ycc);
      m2 = m2.add(ycc.mul(ycc));
      confM1 = confM1.add(vConf);
      confM2 = confM2.add(vConf.mul(vConf));

      if (isCenter) {
        centerHitUV = clamp(vHit.rg, vec2(0.001), vec2(0.999));
        centerConf = vConf;
        const w0 = float(2.0);
        spatialColor = spatialColor.add(vSpec.mul(w0));
        spatialConf = spatialConf.add(vConf.mul(w0));
        const hitMask0 = step(0.01, vConf);
        spatialHitDist = spatialHitDist.add(vHit.b.mul(w0).mul(hitMask0));
        hitDistWeight = hitDistWeight.add(w0.mul(hitMask0));
        spatialWeightSum = spatialWeightSum.add(w0);
      } else {
        const adjN = session.decodeGBufferNormal(varianceUV);
        minNormalDot = min(minNormalDot, max(dot(n, adjN), float(0)));
        const sHit = sampleHitNearest(spatialUV);
        const sConf = clamp(sHit.a, 0, 1);
        const sSrc = session.sampleSignalLevel('ReflectionSourceHDR', clamp(sHit.rg, vec2(0.001), vec2(0.999)), 0).rgb;
        const sSpec = sSrc.mul(fresnel).mul(uniforms.ssrStrength).mul(sConf);
        const tapN = session.decodeGBufferNormal(spatialUV);
        const tapDepth = session.viewPositionAt(spatialUV).normDepth;
        const normalW = pow(max(dot(n, tapN), float(0)), 8);
        const depthW = clamp(float(1).sub(abs(tapDepth.sub(centerDepth)).mul(60)), 0, 1);
        const roughGate = step(0.08, roughness);
        const w = normalW.mul(depthW).mul(roughGate);
        spatialColor = spatialColor.add(sSpec.mul(w));
        spatialConf = spatialConf.add(sConf.mul(w));
        const hitMask = step(0.01, sConf);
        spatialHitDist = spatialHitDist.add(sHit.b.mul(w).mul(hitMask));
        hitDistWeight = hitDistWeight.add(w.mul(hitMask));
        spatialWeightSum = spatialWeightSum.add(w);
      }
    }

    const invW = float(1).div(max(spatialWeightSum, float(1e-4)));
    const currentRGB = spatialColor.mul(invW).mul(geometryMask);
    const currentConf = clamp(spatialConf.mul(invW), 0, 1).mul(geometryMask);
    const resolvedHitDist = spatialHitDist.div(max(hitDistWeight, float(1e-4)));

    // --- Virtual reflected-point reprojection -----------------------------
    // Stachowiak 2015 curvature attenuation: flat mirrors (`minNormalDot ~ 1`)
    // place the virtual image at `dSurf + hitDist`, whereas strongly curved
    // convex spheres (`minNormalDot < 0.994`) focus the virtual image near
    // `R / 2 << hitDist` right behind the surface (`flatness -> 0`).
    const surfaceVelocity = session.sampleSignalLevel('VelocityBuffer', uv(), 0).rg;
    const surfacePrevUV = uv().sub(surfaceVelocity);

    const flatness = clamp(minNormalDot.sub(0.992).div(0.006), 0, 1);
    const dSurf = max(origin.length(), float(0.05));
    const dVirtual = dSurf.add(max(resolvedHitDist, float(0)).mul(flatness));
    const virtualPos = vec4(viewDir.mul(dVirtual), 1);
    const prevClip = dotMatrixRows(f.prevRows, virtualPos);
    const safeW = mix(float(0.0001), prevClip.w, step(float(0.0001), abs(prevClip.w)));
    const prevNdc = prevClip.xyz.div(safeW);
    const rawVirtualUV = vec2(prevNdc.x.mul(0.5).add(0.5), float(0.5).sub(prevNdc.y.mul(0.5)));
    const hitG3 = session.gbufferSample(3, centerHitUV);
    const hitObjMotion = hitG3.rg;
    const virtualPrevUV = rawVirtualUV.sub(hitObjMotion);

    const useVirtual = step(0.15, centerConf)
      .mul(step(float(0.001), prevClip.w))
      .mul(uniforms.virtualReprojectOn);
    const reprojUV = mix(surfacePrevUV, virtualPrevUV, useVirtual);
    const inBounds = step(0, reprojUV.x).mul(step(reprojUV.x, 1))
      .mul(step(0, reprojUV.y)).mul(step(reprojUV.y, 1));

    // --- YCoCg 3x3 variance clipping --------------------------------------
    const inv9 = float(1 / 9);
    const mu = m1.mul(inv9);
    const rawSigma = sqrt(max(m2.mul(inv9).sub(mu.mul(mu)), vec3(1e-8)));
    // Small Weber floor stabilizes sub-pixel TAA jitter on thin specular rims
    // while still clamping >98% of bright-over-dark disocclusion ghosts in 1 frame.
    const weberFloor = vec3(
      abs(mu.x).mul(0.12).add(0.005),
      abs(mu.y).mul(0.12).add(0.003),
      abs(mu.z).mul(0.12).add(0.003),
    );
    const sigma = max(rawSigma, weberFloor);
    const gamma = mix(float(0.75), float(1.85), clamp(roughness, 0, 1));

    // Validate virtual reprojection target: if the reprojected pixel had a
    // different surface normal or large depth jump (e.g. an occluding foreground
    // sphere in the previous frame), discard the occluded history sample!
    const clampedReprojUV = clamp(reprojUV, vec2(0.001), vec2(0.999));
    const reprojN = session.decodeGBufferNormal(clampedReprojUV);
    const reprojDepth = session.viewPositionAt(clampedReprojUV).normDepth;
    const reprojGeomOk = step(float(0.94), max(dot(n, reprojN), float(0)))
      .mul(clamp(float(1).sub(abs(reprojDepth.sub(centerDepth)).mul(18)), 0, 1));

    const historySample = session.sampleSignalLevel(SPECULAR_HISTORY_SIGNAL, clampedReprojUV, 0);
    const clippedHistRGB = clipYCoCgTowardsMeanTsl(historySample.rgb, mu, sigma, gamma);

    const confMean = confM1.mul(inv9);
    const confStd = sqrt(max(confM2.mul(inv9).sub(confMean.mul(confMean)), float(1e-8)));
    const confExt = max(confStd.mul(gamma), float(0.02));
    const clippedHistConf = clamp(
      historySample.a,
      max(confMean.sub(confExt), float(0)),
      min(confMean.add(confExt), float(1)),
    );

    // Reduce blend weight under virtual UV motion, and damp strongly on curved
    // glossy surfaces (`flatness < 1`, e.g. BRDF spheres) during camera motion
    // where reflected highlights slide faster than surface velocity.
    const motionLen = uv().sub(reprojUV).length();
    const surfSpeed = surfaceVelocity.length();
    const curvedMovingDamp = mix(
      clamp(float(1).sub(surfSpeed.mul(65)), 0.08, 1),
      float(1),
      flatness,
    );
    const motionDamp = clamp(float(1).sub(motionLen.mul(3.5)), 0.25, 1).mul(curvedMovingDamp);
    // §8.4 REBLUR-lite dual fast/slow anti-lag on specular radiance: drops stale
    // mirror highlights faster when the reflected light or object moves abruptly.
    const specLumaCur = dot(currentRGB, vec3(0.2126, 0.7152, 0.0722));
    const specLumaHist = dot(clippedHistRGB, vec3(0.2126, 0.7152, 0.0722));
    const specAntiLag = reblurAntiLagFactorTsl(specLumaCur, specLumaHist, 0.12, 0.35);
    const antiLagDamp = float(1).sub(specAntiLag.mul(0.55));
    const wHist = clamp(
      uniforms.specHistoryAlpha
        .mul(uniforms.specHistoryValid)
        .mul(inBounds)
        .mul(reprojGeomOk)
        .mul(motionDamp)
        .mul(antiLagDamp)
        .mul(geometryMask),
      0,
      0.95,
    );

    const outRGB = mix(currentRGB, clippedHistRGB, wHist).mul(geometryMask);
    const outConf = clamp(mix(currentConf, clippedHistConf, wHist), 0, 1).mul(geometryMask);
    return max(vec4(outRGB, outConf), vec4(0));
  })();
}
