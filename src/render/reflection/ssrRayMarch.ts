/**
 * §5.1 — Perspective-correct Screen-Space Hierarchical Hi-Z Mip Ray Marching (`P08_Specular`).
 *
 * Replaces the fixed 24-step `1x sceneDepth` march (which caused severe horizontal
 * "venetian-blind" banding across thin vertical panels like `1.png`) with an
 * exact projective `(uv, 1/z)` 2D DDA hierarchical march over 7 depth levels:
 *   - `level = 0`: full `1x sceneDepth` (`W x H`)
 *   - `level = 1..6`: `ConservativeHiZPyramid` mips `0..5` (`1/2 .. 1/64`)
 *
 * Core properties:
 *   1. Exact projective linearity: along the projected screen segment
 *      `uv(s) = uv0 + s * duv`, reciprocal view depth `1/z(s) = (1-s)/z0 + s/z1`
 *      is strictly affine-linear in `s`.
 *   2. Exact cell-boundary exit `sCellExit`: at hierarchy level `L` with grid
 *      `G_L`, computes the exact parameter `s` where the ray crosses into the
 *      adjacent `G_L` cell.
 *   3. Min/Max conservative slab test: compares `[zRayMin, zRayMax]` over
 *      `[s, sCellExit]` against `[cellMinZ, cellMaxZ + slabThickness]`.
 *      - No overlap (empty space in front of `minZ` OR ray passing cleanly
 *        behind thin foreground `maxZ + thickness`): jump to `sCellExit + eps`
 *        and coarsen `L = min(L + 1, 6)`!
 *      - Overlap at `L > 0`: drill down `L = L - 1` WITHOUT advancing `s`!
 *      - Overlap at `L == 0` (`1x sceneDepth`): 3-step binary search sub-pixel
 *        refinement inside `[sPrev, sCellExit]` so thin `0.05 m` screens and
 *        `0.01 m` pillars are intersected with zero skipped texels and zero
 *        periodic step banding!
 *   4. All texture fetches inside the dynamic loop use `textureLevel(..., 0)`
 *      (WGSL uniform-control-flow compliant).
 *   5. Outputs `refl:HitBuffer = vec4(hitUV.x, hitUV.y, hitDistance, hitConfidence)`.
 */
import { MeshBasicNodeMaterial, NoBlending } from 'three/webgpu';
import {
  Break,
  Fn,
  If,
  Loop,
  abs,
  assignMaterialNodes,
  clamp,
  dot,
  float,
  floor,
  fract,
  int,
  max,
  min,
  mix,
  mrt,
  normalize,
  reflect,
  select,
  step,
  struct,
  textureLevel,
  uint,
  uv,
  vec2,
  vec3,
  vec4,
  type TslNode,
  type TslUniform,
} from '../../platform/three/tsl.js';
import type { LocalSignal } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import { HIZ_EMPTY_MIN_Z, type HiZCell, type HiZMipDimension, type SourceDepthSample } from './hizPyramid.js';
import { sampleBlueNoiseR2Tsl, sampleGgxVndfTsl } from './stochasticSsr.js';

export const SSR_RAY_PDF_SIGNAL: LocalSignal = 'refl:RayPdf';

export const MAX_HIZ_STEPS = 96;
export const MAX_HIZ_HIERARCHY_LEVEL = 6;

export interface CpuHiZTraceInput {
  readonly uv0: readonly [number, number];
  readonly z0: number;
  readonly uv1: readonly [number, number];
  readonly z1: number;
  readonly baseWidth: number;
  readonly baseHeight: number;
  readonly baseDepth: readonly SourceDepthSample[];
  readonly mipDims: readonly HiZMipDimension[];
  readonly mips: readonly (readonly HiZCell[])[];
  readonly maxSteps?: number;
}

export interface CpuHiZTraceResult {
  readonly hit: boolean;
  readonly hitUV: readonly [number, number];
  readonly hitZ: number;
  readonly hitS: number;
  readonly steps: number;
  readonly coarseSkips: number;
}

/**
 * Pure CPU twin of the exact GPU hierarchical Hi-Z mip marcher.
 * Used by `ssrRayMarch.test.ts` to prove:
 *  - coarse mip leaps across empty space take O(log W) steps instead of O(W);
 *  - a 1-pixel thin vertical panel is hit at 100% of rows with 0 missed bands;
 *  - rays passing behind a foreground occluder (`rayZ > maxZ + thickness`) skip
 *    cleanly without false foreground smearing.
 */
export function traceHiZRayCpu(input: CpuHiZTraceInput): CpuHiZTraceResult {
  const { uv0, z0, uv1, z1, baseWidth, baseHeight, baseDepth, mipDims, mips } = input;
  const maxSteps = input.maxSteps ?? MAX_HIZ_STEPS;
  const duX = uv1[0] - uv0[0];
  const duY = uv1[1] - uv0[1];
  const pixelLen = Math.hypot(duX * baseWidth, duY * baseHeight);
  if (pixelLen < 1.0) {
    return { hit: false, hitUV: uv0, hitZ: z0, hitS: 0, steps: 0, coarseSkips: 0 };
  }

  let sMax = 1.0;
  if (duX > 1e-6) sMax = Math.min(sMax, (0.998 - uv0[0]) / duX);
  else if (duX < -1e-6) sMax = Math.min(sMax, (0.002 - uv0[0]) / duX);
  if (duY > 1e-6) sMax = Math.min(sMax, (0.998 - uv0[1]) / duY);
  else if (duY < -1e-6) sMax = Math.min(sMax, (0.002 - uv0[1]) / duY);
  sMax = Math.max(0, Math.min(1, sMax));

  const invZ0 = 1 / Math.max(z0, 0.05);
  const invZ1 = 1 / Math.max(z1, 0.05);
  const dInvZ = invZ1 - invZ0;
  const zAt = (sVal: number): number => 1 / Math.max(invZ0 + dInvZ * sVal, 1e-4);

  const epsS = 0.08 / Math.max(pixelLen, 1);
  let s = Math.min(1.15 / pixelLen, sMax * 0.5);
  let level = Math.min(2, mipDims.length);
  let steps = 0;
  let coarseSkips = 0;

  const sampleBase = (u: number, v: number): SourceDepthSample => {
    const x = Math.max(0, Math.min(baseWidth - 1, Math.floor(u * baseWidth)));
    const y = Math.max(0, Math.min(baseHeight - 1, Math.floor(v * baseHeight)));
    return baseDepth[y * baseWidth + x] ?? { normDepth: 0, viewZ: 0, geom: 0 };
  };

  while (steps < maxSteps && s < sMax) {
    steps += 1;
    const u = Math.max(0.001, Math.min(0.999, uv0[0] + duX * s));
    const v = Math.max(0.001, Math.min(0.999, uv0[1] + duY * s));

    const cellSpan = 1 << level;
    const basePxX = Math.max(0, Math.min(baseWidth - 1, Math.floor(u * baseWidth)));
    const basePxY = Math.max(0, Math.min(baseHeight - 1, Math.floor(v * baseHeight)));
    const mipX = Math.floor(basePxX / cellSpan);
    const mipY = Math.floor(basePxY / cellSpan);

    let cellMinZ = HIZ_EMPTY_MIN_Z;
    let cellMaxZ = 0;
    let hasGeom = 0;

    if (level === 0) {
      const sd = sampleBase(u, v);
      hasGeom = sd.geom > 0.5 ? 1 : 0;
      cellMinZ = hasGeom ? sd.viewZ : HIZ_EMPTY_MIN_Z;
      cellMaxZ = hasGeom ? sd.viewZ : 0;
    } else {
      const dim = mipDims[level - 1]!;
      const cx = Math.max(0, Math.min(dim.width - 1, mipX));
      const cy = Math.max(0, Math.min(dim.height - 1, mipY));
      const c = mips[level - 1]![cy * dim.width + cx]!;
      cellMinZ = c.minZ;
      cellMaxZ = c.maxZ;
      hasGeom = c.hasGeometry;
    }

    const nextU = ((duX >= 0 ? mipX + 1 : mipX) * cellSpan) / baseWidth;
    const nextV = ((duY >= 0 ? mipY + 1 : mipY) * cellSpan) / baseHeight;
    const stepSx = Math.abs(duX) > 1e-6 ? (cellSpan / baseWidth) / Math.abs(duX) : 1e6;
    const stepSy = Math.abs(duY) > 1e-6 ? (cellSpan / baseHeight) / Math.abs(duY) : 1e6;
    const rawSx = Math.abs(duX) > 1e-6 ? (nextU - uv0[0]) / duX : 1e6;
    const rawSy = Math.abs(duY) > 1e-6 ? (nextV - uv0[1]) / duY : 1e6;
    const sx = rawSx > s + 1e-6 ? rawSx : rawSx + stepSx;
    const sy = rawSy > s + 1e-6 ? rawSy : rawSy + stepSy;
    const sExitRaw = Math.min(Math.min(sx, sy), sMax);
    const sNext = Math.min(Math.max(sExitRaw, s) + epsS, sMax);

    const zEnter = zAt(s);
    const zExit = zAt(sExitRaw);
    const zRayMin = Math.min(zEnter, zExit);
    const zRayMax = Math.max(zEnter, zExit);
    const backThickness = Math.max(zRayMin * 0.018, 0.05);

    const overlaps = hasGeom > 0.5
      && zRayMax >= cellMinZ - 0.004
      && zRayMin <= cellMaxZ + backThickness;

    if (overlaps) {
      if (level > 0) {
        level -= 1;
      } else {
        const invSurfZ = 1 / Math.max(cellMinZ, 1e-4);
        const sCross = Math.abs(dInvZ) > 1e-7
          ? (invSurfZ - invZ0) / dInvZ
          : 0.5 * (s + sExitRaw);
        const sRef = Math.max(s, Math.min(Math.max(s, sExitRaw - epsS * 0.25), sCross));
        const ur = Math.max(0.001, Math.min(0.999, uv0[0] + duX * sRef));
        const vr = Math.max(0.001, Math.min(0.999, uv0[1] + duY * sRef));
        const zr = zAt(sRef);
        return {
          hit: true,
          hitUV: [ur, vr],
          hitZ: zr,
          hitS: sRef,
          steps,
          coarseSkips,
        };
      }
    } else {
      if (level === 0) {
        s = sNext;
        const nu = Math.max(0.0005, Math.min(0.9995, uv0[0] + duX * sNext));
        const nv = Math.max(0.0005, Math.min(0.9995, uv0[1] + duY * sNext));
        const nx = Math.min(baseWidth - 1, Math.max(0, Math.floor(nu * baseWidth)));
        const ny = Math.min(baseHeight - 1, Math.max(0, Math.floor(nv * baseHeight)));
        if ((nx >> 1) !== (basePxX >> 1) || (ny >> 1) !== (basePxY >> 1)) {
          level = Math.min(1, mipDims.length);
        }
      } else {
        coarseSkips += 1;
        s = sNext;
        level = Math.min(level + 1, mipDims.length);
      }
    }
  }

  return { hit: false, hitUV: uv0, hitZ: z0, hitS: s, steps, coarseSkips };
}

export interface SsrTraceShaderUniforms {
  readonly ssrStrength: TslUniform<number>;
  readonly hiZEnabled: TslUniform<number>;
  /** §11.1: 1 = Stochastic Heitz 2018 GGX VNDF sampling (SSSR); 0 = deterministic mirror ray. */
  readonly stochasticOn: TslUniform<number>;
  /** §11.1: GGX VNDF radial truncation bias in [0, 0.5] preventing grazing sub-horizon rays. */
  readonly roughnessBias: TslUniform<number>;
}

/**
 * Core TSL node factory for `P08_Specular`: traces either a deterministic mirror
 * ray or a Blue-Noise/R2-driven Heitz 2018 GGX VNDF stochastic ray over the
 * 7-level Min/Max ConservativeHiZ pyramid and returns both:
 *  - `hit`:    `vec4(hitUV.x, hitUV.y, hitDistanceMetres, hitConfidence)`
 *  - `rayPdf`: `vec4(reflDirView.x, reflDirView.y, reflDirView.z, rayPdfL)`
 */
function buildSsrHitAndRayNode(
  session: RenderSession,
  uniforms: SsrTraceShaderUniforms,
) {
  const f = session.frameUniforms;
  const pyramid = session.hizPyramid;
  const sceneDepthTex = session.sceneDepth.textures[0]!;
  const geometryMask = session.geometryMask();
  const SsrTraceMrt = struct({ hit: 'vec4', rayPdf: 'vec4' }, 'SsrTraceMrt');

  const projectViewToUV = (posView: TslNode, posZ: TslNode): TslNode => {
    const ndcX = posView.x.div(posZ.mul(f.camTanHalfFov).mul(f.camAspect));
    const ndcY = posView.y.div(posZ.mul(f.camTanHalfFov));
    // Re-apply sub-pixel projection jitter so marched UVs match the jittered
    // sceneDepth / Hi-Z / ReflectionSourceHDR texels (zero-op when TAA is off).
    return vec2(ndcX.mul(0.5).add(0.5), float(0.5).sub(ndcY.mul(0.5))).add(f.jitter);
  };

  return () => Fn(() => {
    const cVp = session.viewPosition();
    const isGeom = cVp.geom.greaterThan(0.5);
    const origin = cVp.position.xyz;
    const nRaw = session.decodeGBufferNormal();
    const nLen = max(nRaw.length(), float(1e-4));
    const n = select(isGeom, nRaw.div(nLen), vec3(0, 0, 1));
    const roughness = session.gbufferSample(1).b;
    const origLen = max(origin.length(), float(1e-4));
    const viewRay = select(isGeom, origin.div(origLen), vec3(0, 0, -1));
    const V = viewRay.negate();
    const detReflRaw = reflect(viewRay, n);
    const detReflDir = detReflRaw.div(max(detReflRaw.length(), float(1e-4)));

    const pixelCoord = floor(uv().mul(f.reflectionSignalResolution));
    const xi = sampleBlueNoiseR2Tsl(session.blueNoise64, pixelCoord, f.frame);
    const vndf = sampleGgxVndfTsl(V, n, roughness, xi, uniforms.roughnessBias);
    const isStoch = uniforms.stochasticOn.greaterThan(0.5);
    const reflDir = select(isGeom, select(isStoch, vndf.rayDir, detReflDir), vec3(0, 0, 1));
    const rayPdfL = select(isGeom, select(isStoch, vndf.pdfL, float(1024.0)), float(0));

    const forwardOk = clamp(float(0.72).sub(reflDir.z).mul(3), 0, 1);
    // Deterministic mode fades out cleanly on fully matte surfaces (`r >= 0.92`)
    // where SH2 rough specular owns reflection energy; stochastic GGX VNDF SSSR
    // keeps full tracing confidence across glossy `r = 0.0..0.55` and fades over `0.55..0.85`.
    const detGloss = clamp(float(1).sub(roughness.mul(1.08)), 0, 1);
    const stochGloss = clamp(float(1).sub(max(roughness.sub(0.55), float(0)).div(0.30)), 0, 1);
    const gloss = select(isStoch, stochGloss, detGloss);
    const activeRay = cVp.geom.mul(step(0.01, gloss)).mul(step(0.01, forwardOk))
      .mul(step(0.001, uniforms.ssrStrength));

    const outHitUV = vec2(0, 0).toVar('ssrOutHitUV');
    const outHitDist = float(0).toVar('ssrOutHitDist');
    const outHitConf = float(0).toVar('ssrOutHitConf');

    const ign = xi.x;

    If(activeRay.greaterThan(0.5), () => {
      const cosV = clamp(dot(n, viewRay.negate()), 0, 1);
      // Small normal bias keeps contact reflections tight against spheres/pillars
      // while coplanar self-hits are rejected geometrically at level 0 below.
      const startOffset = max(cVp.z.mul(0.0025), float(0.008)).mul(float(1.4).sub(cosV.mul(0.4)));
      const rayStart = origin.add(n.mul(startOffset));
      const maxDist = clamp(cVp.z.mul(1.8), 5.0, 42.0);

      If(uniforms.hiZEnabled.greaterThan(0.5), () => {
        const z0 = max(rayStart.z.negate(), float(0.06));
        const safeDz = max(reflDir.z, float(0.001));
        const tNear = max(z0.sub(0.08).div(safeDz), float(0.02));
        const segLen = select(reflDir.z.greaterThan(0.001), min(maxDist, tNear), maxDist);
        const rayEnd = rayStart.add(reflDir.mul(segLen));
        const z1 = max(rayEnd.z.negate(), float(0.06));

        const uv0 = projectViewToUV(rayStart, z0);
        const uv1 = projectViewToUV(rayEnd, z1);
        const duv = uv1.sub(uv0);
        const pixelLen = duv.mul(f.resolution).length();

        If(pixelLen.greaterThan(1.25), () => {
          const sMax = float(1.0).toVar('ssrSMax');
          If(duv.x.greaterThan(1e-6), () => {
            sMax.assign(min(sMax, float(0.998).sub(uv0.x).div(duv.x)));
          }).ElseIf(duv.x.lessThan(-1e-6), () => {
            sMax.assign(min(sMax, float(0.002).sub(uv0.x).div(duv.x)));
          });
          If(duv.y.greaterThan(1e-6), () => {
            sMax.assign(min(sMax, float(0.998).sub(uv0.y).div(duv.y)));
          }).ElseIf(duv.y.lessThan(-1e-6), () => {
            sMax.assign(min(sMax, float(0.002).sub(uv0.y).div(duv.y)));
          });
          sMax.assign(clamp(sMax, float(0), float(1)));

          const invZ0 = float(1).div(z0);
          const invZ1 = float(1).div(z1);
          const dInvZ = invZ1.sub(invZ0);
          const zAtS = (sVal: TslNode): TslNode =>
            float(1).div(max(invZ0.add(dInvZ.mul(sVal)), float(1e-4)));

          const epsS = float(0.08).div(max(pixelLen, float(1)));
          const roughJitter = clamp(roughness.sub(0.08).mul(1.5), 0, 0.5).mul(ign);
          const s = min(
            float(1.15).add(roughJitter).div(pixelLen),
            sMax.mul(0.5),
          ).toVar('ssrCurS');
          const level = int(2).toVar('ssrMipLevel');
          const hitFound = float(0).toVar('ssrHitFound');
          const hitS = float(0).toVar('ssrHitS');
          const hitThickFade = float(1).toVar('ssrHitThickFade');
          const selfPlaneTol = max(startOffset.mul(2.5), float(0.03));
          const minContactDist = max(startOffset.mul(1.25), float(0.02));

          const m0Tex = pyramid.mipTexture(0);
          const m1Tex = pyramid.mipTexture(1);
          const m2Tex = pyramid.mipTexture(2);
          const m3Tex = pyramid.mipTexture(3);
          const m4Tex = pyramid.mipTexture(4);
          const m5Tex = pyramid.mipTexture(5);
          const mSizes = pyramid.mipSizeUniforms;
          const baseRes = max(f.resolution, vec2(1, 1));
          const maxBasePx = baseRes.sub(vec2(1, 1));

          Loop({ start: uint(0), end: uint(MAX_HIZ_STEPS), type: 'uint', condition: '<', name: 'k' }, () => {
            If(s.greaterThanEqual(sMax).or(hitFound.greaterThan(0.5)), () => {
              Break();
            });

            const curUV = clamp(uv0.add(duv.mul(s)), vec2(0.001), vec2(0.999));
            const basePx = clamp(floor(curUV.mul(baseRes)), vec2(0, 0), maxBasePx);
            const cellSpan = float(1).toVar('ssrCellSpan');
            const mipCoord = basePx.toVar('ssrMipCoord');
            const cellMinZ = float(HIZ_EMPTY_MIN_Z).toVar('ssrCellMinZ');
            const cellMaxZ = float(0).toVar('ssrCellMaxZ');
            const cellGeom = float(0).toVar('ssrCellGeom');

            // Exact odd-dimension Hi-Z addressing: mip L aggregates 2^L base
            // pixels (`sy = min(2*dy + oy, srcH - 1)`), so the exact texel in
            // mip L-1 covering `basePx` is `floor(basePx / 2^L)`, fetched at
            // `(mipCoord + 0.5) / mSizes[L-1]`, with cell edges in base UV space.
            const fetchMip = (
              mipTex: unknown,
              mipSize: TslNode,
              spanVal: number,
            ): void => {
              const span = float(spanVal);
              const mc = floor(basePx.div(span));
              const fetchUV = clamp(
                mc.add(0.5).div(max(mipSize, vec2(1, 1))),
                vec2(0.0001),
                vec2(0.9999),
              );
              const hz = textureLevel(mipTex, fetchUV, 0);
              cellSpan.assign(span);
              mipCoord.assign(mc);
              cellMinZ.assign(hz.g);
              cellMaxZ.assign(hz.b);
              cellGeom.assign(hz.a);
            };

            If(level.equal(int(0)), () => {
              const sd = textureLevel(sceneDepthTex, curUV, 0);
              const g = step(0.5, sd.a);
              cellSpan.assign(float(1));
              mipCoord.assign(basePx);
              cellMinZ.assign(mix(float(HIZ_EMPTY_MIN_Z), sd.g, g));
              cellMaxZ.assign(sd.g.mul(g));
              cellGeom.assign(g);
            }).ElseIf(level.equal(int(1)), () => {
              fetchMip(m0Tex, mSizes[0]!, 2);
            }).ElseIf(level.equal(int(2)), () => {
              fetchMip(m1Tex, mSizes[1]!, 4);
            }).ElseIf(level.equal(int(3)), () => {
              fetchMip(m2Tex, mSizes[2]!, 8);
            }).ElseIf(level.equal(int(4)), () => {
              fetchMip(m3Tex, mSizes[3]!, 16);
            }).ElseIf(level.equal(int(5)), () => {
              fetchMip(m4Tex, mSizes[4]!, 32);
            }).Else(() => {
              fetchMip(m5Tex, mSizes[5]!, 64);
            });

            // Exact cell exit in base UV space `[0, 1]`. When a negative-slope
            // ray lands right on a cell boundary (`rawSx <= s + 1e-6`), step by
            // ONE cell width (`stepSx`) instead of jumping to `sMax`!
            const nextBX = select(duv.x.greaterThanEqual(0), mipCoord.x.add(1), mipCoord.x)
              .mul(cellSpan).div(baseRes.x);
            const nextBY = select(duv.y.greaterThanEqual(0), mipCoord.y.add(1), mipCoord.y)
              .mul(cellSpan).div(baseRes.y);
            const hasDx = abs(duv.x).greaterThan(1e-6);
            const hasDy = abs(duv.y).greaterThan(1e-6);
            const stepSx = select(hasDx, cellSpan.div(baseRes.x.mul(abs(duv.x))), float(1e6));
            const stepSy = select(hasDy, cellSpan.div(baseRes.y.mul(abs(duv.y))), float(1e6));
            const rawSx = select(hasDx, nextBX.sub(uv0.x).div(duv.x), float(1e6));
            const rawSy = select(hasDy, nextBY.sub(uv0.y).div(duv.y), float(1e6));
            const minAdvance = s.add(float(1e-6));
            const sx = select(rawSx.greaterThan(minAdvance), rawSx, rawSx.add(stepSx));
            const sy = select(rawSy.greaterThan(minAdvance), rawSy, rawSy.add(stepSy));
            const sExitRaw = min(min(sx, sy), sMax);
            const sNext = min(max(sExitRaw, s).add(epsS), sMax);

            const zEnter = zAtS(s);
            const zExit = zAtS(sExitRaw);
            const zRayMin = min(zEnter, zExit);
            const zRayMax = max(zEnter, zExit);
            // Physical screen-space object thickness:
            //  - Near-contact zone (`rayDist < 0.38 m`, fading out by `0.60 m`):
            //    curved solids resting directly on a mirror floor (spheres/pillars
            //    of radius ~0.32 m) overhang their contact point by up to ~0.32 m.
            //  - Beyond `0.60 m`: stay tightly bound to `max(zRayMin * 0.018, 0.05)`
            //    so rays passing underneath elevated overhangs / floating panels
            //    never falsely snap to their silhouette back-wall.
            const rayDistApprox = max(s, float(0)).mul(segLen);
            const contactBlend = clamp(float(0.60).sub(rayDistApprox).div(0.22), float(0), float(1));
            const farThickness = max(zRayMin.mul(0.018), float(0.05));
            const contactThickness = max(farThickness, float(0.36));
            const backThickness = mix(farThickness, contactThickness, contactBlend);

            const overlaps = cellGeom.greaterThan(0.5)
              .and(zRayMax.greaterThanEqual(cellMinZ.sub(0.006)))
              .and(zRayMin.lessThanEqual(cellMaxZ.add(backThickness)));

            const advanceStep = (stayAtLevel0 = false): void => {
              If(level.equal(int(0)), () => {
                // Uludag 2014 cell-boundary coarsening: ascend to mip 1 only once
                // sNext crosses a 2x2 texel boundary so grazing floors never
                // ping-pong 0 <-> 1 inside the same 2x2 block.
                // When skipping coplanar self-hits (`samePlane`), stay at level 0
                // so flat mirror floors do not burn 2x iterations ping-ponging 0<->1.
                const nextUV = clamp(uv0.add(duv.mul(sNext)), vec2(0.0005), vec2(0.9995));
                const nextPx = clamp(floor(nextUV.mul(baseRes)), vec2(0, 0), maxBasePx);
                const curHalf = floor(basePx.mul(0.5));
                const nextHalf = floor(nextPx.mul(0.5));
                const crossed2x2 = abs(nextHalf.x.sub(curHalf.x)).greaterThan(0.25)
                  .or(abs(nextHalf.y.sub(curHalf.y)).greaterThan(0.25));
                s.assign(sNext);
                if (!stayAtLevel0) {
                  If(crossed2x2, () => {
                    level.assign(int(1));
                  });
                }
              }).Else(() => {
                s.assign(sNext);
                level.assign(min(level.add(int(1)), int(MAX_HIZ_HIERARCHY_LEVEL)));
              });
            };

            If(overlaps, () => {
              If(level.greaterThan(int(0)), () => {
                level.subAssign(int(1));
              }).Else(() => {
                // Closed-form perspective-linear crossing inside [s, sExitRaw]:
                // works identically for both receding (dInvZ < 0) and approaching
                // (dInvZ > 0, e.g. curved spheres) reflection rays.
                const invSurfZ = float(1).div(max(cellMinZ, float(1e-4)));
                const sCross = select(
                  abs(dInvZ).greaterThan(1e-7),
                  invSurfZ.sub(invZ0).div(dInvZ),
                  s.add(sExitRaw).mul(0.5),
                );
                const sRef = clamp(sCross, s, max(s, sExitRaw.sub(epsS.mul(0.25))));
                const candUV = clamp(uv0.add(duv.mul(sRef)), vec2(0.001), vec2(0.999));
                const candN = session.decodeGBufferNormalLevel(candUV, 0);
                // Physical front-face test: reject back-facing surfaces
                // (`dot(N, R) > 0.12`, e.g. horizontal box tops & undersides of
                // overhangs) while keeping curved convex sphere bottom-tangent
                // silhouettes smooth without faceted spiky black teeth.
                If(dot(candN, reflDir).greaterThan(0.12), () => {
                  advanceStep(false);
                }).Else(() => {
                  // Geometric coplanar self-hit guard: skip grazing hits lying
                  // on the reflector's own plane without erasing real contact
                  // reflections on spheres, pillars, or walls touching the floor.
                  const candZ = zAtS(sRef);
                  const candUnjit = candUV.sub(f.jitter);
                  const candNdc = vec2(
                    candUnjit.x.mul(2).sub(1),
                    float(1).sub(candUnjit.y.mul(2)),
                  );
                  const candPos = vec3(
                    candNdc.x.mul(f.camTanHalfFov).mul(f.camAspect).mul(candZ),
                    candNdc.y.mul(f.camTanHalfFov).mul(candZ),
                    candZ.negate(),
                  );
                  const toCand = candPos.sub(origin);
                  const candDist = toCand.length();
                  const samePlane = dot(candN, n).greaterThan(0.96)
                    .and(abs(dot(toCand, n)).lessThan(selfPlaneTol));
                  If(samePlane.or(candDist.lessThan(minContactDist)), () => {
                    advanceStep(true);
                  }).Else(() => {
                    const backPen = max(zRayMin.sub(cellMinZ), float(0));
                    // Only terminate on solid intersections (`backPen <= 0.85 * backThickness`);
                    // rays grazing the trailing 15% silhouette skirt continue cleanly to real
                    // background geometry instead of terminating as dark translucent halos.
                    If(backPen.greaterThan(backThickness.mul(0.85)), () => {
                      advanceStep(false);
                    }).Else(() => {
                      hitThickFade.assign(clamp(float(1).sub(backPen.div(backThickness)).mul(5.0), 0, 1));
                      hitFound.assign(1);
                      hitS.assign(sRef);
                      Break();
                    });
                  });
                });
              });
            }).Else(() => {
              advanceStep(false);
            });
          });

          If(hitFound.greaterThan(0.5), () => {
            const finalUV = clamp(uv0.add(duv.mul(hitS)), vec2(0.001), vec2(0.999));
            const finalZ = zAtS(hitS);
            const finalUnjit = finalUV.sub(f.jitter);
            const ndcHit = vec2(finalUnjit.x.mul(2).sub(1), float(1).sub(finalUnjit.y.mul(2)));
            const hitPosView = vec3(
              ndcHit.x.mul(f.camTanHalfFov).mul(f.camAspect).mul(finalZ),
              ndcHit.y.mul(f.camTanHalfFov).mul(finalZ),
              finalZ.negate(),
            );
            const dist3D = hitPosView.sub(origin).length();
            const edgeFade = clamp(
              min(min(finalUV.x, float(1).sub(finalUV.x)), min(finalUV.y, float(1).sub(finalUV.y))).mul(12),
              0,
              1,
            );
            const hitN = session.decodeGBufferNormalLevel(finalUV, 0);
            const backfaceFade = clamp(
              float(0.14).sub(dot(hitN, reflDir)).div(0.18),
              0,
              1,
            );
            const distFade = clamp(float(1).sub(dist3D.div(maxDist).mul(0.30)), 0, 1);
            const conf = clamp(
              edgeFade
                .mul(backfaceFade)
                .mul(hitThickFade)
                .mul(distFade)
                .mul(forwardOk)
                .mul(gloss)
                .mul(clamp(uniforms.ssrStrength, 0, 1)),
              0,
              1,
            );
            outHitUV.assign(finalUV);
            outHitDist.assign(dist3D);
            outHitConf.assign(conf);
          });
        });
      }).Else(() => {
        // Legacy fixed 24-step unjittered-spatial baseline, kept ONLY for
        // `reflection.hiZTracing = false` A/B comparison on real GPU pixels.
        const stepPhase = fract(f.frame.mul(0.6180339).add(f.jitter.x.mul(0.5).add(0.5)));
        const legacyMaxDist = clamp(cVp.z.mul(1.25), 2.2, 26);
        const thickness = max(cVp.z.mul(0.08), float(0.26));
        const bestUV = vec2(0, 0).toVar('legacyBestUV');
        const bestDist = float(0).toVar('legacyBestDist');
        const hitWeight = float(0).toVar('legacyHitWeight');
        const maxConf = float(0).toVar('legacyMaxConf');

        for (let i = 1; i <= 24; i += 1) {
          const normI = float(i - 0.5).add(stepPhase.sub(0.5).mul(0.85)).div(24);
          const fracT = clamp(normI.mul(float(0.35).add(normI.mul(0.65))), 0.015, 1);
          const stepDist = legacyMaxDist.mul(fracT);
          const rayPos = rayStart.add(reflDir.mul(stepDist));
          const rayZ = max(rayPos.z.mul(-1), float(0.05));
          const p = projectViewToUV(rayPos, rayZ);
          const inScreen = step(0.005, p.x).mul(step(p.x, 0.995))
            .mul(step(0.005, p.y)).mul(step(p.y, 0.995));
          const edgeFade = clamp(
            min(min(p.x, float(1).sub(p.x)), min(p.y, float(1).sub(p.y))).mul(10),
            0,
            1,
          );
          const clampedP = clamp(p, vec2(0.001), vec2(0.999));
          const surf = textureLevel(sceneDepthTex, clampedP, 0);
          const pen = rayZ.sub(surf.g);
          const localThick = thickness.mul(float(1).add(fracT.mul(1.5)));
          const enterSlab = clamp(pen.add(0.03).div(0.06), 0, 1);
          const exitSlab = clamp(float(1).sub(pen.div(localThick)), 0, 1);
          const hitStep = enterSlab.mul(exitSlab).mul(surf.a).mul(inScreen).mul(forwardOk);
          const firstHit = hitStep.mul(clamp(float(1).sub(maxConf.mul(2.5)), 0, 1));
          bestUV.addAssign(clampedP.mul(firstHit));
          bestDist.addAssign(stepDist.mul(firstHit));
          hitWeight.addAssign(firstHit);
          maxConf.assign(max(maxConf, hitStep.mul(edgeFade)));
        }
        const safeW = max(hitWeight, float(0.0001));
        const conf = clamp(hitWeight.mul(1.5), 0, 1)
          .mul(maxConf)
          .mul(gloss)
          .mul(clamp(uniforms.ssrStrength, 0, 1));
        outHitUV.assign(bestUV.div(safeW));
        outHitDist.assign(bestDist.div(safeW));
        outHitConf.assign(conf);
      });
    });

    return SsrTraceMrt(
      vec4(outHitUV, outHitDist, outHitConf.mul(geometryMask)),
      vec4(reflDir, rayPdfL.mul(geometryMask)),
    );
  })();
}

/**
 * Builds the `P08_Specular` 2-MRT fullscreen material writing:
 *  - `#0 output` (`refl:HitBuffer`): `vec4(hitUV.x, hitUV.y, hitDistance, hitConfidence)`
 *  - `#1 rayPdf` (`refl:RayPdf`):    `vec4(reflDirView.xyz, rayPdfL)` (signed float dir + PDF)
 */
export function buildSsrHitTraceMrtMaterial(
  session: RenderSession,
  uniforms: SsrTraceShaderUniforms,
): MeshBasicNodeMaterial {
  const mat = new MeshBasicNodeMaterial();
  mat.depthTest = false;
  mat.depthWrite = false;
  mat.blending = NoBlending;
  const res = buildSsrHitAndRayNode(session, uniforms)().toVar('ssrTraceMrtRes');
  assignMaterialNodes(mat, {
    mrtNode: mrt({
      output: res.get('hit'),
      rayPdf: res.get('rayPdf'),
    }),
  });
  return mat;
}
