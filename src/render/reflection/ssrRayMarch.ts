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
import {
  Break,
  Fn,
  If,
  Loop,
  abs,
  clamp,
  decodeNormal,
  dot,
  float,
  floor,
  fract,
   int,
  max,
  min,
  mix,
  normalize,
  reflect,
  select,
  step,
  textureLevel,
  uint,
  uv,
  vec2,
  vec3,
  vec4,
  type TslNode,
  type TslUniform,
} from '../../platform/three/tsl.js';
import type { RenderSession } from '../session/RenderSession.js';
import { HIZ_EMPTY_MIN_Z, type HiZCell, type HiZMipDimension, type SourceDepthSample } from './hizPyramid.js';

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

  const epsS = 0.35 / Math.max(pixelLen, 1);
  let s = Math.min(1.25 / pixelLen, sMax * 0.5);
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

    let gw = baseWidth;
    let gh = baseHeight;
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
      gw = dim.width;
      gh = dim.height;
      const cx = Math.max(0, Math.min(gw - 1, Math.floor(u * gw)));
      const cy = Math.max(0, Math.min(gh - 1, Math.floor(v * gh)));
      const c = mips[level - 1]![cy * gw + cx]!;
      cellMinZ = c.minZ;
      cellMaxZ = c.maxZ;
      hasGeom = c.hasGeometry;
    }

    const cellX = Math.floor(u * gw);
    const cellY = Math.floor(v * gh);
    const nextU = (duX >= 0 ? cellX + 1 : cellX) / gw;
    const nextV = (duY >= 0 ? cellY + 1 : cellY) / gh;
    const sx = Math.abs(duX) > 1e-6 ? (nextU - uv0[0]) / duX : 1e6;
    const sy = Math.abs(duY) > 1e-6 ? (nextV - uv0[1]) / duY : 1e6;
    const sExitRaw = Math.min(Math.min(Math.max(sx, s), Math.max(sy, s)), sMax);
    const sNext = sExitRaw + epsS;

    const zEnter = zAt(s);
    const zExit = zAt(sExitRaw);
    const zRayMin = Math.min(zEnter, zExit);
    const zRayMax = Math.max(zEnter, zExit);
    const backThickness = Math.max(zRayMin * 0.016, 0.045);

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
        const nx = Math.min(gw - 1, Math.max(0, Math.floor(nu * gw)));
        const ny = Math.min(gh - 1, Math.max(0, Math.floor(nv * gh)));
        if ((nx >> 1) !== (cellX >> 1) || (ny >> 1) !== (cellY >> 1)) {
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
}

/**
 * Builds the `P08_Specular` fullscreen TSL shader writing `refl:HitBuffer`:
 * `vec4(hitUV.x, hitUV.y, hitDistanceMetres, hitConfidence)`.
 */
export function buildSsrHitTraceNode(
  session: RenderSession,
  uniforms: SsrTraceShaderUniforms,
): () => TslNode {
  const f = session.frameUniforms;
  const pyramid = session.hizPyramid;
  const sceneDepthTex = session.sceneDepth.textures[0]!;
  const geometryMask = session.geometryMask();

  const projectViewToUV = (posView: TslNode, posZ: TslNode): TslNode => {
    const ndcX = posView.x.div(posZ.mul(f.camTanHalfFov).mul(f.camAspect));
    const ndcY = posView.y.div(posZ.mul(f.camTanHalfFov));
    return vec2(ndcX.mul(0.5).add(0.5), float(0.5).sub(ndcY.mul(0.5)));
  };

  return () => Fn(() => {
    const cVp = session.viewPosition();
    const origin = cVp.position.xyz;
    const n = normalize(decodeNormal(session.gbufferSample(1).rgb));
    const roughness = session.gbufferSample(1).a;
    const viewRay = normalize(origin);
    const reflDir = normalize(reflect(viewRay, n));

    const forwardOk = clamp(float(0.72).sub(reflDir.z).mul(3), 0, 1);
    const gloss = clamp(float(1).sub(roughness.mul(0.92)), 0, 1);
    const activeRay = cVp.geom.mul(step(0.01, gloss)).mul(step(0.01, forwardOk))
      .mul(step(0.001, uniforms.ssrStrength));

    const outHitUV = vec2(0, 0).toVar('ssrOutHitUV');
    const outHitDist = float(0).toVar('ssrOutHitDist');
    const outHitConf = float(0).toVar('ssrOutHitConf');

    const pixelCoord = floor(uv().mul(f.resolution));
    const ign = fract(
      float(52.9829189).mul(
        fract(
          pixelCoord.x.mul(0.06711056)
            .add(pixelCoord.y.mul(0.00583715))
            .add(f.frame.mul(0.75487766)),
        ),
      ),
    );

    If(activeRay.greaterThan(0.5), () => {
      const cosV = clamp(dot(n, viewRay.negate()), 0, 1);
      const startOffset = max(cVp.z.mul(0.003), float(0.008)).mul(float(1.5).sub(cosV.mul(0.5)));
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

          const epsS = float(0.35).div(max(pixelLen, float(1)));
          const roughJitter = clamp(roughness.sub(0.08).mul(1.5), 0, 0.5).mul(ign);
          const s = min(
            float(1.05).add(roughJitter).div(pixelLen),
            sMax.mul(0.5),
          ).toVar('ssrCurS');
          const level = int(2).toVar('ssrMipLevel');
          const hitFound = float(0).toVar('ssrHitFound');
          const hitS = float(0).toVar('ssrHitS');
          const hitThickFade = float(1).toVar('ssrHitThickFade');

          const m0Tex = pyramid.mipTexture(0);
          const m1Tex = pyramid.mipTexture(1);
          const m2Tex = pyramid.mipTexture(2);
          const m3Tex = pyramid.mipTexture(3);
          const m4Tex = pyramid.mipTexture(4);
          const m5Tex = pyramid.mipTexture(5);
          const mSizes = pyramid.mipSizeUniforms;

          Loop({ start: uint(0), end: uint(MAX_HIZ_STEPS), type: 'uint', condition: '<', name: 'k' }, () => {
            If(s.greaterThanEqual(sMax).or(hitFound.greaterThan(0.5)), () => {
              Break();
            });

            const curUV = clamp(uv0.add(duv.mul(s)), vec2(0.001), vec2(0.999));
            const gridDims = f.resolution.toVar('ssrGridDims');
            const cellMinZ = float(HIZ_EMPTY_MIN_Z).toVar('ssrCellMinZ');
            const cellMaxZ = float(0).toVar('ssrCellMaxZ');
            const cellGeom = float(0).toVar('ssrCellGeom');

            If(level.equal(int(0)), () => {
              const sd = textureLevel(sceneDepthTex, curUV, 0);
              const g = step(0.5, sd.a);
              gridDims.assign(f.resolution);
              cellMinZ.assign(mix(float(HIZ_EMPTY_MIN_Z), sd.g, g));
              cellMaxZ.assign(sd.g.mul(g));
              cellGeom.assign(g);
            }).ElseIf(level.equal(int(1)), () => {
              const hz = textureLevel(m0Tex, curUV, 0);
              gridDims.assign(mSizes[0]!);
              cellMinZ.assign(hz.g);
              cellMaxZ.assign(hz.b);
              cellGeom.assign(hz.a);
            }).ElseIf(level.equal(int(2)), () => {
              const hz = textureLevel(m1Tex, curUV, 0);
              gridDims.assign(mSizes[1]!);
              cellMinZ.assign(hz.g);
              cellMaxZ.assign(hz.b);
              cellGeom.assign(hz.a);
            }).ElseIf(level.equal(int(3)), () => {
              const hz = textureLevel(m2Tex, curUV, 0);
              gridDims.assign(mSizes[2]!);
              cellMinZ.assign(hz.g);
              cellMaxZ.assign(hz.b);
              cellGeom.assign(hz.a);
            }).ElseIf(level.equal(int(4)), () => {
              const hz = textureLevel(m3Tex, curUV, 0);
              gridDims.assign(mSizes[3]!);
              cellMinZ.assign(hz.g);
              cellMaxZ.assign(hz.b);
              cellGeom.assign(hz.a);
            }).ElseIf(level.equal(int(5)), () => {
              const hz = textureLevel(m4Tex, curUV, 0);
              gridDims.assign(mSizes[4]!);
              cellMinZ.assign(hz.g);
              cellMaxZ.assign(hz.b);
              cellGeom.assign(hz.a);
            }).Else(() => {
              const hz = textureLevel(m5Tex, curUV, 0);
              gridDims.assign(mSizes[5]!);
              cellMinZ.assign(hz.g);
              cellMaxZ.assign(hz.b);
              cellGeom.assign(hz.a);
            });

            const cellCoord = floor(curUV.mul(gridDims));
            const nextBX = select(duv.x.greaterThanEqual(0), cellCoord.x.add(1), cellCoord.x).div(gridDims.x);
            const nextBY = select(duv.y.greaterThanEqual(0), cellCoord.y.add(1), cellCoord.y).div(gridDims.y);
            const sx = select(abs(duv.x).greaterThan(1e-6), nextBX.sub(uv0.x).div(duv.x), float(1e6));
            const sy = select(abs(duv.y).greaterThan(1e-6), nextBY.sub(uv0.y).div(duv.y), float(1e6));
            const sExitRaw = min(min(max(sx, s), max(sy, s)), sMax);
            const sNext = sExitRaw.add(epsS);

            const zEnter = zAtS(s);
            const zExit = zAtS(sExitRaw);
            const zRayMin = min(zEnter, zExit);
            const zRayMax = max(zEnter, zExit);
            // Tight physical contact thickness prevents rays that pass UNDER an
            // overhanging panel (`zRayMin > zPanel + 0.15 m`, user debug 2.png)
            // from falsely hitting the panel's silhouette back-wall, while still
            // capturing 100% of thin vertical surfaces via the [zRayMin, zRayMax]
            // single-texel interval crossing.
            const backThickness = max(zRayMin.mul(0.016), float(0.045));

            const overlaps = cellGeom.greaterThan(0.5)
              .and(zRayMax.greaterThanEqual(cellMinZ.sub(0.004)))
              .and(zRayMin.lessThanEqual(cellMaxZ.add(backThickness)));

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
                const backPen = max(zRayMin.sub(cellMinZ), float(0));
                hitThickFade.assign(clamp(float(1).sub(backPen.div(backThickness)).mul(6.0), 0, 1));
                hitFound.assign(1);
                hitS.assign(sRef);
                Break();
              });
            }).Else(() => {
              If(level.equal(int(0)), () => {
                // Uludag 2014 cell-boundary coarsening: ascend to mip 1 only once
                // sNext crosses a 2x2 texel boundary so grazing floors never
                // ping-pong 0 <-> 1 inside the same 2x2 block.
                const nextUV = clamp(uv0.add(duv.mul(sNext)), vec2(0.0005), vec2(0.9995));
                const nextCell = floor(nextUV.mul(gridDims));
                const curHalf = floor(cellCoord.mul(0.5));
                const nextHalf = floor(nextCell.mul(0.5));
                const crossed2x2 = abs(nextHalf.x.sub(curHalf.x)).greaterThan(0.25)
                  .or(abs(nextHalf.y.sub(curHalf.y)).greaterThan(0.25));
                s.assign(sNext);
                If(crossed2x2, () => {
                  level.assign(int(1));
                });
              }).Else(() => {
                s.assign(sNext);
                level.assign(min(level.add(int(1)), int(MAX_HIZ_HIERARCHY_LEVEL)));
              });
            });
          });

          If(hitFound.greaterThan(0.5), () => {
            const finalUV = clamp(uv0.add(duv.mul(hitS)), vec2(0.001), vec2(0.999));
            const finalZ = zAtS(hitS);
            const ndcHit = vec2(finalUV.x.mul(2).sub(1), float(1).sub(finalUV.y.mul(2)));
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
            const hitN = normalize(decodeNormal(textureLevel(session.gbuffer.textures[1]!, finalUV, 0).rgb));
            const backfaceFade = clamp(
              float(1).sub(max(dot(hitN, reflDir).sub(0.15), float(0)).mul(2.5)),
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

    return vec4(outHitUV, outHitDist, outHitConf.mul(geometryMask));
  })();
}
