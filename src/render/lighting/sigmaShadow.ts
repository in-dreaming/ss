/**
 * §14.2 — SIGMA-lite Penumbra-Width-Guided Spatiotemporal Shadow Denoiser
 * (`P05s_SigmaShadow` · `docs/补充.md` §5.2 & §6.3 / NVIDIA SIGMA).
 *
 * Compresses expensive `16+16` / `32+32` PCSS shadow evaluation down to:
 *  1. `4+4` rotated Vogel-disk blocker search + PCF (with Blocker Hierarchy
 *     Early-Out when `lighting.shadowBlockerHierarchy` is enabled), outputting
 *     `(rawVisibility, penumbraPx, linearZ, earlyOutCode)`;
 *  2. Velocity-reprojected temporal stabilization with 3×3 neighborhood
 *     variance clamping AND explicit **`lightingRevision` / sun-direction
 *     invalidation** (so moving suns or casters never trail stale shadow
 *     history across static receivers!);
 *  3. Two penumbra-width-guided bilateral À-Trous spatial passes (step 1 & 2)
 *     whose filter footprint scales dynamically with `penumbraPx`: sharp contact
 *     shadows stay razor-crisp while wide soft penumbras denoise smoothly.
 */
import { Vector2, Vector3, type RenderTarget, type WebGPURenderer } from 'three/webgpu';
import {
  Fn,
  If,
  abs,
  clamp,
  cos,
  dot,
  float,
  floor,
  fract,
  makeFullscreenMaterial,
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
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
  type TslNode,
  type TslUniform,
} from '../../platform/three/tsl.js';
import { makeRenderTarget } from '../../platform/three/createPlatform.js';
import { readRenderTargetFloat32 } from '../../platform/three/readback.js';
import type { LocalSignal } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import { blendBendSssWithPcssTsl } from './bendSss.js';

export const SIGMA_SHADOW_SIGNAL: LocalSignal = 'shadow:SigmaResolved';
export const SIGMA_SHADOW_HISTORY_SIGNAL: LocalSignal = 'shadow:SigmaHistory';
export const SIGMA_SHADOW_LOCAL_SIGNALS: readonly LocalSignal[] = [
  SIGMA_SHADOW_SIGNAL,
  SIGMA_SHADOW_HISTORY_SIGNAL,
];

export interface SigmaShadowStats {
  readonly enabled: boolean;
  readonly rawMeanVisibility: number;
  readonly denoisedMeanVisibility: number;
  readonly meanPenumbraPx: number;
  readonly rawStdDev: number;
  readonly denoisedStdDev: number;
  readonly historyValid: boolean;
  readonly nonFiniteCount: number;
}

/**
 * Pure CPU oracle: SIGMA-lite penumbra-width-guided bilateral spatial step scale.
 * Near-contact edges (`penumbraPx ≈ 0`) stay crisp (`scale ≈ 0.45`), whereas
 * wide soft penumbras expand smoothly up to `3.5 px` per À-Trous step.
 */
export function sigmaLiteKernelScaleCpu(penumbraPx: number): number {
  const p = Math.max(0, Number.isFinite(penumbraPx) ? penumbraPx : 0);
  return Math.min(3.5, Math.max(0.45, 0.45 + p * 0.25));
}

/**
 * Pure CPU oracle: SIGMA-lite 3×3 neighborhood variance clamp + lighting-revision
 * invalidation for temporal shadow stabilization (`docs/补充.md` §5.2).
 */
export function sigmaTemporalClampCpu(
  rawVis: number,
  historyVis: number,
  localMean: number,
  localStd: number,
  historyValid: boolean,
  penumbraPx: number,
): number {
  if (!historyValid) return Math.min(1, Math.max(0, rawVis));
  const lo = Math.max(0, localMean - 1.5 * localStd - 0.04);
  const hi = Math.min(1, localMean + 1.5 * localStd + 0.04);
  const clampedHist = Math.min(hi, Math.max(lo, historyVis));
  // Wider penumbras rely more on temporal accumulation; hard edges stay responsive
  const histWeight = Math.min(0.88, Math.max(0.5, 0.55 + Math.min(1, penumbraPx / 12) * 0.33));
  return rawVis * (1 - histWeight) + clampedHist * histWeight;
}

export interface SigmaShadowUniforms {
  readonly enabled: TslUniform<number>;
  readonly historyValid: TslUniform<number>;
  readonly renderInvSize: TslUniform<Vector2>;
  readonly sunDirView: TslUniform<Vector3>;
}

const GOLDEN_ANGLE = 2.399963229728653;

/**
 * GPU SIGMA-lite `4+4` PCSS + Penumbra-Guided Spatiotemporal Shadow Denoiser.
 */
export class SigmaShadowSystem {
  readonly uniforms: SigmaShadowUniforms;
  private readonly session: RenderSession;
  private readonly rawRT: RenderTarget;
  private readonly historyRTs: readonly [RenderTarget, RenderTarget];
  private readonly atrousPingRT: RenderTarget;
  private readonly rawPcssMat: ReturnType<typeof makeFullscreenMaterial>;
  private readonly temporalMats: readonly [
    ReturnType<typeof makeFullscreenMaterial>,
    ReturnType<typeof makeFullscreenMaterial>,
  ];
  private readonly atrousStep1Mats: readonly [
    ReturnType<typeof makeFullscreenMaterial>,
    ReturnType<typeof makeFullscreenMaterial>,
  ];
  private readonly atrousStep2Mat: ReturnType<typeof makeFullscreenMaterial>;

  private lastLightingRevision = -1;
  private lastSunDirWorld = new Vector3(0, 1, 0);
  private hasHistory = false;
  private pingIndex: 0 | 1 = 0;

  constructor(session: RenderSession) {
    this.session = session;
    const [rw, rh] = session.resolutionTiers.renderSize;
    this.uniforms = {
      enabled: uniform(0),
      historyValid: uniform(0),
      renderInvSize: uniform(new Vector2(1 / Math.max(1, rw), 1 / Math.max(1, rh))),
      sunDirView: uniform(new Vector3(0.4, 0.8, 0.3).normalize()),
    };

    session.ensureLocalSignalTarget(SIGMA_SHADOW_SIGNAL, 'render', { hdr: true });
    session.ensureLocalSignalTarget(SIGMA_SHADOW_HISTORY_SIGNAL, 'render', { hdr: true });

    this.rawRT = makeRenderTarget(rw, rh, { hdr: true });
    this.historyRTs = [
      session.pool.current(SIGMA_SHADOW_HISTORY_SIGNAL),
      makeRenderTarget(rw, rh, { hdr: true }),
    ];
    this.atrousPingRT = makeRenderTarget(rw, rh, { hdr: true });

    session.onResize(() => {
      const [nrw, nrh] = session.resolutionTiers.renderSize;
      this.rawRT.setSize(nrw, nrh);
      this.historyRTs[1].setSize(nrw, nrh);
      this.atrousPingRT.setSize(nrw, nrh);
      this.uniforms.renderInvSize.value.set(1 / Math.max(1, nrw), 1 / Math.max(1, nrh));
      this.hasHistory = false;
    });

    session.onResetHistory(() => {
      this.resetHistory();
    });

    const f = session.frameUniforms;
    const uAtlas = session.shadowAtlas.uniforms;

    // ---- Pass 1: 4+4 Rotated Vogel PCSS + Blocker Hierarchy Early-Out + Penumbra Width ----
    this.rawPcssMat = makeFullscreenMaterial(() => Fn(() => {
      const vp = session.viewPositionAt(uv());
      const hasGeom = step(float(0.5), vp.geom.mul(100000));
      const out = vec4(1, 0, vp.z, 0).toVar('sigRawOut');

      If(hasGeom.greaterThan(0.5).and(uAtlas.shadowOn.greaterThan(0.5)), () => {
        const nView = session.decodeGBufferNormal(uv());
        const lView = normalize(this.uniforms.sunDirView);
        const cosTheta = clamp(dot(nView, lView), float(0), float(1));
        const sinTheta = sqrt(max(float(1).sub(cosTheta.mul(cosTheta)), float(0)));

        // Select primary + secondary CSM cascade and smooth blend factor (matching shadowSampling.ts:cascadeSelection verbatim)
        const splits = uAtlas.cascadeSplits;
        const count = uAtlas.cascadeCount;
        const active1 = step(float(1.5), count);
        const active2 = step(float(2.5), count);
        const active3 = step(float(3.5), count);
        const primary = clamp(
          step(splits.x, vp.z).mul(active1)
            .add(step(splits.y, vp.z).mul(active2))
            .add(step(splits.z, vp.z).mul(active3)),
          float(0),
          float(3),
        ).toVar('sigPri');
        const secondary = min(primary.add(active1), count.sub(1)).toVar('sigSec');
        const sel1 = step(float(0.5), primary);
        const sel2 = step(float(1.5), primary);
        const splitI = mix(mix(splits.x, splits.y, sel1), splits.z, sel2);
        const prevI = mix(mix(uAtlas.cascadeNear, splits.x, sel1), splits.y, sel2);
        const bandI = max(splitI.sub(prevI).mul(uAtlas.cascadeBlend), float(0.1));
        const notLast = step(primary.add(1), count.sub(1));
        const cascadeBlend = clamp(float(1).sub(splitI.sub(vp.z).div(bandI)), float(0), float(1))
          .mul(active1)
          .mul(notLast).toVar('sigCBlend');

        // Scale normal offset to primary cascade world-texel size (same as shadowSampling.ts)
        const priSlotU = uint(primary).toVar();
        const priRect = session.shadowAtlas.tileRectTsl(priSlotU);
        const priParams = session.shadowAtlas.slotParamsTsl(priSlotU);
        const tileTexels = max(priRect.z.div(max(uAtlas.shadowTexel.x, float(1e-6))), float(512));
        const worldTexel = priParams.z.div(tileTexels);
        const adaptiveNormalBias = max(worldTexel.mul(2.2), uAtlas.shadowNormalBias.mul(0.65));
        const biasedPos = vec4(
          vp.position.xyz.add(nView.mul(adaptiveNormalBias.mul(float(0.30).add(sinTheta.mul(0.70))))),
          1,
        ).toVar('sigBiased');
        const slopeBias = uAtlas.shadowBias.mul(0.85).mul(float(1).add(sinTheta.mul(2.2))).toVar('sigSlope');
        const halfTexel = uAtlas.shadowTexel.mul(0.5);
        const csmTex = session.pool.current('ShadowDepth').textures[0]!;

        // Blue-Noise + R2 golden-ratio temporal rotation (deterministic under deterministicCapture via f.frame!)
        const frameMod = mod(f.frame, float(64));
        const bnUV = fract(uv().mul(f.resolution).div(64).add(vec2(frameMod.mul(0.75487766), frameMod.mul(0.56984029))));
        const rot = textureLevel(session.blueNoise64, bnUV, 0).r.mul(Math.PI * 2).toVar('sigRot');

        // Reusable TSL Fn evaluating 4+4 Vogel PCSS + Blocker Hi-Z Early-Out for one cascade slot -> vec3(vis, penPx, earlyOut)
        const evalSlotPcss = Fn((inputs: readonly TslNode[]): TslNode => {
          const slotF = inputs[0]!;
          const slotU = uint(slotF).toVar();
          const rect = session.shadowAtlas.tileRectTsl(slotU).toVar();
          const params = session.shadowAtlas.slotParamsTsl(slotU).toVar();
          const clip = vec4(
            dot(session.shadowAtlas.matrixRowTsl(slotU, 0), biasedPos),
            dot(session.shadowAtlas.matrixRowTsl(slotU, 1), biasedPos),
            dot(session.shadowAtlas.matrixRowTsl(slotU, 2), biasedPos),
            dot(session.shadowAtlas.matrixRowTsl(slotU, 3), biasedPos),
          ).toVar();
          const safeW = mix(float(0.0001), clip.w, step(float(0.0001), abs(clip.w)));
          const ndc = clip.xyz.div(safeW).toVar();
          const baseUV = vec2(ndc.x.mul(0.5).add(0.5), float(0.5).sub(ndc.y.mul(0.5))).toVar();
          const tileUV = rect.xy.add(clamp(baseUV, vec2(0), vec2(1)).mul(rect.zw)).toVar();
          const inside = step(float(0), baseUV.x).mul(step(baseUV.x, float(1)))
            .mul(step(float(0), baseUV.y)).mul(step(baseUV.y, float(1)))
            .mul(step(float(0), ndc.z)).mul(step(ndc.z, float(1))).toVar();
          const receiver = ndc.z.sub(slopeBias).toVar();
          const lo = rect.xy.add(halfTexel).toVar();
          const hi = rect.xy.add(rect.zw).sub(halfTexel).toVar();

          const visVal = float(1).toVar();
          const penPx = float(0).toVar();
          const didEarlyOut = float(0).toVar();

          If(session.shadowBlockerHiZ.uniforms.enabled.greaterThan(0.5), () => {
            const bounds = session.shadowBlockerHiZ.sampleConservativeBoundsTsl(tileUV, rect, float(1));
            const margin = float(0.003);
            If(receiver.lessThan(bounds.minD.sub(margin)), () => {
              visVal.assign(float(1));
              penPx.assign(float(0));
              didEarlyOut.assign(float(1));
            }).Else(() => {
              If(receiver.greaterThan(bounds.maxD.add(margin)), () => {
                visVal.assign(float(0));
                penPx.assign(float(0));
                didEarlyOut.assign(float(1));
              });
            });
          });

          If(didEarlyOut.lessThan(0.5), () => {
            const bSum = float(0).toVar();
            const bCnt = float(0).toVar();
            for (let s = 0; s < 4; s += 1) {
              const theta = float(s * GOLDEN_ANGLE).add(rot);
              const r = Math.sqrt((s + 0.5) / 4) * 0.035;
              const tapUV = clamp(tileUV.add(vec2(cos(theta), sin(theta)).mul(r).mul(rect.zw)), lo, hi);
              const d = textureLevel(csmTex, tapUV, 0).r;
              const blk = step(d, receiver);
              bSum.addAssign(d.mul(blk));
              bCnt.addAssign(blk);
            }
            const hasBlocker = step(float(0.5), bCnt);
            const avgBlocker = bSum.div(max(bCnt, float(1e-4)));
            const span = max(params.y.sub(params.x), float(0.001));
            const dz = max(ndc.z.sub(avgBlocker), float(0)).mul(span);
            const tanTheta = sin(uAtlas.angularRadius).div(max(cos(uAtlas.angularRadius), float(1e-3)));
            const penWorld = dz.mul(tanTheta).toVar();
            const radiusTile = clamp(penWorld.div(max(params.z, float(0.001))), float(0), float(0.12)).mul(hasBlocker);
            const radiusUV = radiusTile.mul(rect.zw).toVar();

            const pixelSizeAtZ = max(vp.z.mul(f.camTanHalfFov).mul(2).div(max(f.resolution.y, float(1))), float(1e-4));
            penPx.assign(clamp(penWorld.div(pixelSizeAtZ).mul(hasBlocker), float(0), float(18)));

            const litAcc = float(0).toVar();
            const minFilterUV = halfTexel.mul(3.0);
            for (let s = 0; s < 4; s += 1) {
              const theta = float(s * GOLDEN_ANGLE + 1.7).add(rot);
              const rad = max(radiusUV, minFilterUV).mul(Math.sqrt((s + 0.5) / 4));
              const tapUV = clamp(tileUV.add(vec2(cos(theta), sin(theta)).mul(rad)), lo, hi);
              const d = textureLevel(csmTex, tapUV, 0).r;
              litAcc.addAssign(step(receiver, d));
            }
            visVal.assign(clamp(litAcc.div(4), float(0), float(1)));
          });

          return vec3(mix(float(1), visVal, inside), penPx.mul(inside), didEarlyOut);
        });

        const resA = evalSlotPcss(primary).toVar('sigResA');
        const finalVis = resA.x.toVar('sigBlendVis');
        const finalPen = resA.y.toVar('sigBlendPen');
        const finalEarly = resA.z.toVar('sigBlendEarly');
        If(count.greaterThan(1.5).and(cascadeBlend.greaterThan(0.001)), () => {
          const resB = evalSlotPcss(secondary).toVar('sigResB');
          finalVis.assign(clamp(mix(resA.x, resB.x, cascadeBlend), float(0), float(1)));
          finalPen.assign(mix(resA.y, resB.y, cascadeBlend));
          finalEarly.assign(min(resA.z, resB.z));
        });
        out.assign(vec4(finalVis, finalPen, vp.z, finalEarly));
      });
      return out;
    })());

    // ---- Pass 2: Ping-pong Temporal Stabilization with 3x3 Variance Clamp & Lighting-Revision Invalidation ----
    const makeTemporalMat = (readHistRT: RenderTarget) =>
      makeFullscreenMaterial(() => Fn(() => {
        const rawTex = this.rawRT.textures[0]!;
        const histTex = readHistRT.textures[0]!;
        const inv = this.uniforms.renderInvSize;
        const cur = textureLevel(rawTex, uv(), 0);
        const curVis = cur.r;
        const penPx = cur.g;
        const curZ = cur.b;

        // 3x3 neighborhood moments for anti-ghosting variance clamp
        const m1 = float(0).toVar('sigM1');
        const m2 = float(0).toVar('sigM2');
        for (let oy = -1; oy <= 1; oy += 1) {
          for (let ox = -1; ox <= 1; ox += 1) {
            const s = textureLevel(rawTex, clamp(uv().add(vec2(ox, oy).mul(inv)), vec2(0.001), vec2(0.999)), 0).r;
            m1.addAssign(s);
            m2.addAssign(s.mul(s));
          }
        }
        const mean = m1.div(9);
        const variance = max(m2.div(9).sub(mean.mul(mean)), float(0));
        const stdDev = sqrt(variance);

        const resolved = curVis.toVar('sigTempVis');
        If(this.uniforms.historyValid.greaterThan(0.5), () => {
          const vel = session.sampleSignalLevel('VelocityBuffer', uv(), 0).rg;
          const prevUV = uv().sub(vel);
          const inBounds = prevUV.x.greaterThanEqual(0.001).and(prevUV.x.lessThanEqual(0.999))
            .and(prevUV.y.greaterThanEqual(0.001)).and(prevUV.y.lessThanEqual(0.999));
          If(inBounds, () => {
            const hist = textureLevel(histTex, prevUV, 0);
            const depthOk = abs(curZ.sub(hist.b)).div(max(curZ, float(0.1))).lessThan(0.08);
            If(depthOk, () => {
              const lo = clamp(mean.sub(stdDev.mul(1.5)).sub(0.04), float(0), float(1));
              const hi = clamp(mean.add(stdDev.mul(1.5)).add(0.04), float(0), float(1));
              const clampedHist = clamp(hist.r, lo, hi);
              const histWeight = clamp(float(0.55).add(clamp(penPx.div(12), float(0), float(1)).mul(0.33)), float(0.5), float(0.88));
              resolved.assign(mix(curVis, clampedHist, histWeight));
            });
          });
        });
        return vec4(resolved, penPx, curZ, variance);
      })());

    this.temporalMats = [
      makeTemporalMat(this.historyRTs[0]),
      makeTemporalMat(this.historyRTs[1]),
    ];

    // ---- Pass 3 & 4: Penumbra-Width-Guided Bilateral À-Trous Filter (step 1 & step 2) ----
    const makeAtrousMat = (sampleSrc: (coord: TslNode) => TslNode, stepBase: number, applyBendSss: boolean) =>
      makeFullscreenMaterial(() => Fn(() => {
        const inv = this.uniforms.renderInvSize;
        const c = sampleSrc(uv());
        const cVis = c.r;
        const penPx = c.g;
        const cZ = max(c.b, float(0.05));
        const cN = session.decodeGBufferNormal(uv());

        // Scale kernel footprint dynamically by estimated screen penumbra width!
        const kernelScale = clamp(float(0.45).add(penPx.mul(0.25)), float(0.45), float(3.5)).mul(stepBase);
        const sumVis = cVis.mul(0.25).toVar('sigAtSum');
        const sumW = float(0.25).toVar('sigAtW');

        const taps = [
          [-1, -1, 0.0625], [0, -1, 0.125], [1, -1, 0.0625],
          [-1, 0, 0.125],                   [1, 0, 0.125],
          [-1, 1, 0.0625],  [0, 1, 0.125],  [1, 1, 0.0625],
        ] as const;

        for (const [ox, oy, kw] of taps) {
          const tapUV = clamp(uv().add(vec2(ox, oy).mul(kernelScale).mul(inv)), vec2(0.001), vec2(0.999));
          const s = sampleSrc(tapUV);
          const sN = session.decodeGBufferNormal(tapUV);
          const dzRel = abs(cZ.sub(s.b)).div(max(cZ, float(0.05)));
          const wDepth = step(dzRel, float(0.06)).mul(float(1).div(float(1).add(dzRel.mul(40))));
          const wNorm = max(dot(cN, sN), float(0));
          const wN4 = wNorm.mul(wNorm).mul(wNorm).mul(wNorm);
          // Edge-stopping relaxes slightly when penumbra is wide so soft gradients stay smooth
          const sigmaV = float(0.18).add(clamp(penPx.div(14), float(0), float(1)).mul(0.45));
          const dv = abs(cVis.sub(s.r));
          const wVal = float(1).div(float(1).add(dv.div(sigmaV).mul(dv.div(sigmaV))));
          const w = float(kw).mul(wDepth).mul(wN4).mul(wVal);
          sumVis.addAssign(s.r.mul(w));
          sumW.addAssign(w);
        }

        const denoised = clamp(sumVis.div(max(sumW, float(1e-4))), float(0), float(1));
        if (!applyBendSss) {
          return vec4(denoised, penPx, cZ, c.a);
        }
        // Final pass folds BendSSS screen-space shadow cleanly if active
        const outVis = denoised.toVar('sigFinalVis');
        If(session.bendSss.uniforms.enabled.greaterThan(0.5), () => {
          const bendSample = textureLevel(session.bendSss.outputTexture, uv(), 0);
          outVis.assign(blendBendSssWithPcssTsl(denoised, bendSample));
        });
        return vec4(outVis, penPx, cZ, c.a);
      })());

    this.atrousStep1Mats = [
      makeAtrousMat((coord) => textureLevel(this.historyRTs[0].textures[0]!, coord, 0), 1.0, false),
      makeAtrousMat((coord) => textureLevel(this.historyRTs[1].textures[0]!, coord, 0), 1.0, false),
    ];
    this.atrousStep2Mat = makeAtrousMat(
      (coord) => textureLevel(this.atrousPingRT.textures[0]!, coord, 0),
      2.0,
      true,
    );
  }

  resetHistory(): void {
    this.hasHistory = false;
    this.uniforms.historyValid.value = 0;
  }

  syncState(
    enabled: boolean,
    sunDirView: Vector3,
    sunDirWorld: Vector3,
    lightingRevision: number,
    historyCut: boolean,
  ): void {
    this.uniforms.enabled.value = enabled ? 1 : 0;
    this.uniforms.sunDirView.value.copy(sunDirView);
    // Compare in WORLD space so camera rotation never spuriously invalidates temporal history.
    const sunMoved = sunDirWorld.distanceToSquared(this.lastSunDirWorld) > 1e-5;
    const revChanged = lightingRevision !== this.lastLightingRevision;
    if (!enabled || historyCut || revChanged || sunMoved) {
      this.hasHistory = false;
    }
    this.uniforms.historyValid.value = this.hasHistory ? 1 : 0;
    this.lastLightingRevision = lightingRevision;
    this.lastSunDirWorld.copy(sunDirWorld);
  }

  run(): void {
    const renderer = this.session.platform.renderer;
    const quad = this.session.platform.quad;
    const writeIdx: 0 | 1 = this.pingIndex;
    const readIdx: 0 | 1 = writeIdx === 0 ? 1 : 0;

    quad.material = this.rawPcssMat;
    renderer.setRenderTarget(this.rawRT);
    quad.render(renderer);

    // Ping-pong temporal pass: read `historyRTs[readIdx]` -> write `historyRTs[writeIdx]` (zero read-write hazard!)
    quad.material = this.temporalMats[readIdx];
    renderer.setRenderTarget(this.historyRTs[writeIdx]);
    quad.render(renderer);

    quad.material = this.atrousStep1Mats[writeIdx];
    renderer.setRenderTarget(this.atrousPingRT);
    quad.render(renderer);

    quad.material = this.atrousStep2Mat;
    renderer.setRenderTarget(this.session.pool.current(SIGMA_SHADOW_SIGNAL));
    quad.render(renderer);

    renderer.setRenderTarget(null);
    this.pingIndex = readIdx;
    this.hasHistory = true;
  }

  async readStats(renderer: WebGPURenderer): Promise<SigmaShadowStats> {
    if (this.uniforms.enabled.value < 0.5) {
      return {
        enabled: false,
        rawMeanVisibility: 1,
        denoisedMeanVisibility: 1,
        meanPenumbraPx: 0,
        rawStdDev: 0,
        denoisedStdDev: 0,
        historyValid: false,
        nonFiniteCount: 0,
      };
    }
    const [rawImg, resImg] = await Promise.all([
      readRenderTargetFloat32(renderer, this.rawRT, 'shadow:SigmaRaw'),
      readRenderTargetFloat32(renderer, this.session.pool.current(SIGMA_SHADOW_SIGNAL), SIGMA_SHADOW_SIGNAL),
    ]);
    const w = rawImg.width;
    const h = rawImg.height;
    const rawD = rawImg.data;
    const resD = resImg.data;

    let rawVisSum = 0;
    let resVisSum = 0;
    let penSum = 0;
    let nonFiniteCount = 0;
    let totalPixels = 0;
    for (let i = 0; i < w * h; i += 1) {
      const o = i * 4;
      const rv = rawD[o] ?? 0;
      const dv = resD[o] ?? 0;
      const pen = resD[o + 1] ?? 0;
      if (!Number.isFinite(rv) || !Number.isFinite(dv) || !Number.isFinite(pen)) {
        nonFiniteCount += 1;
        continue;
      }
      rawVisSum += rv;
      resVisSum += dv;
      penSum += pen;
      totalPixels += 1;
    }

    // Apples-to-apples local 3x3 spatial noise standard deviation on real geometry pixels
    // (preferring penumbra-bearing pixels when present so noise reduction isn't diluted by flat sky/lit areas)
    const measureLocalStdDev = (data: Float32Array, penumbraOnly: boolean): { readonly meanStd: number; readonly count: number } => {
      let stdSum = 0;
      let count = 0;
      for (let y = 1; y < h - 1; y += 2) {
        for (let x = 1; x < w - 1; x += 2) {
          const co = (y * w + x) * 4;
          const cz = rawD[co + 2] ?? 0;
          if (cz <= 0.01) continue;
          if (penumbraOnly && (rawD[co + 1] ?? 0) < 0.05) continue;
          let m1 = 0;
          let m2 = 0;
          let n = 0;
          for (let oy = -1; oy <= 1; oy += 1) {
            for (let ox = -1; ox <= 1; ox += 1) {
              const no = ((y + oy) * w + (x + ox)) * 4;
              const nz = rawD[no + 2] ?? 0;
              if (Math.abs(cz - nz) / Math.max(cz, 0.1) > 0.08) continue;
              const v = data[no] ?? 0;
              m1 += v;
              m2 += v * v;
              n += 1;
            }
          }
          if (n >= 4) {
            const mean = m1 / n;
            const variance = Math.max(0, m2 / n - mean * mean);
            stdSum += Math.sqrt(variance);
            count += 1;
          }
        }
      }
      return { meanStd: count > 0 ? stdSum / count : 0, count };
    };

    const rawPen = measureLocalStdDev(rawD, true);
    const usePenMask = rawPen.count >= 16;
    const rawStd = usePenMask ? rawPen.meanStd : measureLocalStdDev(rawD, false).meanStd;
    const resStd = measureLocalStdDev(resD, usePenMask).meanStd;
    const safeN = Math.max(1, totalPixels);

    return {
      enabled: true,
      rawMeanVisibility: rawVisSum / safeN,
      denoisedMeanVisibility: resVisSum / safeN,
      meanPenumbraPx: penSum / safeN,
      rawStdDev: rawStd,
      denoisedStdDev: resStd,
      historyValid: this.hasHistory,
      nonFiniteCount,
    };
  }

  dispose(): void {
    this.rawPcssMat.dispose();
    this.temporalMats[0].dispose();
    this.temporalMats[1].dispose();
    this.atrousStep1Mats[0].dispose();
    this.atrousStep1Mats[1].dispose();
    this.atrousStep2Mat.dispose();
    this.rawRT.dispose();
    this.historyRTs[1].dispose();
    this.atrousPingRT.dispose();
  }
}
