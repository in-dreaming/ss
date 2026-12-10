import { describe, expect, it } from 'vitest';
import {
  DEFAULT_RENDERER_CONFIG,
  FEATURE_MATRIX_P1,
  validateFeatureSupport,
} from '../../contracts/index.js';
import { RenderGraph, validateCompiledPlan } from '../graph/RenderGraph.js';
import { classifyPassToLogicGroup } from '../graph/gpuTimestamps.js';
import { DEFERRED_PASSES } from '../pipelines/passSpecs.js';
import {
  DEFERRED_LOCAL_SIGNALS,
  DEFERRED_SIGNAL_FALLBACKS,
} from '../pipelines/deferredScreenSpace.js';
import {
  BLUE_NOISE_SIZE,
  REFLECTION_CONE_MIP_LEVELS,
  computeBrdfReuseWeightCpu,
  computeSsrConeLodCpu,
  evalGgxVndfPdfCpu,
  generateBlueNoise64Table,
  sampleGgxVndfCpu,
} from '../reflection/stochasticSsr.js';
import {
  BEND_WAVE_SIZE,
  bendProjectiveRayDepthCpu,
  bendScanlineOwnsPixelCpu,
  bendScanlinePixelCpu,
  blendBendSssWithPcssCpu,
  buildBendSssDispatchPlanCpu,
} from '../lighting/bendSss.js';
import {
  MAX_RESTIR_CELLS,
  computeRestirGridDims,
  projectHemisphereBinToRcScreenBinCpu,
  restirPairwiseMisMergeCpu,
  restirSolidAngleJacobianCpu,
  restirTargetPdfCpu,
  sampleRcGuidedHemisphereCpu,
  type RestirReservoirCpu,
  type RestirShadingPointCpu,
} from './ssRestir.js';
import {
  advanceProbeAnchorPhaseCpu,
  bilinearFixMergeCpu,
  naiveBilinearMergeCpu,
  selectStableProbeDepthCpu,
} from './radianceCascades.js';

function makeDeferredGraph(): RenderGraph {
  return new RenderGraph('ch11_deferred', DEFERRED_PASSES, {
    localSignals: [...DEFERRED_LOCAL_SIGNALS],
    signalFallbacks: DEFERRED_SIGNAL_FALLBACKS,
  });
}

describe('Chapter 11 · 2nd-Generation Screen-Space Core Algorithmic Breakthroughs', () => {
  describe('§11.1 Stochastic GGX VNDF SSSR, Cone-Filtering Pyramid & BRDF Neighbor Ray Reuse', () => {
    it('reproduces authentic grazing-angle vertical specular lobe elongation with 100% above-horizon valid rays', () => {
      // Grazing view on horizontal floor (N = +Y, V nearly tangent along +Z)
      const N: [number, number, number] = [0, 1, 0];
      const VLen = Math.hypot(0, 0.25, 0.968);
      const V: [number, number, number] = [0, 0.25 / VLen, 0.968 / VLen];
      // Mirror reflection vector R = reflect(-V, N) = (0, +Vy, -Vz)
      const R: [number, number, number] = [0, V[1], -V[2]];
      // Orthonormal tangent vectors around R: horiz = +X, vert = cross(horiz, R)
      const horiz: [number, number, number] = [1, 0, 0];
      const vert: [number, number, number] = [0, -R[2], -R[1]];

      let sumH2 = 0;
      let sumV2 = 0;
      const samples = 2048;
      for (let i = 0; i < samples; i += 1) {
        const u1 = ((i + 0.5) / samples);
        const u2 = ((i * 0.61803398875) % 1);
        const s = sampleGgxVndfCpu(V, N, 0.35, u1, u2, 0.15);
        expect(s.valid).toBe(true);
        expect(s.rayDir[1]).toBeGreaterThan(0.004);
        expect(s.pdfL).toBeGreaterThan(0);
        expect(Number.isFinite(s.pdfL)).toBe(true);
        const dH = s.rayDir[0] * horiz[0] + s.rayDir[1] * horiz[1] + s.rayDir[2] * horiz[2];
        const dV = s.rayDir[0] * vert[0] + s.rayDir[1] * vert[1] + s.rayDir[2] * vert[2];
        sumH2 += dH * dH;
        sumV2 += dV * dV;
      }
      const stdH = Math.sqrt(sumH2 / samples);
      const stdV = Math.sqrt(sumV2 / samples);
      // GGX grazing foreshortening stretches reflections vertically (>1.7x wider vertically than horizontally)
      expect(stdV / stdH).toBeGreaterThan(1.7);
    });

    it('computes monotone GGX cone-angle LOD (0 on mirrors/contact, higher on rough distant hits)', () => {
      const mirrorLod = computeSsrConeLodCpu(4.0, 5.0, 0.02, 0.577, 1080);
      const contactLod = computeSsrConeLodCpu(0.0, 5.0, 0.40, 0.577, 1080);
      const midLod = computeSsrConeLodCpu(2.0, 5.0, 0.30, 0.577, 1080);
      const roughFarLod = computeSsrConeLodCpu(6.0, 5.0, 0.50, 0.577, 1080);

      expect(mirrorLod).toBeCloseTo(0, 3);
      expect(contactLod).toBeCloseTo(0, 5);
      expect(midLod).toBeGreaterThan(0.5);
      expect(roughFarLod).toBeGreaterThan(midLod);
      expect(roughFarLod).toBeLessThanOrEqual(REFLECTION_CONE_MIP_LEVELS);
    });

    it('weights BRDF neighbor ray reuse by exact GGX PDF ratio and caps extreme outliers', () => {
      const N: [number, number, number] = [0, 1, 0];
      const V: [number, number, number] = [0, 0.7071068, 0.7071068];
      const Lmirror: [number, number, number] = [0, 0.7071068, -0.7071068];
      const Loff: [number, number, number] = [0.85, 0.3, 0.433];

      const pdfMirror = evalGgxVndfPdfCpu(V, N, Lmirror, 0.30, 0);
      const wSelf = computeBrdfReuseWeightCpu(V, N, 0.30, Lmirror, pdfMirror);
      const wOff = computeBrdfReuseWeightCpu(V, N, 0.30, Loff, pdfMirror);
      const wTinyPdf = computeBrdfReuseWeightCpu(V, N, 0.30, Lmirror, 1e-4, 6.0);

      expect(wSelf).toBeCloseTo(1.0, 5);
      expect(wOff).toBeLessThan(0.08);
      expect(wTinyPdf).toBeLessThanOrEqual(6.0);
    });

    it('generates a uniform, high-frequency tileable 64x64 blue-noise table', () => {
      const table = generateBlueNoise64Table();
      expect(table.length).toBe(BLUE_NOISE_SIZE * BLUE_NOISE_SIZE * 4);
      let meanU1 = 0;
      let meanU2 = 0;
      let adjDiffSum = 0;
      const total = BLUE_NOISE_SIZE * BLUE_NOISE_SIZE;
      for (let y = 0; y < BLUE_NOISE_SIZE; y += 1) {
        for (let x = 0; x < BLUE_NOISE_SIZE; x += 1) {
          const i = (y * BLUE_NOISE_SIZE + x) * 4;
          const j = (y * BLUE_NOISE_SIZE + ((x + 1) % BLUE_NOISE_SIZE)) * 4;
          const u1 = table[i]! / 255;
          const u2 = table[i + 1]! / 255;
          const u1Right = table[j]! / 255;
          meanU1 += u1;
          meanU2 += u2;
          adjDiffSum += Math.abs(u1 - u1Right);
        }
      }
      meanU1 /= total;
      meanU2 /= total;
      const meanAdjDiff = adjDiffSum / total;
      expect(meanU1).toBeGreaterThan(0.45);
      expect(meanU1).toBeLessThan(0.55);
      expect(meanU2).toBeGreaterThan(0.45);
      expect(meanU2).toBeLessThan(0.55);
      // Uniform i.i.d. white noise has E[|u1 - u2|] = 1/3 ≈ 0.333; blue noise exceeds 0.36
      expect(meanAdjDiff).toBeGreaterThan(0.36);
    });
  });

  describe('§11.2 Bend Studio Wave-Based Screen-Space Shadows (P04m_BendSSS)', () => {
    it('achieves exact 1:1 gap-free, zero-race single-owner pixel coverage across all 11 canonical & border-edge sun geometries', () => {
      const W = 96;
      const H = 64;
      const tanHalfFov = Math.tan((60 * Math.PI) / 360);
      const aspect = W / H;
      const scaleX = tanHalfFov * aspect;
      const scaleY = tanHalfFov;
      const dirForEpipolePx = (ex: number, ey: number): [number, number, number] => {
        const ndcX = (ex / W) * 2 - 1;
        const ndcY = 1 - (ey / H) * 2;
        const lx = ndcX * scaleX;
        const ly = ndcY * scaleY;
        const lz = -1;
        const len = Math.hypot(lx, ly, lz);
        return [lx / len, ly / len, lz / len];
      };
      const sunDirs: ReadonlyArray<{ name: string; dir: [number, number, number] }> = [
        { name: 'epipole_exact_center_integer', dir: [0.0, 0.0, -1.0] },
        { name: 'epipole_center_front', dir: [0.02, 0.01, -1] },
        { name: 'anti_epipole_center_behind', dir: [0.01, -0.02, 1] },
        { name: 'epipole_upper_right_offscreen', dir: [0.55, 0.65, -0.52] },
        { name: 'epipole_far_left_behind', dir: [-0.85, 0.35, 0.39] },
        { name: 'overhead_parallel', dir: [0.0, 1.0, 0.0] },
        { name: 'grazing_horizontal_parallel', dir: [0.998, 0.06, 0.0] },
        { name: 'epipole_border_left_0_2px', dir: dirForEpipolePx(0.2, H * 0.5) },
        { name: 'epipole_border_exact_zero', dir: dirForEpipolePx(0.0, H * 0.5) },
        { name: 'epipole_border_right_top_corner', dir: dirForEpipolePx(W - 1.2, 0.2) },
        { name: 'epipole_outside_left_neg0_2px', dir: dirForEpipolePx(-0.2, H * 0.5) },
      ];

      for (const { name, dir } of sunDirs) {
        const plan = buildBendSssDispatchPlanCpu(W, H, dir, tanHalfFov, aspect);
        expect(plan.quadrants.length, name).toBeGreaterThan(0);
        expect(plan.quadrants.length, name).toBeLessThanOrEqual(4);

        const writes = new Uint16Array(W * H);
        for (const q of plan.quadrants) {
          for (let line = 0; line < q.numLines; line += 1) {
            const totalSteps = q.wavesPerLine * BEND_WAVE_SIZE;
            for (let step = 0; step < totalSteps; step += 1) {
              if (!bendScanlineOwnsPixelCpu(q, line, step)) continue;
              const [px, py] = bendScanlinePixelCpu(q, line, step);
              writes[py * W + px] = (writes[py * W + px] ?? 0) + 1;
            }
          }
        }
        let missing = 0;
        let duplicates = 0;
        for (let i = 0; i < writes.length; i += 1) {
          if (writes[i] === 0) missing += 1;
          else if (writes[i]! > 1) duplicates += 1;
        }
        expect(missing, `${name} had ${missing} uncovered pixels`).toBe(0);
        expect(duplicates, `${name} had ${duplicates} race-duplicate pixels`).toBe(0);
      }
    });

    it('computes exact projective 3D ray parameter s > 0 and zRay along the scanline', () => {
      const W = 1920;
      const H = 1080;
      const tanHalfFov = Math.tan((60 * Math.PI) / 360);
      const aspect = W / H;
      const rawL: [number, number, number] = [0.4, 0.8, -0.4472136];
      const lLen = Math.hypot(...rawL);
      const L: [number, number, number] = [rawL[0] / lLen, rawL[1] / lLen, rawL[2] / lLen];

      // Construct exact 3D point P0 at pixel (960, 540), z0 = 5.0 m, and step +1.5 m along L
      const px0 = 960;
      const py0 = 540;
      const z0 = 5.0;
      const sTrue = 1.5;
      const X0 = (((px0 + 0.5) / W) * 2 - 1) * tanHalfFov * aspect * z0;
      const Y0 = (1 - ((py0 + 0.5) / H) * 2) * tanHalfFov * z0;
      const Qx = X0 + sTrue * L[0];
      const Qy = Y0 + sTrue * L[1];
      const Qz = z0 - sTrue * L[2];
      const pxK = ((Qx / (Qz * tanHalfFov * aspect)) * 0.5 + 0.5) * W - 0.5;
      const pyK = (0.5 - (Qy / (Qz * tanHalfFov)) * 0.5) * H - 0.5;

      const proj = bendProjectiveRayDepthCpu(px0, py0, z0, pxK, pyK, W, H, L, tanHalfFov, aspect, 1);
      expect(proj.s).toBeCloseTo(sTrue, 3);
      expect(proj.zRay).toBeCloseTo(Qz, 3);
    });

    it('blends BendSSS softly into PCSS penumbrae without ever un-shadowing or popping at screen borders', () => {
      // Strictly monotonic: never brighter than shadowVis
      expect(blendBendSssWithPcssCpu(0.0, 0.0, 0.1, 1.0)).toBe(0);
      expect(blendBendSssWithPcssCpu(0.5, 1.0, 0.1, 1.0)).toBeCloseTo(0.5, 6);
      // Near contact shadow stays crisp even in penumbra
      const nearContact = blendBendSssWithPcssCpu(0.5, 0.0, 0.05, 1.0);
      // Distant occluder inside a wide PCSS mid-penumbra softens smoothly
      const farPenumbra = blendBendSssWithPcssCpu(0.5, 0.0, 0.65, 1.0);
      expect(farPenumbra).toBeGreaterThan(nearContact);
      expect(farPenumbra).toBeLessThan(0.5);
      // Screen-edge fade = 0 leaves shadowVis completely untouched
      expect(blendBendSssWithPcssCpu(0.75, 0.0, 0.2, 0.0)).toBeCloseTo(0.75, 6);
    });

    it('prunes P04m_BendSSS at zero GPU cost when screenShadowMode=contact or contactShadows=false', () => {
      const g = makeDeferredGraph();
      const bendPlan = g.compile(DEFAULT_RENDERER_CONFIG, { matrix: FEATURE_MATRIX_P1 });
      expect(bendPlan.passes.some((p) => p.id === 'P04m_BendSSS')).toBe(true);

      const contactPlan = g.compile({
        ...DEFAULT_RENDERER_CONFIG,
        lighting: { ...DEFAULT_RENDERER_CONFIG.lighting, screenShadowMode: 'contact' },
      }, { matrix: FEATURE_MATRIX_P1 });
      expect(contactPlan.passes.some((p) => p.id === 'P04m_BendSSS')).toBe(false);
      expect(contactPlan.fallbacks).toContainEqual({ signal: 'shadow:BendSSS', policy: 'white' });

      const offPlan = g.compile({
        ...DEFAULT_RENDERER_CONFIG,
        lighting: { ...DEFAULT_RENDERER_CONFIG.lighting, contactShadows: false },
      }, { matrix: FEATURE_MATRIX_P1 });
      expect(offPlan.passes.some((p) => p.id === 'P04m_BendSSS')).toBe(false);
    });
  });

  describe('§11.3 Screen-Space ReSTIR GI (transport.backend = ss_restir)', () => {
    it('computes exact Solid-Angle Jacobian scaling, clamps singularities, and rejects backfaces', () => {
      const hitPos: [number, number, number] = [0, 2, 0];
      const hitNormal: [number, number, number] = [0, -1, 0];
      // q is half as far from hitPos as neighbor r -> 4x larger solid angle -> J = 4.0
      const jClose = restirSolidAngleJacobianCpu([0, 1, 0], [0, 0, 0], hitPos, hitNormal, false, 10.0);
      expect(jClose).toBeCloseTo(4.0, 5);
      // Clamped to maxJacobian = 4.0 even when q is 10x closer (raw J = 100)
      const jClamped = restirSolidAngleJacobianCpu([0, 1.8, 0], [0, 0, 0], hitPos, hitNormal, false, 4.0);
      expect(jClamped).toBe(4.0);
      // Back-facing receiver (above hitNormal) is rejected cleanly (J = 0)
      const jBack = restirSolidAngleJacobianCpu([0, 3, 0], [0, 0, 0], hitPos, hitNormal, false, 4.0);
      expect(jBack).toBe(0);
      // Distant environment/probe sample has exact Jacobian = 1.0
      expect(restirSolidAngleJacobianCpu([0, 1, 0], [5, 1, 2], hitPos, hitNormal, true, 4.0)).toBe(1.0);
    });

    it('preserves exact White-Furnace unbiasedness under Bitterli Pairwise MIS with mixed M and rejected neighbors', () => {
      // Constant unit radiance L = (1, 1, 1) from ceiling at y = 2
      const q: RestirShadingPointCpu = { pos: [0, 0, 0], normal: [0, 1, 0] };
      const ceilingN: [number, number, number] = [0, -1, 0];
      const makeSample = (dirX: number, dirZ: number, M: number): RestirReservoirCpu => {
        const len = Math.hypot(dirX, 1, dirZ);
        const omega: [number, number, number] = [dirX / len, 1 / len, dirZ / len];
        const t = 2.0 / omega[1];
        const hitPos: [number, number, number] = [omega[0] * t, 2.0, omega[2] * t];
        // Cosine-weighted initial draw: W = pi / cosTheta
        return {
          hitPos,
          hitNormal: ceilingN,
          hitRadiance: [1, 1, 1],
          W: Math.PI / omega[1],
          M,
          age: 1,
          isDistant: false,
          valid: true,
        };
      };

      let sumEstimate = 0;
      const trials = 2000;
      let seed = 1337;
      const nextRand = (): number => {
        seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
        return seed / 4294967296;
      };

      for (let t = 0; t < trials; t += 1) {
        const center = makeSample((nextRand() - 0.5) * 0.8, (nextRand() - 0.5) * 0.8, 4);
        const neighbors = [
          { shading: { pos: [0.05, 0, 0] as const, normal: [0, 1, 0] as const }, reservoir: makeSample((nextRand() - 0.5) * 0.8, (nextRand() - 0.5) * 0.8, 12) },
          { shading: { pos: [-0.05, 0, 0] as const, normal: [0, 1, 0] as const }, reservoir: makeSample((nextRand() - 0.5) * 0.8, (nextRand() - 0.5) * 0.8, 20) },
          { shading: { pos: [0, 0, 0.05] as const, normal: [0, 1, 0] as const }, reservoir: makeSample((nextRand() - 0.5) * 0.8, (nextRand() - 0.5) * 0.8, 8) },
          // 4th neighbor is orthogonal wall (MUST be rejected cleanly without breaking partition of unity!)
          { shading: { pos: [0.1, 0, 0] as const, normal: [1, 0, 0] as const }, reservoir: makeSample(0, 0, 16) },
        ];
        const merged = restirPairwiseMisMergeCpu(
          q,
          center,
          neighbors,
          [nextRand(), nextRand(), nextRand(), nextRand(), nextRand()],
        );
        const pHat = restirTargetPdfCpu(
          q,
          merged.reservoir.hitPos,
          merged.reservoir.hitNormal,
          merged.reservoir.hitRadiance,
          merged.reservoir.isDistant,
        );
        sumEstimate += pHat * merged.reservoir.W;
      }

      const meanIrradiance = sumEstimate / trials;
      expect(meanIrradiance).toBeGreaterThan(0.96);
      expect(meanIrradiance).toBeLessThan(1.04);
    });

    it('compiles P07j->P07k->P07l->P07a->P07b, keeps P04b_HiZ alive, passes v2 guardrails, and maps timestamps', () => {
      const g = makeDeferredGraph();
      expect(g.validate()).toEqual([]);

      const restirCfg = {
        ...DEFAULT_RENDERER_CONFIG,
        transport: { ...DEFAULT_RENDERER_CONFIG.transport, backend: 'ss_restir' as const, rcGuiding: false },
        reflection: { ...DEFAULT_RENDERER_CONFIG.reflection, enabled: false },
        culling: { ...DEFAULT_RENDERER_CONFIG.culling, occlusionCulling: false },
      };
      expect(validateFeatureSupport(restirCfg, FEATURE_MATRIX_P1).filter((i) => i.severity === 'error')).toEqual([]);

      const plan = g.compile(restirCfg, { matrix: FEATURE_MATRIX_P1 });
      expect(validateCompiledPlan(plan)).toEqual([]);
      const orderOf = (id: string) => plan.passes.find((p) => p.id === id)?.order ?? -1;

      expect(orderOf('P04b_HiZ')).toBeGreaterThan(-1);
      expect(orderOf('P04b_HiZ')).toBeLessThan(orderOf('P07j_ReSTIR_Candidates'));
      expect(orderOf('P07j_ReSTIR_Candidates')).toBeLessThan(orderOf('P07k_ReSTIR_Temporal'));
      expect(orderOf('P07k_ReSTIR_Temporal')).toBeLessThan(orderOf('P07l_ReSTIR_Spatial'));
      expect(orderOf('P07l_ReSTIR_Spatial')).toBeLessThan(orderOf('P07a_Transport'));
      expect(orderOf('P07a_Transport')).toBeLessThan(orderOf('P07b_DiffuseResolve'));
      // RC passes stay pruned when rcGuiding=false
      expect(plan.passes.some((p) => p.id === 'P07f_RC_Cascade0')).toBe(false);

      // Enabling rcGuiding activates ONLY P07f_RC_Cascade0 ahead of P07j
      const guidedPlan = g.compile({
        ...restirCfg,
        transport: { ...restirCfg.transport, rcGuiding: true },
      }, { matrix: FEATURE_MATRIX_P1 });
      expect(guidedPlan.passes.some((p) => p.id === 'P07f_RC_Cascade0')).toBe(true);
      expect(guidedPlan.passes.some((p) => p.id === 'P07g_RC_Cascade1')).toBe(false);
      expect(guidedPlan.passes.find((p) => p.id === 'P07f_RC_Cascade0')!.order)
        .toBeLessThan(guidedPlan.passes.find((p) => p.id === 'P07j_ReSTIR_Candidates')!.order);

      // §10.4 hardware GPU timestamp attribution (including SSR resolve/source/planar!)
      expect(classifyPassToLogicGroup('P04m_BendSSS', 'bend_sss')).toBe('Shadow');
      expect(classifyPassToLogicGroup('P07j_ReSTIR_Candidates', 'ss_restir')).toBe('Transport');
      expect(classifyPassToLogicGroup('P07k_ReSTIR_Temporal', 'ss_restir')).toBe('Transport');
      expect(classifyPassToLogicGroup('P07l_ReSTIR_Spatial', 'ss_restir')).toBe('Transport');
      expect(classifyPassToLogicGroup('P09_SpecularResolve', 'specular_resolve')).toBe('SSR');
      expect(classifyPassToLogicGroup('P07c_ReflectionSource', 'reflection_source')).toBe('SSR');
      expect(classifyPassToLogicGroup('P07d_PlanarReflection', 'planar_reflection')).toBe('SSR');

      // §11.3 B5 storage-buffer overflow protection at 4K/8K viewports
      const d1080 = computeRestirGridDims(1920, 1080);
      expect(d1080.width).toBe(960);
      expect(d1080.height).toBe(540);
      const d4k = computeRestirGridDims(3840, 2160);
      expect(d4k.width * d4k.height).toBeLessThanOrEqual(MAX_RESTIR_CELLS);
      expect(d4k.width).toBeGreaterThan(1200);
      const d8k = computeRestirGridDims(7680, 4320);
      expect(d8k.width * d8k.height).toBeLessThanOrEqual(MAX_RESTIR_CELLS);
    });
  });

  describe('§11.4 Radiance Cascades Bilinear Fix, Sub-Probe Anchor Stability & RCPG Guiding', () => {
    it('eliminates 100% of cross-thin-wall light leaking compared to naive bilinear merge', () => {
      // Corner q10 sits on the bright side of a thin wall (coarse radiance = 10.0);
      // connecting segment from receiver to q10 hits the dark thin wall (`connecting.T = 0`).
      const brightCoarse = { radiance: [10, 2, 0] as const, transmittance: 0.2, confidence: 1 };
      const darkCoarse = { radiance: [0, 0, 0] as const, transmittance: 1.0, confidence: 1 };
      const clearConn = { radiance: [0, 0, 0] as const, transmittance: 1.0, confidence: 1 };
      const blockedConn = { radiance: [0, 0, 0] as const, transmittance: 0.0, confidence: 1 };

      const naive = naiveBilinearMergeCpu(clearConn, [
        { weight: 0.5, coarse: darkCoarse },
        { weight: 0.5, coarse: brightCoarse },
      ]);
      const fixed = bilinearFixMergeCpu([
        { weight: 0.5, connecting: clearConn, coarse: darkCoarse },
        { weight: 0.5, connecting: blockedConn, coarse: brightCoarse },
      ]);

      // Naive leaks 5.0 radiance right through the wall; Bilinear Fix blocks 100% (0.0)!
      expect(naive.radiance[0]).toBeCloseTo(5.0, 5);
      expect(fixed.radiance[0]).toBeCloseTo(0.0, 6);
    });

    it('tracks world-locked sub-probe anchor phases in [-0.5, 0.5) with exact screen-motion sign and rejects silhouette spikes', () => {
      // Camera moving right -> world geometry shifts left (`dU < 0`) -> probe phase MUST shift left (`< 0`)!
      const stepRight = advanceProbeAnchorPhaseCpu([0, 0], [-0.002, 0.003], 120, 68, false);
      expect(stepRight[0]).toBeLessThan(0);
      expect(stepRight[0]).toBeCloseTo(-0.24, 5);
      // Camera moving up -> world geometry shifts down (`dV > 0`) -> probe phase MUST shift down (`> 0`)!
      expect(stepRight[1]).toBeGreaterThan(0);
      expect(stepRight[1]).toBeCloseTo(0.204, 5);

      let phase: readonly [number, number] = [0, 0];
      for (let f = 0; f < 25; f += 1) {
        phase = advanceProbeAnchorPhaseCpu(phase, [0.004, -0.002], 120, 68, false);
        expect(phase[0]).toBeGreaterThanOrEqual(-0.5);
        expect(phase[0]).toBeLessThan(0.5);
        expect(phase[1]).toBeGreaterThanOrEqual(-0.5);
        expect(phase[1]).toBeLessThan(0.5);
      }
      expect(advanceProbeAnchorPhaseCpu(phase, [0.01, 0.01], 120, 68, true)).toEqual([0, 0]);

      // 3 floor texels at z≈4.0m + 1 thin foreground spike at z=0.8m -> median stays on 4.0m!
      const stableZ = selectStableProbeDepthCpu([
        [0.8, 1],
        [3.98, 1],
        [4.01, 1],
        [4.05, 1],
      ]);
      expect(stableZ).toBeGreaterThan(3.9);
      expect(stableZ).toBeLessThan(4.1);
    });

    it('aligns 3D hemisphere guiding bins identically with 2D screen-space RC Cascade 0 bins across all canonical normals', () => {
      // Back wall (0, 0, 1): 0-degree rotation & 0 Y-flip -> rcBin === b for ALL 16 bins!
      for (let b = 0; b < 16; b += 1) {
        const res = projectHemisphereBinToRcScreenBinCpu([0, 0, 1], b, 16);
        expect(res.rcBin, `back-wall bin ${b}`).toBe(b);
      }
      // Floor (0, 1, 0): ALL 16 upper-hemisphere bins project into upper screen (`dv < 0`, bins 8..15)
      for (let b = 0; b < 16; b += 1) {
        const res = projectHemisphereBinToRcScreenBinCpu([0, 1, 0], b, 16);
        expect(res.screenUVDir[1], `floor bin ${b} dv`).toBeLessThan(0);
        expect(res.rcBin, `floor bin ${b}`).toBeGreaterThanOrEqual(8);
      }
      // Ceiling (0, -1, 0): ALL 16 hemisphere bins project into lower screen (`dv > 0`, bins 0..7)
      for (let b = 0; b < 16; b += 1) {
        const res = projectHemisphereBinToRcScreenBinCpu([0, -1, 0], b, 16);
        expect(res.screenUVDir[1], `ceiling bin ${b} dv`).toBeGreaterThan(0);
        expect(res.rcBin, `ceiling bin ${b}`).toBeLessThan(8);
      }
      // Red left wall (1, 0, 0): ALL 16 hemisphere bins project rightward (`du > 0`)
      for (let b = 0; b < 16; b += 1) {
        const res = projectHemisphereBinToRcScreenBinCpu([1, 0, 0], b, 16);
        expect(res.screenUVDir[0], `left-wall bin ${b} du`).toBeGreaterThan(0);
      }
    });

    it('RCPG defensive 50/50 mixture guiding concentrates samples on bright bin while staying strictly unbiased', () => {
      // Bright emitter sits exclusively in bin 3 (luminance = 20); other 15 bins have 0.1
      const bins = Array.from({ length: 16 }, (_, i) => (i === 3 ? 20.0 : 0.1));
      const trueIntegral = bins.reduce((a, b) => a + b, 0) / bins.length; // Exact cosine-hemisphere integral E/pi

      let guidedSum = 0;
      let guidedHitsBin3 = 0;
      const N = 8000;
      for (let i = 0; i < N; i += 1) {
        const u1 = (i + 0.5) / N;
        const u2 = ((i * 0.7548776662) % 1);
        const s = sampleRcGuidedHemisphereCpu(bins, u1, u2, 0.5);
        if (s.selectedBin === 3) guidedHitsBin3 += 1;
        const L = bins[s.selectedBin]!;
        const cosT = s.localDir[2];
        // Unbiased Monte Carlo estimator: (L * cosT / pi) / pdfOmega
        guidedSum += (L * (cosT / Math.PI)) / s.pdfOmega;
      }

      const estimated = guidedSum / N;
      // Guided sampling focuses >45% of rays into bin 3 (vs 6.25% uniform) AND matches exact integral within 2%!
      expect(guidedHitsBin3 / N).toBeGreaterThan(0.45);
      expect(Math.abs(estimated - trueIntegral) / trueIntegral).toBeLessThan(0.02);
    });
  });
});
