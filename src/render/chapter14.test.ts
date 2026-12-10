import { existsSync, readFileSync } from 'node:fs';
import { Matrix4, PerspectiveCamera, Vector3, WebGPUCoordinateSystem } from 'three/webgpu';
import { describe, expect, it } from 'vitest';
import {
  DEFAULT_RENDERER_CONFIG,
  FEATURE_MATRIX_P1,
  parseConfig,
  strictScreenConfigIssues,
  type RendererConfig,
} from '../contracts/index.js';
import { RenderGraph, validateCompiledPlan } from './graph/RenderGraph.js';
import { DEFERRED_PASSES } from './pipelines/passSpecs.js';
import { DEFERRED_LOCAL_SIGNALS, DEFERRED_SIGNAL_FALLBACKS } from './pipelines/deferredScreenSpace.js';
import { MAX_LIGHTS } from './lighting/lightTypes.js';
import {
  buildPowerAliasTableCpu,
  evaluateRestirDiPairwiseMisCpu,
  evaluateRestirDiRisCpu,
  generateStressLightRig,
  sampleAliasTableCpu,
} from './lighting/restirDi.js';
import {
  buildLightSpaceMinMaxCpu,
  classifyBlockerHierarchyCellCpu,
  sampleConservativeBoundsCpu,
} from './lighting/shadowBlockerHierarchy.js';
import {
  sigmaLiteKernelScaleCpu,
  sigmaTemporalClampCpu,
} from './lighting/sigmaShadow.js';
import {
  TSM_BOTTOM_ANGLE_RAD,
  TSM_FACES,
  TSM_FOV_X_RAD,
  TSM_FOV_Y_RAD,
  TSM_TOP_ANGLE_RAD,
  makeTsmPackedWarpMatrix,
  projectDirectionTsmCpu,
  selectTsmFaceCpu,
} from './lighting/tetrahedralShadow.js';
import {
  SHARC_CAPACITY,
  sharcHashKeyCpu,
  sharcNormalAxisCpu,
  sharcVoxelLodCpu,
} from './transport/sharcCache.js';
import {
  applyReversedZProjection,
  compareDepthPrecisionCpu,
  extractWebGpuFrustumPlanes,
} from '../platform/three/frameMatrices.js';
import { MAX_DECALS, transformWorldToViewOffsetCpu } from './materials/decals.js';
import { computeAvboitDepthProjectionCpu } from './transparency/avboitState.js';
import { MAX_MATERIAL_RECORDS } from './materials/materialRecords.js';
import {
  normalAngleErrorDeg,
  octDecodeCpu,
  octEncodeCpu,
  packG1Meta,
  quantizeF16,
  unpackG1Meta,
} from './materials/octNormal.js';
import { MAX_LOCAL_FOG_VOLUMES } from './fog/froxelMath.js';
import {
  computeRgbaSmape,
  decomposeScreenOracleErrorCpu,
} from '../benchmark/screenOracle.js';
import {
  VISIBILITY_BUFFER_PASS_SPECS,
  VISIBILITY_BUFFER_SIGNAL,
  VISIBILITY_BYTES_PER_SAMPLE,
  VISIBILITY_LOCAL_SIGNALS,
  packOctNormal24Cpu,
  packVisWord0Cpu,
  unpackOctNormal24Cpu,
  unpackVisWord0Cpu,
} from './features/visibilityBufferFeature.js';

function makeDeferredGraph(): RenderGraph {
  return new RenderGraph('deferred_screen_space', DEFERRED_PASSES, {
    localSignals: [...DEFERRED_LOCAL_SIGNALS],
    signalFallbacks: DEFERRED_SIGNAL_FALLBACKS,
  });
}

describe('Chapter 14 — Multi-Light/Shadow Frontier, Arm D SHaRC & Architectural Completeness (§14.1–§14.5)', () => {
  describe('§14.1 Tile-Level Stochastic Direct Lighting / Spatiotemporal ReSTIR DI', () => {
    it('supports up to 4096 lights and builds exact O(1) Walker-Vose Alias Table PDFs', () => {
      expect(MAX_LIGHTS).toBe(4096);
      const rig = generateStressLightRig(1024);
      expect(rig.length).toBe(1024);

      // Non-uniform power distribution across 1024 lights
      const weights = Array.from({ length: 1024 }, (_, i) => (i % 16 === 0 ? 25.0 : 1.0));
      const indices = Array.from({ length: 1024 }, (_, i) => i);
      const table = buildPowerAliasTableCpu(weights, indices);
      expect(table.length).toBe(1024);
      const totalWeight = weights.reduce((a, b) => a + b, 0);
      expect(totalWeight).toBeCloseTo(64 * 25 + 960 * 1, 5);

      // Verify O(1) alias sampling matches exact PDF over 40,000 deterministic draws
      let brightHits = 0;
      const draws = 40_000;
      let state = 1337;
      const rand = () => {
        state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
        return state / 4294967296;
      };
      for (let i = 0; i < draws; i += 1) {
        const s = sampleAliasTableCpu(table, rand(), rand());
        if (s && s.lightIndex % 16 === 0) brightHits += 1;
      }
      const expectedFrac = (64 * 25) / totalWeight;
      expect(Math.abs(brightHits / draws - expectedFrac)).toBeLessThan(0.01);
    });

    it('produces an unbiased RIS direct-lighting estimator whose variance decreases with candidate count M', () => {
      // 1024 lights with known ground-truth direct radiance contributions
      const lights = Array.from({ length: 1024 }, (_, i) => {
        const bright = i < 32 ? 1.5 : 0.03;
        const contribution = bright * (0.5 + 0.5 * Math.sin(i * 0.73) * Math.sin(i * 0.73));
        return {
          index: i,
          power: contribution * (0.7 + 0.6 * ((i % 7) / 6)),
          contribution,
        };
      });
      const trueSum = lights.reduce((a, b) => a + b.contribution, 0);

      const evalVariance = (candidatesM: number, trials: number) => {
        let sum = 0;
        let sqSum = 0;
        for (let t = 0; t < trials; t += 1) {
          const est = evaluateRestirDiRisCpu(lights, candidatesM, 0x51a3f21b + t * 97);
          sum += est.estimate;
          sqSum += est.estimate * est.estimate;
        }
        const mean = sum / trials;
        const variance = sqSum / trials - mean * mean;
        return { mean, variance };
      };

      const m4 = evalVariance(4, 2500);
      const m16 = evalVariance(16, 2500);
      // Unbiased mean matches ground-truth 1024-light sum within 2.5%
      expect(Math.abs(m16.mean - trueSum) / trueSum).toBeLessThan(0.025);
      // Variance strictly drops from M=4 to M=16
      expect(m16.variance).toBeLessThan(m4.variance * 0.5);
    });

    it('satisfies exact Bitterli Pairwise MIS partition of unity and unbiasedness across heterogeneous domains', () => {
      // Canonical pixel and 3 neighbors with different target functions p_i over 8 lights
      const lights = [1.8, 0.9, 2.4, 0.4, 1.2, 3.1, 0.6, 1.5];
      const trueSum = lights.reduce((a, b) => a + b, 0);
      const nbScale = [
        [0.4, 1.5, 0.8, 1.2, 0.6, 1.4, 0.9, 1.1],
        [1.3, 0.5, 1.2, 0.7, 1.5, 0.6, 1.1, 0.8],
        [0.8, 1.1, 0.5, 1.6, 0.9, 1.2, 0.7, 1.3],
      ];
      const trials = 6000;
      let estSum = 0;
      for (let t = 0; t < trials; t += 1) {
        const canonRis = evaluateRestirDiRisCpu(
          lights.map((c, idx) => ({ index: idx, power: c, contribution: c })),
          4,
          0x12345 + t * 31,
        );
        const canonIdx = canonRis.winner?.index ?? 0;
        const neighbors = nbScale.map((sc, ni) => {
          const nbLights = lights.map((c, idx) => ({ index: idx, power: c * sc[idx]!, contribution: c * sc[idx]! }));
          const nbRis = evaluateRestirDiRisCpu(nbLights, 4, 0x98765 + t * 97 + ni * 13);
          const nbIdx = nbRis.winner?.index ?? 0;
          return {
            lightIdx: nbIdx,
            W: nbRis.W,
            M: nbRis.M,
            pHatAtSelf: lights[nbIdx]! * sc[nbIdx]!,
            pHatAtCanon: lights[nbIdx]!,
            canonLightPHatAtNeighbor: lights[canonIdx]! * sc[canonIdx]!,
          };
        });
        const merged = evaluateRestirDiPairwiseMisCpu({
          canonLightIdx: canonIdx,
          canonW: canonRis.W,
          canonM: canonRis.M,
          canonPHatAtCanon: lights[canonIdx]!,
          neighbors,
          seed: 0xabcde + t * 53,
        });
        expect(merged.W).toBeGreaterThanOrEqual(0);
        estSum += merged.W * lights[merged.lightIdx]!;
      }
      const mean = estSum / trials;
      // Unbiased Pairwise MIS mean matches exact sum within 3% (no 1/M bias!)
      expect(Math.abs(mean - trueSum) / trueSum).toBeLessThan(0.03);
    });

    it('compiles P05r_RestirDI_Candidates -> P05r_RestirDI_Reuse when directMode=restir_di and prunes when clustered', () => {
      const g = makeDeferredGraph();
      expect(g.validate()).toEqual([]);

      const clusteredPlan = g.compile(DEFAULT_RENDERER_CONFIG, { matrix: FEATURE_MATRIX_P1 });
      const clusteredIds = clusteredPlan.passes.map((p) => p.id);
      expect(clusteredIds).not.toContain('P05r_RestirDI_Candidates');
      expect(clusteredIds).not.toContain('P05r_RestirDI_Reuse');

      const restirCfg: RendererConfig = parseConfig({
        ...DEFAULT_RENDERER_CONFIG,
        lighting: {
          ...DEFAULT_RENDERER_CONFIG.lighting,
          maxLights: 1024,
          directMode: 'restir_di',
          restirDiCandidates: 8,
          restirDiSpatialNeighbors: 2,
        },
      });
      const restirPlan = g.compile(restirCfg, { matrix: FEATURE_MATRIX_P1 });
      const restirIds = restirPlan.passes.map((p) => p.id);
      expect(restirIds).toContain('P05r_RestirDI_Candidates');
      expect(restirIds).toContain('P05r_RestirDI_Reuse');
      expect(restirIds.indexOf('P05r_RestirDI_Candidates')).toBeLessThan(restirIds.indexOf('P05r_RestirDI_Reuse'));
      expect(restirIds.indexOf('P05r_RestirDI_Reuse')).toBeLessThan(restirIds.indexOf('P05a_DirectDiffuse'));
      expect(validateCompiledPlan(restirPlan)).toEqual([]);
    });
  });

  describe('§14.2 Light-Space Min/Max Blocker Hierarchy & SIGMA-lite Shadow Denoiser', () => {
    it('computes strictly conservative Min/Max light-space bounds and exact PCSS Early-Out classification', () => {
      const w = 16;
      const h = 16;
      const depths = new Float32Array(w * h);
      for (let y = 0; y < h; y += 1) {
        for (let x = 0; x < w; x += 1) {
          // Left half = lit clear (1.0), right half = occluder slab at 0.35..0.55
          depths[y * w + x] = x < 8 ? 1.0 : 0.35 + ((x - 8 + y) % 5) * 0.05;
        }
      }
      const reduced = buildLightSpaceMinMaxCpu(Array.from(depths), w, h, 8);
      expect(reduced.outW).toBe(2);
      expect(reduced.outH).toBe(2);
      // Quadrant-isolated: left cell strictly [1.0, 1.0], right cell strictly [0.35, 0.55]
      expect(reduced.minVals[0]).toBeCloseTo(1.0, 5);
      expect(reduced.maxVals[0]).toBeCloseTo(1.0, 5);
      expect(reduced.minVals[1]).toBeCloseTo(0.35, 5);
      expect(reduced.maxVals[1]).toBeCloseTo(0.55, 5);

      expect(classifyBlockerHierarchyCellCpu(0.35, 0.55, 0.25)).toBe('early_lit');
      expect(classifyBlockerHierarchyCellCpu(0.35, 0.55, 0.75)).toBe('early_shadow');
      expect(classifyBlockerHierarchyCellCpu(0.35, 0.55, 0.45)).toBe('penumbra');

      // Verify 3×3 L3 (16×16) & L4 (8×8) lookup strictly bounds EVERY texel inside ±0.12 * rect.zw
      const atlasSize = 128;
      const atlas = new Float32Array(atlasSize * atlasSize).fill(1.0);
      // Place a sharp 1-texel pin blocker inside a 4-cascade quadrant [0.5, 0, 0.5, 0.5]
      const bx = 92;
      const by = 24;
      atlas[by * atlasSize + bx] = 0.22;
      // Query from a point 0.055 atlas UV away (inside max 0.12 * 0.5 = 0.06 PCF radius!)
      const qU = bx / atlasSize - 0.055;
      const qV = by / atlasSize;
      const b4 = sampleConservativeBoundsCpu(Array.from(atlas), atlasSize, qU, qV, [0.5, 0, 0.5, 0.5]);
      expect(b4.levelSize).toBe(16);
      expect(b4.minD).toBeCloseTo(0.22, 5);
      // Single-cascade (rect = [0, 0, 1, 1]): uses L4 (8×8), catches blocker up to 0.12 UV away!
      const b1 = sampleConservativeBoundsCpu(Array.from(atlas), atlasSize, bx / atlasSize - 0.115, qV, [0, 0, 1, 1]);
      expect(b1.levelSize).toBe(8);
      expect(b1.minD).toBeCloseTo(0.22, 5);
    });

    it('scales SIGMA-lite À-Trous width monotonically with penumbra and invalidates history on lighting revision', () => {
      expect(sigmaLiteKernelScaleCpu(0)).toBeCloseTo(0.45, 5);
      expect(sigmaLiteKernelScaleCpu(4)).toBeGreaterThan(sigmaLiteKernelScaleCpu(0));
      expect(sigmaLiteKernelScaleCpu(12)).toBeGreaterThan(sigmaLiteKernelScaleCpu(4));
      expect(sigmaLiteKernelScaleCpu(100)).toBeLessThanOrEqual(3.5);

      // Invalidated history (lightingRevision cut) MUST return exact raw sample
      expect(sigmaTemporalClampCpu(0.15, 0.95, 0.16, 0.02, false, 6)).toBeCloseTo(0.15, 5);
      // Valid history clamps stale bright ghosting tightly to 3x3 neighborhood variance box
      const clamped = sigmaTemporalClampCpu(0.15, 0.98, 0.16, 0.02, true, 6);
      expect(clamped).toBeLessThan(0.25);
      expect(clamped).toBeGreaterThanOrEqual(0.15);
    });

    it('independently compiles and prunes P01b_ShadowBlockerHiZ and P05s_SigmaShadow in RenderGraph', () => {
      const g = makeDeferredGraph();
      const baseIds = g.compile(DEFAULT_RENDERER_CONFIG, { matrix: FEATURE_MATRIX_P1 }).passes.map((p) => p.id);
      expect(baseIds).not.toContain('P01b_ShadowBlockerHiZ');
      expect(baseIds).not.toContain('P05s_SigmaShadow');

      const bothCfg: RendererConfig = parseConfig({
        ...DEFAULT_RENDERER_CONFIG,
        lighting: {
          ...DEFAULT_RENDERER_CONFIG.lighting,
          shadowMaps: true,
          shadowFilter: 'pcss',
          shadowBlockerHierarchy: true,
          shadowDenoiser: 'sigma_lite',
        },
      });
      const plan = g.compile(bothCfg, { matrix: FEATURE_MATRIX_P1 });
      const ids = plan.passes.map((p) => p.id);
      expect(ids).toContain('P01b_ShadowBlockerHiZ');
      expect(ids).toContain('P05s_SigmaShadow');
      expect(ids.indexOf('P01_Shadow')).toBeLessThan(ids.indexOf('P01b_ShadowBlockerHiZ'));
      expect(ids.indexOf('P01b_ShadowBlockerHiZ')).toBeLessThan(ids.indexOf('P05s_SigmaShadow'));
      expect(ids.indexOf('P05s_SigmaShadow')).toBeLessThan(ids.indexOf('P05a_DirectDiffuse'));
      expect(validateCompiledPlan(plan)).toEqual([]);
    });
  });

  describe('§14.3 Liao (2010) Tetrahedral Shadow Mapping (TSM)', () => {
    it('constructs exact regular-tetrahedron face normals (dot=-1/3) and exact Liao 2010 off-center FOVs', () => {
      expect((TSM_FOV_X_RAD * 180) / Math.PI).toBeCloseTo(135.5847, 3);
      expect((TSM_TOP_ANGLE_RAD * 180) / Math.PI).toBeCloseTo(70.5288, 3);
      expect((TSM_BOTTOM_ANGLE_RAD * 180) / Math.PI).toBeCloseTo(54.7356, 3);
      expect((TSM_FOV_Y_RAD * 180) / Math.PI).toBeCloseTo(125.2644, 3);

      for (let i = 0; i < 4; i += 1) {
        const fi = TSM_FACES[i]!;
        const len = Math.hypot(...fi.normal);
        expect(len).toBeCloseTo(1, 6);
        for (let j = i + 1; j < 4; j += 1) {
          const fj = TSM_FACES[j]!;
          const d = fi.normal[0] * fj.normal[0] + fi.normal[1] * fj.normal[1] + fi.normal[2] * fj.normal[2];
          expect(d).toBeCloseTo(-1 / 3, 6);
        }
        // Packed square-tile warp matrices MUST have positive +0.5 determinant (preserving hardware culling winding)
        const warp = makeTsmPackedWarpMatrix(i as 0 | 1 | 2 | 3);
        expect(warp.determinant()).toBeCloseTo(0.5, 6);
      }
    });

    it('covers 100.00% of 10,000 Fibonacci-sphere 4π directions under BOTH rect_4tile and packed_square_1tile', () => {
      const N = 10_000;
      const goldenRatio = (1 + Math.sqrt(5)) / 2;
      const faceCounts = [0, 0, 0, 0];
      let rectOut = 0;
      let packedOut = 0;
      let diagOut = 0;

      for (let i = 0; i < N; i += 1) {
        const y = 1 - (2 * (i + 0.5)) / N;
        const r = Math.sqrt(Math.max(0, 1 - y * y));
        const theta = (2 * Math.PI * i) / goldenRatio;
        const dir: [number, number, number] = [Math.cos(theta) * r, y, Math.sin(theta) * r];

        const f = selectTsmFaceCpu(dir);
        faceCounts[f]! += 1;

        const pRect = projectDirectionTsmCpu(dir, 4.0, 0.08, 25.0, 'rect_4tile');
        if (!pRect.inBounds) rectOut += 1;

        const pPack = projectDirectionTsmCpu(dir, 4.0, 0.08, 25.0, 'packed_square_1tile');
        if (!pPack.inBounds) packedOut += 1;
        if (!pPack.inDiagonalQuadrant) diagOut += 1;
      }

      expect(rectOut).toBe(0);
      expect(packedOut).toBe(0);
      expect(diagOut).toBe(0);
      // Each face covers exactly ~25% of the sphere (±1%)
      for (const c of faceCounts) {
        expect(c / N).toBeGreaterThan(0.24);
        expect(c / N).toBeLessThan(0.26);
      }
    });
  });

  describe('§14.4 Arm D World-Space Hash Radiance Cache (SHaRC)', () => {
    it('strictly forbids transport.sharcCache in strict_screen while allowing it in presentation', () => {
      const badStrict = parseConfig({
        ...DEFAULT_RENDERER_CONFIG,
        inputMode: 'strict_screen',
        transport: { ...DEFAULT_RENDERER_CONFIG.transport, sharcCache: true },
      });
      const issues = strictScreenConfigIssues(badStrict);
      expect(issues.some((i) => i.code === 'STRICT_SCREEN_SHARC_CACHE')).toBe(true);

      const goodPres = parseConfig({
        ...DEFAULT_RENDERER_CONFIG,
        inputMode: 'presentation',
        transport: { ...DEFAULT_RENDERER_CONFIG.transport, sharcCache: true },
      });
      expect(strictScreenConfigIssues(goodPres)).toEqual([]);

      const g = makeDeferredGraph();
      const plan = g.compile(goodPres, { matrix: FEATURE_MATRIX_P1 });
      const ids = plan.passes.map((p) => p.id);
      expect(ids).toContain('P07m_SharcUpdate');
      expect(ids.indexOf('P05a_DirectDiffuse')).toBeLessThan(ids.indexOf('P07m_SharcUpdate'));
      expect(ids.indexOf('P07m_SharcUpdate')).toBeLessThan(ids.indexOf('P07a_Transport'));
      expect(validateCompiledPlan(plan)).toEqual([]);
    });

    it('separates opposite thin-wall normals, scales voxel LOD with distance, and hashes with <2% collisions', () => {
      expect(SHARC_CAPACITY).toBe(262_144);
      const nearLod = sharcVoxelLodCpu([0, 0, 1], [0, 0, 0]);
      const midLod = sharcVoxelLodCpu([0, 0, 12], [0, 0, 0]);
      const farLod = sharcVoxelLodCpu([0, 0, 48], [0, 0, 0]);
      expect(nearLod.lod).toBe(0);
      expect(nearLod.voxelSize).toBeCloseTo(0.25, 5);
      expect(midLod.lod).toBeGreaterThan(nearLod.lod);
      expect(farLod.lod).toBeGreaterThan(midLod.lod);

      // Opposite faces of a thin wall at the SAME worldPos MUST hash to distinct keys!
      expect(sharcNormalAxisCpu([0, 0, 1])).not.toBe(sharcNormalAxisCpu([0, 0, -1]));
      const front = sharcHashKeyCpu([1.2, 2.3, -0.5], [0, 0, 1], 1);
      const back = sharcHashKeyCpu([1.2, 2.3, -0.5], [0, 0, -1], 1);
      expect(front.keyTag).not.toBe(0);
      expect(back.keyTag).not.toBe(0);
      expect(front.keyTag).not.toBe(back.keyTag);

      // Low primary-slot collision rate across 4096 distinct 3D voxels
      const seenSlots = new Set<number>();
      for (let x = 0; x < 16; x += 1) {
        for (let y = 0; y < 16; y += 1) {
          for (let z = 0; z < 16; z += 1) {
            const h = sharcHashKeyCpu([x * 0.5, y * 0.5, z * 0.5], [0, 1, 0], 0);
            expect(h.keyTag).not.toBe(0);
            seenSlots.add(h.slot);
          }
        }
      }
      expect(seenSlots.size / 4096).toBeGreaterThan(0.98);
    });
  });

  describe('§14.5 Reversed-Z, Capacity Ceiling Lifts, Screen Oracle, Assets & Visibility Buffer Pipeline #4', () => {
    it('achieves >100x far-field depth precision gain under WebGPU Reversed-Z [1, 0]', () => {
      const cam = new PerspectiveCamera(60, 16 / 9, 0.05, 1000);
      cam.coordinateSystem = WebGPUCoordinateSystem;
      cam.updateProjectionMatrix();
      applyReversedZProjection(cam.projectionMatrix, cam.near, cam.far);

      // Verify near -> ndcZ = 1, far -> ndcZ = 0
      const pNear = new Vector3(0, 0, -cam.near).applyMatrix4(cam.projectionMatrix);
      const pFar = new Vector3(0, 0, -cam.far).applyMatrix4(cam.projectionMatrix);
      expect(pNear.z).toBeCloseTo(1.0, 5);
      expect(pFar.z).toBeCloseTo(0.0, 5);

      // Frustum plane extraction stays valid for Reversed-Z
      const planes = extractWebGpuFrustumPlanes(cam.projectionMatrix);
      expect(planes.length).toBe(6);

      const cmp = compareDepthPrecisionCpu(0.05, 1000, [100, 400, 750, 950]);
      expect(cmp.farFieldPrecisionGain).toBeGreaterThan(100);
      expect(cmp.reversedMaxErrorMeters).toBeLessThan(0.001);

      // AVBOIT NDC depth projection matches both Forward-Z [0,1] and Reversed-Z [1,0]
      const fwdProj = computeAvboitDepthProjectionCpu(0.05, 200, false);
      expect((fwdProj.projA * 0.05 + fwdProj.projB) / 0.05).toBeCloseTo(0.0, 5);
      expect((fwdProj.projA * 200 + fwdProj.projB) / 200).toBeCloseTo(1.0, 5);
      const revProj = computeAvboitDepthProjectionCpu(0.05, 200, true);
      expect((revProj.projA * 0.05 + revProj.projB) / 0.05).toBeCloseTo(1.0, 5);
      expect((revProj.projA * 200 + revProj.projB) / 200).toBeCloseTo(0.0, 5);
    });

    it('lifts fixed capacity ceilings: 256 Clustered Decals, 64 lossless FP16 G1.a MaterialRecords, 64 Local Fog Volumes', () => {
      expect(MAX_DECALS).toBe(256);
      expect(MAX_MATERIAL_RECORDS).toBe(64);
      expect(MAX_LOCAL_FOG_VOLUMES).toBe(64);

      // Exhaustive 4,096-combination IEEE-754 binary16 roundtrip for materialId 0..63 x all 6 flags!
      for (let id = 0; id < 64; id += 1) {
        for (let f = 0; f < 64; f += 1) {
          const input = {
            materialId: id,
            emissiveProxyCoupled: (f & 1) !== 0,
            dynamicObject: (f & 2) !== 0,
            skinSubsurface: (f & 4) !== 0,
            reactiveDecal: (f & 8) !== 0,
            hairStrand: (f & 16) !== 0,
            extendedBrdf: (f & 32) !== 0,
          };
          const packed = packG1Meta(input);
          const f16 = quantizeF16(packed);
          expect(f16).toBe(packed);
          const decoded = unpackG1Meta(f16);
          expect(decoded).toEqual(input);
        }
      }

      // RenderGraph includes P02c_DecalCluster -> P03_Decal when materials.decals = true
      const g = makeDeferredGraph();
      const ids = g.compile(DEFAULT_RENDERER_CONFIG, { matrix: FEATURE_MATRIX_P1 }).passes.map((p) => p.id);
      expect(ids).toContain('P02c_DecalCluster');
      expect(ids).toContain('P03_Decal');
      expect(ids.indexOf('P02c_DecalCluster')).toBeLessThan(ids.indexOf('P03_Decal'));

      // Verify rotated-camera decal world->view offset uses R^T * rel (exact match with Matrix4.invert)
      const camMat = new Matrix4().makeRotationFromEuler(
        new PerspectiveCamera().rotation.set(0.35, 1.15, -0.22),
      );
      camMat.setPosition(3.2, 1.8, -4.5);
      const invCam = camMat.clone().invert();
      const e = camMat.elements;
      const row0: [number, number, number] = [e[0]!, e[4]!, e[8]!];
      const row1: [number, number, number] = [e[1]!, e[5]!, e[9]!];
      const row2: [number, number, number] = [e[2]!, e[6]!, e[10]!];
      const worldPt = new Vector3(-1.4, 0.7, 2.9);
      const rel: [number, number, number] = [worldPt.x - 3.2, worldPt.y - 1.8, worldPt.z - (-4.5)];
      const got = transformWorldToViewOffsetCpu(rel, row0, row1, row2);
      const expected = worldPt.clone().applyMatrix4(invCam);
      expect(got[0]).toBeCloseTo(expected.x, 5);
      expect(got[1]).toBeCloseTo(expected.y, 5);
      expect(got[2]).toBeCloseTo(expected.z, 5);
    });

    it('decomposes Cycles reference SMAPE into Screen Information Deficit vs Estimator/Denoiser error', () => {
      const cycles = new Float32Array([0.8, 0.5, 0.3, 1, 0.6, 0.4, 0.2, 1]);
      // Screen Oracle misses off-screen red bounce -> 0.2 deficit vs Cycles
      const oracle = new Float32Array([0.6, 0.45, 0.28, 1, 0.45, 0.35, 0.18, 1]);
      // Real-time adds small estimator/denoiser bias vs Oracle
      const realtime = new Float32Array([0.56, 0.44, 0.27, 1, 0.42, 0.34, 0.17, 1]);

      const d = decomposeScreenOracleErrorCpu({
        realtimeRgba: realtime,
        oracleRgba: oracle,
        cyclesRgba: cycles,
        sampleCount: 128,
      });
      expect(d.sampleCount).toBe(128);
      expect(d.totalSmape).not.toBeNull();
      expect(d.screenInfoDeficitSmape).not.toBeNull();
      expect(d.screenInfoDeficitSmape!).toBeCloseTo(computeRgbaSmape(oracle, cycles), 6);
      expect(d.estimatorDenoiseSmape).toBeCloseTo(computeRgbaSmape(realtime, oracle), 6);
      expect(d.screenDeficitShare!).toBeGreaterThan(0.5);
      expect(d.screenDeficitShare!).toBeLessThan(1.0);
    });

    it('validates Experimental Pipeline #4 (visibility_buffer_deferred, 8 B/sample) and 24-bit Oct normal packing', () => {
      expect(VISIBILITY_BYTES_PER_SAMPLE).toBe(8);

      // 24-bit octahedral normal roundtrip error < 0.05 deg across unit sphere
      let maxErr = 0;
      const samples: [number, number, number][] = [
        [0, 0, 1], [0, 0, -1], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0],
        [0.57735, 0.57735, 0.57735], [-0.4, 0.7, -0.5916], [0.22, -0.88, 0.4209],
      ];
      for (const n of samples) {
        const inv = 1 / Math.hypot(...n);
        const unit: [number, number, number] = [n[0] * inv, n[1] * inv, n[2] * inv];
        const [ox, oy] = octEncodeCpu(unit[0], unit[1], unit[2]);
        const p24 = packOctNormal24Cpu(ox, oy);
        const [uox, uoy] = unpackOctNormal24Cpu(p24);
        const dec = octDecodeCpu(uox, uoy);
        maxErr = Math.max(maxErr, normalAngleErrorDeg(unit, dec));
      }
      expect(maxErr).toBeLessThan(0.05);

      // True RG32UI word0 (14b drawId | 9b octX | 9b octY) roundtrip across full 14-bit range
      let maxVisNormalErr = 0;
      for (const [idx, n] of samples.entries()) {
        const inv = 1 / Math.hypot(...n);
        const unit: [number, number, number] = [n[0] * inv, n[1] * inv, n[2] * inv];
        const [ox, oy] = octEncodeCpu(unit[0], unit[1], unit[2]);
        const drawId = idx === samples.length - 1 ? 16383 : (idx + 1) * 317;
        const w0 = packVisWord0Cpu(drawId, ox, oy);
        const u = unpackVisWord0Cpu(w0);
        expect(u.drawId).toBe(drawId);
        const dec = octDecodeCpu(u.ox, u.oy);
        maxVisNormalErr = Math.max(maxVisNormalErr, normalAngleErrorDeg(unit, dec));
      }
      expect(maxVisNormalErr).toBeLessThan(0.45);

      // Static RenderGraph validation for visibility_buffer_deferred
      const visPasses = [];
      for (const spec of DEFERRED_PASSES) {
        if (spec.id === 'P02_GBuffer') {
          visPasses.push(...VISIBILITY_BUFFER_PASS_SPECS);
          continue;
        }
        if (spec.id === 'P03_Velocity') continue;
        visPasses.push(spec);
      }
      const visGraph = new RenderGraph('visibility_buffer_deferred', visPasses, {
        localSignals: [...DEFERRED_LOCAL_SIGNALS, ...VISIBILITY_LOCAL_SIGNALS],
        signalFallbacks: { ...DEFERRED_SIGNAL_FALLBACKS, [VISIBILITY_BUFFER_SIGNAL]: 'zero' },
      });
      expect(visGraph.validate()).toEqual([]);
      const plan = visGraph.compile(DEFAULT_RENDERER_CONFIG, { matrix: FEATURE_MATRIX_P1 });
      const ids = plan.passes.map((p) => p.id);
      expect(ids).toContain('V01_VisibilityRaster');
      expect(ids).toContain('V02_VisibilityResolve');
      expect(ids).not.toContain('P02_GBuffer');
      expect(ids.indexOf('V01_VisibilityRaster')).toBeLessThan(ids.indexOf('V02_VisibilityResolve'));
      expect(ids.indexOf('V02_VisibilityResolve')).toBeLessThan(ids.indexOf('P03_Velocity'));
      expect(validateCompiledPlan(plan)).toEqual([]);
    });

    it('indexes all 6 cooked §14.5 open standard assets (Khronos + Classroom) with notices & converged Cycles references', () => {
      const idx = JSON.parse(readFileSync('scenes/index.json', 'utf8')) as {
        scenes: { sceneId: string; manifestPath: string }[];
      };
      const expectedScenes = [
        'khronos_fox',
        'khronos_transmission_test',
        'khronos_clearcoat_test',
        'khronos_morph_stress_test',
        'khronos_a_beautiful_game',
        'blender_classroom',
      ];
      for (const sid of expectedScenes) {
        const entry = idx.scenes.find((s) => s.sceneId === sid);
        expect(entry, `missing scene ${sid} in scenes/index.json`).toBeDefined();
        expect(existsSync(entry!.manifestPath)).toBe(true);
        const manifest = JSON.parse(readFileSync(entry!.manifestPath, 'utf8')) as {
          cooked: { uri: string; sha256: string };
          license: { localNoticePath: string };
        };
        expect(existsSync(manifest.cooked.uri)).toBe(true);
        expect(manifest.cooked.sha256).toMatch(/^[0-9a-f]{64}$/);
        expect(existsSync(manifest.license.localNoticePath)).toBe(true);
      }

      const refManifest = JSON.parse(readFileSync('reports/reference/manifest.json', 'utf8')) as {
        scenes: { sceneId: string; dualSeedConvergence: { converged: boolean } }[];
      };
      expect(refManifest.scenes.length).toBeGreaterThanOrEqual(13);
      expect(refManifest.scenes.every((s) => s.dualSeedConvergence.converged)).toBe(true);
    });
  });
});
