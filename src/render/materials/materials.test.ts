import { describe, expect, it } from 'vitest';
import {
  FLAG_DYNAMIC_OBJECT,
  FLAG_EMISSIVE_PROXY_COUPLED,
  FLAG_EXTENDED_BRDF,
  FLAG_HAIR_STRAND,
  FLAG_REACTIVE_DECAL,
  FLAG_SKIN_SUBSURFACE,
  GBUFFER_ATTACHMENT_FORMATS,
  GBUFFER_TOTAL_COLOR_BYTES,
  normalAngleErrorDeg,
  octDecodeCpu,
  octEncodeCpu,
  packG1Meta,
  quantizeF16,
  unpackG1Meta,
} from './octNormal.js';
import {
  evalAnisotropicGgxCpu,
  evalCharlieSheenCpu,
  evalHairDualLobeCpu,
  evalIridescenceCpu,
} from './extendedBrdf.js';
import {
  SKIN_DIFFUSION_KERNEL,
  evalBacklitTranslucencyCpu,
  simulateSkinBoundary1D,
} from './skinDiffusion.js';
import {
  composeGlassSingleFogCpu,
  evaluateWaterColumnCpu,
  refractRayCpu,
  schlickFresnelIorCpu,
  volumeAbsorptionCpu,
  waterWaveSlopeCpu,
} from './refractionWater.js';
import { evaluateDecalCpu } from './decals.js';
import { pomRaymarchCpu } from './pom.js';

describe('Chapter 6: GBuffer 24 B/sample Precision & M4 Advanced Surface Materials', () => {
  // ---- §6.1 Octahedral Normals & GBuffer Contract ------------------------
  it('§6.1 GBuffer attachment layout totals exactly 24 B/sample', () => {
    const sum = GBUFFER_ATTACHMENT_FORMATS.reduce((acc, a) => acc + a.bytesPerSample, 0);
    expect(sum).toBe(24);
    expect(sum).toBe(GBUFFER_TOTAL_COLOR_BYTES);
    expect(GBUFFER_ATTACHMENT_FORMATS.map((a) => a.format)).toEqual([
      'rgba8unorm',
      'rgba16float',
      'rgba16float',
      'rg16float',
    ]);
  });

  it('§6.1 Octahedral encode/decode handles poles (-Z, +Z, axes) with zero sign(0) collapse', () => {
    const critical: ReadonlyArray<readonly [number, number, number]> = [
      [0, 0, -1],
      [0, 0, 1],
      [1, 0, 0],
      [-1, 0, 0],
      [0, 1, 0],
      [0, -1, 0],
      [0.57735027, 0.57735027, -0.57735027],
      [-0.57735027, -0.57735027, -0.57735027],
    ];
    for (const n of critical) {
      const [u, v] = octEncodeCpu(n[0], n[1], n[2]);
      const decoded = octDecodeCpu(quantizeF16(u), quantizeF16(v));
      const err = normalAngleErrorDeg(n, decoded);
      expect(err, `pole ${JSON.stringify(n)}`).toBeLessThan(0.05);
    }
  });

  it('§6.1 Octahedral RG16F achieves >10x lower angular error than legacy RGB8 UNORM', () => {
    let octSum = 0;
    let octMax = 0;
    let rgb8Sum = 0;
    const N = 1000;
    // Deterministic Fibonacci sphere
    const phi = Math.PI * (3 - Math.sqrt(5));
    for (let i = 0; i < N; i += 1) {
      const y = 1 - ((i + 0.5) / N) * 2;
      const r = Math.sqrt(Math.max(0, 1 - y * y));
      const theta = phi * i;
      const n: [number, number, number] = [Math.cos(theta) * r, y, Math.sin(theta) * r];

      const [ou, ov] = octEncodeCpu(n[0], n[1], n[2]);
      const octDec = octDecodeCpu(quantizeF16(ou), quantizeF16(ov));
      const octErr = normalAngleErrorDeg(n, octDec);
      octSum += octErr;
      if (octErr > octMax) octMax = octErr;

      // Legacy RGB8 UNORM encoding
      const q8 = (c: number): number => Math.round((c * 0.5 + 0.5) * 255) / 255 * 2 - 1;
      const rx = q8(n[0]); const ry = q8(n[1]); const rz = q8(n[2]);
      const inv = 1 / Math.hypot(rx, ry, rz);
      rgb8Sum += normalAngleErrorDeg(n, [rx * inv, ry * inv, rz * inv]);
    }
    const octMean = octSum / N;
    const rgb8Mean = rgb8Sum / N;
    expect(octMean).toBeLessThan(0.016);
    expect(octMax).toBeLessThan(0.065);
    expect(rgb8Mean / octMean).toBeGreaterThan(10);
  });

  it('§6.1 G1.a packed 11-bit metadata round-trips losslessly through IEEE 754 binary16', () => {
    for (let id = 0; id < 32; id += 5) {
      const packed = packG1Meta({
        materialId: id,
        emissiveProxyCoupled: (id & 1) !== 0,
        dynamicObject: (id & 2) !== 0,
        skinSubsurface: (id & 4) !== 0,
        reactiveDecal: (id & 8) !== 0,
        hairStrand: (id & 16) !== 0,
        extendedBrdf: true,
      });
      const q = quantizeF16(packed);
      expect(q).toBe(packed);
      const u = unpackG1Meta(q);
      expect(u.materialId).toBe(id);
      expect(u.emissiveProxyCoupled).toBe((id & 1) !== 0);
      expect(u.dynamicObject).toBe((id & 2) !== 0);
      expect(u.skinSubsurface).toBe((id & 4) !== 0);
      expect(u.reactiveDecal).toBe((id & 8) !== 0);
      expect(u.hairStrand).toBe((id & 16) !== 0);
      expect(u.extendedBrdf).toBe(true);
    }
    expect(
      FLAG_EMISSIVE_PROXY_COUPLED
      + FLAG_DYNAMIC_OBJECT
      + FLAG_SKIN_SUBSURFACE
      + FLAG_REACTIVE_DECAL
      + FLAG_HAIR_STRAND
      + FLAG_EXTENDED_BRDF
      + 31,
    ).toBe(2047);
  });

  // ---- §6.2 Glass Transmission & Single Fog ------------------------------
  it('§6.2 Glass refraction obeys Snell law, Beer-Lambert absorption and single camera->glass fog', () => {
    const I: [number, number, number] = [0.5, 0, -Math.sqrt(0.75)];
    const N: [number, number, number] = [0, 0, 1];
    const T = refractRayCpu(I, N, 1 / 1.5);
    expect(T).not.toBeNull();
    // Snell: sin(theta_t) = sin(theta_i) / 1.5 = 0.5 / 1.5 = 1/3
    expect(Math.abs(T![0] - 1 / 3)).toBeLessThan(1e-6);

    // Emerald volumetric glass absorbs red/blue more than green
    const absThin = volumeAbsorptionCpu([0.1, 0.9, 0.4], 0.8, 0.05);
    const absThick = volumeAbsorptionCpu([0.1, 0.9, 0.4], 0.8, 0.6);
    expect(absThick[1]).toBeGreaterThan(absThick[0]);
    expect(absThin[0]).toBeGreaterThan(absThick[0]);

    // Single fog vs erroneous double fog: double fog over-darkens background & inflates haze
    const fogTest = composeGlassSingleFogCpu({
      bgClear: [2.0, 2.0, 2.0],
      glassReflection: [0.1, 0.1, 0.1],
      fresnel: 0.04,
      absorption: [1, 1, 1],
      fogGlassT: [0.7, 0.7, 0.7],
      fogGlassS: [0.15, 0.15, 0.15],
      fogBgT: [0.5, 0.5, 0.5],
      fogBgS: [0.25, 0.25, 0.25],
    });
    // Exact clear-glass invariant (absorption=1, F=0): single fog MUST equal bgClear*T_bg + S_bg
    const clearNoRefl = composeGlassSingleFogCpu({
      bgClear: [2.0, 2.0, 2.0],
      glassReflection: [0, 0, 0],
      fresnel: 0,
      absorption: [1, 1, 1],
      fogGlassT: [0.7, 0.7, 0.7],
      fogGlassS: [0.15, 0.15, 0.15],
      fogBgT: [0.5, 0.5, 0.5],
      fogBgS: [0.25, 0.25, 0.25],
    });
    expect(clearNoRefl.correctSingleFog[0]).toBeCloseTo(2.0 * 0.5 + 0.25, 6);
    expect(clearNoRefl.buggyDoubleFog[0]).not.toBeCloseTo(clearNoRefl.correctSingleFog[0], 2);
    expect(fogTest.correctSingleFog[0]).toBeGreaterThan(fogTest.buggyDoubleFog[0]);
  });

  // ---- §6.3 Water Surface ------------------------------------------------
  it('§6.3 Water exhibits Beer-Lambert RGB depth gradient, grazing Fresnel, wave motion and soft shoreline', () => {
    const shallow = evaluateWaterColumnCpu({
      waterDepthMeters: 0.05,
      cosView: 0.9,
      bgClear: [0.9, 0.9, 0.9],
      reflection: [0.4, 0.6, 0.9],
    });
    const deep = evaluateWaterColumnCpu({
      waterDepthMeters: 2.0,
      cosView: 0.9,
      bgClear: [0.9, 0.9, 0.9],
      reflection: [0.4, 0.6, 0.9],
    });
    // Deep water absorbs Red fastest, Blue least
    expect(deep.transmittance[2]).toBeGreaterThan(deep.transmittance[1]);
    expect(deep.transmittance[1]).toBeGreaterThan(deep.transmittance[0]);
    expect(deep.radiance[2]).toBeGreaterThan(deep.radiance[0]);
    // Shoreline feathers smoothly to 0 at depth -> 0
    expect(shallow.shoreAlpha).toBeLessThan(0.15);
    expect(deep.shoreAlpha).toBe(1);
    // Schlick Fresnel rises strongly at grazing angle
    expect(schlickFresnelIorCpu(0.08, 1.333)).toBeGreaterThan(0.6);
    expect(schlickFresnelIorCpu(0.95, 1.333)).toBeLessThan(0.03);
    // Wave slopes animate deterministically with time
    const w0 = waterWaveSlopeCpu(1.2, -0.7, 0.0);
    const w1 = waterWaveSlopeCpu(1.2, -0.7, 0.5);
    expect(Math.hypot(w1[0] - w0[0], w1[1] - w0[1])).toBeGreaterThan(0.01);
  });

  // ---- §6.4 SkinDiffusion ------------------------------------------------
  it('§6.4 SkinDiffusion conserves energy, scatters Red > Green > Blue, blocks cross-material bleed and glows backlit', () => {
    let sumR = 0; let sumG = 0; let sumB = 0;
    for (const tap of SKIN_DIFFUSION_KERNEL) {
      sumR += tap.weight[0];
      sumG += tap.weight[1];
      sumB += tap.weight[2];
    }
    expect(sumR).toBeCloseTo(1, 6);
    expect(sumG).toBeCloseTo(1, 6);
    expect(sumB).toBeCloseTo(1, 6);

    // Outermost tap weight must be strictly ordered R > G > B
    const farTap = SKIN_DIFFUSION_KERNEL[SKIN_DIFFUSION_KERNEL.length - 1]!;
    expect(farTap.weight[0]).toBeGreaterThan(farTap.weight[1]);
    expect(farTap.weight[1]).toBeGreaterThan(farTap.weight[2]);

    // Sharp boundary: bright skin (0..9) next to black non-skin stone (10..19)
    const row = Array.from({ length: 20 }, (_, i) => ({
      irradiance: i < 10 ? ([1, 1, 1] as const) : ([0, 0, 0] as const),
      isSkin: i < 10,
      profileId: i < 10 ? 1 : 0,
      depth: 2.0,
    }));
    const diffused = simulateSkinBoundary1D(row, 4);
    // Non-skin pixels must receive STRICTLY zero bleed!
    for (let i = 10; i < 20; i += 1) {
      expect(diffused[i]).toEqual([0, 0, 0]);
    }
    // Uniform skin pixels must conserve white-furnace energy (= 1.0) even at boundary!
    expect(diffused[9]![0]).toBeCloseTo(1, 5);

    // Backlit thin ear glows warmer red than thick core
    const thinEar = evalBacklitTranslucencyCpu({
      N: [0, 0, 1],
      V: [0, 0, 1],
      L: [0, 0, -1],
      thicknessMeters: 0.06,
      lightRadiance: [2, 2, 2],
    });
    const thickSkull = evalBacklitTranslucencyCpu({
      N: [0, 0, 1],
      V: [0, 0, 1],
      L: [0, 0, -1],
      thicknessMeters: 0.45,
      lightRadiance: [2, 2, 2],
    });
    expect(thinEar[0]).toBeGreaterThan(thinEar[1] * 2);
    expect(thinEar[0]).toBeGreaterThan(thickSkull[0] * 10);
  });

  // ---- §6.5 Extended PBR, Hair, Decals, POM ------------------------------
  it('§6.5 Extended PBR lobes (Sheen, Anisotropy, Iridescence, Hair) satisfy physical invariants', () => {
    // Charlie Sheen peaks strongly at grazing angles (NdotH small, NdotV small)
    const sheenCenter = evalCharlieSheenCpu(0.99, 0.99, 0.99, 0.35);
    const sheenGrazing = evalCharlieSheenCpu(0.4, 0.2, 0.4, 0.35);
    expect(sheenGrazing).toBeGreaterThan(sheenCenter * 3);

    // Anisotropy stretches highlight along tangent vs bitangent
    const N: [number, number, number] = [0, 0, 1];
    const V: [number, number, number] = [0, 0, 1];
    const Lx: [number, number, number] = [0.45, 0, Math.sqrt(1 - 0.45 * 0.45)];
    const Ly: [number, number, number] = [0, 0.45, Math.sqrt(1 - 0.45 * 0.45)];
    const specAlongT = evalAnisotropicGgxCpu(N, V, Lx, 0.35, 0.85, 0);
    const specAlongB = evalAnisotropicGgxCpu(N, V, Ly, 0.35, 0.85, 0);
    expect(specAlongT).toBeGreaterThan(specAlongB * 5);

    // Iridescence shifts RGB spectral balance with film thickness
    const irid220 = evalIridescenceCpu(0.85, 1.4, 220, [0.04, 0.04, 0.04]);
    const irid410 = evalIridescenceCpu(0.85, 1.4, 410, [0.04, 0.04, 0.04]);
    const chromDiff = Math.abs((irid220[0] - irid220[2]) - (irid410[0] - irid410[2]));
    expect(chromDiff).toBeGreaterThan(0.03);

    // Hair dual-lobe shifts R and TRT peak angles apart & tints TRT by melanin
    const hairUp = evalHairDualLobeCpu([0, 0, 1], [0, 0, 1], [0, 0.3, 0.95], [0.55, 0.25, 0.10], 0.3, 0.14);
    const hairDown = evalHairDualLobeCpu([0, 0, 1], [0, 0, 1], [0, -0.3, 0.95], [0.55, 0.25, 0.10], 0.3, 0.14);
    expect(hairUp.primary).not.toBeCloseTo(hairDown.primary, 2);
    expect(hairUp.secondary[0]).toBeGreaterThan(hairUp.secondary[2]);
  });

  it('§6.5 OBB Decals clip outside bounds, fade at grazing angles and emit reactive mask', () => {
    const decal = {
      id: 'd0',
      position: [0, 0, 0] as const,
      size: [1, 0.4, 1] as const,
      albedo: [0.9, 0.2, 0.1] as const,
      opacity: 0.9,
      roughness: 0.2,
      angleFadeMinDot: 0.25,
    };
    const hitCenter = evaluateDecalCpu(decal, [0.1, 0.0, -0.1], [0, 1, 0]);
    expect(hitCenter.inside).toBe(true);
    expect(hitCenter.alpha).toBeCloseTo(0.9, 4);
    expect(hitCenter.reactive).toBeGreaterThan(0.8);

    const hitOutside = evaluateDecalCpu(decal, [0.8, 0.0, 0.0], [0, 1, 0]);
    expect(hitOutside.inside).toBe(false);
    expect(hitOutside.alpha).toBe(0);

    const hitBackface = evaluateDecalCpu(decal, [0.0, 0.0, 0.0], [0, -1, 0]);
    expect(hitBackface.alpha).toBe(0);
  });

  it('§6.5 POM shifts UV under oblique view, casts grazing self-shadows and computes depth offset', () => {
    // Raised ridge at u > 0.48 (h=0.95), recessed trough at u <= 0.48 (h=0.1)
    const stepRidge = (u: number): number => (u > 0.48 ? 0.95 : 0.1);
    const oblique = pomRaymarchCpu({
      heightFn: stepRidge,
      baseUV: [0.45, 0.5],
      viewTangent: [0.6, 0, 0.8],
      lightTangent: [0.85, 0, 0.35], // grazing light from +u across raised ridge
      pomScale: 0.08,
    });
    // Recessed trough shifts UV significantly along -Vts.xy and has deep offset
    expect(oblique.displacedUV[0]).toBeLessThan(0.41);
    expect(oblique.depthOffset).toBeGreaterThan(0.05);
    // Light ray coming from +u crosses raised ridge -> strong self-shadowing!
    expect(oblique.selfShadow).toBeLessThan(0.5);

    // Raised plateau (h=1.0) must hit immediately at layer 0 with ZERO shift & ZERO depth offset!
    const topHit = pomRaymarchCpu({
      heightFn: () => 1.0,
      baseUV: [0.65, 0.5],
      viewTangent: [0.6, 0, 0.8],
      lightTangent: [0.85, 0, 0.35],
      pomScale: 0.08,
    });
    expect(topHit.displacedUV[0]).toBeCloseTo(0.65, 5);
    expect(topHit.depthOffset).toBeCloseTo(0, 5);

    const overhead = pomRaymarchCpu({
      heightFn: stepRidge,
      baseUV: [0.45, 0.5],
      viewTangent: [0, 0, 1],
      lightTangent: [0, 0, 1],
      pomScale: 0.08,
    });
    expect(overhead.selfShadow).toBeCloseTo(1, 4);
  });
});
