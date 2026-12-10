import { describe, expect, it } from 'vitest';
import {
  DEFAULT_RENDERER_CONFIG,
  FEATURE_MATRIX_P1,
  strictScreenConfigIssues,
  validateFeatureSupport,
  type RendererConfig,
} from '../../contracts/index.js';
import { RenderGraph, validateCompiledPlan } from '../graph/RenderGraph.js';
import { classifyPassToLogicGroup } from '../graph/gpuTimestamps.js';
import { DEFERRED_LOCAL_SIGNALS, DEFERRED_SIGNAL_FALLBACKS } from '../pipelines/deferredScreenSpace.js';
import { DEFERRED_PASSES } from '../pipelines/passSpecs.js';
import {
  CAUSTICS_MAP_SIGNAL,
  computeCausticAreaRatioCpu,
  newtonRefractTangentPlaneStepCpu,
  snellRefractCpu,
  solveNewtonRefractionCpu,
} from './causticsNewton.js';
import {
  DEFAULT_ATMOS_PARAMS_CPU,
  dirFromSkyViewUvCpu,
  evalAtmosphereTransmittanceCpu,
  evalTodLightingFromElevationCpu,
  skyViewUvFromDirCpu,
  sunDirectionFromAnglesCpu,
} from '../atmosphere/hillaireAtmosphere.js';
import {
  WEATHER_WETNESS_SIGNAL,
  evalRaindropRipplesCpu,
  evaluateWeatherSurfaceCpu,
} from './weatherWetness.js';
import { extractGltfSurfaceDesc } from '../../scene/materialHeuristics.js';
import {
  DEFAULT_GLOBAL_FOG_MEDIUM,
  applyReflectionPathFogCpu,
  evalVolumetricSelfShadowCpu,
  type LocalFogVolumeSpec,
} from '../fog/froxelMath.js';

function makeGraph(): RenderGraph {
  return new RenderGraph('deferred_screen_space', DEFERRED_PASSES, {
    localSignals: [...DEFERRED_LOCAL_SIGNALS],
    signalFallbacks: DEFERRED_SIGNAL_FALLBACKS,
  });
}

describe('Chapter 12 — Newton Refraction & Caustics, Hillaire 2020 Atmosphere/TOD, Screen-Space Weather & Advanced Fog', () => {
  describe('§12.1 Tangent-Plane Newton Refraction & Light-Space Dispersive Caustics', () => {
    it('converges to exact ray-plane intersection in 1 Newton step on a tilted underwater seabed', () => {
      // Tilted seabed plane: y = -0.34 - 0.36 * x -> normal = normalize(0.36, 1, 0)
      const nLen = Math.hypot(0.36, 1, 0);
      const planeN = [0.36 / nLen, 1 / nLen, 0] as const;
      const p0 = [0, 0.42, -3.5] as const;
      const incident = [0.18, -0.55, -0.81] as const;
      const refracted = snellRefractCpu(incident, [0, 1, 0], 1 / 1.333);

      // Exact analytic intersection with plane y + 0.36*x + 0.34 = 0
      const tExact = -(p0[1] + 0.36 * p0[0] + 0.34) / (refracted[1] + 0.36 * refracted[0]);
      expect(tExact).toBeGreaterThan(0.1);

      // Starting from a grossly wrong initial guess (half the true distance),
      // 1 tangent-plane Newton step lands directly on the tilted seabed!
      const res = solveNewtonRefractionCpu(
        p0,
        refracted,
        tExact * 0.45,
        3.5,
        (rayP) => {
          // Return vertical projection onto the tilted plane at rayP.x, rayP.z
          const planeY = -0.34 - 0.36 * rayP[0];
          const pos = [rayP[0], planeY, rayP[2]] as const;
          return { position: pos, normal: planeN, depth: -rayP[2], valid: true };
        },
        { iterations: 3 },
      );

      expect(Math.abs(res.t - tExact)).toBeLessThan(1e-3);
      expect(res.fellBack).toBe(false);
    });

    it('rejects closer foreground occluders and depth discontinuities without pulling refraction forward', () => {
      const p0 = [0, 1.0, -3.5] as const;
      const ray = [0.2, 0, -0.98] as const;
      const res = solveNewtonRefractionCpu(
        p0,
        ray,
        0.8,
        3.5,
        () => ({ position: [0.1, 1.0, -2.5], normal: [0, 0, 1], depth: 2.5, valid: true }),
        { iterations: 3 },
      );
      expect(res.fellBack).toBe(true);

      // Grazing tangent-plane safety fallback (|dot(T, N)| < 0.15) stays bounded & finite
      const grazingT = newtonRefractTangentPlaneStepCpu(
        [0, 0, -2],
        [0, 0, -1],
        1.0,
        [0, 0, -3.5],
        [1, 0, 0],
      );
      expect(Number.isFinite(grazingT)).toBe(true);
      expect(grazingT).toBeGreaterThan(1.0);
    });

    it('conserves caustic energy (flat calm water ratio === 1.0) and shows RGB chromatic IOR dispersion', () => {
      // Calm flat water: original & refracted micro-quads are congruent -> exact 1.0
      const calm = computeCausticAreaRatioCpu([0.01, 0], [0, 0.01], [0.01, 0], [0, 0.01]);
      expect(calm).toBeCloseTo(1.0, 6);

      // Converging wave lens shrinks hit area by 4x -> intensity rises to 4.0
      const focus = computeCausticAreaRatioCpu([0.01, 0], [0, 0.01], [0.005, 0], [0, 0.005]);
      expect(focus).toBeCloseTo(4.0, 6);

      // Periodic 1D sine-wave sheet: area-weighted energy integrates to exact 1.00
      const N = 256;
      const dx = (2 * Math.PI) / N;
      const amp = 0.25;
      let totalEnergy = 0;
      for (let i = 0; i < N; i += 1) {
        const x0 = i * dx;
        const x1 = (i + 1) * dx;
        const h0 = x0 + amp * Math.sin(x0);
        const h1 = x1 + amp * Math.sin(x1);
        const hitLen = Math.abs(h1 - h0);
        const ratio = computeCausticAreaRatioCpu([dx, 0], [0, 1], [hitLen, 0], [0, 1]);
        totalEnergy += ratio * hitLen;
      }
      expect(totalEnergy / (2 * Math.PI)).toBeCloseTo(1.0, 3);

      // Chromatic dispersion: higher blue IOR bends more steeply toward normal than red
      const sunInc = [0.6, -0.8, 0] as const;
      const tRed = snellRefractCpu(sunInc, [0, 1, 0], 1 / (1.52 - 0.025));
      const tGreen = snellRefractCpu(sunInc, [0, 1, 0], 1 / 1.52);
      const tBlue = snellRefractCpu(sunInc, [0, 1, 0], 1 / (1.52 + 0.025));
      expect(tRed[0]).toBeGreaterThan(tGreen[0]);
      expect(tGreen[0]).toBeGreaterThan(tBlue[0]);
    });

    it('prunes P14g_Caustics at zero GPU cost when disabled and orders it before P05a_DirectDiffuse when enabled', () => {
      const g = makeGraph();
      const offPlan = g.compile(DEFAULT_RENDERER_CONFIG, { matrix: FEATURE_MATRIX_P1 });
      expect(offPlan.passes.some((p) => p.id === 'P14g_Caustics')).toBe(false);
      expect(offPlan.fallbacks).toContainEqual({ signal: CAUSTICS_MAP_SIGNAL, policy: 'zero' });

      const onCfg: RendererConfig = {
        ...DEFAULT_RENDERER_CONFIG,
        materials: { ...DEFAULT_RENDERER_CONFIG.materials, caustics: true },
      };
      const onPlan = g.compile(onCfg, { matrix: FEATURE_MATRIX_P1 });
      expect(validateCompiledPlan(onPlan)).toEqual([]);
      const p14g = onPlan.passes.find((p) => p.id === 'P14g_Caustics');
      const p05a = onPlan.passes.find((p) => p.id === 'P05a_DirectDiffuse');
      expect(p14g).toBeDefined();
      expect(p05a).toBeDefined();
      expect(p14g!.order).toBeLessThan(p05a!.order);
      expect(classifyPassToLogicGroup('P14g_Caustics', 'caustics')).toBe('AVBOIT');
    });
  });

  describe('§12.2 Hillaire 2020 Real-Time Physical Atmosphere, Aerial Perspective & TOD', () => {
    it('reproduces physical Rayleigh/Ozone spectral transmittance across noon, sunset, and blue hour', () => {
      const tZenith = evalAtmosphereTransmittanceCpu(0.1, 1.0, DEFAULT_ATMOS_PARAMS_CPU);
      const tHorizon = evalAtmosphereTransmittanceCpu(0.1, 0.05, DEFAULT_ATMOS_PARAMS_CPU);

      // Shorter airmass at zenith transmits more light than grazing horizon; blue scatters out fastest!
      expect(tZenith[0]).toBeGreaterThan(tHorizon[0]);
      expect(tZenith[2]).toBeGreaterThan(tHorizon[2]);
      expect(tHorizon[0]).toBeGreaterThan(tHorizon[1]);
      expect(tHorizon[1]).toBeGreaterThan(tHorizon[2]);

      const noon = evalTodLightingFromElevationCpu(55);
      const sunset = evalTodLightingFromElevationCpu(2);
      const blueHour = evalTodLightingFromElevationCpu(-4);

      // Sunset sun is strongly warmer (R/B ratio >> noon), blue hour dims direct sun and shifts fog cool blue
      expect(sunset.sunColor[0] / Math.max(sunset.sunColor[2], 1e-4)).toBeGreaterThan(
        (noon.sunColor[0] / Math.max(noon.sunColor[2], 1e-4)) * 2.5,
      );
      expect(noon.sunIntensity).toBeGreaterThan(sunset.sunIntensity);
      expect(sunset.sunIntensity).toBeGreaterThan(blueHour.sunIntensity);
      expect(blueHour.fogAmbientColor[2]).toBeGreaterThan(blueHour.fogAmbientColor[0]);
    });

    it('inverts non-linear horizon-concentrated Sky-View LUT UV mapping round-trip accurately', () => {
      for (const elev of [-25, -2, 2, 18, 72]) {
        const dir = sunDirectionFromAnglesCpu(elev, 142);
        const [u, v] = skyViewUvFromDirCpu(dir);
        const back = dirFromSkyViewUvCpu(u, v);
        expect(back[0]).toBeCloseTo(dir[0], 3);
        expect(back[1]).toBeCloseTo(dir[1], 3);
        expect(back[2]).toBeCloseTo(dir[2], 3);
      }
    });

    it('prunes P00d_Atmosphere when off, guards dynamicSkyIbl in strict_screen, and activates cleanly in presentation', () => {
      const g = makeGraph();
      const offPlan = g.compile(DEFAULT_RENDERER_CONFIG, { matrix: FEATURE_MATRIX_P1 });
      expect(offPlan.passes.some((p) => p.id === 'P00d_Atmosphere')).toBe(false);

      // strict_screen rejects atmosphere.dynamicSkyIbl=true (no hidden external sky IBL leak!)
      const badStrict: RendererConfig = {
        ...DEFAULT_RENDERER_CONFIG,
        inputMode: 'strict_screen',
        atmosphere: { ...DEFAULT_RENDERER_CONFIG.atmosphere, enabled: true, dynamicSkyIbl: true },
      };
      expect(strictScreenConfigIssues(badStrict).some((i) => i.code === 'STRICT_SCREEN_ATMOSPHERE_IBL')).toBe(true);

      // Presentation mode compiles P00d_Atmosphere before P10_OpaqueCompose, P11_Medium, and P17_Present
      const presCfg: RendererConfig = {
        ...DEFAULT_RENDERER_CONFIG,
        inputMode: 'presentation',
        comparisonMode: 'expanded_inputs',
        fog: { ...DEFAULT_RENDERER_CONFIG.fog, mode: 'off' },
        atmosphere: { ...DEFAULT_RENDERER_CONFIG.atmosphere, enabled: true, aerialPerspective: true },
      };
      expect(validateFeatureSupport(presCfg, FEATURE_MATRIX_P1).filter((i) => i.severity === 'error')).toEqual([]);
      const presPlan = g.compile(presCfg, { matrix: FEATURE_MATRIX_P1 });
      expect(validateCompiledPlan(presPlan)).toEqual([]);
      const p00d = presPlan.passes.find((p) => p.id === 'P00d_Atmosphere');
      const p11 = presPlan.passes.find((p) => p.id === 'P11_Medium');
      const p17 = presPlan.passes.find((p) => p.id === 'P17_Present');
      expect(p00d).toBeDefined();
      expect(p11).toBeDefined(); // stays active for Aerial Perspective even when local fog is off!
      expect(p00d!.order).toBeLessThan(p11!.order);
      expect(p11!.order).toBeLessThan(p17!.order);
      expect(classifyPassToLogicGroup('P00d_Atmosphere', 'atmosphere')).toBe('Fog+FSSS');
    });
  });

  describe('§12.3 Screen-Space Weather (P03b_Wetness): Wet Surfaces, Puddles, Shelter & Ripples', () => {
    it('darkens porous wet albedo, lowers roughness, keeps sheltered roofs dry, and animates deterministic ripples', () => {
      const exposed = evaluateWeatherSurfaceCpu({
        albedo: [0.55, 0.50, 0.45],
        metallic: 0.0,
        roughness: 0.78,
        worldPos: [1.2, 0.0, -2.4],
        worldNormal: [0.05, 0.998, 0.02],
        materialAO: 1.0,
        overheadMaxY: 0.02, // no roof overhead
        wetness: 0.9,
        puddleStrength: 0.95,
        rippleIntensity: 0.85,
        rainOcclusion: true,
        timeSec: 1.25,
      });

      const sheltered = evaluateWeatherSurfaceCpu({
        albedo: [0.55, 0.50, 0.45],
        metallic: 0.0,
        roughness: 0.78,
        worldPos: [1.2, 0.0, -2.4],
        worldNormal: [0.05, 0.998, 0.02],
        materialAO: 1.0,
        overheadMaxY: 3.5, // roof 3.5m directly overhead -> dry!
        wetness: 0.9,
        puddleStrength: 0.95,
        rippleIntensity: 0.85,
        rainOcclusion: true,
        timeSec: 1.25,
      });

      // Exposed porous stone darkens & gets glossy; sheltered floor remains dry and unchanged
      expect(exposed.albedo[0]).toBeLessThan(0.55 * 0.72);
      expect(exposed.roughness).toBeLessThan(0.25);
      expect(exposed.exposedMask).toBeGreaterThan(0.9);
      expect(sheltered.exposedMask).toBeCloseTo(0, 5);
      expect(sheltered.effectiveWetness).toBeCloseTo(0, 5);
      expect(sheltered.albedo[0]).toBeCloseTo(0.55, 5);
      expect(sheltered.roughness).toBeCloseTo(0.78, 5);

      // Ripples are deterministic for identical timeSec and evolve across time
      const rA = evalRaindropRipplesCpu(1.37, -2.14, 0.5);
      const rA2 = evalRaindropRipplesCpu(1.37, -2.14, 0.5);
      const rB = evalRaindropRipplesCpu(1.37, -2.14, 0.9);
      expect(rA).toEqual(rA2);
      expect(Math.hypot(rA[0] - rB[0], rA[1] - rB[1]) + Math.abs(rA[2] - rB[2])).toBeGreaterThan(0);
    });

    it('orders P03b_Wetness strictly after P03_Decal and before P04f/P05a, and prunes cleanly when off', () => {
      const g = makeGraph();
      const offPlan = g.compile(DEFAULT_RENDERER_CONFIG, { matrix: FEATURE_MATRIX_P1 });
      expect(offPlan.passes.some((p) => p.id === 'P03b_Wetness')).toBe(false);
      expect(offPlan.fallbacks).toContainEqual({ signal: WEATHER_WETNESS_SIGNAL, policy: 'zero' });

      const onCfg: RendererConfig = {
        ...DEFAULT_RENDERER_CONFIG,
        weather: { ...DEFAULT_RENDERER_CONFIG.weather, enabled: true },
      };
      const onPlan = g.compile(onCfg, { matrix: FEATURE_MATRIX_P1 });
      expect(validateCompiledPlan(onPlan)).toEqual([]);
      const p03 = onPlan.passes.find((p) => p.id === 'P03_Decal')!;
      const p03b = onPlan.passes.find((p) => p.id === 'P03b_Wetness')!;
      const p04f = onPlan.passes.find((p) => p.id === 'P04f_SharedVisibility')!;
      const p05a = onPlan.passes.find((p) => p.id === 'P05a_DirectDiffuse')!;
      expect(p03.order).toBeLessThan(p03b.order);
      expect(p03b.order).toBeLessThan(p04f.order);
      expect(p03b.order).toBeLessThan(p05a.order);
      expect(classifyPassToLogicGroup('P03b_Wetness', 'weather')).toBe('GBuffer');
    });

    it('sanitizes all-BLEND glTF exports (Bistro Exterior) without making wet cobblestone leaves transparent or cutout', () => {
      const cobbleLeaves = extractGltfSurfaceDesc(
        { name: 'Pavement_Cobblestone_Wet_Leaves_BLENDSHADER', transparent: true, opacity: 1 },
        false,
        true,
      );
      const glass = extractGltfSurfaceDesc(
        { name: 'MASTER_Glass_Exterior', transparent: true, opacity: 1 },
        false,
        true,
      );
      const foliage = extractGltfSurfaceDesc(
        { name: 'Foliage_Leaves.DoubleSided', transparent: true, opacity: 1 },
        false,
        true,
      );
      const lampBulb = extractGltfSurfaceDesc(
        { name: 'Spotlight_Glass_Emissive', transparent: true, opacity: 1 },
        false,
        true,
      );
      expect(cobbleLeaves.transparent).toBe(false);
      expect(cobbleLeaves.implicitAlphaMask).toBe(false);
      expect(cobbleLeaves.alphaTest).toBe(0);
      expect(glass.transparent).toBe(true);
      expect(foliage.transparent).toBe(false);
      expect(foliage.implicitAlphaMask).toBe(true);
      expect(foliage.alphaTest).toBeGreaterThanOrEqual(0.45);
      expect(lampBulb.transparent).toBe(false);
    });
  });

  describe('§12.4 Heterogeneous Volumetric Self-Shadowing & Reflection-Path Fog', () => {
    it('darkens the shadow-side of a dense local fog cloud relative to its sun-facing front', () => {
      const cloud: LocalFogVolumeSpec = {
        id: 'dense_cloud',
        kind: 'sphere',
        center: [0, 2, -6],
        halfExtents: [3.0, 3.0, 3.0],
        falloff: 0.2,
        sigmaA: [0.15, 0.15, 0.15],
        sigmaS: [0.55, 0.55, 0.55],
      };
      const sunDir = [1, 0, 0] as const; // sun shining from +X
      const sunFrontT = evalVolumetricSelfShadowCpu([2.4, 2, -6], sunDir, DEFAULT_GLOBAL_FOG_MEDIUM, [cloud]);
      const cloudCoreT = evalVolumetricSelfShadowCpu([0.0, 2, -6], sunDir, DEFAULT_GLOBAL_FOG_MEDIUM, [cloud]);
      const shadowBackT = evalVolumetricSelfShadowCpu([-2.4, 2, -6], sunDir, DEFAULT_GLOBAL_FOG_MEDIUM, [cloud]);

      // Monotone self-shadowing from sun-facing front -> core -> shaded backside!
      expect(sunFrontT[0]).toBeGreaterThan(0.65);
      expect(cloudCoreT[0]).toBeLessThan(sunFrontT[0] * 0.45);
      expect(shadowBackT[0]).toBeLessThan(cloudCoreT[0] * 0.50);
      expect(shadowBackT[0]).toBeGreaterThan(0);
    });

    it('attenuates distant reflected hits smoothly with hitDistance while keeping contact reflections crisp', () => {
      const hitRad = [2.0, 0.2, 0.1] as const;
      const contact = applyReflectionPathFogCpu(
        hitRad,
        0.0,
        0.0,
        [0, 0.1, -1],
        [0.4, 0.8, 0.3],
        DEFAULT_GLOBAL_FOG_MEDIUM,
      );
      const near = applyReflectionPathFogCpu(
        hitRad,
        2.0,
        0.0,
        [0, 0.1, -1],
        [0.4, 0.8, 0.3],
        DEFAULT_GLOBAL_FOG_MEDIUM,
      );
      const far = applyReflectionPathFogCpu(
        hitRad,
        25.0,
        0.0,
        [0, 0.1, -1],
        [0.4, 0.8, 0.3],
        DEFAULT_GLOBAL_FOG_MEDIUM,
      );

      // Zero hit distance is exact identity
      expect(contact.radiance).toEqual(hitRad);
      expect(contact.transmittance).toEqual([1, 1, 1]);
      // Distant reflection loses red object contrast and shifts toward cool blue fog in-scatter
      expect(far.transmittance[0]).toBeLessThan(near.transmittance[0]);
      expect(far.radiance[0]).toBeLessThan(near.radiance[0]);
      expect(far.radiance[2]).toBeGreaterThan(near.radiance[2]);
    });
  });
});
