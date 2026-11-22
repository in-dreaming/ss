/**
 * §6.2 Glass Transmission & Screen-Space Refraction + §6.3 Water Surface Math.
 *
 * Strictly obeys doc §9.2:
 *  - Refraction samples UNFOGGED `ClearOpaqueHDR` and `1x sceneDepth` (NEVER
 *    `FoggedHDR` / `OpaqueFogHDR`), avoiding background double-fogging.
 *  - Volume absorption uses Beer-Lambert `exp(-sigma_a * pathLength)` from
 *    `KHR_materials_volume` (`attenuationColor`, `attenuationDistance`, `thickness`).
 *  - Camera->surface fog is applied EXACTLY ONCE after combining refracted
 *    transmission and Fresnel reflection.
 *  - Water adds Beer-Lambert RGB underwater depth absorption, deterministic
 *    dual-layer animated wave normals, Schlick Fresnel (IOR=1.333), SSR/planar
 *    reflection linkage, and shoreline soft feathering.
 */

export interface GlassVolumeParams {
  readonly ior: number;
  readonly thickness: number;
  readonly attenuationColor: readonly [number, number, number];
  readonly attenuationDistance: number;
  readonly roughness: number;
  readonly transmission: number;
}

export interface WaterParams {
  readonly absorption: readonly [number, number, number];
  readonly scatterColor: readonly [number, number, number];
  readonly ior: number;
  readonly waveStrength: number;
  readonly shoreSoftDepth: number;
}

export const DEFAULT_WATER_PARAMS: WaterParams = {
  // Realistic pure/coastal water: red absorbs fastest, green medium, blue deepest.
  absorption: [0.55, 0.16, 0.06],
  scatterColor: [0.04, 0.18, 0.24],
  ior: 1.333,
  waveStrength: 0.12,
  shoreSoftDepth: 0.28,
};

/** Compute physical Schlick F0 from refractive index `ior`: `((ior - 1)/(ior + 1))^2`. */
export function iorToF0(ior: number): number {
  const safeIor = Math.max(1.0, ior);
  const r = (safeIor - 1) / (safeIor + 1);
  return r * r;
}

export function schlickFresnelIorCpu(cosTheta: number, ior: number): number {
  const f0 = iorToF0(ior);
  const c = Math.max(0, Math.min(1, cosTheta));
  return f0 + (1 - f0) * (1 - c) ** 5;
}

/**
 * Snell's law refraction direction in 3D (incident `I` points INTO surface,
 * normal `N` points OUT toward viewer, `eta = 1 / ior`).
 * Returns `null` on total internal reflection.
 */
export function refractRayCpu(
  I: readonly [number, number, number],
  N: readonly [number, number, number],
  eta: number,
): [number, number, number] | null {
  const cosI = -(I[0] * N[0] + I[1] * N[1] + I[2] * N[2]);
  const sin2T = eta * eta * Math.max(0, 1 - cosI * cosI);
  if (sin2T > 1) return null;
  const cosT = Math.sqrt(Math.max(0, 1 - sin2T));
  const k = eta * cosI - cosT;
  const rx = eta * I[0] + k * N[0];
  const ry = eta * I[1] + k * N[1];
  const rz = eta * I[2] + k * N[2];
  const inv = 1 / Math.max(Math.hypot(rx, ry, rz), 1e-12);
  return [rx * inv, ry * inv, rz * inv];
}

/**
 * Beer-Lambert volume absorption (`KHR_materials_volume`):
 *   sigma_a = -ln(max(attenuationColor, 1e-4)) / max(attenuationDistance, 1e-3)
 *   A = exp(-sigma_a * pathLength)
 */
export function volumeAbsorptionCpu(
  attenuationColor: readonly [number, number, number],
  attenuationDistance: number,
  pathLength: number,
): [number, number, number] {
  if (pathLength <= 1e-5) return [1, 1, 1];
  const dist = Math.max(attenuationDistance, 1e-3);
  return [
    Math.exp((Math.log(Math.max(attenuationColor[0], 1e-4)) / dist) * pathLength),
    Math.exp((Math.log(Math.max(attenuationColor[1], 1e-4)) / dist) * pathLength),
    Math.exp((Math.log(Math.max(attenuationColor[2], 1e-4)) / dist) * pathLength),
  ];
}

/**
 * Single-fog vs erroneous double-fog oracle (`doc §9.2`):
 * Correct physical order for a transmissive pane at `glassZ` over opaque background at `bgZ`:
 *  1. Sample UNFOGGED `ClearOpaqueHDR` -> `bgClear`.
 *  2. Apply background segment fog from `glassZ -> bgZ` (delta transmittance `T_bg / T_glass`,
 *     delta scatter `S_bg - (T_bg / T_glass) * S_glass`) ONLY if fog exists behind glass, OR
 *     volume absorption through glass.
 *  3. Multiply by glass volume absorption `A_vol` and `(1 - F)`, add reflection `F * refl`.
 *  4. Apply EXACTLY ONE camera->glass fog step: `T_glass * surface + S_glass`.
 *
 * Notice what happens if a buggy renderer samples already-fogged `FoggedHDR` AND applies
 * camera->glass fog again: `T_glass * (T_bg * bgClear + S_bg) + S_glass`, which has
 * `T_glass * T_bg` instead of `T_bg` (double-darkened background + double-added fog scatter)!
 */
export function composeGlassSingleFogCpu(args: {
  readonly bgClear: readonly [number, number, number];
  readonly glassReflection: readonly [number, number, number];
  readonly fresnel: number;
  readonly absorption: readonly [number, number, number];
  readonly fogGlassT: readonly [number, number, number];
  readonly fogGlassS: readonly [number, number, number];
  readonly fogBgT: readonly [number, number, number];
  readonly fogBgS: readonly [number, number, number];
}): {
  readonly correctSingleFog: [number, number, number];
  readonly buggyDoubleFog: [number, number, number];
} {
  const correct: [number, number, number] = [0, 0, 0];
  const buggy: [number, number, number] = [0, 0, 0];
  const f = Math.max(0, Math.min(1, args.fresnel));
  for (let c = 0; c < 3; c += 1) {
    const tGlass = Math.max(args.fogGlassT[c]!, 1e-4);
    const tBg = Math.max(args.fogBgT[c]!, 0);
    // Exact Beer-Lambert segment from glass to background:
    const segT = Math.min(1, tBg / tGlass);
    const segS = Math.max(0, (args.fogBgS[c]! - args.fogGlassS[c]!) / tGlass);
    const behindGlass = args.bgClear[c]! * segT + segS;
    const glassOut = behindGlass * args.absorption[c]! * (1 - f) + args.glassReflection[c]! * f;
    // Apply camera->glass fog ONCE:
    correct[c] = glassOut * tGlass + args.fogGlassS[c]!;

    // Erroneous double-fog comparison: reading FoggedHDR and fogging again
    const foggedBg = args.bgClear[c]! * tBg + args.fogBgS[c]!;
    const buggyGlassOut = foggedBg * args.absorption[c]! * (1 - f) + args.glassReflection[c]! * f;
    buggy[c] = buggyGlassOut * tGlass + args.fogGlassS[c]!;
  }
  return { correctSingleFog: correct, buggyDoubleFog: buggy };
}

/**
 * Water underwater Beer-Lambert transmittance + shoreline soft alpha oracle (§6.3).
 */
export function evaluateWaterColumnCpu(args: {
  readonly waterDepthMeters: number;
  readonly cosView: number;
  readonly bgClear: readonly [number, number, number];
  readonly reflection: readonly [number, number, number];
  readonly params?: WaterParams;
}): {
  readonly transmittance: [number, number, number];
  readonly fresnel: number;
  readonly shoreAlpha: number;
  readonly radiance: [number, number, number];
} {
  const p = args.params ?? DEFAULT_WATER_PARAMS;
  const d = Math.max(0, args.waterDepthMeters);
  const T: [number, number, number] = [
    Math.exp(-p.absorption[0] * d),
    Math.exp(-p.absorption[1] * d),
    Math.exp(-p.absorption[2] * d),
  ];
  const F = schlickFresnelIorCpu(args.cosView, p.ior);
  const tShore = Math.max(0, Math.min(1, d / Math.max(p.shoreSoftDepth, 1e-4)));
  const shoreAlpha = tShore * tShore * (3 - 2 * tShore);
  const radiance: [number, number, number] = [0, 0, 0];
  for (let c = 0; c < 3; c += 1) {
    const underwater = args.bgClear[c]! * T[c]! + p.scatterColor[c]! * (1 - T[c]!);
    const surface = underwater * (1 - F) + args.reflection[c]! * F;
    radiance[c] = args.bgClear[c]! * (1 - shoreAlpha) + surface * shoreAlpha;
  }
  return { transmittance: T, fresnel: F, shoreAlpha, radiance };
}

/** Deterministic dual-layer scrolling wave normal perturbation in XZ plane (CPU oracle). */
export function waterWaveSlopeCpu(
  worldX: number,
  worldZ: number,
  timeSec: number,
  strength = 0.12,
): [number, number] {
  const p1 = worldX * 2.8 + worldZ * 1.9 + timeSec * 1.45;
  const q1 = worldX * 1.7 - worldZ * 3.1 - timeSec * 1.15;
  const p2 = worldX * 6.4 - worldZ * 5.2 + timeSec * 2.35;
  const q2 = worldX * 4.9 + worldZ * 7.1 - timeSec * 1.95;
  const dx = (Math.cos(p1) * 0.6 + Math.cos(p2) * 0.4) * strength;
  const dz = (Math.cos(q1) * 0.6 + Math.cos(q2) * 0.4) * strength;
  return [dx, dz];
}
