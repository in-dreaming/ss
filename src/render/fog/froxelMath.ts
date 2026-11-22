/**
 * Chapter 4 (`docs/todo_features.md` §4.1–§4.5 & doc §8) pure CPU math oracle.
 *
 * Mirrors the exact equations evaluated on the GPU by:
 *   - `P11a_Froxel` (Henyey-Greenstein phase, local volume additive medium,
 *     3D world-space temporal reprojection, RGB Beer-Lambert + tau_s integration);
 *   - `P13_FSSS` / `P14e_FsssTransparent` (FSSS-A & Elek et al. 2013 FSSS-B APSF).
 *
 * Zero Three.js / WebGPU imports so Vitest can assert every physical invariant
 * deterministically at float64 precision.
 */

export const MAX_LOCAL_FOG_VOLUMES = 16;
export const FROXEL_MIN_GRID_X = 4;
export const FROXEL_MAX_GRID_X = 240;
export const FROXEL_MIN_GRID_Y = 4;
export const FROXEL_MAX_GRID_Y = 135;
export const FROXEL_MIN_SLICES = 8;
export const FROXEL_MAX_SLICES = 128;

/** Fixed Rec.709 luminance weights (doc §8.2: scalar sigma_s projection for FSSS gating). */
export const REC709_LUMA = [0.2126, 0.7152, 0.0722] as const;

export type LocalFogVolumeKind = 'box' | 'sphere' | 'noise_box';

export interface LocalFogVolumeSpec {
  readonly id: string;
  readonly kind: LocalFogVolumeKind;
  readonly enabled?: boolean;
  /** World-space centre in metres. */
  readonly center: readonly [number, number, number];
  /** Box half-extents in metres; for `sphere`, `halfExtents[0]` is the sphere radius. */
  readonly halfExtents: readonly [number, number, number];
  /** Soft edge feather fraction in `[0, 1]` (0 = crisp boundary, 1 = smooth cosine falloff). */
  readonly falloff?: number;
  /** Additive RGB absorption coefficient `sigma_a >= 0` (1/m). */
  readonly sigmaA: readonly [number, number, number];
  /** Additive RGB scattering coefficient `sigma_s >= 0` (1/m). */
  readonly sigmaS: readonly [number, number, number];
  /** Additive volumetric self-emission `j_e >= 0` (radiance/m). */
  readonly emission?: readonly [number, number, number];
  /** Henyey-Greenstein phase anisotropy `g in [-0.95, 0.95]`. */
  readonly phaseG?: number;
  /** Overall density multiplier (`>= 0`, default 1). */
  readonly densityScale?: number;
  /** 3D density texture UV frequency (`noise_box`, default 1.5). */
  readonly noiseScale?: number;
  /** 3D density texture modulation strength in `[0, 1]` (`noise_box`, default 0.85). */
  readonly noiseContrast?: number;
  /** 3D density texture UVW scroll offset (`noise_box`, default `[0, 0, 0]`). */
  readonly noiseOffset?: readonly [number, number, number];
}

export interface GlobalFogMediumParams {
  /** Base extinction `sigma_t0` at `baseHeight` (1/m). */
  readonly density: number;
  /** Single-scattering RGB albedo `omega_rgb in [0, 1]^3` (`sigma_s = sigma_t * omega`). */
  readonly albedo: readonly [number, number, number];
  /** Per-channel absorption colour multiplier (`sigma_a_rgb = sigma_t * (1 - omega) * absorptionWeights`). */
  readonly absorptionWeights: readonly [number, number, number];
  /** Global Henyey-Greenstein phase anisotropy `g in [-0.95, 0.95]`. */
  readonly phaseG: number;
  /** Exponential height falloff `k_h` (1/m). */
  readonly heightFalloff: number;
  /** Reference height `h_0` (m). */
  readonly baseHeight: number;
  /** Base sky/ambient fog radiance colour. */
  readonly ambientColor: readonly [number, number, number];
  /** Directional sun volumetric in-scattering gain multiplier. */
  readonly sunScatterGain: number;
  /** Ambient isotropic sky in-scattering gain multiplier. */
  readonly ambientScatterGain: number;
}

export const DEFAULT_GLOBAL_FOG_MEDIUM: GlobalFogMediumParams = {
  density: 0.035,
  albedo: [0.84, 0.87, 0.90],
  absorptionWeights: [1, 1, 1],
  phaseG: 0.45,
  heightFalloff: 0.06,
  baseHeight: 1.2,
  ambientColor: [0.45, 0.55, 0.68],
  sunScatterGain: 0.32,
  ambientScatterGain: 0.45,
};

export interface FroxelGridDimensions {
  readonly gridX: number;
  readonly gridY: number;
  readonly gridZ: number;
  readonly tilePixels: number;
  readonly depthSlices: number;
  readonly totalVoxels: number;
}

export function lumaRgb(rgb: readonly [number, number, number]): number {
  return REC709_LUMA[0] * rgb[0] + REC709_LUMA[1] * rgb[1] + REC709_LUMA[2] * rgb[2];
}

export function clampNum(x: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, x));
}

/**
 * Compute live 3D Froxel storage texture dimensions from canvas size and config
 * (`fog.tilePixels`, `fog.depthSlices`). 1920x1080 @ tilePixels=12, slices=48
 * resolves cleanly to `160 x 90 x 48` (doc §8.3).
 */
export function computeFroxelDimensions(
  canvasWidth: number,
  canvasHeight: number,
  tilePixels: number,
  depthSlices: number,
): FroxelGridDimensions {
  const tp = Math.max(4, Math.min(64, Math.round(tilePixels)));
  const gridZ = clampNum(Math.round(depthSlices), FROXEL_MIN_SLICES, FROXEL_MAX_SLICES);
  const gridX = clampNum(Math.ceil(Math.max(1, canvasWidth) / tp), FROXEL_MIN_GRID_X, FROXEL_MAX_GRID_X);
  const gridY = clampNum(Math.ceil(Math.max(1, canvasHeight) / tp), FROXEL_MIN_GRID_Y, FROXEL_MAX_GRID_Y);
  return {
    gridX,
    gridY,
    gridZ,
    tilePixels: tp,
    depthSlices: gridZ,
    totalVoxels: gridX * gridY * gridZ,
  };
}

/**
 * Henyey-Greenstein phase function `p_g(cosTheta)`:
 *   p_g(mu) = (1 - g^2) / (4 * pi * (1 + g^2 - 2*g*mu)^(3/2))
 * Integrates to 1 over the unit sphere (`integral_{-1}^{1} 2*pi*p_g(mu) dmu = 1`).
 */
export function henyeyGreensteinPhase(cosTheta: number, g: number): number {
  const gc = clampNum(g, -0.95, 0.95);
  const mu = clampNum(cosTheta, -1, 1);
  const denom = Math.max(1e-4, 1 + gc * gc - 2 * gc * mu);
  return (1 - gc * gc) / (4 * Math.PI * denom * Math.sqrt(denom));
}

/** Isotropic-normalised phase gain `4 * pi * p_g(cosTheta)` (= 1 when g = 0). */
export function henyeyGreensteinGain(cosTheta: number, g: number): number {
  return 4 * Math.PI * henyeyGreensteinPhase(cosTheta, g);
}

/** Non-linear u^1.5 ray-distance curve (metres) for slice boundary `uNorm in [0, 1]`. */
export function froxelSliceDist(uNorm: number, maxDistanceMeters: number): number {
  const u = clampNum(uNorm, 0, 1);
  const maxD = Math.max(0.1, maxDistanceMeters);
  return maxD * u * Math.sqrt(u);
}

/** Inverse mapping: ray distance in metres -> normalised slice coordinate `u in [0, 1]`. */
export function froxelDistToNormU(distMeters: number, maxDistanceMeters: number): number {
  const maxD = Math.max(0.1, maxDistanceMeters);
  const normD = clampNum(distMeters / maxD, 0, 1);
  return Math.pow(normD, 1 / 1.5);
}

/** Exact 3D ray segment bounds and Euclidean length for slice `k in [0, depthSlices - 1]`. */
export function froxelSliceSegment(
  k: number,
  depthSlices: number,
  maxDistanceMeters: number,
): { readonly d0: number; readonly d1: number; readonly dMid: number; readonly segmentLengthMeters: number } {
  const n = Math.max(1, depthSlices);
  const d0 = froxelSliceDist(k / n, maxDistanceMeters);
  const d1 = froxelSliceDist((k + 1) / n, maxDistanceMeters);
  return {
    d0,
    d1,
    dMid: 0.5 * (d0 + d1),
    segmentLengthMeters: Math.max(0, d1 - d0),
  };
}

/** Temporal history blend weight from `fog.historyMaxFrames` (0 => strictly 0). */
export function fogHistoryAlpha(historyMaxFrames: number): number {
  if (historyMaxFrames <= 0) return 0;
  return clampNum(1 - 1 / (historyMaxFrames + 1), 0, 0.95);
}

/**
 * Reproject a 3D world-space froxel centre into the previous frame's Froxel 3D
 * UVW coordinates `(u, v, w)` using the previous frame's world->view matrix.
 */
export function reprojectWorldToPrevFroxelUvw(
  posWorld: readonly [number, number, number],
  prevViewRows: readonly [
    readonly [number, number, number, number],
    readonly [number, number, number, number],
    readonly [number, number, number, number],
  ],
  prevTanHalfFov: number,
  prevAspect: number,
  maxDistanceMeters: number,
): { readonly uvw: readonly [number, number, number]; readonly inBounds: boolean } {
  const [wx, wy, wz] = posWorld;
  const r0 = prevViewRows[0];
  const r1 = prevViewRows[1];
  const r2 = prevViewRows[2];
  const vx = r0[0] * wx + r0[1] * wy + r0[2] * wz + r0[3];
  const vy = r1[0] * wx + r1[1] * wy + r1[2] * wz + r1[3];
  const vz = r2[0] * wx + r2[1] * wy + r2[2] * wz + r2[3];
  const prevZ = -vz;
  if (prevZ <= 0.01) {
    return { uvw: [0, 0, 0], inBounds: false };
  }
  const ndcX = vx / (prevZ * Math.max(1e-4, prevTanHalfFov * prevAspect));
  const ndcY = vy / (prevZ * Math.max(1e-4, prevTanHalfFov));
  const u = ndcX * 0.5 + 0.5;
  const v = 0.5 - ndcY * 0.5;
  const dist = Math.hypot(vx, vy, vz);
  const w = froxelDistToNormU(dist, maxDistanceMeters);
  const inBounds = u > 0.002 && u < 0.998 && v > 0.002 && v < 0.998 && dist > 0.001 && dist < maxDistanceMeters * 0.999;
  return { uvw: [clampNum(u, 0, 1), clampNum(v, 0, 1), clampNum(w, 0, 1)], inBounds };
}

/** Deterministic 3D spatial weight `[0, 1]` of one Local Fog Volume at `worldPos`. */
export function evaluateLocalVolumeWeightCpu(
  worldPos: readonly [number, number, number],
  vol: LocalFogVolumeSpec,
  noiseSample = 1,
): number {
  if (vol.enabled === false) return 0;
  const scale = Math.max(0, vol.densityScale ?? 1);
  if (scale <= 0) return 0;
  const dx = worldPos[0] - vol.center[0];
  const dy = worldPos[1] - vol.center[1];
  const dz = worldPos[2] - vol.center[2];
  const falloff = clampNum(vol.falloff ?? 0.2, 0.001, 1);

  if (vol.kind === 'sphere') {
    const r = Math.max(1e-3, vol.halfExtents[0]);
    const normDist = Math.hypot(dx, dy, dz) / r;
    if (normDist >= 1) return 0;
    const edgeStart = Math.max(0, 1 - falloff);
    const t = normDist <= edgeStart ? 1 : clampNum((1 - normDist) / Math.max(1e-4, falloff), 0, 1);
    const smooth = t * t * (3 - 2 * t);
    return smooth * scale;
  }

  const hx = Math.max(1e-3, vol.halfExtents[0]);
  const hy = Math.max(1e-3, vol.halfExtents[1]);
  const hz = Math.max(1e-3, vol.halfExtents[2]);
  const nx = Math.abs(dx) / hx;
  const ny = Math.abs(dy) / hy;
  const nz = Math.abs(dz) / hz;
  const maxAxis = Math.max(nx, ny, nz);
  if (maxAxis >= 1) return 0;
  const edgeStart = Math.max(0, 1 - falloff);
  const t = maxAxis <= edgeStart ? 1 : clampNum((1 - maxAxis) / Math.max(1e-4, falloff), 0, 1);
  let w = t * t * (3 - 2 * t) * scale;
  if (vol.kind === 'noise_box') {
    const contrast = clampNum(vol.noiseContrast ?? 0.85, 0, 1);
    w *= (1 - contrast) + contrast * clampNum(noiseSample, 0, 1);
  }
  return w;
}

export interface AccumulatedMediumSample {
  readonly sigmaA: readonly [number, number, number];
  readonly sigmaS: readonly [number, number, number];
  readonly sigmaT: readonly [number, number, number];
  readonly emission: readonly [number, number, number];
  readonly sigmaSLuma: number;
  readonly sigmaTLuma: number;
  readonly phaseG: number;
}

/**
 * Creation-order-independent additive medium accumulation (doc §8.2 / todo §4.2):
 *   sigma_a_tot = sigma_a_global + sum_v w_v * sigma_a_v
 *   sigma_s_tot = sigma_s_global + sum_v w_v * sigma_s_v
 *   j_e_tot     = sum_v w_v * j_e_v
 *   sigma_t_tot = sigma_a_tot + sigma_s_tot
 *   g_eff       = scattering-weighted effective phase anisotropy
 */
export function accumulateMediumCpu(
  worldPos: readonly [number, number, number],
  global: GlobalFogMediumParams,
  volumes: readonly LocalFogVolumeSpec[],
  noiseSampler?: (uvw: readonly [number, number, number]) => number,
): AccumulatedMediumSample {
  const dy = clampNum(worldPos[1] - global.baseHeight, -25, 25);
  const heightGain = 0.35 + 0.65 * clampNum(Math.exp(-dy * global.heightFalloff), 0.15, 1.45);
  const gDensity = Math.max(0, global.density) * heightGain;

  let saR = gDensity * (1 - clampNum(global.albedo[0], 0, 1)) * Math.max(0, global.absorptionWeights[0]);
  let saG = gDensity * (1 - clampNum(global.albedo[1], 0, 1)) * Math.max(0, global.absorptionWeights[1]);
  let saB = gDensity * (1 - clampNum(global.albedo[2], 0, 1)) * Math.max(0, global.absorptionWeights[2]);

  let ssR = gDensity * clampNum(global.albedo[0], 0, 1);
  let ssG = gDensity * clampNum(global.albedo[1], 0, 1);
  let ssB = gDensity * clampNum(global.albedo[2], 0, 1);

  let emR = 0;
  let emG = 0;
  let emB = 0;

  const globalScatLuma = lumaRgb([ssR, ssG, ssB]);
  let gNum = clampNum(global.phaseG, -0.95, 0.95) * globalScatLuma;
  let gDen = globalScatLuma;

  for (const vol of volumes) {
    let noiseVal = 1;
    if (vol.kind === 'noise_box' && noiseSampler) {
      const freq = vol.noiseScale ?? 1.5;
      const off = vol.noiseOffset ?? [0, 0, 0];
      const u = ((worldPos[0] - vol.center[0]) / Math.max(1e-3, vol.halfExtents[0]) * 0.5 + 0.5) * freq + off[0];
      const v = ((worldPos[1] - vol.center[1]) / Math.max(1e-3, vol.halfExtents[1]) * 0.5 + 0.5) * freq + off[1];
      const w = ((worldPos[2] - vol.center[2]) / Math.max(1e-3, vol.halfExtents[2]) * 0.5 + 0.5) * freq + off[2];
      noiseVal = noiseSampler([u, v, w]);
    }
    const weight = evaluateLocalVolumeWeightCpu(worldPos, vol, noiseVal);
    if (weight <= 0) continue;

    const vsaR = Math.max(0, vol.sigmaA[0]) * weight;
    const vsaG = Math.max(0, vol.sigmaA[1]) * weight;
    const vsaB = Math.max(0, vol.sigmaA[2]) * weight;
    const vssR = Math.max(0, vol.sigmaS[0]) * weight;
    const vssG = Math.max(0, vol.sigmaS[1]) * weight;
    const vssB = Math.max(0, vol.sigmaS[2]) * weight;
    const vem = vol.emission ?? [0, 0, 0];

    saR += vsaR;
    saG += vsaG;
    saB += vsaB;
    ssR += vssR;
    ssG += vssG;
    ssB += vssB;
    emR += Math.max(0, vem[0]) * weight;
    emG += Math.max(0, vem[1]) * weight;
    emB += Math.max(0, vem[2]) * weight;

    const vScatLuma = lumaRgb([vssR, vssG, vssB]);
    gNum += clampNum(vol.phaseG ?? global.phaseG, -0.95, 0.95) * vScatLuma;
    gDen += vScatLuma;
  }

  const sigmaA: [number, number, number] = [saR, saG, saB];
  const sigmaS: [number, number, number] = [ssR, ssG, ssB];
  const sigmaT: [number, number, number] = [saR + ssR, saG + ssG, saB + ssB];
  return {
    sigmaA,
    sigmaS,
    sigmaT,
    emission: [emR, emG, emB],
    sigmaSLuma: lumaRgb(sigmaS),
    sigmaTLuma: lumaRgb(sigmaT),
    phaseG: gDen > 1e-6 ? clampNum(gNum / gDen, -0.95, 0.95) : clampNum(global.phaseG, -0.95, 0.95),
  };
}

export interface FroxelRaySegmentInput {
  readonly q: readonly [number, number, number];
  readonly sigmaT: readonly [number, number, number];
  readonly sigmaSLuma: number;
  readonly segmentLengthMeters: number;
}

export interface FroxelRayIntegral {
  readonly scatter: readonly [number, number, number];
  readonly transmittance: readonly [number, number, number];
  readonly transmittanceLuma: number;
  readonly tauS: number;
}

/**
 * Exact doc §8.4 RGB Beer-Lambert prefix integration with separated scattering
 * optical depth `tau_s`:
 *   dT = exp(-sigma_t * ds)
 *   dS = q * (1 - dT) / sigma_t   (limit q * ds as sigma_t -> 0)
 *   S <- S + T * dS,  T <- T * dT,  tau_s <- tau_s + sigma_s * ds
 */
export function integrateFroxelRayCpu(
  segments: readonly FroxelRaySegmentInput[],
  transmittanceMode: 'scalar' | 'rgb',
): FroxelRayIntegral {
  let sR = 0; let sG = 0; let sB = 0;
  let tR = 1; let tG = 1; let tB = 1;
  let tauS = 0;
  for (const seg of segments) {
    const ds = Math.max(0, seg.segmentLengthMeters);
    const stLuma = lumaRgb(seg.sigmaT);
    const stR = transmittanceMode === 'rgb' ? Math.max(0, seg.sigmaT[0]) : Math.max(0, stLuma);
    const stG = transmittanceMode === 'rgb' ? Math.max(0, seg.sigmaT[1]) : Math.max(0, stLuma);
    const stB = transmittanceMode === 'rgb' ? Math.max(0, seg.sigmaT[2]) : Math.max(0, stLuma);

    const stepTerm = (qVal: number, st: number): readonly [number, number] => {
      const dt = Math.exp(-st * ds);
      const dS = st > 1e-5 ? qVal * ((1 - dt) / st) : qVal * ds;
      return [dt, dS];
    };
    const [dtR, dSR] = stepTerm(Math.max(0, seg.q[0]), stR);
    const [dtG, dSG] = stepTerm(Math.max(0, seg.q[1]), stG);
    const [dtB, dSB] = stepTerm(Math.max(0, seg.q[2]), stB);

    sR += tR * dSR;
    sG += tG * dSG;
    sB += tB * dSB;
    tR *= dtR;
    tG *= dtG;
    tB *= dtB;
    tauS += Math.max(0, seg.sigmaSLuma) * ds;
  }
  return {
    scatter: [sR, sG, sB],
    transmittance: [tR, tG, tB],
    transmittanceLuma: lumaRgb([tR, tG, tB]),
    tauS,
  };
}

/**
 * Canonical order-independent medium revision hash:
 * identical physical volume sets in different order hash identically, while
 * any move / density / albedo / emission / noise-scroll edit bumps the hash.
 */
export function hashMediumRevision(
  global: GlobalFogMediumParams,
  volumes: readonly LocalFogVolumeSpec[],
): number {
  const q = (v: number): number => Math.round(v * 1e4);
  const canonicalVolumes = volumes
    .filter((v) => v.enabled !== false && (v.densityScale ?? 1) > 0)
    .map((v) => [
      v.kind,
      q(v.center[0]), q(v.center[1]), q(v.center[2]),
      q(v.halfExtents[0]), q(v.halfExtents[1]), q(v.halfExtents[2]),
      q(v.falloff ?? 0.2),
      q(v.sigmaA[0]), q(v.sigmaA[1]), q(v.sigmaA[2]),
      q(v.sigmaS[0]), q(v.sigmaS[1]), q(v.sigmaS[2]),
      q(v.emission?.[0] ?? 0), q(v.emission?.[1] ?? 0), q(v.emission?.[2] ?? 0),
      q(v.phaseG ?? global.phaseG),
      q(v.densityScale ?? 1),
      q(v.noiseScale ?? 1.5),
      q(v.noiseContrast ?? 0.85),
      q(v.noiseOffset?.[0] ?? 0), q(v.noiseOffset?.[1] ?? 0), q(v.noiseOffset?.[2] ?? 0),
    ].join(','))
    .sort();
  const payload = [
    q(global.density),
    q(global.albedo[0]), q(global.albedo[1]), q(global.albedo[2]),
    q(global.absorptionWeights[0]), q(global.absorptionWeights[1]), q(global.absorptionWeights[2]),
    q(global.phaseG),
    q(global.heightFalloff),
    q(global.baseHeight),
    q(global.ambientColor[0]), q(global.ambientColor[1]), q(global.ambientColor[2]),
    q(global.sunScatterGain),
    q(global.ambientScatterGain),
    ...canonicalVolumes,
  ].join('|');

  let h = 0x811c9dc5;
  for (let i = 0; i < payload.length; i += 1) {
    h ^= payload.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h >>> 0;
}

/* -------------------------------------------------------------------------- *
 * §4.5 Elek et al. 2013 FSSS-B Point Spread Function (CPU Oracle)
 * -------------------------------------------------------------------------- */

/**
 * Elek et al. 2013 / Narasimhan-Nayar atmospheric PSF angular width parameter:
 *   - Strictly 0 when `tauS <= 0` (pure absorption produces ZERO blur!);
 *   - Scales sub-linearly with scattering optical depth `tauS` and narrows
 *     under strong forward phase anisotropy `g -> 1` via `sqrt(1 - 0.72 * g)`.
 */
export function elek2013AngularSigma(tauS: number, phaseG: number): number {
  const ts = Math.max(0, tauS);
  if (ts <= 1e-6) return 0;
  const gc = clampNum(phaseG, -0.95, 0.95);
  const anisoSpread = Math.sqrt(Math.max(0.12, 1 - 0.72 * gc));
  const msGrowth = Math.sqrt(ts) / (1 + 0.35 * ts);
  return clampNum(0.042 * msGrowth * anisoSpread, 0, 0.25);
}

/**
 * Elek et al. 2013 multi-scale Gaussian mixture level weights over pyramid
 * scales `m = 0 .. mipLevels - 1`. Small `tauS` concentrates energy in fine
 * scales (tight aureole); thick scattering optical depth shifts energy into
 * wider multiple-scattering scales. Always sums to 1 (or 0 when `tauS == 0`).
 */
export function elek2013LevelWeights(
  tauS: number,
  phaseG: number,
  mipLevels: number,
): readonly number[] {
  const n = Math.max(1, Math.min(12, Math.round(mipLevels)));
  const ts = Math.max(0, tauS);
  if (ts <= 1e-6) return new Array<number>(n).fill(0);
  const gc = clampNum(phaseG, -0.95, 0.95);
  // Characteristic scale index shifts upward with optical depth and isotropy.
  const targetScale = clampNum(
    Math.log2(1 + ts * 3.2 * Math.sqrt(Math.max(0.15, 1 - 0.65 * gc))),
    0,
    Math.max(0, n - 1),
  );
  const raw: number[] = [];
  let sum = 0;
  for (let m = 0; m < n; m += 1) {
    const d = m - targetScale;
    const w = Math.exp(-0.5 * (d * d) / 1.35) / (1 + 0.28 * m);
    raw.push(w);
    sum += w;
  }
  return raw.map((w) => (sum > 1e-8 ? w / sum : 0));
}

export interface FsssPaperBSample {
  readonly color: number;
  readonly depth: number;
  readonly tauS: number;
}

/**
 * 1D CPU oracle of Elek et al. 2013 FSSS-B (`paper_b`):
 *   - Strictly identity when `tauS == 0` (even if total `tauT > 0`, pure absorption!);
 *   - Constant image remains constant within floating-point precision;
 *   - Asymmetric depth-ordered bilateral weight strongly suppresses bright
 *     background bleeding across a closer dark foreground occluder (T11 pillar).
 */
export function evaluateElekFsssBCpu(
  center: FsssPaperBSample,
  neighbors: readonly { readonly sample: FsssPaperBSample; readonly scaleIndex: number }[],
  params: {
    readonly strength: number;
    readonly phaseG: number;
    readonly tauT: number;
    readonly mipLevels: number;
    readonly opticalDepthPower: number;
  },
): number {
  const ts = Math.max(0, center.tauS);
  if (ts <= 1e-6 || params.strength <= 0) return center.color;
  const tt = Math.max(ts, params.tauT);
  const singleScatterAlbedo = clampNum(ts / Math.max(tt, 1e-5), 0, 1);
  const scatterFraction = Math.pow(clampNum(1 - Math.exp(-ts), 0, 1), Math.max(0.1, params.opticalDepthPower));
  const blend = clampNum(params.strength * scatterFraction * (0.25 + 0.75 * singleScatterAlbedo), 0, 1);
  if (blend <= 1e-6) return center.color;

  const levelW = elek2013LevelWeights(ts, params.phaseG, params.mipLevels);
  let num = 0;
  let den = 0;
  for (const nb of neighbors) {
    const kw = levelW[clampNum(nb.scaleIndex, 0, levelW.length - 1)] ?? 0;
    if (kw <= 0) continue;
    const dz = nb.sample.depth - center.depth;
    // Asymmetric foreground protection: background samples behind the centre
    // pixel (`dz > 0`) are rejected much more aggressively than same-plane /
    // nearer samples so a distant neon sign cannot bleed over a near black pillar.
    const depthSlope = dz > 0 ? 48 : 16;
    const wDepth = Math.exp(-Math.abs(dz) * depthSlope);
    const wMedium = Math.exp(-Math.abs(nb.sample.tauS - ts) * 2.5);
    const w = kw * wDepth * wMedium;
    num += nb.sample.color * w;
    den += w;
  }
  const scattered = den > 1e-6 ? num / den : center.color;
  return center.color * (1 - blend) + scattered * blend;
}
