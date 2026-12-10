/**
 * §12.2 — Real-Time Physical Atmosphere, Aerial Perspective & Dynamic TOD
 * (Sébastien Hillaire, EGSR 2020: "A Scalable and Production Ready Sky and
 * Atmosphere Rendering Technique").
 *
 * Implements all 4 canonical lightweight Compute LUTs + on-change Dynamic Sky IBL
 * + pure float64 CPU physics oracles:
 *   1. Transmittance LUT (`256×64`, `RGBA16F` StorageTexture — dirty-cached)
 *   2. Multi-Scattering LUT (`32×32`, `RGBA16F` StorageTexture — dirty-cached)
 *   3. Sky-View LUT (`192×108`, `RGBA16F` StorageTexture — horizon-concentrated)
 *   4. Aerial Perspective 3D Froxel LUT (`32×32×32`, `RGBA16F` Storage3DTexture)
 *   5. Dynamic Sky IBL (`64×32` diffuse irradiance + `128×64` specular sky)
 */
import {
  ClampToEdgeWrapping,
  HalfFloatType,
  LinearFilter,
  RGBAFormat,
  RepeatWrapping,
  Storage3DTexture,
  StorageBufferAttribute,
  Vector3,
} from 'three/webgpu';
import {
  Fn,
  If,
  Loop,
  StorageTexture,
  abs,
  acos,
  atan,
  clamp,
  cos,
  dot,
  exp,
  float,
  fract,
  globalId,
  max,
  min,
  mix,
  normalize,
  pow,
  select,
  sin,
  sqrt,
  step,
  storage,
  storageTexture,
  storageTexture3D,
  texture3DLevel,
  textureLevel,
  uint,
  uniform,
  uvec2,
  uvec3,
  vec2,
  vec3,
  vec4,
  asComputeRenderer,
  type TslNode,
  type TslStorageAttribute,
  type TslUniform,
} from '../../platform/three/tsl.js';
import type { RendererConfig } from '../../contracts/index.js';
import type { RenderSession } from '../session/RenderSession.js';

export const ATMOS_EARTH_BOTTOM_RADIUS_KM = 6360.0;
export const ATMOS_EARTH_TOP_RADIUS_KM = 6460.0;
export const ATMOS_TRANSMITTANCE_W = 256;
export const ATMOS_TRANSMITTANCE_H = 64;
export const ATMOS_MULTISCATTER_SIZE = 32;
export const ATMOS_SKYVIEW_W = 192;
export const ATMOS_SKYVIEW_H = 108;
export const ATMOS_AERIAL_W = 32;
export const ATMOS_AERIAL_H = 32;
export const ATMOS_AERIAL_D = 32;
export const ATMOS_IBL_DIFF_W = 64;
export const ATMOS_IBL_DIFF_H = 32;
export const ATMOS_IBL_SPEC_W = 128;
export const ATMOS_IBL_SPEC_H = 64;

/** Base Earth Rayleigh scattering coefficients in `1 / km` (Hillaire 2020 Table 1). */
export const RAYLEIGH_SCATTER_KM = [5.802e-3, 13.558e-3, 33.100e-3] as const;
export const RAYLEIGH_SCALE_HEIGHT_KM = 8.0;
/** Base Earth Mie aerosol scattering / absorption coefficients in `1 / km`. */
export const MIE_SCATTER_KM = 3.996e-3;
export const MIE_ABSORB_KM = 0.404e-3;
export const MIE_SCALE_HEIGHT_KM = 1.2;
/** Stratospheric Ozone absorption coefficients in `1 / km` (tent at 25 km ± 15 km). */
export const OZONE_ABSORB_KM = [0.650e-3, 1.881e-3, 0.085e-3] as const;
/** Solar illuminance outside atmosphere (normalized HDR scene-linear scale). */
export const SOLAR_IRRADIANCE = 14.0;
/** World-space aerial perspective far range (metres) mapped to atmospheric km slice. */
export const AERIAL_WORLD_MAX_DIST_M = 120.0;
/** Architectural km-equivalent distance scale for aerial perspective visibility at 20–120 m. */
export const AERIAL_EFFECTIVE_KM_AT_MAX = 24.0;

export interface AtmosphereParamsCpu {
  readonly rayleighScale: number;
  readonly mieScale: number;
  readonly mieG: number;
  readonly ozoneScale: number;
  readonly groundAlbedo: number;
}

export const DEFAULT_ATMOS_PARAMS_CPU: AtmosphereParamsCpu = {
  rayleighScale: 1.0,
  mieScale: 1.0,
  mieG: 0.8,
  ozoneScale: 1.0,
  groundAlbedo: 0.25,
};

export type Vec3Tuple = readonly [number, number, number];

/** Convert TOD sun elevation (`deg`, `-12..90`) & azimuth (`deg`, `0..360`) to unit world vector pointing TO sun. */
export function sunDirectionFromAnglesCpu(
  elevationDeg: number,
  azimuthDeg: number,
): Vec3Tuple {
  const elev = (Math.max(-12, Math.min(90, elevationDeg)) * Math.PI) / 180;
  const azim = (azimuthDeg * Math.PI) / 180;
  const cosE = Math.cos(elev);
  const x = cosE * Math.cos(azim);
  const y = Math.sin(elev);
  const z = cosE * Math.sin(azim);
  const len = Math.hypot(x, y, z) || 1;
  return [x / len, y / len, z / len];
}

/** Exact ray-sphere distance to nearest positive intersection, or `-1` on miss. */
export function raySphereIntersectCpu(
  r: number,
  mu: number,
  sphereRadius: number,
): number {
  const disc = r * r * (mu * mu - 1.0) + sphereRadius * sphereRadius;
  if (disc < 0) return -1;
  const sqrtD = Math.sqrt(disc);
  const t0 = -r * mu - sqrtD;
  if (t0 >= 0) return t0;
  const t1 = -r * mu + sqrtD;
  return t1 >= 0 ? t1 : -1;
}

/** Pure float64 Earth extinction sigma_t(h) in `1 / km` at altitude `hKm >= 0`. */
export function evalAtmosphereExtinctionCpu(
  altitudeKm: number,
  params: AtmosphereParamsCpu = DEFAULT_ATMOS_PARAMS_CPU,
): Vec3Tuple {
  const h = Math.max(0, altitudeKm);
  const rhoR = Math.exp(-h / RAYLEIGH_SCALE_HEIGHT_KM);
  const rhoM = Math.exp(-h / MIE_SCALE_HEIGHT_KM);
  const rhoO = Math.max(0, 1 - Math.abs(h - 25.0) / 15.0);
  const mieExt = (MIE_SCATTER_KM + MIE_ABSORB_KM) * params.mieScale * rhoM;
  return [
    RAYLEIGH_SCATTER_KM[0] * params.rayleighScale * rhoR + mieExt + OZONE_ABSORB_KM[0] * params.ozoneScale * rhoO,
    RAYLEIGH_SCATTER_KM[1] * params.rayleighScale * rhoR + mieExt + OZONE_ABSORB_KM[1] * params.ozoneScale * rhoO,
    RAYLEIGH_SCATTER_KM[2] * params.rayleighScale * rhoR + mieExt + OZONE_ABSORB_KM[2] * params.ozoneScale * rhoO,
  ];
}

/**
 * Pure float64 Hillaire 2020 optical transmittance `T(altitudeKm, cosZenith)`
 * integrated to top of atmosphere (40-step midpoint quadrature).
 */
export function evalAtmosphereTransmittanceCpu(
  altitudeKm: number,
  cosZenith: number,
  params: AtmosphereParamsCpu = DEFAULT_ATMOS_PARAMS_CPU,
  steps = 40,
): Vec3Tuple {
  const r = ATMOS_EARTH_BOTTOM_RADIUS_KM + Math.max(0.001, altitudeKm);
  const mu = Math.max(-1, Math.min(1, cosZenith));
  // Check planet ground occlusion
  const tGround = raySphereIntersectCpu(r, mu, ATMOS_EARTH_BOTTOM_RADIUS_KM);
  if (tGround >= 0 && mu < 0) return [0, 0, 0];
  const tTop = raySphereIntersectCpu(r, mu, ATMOS_EARTH_TOP_RADIUS_KM);
  if (tTop <= 0) return [1, 1, 1];

  const ds = tTop / steps;
  let tauR = 0;
  let tauG = 0;
  let tauB = 0;
  for (let i = 0; i < steps; i += 1) {
    const s = (i + 0.5) * ds;
    const ri = Math.sqrt(Math.max(0, r * r + s * s + 2 * r * s * mu));
    const h = Math.max(0, ri - ATMOS_EARTH_BOTTOM_RADIUS_KM);
    const ext = evalAtmosphereExtinctionCpu(h, params);
    tauR += ext[0] * ds;
    tauG += ext[1] * ds;
    tauB += ext[2] * ds;
  }
  return [Math.exp(-tauR), Math.exp(-tauG), Math.exp(-tauB)];
}

/**
 * Physically derived direct sun linear color, intensity, and atmospheric fog
 * ambient tint for any TOD sun elevation (`-12°..90°`).
 */
export function evalTodLightingFromElevationCpu(
  elevationDeg: number,
  params: AtmosphereParamsCpu = DEFAULT_ATMOS_PARAMS_CPU,
): {
  readonly sunColor: Vec3Tuple;
  readonly sunIntensity: number;
  readonly fogAmbientColor: Vec3Tuple;
} {
  const elevRad = (Math.max(-12, Math.min(90, elevationDeg)) * Math.PI) / 180;
  const sinE = Math.sin(elevRad);
  // Evaluate physical transmittance at slightly elevated grazing angle for twilight continuity
  const T = evalAtmosphereTransmittanceCpu(0.1, Math.max(sinE, -0.02), params, 32);
  // Horizon sun fade across [-2°, +3°] so blue hour smoothly drops direct sunlight
  const horizonVis = Math.max(0, Math.min(1, (elevationDeg + 1.5) / 5.5));
  const twilightFactor = Math.max(0, Math.min(1, (elevationDeg + 10) / 16));

  const maxT = Math.max(T[0], T[1], T[2], 1e-4);
  const normSunColor: Vec3Tuple = horizonVis > 0.02
    ? [
        Math.min(1, T[0] / maxT),
        Math.min(1, T[1] / maxT),
        Math.min(1, T[2] / maxT),
      ]
    : [0.22, 0.34, 0.62];

  const sunLuma = 0.2126 * T[0] + 0.7152 * T[1] + 0.0722 * T[2];
  const sunIntensity = horizonVis > 0.02
    ? Math.max(0.18, Math.min(3.2, (0.55 + 2.45 * Math.pow(sunLuma, 0.55)) * horizonVis))
    : 0.14 * twilightFactor;

  // Ambient sky-coupled fog tint: warm sunset glow (above -2 deg) -> crisp sky blue noon -> cool indigo blue hour
  const aboveSunsetHorizon = Math.max(0, Math.min(1, (elevationDeg + 2.5) / 3.5));
  const sunsetBand = Math.exp(-Math.pow((elevationDeg - 3.5) / 7.5, 2)) * aboveSunsetHorizon;
  const noonWeight = Math.max(0, Math.min(1, (elevationDeg - 8.0) / 35.0));
  const nightWeight = Math.max(0, Math.min(1, (-elevationDeg + 1.5) / 6.5));

  const fogR = Math.max(0.03, (0.42 * noonWeight + 0.68 * sunsetBand + 0.08 * nightWeight) * (0.35 + 0.65 * twilightFactor));
  const fogG = Math.max(0.05, (0.58 * noonWeight + 0.38 * sunsetBand + 0.14 * nightWeight) * (0.35 + 0.65 * twilightFactor));
  const fogB = Math.max(0.09, (0.82 * noonWeight + 0.28 * sunsetBand + 0.34 * nightWeight) * (0.45 + 0.55 * twilightFactor));

  return {
    sunColor: normSunColor,
    sunIntensity,
    fogAmbientColor: [fogR, fogG, fogB],
  };
}

/** Exact Hillaire 2020 non-linear horizon-concentrated Sky-View UV mapping from world direction. */
export function skyViewUvFromDirCpu(dir: Vec3Tuple): readonly [number, number] {
  const len = Math.hypot(dir[0], dir[1], dir[2]) || 1;
  const dx = dir[0] / len;
  const dy = Math.max(-1, Math.min(1, dir[1] / len));
  const dz = dir[2] / len;
  const azim = Math.atan2(dz, dx);
  const u = (azim / (2 * Math.PI) + 1.0) % 1.0;
  const lat = Math.asin(dy); // [-pi/2, +pi/2]
  const absNorm = Math.sqrt(Math.min(1, Math.abs(lat) / (Math.PI * 0.5)));
  const v = lat >= 0 ? 0.5 + 0.5 * absNorm : 0.5 - 0.5 * absNorm;
  return [u, Math.max(0.001, Math.min(0.999, v))];
}

/** Inverse Hillaire 2020 Sky-View UV -> world direction. */
export function dirFromSkyViewUvCpu(u: number, v: number): Vec3Tuple {
  const azim = u * 2 * Math.PI;
  let lat: number;
  if (v < 0.5) {
    const c = 1.0 - 2.0 * v;
    lat = -0.5 * Math.PI * c * c;
  } else {
    const c = 2.0 * v - 1.0;
    lat = 0.5 * Math.PI * c * c;
  }
  const cosL = Math.cos(lat);
  return [cosL * Math.cos(azim), Math.sin(lat), cosL * Math.sin(azim)];
}

export interface AtmosphereStats {
  readonly enabled: boolean;
  readonly sunElevationDeg: number;
  readonly sunAzimuthDeg: number;
  readonly sunDirection: Vec3Tuple;
  readonly sunColor: Vec3Tuple;
  readonly sunIntensity: number;
  readonly transmittanceMean: Vec3Tuple;
  readonly multiScatterMean: Vec3Tuple;
  readonly skyZenithRgb: Vec3Tuple;
  readonly skyHorizonRgb: Vec3Tuple;
  readonly aerialFarScatterRgb: Vec3Tuple;
  readonly aerialFarTransmittance: number;
  readonly skyIblDiffuseRgb: Vec3Tuple;
  readonly skyIblSpecularRgb: Vec3Tuple;
  readonly nanCount: number;
  readonly staticLutDispatchCount: number;
  readonly dynamicLutDispatchCount: number;
  readonly iblLutDispatchCount: number;
}

function makeStorage2D(width: number, height: number, repeatX = false): InstanceType<typeof StorageTexture> {
  const tex = new StorageTexture(width, height);
  tex.type = HalfFloatType;
  tex.format = RGBAFormat;
  tex.minFilter = LinearFilter;
  tex.magFilter = LinearFilter;
  tex.wrapS = repeatX ? RepeatWrapping : ClampToEdgeWrapping;
  tex.wrapT = ClampToEdgeWrapping;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  return tex;
}

function makeStorage3D(width: number, height: number, depth: number): Storage3DTexture {
  const tex = new Storage3DTexture(width, height, depth);
  tex.type = HalfFloatType;
  tex.format = RGBAFormat;
  tex.minFilter = LinearFilter;
  tex.magFilter = LinearFilter;
  tex.wrapS = ClampToEdgeWrapping;
  tex.wrapT = ClampToEdgeWrapping;
  tex.wrapR = ClampToEdgeWrapping;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  return tex;
}

/**
 * §12.2 Real-Time Hillaire 2020 4-LUT Compute Atmosphere + Dynamic Sky IBL.
 */
export class HillaireAtmosphereSystem {
  readonly transmittanceLut: InstanceType<typeof StorageTexture>;
  readonly multiScatterLut: InstanceType<typeof StorageTexture>;
  readonly skyViewLut: InstanceType<typeof StorageTexture>;
  readonly aerialPerspectiveLut: Storage3DTexture;
  readonly skyIblDiffuseTex: InstanceType<typeof StorageTexture>;
  readonly skyIblSpecularTex: InstanceType<typeof StorageTexture>;

  readonly uniforms: {
    readonly enabled: TslUniform<number>;
    readonly aerialOn: TslUniform<number>;
    readonly dynamicIblOn: TslUniform<number>;
    readonly sunDirWorld: TslUniform<Vector3>;
    readonly rayleighScale: TslUniform<number>;
    readonly mieScale: TslUniform<number>;
    readonly mieG: TslUniform<number>;
    readonly ozoneScale: TslUniform<number>;
    readonly groundAlbedo: TslUniform<number>;
    readonly cameraAltitudeKm: TslUniform<number>;
    readonly aerialMaxDistM: TslUniform<number>;
    readonly aerialKmScale: TslUniform<number>;
  };

  private readonly transmittanceKernel: TslNode;
  private readonly multiScatterKernel: TslNode;
  private readonly skyViewKernel: TslNode;
  private readonly aerialKernel: TslNode;
  private readonly iblDiffuseKernel: TslNode;
  private readonly iblSpecularKernel: TslNode;
  private readonly statsAttr: TslStorageAttribute;
  private readonly statsNode: TslNode;
  private readonly statsKernel: TslNode;

  private lastStaticKey = '';
  private lastSunKey = '';
  private lastIblKey = '';
  private staticLutDispatches = 0;
  private dynamicLutDispatches = 0;
  private iblLutDispatches = 0;
  private lastSunElevationDeg = 28;
  private lastSunAzimuthDeg = 135;
  private lastSunColor: Vec3Tuple = [1, 0.96, 0.9];
  private lastSunIntensity = 2.0;

  constructor(private readonly session: RenderSession) {
    this.transmittanceLut = makeStorage2D(ATMOS_TRANSMITTANCE_W, ATMOS_TRANSMITTANCE_H, false);
    this.multiScatterLut = makeStorage2D(ATMOS_MULTISCATTER_SIZE, ATMOS_MULTISCATTER_SIZE, false);
    this.skyViewLut = makeStorage2D(ATMOS_SKYVIEW_W, ATMOS_SKYVIEW_H, true);
    this.aerialPerspectiveLut = makeStorage3D(ATMOS_AERIAL_W, ATMOS_AERIAL_H, ATMOS_AERIAL_D);
    this.skyIblDiffuseTex = makeStorage2D(ATMOS_IBL_DIFF_W, ATMOS_IBL_DIFF_H, true);
    this.skyIblSpecularTex = makeStorage2D(ATMOS_IBL_SPEC_W, ATMOS_IBL_SPEC_H, true);

    const initDir = sunDirectionFromAnglesCpu(28, 135);
    this.uniforms = {
      enabled: uniform(0),
      aerialOn: uniform(0),
      dynamicIblOn: uniform(0),
      sunDirWorld: uniform(new Vector3(initDir[0], initDir[1], initDir[2])),
      rayleighScale: uniform(1.0),
      mieScale: uniform(1.0),
      mieG: uniform(0.8),
      ozoneScale: uniform(1.0),
      groundAlbedo: uniform(0.25),
      cameraAltitudeKm: uniform(0.1),
      aerialMaxDistM: uniform(AERIAL_WORLD_MAX_DIST_M),
      aerialKmScale: uniform(AERIAL_EFFECTIVE_KM_AT_MAX / AERIAL_WORLD_MAX_DIST_M),
    };

    this.statsAttr = new StorageBufferAttribute(8, 4) as TslStorageAttribute;
    this.statsNode = storage(this.statsAttr, 'vec4', 8);

    this.transmittanceKernel = this.buildTransmittanceKernel();
    this.multiScatterKernel = this.buildMultiScatterKernel();
    this.skyViewKernel = this.buildSkyViewKernel();
    this.aerialKernel = this.buildAerialPerspectiveKernel();
    this.iblDiffuseKernel = this.buildIblDiffuseKernel();
    this.iblSpecularKernel = this.buildIblSpecularKernel();
    this.statsKernel = this.buildStatsKernel();
  }

  /** Shared TSL helper: ray-sphere nearest positive hit or `-1`. */
  private raySphereHitTsl(r: TslNode, mu: TslNode, radius: number): TslNode {
    const disc = r.mul(r).mul(mu.mul(mu).sub(1)).add(radius * radius);
    const safeDisc = max(disc, float(0));
    const s = sqrt(safeDisc);
    const t0 = r.mul(mu).negate().sub(s);
    const t1 = r.mul(mu).negate().add(s);
    const valid = step(float(0), disc);
    const best = select(t0.greaterThanEqual(0), t0, select(t1.greaterThanEqual(0), t1, float(-1)));
    return select(valid.greaterThan(0.5), best, float(-1));
  }

  /** Shared TSL helper: `(r, mu)` -> Bruneton/Hillaire Transmittance LUT UV. */
  private transmittanceUvFromRMuTsl(r: TslNode, mu: TslNode): TslNode {
    const rb = float(ATMOS_EARTH_BOTTOM_RADIUS_KM);
    const rt = float(ATMOS_EARTH_TOP_RADIUS_KM);
    const H = sqrt(max(rt.mul(rt).sub(rb.mul(rb)), float(1e-4)));
    const rho = sqrt(max(r.mul(r).sub(rb.mul(rb)), float(0)));
    const disc = r.mul(r).mul(mu.mul(mu).sub(1)).add(rt.mul(rt));
    const d = max(float(0), r.mul(mu).negate().add(sqrt(max(disc, float(0)))));
    const dMin = rt.sub(r);
    const dMax = rho.add(H);
    const xMu = clamp(d.sub(dMin).div(max(dMax.sub(dMin), float(1e-4))), float(0), float(1));
    const xR = clamp(rho.div(max(H, float(1e-4))), float(0), float(1));
    return vec2(xMu, xR);
  }

  /** Shared TSL helper: medium scattering & total extinction at altitude `hKm >= 0`. */
  private evalMediumAtAltitudeTsl(hKm: TslNode): {
    readonly scatterR: TslNode;
    readonly scatterM: TslNode;
    readonly extinction: TslNode;
  } {
    const u = this.uniforms;
    const h = max(hKm, float(0));
    const rhoR = exp(h.div(float(-RAYLEIGH_SCALE_HEIGHT_KM)));
    const rhoM = exp(h.div(float(-MIE_SCALE_HEIGHT_KM)));
    const rhoO = max(float(0), float(1).sub(abs(h.sub(25.0)).div(15.0)));

    const scatterR = vec3(
      RAYLEIGH_SCATTER_KM[0],
      RAYLEIGH_SCATTER_KM[1],
      RAYLEIGH_SCATTER_KM[2],
    ).mul(u.rayleighScale).mul(rhoR);
    const scatterM = vec3(MIE_SCATTER_KM, MIE_SCATTER_KM, MIE_SCATTER_KM)
      .mul(u.mieScale).mul(rhoM);
    const absorbM = vec3(MIE_ABSORB_KM, MIE_ABSORB_KM, MIE_ABSORB_KM)
      .mul(u.mieScale).mul(rhoM);
    const absorbO = vec3(
      OZONE_ABSORB_KM[0],
      OZONE_ABSORB_KM[1],
      OZONE_ABSORB_KM[2],
    ).mul(u.ozoneScale).mul(rhoO);

    return {
      scatterR,
      scatterM,
      extinction: scatterR.add(scatterM).add(absorbM).add(absorbO),
    };
  }

  private rayleighPhaseTsl(cosTheta: TslNode): TslNode {
    return float(3 / (16 * Math.PI)).mul(float(1).add(cosTheta.mul(cosTheta)));
  }

  private miePhaseTsl(cosTheta: TslNode, g: TslNode): TslNode {
    const gc = clamp(g, float(0), float(0.95));
    const g2 = gc.mul(gc);
    const denom = max(float(1).add(g2).sub(gc.mul(2).mul(cosTheta)), float(1e-3));
    return float(1).sub(g2).div(float(4 * Math.PI).mul(denom).mul(sqrt(denom)));
  }

  /** LUT 1: `Transmittance LUT` (`256×64`) */
  private buildTransmittanceKernel(): TslNode {
    const outTex = storageTexture(this.transmittanceLut).toWriteOnly();
    const rb = float(ATMOS_EARTH_BOTTOM_RADIUS_KM);
    const rt = float(ATMOS_EARTH_TOP_RADIUS_KM);
    const H = sqrt(rt.mul(rt).sub(rb.mul(rb)));

    return Fn(() => {
      const x = globalId.x;
      const y = globalId.y;
      If(x.lessThan(uint(ATMOS_TRANSMITTANCE_W)).and(y.lessThan(uint(ATMOS_TRANSMITTANCE_H))), () => {
        const uvX = float(x).add(0.5).div(float(ATMOS_TRANSMITTANCE_W));
        const uvY = float(y).add(0.5).div(float(ATMOS_TRANSMITTANCE_H));

        const rho = H.mul(uvY);
        const r = sqrt(rho.mul(rho).add(rb.mul(rb)));
        const dMin = rt.sub(r);
        const dMax = rho.add(H);
        const d = dMin.add(uvX.mul(dMax.sub(dMin)));
        const mu = select(
          d.lessThan(float(1e-4)),
          float(1),
          clamp(H.mul(H).sub(rho.mul(rho)).sub(d.mul(d)).div(max(r.mul(d).mul(2), float(1e-4))), float(-1), float(1)),
        );

        const tTop = max(this.raySphereHitTsl(r, mu, ATMOS_EARTH_TOP_RADIUS_KM), float(0));
        const steps = 40;
        const ds = tTop.div(float(steps));
        const tau = vec3(0).toVar('transTau');

        Loop({ start: uint(0), end: uint(steps), type: 'uint', condition: '<', name: 'i' }, ({ i }) => {
          const s = float(i).add(0.5).mul(ds);
          const ri = sqrt(max(r.mul(r).add(s.mul(s)).add(r.mul(s).mul(mu).mul(2)), float(1)));
          const hi = max(ri.sub(rb), float(0));
          const med = this.evalMediumAtAltitudeTsl(hi);
          tau.addAssign(med.extinction.mul(ds));
        });

        const trans = exp(tau.negate());
        outTex.store(uvec2(x, y), vec4(clamp(trans, vec3(0), vec3(1)), float(1)));
      });
    })().computeKernel([8, 8, 1]);
  }

  /** LUT 2: `Multi-Scattering LUT` (`32×32`, 64 Fibonacci directions isotropic Psi_ms) */
  private buildMultiScatterKernel(): TslNode {
    const outTex = storageTexture(this.multiScatterLut).toWriteOnly();
    const u = this.uniforms;
    const rb = float(ATMOS_EARTH_BOTTOM_RADIUS_KM);
    const rt = float(ATMOS_EARTH_TOP_RADIUS_KM);
    const isoPhase = float(1 / (4 * Math.PI));

    return Fn(() => {
      const x = globalId.x;
      const y = globalId.y;
      If(x.lessThan(uint(ATMOS_MULTISCATTER_SIZE)).and(y.lessThan(uint(ATMOS_MULTISCATTER_SIZE))), () => {
        const uvX = float(x).add(0.5).div(float(ATMOS_MULTISCATTER_SIZE));
        const uvY = float(y).add(0.5).div(float(ATMOS_MULTISCATTER_SIZE));

        const cosSun = uvX.mul(2).sub(1);
        const sinSun = sqrt(max(float(1).sub(cosSun.mul(cosSun)), float(0)));
        const sunDir = vec3(sinSun, cosSun, float(0));
        const altKm = uvY.mul(rt.sub(rb)).add(0.01);
        const r0 = rb.add(altKm);
        const pos0 = vec3(float(0), r0, float(0));

        const l2ndSum = vec3(0).toVar('msL2nd');
        const fmsSum = vec3(0).toVar('msFms');
        const dirCount = 64;
        const goldenAngle = float(2.39996323);

        Loop({ start: uint(0), end: uint(dirCount), type: 'uint', condition: '<', name: 'i' }, ({ i }) => {
          const fi = float(i).add(0.5);
          const dirY = float(1).sub(fi.mul(2 / dirCount));
          const radXZ = sqrt(max(float(1).sub(dirY.mul(dirY)), float(0)));
          const phi = fi.mul(goldenAngle);
          const rayDir = vec3(radXZ.mul(cos(phi)), dirY, radXZ.mul(sin(phi)));

          const tGround = this.raySphereHitTsl(r0, dirY, ATMOS_EARTH_BOTTOM_RADIUS_KM);
          const tTop = this.raySphereHitTsl(r0, dirY, ATMOS_EARTH_TOP_RADIUS_KM);
          const hitGround = step(float(0), tGround);
          const tMax = select(hitGround.greaterThan(0.5), tGround, max(tTop, float(0)));

          const steps = 16;
          const ds = tMax.div(float(steps));
          const throughput = vec3(1, 1, 1).toVar('msThru');
          const lDir = vec3(0).toVar('msLDir');
          const fDir = vec3(0).toVar('msFDir');

          Loop({ start: uint(0), end: uint(steps), type: 'uint', condition: '<', name: 'j' }, ({ j }) => {
            const s = float(j).add(0.5).mul(ds);
            const p = pos0.add(rayDir.mul(s));
            const rp = p.length();
            const hp = max(rp.sub(rb), float(0));
            const med = this.evalMediumAtAltitudeTsl(hp);
            const sigmaS = med.scatterR.add(med.scatterM);
            const sigmaT = max(med.extinction, vec3(1e-6));
            const stepT = exp(sigmaT.mul(ds).negate());
            const sInt = vec3(1).sub(stepT).div(sigmaT);

            const muSun = dot(p.div(max(rp, float(1))), sunDir);
            const sunGroundHit = this.raySphereHitTsl(rp, muSun, ATMOS_EARTH_BOTTOM_RADIUS_KM);
            const sunShadow = select(sunGroundHit.greaterThanEqual(0).and(muSun.lessThan(0)), float(0), float(1));
            const tSun = textureLevel(
              this.transmittanceLut,
              this.transmittanceUvFromRMuTsl(rp, muSun),
              0,
            ).rgb;

            lDir.addAssign(throughput.mul(sigmaS).mul(isoPhase).mul(tSun).mul(sunShadow).mul(sInt));
            fDir.addAssign(throughput.mul(sigmaS).mul(sInt));
            throughput.assign(throughput.mul(stepT));
          });

          // Ground Lambertian bounce when ray hits Earth surface
          If(hitGround.greaterThan(0.5), () => {
            const pg = pos0.add(rayDir.mul(tGround));
            const rpg = max(pg.length(), rb);
            const muSunG = dot(pg.div(rpg), sunDir);
            const nDotL = max(muSunG, float(0));
            const tSunG = textureLevel(
              this.transmittanceLut,
              this.transmittanceUvFromRMuTsl(rpg, muSunG),
              0,
            ).rgb;
            lDir.addAssign(throughput.mul(tSunG).mul(nDotL).mul(u.groundAlbedo.div(float(Math.PI))));
          });

          l2ndSum.addAssign(lDir.mul(float(1 / dirCount)));
          fmsSum.addAssign(fDir.mul(float(1 / dirCount)));
        });

        const psiMs = l2ndSum.div(max(vec3(1).sub(min(fmsSum, vec3(0.95))), vec3(0.05)));
        outTex.store(uvec2(x, y), vec4(max(psiMs, vec3(0)), float(1)));
      });
    })().computeKernel([8, 8, 1]);
  }

  /** LUT 3: `Sky-View LUT` (`192×108`, horizon-concentrated latitude parameterization) */
  private buildSkyViewKernel(): TslNode {
    const outTex = storageTexture(this.skyViewLut).toWriteOnly();
    const u = this.uniforms;
    const rb = float(ATMOS_EARTH_BOTTOM_RADIUS_KM);
    const rt = float(ATMOS_EARTH_TOP_RADIUS_KM);

    return Fn(() => {
      const x = globalId.x;
      const y = globalId.y;
      If(x.lessThan(uint(ATMOS_SKYVIEW_W)).and(y.lessThan(uint(ATMOS_SKYVIEW_H))), () => {
        const uvX = float(x).add(0.5).div(float(ATMOS_SKYVIEW_W));
        const uvY = float(y).add(0.5).div(float(ATMOS_SKYVIEW_H));

        const azim = uvX.mul(float(2 * Math.PI));
        const below = step(uvY, float(0.5));
        const cBelow = float(1).sub(uvY.mul(2));
        const cAbove = uvY.mul(2).sub(1);
        const lat = mix(
          float(Math.PI * 0.5).mul(cAbove).mul(cAbove),
          float(-Math.PI * 0.5).mul(cBelow).mul(cBelow),
          below,
        );
        const cosL = cos(lat);
        const rayDir = normalize(vec3(cosL.mul(cos(azim)), sin(lat), cosL.mul(sin(azim))));
        const sunDir = normalize(u.sunDirWorld);

        const r0 = rb.add(max(u.cameraAltitudeKm, float(0.05)));
        const pos0 = vec3(float(0), r0, float(0));
        const muView = rayDir.y;

        const tGround = this.raySphereHitTsl(r0, muView, ATMOS_EARTH_BOTTOM_RADIUS_KM);
        const tTop = this.raySphereHitTsl(r0, muView, ATMOS_EARTH_TOP_RADIUS_KM);
        const hitGround = step(float(0), tGround);
        const tMax = select(hitGround.greaterThan(0.5), tGround, max(tTop, float(0)));

        const cosTheta = dot(rayDir, sunDir);
        const phaseR = this.rayleighPhaseTsl(cosTheta);
        const phaseM = this.miePhaseTsl(cosTheta, u.mieG);

        const steps = 32;
        const ds = tMax.div(float(steps));
        const throughput = vec3(1, 1, 1).toVar('skyThru');
        const lum = vec3(0).toVar('skyLum');

        Loop({ start: uint(0), end: uint(steps), type: 'uint', condition: '<', name: 'i' }, ({ i }) => {
          const s = float(i).add(0.5).mul(ds);
          const p = pos0.add(rayDir.mul(s));
          const rp = p.length();
          const hp = max(rp.sub(rb), float(0));
          const med = this.evalMediumAtAltitudeTsl(hp);
          const sigmaT = max(med.extinction, vec3(1e-6));
          const stepT = exp(sigmaT.mul(ds).negate());
          const sInt = vec3(1).sub(stepT).div(sigmaT);

          const muSun = dot(p.div(max(rp, float(1))), sunDir);
          const sunGroundHit = this.raySphereHitTsl(rp, muSun, ATMOS_EARTH_BOTTOM_RADIUS_KM);
          const sunShadow = select(sunGroundHit.greaterThanEqual(0).and(muSun.lessThan(0)), float(0), float(1));
          const tSun = textureLevel(
            this.transmittanceLut,
            this.transmittanceUvFromRMuTsl(rp, muSun),
            0,
          ).rgb;
          const msUV = vec2(
            clamp(muSun.mul(0.5).add(0.5), float(0.01), float(0.99)),
            clamp(hp.div(rt.sub(rb)), float(0.01), float(0.99)),
          );
          const psiMs = textureLevel(this.multiScatterLut, msUV, 0).rgb;

          const singleScat = med.scatterR.mul(phaseR).add(med.scatterM.mul(phaseM)).mul(tSun).mul(sunShadow);
          const multiScat = med.scatterR.add(med.scatterM).mul(psiMs);
          lum.addAssign(throughput.mul(singleScat.add(multiScat)).mul(sInt));
          throughput.assign(throughput.mul(stepT));
        });

        // Subtle dark ground albedo bounce below horizon + physical solar disk above horizon
        If(hitGround.greaterThan(0.5), () => {
          const tSunG = textureLevel(
            this.transmittanceLut,
            this.transmittanceUvFromRMuTsl(rb.add(0.01), sunDir.y),
            0,
          ).rgb;
          const groundBounce = tSunG.mul(max(sunDir.y, float(0))).mul(u.groundAlbedo.div(float(Math.PI))).mul(0.35);
          lum.addAssign(throughput.mul(groundBounce));
        }).Else(() => {
          // Crisp limb-darkened physical solar disk (angular radius ~0.55 deg)
          const sunCos = dot(rayDir, sunDir);
          const diskMask = clamp(sunCos.sub(0.99975).div(0.0002), float(0), float(1));
          const diskVis = diskMask.mul(step(float(-0.02), sunDir.y));
          const tSunDisk = textureLevel(
            this.transmittanceLut,
            this.transmittanceUvFromRMuTsl(r0, max(sunDir.y, float(-0.01))),
            0,
          ).rgb;
          lum.addAssign(throughput.mul(tSunDisk).mul(diskVis).mul(6.5));
        });

        // Apply solar illuminance and subtle starlight twilight floor for blue hour
        const finalSky = lum.mul(float(SOLAR_IRRADIANCE)).add(vec3(0.004, 0.007, 0.016));
        outTex.store(uvec2(x, y), vec4(clamp(finalSky, vec3(0), vec3(64)), float(1)));
      });
    })().computeKernel([8, 8, 1]);
  }

  /** LUT 4: `Aerial Perspective 3D Froxel LUT` (`32×32×32` Storage3DTexture) */
  private buildAerialPerspectiveKernel(): TslNode {
    const outTex3D = storageTexture3D(this.aerialPerspectiveLut).toWriteOnly();
    const u = this.uniforms;
    const f = this.session.frameUniforms;
    const toWorldDir = (v: TslNode): TslNode => this.session.envState.viewToWorldDir(v);
    const rb = float(ATMOS_EARTH_BOTTOM_RADIUS_KM);
    const rt = float(ATMOS_EARTH_TOP_RADIUS_KM);

    return Fn(() => {
      const x = globalId.x;
      const y = globalId.y;
      const z = globalId.z;
      If(
        x.lessThan(uint(ATMOS_AERIAL_W))
          .and(y.lessThan(uint(ATMOS_AERIAL_H)))
          .and(z.lessThan(uint(ATMOS_AERIAL_D))),
        () => {
          const suv = vec2(
            float(x).add(0.5).div(float(ATMOS_AERIAL_W)),
            float(y).add(0.5).div(float(ATMOS_AERIAL_H)),
          );
          const sliceW = float(z).add(0.5).div(float(ATMOS_AERIAL_D));
          // Quadratic distance distribution (Hillaire 2020 §5.5) for near-camera fidelity
          const distM = u.aerialMaxDistM.mul(sliceW).mul(sliceW);
          const distKm = distM.mul(u.aerialKmScale);

          const viewRay = normalize(
            vec3(
              suv.x.mul(2).sub(1).mul(f.camTanHalfFov).mul(f.camAspect),
              float(1).sub(suv.y.mul(2)).mul(f.camTanHalfFov),
              float(-1),
            ),
          );
          const rayWorld = toWorldDir(viewRay);
          const sunDir = normalize(u.sunDirWorld);
          const r0 = rb.add(max(u.cameraAltitudeKm, float(0.05)));
          const pos0 = vec3(float(0), r0, float(0));

          const cosTheta = dot(rayWorld, sunDir);
          const phaseR = this.rayleighPhaseTsl(cosTheta);
          const phaseM = this.miePhaseTsl(cosTheta, u.mieG);

          const steps = 8;
          const ds = distKm.div(float(steps));
          const throughput = vec3(1, 1, 1).toVar('apThru');
          const inScat = vec3(0).toVar('apScat');

          Loop({ start: uint(0), end: uint(steps), type: 'uint', condition: '<', name: 'i' }, ({ i }) => {
            const s = float(i).add(0.5).mul(ds);
            const p = pos0.add(rayWorld.mul(s));
            const rp = max(p.length(), rb);
            const hp = max(rp.sub(rb), float(0));
            const med = this.evalMediumAtAltitudeTsl(hp);
            const sigmaT = max(med.extinction, vec3(1e-6));
            const stepT = exp(sigmaT.mul(ds).negate());
            const sInt = vec3(1).sub(stepT).div(sigmaT);

            const muSun = dot(p.div(rp), sunDir);
            const sunGroundHit = this.raySphereHitTsl(rp, muSun, ATMOS_EARTH_BOTTOM_RADIUS_KM);
            const sunShadow = select(sunGroundHit.greaterThanEqual(0).and(muSun.lessThan(0)), float(0), float(1));
            const tSun = textureLevel(
              this.transmittanceLut,
              this.transmittanceUvFromRMuTsl(rp, muSun),
              0,
            ).rgb;
            const msUV = vec2(
              clamp(muSun.mul(0.5).add(0.5), float(0.01), float(0.99)),
              clamp(hp.div(rt.sub(rb)), float(0.01), float(0.99)),
            );
            const psiMs = textureLevel(this.multiScatterLut, msUV, 0).rgb;

            const single = med.scatterR.mul(phaseR).add(med.scatterM.mul(phaseM)).mul(tSun).mul(sunShadow);
            const multi = med.scatterR.add(med.scatterM).mul(psiMs);
            inScat.addAssign(throughput.mul(single.add(multi)).mul(sInt));
            throughput.assign(throughput.mul(stepT));
          });

          const meanT = clamp(
            throughput.r.mul(0.2126).add(throughput.g.mul(0.7152)).add(throughput.b.mul(0.0722)),
            float(0),
            float(1),
          );
          const outScat = clamp(inScat.mul(float(SOLAR_IRRADIANCE)), vec3(0), vec3(32));
          outTex3D.store(uvec3(x, y, z), vec4(outScat, meanT));
        },
      );
    })().computeKernel([4, 4, 4]);
  }

  /** Helper: sample `skyViewLut` from any world unit direction using Hillaire horizon UV. */
  sampleSkyViewTsl(worldDir: TslNode): TslNode {
    const d = normalize(worldDir);
    const azim = atan(d.z, d.x);
    const uCoord = fract(azim.div(float(2 * Math.PI)).add(1.0));
    const lat = float(Math.PI * 0.5).sub(acos(clamp(d.y, float(-1), float(1))));
    const absNorm = sqrt(clamp(abs(lat).div(float(Math.PI * 0.5)), float(0), float(1)));
    const vCoord = select(
      lat.greaterThanEqual(0),
      float(0.5).add(absNorm.mul(0.5)),
      float(0.5).sub(absNorm.mul(0.5)),
    );
    return textureLevel(this.skyViewLut, vec2(uCoord, clamp(vCoord, float(0.002), float(0.998))), 0).rgb;
  }

  /** Helper: sample `aerialPerspectiveLut` 3D Froxel at screen UV + linear distance (metres). */
  sampleAerialPerspectiveTsl(
    screenUv: TslNode,
    rayDistanceM: TslNode,
  ): { readonly scatter: TslNode; readonly transmittance: TslNode } {
    const normD = clamp(rayDistanceM.div(max(this.uniforms.aerialMaxDistM, float(1))), float(0), float(1));
    const sliceW = sqrt(normD);
    const ap = texture3DLevel(
      this.aerialPerspectiveLut,
      vec3(clamp(screenUv.x, float(0.005), float(0.995)), clamp(screenUv.y, float(0.005), float(0.995)), sliceW),
      0,
    );
    // Fade smoothly to identity at zero distance so very close foreground objects have exact zero aerial haze
    const nearFade = clamp(rayDistanceM.div(float(2.0)), float(0), float(1));
    const gate = this.uniforms.enabled.mul(this.uniforms.aerialOn).mul(nearFade);
    return {
      scatter: max(ap.rgb, vec3(0)).mul(gate),
      transmittance: mix(float(1), clamp(ap.a, float(0), float(1)), gate),
    };
  }

  /** Dynamic Sky IBL Diffuse Irradiance (`64×32` equirectangular hemisphere convolution) */
  private buildIblDiffuseKernel(): TslNode {
    const outTex = storageTexture(this.skyIblDiffuseTex).toWriteOnly();
    return Fn(() => {
      const x = globalId.x;
      const y = globalId.y;
      If(x.lessThan(uint(ATMOS_IBL_DIFF_W)).and(y.lessThan(uint(ATMOS_IBL_DIFF_H))), () => {
        const uvX = float(x).add(0.5).div(float(ATMOS_IBL_DIFF_W));
        const uvY = float(y).add(0.5).div(float(ATMOS_IBL_DIFF_H));
        // Match `RenderSession.envState.equirectUV` convention (`u = atan(z,x)/2pi + 0.5`, `v = 1 - acos(y)/pi`)
        const phi = uvX.sub(0.5).mul(float(2 * Math.PI));
        const theta = float(1).sub(uvY).mul(float(Math.PI));
        const sinT = sin(theta);
        const normal = normalize(vec3(sinT.mul(cos(phi)), cos(theta), sinT.mul(sin(phi))));

        const upRef = select(abs(normal.y).lessThan(0.95), vec3(0, 1, 0), vec3(1, 0, 0));
        const tangent = normalize(upRef.cross(normal));
        const bitangent = normal.cross(tangent);

        const acc = vec3(0).toVar('iblDiffAcc');
        const wSum = float(0).toVar('iblDiffW');
        const sampleCount = 32;
        const golden = float(2.39996323);

        Loop({ start: uint(0), end: uint(sampleCount), type: 'uint', condition: '<', name: 'i' }, ({ i }) => {
          const fi = float(i).add(0.5);
          const cosH = sqrt(fi.div(float(sampleCount)));
          const sinH = sqrt(max(float(1).sub(cosH.mul(cosH)), float(0)));
          const ang = fi.mul(golden);
          const sampleDir = normalize(
            tangent.mul(cos(ang).mul(sinH))
              .add(bitangent.mul(sin(ang).mul(sinH)))
              .add(normal.mul(cosH)),
          );
          const sky = min(this.sampleSkyViewTsl(sampleDir), vec3(8.0));
          acc.addAssign(sky.mul(cosH));
          wSum.addAssign(cosH);
        });

        // Subtle scene-linear scaling matching HDRI diffuse irradiance range
        const irrad = acc.div(max(wSum, float(1e-4))).mul(0.55);
        outTex.store(uvec2(x, y), vec4(max(irrad, vec3(0)), float(1)));
      });
    })().computeKernel([8, 8, 1]);
  }

  /** Dynamic Sky IBL Specular Prefilter (`128×64` equirectangular) */
  private buildIblSpecularKernel(): TslNode {
    const outTex = storageTexture(this.skyIblSpecularTex).toWriteOnly();
    return Fn(() => {
      const x = globalId.x;
      const y = globalId.y;
      If(x.lessThan(uint(ATMOS_IBL_SPEC_W)).and(y.lessThan(uint(ATMOS_IBL_SPEC_H))), () => {
        const uvX = float(x).add(0.5).div(float(ATMOS_IBL_SPEC_W));
        const uvY = float(y).add(0.5).div(float(ATMOS_IBL_SPEC_H));
        const phi = uvX.sub(0.5).mul(float(2 * Math.PI));
        const theta = float(1).sub(uvY).mul(float(Math.PI));
        const sinT = sin(theta);
        const dir = normalize(vec3(sinT.mul(cos(phi)), cos(theta), sinT.mul(sin(phi))));
        const sky = min(this.sampleSkyViewTsl(dir), vec3(16.0));
        outTex.store(uvec2(x, y), vec4(max(sky, vec3(0)), float(1)));
      });
    })().computeKernel([8, 8, 1]);
  }

  /** Sample dynamic Sky IBL diffuse irradiance in equirectangular world-direction coordinates (locked to sun azimuth). */
  sampleSkyIblDiffuseTsl(worldDir: TslNode): TslNode {
    const d = normalize(worldDir);
    const uvEq = vec2(
      fract(atan(d.z, d.x).div(float(2 * Math.PI)).add(0.5)),
      clamp(float(1).sub(acos(clamp(d.y, float(-1), float(1))).div(float(Math.PI))), float(0.004), float(0.996)),
    );
    return textureLevel(this.skyIblDiffuseTex, uvEq, 0).rgb;
  }

  /** Sample dynamic Sky IBL specular radiance in equirectangular world-direction coordinates (locked to sun azimuth). */
  sampleSkyIblSpecularTsl(worldDir: TslNode): TslNode {
    const d = normalize(worldDir);
    const uvEq = vec2(
      fract(atan(d.z, d.x).div(float(2 * Math.PI)).add(0.5)),
      clamp(float(1).sub(acos(clamp(d.y, float(-1), float(1))).div(float(Math.PI))), float(0.004), float(0.996)),
    );
    return textureLevel(this.skyIblSpecularTex, uvEq, 0).rgb;
  }

  /** Sync config params + compute TOD sun direction/color for direct lighting & fog. */
  syncConfig(config: RendererConfig): {
    readonly enabled: boolean;
    readonly sunDirection: Vec3Tuple;
    readonly sunColor: Vec3Tuple;
    readonly sunIntensity: number;
    readonly fogAmbientColor: Vec3Tuple;
  } {
    const a = config.atmosphere;
    const strict = config.inputMode === 'strict_screen';
    this.uniforms.enabled.value = a.enabled ? 1 : 0;
    this.uniforms.aerialOn.value = a.enabled && a.aerialPerspective ? 1 : 0;
    this.uniforms.dynamicIblOn.value = a.enabled && a.dynamicSkyIbl && !strict ? 1 : 0;
    this.uniforms.rayleighScale.value = a.rayleighScale;
    this.uniforms.mieScale.value = a.mieScale;
    this.uniforms.mieG.value = a.mieG;
    this.uniforms.ozoneScale.value = a.ozoneScale;
    this.uniforms.groundAlbedo.value = a.groundAlbedo;

    const camY = Math.max(0, this.session.platform.camera.position.y);
    this.uniforms.cameraAltitudeKm.value = Math.max(0.08, camY * 0.001 + 0.1);

    const sunDir = sunDirectionFromAnglesCpu(a.sunElevationDeg, a.sunAzimuthDeg);
    this.uniforms.sunDirWorld.value.set(sunDir[0], sunDir[1], sunDir[2]);
    this.lastSunElevationDeg = a.sunElevationDeg;
    this.lastSunAzimuthDeg = a.sunAzimuthDeg;

    const tod = evalTodLightingFromElevationCpu(a.sunElevationDeg, {
      rayleighScale: a.rayleighScale,
      mieScale: a.mieScale,
      mieG: a.mieG,
      ozoneScale: a.ozoneScale,
      groundAlbedo: a.groundAlbedo,
    });
    this.lastSunColor = tod.sunColor;
    this.lastSunIntensity = tod.sunIntensity;

    return {
      enabled: a.enabled,
      sunDirection: sunDir,
      sunColor: tod.sunColor,
      sunIntensity: tod.sunIntensity,
      fogAmbientColor: tod.fogAmbientColor,
    };
  }

  /** Dispatch dirty-cached Transmittance/MultiScatter + SkyView + Aerial3D + SkyIBL Compute LUTs. */
  dispatch(config: RendererConfig): void {
    const a = config.atmosphere;
    if (!a.enabled) return;

    const renderer = asComputeRenderer(this.session.platform.renderer);
    const staticKey = `${a.rayleighScale.toFixed(4)}|${a.mieScale.toFixed(4)}|${a.ozoneScale.toFixed(4)}|${a.groundAlbedo.toFixed(4)}`;
    const staticDirty = staticKey !== this.lastStaticKey;

    if (staticDirty) {
      renderer.compute(this.transmittanceKernel, [
        Math.ceil(ATMOS_TRANSMITTANCE_W / 8),
        Math.ceil(ATMOS_TRANSMITTANCE_H / 8),
        1,
      ]);
      renderer.compute(this.multiScatterKernel, [
        Math.ceil(ATMOS_MULTISCATTER_SIZE / 8),
        Math.ceil(ATMOS_MULTISCATTER_SIZE / 8),
        1,
      ]);
      this.lastStaticKey = staticKey;
      this.staticLutDispatches += 1;
    }

    const altRounded = Math.round(this.uniforms.cameraAltitudeKm.value * 100);
    const sunKey = `${staticKey}|${a.sunElevationDeg.toFixed(3)}|${a.sunAzimuthDeg.toFixed(3)}|${a.mieG.toFixed(3)}|${altRounded}`;
    const sunDirty = staticDirty || sunKey !== this.lastSunKey;

    if (sunDirty) {
      renderer.compute(this.skyViewKernel, [
        Math.ceil(ATMOS_SKYVIEW_W / 8),
        Math.ceil(ATMOS_SKYVIEW_H / 8),
        1,
      ]);
      this.lastSunKey = sunKey;
      this.dynamicLutDispatches += 1;
    }

    // Track Dynamic Sky IBL dirty state independently of `lastSunKey`, so enabling
    // `dynamicSkyIbl` or exiting `strict_screen` at an unchanged sun angle
    // immediately dispatches both diffuse & specular sky IBL kernels.
    const wantIbl = a.dynamicSkyIbl && config.inputMode !== 'strict_screen';
    const iblDirty = staticDirty || sunKey !== this.lastIblKey;
    if (wantIbl && iblDirty) {
      renderer.compute(this.iblDiffuseKernel, [
        Math.ceil(ATMOS_IBL_DIFF_W / 8),
        Math.ceil(ATMOS_IBL_DIFF_H / 8),
        1,
      ]);
      renderer.compute(this.iblSpecularKernel, [
        Math.ceil(ATMOS_IBL_SPEC_W / 8),
        Math.ceil(ATMOS_IBL_SPEC_H / 8),
        1,
      ]);
      this.lastIblKey = sunKey;
      this.iblLutDispatches += 1;
    }

    // Aerial Perspective 3D Froxel LUT is camera-view-dependent -> update every active frame
    if (a.aerialPerspective) {
      renderer.compute(this.aerialKernel, [
        Math.ceil(ATMOS_AERIAL_W / 4),
        Math.ceil(ATMOS_AERIAL_H / 4),
        Math.ceil(ATMOS_AERIAL_D / 4),
      ]);
    }
  }

  /** On-demand 1-thread GPU reduction sampling all 4 LUTs + Dynamic Sky IBL for verification. */
  private buildStatsKernel(): TslNode {
    return Fn(() => {
      const tSum = vec3(0).toVar();
      const msSum = vec3(0).toVar();
      const diffSum = vec3(0).toVar();
      const specSum = vec3(0).toVar();
      const nanCount = float(0).toVar();

      Loop({ start: uint(0), end: uint(8), type: 'uint', condition: '<', name: 'sy' }, ({ sy }) => {
        const v = float(sy).add(0.5).div(8);
        Loop({ start: uint(0), end: uint(8), type: 'uint', condition: '<', name: 'sx' }, ({ sx }) => {
          const u = float(sx).add(0.5).div(8);
          const uv2 = vec2(u, v);
          const ts = textureLevel(this.transmittanceLut, uv2, 0).rgb;
          const ms = textureLevel(this.multiScatterLut, uv2, 0).rgb;
          const ds = textureLevel(this.skyIblDiffuseTex, uv2, 0).rgb;
          const ss = textureLevel(this.skyIblSpecularTex, uv2, 0).rgb;
          tSum.addAssign(ts);
          msSum.addAssign(ms);
          diffSum.addAssign(ds);
          specSum.addAssign(ss);
          const ok = ts.r.equal(ts.r).and(ms.r.equal(ms.r)).and(ds.r.equal(ds.r)).and(ss.r.equal(ss.r));
          nanCount.addAssign(select(ok, float(0), float(1)));
        });
      });

      const inv64 = float(1 / 64);
      // Sample sky zenith (v=0.98) and sun-side horizon (u=sunAzimuth, v=0.53)
      const sunDir = normalize(this.uniforms.sunDirWorld);
      const sunAzimU = fract(atan(sunDir.z, sunDir.x).div(float(2 * Math.PI)).add(1.0));
      const skyZenith = textureLevel(this.skyViewLut, vec2(sunAzimU, float(0.98)), 0).rgb;
      const skyHorizon = textureLevel(this.skyViewLut, vec2(sunAzimU, float(0.53)), 0).rgb;
      const aerialFar = texture3DLevel(this.aerialPerspectiveLut, vec3(0.5, 0.5, 0.96), 0);

      const skyOk = skyZenith.r.equal(skyZenith.r)
        .and(skyHorizon.r.equal(skyHorizon.r))
        .and(aerialFar.r.equal(aerialFar.r));
      nanCount.addAssign(select(skyOk, float(0), float(1)));

      this.statsNode.element(uint(0)).assign(vec4(tSum.mul(inv64), nanCount));
      this.statsNode.element(uint(1)).assign(vec4(msSum.mul(inv64), float(0)));
      this.statsNode.element(uint(2)).assign(vec4(skyZenith, float(0)));
      this.statsNode.element(uint(3)).assign(vec4(skyHorizon, float(0)));
      this.statsNode.element(uint(4)).assign(aerialFar);
      this.statsNode.element(uint(5)).assign(vec4(diffSum.mul(inv64), float(0)));
      this.statsNode.element(uint(6)).assign(vec4(specSum.mul(inv64), float(0)));
      this.statsNode.element(uint(7)).assign(vec4(sunDir, float(0)));
    })().compute(1, [1]);
  }

  async readStats(): Promise<AtmosphereStats> {
    const renderer = asComputeRenderer(this.session.platform.renderer);
    await renderer.computeAsync(this.statsKernel);
    const buf = await renderer.getArrayBufferAsync(this.statsAttr);
    const f32 = new Float32Array(buf);
    const v3 = (slot: number): Vec3Tuple => [
      f32[slot * 4 + 0] ?? 0,
      f32[slot * 4 + 1] ?? 0,
      f32[slot * 4 + 2] ?? 0,
    ];
    return {
      enabled: this.uniforms.enabled.value > 0.5,
      sunElevationDeg: this.lastSunElevationDeg,
      sunAzimuthDeg: this.lastSunAzimuthDeg,
      sunDirection: v3(7),
      sunColor: this.lastSunColor,
      sunIntensity: this.lastSunIntensity,
      transmittanceMean: v3(0),
      multiScatterMean: v3(1),
      skyZenithRgb: v3(2),
      skyHorizonRgb: v3(3),
      aerialFarScatterRgb: v3(4),
      aerialFarTransmittance: f32[4 * 4 + 3] ?? 1,
      skyIblDiffuseRgb: v3(5),
      skyIblSpecularRgb: v3(6),
      nanCount: Math.round(f32[0 * 4 + 3] ?? 0),
      staticLutDispatchCount: this.staticLutDispatches,
      dynamicLutDispatchCount: this.dynamicLutDispatches,
      iblLutDispatchCount: this.iblLutDispatches,
    };
  }

  dispose(): void {
    this.transmittanceLut.dispose();
    this.multiScatterLut.dispose();
    this.skyViewLut.dispose();
    this.aerialPerspectiveLut.dispose();
    this.skyIblDiffuseTex.dispose();
    this.skyIblSpecularTex.dispose();
  }
}
