import { Matrix4, Vector3, type PerspectiveCamera, type WebGPURenderer } from 'three/webgpu';
import {
  StorageBufferAttribute,
  disposeStorageAttributes,
  storage,
  uniform,
  type TslStorageAttribute,
  type TslStorageNode,
  type TslUniform,
} from '../../platform/three/tsl.js';
import type { ReplayFrame, ReplayFrameLight } from '../../contracts/index.js';

/**
 * M1 multi-light contract (todo_features.md §1.1) + §1.7 extended emitters.
 *
 * One light occupies LIGHT_STRIDE vec4 slots in a single read-only WebGPU
 * storage buffer. Vec4 (not a packed struct) is deliberate: three r187's
 * `storage(attr,'vec4',count).element(i)` generates a plain WGSL array access
 * that works identically in compute and fragment stages, and 16-byte alignment
 * matches WGSL storage layout without padding hazards.
 *
 *  v0  positionView.xyz        | typeCode (0..8)
 *  v1  axisView.xyz            | range
 *  v2  colour.rgb              | effectiveIntensity (photometric-unit folded)
 *  v3  cosOuter                | cosInner | sourceRadius | shadowSlot
 *  v4  rightView.xyz           | halfWidth  (tube: halfLength, disk: semi-axis a)
 *  v5  upView.xyz              | halfHeight (disk: semi-axis b)
 *  v6  iesProfileId            | iesScale | angularRadius | flags (bitfield)
 *  v7  cookieTexIndex          | cookieMaxLod | cookieAspect | penumbraSoftness
 *
 * flags bitfield (§1.7 / docs/features/light.补充_场景光源类型方案调研.md §4.2):
 *   bit0 CAST_SHADOW (1), bit1 TWO_SIDED (2), bit2 HAS_COOKIE (4),
 *   bit3 COOKIE_ORTHO (8), bit4 EMISSIVE_PROXY_COUPLED (16).
 *
 * LIGHT_STRIDE stays 8: §1.7 needs NO storage-buffer expansion.
 */
export const LIGHT_STRIDE = 8;
/** §14.1: lifted from 256 to 4096 dynamic lights for Tile-Level ReSTIR DI (512 KiB storage). */
export const MAX_LIGHTS = 4096;
export const LIGHT_VEC4_COUNT = LIGHT_STRIDE * MAX_LIGHTS;
/** Reserved id of the primary directional sun. */
export const SUN_LIGHT_ID = '__sun__';

export const LIGHT_DIRECTIONAL = 0;
export const LIGHT_POINT = 1;
export const LIGHT_SPOT = 2;
export const LIGHT_RECT = 3;
/** §1.7 typeCodes, aligned with the research doc §4.2 slot table. */
export const LIGHT_DISK = 4;
export const LIGHT_SPHERE = 5;
export const LIGHT_TUBE = 6;
export const LIGHT_HEMISPHERE = 7;
/** Projector is spot-class with a cookie; its own code keeps A/B dispatch clean. */
export const LIGHT_PROJECTOR = 8;

export const FLAG_CAST_SHADOW = 1;
export const FLAG_TWO_SIDED = 2;
export const FLAG_HAS_COOKIE = 4;
export const FLAG_COOKIE_ORTHO = 8;
export const FLAG_EMISSIVE_PROXY = 16;
/** §1.9: 3-vertex triangle area emitter (`C2` collapsed onto `C1`, `isTri`). */
export const FLAG_IS_TRI = 32;

/** CPU Gaussian pyramid depth in the cookie atlas (LOD 0..4). */
export const COOKIE_MAX_LOD = 4;

export type LightKind =
  | 'directional' | 'point' | 'spot' | 'rect'
  | 'disk' | 'sphere' | 'tube' | 'hemisphere' | 'projector';

/** Photometric unit of `LightSpec.intensity`; `unitless` preserves the M1 legacy scale. */
export type PhotometricUnit = 'unitless' | 'lm' | 'cd' | 'lx' | 'nt';

export type Vec3 = readonly [number, number, number];

export interface LightSpec {
  readonly id: string;
  readonly kind: LightKind;
  readonly enabled: boolean;
  readonly intensity: number;
  readonly color: Vec3;
  /** World-space position. For `directional` this is the surface->light direction. */
  readonly position: Vec3;
  /** World-space light forward axis (light -> scene). Used by spot / rect / disk / tube. */
  readonly direction?: Vec3;
  /** Smooth truncation radius in metres (point/spot/rect/...). */
  readonly range?: number;
  readonly innerConeDegrees?: number;
  readonly outerConeDegrees?: number;
  /** Finite source radius in metres: PCSS punctual model, tube radius, sphere radius. */
  readonly sourceRadius?: number;
  /** Angular radius in radians (PCSS directional model). */
  readonly angularRadius?: number;
  /** Rect width / disk semi-axis a / tube TOTAL length. */
  readonly width?: number;
  /** Rect height / disk semi-axis b. */
  readonly height?: number;
  readonly iesProfileId?: number;
  /** Raw-candela scale from a parsed LM-63 profile (unmasked mode). */
  readonly iesScale?: number;
  /** Two-sided rect/disk emission: flip the form factor instead of bailing. */
  readonly twoSided?: boolean;
  readonly castShadow?: boolean;
  // --- §1.7 / §1.9 extended emitter metadata ----------------------------
  /** glTF/Blender shape hint (`tri` selects a 3-vertex triangle emitter). */
  readonly shape?: 'rect' | 'tri' | 'disk' | 'tube' | 'sphere' | 'hemisphere' | 'projector';
  /** Secondary extent (ellipse eccentricity / capsule radius override). */
  readonly extent?: number;
  /** Cookie atlas tile, -1 for none. Also enables HAS_COOKIE. */
  readonly cookieId?: number;
  /** Orthographic box projection instead of a perspective frustum. */
  readonly cookieOrtho?: boolean;
  /** Soft frustum border, [0,1]. */
  readonly penumbraSoftness?: number;
  /** Physical unit of `intensity`; folded into v2.w by effectiveIntensity(). */
  readonly unit?: PhotometricUnit;
  /** §1.7 emissive-to-analytic proxy: the coupled mesh must not inject G2 into P06. */
  readonly emissiveProxyCoupled?: boolean;
  /** Hemisphere fill ground irradiance colour (packed into v3.xyz); sky uses `color`. */
  readonly groundColor?: Vec3;
}

/** Contract-level replay light state, including the optional M1/§1.7 extension fields. */
export type ReplayLight = ReplayFrameLight;

export interface LightingRevision {
  readonly revision: number;
  readonly lightCount: number;
  readonly changed: boolean;
}

export interface PackedLightView {
  readonly spec: LightSpec;
  readonly positionView: Vector3;
  readonly axisView: Vector3;
  readonly rightView: Vector3;
  readonly upView: Vector3;
  readonly shadowSlot: number;
}

const KIND_CODE: Readonly<Record<LightKind, number>> = {
  directional: LIGHT_DIRECTIONAL,
  point: LIGHT_POINT,
  spot: LIGHT_SPOT,
  rect: LIGHT_RECT,
  disk: LIGHT_DISK,
  sphere: LIGHT_SPHERE,
  tube: LIGHT_TUBE,
  hemisphere: LIGHT_HEMISPHERE,
  projector: LIGHT_PROJECTOR,
};

/** Deterministic buffer order. The sun MUST stay first for the legacy baseline. */
const SORT_PRIORITY: Readonly<Record<LightKind, number>> = {
  directional: 0,
  hemisphere: 1,
  point: 2,
  spot: 3,
  projector: 4,
  rect: 5,
  disk: 6,
  tube: 7,
  sphere: 8,
};

function safeVec3(value: Vec3 | undefined, fallback: Vec3): Vec3 {
  return value ?? fallback;
}

/**
 * §4.1 photometric unit folding. Everything reaching the shader is a linear
 * shader radiance / irradiance scalar; no runtime unit math in WGSL.
 *
 *  directional  lx            -> pass-through (irradiance)
 *  point        lm -> cd      -> Phi / 4pi
 *  spot         lm -> cd      -> Phi / (2pi (1 - cos(theta_out)))  (reflector model)
 *  rect/disk    lm -> nt      -> Phi / (pi A)   (or / (2 pi A) two-sided)
 *  tube         lm -> nt      -> Phi / (2 pi^2 r l)
 *  sphere       lm -> nt      -> Phi / (4 pi^2 r^2)
 */
export function effectiveIntensity(spec: LightSpec): number {
  const I = spec.intensity;
  const unit = spec.unit ?? 'unitless';
  if (unit === 'unitless' || unit === 'cd' || unit === 'lx' || unit === 'nt') return I;
  if (unit !== 'lm') return I;
  const sides = spec.twoSided ? 2 : 1;
  const w = Math.max(0.01, spec.width ?? 1);
  const h = Math.max(0.01, spec.height ?? w);
  const radius = Math.max(0.001, spec.sourceRadius ?? spec.extent ?? 0.1);
  switch (spec.kind) {
    case 'point':
      return I / (4 * Math.PI);
    case 'spot':
    case 'projector': {
      const cosOuter = Math.cos(
        (Math.min(89, Math.max(0.1, spec.outerConeDegrees ?? 35)) * Math.PI) / 180,
      );
      return I / Math.max(1e-3, 2 * Math.PI * (1 - cosOuter));
    }
    case 'rect': {
      const area = spec.shape === 'tri' ? 0.5 * w * h : w * h;
      return I / (sides * Math.PI * area);
    }
    case 'disk':
      // A = pi * a * b where a,b are the SEMI-axes carried in v4.w/v5.w.
      return I / (sides * Math.PI * Math.PI * (w * 0.5) * (h * 0.5));
    case 'tube':
      return I / (2 * Math.PI * Math.PI * radius * w);
    case 'sphere':
      return I / (4 * Math.PI * Math.PI * radius * radius);
    default:
      return I;
  }
}

/** FNV-1a over the deterministic WORLD-space light signature. */
function hashLightSpecs(
  specs: readonly LightSpec[],
  shadowSlots: ReadonlyMap<string, number>,
): number {
  const slots = [...shadowSlots.entries()].sort(([a], [b]) => a.localeCompare(b));
  const text = JSON.stringify([
    specs.map((s) => [
      s.id, s.kind, s.enabled, s.intensity, s.color, s.position,
      s.direction ?? null, s.range ?? null, s.innerConeDegrees ?? null,
      s.outerConeDegrees ?? null, s.sourceRadius ?? null, s.angularRadius ?? null,
      s.width ?? null, s.height ?? null, s.iesProfileId ?? null, s.castShadow ?? null,
      s.iesScale ?? null, s.twoSided ?? null, s.shape ?? null, s.extent ?? null,
      s.cookieId ?? null, s.cookieOrtho ?? null, s.penumbraSoftness ?? null,
      s.unit ?? null, s.emissiveProxyCoupled ?? null, s.groundColor ?? null,
    ]),
    slots,
  ]);
  let hash = 0x811c9dc5;
  for (let i = 0; i < text.length; i += 1) {
    hash ^= text.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193) >>> 0;
  }
  return hash >>> 0;
}

/**
 * Deterministic scene + replay light database.
 *
 * Sources, in ascending priority for a given id:
 *   scene lights  <  replay dynamic lights  <  runtime override (setLights).
 * Slot 0 is always the primary sun so single-light scenes preserve the exact
 * legacy Lambert/PCF baseline when no other light is registered.
 */
export class LightDatabase {
  readonly attribute: TslStorageAttribute;
  readonly gpuLights: TslStorageNode;
  readonly lightCount: TslUniform<number>;
  /** Count of leading global lights (`directional` + `hemisphere`) packed at indices `0..globalLightCount-1`. */
  readonly globalLightCount: TslUniform<number>;
  readonly lightingRevision: TslUniform<number>;

  private readonly data = new Float32Array(LIGHT_VEC4_COUNT * 4);
  private readonly sceneLights: LightSpec[] = [];
  private overrideLights: ReplayLight[] | null = null;
  private iesScales: readonly number[] = [];
  private readonly viewMatrix = new Matrix4();
  private readonly scratch = new Vector3();
  private revision = 0;
  private lastWorldHash = -1;
  private activeLights: readonly PackedLightView[] = [];

  constructor() {
    this.attribute = new StorageBufferAttribute(LIGHT_VEC4_COUNT, 4) as TslStorageAttribute;
    this.gpuLights = storage(this.attribute, 'vec4', LIGHT_VEC4_COUNT).toReadOnly();
    this.lightCount = uniform(0);
    this.globalLightCount = uniform(0);
    this.lightingRevision = uniform(0);
  }

  /** Scene-declared static lights (`scenes/light-rigs.json`). */
  setSceneLights(lights: readonly LightSpec[]): void {
    this.sceneLights.splice(0, this.sceneLights.length, ...lights);
  }

  /** Runtime injection point used by the deterministic verification harness. */
  setOverrideLights(lights: readonly ReplayLight[] | null): void {
    this.overrideLights = lights ? [...lights] : null;
  }

  /** Per-profile raw-candela scale from parsed LM-63 photometry (§1.6). */
  setIesScales(scales: readonly number[]): void {
    this.iesScales = [...scales];
  }

  get count(): number {
    return this.activeLights.length;
  }

  get currentRevision(): number {
    return this.revision;
  }

  get packed(): readonly PackedLightView[] {
    return this.activeLights;
  }

  /** CPU mirror of the GPU storage buffer, for diagnostics / readback assertions. */
  get cpuData(): Float32Array {
    return this.data;
  }

  fromReplay(light: ReplayLight): LightSpec {
    const kind = light.type ?? 'directional';
    return {
      id: light.lightId,
      kind,
      enabled: light.enabled,
      intensity: light.intensity,
      color: light.color,
      position: light.position,
      ...(light.direction === undefined ? {} : { direction: light.direction }),
      ...(light.range === undefined ? {} : { range: light.range }),
      ...(light.innerConeDegrees === undefined ? {} : { innerConeDegrees: light.innerConeDegrees }),
      ...(light.outerConeDegrees === undefined ? {} : { outerConeDegrees: light.outerConeDegrees }),
      ...(light.sourceRadius === undefined ? {} : { sourceRadius: light.sourceRadius }),
      ...(light.angularRadius === undefined ? {} : { angularRadius: light.angularRadius }),
      ...(light.width === undefined ? {} : { width: light.width }),
      ...(light.height === undefined ? {} : { height: light.height }),
      ...(light.iesProfileId === undefined ? {} : { iesProfileId: light.iesProfileId }),
      ...(light.iesScale === undefined ? {} : { iesScale: light.iesScale }),
      ...(light.twoSided === undefined ? {} : { twoSided: light.twoSided }),
      ...(light.castShadow === undefined ? {} : { castShadow: light.castShadow }),
      ...(light.shape === undefined ? {} : { shape: light.shape }),
      ...(light.extent === undefined ? {} : { extent: light.extent }),
      ...(light.cookieId === undefined ? {} : { cookieId: light.cookieId }),
      ...(light.cookieOrtho === undefined ? {} : { cookieOrtho: light.cookieOrtho }),
      ...(light.penumbraSoftness === undefined ? {} : { penumbraSoftness: light.penumbraSoftness }),
      ...(light.unit === undefined ? {} : { unit: light.unit }),
      ...(light.emissiveProxyCoupled === undefined ? {} : { emissiveProxyCoupled: light.emissiveProxyCoupled }),
      ...(light.groundColor === undefined ? {} : { groundColor: light.groundColor }),
    };
  }

  /**
   * Deterministic merged + sorted world-space light list. Shared with the
   * shadow atlas allocator so both see the exact same light ordering.
   */
  collectSpecs(
    sun: LightSpec,
    replayFrame: ReplayFrame | undefined,
    budget = MAX_LIGHTS,
  ): LightSpec[] {
    const byId = new Map<string, LightSpec>();
    // Sun is a real light in the same buffer; replay may still override it by id.
    byId.set(sun.id, sun);
    for (const light of this.sceneLights) byId.set(light.id, light);
    const dynamic: readonly ReplayLight[] = this.overrideLights ?? replayFrame?.lights ?? [];
    for (const light of dynamic) {
      const spec = this.fromReplay(light);
      if (spec.kind === 'directional') {
        // Legacy replays (T01/T15) describe the ONE sun with type omitted and
        // an arbitrary `lightId`. Registering it under that id would put TWO
        // directional lights in the buffer (makeSun + replay) and double-bill
        // direct irradiance. Merge it INTO the sun slot instead.
        const current = byId.get(SUN_LIGHT_ID) ?? sun;
        // `fromReplay()` uses conditional spreads, so `...spec` only overrides
        // fields the replay actually supplied; everything else is inherited
        // from the current sun. Writing `field ?? current.field` here would
        // inject an explicit `undefined` and break exactOptionalPropertyTypes.
        byId.set(SUN_LIGHT_ID, {
          ...current,
          ...spec,
          id: SUN_LIGHT_ID,
        });
      } else {
        byId.set(spec.id, spec);
      }
    }
    const cap = Math.max(1, Math.min(MAX_LIGHTS, Math.round(budget)));
    return [...byId.values()]
      .filter((light) => light.enabled && light.intensity > 0)
      .sort((a, b) => (SORT_PRIORITY[a.kind] - SORT_PRIORITY[b.kind]) || a.id.localeCompare(b.id))
      .slice(0, cap);
  }

  /**
   * Repack the GPU light buffer for this frame. World->view conversion happens
   * here (camera-dependent), not in WGSL, so the shading shader stays cheap.
   */
  update(
    camera: PerspectiveCamera,
    sun: LightSpec,
    replayFrame: ReplayFrame | undefined,
    shadowSlots: ReadonlyMap<string, number>,
    budget = MAX_LIGHTS,
  ): LightingRevision {
    this.viewMatrix.copy(camera.matrixWorldInverse);
    const sorted = this.collectSpecs(sun, replayFrame, budget);
    const packed: PackedLightView[] = [];
    for (const spec of sorted) {
      const positionView = spec.kind === 'directional' || spec.kind === 'hemisphere'
        ? new Vector3(0, 0, 0)
        : this.toView(spec.position, false);
      const axisWorld = safeVec3(spec.direction, [0, -1, 0]);
      const axisView = this.toView(axisWorld, true);
      // v1.xyz is the surface->light direction for a directional light, but
      // the forward cone / tube tangent axis for local lights.
      const primaryView = spec.kind === 'directional'
        ? this.toView(spec.position, true)
        : axisView;
      // Rect/disk/tube tangent frame: right = normalize(cross(worldUp, axis)),
      // up = cross(axis, right). Falls back to a stable XZ frame for vertical axes.
      const axis = new Vector3(...axisWorld).normalize();
      const upHint = Math.abs(axis.y) > 0.98 ? new Vector3(0, 0, 1) : new Vector3(0, 1, 0);
      const right = new Vector3().crossVectors(upHint, axis).normalize();
      const up = new Vector3().crossVectors(axis, right).normalize();
      packed.push({
        spec,
        positionView,
        axisView: primaryView,
        rightView: right.clone().transformDirection(this.viewMatrix),
        upView: up.clone().transformDirection(this.viewMatrix),
        shadowSlot: shadowSlots.get(spec.id) ?? -1,
      });
    }

    this.data.fill(0);
    let offset = 0;
    for (const entry of packed) {
      const { spec, positionView, axisView, rightView, upView, shadowSlot } = entry;
      const range = Math.max(0.01, spec.range ?? 40);
      const inner = Math.cos((Math.min(89, Math.max(0, spec.innerConeDegrees ?? 20)) * Math.PI) / 180);
      const outer = Math.cos((Math.min(89, Math.max(0.1, spec.outerConeDegrees ?? 35)) * Math.PI) / 180);
      const halfWidth = Math.max(0.01, (spec.width ?? 1) * 0.5);
      const halfHeight = Math.max(0.01, (spec.height ?? 1) * 0.5);
      const write = (a: number, b: number, c: number, d: number): void => {
        this.data[offset] = a;
        this.data[offset + 1] = b;
        this.data[offset + 2] = c;
        this.data[offset + 3] = d;
        offset += 4;
      };
      write(positionView.x, positionView.y, positionView.z, KIND_CODE[spec.kind]);
      write(axisView.x, axisView.y, axisView.z, range);
      // v2.w is the UNIT-FOLDED radiance. `unitless` is bit-identical to M1.
      write(spec.color[0], spec.color[1], spec.color[2], effectiveIntensity(spec));
      if (spec.kind === 'hemisphere') {
        const g = spec.groundColor ?? [0.22, 0.20, 0.18];
        write(g[0], g[1], g[2], shadowSlot);
      } else {
        write(outer, inner, spec.sourceRadius ?? spec.extent ?? 0.25, shadowSlot);
      }
      write(rightView.x, rightView.y, rightView.z, halfWidth);
      write(upView.x, upView.y, upView.z, halfHeight);
      const iesId = spec.iesProfileId ?? -1;
      const iesScale = spec.iesScale ?? (iesId >= 0 ? this.iesScales[iesId] ?? 1 : 1);
      const cookieId = spec.cookieId ?? -1;
      const flags = (spec.castShadow === false ? 0 : FLAG_CAST_SHADOW)
        | (spec.twoSided ? FLAG_TWO_SIDED : 0)
        | (cookieId >= 0 ? FLAG_HAS_COOKIE : 0)
        | (spec.cookieOrtho ? FLAG_COOKIE_ORTHO : 0)
        | (spec.emissiveProxyCoupled ? FLAG_EMISSIVE_PROXY : 0)
        | (spec.shape === 'tri' ? FLAG_IS_TRI : 0);
      write(iesId, iesScale, spec.angularRadius ?? 0.0045, flags);
      // v7 is REALLY CONSUMED by §1.7 shaders: cookie tile / LOD depth /
      // projection aspect / soft frustum border.
      const aspect = Math.max(0.05, Math.min(20, halfWidth / halfHeight));
      write(
        cookieId,
        COOKIE_MAX_LOD,
        aspect,
        Math.max(0, Math.min(1, spec.penumbraSoftness ?? 0.18)),
      );
    }

    // `lightingRevision` is a WORLD-space light-state revision. Camera motion
    // changes view-space positions every frame but MUST NOT invalidate GI /
    // temporal / fog history (scheme §6.4); only an actual light edit does.
    const worldHash = hashLightSpecs(sorted, shadowSlots);
    const changed = worldHash !== this.lastWorldHash;
    if (changed) {
      this.revision += 1;
      this.lastWorldHash = worldHash;
    }

    // StorageBufferAttribute owns the same Float32Array view; flag a re-upload.
    (this.attribute.array as Float32Array).set(this.data);
    this.attribute.needsUpdate = true;
    this.activeLights = packed;
    this.lightCount.value = packed.length;
    let globals = 0;
    for (let i = 0; i < packed.length; i += 1) {
      const k = packed[i]!.spec.kind;
      if (k === 'directional' || k === 'hemisphere') globals += 1;
      else break;
    }
    this.globalLightCount.value = globals;
    this.lightingRevision.value = this.revision;

    return { revision: this.revision, lightCount: packed.length, changed };
  }

  private toView(world: Vec3, direction: boolean): Vector3 {
    this.scratch.set(world[0], world[1], world[2]);
    if (direction) this.scratch.normalize().transformDirection(this.viewMatrix);
    else this.scratch.applyMatrix4(this.viewMatrix);
    return this.scratch.clone();
  }

  dispose(renderer?: WebGPURenderer): void {
    disposeStorageAttributes(renderer, [this.attribute]);
    this.activeLights = [];
  }
}

/** A directional sun that reproduces the legacy single-light baseline exactly. */
export function makeSun(
  direction: Vec3,
  color: Vec3,
  intensity: number,
  angularRadius: number,
  castShadow: boolean,
): LightSpec {
  return {
    id: SUN_LIGHT_ID,
    kind: 'directional',
    enabled: true,
    intensity,
    color,
    position: direction,
    angularRadius,
    castShadow,
  };
}
