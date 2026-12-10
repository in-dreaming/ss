import {
  AlwaysDepth,
  Color,
  Matrix4,
  MeshBasicNodeMaterial,
  NoBlending,
  OrthographicCamera,
  PerspectiveCamera,
  Vector2,
  Vector3,
  Vector4,
  WebGPUCoordinateSystem,
  type Material,
  type Renderer,
  type RenderTarget,
} from 'three/webgpu';
import {
  StorageBufferAttribute,
  abs,
  assignMaterialNodes,
  clamp,
  disposeStorageAttributes,
  float,
  modelViewProjection,
  select,
  step,
  storage,
  uint,
  uniform,
  vec4,
  type TslNode,
  type TslStorageAttribute,
  type TslStorageNode,
  type TslUniform,
} from '../../platform/three/tsl.js';
import { makeRenderTarget } from '../../platform/three/createPlatform.js';
import { matrixRows, SHADOW_MAP_SIZE } from '../../platform/three/frameMatrices.js';
import type { FrameContext, LocalSignal } from '../graph/types.js';
import type { RenderSession } from '../session/RenderSession.js';
import { type LightSpec } from './lightTypes.js';
import {
  POINT_SHADOW_MODE_CUBE6,
  POINT_SHADOW_MODE_TSM_PACKED,
  POINT_SHADOW_MODE_TSM_RECT,
  TSM_FACES,
  configureTsmCamera,
  type PointShadowBackendMode,
  type TsmPackingMode,
} from './tetrahedralShadow.js';

/**
 * §0.1 red line 2: the 1024^2 spot/point atlas is a declared pipeline-local
 * signal written by P01 and read by the direct-lighting / forward passes. It
 * is NOT an undeclared private texture hidden inside a controller.
 */
export const LOCAL_SHADOW_ATLAS_SIGNAL: LocalSignal = 'light:LocalShadowAtlas';

/**
 * M1 §1.4 / §1.5: CPU-side CSM + spot/point shadow atlas manager.
 *
 * All GPU-side sampling goes through three read-only storage buffers:
 *   matrices  4 vec4 rows per slot = (shadowVP * cameraWorld), so a VIEW-space
 *             fragment position maps directly into that slot's shadow clip;
 *   tileRects (u0, v0, w, h) in top-left-origin normalised atlas UV;
 *   slotParams (near, far, orthoWidth | worldPerUnit, sourceRadius).
 *
 * Slots 0..3 are the directional cascades (quadrants of `ShadowDepth`).
 * Slots 4..15 are local tiles in a dedicated 1024² atlas: a spot owns one
 * tile, a point owns six consecutive cube-face tiles. Local slots are
 * refreshed by importance + round-robin under `lighting.localShadowBudget`.
 */
/**
 * §14.3: Raised from 16 to 64 storage matrix slots (4 CSM + up to 60 local
 * face matrices) sharing the 12 physical 256² tiles of the 1024² local atlas:
 *  - cubemap_6face:        6 tiles/point light -> 2 point lights
 *  - tsm rect_4tile:       4 tiles/point light -> 3 point lights (-33% passes)
 *  - tsm packed_square_1tile: 1 tile/point light (4 diagonal triangles) -> up to 12 point lights!
 */
export const MAX_SHADOW_SLOTS = 64;
export const SHADOW_SLOT_STRIDE_VEC4 = 7;
export const CSM_SLOTS = 4;
export const LOCAL_ATLAS_SIZE = 1024;
export const LOCAL_TILE_SIZE = 256;
export const LOCAL_TILES = LOCAL_ATLAS_SIZE / LOCAL_TILE_SIZE;
export const MAX_LOCAL_PHYSICAL_TILES = 12;

export interface TsmAtlasStats {
  readonly pointShadowBackend: PointShadowBackendMode;
  readonly tsmPacking: TsmPackingMode;
  readonly pointLightsAllocated: number;
  readonly tsmPointLights: number;
  readonly cubePointLights: number;
  readonly physicalTilesUsed: number;
  readonly totalLocalShadowJobs: number;
  readonly matrixSlotsUsed: number;
}

export interface ShadowAtlasUniforms {
  readonly cascadeCount: TslUniform<number>;
  readonly cascadeSplits: TslUniform<Vector4>;
  /** Near plane of cascade 0, used to derive per-cascade blend band widths. */
  readonly cascadeNear: TslUniform<number>;
  readonly cascadeBlend: TslUniform<number>;
  readonly pcssOn: TslUniform<number>;
  readonly blockerSamples: TslUniform<number>;
  readonly filterSamples: TslUniform<number>;
  /** Angular radius (radians) of the directional source, for R_p = dz*tan(theta). */
  readonly angularRadius: TslUniform<number>;
  /** §1.7 M4: 1 enables the elliptical area-emitter PCSS kernel. */
  readonly areaPcssOn: TslUniform<number>;
  /**
   * Diagnostic-only: force the elliptical PCSS kernel scale so an A/B can
   * change ONLY the kernel shape while every light, matrix and depth texel
   * stays bit-identical. `areaAnisoOverrideOn` gates it.
   */
  readonly areaAnisoOverride: TslUniform<Vector2>;
  readonly areaAnisoOverrideOn: TslUniform<number>;
  readonly contactOn: TslUniform<number>;
  readonly contactDistance: TslUniform<number>;
  /** Max occluder thickness in metres (rejects far-wall contact halos). */
  readonly contactThickness: TslUniform<number>;
  /** Diagnostic: shift the light-view depth origin (PCSS invariance probe). */
  readonly depthOrigin: TslUniform<number>;
  readonly shadowOn: TslUniform<number>;
  readonly shadowPcf: TslUniform<number>;
  readonly shadowBias: TslUniform<number>;
  readonly shadowNormalBias: TslUniform<number>;
  readonly shadowTexel: TslUniform<Vector2>;
  readonly shadowFilterRadius: TslUniform<number>;
  readonly localAtlasTexel: TslUniform<Vector2>;
  readonly resolution: TslUniform<Vector2>;
  /** §14.3: 0 = full rect, 1..4 = packed square-tile 45° diagonal triangle clip. */
  readonly tsmClipCode: TslUniform<number>;
}

/**
 * §14.3 Reusable TSL node returning `1` inside the active 45° diagonal triangle
 * for `packed_square_1tile` TSM (`cCode ∈ {1,2,3,4}`) and `0` outside, or always
 * `1` when `cCode == 0` (CSM / cubemap / `rect_4tile`). Wire into every shadow
 * material's `opacityNode` so per-material `alphaTest` foliage cutouts,
 * `DoubleSide`, skinning, morphs, and instancing are 100% preserved!
 */
export function buildTsmClipKeepNode(cCode: TslUniform<number>): TslNode {
  const mvpNdc = modelViewProjection.xyz.div(modelViewProjection.w);
  const nx = mvpNdc.x;
  const ny = mvpNdc.y;
  const eps = float(0.004);
  const keep1 = step(abs(nx), ny.add(eps));
  const keep2 = step(abs(nx), ny.negate().add(eps));
  const keep3 = step(abs(ny), nx.add(eps));
  const keep4 = step(abs(ny), nx.negate().add(eps));
  return select(
    cCode.lessThan(0.5),
    float(1),
    select(
      cCode.lessThan(1.5),
      keep1,
      select(cCode.lessThan(2.5), keep2, select(cCode.lessThan(3.5), keep3, keep4)),
    ),
  );
}

interface ShadowJob {
  readonly slot: number;
  readonly camera: OrthographicCamera | PerspectiveCamera;
  readonly target: 'csm' | 'local';
  /** Top-left-origin viewport rect in target pixels. */
  readonly rect: readonly [number, number, number, number];
  /** §14.3: 0 = full rect, 1..4 = packed square-tile 45° diagonal triangle clip. */
  readonly tsmClipCode?: 0 | 1 | 2 | 3 | 4;
  /** §14.3: clear local tile before drawing (false for faces 1..3 sharing a packed square tile). */
  readonly clearBefore?: boolean;
}

interface LocalLightEntry {
  readonly spec: LightSpec;
  readonly slot: number;
  readonly tileStart: number;
  readonly physicalTiles: number;
  readonly score: number;
  readonly faces: number;
  readonly pointMode: number;
}

interface RendererShadowApi {
  setRenderTarget(target: RenderTarget | null): void;
  setClearColor(color: Color, alpha?: number): void;
  getClearColor(target: Color): Color;
  getClearAlpha(): number;
  clear(): void;
  render(scene: unknown, camera: unknown): void;
  autoClear: boolean;
}

export class ShadowAtlasController {
  readonly localTarget: RenderTarget;
  /**
   * Unified per-slot GPU storage buffer (`7 vec4` per slot:
   * `[row0, row1, row2, row3, tileRect, slotParams, slotShapes]`).
   * Packing all 4 arrays into 1 storage binding frees 3 fragment storage-buffer
   * slots so P05a stays strictly <= 8 storage buffers (WebGPU baseline).
   */
  readonly slotData: TslStorageNode;
  readonly uniforms: ShadowAtlasUniforms;

  /** Public so the runtime can GPU-readback slot data for evidence. */
  readonly slotDataAttr: TslStorageAttribute;

  private readonly matrixData = new Float32Array(MAX_SHADOW_SLOTS * 4 * 4);
  private readonly packedSlotData = new Float32Array(MAX_SHADOW_SLOTS * SHADOW_SLOT_STRIDE_VEC4 * 4);
  /**
   * LIGHT-SPACE view-projection (world -> light clip), WITHOUT the main camera
   * world matrix baked in. `refreshMatrices()` re-applies the CURRENT camera
   * world matrix to EVERY active slot each frame, so a cached (unrefreshed)
   * shadow tile never slides across surfaces when the camera moves.
   */
  private readonly vpData = new Float32Array(MAX_SHADOW_SLOTS * 16);
  private readonly slotValid = new Uint8Array(MAX_SHADOW_SLOTS);
  private readonly rectData = new Float32Array(MAX_SHADOW_SLOTS * 4);
  private readonly paramData = new Float32Array(MAX_SHADOW_SLOTS * 4);
  private readonly shapeData = new Float32Array(MAX_SHADOW_SLOTS * 4);
  private readonly csmCameras: OrthographicCamera[] = [];
  private readonly localCameras: PerspectiveCamera[] = [];
  private readonly white = new Color(1, 1, 1);
  private readonly scratch = new Matrix4();
  private readonly clearMaterial: MeshBasicNodeMaterial;
  /** light id -> slot last frame; newly allocated slots MUST be refreshed. */
  private previousSlots = new Map<string, number>();
  /** light id -> spatial/range signature; moving/edited lights refresh immediately. */
  private previousLightSigs = new Map<string, string>();
  private jobs: ShadowJob[] = [];
  private faceCursor = 0;
  private activeLocalCount = 0;
  private refreshedLocalCount = 0;
  /** Clear the entire 1024² local atlas to 1.0 once so unused row-3 tiles never report 0.0 depth. */
  private localAtlasInitialized = false;
  private lastTsmStats: TsmAtlasStats = {
    pointShadowBackend: 'cubemap_6face',
    tsmPacking: 'rect_4tile',
    pointLightsAllocated: 0,
    tsmPointLights: 0,
    cubePointLights: 0,
    physicalTilesUsed: 0,
    totalLocalShadowJobs: 0,
    matrixSlotsUsed: 0,
  };
  /** Diagnostic overrides must survive `update()` re-applying config each frame. */
  private diagnostics: {
    depthOrigin?: number;
    blockerSamples?: number;
    filterSamples?: number;
    angularRadius?: number;
  } = {};
  /** Diagnostic-only forced PCSS ellipse scale, null = use the authored slot shape. */
  private areaAniso: readonly [number, number] | null = null;

  constructor(private readonly session: RenderSession) {
    this.localTarget = makeRenderTarget(LOCAL_ATLAS_SIZE, LOCAL_ATLAS_SIZE, {
      hdr: true,
      float32: true,
      nearest: true,
      depth: true,
    });
    // Register the private atlas as a declared pipeline-local signal so the
    // RenderGraph / ResourcePool own its lifetime, fallback and resize.
    this.session.pool.registerSingle(LOCAL_SHADOW_ATLAS_SIGNAL, this.localTarget);

    // A white "clear quad" with forced depth=1 clears ONLY the scissored tile.
    // WebGPU render-pass loadOp=clear ignores the scissor rectangle, so
    // renderer.clear() cannot be used for a partial atlas refresh.
    this.clearMaterial = new MeshBasicNodeMaterial();
    this.clearMaterial.depthTest = true;
    this.clearMaterial.depthWrite = true;
    this.clearMaterial.depthFunc = AlwaysDepth;
    this.clearMaterial.blending = NoBlending;
    assignMaterialNodes(this.clearMaterial, {
      fragmentNode: vec4(1, 1, 1, 1),
      depthNode: float(1),
    });

    this.slotDataAttr = new StorageBufferAttribute(
      MAX_SHADOW_SLOTS * SHADOW_SLOT_STRIDE_VEC4,
      4,
    ) as TslStorageAttribute;
    this.slotData = storage(
      this.slotDataAttr,
      'vec4',
      MAX_SHADOW_SLOTS * SHADOW_SLOT_STRIDE_VEC4,
    ).toReadOnly();
    for (let s = 0; s < MAX_SHADOW_SLOTS; s += 1) {
      this.shapeData[s * 4] = 1;
      this.shapeData[s * 4 + 1] = 1;
    }

    for (let i = 0; i < CSM_SLOTS; i += 1) {
      const cam = new OrthographicCamera(-10, 10, 10, -10, 0.05, 200);
      cam.coordinateSystem = WebGPUCoordinateSystem;
      cam.layers.set(0);
      this.csmCameras.push(cam);
    }
    for (let i = 0; i < MAX_SHADOW_SLOTS; i += 1) {
      const cam = new PerspectiveCamera(90, 1, 0.05, 100);
      cam.coordinateSystem = WebGPUCoordinateSystem;
      cam.layers.set(0);
      this.localCameras.push(cam);
    }

    this.uniforms = {
      cascadeCount: uniform(1),
      cascadeSplits: uniform(new Vector4(150, 150, 150, 150)),
      cascadeNear: uniform(0.05),
      cascadeBlend: uniform(0.2),
      pcssOn: uniform(0),
      blockerSamples: uniform(16),
      filterSamples: uniform(16),
      angularRadius: uniform(0.0045),
      areaPcssOn: uniform(0),
      areaAnisoOverride: uniform(new Vector2(1, 1)),
      areaAnisoOverrideOn: uniform(0),
      contactOn: uniform(1),
      contactDistance: uniform(0.6),
      contactThickness: uniform(0.3),
      depthOrigin: uniform(0),
      shadowOn: uniform(1),
      shadowPcf: uniform(1),
      shadowBias: uniform(0.0012),
      shadowNormalBias: uniform(0.035),
      shadowTexel: uniform(new Vector2(1 / SHADOW_MAP_SIZE, 1 / SHADOW_MAP_SIZE)),
      shadowFilterRadius: uniform(2),
      localAtlasTexel: uniform(new Vector2(1 / LOCAL_ATLAS_SIZE, 1 / LOCAL_ATLAS_SIZE)),
      resolution: uniform(new Vector2(this.session.platform.width, this.session.platform.height)),
      tsmClipCode: this.session.tsmClipCode,
    };

    // Prefixed names avoid stealing the legacy `shadowFeature` uniform handles.
    session.registerUniforms({
      cascadeCount: this.uniforms.cascadeCount,
      cascadeSplits: this.uniforms.cascadeSplits,
      atlasCascadeNear: this.uniforms.cascadeNear,
      cascadeBlend: this.uniforms.cascadeBlend,
      pcssOn: this.uniforms.pcssOn,
      pcssBlockerSamples: this.uniforms.blockerSamples,
      pcssFilterSamples: this.uniforms.filterSamples,
      shadowAngularRadius: this.uniforms.angularRadius,
      areaPcssOn: this.uniforms.areaPcssOn,
      areaAnisoOverride: this.uniforms.areaAnisoOverride,
      areaAnisoOverrideOn: this.uniforms.areaAnisoOverrideOn,
      contactOn: this.uniforms.contactOn,
      contactDistance: this.uniforms.contactDistance,
      atlasContactThickness: this.uniforms.contactThickness,
      shadowDepthOrigin: this.uniforms.depthOrigin,
      atlasShadowOn: this.uniforms.shadowOn,
      atlasShadowPcf: this.uniforms.shadowPcf,
      atlasShadowBias: this.uniforms.shadowBias,
      atlasShadowNormalBias: this.uniforms.shadowNormalBias,
      atlasShadowTexel: this.uniforms.shadowTexel,
      atlasShadowFilterRadius: this.uniforms.shadowFilterRadius,
      atlasLocalTexel: this.uniforms.localAtlasTexel,
      atlasResolution: this.uniforms.resolution,
    });

    // Identity matrices / full-atlas rects keep disabled slots well defined.
    for (let slot = 0; slot < MAX_SHADOW_SLOTS; slot += 1) {
      this.writeIdentity(slot, [0, 0, 1, 1]);
    }
    this.flushBuffers();
  }

  get jobCount(): number {
    return this.jobs.length;
  }

  get activeLocalLights(): number {
    return this.activeLocalCount;
  }

  get refreshedLocalLights(): number {
    return this.refreshedLocalCount;
  }

  readTsmStats(): TsmAtlasStats {
    return this.lastTsmStats;
  }

  /**
   * Store PCSS diagnostic overrides. `update()` writes config values every
   * frame, so poking the uniform directly is immediately overwritten; the
   * override has to be re-applied at the end of each update.
   */
  setDiagnostics(diag: {
    readonly depthOrigin?: number | null;
    readonly blockerSamples?: number | null;
    readonly filterSamples?: number | null;
    readonly angularRadius?: number | null;
    /** Force the elliptical PCSS kernel scale; null restores the authored slot shape. */
    readonly areaAniso?: readonly [number, number] | null;
  }): void {
    for (const key of ['depthOrigin', 'blockerSamples', 'filterSamples', 'angularRadius'] as const) {
      const value = diag[key];
      if (value === undefined) continue;
      if (value === null) delete this.diagnostics[key];
      else this.diagnostics[key] = value;
    }
    if (diag.areaAniso !== undefined) {
      this.areaAniso = diag.areaAniso === null
        ? null
        : [diag.areaAniso[0], diag.areaAniso[1]];
    }
  }

  /** Update slot allocation, cameras, matrices and PCSS/CSM uniforms for this frame. */
  update(ctx: FrameContext<RenderSession>, sun: LightSpec): void {
    const cfg = ctx.config.lighting;
    const u = this.uniforms;
    const camera = this.session.platform.camera;
    camera.updateMatrixWorld(true);

    u.cascadeCount.value = cfg.shadowCascades;
    u.cascadeNear.value = Math.max(0.05, camera.near);
    u.cascadeBlend.value = cfg.cascadeBlend;
    u.pcssOn.value = cfg.shadowFilter === 'pcss' ? 1 : 0;
    u.blockerSamples.value = this.diagnostics.blockerSamples ?? cfg.pcssBlockerSamples;
    u.filterSamples.value = this.diagnostics.filterSamples ?? cfg.pcssFilterSamples;
    u.angularRadius.value = this.diagnostics.angularRadius ?? sun.angularRadius ?? 0.0045;
    u.depthOrigin.value = this.diagnostics.depthOrigin ?? 0;
    u.areaPcssOn.value = cfg.areaLightShadows ? 1 : 0;
    u.areaAnisoOverrideOn.value = this.areaAniso === null ? 0 : 1;
    if (this.areaAniso !== null) {
      u.areaAnisoOverride.value.set(this.areaAniso[0], this.areaAniso[1]);
    }
    u.contactOn.value = cfg.contactShadows ? 1 : 0;
    u.contactDistance.value = cfg.contactShadowDistance;
    // Thickness cap scales with the march distance so a near object cannot
    // cast a contact halo onto a wall several metres behind it.
    u.contactThickness.value = Math.min(0.5, Math.max(0.05, cfg.contactShadowDistance * 0.5));
    u.shadowOn.value = cfg.shadowMaps ? 1 : 0;
    u.shadowPcf.value = cfg.shadowFilter === 'hard' ? 0 : 1;
    u.shadowBias.value = this.session.shadowFeatureUniform('shadowBias');
    u.shadowNormalBias.value = this.session.shadowFeatureUniform('shadowNormalBias');
    u.shadowFilterRadius.value = this.session.shadowFeatureUniform('shadowFilterRadius');
    u.resolution.value.set(this.session.platform.width, this.session.platform.height);

    this.jobs = [];
    const specs = this.session.lights.collectSpecs(sun, ctx.replayFrame, cfg.maxLights);
    const splits = this.cascadeSplits(ctx);
    u.cascadeSplits.value.set(splits[0]!, splits[1]!, splits[2]!, splits[3]!);
    this.buildCascades(sun, splits, cfg.shadowCascades);

    // Deterministic local slot allocation. Spot = 1 tile, point = 6 cube-face
    // tiles. IMPORTANT: candidates are ranked by importance BEFORE allocating,
    // otherwise 12 free tiles are consumed by the first two (often distant)
    // point lights in id order and the explicitly authored shadow casters
    // never get a slot. Explicit `castShadow: true` gets a large priority
    // bonus so authored casters always beat incidental fill lights.
    const camPos = new Vector3().setFromMatrixPosition(camera.matrixWorld);
    const isArea = (kind: string): boolean =>
      kind === 'rect' || kind === 'disk' || kind === 'tube' || kind === 'projector';
    const pointBackend = cfg.pointShadowBackend;
    const tsmPacking = cfg.tsmPacking;
    const candidates = specs
      .filter((spec) => {
        if (spec.kind === 'spot' || spec.kind === 'point') return spec.castShadow !== false;
        // §1.7 M4: area emitters are an OPT-IN high tier. They need an
        // explicitly authored `castShadow: true`, otherwise every gallery
        // panel would steal the 12 local tiles from real spot/point casters.
        return cfg.areaLightShadows && isArea(spec.kind) && spec.castShadow === true;
      })
      .map((spec) => {
        const p = new Vector3(...spec.position);
        const distance = p.distanceTo(camPos);
        const authored = spec.castShadow === true ? 8 : 0;
        const spotBonus = spec.kind === 'spot' ? 1.5 : 0;
        const areaPenalty = isArea(spec.kind) ? 2 : 0;
        return {
          spec,
          score: authored + spotBonus - areaPenalty + spec.intensity / (1 + distance * 0.1),
        };
      })
      .sort((a, b) => b.score - a.score || a.spec.id.localeCompare(b.spec.id));

    const locals: LocalLightEntry[] = [];
    let slot = CSM_SLOTS;
    let tileCursor = 0;
    let pointIndex = 0;
    let tsmPointLights = 0;
    let cubePointLights = 0;

    for (const candidate of candidates) {
      let faces = 1;
      let physicalTiles = 1;
      let pointMode = POINT_SHADOW_MODE_CUBE6;
      if (candidate.spec.kind === 'point') {
        const useTsm = pointBackend === 'tetrahedral_4face'
          || (pointBackend === 'auto_tiered' && pointIndex >= 1);
        if (useTsm) {
          faces = 4;
          if (tsmPacking === 'packed_square_1tile') {
            physicalTiles = 1;
            pointMode = POINT_SHADOW_MODE_TSM_PACKED;
          } else {
            physicalTiles = 4;
            pointMode = POINT_SHADOW_MODE_TSM_RECT;
          }
        } else {
          faces = 6;
          physicalTiles = 6;
          pointMode = POINT_SHADOW_MODE_CUBE6;
        }
      }
      if (slot + faces > MAX_SHADOW_SLOTS || tileCursor + physicalTiles > MAX_LOCAL_PHYSICAL_TILES) {
        continue;
      }
      locals.push({
        spec: candidate.spec,
        slot,
        tileStart: tileCursor,
        physicalTiles,
        score: candidate.score,
        faces,
        pointMode,
      });
      if (candidate.spec.kind === 'point') {
        pointIndex += 1;
        if (pointMode === POINT_SHADOW_MODE_CUBE6) cubePointLights += 1;
        else tsmPointLights += 1;
      }
      this.session.shadowSlots.set(candidate.spec.id, slot);
      slot += faces;
      tileCursor += physicalTiles;
    }
    for (const id of [...this.session.shadowSlots.keys()]) {
      if (!locals.some((entry) => entry.spec.id === id)) this.session.shadowSlots.delete(id);
    }
    this.activeLocalCount = locals.length;
    const lightSig = (entry: LocalLightEntry): string => {
      const s = entry.spec;
      return `${entry.slot}|${entry.tileStart}|${entry.pointMode}|${s.kind}|${s.position.join(',')}|${(s.direction ?? []).join(',')}|${s.range ?? ''}|${s.outerConeDegrees ?? ''}|${s.width ?? ''}|${s.height ?? ''}|${s.sourceRadius ?? ''}`;
    };

    const immediateEntries = new Set<LocalLightEntry>();
    const cachedFaces: Array<{ entry: LocalLightEntry; face: number | undefined }> = [];
    for (const entry of locals) {
      const sig = lightSig(entry);
      const isNewOrMoved = this.previousSlots.get(entry.spec.id) !== entry.slot
        || this.previousLightSigs.get(entry.spec.id) !== sig;
      if (isNewOrMoved) {
        immediateEntries.add(entry);
      } else if (entry.pointMode === POINT_SHADOW_MODE_TSM_PACKED) {
        // Packed square tiles share 1 physical 256² tile across all 4 diagonal faces,
        // so refresh all 4 faces atomically as one tile job whenever budgeted!
        cachedFaces.push({ entry, face: undefined });
      } else {
        for (let f = 0; f < entry.faces; f += 1) {
          cachedFaces.push({ entry, face: f });
        }
      }
    }

    const refreshedLightIds = new Set<string>();
    for (const entry of immediateEntries) {
      this.buildLocal(entry);
      refreshedLightIds.add(entry.spec.id);
    }

    const faceBudget = Math.min(cachedFaces.length, Math.max(0, cfg.localShadowBudget));
    if (faceBudget > 0 && cachedFaces.length > 0) {
      for (let i = 0; i < faceBudget; i += 1) {
        const pick = cachedFaces[(this.faceCursor + i) % cachedFaces.length]!;
        this.buildLocal(pick.entry, pick.face);
        refreshedLightIds.add(pick.entry.spec.id);
      }
      this.faceCursor = (this.faceCursor + faceBudget) % cachedFaces.length;
    }

    this.refreshedLocalCount = refreshedLightIds.size;
    this.previousSlots = new Map(locals.map((entry) => [entry.spec.id, entry.slot]));
    this.previousLightSigs = new Map(locals.map((entry) => [entry.spec.id, lightSig(entry)]));
    this.lastTsmStats = {
      pointShadowBackend: pointBackend,
      tsmPacking,
      pointLightsAllocated: tsmPointLights + cubePointLights,
      tsmPointLights,
      cubePointLights,
      physicalTilesUsed: tileCursor,
      totalLocalShadowJobs: this.jobs.filter((j) => j.target === 'local').length,
      matrixSlotsUsed: slot,
    };

    // Retire slots whose light disappeared so no stale VP can ever be sampled.
    const activeSlots = new Set<number>();
    for (let s = 0; s < cfg.shadowCascades; s += 1) activeSlots.add(s);
    for (const entry of locals) {
      for (let f = 0; f < entry.faces; f += 1) activeSlots.add(entry.slot + f);
    }
    for (let s = 0; s < MAX_SHADOW_SLOTS; s += 1) {
      if (!activeSlots.has(s)) this.slotValid[s] = 0;
    }

    // All active slots (INCLUDING cached ones) must use the CURRENT camera
    // world matrix. Baking it into writeSlot() when a tile is refreshed makes
    // cached shadows slide whenever the camera moves.
    this.refreshMatrices(camera.matrixWorld);
    this.flushBuffers();
  }

  /**
   * Render all cascades + refreshed local tiles into their atlases.
   *
   * three r187 `renderer.setViewport/setScissor/setScissorTest` write to the
   * CANVAS target only; a bound RenderTarget takes its own `viewport`,
   * `scissor` and `scissorTest` fields (Renderer.js `_renderScene`). Both
   * atlases are cleared once with scissor off, then each job renders into a
   * scissored sub-rect with `autoClear=false`.
   */
  render(): void {
    const renderer = this.session.platform.renderer as unknown as RendererShadowApi;
    const opaque = this.session.platform.queues.opaque;
    this.session.clearSignalOverride('ShadowDepth');
    const csmTarget = this.session.pool.current('ShadowDepth');
    const targets: RenderTarget[] = [csmTarget, this.localTarget];
    const saved = targets.map((target) => ({
      viewport: target.viewport.clone(),
      scissor: target.scissor.clone(),
      scissorTest: target.scissorTest,
      autoClear: renderer.autoClear,
    }));
    const oldColor = renderer.getClearColor(new Color()).clone();
    const oldAlpha = renderer.getClearAlpha();

    const hidden: Array<{ mesh: (typeof opaque)[number]['mesh']; wasVisible: boolean }> = [];
    for (const item of opaque) {
      if (item.desc.noShadowCast || Boolean(item.mesh.userData?.['noShadowCast'])) {
        hidden.push({ mesh: item.mesh, wasVisible: item.mesh.visible });
        item.mesh.visible = false;
        continue;
      }
      item.mesh.material = (item.adapted.shadow ?? this.session.defaultShadowMaterial) as Material;
    }
    const quad = this.session.platform.quad;
    const savedQuadMaterial = quad.material;
    try {
      renderer.setClearColor(this.white, 1);
      // CSM cascades are ALL rebuilt every frame, so a full clear is correct
      // for ShadowDepth. The LOCAL atlas is a CACHE: only refreshed tiles may
      // be cleared, otherwise `localShadowBudget` round-robin wipes the other
      // tiles white and their shadows flicker on/off frame to frame.
      csmTarget.viewport.set(0, 0, csmTarget.width, csmTarget.height);
      csmTarget.scissor.set(0, 0, csmTarget.width, csmTarget.height);
      csmTarget.scissorTest = false;
      renderer.setRenderTarget(csmTarget);
      renderer.clear();

      if (!this.localAtlasInitialized) {
        this.localTarget.viewport.set(0, 0, this.localTarget.width, this.localTarget.height);
        this.localTarget.scissor.set(0, 0, this.localTarget.width, this.localTarget.height);
        this.localTarget.scissorTest = false;
        renderer.setRenderTarget(this.localTarget);
        renderer.clear();
        this.localAtlasInitialized = true;
      }

      renderer.autoClear = false;
      for (const job of this.jobs) {
        const target = job.target === 'csm' ? csmTarget : this.localTarget;
        target.viewport.set(job.rect[0], job.rect[1], job.rect[2], job.rect[3]);
        target.scissor.set(job.rect[0], job.rect[1], job.rect[2], job.rect[3]);
        target.scissorTest = true;
        renderer.setRenderTarget(target);
        if (job.target === 'local' && job.clearBefore !== false) {
          // WebGPU render-pass loadOp=clear ignores the scissor rect, so a
          // scissored renderer.clear() is impossible. A white fullscreen quad
          // with forced depth=1 clears exactly the scissored tile instead.
          quad.material = this.clearMaterial;
          quad.render(renderer as unknown as Renderer);
        }
        // §14.3 packed_square_1tile: drive the shared per-material diagonal clip uniform
        // so every mesh keeps its own adapted.shadow (preserving alphaTest cutouts, side, skinning, morphs).
        this.uniforms.tsmClipCode.value = job.tsmClipCode ?? 0;
        renderer.render(this.session.platform.scene, job.camera);
      }
    } finally {
      this.uniforms.tsmClipCode.value = 0;
      quad.material = savedQuadMaterial;
      renderer.autoClear = saved[0]?.autoClear ?? true;
      renderer.setClearColor(oldColor, oldAlpha);
      for (let i = 0; i < targets.length; i += 1) {
        const target = targets[i]!;
        const state = saved[i]!;
        target.viewport.copy(state.viewport);
        target.scissor.copy(state.scissor);
        target.scissorTest = state.scissorTest;
      }
      renderer.setRenderTarget(null);
      for (const item of opaque) item.mesh.material = item.adapted.main as Material;
      for (const entry of hidden) entry.mesh.visible = entry.wasVisible;
    }
  }

  dispose(): void {
    // `localTarget` is now owned by the ResourcePool (declared local signal);
    // pool.disposeAll() releases it. Dispose private materials and storage buffers here.
    this.clearMaterial.dispose();
    disposeStorageAttributes(this.session.platform.renderer, [this.slotDataAttr]);
  }

  private cascadeSplits(ctx: FrameContext<RenderSession>): [number, number, number, number] {
    const cam = this.session.platform.camera;
    const near = Math.max(0.05, cam.near);
    const frustum = this.session.shadowFrustum;
    const camPos = new Vector3().setFromMatrixPosition(cam.matrixWorld);
    const fullBoundRadius = Math.max(frustum.sceneRadius, frustum.sceneFocusRadius);
    const sceneMaxViewZ = Math.max(
      near + 4,
      camPos.distanceTo(frustum.sceneFocusCenter) + fullBoundRadius * 1.1,
    );
    const focusFar = Math.max(20, frustum.camera.far);
    const far = Math.min(Math.max(near * 4, cam.far), focusFar, sceneMaxViewZ);
    const n = ctx.config.lighting.shadowCascades;
    const splits = [far, far, far, far];
    if (n <= 1) return splits as [number, number, number, number];
    // Practical split (`lambda = 0.68`) with `splitNear >= 0.35 m` so Cascade 0/1
    // stay substantially denser than single-cascade 4096² while still keeping
    // mid-range elevated oblique views inside tight inner cascades.
    const splitNear = Math.min(far * 0.2, Math.max(0.35, near));
    for (let i = 0; i < n; i += 1) {
      const t = (i + 1) / n;
      const uniformPart = splitNear + (far - splitNear) * t;
      const logPart = splitNear * (far / splitNear) ** t;
      splits[i] = i === n - 1
        ? far
        : uniformPart * 0.32 + logPart * 0.68;
    }
    return splits as [number, number, number, number];
  }

  private buildCascades(sun: LightSpec, splits: readonly number[], count: number): void {
    const cam = this.session.platform.camera;
    const frustum = this.session.shadowFrustum;
    const sceneCenter = frustum.sceneFocusCenter;
    const fullSceneRadius = Math.max(1.0, frustum.sceneRadius);
    const focusBoundRadius = Math.max(1.0, frustum.sceneFocusRadius);
    const lightDir = new Vector3(...sun.position).normalize();
    const tanHalf = Math.tan((cam.fov * Math.PI) / 360);
    const aspect = cam.aspect;
    const k2 = tanHalf * tanHalf * (1 + aspect * aspect);
    const tilePixels = count === 1 ? SHADOW_MAP_SIZE : SHADOW_MAP_SIZE / 2;
    for (let i = 0; i < count; i += 1) {
      const z0 = i === 0 ? Math.max(0.05, cam.near) : splits[i - 1]!;
      const z1 = splits[i]!;
      // Exact minimal rotation-invariant bounding sphere for perspective slice [z0, z1]:
      // shrinks cascade ortho radius by ~20–35% vs naive midpoint sphere without shimmer.
      const sliceSpan = Math.max(z1 - z0, 1e-4);
      const d = Math.min(z1, Math.max(z0, 0.5 * (z0 + z1) + (k2 * (z1 * z1 - z0 * z0)) / (2 * sliceSpan)));
      const rawRadius = Math.max(0.5, Math.hypot(z1 - d, Math.sqrt(k2) * z1));
      const centre = new Vector3(0, 0, -d).applyMatrix4(cam.matrixWorld);

      // Single-map mode (`count === 1`) covers the whole scene radius so far
      // corridors keep shadows; multi-cascade mode clamps near cascades to the
      // tighter `focusBoundRadius` and only widens the final cascade to `fullSceneRadius`.
      const capRadius = (count === 1 || i === count - 1) ? fullSceneRadius : focusBoundRadius;
      const radius = count === 1
        ? fullSceneRadius
        : Math.min(rawRadius, capRadius);
      if (count === 1 || rawRadius >= capRadius) {
        centre.copy(sceneCenter);
      } else {
        const toSlice = centre.clone().sub(sceneCenter);
        const maxOffset = Math.max(0, capRadius - radius);
        if (toSlice.length() > maxOffset) {
          toSlice.setLength(maxOffset);
          centre.copy(sceneCenter).add(toSlice);
        }
      }

      const camera = this.csmCameras[i]!;
      const far = Math.max(radius, fullSceneRadius) * 3.0 + 12;
      camera.left = -radius;
      camera.right = radius;
      camera.top = radius;
      camera.bottom = -radius;
      camera.near = 0.05;
      camera.far = far;
      camera.position.copy(centre).addScaledVector(lightDir, far * 0.5);
      camera.lookAt(centre);
      camera.updateMatrixWorld(true);
      camera.updateProjectionMatrix();

      // World-scale texel snapping keeps cascade projection stable under
      // camera translation so shadows do not shimmer.
      const texel = (2 * radius) / tilePixels;
      const origin = new Vector3(0, 0, 0).applyMatrix4(camera.matrixWorldInverse);
      const dx = Math.round(origin.x / texel) * texel - origin.x;
      const dy = Math.round(origin.y / texel) * texel - origin.y;
      const right = new Vector3().setFromMatrixColumn(camera.matrixWorld, 0);
      const up = new Vector3().setFromMatrixColumn(camera.matrixWorld, 1);
      camera.position.addScaledVector(right, dx).addScaledVector(up, dy);
      camera.updateMatrixWorld(true);

      const col = i % 2;
      const row = Math.floor(i / 2);
      const rect: readonly [number, number, number, number] = [
        col * tilePixels,
        row * tilePixels,
        tilePixels,
        tilePixels,
      ];
      const uvRect: readonly [number, number, number, number] = [
        rect[0] / SHADOW_MAP_SIZE,
        rect[1] / SHADOW_MAP_SIZE,
        tilePixels / SHADOW_MAP_SIZE,
        tilePixels / SHADOW_MAP_SIZE,
      ];
      this.writeSlot(i, camera, uvRect, [
        camera.near,
        camera.far,
        2 * radius,
        sun.sourceRadius ?? 0,
      ]);
      this.jobs.push({ slot: i, camera, target: 'csm', rect });
    }
  }

  private buildLocal(entry: LocalLightEntry, onlyFace?: number): void {
    const { spec, slot, faces } = entry;
    const position = new Vector3(...spec.position);
    const range = Math.max(1, spec.range ?? 40);
    const axis = new Vector3(...(spec.direction ?? [0, -1, 0])).normalize();
    const area = spec.kind === 'rect' || spec.kind === 'disk'
      || spec.kind === 'tube' || spec.kind === 'projector';
    // Stable tangent frame, EXACTLY the one LightDatabase uses for v4/v5.
    // Aligning the shadow camera's up with the emitter's up makes the atlas
    // X/Y axes coincide with (right, up), so the anisotropic PCSS ellipse can
    // be applied directly in tile UV without a per-slot rotation.
    const upHint = Math.abs(axis.y) > 0.98
      ? new Vector3(0, 0, 1) : new Vector3(0, 1, 0);
    const frameUp = new Vector3().crossVectors(axis,
      new Vector3().crossVectors(upHint, axis).normalize()).normalize();
    const halfWidth = Math.max(0.01, (spec.width ?? 1) * 0.5);
    const halfHeight = Math.max(0.01, (spec.height ?? 1) * 0.5);
    const sourceRadius = Math.max(0.02,
      Math.min(range * 0.5, spec.sourceRadius ?? Math.max(halfWidth, halfHeight)));
    // Energy-preserving ellipse: axisX * axisY == 1, so anisotropy changes
    // the SHAPE of the penumbra without inventing/removing shadow energy.
    const longAxis = halfWidth;
    const shortAxis = spec.kind === 'tube' || spec.kind === 'projector'
      ? Math.max(0.01, spec.extent ?? spec.sourceRadius ?? halfHeight)
      : halfHeight;
    const aspect = area
      ? Math.min(8, Math.max(0.125, longAxis / Math.max(shortAxis, 0.01)))
      : 1;
    const axisX = area ? Math.sqrt(aspect) : 1;
    const axisY = area ? 1 / axisX : 1;
    const shapeCode = spec.kind === 'rect' ? 1
      : spec.kind === 'disk' ? 2 : spec.kind === 'tube' ? 3
        : spec.kind === 'projector' ? 4 : 0;
    const startFace = onlyFace !== undefined ? onlyFace : 0;
    const endFace = onlyFace !== undefined ? onlyFace + 1 : faces;
    for (let face = startFace; face < endFace; face += 1) {
      const s = slot + face;
      const camera = this.localCameras[s]!;
      const cone = Math.min(85, Math.max(5, spec.outerConeDegrees ?? 45));
      camera.matrixAutoUpdate = true;
      camera.near = 0.05;
      camera.far = range;

      const isTsm = spec.kind === 'point' && entry.pointMode !== POINT_SHADOW_MODE_CUBE6;
      const isPackedTsm = entry.pointMode === POINT_SHADOW_MODE_TSM_PACKED;

      let worldPerUnit: number;
      if (isTsm) {
        const tsmFace = (face & 3) as 0 | 1 | 2 | 3;
        configureTsmCamera(
          camera,
          position,
          tsmFace,
          0.05,
          range,
          isPackedTsm ? 'packed_square_1tile' : 'rect_4tile',
        );
        // Effective projection width at unit distance: 2 * sqrt(6) ≈ 4.899
        worldPerUnit = 2 * Math.sqrt(6);
      } else {
        camera.fov = area ? 140 : spec.kind === 'point' ? 90 : cone * 2;
        camera.aspect = 1;
        camera.position.copy(position);
        if (spec.kind === 'point') {
          const dirs: [number, number, number][] = [
            [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
          ];
          const d = dirs[face]!;
          camera.up.set(0, face < 4 ? (face < 2 ? 1 : 0) : 1, face >= 2 && face < 4 ? 1 : 0)
            .normalize();
          camera.lookAt(position.clone().add(new Vector3(...d)));
        } else {
          camera.up.copy(frameUp);
          camera.lookAt(position.clone().add(axis));
        }
        camera.updateMatrixWorld(true);
        camera.updateProjectionMatrix();
        worldPerUnit = 2 * Math.tan((camera.fov * Math.PI) / 360);
      }

      const tile = isPackedTsm ? entry.tileStart : (entry.tileStart + face);
      const col = tile % LOCAL_TILES;
      const row = Math.floor(tile / LOCAL_TILES);
      const rect: readonly [number, number, number, number] = [
        col * LOCAL_TILE_SIZE,
        row * LOCAL_TILE_SIZE,
        LOCAL_TILE_SIZE,
        LOCAL_TILE_SIZE,
      ];
      const uvRect: readonly [number, number, number, number] = [
        col / LOCAL_TILES, row / LOCAL_TILES,
        1 / LOCAL_TILES, 1 / LOCAL_TILES,
      ];
      // Pack TSM metadata into slotShapes.z (10 + face for packed_square_1tile) and slotShapes.w (pointMode)
      const encodedShapeZ = isPackedTsm ? (10 + (face & 3)) : shapeCode;
      this.writeSlot(s, camera, uvRect, [
        camera.near,
        camera.far,
        worldPerUnit,
        area ? sourceRadius : (spec.sourceRadius ?? 0.25),
      ], [axisX, axisY, encodedShapeZ, entry.pointMode]);
      this.jobs.push({
        slot: s,
        camera,
        target: 'local',
        rect,
        tsmClipCode: isPackedTsm ? TSM_FACES[face & 3]!.clipCode : 0,
        clearBefore: isPackedTsm ? face === startFace : true,
      });
    }
  }

  private writeSlot(
    slot: number,
    camera: OrthographicCamera | PerspectiveCamera,
    uvRect: readonly [number, number, number, number],
    params: readonly [number, number, number, number],
    shape: readonly [number, number, number, number] = [1, 1, 0, 0],
  ): void {
    // Store the LIGHT-SPACE VP only. The main camera's world matrix is applied
    // to EVERY active slot each frame in refreshMatrices(), so cached tiles
    // stay correct when the camera moves.
    const vp = this.scratch
      .multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    const rows = matrixRows(vp);
    for (let r = 0; r < 4; r += 1) {
      const row = rows[r]!;
      const o = slot * 16 + r * 4;
      this.vpData[o] = row.x;
      this.vpData[o + 1] = row.y;
      this.vpData[o + 2] = row.z;
      this.vpData[o + 3] = row.w;
    }
    this.slotValid[slot] = 1;
    const q = slot * 4;
    this.rectData[q] = uvRect[0];
    this.rectData[q + 1] = uvRect[1];
    this.rectData[q + 2] = uvRect[2];
    this.rectData[q + 3] = uvRect[3];
    this.paramData[q] = params[0];
    this.paramData[q + 1] = params[1];
    this.paramData[q + 2] = params[2];
    this.paramData[q + 3] = params[3];
    this.shapeData[q] = shape[0];
    this.shapeData[q + 1] = shape[1];
    this.shapeData[q + 2] = shape[2];
    this.shapeData[q + 3] = shape[3];
  }

  private writeIdentity(slot: number, uvRect: readonly [number, number, number, number]): void {
    this.rectData.set(uvRect, slot * 4);
    this.paramData.set([0.05, 200, 20, 0.25], slot * 4);
    this.shapeData.set([1, 1, 0, 0], slot * 4);
    for (let k = 0; k < 16; k += 1) {
      this.vpData[slot * 16 + k] = 0;
      this.matrixData[slot * 16 + k] = 0;
    }
    for (let r = 0; r < 4; r += 1) {
      this.vpData[slot * 16 + r * 4 + r] = 1;
      this.matrixData[slot * 16 + r * 4 + r] = 1;
    }
    this.slotValid[slot] = 0;
  }

  /** VP * cameraWorld for every valid slot, including CACHED (unrefreshed) ones. */
  private refreshMatrices(cameraWorld: Matrix4): void {
    const e = this.vpData;
    for (let slot = 0; slot < MAX_SHADOW_SLOTS; slot += 1) {
      const o0 = slot * 16;
      if (this.slotValid[slot] === 0) {
        for (let k = 0; k < 16; k += 1) this.matrixData[o0 + k] = 0;
        for (let r = 0; r < 4; r += 1) this.matrixData[o0 + r * 4 + r] = 1;
        continue;
      }
      this.scratch.set(
        e[o0]!, e[o0 + 1]!, e[o0 + 2]!, e[o0 + 3]!,
        e[o0 + 4]!, e[o0 + 5]!, e[o0 + 6]!, e[o0 + 7]!,
        e[o0 + 8]!, e[o0 + 9]!, e[o0 + 10]!, e[o0 + 11]!,
        e[o0 + 12]!, e[o0 + 13]!, e[o0 + 14]!, e[o0 + 15]!,
      ).multiply(cameraWorld);
      const rows = matrixRows(this.scratch);
      for (let r = 0; r < 4; r += 1) {
        const row = rows[r]!;
        const o = o0 + r * 4;
        this.matrixData[o] = row.x;
        this.matrixData[o + 1] = row.y;
        this.matrixData[o + 2] = row.z;
        this.matrixData[o + 3] = row.w;
      }
    }
  }

  /** TSL accessors into the unified 7-vec4/slot shadow storage buffer. */
  matrixRowTsl(slotU: TslNode, row: 0 | 1 | 2 | 3): TslNode {
    const base = slotU.mul(uint(SHADOW_SLOT_STRIDE_VEC4));
    return row === 0 ? this.slotData.element(base) : this.slotData.element(base.add(uint(row)));
  }

  tileRectTsl(slotU: TslNode): TslNode {
    return this.slotData.element(slotU.mul(uint(SHADOW_SLOT_STRIDE_VEC4)).add(uint(4)));
  }

  slotParamsTsl(slotU: TslNode): TslNode {
    return this.slotData.element(slotU.mul(uint(SHADOW_SLOT_STRIDE_VEC4)).add(uint(5)));
  }

  slotShapesTsl(slotU: TslNode): TslNode {
    return this.slotData.element(slotU.mul(uint(SHADOW_SLOT_STRIDE_VEC4)).add(uint(6)));
  }

  private flushBuffers(): void {
    for (let s = 0; s < MAX_SHADOW_SLOTS; s += 1) {
      const dst = s * SHADOW_SLOT_STRIDE_VEC4 * 4;
      const mSrc = s * 16;
      const qSrc = s * 4;
      for (let k = 0; k < 16; k += 1) this.packedSlotData[dst + k] = this.matrixData[mSrc + k]!;
      for (let k = 0; k < 4; k += 1) {
        this.packedSlotData[dst + 16 + k] = this.rectData[qSrc + k]!;
        this.packedSlotData[dst + 20 + k] = this.paramData[qSrc + k]!;
        this.packedSlotData[dst + 24 + k] = this.shapeData[qSrc + k]!;
      }
    }
    (this.slotDataAttr.array as Float32Array).set(this.packedSlotData);
    this.slotDataAttr.needsUpdate = true;
  }
}
