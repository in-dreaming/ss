import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { KTX2Loader } from 'three/addons/loaders/KTX2Loader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { AnimationMixer, Box3, Mesh, Vector3, type BufferGeometry, type Material } from 'three/webgpu';
import type { SceneIndex } from '../contracts/index.js';
import type { CameraSample } from '../core/InputSource.js';
import type {
  MeshRenderItem,
  PbrSurfaceDesc,
  ThreePlatformContext,
} from '../platform/three/createPlatform.js';
import type { AdaptedMeshMaterials, PipelineMaterialAdapter } from '../render/graph/types.js';
import type { LightSpec } from '../render/lighting/lightTypes.js';
import type { GlobalFogMediumParams, LocalFogVolumeSpec } from '../render/fog/froxelMath.js';
import type { DecalSpec } from '../render/materials/decals.js';
import { isRefractiveOrWaterDesc } from '../render/features/gbufferFeature.js';
import { parseGltfLights } from './gltfLights.js';
import { extractGltfSurfaceDesc, type RawGltfMaterialLike } from './materialHeuristics.js';
import { createProceduralRoom } from './proceduralRoom.js';
import { createLightingLabScene } from './lightingLabScene.js';
import { createAvboitLabScene } from './avboitLabScene.js';
import { createVolumetricLabScene } from './volumetricLabScene.js';
import { createMaterialsLabScene } from './materialsLabScene.js';
import {
  createDynamicGeometryLabScene,
  type DynamicLabController,
} from './dynamicGeometryLabScene.js';

export interface LoadedSceneResult {
  readonly sceneEntry: SceneIndex['scenes'][number];
  readonly defaultCamera: CameraSample;
  readonly depthScale: number;
  readonly shadowSetup: {
    readonly center: [number, number, number];
    readonly radius: number;
    readonly lightDirection: [number, number, number];
    readonly focusCenter?: [number, number, number] | undefined;
    readonly focusRadius?: number | undefined;
  };
  readonly loadedReplay: unknown;
  readonly animatedItems: MeshRenderItem[];
  /** M1 §1.1: scene-declared static lights from an optional `lights.json`. */
  readonly sceneLights: LightSpec[];
  /** §4.2: scene-declared local fog volumes voxelized into the 3D Froxel volume. */
  readonly localFogVolumes: LocalFogVolumeSpec[];
  /** Optional scene-calibrated global fog medium overrides (e.g. indoor Bistro). */
  readonly globalFogOverrides?: Partial<GlobalFogMediumParams> | undefined;
  /** §6.5: scene-declared depth-projected OBB decals. */
  readonly decals: DecalSpec[];
  /** §7: optional procedural dynamic geometry lab controller (`t07_dynamic_geometry_lab`). */
  readonly dynamicLab?: DynamicLabController | undefined;
  /** §7.1: optional glTF skeletal/morph AnimationMixer (e.g. Fox / MorphStressTest). */
  readonly gltfMixer?: AnimationMixer | undefined;
  readonly logMessage: string;
}

async function fetchJson<T>(url: string): Promise<T> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url} -> HTTP ${response.status}`);
  return response.json() as Promise<T>;
}

const asVec3 = (v: unknown, fallback: [number, number, number]): [number, number, number] =>
  Array.isArray(v) && v.length === 3 && v.every((n) => typeof n === 'number')
    ? [v[0] as number, v[1] as number, v[2] as number]
    : fallback;
const asNumber = (v: unknown, fallback: number): number =>
  typeof v === 'number' && Number.isFinite(v) ? v : fallback;
const optionalNumber = (v: unknown): number | undefined =>
  typeof v === 'number' && Number.isFinite(v) ? v : undefined;

/** §1.7: strict kind whitelist; unknown kinds fall back to the legacy sun. */
const LIGHT_KINDS = [
  'directional', 'point', 'spot', 'rect',
  'disk', 'tube', 'sphere', 'hemisphere', 'projector',
] as const;
export type RigLightKind = (typeof LIGHT_KINDS)[number];
function parseLightKind(v: unknown): RigLightKind {
  if (v === 'tri') return 'rect';
  return typeof v === 'string' && (LIGHT_KINDS as readonly string[]).includes(v)
    ? v as RigLightKind
    : 'directional';
}
const parseShape = (v: unknown, rawType?: unknown): LightSpec['shape'] => {
  const candidate = v ?? (rawType === 'tri' ? 'tri' : undefined);
  if (candidate === 'tri') return 'tri';
  return typeof candidate === 'string'
    && (LIGHT_KINDS as readonly string[]).includes(candidate)
    && candidate !== 'directional' && candidate !== 'point' && candidate !== 'spot'
    ? candidate as LightSpec['shape']
    : undefined;
};
const parseUnit = (v: unknown): LightSpec['unit'] =>
  v === 'lm' || v === 'cd' || v === 'lx' || v === 'nt' || v === 'unitless'
    ? v
    : undefined;

/** M1 §1.8: named rig presets can also carry per-preset lighting config. */
export interface ResolvedLightRig {
  readonly lights: LightSpec[];
  readonly config: Readonly<Record<string, unknown>> | null;
  readonly label: string;
}

interface LightRigIndex {
  readonly rigs: Record<string, unknown>;
  readonly presets: Record<string, unknown>;
}

let rigIndexPromise: Promise<LightRigIndex> | null = null;

function loadLightRigIndex(): Promise<LightRigIndex> {
  rigIndexPromise ??= fetchJson<{
    rigs?: Record<string, unknown>;
    presets?: Record<string, unknown>;
  }>('/scenes/light-rigs.json')
    .then((value) => ({ rigs: value.rigs ?? {}, presets: value.presets ?? {} }))
    .catch(() => {
      rigIndexPromise = null;
      return { rigs: {}, presets: {} };
    });
  return rigIndexPromise;
}

/** Explicit light-array -> strict LightSpec mapping (no `any`, no schema drift). */
function parseLightSpecs(entries: unknown): LightSpec[] {
  if (!Array.isArray(entries)) return [];
  return entries
    .filter((entry): entry is Record<string, unknown> =>
      typeof entry === 'object' && entry !== null && !Array.isArray(entry))
    .map((raw, index) => {
      const kind = parseLightKind(raw['type']);
      return {
        id: typeof raw['id'] === 'string' ? raw['id'] : `scene_light_${index}`,
        kind,
        enabled: raw['enabled'] !== false,
        intensity: asNumber(raw['intensity'], 1),
        color: asVec3(raw['color'], [1, 1, 1]),
        position: asVec3(raw['position'], [0, 1, 0]),
        ...(Array.isArray(raw['direction']) ? { direction: asVec3(raw['direction'], [0, -1, 0]) } : {}),
        ...(optionalNumber(raw['range']) === undefined ? {} : { range: raw['range'] as number }),
        ...(optionalNumber(raw['innerConeDegrees']) === undefined ? {} : { innerConeDegrees: raw['innerConeDegrees'] as number }),
        ...(optionalNumber(raw['outerConeDegrees']) === undefined ? {} : { outerConeDegrees: raw['outerConeDegrees'] as number }),
        ...(optionalNumber(raw['sourceRadius']) === undefined ? {} : { sourceRadius: raw['sourceRadius'] as number }),
        ...(optionalNumber(raw['angularRadius']) === undefined ? {} : { angularRadius: raw['angularRadius'] as number }),
        ...(optionalNumber(raw['width']) === undefined ? {} : { width: raw['width'] as number }),
        ...(optionalNumber(raw['height']) === undefined ? {} : { height: raw['height'] as number }),
        ...(optionalNumber(raw['iesProfileId']) === undefined ? {} : { iesProfileId: raw['iesProfileId'] as number }),
        ...(optionalNumber(raw['iesScale']) === undefined ? {} : { iesScale: raw['iesScale'] as number }),
        ...(typeof raw['castShadow'] === 'boolean' ? { castShadow: raw['castShadow'] as boolean } : {}),
        ...(raw['twoSided'] === true ? { twoSided: true } : {}),
        // --- §1.7 / §1.9 extended emitter metadata ------------------------
        ...(parseShape(raw['shape'], raw['type']) === undefined
          ? {}
          : { shape: parseShape(raw['shape'], raw['type'])! }),
        ...(optionalNumber(raw['extent']) === undefined ? {} : { extent: raw['extent'] as number }),
        ...(optionalNumber(raw['cookieId']) === undefined ? {} : { cookieId: raw['cookieId'] as number }),
        ...(raw['cookieOrtho'] === true ? { cookieOrtho: true } : {}),
        ...(optionalNumber(raw['penumbraSoftness']) === undefined ? {} : { penumbraSoftness: raw['penumbraSoftness'] as number }),
        ...(parseUnit(raw['unit']) === undefined ? {} : { unit: parseUnit(raw['unit'])! }),
        ...(raw['emissiveProxyCoupled'] === true ? { emissiveProxyCoupled: true } : {}),
        ...(Array.isArray(raw['groundColor'])
          ? { groundColor: asVec3(raw['groundColor'], [0.22, 0.2, 0.18]) }
          : {}),
      } satisfies LightSpec;
    });
}

/**
 * Deterministic golden-angle orbit generator for `cluster_stress_*` presets.
 * No Math.random(): two runs with the same count produce byte-identical rigs,
 * which is required for the 1/16/64/256 GPU readback assertions.
 */
function expandOrbitGenerator(generator: Record<string, unknown>): LightSpec[] {
  const count = Math.max(1, Math.min(4095, Math.round(asNumber(generator['count'], 16))));
  const kind = generator['kind'] === 'spot' ? 'spot' : 'point';
  const intensity = asNumber(generator['intensity'], 0.8);
  const range = asNumber(generator['range'], 9);
  const radius = asNumber(generator['radius'], 4.5);
  const height = asNumber(generator['height'], 2);
  const center = asVec3(generator['center'], [0, 0, -8]);
  const color = asVec3(generator['color'], [1, 0.85, 0.7]);
  const lights: LightSpec[] = [];
  for (let i = 0; i < count; i += 1) {
    const angle = (i * 2.399963229728653) % (Math.PI * 2);
    const r = radius * (0.35 + 0.65 * ((i % 17) / 17));
    lights.push({
      id: `orbit_${String(i).padStart(3, '0')}`,
      kind,
      enabled: true,
      intensity,
      color,
      position: [center[0] + Math.cos(angle) * r, center[1] + height + (i % 3) * 0.45, center[2] + Math.sin(angle) * r],
      range,
      ...(kind === 'spot'
        ? { direction: [0, -1, 0] as const, innerConeDegrees: 18, outerConeDegrees: 40 }
        : {}),
    });
  }
  return lights;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/**
 * Resolve either the scene's default rig (`null`) or a named preset.
 * Presets may reference a rig by `"rig:<sceneId>"` or generate an orbit.
 */
export async function resolveLightRig(
  presetName: string | null,
  sceneId: string,
): Promise<ResolvedLightRig> {
  const index = await loadLightRigIndex();
  const preset = presetName ? index.presets[presetName] : undefined;
  if (!presetName || !isRecord(preset)) {
    return {
      lights: parseLightSpecs(index.rigs[sceneId]),
      config: null,
      label: presetName ?? 'scene_default',
    };
  }
  const label = typeof preset['displayName'] === 'string' ? preset['displayName'] : presetName;
  const config = isRecord(preset['config']) ? preset['config'] : null;
  const source = preset['lights'];
  let lights: LightSpec[];
  if (typeof source === 'string' && source.startsWith('rig:')) {
    lights = parseLightSpecs(index.rigs[source.slice(4)]);
  } else if (Array.isArray(source)) {
    lights = parseLightSpecs(source);
  } else if (isRecord(preset['generator'])) {
    lights = expandOrbitGenerator(preset['generator']);
  } else {
    lights = [];
  }
  return { lights, config, label };
}

/** Names are exposed so the HUD can build a fixed, deterministic dropdown. */
export function listLightRigPresets(): readonly string[] {
  return [
    'all_types_showcase',
    'emissive_proxy_ab',
    'cluster_heatmap',
    'shadow_pcss_csm',
    'ltc_ies_ab',
    'dynamic_screen',
    'cluster_stress_16',
    'cluster_stress_64',
    'cluster_stress_256',
    'stress_1024_lights',
    'stress_4096_lights',
    'tsm_12_points',
  ];
}

/** Scene-declared static lights from the single scene rig index (no 404 probes). */
async function loadSceneLightRig(
  sceneId: string,
  onLog: (msg: string) => void,
): Promise<LightSpec[]> {
  const resolved = await resolveLightRig(null, sceneId);
  if (resolved.lights.length > 0) {
    onLog(`scene light rig: ${resolved.lights.length} declared lights`);
  }
  return resolved.lights;
}

export function populateQueues(platform: ThreePlatformContext, items: readonly MeshRenderItem[]): void {
  platform.queues.all = [...items];
  platform.queues.refractive = items.filter((item) => isRefractiveOrWaterDesc(item.desc));
  platform.queues.opaque = items.filter(
    (item) => !item.desc.transparent && !isRefractiveOrWaterDesc(item.desc),
  );
  platform.queues.transparent = items.filter(
    (item) => item.desc.transparent && !isRefractiveOrWaterDesc(item.desc),
  );
}

/**
 * Pipeline-agnostic scene loader and material binder.
 *
 * Scenes only produce `MeshRenderItem`s carrying neutral `PbrSurfaceDesc`
 * metadata. Switching pipelines calls `rebindSceneMaterials()` to swap every
 * mesh's material set in-place without re-fetching or re-decoding glTF/KTX2!
 */
export function clearLoadedScene(platform: ThreePlatformContext): void {
  // Procedural scenes (T01 / T05) allocate fresh BufferGeometry per load.
  // Removing the meshes from the scene without disposing them leaked GPU
  // vertex/index buffers on every scene switch. Deduplicate: glTF meshes and
  // lab walls commonly share one geometry instance.
  const geometries = new Set<BufferGeometry>();
  for (const item of platform.queues.all) {
    item.adapted.dispose();
    geometries.add(item.mesh.geometry);
  }
  for (const geometry of geometries) geometry.dispose();
  platform.queues.all = [];
  platform.queues.opaque = [];
  platform.queues.transparent = [];
  platform.queues.refractive = [];

  for (const child of [...platform.scene.children]) {
    platform.scene.remove(child);
  }
}

export function rebindSceneMaterials(
  platform: ThreePlatformContext,
  adapter: PipelineMaterialAdapter<PbrSurfaceDesc>,
): void {
  for (const item of platform.queues.all) {
    const prev = item.adapted;
    const next = adapter.adaptSurface(item.desc);
    item.mesh.material = next.main as Material;
    const isRefract = isRefractiveOrWaterDesc(item.desc);
    item.mesh.layers.set(isRefract ? 2 : item.desc.transparent ? 1 : 0);
    item.adapted = next;
    prev.dispose();
  }
}

export async function loadSceneIntoPlatform(
  sceneId: string,
  sceneIndex: SceneIndex,
  platform: ThreePlatformContext,
  adapter: PipelineMaterialAdapter<PbrSurfaceDesc>,
  onLog: (msg: string) => void,
): Promise<LoadedSceneResult> {
  const entry = sceneIndex.scenes.find((item) => item.sceneId === sceneId);
  if (!entry) throw new Error(`unknown scene ${sceneId}`);

  clearLoadedScene(platform);

  const replayPath = sceneId === 't01_color_bounce_box'
    ? 'scenes/procedural/T01.replay.json'
    : sceneId === 't05_lighting_lab'
      ? 'scenes/procedural/T05.replay.json'
      : sceneId === 't09_avboit_lab'
        || sceneId === 't12_volumetric_lab'
        || sceneId === 't13_materials_lab'
        || sceneId === 't07_dynamic_geometry_lab'
        ? null
        : `${entry.manifestPath.replace(/\/[^/]+$/, '')}/${sceneId}.replay.json`;
  let loadedReplay: unknown = null;
  if (replayPath !== null) {
    try {
      loadedReplay = await fetchJson<unknown>(`/${replayPath}`);
    } catch {
      /* T15 / provisional replays are optional */
    }
  }

  if (sceneId === 't01_color_bounce_box') {
    const room = createProceduralRoom(adapter);
    for (const child of [...room.scene.children]) {
      platform.scene.add(child);
    }
    populateQueues(platform, room.items);

    const defaultCamera: CameraSample = {
      position: [0, 1.6, 4],
      target: [0, 1.2, 0],
      fovDegrees: 60,
      near: 0.05,
      far: 1000,
    };
    const sceneLights = await loadSceneLightRig(sceneId, onLog);
    // §4.2: T01.scene.json declares `local_fog_box` at [0, 1.4, -0.4] scale [3.2, 2.6, 3.2].
    // Keep its default density gentle so existing T01 froxel-vs-analytic calibration holds,
    // while genuinely voxelizing it into the 3D Froxel grid (zero screen-space alpha box).
    const t01LocalFogVolumes: LocalFogVolumeSpec[] = [
      {
        id: 'local_fog_box',
        kind: 'box',
        center: [0, 1.4, -0.4],
        halfExtents: [1.6, 1.3, 1.6],
        falloff: 0.28,
        sigmaA: [0.002, 0.002, 0.002],
        sigmaS: [0.008, 0.009, 0.011],
        phaseG: 0.45,
      },
    ];
    return {
      sceneEntry: entry,
      defaultCamera,
      depthScale: 20,
      shadowSetup: {
        center: [0, 1.5, 0],
        radius: 3.2,
        lightDirection: [0.4, 0.8, 0.3],
      },
      loadedReplay,
      animatedItems: room.animated,
      sceneLights,
      localFogVolumes: t01LocalFogVolumes,
      decals: [],
      logMessage: `scene ${sceneId}: procedural T01 colour-bounce room (opaque + transparent panel + local_fog_box)`,
    };
  }

  if (sceneId === 't05_lighting_lab') {
    const lab = createLightingLabScene(adapter);
    for (const child of [...lab.scene.children]) platform.scene.add(child);
    populateQueues(platform, lab.items);
    const defaultCamera: CameraSample = {
      position: [0, 2.1, 7.5],
      target: [0, 1.0, -8],
      fovDegrees: 60,
      near: 0.05,
      far: 1000,
    };
    const sceneLights = await loadSceneLightRig(sceneId, onLog);
    return {
      sceneEntry: entry,
      defaultCamera,
      depthScale: 60,
      shadowSetup: {
        center: [0, 1.2, -8],
        radius: 18,
        lightDirection: [0.4, 0.8, 0.3],
        focusCenter: [0, 1.0, -6],
        focusRadius: 12,
      },
      loadedReplay,
      animatedItems: lab.animated,
      sceneLights,
      localFogVolumes: [],
      decals: [],
      logMessage: `scene ${sceneId}: procedural M1 lighting lab (${lab.items.length} meshes, zero external assets)`,
    };
  }

  if (sceneId === 't09_avboit_lab') {
    const lab = createAvboitLabScene(adapter);
    for (const child of [...lab.scene.children]) platform.scene.add(child);
    populateQueues(platform, lab.items);
    const defaultCamera: CameraSample = {
      position: [0.2, 1.32, 4.65],
      target: [0.2, 1.22, -0.4],
      fovDegrees: 54,
      near: 0.05,
      far: 100,
    };
    const sceneLights = await loadSceneLightRig(sceneId, onLog);
    return {
      sceneEntry: entry,
      defaultCamera,
      depthScale: 24,
      shadowSetup: {
        center: [0.2, 1.4, -0.2],
        radius: 5.2,
        lightDirection: [0.35, 0.85, 0.45],
      },
      loadedReplay,
      animatedItems: lab.animated,
      sceneLights,
      localFogVolumes: [],
      decals: [],
      logMessage: `scene ${sceneId}: procedural T09 AVBOIT + GPU particle lab (${lab.items.length} meshes, ${lab.transparent.length} transparent)`,
    };
  }

  if (sceneId === 't12_volumetric_lab') {
    const lab = createVolumetricLabScene(adapter);
    for (const child of [...lab.scene.children]) platform.scene.add(child);
    populateQueues(platform, lab.items);
    const defaultCamera: CameraSample = {
      position: [0.0, 2.05, 7.6],
      target: [0.0, 1.45, -3.2],
      fovDegrees: 54,
      near: 0.05,
      far: 120,
    };
    const sceneLights = await loadSceneLightRig(sceneId, onLog);
    return {
      sceneEntry: entry,
      defaultCamera,
      depthScale: 40,
      shadowSetup: {
        center: [0, 1.8, -4.5],
        radius: 13.0,
        lightDirection: [-0.62, 0.68, -0.38],
        focusCenter: [-1.5, 1.6, -4.2],
        focusRadius: 8.5,
      },
      loadedReplay,
      animatedItems: lab.animated,
      sceneLights,
      localFogVolumes: lab.localFogVolumes,
      decals: [],
      logMessage: `scene ${sceneId}: procedural T10–T12 volumetric fog / God Rays / FSSS-B lab (${lab.items.length} meshes, ${lab.localFogVolumes.length} local volumes)`,
    };
  }

  if (sceneId === 't13_materials_lab') {
    const lab = createMaterialsLabScene(platform, adapter);
    populateQueues(platform, lab.items);
    const defaultCamera: CameraSample = {
      position: [0.0, 2.25, 6.2],
      target: [0.0, 1.25, -2.5],
      fovDegrees: 56,
      near: 0.05,
      far: 120,
    };
    const sceneLights = await loadSceneLightRig(sceneId, onLog);
    return {
      sceneEntry: entry,
      defaultCamera,
      depthScale: 36,
      shadowSetup: {
        center: [0, 1.5, -2.5],
        radius: 14.0,
        lightDirection: [0.42, 0.78, 0.45],
        focusCenter: [0, 1.2, -2.2],
        focusRadius: 10.5,
      },
      loadedReplay,
      animatedItems: lab.animatedItems,
      sceneLights,
      localFogVolumes: [],
      decals: lab.decals,
      logMessage: `scene ${sceneId}: procedural T13 Chapter 6 M4 Materials Lab (${lab.items.length} meshes, ${platform.queues.refractive.length} refractive/water, ${lab.decals.length} decals)`,
    };
  }

  if (sceneId === 't07_dynamic_geometry_lab') {
    const lab = createDynamicGeometryLabScene(platform, adapter);
    populateQueues(platform, lab.items);
    const defaultCamera: CameraSample = {
      position: [0.0, 2.55, 7.6],
      target: [0.0, 1.2, -3.2],
      fovDegrees: 54,
      near: 0.05,
      far: 120,
    };
    const sceneLights = await loadSceneLightRig(sceneId, onLog);
    return {
      sceneEntry: entry,
      defaultCamera,
      depthScale: 45,
      shadowSetup: {
        center: [0, 1.8, -3.5],
        radius: 16.0,
        lightDirection: [0.42, 0.80, 0.42],
        focusCenter: [0, 1.2, -1.5],
        focusRadius: 11.5,
      },
      loadedReplay,
      animatedItems: [],
      sceneLights,
      localFogVolumes: [],
      decals: [],
      dynamicLab: lab,
      logMessage: `scene ${sceneId}: procedural T07 Chapter 7 Dynamic Geometry + GPU Culling/LOD Lab (${lab.items.length} meshes, ${lab.crowdSpecs.length} GPU-culled LOD crowd instances)`,
    };
  }

  const manifest = await fetchJson<{
    cooked: { uri: string };
    variants?: Array<{ id: string; uri: string }>;
    replay: { uri: string | null };
  }>(
    `/${entry.manifestPath}`,
  );
  const resolvedCookedUri = sceneId === 'bistro_exterior'
    ? (manifest.variants?.find((v) => v.id === 'exterior_web')?.uri ?? manifest.cooked.uri)
    : manifest.cooked.uri;
  if (sceneId !== 'bistro_exterior' && manifest.replay?.uri && manifest.replay.uri !== replayPath) {
    try {
      loadedReplay = await fetchJson<unknown>(`/${manifest.replay.uri}`);
    } catch {
      /* fall back to derived replay */
    }
  }

  const loader = new GLTFLoader();
  const ktx2 = new KTX2Loader()
    .setTranscoderPath('/node_modules/three/examples/jsm/libs/basis/')
    .detectSupport(platform.renderer);
  loader.setKTX2Loader(ktx2);
  loader.setMeshoptDecoder(MeshoptDecoder);
  const gltf = await loader.loadAsync(`/${resolvedCookedUri}`);

  const items: MeshRenderItem[] = [];
  let meshes = 0;
  let transparentCount = 0;
  let implicitCutouts = 0;

  // Detect defective FBX/obj2gltf exports where 100% of solid architectural
  // materials were tagged `alphaMode: "BLEND"` with `opacity: 1.0` (e.g. Bistro Exterior).
  const uniqueRawMats = new Set<Material>();
  let rawBlendOpaqueAlpha = 0;
  gltf.scene.traverse((object) => {
    const maybeMesh = object as Mesh & { isMesh?: boolean };
    if (!maybeMesh.isMesh) return;
    const rawMat = Array.isArray(maybeMesh.material) ? maybeMesh.material[0] : maybeMesh.material;
    if (rawMat && !uniqueRawMats.has(rawMat)) {
      uniqueRawMats.add(rawMat);
      const rm = rawMat as unknown as RawGltfMaterialLike;
      if (rm.transparent === true && (rm.opacity ?? 1) >= 0.99) rawBlendOpaqueAlpha += 1;
    }
  });
  const sanitizeAllBlendGltf = uniqueRawMats.size > 16 && rawBlendOpaqueAlpha === uniqueRawMats.size;
  if (sanitizeAllBlendGltf) {
    onLog(`scene ${sceneId}: detected all-BLEND glTF export (${uniqueRawMats.size} mats), restoring opaque architectural materials`);
  }

  // Deduplicate adapted materials per (raw glTF Material, noShadowCast) so heavy
  // glTF scenes (e.g. Bistro: 2062 meshes sharing 70 materials) reuse 70 GPU
  // pipeline/bindGroup material instances instead of compiling 2062 duplicates.
  const adaptedCache = new Map<unknown, { adapted: AdaptedMeshMaterials; desc: PbrSurfaceDesc; disposed: boolean }>();
  const rawMatsToDispose = new Set<Material>();

  gltf.scene.traverse((object) => {
    const maybeMesh = object as Mesh & { isMesh?: boolean };
    if (!maybeMesh.isMesh) return;
    const rawMat = Array.isArray(maybeMesh.material) ? maybeMesh.material[0] : maybeMesh.material;
    const noShadowCast = Boolean(maybeMesh.userData?.['noShadowCast']);

    if (Array.isArray(maybeMesh.material)) {
      for (const m of maybeMesh.material) if (m) rawMatsToDispose.add(m);
    } else if (rawMat) {
      rawMatsToDispose.add(rawMat as Material);
    }

    let desc: PbrSurfaceDesc;
    let adapted: AdaptedMeshMaterials;
    const cacheKey = rawMat ? `${(rawMat as Material).uuid}:${noShadowCast ? 1 : 0}` : null;
    const cached = cacheKey ? adaptedCache.get(cacheKey) : undefined;
    if (cached) {
      desc = cached.desc;
      const sharedEntry = cached;
      adapted = {
        main: sharedEntry.adapted.main,
        shadow: sharedEntry.adapted.shadow,
        depth: sharedEntry.adapted.depth,
        motionUniform: sharedEntry.adapted.motionUniform,
        dispose() {
          if (!sharedEntry.disposed) {
            sharedEntry.disposed = true;
            sharedEntry.adapted.dispose();
          }
        },
      };
    } else {
      desc = extractGltfSurfaceDesc(
        rawMat as unknown as RawGltfMaterialLike,
        noShadowCast,
        sanitizeAllBlendGltf,
      );
      const baseAdapted = adapter.adaptSurface(desc);
      if (cacheKey) {
        const entry = { adapted: baseAdapted, desc, disposed: false };
        adaptedCache.set(cacheKey, entry);
        adapted = {
          main: baseAdapted.main,
          shadow: baseAdapted.shadow,
          depth: baseAdapted.depth,
          motionUniform: baseAdapted.motionUniform,
          dispose() {
            if (!entry.disposed) {
              entry.disposed = true;
              entry.adapted.dispose();
            }
          },
        };
      } else {
        adapted = baseAdapted;
      }
    }

    if (desc.implicitAlphaMask) implicitCutouts += 1;
    if (desc.transparent) transparentCount += 1;

    maybeMesh.material = adapted.main as Material;
    const isRefract = isRefractiveOrWaterDesc(desc);
    maybeMesh.layers.set(isRefract ? 2 : desc.transparent ? 1 : 0);

    items.push({
      id: maybeMesh.name || `mesh_${meshes}`,
      mesh: maybeMesh,
      desc,
      adapted,
    });
    meshes += 1;
  });

  // Dispose temporary GLTFLoader MeshStandardMaterial wrappers once traversal finishes.
  for (const m of rawMatsToDispose) m.dispose?.();

  // Static spatial-chunked material batching for heavy glTF scenes
  // (e.g. Bistro 2062 meshes -> ~200 compact chunks). Keeps 8 m spatial culling
  // locality while slashing WebGPU per-draw CPU submission overhead by ~8-10x.
  // Any node (or descendant of a node) targeted by a glTF animation track is
  // excluded so animated props keep independent transforms.
  const animatedNodeNames = new Set<string>();
  if (Array.isArray(gltf.animations)) {
    for (const clip of gltf.animations) {
      for (const track of clip.tracks ?? []) {
        const dotIdx = track.name.indexOf('.');
        const rawTarget = dotIdx >= 0 ? track.name.slice(0, dotIdx) : track.name;
        // Handle both plain node names and PropertyBinding path segments.
        for (const seg of rawTarget.split('/')) {
          if (seg) animatedNodeNames.add(seg);
        }
      }
    }
  }
  const hasAnimatedAncestor = (obj: Mesh): boolean => {
    if (animatedNodeNames.size === 0) return false;
    let cur: { name?: string; parent?: unknown } | null = obj;
    while (cur) {
      if (cur.name && animatedNodeNames.has(cur.name)) return true;
      cur = (cur.parent as { name?: string; parent?: unknown } | null) ?? null;
    }
    return false;
  };

  let finalItems = items;
  if (items.length > 256) {
    gltf.scene.updateMatrixWorld(true);
    const CELL_SIZE = 8.0;
    const tmpBox = new Box3();
    const tmpCenter = new Vector3();
    const buckets = new Map<string, MeshRenderItem[]>();
    const keptItems: MeshRenderItem[] = [];

    for (const item of items) {
      const m = item.mesh as Mesh & {
        isSkinnedMesh?: boolean;
        isInstancedMesh?: boolean;
        morphTargetInfluences?: unknown[];
      };
      const geo = m.geometry;
      const isOpaqueStatic = !item.desc.transparent
        && !isRefractiveOrWaterDesc(item.desc)
        && !m.isSkinnedMesh
        && !m.isInstancedMesh
        && (!m.morphTargetInfluences || m.morphTargetInfluences.length === 0)
        && !hasAnimatedAncestor(m)
        && Boolean(geo?.attributes?.['position'])
        && m.matrixWorld.determinant() > 1e-6;

      if (!isOpaqueStatic) {
        keptItems.push(item);
        continue;
      }

      const attrNames = Object.keys(geo.attributes).sort();
      let hasInterleaved = false;
      const sigParts: string[] = [];
      for (const name of attrNames) {
        const attr = geo.attributes[name] as unknown as {
          isInterleavedBufferAttribute?: boolean;
          itemSize?: number;
          normalized?: boolean;
          array?: { constructor?: { name?: string } };
        };
        if (attr?.isInterleavedBufferAttribute) {
          hasInterleaved = true;
          break;
        }
        sigParts.push(`${name}:${attr.itemSize}:${attr.normalized ? 1 : 0}:${attr.array?.constructor?.name ?? ''}`);
      }
      if (hasInterleaved) {
        keptItems.push(item);
        continue;
      }

      if (!geo.boundingBox) geo.computeBoundingBox();
      if (!geo.boundingBox) {
        keptItems.push(item);
        continue;
      }
      tmpBox.copy(geo.boundingBox).applyMatrix4(m.matrixWorld);
      tmpBox.getCenter(tmpCenter);
      const cx = Math.floor(tmpCenter.x / CELL_SIZE);
      const cy = Math.floor(tmpCenter.y / CELL_SIZE);
      const cz = Math.floor(tmpCenter.z / CELL_SIZE);
      const noShadow = Boolean(item.desc.noShadowCast || m.userData?.['noShadowCast']) ? 1 : 0;
      const indexed = geo.index ? 1 : 0;
      const matUuid = (item.adapted.main as Material).uuid;
      const key = `${matUuid}|${noShadow}|${cx},${cy},${cz}|${indexed}|${sigParts.join(',')}`;
      let list = buckets.get(key);
      if (!list) {
        list = [];
        buckets.set(key, list);
      }
      list.push(item);
    }

    let mergedSourceCount = 0;
    let mergedBatchCount = 0;
    for (const [key, group] of buckets) {
      if (group.length < 2) {
        keptItems.push(group[0]!);
        continue;
      }
      const baked: BufferGeometry[] = [];
      for (const item of group) {
        const cloned = item.mesh.geometry.clone();
        cloned.applyMatrix4(item.mesh.matrixWorld);
        baked.push(cloned);
      }
      const mergedGeo = mergeGeometries(baked, false);
      for (const g of baked) g.dispose();
      if (!mergedGeo) {
        for (const item of group) keptItems.push(item);
        continue;
      }
      mergedGeo.computeBoundingBox();
      mergedGeo.computeBoundingSphere();

      const rep = group[0]!;
      const batchMesh = new Mesh(mergedGeo, rep.adapted.main as Material);
      batchMesh.name = `static_batch_${mergedBatchCount}`;
      batchMesh.layers.set(0);
      if (rep.desc.noShadowCast || rep.mesh.userData?.['noShadowCast']) {
        batchMesh.userData['noShadowCast'] = true;
      }
      gltf.scene.add(batchMesh);

      for (const item of group) {
        item.mesh.parent?.remove(item.mesh);
        item.mesh.geometry.dispose();
      }

      keptItems.push({
        id: `${batchMesh.name}_${key.slice(0, 8)}`,
        mesh: batchMesh,
        desc: rep.desc,
        adapted: rep.adapted,
      });
      mergedSourceCount += group.length;
      mergedBatchCount += 1;
    }

    if (mergedBatchCount > 0) {
      finalItems = keptItems;
      onLog(
        `static batching: ${items.length} -> ${finalItems.length} draw items `
        + `(merged ${mergedSourceCount} meshes into ${mergedBatchCount} spatial chunks)`,
      );
    }
  }

  ktx2.dispose();
  platform.scene.add(gltf.scene);
  populateQueues(platform, finalItems);

  const bounds = new Box3().setFromObject(gltf.scene);
  const center = bounds.getCenter(new Vector3());
  const size = bounds.getSize(new Vector3());
  const radius = Math.max(size.x, size.y, size.z, 0.01);

  const rawReplay = loadedReplay as {
    camera?: Array<{
      frame: number;
      position: [number, number, number];
      target: [number, number, number];
      fovDegrees: number;
      near: number;
      far: number;
    }>;
    frames?: Array<{
      frame: number;
      camera?: {
        position: [number, number, number];
        target: [number, number, number];
        fovDegrees: number;
        near: number;
        far: number;
      };
    }>;
  } | null;
  const authored = rawReplay?.camera?.[0] ?? (
    rawReplay?.frames?.[0]?.camera
      ? { frame: rawReplay.frames[0].frame, ...rawReplay.frames[0].camera }
      : undefined
  );

  // Curated interactive live-mode viewpoints for heavy downloaded scenes so
  // users land inside the actual courtyard / cafe interior instead of the
  // provisional AABB-derived replay frame 0 (replay mode still uses
  // `loadedReplay.camera` directly and is completely unaffected).
  const LIVE_HEAVY_CAMERAS: Record<string, CameraSample> = {
    sponza_intel_web: {
      position: [-9.5, 1.8, 0.2],
      target: [3.5, 6.4, -0.2],
      fovDegrees: 58,
      near: 0.05,
      far: 155,
    },
    bistro_web: {
      position: [1.5, 1.8, 1.5],
      target: [6.5, 1.6, -2.5],
      fovDegrees: 55,
      near: 0.05,
      far: 90,
    },
    bistro_exterior: {
      position: [-16.5, 2.3, -1.5],
      target: [-1.5, 2.8, 0.8],
      fovDegrees: 56,
      near: 0.05,
      far: 180,
    },
    san_miguel_web: {
      position: [6.5, 2.0, 6.0],
      target: [16.5, 4.6, 0.8],
      fovDegrees: 56,
      near: 0.05,
      far: 285,
    },
  };

  let defaultCamera: CameraSample;
  if (LIVE_HEAVY_CAMERAS[sceneId]) {
    const cam = LIVE_HEAVY_CAMERAS[sceneId]!;
    defaultCamera = {
      position: [...cam.position],
      target: [...cam.target],
      fovDegrees: cam.fovDegrees,
      near: cam.near,
      far: cam.far,
    };
    onLog(`scene ${sceneId}: using curated interactive viewpoint`);
  } else if (authored) {
    defaultCamera = {
      position: [...authored.position],
      target: [...authored.target],
      fovDegrees: authored.fovDegrees,
      near: authored.near,
      far: authored.far,
    };
    onLog(`scene ${sceneId}: using authored replay camera frame ${authored.frame}`);
  } else {
    defaultCamera = {
      position: [center.x + radius * 0.42, center.y + radius * 0.24, center.z + radius * 0.82],
      target: [center.x, center.y, center.z],
      fovDegrees: 60,
      near: Math.max(0.01, radius / 10000),
      far: radius * 20,
    };
    onLog(`scene ${sceneId}: no authored camera, using bounding-box fit`);
  }

  const focusRadius = Math.min(radius * 0.65, Math.max(18, radius * 0.36));
  const sunDir: [number, number, number] = sceneId === 'sponza_intel_web'
    ? [0.16, 0.96, 0.22]
    : [0.35, 0.86, 0.36];
  const rigLights = await loadSceneLightRig(sceneId, onLog);
  // §1.7: auto-import lights declared in the cooked glTF itself
  // (KHR_lights_punctual / EXT_lights_ies / EXT_lights_area / Blender-USD
  // extras). Rig-declared lights win on id collisions so authored lab presets
  // always remain deterministic.
  const gltfJson = (gltf.parser as unknown as { json?: unknown } | undefined)?.json ?? null;
  const importedLights = parseGltfLights(gltfJson);
  const merged = new Map<string, LightSpec>();
  for (const light of importedLights) merged.set(light.id, light);
  for (const light of rigLights) merged.set(light.id, light);
  const sceneLights = [...merged.values()];
  if (importedLights.length > 0) {
    onLog(`glTF light import: ${importedLights.length} declared lights`);
  }

  let gltfMixer: AnimationMixer | undefined;
  if (Array.isArray(gltf.animations) && gltf.animations.length > 0) {
    gltfMixer = new AnimationMixer(gltf.scene);
    for (const clip of gltf.animations) {
      gltfMixer.clipAction(clip).play();
    }
    onLog(`glTF animations: playing ${gltf.animations.length} clip(s)`);
  }

  return {
    sceneEntry: entry,
    defaultCamera,
    depthScale: Math.max(1, defaultCamera.far),
    shadowSetup: {
      center: [center.x, center.y, center.z],
      radius,
      lightDirection: sunDir,
      focusCenter: [...defaultCamera.target],
      focusRadius,
    },
    loadedReplay,
    animatedItems: [],
    sceneLights,
    localFogVolumes: [],
    // Large architectural / indoor scenes & cm-scale open assets use calibrated
    // atmospheric extinction instead of thick 0.035 / m laboratory fog so shadows,
    // fur albedo, and distant facades are never washed out.
    ...(sceneId === 'bistro_web'
      ? { globalFogOverrides: { density: 0.008 } }
      : sceneId === 'bistro_exterior'
        ? { globalFogOverrides: { density: 0.010 } }
        : sceneId === 'sponza_intel_web'
          ? { globalFogOverrides: { density: 0.010 } }
          : sceneId === 'san_miguel_web'
            ? { globalFogOverrides: { density: 0.008 } }
            : sceneId === 'khronos_fox'
              ? { globalFogOverrides: { density: 0.00025 } }
              : sceneId === 'blender_classroom'
                ? { globalFogOverrides: { density: 0.006 } }
                : sceneId.startsWith('khronos_')
                  ? { globalFogOverrides: { density: 0.004 } }
                  : {}),
    decals: [],
    gltfMixer,
    logMessage: `scene ${sceneId}: ${meshes} meshes (${transparentCount} transparent, ${implicitCutouts} alpha cutouts) from ${resolvedCookedUri}, radius ${radius.toFixed(1)} m`,
  };
}
