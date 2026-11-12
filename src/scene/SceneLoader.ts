import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { KTX2Loader } from 'three/addons/loaders/KTX2Loader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { Box3, Vector3, type Material, type Mesh } from 'three/webgpu';
import type { SceneIndex } from '../contracts/index.js';
import type { CameraSample } from '../core/InputSource.js';
import type {
  MeshRenderItem,
  PbrSurfaceDesc,
  ThreePlatformContext,
} from '../platform/three/createPlatform.js';
import type { PipelineMaterialAdapter } from '../render/graph/types.js';
import { extractGltfSurfaceDesc, type RawGltfMaterialLike } from './materialHeuristics.js';
import { createProceduralRoom } from './proceduralRoom.js';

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
  readonly logMessage: string;
}

async function fetchJson<T>(url: string): Promise<T> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url} -> HTTP ${response.status}`);
  return response.json() as Promise<T>;
}

function populateQueues(platform: ThreePlatformContext, items: readonly MeshRenderItem[]): void {
  platform.queues.all = [...items];
  platform.queues.opaque = items.filter((item) => !item.desc.transparent);
  platform.queues.transparent = items.filter((item) => item.desc.transparent);
}

/**
 * Pipeline-agnostic scene loader and material binder.
 *
 * Scenes only produce `MeshRenderItem`s carrying neutral `PbrSurfaceDesc`
 * metadata. Switching pipelines calls `rebindSceneMaterials()` to swap every
 * mesh's material set in-place without re-fetching or re-decoding glTF/KTX2!
 */
export function clearLoadedScene(platform: ThreePlatformContext): void {
  for (const item of platform.queues.all) {
    item.adapted.dispose();
  }
  platform.queues.all = [];
  platform.queues.opaque = [];
  platform.queues.transparent = [];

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
    item.mesh.layers.set(item.desc.transparent ? 1 : 0);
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
    : `${entry.manifestPath.replace(/\/manifest\.json$/, '')}/${sceneId}.replay.json`;
  let loadedReplay: unknown = null;
  try {
    loadedReplay = await fetchJson<unknown>(`/${replayPath}`);
  } catch {
    /* T15 / provisional replays are optional */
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
      logMessage: `scene ${sceneId}: procedural T01 colour-bounce room (opaque + transparent panel)`,
    };
  }

  const manifest = await fetchJson<{ cooked: { uri: string }; replay: { uri: string | null } }>(
    `/${entry.manifestPath}`,
  );
  if (manifest.replay?.uri && manifest.replay.uri !== replayPath) {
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
  const gltf = await loader.loadAsync(`/${manifest.cooked.uri}`);

  const items: MeshRenderItem[] = [];
  let meshes = 0;
  let transparentCount = 0;
  let implicitCutouts = 0;

  gltf.scene.traverse((object) => {
    const maybeMesh = object as Mesh & { isMesh?: boolean };
    if (!maybeMesh.isMesh) return;
    const rawMat = Array.isArray(maybeMesh.material) ? maybeMesh.material[0] : maybeMesh.material;
    const desc = extractGltfSurfaceDesc(
      rawMat as unknown as RawGltfMaterialLike,
      Boolean(maybeMesh.userData?.['noShadowCast']),
    );
    if (desc.implicitAlphaMask) implicitCutouts += 1;
    if (desc.transparent) transparentCount += 1;

    const adapted = adapter.adaptSurface(desc);
    maybeMesh.material = adapted.main as Material;
    maybeMesh.layers.set(desc.transparent ? 1 : 0);
    // Dispose the temporary GLTFLoader MeshStandardMaterial wrapper (textures stay alive on adapted).
    if (Array.isArray(rawMat)) {
      for (const m of rawMat) m.dispose?.();
    } else {
      (rawMat as Material | undefined)?.dispose?.();
    }

    items.push({
      id: maybeMesh.name || `mesh_${meshes}`,
      mesh: maybeMesh,
      desc,
      adapted,
    });
    meshes += 1;
  });

  ktx2.dispose();
  platform.scene.add(gltf.scene);
  populateQueues(platform, items);

  const bounds = new Box3().setFromObject(gltf.scene);
  const center = bounds.getCenter(new Vector3());
  const size = bounds.getSize(new Vector3());
  const radius = Math.max(size.x, size.y, size.z, 0.01);

  const authored = (loadedReplay as {
    camera?: Array<{
      frame: number;
      position: [number, number, number];
      target: [number, number, number];
      fovDegrees: number;
      near: number;
      far: number;
    }>;
  } | null)?.camera?.[0];

  let defaultCamera: CameraSample;
  if (authored) {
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
    logMessage: `scene ${sceneId}: ${meshes} meshes (${transparentCount} transparent, ${implicitCutouts} alpha cutouts) from ${manifest.cooked.uri}, radius ${radius.toFixed(1)} m`,
  };
}
