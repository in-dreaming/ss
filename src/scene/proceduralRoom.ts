import {
  BoxGeometry,
  Mesh,
  Scene,
  SphereGeometry,
  type BufferGeometry,
  type Material,
} from 'three/webgpu';
import type { MeshRenderItem, PbrSurfaceDesc } from '../platform/three/createPlatform.js';
import type { PipelineMaterialAdapter } from '../render/graph/types.js';

export interface ProceduralRoomBuild {
  readonly scene: Scene;
  readonly items: MeshRenderItem[];
  readonly animated: MeshRenderItem[];
  readonly transparent: MeshRenderItem[];
}

function surfaceDesc(overrides: Partial<PbrSurfaceDesc>): PbrSurfaceDesc {
  return {
    transparent: false,
    implicitGlass: false,
    opacity: 1,
    baseColor: [0.8, 0.8, 0.8],
    roughness: 0.8,
    metallic: 0,
    emissive: [0, 0, 0],
    alphaTest: 0,
    implicitAlphaMask: false,
    noShadowCast: false,
    map: null,
    normalMap: null,
    metallicRoughnessMap: null,
    emissiveMap: null,
    flags: 0,
    ...overrides,
  };
}

/**
 * Procedural T01 colour-bounce Cornell Box room (doc 14.1).
 * Pipeline-agnostic: adapts every surface through `adapter`, so the exact same
 * procedural scene works under Deferred 4-MRT, Forward+, or any future pipeline.
 */
export function createProceduralRoom(
  adapter: PipelineMaterialAdapter<PbrSurfaceDesc>,
): ProceduralRoomBuild {
  const room = new Scene();
  const items: MeshRenderItem[] = [];
  const animated: MeshRenderItem[] = [];
  const transparent: MeshRenderItem[] = [];

  const addOpaque = (
    id: string,
    geometry: BufferGeometry,
    position: readonly [number, number, number],
    overrides: Partial<PbrSurfaceDesc>,
  ): MeshRenderItem => {
    const desc = surfaceDesc(overrides);
    const adapted = adapter.adaptSurface(desc);
    const mesh = new Mesh(geometry, adapted.main as Material);
    mesh.position.set(position[0], position[1], position[2]);
    mesh.layers.set(0);
    if (desc.noShadowCast) mesh.userData['noShadowCast'] = true;
    room.add(mesh);
    const item: MeshRenderItem = { id, mesh, desc, adapted };
    items.push(item);
    return item;
  };

  const box = (w: number, h: number, d: number): BoxGeometry => new BoxGeometry(w, h, d);

  // Outer Cornell Box shell: ceiling roof has noShadowCast=true so directional
  // light [0.4, 0.8, 0.3] illuminates the interior while walls/sphere/divider cast shadows.
  addOpaque('wall_back', box(4, 3, 0.08), [0, 1.5, -2], { baseColor: [0.85, 0.85, 0.85] });
  addOpaque('floor', box(4, 0.08, 4), [0, 0, 0], { baseColor: [0.8, 0.8, 0.8] });
  addOpaque('wall_left_red', box(0.08, 3, 4), [-2, 1.5, 0], { baseColor: [0.85, 0.12, 0.12] });
  addOpaque('wall_right_green', box(0.08, 3, 4), [2, 1.5, 0], { baseColor: [0.1, 0.75, 0.2] });
  addOpaque('ceiling', box(4, 0.08, 4), [0, 3, 0], {
    baseColor: [0.72, 0.72, 0.72],
    noShadowCast: true,
    noContactShadow: true,
  });
  addOpaque('metal_sphere', new SphereGeometry(0.55, 32, 24), [-0.55, 0.62, -0.35], {
    baseColor: [0.9, 0.9, 0.92],
    roughness: 0.12,
    metallic: 1,
  });
  addOpaque('divider', box(0.08, 1.6, 1.4), [0.9, 0.8, -0.7], { baseColor: [0.8, 0.8, 0.78] });

  // Single-layer transparent glass pane on layer 1.
  const panelDesc = surfaceDesc({
    transparent: true,
    baseColor: [0.5, 0.7, 0.9],
    opacity: 0.45,
    side: 0,
    noShadowCast: true,
  });
  const panelAdapted = adapter.adaptSurface(panelDesc);
  const panelMesh = new Mesh(box(1.05, 1.15, 0.002), panelAdapted.main as Material);
  panelMesh.position.set(-1.35, 1.15, 0.45);
  panelMesh.layers.set(1);
  room.add(panelMesh);
  const panelItem: MeshRenderItem = {
    id: 'transparent_panel',
    mesh: panelMesh,
    desc: panelDesc,
    adapted: panelAdapted,
  };
  items.push(panelItem);
  transparent.push(panelItem);

  const emissiveItem = addOpaque('emissive_panel_moving', box(1.2, 0.7, 0.04), [0, 1.9, -1.85], {
    baseColor: [1, 1, 1],
    emissive: [3.2, 3.0, 2.7],
    flags: 2,
    noShadowCast: true,
    noContactShadow: true,
  });
  animated.push(emissiveItem);

  return { scene: room, items, animated, transparent };
}
