/**
 * Procedural T09 AVBOIT & GPU Particles Laboratory (`t09_avboit_lab`).
 *
 * Four dedicated visual/numerical acceptance zones (zero external assets):
 *  - Zone 1 (left, x ≈ -2.1): 3+ near-opaque overlapping cards (α = 0.85,
 *    red / green / blue) in front of a bright emissive white backdrop to verify
 *    order independence, zero background bleed and camera push shift invariance.
 *  - Zone 2 (mid-left, x ≈ -0.6): single-layer 42° slanted thin glass pane
 *    (α = 0.50) to verify zero self-occlusion stripes under `-2.0` physical
 *    slice offset (vs `0.0` signed A/B control).
 *  - Zone 3 (mid-right, x ≈ +0.95): red tinted filter glass
 *    (`transmissionTint = [0.96, 0.06, 0.06]`, α = 0.85) in front of the white
 *    GPU smoke particle column (`t09_showcase` sub-emitter A) to verify
 *    10|10|10 coloured extinction dyeing background smoke red.
 *  - Zone 4 (right, x ≈ +2.35): dense zero-transmittance smoke wall + hidden
 *    rear cyan card + foreground additive golden sparks + upper falling snow
 *    to verify lock-free overflowMinDepth, zeroTransmittanceDepth Early-Out
 *    `drawIndirect` tiles and §9.1 additive fog invariance.
 */
import {
  BoxGeometry,
  DoubleSide,
  Mesh,
  PlaneGeometry,
  Scene,
  type BufferGeometry,
  type Material,
} from 'three/webgpu';
import type { MeshRenderItem, PbrSurfaceDesc } from '../platform/three/createPlatform.js';
import type { PipelineMaterialAdapter } from '../render/graph/types.js';

export interface AvboitLabBuild {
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
    roughness: 0.78,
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

export function createAvboitLabScene(
  adapter: PipelineMaterialAdapter<PbrSurfaceDesc>,
): AvboitLabBuild {
  const scene = new Scene();
  const items: MeshRenderItem[] = [];
  const animated: MeshRenderItem[] = [];
  const transparent: MeshRenderItem[] = [];

  const addMesh = (
    id: string,
    geometry: BufferGeometry,
    position: readonly [number, number, number],
    overrides: Partial<PbrSurfaceDesc>,
    rotationY = 0,
    renderOrder = 0,
  ): MeshRenderItem => {
    const desc = surfaceDesc(overrides);
    const adapted = adapter.adaptSurface(desc);
    const mesh = new Mesh(geometry, adapted.main as Material);
    mesh.name = id;
    mesh.position.set(position[0], position[1], position[2]);
    mesh.rotation.y = rotationY;
    mesh.renderOrder = renderOrder;
    mesh.layers.set(desc.transparent ? 1 : 0);
    if (desc.noShadowCast) mesh.userData['noShadowCast'] = true;
    mesh.userData['t09Role'] = id;
    scene.add(mesh);
    const item: MeshRenderItem = { id, mesh, desc, adapted };
    items.push(item);
    if (desc.transparent) transparent.push(item);
    return item;
  };

  const box = (w: number, h: number, d: number): BoxGeometry => new BoxGeometry(w, h, d);
  // Single-sided plane geometry (rendered with DoubleSide) for thin transparent
  // cards/panes so every card rasterises strictly ONCE (no front+back double
  // splatting or 4-side grazing-angle extinction spikes).
  const plane = (w: number, h: number): PlaneGeometry => new PlaneGeometry(w, h);

  // ---- Outer dark neutral studio enclosure -------------------------------
  addMesh('t09_floor', box(8.8, 0.1, 5.2), [0.2, -0.05, -0.2], {
    baseColor: [0.22, 0.23, 0.25],
    roughness: 0.85,
  });
  addMesh('t09_back_wall', box(8.8, 3.4, 0.1), [0.2, 1.65, -2.3], {
    baseColor: [0.16, 0.17, 0.19],
    roughness: 0.9,
  });
  addMesh('t09_left_wall', box(0.1, 3.4, 5.2), [-4.2, 1.65, -0.2], {
    baseColor: [0.24, 0.22, 0.22],
  });
  addMesh('t09_right_wall', box(0.1, 3.4, 5.2), [4.6, 1.65, -0.2], {
    baseColor: [0.22, 0.24, 0.26],
  });
  addMesh('t09_ceiling', box(8.8, 0.1, 5.2), [0.2, 3.35, -0.2], {
    baseColor: [0.28, 0.28, 0.3],
    noShadowCast: true,
    noContactShadow: true,
  });

  // ---- Zone 1 (left): 3 near-opaque overlapping cards + bright backdrop --
  addMesh('t09_z1_bright_backdrop', box(1.35, 1.65, 0.04), [-2.1, 1.25, -1.95], {
    baseColor: [1, 1, 1],
    emissive: [4.2, 4.2, 4.2],
    noShadowCast: true,
    noContactShadow: true,
  });
  // Intentionally added front-to-back to challenge order independence
  addMesh(
    't09_card_front_red',
    plane(1.12, 1.42),
    [-2.1, 1.25, 0.45],
    {
      transparent: true,
      baseColor: [0.95, 0.14, 0.14],
      opacity: 0.85,
      side: DoubleSide,
      noShadowCast: true,
    },
    0,
    10,
  );
  addMesh(
    't09_card_mid_green',
    plane(1.12, 1.42),
    [-2.1, 1.25, 0.05],
    {
      transparent: true,
      baseColor: [0.14, 0.9, 0.22],
      opacity: 0.85,
      side: DoubleSide,
      noShadowCast: true,
    },
    0,
    20,
  );
  addMesh(
    't09_card_back_blue',
    plane(1.12, 1.42),
    [-2.1, 1.25, -0.35],
    {
      transparent: true,
      baseColor: [0.16, 0.36, 0.95],
      opacity: 0.85,
      side: DoubleSide,
      noShadowCast: true,
    },
    0,
    30,
  );

  // ---- Zone 2 (mid-left): 42° slanted single-layer thin glass pane -------
  addMesh(
    't09_slanted_glass',
    plane(1.22, 1.45),
    [-0.6, 1.25, 0.0],
    {
      transparent: true,
      baseColor: [0.58, 0.8, 0.96],
      opacity: 0.52,
      side: DoubleSide,
      noShadowCast: true,
    },
    0.733, // 42° slant across view depth
    40,
  );

  // ---- Zone 3 (mid-right): Red tinted glass in front of white smoke ------
  addMesh(
    't09_tinted_red_glass',
    plane(1.15, 1.55),
    [0.95, 1.25, 0.2],
    {
      transparent: true,
      baseColor: [0.32, 0.02, 0.02],
      opacity: 0.97,
      transmissionTint: [0.97, 0.02, 0.02],
      side: DoubleSide,
      noShadowCast: true,
    },
    0,
    50,
  );
  // Subtle dark matte backing so dyed smoke reads clearly with high contrast
  addMesh('t09_z3_dark_bay', box(1.3, 1.9, 0.04), [0.95, 1.25, -2.0], {
    baseColor: [0.04, 0.04, 0.05],
    roughness: 0.95,
    noShadowCast: true,
  });

  // ---- Zone 4 (right): Dense saturating occluder + hidden rear card ------
  // Two dense α=0.95 layers combine with GPU smoke wall (sub-emitter B) to
  // reliably saturate 16x16 tiles (overflowMinDepth + zeroTransmittanceDepth +
  // Early-Out drawIndirect instanceCount > 0).
  addMesh(
    't09_dense_curtain_a',
    plane(1.15, 1.45),
    [2.35, 1.25, -0.15],
    {
      transparent: true,
      baseColor: [0.35, 0.37, 0.4],
      opacity: 0.95,
      side: DoubleSide,
      noShadowCast: true,
    },
    0,
    60,
  );
  addMesh(
    't09_dense_curtain_b',
    plane(1.15, 1.45),
    [2.35, 1.25, -0.45],
    {
      transparent: true,
      baseColor: [0.32, 0.34, 0.38],
      opacity: 0.95,
      side: DoubleSide,
      noShadowCast: true,
    },
    0,
    70,
  );
  addMesh(
    't09_hidden_rear_cyan',
    plane(0.95, 1.15),
    [2.35, 1.25, -1.25],
    {
      transparent: true,
      baseColor: [0.1, 0.95, 0.95],
      emissive: [2.5, 4.5, 4.5],
      opacity: 0.9,
      side: DoubleSide,
      noShadowCast: true,
    },
    0,
    80,
  );

  // Thin opaque shadow-casting pillar casting a diagonal shadow across cards
  addMesh('t09_shadow_beam', box(0.18, 0.18, 3.6), [-0.8, 2.55, 0.1], {
    baseColor: [0.45, 0.45, 0.48],
    roughness: 0.7,
  });

  return { scene, items, animated, transparent };
}
