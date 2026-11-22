/**
 * Procedural T10–T12 Volumetric Fog, God Rays & FSSS-B Laboratory (`t12_volumetric_lab`).
 *
 * Zero external assets; four dedicated visual/numerical acceptance zones:
 *  - Zone 1 (left, x ≈ -3.6): Slatted window grille + off-screen shadow-casting
 *    spotlight + directional sun carving alternating bright/dark Tyndall light
 *    shafts through the 3D Froxel volume (§4.1).
 *  - Zone 2 (center, x ≈ 0.0): Overlapping local fog box, fog sphere and 3D
 *    noise density cloud in front of T10 stepped white calibration cards at
 *    z = -2.2 / -5.5 / -9.0 / -12.5 (§4.2, §4.4 RGB transmittance & tau_s).
 *  - Zone 3 (mid-right, x ≈ +2.4): High-HDR opaque neon bars behind a near-black
 *    foreground pillar to test FSSS-A vs Elek 2013 FSSS-B foreground protection
 *    and pure-absorption (`sigma_s = 0`) zero-blur invariance (§4.4, §4.5).
 *  - Zone 4 (far-right, x ≈ +3.8): Luminous semi-transparent neon ribbon (paired
 *    with optional additive GPU sparks) to test `fsss.transparentSources` fog
 *    halos (`P14e_FsssTransparent`, §4.5).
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
import type { LocalFogVolumeSpec } from '../render/fog/froxelMath.js';
import type { PipelineMaterialAdapter } from '../render/graph/types.js';

export interface VolumetricLabBuild {
  readonly scene: Scene;
  readonly items: MeshRenderItem[];
  readonly animated: MeshRenderItem[];
  readonly localFogVolumes: LocalFogVolumeSpec[];
}

function surfaceDesc(overrides: Partial<PbrSurfaceDesc>): PbrSurfaceDesc {
  return {
    transparent: false,
    implicitGlass: false,
    opacity: 1,
    baseColor: [0.6, 0.6, 0.62],
    roughness: 0.85,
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

export const T12_DEFAULT_LOCAL_FOG_VOLUMES: readonly LocalFogVolumeSpec[] = [
  {
    id: 't12_warm_fog_box',
    kind: 'box',
    center: [-0.55, 1.35, -3.4],
    halfExtents: [1.45, 1.05, 1.75],
    falloff: 0.25,
    sigmaA: [0.014, 0.042, 0.095],
    sigmaS: [0.075, 0.058, 0.036],
    emission: [0.015, 0.008, 0.002],
    phaseG: 0.58,
  },
  {
    id: 't12_cyan_fog_sphere',
    kind: 'sphere',
    center: [0.35, 1.45, -4.1],
    halfExtents: [1.35, 1.1, 1.35],
    falloff: 0.35,
    sigmaA: [0.085, 0.022, 0.014],
    sigmaS: [0.04, 0.078, 0.098],
    emission: [0.005, 0.018, 0.026],
    phaseG: 0.45,
  },
  {
    id: 't12_noise_cloud',
    kind: 'noise_box',
    center: [-1.8, 1.95, -4.8],
    halfExtents: [3.2, 1.35, 2.6],
    falloff: 0.3,
    sigmaA: [0.008, 0.009, 0.01],
    sigmaS: [0.065, 0.07, 0.078],
    phaseG: 0.62,
    noiseScale: 1.85,
    noiseContrast: 0.88,
    noiseOffset: [0.15, 0.08, 0.22],
  },
];

export function createVolumetricLabScene(
  adapter: PipelineMaterialAdapter<PbrSurfaceDesc>,
): VolumetricLabBuild {
  const scene = new Scene();
  const items: MeshRenderItem[] = [];
  const animated: MeshRenderItem[] = [];

  const addMesh = (
    id: string,
    geometry: BufferGeometry,
    position: readonly [number, number, number],
    overrides: Partial<PbrSurfaceDesc>,
    rotationY = 0,
  ): MeshRenderItem => {
    const desc = surfaceDesc(overrides);
    const adapted = adapter.adaptSurface(desc);
    const mesh = new Mesh(geometry, adapted.main as Material);
    mesh.name = id;
    mesh.position.set(position[0], position[1], position[2]);
    mesh.rotation.y = rotationY;
    mesh.layers.set(desc.transparent ? 1 : 0);
    if (desc.noShadowCast) mesh.userData['noShadowCast'] = true;
    scene.add(mesh);
    const item: MeshRenderItem = { id, mesh, desc, adapted };
    items.push(item);
    return item;
  };

  const box = (w: number, h: number, d: number): BoxGeometry => new BoxGeometry(w, h, d);
  const plane = (w: number, h: number): PlaneGeometry => new PlaneGeometry(w, h);

  // ---- Dark atmospheric gallery hall (12m W x 4.8m H x 18m D) ------------
  addMesh('t12_floor', box(12.4, 0.16, 19.0), [0, -0.08, -5.0], {
    baseColor: [0.12, 0.13, 0.15],
    roughness: 0.82,
  });
  addMesh('t12_back_wall', box(12.4, 4.9, 0.16), [0, 2.4, -14.2], {
    baseColor: [0.08, 0.09, 0.11],
    roughness: 0.92,
  });
  addMesh('t12_right_wall', box(0.16, 4.9, 19.0), [6.1, 2.4, -5.0], {
    baseColor: [0.1, 0.11, 0.13],
    roughness: 0.9,
  });
  // Partial ceiling with open skylight slit on the left for sun/spot God Rays
  addMesh('t12_ceiling_right', box(8.0, 0.16, 19.0), [2.1, 4.8, -5.0], {
    baseColor: [0.1, 0.1, 0.12],
    roughness: 0.92,
  });

  // ---- Zone 1 (left): Slatted window grille for crisp God Ray shafts -----
  // Lower wall & top lintel frame the window opening on the left side (x = -4.6)
  addMesh('t12_window_wall_bottom', box(0.24, 1.0, 10.0), [-4.6, 0.5, -4.5], {
    baseColor: [0.16, 0.16, 0.18],
    roughness: 0.88,
  });
  addMesh('t12_window_wall_top', box(0.24, 1.1, 10.0), [-4.6, 4.25, -4.5], {
    baseColor: [0.16, 0.16, 0.18],
    roughness: 0.88,
  });
  // Four thick vertical mullions carving alternating lit / shadowed shafts
  for (let i = 0; i < 4; i += 1) {
    const mz = -7.2 + i * 1.65;
    addMesh(`t12_window_mullion_${i}`, box(0.28, 2.9, 0.46), [-4.6, 2.35, mz], {
      baseColor: [0.18, 0.17, 0.19],
      roughness: 0.85,
    });
  }
  // Overhead slotted roof louvers casting dramatic sun shafts across Zone 1-2
  for (let i = 0; i < 3; i += 1) {
    addMesh(`t12_roof_louver_${i}`, box(0.55, 0.18, 8.5), [-3.8 + i * 1.1, 4.65, -4.2], {
      baseColor: [0.18, 0.18, 0.2],
      roughness: 0.85,
    });
  }

  // ---- Zone 2 (center): T10 stepped white Beer-Lambert calibration cards -
  const cardDepths = [-2.2, -5.5, -9.0, -12.5];
  const cardXs = [-1.15, -0.38, 0.38, 1.15];
  for (let i = 0; i < cardDepths.length; i += 1) {
    addMesh(`t12_calib_card_${i}`, box(0.62, 1.75, 0.08), [cardXs[i]!, 0.92, cardDepths[i]!], {
      baseColor: [0.92, 0.92, 0.92],
      roughness: 0.9,
    });
  }

  // ---- Zone 3 (mid-right): T11 Neon emitters + matte black foreground pillar
  addMesh('t12_neon_backdrop', box(3.2, 3.0, 0.08), [2.6, 1.5, -6.2], {
    baseColor: [0.02, 0.02, 0.025],
    roughness: 0.96,
    noShadowCast: true,
  });
  // Vivid amber & electric-cyan neon bars (stay within rgba8unorm G2 chroma range)
  addMesh('t12_neon_bar_amber', box(0.24, 2.1, 0.1), [2.02, 1.55, -5.8], {
    baseColor: [1, 0.55, 0.12],
    emissive: [1.0, 0.36, 0.04],
    roughness: 0.2,
    noShadowCast: true,
    noContactShadow: true,
  });
  addMesh('t12_neon_bar_cyan', box(0.24, 2.1, 0.1), [3.18, 1.55, -5.8], {
    baseColor: [0.15, 0.88, 1.0],
    emissive: [0.04, 0.78, 1.0],
    roughness: 0.2,
    noShadowCast: true,
    noContactShadow: true,
  });
  // Near-black matte foreground pillar right in front of the neon gap (T11 bleed check)
  addMesh('t12_foreground_black_pillar', box(0.36, 2.8, 0.36), [2.6, 1.4, -1.25], {
    baseColor: [0.018, 0.018, 0.022],
    roughness: 0.98,
    metallic: 0,
  });

  // ---- Zone 4 (far-right): Transparent emissive neon ribbon (§4.5) -------
  addMesh(
    't12_transparent_neon_ribbon',
    plane(0.52, 2.0),
    [4.25, 1.55, -2.4],
    {
      transparent: true,
      baseColor: [0.35, 0.95, 1.0],
      emissive: [1.2, 7.8, 12.5],
      opacity: 0.72,
      side: DoubleSide,
      noShadowCast: true,
      noContactShadow: true,
    },
    -0.25,
  );
  addMesh(
    't12_transparent_neon_magenta',
    plane(0.45, 1.65),
    [4.75, 1.45, -3.8],
    {
      transparent: true,
      baseColor: [1.0, 0.25, 0.85],
      emissive: [10.5, 1.6, 7.2],
      opacity: 0.68,
      side: DoubleSide,
      noShadowCast: true,
      noContactShadow: true,
    },
    -0.15,
  );

  return {
    scene,
    items,
    animated,
    localFogVolumes: T12_DEFAULT_LOCAL_FOG_VOLUMES.map((v) => ({ ...v })),
  };
}
