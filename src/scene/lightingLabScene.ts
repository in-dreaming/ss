import {
  BoxGeometry,
  CylinderGeometry,
  Mesh,
  PlaneGeometry,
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
    emissiveProxyCoupled: false,
    ...overrides,
  };
}

/**
 * M1 §1.8 full `t05_lighting_lab`: a zero-asset procedural verification scene
 * for the whole multi-light / advanced-shadow / extended-emitter chapter.
 *
 * Four verification zones, all reachable from the fixed replay camera orbit:
 *   1. BRDF & area-light specular gradient bench  (roughness 0.05..1.0 x
 *      metallic 0/1 sphere matrix + mirror floor + roughness ladder)
 *   2. Extended-light gallery                    (7 light-tight bays with
 *      dividers, one per §1.6/§1.7 emitter type)
 *   3. Emissive-mesh vs analytic-proxy A/B chamber (two equal-flux thin tubes;
 *      the right one carries FLAG_EMISSIVE_PROXY_COUPLED)
 *   4. Shadow / penumbra / cascade inspection     (0->3 m stepped casters,
 *      0.01/0.05/0.20 m pillars, a sloped receiver, staggered blockers and a
 *      30 m long corridor for CSM transitions and Froxel beams)
 *
 * Everything is built through `PipelineMaterialAdapter`, so deferred and
 * forward pipelines render identical geometry with identical descriptors.
 */
export function createLightingLabScene(
  adapter: PipelineMaterialAdapter<PbrSurfaceDesc>,
): ProceduralRoomBuild {
  const scene = new Scene();
  const items: MeshRenderItem[] = [];
  const animated: MeshRenderItem[] = [];
  const transparent: MeshRenderItem[] = [];

  const addOpaque = (
    id: string,
    geometry: BufferGeometry,
    position: readonly [number, number, number],
    overrides: Partial<PbrSurfaceDesc>,
    rotation?: readonly [number, number, number],
  ): MeshRenderItem => {
    const desc = surfaceDesc(overrides);
    const adapted = adapter.adaptSurface(desc);
    const mesh = new Mesh(geometry, adapted.main as Material);
    mesh.position.set(position[0], position[1], position[2]);
    if (rotation) mesh.rotation.set(rotation[0], rotation[1], rotation[2]);
    mesh.layers.set(0);
    if (desc.noShadowCast) mesh.userData['noShadowCast'] = true;
    scene.add(mesh);
    const item: MeshRenderItem = { id, mesh, desc, adapted };
    items.push(item);
    return item;
  };

  const box = (w: number, h: number, d: number): BoxGeometry => new BoxGeometry(w, h, d);

  // --- Ground / corridor shell -------------------------------------------
  // The floor never casts (it is the lowest receiver), the corridor walls are
  // excluded from shadow casting so the sun still reaches the floor.
  addOpaque('lab_floor', box(14, 0.12, 44), [0, -0.06, -10], {
    baseColor: [0.74, 0.75, 0.76], roughness: 0.72, noShadowCast: true,
  });
  addOpaque('lab_wall_left', box(0.16, 3.4, 44), [-6.9, 1.7, -10], {
    baseColor: [0.62, 0.65, 0.70], roughness: 0.85, noShadowCast: true,
  });
  addOpaque('lab_wall_right', box(0.16, 3.4, 44), [6.9, 1.7, -10], {
    baseColor: [0.66, 0.64, 0.62], roughness: 0.85, noShadowCast: true,
  });
  addOpaque('lab_wall_far', box(14, 3.4, 0.16), [0, 1.7, -31.8], {
    baseColor: [0.60, 0.61, 0.64], roughness: 0.9, noShadowCast: true,
  });

  // --- Zone 1: BRDF / area-light specular gradient bench -----------------
  addOpaque('lab_mirror_floor', box(5.2, 0.04, 8), [3.4, 0.02, -3.5], {
    baseColor: [0.92, 0.93, 0.95], roughness: 0.06, metallic: 1, noShadowCast: true,
  });
  // roughness 0.05 -> 1.0 ladder, both dielectric and conductor rows.
  const roughnessRow = [0.05, 0.16, 0.32, 0.55, 0.78, 1.0];
  for (let m = 0; m < 2; m += 1) {
    for (let r = 0; r < roughnessRow.length; r += 1) {
      const x = 1.05 + r * 0.92;
      const z = -5.9 - m * 1.25;
      addOpaque(
        `lab_brdf_sphere_${m}_${r}`,
        new SphereGeometry(0.32, 24, 18),
        [x, 0.34, z],
        {
          baseColor: [0.88, 0.89, 0.92],
          roughness: roughnessRow[r]!,
          metallic: m,
        },
      );
      // A matching flat swatch directly behind the sphere exposes the same
      // roughness at grazing angles for the rect/disk/tube highlight test.
      // Elevated +0.008 m above the underlying floor (`lab_mirror_floor` top
      // 0.040 m for row 0, `lab_tube_reflection_strip` top 0.060 m for row 1)
      // to eliminate coplanar Z-fighting stripes.
      const swatchY = m === 0 ? 0.048 : 0.068;
      addOpaque(
        `lab_brdf_swatch_${m}_${r}`,
        box(0.78, 0.016, 0.64),
        [x, swatchY, z - 0.62],
        {
          baseColor: [0.82, 0.84, 0.88],
          roughness: roughnessRow[r]!,
          metallic: m,
          noShadowCast: true,
        },
      );
    }
  }
  // A long polished floor strip for the tube-light reflection test: the
  // closed-form line integral must NOT produce the Karis MRP flip crease.
  addOpaque('lab_tube_reflection_strip', box(4.6, 0.03, 3.0), [3.4, 0.045, -7.9], {
    baseColor: [0.90, 0.91, 0.93], roughness: 0.12, metallic: 1, noShadowCast: true,
  });

  // --- Zone 2: extended-light gallery (7 light-tight bays) ---------------
  // Dividers run along -Z so each alcove opens toward +X; a rear panel keeps
  // neighbouring emitters from bleeding into each other's receiver.
  for (let i = 0; i <= 7; i += 1) {
    addOpaque(`lab_gallery_divider_${i}`, box(0.1, 2.7, 5.8), [-6.35 + i * 0.93, 1.35, -13.4], {
      baseColor: [0.52, 0.54, 0.58], roughness: 0.92,
    });
  }
  addOpaque('lab_gallery_back', box(6.6, 2.7, 0.12), [-3.05, 1.35, -16.35], {
    baseColor: [0.58, 0.59, 0.62], roughness: 0.9,
  });
  for (let i = 0; i < 7; i += 1) {
    const x = -5.9 + i * 0.93;
    addOpaque(`lab_gallery_pedestal_${i}`, box(0.62, 0.5, 0.62), [x, 0.25, -12.1], {
      baseColor: [0.76, 0.77, 0.79], roughness: 0.55,
    });
    addOpaque(`lab_gallery_receiver_${i}`, box(0.8, 0.02, 3.6), [x, 0.012, -13.7], {
      baseColor: [0.84, 0.84, 0.85], roughness: 0.35 + i * 0.09,
      metallic: i % 3 === 2 ? 1 : 0, noShadowCast: true,
    });
  }

  // --- Zone 3: Emissive mesh vs analytic proxy A/B chamber ---------------
  // Two equal-flux thin tubes: the LEFT one injects G2 emission into
  // P06_Source (fireflies / out-of-view blackout), the RIGHT one carries
  // FLAG_EMISSIVE_PROXY_COUPLED and is lit analytically by a tube proxy light.
  addOpaque('lab_proxy_chamber_back', box(6.0, 2.9, 0.12), [-0.5, 1.45, -23.6], {
    baseColor: [0.62, 0.63, 0.66], roughness: 0.88,
  });
  addOpaque('lab_proxy_chamber_divider', box(0.12, 2.9, 4.4), [-0.5, 1.45, -21.4], {
    baseColor: [0.45, 0.46, 0.49], roughness: 0.9,
  });
  for (const [side, x, coupled] of [
    ['raw', -2.3, false],
    ['proxy', 1.3, true],
  ] as const) {
    addOpaque(
      `lab_proxy_tube_${side}`,
      new CylinderGeometry(0.045, 0.045, 2.6, 12),
      [x, 2.35, -21.4],
      {
        baseColor: [0.05, 0.05, 0.05],
        roughness: 0.9,
        emissive: [7.5, 6.8, 5.6],
        emissiveProxyCoupled: coupled,
      },
      [Math.PI / 2, 0, 0],
    );
    addOpaque(`lab_proxy_bounce_wall_${side}`, box(2.4, 2.4, 0.1), [x, 1.2, -23.45], {
      baseColor: [0.86, 0.82, 0.76], roughness: 0.85,
    });
    addOpaque(`lab_proxy_floor_${side}`, box(2.5, 0.02, 3.6), [x, 0.012, -21.4], {
      baseColor: [0.82, 0.82, 0.83], roughness: 0.6, noShadowCast: true,
    });
  }

  // --- Zone 4: shadows, penumbra, sloped receiver, CSM corridor ----------
  // 0 m -> 3 m stepped occluder staircase.
  const heights = [0.2, 0.9, 1.7, 2.4, 3.0];
  for (let i = 0; i < heights.length; i += 1) {
    const h = heights[i]!;
    addOpaque(`lab_stepped_occluder_${i}`, box(1.3, h, 1.3), [-3.9 + i * 0.55, h / 2, -2.2 - i * 2.6], {
      baseColor: [0.78, 0.78, 0.8], roughness: 0.75,
    });
  }
  // 0.01 / 0.05 / 0.20 m pillars for screen-space contact shadows.
  const pillarWidths = [0.01, 0.05, 0.2];
  for (let i = 0; i < pillarWidths.length; i += 1) {
    const w = pillarWidths[i]!;
    addOpaque(`lab_thin_pillar_${i}`, box(w, 1.5, w), [0.2 + i * 0.85, 0.75, -5.2], {
      baseColor: [0.3, 0.32, 0.35], roughness: 0.6,
    });
  }
  // Sloped receiver: PCSS contact-hardening bias must not self-shadow it.
  addOpaque('lab_sloped_receiver', new PlaneGeometry(3.4, 4.2), [3.6, 0.75, -10.6], {
    baseColor: [0.88, 0.87, 0.85], roughness: 0.8, noShadowCast: true,
  }, [-Math.PI / 2 + 0.28, 0, 0]);
  // A suspended blocker produces a large receiver-blocker depth gap, which is
  // exactly where PCSS contact hardening differs from fixed-radius PCF.
  addOpaque('lab_suspended_blocker', box(2.4, 0.18, 2.4), [0.4, 2.35, -8.5], {
    baseColor: [0.7, 0.72, 0.74], roughness: 0.8,
  });
  // Double-layer staggered occluders (two independent penumbra depths).
  addOpaque('lab_staggered_low', box(1.8, 0.9, 0.22), [-1.6, 0.45, -11.6], {
    baseColor: [0.72, 0.73, 0.75], roughness: 0.8,
  });
  addOpaque('lab_staggered_high', box(1.8, 0.9, 0.22), [-0.9, 1.65, -12.4], {
    baseColor: [0.72, 0.73, 0.75], roughness: 0.8,
  });
  // Long corridor depth markers for CSM cascade transitions + Froxel beams.
  for (let i = 0; i < 8; i += 1) {
    addOpaque(`lab_corridor_marker_${i}`, box(0.35, 1.1, 0.35), [-5.4, 0.55, -13 - i * 2.4], {
      baseColor: [0.55, 0.58, 0.62], roughness: 0.8,
    });
    addOpaque(`lab_corridor_marker_r_${i}`, box(0.35, 1.1, 0.35), [5.4, 0.55, -13 - i * 2.4], {
      baseColor: [0.55, 0.58, 0.62], roughness: 0.8,
    });
  }

  // --- Zone 5 (§1.9): dynamic textured / video screen booth --------------
  // A left-red / right-blue split panel above the mirror floor. The panels are
  // authored as FLAG_EMISSIVE_PROXY_COUPLED fixtures: their camera-visible G2
  // emission is masked out of P06_Source (zero double billing), while the
  // analytic rect light `lab_dynamic_screen` (rig:t05_dynamic_screen, cookieId
  // 4 -> P04d screen tile 0) carries ALL of their direct diffuse / specular
  // and froxel energy. Consequently the floor reflection survives even when
  // these meshes are 100% outside the camera frustum and SSR/SSILVB are blind.
  addOpaque('lab_screen_bezel', box(2.8, 1.55, 0.08), [3.4, 1.4, -2.06], {
    baseColor: [0.06, 0.07, 0.09], roughness: 0.55, noShadowCast: true,
  });
  addOpaque('lab_screen_left', box(1.25, 1.3, 0.05), [2.76, 1.4, -1.99], {
    baseColor: [0.02, 0.02, 0.02], roughness: 0.35,
    emissive: [0.42, 0.015, 0.015], emissiveProxyCoupled: true, noShadowCast: true,
  });
  addOpaque('lab_screen_right', box(1.25, 1.3, 0.05), [4.04, 1.4, -1.99], {
    baseColor: [0.02, 0.02, 0.02], roughness: 0.35,
    emissive: [0.015, 0.03, 0.42], emissiveProxyCoupled: true, noShadowCast: true,
  });

  void animated;
  void transparent;
  return { scene, items, animated, transparent };
}
