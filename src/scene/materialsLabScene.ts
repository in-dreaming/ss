import {
  BoxGeometry,
  ClampToEdgeWrapping,
  CylinderGeometry,
  DataTexture,
  DoubleSide,
  LinearFilter,
  LinearSRGBColorSpace,
  Mesh,
  PlaneGeometry,
  RepeatWrapping,
  RGBAFormat,
  SphereGeometry,
  UnsignedByteType,
  type BufferGeometry,
  type Material,
} from 'three/webgpu';
import type {
  MeshRenderItem,
  PbrSurfaceDesc,
  ThreePlatformContext,
} from '../platform/three/createPlatform.js';
import type { PipelineMaterialAdapter } from '../render/graph/types.js';
import type { DecalSpec } from '../render/materials/decals.js';
import { buildProceduralReliefHeightMap } from '../render/materials/pom.js';

export interface MaterialsLabSceneResult {
  readonly items: MeshRenderItem[];
  readonly animatedItems: MeshRenderItem[];
  readonly decals: DecalSpec[];
}

function makeSurface(overrides: Partial<PbrSurfaceDesc>): PbrSurfaceDesc {
  return {
    transparent: false,
    implicitGlass: false,
    opacity: 1,
    baseColor: [0.8, 0.8, 0.8],
    roughness: 0.75,
    metallic: 0.0,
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

function makeStripeTexture(width = 128, height = 128): DataTexture {
  const data = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const idx = (y * width + x) * 4;
      const col = Math.floor(x / 16) % 4;
      const row = Math.floor(y / 16) % 2;
      let r = 230;
      let g = 230;
      let b = 235;
      if (col === 0) {
        r = 225; g = 42; b = 38;
      } else if (col === 1) {
        r = 36; g = 98; b = 230;
      } else if (col === 2) {
        r = 240; g = 205; b = 45;
      } else if (row === 0) {
        r = 245; g = 245; b = 248;
      } else {
        r = 45; g = 48; b = 56;
      }
      data[idx] = r;
      data[idx + 1] = g;
      data[idx + 2] = b;
      data[idx + 3] = 255;
    }
  }
  const tex = new DataTexture(data, width, height, RGBAFormat, UnsignedByteType);
  tex.wrapS = RepeatWrapping;
  tex.wrapT = RepeatWrapping;
  tex.magFilter = LinearFilter;
  tex.minFilter = LinearFilter;
  tex.colorSpace = LinearSRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

function makeHairStrandTexture(width = 128, height = 128): DataTexture {
  const data = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y += 1) {
    const v = y / Math.max(1, height - 1);
    for (let x = 0; x < width; x += 1) {
      const u = x / Math.max(1, width - 1);
      const idx = (y * width + x) * 4;
      const strandWave = 0.5 + 0.5 * Math.sin(u * Math.PI * 28 + Math.sin(v * 6) * 0.6);
      const tipFade = Math.min(1, Math.max(0, (v - 0.04) * 3.5));
      const rootFade = Math.min(1, Math.max(0, (1.0 - v) * 6.0));
      const alpha = strandWave * tipFade * rootFade;
      const shade = 0.68 + 0.32 * Math.sin(u * Math.PI * 56);
      data[idx] = Math.round(92 * shade);
      data[idx + 1] = Math.round(54 * shade);
      data[idx + 2] = Math.round(30 * shade);
      data[idx + 3] = Math.round(Math.min(1, Math.max(0, alpha * 1.35)) * 255);
    }
  }
  const tex = new DataTexture(data, width, height, RGBAFormat, UnsignedByteType);
  tex.wrapS = ClampToEdgeWrapping;
  tex.wrapT = ClampToEdgeWrapping;
  tex.magFilter = LinearFilter;
  tex.minFilter = LinearFilter;
  tex.colorSpace = LinearSRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

function makeReliefTextures(size = 128): { heightMap: DataTexture; albedoMap: DataTexture } {
  const heightMap = buildProceduralReliefHeightMap(size);
  const hBytes = heightMap.image.data as Uint8Array;
  const aData = new Uint8Array(size * size * 4);
  for (let i = 0; i < size * size; i += 1) {
    const idx = i * 4;
    const h = (hBytes[idx] ?? 128) / 255;
    const brickMask = h > 0.35 ? 1 : 0;
    aData[idx] = brickMask ? Math.round((0.52 + 0.24 * h) * 255) : 72;
    aData[idx + 1] = brickMask ? Math.round((0.36 + 0.18 * h) * 255) : 68;
    aData[idx + 2] = brickMask ? Math.round((0.26 + 0.14 * h) * 255) : 64;
    aData[idx + 3] = 255;
  }
  const albedoMap = new DataTexture(aData, size, size, RGBAFormat, UnsignedByteType);
  albedoMap.wrapS = RepeatWrapping;
  albedoMap.wrapT = RepeatWrapping;
  albedoMap.magFilter = LinearFilter;
  albedoMap.minFilter = LinearFilter;
  albedoMap.colorSpace = LinearSRGBColorSpace;
  albedoMap.needsUpdate = true;
  return { heightMap, albedoMap };
}

function makeAoTestTexture(size = 64): DataTexture {
  const data = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y += 1) {
    for (let x = 0; x < size; x += 1) {
      const idx = (y * size + x) * 4;
      const u = x / (size - 1);
      const v = y / (size - 1);
      const dx = (u - 0.5) * 2;
      const dy = (v - 0.5) * 2;
      const r = Math.min(1, Math.hypot(dx, dy));
      const ao = Math.round((0.18 + 0.82 * r * r) * 255);
      data[idx] = ao;
      data[idx + 1] = ao;
      data[idx + 2] = ao;
      data[idx + 3] = 255;
    }
  }
  const tex = new DataTexture(data, size, size, RGBAFormat, UnsignedByteType);
  tex.wrapS = ClampToEdgeWrapping;
  tex.wrapT = ClampToEdgeWrapping;
  tex.magFilter = LinearFilter;
  tex.minFilter = LinearFilter;
  tex.needsUpdate = true;
  return tex;
}

/**
 * T13 — Chapter 6 GBuffer Precision & M4 Advanced Surface Materials Lab.
 *
 * Five deterministic, spatially isolated showcase zones:
 *  1. GBuffer 24 B/sample precision (HDR emissive > 1, high-speed motion > 0.02,
 *     smooth mirror sphere Oct normal, material AO cavity).
 *  2. Transmission / Volume glass (clear, thick emerald Beer-Lambert, frosted,
 *     plus foreground depth-rejection occluder against a high-contrast backdrop).
 *  3. Sloped water basin (Beer-Lambert RGB depth absorption, dual-layer waves,
 *     Fresnel reflection, soft shore fade).
 *  4. Screen-space Burley skin diffusion (head + backlit thin ear fin + touching
 *     non-skin boundary guard).
 *  5. M4 Extended PBR (Clearcoat, Sheen, Anisotropy, Iridescence), Hair Cards,
 *     OBB Depth Decal wall, and 12-layer POM relief wall.
 */
export function createMaterialsLabScene(
  platform: ThreePlatformContext,
  adapter: PipelineMaterialAdapter<PbrSurfaceDesc>,
): MaterialsLabSceneResult {
  const items: MeshRenderItem[] = [];
  const animatedItems: MeshRenderItem[] = [];

  const stripeTex = makeStripeTexture();
  const hairTex = makeHairStrandTexture();
  const relief = makeReliefTextures(128);
  const aoTex = makeAoTestTexture(64);

  const addMesh = (
    name: string,
    geometry: BufferGeometry,
    desc: PbrSurfaceDesc,
    pos: readonly [number, number, number],
    rot: readonly [number, number, number] = [0, 0, 0],
    options?: { animate?: boolean; motion?: readonly [number, number] },
  ): MeshRenderItem => {
    const adapted = adapter.adaptSurface(desc);
    const mesh = new Mesh(geometry, adapted.main as Material);
    mesh.name = name;
    mesh.position.set(pos[0], pos[1], pos[2]);
    mesh.rotation.set(rot[0], rot[1], rot[2]);
    const isRefractive = desc.isWater === true || (desc.transmission ?? 0) > 0.01;
    mesh.layers.set(isRefractive ? 2 : desc.transparent ? 1 : 0);
    if (options?.motion && adapted.motionUniform) {
      adapted.motionUniform.value.set(options.motion[0], options.motion[1]);
    }
    platform.scene.add(mesh);
    const item: MeshRenderItem = { id: name, mesh, desc, adapted };
    items.push(item);
    if (options?.animate) animatedItems.push(item);
    return item;
  };

  // --- Architectural studio shell -----------------------------------------
  const floorMat = makeSurface({ baseColor: [0.42, 0.43, 0.46], roughness: 0.72 });
  addMesh('lab_floor_left', new BoxGeometry(9.3, 0.2, 16), floorMat, [-4.35, -0.1, -2.0]);
  addMesh('lab_floor_right', new BoxGeometry(6.7, 0.2, 16), floorMat, [6.65, -0.1, -2.0]);
  addMesh('lab_floor_front', new BoxGeometry(3.2, 0.2, 8.6), floorMat, [1.8, -0.1, 1.8]);
  addMesh('lab_floor_back', new BoxGeometry(3.2, 0.2, 4.6), floorMat, [1.8, -0.1, -7.8]);

  const wallMat = makeSurface({ baseColor: [0.56, 0.57, 0.60], roughness: 0.85 });
  addMesh('lab_back_wall', new BoxGeometry(20, 6.2, 0.3), wallMat, [0, 3.0, -7.4]);
  addMesh('lab_left_wall', new BoxGeometry(0.3, 6.2, 16), wallMat, [-9.0, 3.0, -2.0]);
  addMesh('lab_right_wall', new BoxGeometry(0.3, 6.2, 16), wallMat, [9.5, 3.0, -2.0]);

  // =========================================================================
  // ZONE 1 (§6.1): GBuffer 24 B/sample precision — HDR emissive, fast motion,
  // smooth Octahedral mirror sphere, MaterialAO block.
  // =========================================================================
  addMesh(
    'lab_hdr_emissive',
    new BoxGeometry(0.85, 0.85, 0.85),
    makeSurface({
      baseColor: [0.15, 0.12, 0.10],
      roughness: 0.4,
      emissive: [5.5, 2.2, 0.6],
      noContactShadow: true,
    }),
    [-7.1, 0.9, -4.0],
  );

  addMesh(
    'lab_fast_mover',
    new SphereGeometry(0.52, 32, 24),
    makeSurface({
      baseColor: [0.92, 0.42, 0.18],
      roughness: 0.28,
      metallic: 0.1,
      flags: 1,
    }),
    [-5.8, 0.95, -4.0],
    [0, 0, 0],
    { motion: [0.085, -0.045] },
  );

  addMesh(
    'lab_oct_mirror_sphere',
    new SphereGeometry(0.55, 48, 36),
    makeSurface({
      baseColor: [0.95, 0.96, 0.98],
      roughness: 0.06,
      metallic: 1.0,
    }),
    [-4.6, 1.0, -4.0],
  );

  addMesh(
    'lab_material_ao_block',
    new BoxGeometry(0.8, 0.8, 0.8),
    makeSurface({
      baseColor: [0.82, 0.80, 0.76],
      roughness: 0.75,
      aoMap: aoTex,
      aoMapIntensity: 1.0,
    }),
    [-5.8, 2.15, -4.5],
  );

  // =========================================================================
  // ZONE 2 (§6.2): Transmission & Volume Refraction
  // =========================================================================
  addMesh(
    'lab_refract_backdrop',
    new BoxGeometry(4.2, 2.8, 0.18),
    makeSurface({
      baseColor: [1, 1, 1],
      map: stripeTex,
      roughness: 0.75,
      emissive: [0.18, 0.18, 0.18],
    }),
    [-2.2, 1.45, -5.6],
  );

  addMesh(
    'lab_glass_clear',
    new SphereGeometry(0.52, 40, 32),
    makeSurface({
      baseColor: [0.98, 0.99, 1.0],
      roughness: 0.03,
      transmission: 0.96,
      ior: 1.52,
      thickness: 0.85,
      attenuationColor: [0.96, 0.98, 1.0],
      attenuationDistance: 8.0,
    }),
    [-3.25, 1.35, -3.7],
  );

  addMesh(
    'lab_glass_emerald',
    new BoxGeometry(0.86, 1.25, 0.42),
    makeSurface({
      baseColor: [0.92, 1.0, 0.95],
      roughness: 0.07,
      transmission: 0.95,
      ior: 1.56,
      thickness: 1.6,
      attenuationColor: [0.05, 0.88, 0.36],
      attenuationDistance: 0.55,
    }),
    [-2.15, 1.35, -3.7],
  );

  addMesh(
    'lab_glass_frosted',
    new BoxGeometry(0.86, 1.25, 0.26),
    makeSurface({
      baseColor: [0.96, 0.97, 1.0],
      roughness: 0.42,
      transmission: 0.92,
      ior: 1.50,
      thickness: 0.5,
      attenuationColor: [0.92, 0.95, 1.0],
      attenuationDistance: 5.0,
    }),
    [-1.05, 1.35, -3.7],
  );

  addMesh(
    'lab_glass_foreground_occluder',
    new BoxGeometry(0.18, 1.6, 0.18),
    makeSurface({
      baseColor: [0.95, 0.08, 0.72],
      roughness: 0.4,
      emissive: [0.22, 0.02, 0.16],
    }),
    [-2.68, 1.2, -2.9],
  );

  // =========================================================================
  // ZONE 3 (§6.3): Water Surface & Beer-Lambert Depth Absorption Basin
  // =========================================================================
  const basinFloorDesc = makeSurface({
    baseColor: [0.94, 0.90, 0.82],
    roughness: 0.82,
    emissive: [0.08, 0.08, 0.07],
  });
  addMesh(
    'lab_water_seabed',
    new BoxGeometry(3.35, 0.16, 3.1),
    basinFloorDesc,
    [1.8, -0.34, -4.0],
    [0, 0, -0.36],
  );
  const rimDesc = makeSurface({ baseColor: [0.46, 0.48, 0.52], roughness: 0.78 });
  addMesh('lab_water_wall_left', new BoxGeometry(0.18, 1.9, 3.2), rimDesc, [0.25, -0.4, -4.0]);
  addMesh('lab_water_wall_right', new BoxGeometry(0.18, 1.9, 3.2), rimDesc, [3.35, -0.4, -4.0]);
  addMesh('lab_water_wall_back', new BoxGeometry(3.2, 1.9, 0.18), rimDesc, [1.8, -0.4, -5.55]);
  addMesh('lab_water_wall_front', new BoxGeometry(3.2, 1.9, 0.18), rimDesc, [1.8, -0.4, -2.45]);

  addMesh(
    'lab_water_surface',
    // Strictly flush inside the concrete basin inner walls (`x in [0.34, 3.26]`,
    // `z in [-5.46, -2.54]`) so perimeter caustic proxy vertices never penetrate
    // vertical concrete walls and fold across the seabed.
    new PlaneGeometry(2.90, 2.90, 64, 64),
    makeSurface({
      baseColor: [0.85, 0.96, 1.0],
      roughness: 0.04,
      isWater: true,
      ior: 1.333,
      waterAbsorption: [2.45, 0.72, 0.30],
      waterScatterColor: [0.04, 0.26, 0.36],
      waterWaveStrength: 0.09,
      waterShoreDepth: 0.18,
      side: DoubleSide,
    }),
    [1.8, 0.42, -4.0],
    [-Math.PI / 2, 0, 0],
  );

  // =========================================================================
  // ZONE 4 (§6.4): Screen-Space Burley Skin Diffusion + Backlit Thin Ear +
  // Touching Non-Skin Boundary Guard
  // =========================================================================
  const skinHeadDesc = makeSurface({
    baseColor: [0.86, 0.63, 0.52],
    roughness: 0.24,
    skinProfile: 1,
    subsurfaceRadius: 0.038,
    subsurfaceThickness: 0.42,
    subsurfaceColor: [1.0, 0.32, 0.18],
  });
  const skinEarDesc = makeSurface({
    baseColor: [0.86, 0.63, 0.52],
    roughness: 0.28,
    skinProfile: 1,
    subsurfaceRadius: 0.038,
    subsurfaceThickness: 0.032,
    subsurfaceColor: [1.0, 0.30, 0.16],
  });
  addMesh('lab_skin_head', new SphereGeometry(0.62, 48, 36), skinHeadDesc, [5.3, 1.38, -3.9]);
  addMesh('lab_skin_ear', new BoxGeometry(0.32, 0.48, 0.06), skinEarDesc, [4.68, 1.42, -3.95], [0, 0.25, 0]);
  addMesh(
    'lab_nonskin_guard',
    new BoxGeometry(0.65, 1.35, 0.65),
    makeSurface({ baseColor: [0.09, 0.15, 0.26], roughness: 0.88 }),
    [6.18, 1.38, -3.9],
  );

  // =========================================================================
  // ZONE 5 (§6.5): Extended PBR Lobes, Hair Cards, Depth Decal & POM Wall
  // =========================================================================
  const pedestalMat = makeSurface({ baseColor: [0.28, 0.29, 0.32], roughness: 0.78 });
  for (let i = 0; i < 4; i += 1) {
    addMesh(
      `lab_pedestal_${i}`,
      new BoxGeometry(0.85, 0.45, 0.85),
      pedestalMat,
      [-4.2 + i * 1.6, 0.225, -0.7],
    );
  }

  addMesh(
    'lab_clearcoat',
    new SphereGeometry(0.46, 40, 32),
    makeSurface({
      baseColor: [0.05, 0.14, 0.56],
      roughness: 0.58,
      metallic: 0.15,
      clearcoat: 1.0,
      clearcoatRoughness: 0.03,
    }),
    [-4.2, 0.92, -0.7],
  );

  addMesh(
    'lab_sheen',
    new SphereGeometry(0.46, 40, 32),
    makeSurface({
      baseColor: [0.42, 0.06, 0.13],
      roughness: 0.90,
      sheen: 1.0,
      sheenColor: [1.0, 0.86, 0.78],
      sheenRoughness: 0.32,
    }),
    [-2.6, 0.92, -0.7],
  );

  addMesh(
    'lab_anisotropy',
    new CylinderGeometry(0.40, 0.40, 0.86, 44),
    makeSurface({
      baseColor: [0.88, 0.86, 0.82],
      roughness: 0.34,
      metallic: 0.96,
      anisotropy: 0.94,
      anisotropyRotation: 0.4,
    }),
    [-1.0, 0.90, -0.7],
  );

  addMesh(
    'lab_iridescence',
    new SphereGeometry(0.46, 40, 32),
    makeSurface({
      baseColor: [0.42, 0.45, 0.50],
      roughness: 0.24,
      metallic: 0.85,
      iridescence: 1.0,
      iridescenceIOR: 1.38,
      iridescenceThickness: 420,
    }),
    [0.6, 0.92, -0.7],
  );

  const hairDesc = makeSurface({
    baseColor: [0.34, 0.20, 0.11],
    map: hairTex,
    roughness: 0.26,
    alphaTest: 0.38,
    side: DoubleSide,
    isHair: true,
    hairShift: 0.12,
    hairSecondaryTint: 0.85,
  });
  for (let i = 0; i < 6; i += 1) {
    const angle = (i - 2.5) * 0.18;
    addMesh(
      `lab_hair_card_${i}`,
      new PlaneGeometry(0.75, 1.05),
      hairDesc,
      [2.2 + Math.sin(angle) * 0.18, 1.05, -0.7 - i * 0.04],
      [0.08, angle * 0.8, 0],
    );
  }

  addMesh(
    'lab_decal_wall',
    new BoxGeometry(1.35, 1.55, 0.22),
    makeSurface({ baseColor: [0.76, 0.77, 0.80], roughness: 0.82 }),
    [3.85, 0.95, -0.85],
  );

  addMesh(
    'lab_pom_wall',
    new BoxGeometry(1.45, 1.55, 0.22),
    makeSurface({
      baseColor: [1, 1, 1],
      map: relief.albedoMap,
      heightMap: relief.heightMap,
      pomScale: 0.08,
      roughness: 0.62,
    }),
    [5.65, 0.95, -0.85],
    [0, -0.25, 0],
  );

  // Scene-declared OBB Depth Decals (modify G0/G1 + emit Reactive Mask).
  // Local +Y is the projection normal, so rotation [PI/2, 0, 0] projects onto
  // the front (+Z) face of `lab_decal_wall`.
  const decals: DecalSpec[] = [
    {
      id: 'lab_wall_emblem_decal',
      position: [3.85, 0.98, -0.74],
      rotation: [Math.PI / 2, 0, 0],
      size: [0.95, 0.45, 0.95],
      albedo: [0.88, 0.16, 0.12],
      opacity: 0.95,
      roughness: 0.14,
      metallic: 0.05,
      normalStrength: 0.65,
      reactiveStrength: 1.0,
      pattern: 'ring',
    },
  ];

  return { items, animatedItems, decals };
}
