import { DoubleSide, type Texture } from 'three/webgpu';
import type { PbrSurfaceDesc } from '../platform/three/createPlatform.js';

const FOLIAGE_CUTOUT_NAME = /(?:leaf|lef\d*|flo\d*|pet\d*|pe\d+|cnt\d+|sta\b|hoja|rama|flor|ivy|fern|petal|plant|foliage|palm|l\d+-upper)/i;
const IMPLICIT_GLASS_NAME = /(?:transparentglass|glass_exterior|frozen_glass|paintings_glass|liquorbottle_\d+_glass|cashregister_glass)/i;
const TRUE_METAL_NAME = /(?:metal|chrome|iron|steel|brass|bronze|copper|silver|gold|beertap|cashregister\b|radiator|cutlery)/i;
const SANITIZED_BLEND_GLASS_NAME = /(?:glass|curtain)/i;
const SANITIZED_BLEND_CUTOUT_NAME = /(?:\.DoubleSided|Foliage_.*(?:Leaves|Leaf|Hedges|Flowers)|_MASKED)/i;

/**
 * Decode a baseColorFactor / emissiveFactor supplied as Color, Vector4,
 * {r,g,b,a}, {x,y,z,w} or [r,g,b,a] into a plain [r,g,b,a] tuple.
 */
export function factorRGBA(
  value: unknown,
  fallback: readonly [number, number, number, number],
): [number, number, number, number] {
  if (value == null) return [fallback[0], fallback[1], fallback[2], fallback[3]];
  const v = value as Record<string, unknown> & ArrayLike<unknown>;
  const num = (x: unknown, fb: number): number => (typeof x === 'number' && Number.isFinite(x) ? x : fb);
  return [
    num(v['r'] ?? v['x'] ?? v[0], fallback[0]),
    num(v['g'] ?? v['y'] ?? v[1], fallback[1]),
    num(v['b'] ?? v['z'] ?? v[2], fallback[2]),
    num(v['a'] ?? v['w'] ?? v[3], fallback[3]),
  ];
}

export interface RawGltfMaterialLike {
  readonly name?: string;
  readonly transparent?: boolean;
  readonly opacity?: number;
  readonly alphaTest?: number;
  readonly side?: number;
  readonly roughness?: number;
  readonly metalness?: number;
  readonly color?: { readonly r: number; readonly g: number; readonly b: number };
  readonly emissive?: { readonly r: number; readonly g: number; readonly b: number };
  readonly emissiveIntensity?: number;
  readonly map?: (Texture & { readonly name?: string }) | null;
  readonly normalMap?: Texture | null;
  readonly normalScale?: { readonly x: number; readonly y: number };
  readonly roughnessMap?: Texture | null;
  readonly metalnessMap?: Texture | null;
  readonly emissiveMap?: Texture | null;
  readonly aoMap?: Texture | null;
  readonly aoMapIntensity?: number;
  // §6.2 / §6.5 MeshPhysicalMaterial glTF extension properties
  readonly transmission?: number;
  readonly ior?: number;
  readonly thickness?: number;
  readonly attenuationColor?: { readonly r: number; readonly g: number; readonly b: number };
  readonly attenuationDistance?: number;
  readonly clearcoat?: number;
  readonly clearcoatRoughness?: number;
  readonly sheen?: number;
  readonly sheenColor?: { readonly r: number; readonly g: number; readonly b: number };
  readonly sheenRoughness?: number;
  readonly anisotropy?: number;
  readonly anisotropyRotation?: number;
  readonly iridescence?: number;
  readonly iridescenceIOR?: number;
  readonly iridescenceThicknessRange?: readonly [number, number];
}

/**
 * Extract a pipeline-agnostic PBR surface descriptor from a Three.js glTF
 * material, preserving San Miguel foliage alpha-cutout detection and Bistro
 * FBX->glTF Phong metallic/roughness fallback normalisation.
 */
export function extractGltfSurfaceDesc(
  source: RawGltfMaterialLike | null | undefined,
  noShadowCast = false,
  sanitizeAllBlendGltf = false,
): PbrSurfaceDesc {
  const matName = String(source?.name ?? '');
  const mapName = `${source?.map?.name ?? ''} ${matName}`;
  const isSanitizedGlass = sanitizeAllBlendGltf
    && SANITIZED_BLEND_GLASS_NAME.test(matName)
    && !/(?:emissive|masked)/i.test(matName);
  const isSanitizedCutout = sanitizeAllBlendGltf
    && !isSanitizedGlass
    && SANITIZED_BLEND_CUTOUT_NAME.test(matName);
  const implicitGlass = !sanitizeAllBlendGltf
    && source?.transparent !== true
    && !source?.map
    && IMPLICIT_GLASS_NAME.test(matName);
  const isTransparent = sanitizeAllBlendGltf
    ? isSanitizedGlass
    : (source?.transparent === true || implicitGlass);
  const rawAlphaTest = typeof source?.alphaTest === 'number' ? source.alphaTest : 0;
  const alphaTest = isSanitizedCutout ? Math.max(rawAlphaTest, 0.45) : rawAlphaTest;
  const implicitCutout = isSanitizedCutout || (
    !isTransparent
    && !(alphaTest > 0)
    && Boolean(source?.map)
    && FOLIAGE_CUTOUT_NAME.test(mapName)
  );

  // Bistro FBX->glTF Phong fallback guard: uniform metalness=0.4, roughness=0.3015
  // with no metallicRoughnessMap turned plaster/stone walls into partial mirrors.
  const hasMRMap = Boolean(source?.roughnessMap || source?.metalnessMap);
  const rawMetal = source?.metalness ?? 0;
  const rawRough = source?.roughness ?? 0.8;
  const isFbxPhongDefault = !hasMRMap
    && Math.abs(rawMetal - 0.4) < 0.01
    && Math.abs(rawRough - 0.3015) < 0.02;
  const resolvedMetallic = isFbxPhongDefault
    ? (TRUE_METAL_NAME.test(matName) ? 0.85 : 0)
    : rawMetal;
  const resolvedRoughness = isFbxPhongDefault
    ? (TRUE_METAL_NAME.test(matName) ? 0.28 : 0.78)
    : rawRough;

  const hasColor = Boolean(source?.color);
  const colorFactor: readonly [number, number, number, number] | undefined = hasColor && source?.color
    ? [source.color.r, source.color.g, source.color.b, source.opacity ?? 1]
    : undefined;
  const emissiveIntensity = typeof source?.emissiveIntensity === 'number' && Number.isFinite(source.emissiveIntensity)
    ? Math.max(0, source.emissiveIntensity)
    : 1;
  const emissive: readonly [number, number, number] = source?.emissive
    ? [
        source.emissive.r * emissiveIntensity,
        source.emissive.g * emissiveIntensity,
        source.emissive.b * emissiveIntensity,
      ]
    : [0, 0, 0];

  const transmission = typeof source?.transmission === 'number' && source.transmission > 0.01
    ? Math.min(1, source.transmission)
    : undefined;
  const attenuationColor: readonly [number, number, number] | undefined = source?.attenuationColor
    ? [source.attenuationColor.r, source.attenuationColor.g, source.attenuationColor.b]
    : undefined;
  const sheenColor: readonly [number, number, number] | undefined = source?.sheenColor
    ? [source.sheenColor.r, source.sheenColor.g, source.sheenColor.b]
    : undefined;
  const iridRange = source?.iridescenceThicknessRange;
  const iridescenceThickness = Array.isArray(iridRange) && iridRange.length >= 2
    ? (iridRange[0] + iridRange[1]) * 0.5
    : undefined;

  return {
    transparent: isTransparent,
    implicitGlass: implicitGlass || isSanitizedGlass,
    opacity: isTransparent ? (isSanitizedGlass ? 0.34 : (implicitGlass ? 0.28 : (source?.opacity ?? 0.6))) : 1,
    baseColor: hasColor ? [1, 1, 1] : [0.8, 0.8, 0.8],
    baseColorFactor: colorFactor,
    roughness: resolvedRoughness,
    metallic: resolvedMetallic,
    emissive,
    alphaTest,
    implicitAlphaMask: implicitCutout,
    side: implicitCutout ? DoubleSide : source?.side,
    noShadowCast,
    map: source?.map ?? null,
    normalMap: source?.normalMap ?? null,
    normalScale: source?.normalScale ? [source.normalScale.x, source.normalScale.y] : undefined,
    metallicRoughnessMap: source?.roughnessMap ?? source?.metalnessMap ?? null,
    emissiveMap: source?.emissiveMap ?? null,
    aoMap: source?.aoMap ?? null,
    aoMapIntensity: source?.aoMapIntensity,
    transmission,
    ior: source?.ior,
    thickness: source?.thickness,
    attenuationColor,
    attenuationDistance: source?.attenuationDistance,
    clearcoat: source?.clearcoat,
    clearcoatRoughness: source?.clearcoatRoughness,
    sheen: source?.sheen,
    sheenColor,
    sheenRoughness: source?.sheenRoughness,
    anisotropy: source?.anisotropy,
    anisotropyRotation: source?.anisotropyRotation,
    iridescence: source?.iridescence,
    iridescenceIOR: source?.iridescenceIOR,
    iridescenceThickness,
    flags: 0,
  };
}
