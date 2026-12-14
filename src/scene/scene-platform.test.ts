import { readFileSync } from 'node:fs';
import { DoubleSide, type Texture } from 'three/webgpu';
import { describe, expect, it } from 'vitest';
import { LIGHT_RIG_OPTIONS } from '../app/hud/constants.js';
import { constantSignalStats, decodeF16 } from '../platform/three/readback.js';
import type { PbrSurfaceDesc } from '../platform/three/createPlatform.js';
import type { PipelineMaterialAdapter } from '../render/graph/types.js';
import { extractGltfSurfaceDesc, factorRGBA } from './materialHeuristics.js';
import { createProceduralRoom } from './proceduralRoom.js';
import { listLightRigPresets } from './SceneLoader.js';

describe('platform readback & binary16 math', () => {
  it('decodes IEEE 754 binary16 normal, subnormal, zero, signed and NaN/Inf values', () => {
    expect(decodeF16(0x0000)).toBe(0);
    expect(decodeF16(0x3c00)).toBe(1);
    expect(decodeF16(0xbc00)).toBe(-1);
    expect(decodeF16(0x4000)).toBe(2);
    expect(Number.isNaN(decodeF16(0x7e00))).toBe(true);
    expect(decodeF16(0x7c00)).toBe(Number.POSITIVE_INFINITY);
    expect(decodeF16(0xfc00)).toBe(Number.NEGATIVE_INFINITY);
  });

  it('produces exact analytical SignalStats for skipped-pass constant fallbacks', () => {
    const zero = constantSignalStats('IndirectSpecularRadiance', 1440, 900, [0, 0, 0, 0]);
    expect(zero.width).toBe(1440);
    expect(zero.mean).toEqual([0, 0, 0, 0]);
    expect(zero.zeroAlphaFraction).toBe(1);

    const fogId = constantSignalStats('FogPrefix', 1440, 900, [0, 0, 0, 1]);
    expect(fogId.mean).toEqual([0, 0, 0, 1]);
    expect(fogId.zeroAlphaFraction).toBe(0);
  });
});

describe('pipeline-agnostic scene extraction & material adapter seam', () => {
  it('normalises Bistro FBX->glTF Phong defaults for dielectric walls vs real metals', () => {
    const wall = extractGltfSurfaceDesc({
      name: 'Exterior_Plaster_Wall',
      metalness: 0.4,
      roughness: 0.3015,
    });
    expect(wall.metallic).toBe(0);
    expect(wall.roughness).toBe(0.78);

    const brass = extractGltfSurfaceDesc({
      name: 'Bar_Brass_Rail',
      metalness: 0.4,
      roughness: 0.3015,
    });
    expect(brass.metallic).toBe(0.85);
    expect(brass.roughness).toBe(0.28);
  });

  it('preserves signed normal-map scale from the glTF loader', () => {
    expect(extractGltfSurfaceDesc({ normalScale: { x: 0.7, y: -0.7 } }).normalScale).toEqual([0.7, -0.7]);
    expect(extractGltfSurfaceDesc({ normalScale: { x: 0, y: 0 } }).normalScale).toEqual([0, 0]);
    expect(extractGltfSurfaceDesc({}).normalScale).toBeUndefined();
  });

  it('detects San Miguel implicit foliage cutouts and Bistro implicit glass', () => {
    const fakeTex = { name: 'hoja_palm_01' } as unknown as Texture & { name: string };
    const leaf = extractGltfSurfaceDesc({
      name: 'plant_mat',
      map: fakeTex,
      alphaTest: 0,
      transparent: false,
    });
    expect(leaf.implicitAlphaMask).toBe(true);
    expect(leaf.side).toBe(DoubleSide);

    const glass = extractGltfSurfaceDesc({
      name: 'LiquorBottle_02_Glass',
      transparent: false,
      map: null,
    });
    expect(glass.transparent).toBe(true);
    expect(glass.implicitGlass).toBe(true);
    expect(glass.opacity).toBe(0.28);
  });

  it('adapts the procedural T01 room through two distinct PipelineMaterialAdapters', () => {
    const seenDeferred: PbrSurfaceDesc[] = [];
    const seenForward: PbrSurfaceDesc[] = [];

    const mockAdapter = (bucket: PbrSurfaceDesc[], tag: string): PipelineMaterialAdapter<PbrSurfaceDesc> => ({
      id: tag,
      adaptSurface(desc) {
        bucket.push(desc);
        return { main: { userData: { tag } }, dispose() {} };
      },
    });

    const deferredRoom = createProceduralRoom(mockAdapter(seenDeferred, 'deferred'));
    const forwardRoom = createProceduralRoom(mockAdapter(seenForward, 'forward'));

    expect(deferredRoom.items.length).toBe(9);
    expect(forwardRoom.items.length).toBe(9);
    expect(deferredRoom.transparent.length).toBe(1);
    expect(deferredRoom.animated.map((i) => i.id)).toEqual(['emissive_panel_moving']);
    expect(seenDeferred.map((d) => d.metallic)).toEqual(seenForward.map((d) => d.metallic));
    expect(factorRGBA([0.5, 0.6, 0.7, 0.8], [1, 1, 1, 1])).toEqual([0.5, 0.6, 0.7, 0.8]);
  });

  it('keeps SceneLoader.listLightRigPresets(), HUD LIGHT_RIG_OPTIONS and scenes/light-rigs.json in lockstep', () => {
    const raw = JSON.parse(readFileSync('scenes/light-rigs.json', 'utf8')) as {
      presets: Record<string, unknown>;
    };
    const jsonPresets = Object.keys(raw.presets).sort();
    const loaderPresets = [...listLightRigPresets()].sort();
    const hudPresets = LIGHT_RIG_OPTIONS
      .map((opt) => opt.value)
      .filter((value) => value !== 'scene_default')
      .sort();
    expect(loaderPresets).toEqual(jsonPresets);
    expect(hudPresets).toEqual(jsonPresets);
  });
});
