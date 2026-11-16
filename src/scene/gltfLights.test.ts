import { describe, expect, it } from 'vitest';
import { parseGltfLights } from './gltfLights.js';

describe('§1.7 glTF / Blender / USD light import', () => {
  it('parses KHR_lights_punctual with lx / cd units and radian cone angles', () => {
    const gltf = {
      extensions: {
        KHR_lights_punctual: {
          lights: [
            { type: 'directional', intensity: 3, color: [1, 0.9, 0.8] },
            {
              type: 'spot', intensity: 120, color: [1, 1, 1], range: 20,
              spot: { innerConeAngle: 0.3, outerConeAngle: Math.PI / 4 },
            },
          ],
        },
      },
      nodes: [
        { name: 'Sun', extensions: { KHR_lights_punctual: { light: 0 } } },
        { name: 'Stage', translation: [1, 3, -4], extensions: { KHR_lights_punctual: { light: 1 } } },
      ],
    };
    const lights = parseGltfLights(gltf);
    expect(lights).toHaveLength(2);
    expect(lights[0]).toMatchObject({ kind: 'directional', unit: 'lx', intensity: 3 });
    expect(lights[1]).toMatchObject({ kind: 'spot', unit: 'cd', intensity: 120, range: 20 });
    expect(lights[1]!.position[0]).toBe(1);
    expect(lights[1]!.outerConeDegrees).toBeCloseTo(45, 4);
    expect(lights[1]!.innerConeDegrees).toBeCloseTo((0.3 * 180) / Math.PI, 4);
  });

  it('parses EXT_lights_area rect/disk in nits and binds EXT_lights_ies', () => {
    const gltf = {
      extensions: {
        EXT_lights_area: {
          lights: [
            { type: 'rect', intensity: 8, size: 2, rect: { aspect: 1.5 }, range: 10 },
            { type: 'disk', intensity: 5, size: 1.2 },
          ],
        },
        EXT_lights_ies: { lights: [{ uri: 'profile.ies', multiplier: 1.2 }] },
        KHR_lights_punctual: { lights: [{ type: 'spot', intensity: 40 }] },
      },
      nodes: [
        { name: 'Softbox', extensions: { EXT_lights_area: { light: 0 } } },
        { name: 'Downlight', extensions: { EXT_lights_area: { light: 1 } } },
        {
          name: 'IES',
          extensions: {
            KHR_lights_punctual: { light: 0 },
            EXT_lights_ies: { light: 0 },
          },
        },
      ],
    };
    const lights = parseGltfLights(gltf);
    expect(lights).toHaveLength(3);
    expect(lights[0]).toMatchObject({ kind: 'rect', unit: 'nt', width: 3, height: 2, range: 10 });
    expect(lights[1]).toMatchObject({ kind: 'disk', unit: 'nt', shape: 'disk' });
    expect(lights[2]!.iesProfileId).toBe(0);
  });

  it('reads extras.enjinLight / UsdLux shapes (tube, projector, hemisphere)', () => {
    const gltf = {
      nodes: [
        {
          name: 'Tube',
          rotation: [0, 0, 0, 1],
          extras: {
            enjinLight: {
              type: 'tube', intensity: 900, unit: 'lm', width: 3.2,
              sourceRadius: 0.09, range: 12,
            },
          },
        },
        {
          name: 'Gobo',
          extras: {
            enjinLight: {
              type: 'projector', cookieId: 1, penumbraSoftness: 0.25,
              innerConeDegrees: 14, outerConeDegrees: 44,
            },
          },
        },
        {
          name: 'SkyFill',
          extras: {
            UsdLuxSphereLight: {
              type: 'hemisphere', groundColor: [0.3, 0.2, 0.1],
            },
          },
        },
      ],
    };
    const lights = parseGltfLights(gltf);
    expect(lights).toHaveLength(3);
    expect(lights[0]).toMatchObject({
      kind: 'tube', unit: 'lm', width: 3.2, sourceRadius: 0.09,
    });
    expect(lights[1]).toMatchObject({ kind: 'projector', cookieId: 1, penumbraSoftness: 0.25 });
    expect(lights[2]).toMatchObject({ kind: 'hemisphere', groundColor: [0.3, 0.2, 0.1] });
  });

  it('never guesses an unknown extension into a light', () => {
    expect(parseGltfLights(null)).toEqual([]);
    expect(parseGltfLights({ nodes: [{ name: 'mesh' }] })).toEqual([]);
  });

  it('normalises extras.enjinLight type="tri" into a rect emitter with shape="tri"', () => {
    const gltf = {
      nodes: [{
        name: 'TriScreen',
        extras: { enjinLight: { type: 'tri', intensity: 100, unit: 'lm', width: 2, height: 1 } },
      }],
    };
    const lights = parseGltfLights(gltf);
    expect(lights).toHaveLength(1);
    expect(lights[0]).toMatchObject({ kind: 'rect', shape: 'tri', unit: 'lm', width: 2, height: 1 });
  });
});
