import { z } from 'zod';
import { nonNegativeInt, schemaVersion, unitInterval, vec3 } from './common.js';

export const proceduralObjectKind = z.enum([
  'box',
  'sphere',
  'plane',
  'thin_panel',
  'transparent_panel',
  'emissive_panel',
  'fog_box',
  'pillar',
  'point_light',
  'directional_light',
  'dynamic_occluder_placeholder',
]);

export const proceduralScene = z.strictObject({
  schemaVersion,
  sceneId: z.string().regex(/^[a-z0-9_]+$/),
  units: z.literal('meters'),
  seed: nonNegativeInt,
  bounds: z.strictObject({ size: vec3 }),
  objects: z.array(
    z.strictObject({
      id: z.string().regex(/^[a-z0-9_]+$/),
      kind: proceduralObjectKind,
      transform: z.strictObject({
        position: vec3,
        scale: vec3,
        rotationEuler: vec3,
      }),
      material: z.strictObject({
        baseColor: vec3,
        metallic: unitInterval,
        roughness: unitInterval,
        emissive: vec3,
        alpha: unitInterval,
        doubleSided: z.boolean(),
      }).nullable(),
      light: z.strictObject({
        intensity: z.number().min(0),
        color: vec3,
      }).nullable(),
      featureTags: z.array(z.string().min(1)),
      note: z.string().nullable(),
    }),
  ),
});

export type ProceduralScene = z.infer<typeof proceduralScene>;
