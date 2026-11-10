import { SCHEMA_VERSION } from './common.js';

/** Shared test fixtures for the P1.6 environment contract (doc 9.4). */
export const STRICT_CHANNELS = {
  background: true,
  diffuseIrradiance: false,
  specularRadiance: false,
  giMissFallback: false,
} as const;

export const PRESENTATION_CHANNELS = {
  background: true,
  diffuseIrradiance: true,
  specularRadiance: true,
  giMissFallback: true,
} as const;

const asset = (id: string, kind: 'procedural' | 'hdri') => ({
  id,
  kind,
  status: 'available',
  uri: `assets/cooked/environments/${id}.hdr`,
  sha256: 'a'.repeat(64),
  bytes: 4096,
  width: 256,
  height: 128,
  encoding: 'radiance_rgbe',
  projection: 'equirectangular',
  colorSpace: 'linear_scene_referred',
  radianceUnits: 'relative_scene_linear',
  meanRadiance: 1,
  maxRadiance: 1,
  source: {
    url: null,
    assetVersionOrCommit: null,
    archiveSha256: null,
    retrievedAtUTC: null,
    authors: ['Enjin test fixture'],
    generator: kind === 'procedural' ? 'tools/cook/environments.mjs' : null,
    generatorVersion: kind === 'procedural' ? '1.0.0' : null,
    parameters: {},
  },
  license: {
    spdxExpression: 'CC0-1.0',
    licenseUrl: 'https://creativecommons.org/publicdomain/zero/1.0/',
    localNoticePath: 'assets/notices/environment-procedural.txt',
    modifications: 'none',
    citation: null,
  },
  description: `${id} fixture`,
  notes: null,
});

export const TEST_ENVIRONMENT_INDEX = {
  schemaVersion: SCHEMA_VERSION,
  defaultPresetId: 'black',
  strictScreenPolicy: {
    giMissRadiance: 'zero',
    allowEnvironmentFallback: false,
    allowIblInStrictResult: false,
  },
  assets: [asset('black', 'procedural'), asset('studio_small_09_1k', 'hdri')],
  bindings: [
    {
      id: 'strict', sceneId: 't01_color_bounce_box', inputMode: 'strict_screen',
      presetId: 'black', channels: STRICT_CHANNELS, rotationRadians: 0, intensity: 1,
      exposureEV: 0, skyMotionReprojection: true,
    },
    {
      id: 'presentation', sceneId: 't01_color_bounce_box', inputMode: 'presentation',
      presetId: 'studio_small_09_1k', channels: PRESENTATION_CHANNELS, rotationRadians: 0,
      intensity: 1, exposureEV: 0, skyMotionReprojection: true,
    },
  ],
};
