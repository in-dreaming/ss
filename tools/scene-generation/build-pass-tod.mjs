/**
 * Export the renderer's pure CPU Hillaire evaluation for the standalone WebGL
 * preview, which has no TypeScript or WebGPU module loader.
 * Run from ss with: node --import tsx tools/scene-generation/build-pass-tod.mjs
 */
import { writeFile } from 'node:fs/promises';
import { evalTodLightingFromElevationCpu } from '../../src/render/atmosphere/hillaireAtmosphere.ts';

const min = -12, max = 90, step = .25;
const samples = [];
for (let elevation = min; elevation <= max; elevation += step) {
  const { sunColor, sunIntensity, fogAmbientColor } = evalTodLightingFromElevationCpu(elevation);
  samples.push([...sunColor, sunIntensity, ...fogAmbientColor].map(component => Number(component.toFixed(7))));
}
const model = { source: 'src/render/atmosphere/hillaireAtmosphere.ts#evalTodLightingFromElevationCpu', min, max, step, samples };
await writeFile(new URL('../../scenes/meadow_dance/calibration/tod-lighting.json', import.meta.url), JSON.stringify(model) + '\n');
