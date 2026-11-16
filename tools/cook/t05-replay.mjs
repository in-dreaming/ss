/**
 * Generates scenes/procedural/T05.replay.json — the deterministic 600-frame
 * replay for the M1 §1.8 lighting lab.
 *
 * Deliberately no Math.random(): a golden-angle orbit sampled at 60-frame
 * keyframes gives a deterministic dynamic light stress track, and the
 * 120 / 240 / 360 frame light steps are the measurement gate for GI / temporal
 * history invalidation (`lightingRevision`).
 *
 * The primary directional replay light uses the reserved id `__sun__` so the
 * LightDatabase merge OVERWRITES the generated sun instead of double-counting
 * a second directional emitter.
 */
import { writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const here = path.dirname(fileURLToPath(import.meta.url));
const out = path.resolve(here, '../../scenes/procedural/T05.replay.json');

const FRAME_COUNT = 600;
const ORBIT_COUNT = 16;
const STEP_COUNT = 8;
const GOLDEN_ANGLE = 2.399963229728653;
const KEY_FRAMES = [0, 60, 120, 180, 240, 300, 360, 420, 480, 540, 599];

const camera = [
  { frame: 0, position: [0, 2.1, 7.5], target: [0, 1.0, -8], fovDegrees: 60, near: 0.05, far: 1000, cut: false },
  { frame: 120, position: [0.9, 2.2, 4.2], target: [0.2, 1.1, -9], fovDegrees: 60, near: 0.05, far: 1000, cut: false },
  { frame: 240, position: [-1.2, 2.4, 1.0], target: [-0.4, 1.2, -11], fovDegrees: 60, near: 0.05, far: 1000, cut: false },
  { frame: 300, position: [3.0, 1.9, -1.5], target: [0.6, 1.0, -12], fovDegrees: 60, near: 0.05, far: 1000, cut: true },
  { frame: 360, position: [2.2, 2.0, -4.0], target: [0.2, 1.2, -16], fovDegrees: 60, near: 0.05, far: 1000, cut: false },
  { frame: 480, position: [-2.0, 2.3, -8.0], target: [-0.2, 1.3, -20], fovDegrees: 60, near: 0.05, far: 1000, cut: false },
  { frame: 599, position: [0, 2.1, 7.5], target: [0, 1.0, -8], fovDegrees: 60, near: 0.05, far: 1000, cut: true },
];

const vec3 = (v) => [v[0], v[1], v[2]].map((x) => Math.round(x * 10000) / 10000);

/** A light state keyframe. `frame` is always first for stable folding. */
const light = (frame, lightId, fields) => ({ frame, lightId, ...fields });

const lights = [];

// --- Primary sun (same id as makeSun: overwrite, never double-count) -------
lights.push(light(0, '__sun__', {
  enabled: true, intensity: 2.0, position: [0.4, 0.8, 0.3], color: [1, 0.96, 0.9],
  type: 'directional', angularRadius: 0.0045,
}));

// --- Static gallery lights -------------------------------------------------
lights.push(light(0, 'lab_rect_softbox', {
  enabled: true, intensity: 3.4, color: [1, 0.94, 0.86],
  position: [3.4, 2.5, -2.2], direction: [0, -1, 0], type: 'rect',
  width: 2.4, height: 1.6, range: 14, twoSided: true,
}));
lights.push(light(0, 'lab_ies_wallwasher', {
  enabled: true, intensity: 7.0, color: [0.78, 0.87, 1],
  position: [-5.4, 2.7, -6], direction: [0.75, -0.62, -0.18], type: 'spot',
  innerConeDegrees: 20, outerConeDegrees: 58, range: 18,
  sourceRadius: 0.12, iesProfileId: 2, iesScale: 1.5, castShadow: true,
}));
lights.push(light(0, 'lab_spot_pcss', {
  enabled: true, intensity: 9.0, color: [1, 0.88, 0.72],
  position: [1.4, 3.0, -7.4], direction: [0, -1, 0], type: 'spot',
  innerConeDegrees: 16, outerConeDegrees: 38, range: 18,
  sourceRadius: 0.45, castShadow: true,
}));

// --- Deterministic golden-angle orbit (16 dynamic point lights) ------------
for (const frame of KEY_FRAMES) {
  for (let i = 0; i < ORBIT_COUNT; i += 1) {
    const angle = i * GOLDEN_ANGLE + frame * 0.006;
    const r = 2.0 + 3.0 * ((i % 17) / 17);
    lights.push(light(frame, `orbit_${String(i).padStart(3, '0')}`, {
      enabled: true, intensity: 0.55, color: [1, 0.85, 0.7],
      position: vec3([Math.cos(angle) * r - 1.0, 1.6 + (i % 3) * 0.4, -8 + Math.sin(angle) * r]),
      type: 'point', range: 9,
    }));
  }
}

// --- 120 on / 240 off / 360 on measurement step ----------------------------
const stepStates = [
  { frame: 0, enabled: false, intensity: 0 },
  { frame: 120, enabled: true, intensity: 3.0 },
  { frame: 240, enabled: false, intensity: 0 },
  { frame: 360, enabled: true, intensity: 2.4 },
];
for (const state of stepStates) {
  for (let i = 0; i < STEP_COUNT; i += 1) {
    const x = -5.2 + i * 1.45;
    lights.push(light(state.frame, `step_${String(i).padStart(2, '0')}`, {
      enabled: state.enabled, intensity: state.intensity, color: [0.72, 0.86, 1],
      position: [x, 2.6, -12.5], type: 'point', range: 8,
    }));
  }
}

// Contract invariants: sorted by frame, unique (frame, lightId).
lights.sort((a, b) => a.frame - b.frame || a.lightId.localeCompare(b.lightId));
const keys = new Set();
for (const entry of lights) {
  const key = `${entry.frame}:${entry.lightId}`;
  if (keys.has(key)) throw new Error(`duplicate replay light key ${key}`);
  keys.add(key);
}

const replay = {
  schemaVersion: 4,
  replayId: 't05_fixed_600',
  tickRateHz: 60,
  // Same fixed-contract seed as T01/T15: tools/verify-p1.ts asserts that all
  // procedural replays share the 600-frame / 60 Hz / seed-36449 contract.
  seed: 36449,
  frameCount: FRAME_COUNT,
  historyStart: 'cold',
  notes: 'M1 §1.8 lighting lab: deterministic golden-angle orbit + 120/240/360 light steps for lightingRevision history invalidation.',
  jitter: { algorithm: 'halton_2_3', seed: 36449 },
  exposure: { mode: 'fixed', exposureEV: 0 },
  camera,
  lights,
  animations: [],
  environment: [
    {
      frame: 0, presetId: 'black', rotationRadians: 0, intensity: 1, exposureEV: 0,
      channels: { background: true, diffuseIrradiance: false, specularRadiance: false, giMissFallback: false },
    },
  ],
  events: [
    { frame: 120, type: 'light_step_on', description: 'measurement frame 0: 8 step lights on, orbit continues' },
    { frame: 240, type: 'light_step_off', description: 'measurement frame 120: step lights off, lightingRevision must invalidate history' },
    { frame: 300, type: 'camera_cut', description: 'camera cut into the CSM corridor with explicit history reset' },
    { frame: 360, type: 'experiment_switch', description: 'step lights re-enabled at a lower intensity for decay comparison' },
  ],
};

await writeFile(out, `${JSON.stringify(replay, null, 2)}\n`, 'utf8');
console.log(`wrote ${out}: ${lights.length} light states, ${camera.length} camera keyframes, ${FRAME_COUNT} frames`);
