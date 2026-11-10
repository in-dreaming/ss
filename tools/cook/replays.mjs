import path from 'node:path';
import { ROOT, log, readJson, resolveRoot, writeJson } from './util.mjs';

/** Mirrors SCHEMA_VERSION in src/contracts/common.ts; parseReplay rejects drift. */
const CONTRACT_SCHEMA_VERSION = 4;

/**
 * Generate deterministic fixed replays for the heavy scenes.
 *
 * The camera path is derived from the union of POSITION accessor min/max in the
 * cooked glTF. It is deliberately marked PROVISIONAL: it has NOT been visually
 * validated and is not a published benchmark reference. It does, however, give
 * each heavy scene a frameIndex-driven, replayable camera so a comparison is at
 * least reproducible (the P1 state had no replay at all).
 */
const FRAME_COUNT = 600;
const SEED = 36449;
/** P1.6 / doc 9.4: visible background yes, IBL and GI miss fallback strictly off. */
const STRICT_CHANNELS = {
  background: true,
  diffuseIrradiance: false,
  specularRadiance: false,
  giMissFallback: false,
};

function sceneBounds(gltf) {
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  let found = 0;
  for (const mesh of gltf.meshes ?? []) {
    for (const primitive of mesh.primitives ?? []) {
      const index = primitive.attributes?.POSITION;
      const accessor = index === undefined ? null : gltf.accessors?.[index];
      if (!accessor?.min || !accessor?.max) continue;
      for (let axis = 0; axis < 3; axis += 1) {
        min[axis] = Math.min(min[axis], accessor.min[axis]);
        max[axis] = Math.max(max[axis], accessor.max[axis]);
      }
      found += 1;
    }
  }
  if (found === 0 || min.some((value) => !Number.isFinite(value))) return null;
  return { min, max, primitives: found };
}

function buildReplay(replayId, bounds) {
  const center = [0, 1, 2].map((axis) => (bounds.min[axis] + bounds.max[axis]) / 2);
  const size = [0, 1, 2].map((axis) => Math.max(0.01, bounds.max[axis] - bounds.min[axis]));
  const radius = Math.max(...size);
  const inner = Math.max(1, Math.min(size[0], size[2]) * 0.25);
  const eye = Math.min(3, Math.max(1.2, size[1] * 0.15));
  const near = 0.05;
  const far = Math.max(near + 1, radius * 4 + 10);
  const c = center;
  const targetA = [c[0], c[1] + eye * 0.6, c[2]];
  const targetB = [c[0], c[1] + eye * 0.7, c[2] - inner * 0.2];
  const keyframe = (frame, position, target, cut) => ({
    frame, position, target, fovDegrees: 60, near, far, cut,
  });
  return {
    schemaVersion: CONTRACT_SCHEMA_VERSION,
    replayId,
    tickRateHz: 60,
    seed: SEED,
    frameCount: FRAME_COUNT,
    historyStart: 'cold',
    notes: `PROVISIONAL: camera path derived from the union of ${bounds.primitives} POSITION accessor AABBs in the cooked glTF (min ${bounds.min.map((v) => v.toFixed(2)).join(',')} / max ${bounds.max.map((v) => v.toFixed(2)).join(',')}); node transforms are not applied. Not visually validated, not a published benchmark reference. Lighting is a placeholder key light, not the scene's authored lighting. Human review required before comparison use.`,
    jitter: { algorithm: 'halton_2_3', seed: SEED },
    exposure: { mode: 'fixed', exposureEV: 0 },
    camera: [
      keyframe(0, [c[0], c[1] + eye, c[2] + inner], targetA, false),
      keyframe(299, [c[0] + inner * 0.35, c[1] + eye, c[2] + inner * 0.85], targetA, false),
      keyframe(300, [c[0] - inner * 0.45, c[1] + eye * 1.1, c[2] + inner * 0.75], targetB, true),
      keyframe(599, [c[0] - inner * 0.2, c[1] + eye, c[2] + inner * 0.95], targetB, false),
    ],
    lights: [
      { frame: 0, lightId: 'key', enabled: false, intensity: 0, position: [c[0], c[1] + size[1] * 0.4, c[2]], color: [1, 1, 1] },
      { frame: 120, lightId: 'key', enabled: true, intensity: 3, position: [c[0], c[1] + size[1] * 0.4, c[2]], color: [1, 1, 1] },
      { frame: 240, lightId: 'key', enabled: false, intensity: 0, position: [c[0], c[1] + size[1] * 0.4, c[2]], color: [1, 1, 1] },
      { frame: 360, lightId: 'key', enabled: true, intensity: 2, position: [c[0] + inner * 0.3, c[1] + size[1] * 0.4, c[2]], color: [1, 1, 1] },
    ],
    animations: [],
    environment: [
      { frame: 0, presetId: 'black', rotationRadians: 0, intensity: 1, exposureEV: 0, channels: STRICT_CHANNELS },
    ],
    events: [
      { frame: 120, type: 'light_step_on', description: 'measurement frame 0: placeholder key light on' },
      { frame: 240, type: 'light_step_off', description: 'measurement frame 120: placeholder key light off' },
      { frame: 300, type: 'camera_cut', description: 'camera cut and explicit history reset' },
    ],
  };
}

/**
 * P1.6 / doc 12 T15: a dedicated environment scan replay. All scene lights are
 * off; only the frame-driven environment field changes, so energy, NaN and
 * constant-filter invariants are measured one variable at a time.
 */
async function buildEnvironmentScanReplay() {
  const t01 = await readJson('scenes/procedural/T01.replay.json');
  const states = [
    { frame: 0, presetId: 'black' },
    { frame: 100, presetId: 'constant_0_5' },
    { frame: 200, presetId: 'constant_1' },
    { frame: 400, presetId: 'constant_2' },
    { frame: 500, presetId: 'gradient_sky' },
  ];
  const replay = {
    schemaVersion: CONTRACT_SCHEMA_VERSION,
    replayId: 't15_environment_scan_600',
    tickRateHz: 60,
    seed: SEED,
    frameCount: FRAME_COUNT,
    historyStart: 'cold',
    notes: 'T15 constant-field / energy scan: all scene lights off; only the frame-driven environment preset changes. Channels stay strict (GI miss = zero, IBL off) so results are not mixed with presentation IBL. Every switch emits environment_switch and resets history.',
    jitter: t01.jitter,
    exposure: t01.exposure,
    camera: t01.camera,
    lights: [{ frame: 0, lightId: 'emissive_panel_moving', enabled: false, intensity: 0, position: t01.lights[0].position, color: [1, 1, 1] }],
    animations: [],
    environment: states.map(({ frame, presetId }) => ({
      frame, presetId, rotationRadians: 0, intensity: 1, exposureEV: 0, channels: STRICT_CHANNELS,
    })),
    events: [
      ...states.slice(1).map(({ frame, presetId }) => ({
        frame, type: 'environment_switch', description: `switch environment to ${presetId} and reset history`,
      })),
      { frame: 300, type: 'camera_cut', description: 'camera cut and explicit history reset' },
    ].sort((a, b) => a.frame - b.frame),
  };
  const uri = 'scenes/procedural/T15.environment.replay.json';
  await writeJson(uri, replay);
  log(`T15 environment scan: ${uri} (${states.length} presets)`);
}

export async function buildReplays() {
  const index = await readJson('scenes/index.json');
  for (const scene of index.scenes) {
    if (scene.sceneId === 't01_color_bounce_box') continue;
    const manifest = await readJson(scene.manifestPath);
    if (!manifest.cooked.uri) {
      log(`skipping ${scene.sceneId}: no cooked glTF`);
      continue;
    }
    const gltf = await readJson(manifest.cooked.uri);
    const bounds = sceneBounds(gltf);
    if (!bounds) {
      log(`skipping ${scene.sceneId}: no POSITION accessor bounds`);
      continue;
    }
    const dir = path.dirname(scene.manifestPath).replaceAll('\\', '/');
    const replay = buildReplay(`${scene.sceneId}_fixed_600`, bounds);
    const replayUri = `${dir}/${scene.sceneId}.replay.json`;
    await writeJson(replayUri, replay);
    manifest.replay.uri = replayUri;
    manifest.replay.sha256 = null;
    manifest.replay.tickRateHz = replay.tickRateHz;
    manifest.replay.seed = replay.seed;
    manifest.replay.historyStart = replay.historyStart;
    for (const profile of manifest.profiles) {
      profile.cameraReplayId = profile.status === 'unavailable' ? null : replay.replayId;
    }

    // Bistro exterior is a separate cooked variant with a very different AABB;
    // it must not reuse the interior-derived camera path.
    if (scene.sceneId === 'bistro_web') {
      const exteriorGltf = 'assets/cooked/bistro/exterior_web/scene.gltf';
      const exteriorUri = `${dir}/bistro_exterior.replay.json`;
      let exteriorBounds = null;
      try {
        exteriorBounds = sceneBounds(await readJson(exteriorGltf));
      } catch {
        exteriorBounds = null;
      }
      if (exteriorBounds) {
        const exteriorReplay = buildReplay('bistro_exterior_fixed_600', exteriorBounds);
        await writeJson(exteriorUri, exteriorReplay);
        const exteriorProfile = manifest.profiles.find((profile) => profile.id === 'exterior');
        if (exteriorProfile) exteriorProfile.cameraReplayId = exteriorReplay.replayId;
        log(`bistro exterior: ${path.relative(ROOT, resolveRoot(exteriorUri))} (${exteriorBounds.primitives} primitives)`);
      }
    }
    await writeJson(scene.manifestPath, manifest);
    log(`${scene.sceneId}: ${path.relative(ROOT, resolveRoot(replayUri))} (${bounds.primitives} primitives, AABB ${bounds.min.map((v) => v.toFixed(1)).join(',')} .. ${bounds.max.map((v) => v.toFixed(1)).join(',')})`);
  }
  await buildEnvironmentScanReplay();
}

if (process.argv[1]?.endsWith('replays.mjs')) await buildReplays();
